/*
 * Bespoke SM121 Core CUDA Kernels for thinkingmachines/Inkling-2-Mini:
 *   - 1-pass 288-thread (9-warp) 128-bit vectorized embed_norm, BlockAttentionResidual,
 *     MessageGate prep, and RMSNorm (1-4 barriers instead of 35-75)
 *   - Coalesced 4-thread/row 256-bit MessageGate apply (M=1 decode + B_m=8 tiled prefill)
 *   - Tail-free 16-lane half-warp 256-bit L2::evict_first BF16 GEMVs + Split-K=3 ctrl.down
 *   - Vectorized Static & Dynamic ShortConvolution (k=4, exact tap orders & scales)
 *   - Vectorized Q/K/V/Rel L2Clip + LogScale + UnweightedRMSNorm + KV Store + RelLogits
 *   - SM121 BF16 Tensor-Core Tiled Shared-Memory FlashAttention (M>=16) for both
 *     Sliding (W=1024) and Full Paged KV, plus Multi-Warp / Split-K Decode Attention
 *   - Vectorized Residual helpers, Softcap, and 64-CTA Argmax
 */

#include "inkling2_common.cuh"
#include "inkling2_kernels.h"

namespace sparkles {
namespace ink2 {

/* ============================================================================
 * Local SM121 Helpers (kept local to kernels_core.cu for strict file ownership)
 * ============================================================================ */
static constexpr float INK2_LOG2E = 1.4426950408889634074f;

static __device__ __forceinline__ float halfwarp_sum(float v) {
    const uint32_t mask = (threadIdx.x & 16u) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

static __device__ __forceinline__ float halfwarp_max(float v) {
    const uint32_t mask = (threadIdx.x & 16u) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(mask, v, off));
    }
    return v;
}

static __device__ __forceinline__ float qw_sum(float v) {
    const uint32_t mask = 0xffu << (threadIdx.x & 24u);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

/* SM121 native E4M3 -> FP32 via exact cvt.rn.bf16x2.e4m3x2 (zero F2F!) */
static __device__ __forceinline__ float4 e4m3x4_to_f32x4_fast(uint32_t qw) {
    uint32_t b01, b23;
    e4m3x4_to_bf16x2x2_sm121(qw, b01, b23);
    return make_float4(bf16x2_lo_f32(b01), bf16x2_hi_f32(b01),
                       bf16x2_lo_f32(b23), bf16x2_hi_f32(b23));
}

static __device__ __forceinline__ uint4 e4m3x8_to_bf16x8_fast(uint2 qw) {
    uint32_t b01, b23, b45, b67;
    e4m3x4_to_bf16x2x2_sm121(qw.x, b01, b23);
    e4m3x4_to_bf16x2x2_sm121(qw.y, b45, b67);
    return make_uint4(b01, b23, b45, b67);
}

static __device__ __forceinline__ float fp8_oct_dot(uint2 qw, const float4& x0, const float4& x1) {
    return bf16_oct_dot(e4m3x8_to_bf16x8_fast(qw), x0, x1);
}

static __device__ __forceinline__ float bf16_oct_dot_u4(const uint4& kv, const uint4& qv) {
    return bf16_oct_dot(kv,
        make_float4(bf16x2_lo_f32(qv.x), bf16x2_hi_f32(qv.x),
                    bf16x2_lo_f32(qv.y), bf16x2_hi_f32(qv.y)),
        make_float4(bf16x2_lo_f32(qv.z), bf16x2_hi_f32(qv.z),
                    bf16x2_lo_f32(qv.w), bf16x2_hi_f32(qv.w)));
}

static __device__ __forceinline__ float bf16_dot16_u4_bf16rn(const uint4& a0, const uint4& a1,
                                                             const uint4& b0, const uint4& b1) {
    /* Ascending FMA order + BF16 round-to-nearest matching k_rel_logits bit-for-bit */
    float acc = 0.0f;
    acc = fmaf(bf16x2_lo_f32(a0.x), bf16x2_lo_f32(b0.x), acc);
    acc = fmaf(bf16x2_hi_f32(a0.x), bf16x2_hi_f32(b0.x), acc);
    acc = fmaf(bf16x2_lo_f32(a0.y), bf16x2_lo_f32(b0.y), acc);
    acc = fmaf(bf16x2_hi_f32(a0.y), bf16x2_hi_f32(b0.y), acc);
    acc = fmaf(bf16x2_lo_f32(a0.z), bf16x2_lo_f32(b0.z), acc);
    acc = fmaf(bf16x2_hi_f32(a0.z), bf16x2_hi_f32(b0.z), acc);
    acc = fmaf(bf16x2_lo_f32(a0.w), bf16x2_lo_f32(b0.w), acc);
    acc = fmaf(bf16x2_hi_f32(a0.w), bf16x2_hi_f32(b0.w), acc);
    acc = fmaf(bf16x2_lo_f32(a1.x), bf16x2_lo_f32(b1.x), acc);
    acc = fmaf(bf16x2_hi_f32(a1.x), bf16x2_hi_f32(b1.x), acc);
    acc = fmaf(bf16x2_lo_f32(a1.y), bf16x2_lo_f32(b1.y), acc);
    acc = fmaf(bf16x2_hi_f32(a1.y), bf16x2_hi_f32(b1.y), acc);
    acc = fmaf(bf16x2_lo_f32(a1.z), bf16x2_lo_f32(b1.z), acc);
    acc = fmaf(bf16x2_hi_f32(a1.z), bf16x2_hi_f32(b1.z), acc);
    acc = fmaf(bf16x2_lo_f32(a1.w), bf16x2_lo_f32(b1.w), acc);
    acc = fmaf(bf16x2_hi_f32(a1.w), bf16x2_hi_f32(b1.w), acc);
    return bf16_to_f32(f32_to_bf16(acc));
}

static __device__ __forceinline__ float fp8_oct_dot_u4(uint2 qw, const uint4& qv) {
    return bf16_oct_dot_u4(e4m3x8_to_bf16x8_fast(qw), qv);
}

static __device__ __forceinline__ float fp8_16_dot(const uint4& qw,
                                                   const float4& q0, const float4& q1,
                                                   const float4& q2, const float4& q3) {
    return fp8_oct_dot(make_uint2(qw.x, qw.y), q0, q1)
         + fp8_oct_dot(make_uint2(qw.z, qw.w), q2, q3);
}

static __device__ __forceinline__ uint32_t pack_fp8x4_sat(const float4& v) {
    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
        make_float2(v.x, v.y), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
        make_float2(v.z, v.w), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

static __device__ __forceinline__ void ld_nc_256b_u8(const void* ptr, uint4& lo, uint4& hi) {
    asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
}

static __device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

static __device__ __forceinline__ float4 load_bf16x4_f32(const __nv_bfloat16* p) {
    const uint2 u = *(const uint2*)p;
    return make_float4(bf16x2_lo_f32(u.x), bf16x2_hi_f32(u.x),
                       bf16x2_lo_f32(u.y), bf16x2_hi_f32(u.y));
}

static __device__ __forceinline__ void load_bf16x8_f32(const __nv_bfloat16* p, float4& lo, float4& hi) {
    const uint4 u = *(const uint4*)p;
    lo = make_float4(bf16x2_lo_f32(u.x), bf16x2_hi_f32(u.x),
                     bf16x2_lo_f32(u.y), bf16x2_hi_f32(u.y));
    hi = make_float4(bf16x2_lo_f32(u.z), bf16x2_hi_f32(u.z),
                     bf16x2_lo_f32(u.w), bf16x2_hi_f32(u.w));
}

static __device__ __forceinline__ uint4 pack_bf16x8(const float4& lo, const float4& hi) {
    const uint2 a = pack_bf16x4(lo);
    const uint2 b = pack_bf16x4(hi);
    return make_uint4(a.x, a.y, b.x, b.y);
}

static __device__ __forceinline__ float dot4(const float4& a, const float4& b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

static __device__ __forceinline__ float dot8(const float4& a0, const float4& a1,
                                             const float4& b0, const float4& b1) {
    return fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a0.z, b0.z, fmaf(a0.w, b0.w,
           fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, fmaf(a1.z, b1.z, a1.w * b1.w)))))));
}

static __device__ __forceinline__ float sum9(const float* s) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])) + s[8];
}

static __device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

static __device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

static __device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *(const uint32_t*)&v;
}

static __device__ __forceinline__ uint4 e4m3x8_scaled_to_bf16x8(uint2 qw, float scale) {
    const float4 f0 = e4m3x4_to_f32x4_fast(qw.x);
    const float4 f1 = e4m3x4_to_f32x4_fast(qw.y);
    return pack_bf16x8(
        make_float4(f0.x * scale, f0.y * scale, f0.z * scale, f0.w * scale),
        make_float4(f1.x * scale, f1.y * scale, f1.z * scale, f1.w * scale));
}

static __device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

static __device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

/* ============================================================================
 * 1. Embedding + Embed RMSNorm (288 threads = 9 warps, 8 elems/thread, 1-pass)
 * ============================================================================ */
__global__ void __launch_bounds__(288) k_embed_norm(const int32_t* __restrict__ tokens,
                                                    const __nv_bfloat16* __restrict__ embed,
                                                    const __nv_bfloat16* __restrict__ w,
                                                    __nv_bfloat16* __restrict__ out,
                                                    uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    int32_t tok = tokens[m];
    if (tok < 0 || (uint32_t)tok >= INK2_VOCAB_EMBED) tok = 0;

    const uint32_t tid = threadIdx.x;
    const uint32_t off8 = tid * 8u;
    const __nv_bfloat16* row = embed + (size_t)tok * INK2_H + off8;

    float4 v0, v1, w0, w1;
    load_bf16x8_f32(row, v0, v1);
    load_bf16x8_f32(w + off8, w0, w1);

    __shared__ float smem[9];
    float sq = warp_sum(dot8(v0, v1, v0, v1));
    if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
    __syncthreads();

    const float inv_rms = rsqrtf(sum9(smem) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    *(uint4*)(out + (size_t)m * INK2_H + off8) = pack_bf16x8(
        make_float4(v0.x * inv_rms * w0.x, v0.y * inv_rms * w0.y, v0.z * inv_rms * w0.z, v0.w * inv_rms * w0.w),
        make_float4(v1.x * inv_rms * w1.x, v1.y * inv_rms * w1.y, v1.z * inv_rms * w1.z, v1.w * inv_rms * w1.w));
}

void launch_embed_norm(const int32_t* d_tokens,
                       const __nv_bfloat16* d_embed,
                       const __nv_bfloat16* d_embed_norm_w,
                       __nv_bfloat16* d_out,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    k_embed_norm<<<M, 288, 0, stream>>>(d_tokens, d_embed, d_embed_norm_w, d_out, M);
}

/* ============================================================================
 * 2. 1-Pass 288-Thread (9-Warp) Register-Cached BlockAttentionResidual & Fused RMSNorm
 *    288 threads x 8 elems/thread = 2304 EXACT! 128-bit uint4/float4 loads/stores!
 *    Batches ALL warp reductions into 1 barrier (2-4 barriers total vs 35-75 before).
 * ============================================================================ */
struct BlockPtrList {
    const __nv_bfloat16* ptr[4];
};

__global__ void __launch_bounds__(288) k_block_attn_res(BlockPtrList bptrs,
                                                        uint32_t num_blocks,
                                                        const float* __restrict__ partial_f32,
                                                        const __nv_bfloat16* __restrict__ partial_bf16,
                                                        const float* __restrict__ queries,
                                                        uint32_t num_q,
                                                        float* __restrict__ out,
                                                        uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t off8 = tid * 8u;

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v0a = z4, v0b = z4;
    float4 v1a = z4, v1b = z4;
    float4 v2a = z4, v2b = z4;
    float4 v3a = z4, v3b = z4;
    float4 vpa, vpb;

    if (num_blocks > 0u) load_bf16x8_f32(bptrs.ptr[0] + (size_t)m * INK2_H + off8, v0a, v0b);
    if (num_blocks > 1u) load_bf16x8_f32(bptrs.ptr[1] + (size_t)m * INK2_H + off8, v1a, v1b);
    if (num_blocks > 2u) load_bf16x8_f32(bptrs.ptr[2] + (size_t)m * INK2_H + off8, v2a, v2b);
    if (num_blocks > 3u) load_bf16x8_f32(bptrs.ptr[3] + (size_t)m * INK2_H + off8, v3a, v3b);
    if (partial_f32 != nullptr) {
        const float* pp = partial_f32 + (size_t)m * INK2_H + off8;
        vpa = *(const float4*)(pp);
        vpb = *(const float4*)(pp + 4u);
    } else {
        load_bf16x8_f32(partial_bf16 + (size_t)m * INK2_H + off8, vpa, vpb);
    }

    /* Fast path: num_q <= 4 (always true in Inkling-2-Mini: 1, 3, or 4) -> SINGLE barrier!
     * Always store partial (vp) at slot 4 so every index is a compile-time constant (STACK:0). */
    __shared__ float sm_ss[5][9];
    __shared__ float sm_dp[4][5][9];

    if (num_blocks > 0u) { float s = warp_sum(dot8(v0a, v0b, v0a, v0b)); if (lane == 0u) sm_ss[0][warp] = s; }
    if (num_blocks > 1u) { float s = warp_sum(dot8(v1a, v1b, v1a, v1b)); if (lane == 0u) sm_ss[1][warp] = s; }
    if (num_blocks > 2u) { float s = warp_sum(dot8(v2a, v2b, v2a, v2b)); if (lane == 0u) sm_ss[2][warp] = s; }
    if (num_blocks > 3u) { float s = warp_sum(dot8(v3a, v3b, v3a, v3b)); if (lane == 0u) sm_ss[3][warp] = s; }
    { float s = warp_sum(dot8(vpa, vpb, vpa, vpb)); if (lane == 0u) sm_ss[4][warp] = s; }

    const uint32_t nq_fast = (num_q <= 4u) ? num_q : 4u;
    for (uint32_t q = 0u; q < nq_fast; ++q) {
        const float* qp = queries + (size_t)q * INK2_H + off8;
        const float4 qa = *(const float4*)(qp);
        const float4 qb = *(const float4*)(qp + 4u);
        if (num_blocks > 0u) { float d = warp_sum(dot8(qa, qb, v0a, v0b)); if (lane == 0u) sm_dp[q][0][warp] = d; }
        if (num_blocks > 1u) { float d = warp_sum(dot8(qa, qb, v1a, v1b)); if (lane == 0u) sm_dp[q][1][warp] = d; }
        if (num_blocks > 2u) { float d = warp_sum(dot8(qa, qb, v2a, v2b)); if (lane == 0u) sm_dp[q][2][warp] = d; }
        if (num_blocks > 3u) { float d = warp_sum(dot8(qa, qb, v3a, v3b)); if (lane == 0u) sm_dp[q][3][warp] = d; }
        { float d = warp_sum(dot8(qa, qb, vpa, vpb)); if (lane == 0u) sm_dp[q][4][warp] = d; }
    }
    __syncthreads();

    const float ir0 = (num_blocks > 0u) ? rsqrtf(sum9(sm_ss[0]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir1 = (num_blocks > 1u) ? rsqrtf(sum9(sm_ss[1]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir2 = (num_blocks > 2u) ? rsqrtf(sum9(sm_ss[2]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir3 = (num_blocks > 3u) ? rsqrtf(sum9(sm_ss[3]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float irp = rsqrtf(sum9(sm_ss[4]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);

    for (uint32_t q = 0u; q < nq_fast; ++q) {
        const float lp = sum9(sm_dp[q][4]) * irp * INK2_INV_SQRT_H;
        const float l0 = (num_blocks > 0u) ? (sum9(sm_dp[q][0]) * ir0 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l1 = (num_blocks > 1u) ? (sum9(sm_dp[q][1]) * ir1 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l2 = (num_blocks > 2u) ? (sum9(sm_dp[q][2]) * ir2 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l3 = (num_blocks > 3u) ? (sum9(sm_dp[q][3]) * ir3 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float mx = fmaxf(lp, fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)));
        const float ep = expf(lp - mx);
        const float e0 = (num_blocks > 0u) ? expf(l0 - mx) : 0.0f;
        const float e1 = (num_blocks > 1u) ? expf(l1 - mx) : 0.0f;
        const float e2 = (num_blocks > 2u) ? expf(l2 - mx) : 0.0f;
        const float e3 = (num_blocks > 3u) ? expf(l3 - mx) : 0.0f;
        const float inv_d = 1.0f / (ep + e0 + e1 + e2 + e3);

        const float wp = ep * inv_d * irp;
        float4 aa = make_float4(wp * vpa.x, wp * vpa.y, wp * vpa.z, wp * vpa.w);
        float4 ab = make_float4(wp * vpb.x, wp * vpb.y, wp * vpb.z, wp * vpb.w);
        if (num_blocks > 0u) {
            const float ws = e0 * inv_d * ir0;
            aa = make_float4(fmaf(ws, v0a.x, aa.x), fmaf(ws, v0a.y, aa.y), fmaf(ws, v0a.z, aa.z), fmaf(ws, v0a.w, aa.w));
            ab = make_float4(fmaf(ws, v0b.x, ab.x), fmaf(ws, v0b.y, ab.y), fmaf(ws, v0b.z, ab.z), fmaf(ws, v0b.w, ab.w));
        }
        if (num_blocks > 1u) {
            const float ws = e1 * inv_d * ir1;
            aa = make_float4(fmaf(ws, v1a.x, aa.x), fmaf(ws, v1a.y, aa.y), fmaf(ws, v1a.z, aa.z), fmaf(ws, v1a.w, aa.w));
            ab = make_float4(fmaf(ws, v1b.x, ab.x), fmaf(ws, v1b.y, ab.y), fmaf(ws, v1b.z, ab.z), fmaf(ws, v1b.w, ab.w));
        }
        if (num_blocks > 2u) {
            const float ws = e2 * inv_d * ir2;
            aa = make_float4(fmaf(ws, v2a.x, aa.x), fmaf(ws, v2a.y, aa.y), fmaf(ws, v2a.z, aa.z), fmaf(ws, v2a.w, aa.w));
            ab = make_float4(fmaf(ws, v2b.x, ab.x), fmaf(ws, v2b.y, ab.y), fmaf(ws, v2b.z, ab.z), fmaf(ws, v2b.w, ab.w));
        }
        if (num_blocks > 3u) {
            const float ws = e3 * inv_d * ir3;
            aa = make_float4(fmaf(ws, v3a.x, aa.x), fmaf(ws, v3a.y, aa.y), fmaf(ws, v3a.z, aa.z), fmaf(ws, v3a.w, aa.w));
            ab = make_float4(fmaf(ws, v3b.x, ab.x), fmaf(ws, v3b.y, ab.y), fmaf(ws, v3b.z, ab.z), fmaf(ws, v3b.w, ab.w));
        }
        float* dst = out + ((size_t)q * M + m) * INK2_H + off8;
        *(float4*)(dst)      = aa;
        *(float4*)(dst + 4u) = ab;
    }

    /* Fallback if num_q > 4 */
    for (uint32_t q = nq_fast; q < num_q; ++q) {
        __syncthreads();
        const float* qp = queries + (size_t)q * INK2_H + off8;
        const float4 qa = *(const float4*)(qp);
        const float4 qb = *(const float4*)(qp + 4u);
        if (num_blocks > 0u) { float d = warp_sum(dot8(qa, qb, v0a, v0b)); if (lane == 0u) sm_dp[0][0][warp] = d; }
        if (num_blocks > 1u) { float d = warp_sum(dot8(qa, qb, v1a, v1b)); if (lane == 0u) sm_dp[0][1][warp] = d; }
        if (num_blocks > 2u) { float d = warp_sum(dot8(qa, qb, v2a, v2b)); if (lane == 0u) sm_dp[0][2][warp] = d; }
        if (num_blocks > 3u) { float d = warp_sum(dot8(qa, qb, v3a, v3b)); if (lane == 0u) sm_dp[0][3][warp] = d; }
        { float d = warp_sum(dot8(qa, qb, vpa, vpb)); if (lane == 0u) sm_dp[0][4][warp] = d; }
        __syncthreads();

        const float lp = sum9(sm_dp[0][4]) * irp * INK2_INV_SQRT_H;
        const float l0 = (num_blocks > 0u) ? (sum9(sm_dp[0][0]) * ir0 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l1 = (num_blocks > 1u) ? (sum9(sm_dp[0][1]) * ir1 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l2 = (num_blocks > 2u) ? (sum9(sm_dp[0][2]) * ir2 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l3 = (num_blocks > 3u) ? (sum9(sm_dp[0][3]) * ir3 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float mx = fmaxf(lp, fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)));
        const float ep = expf(lp - mx);
        const float e0 = (num_blocks > 0u) ? expf(l0 - mx) : 0.0f;
        const float e1 = (num_blocks > 1u) ? expf(l1 - mx) : 0.0f;
        const float e2 = (num_blocks > 2u) ? expf(l2 - mx) : 0.0f;
        const float e3 = (num_blocks > 3u) ? expf(l3 - mx) : 0.0f;
        const float inv_d = 1.0f / (ep + e0 + e1 + e2 + e3);

        const float wp = ep * inv_d * irp;
        float4 aa = make_float4(wp * vpa.x, wp * vpa.y, wp * vpa.z, wp * vpa.w);
        float4 ab = make_float4(wp * vpb.x, wp * vpb.y, wp * vpb.z, wp * vpb.w);
        if (num_blocks > 0u) { const float ws = e0 * inv_d * ir0; aa = make_float4(fmaf(ws, v0a.x, aa.x), fmaf(ws, v0a.y, aa.y), fmaf(ws, v0a.z, aa.z), fmaf(ws, v0a.w, aa.w)); ab = make_float4(fmaf(ws, v0b.x, ab.x), fmaf(ws, v0b.y, ab.y), fmaf(ws, v0b.z, ab.z), fmaf(ws, v0b.w, ab.w)); }
        if (num_blocks > 1u) { const float ws = e1 * inv_d * ir1; aa = make_float4(fmaf(ws, v1a.x, aa.x), fmaf(ws, v1a.y, aa.y), fmaf(ws, v1a.z, aa.z), fmaf(ws, v1a.w, aa.w)); ab = make_float4(fmaf(ws, v1b.x, ab.x), fmaf(ws, v1b.y, ab.y), fmaf(ws, v1b.z, ab.z), fmaf(ws, v1b.w, ab.w)); }
        if (num_blocks > 2u) { const float ws = e2 * inv_d * ir2; aa = make_float4(fmaf(ws, v2a.x, aa.x), fmaf(ws, v2a.y, aa.y), fmaf(ws, v2a.z, aa.z), fmaf(ws, v2a.w, aa.w)); ab = make_float4(fmaf(ws, v2b.x, ab.x), fmaf(ws, v2b.y, ab.y), fmaf(ws, v2b.z, ab.z), fmaf(ws, v2b.w, ab.w)); }
        if (num_blocks > 3u) { const float ws = e3 * inv_d * ir3; aa = make_float4(fmaf(ws, v3a.x, aa.x), fmaf(ws, v3a.y, aa.y), fmaf(ws, v3a.z, aa.z), fmaf(ws, v3a.w, aa.w)); ab = make_float4(fmaf(ws, v3b.x, ab.x), fmaf(ws, v3b.y, ab.y), fmaf(ws, v3b.z, ab.z), fmaf(ws, v3b.w, ab.w)); }
        float* dst = out + ((size_t)q * M + m) * INK2_H + off8;
        *(float4*)(dst)      = aa;
        *(float4*)(dst + 4u) = ab;
    }
}

void launch_block_attn_res(const __nv_bfloat16* const* h_block_ptrs,
                           uint32_t num_blocks,
                           const float* d_partial_f32,
                           const __nv_bfloat16* d_partial_bf16,
                           const float* d_queries,
                           uint32_t num_q,
                           float* d_out,
                           uint32_t M,
                           cudaStream_t stream) {
    if (M == 0u || num_q == 0u) return;
    BlockPtrList list{};
    for (uint32_t i = 0u; i < num_blocks && i < 4u; ++i) list.ptr[i] = h_block_ptrs[i];
    k_block_attn_res<<<M, 288, 0, stream>>>(
        list, num_blocks, d_partial_f32, d_partial_bf16, d_queries, num_q, d_out, M);
}

/* Fused 1-query BlockAttentionResidual + RMSNorm -> BF16 (ONLY 2 barriers!) */
__global__ void __launch_bounds__(288) k_block_attn_res_rmsnorm(BlockPtrList bptrs,
                                                                uint32_t num_blocks,
                                                                const float* __restrict__ partial_f32,
                                                                const __nv_bfloat16* __restrict__ partial_bf16,
                                                                const float* __restrict__ query,
                                                                const __nv_bfloat16* __restrict__ norm_w,
                                                                __nv_bfloat16* __restrict__ out,
                                                                uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t off8 = tid * 8u;

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v0a = z4, v0b = z4;
    float4 v1a = z4, v1b = z4;
    float4 v2a = z4, v2b = z4;
    float4 v3a = z4, v3b = z4;
    float4 vpa, vpb;

    if (num_blocks > 0u) load_bf16x8_f32(bptrs.ptr[0] + (size_t)m * INK2_H + off8, v0a, v0b);
    if (num_blocks > 1u) load_bf16x8_f32(bptrs.ptr[1] + (size_t)m * INK2_H + off8, v1a, v1b);
    if (num_blocks > 2u) load_bf16x8_f32(bptrs.ptr[2] + (size_t)m * INK2_H + off8, v2a, v2b);
    if (num_blocks > 3u) load_bf16x8_f32(bptrs.ptr[3] + (size_t)m * INK2_H + off8, v3a, v3b);
    if (partial_f32 != nullptr) {
        const float* pp = partial_f32 + (size_t)m * INK2_H + off8;
        vpa = *(const float4*)(pp);
        vpb = *(const float4*)(pp + 4u);
    } else {
        load_bf16x8_f32(partial_bf16 + (size_t)m * INK2_H + off8, vpa, vpb);
    }
    const float4 qa = *(const float4*)(query + off8);
    const float4 qb = *(const float4*)(query + off8 + 4u);

    __shared__ float sm_ss[5][9];
    __shared__ float sm_dp[5][9];
    __shared__ float sm_out[9];

    if (num_blocks > 0u) {
        float s = warp_sum(dot8(v0a, v0b, v0a, v0b));
        float d = warp_sum(dot8(qa, qb, v0a, v0b));
        if (lane == 0u) { sm_ss[0][warp] = s; sm_dp[0][warp] = d; }
    }
    if (num_blocks > 1u) {
        float s = warp_sum(dot8(v1a, v1b, v1a, v1b));
        float d = warp_sum(dot8(qa, qb, v1a, v1b));
        if (lane == 0u) { sm_ss[1][warp] = s; sm_dp[1][warp] = d; }
    }
    if (num_blocks > 2u) {
        float s = warp_sum(dot8(v2a, v2b, v2a, v2b));
        float d = warp_sum(dot8(qa, qb, v2a, v2b));
        if (lane == 0u) { sm_ss[2][warp] = s; sm_dp[2][warp] = d; }
    }
    if (num_blocks > 3u) {
        float s = warp_sum(dot8(v3a, v3b, v3a, v3b));
        float d = warp_sum(dot8(qa, qb, v3a, v3b));
        if (lane == 0u) { sm_ss[3][warp] = s; sm_dp[3][warp] = d; }
    }
    {
        float s = warp_sum(dot8(vpa, vpb, vpa, vpb));
        float d = warp_sum(dot8(qa, qb, vpa, vpb));
        if (lane == 0u) { sm_ss[4][warp] = s; sm_dp[4][warp] = d; }
    }
    __syncthreads();

    const float ir0 = (num_blocks > 0u) ? rsqrtf(sum9(sm_ss[0]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir1 = (num_blocks > 1u) ? rsqrtf(sum9(sm_ss[1]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir2 = (num_blocks > 2u) ? rsqrtf(sum9(sm_ss[2]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir3 = (num_blocks > 3u) ? rsqrtf(sum9(sm_ss[3]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float irp = rsqrtf(sum9(sm_ss[4]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);

    const float lp = sum9(sm_dp[4]) * irp * INK2_INV_SQRT_H;
    const float l0 = (num_blocks > 0u) ? (sum9(sm_dp[0]) * ir0 * INK2_INV_SQRT_H) : -FLT_MAX;
    const float l1 = (num_blocks > 1u) ? (sum9(sm_dp[1]) * ir1 * INK2_INV_SQRT_H) : -FLT_MAX;
    const float l2 = (num_blocks > 2u) ? (sum9(sm_dp[2]) * ir2 * INK2_INV_SQRT_H) : -FLT_MAX;
    const float l3 = (num_blocks > 3u) ? (sum9(sm_dp[3]) * ir3 * INK2_INV_SQRT_H) : -FLT_MAX;
    const float mx = fmaxf(lp, fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)));
    const float ep = expf(lp - mx);
    const float e0 = (num_blocks > 0u) ? expf(l0 - mx) : 0.0f;
    const float e1 = (num_blocks > 1u) ? expf(l1 - mx) : 0.0f;
    const float e2 = (num_blocks > 2u) ? expf(l2 - mx) : 0.0f;
    const float e3 = (num_blocks > 3u) ? expf(l3 - mx) : 0.0f;
    const float inv_d = 1.0f / (ep + e0 + e1 + e2 + e3);

    const float wp = ep * inv_d * irp;
    float4 aa = make_float4(wp * vpa.x, wp * vpa.y, wp * vpa.z, wp * vpa.w);
    float4 ab = make_float4(wp * vpb.x, wp * vpb.y, wp * vpb.z, wp * vpb.w);
    if (num_blocks > 0u) {
        const float ws = e0 * inv_d * ir0;
        aa = make_float4(fmaf(ws, v0a.x, aa.x), fmaf(ws, v0a.y, aa.y), fmaf(ws, v0a.z, aa.z), fmaf(ws, v0a.w, aa.w));
        ab = make_float4(fmaf(ws, v0b.x, ab.x), fmaf(ws, v0b.y, ab.y), fmaf(ws, v0b.z, ab.z), fmaf(ws, v0b.w, ab.w));
    }
    if (num_blocks > 1u) {
        const float ws = e1 * inv_d * ir1;
        aa = make_float4(fmaf(ws, v1a.x, aa.x), fmaf(ws, v1a.y, aa.y), fmaf(ws, v1a.z, aa.z), fmaf(ws, v1a.w, aa.w));
        ab = make_float4(fmaf(ws, v1b.x, ab.x), fmaf(ws, v1b.y, ab.y), fmaf(ws, v1b.z, ab.z), fmaf(ws, v1b.w, ab.w));
    }
    if (num_blocks > 2u) {
        const float ws = e2 * inv_d * ir2;
        aa = make_float4(fmaf(ws, v2a.x, aa.x), fmaf(ws, v2a.y, aa.y), fmaf(ws, v2a.z, aa.z), fmaf(ws, v2a.w, aa.w));
        ab = make_float4(fmaf(ws, v2b.x, ab.x), fmaf(ws, v2b.y, ab.y), fmaf(ws, v2b.z, ab.z), fmaf(ws, v2b.w, ab.w));
    }
    if (num_blocks > 3u) {
        const float ws = e3 * inv_d * ir3;
        aa = make_float4(fmaf(ws, v3a.x, aa.x), fmaf(ws, v3a.y, aa.y), fmaf(ws, v3a.z, aa.z), fmaf(ws, v3a.w, aa.w));
        ab = make_float4(fmaf(ws, v3b.x, ab.x), fmaf(ws, v3b.y, ab.y), fmaf(ws, v3b.z, ab.z), fmaf(ws, v3b.w, ab.w));
    }

    float sq_o = warp_sum(dot8(aa, ab, aa, ab));
    if (lane == 0u) sm_out[warp] = sq_o;
    float4 nwa, nwb;
    load_bf16x8_f32(norm_w + off8, nwa, nwb);
    __syncthreads();

    const float ir_out = rsqrtf(sum9(sm_out) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    *(uint4*)(out + (size_t)m * INK2_H + off8) = pack_bf16x8(
        make_float4(aa.x * ir_out * nwa.x, aa.y * ir_out * nwa.y, aa.z * ir_out * nwa.z, aa.w * ir_out * nwa.w),
        make_float4(ab.x * ir_out * nwb.x, ab.y * ir_out * nwb.y, ab.z * ir_out * nwb.z, ab.w * ir_out * nwb.w));
}

void launch_block_attn_res_rmsnorm(const __nv_bfloat16* const* h_block_ptrs,
                                   uint32_t num_blocks,
                                   const float* d_partial_f32,
                                   const __nv_bfloat16* d_partial_bf16,
                                   const float* d_query,
                                   const __nv_bfloat16* d_norm_w,
                                   __nv_bfloat16* d_out,
                                   uint32_t M,
                                   cudaStream_t stream) {
    if (M == 0u) return;
    BlockPtrList list{};
    for (uint32_t i = 0u; i < num_blocks && i < 4u; ++i) list.ptr[i] = h_block_ptrs[i];
    k_block_attn_res_rmsnorm<<<M, 288, 0, stream>>>(
        list, num_blocks, d_partial_f32, d_partial_bf16, d_query, d_norm_w, d_out, M);
}

/* Fused 3-query BlockAttentionResidual + 3x RMSNorm (4 barriers total vs 75 before!) */
__global__ void __launch_bounds__(288) k_block_attn_res_3q_rmsnorm(BlockPtrList bptrs,
                                                                   uint32_t num_blocks,
                                                                   const __nv_bfloat16* __restrict__ partial_bf16,
                                                                   const float* __restrict__ queries,
                                                                   const __nv_bfloat16* __restrict__ qw,
                                                                   const __nv_bfloat16* __restrict__ kw,
                                                                   const __nv_bfloat16* __restrict__ vw,
                                                                   __nv_bfloat16* __restrict__ q_out,
                                                                   __nv_bfloat16* __restrict__ k_out,
                                                                   __nv_bfloat16* __restrict__ v_out,
                                                                   uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t off8 = tid * 8u;

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v0a = z4, v0b = z4;
    float4 v1a = z4, v1b = z4;
    float4 v2a = z4, v2b = z4;
    float4 v3a = z4, v3b = z4;
    float4 vpa, vpb;

    if (num_blocks > 0u) load_bf16x8_f32(bptrs.ptr[0] + (size_t)m * INK2_H + off8, v0a, v0b);
    if (num_blocks > 1u) load_bf16x8_f32(bptrs.ptr[1] + (size_t)m * INK2_H + off8, v1a, v1b);
    if (num_blocks > 2u) load_bf16x8_f32(bptrs.ptr[2] + (size_t)m * INK2_H + off8, v2a, v2b);
    if (num_blocks > 3u) load_bf16x8_f32(bptrs.ptr[3] + (size_t)m * INK2_H + off8, v3a, v3b);
    load_bf16x8_f32(partial_bf16 + (size_t)m * INK2_H + off8, vpa, vpb);

    __shared__ float sm_ss[5][9];
    __shared__ float sm_dp[3][5][9];
    __shared__ float sm_out[3][9];

    if (num_blocks > 0u) { float s = warp_sum(dot8(v0a, v0b, v0a, v0b)); if (lane == 0u) sm_ss[0][warp] = s; }
    if (num_blocks > 1u) { float s = warp_sum(dot8(v1a, v1b, v1a, v1b)); if (lane == 0u) sm_ss[1][warp] = s; }
    if (num_blocks > 2u) { float s = warp_sum(dot8(v2a, v2b, v2a, v2b)); if (lane == 0u) sm_ss[2][warp] = s; }
    if (num_blocks > 3u) { float s = warp_sum(dot8(v3a, v3b, v3a, v3b)); if (lane == 0u) sm_ss[3][warp] = s; }
    { float s = warp_sum(dot8(vpa, vpb, vpa, vpb)); if (lane == 0u) sm_ss[4][warp] = s; }

    #pragma unroll
    for (uint32_t q = 0u; q < 3u; ++q) {
        const float* qp = queries + (size_t)q * INK2_H + off8;
        const float4 qa = *(const float4*)(qp);
        const float4 qb = *(const float4*)(qp + 4u);
        if (num_blocks > 0u) { float d = warp_sum(dot8(qa, qb, v0a, v0b)); if (lane == 0u) sm_dp[q][0][warp] = d; }
        if (num_blocks > 1u) { float d = warp_sum(dot8(qa, qb, v1a, v1b)); if (lane == 0u) sm_dp[q][1][warp] = d; }
        if (num_blocks > 2u) { float d = warp_sum(dot8(qa, qb, v2a, v2b)); if (lane == 0u) sm_dp[q][2][warp] = d; }
        if (num_blocks > 3u) { float d = warp_sum(dot8(qa, qb, v3a, v3b)); if (lane == 0u) sm_dp[q][3][warp] = d; }
        { float d = warp_sum(dot8(qa, qb, vpa, vpb)); if (lane == 0u) sm_dp[q][4][warp] = d; }
    }
    __syncthreads();

    const float ir0 = (num_blocks > 0u) ? rsqrtf(sum9(sm_ss[0]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir1 = (num_blocks > 1u) ? rsqrtf(sum9(sm_ss[1]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir2 = (num_blocks > 2u) ? rsqrtf(sum9(sm_ss[2]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir3 = (num_blocks > 3u) ? rsqrtf(sum9(sm_ss[3]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float irp = rsqrtf(sum9(sm_ss[4]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);

    for (uint32_t q = 0u; q < 3u; ++q) {
        const float lp = sum9(sm_dp[q][4]) * irp * INK2_INV_SQRT_H;
        const float l0 = (num_blocks > 0u) ? (sum9(sm_dp[q][0]) * ir0 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l1 = (num_blocks > 1u) ? (sum9(sm_dp[q][1]) * ir1 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l2 = (num_blocks > 2u) ? (sum9(sm_dp[q][2]) * ir2 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l3 = (num_blocks > 3u) ? (sum9(sm_dp[q][3]) * ir3 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float mx = fmaxf(lp, fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)));
        const float ep = expf(lp - mx);
        const float e0 = (num_blocks > 0u) ? expf(l0 - mx) : 0.0f;
        const float e1 = (num_blocks > 1u) ? expf(l1 - mx) : 0.0f;
        const float e2 = (num_blocks > 2u) ? expf(l2 - mx) : 0.0f;
        const float e3 = (num_blocks > 3u) ? expf(l3 - mx) : 0.0f;
        const float inv_d = 1.0f / (ep + e0 + e1 + e2 + e3);

        const float wp = ep * inv_d * irp;
        float4 aa = make_float4(wp * vpa.x, wp * vpa.y, wp * vpa.z, wp * vpa.w);
        float4 ab = make_float4(wp * vpb.x, wp * vpb.y, wp * vpb.z, wp * vpb.w);
        if (num_blocks > 0u) { const float ws = e0 * inv_d * ir0; aa = make_float4(fmaf(ws, v0a.x, aa.x), fmaf(ws, v0a.y, aa.y), fmaf(ws, v0a.z, aa.z), fmaf(ws, v0a.w, aa.w)); ab = make_float4(fmaf(ws, v0b.x, ab.x), fmaf(ws, v0b.y, ab.y), fmaf(ws, v0b.z, ab.z), fmaf(ws, v0b.w, ab.w)); }
        if (num_blocks > 1u) { const float ws = e1 * inv_d * ir1; aa = make_float4(fmaf(ws, v1a.x, aa.x), fmaf(ws, v1a.y, aa.y), fmaf(ws, v1a.z, aa.z), fmaf(ws, v1a.w, aa.w)); ab = make_float4(fmaf(ws, v1b.x, ab.x), fmaf(ws, v1b.y, ab.y), fmaf(ws, v1b.z, ab.z), fmaf(ws, v1b.w, ab.w)); }
        if (num_blocks > 2u) { const float ws = e2 * inv_d * ir2; aa = make_float4(fmaf(ws, v2a.x, aa.x), fmaf(ws, v2a.y, aa.y), fmaf(ws, v2a.z, aa.z), fmaf(ws, v2a.w, aa.w)); ab = make_float4(fmaf(ws, v2b.x, ab.x), fmaf(ws, v2b.y, ab.y), fmaf(ws, v2b.z, ab.z), fmaf(ws, v2b.w, ab.w)); }
        if (num_blocks > 3u) { const float ws = e3 * inv_d * ir3; aa = make_float4(fmaf(ws, v3a.x, aa.x), fmaf(ws, v3a.y, aa.y), fmaf(ws, v3a.z, aa.z), fmaf(ws, v3a.w, aa.w)); ab = make_float4(fmaf(ws, v3b.x, ab.x), fmaf(ws, v3b.y, ab.y), fmaf(ws, v3b.z, ab.z), fmaf(ws, v3b.w, ab.w)); }

        float sq_o = warp_sum(dot8(aa, ab, aa, ab));
        if (lane == 0u) sm_out[q][warp] = sq_o;
        const __nv_bfloat16* nw_ptr = (q == 0u) ? qw : (q == 1u) ? kw : vw;
        __nv_bfloat16* dst_ptr = (q == 0u) ? q_out : (q == 1u) ? k_out : v_out;
        float4 nwa, nwb;
        load_bf16x8_f32(nw_ptr + off8, nwa, nwb);
        __syncthreads();

        const float ir_out = rsqrtf(sum9(sm_out[q]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
        *(uint4*)(dst_ptr + (size_t)m * INK2_H + off8) = pack_bf16x8(
            make_float4(aa.x * ir_out * nwa.x, aa.y * ir_out * nwa.y, aa.z * ir_out * nwa.z, aa.w * ir_out * nwa.w),
            make_float4(ab.x * ir_out * nwb.x, ab.y * ir_out * nwb.y, ab.z * ir_out * nwb.z, ab.w * ir_out * nwb.w));
    }
}

void launch_block_attn_res_3q_rmsnorm(const __nv_bfloat16* const* h_block_ptrs,
                                      uint32_t num_blocks,
                                      const __nv_bfloat16* d_partial_bf16,
                                      const float* d_queries,
                                      const __nv_bfloat16* d_qw,
                                      const __nv_bfloat16* d_kw,
                                      const __nv_bfloat16* d_vw,
                                      __nv_bfloat16* d_q_out,
                                      __nv_bfloat16* d_k_out,
                                      __nv_bfloat16* d_v_out,
                                      uint32_t M,
                                      cudaStream_t stream) {
    if (M == 0u) return;
    BlockPtrList list{};
    for (uint32_t i = 0u; i < num_blocks && i < 4u; ++i) list.ptr[i] = h_block_ptrs[i];
    k_block_attn_res_3q_rmsnorm<<<M, 288, 0, stream>>>(
        list, num_blocks, d_partial_bf16, d_queries, d_qw, d_kw, d_vw, d_q_out, d_k_out, d_v_out, M);
}

/* ============================================================================
 * 3. MessageGate:
 *    - 256-bit Vectorized 288-Thread Prep
 *    - 48-SM Split-K BF16-TC Fused Prep + c.down (launch_message_gate_fused)
 *    - Coalesced M=1 Apply + SM121 Ozaki BF16-TC Apply (M=2..15 & M>=16)
 * ============================================================================ */
__global__ void __launch_bounds__(288) k_message_gate_prep(const float* __restrict__ h,
                                                           const float* __restrict__ m_in,
                                                           __nv_bfloat16* __restrict__ cat_out,
                                                           uint32_t M) {
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t off8 = tid * 8u;

    const float* hp = h + (size_t)tok * INK2_H + off8;
    const float* mp = m_in + (size_t)tok * INK2_H + off8;
    uint4 hu0, hu1, mu0, mu1;
    ld_nc_256b_u8(hp, hu0, hu1);
    ld_nc_256b_u8(mp, mu0, mu1);
    const float4 ha = make_float4(__uint_as_float(hu0.x), __uint_as_float(hu0.y),
                                  __uint_as_float(hu0.z), __uint_as_float(hu0.w));
    const float4 hb = make_float4(__uint_as_float(hu1.x), __uint_as_float(hu1.y),
                                  __uint_as_float(hu1.z), __uint_as_float(hu1.w));
    const float4 ma = make_float4(__uint_as_float(mu0.x), __uint_as_float(mu0.y),
                                  __uint_as_float(mu0.z), __uint_as_float(mu0.w));
    const float4 mb = make_float4(__uint_as_float(mu1.x), __uint_as_float(mu1.y),
                                  __uint_as_float(mu1.z), __uint_as_float(mu1.w));

    __shared__ float sm_h[9];
    __shared__ float sm_m[9];
    float sq_h = warp_sum(dot8(ha, hb, ha, hb));
    float sq_m = warp_sum(dot8(ma, mb, ma, mb));
    if ((tid & 31u) == 0u) {
        sm_h[tid >> 5] = sq_h;
        sm_m[tid >> 5] = sq_m;
    }
    __syncthreads();

    const float ir_h = rsqrtf(sum9(sm_h) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    const float ir_m = rsqrtf(sum9(sm_m) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);

    __nv_bfloat16* dst = cat_out + (size_t)tok * (2u * INK2_H) + off8;
    *(uint4*)(dst) = pack_bf16x8(
        make_float4(ha.x * ir_h, ha.y * ir_h, ha.z * ir_h, ha.w * ir_h),
        make_float4(hb.x * ir_h, hb.y * ir_h, hb.z * ir_h, hb.w * ir_h));
    *(uint4*)(dst + INK2_H) = pack_bf16x8(
        make_float4(ma.x * ir_m, ma.y * ir_m, ma.z * ir_m, ma.w * ir_m),
        make_float4(mb.x * ir_m, mb.y * ir_m, mb.z * ir_m, mb.w * ir_m));
}

void launch_message_gate_prep(const float* d_h,
                              const float* d_m,
                              __nv_bfloat16* d_cat_normed,
                              uint32_t M,
                              cudaStream_t stream) {
    if (M == 0u) return;
    k_message_gate_prep<<<M, 288, 0, stream>>>(d_h, d_m, d_cat_normed, M);
}

/* Shared L2-resident Split-K scratch for 96-CTA (4 N-tiles x 24 K-splits) c.down & fused MessageGate:
 *   partial: 4 N-tiles x 24 splits x 16 M x 16 N = 96 KiB (L2-resident, CUDA-Graph safe)
 *   ss:      4 N-tiles x 24 splits x 16 M        =  6 KiB (L2-resident, for fused RMSNorm) */
static constexpr uint32_t INK2_CTRL_SPLITK = 24u;
alignas(16) static __device__ float    g_ctrl_splitk_partial[4u * INK2_CTRL_SPLITK * 256u];
alignas(16) static __device__ float    g_ctrl_fused_ss[4u * INK2_CTRL_SPLITK * 16u];
static __device__ uint32_t             g_ctrl_splitk_cnt[4u];

/* 96-CTA (2.00 exact waves across 48 SMs!) Fused MessageGate Prep + c.down [64, 4608] for M <= 16:
 *   - Splits 0..11 process h[M, 0..2303] + W[:, 0..2303] and accumulate exact FP32 sum-of-squares(h)
 *   - Splits 12..23 process m[M, 0..2303] + W[:, 2304..4607] and accumulate exact FP32 sum-of-squares(m)
 *   - 192 threads = 1 LDG.256/thread on W + 16 floats/thread on h/m -> 6 warps x 4 BF16-TC MMAs
 *   - Last-arriving CTA merges splits deterministically and applies ir_h, ir_m -> ZERO d_cat_normed DRAM! */
__global__ void __launch_bounds__(192, 2)
k_message_gate_fused_splitk_tc(const float* __restrict__ h,
                               const float* __restrict__ m_in,
                               const __nv_bfloat16* __restrict__ w_down,
                               float* __restrict__ z_out,
                               uint32_t M) {
    __shared__ union {
        struct {
            uint4 x[16][24]; /* 6 KiB: 16 tokens x 192 BF16 (XOR-swizzled within 8-wide blocks) */
            uint4 w[16][24]; /* 6 KiB: 16 N-rows x 192 BF16 (XOR-swizzled within 8-wide blocks) */
        } kv;
        float red[6][16][16]; /* 6 KiB: 6-warp partial merge */
    } smem;
    __shared__ float    s_sq[16][12];
    __shared__ float    s_ir_h[16];
    __shared__ float    s_ir_m[16];
    __shared__ uint32_t s_is_last;

    const uint32_t nb       = blockIdx.x; /* 0..3 -> rows nb*16 .. nb*16+15 */
    const uint32_t split    = blockIdx.y; /* 0..23 -> 0..11 for h, 12..23 for m */
    const uint32_t tid      = threadIdx.x; /* 0..191 */
    const uint32_t w        = tid >> 5;    /* 0..5 */
    const uint32_t lane     = tid & 31u;
    const uint32_t row_base = nb * 16u;
    const uint32_t k_base   = split * 192u;
    const bool     is_m     = (split >= 12u);
    const uint32_t hm_kbase = (split - (is_m ? 12u : 0u)) * 192u;
    const float*   src_hm   = is_m ? m_in : h;

    const uint32_t r   = tid / 12u; /* 0..15 */
    const uint32_t c12 = tid - r * 12u; /* 0..11 -> 16 elems */
    const uint32_t sw0 = (c12 * 2u) ^ (r & 7u);
    const uint32_t sw1 = (c12 * 2u + 1u) ^ (r & 7u);

    const uint64_t pol = l2_evict_first_policy();
    uint4 wlo, whi;
    ld_evict_first_256b_u8(w_down + (size_t)(row_base + r) * (2u * INK2_H) + k_base + c12 * 16u, pol, wlo, whi);
    smem.kv.w[r][sw0] = wlo;
    smem.kv.w[r][sw1] = whi;

    if (r < M) {
        const float* xp = src_hm + (size_t)r * INK2_H + hm_kbase + c12 * 16u;
        uint4 u0, u1, u2, u3;
        ld_nc_256b_u8(xp,      u0, u1);
        ld_nc_256b_u8(xp + 8u, u2, u3);
        const float4 f0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y),
                                      __uint_as_float(u0.z), __uint_as_float(u0.w));
        const float4 f1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y),
                                      __uint_as_float(u1.z), __uint_as_float(u1.w));
        const float4 f2 = make_float4(__uint_as_float(u2.x), __uint_as_float(u2.y),
                                      __uint_as_float(u2.z), __uint_as_float(u2.w));
        const float4 f3 = make_float4(__uint_as_float(u3.x), __uint_as_float(u3.y),
                                      __uint_as_float(u3.z), __uint_as_float(u3.w));
        smem.kv.x[r][sw0] = pack_bf16x8(f0, f1);
        smem.kv.x[r][sw1] = pack_bf16x8(f2, f3);
        s_sq[r][c12]      = dot8(f0, f1, f0, f1) + dot8(f2, f3, f2, f3);
    } else {
        smem.kv.x[r][sw0] = make_uint4(0u, 0u, 0u, 0u);
        smem.kv.x[r][sw1] = make_uint4(0u, 0u, 0u, 0u);
        s_sq[r][c12]      = 0.0f;
    }
    __syncthreads();

    if (tid < M) {
        float sq_row = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 12u; ++j) sq_row += s_sq[tid][j];
        g_ctrl_fused_ss[(nb * INK2_CTRL_SPLITK + split) * 16u + tid] = sq_row;
    }

    float d0_0 = 0.f, d1_0 = 0.f, d2_0 = 0.f, d3_0 = 0.f;
    float d0_1 = 0.f, d1_1 = 0.f, d2_1 = 0.f, d3_1 = 0.f;
    const uint32_t xr = lane & 15u;
    const uint32_t wr = ((lane >> 4) << 3) + (lane & 7u);
    #pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
        const uint32_t k_step = w * 2u + ks;
        uint32_t xa0, xa1, xa2, xa3;
        const uint32_t xc = k_step * 2u + (lane >> 4);
        ldmatrix_x4(xa0, xa1, xa2, xa3, &smem.kv.x[xr][xc ^ (xr & 7u)]);

        uint32_t wb0, wb1, wb2, wb3;
        const uint32_t wc = k_step * 2u + ((lane >> 3) & 1u);
        ldmatrix_x4(wb0, wb1, wb2, wb3, &smem.kv.w[wr][wc ^ (wr & 7u)]);

        mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, xa0, xa1, xa2, xa3, wb0, wb1);
        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, xa0, xa1, xa2, xa3, wb2, wb3);
    }
    __syncthreads();

    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    smem.red[w][g][t * 2u]             = d0_0;
    smem.red[w][g][t * 2u + 1u]        = d1_0;
    smem.red[w][g + 8u][t * 2u]        = d2_0;
    smem.red[w][g + 8u][t * 2u + 1u]   = d3_0;
    smem.red[w][g][8u + t * 2u]        = d0_1;
    smem.red[w][g][8u + t * 2u + 1u]   = d1_1;
    smem.red[w][g + 8u][8u + t * 2u]   = d2_1;
    smem.red[w][g + 8u][8u + t * 2u + 1u] = d3_1;
    __syncthreads();

    const uint32_t n_out = M * 16u;
    float* part_dst = g_ctrl_splitk_partial + (size_t)(nb * INK2_CTRL_SPLITK + split) * 256u;
    for (uint32_t idx = tid; idx < n_out; idx += 192u) {
        const uint32_t mr = idx >> 4;
        const uint32_t nc = idx & 15u;
        part_dst[idx] = ((smem.red[0][mr][nc] + smem.red[1][mr][nc]) +
                         (smem.red[2][mr][nc] + smem.red[3][mr][nc])) +
                        (smem.red[4][mr][nc] + smem.red[5][mr][nc]);
    }
    __threadfence();

    if (tid == 0u) {
        const uint32_t old = atomicAdd(&g_ctrl_splitk_cnt[nb], 1u);
        s_is_last = (old == (INK2_CTRL_SPLITK - 1u)) ? 1u : 0u;
        if (old == (INK2_CTRL_SPLITK - 1u)) {
            atomicExch(&g_ctrl_splitk_cnt[nb], 0u);
        }
    }
    __syncthreads();

    if (s_is_last) {
        __threadfence();
        if (tid < M) {
            float ssh = 0.0f, ssm = 0.0f;
            #pragma unroll
            for (uint32_t s = 0u; s < 12u; ++s) {
                ssh += ld_cg_f32(&g_ctrl_fused_ss[(nb * INK2_CTRL_SPLITK + s) * 16u + tid]);
                ssm += ld_cg_f32(&g_ctrl_fused_ss[(nb * INK2_CTRL_SPLITK + 12u + s) * 16u + tid]);
            }
            s_ir_h[tid] = rsqrtf(ssh * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
            s_ir_m[tid] = rsqrtf(ssm * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < n_out; idx += 192u) {
            const uint32_t mr = idx >> 4;
            const uint32_t nc = idx & 15u;
            float dh = 0.0f, dm = 0.0f;
            #pragma unroll
            for (uint32_t s = 0u; s < 12u; ++s) {
                dh += ld_cg_f32(&g_ctrl_splitk_partial[(size_t)(nb * INK2_CTRL_SPLITK + s) * 256u + idx]);
                dm += ld_cg_f32(&g_ctrl_splitk_partial[(size_t)(nb * INK2_CTRL_SPLITK + 12u + s) * 256u + idx]);
            }
            z_out[(size_t)mr * INK2_GATE_RANK + row_base + nc] = fmaf(dh, s_ir_h[mr], dm * s_ir_m[mr]);
        }
    }
}

/* Track 12D Prefill (M > 16) Fused MessageGate Prep + c.down [64, 4608] -> z_out [M, 64]:
 *   - 1 CTA owns ALL N=64 columns for BM tokens (BM in {16, 32}) -> reads h & m ONCE from DRAM!
 *   - 256-bit coalesced loads on h, m (DRAM) and w_down (576 KB, 100% L2-resident!)
 *   - Warp-local 8-lane qw_sum for exact FP32 RMSNorm (ZERO inter-warp SMEM reduction!),
 *     HMMA.16816 BF16-TC accumulation, direct float2 stores to z_out (ZERO d_cat_normed DRAM!). */
template <uint32_t BM>
__global__ void __launch_bounds__((BM == 32u) ? 256 : 128, (BM == 32u) ? 2 : 4)
k_message_gate_prep_down_prefill_tc(const float* __restrict__ h,
                                    const float* __restrict__ m_in,
                                    const __nv_bfloat16* __restrict__ w_down,
                                    float* __restrict__ z_out,
                                    uint32_t M) {
    constexpr uint32_t M_WARPS  = BM / 16u;
    constexpr uint32_t NWARPS   = M_WARPS * 4u;
    constexpr uint32_t NTHREADS = NWARPS * 32u;

    __shared__ uint4 s_xhi[BM][8];
    __shared__ uint4 s_xlo[BM][8];
    __shared__ uint4 s_w[64][8];
    __shared__ float s_ir[BM];

    const uint32_t m_base = blockIdx.x * BM;
    if (m_base >= M) return;
    const uint32_t bm   = (m_base + BM <= M) ? BM : (M - m_base);
    const uint32_t tid  = threadIdx.x;
    const uint32_t w    = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = w >> 2;  /* 0 .. M_WARPS-1 */
    const uint32_t wn   = w & 3u;  /* 0..3 -> 16 output cols each */

    /* Exactly 1 ld_nc_256b_u8 (8 floats) per thread for s_x[BM][64] */
    const uint32_t mr   = tid >> 3; /* 0..BM-1 */
    const uint32_t c8   = tid & 7u; /* 0..7 -> 8 floats */
    const uint32_t sw_x = c8 ^ (mr & 7u);

    const uint32_t xr = wm * 16u + (lane & 15u);
    const uint32_t wr = wn * 16u + ((lane >> 4) << 3) + (lane & 7u);
    const uint32_t g  = lane >> 2;
    const uint32_t t  = lane & 3u;
    const uint32_t out_r0 = wm * 16u + g;
    const uint32_t out_r1 = out_r0 + 8u;

    float acc0_0 = 0.f, acc1_0 = 0.f, acc2_0 = 0.f, acc3_0 = 0.f;
    float acc0_1 = 0.f, acc1_1 = 0.f, acc2_1 = 0.f, acc3_1 = 0.f;

    #pragma unroll 1
    for (uint32_t half_idx = 0u; half_idx < 2u; ++half_idx) {
        const float* src_hm    = (half_idx == 0u) ? h : m_in;
        const uint32_t w_k_off = half_idx * INK2_H;

        float d0_0 = 0.f, d1_0 = 0.f, d2_0 = 0.f, d3_0 = 0.f;
        float d0_1 = 0.f, d1_1 = 0.f, d2_1 = 0.f, d3_1 = 0.f;
        float my_sq = 0.0f;

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < (INK2_H / 64u); ++kt) {
            const uint32_t hm_k = kt * 64u;
            /* Cooperative 256-bit load of w_down[64, 64] from L2 */
            #pragma unroll
            for (uint32_t idx = tid; idx < 256u; idx += NTHREADS) {
                const uint32_t nr  = idx >> 2; /* 0..63 */
                const uint32_t c16 = idx & 3u; /* 0..3 -> 16 BF16 */
                const uint32_t sw0 = (c16 * 2u) ^ (nr & 7u);
                const uint32_t sw1 = (c16 * 2u + 1u) ^ (nr & 7u);
                uint4 wlo, whi;
                ld_nc_256b_u8(w_down + (size_t)nr * (2u * INK2_H) + w_k_off + hm_k + c16 * 16u, wlo, whi);
                s_w[nr][sw0] = wlo;
                s_w[nr][sw1] = whi;
            }

            /* Cooperative 256-bit load of src_hm[BM, 64] FP32 -> Ozaki (hi, lo) BF16 + running sum-of-squares */
            if (mr < bm) {
                const float* xp = src_hm + (size_t)(m_base + mr) * INK2_H + hm_k + c8 * 8u;
                uint4 u0, u1;
                ld_nc_256b_u8(xp, u0, u1);
                const float4 f0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y),
                                              __uint_as_float(u0.z), __uint_as_float(u0.w));
                const float4 f1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y),
                                              __uint_as_float(u1.z), __uint_as_float(u1.w));
                uint2 h0, l0, h1, l1;
                float4_to_bf16x4_hilo(f0, h0, l0);
                float4_to_bf16x4_hilo(f1, h1, l1);
                s_xhi[mr][sw_x] = make_uint4(h0.x, h0.y, h1.x, h1.y);
                s_xlo[mr][sw_x] = make_uint4(l0.x, l0.y, l1.x, l1.y);
                my_sq += dot8(f0, f1, f0, f1);
            } else {
                s_xhi[mr][sw_x] = make_uint4(0u, 0u, 0u, 0u);
                s_xlo[mr][sw_x] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t k_step = 0u; k_step < 4u; ++k_step) {
                uint32_t wb0, wb1, wb2, wb3;
                const uint32_t wc = k_step * 2u + ((lane >> 3) & 1u);
                ldmatrix_x4(wb0, wb1, wb2, wb3, &s_w[wr][wc ^ (wr & 7u)]);

                uint32_t xa0, xa1, xa2, xa3;
                const uint32_t xc = k_step * 2u + (lane >> 4);
                ldmatrix_x4(xa0, xa1, xa2, xa3, &s_xhi[xr][xc ^ (xr & 7u)]);
                mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, xa0, xa1, xa2, xa3, wb0, wb1);
                mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, xa0, xa1, xa2, xa3, wb2, wb3);

                ldmatrix_x4(xa0, xa1, xa2, xa3, &s_xlo[xr][xc ^ (xr & 7u)]);
                mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, xa0, xa1, xa2, xa3, wb0, wb1);
                mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, xa0, xa1, xa2, xa3, wb2, wb3);
            }
            __syncthreads();
        }

        /* 8 consecutive lanes in the same warp own row mr -> single qw_sum! */
        const float row_sq = qw_sum(my_sq);
        if (c8 == 0u && mr < bm) {
            s_ir[mr] = rsqrtf(row_sq * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
        }
        __syncthreads();

        const float ir0 = (out_r0 < bm) ? s_ir[out_r0] : 0.0f;
        const float ir1 = (out_r1 < bm) ? s_ir[out_r1] : 0.0f;
        if (half_idx == 0u) {
            acc0_0 = d0_0 * ir0; acc1_0 = d1_0 * ir0;
            acc2_0 = d2_0 * ir1; acc3_0 = d3_0 * ir1;
            acc0_1 = d0_1 * ir0; acc1_1 = d1_1 * ir0;
            acc2_1 = d2_1 * ir1; acc3_1 = d3_1 * ir1;
            __syncthreads();
        } else {
            const uint32_t col0 = wn * 16u + t * 2u;
            const uint32_t col1 = col0 + 8u;
            if (out_r0 < bm) {
                float* dst = z_out + (size_t)(m_base + out_r0) * INK2_GATE_RANK;
                *(float2*)(dst + col0) = make_float2(fmaf(d0_0, ir0, acc0_0), fmaf(d1_0, ir0, acc1_0));
                *(float2*)(dst + col1) = make_float2(fmaf(d0_1, ir0, acc0_1), fmaf(d1_1, ir0, acc1_1));
            }
            if (out_r1 < bm) {
                float* dst = z_out + (size_t)(m_base + out_r1) * INK2_GATE_RANK;
                *(float2*)(dst + col0) = make_float2(fmaf(d2_0, ir1, acc2_0), fmaf(d3_0, ir1, acc3_0));
                *(float2*)(dst + col1) = make_float2(fmaf(d2_1, ir1, acc2_1), fmaf(d3_1, ir1, acc3_1));
            }
        }
    }
}

void launch_message_gate_prep_down_prefill(const float* d_h,
                                           const float* d_m,
                                           const __nv_bfloat16* d_w_down,
                                           float* d_z,
                                           uint32_t M,
                                           cudaStream_t stream) {
    if (M == 0u) return;
    if (M <= 16u) {
        dim3 grid(4u, INK2_CTRL_SPLITK);
        k_message_gate_fused_splitk_tc<<<grid, 192, 0, stream>>>(d_h, d_m, d_w_down, d_z, M);
    } else if (M <= 1536u) {
        k_message_gate_prep_down_prefill_tc<16u><<<(M + 15u) / 16u, 128, 0, stream>>>(
            d_h, d_m, d_w_down, d_z, M);
    } else {
        k_message_gate_prep_down_prefill_tc<32u><<<(M + 31u) / 32u, 256, 0, stream>>>(
            d_h, d_m, d_w_down, d_z, M);
    }
}

void launch_message_gate_fused(const float* d_h,
                               const float* d_m,
                               const __nv_bfloat16* d_w_down,
                               float* d_z,
                               uint32_t M,
                               cudaStream_t stream) {
    launch_message_gate_prep_down_prefill(d_h, d_m, d_w_down, d_z, M, stream);
}

/* M==1 fast path: 4 threads per row, 256-bit coalesced loads -> 16 rows/CTA, 144 CTAs = 3x48 SMs.
 * Reads z[0..63] (256B = 2 cache lines) directly via __ldg -> ZERO SMEM, ZERO __syncthreads()! */
__global__ void __launch_bounds__(64) k_message_gate_apply_m1(const float* __restrict__ h,
                                                              const float* __restrict__ m_in,
                                                              const float* __restrict__ z,
                                                              const __nv_bfloat16* __restrict__ w_forget,
                                                              const __nv_bfloat16* __restrict__ w_gain,
                                                              float* __restrict__ out) {
    const uint32_t tid = threadIdx.x;
    const uint32_t row = blockIdx.x * 16u + (tid >> 2);
    const uint32_t g4  = tid & 3u;
    const uint32_t k0  = g4 * 16u;

    const uint64_t pol = l2_evict_first_policy();
    uint4 fa, fb, ga, gb;
    ld_evict_first_256b_u8(w_forget + (size_t)row * INK2_GATE_RANK + k0, pol, fa, fb);
    ld_evict_first_256b_u8(w_gain   + (size_t)row * INK2_GATE_RANK + k0, pol, ga, gb);

    const float4 z0 = __ldg((const float4*)(z + k0));
    const float4 z1 = __ldg((const float4*)(z + k0 + 4u));
    const float4 z2 = __ldg((const float4*)(z + k0 + 8u));
    const float4 z3 = __ldg((const float4*)(z + k0 + 12u));

    float df = bf16_oct_dot(fa, z0, z1) + bf16_oct_dot(fb, z2, z3);
    float dg = bf16_oct_dot(ga, z0, z1) + bf16_oct_dot(gb, z2, z3);

    const uint32_t gmask = 0xfu << ((tid & 28u));
    df += __shfl_xor_sync(gmask, df, 2);
    df += __shfl_xor_sync(gmask, df, 1);
    dg += __shfl_xor_sync(gmask, dg, 2);
    dg += __shfl_xor_sync(gmask, dg, 1);

    if (g4 == 0u) {
        const float fg = tanhf(df);
        const float mg = tanhf(dg);
        out[row] = (1.0f - fg) * h[row] + mg * m_in[row];
    }
}

/* Small-batch (2 <= M <= 15) SM121 Ozaki BF16-TC MessageGate Apply:
 *   - 144 CTAs (3.00 exact waves across 48 SMs, 16 hidden dims/CTA) x 64 threads (2 warps)
 *   - 1 LDG.256/thread on w_forget & w_gain; Warp 0 computes df, Warp 1 computes dg in parallel
 *   - Coalesced float2 loads/stores on h, m_in, out; FP32-exact Ozaki (z_hi + z_lo) parity! */
__global__ void __launch_bounds__(64, 4)
k_message_gate_apply_tc_small(const float* __restrict__ h,
                              const float* __restrict__ m_in,
                              const float* __restrict__ z,
                              const __nv_bfloat16* __restrict__ w_forget,
                              const __nv_bfloat16* __restrict__ w_gain,
                              float* __restrict__ out,
                              uint32_t M) {
    __shared__ uint4 s_zhi[16][8];
    __shared__ uint4 s_zlo[16][8];
    __shared__ uint4 s_wf[16][8];
    __shared__ uint4 s_wg[16][8];
    __shared__ float s_dg[16][16];

    const uint32_t n_base = blockIdx.x * 16u;
    const uint32_t tid    = threadIdx.x; /* 0..63 */
    const uint32_t w      = tid >> 5;    /* 0 or 1 */
    const uint32_t lane   = tid & 31u;

    const uint32_t wr  = tid >> 2; /* 0..15 */
    const uint32_t g4  = tid & 3u; /* 0..3 -> 16 BF16 */
    const uint32_t sw0 = (g4 * 2u) ^ (wr & 7u);
    const uint32_t sw1 = (g4 * 2u + 1u) ^ (wr & 7u);
    const uint64_t pol = l2_evict_first_policy();
    uint4 fa, fb, ga, gb;
    ld_evict_first_256b_u8(w_forget + (size_t)(n_base + wr) * INK2_GATE_RANK + g4 * 16u, pol, fa, fb);
    ld_evict_first_256b_u8(w_gain   + (size_t)(n_base + wr) * INK2_GATE_RANK + g4 * 16u, pol, ga, gb);
    s_wf[wr][sw0] = fa; s_wf[wr][sw1] = fb;
    s_wg[wr][sw0] = ga; s_wg[wr][sw1] = gb;

    for (uint32_t idx = tid; idx < 128u; idx += 64u) {
        const uint32_t mr = idx >> 3; /* 0..15 */
        const uint32_t c8 = idx & 7u; /* 0..7 -> 8 floats */
        const uint32_t sw = c8 ^ (mr & 7u);
        if (mr < M) {
            const float* zp = z + (size_t)mr * INK2_GATE_RANK + c8 * 8u;
            const float4 f0 = __ldg((const float4*)(zp));
            const float4 f1 = __ldg((const float4*)(zp + 4u));
            uint2 h0, l0, h1, l1;
            float4_to_bf16x4_hilo(f0, h0, l0);
            float4_to_bf16x4_hilo(f1, h1, l1);
            s_zhi[mr][sw] = make_uint4(h0.x, h0.y, h1.x, h1.y);
            s_zlo[mr][sw] = make_uint4(l0.x, l0.y, l1.x, l1.y);
        } else {
            s_zhi[mr][sw] = make_uint4(0u, 0u, 0u, 0u);
            s_zlo[mr][sw] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    float d0_0 = 0.f, d1_0 = 0.f, d2_0 = 0.f, d3_0 = 0.f;
    float d0_1 = 0.f, d1_1 = 0.f, d2_1 = 0.f, d3_1 = 0.f;
    const uint32_t zr_ld = lane & 15u;
    const uint32_t wr_ld = ((lane >> 4) << 3) + (lane & 7u);
    const uint4 (*s_w)[8] = (w == 0u) ? s_wf : s_wg;

    #pragma unroll
    for (uint32_t k_step = 0u; k_step < 4u; ++k_step) {
        uint32_t zh0, zh1, zh2, zh3, zl0, zl1, zl2, zl3;
        const uint32_t zc = k_step * 2u + (lane >> 4);
        ldmatrix_x4(zh0, zh1, zh2, zh3, &s_zhi[zr_ld][zc ^ (zr_ld & 7u)]);
        ldmatrix_x4(zl0, zl1, zl2, zl3, &s_zlo[zr_ld][zc ^ (zr_ld & 7u)]);

        uint32_t wb0, wb1, wb2, wb3;
        const uint32_t wc = k_step * 2u + ((lane >> 3) & 1u);
        ldmatrix_x4(wb0, wb1, wb2, wb3, &s_w[wr_ld][wc ^ (wr_ld & 7u)]);

        mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, zh0, zh1, zh2, zh3, wb0, wb1);
        mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, zl0, zl1, zl2, zl3, wb0, wb1);
        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, zh0, zh1, zh2, zh3, wb2, wb3);
        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, zl0, zl1, zl2, zl3, wb2, wb3);
    }

    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    if (w == 1u) {
        *(float2*)(&s_dg[g][t * 2u])          = make_float2(d0_0, d1_0);
        *(float2*)(&s_dg[g + 8u][t * 2u])     = make_float2(d2_0, d3_0);
        *(float2*)(&s_dg[g][8u + t * 2u])     = make_float2(d0_1, d1_1);
        *(float2*)(&s_dg[g + 8u][8u + t * 2u]) = make_float2(d2_1, d3_1);
    }
    __syncthreads();

    if (w == 0u) {
        if (g < M) {
            const size_t off0 = (size_t)g * INK2_H + n_base + t * 2u;
            const float2 dg0  = *(const float2*)(&s_dg[g][t * 2u]);
            const float2 h0   = *(const float2*)(h + off0);
            const float2 m0   = *(const float2*)(m_in + off0);
            *(float2*)(out + off0) = make_float2(
                (1.0f - tanhf(d0_0)) * h0.x + tanhf(dg0.x) * m0.x,
                (1.0f - tanhf(d1_0)) * h0.y + tanhf(dg0.y) * m0.y);

            const size_t off1 = off0 + 8u;
            const float2 dg1  = *(const float2*)(&s_dg[g][8u + t * 2u]);
            const float2 h1   = *(const float2*)(h + off1);
            const float2 m1   = *(const float2*)(m_in + off1);
            *(float2*)(out + off1) = make_float2(
                (1.0f - tanhf(d0_1)) * h1.x + tanhf(dg1.x) * m1.x,
                (1.0f - tanhf(d1_1)) * h1.y + tanhf(dg1.y) * m1.y);
        }
        if (g + 8u < M) {
            const size_t off0 = (size_t)(g + 8u) * INK2_H + n_base + t * 2u;
            const float2 dg0  = *(const float2*)(&s_dg[g + 8u][t * 2u]);
            const float2 h0   = *(const float2*)(h + off0);
            const float2 m0   = *(const float2*)(m_in + off0);
            *(float2*)(out + off0) = make_float2(
                (1.0f - tanhf(d2_0)) * h0.x + tanhf(dg0.x) * m0.x,
                (1.0f - tanhf(d3_0)) * h0.y + tanhf(dg0.y) * m0.y);

            const size_t off1 = off0 + 8u;
            const float2 dg1  = *(const float2*)(&s_dg[g + 8u][8u + t * 2u]);
            const float2 h1   = *(const float2*)(h + off1);
            const float2 m1   = *(const float2*)(m_in + off1);
            *(float2*)(out + off1) = make_float2(
                (1.0f - tanhf(d2_1)) * h1.x + tanhf(dg1.x) * m1.x,
                (1.0f - tanhf(d3_1)) * h1.y + tanhf(dg1.y) * m1.y);
        }
    }
}

/* Prefill (M >= 16) SM121 Ozaki BF16-TC MessageGate Apply:
 *   - BM in {32, 64}, BN = 64 -> 36 N-tiles x ceil(M/BM) M-tiles (M=1024 -> 576 CTAs = 12.00 waves!)
 *   - NWARPS = (BM / 16) * 2 (each warp computes 16 tokens x 32 hidden dims = 4 N-tiles of 8!)
 *   - L2-cached w_forget & w_gain (589 KB total stays 100% L2-resident across all M-tiles!)
 *   - Coalesced float2 loads/stores on h, m_in, out; STACK:0 LOCAL:0, FP32-exact Ozaki parity! */
template <uint32_t BM>
__global__ void __launch_bounds__((BM == 64u) ? 256 : 128, (BM == 64u) ? 3 : 4)
k_message_gate_apply_tc(const float* __restrict__ h,
                        const float* __restrict__ m_in,
                        const float* __restrict__ z,
                        const __nv_bfloat16* __restrict__ w_forget,
                        const __nv_bfloat16* __restrict__ w_gain,
                        float* __restrict__ out,
                        uint32_t M) {
    constexpr uint32_t M_WARPS  = BM / 16u;
    constexpr uint32_t NWARPS   = M_WARPS * 2u;
    constexpr uint32_t NTHREADS = NWARPS * 32u;

    __shared__ uint4 s_zhi[BM][8];
    __shared__ uint4 s_zlo[BM][8];
    __shared__ uint4 s_wf[64][8];
    __shared__ uint4 s_wg[64][8];

    const uint32_t n_base = blockIdx.x * 64u;
    const uint32_t m_base = blockIdx.y * BM;
    if (m_base >= M) return;
    const uint32_t bm   = (m_base + BM <= M) ? BM : (M - m_base);
    const uint32_t tid  = threadIdx.x;
    const uint32_t w    = tid >> 5;
    const uint32_t lane = tid & 31u;

    /* Cooperative L2-cached load of w_forget[64, 64] and w_gain[64, 64] */
    for (uint32_t idx = tid; idx < 512u; idx += NTHREADS) {
        const uint32_t nr = idx >> 3; /* 0..63 */
        const uint32_t c8 = idx & 7u; /* 0..7 -> 8 BF16 */
        const uint32_t sw = c8 ^ (nr & 7u);
        const size_t off  = (size_t)(n_base + nr) * INK2_GATE_RANK + c8 * 8u;
        s_wf[nr][sw] = *(const uint4*)(w_forget + off);
        s_wg[nr][sw] = *(const uint4*)(w_gain   + off);
    }

    /* Cooperative load of z[BM, 64] FP32 -> Ozaki (hi, lo) BF16 */
    for (uint32_t idx = tid; idx < BM * 8u; idx += NTHREADS) {
        const uint32_t mr = idx >> 3;
        const uint32_t c8 = idx & 7u;
        const uint32_t sw = c8 ^ (mr & 7u);
        if (mr < bm) {
            const float* zp = z + (size_t)(m_base + mr) * INK2_GATE_RANK + c8 * 8u;
            const float4 f0 = *(const float4*)(zp);
            const float4 f1 = *(const float4*)(zp + 4u);
            uint2 h0, l0, h1, l1;
            float4_to_bf16x4_hilo(f0, h0, l0);
            float4_to_bf16x4_hilo(f1, h1, l1);
            s_zhi[mr][sw] = make_uint4(h0.x, h0.y, h1.x, h1.y);
            s_zlo[mr][sw] = make_uint4(l0.x, l0.y, l1.x, l1.y);
        } else {
            s_zhi[mr][sw] = make_uint4(0u, 0u, 0u, 0u);
            s_zlo[mr][sw] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const uint32_t wm = w >> 1; /* 0..M_WARPS-1 */
    const uint32_t wn = w & 1u; /* 0 or 1 -> 32 hidden cols */

    float df0[4], df1[4], df2[4], df3[4];
    float dg0[4], dg1[4], dg2[4], dg3[4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        df0[nt] = 0.f; df1[nt] = 0.f; df2[nt] = 0.f; df3[nt] = 0.f;
        dg0[nt] = 0.f; dg1[nt] = 0.f; dg2[nt] = 0.f; dg3[nt] = 0.f;
    }

    const uint32_t zr_ld = wm * 16u + (lane & 15u);
    #pragma unroll
    for (uint32_t k_step = 0u; k_step < 4u; ++k_step) {
        uint32_t zh0, zh1, zh2, zh3, zl0, zl1, zl2, zl3;
        const uint32_t zc = k_step * 2u + (lane >> 4);
        ldmatrix_x4(zh0, zh1, zh2, zh3, &s_zhi[zr_ld][zc ^ (zr_ld & 7u)]);
        ldmatrix_x4(zl0, zl1, zl2, zl3, &s_zlo[zr_ld][zc ^ (zr_ld & 7u)]);

        const uint32_t wc = k_step * 2u + ((lane >> 3) & 1u);
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t nr_ld = wn * 32u + p * 16u + ((lane >> 4) << 3) + (lane & 7u);
            uint32_t fb0, fb1, fb2, fb3, gb0, gb1, gb2, gb3;
            ldmatrix_x4(fb0, fb1, fb2, fb3, &s_wf[nr_ld][wc ^ (nr_ld & 7u)]);
            mma_m16n8k16_bf16_f32(df0[p * 2u],      df1[p * 2u],      df2[p * 2u],      df3[p * 2u],      zh0, zh1, zh2, zh3, fb0, fb1);
            mma_m16n8k16_bf16_f32(df0[p * 2u],      df1[p * 2u],      df2[p * 2u],      df3[p * 2u],      zl0, zl1, zl2, zl3, fb0, fb1);
            mma_m16n8k16_bf16_f32(df0[p * 2u + 1u], df1[p * 2u + 1u], df2[p * 2u + 1u], df3[p * 2u + 1u], zh0, zh1, zh2, zh3, fb2, fb3);
            mma_m16n8k16_bf16_f32(df0[p * 2u + 1u], df1[p * 2u + 1u], df2[p * 2u + 1u], df3[p * 2u + 1u], zl0, zl1, zl2, zl3, fb2, fb3);

            ldmatrix_x4(gb0, gb1, gb2, gb3, &s_wg[nr_ld][wc ^ (nr_ld & 7u)]);
            mma_m16n8k16_bf16_f32(dg0[p * 2u],      dg1[p * 2u],      dg2[p * 2u],      dg3[p * 2u],      zh0, zh1, zh2, zh3, gb0, gb1);
            mma_m16n8k16_bf16_f32(dg0[p * 2u],      dg1[p * 2u],      dg2[p * 2u],      dg3[p * 2u],      zl0, zl1, zl2, zl3, gb0, gb1);
            mma_m16n8k16_bf16_f32(dg0[p * 2u + 1u], dg1[p * 2u + 1u], dg2[p * 2u + 1u], dg3[p * 2u + 1u], zh0, zh1, zh2, zh3, gb2, gb3);
            mma_m16n8k16_bf16_f32(dg0[p * 2u + 1u], dg1[p * 2u + 1u], dg2[p * 2u + 1u], dg3[p * 2u + 1u], zl0, zl1, zl2, zl3, gb2, gb3);
        }
    }

    const uint32_t g   = lane >> 2;
    const uint32_t t   = lane & 3u;
    const uint32_t mr0 = wm * 16u + g;
    const uint32_t mr1 = mr0 + 8u;
    const uint32_t col_base = n_base + wn * 32u + t * 2u;

    if (mr0 < bm) {
        const size_t row_off = (size_t)(m_base + mr0) * INK2_H + col_base;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const size_t off = row_off + nt * 8u;
            const float2 hv  = *(const float2*)(h    + off);
            const float2 mv  = *(const float2*)(m_in + off);
            *(float2*)(out + off) = make_float2(
                (1.0f - tanhf(df0[nt])) * hv.x + tanhf(dg0[nt]) * mv.x,
                (1.0f - tanhf(df1[nt])) * hv.y + tanhf(dg1[nt]) * mv.y);
        }
    }
    if (mr1 < bm) {
        const size_t row_off = (size_t)(m_base + mr1) * INK2_H + col_base;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const size_t off = row_off + nt * 8u;
            const float2 hv  = *(const float2*)(h    + off);
            const float2 mv  = *(const float2*)(m_in + off);
            *(float2*)(out + off) = make_float2(
                (1.0f - tanhf(df2[nt])) * hv.x + tanhf(dg2[nt]) * mv.x,
                (1.0f - tanhf(df3[nt])) * hv.y + tanhf(dg3[nt]) * mv.y);
        }
    }
}

void launch_message_gate_apply(const float* d_h,
                               const float* d_m,
                               const float* d_z,
                               const __nv_bfloat16* d_w_forget,
                               const __nv_bfloat16* d_w_gain,
                               float* d_out,
                               uint32_t M,
                               cudaStream_t stream) {
    if (M == 0u) return;
    if (M == 1u) {
        constexpr uint32_t n_ctas_x = INK2_H / 16u; /* 144 = 3 * 48 SMs */
        k_message_gate_apply_m1<<<n_ctas_x, 64, 0, stream>>>(
            d_h, d_m, d_z, d_w_forget, d_w_gain, d_out);
    } else if (M < 16u) {
        constexpr uint32_t n_ctas_x = INK2_H / 16u; /* 144 = 3 * 48 SMs */
        k_message_gate_apply_tc_small<<<n_ctas_x, 64, 0, stream>>>(
            d_h, d_m, d_z, d_w_forget, d_w_gain, d_out, M);
    } else if (M <= 64u) {
        dim3 grid(INK2_H / 64u, (M + 31u) / 32u);
        k_message_gate_apply_tc<32u><<<grid, 128, 0, stream>>>(
            d_h, d_m, d_z, d_w_forget, d_w_gain, d_out, M);
    } else {
        dim3 grid(INK2_H / 64u, (M + 63u) / 64u);
        k_message_gate_apply_tc<64u><<<grid, 256, 0, stream>>>(
            d_h, d_m, d_z, d_w_forget, d_w_gain, d_out, M);
    }
}

/* Track 12D Fused MessageGate Apply + Exact FP32 RMSNorm -> out_bf16 [M, H]:
 *   - 1 CTA owns BM=16 tokens across ALL H=2304 channels (16 warps = 512 threads, 18 steps x 128 cols = 2304!)
 *   - 16 warps = 4 warps/sub-partition exact -> 128 regs/thread budget -> 100% STACK:0 LOCAL:0!
 *   - Ozaki 2-term BF16-TC (z_hi + z_lo) for exact FP32 forget/gain dot products
 *   - Holds exact FP32 y in registers across all 18 steps -> reduces sum_sq in CTA -> writes out_bf16
 *   - Eliminates 100% of FP32 d_gate_out DRAM write + read (-14.5 GB/8K prefill!), STACK:0 LOCAL:0! */
__global__ void __launch_bounds__(512, 1)
k_message_gate_apply_rmsnorm_tc(const float* __restrict__ h,
                                const float* __restrict__ m_in,
                                const float* __restrict__ z,
                                const __nv_bfloat16* __restrict__ w_forget,
                                const __nv_bfloat16* __restrict__ w_gain,
                                const __nv_bfloat16* __restrict__ rms_w,
                                __nv_bfloat16* __restrict__ out_bf16,
                                uint32_t M) {
    extern __shared__ float s_y_tail[]; /* [6][16][128] = 48 KiB dynamic SMEM for nt=12..17 */
    __shared__ uint4 s_zhi[16][8];
    __shared__ uint4 s_zlo[16][8];
    __shared__ uint4 s_wf[128][8];
    __shared__ uint4 s_wg[128][8];
    __shared__ float s_sq[16][16];
    __shared__ float s_ir[16];

    const uint32_t m_base = blockIdx.x * 16u;
    if (m_base >= M) return;
    const uint32_t bm   = (m_base + 16u <= M) ? 16u : (M - m_base);
    const uint32_t tid  = threadIdx.x; /* 0..511 */
    const uint32_t w    = tid >> 5;    /* 0..15 */
    const uint32_t lane = tid & 31u;

    /* Cooperative load of z[16, 64] FP32 -> Ozaki (hi, lo) BF16 (first 128 threads, 1 load each) */
    if (tid < 128u) {
        const uint32_t mr = tid >> 3; /* 0..15 */
        const uint32_t c8 = tid & 7u; /* 0..7 -> 8 floats */
        const uint32_t sw = c8 ^ (mr & 7u);
        if (mr < bm) {
            const float* zp = z + (size_t)(m_base + mr) * INK2_GATE_RANK + c8 * 8u;
            const float4 f0 = *(const float4*)(zp);
            const float4 f1 = *(const float4*)(zp + 4u);
            uint2 h0, l0, h1, l1;
            float4_to_bf16x4_hilo(f0, h0, l0);
            float4_to_bf16x4_hilo(f1, h1, l1);
            s_zhi[mr][sw] = make_uint4(h0.x, h0.y, h1.x, h1.y);
            s_zlo[mr][sw] = make_uint4(l0.x, l0.y, l1.x, l1.y);
        } else {
            s_zhi[mr][sw] = make_uint4(0u, 0u, 0u, 0u);
            s_zlo[mr][sw] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const uint32_t wr_cp  = tid >> 2; /* 0..127 */
    const uint32_t g4_cp  = tid & 3u; /* 0..3 -> 16 BF16 */
    const uint32_t sw0_cp = (g4_cp * 2u) ^ (wr_cp & 7u);
    const uint32_t sw1_cp = (g4_cp * 2u + 1u) ^ (wr_cp & 7u);

    const uint32_t zr_ld = lane & 15u;
    const uint32_t nr_ld = w * 8u + (lane & 7u);
    const uint32_t g     = lane >> 2; /* 0..7 */
    const uint32_t t     = lane & 3u; /* 0..3 */
    const uint32_t mr0   = g;
    const uint32_t mr1   = g + 8u;

    float y0[12], y1[12], y2[12], y3[12];
    float sq0 = 0.0f, sq1 = 0.0f;

    #pragma unroll
    for (uint32_t nt = 0u; nt < 18u; ++nt) {
        const uint32_t n_base = nt * 128u;
        const size_t w_off = (size_t)(n_base + wr_cp) * INK2_GATE_RANK + g4_cp * 16u;
        {
            uint4 wa, wb;
            ld_nc_256b_u8(w_forget + w_off, wa, wb);
            s_wf[wr_cp][sw0_cp] = wa; s_wf[wr_cp][sw1_cp] = wb;
            ld_nc_256b_u8(w_gain   + w_off, wa, wb);
            s_wg[wr_cp][sw0_cp] = wa; s_wg[wr_cp][sw1_cp] = wb;
        }
        __syncthreads();

        float df0 = 0.f, df1 = 0.f, df2 = 0.f, df3 = 0.f;
        float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;
        #pragma unroll
        for (uint32_t k_step = 0u; k_step < 4u; ++k_step) {
            const uint32_t zc = k_step * 2u + (lane >> 4);
            const uint32_t wc = k_step * 2u + ((lane >> 3) & 1u);
            uint32_t fb0, fb1, gb0, gb1;
            ldmatrix_x2(fb0, fb1, &s_wf[nr_ld][wc ^ (lane & 7u)]);
            ldmatrix_x2(gb0, gb1, &s_wg[nr_ld][wc ^ (lane & 7u)]);

            uint32_t za0, za1, za2, za3;
            ldmatrix_x4(za0, za1, za2, za3, &s_zhi[zr_ld][zc ^ (zr_ld & 7u)]);
            mma_m16n8k16_bf16_f32(df0, df1, df2, df3, za0, za1, za2, za3, fb0, fb1);
            mma_m16n8k16_bf16_f32(dg0, dg1, dg2, dg3, za0, za1, za2, za3, gb0, gb1);

            ldmatrix_x4(za0, za1, za2, za3, &s_zlo[zr_ld][zc ^ (zr_ld & 7u)]);
            mma_m16n8k16_bf16_f32(df0, df1, df2, df3, za0, za1, za2, za3, fb0, fb1);
            mma_m16n8k16_bf16_f32(dg0, dg1, dg2, dg3, za0, za1, za2, za3, gb0, gb1);
        }

        const uint32_t col = n_base + w * 8u + t * 2u;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (mr0 < bm) {
            const size_t off0 = (size_t)(m_base + mr0) * INK2_H + col;
            const float2 hv   = *(const float2*)(h    + off0);
            const float2 mv   = *(const float2*)(m_in + off0);
            v0 = (1.0f - tanhf(df0)) * hv.x + tanhf(dg0) * mv.x;
            v1 = (1.0f - tanhf(df1)) * hv.y + tanhf(dg1) * mv.y;
            sq0 = fmaf(v0, v0, fmaf(v1, v1, sq0));
        }
        if (mr1 < bm) {
            const size_t off1 = (size_t)(m_base + mr1) * INK2_H + col;
            const float2 hv   = *(const float2*)(h    + off1);
            const float2 mv   = *(const float2*)(m_in + off1);
            v2 = (1.0f - tanhf(df2)) * hv.x + tanhf(dg2) * mv.x;
            v3 = (1.0f - tanhf(df3)) * hv.y + tanhf(dg3) * mv.y;
            sq1 = fmaf(v2, v2, fmaf(v3, v3, sq1));
        }
        if (nt < 12u) {
            y0[nt] = v0; y1[nt] = v1; y2[nt] = v2; y3[nt] = v3;
        } else {
            const uint32_t st = nt - 12u;
            float* dst_y = s_y_tail + (size_t)st * (16u * 128u);
            *(float2*)(dst_y + mr0 * 128u + w * 8u + t * 2u) = make_float2(v0, v1);
            *(float2*)(dst_y + mr1 * 128u + w * 8u + t * 2u) = make_float2(v2, v3);
        }
        if (nt < 17u) __syncthreads();
    }

    sq0 = quad_sum(sq0);
    sq1 = quad_sum(sq1);
    if (t == 0u) {
        s_sq[mr0][w] = sq0;
        s_sq[mr1][w] = sq1;
    }
    __syncthreads();

    if (tid < bm) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) tot += s_sq[tid][j];
        s_ir[tid] = rsqrtf(tot * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    }
    __syncthreads();

    const float ir0 = (mr0 < bm) ? s_ir[mr0] : 0.0f;
    const float ir1 = (mr1 < bm) ? s_ir[mr1] : 0.0f;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 12u; ++nt) {
        const uint32_t col    = nt * 128u + w * 8u + t * 2u;
        const uint32_t rw_raw = __ldg((const uint32_t*)(rms_w + col));
        const float rw0       = bf16x2_lo_f32(rw_raw);
        const float rw1       = bf16x2_hi_f32(rw_raw);
        if (mr0 < bm) {
            *(uint32_t*)(out_bf16 + (size_t)(m_base + mr0) * INK2_H + col) =
                pack_bf16x2_rn(y0[nt] * ir0 * rw0, y1[nt] * ir0 * rw1);
        }
        if (mr1 < bm) {
            *(uint32_t*)(out_bf16 + (size_t)(m_base + mr1) * INK2_H + col) =
                pack_bf16x2_rn(y2[nt] * ir1 * rw0, y3[nt] * ir1 * rw1);
        }
    }
    #pragma unroll
    for (uint32_t st = 0u; st < 6u; ++st) {
        const uint32_t col    = (12u + st) * 128u + w * 8u + t * 2u;
        const uint32_t rw_raw = __ldg((const uint32_t*)(rms_w + col));
        const float rw0       = bf16x2_lo_f32(rw_raw);
        const float rw1       = bf16x2_hi_f32(rw_raw);
        const float* src_y    = s_y_tail + (size_t)st * (16u * 128u);
        if (mr0 < bm) {
            const float2 yv = *(const float2*)(src_y + mr0 * 128u + w * 8u + t * 2u);
            *(uint32_t*)(out_bf16 + (size_t)(m_base + mr0) * INK2_H + col) =
                pack_bf16x2_rn(yv.x * ir0 * rw0, yv.y * ir0 * rw1);
        }
        if (mr1 < bm) {
            const float2 yv = *(const float2*)(src_y + mr1 * 128u + w * 8u + t * 2u);
            *(uint32_t*)(out_bf16 + (size_t)(m_base + mr1) * INK2_H + col) =
                pack_bf16x2_rn(yv.x * ir1 * rw0, yv.y * ir1 * rw1);
        }
    }
}

void launch_message_gate_apply_rmsnorm(const float* d_h,
                                       const float* d_m,
                                       const float* d_z,
                                       const __nv_bfloat16* d_w_forget,
                                       const __nv_bfloat16* d_w_gain,
                                       const __nv_bfloat16* d_rms_w,
                                       __nv_bfloat16* d_out_bf16,
                                       uint32_t M,
                                       cudaStream_t stream) {
    if (M == 0u) return;
    constexpr size_t DYN_SMEM = 6u * 16u * 128u * sizeof(float); /* 48 KiB */
    static bool smem_attr_set = false;
    if (!smem_attr_set) {
        cudaFuncSetAttribute(k_message_gate_apply_rmsnorm_tc,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)DYN_SMEM);
        smem_attr_set = true;
    }
    k_message_gate_apply_rmsnorm_tc<<<(M + 15u) / 16u, 512, DYN_SMEM, stream>>>(
        d_h, d_m, d_z, d_w_forget, d_w_gain, d_rms_w, d_out_bf16, M);
}

/* ============================================================================
 * 4. 1-Pass 288-Thread Vectorized RMSNorm (plain w * x / rms(x), NOT 1+w)
 * ============================================================================ */
template <typename InT>
__global__ void __launch_bounds__(288) k_rmsnorm(const InT* __restrict__ in,
                                                 const __nv_bfloat16* __restrict__ w,
                                                 __nv_bfloat16* __restrict__ out,
                                                 uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t off8 = tid * 8u;

    float4 v0, v1, w0, w1;
    if constexpr (sizeof(InT) == 4) {
        const float* src = (const float*)in + (size_t)m * INK2_H + off8;
        v0 = *(const float4*)(src);
        v1 = *(const float4*)(src + 4u);
    } else {
        load_bf16x8_f32((const __nv_bfloat16*)in + (size_t)m * INK2_H + off8, v0, v1);
    }
    load_bf16x8_f32(w + off8, w0, w1);

    __shared__ float smem[9];
    float sq = warp_sum(dot8(v0, v1, v0, v1));
    if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
    __syncthreads();

    const float ir = rsqrtf(sum9(smem) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    *(uint4*)(out + (size_t)m * INK2_H + off8) = pack_bf16x8(
        make_float4(v0.x * ir * w0.x, v0.y * ir * w0.y, v0.z * ir * w0.z, v0.w * ir * w0.w),
        make_float4(v1.x * ir * w1.x, v1.y * ir * w1.y, v1.z * ir * w1.z, v1.w * ir * w1.w));
}

void launch_rmsnorm_f32_to_bf16(const float* d_in,
                                const __nv_bfloat16* d_w,
                                __nv_bfloat16* d_out,
                                uint32_t M,
                                cudaStream_t stream) {
    if (M == 0u) return;
    k_rmsnorm<float><<<M, 288, 0, stream>>>(d_in, d_w, d_out, M);
}

void launch_rmsnorm_bf16_to_bf16(const __nv_bfloat16* d_in,
                                 const __nv_bfloat16* d_w,
                                 __nv_bfloat16* d_out,
                                 uint32_t M,
                                 cudaStream_t stream) {
    if (M == 0u) return;
    k_rmsnorm<__nv_bfloat16><<<M, 288, 0, stream>>>(d_in, d_w, d_out, M);
}

/* ============================================================================
 * 5. Tail-Free 16-Lane Half-Warp 256-bit L2::evict_first BF16 GEMV & Fused Projections
 *    16 lanes x 16 BF16 = 256 BF16/iter -> EXACT division for K=2304 (9), 3072 (12), 4608 (18)!
 * ============================================================================ */

/* Static scratch for deterministic single-pass Split-K=3 ctrl.down (N<=128, M==1) */
static __device__ float    g_smalln_partial[128 * 3];
static __device__ uint32_t g_smalln_cnt[128];

/* Full-warp (32-lane) 4-row-per-warp 128-bit L2::evict_first BF16 GEMV (128 threads = 16 rows/CTA):
 *   32 lanes x 8 BF16 (uint4 = 16B) = 256 BF16/iter (512B contiguous per warp) -> ZERO tail for K=2304 (9) & 3072 (12)!
 *   4 rows/warp shares 1 activation uint4 across 4 rows (4x activation reuse + 4x DRAM MLP). */
template <typename OutT, uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_bf16_gemv_4row_fw_fixed(const __nv_bfloat16* __restrict__ x,
                                                                 const __nv_bfloat16* __restrict__ w,
                                                                 OutT* __restrict__ y,
                                                                 uint32_t M, uint32_t N) {
    const uint32_t warp = threadIdx.x >> 5;   /* 0..3 */
    const uint32_t lane = threadIdx.x & 31u;  /* 0..31 */
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 4u;
    const uint32_t m    = blockIdx.y;
    if (r0 >= N || m >= M) return;
    const uint32_t r1 = r0 + 1u;
    const uint32_t r2 = r0 + 2u;
    const uint32_t r3 = r0 + 3u;
    const bool h1 = (r1 < N), h2 = (r2 < N), h3 = (r3 < N);

    const __nv_bfloat16* xp  = x + (size_t)m * K_FIXED;
    const __nv_bfloat16* wp0 = w + (size_t)r0 * K_FIXED;
    const __nv_bfloat16* wp1 = h1 ? (wp0 + K_FIXED)      : wp0;
    const __nv_bfloat16* wp2 = h2 ? (wp0 + 2u * K_FIXED) : wp0;
    const __nv_bfloat16* wp3 = h3 ? (wp0 + 3u * K_FIXED) : wp0;
    const uint64_t pol = l2_evict_first_policy();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    constexpr uint32_t ITERS = K_FIXED / 256u;
    #pragma unroll 1
    for (uint32_t it = 0u; it < ITERS; ++it) {
        const uint32_t k = it * 256u + lane * 8u;
        const uint4 xv = __ldg((const uint4*)(xp + k));
        const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
        const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
        const uint4 w2 = ld_evict_first_u4(wp2 + k, pol);
        const uint4 w3 = ld_evict_first_u4(wp3 + k, pol);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv.x), bf16x2_hi_f32(xv.x),
                                      bf16x2_lo_f32(xv.y), bf16x2_hi_f32(xv.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv.z), bf16x2_hi_f32(xv.z),
                                      bf16x2_lo_f32(xv.w), bf16x2_hi_f32(xv.w));
        a0 += bf16_oct_dot(w0, x0, x1);
        a1 += bf16_oct_dot(w1, x0, x1);
        a2 += bf16_oct_dot(w2, x0, x1);
        a3 += bf16_oct_dot(w3, x0, x1);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    a3 = warp_sum(a3);
    if (lane == 0u) {
        const size_t base = (size_t)m * N;
        if constexpr (sizeof(OutT) == 4) {
            y[base + r0] = a0;
            if (h1) y[base + r1] = a1;
            if (h2) y[base + r2] = a2;
            if (h3) y[base + r3] = a3;
        } else {
            y[base + r0] = f32_to_bf16(a0);
            if (h1) y[base + r1] = f32_to_bf16(a1);
            if (h2) y[base + r2] = f32_to_bf16(a2);
            if (h3) y[base + r3] = f32_to_bf16(a3);
        }
    }
}

/* Full-warp (32-lane) 2-row-per-warp 128-bit L2::evict_first unroll-3 BF16 GEMV for giant N (lm_head: 241.9 GB/s) */
template <typename OutT, uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_bf16_gemv_2row_fw_u3_fixed(const __nv_bfloat16* __restrict__ x,
                                                                    const __nv_bfloat16* __restrict__ w,
                                                                    OutT* __restrict__ y,
                                                                    uint32_t M, uint32_t N) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 2u;
    const uint32_t m    = blockIdx.y;
    if (r0 >= N || m >= M) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < N);

    const __nv_bfloat16* xp  = x + (size_t)m * K_FIXED;
    const __nv_bfloat16* wp0 = w + (size_t)r0 * K_FIXED;
    const __nv_bfloat16* wp1 = has_r1 ? (wp0 + K_FIXED) : wp0;
    const uint64_t pol = l2_evict_first_policy();

    float a0 = 0.0f, a1 = 0.0f;
    constexpr uint32_t ITERS = K_FIXED / 256u;
    #pragma unroll 3
    for (uint32_t it = 0u; it < ITERS; ++it) {
        const uint32_t k = it * 256u + lane * 8u;
        const uint4 xv = __ldg((const uint4*)(xp + k));
        const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
        const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv.x), bf16x2_hi_f32(xv.x),
                                      bf16x2_lo_f32(xv.y), bf16x2_hi_f32(xv.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv.z), bf16x2_hi_f32(xv.z),
                                      bf16x2_lo_f32(xv.w), bf16x2_hi_f32(xv.w));
        a0 += bf16_oct_dot(w0, x0, x1);
        a1 += bf16_oct_dot(w1, x0, x1);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0u) {
        const size_t base = (size_t)m * N;
        if constexpr (sizeof(OutT) == 4) {
            y[base + r0] = a0;
            if (has_r1) y[base + r1] = a1;
        } else {
            y[base + r0] = f32_to_bf16(a0);
            if (has_r1) y[base + r1] = f32_to_bf16(a1);
        }
    }
}

/* Generic 2-row-per-half-warp GEMV for arbitrary K (multiple of 16) */
template <typename OutT>
__global__ void __launch_bounds__(128) k_bf16_gemv_2row(const __nv_bfloat16* __restrict__ x,
                                                        const __nv_bfloat16* __restrict__ w,
                                                        OutT* __restrict__ y,
                                                        uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t hw    = threadIdx.x >> 4;
    const uint32_t hlane = threadIdx.x & 15u;
    const uint32_t r0    = (blockIdx.x * 8u + hw) * 2u;
    const uint32_t m     = blockIdx.y;
    if (r0 >= N || m >= M) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < N);

    const __nv_bfloat16* xp  = x + (size_t)m * K;
    const __nv_bfloat16* wp0 = w + (size_t)r0 * K;
    const __nv_bfloat16* wp1 = has_r1 ? (wp0 + K) : wp0;
    const uint64_t pol = l2_evict_first_policy();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t k = hlane * 16u; k < K; k += 256u) {
        const uint4 xv0 = *(const uint4*)(xp + k);
        const uint4 xv1 = *(const uint4*)(xp + k + 8u);
        uint4 w0a, w0b, w1a, w1b;
        ld_evict_first_256b_u8(wp0 + k, pol, w0a, w0b);
        ld_evict_first_256b_u8(wp1 + k, pol, w1a, w1b);

        const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x),
                                      bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z),
                                      bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
        const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x),
                                      bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
        const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z),
                                      bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
        acc0 += bf16_oct_dot(w0a, x0, x1) + bf16_oct_dot(w0b, x2, x3);
        acc1 += bf16_oct_dot(w1a, x0, x1) + bf16_oct_dot(w1b, x2, x3);
    }
    acc0 = halfwarp_sum(acc0);
    acc1 = halfwarp_sum(acc1);
    if (hlane == 0u) {
        if constexpr (sizeof(OutT) == 4) {
            y[(size_t)m * N + r0] = acc0;
            if (has_r1) y[(size_t)m * N + r1] = acc1;
        } else {
            y[(size_t)m * N + r0] = f32_to_bf16(acc0);
            if (has_r1) y[(size_t)m * N + r1] = f32_to_bf16(acc1);
        }
    }
}

/* Split-K=3 ctrl.down GEMV for M==1, N<=128, K==4608:
 *   192 CTAs (4x48 SMs, ZERO wave imbalance!) x 96 threads (3 warps x 32 lanes x 16 BF16 = 1536 exact!).
 *   Deterministic single-pass arrival merge (always sums split 0 + split 1 + split 2). */
template <typename OutT>
__global__ void __launch_bounds__(96) k_bf16_gemv_smalln_k4608_split3(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    uint32_t N) {
    const uint32_t row   = blockIdx.x / 3u;
    const uint32_t split = blockIdx.x - row * 3u; /* 0..2 */
    if (row >= N) return;

    const uint32_t tid = threadIdx.x; /* 0..95 */
    const uint32_t k   = split * 1536u + tid * 16u;
    const uint64_t pol = l2_evict_first_policy();

    uint4 xv0, xv1, wa, wb;
    ld_nc_256b_u8(x + k, xv0, xv1);
    ld_evict_first_256b_u8(w + (size_t)row * 4608u + k, pol, wa, wb);

    const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x),
                                  bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
    const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z),
                                  bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
    const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x),
                                  bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
    const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z),
                                  bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
    float acc = warp_sum(bf16_oct_dot(wa, x0, x1) + bf16_oct_dot(wb, x2, x3));

    __shared__ float sm[3];
    if ((tid & 31u) == 0u) sm[tid >> 5] = acc;
    __syncthreads();

    if (tid == 0u) {
        const float part = sm[0] + sm[1] + sm[2];
        g_smalln_partial[row * 3u + split] = part;
        __threadfence();
        const uint32_t old = atomicAdd(&g_smalln_cnt[row], 1u);
        if (old == 2u) {
            atomicExch(&g_smalln_cnt[row], 0u);
            const float tot = ld_cg_f32(&g_smalln_partial[row * 3u + 0u])
                            + ld_cg_f32(&g_smalln_partial[row * 3u + 1u])
                            + ld_cg_f32(&g_smalln_partial[row * 3u + 2u]);
            if constexpr (sizeof(OutT) == 4) {
                y[row] = tot;
            } else {
                y[row] = f32_to_bf16(tot);
            }
        }
    }
}

/* Generic Small-N GEMV for N <= 128 */
template <typename OutT>
__global__ void __launch_bounds__(32) k_bf16_gemv_smalln(const __nv_bfloat16* __restrict__ x,
                                                         const __nv_bfloat16* __restrict__ w,
                                                         OutT* __restrict__ y,
                                                         uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;

    const __nv_bfloat16* xp = x + (size_t)m * K;
    const __nv_bfloat16* wp = w + (size_t)row * K;
    const uint64_t pol = l2_evict_first_policy();
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < K; k += 512u) {
        const uint4 xv0 = *(const uint4*)(xp + k);
        const uint4 xv1 = *(const uint4*)(xp + k + 8u);
        uint4 wa, wb;
        ld_evict_first_256b_u8(wp + k, pol, wa, wb);
        acc += bf16_oct_dot(wa,
                            make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x),
                                        bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y)),
                            make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z),
                                        bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w)));
        acc += bf16_oct_dot(wb,
                            make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x),
                                        bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y)),
                            make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z),
                                        bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w)));
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        if constexpr (sizeof(OutT) == 4) {
            y[(size_t)m * N + row] = acc;
        } else {
            y[(size_t)m * N + row] = f32_to_bf16(acc);
        }
    }
}

void launch_bf16_gemv_bf16(const __nv_bfloat16* d_x,
                           const __nv_bfloat16* d_w,
                           __nv_bfloat16* d_y,
                           uint32_t M, uint32_t N, uint32_t K,
                           cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (N <= 128u) {
        if (M == 1u && K == 4608u) {
            k_bf16_gemv_smalln_k4608_split3<__nv_bfloat16><<<N * 3u, 96, 0, stream>>>(d_x, d_w, d_y, N);
        } else {
            dim3 grid(N, M);
            k_bf16_gemv_smalln<__nv_bfloat16><<<grid, 32, 0, stream>>>(d_x, d_w, d_y, M, N, K);
        }
    } else if (K == 2304u && N >= 65536u) {
        dim3 grid((N + 7u) / 8u, M);
        k_bf16_gemv_2row_fw_u3_fixed<__nv_bfloat16, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 2304u) {
        dim3 grid((N + 15u) / 16u, M);
        k_bf16_gemv_4row_fw_fixed<__nv_bfloat16, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 3072u) {
        dim3 grid((N + 15u) / 16u, M);
        k_bf16_gemv_4row_fw_fixed<__nv_bfloat16, 3072u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else {
        dim3 grid((N + 15u) / 16u, M);
        k_bf16_gemv_2row<__nv_bfloat16><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N, K);
    }
}

void launch_bf16_gemv_f32(const __nv_bfloat16* d_x,
                          const __nv_bfloat16* d_w,
                          float* d_y,
                          uint32_t M, uint32_t N, uint32_t K,
                          cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (N <= 128u) {
        if (M == 1u && K == 4608u) {
            k_bf16_gemv_smalln_k4608_split3<float><<<N * 3u, 96, 0, stream>>>(d_x, d_w, d_y, N);
        } else {
            dim3 grid(N, M);
            k_bf16_gemv_smalln<float><<<grid, 32, 0, stream>>>(d_x, d_w, d_y, M, N, K);
        }
    } else if (K == 2304u && N >= 65536u) {
        dim3 grid((N + 7u) / 8u, M);
        k_bf16_gemv_2row_fw_u3_fixed<float, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 2304u) {
        dim3 grid((N + 15u) / 16u, M);
        k_bf16_gemv_4row_fw_fixed<float, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 3072u) {
        dim3 grid((N + 15u) / 16u, M);
        k_bf16_gemv_4row_fw_fixed<float, 3072u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else {
        dim3 grid((N + 15u) / 16u, M);
        k_bf16_gemv_2row<float><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N, K);
    }
}

template <typename OutT, uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_bf16_gemm_small_u4(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 4u + warp;
    if (r >= N) return;

    const __nv_bfloat16* wp = w + (size_t)r * K_FIXED;
    const uint64_t pol = l2_evict_first_policy();
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (uint32_t it = 0u; it < (K_FIXED / 256u); ++it) {
        const uint32_t k = it * 256u + lane * 8u;
        const uint4 wv = ld_evict_first_u4(wp + k, pol);
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m >= M) break;
            const uint4 xv = __ldg((const uint4*)(x + (size_t)m * K_FIXED + k));
            const float4 x0 = make_float4(bf16x2_lo_f32(xv.x), bf16x2_hi_f32(xv.x),
                                          bf16x2_lo_f32(xv.y), bf16x2_hi_f32(xv.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv.z), bf16x2_hi_f32(xv.z),
                                          bf16x2_lo_f32(xv.w), bf16x2_hi_f32(xv.w));
            acc[m] += bf16_oct_dot(wv, x0, x1);
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m >= M) break;
        const float v = warp_sum(acc[m]);
        if (lane == 0u) {
            if constexpr (sizeof(OutT) == 4) y[(size_t)m * N + r] = v;
            else y[(size_t)m * N + r] = f32_to_bf16(v);
        }
    }
}

/* 96-CTA (2.00 exact waves across 48 SMs!) Split-K BF16 Tensor-Core GEMM for N=64, K=4608, 1 <= M <= 16:
 *   - Replaces 16-CTA scalar k_bf16_gemm_small_u4 (4-5x faster on M=8 verify, saturates all 48 SMs!)
 *   - 4 N-tiles of 16 x 24 K-splits of 192; 192 threads = 1 LDG.256/thread on W + 1 LDG.256/thread on X
 *   - Deterministic arrival merge in L2-resident 96 KiB scratch -> ZERO cudaMemsetAsync, CUDA-Graph safe! */
template <typename OutT>
__global__ void __launch_bounds__(192, 2)
k_bf16_gemm_n64_k4608_splitk_tc(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    uint32_t M)
{
    __shared__ union {
        struct {
            uint4 x[16][24]; /* 6 KiB */
            uint4 w[16][24]; /* 6 KiB */
        } kv;
        float red[6][16][16]; /* 6 KiB */
    } smem;
    __shared__ uint32_t s_is_last;

    const uint32_t nb       = blockIdx.x;  /* 0..3 */
    const uint32_t split    = blockIdx.y;  /* 0..23 */
    const uint32_t tid      = threadIdx.x; /* 0..191 */
    const uint32_t warp     = tid >> 5;    /* 0..5 */
    const uint32_t lane     = tid & 31u;
    const uint32_t row_base = nb * 16u;
    const uint32_t k_base   = split * 192u;

    const uint32_t r   = tid / 12u;
    const uint32_t c12 = tid - r * 12u;
    const uint32_t sw0 = (c12 * 2u) ^ (r & 7u);
    const uint32_t sw1 = (c12 * 2u + 1u) ^ (r & 7u);

    const uint64_t pol = l2_evict_first_policy();
    uint4 wlo, whi;
    ld_evict_first_256b_u8(w + (size_t)(row_base + r) * 4608u + k_base + c12 * 16u, pol, wlo, whi);
    smem.kv.w[r][sw0] = wlo;
    smem.kv.w[r][sw1] = whi;

    if (r < M) {
        uint4 xlo, xhi;
        ld_nc_256b_u8(x + (size_t)r * 4608u + k_base + c12 * 16u, xlo, xhi);
        smem.kv.x[r][sw0] = xlo;
        smem.kv.x[r][sw1] = xhi;
    } else {
        smem.kv.x[r][sw0] = make_uint4(0u, 0u, 0u, 0u);
        smem.kv.x[r][sw1] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float d0_0 = 0.f, d1_0 = 0.f, d2_0 = 0.f, d3_0 = 0.f;
    float d0_1 = 0.f, d1_1 = 0.f, d2_1 = 0.f, d3_1 = 0.f;
    const uint32_t xr = lane & 15u;
    const uint32_t wr = ((lane >> 4) << 3) + (lane & 7u);
    #pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
        const uint32_t k_step = warp * 2u + ks;
        uint32_t xa0, xa1, xa2, xa3;
        const uint32_t xc = k_step * 2u + (lane >> 4);
        ldmatrix_x4(xa0, xa1, xa2, xa3, &smem.kv.x[xr][xc ^ (xr & 7u)]);

        uint32_t wb0, wb1, wb2, wb3;
        const uint32_t wc = k_step * 2u + ((lane >> 3) & 1u);
        ldmatrix_x4(wb0, wb1, wb2, wb3, &smem.kv.w[wr][wc ^ (wr & 7u)]);

        mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, xa0, xa1, xa2, xa3, wb0, wb1);
        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, xa0, xa1, xa2, xa3, wb2, wb3);
    }
    __syncthreads();

    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    smem.red[warp][g][t * 2u]             = d0_0;
    smem.red[warp][g][t * 2u + 1u]        = d1_0;
    smem.red[warp][g + 8u][t * 2u]        = d2_0;
    smem.red[warp][g + 8u][t * 2u + 1u]   = d3_0;
    smem.red[warp][g][8u + t * 2u]        = d0_1;
    smem.red[warp][g][8u + t * 2u + 1u]   = d1_1;
    smem.red[warp][g + 8u][8u + t * 2u]   = d2_1;
    smem.red[warp][g + 8u][8u + t * 2u + 1u] = d3_1;
    __syncthreads();

    const uint32_t n_out = M * 16u;
    float* part_dst = g_ctrl_splitk_partial + (size_t)(nb * INK2_CTRL_SPLITK + split) * 256u;
    for (uint32_t idx = tid; idx < n_out; idx += 192u) {
        const uint32_t mr = idx >> 4;
        const uint32_t nc = idx & 15u;
        part_dst[idx] = ((smem.red[0][mr][nc] + smem.red[1][mr][nc]) +
                         (smem.red[2][mr][nc] + smem.red[3][mr][nc])) +
                        (smem.red[4][mr][nc] + smem.red[5][mr][nc]);
    }
    __threadfence();

    if (tid == 0u) {
        const uint32_t old = atomicAdd(&g_ctrl_splitk_cnt[nb], 1u);
        s_is_last = (old == (INK2_CTRL_SPLITK - 1u)) ? 1u : 0u;
        if (old == (INK2_CTRL_SPLITK - 1u)) {
            atomicExch(&g_ctrl_splitk_cnt[nb], 0u);
        }
    }
    __syncthreads();

    if (s_is_last) {
        __threadfence();
        for (uint32_t idx = tid; idx < n_out; idx += 192u) {
            const uint32_t mr = idx >> 4;
            const uint32_t nc = idx & 15u;
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t s = 0u; s < INK2_CTRL_SPLITK; ++s) {
                tot += ld_cg_f32(&g_ctrl_splitk_partial[(size_t)(nb * INK2_CTRL_SPLITK + s) * 256u + idx]);
            }
            if constexpr (sizeof(OutT) == 4) {
                y[(size_t)mr * 64u + row_base + nc] = tot;
            } else {
                y[(size_t)mr * 64u + row_base + nc] = f32_to_bf16(tot);
            }
        }
    }
}

void launch_bf16_gemm_small_bf16(const __nv_bfloat16* d_x,
                                 const __nv_bfloat16* d_w,
                                 __nv_bfloat16* d_y,
                                 uint32_t M, uint32_t N, uint32_t K,
                                 cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (N == 64u && K == 4608u && M <= 16u) {
        dim3 grid(4u, INK2_CTRL_SPLITK);
        k_bf16_gemm_n64_k4608_splitk_tc<__nv_bfloat16><<<grid, 192, 0, stream>>>(d_x, d_w, d_y, M);
    } else if (K == 2304u && M <= 8u) {
        k_bf16_gemm_small_u4<__nv_bfloat16, 2304u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 3072u && M <= 8u) {
        k_bf16_gemm_small_u4<__nv_bfloat16, 3072u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 4608u && M <= 8u) {
        k_bf16_gemm_small_u4<__nv_bfloat16, 4608u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else {
        launch_bf16_gemv_bf16(d_x, d_w, d_y, M, N, K, stream);
    }
}

void launch_bf16_gemm_small_f32(const __nv_bfloat16* d_x,
                                const __nv_bfloat16* d_w,
                                float* d_y,
                                uint32_t M, uint32_t N, uint32_t K,
                                cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (N == 64u && K == 4608u && M <= 16u) {
        dim3 grid(4u, INK2_CTRL_SPLITK);
        k_bf16_gemm_n64_k4608_splitk_tc<float><<<grid, 192, 0, stream>>>(d_x, d_w, d_y, M);
    } else if (K == 2304u && M <= 8u) {
        k_bf16_gemm_small_u4<float, 2304u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 3072u && M <= 8u) {
        k_bf16_gemm_small_u4<float, 3072u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 4608u && M <= 8u) {
        k_bf16_gemm_small_u4<float, 4608u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else {
        launch_bf16_gemv_f32(d_x, d_w, d_y, M, N, K, stream);
    }
}

/* Fused 4-way (1638 quads = 6552 rows) or 6-way (2150 quads = 8600 rows) attention projection:
 *   Full-warp 32-lane, 4 rows/warp (all segment sizes are exact multiples of 4!), 4 warps/CTA = 16 rows/CTA.
 *   128-bit L2::evict_first loads -> 9 EXACT iters (ZERO tail, 512B contiguous warp stream, 237+ GB/s). */
__global__ void __launch_bounds__(128) k_bf16_gemv_attn_fused(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wq,
    const __nv_bfloat16* __restrict__ wr,
    const __nv_bfloat16* __restrict__ wgate,
    const __nv_bfloat16* __restrict__ wsink,
    const __nv_bfloat16* __restrict__ wk,
    const __nv_bfloat16* __restrict__ wv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    __nv_bfloat16* __restrict__ gate_out,
    float* __restrict__ sink_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t total_quads) {
    const uint32_t warp = threadIdx.x >> 5;   /* 0..3 */
    const uint32_t lane = threadIdx.x & 31u;  /* 0..31 */
    const uint32_t quad = blockIdx.x * 4u + warp;
    if (quad >= total_quads) return;

    const uint32_t row_glob = quad * 4u;
    const __nv_bfloat16* wp0 = nullptr;
    __nv_bfloat16* dst_bf16 = nullptr;
    float* dst_f32 = nullptr;
    uint32_t local_r0 = 0u;

    /* Boundaries (all exact multiples of 4):
     * Q[0..3072), Gate[3072..6144), R[6144..6528), Sink[6528..6552), K[6552..7576), V[7576..8600) */
    if (row_glob < 3072u) {
        local_r0 = row_glob;
        wp0 = wq + (size_t)local_r0 * INK2_H;
        dst_bf16 = q_out;
    } else if (row_glob < 6144u) {
        local_r0 = row_glob - 3072u;
        wp0 = wgate + (size_t)local_r0 * INK2_H;
        dst_bf16 = gate_out;
    } else if (row_glob < 6528u) {
        local_r0 = row_glob - 6144u;
        wp0 = wr + (size_t)local_r0 * INK2_H;
        dst_bf16 = r_out;
    } else if (row_glob < 6552u) {
        local_r0 = row_glob - 6528u;
        wp0 = wsink + (size_t)local_r0 * INK2_H;
        dst_f32 = sink_out;
    } else if (row_glob < 7576u) {
        local_r0 = row_glob - 6552u;
        wp0 = wk + (size_t)local_r0 * INK2_H;
        dst_bf16 = k_out;
    } else {
        local_r0 = row_glob - 7576u;
        wp0 = wv + (size_t)local_r0 * INK2_H;
        dst_bf16 = v_out;
    }

    const __nv_bfloat16* wp1 = wp0 + INK2_H;
    const __nv_bfloat16* wp2 = wp0 + 2u * INK2_H;
    const __nv_bfloat16* wp3 = wp0 + 3u * INK2_H;
    const uint64_t pol = l2_evict_first_policy();
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    #pragma unroll 1
    for (uint32_t it = 0u; it < 9u; ++it) {
        const uint32_t k = it * 256u + lane * 8u;
        const uint4 xv = __ldg((const uint4*)(x + k));
        const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
        const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
        const uint4 w2 = ld_evict_first_u4(wp2 + k, pol);
        const uint4 w3 = ld_evict_first_u4(wp3 + k, pol);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv.x), bf16x2_hi_f32(xv.x),
                                      bf16x2_lo_f32(xv.y), bf16x2_hi_f32(xv.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv.z), bf16x2_hi_f32(xv.z),
                                      bf16x2_lo_f32(xv.w), bf16x2_hi_f32(xv.w));
        a0 += bf16_oct_dot(w0, x0, x1);
        a1 += bf16_oct_dot(w1, x0, x1);
        a2 += bf16_oct_dot(w2, x0, x1);
        a3 += bf16_oct_dot(w3, x0, x1);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    a3 = warp_sum(a3);
    if (lane == 0u) {
        if (dst_f32 != nullptr) {
            dst_f32[local_r0]      = a0;
            dst_f32[local_r0 + 1u] = a1;
            dst_f32[local_r0 + 2u] = a2;
            dst_f32[local_r0 + 3u] = a3;
        } else {
            dst_bf16[local_r0]      = f32_to_bf16(a0);
            dst_bf16[local_r0 + 1u] = f32_to_bf16(a1);
            dst_bf16[local_r0 + 2u] = f32_to_bf16(a2);
            dst_bf16[local_r0 + 3u] = f32_to_bf16(a3);
        }
    }
}

void launch_bf16_gemv_attn_fused(const __nv_bfloat16* d_x,
                                 const __nv_bfloat16* d_wq,
                                 const __nv_bfloat16* d_wr,
                                 const __nv_bfloat16* d_wgate,
                                 const __nv_bfloat16* d_wsink,
                                 const __nv_bfloat16* d_wk,
                                 const __nv_bfloat16* d_wv,
                                 __nv_bfloat16* d_q_out,
                                 __nv_bfloat16* d_r_out,
                                 __nv_bfloat16* d_gate_out,
                                 float* d_sink_out,
                                 __nv_bfloat16* d_k_out,
                                 __nv_bfloat16* d_v_out,
                                 cudaStream_t stream) {
    const uint32_t total_quads = (d_wk != nullptr) ? 2150u : 1638u;
    k_bf16_gemv_attn_fused<<<(total_quads + 3u) / 4u, 128, 0, stream>>>(
        d_x, d_wq, d_wr, d_wgate, d_wsink, d_wk, d_wv,
        d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, total_quads);
}

/* Fused K/V(1024, bf16) + dyn_sconv weight_proj(32, f32) = 1056 rows = 264 quads:
 *   Full-warp 32-lane, 4 rows/warp, 4 warps/CTA -> 66 CTAs, 128-bit L2::evict_first loads! */
__global__ void __launch_bounds__(128) k_bf16_gemv_kv_dynw_fused(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wkv,
    const __nv_bfloat16* __restrict__ wwp,
    __nv_bfloat16* __restrict__ kv_out,
    float* __restrict__ dynw_out) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 4u;
    if (r0 >= (INK2_KV_DIM + 32u)) return;

    const bool is_wp = (r0 >= INK2_KV_DIM);
    const uint32_t local_r0 = is_wp ? (r0 - INK2_KV_DIM) : r0;
    const __nv_bfloat16* wp0 = (is_wp ? wwp : wkv) + (size_t)local_r0 * INK2_H;
    const __nv_bfloat16* wp1 = wp0 + INK2_H;
    const __nv_bfloat16* wp2 = wp0 + 2u * INK2_H;
    const __nv_bfloat16* wp3 = wp0 + 3u * INK2_H;
    const uint64_t pol = l2_evict_first_policy();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 1
    for (uint32_t it = 0u; it < 9u; ++it) {
        const uint32_t k = it * 256u + lane * 8u;
        const uint4 xv = __ldg((const uint4*)(x + k));
        const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
        const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
        const uint4 w2 = ld_evict_first_u4(wp2 + k, pol);
        const uint4 w3 = ld_evict_first_u4(wp3 + k, pol);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv.x), bf16x2_hi_f32(xv.x),
                                      bf16x2_lo_f32(xv.y), bf16x2_hi_f32(xv.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv.z), bf16x2_hi_f32(xv.z),
                                      bf16x2_lo_f32(xv.w), bf16x2_hi_f32(xv.w));
        a0 += bf16_oct_dot(w0, x0, x1);
        a1 += bf16_oct_dot(w1, x0, x1);
        a2 += bf16_oct_dot(w2, x0, x1);
        a3 += bf16_oct_dot(w3, x0, x1);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    a3 = warp_sum(a3);
    if (lane == 0u) {
        if (is_wp) {
            dynw_out[local_r0]      = a0;
            dynw_out[local_r0 + 1u] = a1;
            dynw_out[local_r0 + 2u] = a2;
            dynw_out[local_r0 + 3u] = a3;
        } else {
            kv_out[local_r0]      = f32_to_bf16(a0);
            kv_out[local_r0 + 1u] = f32_to_bf16(a1);
            kv_out[local_r0 + 2u] = f32_to_bf16(a2);
            kv_out[local_r0 + 3u] = f32_to_bf16(a3);
        }
    }
}

void launch_bf16_gemv_kv_dynw_fused(const __nv_bfloat16* d_x,
                                    const __nv_bfloat16* d_wkv,
                                    const __nv_bfloat16* d_wwp,
                                    __nv_bfloat16* d_kv_out,
                                    float* d_dynw_out,
                                    cudaStream_t stream) {
    k_bf16_gemv_kv_dynw_fused<<<(INK2_KV_DIM + 32u) / 16u, 128, 0, stream>>>(
        d_x, d_wkv, d_wwp, d_kv_out, d_dynw_out);
}

/* ============================================================================
 * 6. Vectorized Static & Dynamic ShortConvolution (k=4)
 * ============================================================================ */
__global__ void k_static_sconv_prefill(const __nv_bfloat16* __restrict__ x,
                                       const float* __restrict__ w,
                                       float* __restrict__ state,
                                       __nv_bfloat16* __restrict__ out,
                                       uint32_t T, uint32_t C,
                                       int write_state,
                                       __nv_bfloat16* __restrict__ save_in) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float4 wv = *(const float4*)(w + c * 4u);
    float s0 = state[0u * C + c];
    float s1 = state[1u * C + c];
    float s2 = state[2u * C + c];

    for (uint32_t t = 0u; t < T; ++t) {
        const __nv_bfloat16 raw = x[(size_t)t * C + c];
        if (save_in) save_in[(size_t)t * C + c] = raw;
        const float cur = bf16_to_f32(raw);
        const float conv = fmaf(wv.x, s0, fmaf(wv.y, s1, fmaf(wv.z, s2, wv.w * cur)));
        out[(size_t)t * C + c] = f32_to_bf16((conv + cur) * INK2_INV_SQRT_5);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    if (write_state) {
        state[0u * C + c] = s0;
        state[1u * C + c] = s1;
        state[2u * C + c] = s2;
    }
}

/* Track 12D Coalesced 2D 128-bit Vectorized Static ShortConvolution Prefill:
 *   - Parallelizes across BOTH C (grid.x = C/256) and T (grid.y = ceil(T/(4*TOK_PER_WARP)))!
 *   - 128 threads (4 warps x 32 lanes x 8 BF16 = 256 channels/warp, 100% coalesced 512B/warp!)
 *   - 4-tap FP32 scalar register sliding window (STACK:0 LOCAL:0, 100% bit-exact!).
 *   - Strictly race-free state update: ONLY (blockIdx.y==0, warp==0) reads & writes state! */
template <uint32_t TOK_PER_WARP>
__global__ void __launch_bounds__(128, 4)
k_static_sconv_prefill_vec8(const __nv_bfloat16* __restrict__ x,
                            const float* __restrict__ w,
                            float* __restrict__ state,
                            __nv_bfloat16* __restrict__ out,
                            uint32_t T, uint32_t C,
                            int write_state) {
    constexpr uint32_t BT = 4u * TOK_PER_WARP;
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t c8     = blockIdx.x * 256u + lane * 8u;
    const uint32_t t_start = blockIdx.y * BT + warp * TOK_PER_WARP;
    if (c8 >= C || t_start >= T) return;
    const uint32_t t_end  = (t_start + TOK_PER_WARP <= T) ? (t_start + TOK_PER_WARP) : T;

    const float4 w0 = *(const float4*)(w + (c8 + 0u) * 4u);
    const float4 w1 = *(const float4*)(w + (c8 + 1u) * 4u);
    const float4 w2 = *(const float4*)(w + (c8 + 2u) * 4u);
    const float4 w3 = *(const float4*)(w + (c8 + 3u) * 4u);
    const float4 w4 = *(const float4*)(w + (c8 + 4u) * 4u);
    const float4 w5 = *(const float4*)(w + (c8 + 5u) * 4u);
    const float4 w6 = *(const float4*)(w + (c8 + 6u) * 4u);
    const float4 w7 = *(const float4*)(w + (c8 + 7u) * 4u);

    float4 s0_a, s0_b, s1_a, s1_b, s2_a, s2_b;
    if (t_start == 0u) {
        s0_a = *(const float4*)(state + 0u * C + c8);
        s0_b = *(const float4*)(state + 0u * C + c8 + 4u);
        s1_a = *(const float4*)(state + 1u * C + c8);
        s1_b = *(const float4*)(state + 1u * C + c8 + 4u);
        s2_a = *(const float4*)(state + 2u * C + c8);
        s2_b = *(const float4*)(state + 2u * C + c8 + 4u);
        if (write_state) {
            float4 f0_a, f0_b, f1_a, f1_b, f2_a, f2_b;
            load_bf16x8_f32(x + (size_t)(T - 3u) * C + c8, f0_a, f0_b);
            load_bf16x8_f32(x + (size_t)(T - 2u) * C + c8, f1_a, f1_b);
            load_bf16x8_f32(x + (size_t)(T - 1u) * C + c8, f2_a, f2_b);
            *(float4*)(state + 0u * C + c8)      = f0_a;
            *(float4*)(state + 0u * C + c8 + 4u) = f0_b;
            *(float4*)(state + 1u * C + c8)      = f1_a;
            *(float4*)(state + 1u * C + c8 + 4u) = f1_b;
            *(float4*)(state + 2u * C + c8)      = f2_a;
            *(float4*)(state + 2u * C + c8 + 4u) = f2_b;
        }
    } else {
        load_bf16x8_f32(x + (size_t)(t_start - 3u) * C + c8, s0_a, s0_b);
        load_bf16x8_f32(x + (size_t)(t_start - 2u) * C + c8, s1_a, s1_b);
        load_bf16x8_f32(x + (size_t)(t_start - 1u) * C + c8, s2_a, s2_b);
    }

    for (uint32_t t = t_start; t < t_end; ++t) {
        float4 cur_a, cur_b;
        load_bf16x8_f32(x + (size_t)t * C + c8, cur_a, cur_b);
        const float4 out_a = make_float4(
            (fmaf(w0.x, s0_a.x, fmaf(w0.y, s1_a.x, fmaf(w0.z, s2_a.x, w0.w * cur_a.x))) + cur_a.x) * INK2_INV_SQRT_5,
            (fmaf(w1.x, s0_a.y, fmaf(w1.y, s1_a.y, fmaf(w1.z, s2_a.y, w1.w * cur_a.y))) + cur_a.y) * INK2_INV_SQRT_5,
            (fmaf(w2.x, s0_a.z, fmaf(w2.y, s1_a.z, fmaf(w2.z, s2_a.z, w2.w * cur_a.z))) + cur_a.z) * INK2_INV_SQRT_5,
            (fmaf(w3.x, s0_a.w, fmaf(w3.y, s1_a.w, fmaf(w3.z, s2_a.w, w3.w * cur_a.w))) + cur_a.w) * INK2_INV_SQRT_5);
        const float4 out_b = make_float4(
            (fmaf(w4.x, s0_b.x, fmaf(w4.y, s1_b.x, fmaf(w4.z, s2_b.x, w4.w * cur_b.x))) + cur_b.x) * INK2_INV_SQRT_5,
            (fmaf(w5.x, s0_b.y, fmaf(w5.y, s1_b.y, fmaf(w5.z, s2_b.y, w5.w * cur_b.y))) + cur_b.y) * INK2_INV_SQRT_5,
            (fmaf(w6.x, s0_b.z, fmaf(w6.y, s1_b.z, fmaf(w6.z, s2_b.z, w6.w * cur_b.z))) + cur_b.z) * INK2_INV_SQRT_5,
            (fmaf(w7.x, s0_b.w, fmaf(w7.y, s1_b.w, fmaf(w7.z, s2_b.w, w7.w * cur_b.w))) + cur_b.w) * INK2_INV_SQRT_5);
        *(uint4*)(out + (size_t)t * C + c8) = pack_bf16x8(out_a, out_b);
        s0_a = s1_a; s0_b = s1_b;
        s1_a = s2_a; s1_b = s2_b;
        s2_a = cur_a; s2_b = cur_b;
    }
}

void launch_static_sconv_prefill(const __nv_bfloat16* d_x,
                                 const float* d_w,
                                 float* d_state,
                                 __nv_bfloat16* d_out,
                                 uint32_t T, uint32_t C,
                                 cudaStream_t stream,
                                 bool write_state,
                                 __nv_bfloat16* d_save_in) {
    if (T == 0u || C == 0u) return;
    if (d_x != d_out && d_save_in == nullptr && (C & 255u) == 0u && T >= 16u) {
        if (T >= 1024u) {
            constexpr uint32_t BT = 128u;
            dim3 grid(C / 256u, (T + BT - 1u) / BT);
            k_static_sconv_prefill_vec8<32u><<<grid, 128, 0, stream>>>(
                d_x, d_w, d_state, d_out, T, C, write_state ? 1 : 0);
        } else {
            constexpr uint32_t BT = 64u;
            dim3 grid(C / 256u, (T + BT - 1u) / BT);
            k_static_sconv_prefill_vec8<16u><<<grid, 128, 0, stream>>>(
                d_x, d_w, d_state, d_out, T, C, write_state ? 1 : 0);
        }
        return;
    }
    k_static_sconv_prefill<<<(C + 127u) / 128u, 128, 0, stream>>>(
        d_x, d_w, d_state, d_out, T, C, write_state ? 1 : 0, d_save_in);
}

__global__ void __launch_bounds__(64) k_static_sconv_decode(const __nv_bfloat16* __restrict__ x,
                                                            const float* __restrict__ w,
                                                            float* __restrict__ state_pool,
                                                            uint32_t state_stride,
                                                            uint32_t state_offset,
                                                            const uint32_t* __restrict__ slot_ids,
                                                            __nv_bfloat16* __restrict__ out,
                                                            uint32_t B, uint32_t C) {
    const uint32_t b = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= C) return;

    const uint32_t slot = slot_ids ? slot_ids[b] : 0u;
    float* st = state_pool + (size_t)slot * state_stride + state_offset;

    const float4 wv = *(const float4*)(w + c * 4u);
    const float s0 = st[0u * C + c];
    const float s1 = st[1u * C + c];
    const float s2 = st[2u * C + c];
    const float cur = bf16_to_f32(x[(size_t)b * C + c]);

    const float conv = fmaf(wv.x, s0, fmaf(wv.y, s1, fmaf(wv.z, s2, wv.w * cur)));
    out[(size_t)b * C + c] = f32_to_bf16((conv + cur) * INK2_INV_SQRT_5);

    st[0u * C + c] = s1;
    st[1u * C + c] = s2;
    st[2u * C + c] = cur;
}

void launch_static_sconv_decode(const __nv_bfloat16* d_x,
                                const float* d_w,
                                float* d_state_pool,
                                uint32_t state_stride,
                                uint32_t state_offset,
                                const uint32_t* d_slot_ids,
                                __nv_bfloat16* d_out,
                                uint32_t B, uint32_t C,
                                cudaStream_t stream) {
    if (B == 0u || C == 0u) return;
    dim3 grid((C + 63u) / 64u, B);
    k_static_sconv_decode<<<grid, 64, 0, stream>>>(
        d_x, d_w, d_state_pool, state_stride, state_offset, d_slot_ids, d_out, B, C);
}

/* Dynamic short conv (full layers 5, 11, 17, 23):
 *   tap 0 = current token, tap 1 = t-1, tap 2 = t-2, tap 3 = t-3, scale = 1/3. */
__global__ void k_dynamic_sconv_prefill(const __nv_bfloat16* __restrict__ x,
                                        const float* __restrict__ dyn_w,
                                        const __nv_bfloat16* __restrict__ stat_w,
                                        float* __restrict__ state,
                                        __nv_bfloat16* __restrict__ out,
                                        uint32_t T,
                                        int write_state,
                                        __nv_bfloat16* __restrict__ save_in) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= INK2_KV_DIM) return;
    const uint32_t h = c >> 7; /* head 0..7 */

    const float sw0 = bf16_to_f32(stat_w[0u * INK2_KV_DIM + c]);
    const float sw1 = bf16_to_f32(stat_w[1u * INK2_KV_DIM + c]);
    const float sw2 = bf16_to_f32(stat_w[2u * INK2_KV_DIM + c]);
    const float sw3 = bf16_to_f32(stat_w[3u * INK2_KV_DIM + c]);

    float s0 = state[0u * INK2_KV_DIM + c]; /* t-3 */
    float s1 = state[1u * INK2_KV_DIM + c]; /* t-2 */
    float s2 = state[2u * INK2_KV_DIM + c]; /* t-1 */

    for (uint32_t t = 0u; t < T; ++t) {
        const __nv_bfloat16 raw = x[(size_t)t * INK2_KV_DIM + c];
        if (save_in) save_in[(size_t)t * INK2_KV_DIM + c] = raw;
        const float cur = bf16_to_f32(raw);
        const float4 dw = *(const float4*)(dyn_w + ((size_t)t * INK2_HKV + h) * 4u);
        const float conv = fmaf(sw0 + dw.x, cur,
                           fmaf(sw1 + dw.y, s2,
                           fmaf(sw2 + dw.z, s1, (sw3 + dw.w) * s0)));
        out[(size_t)t * INK2_KV_DIM + c] = f32_to_bf16((conv + cur) * INK2_INV_3);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    if (write_state) {
        state[0u * INK2_KV_DIM + c] = s0;
        state[1u * INK2_KV_DIM + c] = s1;
        state[2u * INK2_KV_DIM + c] = s2;
    }
}

/* Track 12D Coalesced 2D 128-bit Vectorized Dynamic ShortConvolution Prefill (C=1024, 8 heads):
 *   - All 8 channels per thread belong to the same head h = c8 >> 7 (exact!).
 *   - Strictly race-free state update: ONLY (blockIdx.y==0, warp==0) reads & writes state! */
template <uint32_t TOK_PER_WARP>
__global__ void __launch_bounds__(128, 4)
k_dynamic_sconv_prefill_vec8(const __nv_bfloat16* __restrict__ x,
                             const float* __restrict__ dyn_w,
                             const __nv_bfloat16* __restrict__ stat_w,
                             float* __restrict__ state,
                             __nv_bfloat16* __restrict__ out,
                             uint32_t T,
                             int write_state) {
    constexpr uint32_t BT = 4u * TOK_PER_WARP;
    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t c8     = blockIdx.x * 256u + lane * 8u;
    const uint32_t t_start = blockIdx.y * BT + warp * TOK_PER_WARP;
    if (c8 >= INK2_KV_DIM || t_start >= T) return;
    const uint32_t t_end  = (t_start + TOK_PER_WARP <= T) ? (t_start + TOK_PER_WARP) : T;
    const uint32_t h      = c8 >> 7;

    float4 sw0_a, sw0_b, sw1_a, sw1_b, sw2_a, sw2_b, sw3_a, sw3_b;
    load_bf16x8_f32(stat_w + 0u * INK2_KV_DIM + c8, sw0_a, sw0_b);
    load_bf16x8_f32(stat_w + 1u * INK2_KV_DIM + c8, sw1_a, sw1_b);
    load_bf16x8_f32(stat_w + 2u * INK2_KV_DIM + c8, sw2_a, sw2_b);
    load_bf16x8_f32(stat_w + 3u * INK2_KV_DIM + c8, sw3_a, sw3_b);

    float4 s0_a, s0_b, s1_a, s1_b, s2_a, s2_b;
    if (t_start == 0u) {
        s0_a = *(const float4*)(state + 0u * INK2_KV_DIM + c8);
        s0_b = *(const float4*)(state + 0u * INK2_KV_DIM + c8 + 4u);
        s1_a = *(const float4*)(state + 1u * INK2_KV_DIM + c8);
        s1_b = *(const float4*)(state + 1u * INK2_KV_DIM + c8 + 4u);
        s2_a = *(const float4*)(state + 2u * INK2_KV_DIM + c8);
        s2_b = *(const float4*)(state + 2u * INK2_KV_DIM + c8 + 4u);
        if (write_state) {
            float4 f0_a, f0_b, f1_a, f1_b, f2_a, f2_b;
            load_bf16x8_f32(x + (size_t)(T - 3u) * INK2_KV_DIM + c8, f0_a, f0_b);
            load_bf16x8_f32(x + (size_t)(T - 2u) * INK2_KV_DIM + c8, f1_a, f1_b);
            load_bf16x8_f32(x + (size_t)(T - 1u) * INK2_KV_DIM + c8, f2_a, f2_b);
            *(float4*)(state + 0u * INK2_KV_DIM + c8)      = f0_a;
            *(float4*)(state + 0u * INK2_KV_DIM + c8 + 4u) = f0_b;
            *(float4*)(state + 1u * INK2_KV_DIM + c8)      = f1_a;
            *(float4*)(state + 1u * INK2_KV_DIM + c8 + 4u) = f1_b;
            *(float4*)(state + 2u * INK2_KV_DIM + c8)      = f2_a;
            *(float4*)(state + 2u * INK2_KV_DIM + c8 + 4u) = f2_b;
        }
    } else {
        load_bf16x8_f32(x + (size_t)(t_start - 3u) * INK2_KV_DIM + c8, s0_a, s0_b);
        load_bf16x8_f32(x + (size_t)(t_start - 2u) * INK2_KV_DIM + c8, s1_a, s1_b);
        load_bf16x8_f32(x + (size_t)(t_start - 1u) * INK2_KV_DIM + c8, s2_a, s2_b);
    }

    for (uint32_t t = t_start; t < t_end; ++t) {
        float4 cur_a, cur_b;
        load_bf16x8_f32(x + (size_t)t * INK2_KV_DIM + c8, cur_a, cur_b);
        const float4 dw = __ldg((const float4*)(dyn_w + ((size_t)t * INK2_HKV + h) * 4u));
        const float4 out_a = make_float4(
            (fmaf(sw0_a.x + dw.x, cur_a.x, fmaf(sw1_a.x + dw.y, s2_a.x, fmaf(sw2_a.x + dw.z, s1_a.x, (sw3_a.x + dw.w) * s0_a.x))) + cur_a.x) * INK2_INV_3,
            (fmaf(sw0_a.y + dw.x, cur_a.y, fmaf(sw1_a.y + dw.y, s2_a.y, fmaf(sw2_a.y + dw.z, s1_a.y, (sw3_a.y + dw.w) * s0_a.y))) + cur_a.y) * INK2_INV_3,
            (fmaf(sw0_a.z + dw.x, cur_a.z, fmaf(sw1_a.z + dw.y, s2_a.z, fmaf(sw2_a.z + dw.z, s1_a.z, (sw3_a.z + dw.w) * s0_a.z))) + cur_a.z) * INK2_INV_3,
            (fmaf(sw0_a.w + dw.x, cur_a.w, fmaf(sw1_a.w + dw.y, s2_a.w, fmaf(sw2_a.w + dw.z, s1_a.w, (sw3_a.w + dw.w) * s0_a.w))) + cur_a.w) * INK2_INV_3);
        const float4 out_b = make_float4(
            (fmaf(sw0_b.x + dw.x, cur_b.x, fmaf(sw1_b.x + dw.y, s2_b.x, fmaf(sw2_b.x + dw.z, s1_b.x, (sw3_b.x + dw.w) * s0_b.x))) + cur_b.x) * INK2_INV_3,
            (fmaf(sw0_b.y + dw.x, cur_b.y, fmaf(sw1_b.y + dw.y, s2_b.y, fmaf(sw2_b.y + dw.z, s1_b.y, (sw3_b.y + dw.w) * s0_b.y))) + cur_b.y) * INK2_INV_3,
            (fmaf(sw0_b.z + dw.x, cur_b.z, fmaf(sw1_b.z + dw.y, s2_b.z, fmaf(sw2_b.z + dw.z, s1_b.z, (sw3_b.z + dw.w) * s0_b.z))) + cur_b.z) * INK2_INV_3,
            (fmaf(sw0_b.w + dw.x, cur_b.w, fmaf(sw1_b.w + dw.y, s2_b.w, fmaf(sw2_b.w + dw.z, s1_b.w, (sw3_b.w + dw.w) * s0_b.w))) + cur_b.w) * INK2_INV_3);
        *(uint4*)(out + (size_t)t * INK2_KV_DIM + c8) = pack_bf16x8(out_a, out_b);
        s0_a = s1_a; s0_b = s1_b;
        s1_a = s2_a; s1_b = s2_b;
        s2_a = cur_a; s2_b = cur_b;
    }
}

void launch_dynamic_sconv_prefill(const __nv_bfloat16* d_x,
                                  const float* d_dyn_w,
                                  const __nv_bfloat16* d_stat_w,
                                  float* d_state,
                                  __nv_bfloat16* d_out,
                                  uint32_t T,
                                  cudaStream_t stream,
                                  bool write_state,
                                  __nv_bfloat16* d_save_in) {
    if (T == 0u) return;
    if (d_x != d_out && d_save_in == nullptr && T >= 16u) {
        if (T >= 1024u) {
            constexpr uint32_t BT = 128u;
            dim3 grid(INK2_KV_DIM / 256u, (T + BT - 1u) / BT);
            k_dynamic_sconv_prefill_vec8<32u><<<grid, 128, 0, stream>>>(
                d_x, d_dyn_w, d_stat_w, d_state, d_out, T, write_state ? 1 : 0);
        } else {
            constexpr uint32_t BT = 64u;
            dim3 grid(INK2_KV_DIM / 256u, (T + BT - 1u) / BT);
            k_dynamic_sconv_prefill_vec8<16u><<<grid, 128, 0, stream>>>(
                d_x, d_dyn_w, d_stat_w, d_state, d_out, T, write_state ? 1 : 0);
        }
        return;
    }
    k_dynamic_sconv_prefill<<<(INK2_KV_DIM + 127u) / 128u, 128, 0, stream>>>(
        d_x, d_dyn_w, d_stat_w, d_state, d_out, T, write_state ? 1 : 0, d_save_in);
}

__global__ void __launch_bounds__(64) k_dynamic_sconv_decode(const __nv_bfloat16* __restrict__ x,
                                                             const float* __restrict__ dyn_w,
                                                             const __nv_bfloat16* __restrict__ stat_w,
                                                             float* __restrict__ state_pool,
                                                             uint32_t state_stride,
                                                             uint32_t state_offset,
                                                             const uint32_t* __restrict__ slot_ids,
                                                             __nv_bfloat16* __restrict__ out,
                                                             uint32_t B) {
    const uint32_t b = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= INK2_KV_DIM) return;
    const uint32_t h = c >> 7;
    const uint32_t slot = slot_ids ? slot_ids[b] : 0u;
    float* st = state_pool + (size_t)slot * state_stride + state_offset;

    const float sw0 = bf16_to_f32(stat_w[0u * INK2_KV_DIM + c]);
    const float sw1 = bf16_to_f32(stat_w[1u * INK2_KV_DIM + c]);
    const float sw2 = bf16_to_f32(stat_w[2u * INK2_KV_DIM + c]);
    const float sw3 = bf16_to_f32(stat_w[3u * INK2_KV_DIM + c]);

    const float s0 = st[0u * INK2_KV_DIM + c];
    const float s1 = st[1u * INK2_KV_DIM + c];
    const float s2 = st[2u * INK2_KV_DIM + c];
    const float cur = bf16_to_f32(x[(size_t)b * INK2_KV_DIM + c]);

    const float4 dw = *(const float4*)(dyn_w + ((size_t)b * INK2_HKV + h) * 4u);
    const float conv = fmaf(sw0 + dw.x, cur,
                       fmaf(sw1 + dw.y, s2,
                       fmaf(sw2 + dw.z, s1, (sw3 + dw.w) * s0)));
    out[(size_t)b * INK2_KV_DIM + c] = f32_to_bf16((conv + cur) * INK2_INV_3);

    st[0u * INK2_KV_DIM + c] = s1;
    st[1u * INK2_KV_DIM + c] = s2;
    st[2u * INK2_KV_DIM + c] = cur;
}

void launch_dynamic_sconv_decode(const __nv_bfloat16* d_x,
                                 const float* d_dyn_w,
                                 const __nv_bfloat16* d_stat_w,
                                 float* d_state_pool,
                                 uint32_t state_stride,
                                 uint32_t state_offset,
                                 const uint32_t* d_slot_ids,
                                 __nv_bfloat16* d_out,
                                 uint32_t B,
                                 cudaStream_t stream) {
    if (B == 0u) return;
    dim3 grid(INK2_KV_DIM / 64u, B);
    k_dynamic_sconv_decode<<<grid, 64, 0, stream>>>(
        d_x, d_dyn_w, d_stat_w, d_state_pool, state_stride, state_offset, d_slot_ids, d_out, B);
}

/* ============================================================================
 * 7. Vectorized Q / Rel L2Clip + LogScale, and K (L2Clip) / V (UnweightedRMSNorm) Store
 * ============================================================================ */
__global__ void __launch_bounds__(32) k_q_rel_norm(const __nv_bfloat16* __restrict__ q_in,
                                                   const __nv_bfloat16* __restrict__ q_scale,
                                                   __nv_bfloat16* __restrict__ q_out,
                                                   const __nv_bfloat16* __restrict__ r_in,
                                                   const __nv_bfloat16* __restrict__ r_scale,
                                                   __nv_bfloat16* __restrict__ r_out,
                                                   const uint32_t* __restrict__ pos,
                                                   int is_full,
                                                   uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HQ) return;

    const float tau = is_full ? dev_log_scale(pos[m]) : 1.0f;

    /* Q head: 128 dims -> 4 dims/lane via 64-bit uint2 loads/stores */
    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D + lane * 4u;
    const size_t qs_off = (size_t)h * INK2_D + lane * 4u;
    const float4 qi = load_bf16x4_f32(q_in + q_off);
    const float4 qs = load_bf16x4_f32(q_scale + qs_off);
    float4 qv = make_float4(qi.x * qs.x, qi.y * qs.y, qi.z * qs.z, qi.w * qs.w);
    const float q_norm = sqrtf(warp_sum(dot4(qv, qv)));
    const float q_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (q_norm + 1.0e-6f));
    if (is_full) {
        qv.x = bf16_to_f32(f32_to_bf16(qv.x * q_clip)) * tau;
        qv.y = bf16_to_f32(f32_to_bf16(qv.y * q_clip)) * tau;
        qv.z = bf16_to_f32(f32_to_bf16(qv.z * q_clip)) * tau;
        qv.w = bf16_to_f32(f32_to_bf16(qv.w * q_clip)) * tau;
    } else {
        qv.x *= q_clip; qv.y *= q_clip; qv.z *= q_clip; qv.w *= q_clip;
    }
    *(uint2*)(q_out + q_off) = pack_bf16x4(qv);
    if (M >= 128u && lane < 2u && q_in != q_out && ((((uintptr_t)q_in) & 127u) == 0u)) {
        l2_discard_128b((const uint8_t*)(q_in + ((size_t)m * INK2_HQ + h) * INK2_D) + (size_t)lane * 128u);
    }

    /* Rel head: 16 dims -> lanes 0..15 */
    const size_t r_off = ((size_t)m * INK2_HQ + h) * INK2_D_REL;
    const size_t rs_off = (size_t)h * INK2_D_REL;
    float rv = (lane < INK2_D_REL)
                   ? (bf16_to_f32(r_in[r_off + lane]) * bf16_to_f32(r_scale[rs_off + lane]))
                   : 0.0f;
    float r_norm = sqrtf(warp_sum(rv * rv));
    float r_clip = fminf(1.0f, INK2_REL_CLIP_THRESH / (r_norm + 1.0e-6f));
    if (lane < INK2_D_REL) {
        float out_r = is_full ? (bf16_to_f32(f32_to_bf16(rv * r_clip)) * tau) : (rv * r_clip);
        r_out[r_off + lane] = f32_to_bf16(out_r);
    }
}

void launch_q_rel_norm(const __nv_bfloat16* d_q_in,
                       const __nv_bfloat16* d_q_scale,
                       __nv_bfloat16* d_q_out,
                       const __nv_bfloat16* d_r_in,
                       const __nv_bfloat16* d_r_scale,
                       __nv_bfloat16* d_r_out,
                       const uint32_t* d_pos,
                       bool is_full,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HQ, M);
    k_q_rel_norm<<<grid, 32, 0, stream>>>(
        d_q_in, d_q_scale, d_q_out, d_r_in, d_r_scale, d_r_out, d_pos, is_full ? 1 : 0, M);
}

__global__ void __launch_bounds__(32) k_kv_norm_only(const __nv_bfloat16* __restrict__ k_in,
                                                     const __nv_bfloat16* __restrict__ v_in,
                                                     __nv_bfloat16* __restrict__ k_out,
                                                     __nv_bfloat16* __restrict__ v_out,
                                                     uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    const size_t off = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const float4 kv = load_bf16x4_f32(k_in + off);
    const float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (sqrtf(warp_sum(dot4(kv, kv))) + 1.0e-6f));
    *(uint2*)(k_out + off) = pack_bf16x4(make_float4(kv.x * k_clip, kv.y * k_clip, kv.z * k_clip, kv.w * k_clip));

    const float4 vv = load_bf16x4_f32(v_in + off);
    const float v_ir = rsqrtf(warp_sum(dot4(vv, vv)) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    *(uint2*)(v_out + off) = pack_bf16x4(make_float4(vv.x * v_ir, vv.y * v_ir, vv.z * v_ir, vv.w * v_ir));
    if (M >= 128u && lane < 2u) {
        const size_t row_off = ((size_t)m * INK2_HKV + h) * INK2_D;
        if (k_in != k_out && ((((uintptr_t)k_in) & 127u) == 0u)) {
            l2_discard_128b((const uint8_t*)(k_in + row_off) + (size_t)lane * 128u);
        }
        if (v_in != v_out && ((((uintptr_t)v_in) & 127u) == 0u)) {
            l2_discard_128b((const uint8_t*)(v_in + row_off) + (size_t)lane * 128u);
        }
    }
}

void launch_kv_norm_only(const __nv_bfloat16* d_k_in,
                         const __nv_bfloat16* d_v_in,
                         __nv_bfloat16* d_k_out,
                         __nv_bfloat16* d_v_out,
                         uint32_t M,
                         cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_norm_only<<<grid, 32, 0, stream>>>(d_k_in, d_v_in, d_k_out, d_v_out, M);
}

__global__ void k_kv_ring_commit_sliding(const __nv_bfloat16* __restrict__ k_norm,
                                         const __nv_bfloat16* __restrict__ v_norm,
                                         __nv_bfloat16* __restrict__ ring_k,
                                         __nv_bfloat16* __restrict__ ring_v,
                                         uint32_t swa_idx,
                                         uint32_t sess,
                                         uint32_t start_pos,
                                         uint32_t src_start,
                                         uint32_t count) {
    const uint32_t i = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || c >= (INK2_KV_DIM / 8u)) return;
    const uint32_t m = src_start + i;
    const uint32_t rt = (start_pos + m) & (INK2_SWA_WINDOW - 1u);
    const size_t src_off = (size_t)m * (INK2_KV_DIM / 8u) + c;
    const size_t ring_base = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;
    const size_t dst_off = (ring_base + rt) * (INK2_KV_DIM / 8u) + c;
    ((uint4*)ring_k)[dst_off] = ((const uint4*)k_norm)[src_off];
    ((uint4*)ring_v)[dst_off] = ((const uint4*)v_norm)[src_off];
}

void launch_kv_ring_commit_sliding(const __nv_bfloat16* d_k_norm,
                                   const __nv_bfloat16* d_v_norm,
                                   __nv_bfloat16* d_ring_k,
                                   __nv_bfloat16* d_ring_v,
                                   uint32_t swa_idx,
                                   uint32_t sess,
                                   uint32_t start_pos,
                                   uint32_t M,
                                   cudaStream_t stream) {
    if (M == 0u) return;
    const uint32_t count = (M > INK2_SWA_WINDOW) ? INK2_SWA_WINDOW : M;
    const uint32_t src_start = M - count;
    dim3 grid(1u, count);
    k_kv_ring_commit_sliding<<<grid, INK2_KV_DIM / 8u, 0, stream>>>(
        d_k_norm, d_v_norm, d_ring_k, d_ring_v, swa_idx, sess, start_pos, src_start, count);
}

__global__ void __launch_bounds__(32) k_kv_norm_store_sliding(const __nv_bfloat16* __restrict__ k_in,
                                                              const __nv_bfloat16* __restrict__ v_in,
                                                              __nv_bfloat16* __restrict__ ring_k,
                                                              __nv_bfloat16* __restrict__ ring_v,
                                                              uint32_t swa_idx,
                                                              const uint32_t* __restrict__ slot_ids,
                                                              const uint32_t* __restrict__ pos,
                                                              uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    const uint32_t slot = slot_ids ? slot_ids[m] : 0u;
    const uint32_t ring_t = pos[m] & (INK2_SWA_WINDOW - 1u);

    const size_t src_off = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t dst_off = (((((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + ring_t)
                             * INK2_HKV) + h) * INK2_D + lane * 4u;

    const float4 kv = load_bf16x4_f32(k_in + src_off);
    const float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (sqrtf(warp_sum(dot4(kv, kv))) + 1.0e-6f));
    *(uint2*)(ring_k + dst_off) = pack_bf16x4(make_float4(kv.x * k_clip, kv.y * k_clip, kv.z * k_clip, kv.w * k_clip));

    const float4 vv = load_bf16x4_f32(v_in + src_off);
    const float v_ir = rsqrtf(warp_sum(dot4(vv, vv)) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    *(uint2*)(ring_v + dst_off) = pack_bf16x4(make_float4(vv.x * v_ir, vv.y * v_ir, vv.z * v_ir, vv.w * v_ir));
}

void launch_kv_norm_store_sliding(const __nv_bfloat16* d_k_in,
                                  const __nv_bfloat16* d_v_in,
                                  __nv_bfloat16* d_ring_k,
                                  __nv_bfloat16* d_ring_v,
                                  uint32_t swa_idx,
                                  const uint32_t* d_slot_ids,
                                  const uint32_t* d_pos,
                                  uint32_t M,
                                  cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_norm_store_sliding<<<grid, 32, 0, stream>>>(
        d_k_in, d_v_in, d_ring_k, d_ring_v, swa_idx, d_slot_ids, d_pos, M);
}

__global__ void __launch_bounds__(32) k_kv_norm_store_full(const __nv_bfloat16* __restrict__ k_in,
                                                           const __nv_bfloat16* __restrict__ v_in,
                                                           __nv_bfloat16* __restrict__ pool_k,
                                                           __nv_bfloat16* __restrict__ pool_v,
                                                           uint32_t full_idx,
                                                           const int32_t* __restrict__ page_tables,
                                                           uint32_t max_pages_per_seq,
                                                           const uint32_t* __restrict__ slot_ids,
                                                           const uint32_t* __restrict__ pos,
                                                           uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    const uint32_t slot = slot_ids ? slot_ids[m] : 0u;
    const uint32_t p = pos[m];
    const uint32_t lpage = p / INK2_KV_PAGE_TOKENS;
    const uint32_t poff  = p & (INK2_KV_PAGE_TOKENS - 1u);
    const int32_t  ppage = page_tables[(size_t)slot * max_pages_per_seq + lpage];

    const size_t src_off = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t dst_off = (((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + poff)
                             * INK2_HKV) + h) * INK2_D + lane * 4u;

    const float4 kv = load_bf16x4_f32(k_in + src_off);
    const float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (sqrtf(warp_sum(dot4(kv, kv))) + 1.0e-6f));
    *(uint2*)(pool_k + dst_off) = pack_bf16x4(make_float4(kv.x * k_clip, kv.y * k_clip, kv.z * k_clip, kv.w * k_clip));

    const float4 vv = load_bf16x4_f32(v_in + src_off);
    const float v_ir = rsqrtf(warp_sum(dot4(vv, vv)) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    *(uint2*)(pool_v + dst_off) = pack_bf16x4(make_float4(vv.x * v_ir, vv.y * v_ir, vv.z * v_ir, vv.w * v_ir));
}

void launch_kv_norm_store_full(const __nv_bfloat16* d_k_in,
                               const __nv_bfloat16* d_v_in,
                               __nv_bfloat16* d_pool_k,
                               __nv_bfloat16* d_pool_v,
                               uint32_t full_idx,
                               const int32_t* d_page_tables,
                               uint32_t max_pages_per_seq,
                               const uint32_t* d_slot_ids,
                               const uint32_t* d_pos,
                               uint32_t M,
                               cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_norm_store_full<<<grid, 32, 0, stream>>>(
        d_k_in, d_v_in, d_pool_k, d_pool_v, full_idx, d_page_tables, max_pages_per_seq, d_slot_ids, d_pos, M);
}

/* ============================================================================
 * 8. Vectorized Relative Position Bias Logits: R[M, 24, 16] @ proj[16, 1024]
 *    48 CTAs for M=1 (2 CTAs/head x 24 heads), 128 threads x 4 cols = 512 cols/CTA!
 * ============================================================================ */
__global__ void __launch_bounds__(128) k_rel_logits(const __nv_bfloat16* __restrict__ r,
                                                    const __nv_bfloat16* __restrict__ proj,
                                                    __nv_bfloat16* __restrict__ out,
                                                    uint32_t M) {
    const uint32_t m    = blockIdx.y;
    const uint32_t h    = blockIdx.x >> 1;
    const uint32_t half = blockIdx.x & 1u;
    if (m >= M || h >= INK2_HQ) return;

    __shared__ float sr[INK2_D_REL];
    const __nv_bfloat16* rp = r + ((size_t)m * INK2_HQ + h) * INK2_D_REL;
    if (threadIdx.x < INK2_D_REL) {
        sr[threadIdx.x] = bf16_to_f32(rp[threadIdx.x]);
    }
    __syncthreads();

    const uint32_t d4 = half * 512u + threadIdx.x * 4u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < INK2_D_REL; ++k) {
        const float rv = sr[k];
        const uint2 pv = *(const uint2*)(proj + k * INK2_REL_EXTENT + d4);
        a0 = fmaf(rv, bf16x2_lo_f32(pv.x), a0);
        a1 = fmaf(rv, bf16x2_hi_f32(pv.x), a1);
        a2 = fmaf(rv, bf16x2_lo_f32(pv.y), a2);
        a3 = fmaf(rv, bf16x2_hi_f32(pv.y), a3);
    }
    __nv_bfloat16* dst = out + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT + d4;
    *(uint2*)dst = pack_bf16x4(make_float4(a0, a1, a2, a3));
}

void launch_rel_logits(const __nv_bfloat16* d_r,
                       const __nv_bfloat16* d_proj,
                       __nv_bfloat16* d_rel_logits,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HQ * 2u, M);
    k_rel_logits<<<grid, 128, 0, stream>>>(d_r, d_proj, d_rel_logits, M);
}

/* ============================================================================
 * 9. Attention:
 *    A) Exact-FP32 Tiled Shared-Memory FlashAttention (M >= 16)
 *       - 6 warps (192 threads = 12 half-warps) per CTA:
 *         1 KV head x 3 GQA heads x B_q=8 Q tokens = 24 Q vectors sharing every B_k=16 KV tile!
 *       - Cooperatively loads 16x128 K and 16x128 V into SMEM ONCE per tile (24x KV reuse!)
 *       - 100% exact FP32 Q@K^T, online softmax, per-token sink, rel_logits, P@V, sigmoid gate
 *       - B_k=16 matches INK2_KV_PAGE_TOKENS=16 1-to-1 for full paged attention!
 *    B) Multi-Warp (16 half-warps, parallel-expf epilogue) 128-bit Sliding Decode Attention
 *    C) Split-K=4 (96 CTAs = 2 CTAs/SM across all 48 SMs, parallel-expf epilogue) Full Decode
 * ============================================================================ */

/* 9A. Unified SM121 BF16 Tensor-Core Sliding-Window FlashAttention-2 Prefill:
 *     - Supports BF16 ring (KV_MODE=0), FP8-G32 ring (KV_MODE=1), and FP8-G128 ring (KV_MODE=2)
 *     - Supports Singleton (IS_RAGGED=false) and Ragged Multi-Session (IS_RAGGED=true)
 *     - Past tokens (kp < seg_pos_base) read from ring[kp & 1023]; current chunk from BF16 chunk_k/v
 *     - BQ_TOK in {16, 32, 64} -> NWARPS = 3 * (BQ_TOK / 16) in {3, 6, 12} (GQA=3 KV reuse)
 *     - XOR-swizzled dynamic SMEM (28 / 40 / 64 KiB), STACK:0 LOCAL:0 */
static constexpr uint32_t INK2_SWA_KV_BF16     = 0u;
static constexpr uint32_t INK2_SWA_KV_FP8_G32  = 1u;
static constexpr uint32_t INK2_SWA_KV_FP8_G128 = 2u;

static __device__ __forceinline__ uint32_t ld_nc_pf256_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <uint32_t KV_MODE, bool IS_RAGGED, uint32_t BQ_TOK, bool FUSE_REL = false>
__global__ void __launch_bounds__((BQ_TOK == 64u) ? 384 : ((BQ_TOK == 32u) ? 192 : 96),
                                  (BQ_TOK == 64u) ? 1 : 2)
k_attn_sliding_prefill_tc(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ ring_k_raw,
    const void* __restrict__ ring_v_raw,
    const void* __restrict__ ring_k_scale_raw,
    const void* __restrict__ ring_v_scale_raw,
    const __nv_bfloat16* __restrict__ chunk_k,
    const __nv_bfloat16* __restrict__ chunk_v,
    uint32_t swa_idx,
    uint32_t sess_or_nseg,
    uint32_t start_pos_or_zero,
    const uint32_t* __restrict__ seg_slot,
    const uint32_t* __restrict__ seg_start_m,
    const uint32_t* __restrict__ seg_len,
    const uint32_t* __restrict__ seg_start_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ rel_proj,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t M_or_zero)
{
    constexpr uint32_t Q_SUBS    = BQ_TOK / 16u;
    constexpr uint32_t NWARPS    = INK2_GQA * Q_SUBS;
    constexpr uint32_t NTHREADS  = NWARPS * 32u;
    constexpr uint32_t Q_ROWS    = NWARPS * 16u;
    constexpr uint32_t P_COLS    = (BQ_TOK == 64u) ? 104u : ((BQ_TOK == 32u) ? 72u : 56u);
    constexpr uint32_t P_CHUNKS8 = P_COLS / 8u;

    extern __shared__ uint4 s_mem[];
    uint4* s_q      = s_mem;                            /* [Q_ROWS][16] */
    uint4* s_k      = s_q + (size_t)Q_ROWS * 16u;       /* [32][16] */
    uint4* s_v      = s_k + 32u * 16u;                  /* [32][16] */
    uint4* s_proj_T = s_v + 32u * 16u;                  /* [P_COLS][3] when FUSE_REL */

    const uint32_t kvh  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t w    = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (kvh >= INK2_HKV) return;

    uint32_t tile_start_m = 0u;
    uint32_t tile_valid_n = 0u;
    uint32_t seg_pos_base = 0u;
    uint32_t chunk_base_m = 0u;
    uint32_t tile_pos0    = 0u;
    uint32_t sess         = 0u;
    uint32_t seg_m_len    = 0u;

    if constexpr (IS_RAGGED) {
        const uint32_t s = blockIdx.z;
        if (s >= sess_or_nseg) return;
        const uint32_t slen   = seg_len[s];
        const uint32_t l_base = blockIdx.y * BQ_TOK;
        if (l_base >= slen) return;
        chunk_base_m = seg_start_m[s];
        tile_start_m = chunk_base_m + l_base;
        tile_valid_n = (l_base + BQ_TOK <= slen) ? BQ_TOK : (slen - l_base);
        seg_pos_base = seg_start_pos[s];
        tile_pos0    = seg_pos_base + l_base;
        sess         = seg_slot ? seg_slot[s] : 0u;
        seg_m_len    = slen;
    } else {
        const uint32_t m_base = blockIdx.y * BQ_TOK;
        if (m_base >= M_or_zero) return;
        chunk_base_m = 0u;
        tile_start_m = m_base;
        tile_valid_n = (m_base + BQ_TOK <= M_or_zero) ? BQ_TOK : (M_or_zero - m_base);
        seg_pos_base = start_pos_or_zero;
        tile_pos0    = seg_pos_base + m_base;
        sess         = sess_or_nseg;
        seg_m_len    = M_or_zero;
    }
    const bool do_discard = (seg_m_len >= 128u);

    /* Cooperative load of Q[NWARPS*16][128] into XOR-swizzled s_q */
    for (uint32_t idx = tid; idx < Q_ROWS * 16u; idx += NTHREADS) {
        const uint32_t q_row = idx >> 4;
        const uint32_t c     = idx & 15u;
        const uint32_t qw    = q_row >> 4;
        const uint32_t r16   = q_row & 15u;
        const uint32_t g     = qw / Q_SUBS;
        const uint32_t sub   = qw % Q_SUBS;
        const uint32_t tok   = sub * 16u + r16;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (tok < tile_valid_n) {
            const uint32_t mm = tile_start_m + tok;
            const uint32_t qh = kvh * INK2_GQA + g;
            qv = *(const uint4*)(q + ((size_t)mm * INK2_HQ + qh) * INK2_D + c * 8u);
        }
        s_q[q_row * 16u + (c ^ (q_row & 7u))] = qv;
    }

    const uint32_t gqa_off      = w / Q_SUBS;  /* 0..2 */
    const uint32_t q_sub        = w % Q_SUBS;  /* 0..Q_SUBS-1 */
    const uint32_t h            = kvh * INK2_GQA + gqa_off;
    const uint32_t group_id     = lane >> 2;   /* 0..7 */
    const uint32_t tid_in_group = lane & 3u;   /* 0..3 */

    const uint32_t tok0   = q_sub * 16u + group_id;
    const uint32_t tok1   = tok0 + 8u;
    const bool valid0     = (tok0 < tile_valid_n);
    const bool valid1     = (tok1 < tile_valid_n);
    const uint32_t m0     = tile_start_m + tok0;
    const uint32_t m1     = tile_start_m + tok1;
    const uint32_t qpos0  = tile_pos0 + tok0;
    const uint32_t qpos1  = tile_pos0 + tok1;

    /* Uniform per-warp sliding-window bounds */
    const uint32_t w_tok_lo    = q_sub * 16u;
    const bool w_has_valid     = (w_tok_lo < tile_valid_n);
    const uint32_t w_tok_hi    = (w_tok_lo + 15u < tile_valid_n) ? (w_tok_lo + 15u) : (tile_valid_n - 1u);
    const bool w_all_valid     = (w_tok_lo + 16u <= tile_valid_n);
    const uint32_t w_min_qpos  = tile_pos0 + w_tok_lo;
    const uint32_t w_max_qpos  = tile_pos0 + w_tok_hi;
    const uint32_t w_k_lo      = (w_min_qpos + 1u > INK2_SWA_WINDOW) ? (w_min_qpos + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t w_k_hi      = w_max_qpos;

    float m_max0 = valid0 ? sinks[(size_t)m0 * INK2_HQ + h] : 0.0f;
    float l_sum0 = 1.0f;
    float m_max1 = valid1 ? sinks[(size_t)m1 * INK2_HQ + h] : 0.0f;
    float l_sum1 = 1.0f;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 16u; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f;
    }

    const uint32_t k_lo      = (tile_pos0 + 1u > INK2_SWA_WINDOW) ? (tile_pos0 + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = tile_pos0 + tile_valid_n - 1u;
    const uint32_t n_ktiles  = (k_hi - k_lo) / 32u + 1u;
    const size_t ring_base   = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    const __nv_bfloat16* relp0 = (!FUSE_REL && valid0) ? (rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
    const __nv_bfloat16* relp1 = (!FUSE_REL && valid1) ? (rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;

    uint4 r0_a = make_uint4(0u, 0u, 0u, 0u), r0_b = make_uint4(0u, 0u, 0u, 0u);
    uint4 r1_a = make_uint4(0u, 0u, 0u, 0u), r1_b = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (FUSE_REL) {
        if (valid0) {
            const __nv_bfloat16* rp0 = rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_D_REL;
            r0_a = *(const uint4*)(rp0);
            r0_b = *(const uint4*)(rp0 + 8u);
        }
        if (valid1) {
            const __nv_bfloat16* rp1 = rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_D_REL;
            r1_a = *(const uint4*)(rp1);
            r1_b = *(const uint4*)(rp1 + 8u);
        }
    }

    uint32_t pref_k_sub = 0xffffffffu;
    uint32_t r0_hi = 0u, r0_lo = 0u, r1_hi = 0u, r1_lo = 0u;
    uint16_t r0_extra = 0u, r1_extra = 0u;
    bool rel_odd = false;
    auto prefetch_rel = [&](uint32_t k_sb) {
        if constexpr (!FUSE_REL) {
            const uint32_t d0_lo = qpos0 - (k_sb + 15u);
            const uint32_t d1_lo = qpos1 - (k_sb + 15u);
            rel_odd = ((d0_lo & 1u) != 0u);
            const uint32_t off_hi = (rel_odd ? 15u : 14u) - tid_in_group * 2u;
            const uint32_t off_lo = (rel_odd ? 7u  : 6u)  - tid_in_group * 2u;
            r0_hi = ld_nc_pf256_u32(relp0 + d0_lo + off_hi);
            r0_lo = ld_nc_pf256_u32(relp0 + d0_lo + off_lo);
            r1_hi = ld_nc_pf256_u32(relp1 + d1_lo + off_hi);
            r1_lo = ld_nc_pf256_u32(relp1 + d1_lo + off_lo);
            if (rel_odd && tid_in_group == 3u) {
                r0_extra = ld_nc_u16(relp0 + d0_lo);
                r1_extra = ld_nc_u16(relp1 + d1_lo);
            }
            pref_k_sub = k_sb;
        }
    };

    __syncthreads(); /* s_q ready */
    if (do_discard && q != out && ((((uintptr_t)q) & 127u) == 0u) && tid_in_group < 2u) {
        if (valid0) {
            l2_discard_128b((const uint8_t*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D) + (size_t)tid_in_group * 128u);
        }
        if (valid1) {
            l2_discard_128b((const uint8_t*)(q + ((size_t)m1 * INK2_HQ + h) * INK2_D) + (size_t)tid_in_group * 128u);
        }
    }

    /* Walk KV tiles high -> low so rel_logits[dist = qpos - kp] streams strictly FORWARD (0 -> 1023),
     * matching L2::256B forward hardware prefetch and stabilizing online-softmax m_max on the first tile! */
    for (uint32_t kt_rev = n_ktiles; kt_rev > 0u; --kt_rev) {
        const uint32_t kt         = kt_rev - 1u;
        const uint32_t k_base     = k_lo + kt * 32u;
        const uint32_t k_tile_end = (k_base + 31u <= k_hi) ? (k_base + 31u) : k_hi;
        const bool all_chunk      = (k_base >= seg_pos_base);
        const bool all_past       = (k_tile_end < seg_pos_base);

        /* Cooperative load of BK=32 keys/vals into XOR-swizzled BF16 s_k and s_v */
        if (all_chunk) {
            for (uint32_t idx = tid; idx < 512u; idx += NTHREADS) {
                const uint32_t r  = idx >> 4;
                const uint32_t c  = idx & 15u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (kp <= k_hi) {
                    const uint32_t cm = chunk_base_m + (kp - seg_pos_base);
                    const size_t off  = ((size_t)cm * INK2_HKV + kvh) * INK2_D + c * 8u;
                    kv = *(const uint4*)(chunk_k + off);
                    vv = *(const uint4*)(chunk_v + off);
                }
                s_k[r * 16u + (c ^ (r & 7u))] = kv;
                s_v[r * 16u + (c ^ (r & 7u))] = vv;
            }
        } else if constexpr (KV_MODE == INK2_SWA_KV_BF16) {
            const __nv_bfloat16* rk = (const __nv_bfloat16*)ring_k_raw;
            const __nv_bfloat16* rv = (const __nv_bfloat16*)ring_v_raw;
            for (uint32_t idx = tid; idx < 512u; idx += NTHREADS) {
                const uint32_t r  = idx >> 4;
                const uint32_t c  = idx & 15u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (kp <= k_hi) {
                    if (kp < seg_pos_base) {
                        const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
                        const size_t off  = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + c * 8u;
                        kv = *(const uint4*)(rk + off);
                        vv = *(const uint4*)(rv + off);
                    } else {
                        const uint32_t cm = chunk_base_m + (kp - seg_pos_base);
                        const size_t off  = ((size_t)cm * INK2_HKV + kvh) * INK2_D + c * 8u;
                        kv = *(const uint4*)(chunk_k + off);
                        vv = *(const uint4*)(chunk_v + off);
                    }
                }
                s_k[r * 16u + (c ^ (r & 7u))] = kv;
                s_v[r * 16u + (c ^ (r & 7u))] = vv;
            }
        } else if (all_past) {
            const __nv_fp8_e4m3* rk = (const __nv_fp8_e4m3*)ring_k_raw;
            const __nv_fp8_e4m3* rv = (const __nv_fp8_e4m3*)ring_v_raw;
            for (uint32_t idx = tid; idx < 256u; idx += NTHREADS) {
                const uint32_t r   = idx >> 3;
                const uint32_t c8  = idx & 7u;
                const uint32_t kp  = k_base + r;
                const uint32_t sw0 = (c8 * 2u) ^ (r & 7u);
                const uint32_t sw1 = (c8 * 2u + 1u) ^ (r & 7u);
                if (kp <= k_hi) {
                    const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                    const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                    const size_t off      = head_idx * INK2_D + c8 * 16u;
                    const uint4 k_raw     = *(const uint4*)(rk + off);
                    const uint4 v_raw     = *(const uint4*)(rv + off);
                    float ks, vs;
                    if constexpr (KV_MODE == INK2_SWA_KV_FP8_G32) {
                        const __half* rks = (const __half*)ring_k_scale_raw;
                        const __half* rvs = (const __half*)ring_v_scale_raw;
                        ks = __half2float(__ldg(&rks[head_idx * 4u + (c8 >> 1)]));
                        vs = __half2float(__ldg(&rvs[head_idx * 4u + (c8 >> 1)]));
                    } else {
                        const float* rks = (const float*)ring_k_scale_raw;
                        const float* rvs = (const float*)ring_v_scale_raw;
                        ks = __ldg(&rks[head_idx]);
                        vs = __ldg(&rvs[head_idx]);
                    }
                    s_k[r * 16u + sw0] = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.x, k_raw.y), ks);
                    s_k[r * 16u + sw1] = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.z, k_raw.w), ks);
                    s_v[r * 16u + sw0] = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.x, v_raw.y), vs);
                    s_v[r * 16u + sw1] = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.z, v_raw.w), vs);
                } else {
                    s_k[r * 16u + sw0] = make_uint4(0u, 0u, 0u, 0u);
                    s_k[r * 16u + sw1] = make_uint4(0u, 0u, 0u, 0u);
                    s_v[r * 16u + sw0] = make_uint4(0u, 0u, 0u, 0u);
                    s_v[r * 16u + sw1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            /* Straddle tile (at most one per CTA): kp < seg_pos_base from FP8 ring, kp >= seg_pos_base from BF16 chunk */
            const __nv_fp8_e4m3* rk = (const __nv_fp8_e4m3*)ring_k_raw;
            const __nv_fp8_e4m3* rv = (const __nv_fp8_e4m3*)ring_v_raw;
            for (uint32_t idx = tid; idx < 256u; idx += NTHREADS) {
                const uint32_t r   = idx >> 3;
                const uint32_t c8  = idx & 7u;
                const uint32_t kp  = k_base + r;
                const uint32_t sw0 = (c8 * 2u) ^ (r & 7u);
                const uint32_t sw1 = (c8 * 2u + 1u) ^ (r & 7u);
                if (kp <= k_hi) {
                    if (kp < seg_pos_base) {
                        const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                        const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                        const size_t off      = head_idx * INK2_D + c8 * 16u;
                        const uint4 k_raw     = *(const uint4*)(rk + off);
                        const uint4 v_raw     = *(const uint4*)(rv + off);
                        float ks, vs;
                        if constexpr (KV_MODE == INK2_SWA_KV_FP8_G32) {
                            const __half* rks = (const __half*)ring_k_scale_raw;
                            const __half* rvs = (const __half*)ring_v_scale_raw;
                            ks = __half2float(__ldg(&rks[head_idx * 4u + (c8 >> 1)]));
                            vs = __half2float(__ldg(&rvs[head_idx * 4u + (c8 >> 1)]));
                        } else {
                            const float* rks = (const float*)ring_k_scale_raw;
                            const float* rvs = (const float*)ring_v_scale_raw;
                            ks = __ldg(&rks[head_idx]);
                            vs = __ldg(&rvs[head_idx]);
                        }
                        s_k[r * 16u + sw0] = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.x, k_raw.y), ks);
                        s_k[r * 16u + sw1] = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.z, k_raw.w), ks);
                        s_v[r * 16u + sw0] = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.x, v_raw.y), vs);
                        s_v[r * 16u + sw1] = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.z, v_raw.w), vs);
                    } else {
                        const uint32_t cm = chunk_base_m + (kp - seg_pos_base);
                        const size_t off  = ((size_t)cm * INK2_HKV + kvh) * INK2_D + c8 * 16u;
                        s_k[r * 16u + sw0] = *(const uint4*)(chunk_k + off);
                        s_k[r * 16u + sw1] = *(const uint4*)(chunk_k + off + 8u);
                        s_v[r * 16u + sw0] = *(const uint4*)(chunk_v + off);
                        s_v[r * 16u + sw1] = *(const uint4*)(chunk_v + off + 8u);
                    }
                } else {
                    s_k[r * 16u + sw0] = make_uint4(0u, 0u, 0u, 0u);
                    s_k[r * 16u + sw1] = make_uint4(0u, 0u, 0u, 0u);
                    s_v[r * 16u + sw0] = make_uint4(0u, 0u, 0u, 0u);
                    s_v[r * 16u + sw1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        uint32_t d_aligned = 0u;
        if constexpr (FUSE_REL) {
            const int d_lo_signed  = (int)tile_pos0 - (int)k_tile_end;
            const uint32_t d_start = (d_lo_signed > 0) ? (uint32_t)d_lo_signed : 0u;
            d_aligned = d_start & ~7u;
            uint16_t* sp16 = (uint16_t*)s_proj_T;
            for (uint32_t idx = tid; idx < 16u * P_CHUNKS8; idx += NTHREADS) {
                const uint32_t rk    = idx / P_CHUNKS8;
                const uint32_t c8    = idx - rk * P_CHUNKS8;
                const uint32_t d_col = d_aligned + c8 * 8u;
                const uint4 pv = (d_col < INK2_REL_EXTENT)
                    ? *(const uint4*)(rel_proj + (size_t)rk * INK2_REL_EXTENT + d_col)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t d0 = c8 * 8u;
                sp16[(d0 + 0u) * 24u + rk] = (uint16_t)(pv.x & 0xFFFFu);
                sp16[(d0 + 1u) * 24u + rk] = (uint16_t)(pv.x >> 16);
                sp16[(d0 + 2u) * 24u + rk] = (uint16_t)(pv.y & 0xFFFFu);
                sp16[(d0 + 3u) * 24u + rk] = (uint16_t)(pv.y >> 16);
                sp16[(d0 + 4u) * 24u + rk] = (uint16_t)(pv.z & 0xFFFFu);
                sp16[(d0 + 5u) * 24u + rk] = (uint16_t)(pv.z >> 16);
                sp16[(d0 + 6u) * 24u + rk] = (uint16_t)(pv.w & 0xFFFFu);
                sp16[(d0 + 7u) * 24u + rk] = (uint16_t)(pv.w >> 16);
            }
        }
        __syncthreads();

        if (w_has_valid && k_base <= w_k_hi && k_base + 31u >= w_k_lo) {
            const uint32_t q_ld_r = w * 16u + (lane & 15u);
            #pragma unroll 1
            for (int sub_i = 1; sub_i >= 0; --sub_i) {
                const uint32_t sub        = (uint32_t)sub_i;
                const uint32_t k_sub_base = k_base + sub * 16u;
                if (k_sub_base > w_k_hi || k_sub_base + 15u < w_k_lo) continue;

                /* Software-pipelined rel_logits prefetch: normally issued BEFORE previous P@V (~700 cycles ahead) */
                const bool full_inside = w_all_valid
                                      && (k_sub_base + 15u <= w_min_qpos)
                                      && (w_max_qpos - k_sub_base < INK2_SWA_WINDOW);
                if constexpr (!FUSE_REL) {
                    if (full_inside && pref_k_sub != k_sub_base) {
                        prefetch_rel(k_sub_base);
                    }
                }

                /* 1. Tensor-Core S[16, 16] = Q[16, 128] @ K[16, 128]^T */
                const uint32_t k_ld_r = sub * 16u + ((lane >> 4) << 3) + (lane & 7u);
                float s0_0 = 0.f, s1_0 = 0.f, s2_0 = 0.f, s3_0 = 0.f;
                float s0_1 = 0.f, s1_1 = 0.f, s2_1 = 0.f, s3_1 = 0.f;
                #pragma unroll
                for (uint32_t k_step = 0u; k_step < 8u; ++k_step) {
                    uint32_t qa0, qa1, qa2, qa3;
                    const uint32_t q_ld_c = k_step * 2u + (lane >> 4);
                    ldmatrix_x4(qa0, qa1, qa2, qa3, &s_q[q_ld_r * 16u + (q_ld_c ^ (q_ld_r & 7u))]);

                    uint32_t kb0, kb1, kb2, kb3;
                    const uint32_t k_ld_c = k_step * 2u + ((lane >> 3) & 1u);
                    ldmatrix_x4(kb0, kb1, kb2, kb3, &s_k[k_ld_r * 16u + (k_ld_c ^ (k_ld_r & 7u))]);
                    mma_m16n8k16_bf16_f32(s0_0, s1_0, s2_0, s3_0, qa0, qa1, qa2, qa3, kb0, kb1);
                    mma_m16n8k16_bf16_f32(s0_1, s1_1, s2_1, s3_1, qa0, qa1, qa2, qa3, kb2, kb3);
                }

                /* 2. Scale + SWA Mask + RelBias + Online Softmax */
                if (full_inside) {
                    float rb0_e0, rb0_o0, rb0_e1, rb0_o1;
                    float rb1_e0, rb1_o0, rb1_e1, rb1_o1;
                    if constexpr (FUSE_REL) {
                        const uint32_t o_e0   = (qpos0 - (k_sub_base + tid_in_group * 2u)) - d_aligned;
                        const uint32_t o_o0   = o_e0 - 1u;
                        const uint32_t o_e1   = o_e0 - 8u;
                        const uint32_t o_o1   = o_e0 - 9u;
                        const uint32_t o_hi_e = o_e0 + 8u;
                        const uint32_t o_hi_o = o_e0 + 7u;

                        const uint4 pe0_a = s_proj_T[o_e0 * 3u + 0u],   pe0_b = s_proj_T[o_e0 * 3u + 1u];
                        const uint4 po0_a = s_proj_T[o_o0 * 3u + 0u],   po0_b = s_proj_T[o_o0 * 3u + 1u];
                        const uint4 pe1_a = s_proj_T[o_e1 * 3u + 0u],   pe1_b = s_proj_T[o_e1 * 3u + 1u];
                        const uint4 po1_a = s_proj_T[o_o1 * 3u + 0u],   po1_b = s_proj_T[o_o1 * 3u + 1u];
                        const uint4 phe_a = s_proj_T[o_hi_e * 3u + 0u], phe_b = s_proj_T[o_hi_e * 3u + 1u];
                        const uint4 pho_a = s_proj_T[o_hi_o * 3u + 0u], pho_b = s_proj_T[o_hi_o * 3u + 1u];

                        rb0_e0 = bf16_dot16_u4_bf16rn(r0_a, r0_b, pe0_a, pe0_b);
                        rb0_o0 = bf16_dot16_u4_bf16rn(r0_a, r0_b, po0_a, po0_b);
                        rb0_e1 = bf16_dot16_u4_bf16rn(r0_a, r0_b, pe1_a, pe1_b);
                        rb0_o1 = bf16_dot16_u4_bf16rn(r0_a, r0_b, po1_a, po1_b);

                        rb1_e0 = bf16_dot16_u4_bf16rn(r1_a, r1_b, phe_a, phe_b);
                        rb1_o0 = bf16_dot16_u4_bf16rn(r1_a, r1_b, pho_a, pho_b);
                        rb1_e1 = bf16_dot16_u4_bf16rn(r1_a, r1_b, pe0_a, pe0_b);
                        rb1_o1 = bf16_dot16_u4_bf16rn(r1_a, r1_b, po0_a, po0_b);
                    } else {
                        const uint32_t r0_hi_n = __shfl_down_sync(0xffffffffu, r0_hi, 1);
                        const uint32_t r0_lo_n = __shfl_down_sync(0xffffffffu, r0_lo, 1);
                        const uint32_t r0_lo_0 = __shfl_sync(0xffffffffu, r0_lo, (int)(lane & ~3u));
                        const uint32_t r1_hi_n = __shfl_down_sync(0xffffffffu, r1_hi, 1);
                        const uint32_t r1_lo_n = __shfl_down_sync(0xffffffffu, r1_lo, 1);
                        const uint32_t r1_lo_0 = __shfl_sync(0xffffffffu, r1_lo, (int)(lane & ~3u));

                        rb0_e0 = rel_odd ? bf16x2_lo_f32(r0_hi) : bf16x2_hi_f32(r0_hi);
                        rb0_o0 = rel_odd ? bf16x2_hi_f32((tid_in_group < 3u) ? r0_hi_n : r0_lo_0)
                                         : bf16x2_lo_f32(r0_hi);
                        rb0_e1 = rel_odd ? bf16x2_lo_f32(r0_lo) : bf16x2_hi_f32(r0_lo);
                        rb0_o1 = rel_odd ? ((tid_in_group < 3u) ? bf16x2_hi_f32(r0_lo_n)
                                                                : bf16x2_lo_f32((uint32_t)r0_extra))
                                         : bf16x2_lo_f32(r0_lo);

                        rb1_e0 = rel_odd ? bf16x2_lo_f32(r1_hi) : bf16x2_hi_f32(r1_hi);
                        rb1_o0 = rel_odd ? bf16x2_hi_f32((tid_in_group < 3u) ? r1_hi_n : r1_lo_0)
                                         : bf16x2_lo_f32(r1_hi);
                        rb1_e1 = rel_odd ? bf16x2_lo_f32(r1_lo) : bf16x2_hi_f32(r1_lo);
                        rb1_o1 = rel_odd ? ((tid_in_group < 3u) ? bf16x2_hi_f32(r1_lo_n)
                                                                : bf16x2_lo_f32((uint32_t)r1_extra))
                                         : bf16x2_lo_f32(r1_lo);
                    }
                    s0_0 = fmaf(s0_0, INK2_INV_SQRT_D, rb0_e0);
                    s1_0 = fmaf(s1_0, INK2_INV_SQRT_D, rb0_o0);
                    s0_1 = fmaf(s0_1, INK2_INV_SQRT_D, rb0_e1);
                    s1_1 = fmaf(s1_1, INK2_INV_SQRT_D, rb0_o1);
                    const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
                    const float nm0    = fmaxf(m_max0, tm0);
                    const float al0    = exp2f((m_max0 - nm0) * INK2_LOG2E);
                    const float nm0_l2 = nm0 * INK2_LOG2E;
                    s0_0 = exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2));
                    s1_0 = exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2));
                    s0_1 = exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2));
                    s1_1 = exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2));
                    l_sum0 = fmaf(l_sum0, al0, quad_sum((s0_0 + s1_0) + (s0_1 + s1_1)));
                    m_max0 = nm0;

                    s2_0 = fmaf(s2_0, INK2_INV_SQRT_D, rb1_e0);
                    s3_0 = fmaf(s3_0, INK2_INV_SQRT_D, rb1_o0);
                    s2_1 = fmaf(s2_1, INK2_INV_SQRT_D, rb1_e1);
                    s3_1 = fmaf(s3_1, INK2_INV_SQRT_D, rb1_o1);
                    const float tm1    = quad_max(fmaxf(fmaxf(s2_0, s3_0), fmaxf(s2_1, s3_1)));
                    const float nm1    = fmaxf(m_max1, tm1);
                    const float al1    = exp2f((m_max1 - nm1) * INK2_LOG2E);
                    const float nm1_l2 = nm1 * INK2_LOG2E;
                    s2_0 = exp2f(fmaf(s2_0, INK2_LOG2E, -nm1_l2));
                    s3_0 = exp2f(fmaf(s3_0, INK2_LOG2E, -nm1_l2));
                    s2_1 = exp2f(fmaf(s2_1, INK2_LOG2E, -nm1_l2));
                    s3_1 = exp2f(fmaf(s3_1, INK2_LOG2E, -nm1_l2));
                    l_sum1 = fmaf(l_sum1, al1, quad_sum((s2_0 + s3_0) + (s2_1 + s3_1)));
                    m_max1 = nm1;

                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 16u; ++nt) {
                        o0[nt] *= al0; o1[nt] *= al0;
                        o2[nt] *= al1; o3[nt] *= al1;
                    }
                } else {
                    const uint32_t kp0_e = k_sub_base + tid_in_group * 2u;
                    const uint32_t kp0_o = kp0_e + 1u;
                    const uint32_t kp1_e = kp0_e + 8u;
                    const uint32_t kp1_o = kp1_e + 1u;

                    auto mask_swa = [&](float raw, bool val, uint32_t qpos, uint32_t kp,
                                        const __nv_bfloat16* relp, const uint4& ra, const uint4& rb) -> float {
                        if (!val || kp > qpos) return -FLT_MAX;
                        const uint32_t dist = qpos - kp;
                        if (dist >= INK2_SWA_WINDOW) return -FLT_MAX;
                        if constexpr (FUSE_REL) {
                            const uint32_t off = dist - d_aligned;
                            return fmaf(raw, INK2_INV_SQRT_D,
                                        bf16_dot16_u4_bf16rn(ra, rb, s_proj_T[off * 3u + 0u], s_proj_T[off * 3u + 1u]));
                        } else {
                            return fmaf(raw, INK2_INV_SQRT_D, bf16_to_f32(__ldg(relp + dist)));
                        }
                    };

                    s0_0 = mask_swa(s0_0, valid0, qpos0, kp0_e, relp0, r0_a, r0_b);
                    s1_0 = mask_swa(s1_0, valid0, qpos0, kp0_o, relp0, r0_a, r0_b);
                    s0_1 = mask_swa(s0_1, valid0, qpos0, kp1_e, relp0, r0_a, r0_b);
                    s1_1 = mask_swa(s1_1, valid0, qpos0, kp1_o, relp0, r0_a, r0_b);
                    const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
                    const bool active0 = (tm0 > -1.0e30f);
                    const float nm0    = active0 ? fmaxf(m_max0, tm0) : m_max0;
                    const float al0    = active0 ? exp2f((m_max0 - nm0) * INK2_LOG2E) : 1.0f;
                    const float nm0_l2 = nm0 * INK2_LOG2E;
                    s0_0 = (s0_0 > -1.0e30f) ? exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
                    s1_0 = (s1_0 > -1.0e30f) ? exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
                    s0_1 = (s0_1 > -1.0e30f) ? exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
                    s1_1 = (s1_1 > -1.0e30f) ? exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
                    const float rs0 = quad_sum((s0_0 + s1_0) + (s0_1 + s1_1));
                    if (active0) {
                        l_sum0 = fmaf(l_sum0, al0, rs0);
                        m_max0 = nm0;
                        #pragma unroll
                        for (uint32_t nt = 0u; nt < 16u; ++nt) { o0[nt] *= al0; o1[nt] *= al0; }
                    }

                    s2_0 = mask_swa(s2_0, valid1, qpos1, kp0_e, relp1, r1_a, r1_b);
                    s3_0 = mask_swa(s3_0, valid1, qpos1, kp0_o, relp1, r1_a, r1_b);
                    s2_1 = mask_swa(s2_1, valid1, qpos1, kp1_e, relp1, r1_a, r1_b);
                    s3_1 = mask_swa(s3_1, valid1, qpos1, kp1_o, relp1, r1_a, r1_b);
                    const float tm1    = quad_max(fmaxf(fmaxf(s2_0, s3_0), fmaxf(s2_1, s3_1)));
                    const bool active1 = (tm1 > -1.0e30f);
                    const float nm1    = active1 ? fmaxf(m_max1, tm1) : m_max1;
                    const float al1    = active1 ? exp2f((m_max1 - nm1) * INK2_LOG2E) : 1.0f;
                    const float nm1_l2 = nm1 * INK2_LOG2E;
                    s2_0 = (s2_0 > -1.0e30f) ? exp2f(fmaf(s2_0, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    s3_0 = (s3_0 > -1.0e30f) ? exp2f(fmaf(s3_0, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    s2_1 = (s2_1 > -1.0e30f) ? exp2f(fmaf(s2_1, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    s3_1 = (s3_1 > -1.0e30f) ? exp2f(fmaf(s3_1, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    const float rs1 = quad_sum((s2_0 + s3_0) + (s2_1 + s3_1));
                    if (active1) {
                        l_sum1 = fmaf(l_sum1, al1, rs1);
                        m_max1 = nm1;
                        #pragma unroll
                        for (uint32_t nt = 0u; nt < 16u; ++nt) { o2[nt] *= al1; o3[nt] *= al1; }
                    }
                }

                /* 3. Tensor-Core O[16, 128] += P[16, 16] @ V[16, 128] */
                const uint32_t pa0 = pack_bf16x2_rn(s0_0, s1_0);
                const uint32_t pa1 = pack_bf16x2_rn(s2_0, s3_0);
                const uint32_t pa2 = pack_bf16x2_rn(s0_1, s1_1);
                const uint32_t pa3 = pack_bf16x2_rn(s2_1, s3_1);

                /* Pipeline next sub-tile's rel_logits BEFORE P@V (reuses r0_hi..r1_extra; hides DRAM latency across 32 P@V + 16 Q@K MMAs!) */
                if constexpr (!FUSE_REL) {
                    if (w_all_valid && (sub == 1u || kt > 0u)) {
                        const uint32_t next_ksb = (sub == 1u) ? k_base : (k_base - 16u);
                        if (next_ksb + 15u <= w_min_qpos && w_max_qpos - next_ksb < INK2_SWA_WINDOW) {
                            prefetch_rel(next_ksb);
                        }
                    }
                }
                const uint32_t v_ld_r = sub * 16u + (lane & 15u);

                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    uint32_t vb0, vb1, vb2, vb3;
                    const uint32_t v_ld_c = dt * 2u + (lane >> 4);
                    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &s_v[v_ld_r * 16u + (v_ld_c ^ (v_ld_r & 7u))]);
                    mma_m16n8k16_bf16_f32(o0[dt * 2u],      o1[dt * 2u],      o2[dt * 2u],      o3[dt * 2u],
                                          pa0, pa1, pa2, pa3, vb0, vb1);
                    mma_m16n8k16_bf16_f32(o0[dt * 2u + 1u], o1[dt * 2u + 1u], o2[dt * 2u + 1u], o3[dt * 2u + 1u],
                                          pa0, pa1, pa2, pa3, vb2, vb3);
                }
            }
        }
        __syncthreads();
    }

    /* 4. Epilogue: Normalize by 1/l_sum and multiply by sigmoid(gate) */
    if (valid0) {
        const float inv_l0 = 1.0f / l_sum0;
        const size_t base0 = ((size_t)m0 * INK2_HQ + h) * INK2_D + tid_in_group * 2u;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 16u; ++nt) {
            const size_t off = base0 + nt * 8u;
            const uint32_t graw = *(const uint32_t*)(gate + off);
            const float y0 = (o0[nt] * inv_l0) * dev_sigmoid(bf16x2_lo_f32(graw));
            const float y1 = (o1[nt] * inv_l0) * dev_sigmoid(bf16x2_hi_f32(graw));
            *(uint32_t*)(out + off) = pack_bf16x2_rn(y0, y1);
        }
    }
    if (valid1) {
        const float inv_l1 = 1.0f / l_sum1;
        const size_t base1 = ((size_t)m1 * INK2_HQ + h) * INK2_D + tid_in_group * 2u;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 16u; ++nt) {
            const size_t off = base1 + nt * 8u;
            const uint32_t graw = *(const uint32_t*)(gate + off);
            const float y0 = (o2[nt] * inv_l1) * dev_sigmoid(bf16x2_lo_f32(graw));
            const float y1 = (o3[nt] * inv_l1) * dev_sigmoid(bf16x2_hi_f32(graw));
            *(uint32_t*)(out + off) = pack_bf16x2_rn(y0, y1);
        }
    }
    if (do_discard) {
        __syncwarp();
        if constexpr (!FUSE_REL) {
            if ((((uintptr_t)rel_logits) & 127u) == 0u) {
                if (valid0) {
                    #pragma unroll
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        l2_discard_128b((const uint8_t*)relp0 + (size_t)(tid_in_group + ci * 4u) * 128u);
                    }
                }
                if (valid1) {
                    #pragma unroll
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        l2_discard_128b((const uint8_t*)relp1 + (size_t)(tid_in_group + ci * 4u) * 128u);
                    }
                }
            }
        }
        if (gate != out && ((((uintptr_t)gate) & 127u) == 0u) && tid_in_group < 2u) {
            if (valid0) {
                l2_discard_128b((const uint8_t*)(gate + ((size_t)m0 * INK2_HQ + h) * INK2_D) + (size_t)tid_in_group * 128u);
            }
            if (valid1) {
                l2_discard_128b((const uint8_t*)(gate + ((size_t)m1 * INK2_HQ + h) * INK2_D) + (size_t)tid_in_group * 128u);
            }
        }
    }
}

template <uint32_t KV_MODE, bool IS_RAGGED, uint32_t BQ_TOK, bool FUSE_REL = false>
static inline void launch_attn_sliding_prefill_tc_impl(
    const __nv_bfloat16* d_q,
    const void* d_ring_k,
    const void* d_ring_v,
    const void* d_ring_k_scale,
    const void* d_ring_v_scale,
    const __nv_bfloat16* d_chunk_k,
    const __nv_bfloat16* d_chunk_v,
    uint32_t swa_idx,
    uint32_t sess_or_nseg,
    uint32_t start_pos_or_zero,
    const uint32_t* d_seg_slot,
    const uint32_t* d_seg_start_m,
    const uint32_t* d_seg_len,
    const uint32_t* d_seg_start_pos,
    const __nv_bfloat16* d_rel_logits,
    const __nv_bfloat16* d_rel_proj,
    const float* d_sinks,
    const __nv_bfloat16* d_gate,
    __nv_bfloat16* d_out,
    uint32_t M_or_zero,
    uint32_t max_q_per_seg,
    cudaStream_t stream)
{
    constexpr uint32_t NWARPS     = INK2_GQA * (BQ_TOK / 16u);
    constexpr uint32_t NTHREADS   = NWARPS * 32u;
    constexpr uint32_t P_COLS     = (BQ_TOK == 64u) ? 104u : ((BQ_TOK == 32u) ? 72u : 56u);
    constexpr size_t   SMEM_BYTES = (size_t)(NWARPS * 16u + 64u) * 256u
                                  + (FUSE_REL ? ((size_t)P_COLS * 48u) : 0u);
    if constexpr (SMEM_BYTES > 49152u) {
        static bool smem_attr_set = false;
        if (!smem_attr_set) {
            cudaFuncSetAttribute(k_attn_sliding_prefill_tc<KV_MODE, IS_RAGGED, BQ_TOK, FUSE_REL>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)SMEM_BYTES);
            smem_attr_set = true;
        }
    }
    const uint32_t q_tiles = (max_q_per_seg + BQ_TOK - 1u) / BQ_TOK;
    const uint32_t z_dim   = IS_RAGGED ? sess_or_nseg : 1u;
    dim3 grid(INK2_HKV, q_tiles, z_dim);
    k_attn_sliding_prefill_tc<KV_MODE, IS_RAGGED, BQ_TOK, FUSE_REL><<<grid, NTHREADS, SMEM_BYTES, stream>>>(
        d_q, d_ring_k, d_ring_v, d_ring_k_scale, d_ring_v_scale,
        d_chunk_k, d_chunk_v, swa_idx, sess_or_nseg, start_pos_or_zero,
        d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
        d_rel_logits, d_rel_proj, d_sinks, d_gate, d_out, M_or_zero);
}

template <uint32_t KV_MODE, bool IS_RAGGED, bool FUSE_REL = false>
static inline void dispatch_attn_sliding_prefill_tc(
    const __nv_bfloat16* d_q,
    const void* d_ring_k,
    const void* d_ring_v,
    const void* d_ring_k_scale,
    const void* d_ring_v_scale,
    const __nv_bfloat16* d_chunk_k,
    const __nv_bfloat16* d_chunk_v,
    uint32_t swa_idx,
    uint32_t sess_or_nseg,
    uint32_t start_pos_or_zero,
    const uint32_t* d_seg_slot,
    const uint32_t* d_seg_start_m,
    const uint32_t* d_seg_len,
    const uint32_t* d_seg_start_pos,
    const __nv_bfloat16* d_rel_logits,
    const float* d_sinks,
    const __nv_bfloat16* d_gate,
    __nv_bfloat16* d_out,
    uint32_t M_or_zero,
    uint32_t max_q_per_seg,
    cudaStream_t stream,
    const __nv_bfloat16* d_rel_proj = nullptr)
{
    const uint32_t n_seg = IS_RAGGED ? sess_or_nseg : 1u;
    if (max_q_per_seg >= 32u && n_seg * ((max_q_per_seg + 31u) / 32u) >= 6u) {
        launch_attn_sliding_prefill_tc_impl<KV_MODE, IS_RAGGED, 32u, FUSE_REL>(
            d_q, d_ring_k, d_ring_v, d_ring_k_scale, d_ring_v_scale,
            d_chunk_k, d_chunk_v, swa_idx, sess_or_nseg, start_pos_or_zero,
            d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
            d_rel_logits, d_rel_proj, d_sinks, d_gate, d_out, M_or_zero, max_q_per_seg, stream);
    } else {
        launch_attn_sliding_prefill_tc_impl<KV_MODE, IS_RAGGED, 16u, FUSE_REL>(
            d_q, d_ring_k, d_ring_v, d_ring_k_scale, d_ring_v_scale,
            d_chunk_k, d_chunk_v, swa_idx, sess_or_nseg, start_pos_or_zero,
            d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
            d_rel_logits, d_rel_proj, d_sinks, d_gate, d_out, M_or_zero, max_q_per_seg, stream);
    }
}

/* 9A. Tiled Shared-Memory Exact-FP32 Sliding-Window FlashAttention Prefill (legacy reference) */
__global__ void __launch_bounds__(192) k_attn_sliding_prefill_tiled(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ ring_k,
    const __nv_bfloat16* __restrict__ ring_v,
    const __nv_bfloat16* __restrict__ chunk_k,
    const __nv_bfloat16* __restrict__ chunk_v,
    uint32_t swa_idx,
    uint32_t sess,
    uint32_t start_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t M) {
    __shared__ uint4 s_k[16][16]; /* 4 KiB: 16 tokens x 128 BF16 (16 uint4s/row, 0 bank conflicts) */
    __shared__ uint4 s_v[16][16]; /* 4 KiB: 16 tokens x 128 BF16 */

    const uint32_t kvh      = blockIdx.x;
    const uint32_t m_base   = blockIdx.y * 8u;
    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;        /* 0..11 */
    const uint32_t hlane    = tid & 15u;       /* 0..15 -> 8 dims/lane */
    const uint32_t gqa_off  = hw % 3u;         /* 0..2 */
    const uint32_t pair_idx = hw / 3u;         /* 0..3 */
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    const uint32_t m0     = m_base + pair_idx * 2u;
    const uint32_t m1     = m0 + 1u;
    const bool valid0     = (m0 < M);
    const bool valid1     = (m1 < M);
    const uint32_t qpos0  = start_pos + m0;
    const uint32_t qpos1  = start_pos + m1;

    const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
    const size_t q1_off = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
    float4 q0_lo = make_float4(0.f, 0.f, 0.f, 0.f), q0_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q1_lo = make_float4(0.f, 0.f, 0.f, 0.f), q1_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    if (valid0) load_bf16x8_f32(q + q0_off, q0_lo, q0_hi);
    if (valid1) load_bf16x8_f32(q + q1_off, q1_lo, q1_hi);

    const __nv_bfloat16* relp0 = valid0 ? (rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
    const __nv_bfloat16* relp1 = valid1 ? (rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;

    float m_max0 = valid0 ? sinks[(size_t)m0 * INK2_HQ + h] : 0.0f;
    float l_sum0 = 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = valid1 ? sinks[(size_t)m1 * INK2_HQ + h] : 0.0f;
    float l_sum1 = 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const uint32_t m_end_pos = start_pos + ((m_base + 7u < M) ? (m_base + 7u) : (M - 1u));
    const uint32_t q_min_pos = start_pos + m_base;
    const uint32_t k_lo      = (q_min_pos + 1u > INK2_SWA_WINDOW) ? (q_min_pos + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = m_end_pos;

    const size_t ring_base = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    for (uint32_t k_base = k_lo; k_base <= k_hi; k_base += 16u) {
        for (uint32_t idx = tid; idx < 256u; idx += 192u) {
            const uint32_t r  = idx >> 4;
            const uint32_t c  = idx & 15u;
            const uint32_t kp = k_base + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (kp <= k_hi) {
                if (kp < start_pos) {
                    const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
                    const size_t off = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + c * 8u;
                    kv = *(const uint4*)(ring_k + off);
                    vv = *(const uint4*)(ring_v + off);
                } else {
                    const uint32_t cm = kp - start_pos;
                    const size_t off = ((size_t)cm * INK2_HKV + kvh) * INK2_D + c * 8u;
                    kv = *(const uint4*)(chunk_k + off);
                    vv = *(const uint4*)(chunk_v + off);
                }
            }
            s_k[r][c] = kv;
            s_v[r][c] = vv;
        }
        __syncthreads();

        const uint32_t r_lim = (k_base + 15u <= k_hi) ? 16u : (k_hi - k_base + 1u);
        for (uint32_t r = 0u; r < r_lim; ++r) {
            const uint32_t kp = k_base + r;
            const uint4 kv = s_k[r][hlane];
            const uint4 vv = s_v[r][hlane];
            const float v0 = bf16x2_lo_f32(vv.x), v1 = bf16x2_hi_f32(vv.x);
            const float v2 = bf16x2_lo_f32(vv.y), v3 = bf16x2_hi_f32(vv.y);
            const float v4 = bf16x2_lo_f32(vv.z), v5 = bf16x2_hi_f32(vv.z);
            const float v6 = bf16x2_lo_f32(vv.w), v7 = bf16x2_hi_f32(vv.w);

            if (valid0 && kp <= qpos0) {
                const uint32_t dist = qpos0 - kp;
                if (dist < INK2_SWA_WINDOW) {
                    const float dot = bf16_oct_dot(kv, q0_lo, q0_hi);
                    const float score = fmaf(halfwarp_sum(dot), INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                    const float nm = fmaxf(m_max0, score);
                    const float al = expf(m_max0 - nm);
                    const float p  = expf(score - nm);
                    l_sum0 = fmaf(l_sum0, al, p);
                    a0_0 = fmaf(a0_0, al, p * v0); a0_1 = fmaf(a0_1, al, p * v1);
                    a0_2 = fmaf(a0_2, al, p * v2); a0_3 = fmaf(a0_3, al, p * v3);
                    a0_4 = fmaf(a0_4, al, p * v4); a0_5 = fmaf(a0_5, al, p * v5);
                    a0_6 = fmaf(a0_6, al, p * v6); a0_7 = fmaf(a0_7, al, p * v7);
                    m_max0 = nm;
                }
            }

            if (valid1 && kp <= qpos1) {
                const uint32_t dist = qpos1 - kp;
                if (dist < INK2_SWA_WINDOW) {
                    const float dot = bf16_oct_dot(kv, q1_lo, q1_hi);
                    const float score = fmaf(halfwarp_sum(dot), INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                    const float nm = fmaxf(m_max1, score);
                    const float al = expf(m_max1 - nm);
                    const float p  = expf(score - nm);
                    l_sum1 = fmaf(l_sum1, al, p);
                    a1_0 = fmaf(a1_0, al, p * v0); a1_1 = fmaf(a1_1, al, p * v1);
                    a1_2 = fmaf(a1_2, al, p * v2); a1_3 = fmaf(a1_3, al, p * v3);
                    a1_4 = fmaf(a1_4, al, p * v4); a1_5 = fmaf(a1_5, al, p * v5);
                    a1_6 = fmaf(a1_6, al, p * v6); a1_7 = fmaf(a1_7, al, p * v7);
                    m_max1 = nm;
                }
            }
        }
        __syncthreads();
    }

    if (valid0) {
        const float inv_l = 1.0f / l_sum0;
        float4 ga, gb;
        load_bf16x8_f32(gate + q0_off, ga, gb);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l) * dev_sigmoid(ga.x), (a0_1 * inv_l) * dev_sigmoid(ga.y),
                        (a0_2 * inv_l) * dev_sigmoid(ga.z), (a0_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a0_4 * inv_l) * dev_sigmoid(gb.x), (a0_5 * inv_l) * dev_sigmoid(gb.y),
                        (a0_6 * inv_l) * dev_sigmoid(gb.z), (a0_7 * inv_l) * dev_sigmoid(gb.w)));
    }
    if (valid1) {
        const float inv_l = 1.0f / l_sum1;
        float4 ga, gb;
        load_bf16x8_f32(gate + q1_off, ga, gb);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l) * dev_sigmoid(ga.x), (a1_1 * inv_l) * dev_sigmoid(ga.y),
                        (a1_2 * inv_l) * dev_sigmoid(ga.z), (a1_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a1_4 * inv_l) * dev_sigmoid(gb.x), (a1_5 * inv_l) * dev_sigmoid(gb.y),
                        (a1_6 * inv_l) * dev_sigmoid(gb.z), (a1_7 * inv_l) * dev_sigmoid(gb.w)));
    }
}

/* Multi-warp (16 half-warps) race-free chunked prefill sliding-window attention (M < 16) */
__global__ void __launch_bounds__(256) k_attn_sliding_prefill_mw(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ ring_k,
    const __nv_bfloat16* __restrict__ ring_v,
    const __nv_bfloat16* __restrict__ chunk_k,
    const __nv_bfloat16* __restrict__ chunk_v,
    uint32_t swa_idx,
    uint32_t sess,
    uint32_t start_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t M) {
    const uint32_t m     = blockIdx.y;
    const uint32_t h     = blockIdx.x;
    const uint32_t hw    = threadIdx.x >> 4;  /* 0..15 */
    const uint32_t hlane = threadIdx.x & 15u; /* 0..15 */
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t kvh     = h / INK2_GQA;
    const uint32_t qpos    = start_pos + m;
    const uint32_t k_start = (qpos + 1u > INK2_SWA_WINDOW) ? (qpos + 1u - INK2_SWA_WINDOW) : 0u;

    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D + hlane * 8u;
    float4 qa, qb;
    load_bf16x8_f32(q + q_off, qa, qb);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;
    const size_t ring_base = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    float m_max = (hw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (hw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t kp = k_start + hw; kp <= qpos; kp += 16u) {
        uint4 kv_k, kv_v;
        if (kp < start_pos) {
            const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
            const size_t kv_off = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + hlane * 8u;
            kv_k = *(const uint4*)(ring_k + kv_off);
            kv_v = *(const uint4*)(ring_v + kv_off);
        } else {
            const uint32_t cm = kp - start_pos;
            const size_t kv_off = ((size_t)cm * INK2_HKV + kvh) * INK2_D + hlane * 8u;
            kv_k = *(const uint4*)(chunk_k + kv_off);
            kv_v = *(const uint4*)(chunk_v + kv_off);
        }

        const float dot = bf16_oct_dot(kv_k, qa, qb);
        float score = halfwarp_sum(dot) * INK2_INV_SQRT_D;
        const uint32_t dist = qpos - kp;
        if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

        const float new_max = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
        const float p = expf(score - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        a0 = fmaf(a0, alpha, p * bf16x2_lo_f32(kv_v.x));
        a1 = fmaf(a1, alpha, p * bf16x2_hi_f32(kv_v.x));
        a2 = fmaf(a2, alpha, p * bf16x2_lo_f32(kv_v.y));
        a3 = fmaf(a3, alpha, p * bf16x2_hi_f32(kv_v.y));
        a4 = fmaf(a4, alpha, p * bf16x2_lo_f32(kv_v.z));
        a5 = fmaf(a5, alpha, p * bf16x2_hi_f32(kv_v.z));
        a6 = fmaf(a6, alpha, p * bf16x2_lo_f32(kv_v.w));
        a7 = fmaf(a7, alpha, p * bf16x2_hi_f32(kv_v.w));
        m_max = new_max;
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    if (hlane == 0u) {
        sm_m[hw] = m_max;
        sm_l[hw] = l_sum;
    }
    *(float4*)(&sm_a[hw][hlane * 8u])      = make_float4(a0, a1, a2, a3);
    *(float4*)(&sm_a[hw][hlane * 8u + 4u]) = make_float4(a4, a5, a6, a7);
    __syncthreads();

    if (hw == 0u) {
        /* Parallel 16-lane max + 16-lane expf (1 expf instead of 16 serial expfs!) */
        const float my_l = sm_l[hlane];
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        const float inv_l = 1.0f / gl;
        float4 ga, gb;
        load_bf16x8_f32(gate + q_off, ga, gb);
        *(uint4*)(out + q_off) = pack_bf16x8(
            make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                        (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
            make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                        (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
    }
}

void launch_attn_sliding_prefill(const __nv_bfloat16* d_q,
                                 const __nv_bfloat16* d_ring_k,
                                 const __nv_bfloat16* d_ring_v,
                                 const __nv_bfloat16* d_chunk_k,
                                 const __nv_bfloat16* d_chunk_v,
                                 uint32_t swa_idx,
                                 uint32_t sess,
                                 uint32_t start_pos,
                                 const __nv_bfloat16* d_rel_logits,
                                 const float* d_sinks,
                                 const __nv_bfloat16* d_gate,
                                 __nv_bfloat16* d_out,
                                 uint32_t M,
                                 cudaStream_t stream) {
    if (M == 0u) return;
    if (M >= 16u) {
        dispatch_attn_sliding_prefill_tc<INK2_SWA_KV_BF16, false>(
            d_q, d_ring_k, d_ring_v, nullptr, nullptr,
            d_chunk_k, d_chunk_v, swa_idx, sess, start_pos,
            nullptr, nullptr, nullptr, nullptr,
            d_rel_logits, d_sinks, d_gate, d_out, M, M, stream);
    } else {
        dim3 grid(INK2_HQ, M);
        k_attn_sliding_prefill_mw<<<grid, 256, 0, stream>>>(
            d_q, d_ring_k, d_ring_v, d_chunk_k, d_chunk_v, swa_idx, sess, start_pos,
            d_rel_logits, d_sinks, d_gate, d_out, M);
    }
}

/* 9B. Multi-Warp (16 half-warps, parallel-expf epilogue) 128-bit Sliding-Window Decode Attention */
__global__ void __launch_bounds__(256) k_attn_sliding(const __nv_bfloat16* __restrict__ q,
                                                      const __nv_bfloat16* __restrict__ ring_k,
                                                      const __nv_bfloat16* __restrict__ ring_v,
                                                      uint32_t swa_idx,
                                                      const __nv_bfloat16* __restrict__ rel_logits,
                                                      const float* __restrict__ sinks,
                                                      const __nv_bfloat16* __restrict__ gate,
                                                      const uint32_t* __restrict__ slot_ids,
                                                      const uint32_t* __restrict__ pos,
                                                      __nv_bfloat16* __restrict__ out,
                                                      uint32_t M) {
    const uint32_t m     = blockIdx.y;
    const uint32_t h     = blockIdx.x;
    const uint32_t hw    = threadIdx.x >> 4;  /* 0..15 */
    const uint32_t hlane = threadIdx.x & 15u; /* 0..15 */
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t kvh     = h / INK2_GQA;
    const uint32_t slot    = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos    = pos[m];
    const uint32_t k_start = (qpos + 1u > INK2_SWA_WINDOW) ? (qpos + 1u - INK2_SWA_WINDOW) : 0u;

    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D + hlane * 8u;
    float4 qa, qb;
    load_bf16x8_f32(q + q_off, qa, qb);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;
    const size_t ring_base = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    float m_max = (hw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (hw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t kp = k_start + hw; kp <= qpos; kp += 16u) {
        const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
        const size_t kv_off = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + hlane * 8u;
        const uint4 kv_k = *(const uint4*)(ring_k + kv_off);
        const uint4 kv_v = *(const uint4*)(ring_v + kv_off);

        const float dot = bf16_oct_dot(kv_k, qa, qb);
        float score = halfwarp_sum(dot) * INK2_INV_SQRT_D;
        const uint32_t dist = qpos - kp;
        if (dist < INK2_REL_EXTENT) {
            score += bf16_to_f32(relp[dist]);
        }

        const float new_max = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
        const float p = expf(score - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        a0 = fmaf(a0, alpha, p * bf16x2_lo_f32(kv_v.x));
        a1 = fmaf(a1, alpha, p * bf16x2_hi_f32(kv_v.x));
        a2 = fmaf(a2, alpha, p * bf16x2_lo_f32(kv_v.y));
        a3 = fmaf(a3, alpha, p * bf16x2_hi_f32(kv_v.y));
        a4 = fmaf(a4, alpha, p * bf16x2_lo_f32(kv_v.z));
        a5 = fmaf(a5, alpha, p * bf16x2_hi_f32(kv_v.z));
        a6 = fmaf(a6, alpha, p * bf16x2_lo_f32(kv_v.w));
        a7 = fmaf(a7, alpha, p * bf16x2_hi_f32(kv_v.w));
        m_max = new_max;
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    if (hlane == 0u) {
        sm_m[hw] = m_max;
        sm_l[hw] = l_sum;
    }
    *(float4*)(&sm_a[hw][hlane * 8u])      = make_float4(a0, a1, a2, a3);
    *(float4*)(&sm_a[hw][hlane * 8u + 4u]) = make_float4(a4, a5, a6, a7);
    __syncthreads();

    if (hw == 0u) {
        const float my_l = sm_l[hlane];
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        const float inv_l = 1.0f / gl;
        float4 ga, gb;
        load_bf16x8_f32(gate + q_off, ga, gb);
        *(uint4*)(out + q_off) = pack_bf16x8(
            make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                        (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
            make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                        (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
    }
}

void launch_attn_sliding(const __nv_bfloat16* d_q,
                         const __nv_bfloat16* d_ring_k,
                         const __nv_bfloat16* d_ring_v,
                         uint32_t swa_idx,
                         const __nv_bfloat16* d_rel_logits,
                         const float* d_sinks,
                         const __nv_bfloat16* d_gate,
                         const uint32_t* d_slot_ids,
                         const uint32_t* d_pos,
                         __nv_bfloat16* d_out,
                         uint32_t M,
                         cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HQ, M);
    k_attn_sliding<<<grid, 256, 0, stream>>>(
        d_q, d_ring_k, d_ring_v, swa_idx, d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
}

/* 9C. Full Paged Attention (SM121 BF16 Tensor-Core FlashAttention-2 Prefill + Split-K Decode):
 *     - M >= 16: SM121 BF16 Tensor-Core mma.m16n8k16 FlashAttention-2 (GQA=3 SMEM-shared,
 *                BQ_TOK in {16, 32, 64} -> up to 192x KV reuse, BK=32 = 2 KV pages, XOR-swizzled
 *                zero-bank-conflict ldmatrix.x4 / ldmatrix.x4.trans, far-past branchless fast path,
 *                automatic per-token fallback if slot_ids differ within a tile).
 *     - M == 1:  Split-K=4 (96 CTAs = 2 CTAs/SM across all 48 SMs!) + parallel-expf reduce kernel
 *                (100% CUDA Graph safe via static 51 KiB L2-resident scratch).
 *     - 1 < M < 16: Multi-warp (16 half-warps) 128-bit paged attention. */

static constexpr uint32_t INK2_FULL_SPLITS = 4u;
/* [24 heads][4 splits][132 floats: 0=m_max, 1=l_sum, 4..131=acc (16B-aligned!)] = 50.69 KiB (L2-resident!) */
alignas(16) static __device__ float g_full_attn_partial[INK2_HQ * INK2_FULL_SPLITS * 132u];

/* Unified SM121 BF16 Tensor-Core FlashAttention-2 Prefill Kernel:
 *   - Supports BF16 KV (IS_FP8_G32=false) and Group-32 FP8 KV (IS_FP8_G32=true)
 *   - Supports Singleton (IS_RAGGED=false) and Ragged Multi-Session (IS_RAGGED=true)
 *   - BQ_TOK in {16, 32, 64} -> NWARPS = 3 * (BQ_TOK / 16) in {3, 6, 12} (GQA=3 KV reuse!)
 *   - Dynamic SMEM: s_q[NWARPS*16][16] + s_k[32][16] + s_v[32][16] (28 / 40 / 64 KiB, XOR-swizzled) */
template <bool IS_FP8_G32, bool IS_RAGGED, uint32_t BQ_TOK, bool FUSE_REL = false>
__global__ void __launch_bounds__((BQ_TOK == 64u) ? 384 : ((BQ_TOK == 32u) ? 192 : 96), 1)
k_attn_full_prefill_tc(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ pool_k_raw,
    const void* __restrict__ pool_v_raw,
    const __half* __restrict__ pool_k_scale,
    const __half* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ rel_proj,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos_or_startm,
    const uint32_t* __restrict__ seg_len,
    const uint32_t* __restrict__ seg_start_pos,
    __nv_bfloat16* __restrict__ out,
    uint32_t M_or_Nseg)
{
    constexpr uint32_t Q_SUBS    = BQ_TOK / 16u;
    constexpr uint32_t NWARPS    = INK2_GQA * Q_SUBS;
    constexpr uint32_t NTHREADS  = NWARPS * 32u;
    constexpr uint32_t Q_ROWS    = NWARPS * 16u;
    constexpr uint32_t P_COLS    = (BQ_TOK == 64u) ? 104u : ((BQ_TOK == 32u) ? 72u : 56u);
    constexpr uint32_t P_CHUNKS8 = P_COLS / 8u;

    extern __shared__ uint4 s_mem[];
    uint4* s_q      = s_mem;                            /* [Q_ROWS][16] */
    uint4* s_k      = s_q + (size_t)Q_ROWS * 16u;       /* [32][16] */
    uint4* s_v      = s_k + 32u * 16u;                  /* [32][16] */
    uint4* s_proj_T = s_v + 32u * 16u;                  /* [P_COLS][3] when FUSE_REL */

    __shared__ uint32_t s_same_slot;
    __shared__ uint32_t s_slot0;
    __shared__ uint32_t s_min_qpos;
    __shared__ uint32_t s_max_qpos;

    const uint32_t kvh  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t w    = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (kvh >= INK2_HKV) return;

    uint32_t tile_start_m = 0u;
    uint32_t tile_valid_n = 0u;
    uint32_t seg_pos0     = 0u;
    uint32_t seg_m_len    = 0u;

    if constexpr (IS_RAGGED) {
        const uint32_t s = blockIdx.z;
        if (s >= M_or_Nseg) return;
        const uint32_t slen   = seg_len[s];
        const uint32_t l_base = blockIdx.y * BQ_TOK;
        if (l_base >= slen) return;
        tile_start_m = pos_or_startm[s] + l_base;
        tile_valid_n = (l_base + BQ_TOK <= slen) ? BQ_TOK : (slen - l_base);
        seg_pos0     = seg_start_pos[s] + l_base;
        seg_m_len    = slen;
        if (tid == 0u) {
            s_same_slot = 1u;
            s_slot0     = slot_ids ? slot_ids[s] : 0u;
            s_min_qpos  = seg_pos0;
            s_max_qpos  = seg_pos0 + tile_valid_n - 1u;
        }
    } else {
        const uint32_t m_base = blockIdx.y * BQ_TOK;
        if (m_base >= M_or_Nseg) return;
        tile_start_m = m_base;
        tile_valid_n = (m_base + BQ_TOK <= M_or_Nseg) ? BQ_TOK : (M_or_Nseg - m_base);
        seg_m_len    = M_or_Nseg;
        if (tid == 0u) {
            const uint32_t s0 = slot_ids ? slot_ids[m_base] : 0u;
            uint32_t same = 1u;
            uint32_t minq = pos_or_startm[m_base];
            uint32_t maxq = minq;
            for (uint32_t i = 1u; i < tile_valid_n; ++i) {
                const uint32_t mm = m_base + i;
                if (slot_ids && slot_ids[mm] != s0) same = 0u;
                const uint32_t p = pos_or_startm[mm];
                if (p < minq) minq = p;
                if (p > maxq) maxq = p;
            }
            s_same_slot = same;
            s_slot0     = s0;
            s_min_qpos  = minq;
            s_max_qpos  = maxq;
        }
    }
    __syncthreads();

    const uint32_t gqa_off = w / Q_SUBS;  /* 0..2 */
    const uint32_t q_sub   = w % Q_SUBS;  /* 0..Q_SUBS-1 */
    const uint32_t h       = kvh * INK2_GQA + gqa_off;

    /* Heterogeneous multi-slot decode fallback (only possible in singleton launch_attn_full when B >= 16) */
    if constexpr (!IS_RAGGED && !FUSE_REL) {
        if (s_same_slot == 0u) {
            const uint32_t g32 = lane >> 3; /* 0..3 for 32 lanes x 4 dims = 128 dims */
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t tok = q_sub * 16u + r;
                if (tok >= tile_valid_n) break;
                const uint32_t mm   = tile_start_m + tok;
                const uint32_t slot = slot_ids ? slot_ids[mm] : 0u;
                const uint32_t qpos = pos_or_startm[mm];
                const int32_t* pt   = page_tables + (size_t)slot * max_pages_per_seq;
                const size_t q_off  = ((size_t)mm * INK2_HQ + h) * INK2_D + lane * 4u;
                const float4 qv     = load_bf16x4_f32(q + q_off);
                const __nv_bfloat16* relp = rel_logits + ((size_t)mm * INK2_HQ + h) * INK2_REL_EXTENT;

                float m_max = sinks[(size_t)mm * INK2_HQ + h];
                float l_sum = 1.0f;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
                for (uint32_t lp = 0u; lp < num_pages; ++lp) {
                    const int32_t ppage = pt[lp];
                    const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;
                    const uint32_t p_start = lp * INK2_KV_PAGE_TOKENS;
                    const uint32_t p_end   = (p_start + INK2_KV_PAGE_TOKENS - 1u < qpos)
                                                 ? (p_start + INK2_KV_PAGE_TOKENS - 1u) : qpos;
                    for (uint32_t kp = p_start; kp <= p_end; ++kp) {
                        const size_t head_idx = ((page_base + (kp - p_start)) * INK2_HKV) + kvh;
                        float4 kv, vv;
                        if constexpr (IS_FP8_G32) {
                            const __nv_fp8_e4m3* pk = (const __nv_fp8_e4m3*)pool_k_raw;
                            const __nv_fp8_e4m3* pv = (const __nv_fp8_e4m3*)pool_v_raw;
                            const float ks = __half2float(pool_k_scale[head_idx * 4u + g32]);
                            const float vs = __half2float(pool_v_scale[head_idx * 4u + g32]);
                            kv = e4m3x4_to_f32x4_fast(*(const uint32_t*)(pk + head_idx * INK2_D + lane * 4u));
                            vv = e4m3x4_to_f32x4_fast(*(const uint32_t*)(pv + head_idx * INK2_D + lane * 4u));
                            kv.x *= ks; kv.y *= ks; kv.z *= ks; kv.w *= ks;
                            vv.x *= vs; vv.y *= vs; vv.z *= vs; vv.w *= vs;
                        } else {
                            const __nv_bfloat16* pk = (const __nv_bfloat16*)pool_k_raw;
                            const __nv_bfloat16* pv = (const __nv_bfloat16*)pool_v_raw;
                            kv = load_bf16x4_f32(pk + head_idx * INK2_D + lane * 4u);
                            vv = load_bf16x4_f32(pv + head_idx * INK2_D + lane * 4u);
                        }
                        float score = warp_sum(dot4(qv, kv)) * INK2_INV_SQRT_D;
                        const uint32_t dist = qpos - kp;
                        if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);
                        const float nm = fmaxf(m_max, score);
                        const float al = expf(m_max - nm);
                        const float p  = expf(score - nm);
                        l_sum = fmaf(l_sum, al, p);
                        a0 = fmaf(a0, al, p * vv.x); a1 = fmaf(a1, al, p * vv.y);
                        a2 = fmaf(a2, al, p * vv.z); a3 = fmaf(a3, al, p * vv.w);
                        m_max = nm;
                    }
                }
                const float inv_l = 1.0f / l_sum;
                const float4 gv = load_bf16x4_f32(gate + q_off);
                *(uint2*)(out + q_off) = pack_bf16x4(make_float4(
                    (a0 * inv_l) * dev_sigmoid(gv.x), (a1 * inv_l) * dev_sigmoid(gv.y),
                    (a2 * inv_l) * dev_sigmoid(gv.z), (a3 * inv_l) * dev_sigmoid(gv.w)));
            }
            return;
        }
    }

    /* Cooperative load of Q[NWARPS*16][128] into XOR-swizzled s_q */
    for (uint32_t idx = tid; idx < Q_ROWS * 16u; idx += NTHREADS) {
        const uint32_t q_row = idx >> 4;
        const uint32_t c     = idx & 15u;
        const uint32_t qw    = q_row >> 4;
        const uint32_t r16   = q_row & 15u;
        const uint32_t g     = qw / Q_SUBS;
        const uint32_t sub   = qw % Q_SUBS;
        const uint32_t tok   = sub * 16u + r16;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (tok < tile_valid_n) {
            const uint32_t mm = tile_start_m + tok;
            const uint32_t qh = kvh * INK2_GQA + g;
            qv = *(const uint4*)(q + ((size_t)mm * INK2_HQ + qh) * INK2_D + c * 8u);
        }
        s_q[q_row * 16u + (c ^ (q_row & 7u))] = qv;
    }

    const uint32_t group_id     = lane >> 2;  /* 0..7 */
    const uint32_t tid_in_group = lane & 3u;  /* 0..3 */
    const uint32_t tok0   = q_sub * 16u + group_id;
    const uint32_t tok1   = tok0 + 8u;
    const bool valid0     = (tok0 < tile_valid_n);
    const bool valid1     = (tok1 < tile_valid_n);
    const uint32_t m0     = tile_start_m + tok0;
    const uint32_t m1     = tile_start_m + tok1;
    const uint32_t qpos0  = valid0 ? (IS_RAGGED ? (seg_pos0 + tok0) : pos_or_startm[m0]) : 0u;
    const uint32_t qpos1  = valid1 ? (IS_RAGGED ? (seg_pos0 + tok1) : pos_or_startm[m1]) : 0u;

    /* Max qpos owned by this warp (for skipping strictly-future KV tiles in causal tail) */
    const uint32_t my_max_q   = (valid1 && qpos1 > qpos0) ? qpos1 : (valid0 ? qpos0 : 0u);
    const uint32_t w_max_qpos = __reduce_max_sync(0xffffffffu, my_max_q);

    float m_max0 = valid0 ? sinks[(size_t)m0 * INK2_HQ + h] : 0.0f;
    float l_sum0 = 1.0f;
    float m_max1 = valid1 ? sinks[(size_t)m1 * INK2_HQ + h] : 0.0f;
    float l_sum1 = 1.0f;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 16u; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f;
    }

    const uint32_t min_qpos_cta = s_min_qpos;
    const uint32_t max_qpos_cta = s_max_qpos;
    const int32_t* pt           = page_tables + (size_t)s_slot0 * max_pages_per_seq;
    const uint32_t num_pages    = (max_qpos_cta / INK2_KV_PAGE_TOKENS) + 1u;
    const uint32_t num_pairs    = (num_pages + 1u) >> 1;

    const bool do_discard = (seg_m_len >= 128u);

    uint4 r0_a = make_uint4(0u, 0u, 0u, 0u), r0_b = make_uint4(0u, 0u, 0u, 0u);
    uint4 r1_a = make_uint4(0u, 0u, 0u, 0u), r1_b = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (FUSE_REL) {
        if (valid0) {
            const __nv_bfloat16* rp0 = rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_D_REL;
            r0_a = *(const uint4*)(rp0);
            r0_b = *(const uint4*)(rp0 + 8u);
        }
        if (valid1) {
            const __nv_bfloat16* rp1 = rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_D_REL;
            r1_a = *(const uint4*)(rp1);
            r1_b = *(const uint4*)(rp1 + 8u);
        }
    }

    __syncthreads(); /* s_q ready */
    if (do_discard && q != out && ((((uintptr_t)q) & 127u) == 0u) && tid_in_group < 2u) {
        if (valid0) {
            l2_discard_128b((const uint8_t*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D) + (size_t)tid_in_group * 128u);
        }
        if (valid1) {
            l2_discard_128b((const uint8_t*)(q + ((size_t)m1 * INK2_HQ + h) * INK2_D) + (size_t)tid_in_group * 128u);
        }
    }

    for (uint32_t pp = 0u; pp < num_pairs; ++pp) {
        const uint32_t lp0    = pp * 2u;
        const uint32_t lp1    = lp0 + 1u;
        const uint32_t k_base = lp0 * INK2_KV_PAGE_TOKENS;
        const int32_t ppage0  = pt[lp0];
        const int32_t ppage1  = (lp1 < num_pages) ? pt[lp1] : 0;
        const size_t pbase0   = ((size_t)ppage0 * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;
        const size_t pbase1   = ((size_t)ppage1 * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;

        /* Cooperative load of BK=32 (2 pages) into XOR-swizzled BF16 s_k and s_v */
        if constexpr (IS_FP8_G32) {
            const __nv_fp8_e4m3* pk = (const __nv_fp8_e4m3*)pool_k_raw;
            const __nv_fp8_e4m3* pv = (const __nv_fp8_e4m3*)pool_v_raw;
            for (uint32_t idx = tid; idx < 256u; idx += NTHREADS) {
                const uint32_t r   = idx >> 3; /* 0..31 */
                const uint32_t c8  = idx & 7u; /* 0..7 -> 16 FP8 -> 2 uint4 BF16 */
                const uint32_t kp  = k_base + r;
                const uint32_t sw0 = (c8 * 2u) ^ (r & 7u);
                const uint32_t sw1 = (c8 * 2u + 1u) ^ (r & 7u);
                if (kp <= max_qpos_cta) {
                    const size_t pbase    = (r < 16u) ? pbase0 : pbase1;
                    const size_t head_idx = ((pbase + (r & 15u)) * INK2_HKV) + kvh;
                    const size_t off      = head_idx * INK2_D + c8 * 16u;
                    const uint4 k_raw     = ld_cs_u4(pk + off);
                    const uint4 v_raw     = ld_cs_u4(pv + off);
                    const float ks        = __half2float(__ldg(&pool_k_scale[head_idx * 4u + (c8 >> 1)]));
                    const float vs        = __half2float(__ldg(&pool_v_scale[head_idx * 4u + (c8 >> 1)]));
                    s_k[r * 16u + sw0]    = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.x, k_raw.y), ks);
                    s_k[r * 16u + sw1]    = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.z, k_raw.w), ks);
                    s_v[r * 16u + sw0]    = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.x, v_raw.y), vs);
                    s_v[r * 16u + sw1]    = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.z, v_raw.w), vs);
                } else {
                    s_k[r * 16u + sw0] = make_uint4(0u, 0u, 0u, 0u);
                    s_k[r * 16u + sw1] = make_uint4(0u, 0u, 0u, 0u);
                    s_v[r * 16u + sw0] = make_uint4(0u, 0u, 0u, 0u);
                    s_v[r * 16u + sw1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const __nv_bfloat16* pk = (const __nv_bfloat16*)pool_k_raw;
            const __nv_bfloat16* pv = (const __nv_bfloat16*)pool_v_raw;
            for (uint32_t idx = tid; idx < 512u; idx += NTHREADS) {
                const uint32_t r  = idx >> 4; /* 0..31 */
                const uint32_t c  = idx & 15u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (kp <= max_qpos_cta) {
                    const size_t pbase = (r < 16u) ? pbase0 : pbase1;
                    const size_t off   = (((pbase + (r & 15u)) * INK2_HKV) + kvh) * INK2_D + c * 8u;
                    kv = ld_cs_u4(pk + off);
                    vv = ld_cs_u4(pv + off);
                }
                s_k[r * 16u + (c ^ (r & 7u))] = kv;
                s_v[r * 16u + (c ^ (r & 7u))] = vv;
            }
        }
        uint32_t d_aligned = 0u;
        if constexpr (FUSE_REL) {
            const uint32_t k_tile_end = (k_base + 31u <= max_qpos_cta) ? (k_base + 31u) : max_qpos_cta;
            const int d_lo_signed     = (int)min_qpos_cta - (int)k_tile_end;
            const int d_hi_signed     = (int)max_qpos_cta - (int)k_base;
            if (d_hi_signed >= 0 && d_lo_signed < (int)INK2_REL_EXTENT) {
                const uint32_t d_start = (d_lo_signed > 0) ? (uint32_t)d_lo_signed : 0u;
                d_aligned = d_start & ~7u;
                uint16_t* sp16 = (uint16_t*)s_proj_T;
                for (uint32_t idx = tid; idx < 16u * P_CHUNKS8; idx += NTHREADS) {
                    const uint32_t rk    = idx / P_CHUNKS8;
                    const uint32_t c8    = idx - rk * P_CHUNKS8;
                    const uint32_t d_col = d_aligned + c8 * 8u;
                    const uint4 pv = (d_col < INK2_REL_EXTENT)
                        ? *(const uint4*)(rel_proj + (size_t)rk * INK2_REL_EXTENT + d_col)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t d0 = c8 * 8u;
                    sp16[(d0 + 0u) * 24u + rk] = (uint16_t)(pv.x & 0xFFFFu);
                    sp16[(d0 + 1u) * 24u + rk] = (uint16_t)(pv.x >> 16);
                    sp16[(d0 + 2u) * 24u + rk] = (uint16_t)(pv.y & 0xFFFFu);
                    sp16[(d0 + 3u) * 24u + rk] = (uint16_t)(pv.y >> 16);
                    sp16[(d0 + 4u) * 24u + rk] = (uint16_t)(pv.z & 0xFFFFu);
                    sp16[(d0 + 5u) * 24u + rk] = (uint16_t)(pv.z >> 16);
                    sp16[(d0 + 6u) * 24u + rk] = (uint16_t)(pv.w & 0xFFFFu);
                    sp16[(d0 + 7u) * 24u + rk] = (uint16_t)(pv.w >> 16);
                }
            }
        }
        __syncthreads();

        if (k_base <= w_max_qpos) {
            const uint32_t q_ld_r = w * 16u + (lane & 15u);
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t k_sub_base = k_base + sub * 16u;
                if (k_sub_base > w_max_qpos) break;

                /* 1. Tensor-Core S[16, 16] = Q[16, 128] @ K[16, 128]^T */
                const uint32_t k_ld_r = sub * 16u + ((lane >> 4) << 3) + (lane & 7u);
                float s0_0 = 0.f, s1_0 = 0.f, s2_0 = 0.f, s3_0 = 0.f;
                float s0_1 = 0.f, s1_1 = 0.f, s2_1 = 0.f, s3_1 = 0.f;
                #pragma unroll 1
                for (uint32_t k_step = 0u; k_step < 8u; ++k_step) {
                    uint32_t qa0, qa1, qa2, qa3;
                    const uint32_t q_ld_c = k_step * 2u + (lane >> 4);
                    ldmatrix_x4(qa0, qa1, qa2, qa3, &s_q[q_ld_r * 16u + (q_ld_c ^ (q_ld_r & 7u))]);

                    uint32_t kb0, kb1, kb2, kb3;
                    const uint32_t k_ld_c = k_step * 2u + ((lane >> 3) & 1u);
                    ldmatrix_x4(kb0, kb1, kb2, kb3, &s_k[k_ld_r * 16u + (k_ld_c ^ (k_ld_r & 7u))]);
                    mma_m16n8k16_bf16_f32(s0_0, s1_0, s2_0, s3_0, qa0, qa1, qa2, qa3, kb0, kb1);
                    mma_m16n8k16_bf16_f32(s0_1, s1_1, s2_1, s3_1, qa0, qa1, qa2, qa3, kb2, kb3);
                }

                /* 2. Scale + Causal Mask + RelBias + Online Softmax (in-place on s0_0..s3_1) */
                const bool far_past = (k_sub_base + 15u + INK2_REL_EXTENT <= min_qpos_cta);
                if (far_past) {
                    s0_0 *= INK2_INV_SQRT_D; s1_0 *= INK2_INV_SQRT_D;
                    s0_1 *= INK2_INV_SQRT_D; s1_1 *= INK2_INV_SQRT_D;
                    const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
                    const float nm0    = fmaxf(m_max0, tm0);
                    const float al0    = exp2f((m_max0 - nm0) * INK2_LOG2E);
                    const float nm0_l2 = nm0 * INK2_LOG2E;
                    s0_0 = exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2));
                    s1_0 = exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2));
                    s0_1 = exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2));
                    s1_1 = exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2));
                    l_sum0 = fmaf(l_sum0, al0, quad_sum((s0_0 + s1_0) + (s0_1 + s1_1)));
                    m_max0 = nm0;

                    s2_0 *= INK2_INV_SQRT_D; s3_0 *= INK2_INV_SQRT_D;
                    s2_1 *= INK2_INV_SQRT_D; s3_1 *= INK2_INV_SQRT_D;
                    const float tm1    = quad_max(fmaxf(fmaxf(s2_0, s3_0), fmaxf(s2_1, s3_1)));
                    const float nm1    = fmaxf(m_max1, tm1);
                    const float al1    = exp2f((m_max1 - nm1) * INK2_LOG2E);
                    const float nm1_l2 = nm1 * INK2_LOG2E;
                    s2_0 = exp2f(fmaf(s2_0, INK2_LOG2E, -nm1_l2));
                    s3_0 = exp2f(fmaf(s3_0, INK2_LOG2E, -nm1_l2));
                    s2_1 = exp2f(fmaf(s2_1, INK2_LOG2E, -nm1_l2));
                    s3_1 = exp2f(fmaf(s3_1, INK2_LOG2E, -nm1_l2));
                    l_sum1 = fmaf(l_sum1, al1, quad_sum((s2_0 + s3_0) + (s2_1 + s3_1)));
                    m_max1 = nm1;

                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 16u; ++nt) {
                        o0[nt] *= al0; o1[nt] *= al0;
                        o2[nt] *= al1; o3[nt] *= al1;
                    }
                } else {
                    const __nv_bfloat16* relp0 = (!FUSE_REL && valid0) ? (rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
                    const __nv_bfloat16* relp1 = (!FUSE_REL && valid1) ? (rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
                    const uint32_t kp0_e = k_sub_base + tid_in_group * 2u;
                    const uint32_t kp0_o = kp0_e + 1u;
                    const uint32_t kp1_e = kp0_e + 8u;
                    const uint32_t kp1_o = kp1_e + 1u;

                    auto mask_rel = [&](float raw, bool val, uint32_t qpos, uint32_t kp,
                                        const __nv_bfloat16* relp, const uint4& ra, const uint4& rb) -> float {
                        if (!val || kp > qpos) return -FLT_MAX;
                        float sc = raw * INK2_INV_SQRT_D;
                        const uint32_t dist = qpos - kp;
                        if (dist < INK2_REL_EXTENT) {
                            if constexpr (FUSE_REL) {
                                const uint32_t off = dist - d_aligned;
                                sc += bf16_dot16_u4_bf16rn(ra, rb, s_proj_T[off * 3u + 0u], s_proj_T[off * 3u + 1u]);
                            } else {
                                sc += bf16_to_f32(relp[dist]);
                            }
                        }
                        return sc;
                    };

                    s0_0 = mask_rel(s0_0, valid0, qpos0, kp0_e, relp0, r0_a, r0_b);
                    s1_0 = mask_rel(s1_0, valid0, qpos0, kp0_o, relp0, r0_a, r0_b);
                    s0_1 = mask_rel(s0_1, valid0, qpos0, kp1_e, relp0, r0_a, r0_b);
                    s1_1 = mask_rel(s1_1, valid0, qpos0, kp1_o, relp0, r0_a, r0_b);
                    const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
                    const bool active0 = (tm0 > -1.0e30f);
                    const float nm0    = active0 ? fmaxf(m_max0, tm0) : m_max0;
                    const float al0    = active0 ? exp2f((m_max0 - nm0) * INK2_LOG2E) : 1.0f;
                    const float nm0_l2 = nm0 * INK2_LOG2E;
                    s0_0 = (s0_0 > -1.0e30f) ? exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
                    s1_0 = (s1_0 > -1.0e30f) ? exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
                    s0_1 = (s0_1 > -1.0e30f) ? exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
                    s1_1 = (s1_1 > -1.0e30f) ? exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
                    const float rs0 = quad_sum((s0_0 + s1_0) + (s0_1 + s1_1));
                    if (active0) {
                        l_sum0 = fmaf(l_sum0, al0, rs0);
                        m_max0 = nm0;
                        #pragma unroll
                        for (uint32_t nt = 0u; nt < 16u; ++nt) { o0[nt] *= al0; o1[nt] *= al0; }
                    }

                    s2_0 = mask_rel(s2_0, valid1, qpos1, kp0_e, relp1, r1_a, r1_b);
                    s3_0 = mask_rel(s3_0, valid1, qpos1, kp0_o, relp1, r1_a, r1_b);
                    s2_1 = mask_rel(s2_1, valid1, qpos1, kp1_e, relp1, r1_a, r1_b);
                    s3_1 = mask_rel(s3_1, valid1, qpos1, kp1_o, relp1, r1_a, r1_b);
                    const float tm1    = quad_max(fmaxf(fmaxf(s2_0, s3_0), fmaxf(s2_1, s3_1)));
                    const bool active1 = (tm1 > -1.0e30f);
                    const float nm1    = active1 ? fmaxf(m_max1, tm1) : m_max1;
                    const float al1    = active1 ? exp2f((m_max1 - nm1) * INK2_LOG2E) : 1.0f;
                    const float nm1_l2 = nm1 * INK2_LOG2E;
                    s2_0 = (s2_0 > -1.0e30f) ? exp2f(fmaf(s2_0, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    s3_0 = (s3_0 > -1.0e30f) ? exp2f(fmaf(s3_0, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    s2_1 = (s2_1 > -1.0e30f) ? exp2f(fmaf(s2_1, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    s3_1 = (s3_1 > -1.0e30f) ? exp2f(fmaf(s3_1, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    const float rs1 = quad_sum((s2_0 + s3_0) + (s2_1 + s3_1));
                    if (active1) {
                        l_sum1 = fmaf(l_sum1, al1, rs1);
                        m_max1 = nm1;
                        #pragma unroll
                        for (uint32_t nt = 0u; nt < 16u; ++nt) { o2[nt] *= al1; o3[nt] *= al1; }
                    }
                }

                /* 3. Tensor-Core O[16, 128] += P[16, 16] @ V[16, 128] */
                const uint32_t pa0 = pack_bf16x2_rn(s0_0, s1_0);
                const uint32_t pa1 = pack_bf16x2_rn(s2_0, s3_0);
                const uint32_t pa2 = pack_bf16x2_rn(s0_1, s1_1);
                const uint32_t pa3 = pack_bf16x2_rn(s2_1, s3_1);
                const uint32_t v_ld_r = sub * 16u + (lane & 15u);

                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    uint32_t vb0, vb1, vb2, vb3;
                    const uint32_t v_ld_c = dt * 2u + (lane >> 4);
                    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &s_v[v_ld_r * 16u + (v_ld_c ^ (v_ld_r & 7u))]);
                    mma_m16n8k16_bf16_f32(o0[dt * 2u],      o1[dt * 2u],      o2[dt * 2u],      o3[dt * 2u],
                                          pa0, pa1, pa2, pa3, vb0, vb1);
                    mma_m16n8k16_bf16_f32(o0[dt * 2u + 1u], o1[dt * 2u + 1u], o2[dt * 2u + 1u], o3[dt * 2u + 1u],
                                          pa0, pa1, pa2, pa3, vb2, vb3);
                }
            }
        }
        __syncthreads();
    }

    /* 4. Epilogue: Normalize by 1/l_sum and multiply by sigmoid(gate) */
    if (valid0) {
        const float inv_l0 = 1.0f / l_sum0;
        const size_t base0 = ((size_t)m0 * INK2_HQ + h) * INK2_D + tid_in_group * 2u;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 16u; ++nt) {
            const size_t off = base0 + nt * 8u;
            const uint32_t graw = *(const uint32_t*)(gate + off);
            const float y0 = (o0[nt] * inv_l0) * dev_sigmoid(bf16x2_lo_f32(graw));
            const float y1 = (o1[nt] * inv_l0) * dev_sigmoid(bf16x2_hi_f32(graw));
            *(uint32_t*)(out + off) = pack_bf16x2_rn(y0, y1);
        }
    }
    if (valid1) {
        const float inv_l1 = 1.0f / l_sum1;
        const size_t base1 = ((size_t)m1 * INK2_HQ + h) * INK2_D + tid_in_group * 2u;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 16u; ++nt) {
            const size_t off = base1 + nt * 8u;
            const uint32_t graw = *(const uint32_t*)(gate + off);
            const float y0 = (o2[nt] * inv_l1) * dev_sigmoid(bf16x2_lo_f32(graw));
            const float y1 = (o3[nt] * inv_l1) * dev_sigmoid(bf16x2_hi_f32(graw));
            *(uint32_t*)(out + off) = pack_bf16x2_rn(y0, y1);
        }
    }
    if (do_discard) {
        __syncwarp();
        if constexpr (!FUSE_REL) {
            if ((((uintptr_t)rel_logits) & 127u) == 0u) {
                if (valid0) {
                    const __nv_bfloat16* rp0 = rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT;
                    #pragma unroll
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        l2_discard_128b((const uint8_t*)rp0 + (size_t)(tid_in_group + ci * 4u) * 128u);
                    }
                }
                if (valid1) {
                    const __nv_bfloat16* rp1 = rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT;
                    #pragma unroll
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        l2_discard_128b((const uint8_t*)rp1 + (size_t)(tid_in_group + ci * 4u) * 128u);
                    }
                }
            }
        }
        if (gate != out && ((((uintptr_t)gate) & 127u) == 0u) && tid_in_group < 2u) {
            if (valid0) {
                l2_discard_128b((const uint8_t*)(gate + ((size_t)m0 * INK2_HQ + h) * INK2_D) + (size_t)tid_in_group * 128u);
            }
            if (valid1) {
                l2_discard_128b((const uint8_t*)(gate + ((size_t)m1 * INK2_HQ + h) * INK2_D) + (size_t)tid_in_group * 128u);
            }
        }
    }
}

template <bool IS_FP8_G32, bool IS_RAGGED, uint32_t BQ_TOK, bool FUSE_REL = false>
static inline void launch_attn_full_prefill_tc_impl(
    const __nv_bfloat16* d_q,
    const void* d_pool_k,
    const void* d_pool_v,
    const __half* d_pool_k_scale,
    const __half* d_pool_v_scale,
    uint32_t full_idx,
    const int32_t* d_page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* d_rel_logits,
    const __nv_bfloat16* d_rel_proj,
    const float* d_sinks,
    const __nv_bfloat16* d_gate,
    const uint32_t* d_slot_ids,
    const uint32_t* d_pos_or_startm,
    const uint32_t* d_seg_len,
    const uint32_t* d_seg_start_pos,
    __nv_bfloat16* d_out,
    uint32_t M_or_Nseg,
    uint32_t max_q_per_seg,
    cudaStream_t stream)
{
    constexpr uint32_t NWARPS     = INK2_GQA * (BQ_TOK / 16u);
    constexpr uint32_t NTHREADS   = NWARPS * 32u;
    constexpr uint32_t P_COLS     = (BQ_TOK == 64u) ? 104u : ((BQ_TOK == 32u) ? 72u : 56u);
    constexpr size_t   SMEM_BYTES = (size_t)(NWARPS * 16u + 64u) * 256u
                                  + (FUSE_REL ? ((size_t)P_COLS * 48u) : 0u);
    if constexpr (SMEM_BYTES > 49152u) {
        static bool smem_attr_set = false;
        if (!smem_attr_set) {
            cudaFuncSetAttribute(k_attn_full_prefill_tc<IS_FP8_G32, IS_RAGGED, BQ_TOK, FUSE_REL>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)SMEM_BYTES);
            smem_attr_set = true;
        }
    }
    const uint32_t q_tiles = (max_q_per_seg + BQ_TOK - 1u) / BQ_TOK;
    const uint32_t z_dim   = IS_RAGGED ? M_or_Nseg : 1u;
    dim3 grid(INK2_HKV, q_tiles, z_dim);
    k_attn_full_prefill_tc<IS_FP8_G32, IS_RAGGED, BQ_TOK, FUSE_REL><<<grid, NTHREADS, SMEM_BYTES, stream>>>(
        d_q, d_pool_k, d_pool_v, d_pool_k_scale, d_pool_v_scale,
        full_idx, d_page_tables, max_pages_per_seq,
        d_rel_logits, d_rel_proj, d_sinks, d_gate,
        d_slot_ids, d_pos_or_startm, d_seg_len, d_seg_start_pos,
        d_out, M_or_Nseg);
}

template <bool IS_FP8_G32, bool IS_RAGGED, bool FUSE_REL = false>
static inline void dispatch_attn_full_prefill_tc(
    const __nv_bfloat16* d_q,
    const void* d_pool_k,
    const void* d_pool_v,
    const __half* d_pool_k_scale,
    const __half* d_pool_v_scale,
    uint32_t full_idx,
    const int32_t* d_page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* d_rel_logits,
    const float* d_sinks,
    const __nv_bfloat16* d_gate,
    const uint32_t* d_slot_ids,
    const uint32_t* d_pos_or_startm,
    const uint32_t* d_seg_len,
    const uint32_t* d_seg_start_pos,
    __nv_bfloat16* d_out,
    uint32_t M_or_Nseg,
    uint32_t max_q_per_seg,
    cudaStream_t stream,
    const __nv_bfloat16* d_rel_proj = nullptr)
{
    const uint32_t n_seg = IS_RAGGED ? M_or_Nseg : 1u;
    if (max_q_per_seg >= 64u && n_seg * ((max_q_per_seg + 63u) / 64u) >= 6u) {
        launch_attn_full_prefill_tc_impl<IS_FP8_G32, IS_RAGGED, 64u, FUSE_REL>(
            d_q, d_pool_k, d_pool_v, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_rel_proj, d_sinks, d_gate,
            d_slot_ids, d_pos_or_startm, d_seg_len, d_seg_start_pos,
            d_out, M_or_Nseg, max_q_per_seg, stream);
    } else if (max_q_per_seg >= 32u && n_seg * ((max_q_per_seg + 31u) / 32u) >= 6u) {
        launch_attn_full_prefill_tc_impl<IS_FP8_G32, IS_RAGGED, 32u, FUSE_REL>(
            d_q, d_pool_k, d_pool_v, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_rel_proj, d_sinks, d_gate,
            d_slot_ids, d_pos_or_startm, d_seg_len, d_seg_start_pos,
            d_out, M_or_Nseg, max_q_per_seg, stream);
    } else {
        launch_attn_full_prefill_tc_impl<IS_FP8_G32, IS_RAGGED, 16u, FUSE_REL>(
            d_q, d_pool_k, d_pool_v, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_rel_proj, d_sinks, d_gate,
            d_slot_ids, d_pos_or_startm, d_seg_len, d_seg_start_pos,
            d_out, M_or_Nseg, max_q_per_seg, stream);
    }
}

/* Track 12D On-the-Fly Fused Relative-Logit Prefill Attention Launchers */
void launch_attn_sliding_prefill_fused_rel(const __nv_bfloat16* d_q,
                                           const __nv_bfloat16* d_ring_k,
                                           const __nv_bfloat16* d_ring_v,
                                           const __nv_bfloat16* d_chunk_k,
                                           const __nv_bfloat16* d_chunk_v,
                                           uint32_t swa_idx,
                                           uint32_t sess,
                                           uint32_t start_pos,
                                           const __nv_bfloat16* d_r_ready,
                                           const __nv_bfloat16* d_rel_proj,
                                           const float* d_sinks,
                                           const __nv_bfloat16* d_gate,
                                           __nv_bfloat16* d_out,
                                           uint32_t M,
                                           cudaStream_t stream) {
    if (M == 0u) return;
    dispatch_attn_sliding_prefill_tc<INK2_SWA_KV_BF16, false, true>(
        d_q, d_ring_k, d_ring_v, nullptr, nullptr,
        d_chunk_k, d_chunk_v, swa_idx, sess, start_pos,
        nullptr, nullptr, nullptr, nullptr,
        d_r_ready, d_sinks, d_gate, d_out, M, M, stream, d_rel_proj);
}

void launch_attn_sliding_prefill_fp8_g32_fused_rel(const __nv_bfloat16* d_q,
                                                   const __nv_fp8_e4m3* d_ring_k_fp8,
                                                   const __nv_fp8_e4m3* d_ring_v_fp8,
                                                   const __half* d_ring_k_scale,
                                                   const __half* d_ring_v_scale,
                                                   const __nv_bfloat16* d_chunk_k,
                                                   const __nv_bfloat16* d_chunk_v,
                                                   uint32_t swa_idx,
                                                   uint32_t sess,
                                                   uint32_t start_pos,
                                                   const __nv_bfloat16* d_r_ready,
                                                   const __nv_bfloat16* d_rel_proj,
                                                   const float* d_sinks,
                                                   const __nv_bfloat16* d_gate,
                                                   __nv_bfloat16* d_out,
                                                   uint32_t M,
                                                   cudaStream_t stream) {
    if (M == 0u) return;
    dispatch_attn_sliding_prefill_tc<INK2_SWA_KV_FP8_G32, false, true>(
        d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        d_chunk_k, d_chunk_v, swa_idx, sess, start_pos,
        nullptr, nullptr, nullptr, nullptr,
        d_r_ready, d_sinks, d_gate, d_out, M, M, stream, d_rel_proj);
}

void launch_attn_full_prefill_fused_rel(const __nv_bfloat16* d_q,
                                        const __nv_bfloat16* d_pool_k,
                                        const __nv_bfloat16* d_pool_v,
                                        uint32_t full_idx,
                                        const int32_t* d_page_tables,
                                        uint32_t max_pages_per_seq,
                                        const __nv_bfloat16* d_r_ready,
                                        const __nv_bfloat16* d_rel_proj,
                                        const float* d_sinks,
                                        const __nv_bfloat16* d_gate,
                                        const uint32_t* d_slot_ids,
                                        const uint32_t* d_pos,
                                        __nv_bfloat16* d_out,
                                        uint32_t M,
                                        cudaStream_t stream) {
    if (M == 0u) return;
    dispatch_attn_full_prefill_tc<false, false, true>(
        d_q, d_pool_k, d_pool_v, nullptr, nullptr,
        full_idx, d_page_tables, max_pages_per_seq,
        d_r_ready, d_sinks, d_gate, d_slot_ids, d_pos,
        nullptr, nullptr, d_out, M, M, stream, d_rel_proj);
}

void launch_attn_full_prefill_fp8_g32_fused_rel(const __nv_bfloat16* d_q,
                                                const __nv_fp8_e4m3* d_pool_k_fp8,
                                                const __nv_fp8_e4m3* d_pool_v_fp8,
                                                const __half* d_pool_k_scale,
                                                const __half* d_pool_v_scale,
                                                uint32_t full_idx,
                                                const int32_t* d_page_tables,
                                                uint32_t max_pages_per_seq,
                                                const __nv_bfloat16* d_r_ready,
                                                const __nv_bfloat16* d_rel_proj,
                                                const float* d_sinks,
                                                const __nv_bfloat16* d_gate,
                                                const uint32_t* d_slot_ids,
                                                const uint32_t* d_pos,
                                                __nv_bfloat16* d_out,
                                                uint32_t M,
                                                cudaStream_t stream) {
    if (M == 0u) return;
    dispatch_attn_full_prefill_tc<true, false, true>(
        d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
        full_idx, d_page_tables, max_pages_per_seq,
        d_r_ready, d_sinks, d_gate, d_slot_ids, d_pos,
        nullptr, nullptr, d_out, M, M, stream, d_rel_proj);
}

/* M == 1 Split-K=4 Full Paged Decode Attention (96 CTAs = 2 CTAs/SM across all 48 SMs!) */
__global__ void __launch_bounds__(128) k_attn_full_m1_splitk(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ pool_k,
    const __nv_bfloat16* __restrict__ pool_v,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos) {
    const uint32_t h     = blockIdx.x;        /* 0..23 */
    const uint32_t split = blockIdx.y;        /* 0..3 */
    const uint32_t hw    = threadIdx.x >> 4;  /* 0..7 */
    const uint32_t hlane = threadIdx.x & 15u; /* 0..15 */

    const uint32_t kvh       = h / INK2_GQA;
    const uint32_t slot      = slot_ids ? slot_ids[0] : 0u;
    const uint32_t qpos      = pos[0];
    const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const int32_t* pt        = page_tables + (size_t)slot * max_pages_per_seq;

    const size_t q_off = (size_t)h * INK2_D + hlane * 8u;
    float4 qa, qb;
    load_bf16x8_f32(q + q_off, qa, qb);
    const __nv_bfloat16* relp = rel_logits + (size_t)h * INK2_REL_EXTENT;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    /* Each split processes pages lp = split, split+4, ...; 8 half-warps split the 16 tokens/page */
    for (uint32_t lp = split; lp < num_pages; lp += INK2_FULL_SPLITS) {
        const int32_t ppage = pt[lp];
        const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;
        const uint32_t p_start = lp * INK2_KV_PAGE_TOKENS;

        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t poff = sub * 8u + hw;
            const uint32_t kp   = p_start + poff;
            if (kp <= qpos) {
                const size_t kv_off = (((page_base + poff) * INK2_HKV) + kvh) * INK2_D + hlane * 8u;
                const uint4 kv_k = *(const uint4*)(pool_k + kv_off);
                const uint4 kv_v = *(const uint4*)(pool_v + kv_off);

                const float dot = bf16_oct_dot(kv_k, qa, qb);
                float score = halfwarp_sum(dot) * INK2_INV_SQRT_D;
                const uint32_t dist = qpos - kp;
                if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

                const float new_max = fmaxf(m_max, score);
                const float alpha = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
                const float p = expf(score - new_max);
                l_sum = fmaf(l_sum, alpha, p);
                a0 = fmaf(a0, alpha, p * bf16x2_lo_f32(kv_v.x));
                a1 = fmaf(a1, alpha, p * bf16x2_hi_f32(kv_v.x));
                a2 = fmaf(a2, alpha, p * bf16x2_lo_f32(kv_v.y));
                a3 = fmaf(a3, alpha, p * bf16x2_hi_f32(kv_v.y));
                a4 = fmaf(a4, alpha, p * bf16x2_lo_f32(kv_v.z));
                a5 = fmaf(a5, alpha, p * bf16x2_hi_f32(kv_v.z));
                a6 = fmaf(a6, alpha, p * bf16x2_lo_f32(kv_v.w));
                a7 = fmaf(a7, alpha, p * bf16x2_hi_f32(kv_v.w));
                m_max = new_max;
            }
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_a[8][128];

    if (hlane == 0u) {
        sm_m[hw] = m_max;
        sm_l[hw] = l_sum;
    }
    *(float4*)(&sm_a[hw][hlane * 8u])      = make_float4(a0, a1, a2, a3);
    *(float4*)(&sm_a[hw][hlane * 8u + 4u]) = make_float4(a4, a5, a6, a7);
    __syncthreads();

    if (hw == 0u) {
        const float my_l = (hlane < 8u) ? sm_l[hlane] : 0.0f;
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        float* dst = g_full_attn_partial + ((size_t)h * INK2_FULL_SPLITS + split) * 132u;
        if (hlane == 0u) {
            dst[0] = gm;
            dst[1] = gl;
        }
        *(float4*)(dst + 4u + hlane * 8u)      = o_lo;
        *(float4*)(dst + 4u + hlane * 8u + 4u) = o_hi;
    }
}

__global__ void __launch_bounds__(32) k_attn_full_m1_reduce(
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out) {
    const uint32_t h     = blockIdx.x;
    const uint32_t hlane = threadIdx.x;
    if (hlane >= 16u) return;

    const float sink_m = sinks[h];
    float my_m = (hlane == INK2_FULL_SPLITS) ? sink_m : -FLT_MAX;
    float my_l = (hlane == INK2_FULL_SPLITS) ? 1.0f : 0.0f;
    if (hlane < INK2_FULL_SPLITS) {
        const float* src = g_full_attn_partial + ((size_t)h * INK2_FULL_SPLITS + hlane) * 132u;
        my_m = src[0];
        my_l = src[1];
    }
    float gm = (my_l > 0.0f) ? my_m : -FLT_MAX;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
    }
    const float my_sc = (my_l > 0.0f) ? expf(my_m - gm) : 0.0f;
    const float gl = halfwarp_sum(my_l * my_sc);

    float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t s = 0u; s < INK2_FULL_SPLITS; ++s) {
        const float sc = __shfl_sync(0x0000ffffu, my_sc, (int)s);
        if (sc > 0.0f) {
            const float* src = g_full_attn_partial + ((size_t)h * INK2_FULL_SPLITS + s) * 132u + 4u + hlane * 8u;
            const float4 al = *(const float4*)(src);
            const float4 ah = *(const float4*)(src + 4u);
            o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
            o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
            o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
            o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
        }
    }

    const float inv_l = 1.0f / gl;
    const size_t q_off = (size_t)h * INK2_D + hlane * 8u;
    float4 ga, gb;
    load_bf16x8_f32(gate + q_off, ga, gb);
    *(uint4*)(out + q_off) = pack_bf16x8(
        make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                    (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
        make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                    (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
}

/* Multi-warp (16 half-warps) Full Paged Attention for 1 < M < 16 */
__global__ void __launch_bounds__(256, 2) k_attn_full_mw(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ pool_k,
    const __nv_bfloat16* __restrict__ pool_v,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ out,
    uint32_t M) {
    const uint32_t m     = blockIdx.y;
    const uint32_t h     = blockIdx.x;
    const uint32_t hw    = threadIdx.x >> 4;  /* 0..15 */
    const uint32_t hlane = threadIdx.x & 15u; /* 0..15 */
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t kvh       = h / INK2_GQA;
    const uint32_t slot      = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos      = pos[m];
    const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const int32_t* pt        = page_tables + (size_t)slot * max_pages_per_seq;

    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D + hlane * 8u;
    float4 qa, qb;
    load_bf16x8_f32(q + q_off, qa, qb);
    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;

    float m_max = (hw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (hw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    /* 16 half-warps map 1-to-1 to the 16 tokens in every KV page! */
    for (uint32_t lp = 0u; lp < num_pages; ++lp) {
        const uint32_t kp = lp * INK2_KV_PAGE_TOKENS + hw;
        if (kp <= qpos) {
            const int32_t ppage = pt[lp];
            const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;
            const size_t kv_off = (((page_base + hw) * INK2_HKV) + kvh) * INK2_D + hlane * 8u;
            const uint4 kv_k = *(const uint4*)(pool_k + kv_off);
            const uint4 kv_v = *(const uint4*)(pool_v + kv_off);

            const float dot = bf16_oct_dot(kv_k, qa, qb);
            float score = halfwarp_sum(dot) * INK2_INV_SQRT_D;
            const uint32_t dist = qpos - kp;
            if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

            const float new_max = fmaxf(m_max, score);
            const float alpha = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
            const float p = expf(score - new_max);
            l_sum = fmaf(l_sum, alpha, p);
            a0 = fmaf(a0, alpha, p * bf16x2_lo_f32(kv_v.x));
            a1 = fmaf(a1, alpha, p * bf16x2_hi_f32(kv_v.x));
            a2 = fmaf(a2, alpha, p * bf16x2_lo_f32(kv_v.y));
            a3 = fmaf(a3, alpha, p * bf16x2_hi_f32(kv_v.y));
            a4 = fmaf(a4, alpha, p * bf16x2_lo_f32(kv_v.z));
            a5 = fmaf(a5, alpha, p * bf16x2_hi_f32(kv_v.z));
            a6 = fmaf(a6, alpha, p * bf16x2_lo_f32(kv_v.w));
            a7 = fmaf(a7, alpha, p * bf16x2_hi_f32(kv_v.w));
            m_max = new_max;
        }
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    if (hlane == 0u) {
        sm_m[hw] = m_max;
        sm_l[hw] = l_sum;
    }
    *(float4*)(&sm_a[hw][hlane * 8u])      = make_float4(a0, a1, a2, a3);
    *(float4*)(&sm_a[hw][hlane * 8u + 4u]) = make_float4(a4, a5, a6, a7);
    __syncthreads();

    if (hw == 0u) {
        const float my_l = sm_l[hlane];
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        const float inv_l = 1.0f / gl;
        float4 ga, gb;
        load_bf16x8_f32(gate + q_off, ga, gb);
        *(uint4*)(out + q_off) = pack_bf16x8(
            make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                        (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
            make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                        (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
    }
}

void launch_attn_full(const __nv_bfloat16* d_q,
                      const __nv_bfloat16* d_pool_k,
                      const __nv_bfloat16* d_pool_v,
                      uint32_t full_idx,
                      const int32_t* d_page_tables,
                      uint32_t max_pages_per_seq,
                      const __nv_bfloat16* d_rel_logits,
                      const float* d_sinks,
                      const __nv_bfloat16* d_gate,
                      const uint32_t* d_slot_ids,
                      const uint32_t* d_pos,
                      __nv_bfloat16* d_out,
                      uint32_t M,
                      cudaStream_t stream) {
    if (M == 0u) return;
    if (M == 1u) {
        dim3 grid(INK2_HQ, INK2_FULL_SPLITS);
        k_attn_full_m1_splitk<<<grid, 128, 0, stream>>>(
            d_q, d_pool_k, d_pool_v, full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_slot_ids, d_pos);
        k_attn_full_m1_reduce<<<INK2_HQ, 32, 0, stream>>>(d_sinks, d_gate, d_out);
    } else if (M >= 16u) {
        dispatch_attn_full_prefill_tc<false, false>(
            d_q, d_pool_k, d_pool_v, nullptr, nullptr,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos,
            nullptr, nullptr, d_out, M, M, stream);
    } else {
        dim3 grid(INK2_HQ, M);
        k_attn_full_mw<<<grid, 256, 0, stream>>>(
            d_q, d_pool_k, d_pool_v, full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
    }
}

/* ============================================================================
 * 10. Vectorized Residual & Conversion Helpers, Logit Softcap, Argmax, KV Page Copy
 * ============================================================================ */
__global__ void k_add_bf16_to_f32_vec4(const __nv_bfloat16* __restrict__ a,
                                       const __nv_bfloat16* __restrict__ b,
                                       float* __restrict__ out, uint32_t n4) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 va = load_bf16x4_f32(a + (size_t)i * 4u);
        const float4 vb = load_bf16x4_f32(b + (size_t)i * 4u);
        ((float4*)out)[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
}

__global__ void k_add_bf16_to_f32(const __nv_bfloat16* a, const __nv_bfloat16* b, float* out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32(a[i]) + bf16_to_f32(b[i]);
}

void launch_residual_add_bf16_to_f32(const __nv_bfloat16* d_a, const __nv_bfloat16* d_b,
                                     float* d_out, uint32_t n_elems, cudaStream_t stream) {
    if (n_elems == 0u) return;
    if ((n_elems & 3u) == 0u) {
        const uint32_t n4 = n_elems >> 2;
        k_add_bf16_to_f32_vec4<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_a, d_b, d_out, n4);
    } else {
        k_add_bf16_to_f32<<<(n_elems + 255u) / 256u, 256, 0, stream>>>(d_a, d_b, d_out, n_elems);
    }
}

__global__ void k_bf16_to_f32_vec4(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, uint32_t n4) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        ((float4*)out)[i] = load_bf16x4_f32(in + (size_t)i * 4u);
    }
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* in, float* out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32(in[i]);
}

void launch_bf16_to_f32(const __nv_bfloat16* d_in, float* d_out, uint32_t n_elems, cudaStream_t stream) {
    if (n_elems == 0u) return;
    if ((n_elems & 3u) == 0u) {
        const uint32_t n4 = n_elems >> 2;
        k_bf16_to_f32_vec4<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_in, d_out, n4);
    } else {
        k_bf16_to_f32<<<(n_elems + 255u) / 256u, 256, 0, stream>>>(d_in, d_out, n_elems);
    }
}

__global__ void k_add_f32_bf16_to_bf16_vec4(const float* __restrict__ res,
                                            const __nv_bfloat16* __restrict__ delta,
                                            __nv_bfloat16* __restrict__ out, uint32_t n4) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 r = ((const float4*)res)[i];
        const float4 d = load_bf16x4_f32(delta + (size_t)i * 4u);
        ((uint2*)out)[i] = pack_bf16x4(make_float4(r.x + d.x, r.y + d.y, r.z + d.z, r.w + d.w));
    }
}

__global__ void k_add_f32_bf16_to_bf16(const float* res, const __nv_bfloat16* delta,
                                       __nv_bfloat16* out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(res[i] + bf16_to_f32(delta[i]));
}

void launch_residual_add_f32_bf16_to_bf16(const float* d_res, const __nv_bfloat16* d_delta,
                                          __nv_bfloat16* d_out, uint32_t n_elems, cudaStream_t stream) {
    if (n_elems == 0u) return;
    if ((n_elems & 3u) == 0u) {
        const uint32_t n4 = n_elems >> 2;
        k_add_f32_bf16_to_bf16_vec4<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_res, d_delta, d_out, n4);
    } else {
        k_add_f32_bf16_to_bf16<<<(n_elems + 255u) / 256u, 256, 0, stream>>>(d_res, d_delta, d_out, n_elems);
    }
}

__global__ void k_logit_softcap(float* logits, uint32_t total) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        logits[i] = dev_softcap(logits[i], INK2_LOGIT_SOFTCAP);
    }
}

void launch_logit_softcap(float* d_logits, uint32_t M, uint32_t V, cudaStream_t stream) {
    const uint32_t total = M * V;
    if (total == 0u) return;
    k_logit_softcap<<<(total + 255u) / 256u, 256, 0, stream>>>(d_logits, total);
}

__global__ void __launch_bounds__(256) k_argmax_f32_stage1(const float* __restrict__ logits,
                                                           float* __restrict__ tmp_vals,
                                                           int32_t* __restrict__ tmp_idxs,
                                                           uint32_t M, uint32_t V) {
    const uint32_t m = blockIdx.y;
    const uint32_t blk = blockIdx.x; /* 0..63 */
    if (m >= M) return;
    const float* row = logits + (size_t)m * V;

    const uint32_t chunk = (V + 63u) / 64u;
    const uint32_t start = blk * chunk;
    const uint32_t end   = (start + chunk < V) ? (start + chunk) : V;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = (int32_t)i; }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if ((threadIdx.x & 31u) == 0u) { sv[threadIdx.x >> 5] = best_v; si[threadIdx.x >> 5] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv = sv[0];
        int32_t bi = si[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        tmp_vals[(size_t)m * 64u + blk] = bv;
        tmp_idxs[(size_t)m * 64u + blk] = bi;
    }
}

__global__ void __launch_bounds__(64) k_argmax_f32_stage2(const float* __restrict__ tmp_vals,
                                                          const int32_t* __restrict__ tmp_idxs,
                                                          int32_t* __restrict__ out_tok,
                                                          uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    float best_v = tmp_vals[(size_t)m * 64u + tid];
    int32_t best_i = tmp_idxs[(size_t)m * 64u + tid];
    __shared__ float sv[2];
    __shared__ int32_t si[2];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31u) == 0u) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        out_tok[m] = (sv[1] > sv[0] || (sv[1] == sv[0] && si[1] < si[0])) ? si[1] : si[0];
    }
}

void launch_argmax_f32(const float* d_logits,
                       float* d_tmp_vals,
                       int32_t* d_tmp_idxs,
                       int32_t* d_out_tok,
                       uint32_t M, uint32_t V, cudaStream_t stream) {
    if (M == 0u || V == 0u) return;
    dim3 g1(64u, M);
    k_argmax_f32_stage1<<<g1, 256, 0, stream>>>(d_logits, d_tmp_vals, d_tmp_idxs, M, V);
    k_argmax_f32_stage2<<<M, 64, 0, stream>>>(d_tmp_vals, d_tmp_idxs, d_out_tok, M);
}

void launch_copy_kv_page(__nv_bfloat16* d_pool_k,
                         __nv_bfloat16* d_pool_v,
                         int32_t dst_page,
                         int32_t src_page,
                         cudaStream_t stream) {
    const size_t page_elems = (size_t)INK2_N_FULL_LOGICAL * INK2_KV_PAGE_TOKENS * INK2_HKV * INK2_D;
    const size_t page_bytes = page_elems * sizeof(__nv_bfloat16);
    cudaMemcpyAsync(d_pool_k + (size_t)dst_page * page_elems,
                    d_pool_k + (size_t)src_page * page_elems,
                    page_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_pool_v + (size_t)dst_page * page_elems,
                    d_pool_v + (size_t)src_page * page_elems,
                    page_bytes, cudaMemcpyDeviceToDevice, stream);
}

/* ============================================================================
 * 14. Transactional M=8 DSpark Speculative Verify & Commit Kernels (Slot 0)
 * ============================================================================ */
__global__ void __launch_bounds__(32) k_prep_verify_m8_inputs(
    int32_t anchor_tok,
    const int32_t* __restrict__ draft_out,
    uint32_t start_pos,
    int32_t* __restrict__ tok_in,
    uint32_t* __restrict__ pos_in,
    uint32_t* __restrict__ slot_in)
{
    const uint32_t i = threadIdx.x;
    if (i < 8u) {
        tok_in[i]  = (i == 0u) ? anchor_tok : draft_out[i - 1u];
        pos_in[i]  = start_pos + i;
        slot_in[i] = 0u;
    }
}

void launch_prep_verify_m8_inputs(int32_t anchor_tok,
                                  const int32_t* d_draft_out,
                                  uint32_t start_pos,
                                  int32_t* d_tok_in,
                                  uint32_t* d_pos_in,
                                  uint32_t* d_slot_in,
                                  cudaStream_t stream) {
    k_prep_verify_m8_inputs<<<1, 32, 0, stream>>>(
        anchor_tok, d_draft_out, start_pos, d_tok_in, d_pos_in, d_slot_in);
}

/* Exact 1-launch in-place sconv state commit for acc in 1..8 across all 48 logical layers.
 * Per-layer sconv layout (19968 floats): K[3,1024] @ 0, V[3,1024] @ 3072, ATTN[3,2304] @ 6144, MLP[3,2304] @ 13056.
 * Per-layer verify_in layout (53248 BF16): K[8,1024] @ 0, V[8,1024] @ 8192, ATTN[8,2304] @ 16384, MLP[8,2304] @ 34816. */
__global__ void __launch_bounds__(128) k_sconv_commit_prefix(
    float* __restrict__ sconv_slot0,
    const __nv_bfloat16* __restrict__ verify_in,
    uint32_t acc)
{
    const uint32_t log_idx = blockIdx.y;
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (log_idx >= INK2_N_LOGICAL || g >= 6656u) return;

    uint32_t state_off, vin_off, C, c;
    if (g < 1024u) {
        state_off = 0u;     vin_off = 0u;     C = 1024u; c = g;
    } else if (g < 2048u) {
        state_off = 3072u;  vin_off = 8192u;  C = 1024u; c = g - 1024u;
    } else if (g < 4352u) {
        state_off = 6144u;  vin_off = 16384u; C = 2304u; c = g - 2048u;
    } else {
        state_off = 13056u; vin_off = 34816u; C = 2304u; c = g - 4352u;
    }

    float* st = sconv_slot0 + (size_t)log_idx * 19968u + state_off;
    const __nv_bfloat16* vin = verify_in + (size_t)log_idx * 53248u + vin_off;

    const float s1 = st[1u * C + c];
    const float s2 = st[2u * C + c];
    float n0, n1, n2;
    if (acc == 1u) {
        n0 = s1;
        n1 = s2;
        n2 = bf16_to_f32(vin[0u * C + c]);
    } else if (acc == 2u) {
        n0 = s2;
        n1 = bf16_to_f32(vin[0u * C + c]);
        n2 = bf16_to_f32(vin[1u * C + c]);
    } else {
        n0 = bf16_to_f32(vin[(size_t)(acc - 3u) * C + c]);
        n1 = bf16_to_f32(vin[(size_t)(acc - 2u) * C + c]);
        n2 = bf16_to_f32(vin[(size_t)(acc - 1u) * C + c]);
    }
    st[0u * C + c] = n0;
    st[1u * C + c] = n1;
    st[2u * C + c] = n2;
}

void launch_sconv_commit_prefix(float* d_sconv_slot0,
                                const __nv_bfloat16* d_verify_in,
                                uint32_t acc,
                                cudaStream_t stream) {
    if (acc == 0u || acc > 8u) return;
    dim3 grid((6656u + 127u) / 128u, INK2_N_LOGICAL);
    k_sconv_commit_prefix<<<grid, 128, 0, stream>>>(d_sconv_slot0, d_verify_in, acc);
}

/* Exact 1-launch sliding-window KV ring commit across all 40 SWA layers for slot 0 */
__global__ void __launch_bounds__(128) k_swa_verify_commit_all(
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    __nv_bfloat16* __restrict__ ring_k,
    __nv_bfloat16* __restrict__ ring_v,
    uint32_t start_pos,
    uint32_t acc)
{
    const uint32_t swa_idx = blockIdx.x;
    const uint32_t i       = blockIdx.y;
    const uint32_t c       = threadIdx.x; /* 0..127 -> 128 * 8 = 1024 BF16 */
    if (swa_idx >= INK2_N_SWA_LOGICAL || i >= acc) return;

    const uint32_t rt = (start_pos + i) & (INK2_SWA_WINDOW - 1u);
    const size_t src_off = ((size_t)swa_idx * 8u + i) * 128u + c;
    const size_t dst_off = ((size_t)swa_idx * INK2_SWA_WINDOW + rt) * 128u + c;
    ((uint4*)ring_k)[dst_off] = ((const uint4*)verify_k)[src_off];
    ((uint4*)ring_v)[dst_off] = ((const uint4*)verify_v)[src_off];
}

void launch_swa_verify_commit_all(const __nv_bfloat16* d_verify_k,
                                  const __nv_bfloat16* d_verify_v,
                                  __nv_bfloat16* d_ring_k,
                                  __nv_bfloat16* d_ring_v,
                                  uint32_t start_pos,
                                  uint32_t acc,
                                  cudaStream_t stream) {
    if (acc == 0u || acc > 8u) return;
    dim3 grid(INK2_N_SWA_LOGICAL, acc);
    k_swa_verify_commit_all<<<grid, 128, 0, stream>>>(
        d_verify_k, d_verify_v, d_ring_k, d_ring_v, start_pos, acc);
}

/* ============================================================================
 * 15. Per-Token-Head (D=128) Dynamic FP8 E4M3 KV Cache Kernels
 *     - Full paged KV FP8 + scales (1.94x compression, 128-bit uint4 = 16 elems/load)
 *     - Sliding window ring FP8 + scales (1.94x compression, 128-bit uint4 loads)
 *     - Exact SM121 cvt.rn.bf16x2.e4m3x2 dequantization (zero FP16->FP32 F2F)
 * ============================================================================ */

/* 15A. Fused K L2Clip + V UnweightedRMSNorm + per-(tok,head) FP8 Quant Store (Full Paged KV) */
__global__ void __launch_bounds__(32) k_kv_norm_store_full_fp8(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_fp8_e4m3* __restrict__ pool_k_fp8,
    __nv_fp8_e4m3* __restrict__ pool_v_fp8,
    float* __restrict__ pool_k_scale,
    float* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    uint32_t M)
{
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    const uint32_t slot  = slot_ids ? slot_ids[m] : 0u;
    const uint32_t p     = pos[m];
    const uint32_t lpage = p / INK2_KV_PAGE_TOKENS;
    const uint32_t poff  = p & (INK2_KV_PAGE_TOKENS - 1u);
    const int32_t  ppage = page_tables[(size_t)slot * max_pages_per_seq + lpage];

    const size_t src_off  = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = ((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + poff)
                             * INK2_HKV) + h;
    const size_t dst_off  = head_idx * INK2_D + lane * 4u;

    /* K: L2Clip + per-head dynamic FP8 E4M3 */
    const float4 kv = load_bf16x4_f32(k_in + src_off);
    const float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (sqrtf(warp_sum(dot4(kv, kv))) + 1.0e-6f));
    const float4 kn = make_float4(kv.x * k_clip, kv.y * k_clip, kv.z * k_clip, kv.w * k_clip);
    const float k_amax = warp_max(fmaxf(fmaxf(fabsf(kn.x), fabsf(kn.y)), fmaxf(fabsf(kn.z), fabsf(kn.w))));
    const float k_scale = fmaxf(k_amax, 1.0e-6f) * (1.0f / 448.0f);
    const float k_inv = 1.0f / k_scale;
    *(uint32_t*)(pool_k_fp8 + dst_off) = pack_fp8x4_sat(
        make_float4(kn.x * k_inv, kn.y * k_inv, kn.z * k_inv, kn.w * k_inv));
    if (lane == 0u) pool_k_scale[head_idx] = k_scale;

    /* V: UnweightedRMSNorm + per-head dynamic FP8 E4M3 */
    const float4 vv = load_bf16x4_f32(v_in + src_off);
    const float v_ir = rsqrtf(warp_sum(dot4(vv, vv)) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    const float4 vn = make_float4(vv.x * v_ir, vv.y * v_ir, vv.z * v_ir, vv.w * v_ir);
    const float v_amax = warp_max(fmaxf(fmaxf(fabsf(vn.x), fabsf(vn.y)), fmaxf(fabsf(vn.z), fabsf(vn.w))));
    const float v_scale = fmaxf(v_amax, 1.0e-6f) * (1.0f / 448.0f);
    const float v_inv = 1.0f / v_scale;
    *(uint32_t*)(pool_v_fp8 + dst_off) = pack_fp8x4_sat(
        make_float4(vn.x * v_inv, vn.y * v_inv, vn.z * v_inv, vn.w * v_inv));
    if (lane == 0u) pool_v_scale[head_idx] = v_scale;
}

void launch_kv_norm_store_full_fp8(const __nv_bfloat16* d_k_in,
                                   const __nv_bfloat16* d_v_in,
                                   __nv_fp8_e4m3* d_pool_k_fp8,
                                   __nv_fp8_e4m3* d_pool_v_fp8,
                                   float* d_pool_k_scale,
                                   float* d_pool_v_scale,
                                   uint32_t full_idx,
                                   const int32_t* d_page_tables,
                                   uint32_t max_pages_per_seq,
                                   const uint32_t* d_slot_ids,
                                   const uint32_t* d_pos,
                                   uint32_t M,
                                   cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_norm_store_full_fp8<<<grid, 32, 0, stream>>>(
        d_k_in, d_v_in, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
        full_idx, d_page_tables, max_pages_per_seq, d_slot_ids, d_pos, M);
}

/* 15B. Fused K L2Clip + V UnweightedRMSNorm + per-(tok,head) FP8 Quant Store (Sliding Ring) */
__global__ void __launch_bounds__(32) k_kv_norm_store_sliding_fp8(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    float* __restrict__ ring_k_scale,
    float* __restrict__ ring_v_scale,
    uint32_t swa_idx,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    uint32_t M)
{
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    const uint32_t slot   = slot_ids ? slot_ids[m] : 0u;
    const uint32_t ring_t = pos[m] & (INK2_SWA_WINDOW - 1u);

    const size_t src_off  = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = ((((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + ring_t)
                             * INK2_HKV) + h;
    const size_t dst_off  = head_idx * INK2_D + lane * 4u;

    const float4 kv = load_bf16x4_f32(k_in + src_off);
    const float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (sqrtf(warp_sum(dot4(kv, kv))) + 1.0e-6f));
    const float4 kn = make_float4(kv.x * k_clip, kv.y * k_clip, kv.z * k_clip, kv.w * k_clip);
    const float k_amax = warp_max(fmaxf(fmaxf(fabsf(kn.x), fabsf(kn.y)), fmaxf(fabsf(kn.z), fabsf(kn.w))));
    const float k_scale = fmaxf(k_amax, 1.0e-6f) * (1.0f / 448.0f);
    const float k_inv = 1.0f / k_scale;
    *(uint32_t*)(ring_k_fp8 + dst_off) = pack_fp8x4_sat(
        make_float4(kn.x * k_inv, kn.y * k_inv, kn.z * k_inv, kn.w * k_inv));
    if (lane == 0u) ring_k_scale[head_idx] = k_scale;

    const float4 vv = load_bf16x4_f32(v_in + src_off);
    const float v_ir = rsqrtf(warp_sum(dot4(vv, vv)) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    const float4 vn = make_float4(vv.x * v_ir, vv.y * v_ir, vv.z * v_ir, vv.w * v_ir);
    const float v_amax = warp_max(fmaxf(fmaxf(fabsf(vn.x), fabsf(vn.y)), fmaxf(fabsf(vn.z), fabsf(vn.w))));
    const float v_scale = fmaxf(v_amax, 1.0e-6f) * (1.0f / 448.0f);
    const float v_inv = 1.0f / v_scale;
    *(uint32_t*)(ring_v_fp8 + dst_off) = pack_fp8x4_sat(
        make_float4(vn.x * v_inv, vn.y * v_inv, vn.z * v_inv, vn.w * v_inv));
    if (lane == 0u) ring_v_scale[head_idx] = v_scale;
}

void launch_kv_norm_store_sliding_fp8(const __nv_bfloat16* d_k_in,
                                      const __nv_bfloat16* d_v_in,
                                      __nv_fp8_e4m3* d_ring_k_fp8,
                                      __nv_fp8_e4m3* d_ring_v_fp8,
                                      float* d_ring_k_scale,
                                      float* d_ring_v_scale,
                                      uint32_t swa_idx,
                                      const uint32_t* d_slot_ids,
                                      const uint32_t* d_pos,
                                      uint32_t M,
                                      cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_norm_store_sliding_fp8<<<grid, 32, 0, stream>>>(
        d_k_in, d_v_in, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        swa_idx, d_slot_ids, d_pos, M);
}

/* 15C. Quantize & commit post-norm BF16 K/V scratch into FP8 sliding ring + scales */
__global__ void __launch_bounds__(32) k_kv_ring_commit_sliding_fp8(
    const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ v_norm,
    __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    float* __restrict__ ring_k_scale,
    float* __restrict__ ring_v_scale,
    uint32_t swa_idx,
    uint32_t sess,
    uint32_t start_pos,
    uint32_t src_start,
    uint32_t count)
{
    const uint32_t i    = blockIdx.y;
    const uint32_t h    = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (i >= count || h >= INK2_HKV) return;

    const uint32_t m  = src_start + i;
    const uint32_t rt = (start_pos + m) & (INK2_SWA_WINDOW - 1u);

    const size_t src_off  = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = ((((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + rt)
                             * INK2_HKV) + h;
    const size_t dst_off  = head_idx * INK2_D + lane * 4u;

    const float4 kn = load_bf16x4_f32(k_norm + src_off);
    const float k_amax = warp_max(fmaxf(fmaxf(fabsf(kn.x), fabsf(kn.y)), fmaxf(fabsf(kn.z), fabsf(kn.w))));
    const float k_scale = fmaxf(k_amax, 1.0e-6f) * (1.0f / 448.0f);
    const float k_inv = 1.0f / k_scale;
    *(uint32_t*)(ring_k_fp8 + dst_off) = pack_fp8x4_sat(
        make_float4(kn.x * k_inv, kn.y * k_inv, kn.z * k_inv, kn.w * k_inv));
    if (lane == 0u) ring_k_scale[head_idx] = k_scale;

    const float4 vn = load_bf16x4_f32(v_norm + src_off);
    const float v_amax = warp_max(fmaxf(fmaxf(fabsf(vn.x), fabsf(vn.y)), fmaxf(fabsf(vn.z), fabsf(vn.w))));
    const float v_scale = fmaxf(v_amax, 1.0e-6f) * (1.0f / 448.0f);
    const float v_inv = 1.0f / v_scale;
    *(uint32_t*)(ring_v_fp8 + dst_off) = pack_fp8x4_sat(
        make_float4(vn.x * v_inv, vn.y * v_inv, vn.z * v_inv, vn.w * v_inv));
    if (lane == 0u) ring_v_scale[head_idx] = v_scale;
}

void launch_kv_ring_commit_sliding_fp8(const __nv_bfloat16* d_k_norm,
                                       const __nv_bfloat16* d_v_norm,
                                       __nv_fp8_e4m3* d_ring_k_fp8,
                                       __nv_fp8_e4m3* d_ring_v_fp8,
                                       float* d_ring_k_scale,
                                       float* d_ring_v_scale,
                                       uint32_t swa_idx,
                                       uint32_t sess,
                                       uint32_t start_pos,
                                       uint32_t M,
                                       cudaStream_t stream) {
    if (M == 0u) return;
    const uint32_t count = (M > INK2_SWA_WINDOW) ? INK2_SWA_WINDOW : M;
    const uint32_t src_start = M - count;
    dim3 grid(INK2_HKV, count);
    k_kv_ring_commit_sliding_fp8<<<grid, 32, 0, stream>>>(
        d_k_norm, d_v_norm, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        swa_idx, sess, start_pos, src_start, count);
}

/* 15D. Full Paged FP8 Attention:
 *   - Decode (B==1: Split-K=8 -> 192 CTAs; 2<=B<=4: Split-K=4 -> 192..384 CTAs; B>=5: single-pass 16-qw)
 *   - Prefill (M>=16: Exact-FP32 SMEM-tiled FlashAttention, 24x KV reuse, 128-bit FP8 loads) */
static constexpr uint32_t INK2_FULL_FP8_MAX_SLOTS = 384u; /* covers B=1*24*8=192 and B=4*24*4=384 */
alignas(16) static __device__ float g_full_attn_fp8_partial[INK2_FULL_FP8_MAX_SLOTS * 132u];

__global__ void __launch_bounds__(128) k_attn_full_fp8_decode_splitk(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ pool_k_fp8,
    const __nv_fp8_e4m3* __restrict__ pool_v_fp8,
    const float* __restrict__ pool_k_scale,
    const float* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    uint32_t n_splits,
    uint32_t M)
{
    const uint32_t h     = blockIdx.x;        /* 0..23 */
    const uint32_t split = blockIdx.y;        /* 0..n_splits-1 */
    const uint32_t m     = blockIdx.z;        /* 0..M-1 */
    if (m >= M || h >= INK2_HQ || split >= n_splits) return;

    const uint32_t qw    = threadIdx.x >> 3;  /* 0..15 -> maps 1-to-1 to 16 tokens/page! */
    const uint32_t qlane = threadIdx.x & 7u;  /* 0..7  -> 16 dims/lane via 128-bit uint4 FP8 loads! */

    const uint32_t kvh       = h / INK2_GQA;
    const uint32_t slot      = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos      = pos[m];
    const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const int32_t* pt        = page_tables + (size_t)slot * max_pages_per_seq;

    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D + qlane * 16u;
    float4 q0, q1, q2, q3;
    load_bf16x8_f32(q + q_off,      q0, q1);
    load_bf16x8_f32(q + q_off + 8u, q2, q3);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint32_t lp = split; lp < num_pages; lp += n_splits) {
        const uint32_t kp = lp * INK2_KV_PAGE_TOKENS + qw;
        if (kp <= qpos) {
            const int32_t ppage = pt[lp];
            const size_t head_idx = ((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + qw)
                                     * INK2_HKV) + kvh;
            const size_t kv_off = head_idx * INK2_D + qlane * 16u;
            const uint4 kv_k = *(const uint4*)(pool_k_fp8 + kv_off);
            const uint4 kv_v = *(const uint4*)(pool_v_fp8 + kv_off);
            const float ks   = pool_k_scale[head_idx];
            const float vs   = pool_v_scale[head_idx];

            const float dot = fp8_16_dot(kv_k, q0, q1, q2, q3);
            float score = (qw_sum(dot) * ks) * INK2_INV_SQRT_D;
            const uint32_t dist = qpos - kp;
            if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

            const float new_max = fmaxf(m_max, score);
            const float alpha   = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
            const float p       = expf(score - new_max);
            const float pv      = p * vs;
            l_sum = fmaf(l_sum, alpha, p);

            const float4 v0 = e4m3x4_to_f32x4_fast(kv_v.x);
            const float4 v1 = e4m3x4_to_f32x4_fast(kv_v.y);
            const float4 v2 = e4m3x4_to_f32x4_fast(kv_v.z);
            const float4 v3 = e4m3x4_to_f32x4_fast(kv_v.w);
            a0  = fmaf(a0,  alpha, pv * v0.x); a1  = fmaf(a1,  alpha, pv * v0.y);
            a2  = fmaf(a2,  alpha, pv * v0.z); a3  = fmaf(a3,  alpha, pv * v0.w);
            a4  = fmaf(a4,  alpha, pv * v1.x); a5  = fmaf(a5,  alpha, pv * v1.y);
            a6  = fmaf(a6,  alpha, pv * v1.z); a7  = fmaf(a7,  alpha, pv * v1.w);
            a8  = fmaf(a8,  alpha, pv * v2.x); a9  = fmaf(a9,  alpha, pv * v2.y);
            a10 = fmaf(a10, alpha, pv * v2.z); a11 = fmaf(a11, alpha, pv * v2.w);
            a12 = fmaf(a12, alpha, pv * v3.x); a13 = fmaf(a13, alpha, pv * v3.y);
            a14 = fmaf(a14, alpha, pv * v3.z); a15 = fmaf(a15, alpha, pv * v3.w);
            m_max = new_max;
        }
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    if (qlane == 0u) {
        sm_m[qw] = m_max;
        sm_l[qw] = l_sum;
    }
    *(float4*)(&sm_a[qw][qlane * 16u])       = make_float4(a0,  a1,  a2,  a3);
    *(float4*)(&sm_a[qw][qlane * 16u + 4u])  = make_float4(a4,  a5,  a6,  a7);
    *(float4*)(&sm_a[qw][qlane * 16u + 8u])  = make_float4(a8,  a9,  a10, a11);
    *(float4*)(&sm_a[qw][qlane * 16u + 12u]) = make_float4(a12, a13, a14, a15);
    __syncthreads();

    if (threadIdx.x < 16u) {
        const uint32_t hlane = threadIdx.x;
        const float my_l = sm_l[hlane];
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        float* dst = g_full_attn_fp8_partial + (((size_t)m * INK2_HQ + h) * n_splits + split) * 132u;
        if (hlane == 0u) {
            dst[0] = gm;
            dst[1] = gl;
        }
        *(float4*)(dst + 4u + hlane * 8u)      = o_lo;
        *(float4*)(dst + 4u + hlane * 8u + 4u) = o_hi;
    }
}

__global__ void __launch_bounds__(32) k_attn_full_fp8_decode_reduce(
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_splits,
    uint32_t M)
{
    const uint32_t h     = blockIdx.x;
    const uint32_t m     = blockIdx.y;
    const uint32_t hlane = threadIdx.x;
    if (m >= M || h >= INK2_HQ || hlane >= 16u) return;

    const float sink_m = sinks[(size_t)m * INK2_HQ + h];
    float my_m = (hlane == n_splits) ? sink_m : -FLT_MAX;
    float my_l = (hlane == n_splits) ? 1.0f : 0.0f;
    if (hlane < n_splits) {
        const float* src = g_full_attn_fp8_partial + (((size_t)m * INK2_HQ + h) * n_splits + hlane) * 132u;
        my_m = src[0];
        my_l = src[1];
    }
    float gm = (my_l > 0.0f) ? my_m : -FLT_MAX;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
    }
    const float my_sc = (my_l > 0.0f) ? expf(my_m - gm) : 0.0f;
    const float gl = halfwarp_sum(my_l * my_sc);

    float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const float sc = __shfl_sync(0x0000ffffu, my_sc, (int)s);
        if (sc > 0.0f) {
            const float* src = g_full_attn_fp8_partial + (((size_t)m * INK2_HQ + h) * n_splits + s) * 132u
                             + 4u + hlane * 8u;
            const float4 al = *(const float4*)(src);
            const float4 ah = *(const float4*)(src + 4u);
            o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
            o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
            o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
            o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
        }
    }

    const float inv_l = 1.0f / gl;
    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D + hlane * 8u;
    float4 ga, gb;
    load_bf16x8_f32(gate + q_off, ga, gb);
    *(uint4*)(out + q_off) = pack_bf16x8(
        make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                    (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
        make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                    (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
}

/* Single-pass 16-quarter-warp (128-bit FP8 loads) Full Paged FP8 Attention for B >= 5 decode / small M prefill */
__global__ void __launch_bounds__(128) k_attn_full_fp8_mw(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ pool_k_fp8,
    const __nv_fp8_e4m3* __restrict__ pool_v_fp8,
    const float* __restrict__ pool_k_scale,
    const float* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    const uint32_t h     = blockIdx.x;
    const uint32_t m     = blockIdx.y;
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t qw    = threadIdx.x >> 3;  /* 0..15 */
    const uint32_t qlane = threadIdx.x & 7u;  /* 0..7 */

    const uint32_t kvh       = h / INK2_GQA;
    const uint32_t slot      = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos      = pos[m];
    const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const int32_t* pt        = page_tables + (size_t)slot * max_pages_per_seq;

    const size_t q_off16 = ((size_t)m * INK2_HQ + h) * INK2_D + qlane * 16u;
    float4 q0, q1, q2, q3;
    load_bf16x8_f32(q + q_off16,      q0, q1);
    load_bf16x8_f32(q + q_off16 + 8u, q2, q3);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;

    float m_max = (qw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (qw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint32_t lp = 0u; lp < num_pages; ++lp) {
        const uint32_t kp = lp * INK2_KV_PAGE_TOKENS + qw;
        if (kp <= qpos) {
            const int32_t ppage = pt[lp];
            const size_t head_idx = ((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + qw)
                                     * INK2_HKV) + kvh;
            const size_t kv_off = head_idx * INK2_D + qlane * 16u;
            const uint4 kv_k = *(const uint4*)(pool_k_fp8 + kv_off);
            const uint4 kv_v = *(const uint4*)(pool_v_fp8 + kv_off);
            const float ks   = pool_k_scale[head_idx];
            const float vs   = pool_v_scale[head_idx];

            const float dot = fp8_16_dot(kv_k, q0, q1, q2, q3);
            float score = (qw_sum(dot) * ks) * INK2_INV_SQRT_D;
            const uint32_t dist = qpos - kp;
            if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

            const float new_max = fmaxf(m_max, score);
            const float alpha   = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
            const float p       = expf(score - new_max);
            const float pv      = p * vs;
            l_sum = fmaf(l_sum, alpha, p);

            const float4 v0 = e4m3x4_to_f32x4_fast(kv_v.x);
            const float4 v1 = e4m3x4_to_f32x4_fast(kv_v.y);
            const float4 v2 = e4m3x4_to_f32x4_fast(kv_v.z);
            const float4 v3 = e4m3x4_to_f32x4_fast(kv_v.w);
            a0  = fmaf(a0,  alpha, pv * v0.x); a1  = fmaf(a1,  alpha, pv * v0.y);
            a2  = fmaf(a2,  alpha, pv * v0.z); a3  = fmaf(a3,  alpha, pv * v0.w);
            a4  = fmaf(a4,  alpha, pv * v1.x); a5  = fmaf(a5,  alpha, pv * v1.y);
            a6  = fmaf(a6,  alpha, pv * v1.z); a7  = fmaf(a7,  alpha, pv * v1.w);
            a8  = fmaf(a8,  alpha, pv * v2.x); a9  = fmaf(a9,  alpha, pv * v2.y);
            a10 = fmaf(a10, alpha, pv * v2.z); a11 = fmaf(a11, alpha, pv * v2.w);
            a12 = fmaf(a12, alpha, pv * v3.x); a13 = fmaf(a13, alpha, pv * v3.y);
            a14 = fmaf(a14, alpha, pv * v3.z); a15 = fmaf(a15, alpha, pv * v3.w);
            m_max = new_max;
        }
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    if (qlane == 0u) {
        sm_m[qw] = m_max;
        sm_l[qw] = l_sum;
    }
    *(float4*)(&sm_a[qw][qlane * 16u])       = make_float4(a0,  a1,  a2,  a3);
    *(float4*)(&sm_a[qw][qlane * 16u + 4u])  = make_float4(a4,  a5,  a6,  a7);
    *(float4*)(&sm_a[qw][qlane * 16u + 8u])  = make_float4(a8,  a9,  a10, a11);
    *(float4*)(&sm_a[qw][qlane * 16u + 12u]) = make_float4(a12, a13, a14, a15);
    __syncthreads();

    if (threadIdx.x < 16u) {
        const uint32_t hlane = threadIdx.x;
        const float my_l = sm_l[hlane];
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        const float inv_l = 1.0f / gl;
        const size_t out_off = ((size_t)m * INK2_HQ + h) * INK2_D + hlane * 8u;
        float4 ga, gb;
        load_bf16x8_f32(gate + out_off, ga, gb);
        *(uint4*)(out + out_off) = pack_bf16x8(
            make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                        (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
            make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                        (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
    }
}

/* Exact-FP32 SMEM-Tiled FP8 Full Paged FlashAttention (M >= 16 prefill, 24x KV reuse, 128-bit FP8 loads) */
__global__ void __launch_bounds__(192) k_attn_full_fp8_tiled(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ pool_k_fp8,
    const __nv_fp8_e4m3* __restrict__ pool_v_fp8,
    const float* __restrict__ pool_k_scale,
    const float* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    __shared__ uint4 s_k[16][8]; /* 2 KiB: 16 tokens x 128 FP8 (8 uint4s/row = 16 uint2s/row) */
    __shared__ uint4 s_v[16][8]; /* 2 KiB */
    __shared__ float s_ks[16];
    __shared__ float s_vs[16];
    __shared__ uint32_t s_same_slot;
    __shared__ uint32_t s_slot0;
    __shared__ uint32_t s_max_qpos;

    const uint32_t kvh      = blockIdx.x;
    const uint32_t m_base   = blockIdx.y * 8u;
    const uint32_t m_end    = (m_base + 8u < M) ? (m_base + 8u) : M;
    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;        /* 0..11 */
    const uint32_t hlane    = tid & 15u;       /* 0..15 -> 8 dims/lane */
    const uint32_t gqa_off  = hw % 3u;
    const uint32_t pair_idx = hw / 3u;
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    if (tid == 0u) {
        const uint32_t s0 = slot_ids ? slot_ids[m_base] : 0u;
        uint32_t same = 1u;
        uint32_t mq = pos[m_base];
        for (uint32_t mm = m_base + 1u; mm < m_end; ++mm) {
            if (slot_ids && slot_ids[mm] != s0) same = 0u;
            const uint32_t p = pos[mm];
            if (p > mq) mq = p;
        }
        s_same_slot = same;
        s_slot0     = s0;
        s_max_qpos  = mq;
    }
    __syncthreads();

    const uint32_t m0 = m_base + pair_idx * 2u;
    const uint32_t m1 = m0 + 1u;
    const bool valid0 = (m0 < M);
    const bool valid1 = (m1 < M);

    if (s_same_slot == 0u) {
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t mm = m0 + sub;
            if (mm >= M) continue;
            const uint32_t slot = slot_ids ? slot_ids[mm] : 0u;
            const uint32_t qpos = pos[mm];
            const int32_t* pt   = page_tables + (size_t)slot * max_pages_per_seq;
            const size_t q_off  = ((size_t)mm * INK2_HQ + h) * INK2_D + hlane * 8u;
            float4 q_lo, q_hi;
            load_bf16x8_f32(q + q_off, q_lo, q_hi);
            const __nv_bfloat16* relp = rel_logits + ((size_t)mm * INK2_HQ + h) * INK2_REL_EXTENT;

            float m_max = sinks[(size_t)mm * INK2_HQ + h];
            float l_sum = 1.0f;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
            for (uint32_t lp = 0u; lp < num_pages; ++lp) {
                const int32_t ppage = pt[lp];
                const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;
                const uint32_t p_start = lp * INK2_KV_PAGE_TOKENS;
                const uint32_t p_end   = (p_start + INK2_KV_PAGE_TOKENS - 1u < qpos)
                                             ? (p_start + INK2_KV_PAGE_TOKENS - 1u) : qpos;
                for (uint32_t kp = p_start; kp <= p_end; ++kp) {
                    const size_t head_idx = ((page_base + (kp - p_start)) * INK2_HKV) + kvh;
                    const size_t kv_off   = head_idx * INK2_D + hlane * 8u;
                    const uint2 kv_k = *(const uint2*)(pool_k_fp8 + kv_off);
                    const uint2 kv_v = *(const uint2*)(pool_v_fp8 + kv_off);
                    const float ks   = pool_k_scale[head_idx];
                    const float vs   = pool_v_scale[head_idx];
                    float score = (halfwarp_sum(fp8_oct_dot(kv_k, q_lo, q_hi)) * ks) * INK2_INV_SQRT_D;
                    const uint32_t dist = qpos - kp;
                    if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);
                    const float nm = fmaxf(m_max, score);
                    const float al = expf(m_max - nm);
                    const float p  = expf(score - nm);
                    const float pv = p * vs;
                    l_sum = fmaf(l_sum, al, p);
                    const float4 vl = e4m3x4_to_f32x4_fast(kv_v.x);
                    const float4 vh = e4m3x4_to_f32x4_fast(kv_v.y);
                    a0 = fmaf(a0, al, pv * vl.x); a1 = fmaf(a1, al, pv * vl.y);
                    a2 = fmaf(a2, al, pv * vl.z); a3 = fmaf(a3, al, pv * vl.w);
                    a4 = fmaf(a4, al, pv * vh.x); a5 = fmaf(a5, al, pv * vh.y);
                    a6 = fmaf(a6, al, pv * vh.z); a7 = fmaf(a7, al, pv * vh.w);
                    m_max = nm;
                }
            }
            const float inv_l = 1.0f / l_sum;
            float4 ga, gb;
            load_bf16x8_f32(gate + q_off, ga, gb);
            *(uint4*)(out + q_off) = pack_bf16x8(
                make_float4((a0 * inv_l) * dev_sigmoid(ga.x), (a1 * inv_l) * dev_sigmoid(ga.y),
                            (a2 * inv_l) * dev_sigmoid(ga.z), (a3 * inv_l) * dev_sigmoid(ga.w)),
                make_float4((a4 * inv_l) * dev_sigmoid(gb.x), (a5 * inv_l) * dev_sigmoid(gb.y),
                            (a6 * inv_l) * dev_sigmoid(gb.z), (a7 * inv_l) * dev_sigmoid(gb.w)));
        }
        return;
    }

    const uint32_t qpos0 = valid0 ? pos[m0] : 0u;
    const uint32_t qpos1 = valid1 ? pos[m1] : 0u;
    const uint4 q0_raw = valid0 ? *(const uint4*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1_raw = valid1 ? *(const uint4*)(q + ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);

    const __nv_bfloat16* relp0 = valid0 ? (rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
    const __nv_bfloat16* relp1 = valid1 ? (rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;

    float m_max0 = valid0 ? sinks[(size_t)m0 * INK2_HQ + h] : 0.0f;
    float l_sum0 = 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = valid1 ? sinks[(size_t)m1 * INK2_HQ + h] : 0.0f;
    float l_sum1 = 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const int32_t* pt        = page_tables + (size_t)s_slot0 * max_pages_per_seq;
    const uint32_t max_qpos  = s_max_qpos;
    const uint32_t num_pages = (max_qpos / INK2_KV_PAGE_TOKENS) + 1u;

    for (uint32_t lp = 0u; lp < num_pages; ++lp) {
        const uint32_t k_base  = lp * INK2_KV_PAGE_TOKENS;
        const int32_t  ppage   = pt[lp];
        const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;

        /* Single 128-bit FP8 load per thread (tid < 128 -> 16 rows x 8 uint4s = full page!) */
        if (tid < 128u) {
            const uint32_t r  = tid >> 3;
            const uint32_t c  = tid & 7u;
            const uint32_t kp = k_base + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (kp <= max_qpos) {
                const size_t head_idx = ((page_base + r) * INK2_HKV) + kvh;
                const size_t off = head_idx * INK2_D + c * 16u;
                kv = *(const uint4*)(pool_k_fp8 + off);
                vv = *(const uint4*)(pool_v_fp8 + off);
                if (c == 0u) {
                    s_ks[r] = pool_k_scale[head_idx];
                    s_vs[r] = pool_v_scale[head_idx];
                }
            } else if (c == 0u) {
                s_ks[r] = 0.0f;
                s_vs[r] = 0.0f;
            }
            s_k[r][c] = kv;
            s_v[r][c] = vv;
        }
        __syncthreads();

        const uint32_t r_lim = (k_base + 15u <= max_qpos) ? 16u : (max_qpos - k_base + 1u);
        #pragma unroll 1
        for (uint32_t r = 0u; r < r_lim; ++r) {
            const uint32_t kp = k_base + r;
            const uint2 kv8   = ((const uint2*)s_k[r])[hlane];
            const uint2 vv8   = ((const uint2*)s_v[r])[hlane];
            const float ks    = s_ks[r];
            const float vs    = s_vs[r];

            if (valid0 && kp <= qpos0) {
                float score = (halfwarp_sum(fp8_oct_dot_u4(kv8, q0_raw)) * ks) * INK2_INV_SQRT_D;
                const uint32_t dist = qpos0 - kp;
                if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp0[dist]);
                const float nm = fmaxf(m_max0, score);
                const float al = expf(m_max0 - nm);
                const float p  = expf(score - nm);
                const float pv = p * vs;
                l_sum0 = fmaf(l_sum0, al, p);
                const float4 vl = e4m3x4_to_f32x4_fast(vv8.x);
                const float4 vh = e4m3x4_to_f32x4_fast(vv8.y);
                a0_0 = fmaf(a0_0, al, pv * vl.x); a0_1 = fmaf(a0_1, al, pv * vl.y);
                a0_2 = fmaf(a0_2, al, pv * vl.z); a0_3 = fmaf(a0_3, al, pv * vl.w);
                a0_4 = fmaf(a0_4, al, pv * vh.x); a0_5 = fmaf(a0_5, al, pv * vh.y);
                a0_6 = fmaf(a0_6, al, pv * vh.z); a0_7 = fmaf(a0_7, al, pv * vh.w);
                m_max0 = nm;
            }

            if (valid1 && kp <= qpos1) {
                float score = (halfwarp_sum(fp8_oct_dot_u4(kv8, q1_raw)) * ks) * INK2_INV_SQRT_D;
                const uint32_t dist = qpos1 - kp;
                if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp1[dist]);
                const float nm = fmaxf(m_max1, score);
                const float al = expf(m_max1 - nm);
                const float p  = expf(score - nm);
                const float pv = p * vs;
                l_sum1 = fmaf(l_sum1, al, p);
                const float4 vl = e4m3x4_to_f32x4_fast(vv8.x);
                const float4 vh = e4m3x4_to_f32x4_fast(vv8.y);
                a1_0 = fmaf(a1_0, al, pv * vl.x); a1_1 = fmaf(a1_1, al, pv * vl.y);
                a1_2 = fmaf(a1_2, al, pv * vl.z); a1_3 = fmaf(a1_3, al, pv * vl.w);
                a1_4 = fmaf(a1_4, al, pv * vh.x); a1_5 = fmaf(a1_5, al, pv * vh.y);
                a1_6 = fmaf(a1_6, al, pv * vh.z); a1_7 = fmaf(a1_7, al, pv * vh.w);
                m_max1 = nm;
            }
        }
        __syncthreads();
    }

    if (valid0) {
        const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum0;
        float4 ga, gb;
        load_bf16x8_f32(gate + q0_off, ga, gb);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l) * dev_sigmoid(ga.x), (a0_1 * inv_l) * dev_sigmoid(ga.y),
                        (a0_2 * inv_l) * dev_sigmoid(ga.z), (a0_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a0_4 * inv_l) * dev_sigmoid(gb.x), (a0_5 * inv_l) * dev_sigmoid(gb.y),
                        (a0_6 * inv_l) * dev_sigmoid(gb.z), (a0_7 * inv_l) * dev_sigmoid(gb.w)));
    }
    if (valid1) {
        const size_t q1_off = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum1;
        float4 ga, gb;
        load_bf16x8_f32(gate + q1_off, ga, gb);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l) * dev_sigmoid(ga.x), (a1_1 * inv_l) * dev_sigmoid(ga.y),
                        (a1_2 * inv_l) * dev_sigmoid(ga.z), (a1_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a1_4 * inv_l) * dev_sigmoid(gb.x), (a1_5 * inv_l) * dev_sigmoid(gb.y),
                        (a1_6 * inv_l) * dev_sigmoid(gb.z), (a1_7 * inv_l) * dev_sigmoid(gb.w)));
    }
}

void launch_attn_full_fp8(const __nv_bfloat16* d_q,
                          const __nv_fp8_e4m3* d_pool_k_fp8,
                          const __nv_fp8_e4m3* d_pool_v_fp8,
                          const float* d_pool_k_scale,
                          const float* d_pool_v_scale,
                          uint32_t full_idx,
                          const int32_t* d_page_tables,
                          uint32_t max_pages_per_seq,
                          const __nv_bfloat16* d_rel_logits,
                          const float* d_sinks,
                          const __nv_bfloat16* d_gate,
                          const uint32_t* d_slot_ids,
                          const uint32_t* d_pos,
                          __nv_bfloat16* d_out,
                          uint32_t M,
                          bool is_prefill,
                          cudaStream_t stream) {
    if (M == 0u) return;
    if (is_prefill && M >= 16u) {
        dim3 grid(INK2_HKV, (M + 7u) / 8u);
        k_attn_full_fp8_tiled<<<grid, 192, 0, stream>>>(
            d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
    } else if (M <= 4u) {
        const uint32_t n_splits = (M == 1u) ? 8u : 4u;
        dim3 g1(INK2_HQ, n_splits, M);
        k_attn_full_fp8_decode_splitk<<<g1, 128, 0, stream>>>(
            d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_slot_ids, d_pos, n_splits, M);
        dim3 g2(INK2_HQ, M);
        k_attn_full_fp8_decode_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, M);
    } else {
        dim3 grid(INK2_HQ, M);
        k_attn_full_fp8_mw<<<grid, 128, 0, stream>>>(
            d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
    }
}

/* 15E. Sliding-Window Decode FP8 Attention (32 quarter-warps = 256 threads, 128-bit FP8 loads) */
__global__ void __launch_bounds__(256) k_attn_sliding_fp8(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    const __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    const float* __restrict__ ring_k_scale,
    const float* __restrict__ ring_v_scale,
    uint32_t swa_idx,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    const uint32_t h     = blockIdx.x;
    const uint32_t m     = blockIdx.y;
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t qw    = threadIdx.x >> 3;  /* 0..31 */
    const uint32_t qlane = threadIdx.x & 7u;  /* 0..7  -> 16 dims/lane */

    const uint32_t kvh     = h / INK2_GQA;
    const uint32_t slot    = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos    = pos[m];
    const uint32_t k_start = (qpos + 1u > INK2_SWA_WINDOW) ? (qpos + 1u - INK2_SWA_WINDOW) : 0u;

    const size_t q_off16 = ((size_t)m * INK2_HQ + h) * INK2_D + qlane * 16u;
    float4 q0, q1, q2, q3;
    load_bf16x8_f32(q + q_off16,      q0, q1);
    load_bf16x8_f32(q + q_off16 + 8u, q2, q3);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;
    const size_t ring_base    = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    float m_max = (qw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (qw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint32_t kp = k_start + qw; kp <= qpos; kp += 32u) {
        const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
        const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
        const size_t kv_off   = head_idx * INK2_D + qlane * 16u;
        const uint4 kv_k = *(const uint4*)(ring_k_fp8 + kv_off);
        const uint4 kv_v = *(const uint4*)(ring_v_fp8 + kv_off);
        const float ks   = ring_k_scale[head_idx];
        const float vs   = ring_v_scale[head_idx];

        const float dot = fp8_16_dot(kv_k, q0, q1, q2, q3);
        float score = (qw_sum(dot) * ks) * INK2_INV_SQRT_D;
        const uint32_t dist = qpos - kp;
        if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

        const float new_max = fmaxf(m_max, score);
        const float alpha   = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
        const float p       = expf(score - new_max);
        const float pv      = p * vs;
        l_sum = fmaf(l_sum, alpha, p);

        const float4 v0 = e4m3x4_to_f32x4_fast(kv_v.x);
        const float4 v1 = e4m3x4_to_f32x4_fast(kv_v.y);
        const float4 v2 = e4m3x4_to_f32x4_fast(kv_v.z);
        const float4 v3 = e4m3x4_to_f32x4_fast(kv_v.w);
        a0  = fmaf(a0,  alpha, pv * v0.x); a1  = fmaf(a1,  alpha, pv * v0.y);
        a2  = fmaf(a2,  alpha, pv * v0.z); a3  = fmaf(a3,  alpha, pv * v0.w);
        a4  = fmaf(a4,  alpha, pv * v1.x); a5  = fmaf(a5,  alpha, pv * v1.y);
        a6  = fmaf(a6,  alpha, pv * v1.z); a7  = fmaf(a7,  alpha, pv * v1.w);
        a8  = fmaf(a8,  alpha, pv * v2.x); a9  = fmaf(a9,  alpha, pv * v2.y);
        a10 = fmaf(a10, alpha, pv * v2.z); a11 = fmaf(a11, alpha, pv * v2.w);
        a12 = fmaf(a12, alpha, pv * v3.x); a13 = fmaf(a13, alpha, pv * v3.y);
        a14 = fmaf(a14, alpha, pv * v3.z); a15 = fmaf(a15, alpha, pv * v3.w);
        m_max = new_max;
    }

    __shared__ float sm_m[32];
    __shared__ float sm_l[32];
    __shared__ float sm_a[32][128];

    if (qlane == 0u) {
        sm_m[qw] = m_max;
        sm_l[qw] = l_sum;
    }
    *(float4*)(&sm_a[qw][qlane * 16u])       = make_float4(a0,  a1,  a2,  a3);
    *(float4*)(&sm_a[qw][qlane * 16u + 4u])  = make_float4(a4,  a5,  a6,  a7);
    *(float4*)(&sm_a[qw][qlane * 16u + 8u])  = make_float4(a8,  a9,  a10, a11);
    *(float4*)(&sm_a[qw][qlane * 16u + 12u]) = make_float4(a12, a13, a14, a15);
    __syncthreads();

    /* All 32 lanes of warp 0 reduce 32 quarter-warps in parallel (1 expf, 4 dims/lane -> 128 dims!) */
    if (threadIdx.x < 32u) {
        const uint32_t lane = threadIdx.x;
        const float my_l  = sm_l[lane];
        const float gm    = warp_max((my_l > 0.0f) ? sm_m[lane] : -FLT_MAX);
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[lane] - gm) : 0.0f;
        const float gl    = warp_sum(my_l * my_sc);

        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 32; ++w) {
            const float sc = __shfl_sync(0xffffffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 a = *(const float4*)(&sm_a[w][lane * 4u]);
                o.x = fmaf(a.x, sc, o.x);
                o.y = fmaf(a.y, sc, o.y);
                o.z = fmaf(a.z, sc, o.z);
                o.w = fmaf(a.w, sc, o.w);
            }
        }
        const float inv_l = 1.0f / gl;
        const size_t d4 = ((size_t)m * INK2_HQ + h) * INK2_D + lane * 4u;
        const float4 g  = load_bf16x4_f32(gate + d4);
        *(uint2*)(out + d4) = pack_bf16x4(make_float4(
            (o.x * inv_l) * dev_sigmoid(g.x), (o.y * inv_l) * dev_sigmoid(g.y),
            (o.z * inv_l) * dev_sigmoid(g.z), (o.w * inv_l) * dev_sigmoid(g.w)));
    }
}

void launch_attn_sliding_fp8(const __nv_bfloat16* d_q,
                             const __nv_fp8_e4m3* d_ring_k_fp8,
                             const __nv_fp8_e4m3* d_ring_v_fp8,
                             const float* d_ring_k_scale,
                             const float* d_ring_v_scale,
                             uint32_t swa_idx,
                             const __nv_bfloat16* d_rel_logits,
                             const float* d_sinks,
                             const __nv_bfloat16* d_gate,
                             const uint32_t* d_slot_ids,
                             const uint32_t* d_pos,
                             __nv_bfloat16* d_out,
                             uint32_t M,
                             cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HQ, M);
    k_attn_sliding_fp8<<<grid, 256, 0, stream>>>(
        d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        swa_idx, d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
}

/* 15F. Sliding-Window Chunked Prefill FP8 Attention:
 *   - Past tokens (kp < start_pos): FP8 ring + scales (128-bit loads)
 *   - Current chunk (kp >= start_pos): BF16 normalized scratch (exact)
 *   - Straddling tile (at most 1 per chunk): bit-exact E4M3->BF16 conversion in SMEM + s_ks/s_vs! */
__global__ void __launch_bounds__(192) k_attn_sliding_prefill_fp8_tiled(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    const __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    const float* __restrict__ ring_k_scale,
    const float* __restrict__ ring_v_scale,
    const __nv_bfloat16* __restrict__ chunk_k,
    const __nv_bfloat16* __restrict__ chunk_v,
    uint32_t swa_idx,
    uint32_t sess,
    uint32_t start_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    /* Shared union storage: [16][16] uint4 (4 KiB each) holds either BF16 [16][16] or FP8 [16][8] */
    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    __shared__ float s_ks[16];
    __shared__ float s_vs[16];

    const uint32_t kvh      = blockIdx.x;
    const uint32_t m_base   = blockIdx.y * 8u;
    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;
    const uint32_t hlane    = tid & 15u;
    const uint32_t gqa_off  = hw % 3u;
    const uint32_t pair_idx = hw / 3u;
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    const uint32_t m0    = m_base + pair_idx * 2u;
    const uint32_t m1    = m0 + 1u;
    const bool valid0    = (m0 < M);
    const bool valid1    = (m1 < M);
    const uint32_t qpos0 = start_pos + m0;
    const uint32_t qpos1 = start_pos + m1;

    const uint4 q0_raw = valid0 ? *(const uint4*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1_raw = valid1 ? *(const uint4*)(q + ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);

    const __nv_bfloat16* relp0 = valid0 ? (rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
    const __nv_bfloat16* relp1 = valid1 ? (rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;

    float m_max0 = valid0 ? sinks[(size_t)m0 * INK2_HQ + h] : 0.0f;
    float l_sum0 = 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = valid1 ? sinks[(size_t)m1 * INK2_HQ + h] : 0.0f;
    float l_sum1 = 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const uint32_t m_end_pos = start_pos + ((m_base + 7u < M) ? (m_base + 7u) : (M - 1u));
    const uint32_t q_min_pos = start_pos + m_base;
    const uint32_t k_lo      = (q_min_pos + 1u > INK2_SWA_WINDOW) ? (q_min_pos + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = m_end_pos;
    const size_t ring_base   = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    for (uint32_t k_base = k_lo; k_base <= k_hi; k_base += 16u) {
        const uint32_t r_lim = (k_base + 15u <= k_hi) ? 16u : (k_hi - k_base + 1u);
        const bool all_past  = (k_base + r_lim <= start_pos);

        if (all_past) {
            /* Fast all-FP8 path: 1 x 128-bit load per thread (tid < 128) */
            if (tid < 128u) {
                const uint32_t r  = tid >> 3;
                const uint32_t c  = tid & 7u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (r < r_lim) {
                    const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                    const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                    const size_t off      = head_idx * INK2_D + c * 16u;
                    kv = *(const uint4*)(ring_k_fp8 + off);
                    vv = *(const uint4*)(ring_v_fp8 + off);
                    if (c == 0u) {
                        s_ks[r] = ring_k_scale[head_idx];
                        s_vs[r] = ring_v_scale[head_idx];
                    }
                } else if (c == 0u) {
                    s_ks[r] = 0.0f;
                    s_vs[r] = 0.0f;
                }
                s_k[r][c] = kv;
                s_v[r][c] = vv;
            }
            __syncthreads();

            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const uint32_t kp = k_base + r;
                const uint2 kv8   = ((const uint2*)s_k[r])[hlane];
                const uint2 vv8   = ((const uint2*)s_v[r])[hlane];
                const float ks    = s_ks[r];
                const float vs    = s_vs[r];

                if (valid0 && kp <= qpos0) {
                    const uint32_t dist = qpos0 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float score = fmaf(halfwarp_sum(fp8_oct_dot_u4(kv8, q0_raw)) * ks,
                                                 INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                        const float nm = fmaxf(m_max0, score);
                        const float al = expf(m_max0 - nm);
                        const float p  = expf(score - nm);
                        const float pv = p * vs;
                        l_sum0 = fmaf(l_sum0, al, p);
                        const float4 vl = e4m3x4_to_f32x4_fast(vv8.x);
                        const float4 vh = e4m3x4_to_f32x4_fast(vv8.y);
                        a0_0 = fmaf(a0_0, al, pv * vl.x); a0_1 = fmaf(a0_1, al, pv * vl.y);
                        a0_2 = fmaf(a0_2, al, pv * vl.z); a0_3 = fmaf(a0_3, al, pv * vl.w);
                        a0_4 = fmaf(a0_4, al, pv * vh.x); a0_5 = fmaf(a0_5, al, pv * vh.y);
                        a0_6 = fmaf(a0_6, al, pv * vh.z); a0_7 = fmaf(a0_7, al, pv * vh.w);
                        m_max0 = nm;
                    }
                }
                if (valid1 && kp <= qpos1) {
                    const uint32_t dist = qpos1 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float score = fmaf(halfwarp_sum(fp8_oct_dot_u4(kv8, q1_raw)) * ks,
                                                 INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                        const float nm = fmaxf(m_max1, score);
                        const float al = expf(m_max1 - nm);
                        const float p  = expf(score - nm);
                        const float pv = p * vs;
                        l_sum1 = fmaf(l_sum1, al, p);
                        const float4 vl = e4m3x4_to_f32x4_fast(vv8.x);
                        const float4 vh = e4m3x4_to_f32x4_fast(vv8.y);
                        a1_0 = fmaf(a1_0, al, pv * vl.x); a1_1 = fmaf(a1_1, al, pv * vl.y);
                        a1_2 = fmaf(a1_2, al, pv * vl.z); a1_3 = fmaf(a1_3, al, pv * vl.w);
                        a1_4 = fmaf(a1_4, al, pv * vh.x); a1_5 = fmaf(a1_5, al, pv * vh.y);
                        a1_6 = fmaf(a1_6, al, pv * vh.z); a1_7 = fmaf(a1_7, al, pv * vh.w);
                        m_max1 = nm;
                    }
                }
            }
            __syncthreads();
        } else {
            /* All-chunk BF16 OR single straddling tile:
             * past FP8 rows convert bit-exactly to BF16 via e4m3x8_to_bf16x8_fast + s_ks/s_vs! */
            for (uint32_t idx = tid; idx < 256u; idx += 192u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c  = idx & 15u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (r < r_lim) {
                    if (kp < start_pos) {
                        const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                        const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                        const size_t off      = head_idx * INK2_D + c * 8u;
                        kv = e4m3x8_to_bf16x8_fast(*(const uint2*)(ring_k_fp8 + off));
                        vv = e4m3x8_to_bf16x8_fast(*(const uint2*)(ring_v_fp8 + off));
                        if (c == 0u) {
                            s_ks[r] = ring_k_scale[head_idx];
                            s_vs[r] = ring_v_scale[head_idx];
                        }
                    } else {
                        const uint32_t cm = kp - start_pos;
                        const size_t off  = ((size_t)cm * INK2_HKV + kvh) * INK2_D + c * 8u;
                        kv = *(const uint4*)(chunk_k + off);
                        vv = *(const uint4*)(chunk_v + off);
                        if (c == 0u) {
                            s_ks[r] = 1.0f;
                            s_vs[r] = 1.0f;
                        }
                    }
                } else if (c == 0u) {
                    s_ks[r] = 0.0f;
                    s_vs[r] = 0.0f;
                }
                s_k[r][c] = kv;
                s_v[r][c] = vv;
            }
            __syncthreads();

            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const uint32_t kp = k_base + r;
                const uint4 kv    = s_k[r][hlane];
                const uint4 vv    = s_v[r][hlane];
                const float ks    = s_ks[r];
                const float vs    = s_vs[r];

                if (valid0 && kp <= qpos0) {
                    const uint32_t dist = qpos0 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float score = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q0_raw)) * ks,
                                                 INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                        const float nm = fmaxf(m_max0, score);
                        const float al = expf(m_max0 - nm);
                        const float p  = expf(score - nm);
                        const float pv = p * vs;
                        l_sum0 = fmaf(l_sum0, al, p);
                        a0_0 = fmaf(a0_0, al, pv * bf16x2_lo_f32(vv.x)); a0_1 = fmaf(a0_1, al, pv * bf16x2_hi_f32(vv.x));
                        a0_2 = fmaf(a0_2, al, pv * bf16x2_lo_f32(vv.y)); a0_3 = fmaf(a0_3, al, pv * bf16x2_hi_f32(vv.y));
                        a0_4 = fmaf(a0_4, al, pv * bf16x2_lo_f32(vv.z)); a0_5 = fmaf(a0_5, al, pv * bf16x2_hi_f32(vv.z));
                        a0_6 = fmaf(a0_6, al, pv * bf16x2_lo_f32(vv.w)); a0_7 = fmaf(a0_7, al, pv * bf16x2_hi_f32(vv.w));
                        m_max0 = nm;
                    }
                }
                if (valid1 && kp <= qpos1) {
                    const uint32_t dist = qpos1 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float score = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q1_raw)) * ks,
                                                 INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                        const float nm = fmaxf(m_max1, score);
                        const float al = expf(m_max1 - nm);
                        const float p  = expf(score - nm);
                        const float pv = p * vs;
                        l_sum1 = fmaf(l_sum1, al, p);
                        a1_0 = fmaf(a1_0, al, pv * bf16x2_lo_f32(vv.x)); a1_1 = fmaf(a1_1, al, pv * bf16x2_hi_f32(vv.x));
                        a1_2 = fmaf(a1_2, al, pv * bf16x2_lo_f32(vv.y)); a1_3 = fmaf(a1_3, al, pv * bf16x2_hi_f32(vv.y));
                        a1_4 = fmaf(a1_4, al, pv * bf16x2_lo_f32(vv.z)); a1_5 = fmaf(a1_5, al, pv * bf16x2_hi_f32(vv.z));
                        a1_6 = fmaf(a1_6, al, pv * bf16x2_lo_f32(vv.w)); a1_7 = fmaf(a1_7, al, pv * bf16x2_hi_f32(vv.w));
                        m_max1 = nm;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (valid0) {
        const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum0;
        float4 ga, gb;
        load_bf16x8_f32(gate + q0_off, ga, gb);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l) * dev_sigmoid(ga.x), (a0_1 * inv_l) * dev_sigmoid(ga.y),
                        (a0_2 * inv_l) * dev_sigmoid(ga.z), (a0_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a0_4 * inv_l) * dev_sigmoid(gb.x), (a0_5 * inv_l) * dev_sigmoid(gb.y),
                        (a0_6 * inv_l) * dev_sigmoid(gb.z), (a0_7 * inv_l) * dev_sigmoid(gb.w)));
    }
    if (valid1) {
        const size_t q1_off = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum1;
        float4 ga, gb;
        load_bf16x8_f32(gate + q1_off, ga, gb);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l) * dev_sigmoid(ga.x), (a1_1 * inv_l) * dev_sigmoid(ga.y),
                        (a1_2 * inv_l) * dev_sigmoid(ga.z), (a1_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a1_4 * inv_l) * dev_sigmoid(gb.x), (a1_5 * inv_l) * dev_sigmoid(gb.y),
                        (a1_6 * inv_l) * dev_sigmoid(gb.z), (a1_7 * inv_l) * dev_sigmoid(gb.w)));
    }
}

/* Multi-quarter-warp (16 qw = 128 threads, 128-bit FP8 loads) SWA prefill for M < 16 */
__global__ void __launch_bounds__(128) k_attn_sliding_prefill_fp8_mw(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    const __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    const float* __restrict__ ring_k_scale,
    const float* __restrict__ ring_v_scale,
    const __nv_bfloat16* __restrict__ chunk_k,
    const __nv_bfloat16* __restrict__ chunk_v,
    uint32_t swa_idx,
    uint32_t sess,
    uint32_t start_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    const uint32_t h     = blockIdx.x;
    const uint32_t m     = blockIdx.y;
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t qw    = threadIdx.x >> 3;  /* 0..15 */
    const uint32_t qlane = threadIdx.x & 7u;  /* 0..7  -> 16 dims/lane */

    const uint32_t kvh     = h / INK2_GQA;
    const uint32_t qpos    = start_pos + m;
    const uint32_t k_start = (qpos + 1u > INK2_SWA_WINDOW) ? (qpos + 1u - INK2_SWA_WINDOW) : 0u;

    const size_t q_off16 = ((size_t)m * INK2_HQ + h) * INK2_D + qlane * 16u;
    float4 q0, q1, q2, q3;
    load_bf16x8_f32(q + q_off16,      q0, q1);
    load_bf16x8_f32(q + q_off16 + 8u, q2, q3);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;
    const size_t ring_base    = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    float m_max = (qw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (qw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint32_t kp = k_start + qw; kp <= qpos; kp += 16u) {
        float dot, ks, vs;
        float4 v0, v1, v2, v3;
        if (kp < start_pos) {
            const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
            const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
            const size_t kv_off   = head_idx * INK2_D + qlane * 16u;
            const uint4 kv_k = *(const uint4*)(ring_k_fp8 + kv_off);
            const uint4 kv_v = *(const uint4*)(ring_v_fp8 + kv_off);
            ks  = ring_k_scale[head_idx];
            vs  = ring_v_scale[head_idx];
            dot = fp8_16_dot(kv_k, q0, q1, q2, q3);
            v0  = e4m3x4_to_f32x4_fast(kv_v.x);
            v1  = e4m3x4_to_f32x4_fast(kv_v.y);
            v2  = e4m3x4_to_f32x4_fast(kv_v.z);
            v3  = e4m3x4_to_f32x4_fast(kv_v.w);
        } else {
            const uint32_t cm   = kp - start_pos;
            const size_t kv_off = ((size_t)cm * INK2_HKV + kvh) * INK2_D + qlane * 16u;
            const uint4 kk0 = *(const uint4*)(chunk_k + kv_off);
            const uint4 kk1 = *(const uint4*)(chunk_k + kv_off + 8u);
            ks  = 1.0f;
            vs  = 1.0f;
            dot = bf16_oct_dot(kk0, q0, q1) + bf16_oct_dot(kk1, q2, q3);
            load_bf16x8_f32(chunk_v + kv_off,      v0, v1);
            load_bf16x8_f32(chunk_v + kv_off + 8u, v2, v3);
        }

        float score = (qw_sum(dot) * ks) * INK2_INV_SQRT_D;
        const uint32_t dist = qpos - kp;
        if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

        const float new_max = fmaxf(m_max, score);
        const float alpha   = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
        const float p       = expf(score - new_max);
        const float pv      = p * vs;
        l_sum = fmaf(l_sum, alpha, p);
        a0  = fmaf(a0,  alpha, pv * v0.x); a1  = fmaf(a1,  alpha, pv * v0.y);
        a2  = fmaf(a2,  alpha, pv * v0.z); a3  = fmaf(a3,  alpha, pv * v0.w);
        a4  = fmaf(a4,  alpha, pv * v1.x); a5  = fmaf(a5,  alpha, pv * v1.y);
        a6  = fmaf(a6,  alpha, pv * v1.z); a7  = fmaf(a7,  alpha, pv * v1.w);
        a8  = fmaf(a8,  alpha, pv * v2.x); a9  = fmaf(a9,  alpha, pv * v2.y);
        a10 = fmaf(a10, alpha, pv * v2.z); a11 = fmaf(a11, alpha, pv * v2.w);
        a12 = fmaf(a12, alpha, pv * v3.x); a13 = fmaf(a13, alpha, pv * v3.y);
        a14 = fmaf(a14, alpha, pv * v3.z); a15 = fmaf(a15, alpha, pv * v3.w);
        m_max = new_max;
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    if (qlane == 0u) {
        sm_m[qw] = m_max;
        sm_l[qw] = l_sum;
    }
    *(float4*)(&sm_a[qw][qlane * 16u])       = make_float4(a0,  a1,  a2,  a3);
    *(float4*)(&sm_a[qw][qlane * 16u + 4u])  = make_float4(a4,  a5,  a6,  a7);
    *(float4*)(&sm_a[qw][qlane * 16u + 8u])  = make_float4(a8,  a9,  a10, a11);
    *(float4*)(&sm_a[qw][qlane * 16u + 12u]) = make_float4(a12, a13, a14, a15);
    __syncthreads();

    if (threadIdx.x < 16u) {
        const uint32_t hlane = threadIdx.x;
        const float my_l = sm_l[hlane];
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        const float inv_l = 1.0f / gl;
        const size_t out_off = ((size_t)m * INK2_HQ + h) * INK2_D + hlane * 8u;
        float4 ga, gb;
        load_bf16x8_f32(gate + out_off, ga, gb);
        *(uint4*)(out + out_off) = pack_bf16x8(
            make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                        (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
            make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                        (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
    }
}

void launch_attn_sliding_prefill_fp8(const __nv_bfloat16* d_q,
                                     const __nv_fp8_e4m3* d_ring_k_fp8,
                                     const __nv_fp8_e4m3* d_ring_v_fp8,
                                     const float* d_ring_k_scale,
                                     const float* d_ring_v_scale,
                                     const __nv_bfloat16* d_chunk_k,
                                     const __nv_bfloat16* d_chunk_v,
                                     uint32_t swa_idx,
                                     uint32_t sess,
                                     uint32_t start_pos,
                                     const __nv_bfloat16* d_rel_logits,
                                     const float* d_sinks,
                                     const __nv_bfloat16* d_gate,
                                     __nv_bfloat16* d_out,
                                     uint32_t M,
                                     cudaStream_t stream) {
    if (M == 0u) return;
    if (M >= 16u) {
        dispatch_attn_sliding_prefill_tc<INK2_SWA_KV_FP8_G128, false>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_chunk_k, d_chunk_v, swa_idx, sess, start_pos,
            nullptr, nullptr, nullptr, nullptr,
            d_rel_logits, d_sinks, d_gate, d_out, M, M, stream);
    } else {
        dim3 grid(INK2_HQ, M);
        k_attn_sliding_prefill_fp8_mw<<<grid, 128, 0, stream>>>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_chunk_k, d_chunk_v, swa_idx, sess, start_pos,
            d_rel_logits, d_sinks, d_gate, d_out, M);
    }
}

void launch_copy_kv_page_fp8(__nv_fp8_e4m3* d_pool_k_fp8,
                             __nv_fp8_e4m3* d_pool_v_fp8,
                             float* d_pool_k_scale,
                             float* d_pool_v_scale,
                             int32_t dst_page,
                             int32_t src_page,
                             cudaStream_t stream) {
    const size_t head_elems  = (size_t)INK2_N_FULL_LOGICAL * INK2_KV_PAGE_TOKENS * INK2_HKV;
    const size_t data_elems  = head_elems * INK2_D;
    const size_t data_bytes  = data_elems * sizeof(__nv_fp8_e4m3);
    const size_t scale_bytes = head_elems * sizeof(float);
    cudaMemcpyAsync(d_pool_k_fp8 + (size_t)dst_page * data_elems,
                    d_pool_k_fp8 + (size_t)src_page * data_elems,
                    data_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_pool_v_fp8 + (size_t)dst_page * data_elems,
                    d_pool_v_fp8 + (size_t)src_page * data_elems,
                    data_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_pool_k_scale + (size_t)dst_page * head_elems,
                    d_pool_k_scale + (size_t)src_page * head_elems,
                    scale_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_pool_v_scale + (size_t)dst_page * head_elems,
                    d_pool_v_scale + (size_t)src_page * head_elems,
                    scale_bytes, cudaMemcpyDeviceToDevice, stream);
}

/* ============================================================================
 * 16. Multi-Slot Batched Verify (B slots x K_ver=8 tokens = M = B*8) Kernels
 *     Token m = b * 8 + k, slot = d_slot_ids[b], pos = d_base_pos[b] + k.
 * ============================================================================ */

/* 16A. Zero-sync GPU input prep for B-slot x 8-token batched DSpark verify */
__global__ void __launch_bounds__(128) k_prep_verify_batch_inputs(
    const int32_t* __restrict__ anchor_toks,
    const int32_t* __restrict__ draft_out,
    const uint32_t* __restrict__ base_pos,
    const uint32_t* __restrict__ batch_slots,
    int32_t* __restrict__ tok_in,
    uint32_t* __restrict__ pos_in,
    uint32_t* __restrict__ slot_in,
    uint32_t B)
{
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= B * 8u) return;
    const uint32_t b = m >> 3;
    const uint32_t k = m & 7u;
    tok_in[m]  = (k == 0u) ? anchor_toks[b] : draft_out[(size_t)b * 7u + (k - 1u)];
    pos_in[m]  = base_pos[b] + k;
    slot_in[m] = batch_slots ? batch_slots[b] : 0u;
}

void launch_prep_verify_batch_inputs(const int32_t* d_anchor_toks,
                                     const int32_t* d_draft_out,
                                     const uint32_t* d_base_pos,
                                     const uint32_t* d_batch_slots,
                                     int32_t* d_tok_in,
                                     uint32_t* d_pos_in,
                                     uint32_t* d_slot_in,
                                     uint32_t B,
                                     cudaStream_t stream) {
    if (B == 0u) return;
    const uint32_t M = B * 8u;
    k_prep_verify_batch_inputs<<<(M + 127u) / 128u, 128, 0, stream>>>(
        d_anchor_toks, d_draft_out, d_base_pos, d_batch_slots, d_tok_in, d_pos_in, d_slot_in, B);
}

/* 16B. Read-only Static & Dynamic ShortConvolution across B slots x 8 tokens (ZERO state mutation) */
__global__ void __launch_bounds__(128) k_static_sconv_verify_batch(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ state_pool,
    uint32_t state_stride,
    uint32_t state_offset,
    const uint32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ save_in,
    uint32_t B, uint32_t C)
{
    const uint32_t b = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= C) return;

    const uint32_t slot = slot_ids ? slot_ids[b] : 0u;
    const float* st = state_pool + (size_t)slot * state_stride + state_offset;

    const float4 wv = *(const float4*)(w + c * 4u);
    float s0 = st[0u * C + c];
    float s1 = st[1u * C + c];
    float s2 = st[2u * C + c];

    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const size_t idx = (size_t)(b * 8u + k) * C + c;
        const __nv_bfloat16 raw = x[idx];
        if (save_in) save_in[idx] = raw;
        const float cur = bf16_to_f32(raw);
        const float conv = fmaf(wv.x, s0, fmaf(wv.y, s1, fmaf(wv.z, s2, wv.w * cur)));
        out[idx] = f32_to_bf16((conv + cur) * INK2_INV_SQRT_5);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
}

void launch_static_sconv_verify_batch(const __nv_bfloat16* d_x,
                                      const float* d_w,
                                      const float* d_state_pool,
                                      uint32_t state_stride,
                                      uint32_t state_offset,
                                      const uint32_t* d_slot_ids,
                                      __nv_bfloat16* d_out,
                                      __nv_bfloat16* d_save_in,
                                      uint32_t B, uint32_t C,
                                      cudaStream_t stream) {
    if (B == 0u || C == 0u) return;
    dim3 grid((C + 127u) / 128u, B);
    k_static_sconv_verify_batch<<<grid, 128, 0, stream>>>(
        d_x, d_w, d_state_pool, state_stride, state_offset, d_slot_ids, d_out, d_save_in, B, C);
}

__global__ void __launch_bounds__(128) k_dynamic_sconv_verify_batch(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ dyn_w,
    const __nv_bfloat16* __restrict__ stat_w,
    const float* __restrict__ state_pool,
    uint32_t state_stride,
    uint32_t state_offset,
    const uint32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ save_in,
    uint32_t B)
{
    const uint32_t b = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= INK2_KV_DIM) return;
    const uint32_t h    = c >> 7;
    const uint32_t slot = slot_ids ? slot_ids[b] : 0u;
    const float* st     = state_pool + (size_t)slot * state_stride + state_offset;

    const float sw0 = bf16_to_f32(stat_w[0u * INK2_KV_DIM + c]);
    const float sw1 = bf16_to_f32(stat_w[1u * INK2_KV_DIM + c]);
    const float sw2 = bf16_to_f32(stat_w[2u * INK2_KV_DIM + c]);
    const float sw3 = bf16_to_f32(stat_w[3u * INK2_KV_DIM + c]);

    float s0 = st[0u * INK2_KV_DIM + c];
    float s1 = st[1u * INK2_KV_DIM + c];
    float s2 = st[2u * INK2_KV_DIM + c];

    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t m = b * 8u + k;
        const size_t idx = (size_t)m * INK2_KV_DIM + c;
        const __nv_bfloat16 raw = x[idx];
        if (save_in) save_in[idx] = raw;
        const float cur = bf16_to_f32(raw);
        const float4 dw = *(const float4*)(dyn_w + ((size_t)m * INK2_HKV + h) * 4u);
        const float conv = fmaf(sw0 + dw.x, cur,
                           fmaf(sw1 + dw.y, s2,
                           fmaf(sw2 + dw.z, s1, (sw3 + dw.w) * s0)));
        out[idx] = f32_to_bf16((conv + cur) * INK2_INV_3);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
}

void launch_dynamic_sconv_verify_batch(const __nv_bfloat16* d_x,
                                       const float* d_dyn_w,
                                       const __nv_bfloat16* d_stat_w,
                                       const float* d_state_pool,
                                       uint32_t state_stride,
                                       uint32_t state_offset,
                                       const uint32_t* d_slot_ids,
                                       __nv_bfloat16* d_out,
                                       __nv_bfloat16* d_save_in,
                                       uint32_t B,
                                       cudaStream_t stream) {
    if (B == 0u) return;
    dim3 grid(INK2_KV_DIM / 128u, B);
    k_dynamic_sconv_verify_batch<<<grid, 128, 0, stream>>>(
        d_x, d_dyn_w, d_stat_w, d_state_pool, state_stride, state_offset,
        d_slot_ids, d_out, d_save_in, B);
}

void launch_sconv_verify_batch(const __nv_bfloat16* d_x,
                               const float* d_static_w,
                               const float* d_dyn_w,
                               const __nv_bfloat16* d_dyn_stat_w,
                               const float* d_state_pool,
                               uint32_t state_stride,
                               uint32_t state_offset,
                               const uint32_t* d_slot_ids,
                               __nv_bfloat16* d_out,
                               __nv_bfloat16* d_save_in,
                               uint32_t B, uint32_t C,
                               cudaStream_t stream) {
    if (d_dyn_w != nullptr) {
        launch_dynamic_sconv_verify_batch(
            d_x, d_dyn_w, d_dyn_stat_w, d_state_pool, state_stride, state_offset,
            d_slot_ids, d_out, d_save_in, B, stream);
    } else {
        launch_static_sconv_verify_batch(
            d_x, d_static_w, d_state_pool, state_stride, state_offset,
            d_slot_ids, d_out, d_save_in, B, C, stream);
    }
}

/* 16C. Single-launch exact sconv prefix commit across all 48 logical layers & B slots */
__global__ void __launch_bounds__(128) k_sconv_commit_prefix_batch(
    float* __restrict__ sconv_pool,
    uint32_t state_stride,
    const __nv_bfloat16* __restrict__ verify_in,
    uint32_t vin_max_batch,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ accept_lens,
    uint32_t B)
{
    const uint32_t b       = blockIdx.z;
    const uint32_t log_idx = blockIdx.y;
    const uint32_t g       = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || log_idx >= INK2_N_LOGICAL || g >= 6656u) return;

    const uint32_t acc = accept_lens[b];
    if (acc == 0u || acc > 8u) return;

    const uint32_t slot = slot_ids ? slot_ids[b] : 0u;
    uint32_t state_off, C, c;
    size_t vin_stream_off;
    if (g < 1024u) {
        state_off = 0u;
        vin_stream_off = (size_t)b * 8192u;
        C = 1024u; c = g;
    } else if (g < 2048u) {
        state_off = 3072u;
        vin_stream_off = (size_t)vin_max_batch * 8192u + (size_t)b * 8192u;
        C = 1024u; c = g - 1024u;
    } else if (g < 4352u) {
        state_off = 6144u;
        vin_stream_off = (size_t)vin_max_batch * 16384u + (size_t)b * 18432u;
        C = 2304u; c = g - 2048u;
    } else {
        state_off = 13056u;
        vin_stream_off = (size_t)vin_max_batch * 34816u + (size_t)b * 18432u;
        C = 2304u; c = g - 4352u;
    }

    float* st = sconv_pool + (size_t)slot * state_stride + (size_t)log_idx * 19968u + state_off;
    const __nv_bfloat16* vin = verify_in + (size_t)log_idx * ((size_t)vin_max_batch * 53248u) + vin_stream_off;

    const float s1 = st[1u * C + c];
    const float s2 = st[2u * C + c];
    float n0, n1, n2;
    if (acc == 1u) {
        n0 = s1;
        n1 = s2;
        n2 = bf16_to_f32(vin[0u * C + c]);
    } else if (acc == 2u) {
        n0 = s2;
        n1 = bf16_to_f32(vin[0u * C + c]);
        n2 = bf16_to_f32(vin[1u * C + c]);
    } else {
        n0 = bf16_to_f32(vin[(size_t)(acc - 3u) * C + c]);
        n1 = bf16_to_f32(vin[(size_t)(acc - 2u) * C + c]);
        n2 = bf16_to_f32(vin[(size_t)(acc - 1u) * C + c]);
    }
    st[0u * C + c] = n0;
    st[1u * C + c] = n1;
    st[2u * C + c] = n2;
}

void launch_sconv_commit_prefix_batch(float* d_sconv_pool,
                                      uint32_t state_stride,
                                      const __nv_bfloat16* d_verify_in,
                                      uint32_t vin_max_batch,
                                      const uint32_t* d_slot_ids,
                                      const uint32_t* d_accept_lens,
                                      uint32_t B,
                                      cudaStream_t stream) {
    if (B == 0u || vin_max_batch == 0u) return;
    dim3 grid((6656u + 127u) / 128u, INK2_N_LOGICAL, B);
    k_sconv_commit_prefix_batch<<<grid, 128, 0, stream>>>(
        d_sconv_pool, state_stride, d_verify_in, vin_max_batch, d_slot_ids, d_accept_lens, B);
}

/* 16D. Shared Split-K Partial Scratch & 32-Lane Reduce Kernel for Batched & Slot0-K Verify Attention
 *      Capacity: 6912 slots x 132 floats (~3.65 MiB, L2-resident, CUDA-Graph safe):
 *        B=1, K_ver<=16: S=18 (144 CTAs = 3.00 exact waves across 48 SMs -> 6912 slots max!)
 *        B=2, K=8: S=9 (144 CTAs), B=3: S=6 (144 CTAs), B=4: S=6 (192 CTAs),
 *        B=5..6: S=4, B=7..12: S=2, B>=13: S=1. */
static constexpr uint32_t INK2_VERIFY_PARTIAL_MAX = 6912u;
alignas(16) static __device__ float g_verify_attn_partial[INK2_VERIFY_PARTIAL_MAX * 132u];

static inline uint32_t verify_attn_splits(uint32_t B) {
    if (B == 1u) return 24u;
    if (B == 2u) return 12u;
    if (B == 3u) return 8u;
    if (B == 4u) return 6u;
    if (B <= 6u) return 4u;
    if (B <= 12u) return 2u;
    return 1u;
}

static inline uint32_t verify_full_tc_splits(uint32_t B) {
    if (B == 1u) return 18u;
    if (B == 2u) return 9u;
    if (B == 3u) return 6u;
    if (B == 4u) return 6u;
    if (B <= 6u) return 4u;
    if (B <= 12u) return 2u;
    return 1u;
}

/* 5-CTA/SM (240 CTAs/wave, 96-thread cp.async) Split-K for B <= 3, and 2-CTA/SM (192 CTAs = 2 waves, 192-thread LDG.256) for B >= 4 */
static inline uint32_t verify_full_tc_splits_batch_k(uint32_t B, uint32_t K_ver) {
    if (K_ver > 8u) return verify_full_tc_splits(B);
    if (B == 1u) return 30u;  /* 240 CTAs = 1.00 exact wave @ 5 CTAs/SM (1*8*24*30 = 5760 <= 6912) */
    if (B == 2u) return 15u;  /* 240 CTAs = 1.00 exact wave @ 5 CTAs/SM */
    if (B == 3u) return 10u;  /* 240 CTAs = 1.00 exact wave @ 5 CTAs/SM */
    if (B == 4u) return 6u;   /* 192 CTAs = 2.00 exact waves @ 2 CTAs/SM */
    if (B <= 6u) return 4u;   /* 160..192 CTAs @ 2 CTAs/SM */
    if (B <= 12u) return 2u;  /* 112..192 CTAs @ 2 CTAs/SM */
    return 1u;
}

__global__ void __launch_bounds__(32) k_attn_verify_splitk_reduce(
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_splits,
    uint32_t M)
{
    const uint32_t h    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t lane = threadIdx.x; /* 0..31 -> 4 dims/lane = 128 dims! */
    if (m >= M || h >= INK2_HQ) return;

    const float sink_m = sinks[(size_t)m * INK2_HQ + h];
    float my_m = (lane == n_splits) ? sink_m : -FLT_MAX;
    float my_l = (lane == n_splits) ? 1.0f : 0.0f;
    if (lane < n_splits) {
        const float* src = g_verify_attn_partial + (((size_t)m * INK2_HQ + h) * n_splits + lane) * 132u;
        my_m = src[0];
        my_l = src[1];
    }
    const float gm    = warp_max((my_l > 0.0f) ? my_m : -FLT_MAX);
    const float my_sc = (my_l > 0.0f) ? exp2f((my_m - gm) * INK2_LOG2E) : 0.0f;
    const float gl    = warp_sum(my_l * my_sc);

    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const float sc = __shfl_sync(0xffffffffu, my_sc, (int)s);
        if (sc > 0.0f) {
            const float* src = g_verify_attn_partial + (((size_t)m * INK2_HQ + h) * n_splits + s) * 132u
                             + 4u + lane * 4u;
            const float4 a = *(const float4*)(src);
            o.x = fmaf(a.x, sc, o.x);
            o.y = fmaf(a.y, sc, o.y);
            o.z = fmaf(a.z, sc, o.z);
            o.w = fmaf(a.w, sc, o.w);
        }
    }

    const float inv_l = 1.0f / gl;
    const size_t d4 = ((size_t)m * INK2_HQ + h) * INK2_D + lane * 4u;
    const float4 g  = load_bf16x4_f32(gate + d4);
    *(uint2*)(out + d4) = pack_bf16x4(make_float4(
        (o.x * inv_l) * dev_sigmoid(g.x), (o.y * inv_l) * dev_sigmoid(g.y),
        (o.z * inv_l) * dev_sigmoid(g.z), (o.w * inv_l) * dev_sigmoid(g.w)));
}

/* KV-Shared GQA=3 SMEM BF16 Tensor-Core Split-K Full-Attention Verify (B>=1 x K=8 OR B=1 x K_ver<=16)
 *   - 6 warps = 192 threads (3 GQA heads x 2 warp-groups processing 2 KV pages = 32 keys in parallel!)
 *   - Static 28 KiB union SMEM (12 KiB s_q + 8 KiB s_k + 8 KiB s_v <-> 24.4 KiB merge buffer)
 *   - 100% CUDA Graph safe, 1x exact KV bandwidth across all 3 GQA heads x K_ver verify tokens! */
template <bool IS_FP8_G32, bool USE_SPLITK, bool FIXED_K8>
__global__ void __launch_bounds__(256, 2)
k_attn_full_verify_tc(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ pool_k_raw,
    const void* __restrict__ pool_v_raw,
    const __half* __restrict__ pool_k_scale,
    const __half* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_splits,
    uint32_t B,
    uint32_t K_ver_arg)
{
    __shared__ union {
        struct {
            uint4 q[48][16]; /* 12 KiB: 3 GQA heads x 16 rows x 128 BF16 (XOR-swizzled) */
            uint4 k[32][16]; /* 8 KiB: 2 KV pages = 32 keys x 128 BF16 (XOR-swizzled) */
            uint4 v[32][16]; /* 8 KiB: 2 KV pages = 32 vals x 128 BF16 (XOR-swizzled) */
        } kv;
        struct {
            float o[3][16][128]; /* 24 KiB */
            float m[3][16];      /* 192 B */
            float l[3][16];      /* 192 B */
        } merge;
    } smem;

    const uint32_t kvh   = blockIdx.x;
    const uint32_t b     = blockIdx.y;
    const uint32_t split = USE_SPLITK ? blockIdx.z : 0u;
    if (b >= B || kvh >= INK2_HKV) return;

    const uint32_t K_ver = FIXED_K8 ? 8u : K_ver_arg;
    const uint32_t tid   = threadIdx.x;
    const uint32_t w     = tid >> 5;       /* 0..5 */
    const uint32_t lane  = tid & 31u;      /* 0..31 */
    const uint32_t wg    = w / INK2_GQA;   /* 0 or 1 */
    const uint32_t gqa   = w % INK2_GQA;   /* 0, 1, 2 */
    const uint32_t h     = kvh * INK2_GQA + gqa;

    const uint32_t slot     = slot_ids ? slot_ids[b] : 0u;
    const uint32_t base     = base_pos[b];
    const uint32_t max_qpos = base + K_ver - 1u;
    const int32_t* pt       = page_tables + (size_t)slot * max_pages_per_seq;
    const uint32_t num_pages      = (max_qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const uint32_t num_page_pairs = (num_pages + 1u) >> 1;
    const uint32_t p_step         = USE_SPLITK ? n_splits : 1u;

    /* Cooperative load of Q[3 GQA x K_ver][128] into XOR-swizzled smem.kv.q */
    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t idx = tid + step * 192u; /* 0..767 = 48 * 16 */
        const uint32_t row = idx >> 4;          /* 0..47 */
        const uint32_t c   = idx & 15u;
        const uint32_t g   = row >> 4;          /* 0..2 */
        const uint32_t tok = row & 15u;         /* 0..15 */
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (tok < K_ver) {
            const uint32_t mm = b * K_ver + tok;
            const uint32_t qh = kvh * INK2_GQA + g;
            qv = *(const uint4*)(q + ((size_t)mm * INK2_HQ + qh) * INK2_D + c * 8u);
        }
        smem.kv.q[row][c ^ (row & 7u)] = qv;
    }

    const uint32_t group_id     = lane >> 2;  /* 0..7 */
    const uint32_t tid_in_group = lane & 3u;  /* 0..3 */

    float m_max0 = -FLT_MAX, l_sum0 = 0.0f;
    float m_max1 = -FLT_MAX, l_sum1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 16u; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f;
    }

    __syncthreads();

    for (uint32_t pp = split; pp < num_page_pairs; pp += p_step) {
        const uint32_t lp0 = pp * 2u;
        const uint32_t lp1 = lp0 + 1u;
        const uint32_t k_base0 = lp0 * INK2_KV_PAGE_TOKENS;
        const int32_t  ppage0  = pt[lp0];
        const int32_t  ppage1  = (lp1 < num_pages) ? pt[lp1] : 0;
        const uint64_t kv_pol  = l2_evict_first_policy();

        if constexpr (IS_FP8_G32) {
            const __nv_fp8_e4m3* pk = (const __nv_fp8_e4m3*)pool_k_raw;
            const __nv_fp8_e4m3* pv = (const __nv_fp8_e4m3*)pool_v_raw;
            /* 32 tokens x 4 group-32 blocks = 128 K blocks + 128 V blocks = 256 256-bit loads
             * (1 LDG.256 = 32 FP8 = 1 exact Group-32 scale -> 2x fewer KV & scale loads + L2::evict_first!) */
            #pragma unroll 1
            for (uint32_t idx = tid; idx < 256u; idx += 192u) {
                const bool     is_v = (idx >= 128u);
                const uint32_t b128 = is_v ? (idx - 128u) : idx;
                const uint32_t r    = b128 >> 2;  /* 0..31 */
                const uint32_t g32  = b128 & 3u;  /* 0..3 -> 32 FP8 = 4 uint4 BF16 */
                const uint32_t kp   = k_base0 + r;
                const uint32_t sw0  = (g32 * 4u)      ^ (r & 7u);
                const uint32_t sw1  = (g32 * 4u + 1u) ^ (r & 7u);
                const uint32_t sw2  = (g32 * 4u + 2u) ^ (r & 7u);
                const uint32_t sw3  = (g32 * 4u + 3u) ^ (r & 7u);
                uint4 (*dst_kv)[16] = is_v ? smem.kv.v : smem.kv.k;
                if (kp <= max_qpos) {
                    const int32_t ppage   = (r < 16u) ? ppage0 : ppage1;
                    const size_t head_idx = ((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + (r & 15u)) * INK2_HKV) + kvh;
                    const size_t off      = head_idx * INK2_D + g32 * 32u;
                    uint4 raw_lo, raw_hi;
                    ld_evict_first_256b_u8((is_v ? pv : pk) + off, kv_pol, raw_lo, raw_hi);
                    const __half* sp = is_v ? pool_v_scale : pool_k_scale;
                    const float sc   = __half2float(__ldg(&sp[head_idx * 4u + g32]));
                    dst_kv[r][sw0]   = e4m3x8_scaled_to_bf16x8(make_uint2(raw_lo.x, raw_lo.y), sc);
                    dst_kv[r][sw1]   = e4m3x8_scaled_to_bf16x8(make_uint2(raw_lo.z, raw_lo.w), sc);
                    dst_kv[r][sw2]   = e4m3x8_scaled_to_bf16x8(make_uint2(raw_hi.x, raw_hi.y), sc);
                    dst_kv[r][sw3]   = e4m3x8_scaled_to_bf16x8(make_uint2(raw_hi.z, raw_hi.w), sc);
                } else {
                    dst_kv[r][sw0] = make_uint4(0u, 0u, 0u, 0u);
                    dst_kv[r][sw1] = make_uint4(0u, 0u, 0u, 0u);
                    dst_kv[r][sw2] = make_uint4(0u, 0u, 0u, 0u);
                    dst_kv[r][sw3] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const __nv_bfloat16* pk = (const __nv_bfloat16*)pool_k_raw;
            const __nv_bfloat16* pv = (const __nv_bfloat16*)pool_v_raw;
            /* 32 tokens x 8 256-bit chunks = 256 K + 256 V loads via L2::evict_first (sequential K/V -> low regs!) */
            #pragma unroll 1
            for (uint32_t idx = tid; idx < 256u; idx += 192u) {
                const uint32_t r   = idx >> 3; /* 0..31 */
                const uint32_t c8  = idx & 7u; /* 0..7 -> 16 BF16 = 2 uint4 */
                const uint32_t kp  = k_base0 + r;
                const uint32_t sw0 = (c8 * 2u) ^ (r & 7u);
                const uint32_t sw1 = (c8 * 2u + 1u) ^ (r & 7u);
                if (kp <= max_qpos) {
                    const int32_t ppage = (r < 16u) ? ppage0 : ppage1;
                    const size_t off    = (((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + (r & 15u)) * INK2_HKV) + kvh) * INK2_D + c8 * 16u;
                    uint4 lo, hi;
                    ld_evict_first_256b_u8(pk + off, kv_pol, lo, hi);
                    smem.kv.k[r][sw0] = lo;
                    smem.kv.k[r][sw1] = hi;
                    ld_evict_first_256b_u8(pv + off, kv_pol, lo, hi);
                    smem.kv.v[r][sw0] = lo;
                    smem.kv.v[r][sw1] = hi;
                } else {
                    smem.kv.k[r][sw0] = make_uint4(0u, 0u, 0u, 0u);
                    smem.kv.k[r][sw1] = make_uint4(0u, 0u, 0u, 0u);
                    smem.kv.v[r][sw0] = make_uint4(0u, 0u, 0u, 0u);
                    smem.kv.v[r][sw1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        const uint32_t lp_my = (wg == 0u) ? lp0 : lp1;
        if (lp_my < num_pages) {
            const uint32_t k_base_my = lp_my * INK2_KV_PAGE_TOKENS;
            const uint32_t q_ld_r    = gqa * 16u + (lane & 15u);
            const uint32_t k_ld_r    = wg * 16u + ((lane >> 4) << 3) + (lane & 7u);
            float s0_0 = 0.f, s1_0 = 0.f, s2_0 = 0.f, s3_0 = 0.f;
            float s0_1 = 0.f, s1_1 = 0.f, s2_1 = 0.f, s3_1 = 0.f;
            #pragma unroll 1
            for (uint32_t k_step = 0u; k_step < 8u; ++k_step) {
                uint32_t qa0, qa1, qa2, qa3;
                const uint32_t q_ld_c = k_step * 2u + (lane >> 4);
                ldmatrix_x4(qa0, qa1, qa2, qa3, &smem.kv.q[q_ld_r][q_ld_c ^ (q_ld_r & 7u)]);

                uint32_t kb0, kb1, kb2, kb3;
                const uint32_t k_ld_c = k_step * 2u + ((lane >> 3) & 1u);
                ldmatrix_x4(kb0, kb1, kb2, kb3, &smem.kv.k[k_ld_r][k_ld_c ^ (k_ld_r & 7u)]);
                mma_m16n8k16_bf16_f32(s0_0, s1_0, s2_0, s3_0, qa0, qa1, qa2, qa3, kb0, kb1);
                mma_m16n8k16_bf16_f32(s0_1, s1_1, s2_1, s3_1, qa0, qa1, qa2, qa3, kb2, kb3);
            }

            const bool far_past = (k_base_my + 15u + INK2_REL_EXTENT <= base);
            if (far_past) {
                s0_0 *= INK2_INV_SQRT_D; s1_0 *= INK2_INV_SQRT_D;
                s0_1 *= INK2_INV_SQRT_D; s1_1 *= INK2_INV_SQRT_D;
                const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
                const float nm0    = fmaxf(m_max0, tm0);
                const float al0    = (l_sum0 > 0.0f) ? exp2f((m_max0 - nm0) * INK2_LOG2E) : 0.0f;
                const float nm0_l2 = nm0 * INK2_LOG2E;
                s0_0 = exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2));
                s1_0 = exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2));
                s0_1 = exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2));
                s1_1 = exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2));
                l_sum0 = fmaf(l_sum0, al0, quad_sum((s0_0 + s1_0) + (s0_1 + s1_1)));
                m_max0 = nm0;

                if constexpr (!FIXED_K8) {
                    s2_0 *= INK2_INV_SQRT_D; s3_0 *= INK2_INV_SQRT_D;
                    s2_1 *= INK2_INV_SQRT_D; s3_1 *= INK2_INV_SQRT_D;
                    const float tm1    = quad_max(fmaxf(fmaxf(s2_0, s3_0), fmaxf(s2_1, s3_1)));
                    const float nm1    = fmaxf(m_max1, tm1);
                    const float al1    = (l_sum1 > 0.0f) ? exp2f((m_max1 - nm1) * INK2_LOG2E) : 0.0f;
                    const float nm1_l2 = nm1 * INK2_LOG2E;
                    s2_0 = exp2f(fmaf(s2_0, INK2_LOG2E, -nm1_l2));
                    s3_0 = exp2f(fmaf(s3_0, INK2_LOG2E, -nm1_l2));
                    s2_1 = exp2f(fmaf(s2_1, INK2_LOG2E, -nm1_l2));
                    s3_1 = exp2f(fmaf(s3_1, INK2_LOG2E, -nm1_l2));
                    l_sum1 = fmaf(l_sum1, al1, quad_sum((s2_0 + s3_0) + (s2_1 + s3_1)));
                    m_max1 = nm1;
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 16u; ++nt) {
                        o0[nt] *= al0; o1[nt] *= al0;
                        o2[nt] *= al1; o3[nt] *= al1;
                    }
                } else {
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 16u; ++nt) {
                        o0[nt] *= al0; o1[nt] *= al0;
                    }
                }
            } else {
                const uint32_t row0   = group_id;
                const uint32_t row1   = group_id + 8u;
                const bool valid0     = FIXED_K8 ? true : (row0 < K_ver);
                const bool valid1     = FIXED_K8 ? false : (row1 < K_ver);
                const uint32_t qpos0  = base + row0;
                const uint32_t qpos1  = base + row1;
                const __nv_bfloat16* relp0 = valid0 ? (rel_logits + ((size_t)(b * K_ver + row0) * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
                const __nv_bfloat16* relp1 = valid1 ? (rel_logits + ((size_t)(b * K_ver + row1) * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
                const uint32_t kp0_e = k_base_my + tid_in_group * 2u;
                const uint32_t kp0_o = kp0_e + 1u;
                const uint32_t kp1_e = kp0_e + 8u;
                const uint32_t kp1_o = kp1_e + 1u;

                auto mask_rel = [](float raw, bool val, uint32_t qpos, uint32_t kp, const __nv_bfloat16* relp) -> float {
                    if (!val || kp > qpos) return -FLT_MAX;
                    float sc = raw * INK2_INV_SQRT_D;
                    const uint32_t dist = qpos - kp;
                    if (dist < INK2_REL_EXTENT) sc += bf16_to_f32(relp[dist]);
                    return sc;
                };
                s0_0 = mask_rel(s0_0, valid0, qpos0, kp0_e, relp0);
                s1_0 = mask_rel(s1_0, valid0, qpos0, kp0_o, relp0);
                s0_1 = mask_rel(s0_1, valid0, qpos0, kp1_e, relp0);
                s1_1 = mask_rel(s1_1, valid0, qpos0, kp1_o, relp0);

                const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
                const bool active0 = (tm0 > -1.0e30f);
                const float nm0    = active0 ? fmaxf(m_max0, tm0) : m_max0;
                const float al0    = (active0 && l_sum0 > 0.0f) ? exp2f((m_max0 - nm0) * INK2_LOG2E) : (active0 ? 0.0f : 1.0f);
                const float nm0_l2 = nm0 * INK2_LOG2E;
                s0_0 = (s0_0 > -1.0e30f) ? exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
                s1_0 = (s1_0 > -1.0e30f) ? exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
                s0_1 = (s0_1 > -1.0e30f) ? exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
                s1_1 = (s1_1 > -1.0e30f) ? exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
                const float rs0 = quad_sum((s0_0 + s1_0) + (s0_1 + s1_1));
                if (active0) {
                    l_sum0 = fmaf(l_sum0, al0, rs0);
                    m_max0 = nm0;
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 16u; ++nt) { o0[nt] *= al0; o1[nt] *= al0; }
                }

                if constexpr (!FIXED_K8) {
                    s2_0 = mask_rel(s2_0, valid1, qpos1, kp0_e, relp1);
                    s3_0 = mask_rel(s3_0, valid1, qpos1, kp0_o, relp1);
                    s2_1 = mask_rel(s2_1, valid1, qpos1, kp1_e, relp1);
                    s3_1 = mask_rel(s3_1, valid1, qpos1, kp1_o, relp1);

                    const float tm1    = quad_max(fmaxf(fmaxf(s2_0, s3_0), fmaxf(s2_1, s3_1)));
                    const bool active1 = (tm1 > -1.0e30f);
                    const float nm1    = active1 ? fmaxf(m_max1, tm1) : m_max1;
                    const float al1    = (active1 && l_sum1 > 0.0f) ? exp2f((m_max1 - nm1) * INK2_LOG2E) : (active1 ? 0.0f : 1.0f);
                    const float nm1_l2 = nm1 * INK2_LOG2E;
                    s2_0 = (s2_0 > -1.0e30f) ? exp2f(fmaf(s2_0, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    s3_0 = (s3_0 > -1.0e30f) ? exp2f(fmaf(s3_0, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    s2_1 = (s2_1 > -1.0e30f) ? exp2f(fmaf(s2_1, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    s3_1 = (s3_1 > -1.0e30f) ? exp2f(fmaf(s3_1, INK2_LOG2E, -nm1_l2)) : 0.0f;
                    const float rs1 = quad_sum((s2_0 + s3_0) + (s2_1 + s3_1));
                    if (active1) {
                        l_sum1 = fmaf(l_sum1, al1, rs1);
                        m_max1 = nm1;
                        #pragma unroll
                        for (uint32_t nt = 0u; nt < 16u; ++nt) { o2[nt] *= al1; o3[nt] *= al1; }
                    }
                }
            }

            const uint32_t pa0 = pack_bf16x2_rn(s0_0, s1_0);
            const uint32_t pa1 = FIXED_K8 ? 0u : pack_bf16x2_rn(s2_0, s3_0);
            const uint32_t pa2 = pack_bf16x2_rn(s0_1, s1_1);
            const uint32_t pa3 = FIXED_K8 ? 0u : pack_bf16x2_rn(s2_1, s3_1);
            const uint32_t v_ld_r = wg * 16u + (lane & 15u);

            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                uint32_t vb0, vb1, vb2, vb3;
                const uint32_t v_ld_c = dt * 2u + (lane >> 4);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &smem.kv.v[v_ld_r][v_ld_c ^ (v_ld_r & 7u)]);
                mma_m16n8k16_bf16_f32(o0[dt * 2u],      o1[dt * 2u],      o2[dt * 2u],      o3[dt * 2u],
                                      pa0, pa1, pa2, pa3, vb0, vb1);
                mma_m16n8k16_bf16_f32(o0[dt * 2u + 1u], o1[dt * 2u + 1u], o2[dt * 2u + 1u], o3[dt * 2u + 1u],
                                      pa0, pa1, pa2, pa3, vb2, vb3);
            }
        }
        __syncthreads();
    }

    /* Merge Warp-Group 1 (odd pages) into Warp-Group 0 (even pages) via union smem.merge */
    const uint32_t row0  = group_id;
    const uint32_t row1  = group_id + 8u;
    const bool valid0    = FIXED_K8 ? true : (row0 < K_ver);
    const bool valid1    = FIXED_K8 ? false : (row1 < K_ver);
    const uint32_t m0    = b * K_ver + row0;
    const uint32_t m1    = b * K_ver + row1;
    if (wg == 1u) {
        if (valid0) {
            if (tid_in_group == 0u) {
                smem.merge.m[gqa][row0] = m_max0;
                smem.merge.l[gqa][row0] = l_sum0;
            }
            #pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) {
                *(float2*)(&smem.merge.o[gqa][row0][nt * 8u + tid_in_group * 2u]) = make_float2(o0[nt], o1[nt]);
            }
        }
        if constexpr (!FIXED_K8) {
            if (valid1) {
                if (tid_in_group == 0u) {
                    smem.merge.m[gqa][row1] = m_max1;
                    smem.merge.l[gqa][row1] = l_sum1;
                }
                #pragma unroll
                for (uint32_t nt = 0u; nt < 16u; ++nt) {
                    *(float2*)(&smem.merge.o[gqa][row1][nt * 8u + tid_in_group * 2u]) = make_float2(o2[nt], o3[nt]);
                }
            }
        }
    }
    __syncthreads();

    if (wg == 0u) {
        auto emit_row = [&](uint32_t row, uint32_t m_idx, float my_m, float my_l,
                            const float* oa, const float* ob) {
            const float m_o = smem.merge.m[gqa][row];
            const float l_o = smem.merge.l[gqa][row];
            if constexpr (USE_SPLITK) {
                float gm = -FLT_MAX, gl = 0.0f, s0 = 0.0f, s1 = 0.0f;
                if (my_l > 0.0f || l_o > 0.0f) {
                    gm = (my_l > 0.0f && l_o > 0.0f) ? fmaxf(my_m, m_o) : ((my_l > 0.0f) ? my_m : m_o);
                    s0 = (my_l > 0.0f) ? exp2f((my_m - gm) * INK2_LOG2E) : 0.0f;
                    s1 = (l_o > 0.0f)  ? exp2f((m_o  - gm) * INK2_LOG2E) : 0.0f;
                    gl = my_l * s0 + l_o * s1;
                }
                float* dst = g_verify_attn_partial + (((size_t)m_idx * INK2_HQ + h) * n_splits + split) * 132u;
                if (tid_in_group == 0u) { dst[0] = gm; dst[1] = gl; }
                #pragma unroll
                for (uint32_t nt = 0u; nt < 16u; ++nt) {
                    const float2 r1 = *(const float2*)(&smem.merge.o[gqa][row][nt * 8u + tid_in_group * 2u]);
                    *(float2*)(dst + 4u + nt * 8u + tid_in_group * 2u) =
                        make_float2(fmaf(oa[nt], s0, r1.x * s1), fmaf(ob[nt], s0, r1.y * s1));
                }
            } else {
                const float sink_m = sinks[(size_t)m_idx * INK2_HQ + h];
                float gm = sink_m;
                if (my_l > 0.0f) gm = fmaxf(gm, my_m);
                if (l_o > 0.0f)  gm = fmaxf(gm, m_o);
                const float s_sink = exp2f((sink_m - gm) * INK2_LOG2E);
                const float s0     = (my_l > 0.0f) ? exp2f((my_m - gm) * INK2_LOG2E) : 0.0f;
                const float s1     = (l_o > 0.0f)  ? exp2f((m_o  - gm) * INK2_LOG2E) : 0.0f;
                const float inv_l  = 1.0f / (s_sink + my_l * s0 + l_o * s1);
                const size_t base_off = ((size_t)m_idx * INK2_HQ + h) * INK2_D + tid_in_group * 2u;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 16u; ++nt) {
                    const float2 r1   = *(const float2*)(&smem.merge.o[gqa][row][nt * 8u + tid_in_group * 2u]);
                    const float v0    = fmaf(oa[nt], s0, r1.x * s1) * inv_l;
                    const float v1    = fmaf(ob[nt], s0, r1.y * s1) * inv_l;
                    const size_t off  = base_off + nt * 8u;
                    const uint32_t gr = *(const uint32_t*)(gate + off);
                    *(uint32_t*)(out + off) = pack_bf16x2_rn(
                        v0 * dev_sigmoid(bf16x2_lo_f32(gr)),
                        v1 * dev_sigmoid(bf16x2_hi_f32(gr)));
                }
            }
        };

        if (valid0) emit_row(row0, m0, m_max0, l_sum0, o0, o1);
        if constexpr (!FIXED_K8) {
            if (valid1) emit_row(row1, m1, m_max1, l_sum1, o2, o3);
        }
    }
}

/* 16E. Causal-Within-Block-8 Sliding-Window Batched Verify Attention (BF16 Ring + BF16 Verify Scratch)
 *      Register-shuffle 16-token Tile Softmax (16x fewer exp2f calls, 16x fewer rescales, separated K/V!) */
template <bool USE_SPLITK>
__global__ void __launch_bounds__(192) k_attn_sliding_verify_batch_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ ring_k,
    const __nv_bfloat16* __restrict__ ring_v,
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t swa_idx,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_splits,
    uint32_t B)
{
    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];

    const uint32_t kvh      = blockIdx.x;
    const uint32_t b        = blockIdx.y;
    const uint32_t split    = USE_SPLITK ? blockIdx.z : 0u;
    if (b >= B || kvh >= INK2_HKV) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;
    const uint32_t hlane    = tid & 15u;
    const uint32_t hmask    = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
    const uint32_t hbase    = tid & 16u;
    const uint32_t gqa_off  = hw % 3u;
    const uint32_t pair_idx = hw / 3u;
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    const uint32_t slot  = slot_ids ? slot_ids[b] : 0u;
    const uint32_t base  = base_pos[b];
    const uint32_t m0    = b * 8u + pair_idx * 2u;
    const uint32_t m1    = m0 + 1u;
    const uint32_t qpos0 = base + pair_idx * 2u;
    const uint32_t qpos1 = qpos0 + 1u;

    const uint4 q0_raw = *(const uint4*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u);
    const uint4 q1_raw = *(const uint4*)(q + ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u);

    const __nv_bfloat16* relp0 = rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT;
    const __nv_bfloat16* relp1 = rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT;

    float m_max0 = USE_SPLITK ? -FLT_MAX : sinks[(size_t)m0 * INK2_HQ + h];
    float l_sum0 = USE_SPLITK ? 0.0f : 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = USE_SPLITK ? -FLT_MAX : sinks[(size_t)m1 * INK2_HQ + h];
    float l_sum1 = USE_SPLITK ? 0.0f : 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const uint32_t k_lo      = (base + 1u > INK2_SWA_WINDOW) ? (base + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = base + 7u;
    const uint32_t num_tiles = ((k_hi - k_lo) / 16u) + 1u;
    const size_t ring_base   = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;
    const uint32_t t_step    = USE_SPLITK ? n_splits : 1u;

    for (uint32_t t = split; t < num_tiles; t += t_step) {
        const uint32_t k_base = k_lo + t * 16u;
        const uint32_t r_lim  = (k_base + 15u <= k_hi) ? 16u : (k_hi - k_base + 1u);

        for (uint32_t idx = tid; idx < 256u; idx += 192u) {
            const uint32_t r  = idx >> 4;
            const uint32_t c  = idx & 15u;
            const uint32_t kp = k_base + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (r < r_lim) {
                if (kp < base) {
                    const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
                    const size_t off  = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + c * 8u;
                    kv = *(const uint4*)(ring_k + off);
                    vv = *(const uint4*)(ring_v + off);
                } else {
                    const uint32_t vm = b * 8u + (kp - base);
                    const size_t off  = ((size_t)vm * INK2_HKV + kvh) * INK2_D + c * 8u;
                    kv = *(const uint4*)(verify_k + off);
                    vv = *(const uint4*)(verify_v + off);
                }
            }
            s_k[r][c] = kv;
            s_v[r][c] = vv;
        }
        __syncthreads();

        /* Phase 1: Q @ K^T across 16 tokens -> 16 scores held across the 16 lanes (my_s0, my_s1) */
        float my_s0 = -FLT_MAX;
        float my_s1 = -FLT_MAX;
        #pragma unroll 1
        for (uint32_t r = 0u; r < r_lim; ++r) {
            const uint32_t kp = k_base + r;
            const uint4 kv    = s_k[r][hlane];
            if (kp <= qpos0) {
                const uint32_t dist = qpos0 - kp;
                if (dist < INK2_SWA_WINDOW) {
                    const float sc = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q0_raw)),
                                          INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                    if (hlane == r) my_s0 = sc;
                }
            }
            if (kp <= qpos1) {
                const uint32_t dist = qpos1 - kp;
                if (dist < INK2_SWA_WINDOW) {
                    const float sc = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q1_raw)),
                                          INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                    if (hlane == r) my_s1 = sc;
                }
            }
        }

        /* Phase 2: Parallel 16-lane tile softmax (1 exp2f latency + 1 rescale per 16 tokens!) */
        const float tm0 = halfwarp_max(my_s0);
        const float tm1 = halfwarp_max(my_s1);
        float my_p0 = 0.0f;
        float my_p1 = 0.0f;
        const bool any0 = (tm0 > -1.0e30f);
        const bool any1 = (tm1 > -1.0e30f);
        if (any0) {
            const float nm = fmaxf(m_max0, tm0);
            const float al = (l_sum0 > 0.0f) ? exp2f((m_max0 - nm) * INK2_LOG2E) : 0.0f;
            my_p0 = (my_s0 > -1.0e30f) ? exp2f((my_s0 - nm) * INK2_LOG2E) : 0.0f;
            l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
            a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
            a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
            m_max0 = nm;
        }
        if (any1) {
            const float nm = fmaxf(m_max1, tm1);
            const float al = (l_sum1 > 0.0f) ? exp2f((m_max1 - nm) * INK2_LOG2E) : 0.0f;
            my_p1 = (my_s1 > -1.0e30f) ? exp2f((my_s1 - nm) * INK2_LOG2E) : 0.0f;
            l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
            a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
            a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
            m_max1 = nm;
        }

        /* Phase 3: Pure FMA P @ V (ZERO expf, ZERO branches!) */
        if (any0 || any1) {
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const float p0 = __shfl_sync(hmask, my_p0, (int)(hbase + r));
                const float p1 = __shfl_sync(hmask, my_p1, (int)(hbase + r));
                const uint4 vv = s_v[r][hlane];
                const float v0 = bf16x2_lo_f32(vv.x), v1 = bf16x2_hi_f32(vv.x);
                const float v2 = bf16x2_lo_f32(vv.y), v3 = bf16x2_hi_f32(vv.y);
                const float v4 = bf16x2_lo_f32(vv.z), v5 = bf16x2_hi_f32(vv.z);
                const float v6 = bf16x2_lo_f32(vv.w), v7 = bf16x2_hi_f32(vv.w);
                a0_0 = fmaf(p0, v0, a0_0); a0_1 = fmaf(p0, v1, a0_1);
                a0_2 = fmaf(p0, v2, a0_2); a0_3 = fmaf(p0, v3, a0_3);
                a0_4 = fmaf(p0, v4, a0_4); a0_5 = fmaf(p0, v5, a0_5);
                a0_6 = fmaf(p0, v6, a0_6); a0_7 = fmaf(p0, v7, a0_7);
                a1_0 = fmaf(p1, v0, a1_0); a1_1 = fmaf(p1, v1, a1_1);
                a1_2 = fmaf(p1, v2, a1_2); a1_3 = fmaf(p1, v3, a1_3);
                a1_4 = fmaf(p1, v4, a1_4); a1_5 = fmaf(p1, v5, a1_5);
                a1_6 = fmaf(p1, v6, a1_6); a1_7 = fmaf(p1, v7, a1_7);
            }
        }
        __syncthreads();
    }

    if constexpr (USE_SPLITK) {
        float* dst0 = g_verify_attn_partial + (((size_t)m0 * INK2_HQ + h) * n_splits + split) * 132u;
        if (hlane == 0u) { dst0[0] = m_max0; dst0[1] = l_sum0; }
        *(float4*)(dst0 + 4u + hlane * 8u)      = make_float4(a0_0, a0_1, a0_2, a0_3);
        *(float4*)(dst0 + 4u + hlane * 8u + 4u) = make_float4(a0_4, a0_5, a0_6, a0_7);

        float* dst1 = g_verify_attn_partial + (((size_t)m1 * INK2_HQ + h) * n_splits + split) * 132u;
        if (hlane == 0u) { dst1[0] = m_max1; dst1[1] = l_sum1; }
        *(float4*)(dst1 + 4u + hlane * 8u)      = make_float4(a1_0, a1_1, a1_2, a1_3);
        *(float4*)(dst1 + 4u + hlane * 8u + 4u) = make_float4(a1_4, a1_5, a1_6, a1_7);
    } else {
        const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l0 = 1.0f / l_sum0;
        float4 ga0, gb0;
        load_bf16x8_f32(gate + q0_off, ga0, gb0);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l0) * dev_sigmoid(ga0.x), (a0_1 * inv_l0) * dev_sigmoid(ga0.y),
                        (a0_2 * inv_l0) * dev_sigmoid(ga0.z), (a0_3 * inv_l0) * dev_sigmoid(ga0.w)),
            make_float4((a0_4 * inv_l0) * dev_sigmoid(gb0.x), (a0_5 * inv_l0) * dev_sigmoid(gb0.y),
                        (a0_6 * inv_l0) * dev_sigmoid(gb0.z), (a0_7 * inv_l0) * dev_sigmoid(gb0.w)));

        const size_t q1_off = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l1 = 1.0f / l_sum1;
        float4 ga1, gb1;
        load_bf16x8_f32(gate + q1_off, ga1, gb1);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l1) * dev_sigmoid(ga1.x), (a1_1 * inv_l1) * dev_sigmoid(ga1.y),
                        (a1_2 * inv_l1) * dev_sigmoid(ga1.z), (a1_3 * inv_l1) * dev_sigmoid(ga1.w)),
            make_float4((a1_4 * inv_l1) * dev_sigmoid(gb1.x), (a1_5 * inv_l1) * dev_sigmoid(gb1.y),
                        (a1_6 * inv_l1) * dev_sigmoid(gb1.z), (a1_7 * inv_l1) * dev_sigmoid(gb1.w)));
    }
}

void launch_attn_sliding_verify_batch(const __nv_bfloat16* d_q,
                                      const __nv_bfloat16* d_ring_k,
                                      const __nv_bfloat16* d_ring_v,
                                      const __nv_bfloat16* d_verify_k,
                                      const __nv_bfloat16* d_verify_v,
                                      uint32_t swa_idx,
                                      const uint32_t* d_slot_ids,
                                      const uint32_t* d_base_pos,
                                      const __nv_bfloat16* d_rel_logits,
                                      const float* d_sinks,
                                      const __nv_bfloat16* d_gate,
                                      __nv_bfloat16* d_out,
                                      uint32_t B,
                                      cudaStream_t stream) {
    if (B == 0u) return;
    const uint32_t n_splits = verify_attn_splits(B);
    if (n_splits > 1u) {
        dim3 g1(INK2_HKV, B, n_splits);
        k_attn_sliding_verify_batch_bf16<true><<<g1, 192, 0, stream>>>(
            d_q, d_ring_k, d_ring_v, d_verify_k, d_verify_v, swa_idx,
            d_slot_ids, d_base_pos, d_rel_logits, d_sinks, d_gate, d_out, n_splits, B);
        dim3 g2(INK2_HQ, B * 8u);
        k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * 8u);
    } else {
        dim3 g1(INK2_HKV, B, 1u);
        k_attn_sliding_verify_batch_bf16<false><<<g1, 192, 0, stream>>>(
            d_q, d_ring_k, d_ring_v, d_verify_k, d_verify_v, swa_idx,
            d_slot_ids, d_base_pos, d_rel_logits, d_sinks, d_gate, d_out, 1u, B);
    }
}

/* 16F. Causal-Within-Block-8 Sliding-Window Batched Verify Attention (FP8 Ring + BF16 Verify Scratch) */
template <bool USE_SPLITK>
__global__ void __launch_bounds__(192) k_attn_sliding_verify_batch_fp8(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    const __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    const float* __restrict__ ring_k_scale,
    const float* __restrict__ ring_v_scale,
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t swa_idx,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_splits,
    uint32_t B)
{
    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    __shared__ float s_ks[16];
    __shared__ float s_vs[16];

    const uint32_t kvh      = blockIdx.x;
    const uint32_t b        = blockIdx.y;
    const uint32_t split    = USE_SPLITK ? blockIdx.z : 0u;
    if (b >= B || kvh >= INK2_HKV) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;
    const uint32_t hlane    = tid & 15u;
    const uint32_t hmask    = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
    const uint32_t hbase    = tid & 16u;
    const uint32_t gqa_off  = hw % 3u;
    const uint32_t pair_idx = hw / 3u;
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    const uint32_t slot  = slot_ids ? slot_ids[b] : 0u;
    const uint32_t base  = base_pos[b];
    const uint32_t m0    = b * 8u + pair_idx * 2u;
    const uint32_t m1    = m0 + 1u;
    const uint32_t qpos0 = base + pair_idx * 2u;
    const uint32_t qpos1 = qpos0 + 1u;

    const uint4 q0_raw = *(const uint4*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u);
    const uint4 q1_raw = *(const uint4*)(q + ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u);

    const __nv_bfloat16* relp0 = rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT;
    const __nv_bfloat16* relp1 = rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT;

    float m_max0 = USE_SPLITK ? -FLT_MAX : sinks[(size_t)m0 * INK2_HQ + h];
    float l_sum0 = USE_SPLITK ? 0.0f : 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = USE_SPLITK ? -FLT_MAX : sinks[(size_t)m1 * INK2_HQ + h];
    float l_sum1 = USE_SPLITK ? 0.0f : 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const uint32_t k_lo      = (base + 1u > INK2_SWA_WINDOW) ? (base + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = base + 7u;
    const uint32_t num_tiles = ((k_hi - k_lo) / 16u) + 1u;
    const size_t ring_base   = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;
    const uint32_t t_step    = USE_SPLITK ? n_splits : 1u;

    for (uint32_t t = split; t < num_tiles; t += t_step) {
        const uint32_t k_base = k_lo + t * 16u;
        const uint32_t r_lim  = (k_base + 15u <= k_hi) ? 16u : (k_hi - k_base + 1u);
        const bool all_past   = (k_base + r_lim <= base);

        if (all_past) {
            if (tid < 128u) {
                const uint32_t r  = tid >> 3;
                const uint32_t c  = tid & 7u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (r < r_lim) {
                    const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                    const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                    const size_t off      = head_idx * INK2_D + c * 16u;
                    kv = *(const uint4*)(ring_k_fp8 + off);
                    vv = *(const uint4*)(ring_v_fp8 + off);
                    if (c == 0u) {
                        s_ks[r] = ring_k_scale[head_idx];
                        s_vs[r] = ring_v_scale[head_idx];
                    }
                } else if (c == 0u) {
                    s_ks[r] = 0.0f;
                    s_vs[r] = 0.0f;
                }
                s_k[r][c] = kv;
                s_v[r][c] = vv;
            }
            __syncthreads();

            float my_s0 = -FLT_MAX;
            float my_s1 = -FLT_MAX;
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const uint32_t kp = k_base + r;
                const uint2 kv8   = ((const uint2*)s_k[r])[hlane];
                const float ks    = s_ks[r];
                if (kp <= qpos0) {
                    const uint32_t dist = qpos0 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(fp8_oct_dot_u4(kv8, q0_raw)) * ks,
                                              INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                        if (hlane == r) my_s0 = sc;
                    }
                }
                if (kp <= qpos1) {
                    const uint32_t dist = qpos1 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(fp8_oct_dot_u4(kv8, q1_raw)) * ks,
                                              INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                        if (hlane == r) my_s1 = sc;
                    }
                }
            }

            const float tm0 = halfwarp_max(my_s0);
            const float tm1 = halfwarp_max(my_s1);
            float my_p0 = 0.0f, my_p1 = 0.0f;
            const bool any0 = (tm0 > -1.0e30f);
            const bool any1 = (tm1 > -1.0e30f);
            if (any0) {
                const float nm = fmaxf(m_max0, tm0);
                const float al = (l_sum0 > 0.0f) ? exp2f((m_max0 - nm) * INK2_LOG2E) : 0.0f;
                my_p0 = (my_s0 > -1.0e30f) ? exp2f((my_s0 - nm) * INK2_LOG2E) : 0.0f;
                l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
                a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
                a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
                m_max0 = nm;
            }
            if (any1) {
                const float nm = fmaxf(m_max1, tm1);
                const float al = (l_sum1 > 0.0f) ? exp2f((m_max1 - nm) * INK2_LOG2E) : 0.0f;
                my_p1 = (my_s1 > -1.0e30f) ? exp2f((my_s1 - nm) * INK2_LOG2E) : 0.0f;
                l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
                a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
                a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
                m_max1 = nm;
            }
            if (any0 || any1) {
                #pragma unroll 1
                for (uint32_t r = 0u; r < r_lim; ++r) {
                    const float vs  = s_vs[r];
                    const float pv0 = __shfl_sync(hmask, my_p0, (int)(hbase + r)) * vs;
                    const float pv1 = __shfl_sync(hmask, my_p1, (int)(hbase + r)) * vs;
                    const uint2 vv8 = ((const uint2*)s_v[r])[hlane];
                    const float4 vl = e4m3x4_to_f32x4_fast(vv8.x);
                    const float4 vh = e4m3x4_to_f32x4_fast(vv8.y);
                    a0_0 = fmaf(pv0, vl.x, a0_0); a0_1 = fmaf(pv0, vl.y, a0_1);
                    a0_2 = fmaf(pv0, vl.z, a0_2); a0_3 = fmaf(pv0, vl.w, a0_3);
                    a0_4 = fmaf(pv0, vh.x, a0_4); a0_5 = fmaf(pv0, vh.y, a0_5);
                    a0_6 = fmaf(pv0, vh.z, a0_6); a0_7 = fmaf(pv0, vh.w, a0_7);
                    a1_0 = fmaf(pv1, vl.x, a1_0); a1_1 = fmaf(pv1, vl.y, a1_1);
                    a1_2 = fmaf(pv1, vl.z, a1_2); a1_3 = fmaf(pv1, vl.w, a1_3);
                    a1_4 = fmaf(pv1, vh.x, a1_4); a1_5 = fmaf(pv1, vh.y, a1_5);
                    a1_6 = fmaf(pv1, vh.z, a1_6); a1_7 = fmaf(pv1, vh.w, a1_7);
                }
            }
            __syncthreads();
        } else {
            for (uint32_t idx = tid; idx < 256u; idx += 192u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c  = idx & 15u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (r < r_lim) {
                    if (kp < base) {
                        const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                        const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                        const size_t off      = head_idx * INK2_D + c * 8u;
                        kv = e4m3x8_to_bf16x8_fast(*(const uint2*)(ring_k_fp8 + off));
                        vv = e4m3x8_to_bf16x8_fast(*(const uint2*)(ring_v_fp8 + off));
                        if (c == 0u) {
                            s_ks[r] = ring_k_scale[head_idx];
                            s_vs[r] = ring_v_scale[head_idx];
                        }
                    } else {
                        const uint32_t vm = b * 8u + (kp - base);
                        const size_t off  = ((size_t)vm * INK2_HKV + kvh) * INK2_D + c * 8u;
                        kv = *(const uint4*)(verify_k + off);
                        vv = *(const uint4*)(verify_v + off);
                        if (c == 0u) {
                            s_ks[r] = 1.0f;
                            s_vs[r] = 1.0f;
                        }
                    }
                } else if (c == 0u) {
                    s_ks[r] = 0.0f;
                    s_vs[r] = 0.0f;
                }
                s_k[r][c] = kv;
                s_v[r][c] = vv;
            }
            __syncthreads();

            float my_s0 = -FLT_MAX;
            float my_s1 = -FLT_MAX;
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const uint32_t kp = k_base + r;
                const uint4 kv    = s_k[r][hlane];
                const float ks    = s_ks[r];
                if (kp <= qpos0) {
                    const uint32_t dist = qpos0 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q0_raw)) * ks,
                                              INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                        if (hlane == r) my_s0 = sc;
                    }
                }
                if (kp <= qpos1) {
                    const uint32_t dist = qpos1 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q1_raw)) * ks,
                                              INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                        if (hlane == r) my_s1 = sc;
                    }
                }
            }

            const float tm0 = halfwarp_max(my_s0);
            const float tm1 = halfwarp_max(my_s1);
            float my_p0 = 0.0f, my_p1 = 0.0f;
            const bool any0 = (tm0 > -1.0e30f);
            const bool any1 = (tm1 > -1.0e30f);
            if (any0) {
                const float nm = fmaxf(m_max0, tm0);
                const float al = (l_sum0 > 0.0f) ? exp2f((m_max0 - nm) * INK2_LOG2E) : 0.0f;
                my_p0 = (my_s0 > -1.0e30f) ? exp2f((my_s0 - nm) * INK2_LOG2E) : 0.0f;
                l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
                a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
                a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
                m_max0 = nm;
            }
            if (any1) {
                const float nm = fmaxf(m_max1, tm1);
                const float al = (l_sum1 > 0.0f) ? exp2f((m_max1 - nm) * INK2_LOG2E) : 0.0f;
                my_p1 = (my_s1 > -1.0e30f) ? exp2f((my_s1 - nm) * INK2_LOG2E) : 0.0f;
                l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
                a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
                a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
                m_max1 = nm;
            }
            if (any0 || any1) {
                #pragma unroll 1
                for (uint32_t r = 0u; r < r_lim; ++r) {
                    const float vs  = s_vs[r];
                    const float pv0 = __shfl_sync(hmask, my_p0, (int)(hbase + r)) * vs;
                    const float pv1 = __shfl_sync(hmask, my_p1, (int)(hbase + r)) * vs;
                    const uint4 vv  = s_v[r][hlane];
                    const float v0 = bf16x2_lo_f32(vv.x), v1 = bf16x2_hi_f32(vv.x);
                    const float v2 = bf16x2_lo_f32(vv.y), v3 = bf16x2_hi_f32(vv.y);
                    const float v4 = bf16x2_lo_f32(vv.z), v5 = bf16x2_hi_f32(vv.z);
                    const float v6 = bf16x2_lo_f32(vv.w), v7 = bf16x2_hi_f32(vv.w);
                    a0_0 = fmaf(pv0, v0, a0_0); a0_1 = fmaf(pv0, v1, a0_1);
                    a0_2 = fmaf(pv0, v2, a0_2); a0_3 = fmaf(pv0, v3, a0_3);
                    a0_4 = fmaf(pv0, v4, a0_4); a0_5 = fmaf(pv0, v5, a0_5);
                    a0_6 = fmaf(pv0, v6, a0_6); a0_7 = fmaf(pv0, v7, a0_7);
                    a1_0 = fmaf(pv1, v0, a1_0); a1_1 = fmaf(pv1, v1, a1_1);
                    a1_2 = fmaf(pv1, v2, a1_2); a1_3 = fmaf(pv1, v3, a1_3);
                    a1_4 = fmaf(pv1, v4, a1_4); a1_5 = fmaf(pv1, v5, a1_5);
                    a1_6 = fmaf(pv1, v6, a1_6); a1_7 = fmaf(pv1, v7, a1_7);
                }
            }
            __syncthreads();
        }
    }

    if constexpr (USE_SPLITK) {
        float* dst0 = g_verify_attn_partial + (((size_t)m0 * INK2_HQ + h) * n_splits + split) * 132u;
        if (hlane == 0u) { dst0[0] = m_max0; dst0[1] = l_sum0; }
        *(float4*)(dst0 + 4u + hlane * 8u)      = make_float4(a0_0, a0_1, a0_2, a0_3);
        *(float4*)(dst0 + 4u + hlane * 8u + 4u) = make_float4(a0_4, a0_5, a0_6, a0_7);

        float* dst1 = g_verify_attn_partial + (((size_t)m1 * INK2_HQ + h) * n_splits + split) * 132u;
        if (hlane == 0u) { dst1[0] = m_max1; dst1[1] = l_sum1; }
        *(float4*)(dst1 + 4u + hlane * 8u)      = make_float4(a1_0, a1_1, a1_2, a1_3);
        *(float4*)(dst1 + 4u + hlane * 8u + 4u) = make_float4(a1_4, a1_5, a1_6, a1_7);
    } else {
        const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l0 = 1.0f / l_sum0;
        float4 ga0, gb0;
        load_bf16x8_f32(gate + q0_off, ga0, gb0);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l0) * dev_sigmoid(ga0.x), (a0_1 * inv_l0) * dev_sigmoid(ga0.y),
                        (a0_2 * inv_l0) * dev_sigmoid(ga0.z), (a0_3 * inv_l0) * dev_sigmoid(ga0.w)),
            make_float4((a0_4 * inv_l0) * dev_sigmoid(gb0.x), (a0_5 * inv_l0) * dev_sigmoid(gb0.y),
                        (a0_6 * inv_l0) * dev_sigmoid(gb0.z), (a0_7 * inv_l0) * dev_sigmoid(gb0.w)));

        const size_t q1_off = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l1 = 1.0f / l_sum1;
        float4 ga1, gb1;
        load_bf16x8_f32(gate + q1_off, ga1, gb1);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l1) * dev_sigmoid(ga1.x), (a1_1 * inv_l1) * dev_sigmoid(ga1.y),
                        (a1_2 * inv_l1) * dev_sigmoid(ga1.z), (a1_3 * inv_l1) * dev_sigmoid(ga1.w)),
            make_float4((a1_4 * inv_l1) * dev_sigmoid(gb1.x), (a1_5 * inv_l1) * dev_sigmoid(gb1.y),
                        (a1_6 * inv_l1) * dev_sigmoid(gb1.z), (a1_7 * inv_l1) * dev_sigmoid(gb1.w)));
    }
}

void launch_attn_sliding_verify_batch_fp8(const __nv_bfloat16* d_q,
                                          const __nv_fp8_e4m3* d_ring_k_fp8,
                                          const __nv_fp8_e4m3* d_ring_v_fp8,
                                          const float* d_ring_k_scale,
                                          const float* d_ring_v_scale,
                                          const __nv_bfloat16* d_verify_k,
                                          const __nv_bfloat16* d_verify_v,
                                          uint32_t swa_idx,
                                          const uint32_t* d_slot_ids,
                                          const uint32_t* d_base_pos,
                                          const __nv_bfloat16* d_rel_logits,
                                          const float* d_sinks,
                                          const __nv_bfloat16* d_gate,
                                          __nv_bfloat16* d_out,
                                          uint32_t B,
                                          cudaStream_t stream) {
    if (B == 0u) return;
    const uint32_t n_splits = verify_attn_splits(B);
    if (n_splits > 1u) {
        dim3 g1(INK2_HKV, B, n_splits);
        k_attn_sliding_verify_batch_fp8<true><<<g1, 192, 0, stream>>>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_verify_k, d_verify_v, swa_idx, d_slot_ids, d_base_pos,
            d_rel_logits, d_sinks, d_gate, d_out, n_splits, B);
        dim3 g2(INK2_HQ, B * 8u);
        k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * 8u);
    } else {
        dim3 g1(INK2_HKV, B, 1u);
        k_attn_sliding_verify_batch_fp8<false><<<g1, 192, 0, stream>>>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_verify_k, d_verify_v, swa_idx, d_slot_ids, d_base_pos,
            d_rel_logits, d_sinks, d_gate, d_out, 1u, B);
    }
}

/* 16G. Single-launch SWA Ring Commit across all 40 SWA layers & B slots (BF16 & FP8) */
__global__ void __launch_bounds__(128) k_swa_verify_commit_batch(
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t verify_max_batch,
    __nv_bfloat16* __restrict__ ring_k,
    __nv_bfloat16* __restrict__ ring_v,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    const uint32_t* __restrict__ accept_lens,
    uint32_t B)
{
    const uint32_t swa_idx = blockIdx.x;
    const uint32_t k       = blockIdx.y; /* 0..7 */
    const uint32_t b       = blockIdx.z; /* 0..B-1 */
    const uint32_t c       = threadIdx.x; /* 0..127 -> 128 x uint4 = 1024 BF16 */
    if (swa_idx >= INK2_N_SWA_LOGICAL || b >= B || k >= accept_lens[b]) return;

    const uint32_t slot = slot_ids ? slot_ids[b] : 0u;
    const uint32_t rt   = (base_pos[b] + k) & (INK2_SWA_WINDOW - 1u);

    const size_t src_tok = ((size_t)swa_idx * verify_max_batch + b) * 8u + k;
    const size_t dst_tok = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + rt;
    ((uint4*)ring_k)[dst_tok * 128u + c] = ((const uint4*)verify_k)[src_tok * 128u + c];
    ((uint4*)ring_v)[dst_tok * 128u + c] = ((const uint4*)verify_v)[src_tok * 128u + c];
}

void launch_swa_verify_commit_batch(const __nv_bfloat16* d_verify_k,
                                    const __nv_bfloat16* d_verify_v,
                                    uint32_t verify_max_batch,
                                    __nv_bfloat16* d_ring_k,
                                    __nv_bfloat16* d_ring_v,
                                    const uint32_t* d_slot_ids,
                                    const uint32_t* d_base_pos,
                                    const uint32_t* d_accept_lens,
                                    uint32_t B,
                                    cudaStream_t stream) {
    if (B == 0u || verify_max_batch == 0u) return;
    dim3 grid(INK2_N_SWA_LOGICAL, 8u, B);
    k_swa_verify_commit_batch<<<grid, 128, 0, stream>>>(
        d_verify_k, d_verify_v, verify_max_batch, d_ring_k, d_ring_v,
        d_slot_ids, d_base_pos, d_accept_lens, B);
}

__global__ void __launch_bounds__(256) k_swa_verify_commit_batch_fp8(
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t verify_max_batch,
    __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    float* __restrict__ ring_k_scale,
    float* __restrict__ ring_v_scale,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    const uint32_t* __restrict__ accept_lens,
    uint32_t B)
{
    const uint32_t swa_idx = blockIdx.x;
    const uint32_t k       = blockIdx.y; /* 0..7 */
    const uint32_t b       = blockIdx.z; /* 0..B-1 */
    if (swa_idx >= INK2_N_SWA_LOGICAL || b >= B || k >= accept_lens[b]) return;

    const uint32_t h    = threadIdx.x >> 5;  /* 0..7 (8 warps = 8 KV heads) */
    const uint32_t lane = threadIdx.x & 31u; /* 0..31 -> 4 elems/lane = 128 dims */

    const uint32_t slot = slot_ids ? slot_ids[b] : 0u;
    const uint32_t rt   = (base_pos[b] + k) & (INK2_SWA_WINDOW - 1u);

    const size_t src_tok  = ((size_t)swa_idx * verify_max_batch + b) * 8u + k;
    const size_t src_off  = (src_tok * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = ((((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + rt)
                             * INK2_HKV) + h;
    const size_t dst_off  = head_idx * INK2_D + lane * 4u;

    const float4 kn = load_bf16x4_f32(verify_k + src_off);
    const float k_amax  = warp_max(fmaxf(fmaxf(fabsf(kn.x), fabsf(kn.y)), fmaxf(fabsf(kn.z), fabsf(kn.w))));
    const float k_scale = fmaxf(k_amax, 1.0e-6f) * (1.0f / 448.0f);
    const float k_inv   = 1.0f / k_scale;
    *(uint32_t*)(ring_k_fp8 + dst_off) = pack_fp8x4_sat(
        make_float4(kn.x * k_inv, kn.y * k_inv, kn.z * k_inv, kn.w * k_inv));
    if (lane == 0u) ring_k_scale[head_idx] = k_scale;

    const float4 vn = load_bf16x4_f32(verify_v + src_off);
    const float v_amax  = warp_max(fmaxf(fmaxf(fabsf(vn.x), fabsf(vn.y)), fmaxf(fabsf(vn.z), fabsf(vn.w))));
    const float v_scale = fmaxf(v_amax, 1.0e-6f) * (1.0f / 448.0f);
    const float v_inv   = 1.0f / v_scale;
    *(uint32_t*)(ring_v_fp8 + dst_off) = pack_fp8x4_sat(
        make_float4(vn.x * v_inv, vn.y * v_inv, vn.z * v_inv, vn.w * v_inv));
    if (lane == 0u) ring_v_scale[head_idx] = v_scale;
}

void launch_swa_verify_commit_batch_fp8(const __nv_bfloat16* d_verify_k,
                                        const __nv_bfloat16* d_verify_v,
                                        uint32_t verify_max_batch,
                                        __nv_fp8_e4m3* d_ring_k_fp8,
                                        __nv_fp8_e4m3* d_ring_v_fp8,
                                        float* d_ring_k_scale,
                                        float* d_ring_v_scale,
                                        const uint32_t* d_slot_ids,
                                        const uint32_t* d_base_pos,
                                        const uint32_t* d_accept_lens,
                                        uint32_t B,
                                        cudaStream_t stream) {
    if (B == 0u || verify_max_batch == 0u) return;
    dim3 grid(INK2_N_SWA_LOGICAL, 8u, B);
    k_swa_verify_commit_batch_fp8<<<grid, 256, 0, stream>>>(
        d_verify_k, d_verify_v, verify_max_batch,
        d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        d_slot_ids, d_base_pos, d_accept_lens, B);
}

/* 16H. Causal Full-Attention Batched Verify across B slots x 8 tokens (BF16 & FP8)
 *      BF16 uses KV-Shared GQA=3 SMEM BF16 Tensor-Core Split-K (k_attn_full_verify_tc). */
void launch_attn_full_verify_batch(const __nv_bfloat16* d_q,
                                   const __nv_bfloat16* d_pool_k,
                                   const __nv_bfloat16* d_pool_v,
                                   uint32_t full_idx,
                                   const int32_t* d_page_tables,
                                   uint32_t max_pages_per_seq,
                                   const __nv_bfloat16* d_rel_logits,
                                   const float* d_sinks,
                                   const __nv_bfloat16* d_gate,
                                   const uint32_t* d_slot_ids,
                                   const uint32_t* d_base_pos,
                                   __nv_bfloat16* d_out,
                                   uint32_t B,
                                   cudaStream_t stream) {
    if (B == 0u) return;
    const uint32_t n_splits = verify_full_tc_splits(B);
    if (n_splits > 1u) {
        dim3 g1(INK2_HKV, B, n_splits);
        k_attn_full_verify_tc<false, true, true><<<g1, 192, 0, stream>>>(
            d_q, d_pool_k, d_pool_v, nullptr, nullptr,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out, n_splits, B, 8u);
        dim3 g2(INK2_HQ, B * 8u);
        k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * 8u);
    } else {
        dim3 g1(INK2_HKV, B, 1u);
        k_attn_full_verify_tc<false, false, true><<<g1, 192, 0, stream>>>(
            d_q, d_pool_k, d_pool_v, nullptr, nullptr,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out, 1u, B, 8u);
    }
}

template <bool USE_SPLITK>
__global__ void __launch_bounds__(192) k_attn_full_verify_batch_fp8(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ pool_k_fp8,
    const __nv_fp8_e4m3* __restrict__ pool_v_fp8,
    const float* __restrict__ pool_k_scale,
    const float* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_splits,
    uint32_t B)
{
    __shared__ uint4 s_k[16][8]; /* 2 KiB */
    __shared__ uint4 s_v[16][8]; /* 2 KiB */
    __shared__ float s_ks[16];
    __shared__ float s_vs[16];

    const uint32_t kvh      = blockIdx.x;
    const uint32_t b        = blockIdx.y;
    const uint32_t split    = USE_SPLITK ? blockIdx.z : 0u;
    if (b >= B || kvh >= INK2_HKV) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;
    const uint32_t hlane    = tid & 15u;
    const uint32_t hmask    = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
    const uint32_t hbase    = tid & 16u;
    const uint32_t gqa_off  = hw % 3u;
    const uint32_t pair_idx = hw / 3u;
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    const uint32_t slot     = slot_ids ? slot_ids[b] : 0u;
    const uint32_t base     = base_pos[b];
    const uint32_t m0       = b * 8u + pair_idx * 2u;
    const uint32_t m1       = m0 + 1u;
    const uint32_t qpos0    = base + pair_idx * 2u;
    const uint32_t qpos1    = qpos0 + 1u;
    const uint32_t max_qpos = base + 7u;

    const uint4 q0_raw = *(const uint4*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u);
    const uint4 q1_raw = *(const uint4*)(q + ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u);

    const __nv_bfloat16* relp0 = rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT;
    const __nv_bfloat16* relp1 = rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT;

    float m_max0 = USE_SPLITK ? -FLT_MAX : sinks[(size_t)m0 * INK2_HQ + h];
    float l_sum0 = USE_SPLITK ? 0.0f : 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = USE_SPLITK ? -FLT_MAX : sinks[(size_t)m1 * INK2_HQ + h];
    float l_sum1 = USE_SPLITK ? 0.0f : 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const int32_t* pt        = page_tables + (size_t)slot * max_pages_per_seq;
    const uint32_t num_pages = (max_qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const uint32_t p_step    = USE_SPLITK ? n_splits : 1u;

    for (uint32_t lp = split; lp < num_pages; lp += p_step) {
        const uint32_t k_base  = lp * INK2_KV_PAGE_TOKENS;
        const int32_t  ppage   = pt[lp];
        const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;

        if (tid < 128u) {
            const uint32_t r  = tid >> 3;
            const uint32_t c  = tid & 7u;
            const uint32_t kp = k_base + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (kp <= max_qpos) {
                const size_t head_idx = ((page_base + r) * INK2_HKV) + kvh;
                const size_t off      = head_idx * INK2_D + c * 16u;
                kv = *(const uint4*)(pool_k_fp8 + off);
                vv = *(const uint4*)(pool_v_fp8 + off);
                if (c == 0u) {
                    s_ks[r] = pool_k_scale[head_idx];
                    s_vs[r] = pool_v_scale[head_idx];
                }
            } else if (c == 0u) {
                s_ks[r] = 0.0f;
                s_vs[r] = 0.0f;
            }
            s_k[r][c] = kv;
            s_v[r][c] = vv;
        }
        __syncthreads();

        const uint32_t r_lim = (k_base + 15u <= max_qpos) ? 16u : (max_qpos - k_base + 1u);
        float my_s0 = -FLT_MAX;
        float my_s1 = -FLT_MAX;
        #pragma unroll 1
        for (uint32_t r = 0u; r < r_lim; ++r) {
            const uint32_t kp = k_base + r;
            const uint2 kv8   = ((const uint2*)s_k[r])[hlane];
            const float ks    = s_ks[r];
            if (kp <= qpos0) {
                float sc = (halfwarp_sum(fp8_oct_dot_u4(kv8, q0_raw)) * ks) * INK2_INV_SQRT_D;
                const uint32_t dist = qpos0 - kp;
                if (dist < INK2_REL_EXTENT) sc += bf16_to_f32(relp0[dist]);
                if (hlane == r) my_s0 = sc;
            }
            if (kp <= qpos1) {
                float sc = (halfwarp_sum(fp8_oct_dot_u4(kv8, q1_raw)) * ks) * INK2_INV_SQRT_D;
                const uint32_t dist = qpos1 - kp;
                if (dist < INK2_REL_EXTENT) sc += bf16_to_f32(relp1[dist]);
                if (hlane == r) my_s1 = sc;
            }
        }

        const float tm0 = halfwarp_max(my_s0);
        const float tm1 = halfwarp_max(my_s1);
        float my_p0 = 0.0f, my_p1 = 0.0f;
        const bool any0 = (tm0 > -1.0e30f);
        const bool any1 = (tm1 > -1.0e30f);
        if (any0) {
            const float nm = fmaxf(m_max0, tm0);
            const float al = (l_sum0 > 0.0f) ? exp2f((m_max0 - nm) * INK2_LOG2E) : 0.0f;
            my_p0 = (my_s0 > -1.0e30f) ? exp2f((my_s0 - nm) * INK2_LOG2E) : 0.0f;
            l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
            a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
            a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
            m_max0 = nm;
        }
        if (any1) {
            const float nm = fmaxf(m_max1, tm1);
            const float al = (l_sum1 > 0.0f) ? exp2f((m_max1 - nm) * INK2_LOG2E) : 0.0f;
            my_p1 = (my_s1 > -1.0e30f) ? exp2f((my_s1 - nm) * INK2_LOG2E) : 0.0f;
            l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
            a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
            a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
            m_max1 = nm;
        }
        if (any0 || any1) {
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const float vs  = s_vs[r];
                const float pv0 = __shfl_sync(hmask, my_p0, (int)(hbase + r)) * vs;
                const float pv1 = __shfl_sync(hmask, my_p1, (int)(hbase + r)) * vs;
                const uint2 vv8 = ((const uint2*)s_v[r])[hlane];
                const float4 vl = e4m3x4_to_f32x4_fast(vv8.x);
                const float4 vh = e4m3x4_to_f32x4_fast(vv8.y);
                a0_0 = fmaf(pv0, vl.x, a0_0); a0_1 = fmaf(pv0, vl.y, a0_1);
                a0_2 = fmaf(pv0, vl.z, a0_2); a0_3 = fmaf(pv0, vl.w, a0_3);
                a0_4 = fmaf(pv0, vh.x, a0_4); a0_5 = fmaf(pv0, vh.y, a0_5);
                a0_6 = fmaf(pv0, vh.z, a0_6); a0_7 = fmaf(pv0, vh.w, a0_7);
                a1_0 = fmaf(pv1, vl.x, a1_0); a1_1 = fmaf(pv1, vl.y, a1_1);
                a1_2 = fmaf(pv1, vl.z, a1_2); a1_3 = fmaf(pv1, vl.w, a1_3);
                a1_4 = fmaf(pv1, vh.x, a1_4); a1_5 = fmaf(pv1, vh.y, a1_5);
                a1_6 = fmaf(pv1, vh.z, a1_6); a1_7 = fmaf(pv1, vh.w, a1_7);
            }
        }
        __syncthreads();
    }

    if constexpr (USE_SPLITK) {
        float* dst0 = g_verify_attn_partial + (((size_t)m0 * INK2_HQ + h) * n_splits + split) * 132u;
        if (hlane == 0u) { dst0[0] = m_max0; dst0[1] = l_sum0; }
        *(float4*)(dst0 + 4u + hlane * 8u)      = make_float4(a0_0, a0_1, a0_2, a0_3);
        *(float4*)(dst0 + 4u + hlane * 8u + 4u) = make_float4(a0_4, a0_5, a0_6, a0_7);

        float* dst1 = g_verify_attn_partial + (((size_t)m1 * INK2_HQ + h) * n_splits + split) * 132u;
        if (hlane == 0u) { dst1[0] = m_max1; dst1[1] = l_sum1; }
        *(float4*)(dst1 + 4u + hlane * 8u)      = make_float4(a1_0, a1_1, a1_2, a1_3);
        *(float4*)(dst1 + 4u + hlane * 8u + 4u) = make_float4(a1_4, a1_5, a1_6, a1_7);
    } else {
        const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l0 = 1.0f / l_sum0;
        float4 ga0, gb0;
        load_bf16x8_f32(gate + q0_off, ga0, gb0);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l0) * dev_sigmoid(ga0.x), (a0_1 * inv_l0) * dev_sigmoid(ga0.y),
                        (a0_2 * inv_l0) * dev_sigmoid(ga0.z), (a0_3 * inv_l0) * dev_sigmoid(ga0.w)),
            make_float4((a0_4 * inv_l0) * dev_sigmoid(gb0.x), (a0_5 * inv_l0) * dev_sigmoid(gb0.y),
                        (a0_6 * inv_l0) * dev_sigmoid(gb0.z), (a0_7 * inv_l0) * dev_sigmoid(gb0.w)));

        const size_t q1_off = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l1 = 1.0f / l_sum1;
        float4 ga1, gb1;
        load_bf16x8_f32(gate + q1_off, ga1, gb1);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l1) * dev_sigmoid(ga1.x), (a1_1 * inv_l1) * dev_sigmoid(ga1.y),
                        (a1_2 * inv_l1) * dev_sigmoid(ga1.z), (a1_3 * inv_l1) * dev_sigmoid(ga1.w)),
            make_float4((a1_4 * inv_l1) * dev_sigmoid(gb1.x), (a1_5 * inv_l1) * dev_sigmoid(gb1.y),
                        (a1_6 * inv_l1) * dev_sigmoid(gb1.z), (a1_7 * inv_l1) * dev_sigmoid(gb1.w)));
    }
}

void launch_attn_full_verify_batch_fp8(const __nv_bfloat16* d_q,
                                       const __nv_fp8_e4m3* d_pool_k_fp8,
                                       const __nv_fp8_e4m3* d_pool_v_fp8,
                                       const float* d_pool_k_scale,
                                       const float* d_pool_v_scale,
                                       uint32_t full_idx,
                                       const int32_t* d_page_tables,
                                       uint32_t max_pages_per_seq,
                                       const __nv_bfloat16* d_rel_logits,
                                       const float* d_sinks,
                                       const __nv_bfloat16* d_gate,
                                       const uint32_t* d_slot_ids,
                                       const uint32_t* d_base_pos,
                                       __nv_bfloat16* d_out,
                                       uint32_t B,
                                       cudaStream_t stream) {
    if (B == 0u) return;
    const uint32_t n_splits = verify_attn_splits(B);
    if (n_splits > 1u) {
        dim3 g1(INK2_HKV, B, n_splits);
        k_attn_full_verify_batch_fp8<true><<<g1, 192, 0, stream>>>(
            d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out, n_splits, B);
        dim3 g2(INK2_HQ, B * 8u);
        k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * 8u);
    } else {
        dim3 g1(INK2_HKV, B, 1u);
        k_attn_full_verify_batch_fp8<false><<<g1, 192, 0, stream>>>(
            d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out, 1u, B);
    }
}

/* ============================================================================
 * 17. Group-32 (4 x __half scales per D=128) Dynamic FP8 E4M3 KV Cache Kernels
 *     - Zero-SMEM 8-lane sub-warp max reduction (3 shuffles, 4 groups of 32 dims)
 *     - Single 64-bit uint2 scale store/load per (token, head)
 *     - Quarter-warp decode: qlane >> 1 maps 1-to-1 to group 0..3 (zero extra ops!)
 *     - Half-warp tiled prefill/verify: hlane >> 2 maps 1-to-1 to group 0..3!
 * ============================================================================ */

static __device__ __forceinline__ float qw_max(float v) {
    const uint32_t mask = 0xffu << (threadIdx.x & 24u);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(mask, v, off));
    }
    return v;
}

static __device__ __forceinline__ void quant_store_fp8_g32_warp(
    const float4& v,
    __nv_fp8_e4m3* dst_fp8,
    __half* dst_scale,
    size_t head_idx,
    uint32_t lane)
{
    const float local_amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    const float g_amax     = qw_max(local_amax);
    /* Clamp >= 1e-6f (strictly positive FP16 subnormal ~1.013e-6f) so eff_scale > 0 always. */
    const __half hs        = __float2half_rn(fmaxf(g_amax * (1.0f / 448.0f), 1.0e-6f));
    const float eff_scale  = __half2float(hs);
    const float inv        = 1.0f / eff_scale;
    *(uint32_t*)(dst_fp8 + head_idx * INK2_D + lane * 4u) = pack_fp8x4_sat(
        make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv));

    const uint32_t hbits = (uint32_t)__half_as_ushort(hs);
    const uint32_t s0    = __shfl_sync(0xffffffffu, hbits, 0);
    const uint32_t s1    = __shfl_sync(0xffffffffu, hbits, 8);
    const uint32_t s2    = __shfl_sync(0xffffffffu, hbits, 16);
    const uint32_t s3    = __shfl_sync(0xffffffffu, hbits, 24);
    if (lane == 0u) {
        *(uint2*)(dst_scale + head_idx * 4u) = make_uint2(s0 | (s1 << 16), s2 | (s3 << 16));
    }
}

static __device__ __forceinline__ void load_half4_to_f32(const __half* ptr, float* dst4) {
    const uint2 u = *(const uint2*)ptr;
    dst4[0] = __half2float(__ushort_as_half((uint16_t)(u.x & 0xffffu)));
    dst4[1] = __half2float(__ushort_as_half((uint16_t)(u.x >> 16)));
    dst4[2] = __half2float(__ushort_as_half((uint16_t)(u.y & 0xffffu)));
    dst4[3] = __half2float(__ushort_as_half((uint16_t)(u.y >> 16)));
}

/* 17A. Fused K L2Clip + V UnweightedRMSNorm + group-32 FP8 Quant Store (Full Paged KV) */
__global__ void __launch_bounds__(32) k_kv_norm_store_full_fp8_g32(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_fp8_e4m3* __restrict__ pool_k_fp8,
    __nv_fp8_e4m3* __restrict__ pool_v_fp8,
    __half* __restrict__ pool_k_scale,
    __half* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    uint32_t M)
{
    const uint32_t m    = blockIdx.y;
    const uint32_t h    = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    const uint32_t slot  = slot_ids ? slot_ids[m] : 0u;
    const uint32_t p     = pos[m];
    const uint32_t lpage = p / INK2_KV_PAGE_TOKENS;
    const uint32_t poff  = p & (INK2_KV_PAGE_TOKENS - 1u);
    const int32_t  ppage = page_tables[(size_t)slot * max_pages_per_seq + lpage];

    const size_t src_off  = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = ((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + poff)
                             * INK2_HKV) + h;

    const float4 kv = load_bf16x4_f32(k_in + src_off);
    const float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (sqrtf(warp_sum(dot4(kv, kv))) + 1.0e-6f));
    const float4 kn = make_float4(kv.x * k_clip, kv.y * k_clip, kv.z * k_clip, kv.w * k_clip);
    quant_store_fp8_g32_warp(kn, pool_k_fp8, pool_k_scale, head_idx, lane);

    const float4 vv = load_bf16x4_f32(v_in + src_off);
    const float v_ir = rsqrtf(warp_sum(dot4(vv, vv)) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    const float4 vn = make_float4(vv.x * v_ir, vv.y * v_ir, vv.z * v_ir, vv.w * v_ir);
    quant_store_fp8_g32_warp(vn, pool_v_fp8, pool_v_scale, head_idx, lane);
}

void launch_kv_norm_store_full_fp8_g32(const __nv_bfloat16* d_k_in,
                                       const __nv_bfloat16* d_v_in,
                                       __nv_fp8_e4m3* d_pool_k_fp8,
                                       __nv_fp8_e4m3* d_pool_v_fp8,
                                       __half* d_pool_k_scale,
                                       __half* d_pool_v_scale,
                                       uint32_t full_idx,
                                       const int32_t* d_page_tables,
                                       uint32_t max_pages_per_seq,
                                       const uint32_t* d_slot_ids,
                                       const uint32_t* d_pos,
                                       uint32_t M,
                                       cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_norm_store_full_fp8_g32<<<grid, 32, 0, stream>>>(
        d_k_in, d_v_in, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
        full_idx, d_page_tables, max_pages_per_seq, d_slot_ids, d_pos, M);
}

/* 17B. Fused K L2Clip + V UnweightedRMSNorm + group-32 FP8 Quant Store (Sliding Ring) */
__global__ void __launch_bounds__(32) k_kv_norm_store_sliding_fp8_g32(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    __half* __restrict__ ring_k_scale,
    __half* __restrict__ ring_v_scale,
    uint32_t swa_idx,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    uint32_t M)
{
    const uint32_t m    = blockIdx.y;
    const uint32_t h    = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    const uint32_t slot   = slot_ids ? slot_ids[m] : 0u;
    const uint32_t ring_t = pos[m] & (INK2_SWA_WINDOW - 1u);

    const size_t src_off  = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = ((((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + ring_t)
                             * INK2_HKV) + h;

    const float4 kv = load_bf16x4_f32(k_in + src_off);
    const float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (sqrtf(warp_sum(dot4(kv, kv))) + 1.0e-6f));
    const float4 kn = make_float4(kv.x * k_clip, kv.y * k_clip, kv.z * k_clip, kv.w * k_clip);
    quant_store_fp8_g32_warp(kn, ring_k_fp8, ring_k_scale, head_idx, lane);

    const float4 vv = load_bf16x4_f32(v_in + src_off);
    const float v_ir = rsqrtf(warp_sum(dot4(vv, vv)) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    const float4 vn = make_float4(vv.x * v_ir, vv.y * v_ir, vv.z * v_ir, vv.w * v_ir);
    quant_store_fp8_g32_warp(vn, ring_v_fp8, ring_v_scale, head_idx, lane);
}

void launch_kv_norm_store_sliding_fp8_g32(const __nv_bfloat16* d_k_in,
                                          const __nv_bfloat16* d_v_in,
                                          __nv_fp8_e4m3* d_ring_k_fp8,
                                          __nv_fp8_e4m3* d_ring_v_fp8,
                                          __half* d_ring_k_scale,
                                          __half* d_ring_v_scale,
                                          uint32_t swa_idx,
                                          const uint32_t* d_slot_ids,
                                          const uint32_t* d_pos,
                                          uint32_t M,
                                          cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_norm_store_sliding_fp8_g32<<<grid, 32, 0, stream>>>(
        d_k_in, d_v_in, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        swa_idx, d_slot_ids, d_pos, M);
}

/* 17C. Quantize & commit post-norm BF16 K/V scratch into group-32 FP8 sliding ring */
__global__ void __launch_bounds__(32) k_kv_ring_commit_sliding_fp8_g32(
    const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ v_norm,
    __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    __half* __restrict__ ring_k_scale,
    __half* __restrict__ ring_v_scale,
    uint32_t swa_idx,
    uint32_t sess,
    uint32_t start_pos,
    uint32_t src_start,
    uint32_t count)
{
    const uint32_t i    = blockIdx.y;
    const uint32_t h    = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (i >= count || h >= INK2_HKV) return;

    const uint32_t m  = src_start + i;
    const uint32_t rt = (start_pos + m) & (INK2_SWA_WINDOW - 1u);

    const size_t src_off  = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = ((((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + rt)
                             * INK2_HKV) + h;

    quant_store_fp8_g32_warp(load_bf16x4_f32(k_norm + src_off), ring_k_fp8, ring_k_scale, head_idx, lane);
    quant_store_fp8_g32_warp(load_bf16x4_f32(v_norm + src_off), ring_v_fp8, ring_v_scale, head_idx, lane);
}

void launch_kv_ring_commit_sliding_fp8_g32(const __nv_bfloat16* d_k_norm,
                                           const __nv_bfloat16* d_v_norm,
                                           __nv_fp8_e4m3* d_ring_k_fp8,
                                           __nv_fp8_e4m3* d_ring_v_fp8,
                                           __half* d_ring_k_scale,
                                           __half* d_ring_v_scale,
                                           uint32_t swa_idx,
                                           uint32_t sess,
                                           uint32_t start_pos,
                                           uint32_t M,
                                           cudaStream_t stream) {
    if (M == 0u) return;
    const uint32_t count = (M > INK2_SWA_WINDOW) ? INK2_SWA_WINDOW : M;
    const uint32_t src_start = M - count;
    dim3 grid(INK2_HKV, count);
    k_kv_ring_commit_sliding_fp8_g32<<<grid, 32, 0, stream>>>(
        d_k_norm, d_v_norm, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        swa_idx, sess, start_pos, src_start, count);
}

/* 17D. Full Paged Group-32 FP8 Attention:
 *      - Decode B <= 4: GQA=3 SMEM-shared Split-K (96 CTAs = 2 CTAs/SM, 384 threads/CTA = 3x KV reuse!)
 *      - Decode B >= 5 / small prefill: 16-qw MW
 *      - Prefill M >= 16: Exact-FP32 SMEM-tiled FlashAttention (24x KV reuse) */
__global__ void __launch_bounds__(384, 2) k_attn_full_fp8_g32_decode_splitk(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ pool_k_fp8,
    const __nv_fp8_e4m3* __restrict__ pool_v_fp8,
    const __half* __restrict__ pool_k_scale,
    const __half* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    uint32_t n_splits,
    uint32_t M)
{
    __shared__ uint4 s_k[16][8];
    __shared__ uint4 s_v[16][8];
    __shared__ float s_ks[16][4];
    __shared__ float s_vs[16][4];
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    const uint32_t kvh   = blockIdx.x;        /* 0..7 */
    const uint32_t split = blockIdx.y;        /* 0..n_splits-1 */
    const uint32_t m     = blockIdx.z;        /* 0..M-1 */
    if (m >= M || kvh >= INK2_HKV || split >= n_splits) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t gqa_off = tid >> 7;        /* 0..2 */
    const uint32_t local_t = tid & 127u;      /* 0..127 */
    const uint32_t qw      = local_t >> 3;    /* 0..15 -> 16 tokens/page */
    const uint32_t qlane   = local_t & 7u;    /* 0..7  -> 16 dims/lane */
    const uint32_t g32     = qlane >> 1;      /* 0..3  -> 1-to-1 group-32 scale! */
    const uint32_t h       = kvh * INK2_GQA + gqa_off;

    const uint32_t slot      = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos      = pos[m];
    const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const int32_t* pt        = page_tables + (size_t)slot * max_pages_per_seq;

    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D + qlane * 16u;
    float4 q0, q1, q2, q3;
    load_bf16x8_f32(q + q_off,      q0, q1);
    load_bf16x8_f32(q + q_off + 8u, q2, q3);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint32_t lp = split; lp < num_pages; lp += n_splits) {
        const uint32_t k_base  = lp * INK2_KV_PAGE_TOKENS;
        const int32_t  ppage   = pt[lp];
        const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;

        /* Parallel cooperative load of K (tid 0..127), V (tid 128..255), and scales (tid 256..271) ONCE for all 3 GQA heads! */
        if (tid < 128u) {
            const uint32_t r  = tid >> 3;
            const uint32_t c  = tid & 7u;
            const uint32_t kp = k_base + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            if (kp <= qpos) {
                const size_t head_idx = ((page_base + r) * INK2_HKV) + kvh;
                kv = *(const uint4*)(pool_k_fp8 + head_idx * INK2_D + c * 16u);
            }
            s_k[r][c] = kv;
        } else if (tid < 256u) {
            const uint32_t u  = tid - 128u;
            const uint32_t r  = u >> 3;
            const uint32_t c  = u & 7u;
            const uint32_t kp = k_base + r;
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (kp <= qpos) {
                const size_t head_idx = ((page_base + r) * INK2_HKV) + kvh;
                vv = *(const uint4*)(pool_v_fp8 + head_idx * INK2_D + c * 16u);
            }
            s_v[r][c] = vv;
        } else if (tid < 272u) {
            const uint32_t r  = tid - 256u;
            const uint32_t kp = k_base + r;
            if (kp <= qpos) {
                const size_t head_idx = ((page_base + r) * INK2_HKV) + kvh;
                load_half4_to_f32(pool_k_scale + head_idx * 4u, s_ks[r]);
                load_half4_to_f32(pool_v_scale + head_idx * 4u, s_vs[r]);
            } else {
                s_ks[r][0] = 0.0f; s_ks[r][1] = 0.0f; s_ks[r][2] = 0.0f; s_ks[r][3] = 0.0f;
                s_vs[r][0] = 0.0f; s_vs[r][1] = 0.0f; s_vs[r][2] = 0.0f; s_vs[r][3] = 0.0f;
            }
        }
        __syncthreads();

        const uint32_t kp = k_base + qw;
        if (kp <= qpos) {
            const uint4 kv_k = s_k[qw][qlane];
            const uint4 kv_v = s_v[qw][qlane];
            const float ks   = s_ks[qw][g32];
            const float vs   = s_vs[qw][g32];

            const float dot = fp8_16_dot(kv_k, q0, q1, q2, q3) * ks;
            float score = qw_sum(dot) * INK2_INV_SQRT_D;
            const uint32_t dist = qpos - kp;
            if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

            const float new_max = fmaxf(m_max, score);
            const float alpha   = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
            const float p       = expf(score - new_max);
            const float pv      = p * vs;
            l_sum = fmaf(l_sum, alpha, p);

            const float4 v0 = e4m3x4_to_f32x4_fast(kv_v.x);
            const float4 v1 = e4m3x4_to_f32x4_fast(kv_v.y);
            const float4 v2 = e4m3x4_to_f32x4_fast(kv_v.z);
            const float4 v3 = e4m3x4_to_f32x4_fast(kv_v.w);
            a0  = fmaf(a0,  alpha, pv * v0.x); a1  = fmaf(a1,  alpha, pv * v0.y);
            a2  = fmaf(a2,  alpha, pv * v0.z); a3  = fmaf(a3,  alpha, pv * v0.w);
            a4  = fmaf(a4,  alpha, pv * v1.x); a5  = fmaf(a5,  alpha, pv * v1.y);
            a6  = fmaf(a6,  alpha, pv * v1.z); a7  = fmaf(a7,  alpha, pv * v1.w);
            a8  = fmaf(a8,  alpha, pv * v2.x); a9  = fmaf(a9,  alpha, pv * v2.y);
            a10 = fmaf(a10, alpha, pv * v2.z); a11 = fmaf(a11, alpha, pv * v2.w);
            a12 = fmaf(a12, alpha, pv * v3.x); a13 = fmaf(a13, alpha, pv * v3.y);
            a14 = fmaf(a14, alpha, pv * v3.z); a15 = fmaf(a15, alpha, pv * v3.w);
            m_max = new_max;
        }
        __syncthreads();
    }

    /* Reduce each of the 3 GQA heads using the single 8 KiB sm_a buffer */
    for (uint32_t g = 0u; g < INK2_GQA; ++g) {
        if (gqa_off == g) {
            if (qlane == 0u) {
                sm_m[qw] = m_max;
                sm_l[qw] = l_sum;
            }
            *(float4*)(&sm_a[qw][qlane * 16u])       = make_float4(a0,  a1,  a2,  a3);
            *(float4*)(&sm_a[qw][qlane * 16u + 4u])  = make_float4(a4,  a5,  a6,  a7);
            *(float4*)(&sm_a[qw][qlane * 16u + 8u])  = make_float4(a8,  a9,  a10, a11);
            *(float4*)(&sm_a[qw][qlane * 16u + 12u]) = make_float4(a12, a13, a14, a15);
        }
        __syncthreads();

        if (tid < 16u) {
            const uint32_t hlane = tid;
            const float my_l = sm_l[hlane];
            float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
            }
            const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
            const float gl = halfwarp_sum(my_l * my_sc);

            float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
                if (sc > 0.0f) {
                    const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                    const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                    o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                    o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                    o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                    o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
                }
            }
            const uint32_t hg = kvh * INK2_GQA + g;
            float* dst = g_full_attn_fp8_partial + (((size_t)m * INK2_HQ + hg) * n_splits + split) * 132u;
            if (hlane == 0u) {
                dst[0] = gm;
                dst[1] = gl;
            }
            *(float4*)(dst + 4u + hlane * 8u)      = o_lo;
            *(float4*)(dst + 4u + hlane * 8u + 4u) = o_hi;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128) k_attn_full_fp8_g32_mw(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ pool_k_fp8,
    const __nv_fp8_e4m3* __restrict__ pool_v_fp8,
    const __half* __restrict__ pool_k_scale,
    const __half* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t qw    = threadIdx.x >> 3;  /* 0..15 */
    const uint32_t qlane = threadIdx.x & 7u;  /* 0..7 */
    const uint32_t g32   = qlane >> 1;        /* 0..3 */

    const uint32_t kvh       = h / INK2_GQA;
    const uint32_t slot      = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos      = pos[m];
    const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const int32_t* pt        = page_tables + (size_t)slot * max_pages_per_seq;

    const size_t q_off16 = ((size_t)m * INK2_HQ + h) * INK2_D + qlane * 16u;
    float4 q0, q1, q2, q3;
    load_bf16x8_f32(q + q_off16,      q0, q1);
    load_bf16x8_f32(q + q_off16 + 8u, q2, q3);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;

    float m_max = (qw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (qw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint32_t lp = 0u; lp < num_pages; ++lp) {
        const uint32_t kp = lp * INK2_KV_PAGE_TOKENS + qw;
        if (kp <= qpos) {
            const int32_t ppage = pt[lp];
            const size_t head_idx = ((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + qw)
                                     * INK2_HKV) + kvh;
            const size_t kv_off = head_idx * INK2_D + qlane * 16u;
            const uint4 kv_k = *(const uint4*)(pool_k_fp8 + kv_off);
            const uint4 kv_v = *(const uint4*)(pool_v_fp8 + kv_off);
            const float ks   = __half2float(pool_k_scale[head_idx * 4u + g32]);
            const float vs   = __half2float(pool_v_scale[head_idx * 4u + g32]);

            const float dot = fp8_16_dot(kv_k, q0, q1, q2, q3) * ks;
            float score = qw_sum(dot) * INK2_INV_SQRT_D;
            const uint32_t dist = qpos - kp;
            if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

            const float new_max = fmaxf(m_max, score);
            const float alpha   = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
            const float p       = expf(score - new_max);
            const float pv      = p * vs;
            l_sum = fmaf(l_sum, alpha, p);

            const float4 v0 = e4m3x4_to_f32x4_fast(kv_v.x);
            const float4 v1 = e4m3x4_to_f32x4_fast(kv_v.y);
            const float4 v2 = e4m3x4_to_f32x4_fast(kv_v.z);
            const float4 v3 = e4m3x4_to_f32x4_fast(kv_v.w);
            a0  = fmaf(a0,  alpha, pv * v0.x); a1  = fmaf(a1,  alpha, pv * v0.y);
            a2  = fmaf(a2,  alpha, pv * v0.z); a3  = fmaf(a3,  alpha, pv * v0.w);
            a4  = fmaf(a4,  alpha, pv * v1.x); a5  = fmaf(a5,  alpha, pv * v1.y);
            a6  = fmaf(a6,  alpha, pv * v1.z); a7  = fmaf(a7,  alpha, pv * v1.w);
            a8  = fmaf(a8,  alpha, pv * v2.x); a9  = fmaf(a9,  alpha, pv * v2.y);
            a10 = fmaf(a10, alpha, pv * v2.z); a11 = fmaf(a11, alpha, pv * v2.w);
            a12 = fmaf(a12, alpha, pv * v3.x); a13 = fmaf(a13, alpha, pv * v3.y);
            a14 = fmaf(a14, alpha, pv * v3.z); a15 = fmaf(a15, alpha, pv * v3.w);
            m_max = new_max;
        }
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    if (qlane == 0u) {
        sm_m[qw] = m_max;
        sm_l[qw] = l_sum;
    }
    *(float4*)(&sm_a[qw][qlane * 16u])       = make_float4(a0,  a1,  a2,  a3);
    *(float4*)(&sm_a[qw][qlane * 16u + 4u])  = make_float4(a4,  a5,  a6,  a7);
    *(float4*)(&sm_a[qw][qlane * 16u + 8u])  = make_float4(a8,  a9,  a10, a11);
    *(float4*)(&sm_a[qw][qlane * 16u + 12u]) = make_float4(a12, a13, a14, a15);
    __syncthreads();

    if (threadIdx.x < 16u) {
        const uint32_t hlane = threadIdx.x;
        const float my_l = sm_l[hlane];
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        const float inv_l = 1.0f / gl;
        const size_t out_off = ((size_t)m * INK2_HQ + h) * INK2_D + hlane * 8u;
        float4 ga, gb;
        load_bf16x8_f32(gate + out_off, ga, gb);
        *(uint4*)(out + out_off) = pack_bf16x8(
            make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                        (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
            make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                        (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
    }
}

void launch_attn_full_fp8_g32(const __nv_bfloat16* d_q,
                              const __nv_fp8_e4m3* d_pool_k_fp8,
                              const __nv_fp8_e4m3* d_pool_v_fp8,
                              const __half* d_pool_k_scale,
                              const __half* d_pool_v_scale,
                              uint32_t full_idx,
                              const int32_t* d_page_tables,
                              uint32_t max_pages_per_seq,
                              const __nv_bfloat16* d_rel_logits,
                              const float* d_sinks,
                              const __nv_bfloat16* d_gate,
                              const uint32_t* d_slot_ids,
                              const uint32_t* d_pos,
                              __nv_bfloat16* d_out,
                              uint32_t M,
                              bool is_prefill,
                              cudaStream_t stream) {
    if (M == 0u) return;
    if (is_prefill && M >= 16u) {
        dispatch_attn_full_prefill_tc<true, false>(
            d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos,
            nullptr, nullptr, d_out, M, M, stream);
    } else if (M <= 4u) {
        const uint32_t n_splits = (M == 1u) ? 12u : (M == 2u) ? 6u : (M == 3u) ? 4u : 3u;
        dim3 g1(INK2_HKV, n_splits, M);
        k_attn_full_fp8_g32_decode_splitk<<<g1, 384, 0, stream>>>(
            d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_slot_ids, d_pos, n_splits, M);
        dim3 g2(INK2_HQ, M);
        k_attn_full_fp8_decode_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, M);
    } else {
        dim3 grid(INK2_HQ, M);
        k_attn_full_fp8_g32_mw<<<grid, 128, 0, stream>>>(
            d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
    }
}

/* 17E. Sliding-Window Decode Group-32 FP8 Attention (32 quarter-warps = 256 threads) */
__global__ void __launch_bounds__(256) k_attn_sliding_fp8_g32(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    const __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    const __half* __restrict__ ring_k_scale,
    const __half* __restrict__ ring_v_scale,
    uint32_t swa_idx,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t qw    = threadIdx.x >> 3;  /* 0..31 */
    const uint32_t qlane = threadIdx.x & 7u;  /* 0..7 */
    const uint32_t g32   = qlane >> 1;        /* 0..3 */

    const uint32_t kvh     = h / INK2_GQA;
    const uint32_t slot    = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos    = pos[m];
    const uint32_t k_start = (qpos + 1u > INK2_SWA_WINDOW) ? (qpos + 1u - INK2_SWA_WINDOW) : 0u;

    const size_t q_off16 = ((size_t)m * INK2_HQ + h) * INK2_D + qlane * 16u;
    float4 q0, q1, q2, q3;
    load_bf16x8_f32(q + q_off16,      q0, q1);
    load_bf16x8_f32(q + q_off16 + 8u, q2, q3);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;
    const size_t ring_base    = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    float m_max = (qw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (qw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint32_t kp = k_start + qw; kp <= qpos; kp += 32u) {
        const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
        const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
        const size_t kv_off   = head_idx * INK2_D + qlane * 16u;
        const uint4 kv_k = *(const uint4*)(ring_k_fp8 + kv_off);
        const uint4 kv_v = *(const uint4*)(ring_v_fp8 + kv_off);
        const float ks   = __half2float(ring_k_scale[head_idx * 4u + g32]);
        const float vs   = __half2float(ring_v_scale[head_idx * 4u + g32]);

        const float dot = fp8_16_dot(kv_k, q0, q1, q2, q3) * ks;
        float score = qw_sum(dot) * INK2_INV_SQRT_D;
        const uint32_t dist = qpos - kp;
        if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

        const float new_max = fmaxf(m_max, score);
        const float alpha   = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
        const float p       = expf(score - new_max);
        const float pv      = p * vs;
        l_sum = fmaf(l_sum, alpha, p);

        const float4 v0 = e4m3x4_to_f32x4_fast(kv_v.x);
        const float4 v1 = e4m3x4_to_f32x4_fast(kv_v.y);
        const float4 v2 = e4m3x4_to_f32x4_fast(kv_v.z);
        const float4 v3 = e4m3x4_to_f32x4_fast(kv_v.w);
        a0  = fmaf(a0,  alpha, pv * v0.x); a1  = fmaf(a1,  alpha, pv * v0.y);
        a2  = fmaf(a2,  alpha, pv * v0.z); a3  = fmaf(a3,  alpha, pv * v0.w);
        a4  = fmaf(a4,  alpha, pv * v1.x); a5  = fmaf(a5,  alpha, pv * v1.y);
        a6  = fmaf(a6,  alpha, pv * v1.z); a7  = fmaf(a7,  alpha, pv * v1.w);
        a8  = fmaf(a8,  alpha, pv * v2.x); a9  = fmaf(a9,  alpha, pv * v2.y);
        a10 = fmaf(a10, alpha, pv * v2.z); a11 = fmaf(a11, alpha, pv * v2.w);
        a12 = fmaf(a12, alpha, pv * v3.x); a13 = fmaf(a13, alpha, pv * v3.y);
        a14 = fmaf(a14, alpha, pv * v3.z); a15 = fmaf(a15, alpha, pv * v3.w);
        m_max = new_max;
    }

    __shared__ float sm_m[32];
    __shared__ float sm_l[32];
    __shared__ float sm_a[32][128];

    if (qlane == 0u) {
        sm_m[qw] = m_max;
        sm_l[qw] = l_sum;
    }
    *(float4*)(&sm_a[qw][qlane * 16u])       = make_float4(a0,  a1,  a2,  a3);
    *(float4*)(&sm_a[qw][qlane * 16u + 4u])  = make_float4(a4,  a5,  a6,  a7);
    *(float4*)(&sm_a[qw][qlane * 16u + 8u])  = make_float4(a8,  a9,  a10, a11);
    *(float4*)(&sm_a[qw][qlane * 16u + 12u]) = make_float4(a12, a13, a14, a15);
    __syncthreads();

    if (threadIdx.x < 32u) {
        const uint32_t lane = threadIdx.x;
        const float my_l  = sm_l[lane];
        const float gm    = warp_max((my_l > 0.0f) ? sm_m[lane] : -FLT_MAX);
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[lane] - gm) : 0.0f;
        const float gl    = warp_sum(my_l * my_sc);

        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 32; ++w) {
            const float sc = __shfl_sync(0xffffffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 a = *(const float4*)(&sm_a[w][lane * 4u]);
                o.x = fmaf(a.x, sc, o.x);
                o.y = fmaf(a.y, sc, o.y);
                o.z = fmaf(a.z, sc, o.z);
                o.w = fmaf(a.w, sc, o.w);
            }
        }
        const float inv_l = 1.0f / gl;
        const size_t d4 = ((size_t)m * INK2_HQ + h) * INK2_D + lane * 4u;
        const float4 g  = load_bf16x4_f32(gate + d4);
        *(uint2*)(out + d4) = pack_bf16x4(make_float4(
            (o.x * inv_l) * dev_sigmoid(g.x), (o.y * inv_l) * dev_sigmoid(g.y),
            (o.z * inv_l) * dev_sigmoid(g.z), (o.w * inv_l) * dev_sigmoid(g.w)));
    }
}

void launch_attn_sliding_fp8_g32(const __nv_bfloat16* d_q,
                                 const __nv_fp8_e4m3* d_ring_k_fp8,
                                 const __nv_fp8_e4m3* d_ring_v_fp8,
                                 const __half* d_ring_k_scale,
                                 const __half* d_ring_v_scale,
                                 uint32_t swa_idx,
                                 const __nv_bfloat16* d_rel_logits,
                                 const float* d_sinks,
                                 const __nv_bfloat16* d_gate,
                                 const uint32_t* d_slot_ids,
                                 const uint32_t* d_pos,
                                 __nv_bfloat16* d_out,
                                 uint32_t M,
                                 cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HQ, M);
    k_attn_sliding_fp8_g32<<<grid, 256, 0, stream>>>(
        d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        swa_idx, d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
}

/* 17F. Sliding-Window Chunked Prefill Group-32 FP8 Attention (Tiled + MW) */
__global__ void __launch_bounds__(192) k_attn_sliding_prefill_fp8_g32_tiled(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    const __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    const __half* __restrict__ ring_k_scale,
    const __half* __restrict__ ring_v_scale,
    const __nv_bfloat16* __restrict__ chunk_k,
    const __nv_bfloat16* __restrict__ chunk_v,
    uint32_t swa_idx,
    uint32_t sess,
    uint32_t start_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    __shared__ float s_ks[16][4];
    __shared__ float s_vs[16][4];

    const uint32_t kvh      = blockIdx.x;
    const uint32_t m_base   = blockIdx.y * 8u;
    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;
    const uint32_t hlane    = tid & 15u;
    const uint32_t g32      = hlane >> 2;
    const uint32_t hmask    = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
    const uint32_t hbase    = tid & 16u;
    const uint32_t gqa_off  = hw % 3u;
    const uint32_t pair_idx = hw / 3u;
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    const uint32_t m0    = m_base + pair_idx * 2u;
    const uint32_t m1    = m0 + 1u;
    const bool valid0    = (m0 < M);
    const bool valid1    = (m1 < M);
    const uint32_t qpos0 = start_pos + m0;
    const uint32_t qpos1 = start_pos + m1;

    const uint4 q0_raw = valid0 ? *(const uint4*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1_raw = valid1 ? *(const uint4*)(q + ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);

    const __nv_bfloat16* relp0 = valid0 ? (rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
    const __nv_bfloat16* relp1 = valid1 ? (rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;

    float m_max0 = valid0 ? sinks[(size_t)m0 * INK2_HQ + h] : 0.0f;
    float l_sum0 = 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = valid1 ? sinks[(size_t)m1 * INK2_HQ + h] : 0.0f;
    float l_sum1 = 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const uint32_t m_end_pos = start_pos + ((m_base + 7u < M) ? (m_base + 7u) : (M - 1u));
    const uint32_t q_min_pos = start_pos + m_base;
    const uint32_t k_lo      = (q_min_pos + 1u > INK2_SWA_WINDOW) ? (q_min_pos + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = m_end_pos;
    const size_t ring_base   = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    for (uint32_t k_base = k_lo; k_base <= k_hi; k_base += 16u) {
        const uint32_t r_lim = (k_base + 15u <= k_hi) ? 16u : (k_hi - k_base + 1u);
        const bool all_past  = (k_base + r_lim <= start_pos);

        if (all_past) {
            if (tid < 128u) {
                const uint32_t r  = tid >> 3;
                const uint32_t c  = tid & 7u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (r < r_lim) {
                    const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                    const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                    const size_t off      = head_idx * INK2_D + c * 16u;
                    kv = *(const uint4*)(ring_k_fp8 + off);
                    vv = *(const uint4*)(ring_v_fp8 + off);
                    if (c == 0u) {
                        load_half4_to_f32(ring_k_scale + head_idx * 4u, s_ks[r]);
                        load_half4_to_f32(ring_v_scale + head_idx * 4u, s_vs[r]);
                    }
                } else if (c < 4u) {
                    s_ks[r][c] = 0.0f;
                    s_vs[r][c] = 0.0f;
                }
                s_k[r][c] = kv;
                s_v[r][c] = vv;
            }
            __syncthreads();

            float my_s0 = -FLT_MAX;
            float my_s1 = -FLT_MAX;
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const uint32_t kp = k_base + r;
                const uint2 kv8   = ((const uint2*)s_k[r])[hlane];
                const float ks    = s_ks[r][g32];
                if (valid0 && kp <= qpos0) {
                    const uint32_t dist = qpos0 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(fp8_oct_dot_u4(kv8, q0_raw) * ks),
                                              INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                        if (hlane == r) my_s0 = sc;
                    }
                }
                if (valid1 && kp <= qpos1) {
                    const uint32_t dist = qpos1 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(fp8_oct_dot_u4(kv8, q1_raw) * ks),
                                              INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                        if (hlane == r) my_s1 = sc;
                    }
                }
            }

            const float tm0 = halfwarp_max(my_s0);
            const float tm1 = halfwarp_max(my_s1);
            float my_p0 = 0.0f, my_p1 = 0.0f;
            const bool any0 = (tm0 > -1.0e30f);
            const bool any1 = (tm1 > -1.0e30f);
            if (any0) {
                const float nm = fmaxf(m_max0, tm0);
                const float al = expf(m_max0 - nm);
                my_p0 = (my_s0 > -1.0e30f) ? expf(my_s0 - nm) : 0.0f;
                l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
                a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
                a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
                m_max0 = nm;
            }
            if (any1) {
                const float nm = fmaxf(m_max1, tm1);
                const float al = expf(m_max1 - nm);
                my_p1 = (my_s1 > -1.0e30f) ? expf(my_s1 - nm) : 0.0f;
                l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
                a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
                a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
                m_max1 = nm;
            }
            if (any0 || any1) {
                #pragma unroll 1
                for (uint32_t r = 0u; r < r_lim; ++r) {
                    const float vs  = s_vs[r][g32];
                    const float pv0 = __shfl_sync(hmask, my_p0, (int)(hbase + r)) * vs;
                    const float pv1 = __shfl_sync(hmask, my_p1, (int)(hbase + r)) * vs;
                    const uint2 vv8 = ((const uint2*)s_v[r])[hlane];
                    const float4 vl = e4m3x4_to_f32x4_fast(vv8.x);
                    const float4 vh = e4m3x4_to_f32x4_fast(vv8.y);
                    a0_0 = fmaf(pv0, vl.x, a0_0); a0_1 = fmaf(pv0, vl.y, a0_1);
                    a0_2 = fmaf(pv0, vl.z, a0_2); a0_3 = fmaf(pv0, vl.w, a0_3);
                    a0_4 = fmaf(pv0, vh.x, a0_4); a0_5 = fmaf(pv0, vh.y, a0_5);
                    a0_6 = fmaf(pv0, vh.z, a0_6); a0_7 = fmaf(pv0, vh.w, a0_7);
                    a1_0 = fmaf(pv1, vl.x, a1_0); a1_1 = fmaf(pv1, vl.y, a1_1);
                    a1_2 = fmaf(pv1, vl.z, a1_2); a1_3 = fmaf(pv1, vl.w, a1_3);
                    a1_4 = fmaf(pv1, vh.x, a1_4); a1_5 = fmaf(pv1, vh.y, a1_5);
                    a1_6 = fmaf(pv1, vh.z, a1_6); a1_7 = fmaf(pv1, vh.w, a1_7);
                }
            }
            __syncthreads();
        } else {
            for (uint32_t idx = tid; idx < 256u; idx += 192u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c  = idx & 15u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (r < r_lim) {
                    if (kp < start_pos) {
                        const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                        const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                        const size_t off      = head_idx * INK2_D + c * 8u;
                        kv = e4m3x8_to_bf16x8_fast(*(const uint2*)(ring_k_fp8 + off));
                        vv = e4m3x8_to_bf16x8_fast(*(const uint2*)(ring_v_fp8 + off));
                        if (c == 0u) {
                            load_half4_to_f32(ring_k_scale + head_idx * 4u, s_ks[r]);
                            load_half4_to_f32(ring_v_scale + head_idx * 4u, s_vs[r]);
                        }
                    } else {
                        const uint32_t cm = kp - start_pos;
                        const size_t off  = ((size_t)cm * INK2_HKV + kvh) * INK2_D + c * 8u;
                        kv = *(const uint4*)(chunk_k + off);
                        vv = *(const uint4*)(chunk_v + off);
                        if (c < 4u) {
                            s_ks[r][c] = 1.0f;
                            s_vs[r][c] = 1.0f;
                        }
                    }
                } else if (c < 4u) {
                    s_ks[r][c] = 0.0f;
                    s_vs[r][c] = 0.0f;
                }
                s_k[r][c] = kv;
                s_v[r][c] = vv;
            }
            __syncthreads();

            float my_s0 = -FLT_MAX;
            float my_s1 = -FLT_MAX;
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const uint32_t kp = k_base + r;
                const uint4 kv    = s_k[r][hlane];
                const float ks    = s_ks[r][g32];
                if (valid0 && kp <= qpos0) {
                    const uint32_t dist = qpos0 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q0_raw) * ks),
                                              INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                        if (hlane == r) my_s0 = sc;
                    }
                }
                if (valid1 && kp <= qpos1) {
                    const uint32_t dist = qpos1 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q1_raw) * ks),
                                              INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                        if (hlane == r) my_s1 = sc;
                    }
                }
            }

            const float tm0 = halfwarp_max(my_s0);
            const float tm1 = halfwarp_max(my_s1);
            float my_p0 = 0.0f, my_p1 = 0.0f;
            const bool any0 = (tm0 > -1.0e30f);
            const bool any1 = (tm1 > -1.0e30f);
            if (any0) {
                const float nm = fmaxf(m_max0, tm0);
                const float al = expf(m_max0 - nm);
                my_p0 = (my_s0 > -1.0e30f) ? expf(my_s0 - nm) : 0.0f;
                l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
                a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
                a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
                m_max0 = nm;
            }
            if (any1) {
                const float nm = fmaxf(m_max1, tm1);
                const float al = expf(m_max1 - nm);
                my_p1 = (my_s1 > -1.0e30f) ? expf(my_s1 - nm) : 0.0f;
                l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
                a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
                a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
                m_max1 = nm;
            }
            if (any0 || any1) {
                #pragma unroll 1
                for (uint32_t r = 0u; r < r_lim; ++r) {
                    const float vs  = s_vs[r][g32];
                    const float pv0 = __shfl_sync(hmask, my_p0, (int)(hbase + r)) * vs;
                    const float pv1 = __shfl_sync(hmask, my_p1, (int)(hbase + r)) * vs;
                    const uint4 vv  = s_v[r][hlane];
                    const float v0 = bf16x2_lo_f32(vv.x), v1 = bf16x2_hi_f32(vv.x);
                    const float v2 = bf16x2_lo_f32(vv.y), v3 = bf16x2_hi_f32(vv.y);
                    const float v4 = bf16x2_lo_f32(vv.z), v5 = bf16x2_hi_f32(vv.z);
                    const float v6 = bf16x2_lo_f32(vv.w), v7 = bf16x2_hi_f32(vv.w);
                    a0_0 = fmaf(pv0, v0, a0_0); a0_1 = fmaf(pv0, v1, a0_1);
                    a0_2 = fmaf(pv0, v2, a0_2); a0_3 = fmaf(pv0, v3, a0_3);
                    a0_4 = fmaf(pv0, v4, a0_4); a0_5 = fmaf(pv0, v5, a0_5);
                    a0_6 = fmaf(pv0, v6, a0_6); a0_7 = fmaf(pv0, v7, a0_7);
                    a1_0 = fmaf(pv1, v0, a1_0); a1_1 = fmaf(pv1, v1, a1_1);
                    a1_2 = fmaf(pv1, v2, a1_2); a1_3 = fmaf(pv1, v3, a1_3);
                    a1_4 = fmaf(pv1, v4, a1_4); a1_5 = fmaf(pv1, v5, a1_5);
                    a1_6 = fmaf(pv1, v6, a1_6); a1_7 = fmaf(pv1, v7, a1_7);
                }
            }
            __syncthreads();
        }
    }

    if (valid0) {
        const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum0;
        float4 ga, gb;
        load_bf16x8_f32(gate + q0_off, ga, gb);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l) * dev_sigmoid(ga.x), (a0_1 * inv_l) * dev_sigmoid(ga.y),
                        (a0_2 * inv_l) * dev_sigmoid(ga.z), (a0_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a0_4 * inv_l) * dev_sigmoid(gb.x), (a0_5 * inv_l) * dev_sigmoid(gb.y),
                        (a0_6 * inv_l) * dev_sigmoid(gb.z), (a0_7 * inv_l) * dev_sigmoid(gb.w)));
    }
    if (valid1) {
        const size_t q1_off = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum1;
        float4 ga, gb;
        load_bf16x8_f32(gate + q1_off, ga, gb);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l) * dev_sigmoid(ga.x), (a1_1 * inv_l) * dev_sigmoid(ga.y),
                        (a1_2 * inv_l) * dev_sigmoid(ga.z), (a1_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a1_4 * inv_l) * dev_sigmoid(gb.x), (a1_5 * inv_l) * dev_sigmoid(gb.y),
                        (a1_6 * inv_l) * dev_sigmoid(gb.z), (a1_7 * inv_l) * dev_sigmoid(gb.w)));
    }
}

__global__ void __launch_bounds__(128) k_attn_sliding_prefill_fp8_g32_mw(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    const __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    const __half* __restrict__ ring_k_scale,
    const __half* __restrict__ ring_v_scale,
    const __nv_bfloat16* __restrict__ chunk_k,
    const __nv_bfloat16* __restrict__ chunk_v,
    uint32_t swa_idx,
    uint32_t sess,
    uint32_t start_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t qw    = threadIdx.x >> 3;
    const uint32_t qlane = threadIdx.x & 7u;
    const uint32_t g32   = qlane >> 1;

    const uint32_t kvh     = h / INK2_GQA;
    const uint32_t qpos    = start_pos + m;
    const uint32_t k_start = (qpos + 1u > INK2_SWA_WINDOW) ? (qpos + 1u - INK2_SWA_WINDOW) : 0u;

    const size_t q_off16 = ((size_t)m * INK2_HQ + h) * INK2_D + qlane * 16u;
    float4 q0, q1, q2, q3;
    load_bf16x8_f32(q + q_off16,      q0, q1);
    load_bf16x8_f32(q + q_off16 + 8u, q2, q3);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;
    const size_t ring_base    = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    float m_max = (qw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (qw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint32_t kp = k_start + qw; kp <= qpos; kp += 16u) {
        float dot, vs;
        float4 v0, v1, v2, v3;
        if (kp < start_pos) {
            const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
            const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
            const size_t kv_off   = head_idx * INK2_D + qlane * 16u;
            const uint4 kv_k = *(const uint4*)(ring_k_fp8 + kv_off);
            const uint4 kv_v = *(const uint4*)(ring_v_fp8 + kv_off);
            const float ks   = __half2float(ring_k_scale[head_idx * 4u + g32]);
            vs  = __half2float(ring_v_scale[head_idx * 4u + g32]);
            dot = fp8_16_dot(kv_k, q0, q1, q2, q3) * ks;
            v0  = e4m3x4_to_f32x4_fast(kv_v.x);
            v1  = e4m3x4_to_f32x4_fast(kv_v.y);
            v2  = e4m3x4_to_f32x4_fast(kv_v.z);
            v3  = e4m3x4_to_f32x4_fast(kv_v.w);
        } else {
            const uint32_t cm   = kp - start_pos;
            const size_t kv_off = ((size_t)cm * INK2_HKV + kvh) * INK2_D + qlane * 16u;
            const uint4 kk0 = *(const uint4*)(chunk_k + kv_off);
            const uint4 kk1 = *(const uint4*)(chunk_k + kv_off + 8u);
            vs  = 1.0f;
            dot = bf16_oct_dot(kk0, q0, q1) + bf16_oct_dot(kk1, q2, q3);
            load_bf16x8_f32(chunk_v + kv_off,      v0, v1);
            load_bf16x8_f32(chunk_v + kv_off + 8u, v2, v3);
        }

        float score = qw_sum(dot) * INK2_INV_SQRT_D;
        const uint32_t dist = qpos - kp;
        if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

        const float new_max = fmaxf(m_max, score);
        const float alpha   = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
        const float p       = expf(score - new_max);
        const float pv      = p * vs;
        l_sum = fmaf(l_sum, alpha, p);
        a0  = fmaf(a0,  alpha, pv * v0.x); a1  = fmaf(a1,  alpha, pv * v0.y);
        a2  = fmaf(a2,  alpha, pv * v0.z); a3  = fmaf(a3,  alpha, pv * v0.w);
        a4  = fmaf(a4,  alpha, pv * v1.x); a5  = fmaf(a5,  alpha, pv * v1.y);
        a6  = fmaf(a6,  alpha, pv * v1.z); a7  = fmaf(a7,  alpha, pv * v1.w);
        a8  = fmaf(a8,  alpha, pv * v2.x); a9  = fmaf(a9,  alpha, pv * v2.y);
        a10 = fmaf(a10, alpha, pv * v2.z); a11 = fmaf(a11, alpha, pv * v2.w);
        a12 = fmaf(a12, alpha, pv * v3.x); a13 = fmaf(a13, alpha, pv * v3.y);
        a14 = fmaf(a14, alpha, pv * v3.z); a15 = fmaf(a15, alpha, pv * v3.w);
        m_max = new_max;
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    if (qlane == 0u) {
        sm_m[qw] = m_max;
        sm_l[qw] = l_sum;
    }
    *(float4*)(&sm_a[qw][qlane * 16u])       = make_float4(a0,  a1,  a2,  a3);
    *(float4*)(&sm_a[qw][qlane * 16u + 4u])  = make_float4(a4,  a5,  a6,  a7);
    *(float4*)(&sm_a[qw][qlane * 16u + 8u])  = make_float4(a8,  a9,  a10, a11);
    *(float4*)(&sm_a[qw][qlane * 16u + 12u]) = make_float4(a12, a13, a14, a15);
    __syncthreads();

    if (threadIdx.x < 16u) {
        const uint32_t hlane = threadIdx.x;
        const float my_l = sm_l[hlane];
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        const float inv_l = 1.0f / gl;
        const size_t out_off = ((size_t)m * INK2_HQ + h) * INK2_D + hlane * 8u;
        float4 ga, gb;
        load_bf16x8_f32(gate + out_off, ga, gb);
        *(uint4*)(out + out_off) = pack_bf16x8(
            make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                        (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
            make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                        (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
    }
}

void launch_attn_sliding_prefill_fp8_g32(const __nv_bfloat16* d_q,
                                         const __nv_fp8_e4m3* d_ring_k_fp8,
                                         const __nv_fp8_e4m3* d_ring_v_fp8,
                                         const __half* d_ring_k_scale,
                                         const __half* d_ring_v_scale,
                                         const __nv_bfloat16* d_chunk_k,
                                         const __nv_bfloat16* d_chunk_v,
                                         uint32_t swa_idx,
                                         uint32_t sess,
                                         uint32_t start_pos,
                                         const __nv_bfloat16* d_rel_logits,
                                         const float* d_sinks,
                                         const __nv_bfloat16* d_gate,
                                         __nv_bfloat16* d_out,
                                         uint32_t M,
                                         cudaStream_t stream) {
    if (M == 0u) return;
    if (M >= 16u) {
        dispatch_attn_sliding_prefill_tc<INK2_SWA_KV_FP8_G32, false>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_chunk_k, d_chunk_v, swa_idx, sess, start_pos,
            nullptr, nullptr, nullptr, nullptr,
            d_rel_logits, d_sinks, d_gate, d_out, M, M, stream);
    } else {
        dim3 grid(INK2_HQ, M);
        k_attn_sliding_prefill_fp8_g32_mw<<<grid, 128, 0, stream>>>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_chunk_k, d_chunk_v, swa_idx, sess, start_pos,
            d_rel_logits, d_sinks, d_gate, d_out, M);
    }
}

/* 17G. Batched Verify Group-32 FP8 Attention (Full via KV-Shared TC Split-K + Sliding) & Ring Commit */
void launch_attn_full_verify_batch_fp8_g32(const __nv_bfloat16* d_q,
                                           const __nv_fp8_e4m3* d_pool_k_fp8,
                                           const __nv_fp8_e4m3* d_pool_v_fp8,
                                           const __half* d_pool_k_scale,
                                           const __half* d_pool_v_scale,
                                           uint32_t full_idx,
                                           const int32_t* d_page_tables,
                                           uint32_t max_pages_per_seq,
                                           const __nv_bfloat16* d_rel_logits,
                                           const float* d_sinks,
                                           const __nv_bfloat16* d_gate,
                                           const uint32_t* d_slot_ids,
                                           const uint32_t* d_base_pos,
                                           __nv_bfloat16* d_out,
                                           uint32_t B,
                                           cudaStream_t stream) {
    if (B == 0u) return;
    const uint32_t n_splits = verify_full_tc_splits(B);
    if (n_splits > 1u) {
        dim3 g1(INK2_HKV, B, n_splits);
        k_attn_full_verify_tc<true, true, true><<<g1, 192, 0, stream>>>(
            d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out, n_splits, B, 8u);
        dim3 g2(INK2_HQ, B * 8u);
        k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * 8u);
    } else {
        dim3 g1(INK2_HKV, B, 1u);
        k_attn_full_verify_tc<true, false, true><<<g1, 192, 0, stream>>>(
            d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
            full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out, 1u, B, 8u);
    }
}

template <bool USE_SPLITK>
__global__ void __launch_bounds__(192) k_attn_sliding_verify_batch_fp8_g32(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    const __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    const __half* __restrict__ ring_k_scale,
    const __half* __restrict__ ring_v_scale,
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t swa_idx,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_splits,
    uint32_t B)
{
    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    __shared__ float s_ks[16][4];
    __shared__ float s_vs[16][4];

    const uint32_t kvh      = blockIdx.x;
    const uint32_t b        = blockIdx.y;
    const uint32_t split    = USE_SPLITK ? blockIdx.z : 0u;
    if (b >= B || kvh >= INK2_HKV) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;
    const uint32_t hlane    = tid & 15u;
    const uint32_t g32      = hlane >> 2;
    const uint32_t hmask    = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
    const uint32_t hbase    = tid & 16u;
    const uint32_t gqa_off  = hw % 3u;
    const uint32_t pair_idx = hw / 3u;
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    const uint32_t slot  = slot_ids ? slot_ids[b] : 0u;
    const uint32_t base  = base_pos[b];
    const uint32_t m0    = b * 8u + pair_idx * 2u;
    const uint32_t qpos0 = base + pair_idx * 2u;

    const uint4 q0_raw = *(const uint4*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u);
    const uint4 q1_raw = *(const uint4*)(q + ((size_t)(m0 + 1u) * INK2_HQ + h) * INK2_D + hlane * 8u);

    const __nv_bfloat16* relp0 = rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT;

    float m_max0 = USE_SPLITK ? -FLT_MAX : sinks[(size_t)m0 * INK2_HQ + h];
    float l_sum0 = USE_SPLITK ? 0.0f : 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = USE_SPLITK ? -FLT_MAX : sinks[(size_t)(m0 + 1u) * INK2_HQ + h];
    float l_sum1 = USE_SPLITK ? 0.0f : 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const uint32_t k_lo      = (base + 1u > INK2_SWA_WINDOW) ? (base + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = base + 7u;
    const uint32_t num_tiles = ((k_hi - k_lo) / 16u) + 1u;
    const size_t ring_base   = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;
    const uint32_t t_step    = USE_SPLITK ? n_splits : 1u;

    for (uint32_t t = split; t < num_tiles; t += t_step) {
        const uint32_t k_base = k_lo + t * 16u;
        const uint32_t r_lim  = (k_base + 15u <= k_hi) ? 16u : (k_hi - k_base + 1u);
        const bool all_past   = (k_base + r_lim <= base);

        if (all_past) {
            if (tid < 128u) {
                const uint32_t r  = tid >> 3;
                const uint32_t c  = tid & 7u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (r < r_lim) {
                    const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                    const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                    const size_t off      = head_idx * INK2_D + c * 16u;
                    kv = *(const uint4*)(ring_k_fp8 + off);
                    vv = *(const uint4*)(ring_v_fp8 + off);
                    if (c == 0u) {
                        load_half4_to_f32(ring_k_scale + head_idx * 4u, s_ks[r]);
                        load_half4_to_f32(ring_v_scale + head_idx * 4u, s_vs[r]);
                    }
                } else if (c < 4u) {
                    s_ks[r][c] = 0.0f;
                    s_vs[r][c] = 0.0f;
                }
                s_k[r][c] = kv;
                s_v[r][c] = vv;
            }
            __syncthreads();

            float my_s0 = -FLT_MAX;
            float my_s1 = -FLT_MAX;
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const uint32_t kp = k_base + r;
                const uint2 kv8   = ((const uint2*)s_k[r])[hlane];
                const float ks    = s_ks[r][g32];
                if (kp <= qpos0) {
                    const uint32_t dist = qpos0 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(fp8_oct_dot_u4(kv8, q0_raw) * ks),
                                              INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                        if (hlane == r) my_s0 = sc;
                    }
                }
                if (kp <= qpos0 + 1u) {
                    const uint32_t dist = (qpos0 + 1u) - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(fp8_oct_dot_u4(kv8, q1_raw) * ks),
                                              INK2_INV_SQRT_D, bf16_to_f32(relp0[(size_t)INK2_HQ * INK2_REL_EXTENT + dist]));
                        if (hlane == r) my_s1 = sc;
                    }
                }
            }

            const float tm0 = halfwarp_max(my_s0);
            const float tm1 = halfwarp_max(my_s1);
            float my_p0 = 0.0f, my_p1 = 0.0f;
            const bool any0 = (tm0 > -1.0e30f);
            const bool any1 = (tm1 > -1.0e30f);
            if (any0) {
                const float nm = fmaxf(m_max0, tm0);
                const float al = (l_sum0 > 0.0f) ? exp2f((m_max0 - nm) * INK2_LOG2E) : 0.0f;
                my_p0 = (my_s0 > -1.0e30f) ? exp2f((my_s0 - nm) * INK2_LOG2E) : 0.0f;
                l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
                a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
                a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
                m_max0 = nm;
            }
            if (any1) {
                const float nm = fmaxf(m_max1, tm1);
                const float al = (l_sum1 > 0.0f) ? exp2f((m_max1 - nm) * INK2_LOG2E) : 0.0f;
                my_p1 = (my_s1 > -1.0e30f) ? exp2f((my_s1 - nm) * INK2_LOG2E) : 0.0f;
                l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
                a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
                a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
                m_max1 = nm;
            }
            if (any0 || any1) {
                #pragma unroll 1
                for (uint32_t r = 0u; r < r_lim; ++r) {
                    const float vs  = s_vs[r][g32];
                    const float pv0 = __shfl_sync(hmask, my_p0, (int)(hbase + r)) * vs;
                    const float pv1 = __shfl_sync(hmask, my_p1, (int)(hbase + r)) * vs;
                    const uint2 vv8 = ((const uint2*)s_v[r])[hlane];
                    const float4 vl = e4m3x4_to_f32x4_fast(vv8.x);
                    const float4 vh = e4m3x4_to_f32x4_fast(vv8.y);
                    a0_0 = fmaf(pv0, vl.x, a0_0); a0_1 = fmaf(pv0, vl.y, a0_1);
                    a0_2 = fmaf(pv0, vl.z, a0_2); a0_3 = fmaf(pv0, vl.w, a0_3);
                    a0_4 = fmaf(pv0, vh.x, a0_4); a0_5 = fmaf(pv0, vh.y, a0_5);
                    a0_6 = fmaf(pv0, vh.z, a0_6); a0_7 = fmaf(pv0, vh.w, a0_7);
                    a1_0 = fmaf(pv1, vl.x, a1_0); a1_1 = fmaf(pv1, vl.y, a1_1);
                    a1_2 = fmaf(pv1, vl.z, a1_2); a1_3 = fmaf(pv1, vl.w, a1_3);
                    a1_4 = fmaf(pv1, vh.x, a1_4); a1_5 = fmaf(pv1, vh.y, a1_5);
                    a1_6 = fmaf(pv1, vh.z, a1_6); a1_7 = fmaf(pv1, vh.w, a1_7);
                }
            }
            __syncthreads();
        } else {
            for (uint32_t idx = tid; idx < 256u; idx += 192u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c  = idx & 15u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (r < r_lim) {
                    if (kp < base) {
                        const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                        const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                        const size_t off      = head_idx * INK2_D + c * 8u;
                        kv = e4m3x8_to_bf16x8_fast(*(const uint2*)(ring_k_fp8 + off));
                        vv = e4m3x8_to_bf16x8_fast(*(const uint2*)(ring_v_fp8 + off));
                        if (c == 0u) {
                            load_half4_to_f32(ring_k_scale + head_idx * 4u, s_ks[r]);
                            load_half4_to_f32(ring_v_scale + head_idx * 4u, s_vs[r]);
                        }
                    } else {
                        const uint32_t vm = b * 8u + (kp - base);
                        const size_t off  = ((size_t)vm * INK2_HKV + kvh) * INK2_D + c * 8u;
                        kv = *(const uint4*)(verify_k + off);
                        vv = *(const uint4*)(verify_v + off);
                        if (c < 4u) {
                            s_ks[r][c] = 1.0f;
                            s_vs[r][c] = 1.0f;
                        }
                    }
                } else if (c < 4u) {
                    s_ks[r][c] = 0.0f;
                    s_vs[r][c] = 0.0f;
                }
                s_k[r][c] = kv;
                s_v[r][c] = vv;
            }
            __syncthreads();

            float my_s0 = -FLT_MAX;
            float my_s1 = -FLT_MAX;
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const uint32_t kp = k_base + r;
                const uint4 kv    = s_k[r][hlane];
                const float ks    = s_ks[r][g32];
                if (kp <= qpos0) {
                    const uint32_t dist = qpos0 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q0_raw) * ks),
                                              INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                        if (hlane == r) my_s0 = sc;
                    }
                }
                if (kp <= qpos0 + 1u) {
                    const uint32_t dist = (qpos0 + 1u) - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float sc = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q1_raw) * ks),
                                              INK2_INV_SQRT_D, bf16_to_f32(relp0[(size_t)INK2_HQ * INK2_REL_EXTENT + dist]));
                        if (hlane == r) my_s1 = sc;
                    }
                }
            }

            const float tm0 = halfwarp_max(my_s0);
            const float tm1 = halfwarp_max(my_s1);
            float my_p0 = 0.0f, my_p1 = 0.0f;
            const bool any0 = (tm0 > -1.0e30f);
            const bool any1 = (tm1 > -1.0e30f);
            if (any0) {
                const float nm = fmaxf(m_max0, tm0);
                const float al = (l_sum0 > 0.0f) ? exp2f((m_max0 - nm) * INK2_LOG2E) : 0.0f;
                my_p0 = (my_s0 > -1.0e30f) ? exp2f((my_s0 - nm) * INK2_LOG2E) : 0.0f;
                l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
                a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
                a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
                m_max0 = nm;
            }
            if (any1) {
                const float nm = fmaxf(m_max1, tm1);
                const float al = (l_sum1 > 0.0f) ? exp2f((m_max1 - nm) * INK2_LOG2E) : 0.0f;
                my_p1 = (my_s1 > -1.0e30f) ? exp2f((my_s1 - nm) * INK2_LOG2E) : 0.0f;
                l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
                a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
                a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
                m_max1 = nm;
            }
            if (any0 || any1) {
                #pragma unroll 1
                for (uint32_t r = 0u; r < r_lim; ++r) {
                    const float vs  = s_vs[r][g32];
                    const float pv0 = __shfl_sync(hmask, my_p0, (int)(hbase + r)) * vs;
                    const float pv1 = __shfl_sync(hmask, my_p1, (int)(hbase + r)) * vs;
                    const uint4 vv  = s_v[r][hlane];
                    const float v0 = bf16x2_lo_f32(vv.x), v1 = bf16x2_hi_f32(vv.x);
                    const float v2 = bf16x2_lo_f32(vv.y), v3 = bf16x2_hi_f32(vv.y);
                    const float v4 = bf16x2_lo_f32(vv.z), v5 = bf16x2_hi_f32(vv.z);
                    const float v6 = bf16x2_lo_f32(vv.w), v7 = bf16x2_hi_f32(vv.w);
                    a0_0 = fmaf(pv0, v0, a0_0); a0_1 = fmaf(pv0, v1, a0_1);
                    a0_2 = fmaf(pv0, v2, a0_2); a0_3 = fmaf(pv0, v3, a0_3);
                    a0_4 = fmaf(pv0, v4, a0_4); a0_5 = fmaf(pv0, v5, a0_5);
                    a0_6 = fmaf(pv0, v6, a0_6); a0_7 = fmaf(pv0, v7, a0_7);
                    a1_0 = fmaf(pv1, v0, a1_0); a1_1 = fmaf(pv1, v1, a1_1);
                    a1_2 = fmaf(pv1, v2, a1_2); a1_3 = fmaf(pv1, v3, a1_3);
                    a1_4 = fmaf(pv1, v4, a1_4); a1_5 = fmaf(pv1, v5, a1_5);
                    a1_6 = fmaf(pv1, v6, a1_6); a1_7 = fmaf(pv1, v7, a1_7);
                }
            }
            __syncthreads();
        }
    }

    if constexpr (USE_SPLITK) {
        float* dst0 = g_verify_attn_partial + (((size_t)m0 * INK2_HQ + h) * n_splits + split) * 132u;
        if (hlane == 0u) { dst0[0] = m_max0; dst0[1] = l_sum0; }
        *(float4*)(dst0 + 4u + hlane * 8u)      = make_float4(a0_0, a0_1, a0_2, a0_3);
        *(float4*)(dst0 + 4u + hlane * 8u + 4u) = make_float4(a0_4, a0_5, a0_6, a0_7);

        float* dst1 = g_verify_attn_partial + (((size_t)(m0 + 1u) * INK2_HQ + h) * n_splits + split) * 132u;
        if (hlane == 0u) { dst1[0] = m_max1; dst1[1] = l_sum1; }
        *(float4*)(dst1 + 4u + hlane * 8u)      = make_float4(a1_0, a1_1, a1_2, a1_3);
        *(float4*)(dst1 + 4u + hlane * 8u + 4u) = make_float4(a1_4, a1_5, a1_6, a1_7);
    } else {
        const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l0 = 1.0f / l_sum0;
        float4 ga0, gb0;
        load_bf16x8_f32(gate + q0_off, ga0, gb0);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l0) * dev_sigmoid(ga0.x), (a0_1 * inv_l0) * dev_sigmoid(ga0.y),
                        (a0_2 * inv_l0) * dev_sigmoid(ga0.z), (a0_3 * inv_l0) * dev_sigmoid(ga0.w)),
            make_float4((a0_4 * inv_l0) * dev_sigmoid(gb0.x), (a0_5 * inv_l0) * dev_sigmoid(gb0.y),
                        (a0_6 * inv_l0) * dev_sigmoid(gb0.z), (a0_7 * inv_l0) * dev_sigmoid(gb0.w)));

        const size_t q1_off = ((size_t)(m0 + 1u) * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l1 = 1.0f / l_sum1;
        float4 ga1, gb1;
        load_bf16x8_f32(gate + q1_off, ga1, gb1);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l1) * dev_sigmoid(ga1.x), (a1_1 * inv_l1) * dev_sigmoid(ga1.y),
                        (a1_2 * inv_l1) * dev_sigmoid(ga1.z), (a1_3 * inv_l1) * dev_sigmoid(ga1.w)),
            make_float4((a1_4 * inv_l1) * dev_sigmoid(gb1.x), (a1_5 * inv_l1) * dev_sigmoid(gb1.y),
                        (a1_6 * inv_l1) * dev_sigmoid(gb1.z), (a1_7 * inv_l1) * dev_sigmoid(gb1.w)));
    }
}

void launch_attn_sliding_verify_batch_fp8_g32(const __nv_bfloat16* d_q,
                                              const __nv_fp8_e4m3* d_ring_k_fp8,
                                              const __nv_fp8_e4m3* d_ring_v_fp8,
                                              const __half* d_ring_k_scale,
                                              const __half* d_ring_v_scale,
                                              const __nv_bfloat16* d_verify_k,
                                              const __nv_bfloat16* d_verify_v,
                                              uint32_t swa_idx,
                                              const uint32_t* d_slot_ids,
                                              const uint32_t* d_base_pos,
                                              const __nv_bfloat16* d_rel_logits,
                                              const float* d_sinks,
                                              const __nv_bfloat16* d_gate,
                                              __nv_bfloat16* d_out,
                                              uint32_t B,
                                              cudaStream_t stream) {
    if (B == 0u) return;
    const uint32_t n_splits = verify_attn_splits(B);
    if (n_splits > 1u) {
        dim3 g1(INK2_HKV, B, n_splits);
        k_attn_sliding_verify_batch_fp8_g32<true><<<g1, 192, 0, stream>>>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_verify_k, d_verify_v, swa_idx, d_slot_ids, d_base_pos,
            d_rel_logits, d_sinks, d_gate, d_out, n_splits, B);
        dim3 g2(INK2_HQ, B * 8u);
        k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * 8u);
    } else {
        dim3 g1(INK2_HKV, B, 1u);
        k_attn_sliding_verify_batch_fp8_g32<false><<<g1, 192, 0, stream>>>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_verify_k, d_verify_v, swa_idx, d_slot_ids, d_base_pos,
            d_rel_logits, d_sinks, d_gate, d_out, 1u, B);
    }
}

__global__ void __launch_bounds__(256) k_swa_verify_commit_batch_fp8_g32(
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t verify_max_batch,
    __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    __half* __restrict__ ring_k_scale,
    __half* __restrict__ ring_v_scale,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    const uint32_t* __restrict__ accept_lens,
    uint32_t B)
{
    const uint32_t swa_idx = blockIdx.x;
    const uint32_t k       = blockIdx.y;
    const uint32_t b       = blockIdx.z;
    if (swa_idx >= INK2_N_SWA_LOGICAL || b >= B || k >= accept_lens[b]) return;

    const uint32_t h    = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    const uint32_t slot = slot_ids ? slot_ids[b] : 0u;
    const uint32_t rt   = (base_pos[b] + k) & (INK2_SWA_WINDOW - 1u);

    const size_t src_tok  = ((size_t)swa_idx * verify_max_batch + b) * 8u + k;
    const size_t src_off  = (src_tok * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = ((((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + rt)
                             * INK2_HKV) + h;

    quant_store_fp8_g32_warp(load_bf16x4_f32(verify_k + src_off), ring_k_fp8, ring_k_scale, head_idx, lane);
    quant_store_fp8_g32_warp(load_bf16x4_f32(verify_v + src_off), ring_v_fp8, ring_v_scale, head_idx, lane);
}

void launch_swa_verify_commit_batch_fp8_g32(const __nv_bfloat16* d_verify_k,
                                            const __nv_bfloat16* d_verify_v,
                                            uint32_t verify_max_batch,
                                            __nv_fp8_e4m3* d_ring_k_fp8,
                                            __nv_fp8_e4m3* d_ring_v_fp8,
                                            __half* d_ring_k_scale,
                                            __half* d_ring_v_scale,
                                            const uint32_t* d_slot_ids,
                                            const uint32_t* d_base_pos,
                                            const uint32_t* d_accept_lens,
                                            uint32_t B,
                                            cudaStream_t stream) {
    if (B == 0u || verify_max_batch == 0u) return;
    dim3 grid(INK2_N_SWA_LOGICAL, 8u, B);
    k_swa_verify_commit_batch_fp8_g32<<<grid, 256, 0, stream>>>(
        d_verify_k, d_verify_v, verify_max_batch,
        d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        d_slot_ids, d_base_pos, d_accept_lens, B);
}

void launch_copy_kv_page_fp8_g32(__nv_fp8_e4m3* d_pool_k_fp8,
                                 __nv_fp8_e4m3* d_pool_v_fp8,
                                 __half* d_pool_k_scale,
                                 __half* d_pool_v_scale,
                                 int32_t dst_page,
                                 int32_t src_page,
                                 cudaStream_t stream) {
    const size_t head_elems  = (size_t)INK2_N_FULL_LOGICAL * INK2_KV_PAGE_TOKENS * INK2_HKV;
    const size_t data_elems  = head_elems * INK2_D;
    const size_t scale_elems = head_elems * 4u;
    const size_t data_bytes  = data_elems * sizeof(__nv_fp8_e4m3);
    const size_t scale_bytes = scale_elems * sizeof(__half);
    cudaMemcpyAsync(d_pool_k_fp8 + (size_t)dst_page * data_elems,
                    d_pool_k_fp8 + (size_t)src_page * data_elems,
                    data_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_pool_v_fp8 + (size_t)dst_page * data_elems,
                    d_pool_v_fp8 + (size_t)src_page * data_elems,
                    data_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_pool_k_scale + (size_t)dst_page * scale_elems,
                    d_pool_k_scale + (size_t)src_page * scale_elems,
                    scale_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_pool_v_scale + (size_t)dst_page * scale_elems,
                    d_pool_v_scale + (size_t)src_page * scale_elems,
                    scale_bytes, cudaMemcpyDeviceToDevice, stream);
}

/* ============================================================================
 * 18. Fused Ragged Multi-Session Prefill Kernels (M = sum_s seg_len[s], N_seg >= 1)
 *     - Static & Dynamic ShortConvolution across N_seg heterogeneous segments
 *     - Race-free sliding ring commit across M ragged tokens (BF16 / FP8 g128 / FP8 g32)
 *     - SMEM-tiled exact-FP32 FlashAttention across (HKV, max_q_tiles, N_seg)
 *       with 24x KV reuse and 16-token register-shuffle tile softmax (Sliding & Full)
 * ============================================================================ */

/* 18A. Ragged Static & Dynamic ShortConvolution (exact causal conv + state update) */
__global__ void __launch_bounds__(64) k_static_sconv_ragged(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ state_pool,
    uint32_t state_stride,
    uint32_t state_offset,
    const uint32_t* __restrict__ seg_slot,
    const uint32_t* __restrict__ seg_start_m,
    const uint32_t* __restrict__ seg_len,
    __nv_bfloat16* __restrict__ out,
    uint32_t N_seg, uint32_t C)
{
    const uint32_t s = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= N_seg || c >= C) return;

    const uint32_t len = seg_len[s];
    if (len == 0u) return;

    const uint32_t slot    = seg_slot ? seg_slot[s] : 0u;
    const uint32_t start_m = seg_start_m[s];
    float* st              = state_pool + (size_t)slot * state_stride + state_offset;

    const float4 wv = *(const float4*)(w + c * 4u);
    float s0 = st[0u * C + c];
    float s1 = st[1u * C + c];
    float s2 = st[2u * C + c];

    for (uint32_t t = 0u; t < len; ++t) {
        const size_t idx = (size_t)(start_m + t) * C + c;
        const float cur  = bf16_to_f32(x[idx]);
        const float conv = fmaf(wv.x, s0, fmaf(wv.y, s1, fmaf(wv.z, s2, wv.w * cur)));
        out[idx] = f32_to_bf16((conv + cur) * INK2_INV_SQRT_5);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    st[0u * C + c] = s0;
    st[1u * C + c] = s1;
    st[2u * C + c] = s2;
}

void launch_static_sconv_ragged(const __nv_bfloat16* d_x,
                                const float* d_w,
                                float* d_state_pool,
                                uint32_t state_stride,
                                uint32_t state_offset,
                                const uint32_t* d_seg_slot,
                                const uint32_t* d_seg_start_m,
                                const uint32_t* d_seg_len,
                                __nv_bfloat16* d_out,
                                uint32_t N_seg, uint32_t C,
                                cudaStream_t stream) {
    if (N_seg == 0u || C == 0u) return;
    dim3 grid((C + 63u) / 64u, N_seg);
    k_static_sconv_ragged<<<grid, 64, 0, stream>>>(
        d_x, d_w, d_state_pool, state_stride, state_offset,
        d_seg_slot, d_seg_start_m, d_seg_len, d_out, N_seg, C);
}

__global__ void __launch_bounds__(64) k_dynamic_sconv_ragged(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ dyn_w,
    const __nv_bfloat16* __restrict__ stat_w,
    float* __restrict__ state_pool,
    uint32_t state_stride,
    uint32_t state_offset,
    const uint32_t* __restrict__ seg_slot,
    const uint32_t* __restrict__ seg_start_m,
    const uint32_t* __restrict__ seg_len,
    __nv_bfloat16* __restrict__ out,
    uint32_t N_seg)
{
    const uint32_t s = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= N_seg || c >= INK2_KV_DIM) return;

    const uint32_t len = seg_len[s];
    if (len == 0u) return;

    const uint32_t h       = c >> 7;
    const uint32_t slot    = seg_slot ? seg_slot[s] : 0u;
    const uint32_t start_m = seg_start_m[s];
    float* st              = state_pool + (size_t)slot * state_stride + state_offset;

    const float sw0 = bf16_to_f32(stat_w[0u * INK2_KV_DIM + c]);
    const float sw1 = bf16_to_f32(stat_w[1u * INK2_KV_DIM + c]);
    const float sw2 = bf16_to_f32(stat_w[2u * INK2_KV_DIM + c]);
    const float sw3 = bf16_to_f32(stat_w[3u * INK2_KV_DIM + c]);

    float s0 = st[0u * INK2_KV_DIM + c];
    float s1 = st[1u * INK2_KV_DIM + c];
    float s2 = st[2u * INK2_KV_DIM + c];

    for (uint32_t t = 0u; t < len; ++t) {
        const uint32_t m = start_m + t;
        const size_t idx = (size_t)m * INK2_KV_DIM + c;
        const float cur  = bf16_to_f32(x[idx]);
        const float4 dw  = *(const float4*)(dyn_w + ((size_t)m * INK2_HKV + h) * 4u);
        const float conv = fmaf(sw0 + dw.x, cur,
                           fmaf(sw1 + dw.y, s2,
                           fmaf(sw2 + dw.z, s1, (sw3 + dw.w) * s0)));
        out[idx] = f32_to_bf16((conv + cur) * INK2_INV_3);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    st[0u * INK2_KV_DIM + c] = s0;
    st[1u * INK2_KV_DIM + c] = s1;
    st[2u * INK2_KV_DIM + c] = s2;
}

void launch_dynamic_sconv_ragged(const __nv_bfloat16* d_x,
                                 const float* d_dyn_w,
                                 const __nv_bfloat16* d_stat_w,
                                 float* d_state_pool,
                                 uint32_t state_stride,
                                 uint32_t state_offset,
                                 const uint32_t* d_seg_slot,
                                 const uint32_t* d_seg_start_m,
                                 const uint32_t* d_seg_len,
                                 __nv_bfloat16* d_out,
                                 uint32_t N_seg,
                                 cudaStream_t stream) {
    if (N_seg == 0u) return;
    dim3 grid(INK2_KV_DIM / 64u, N_seg);
    k_dynamic_sconv_ragged<<<grid, 64, 0, stream>>>(
        d_x, d_dyn_w, d_stat_w, d_state_pool, state_stride, state_offset,
        d_seg_slot, d_seg_start_m, d_seg_len, d_out, N_seg);
}

void launch_sconv_ragged(const __nv_bfloat16* d_x,
                         const float* d_static_w,
                         const float* d_dyn_w,
                         const __nv_bfloat16* d_dyn_stat_w,
                         float* d_state_pool,
                         uint32_t state_stride,
                         uint32_t state_offset,
                         const uint32_t* d_seg_slot,
                         const uint32_t* d_seg_start_m,
                         const uint32_t* d_seg_len,
                         __nv_bfloat16* d_out,
                         uint32_t N_seg, uint32_t C,
                         cudaStream_t stream) {
    if (d_dyn_w != nullptr) {
        launch_dynamic_sconv_ragged(
            d_x, d_dyn_w, d_dyn_stat_w, d_state_pool, state_stride, state_offset,
            d_seg_slot, d_seg_start_m, d_seg_len, d_out, N_seg, stream);
    } else {
        launch_static_sconv_ragged(
            d_x, d_static_w, d_state_pool, state_stride, state_offset,
            d_seg_slot, d_seg_start_m, d_seg_len, d_out, N_seg, C, stream);
    }
}

/* 18B. Race-Free Ragged Sliding Ring Commit (BF16, FP8 g128, FP8 g32) */
__global__ void __launch_bounds__(128) k_kv_ring_commit_sliding_ragged(
    const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ v_norm,
    __nv_bfloat16* __restrict__ ring_k,
    __nv_bfloat16* __restrict__ ring_v,
    uint32_t swa_idx,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    const uint32_t* __restrict__ tok_seg,
    const uint32_t* __restrict__ tok_local_idx,
    const uint32_t* __restrict__ seg_len,
    uint32_t M)
{
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || c >= (INK2_KV_DIM / 8u)) return;

    if (tok_seg != nullptr && tok_local_idx != nullptr && seg_len != nullptr) {
        const uint32_t s = tok_seg[m];
        if (tok_local_idx[m] + INK2_SWA_WINDOW < seg_len[s]) return;
    }

    const uint32_t slot = slot_ids ? slot_ids[m] : 0u;
    const uint32_t rt   = pos[m] & (INK2_SWA_WINDOW - 1u);

    const size_t src_off   = (size_t)m * (INK2_KV_DIM / 8u) + c;
    const size_t ring_base = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;
    const size_t dst_off   = (ring_base + rt) * (INK2_KV_DIM / 8u) + c;
    ((uint4*)ring_k)[dst_off] = ((const uint4*)k_norm)[src_off];
    ((uint4*)ring_v)[dst_off] = ((const uint4*)v_norm)[src_off];
}

void launch_kv_ring_commit_sliding_ragged(const __nv_bfloat16* d_k_norm,
                                          const __nv_bfloat16* d_v_norm,
                                          __nv_bfloat16* d_ring_k,
                                          __nv_bfloat16* d_ring_v,
                                          uint32_t swa_idx,
                                          const uint32_t* d_slot_ids,
                                          const uint32_t* d_pos,
                                          const uint32_t* d_tok_seg,
                                          const uint32_t* d_tok_local_idx,
                                          const uint32_t* d_seg_len,
                                          uint32_t M,
                                          cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(1u, M);
    k_kv_ring_commit_sliding_ragged<<<grid, INK2_KV_DIM / 8u, 0, stream>>>(
        d_k_norm, d_v_norm, d_ring_k, d_ring_v, swa_idx,
        d_slot_ids, d_pos, d_tok_seg, d_tok_local_idx, d_seg_len, M);
}

__global__ void __launch_bounds__(32) k_kv_ring_commit_sliding_ragged_fp8(
    const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ v_norm,
    __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    float* __restrict__ ring_k_scale,
    float* __restrict__ ring_v_scale,
    uint32_t swa_idx,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    const uint32_t* __restrict__ tok_seg,
    const uint32_t* __restrict__ tok_local_idx,
    const uint32_t* __restrict__ seg_len,
    uint32_t M)
{
    const uint32_t m    = blockIdx.y;
    const uint32_t h    = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    if (tok_seg != nullptr && tok_local_idx != nullptr && seg_len != nullptr) {
        const uint32_t s = tok_seg[m];
        if (tok_local_idx[m] + INK2_SWA_WINDOW < seg_len[s]) return;
    }

    const uint32_t slot   = slot_ids ? slot_ids[m] : 0u;
    const uint32_t rt     = pos[m] & (INK2_SWA_WINDOW - 1u);
    const size_t src_off  = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = ((((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + rt)
                             * INK2_HKV) + h;
    const size_t dst_off  = head_idx * INK2_D + lane * 4u;

    const float4 kn = load_bf16x4_f32(k_norm + src_off);
    const float k_amax  = warp_max(fmaxf(fmaxf(fabsf(kn.x), fabsf(kn.y)), fmaxf(fabsf(kn.z), fabsf(kn.w))));
    const float k_scale = fmaxf(k_amax, 1.0e-6f) * (1.0f / 448.0f);
    const float k_inv   = 1.0f / k_scale;
    *(uint32_t*)(ring_k_fp8 + dst_off) = pack_fp8x4_sat(
        make_float4(kn.x * k_inv, kn.y * k_inv, kn.z * k_inv, kn.w * k_inv));
    if (lane == 0u) ring_k_scale[head_idx] = k_scale;

    const float4 vn = load_bf16x4_f32(v_norm + src_off);
    const float v_amax  = warp_max(fmaxf(fmaxf(fabsf(vn.x), fabsf(vn.y)), fmaxf(fabsf(vn.z), fabsf(vn.w))));
    const float v_scale = fmaxf(v_amax, 1.0e-6f) * (1.0f / 448.0f);
    const float v_inv   = 1.0f / v_scale;
    *(uint32_t*)(ring_v_fp8 + dst_off) = pack_fp8x4_sat(
        make_float4(vn.x * v_inv, vn.y * v_inv, vn.z * v_inv, vn.w * v_inv));
    if (lane == 0u) ring_v_scale[head_idx] = v_scale;
}

void launch_kv_ring_commit_sliding_ragged_fp8(const __nv_bfloat16* d_k_norm,
                                              const __nv_bfloat16* d_v_norm,
                                              __nv_fp8_e4m3* d_ring_k_fp8,
                                              __nv_fp8_e4m3* d_ring_v_fp8,
                                              float* d_ring_k_scale,
                                              float* d_ring_v_scale,
                                              uint32_t swa_idx,
                                              const uint32_t* d_slot_ids,
                                              const uint32_t* d_pos,
                                              const uint32_t* d_tok_seg,
                                              const uint32_t* d_tok_local_idx,
                                              const uint32_t* d_seg_len,
                                              uint32_t M,
                                              cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_ring_commit_sliding_ragged_fp8<<<grid, 32, 0, stream>>>(
        d_k_norm, d_v_norm, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        swa_idx, d_slot_ids, d_pos, d_tok_seg, d_tok_local_idx, d_seg_len, M);
}

__global__ void __launch_bounds__(32) k_kv_ring_commit_sliding_ragged_fp8_g32(
    const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ v_norm,
    __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    __half* __restrict__ ring_k_scale,
    __half* __restrict__ ring_v_scale,
    uint32_t swa_idx,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos,
    const uint32_t* __restrict__ tok_seg,
    const uint32_t* __restrict__ tok_local_idx,
    const uint32_t* __restrict__ seg_len,
    uint32_t M)
{
    const uint32_t m    = blockIdx.y;
    const uint32_t h    = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    if (tok_seg != nullptr && tok_local_idx != nullptr && seg_len != nullptr) {
        const uint32_t s = tok_seg[m];
        if (tok_local_idx[m] + INK2_SWA_WINDOW < seg_len[s]) return;
    }

    const uint32_t slot   = slot_ids ? slot_ids[m] : 0u;
    const uint32_t rt     = pos[m] & (INK2_SWA_WINDOW - 1u);
    const size_t src_off  = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = ((((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + rt)
                             * INK2_HKV) + h;

    quant_store_fp8_g32_warp(load_bf16x4_f32(k_norm + src_off), ring_k_fp8, ring_k_scale, head_idx, lane);
    quant_store_fp8_g32_warp(load_bf16x4_f32(v_norm + src_off), ring_v_fp8, ring_v_scale, head_idx, lane);
}

void launch_kv_ring_commit_sliding_ragged_fp8_g32(const __nv_bfloat16* d_k_norm,
                                                  const __nv_bfloat16* d_v_norm,
                                                  __nv_fp8_e4m3* d_ring_k_fp8,
                                                  __nv_fp8_e4m3* d_ring_v_fp8,
                                                  __half* d_ring_k_scale,
                                                  __half* d_ring_v_scale,
                                                  uint32_t swa_idx,
                                                  const uint32_t* d_slot_ids,
                                                  const uint32_t* d_pos,
                                                  const uint32_t* d_tok_seg,
                                                  const uint32_t* d_tok_local_idx,
                                                  const uint32_t* d_seg_len,
                                                  uint32_t M,
                                                  cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_ring_commit_sliding_ragged_fp8_g32<<<grid, 32, 0, stream>>>(
        d_k_norm, d_v_norm, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        swa_idx, d_slot_ids, d_pos, d_tok_seg, d_tok_local_idx, d_seg_len, M);
}

/* 18C. Fused Ragged Sliding-Window Prefill Attention (BF16, FP8 g128, FP8 g32)
 *      Grid: (INK2_HKV, max_q_tiles, N_seg), 192 threads = 12 half-warps (24x KV reuse!) */
__global__ void __launch_bounds__(192) k_attn_sliding_ragged_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ ring_k,
    const __nv_bfloat16* __restrict__ ring_v,
    const __nv_bfloat16* __restrict__ chunk_k,
    const __nv_bfloat16* __restrict__ chunk_v,
    uint32_t swa_idx,
    const uint32_t* __restrict__ seg_slot,
    const uint32_t* __restrict__ seg_start_m,
    const uint32_t* __restrict__ seg_len,
    const uint32_t* __restrict__ seg_start_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t N_seg)
{
    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];

    const uint32_t kvh    = blockIdx.x;
    const uint32_t q_tile = blockIdx.y;
    const uint32_t s      = blockIdx.z;
    if (s >= N_seg || kvh >= INK2_HKV) return;

    const uint32_t slen   = seg_len[s];
    const uint32_t l_base = q_tile * 8u;
    if (l_base >= slen) return;

    const uint32_t slot      = seg_slot ? seg_slot[s] : 0u;
    const uint32_t start_m   = seg_start_m[s];
    const uint32_t start_pos = seg_start_pos[s];

    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;
    const uint32_t hlane    = tid & 15u;
    const uint32_t hmask    = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
    const uint32_t hbase    = tid & 16u;
    const uint32_t gqa_off  = hw % 3u;
    const uint32_t pair_idx = hw / 3u;
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    const uint32_t l0     = l_base + pair_idx * 2u;
    const uint32_t l1     = l0 + 1u;
    const bool valid0     = (l0 < slen);
    const bool valid1     = (l1 < slen);
    const uint32_t m0     = start_m + l0;
    const uint32_t m1     = start_m + l1;
    const uint32_t qpos0  = start_pos + l0;
    const uint32_t qpos1  = start_pos + l1;

    const uint4 q0_raw = valid0 ? *(const uint4*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1_raw = valid1 ? *(const uint4*)(q + ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);

    const __nv_bfloat16* relp0 = valid0 ? (rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
    const __nv_bfloat16* relp1 = valid1 ? (rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;

    float m_max0 = valid0 ? sinks[(size_t)m0 * INK2_HQ + h] : 0.0f;
    float l_sum0 = 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = valid1 ? sinks[(size_t)m1 * INK2_HQ + h] : 0.0f;
    float l_sum1 = 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const uint32_t l_end     = (l_base + 7u < slen) ? (l_base + 7u) : (slen - 1u);
    const uint32_t q_min_pos = start_pos + l_base;
    const uint32_t k_lo      = (q_min_pos + 1u > INK2_SWA_WINDOW) ? (q_min_pos + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = start_pos + l_end;
    const size_t ring_base   = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    for (uint32_t k_base = k_lo; k_base <= k_hi; k_base += 16u) {
        const uint32_t r_lim = (k_base + 15u <= k_hi) ? 16u : (k_hi - k_base + 1u);

        for (uint32_t idx = tid; idx < 256u; idx += 192u) {
            const uint32_t r  = idx >> 4;
            const uint32_t c  = idx & 15u;
            const uint32_t kp = k_base + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (r < r_lim) {
                if (kp < start_pos) {
                    const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
                    const size_t off  = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + c * 8u;
                    kv = *(const uint4*)(ring_k + off);
                    vv = *(const uint4*)(ring_v + off);
                } else {
                    const uint32_t cm = start_m + (kp - start_pos);
                    const size_t off  = ((size_t)cm * INK2_HKV + kvh) * INK2_D + c * 8u;
                    kv = *(const uint4*)(chunk_k + off);
                    vv = *(const uint4*)(chunk_v + off);
                }
            }
            s_k[r][c] = kv;
            s_v[r][c] = vv;
        }
        __syncthreads();

        float my_s0 = -FLT_MAX;
        float my_s1 = -FLT_MAX;
        #pragma unroll 1
        for (uint32_t r = 0u; r < r_lim; ++r) {
            const uint32_t kp = k_base + r;
            const uint4 kv    = s_k[r][hlane];
            if (valid0 && kp <= qpos0) {
                const uint32_t dist = qpos0 - kp;
                if (dist < INK2_SWA_WINDOW) {
                    const float sc = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q0_raw)),
                                          INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                    if (hlane == r) my_s0 = sc;
                }
            }
            if (valid1 && kp <= qpos1) {
                const uint32_t dist = qpos1 - kp;
                if (dist < INK2_SWA_WINDOW) {
                    const float sc = fmaf(halfwarp_sum(bf16_oct_dot_u4(kv, q1_raw)),
                                          INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                    if (hlane == r) my_s1 = sc;
                }
            }
        }

        const float tm0 = halfwarp_max(my_s0);
        const float tm1 = halfwarp_max(my_s1);
        float my_p0 = 0.0f, my_p1 = 0.0f;
        const bool any0 = (tm0 > -1.0e30f);
        const bool any1 = (tm1 > -1.0e30f);
        if (any0) {
            const float nm = fmaxf(m_max0, tm0);
            const float al = expf(m_max0 - nm);
            my_p0 = (my_s0 > -1.0e30f) ? expf(my_s0 - nm) : 0.0f;
            l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
            a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
            a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
            m_max0 = nm;
        }
        if (any1) {
            const float nm = fmaxf(m_max1, tm1);
            const float al = expf(m_max1 - nm);
            my_p1 = (my_s1 > -1.0e30f) ? expf(my_s1 - nm) : 0.0f;
            l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
            a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
            a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
            m_max1 = nm;
        }
        if (any0 || any1) {
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const float p0 = __shfl_sync(hmask, my_p0, (int)(hbase + r));
                const float p1 = __shfl_sync(hmask, my_p1, (int)(hbase + r));
                const uint4 vv = s_v[r][hlane];
                const float v0 = bf16x2_lo_f32(vv.x), v1 = bf16x2_hi_f32(vv.x);
                const float v2 = bf16x2_lo_f32(vv.y), v3 = bf16x2_hi_f32(vv.y);
                const float v4 = bf16x2_lo_f32(vv.z), v5 = bf16x2_hi_f32(vv.z);
                const float v6 = bf16x2_lo_f32(vv.w), v7 = bf16x2_hi_f32(vv.w);
                a0_0 = fmaf(p0, v0, a0_0); a0_1 = fmaf(p0, v1, a0_1);
                a0_2 = fmaf(p0, v2, a0_2); a0_3 = fmaf(p0, v3, a0_3);
                a0_4 = fmaf(p0, v4, a0_4); a0_5 = fmaf(p0, v5, a0_5);
                a0_6 = fmaf(p0, v6, a0_6); a0_7 = fmaf(p0, v7, a0_7);
                a1_0 = fmaf(p1, v0, a1_0); a1_1 = fmaf(p1, v1, a1_1);
                a1_2 = fmaf(p1, v2, a1_2); a1_3 = fmaf(p1, v3, a1_3);
                a1_4 = fmaf(p1, v4, a1_4); a1_5 = fmaf(p1, v5, a1_5);
                a1_6 = fmaf(p1, v6, a1_6); a1_7 = fmaf(p1, v7, a1_7);
            }
        }
        __syncthreads();
    }

    if (valid0) {
        const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum0;
        float4 ga, gb;
        load_bf16x8_f32(gate + q0_off, ga, gb);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l) * dev_sigmoid(ga.x), (a0_1 * inv_l) * dev_sigmoid(ga.y),
                        (a0_2 * inv_l) * dev_sigmoid(ga.z), (a0_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a0_4 * inv_l) * dev_sigmoid(gb.x), (a0_5 * inv_l) * dev_sigmoid(gb.y),
                        (a0_6 * inv_l) * dev_sigmoid(gb.z), (a0_7 * inv_l) * dev_sigmoid(gb.w)));
    }
    if (valid1) {
        const size_t q1_off = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum1;
        float4 ga, gb;
        load_bf16x8_f32(gate + q1_off, ga, gb);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l) * dev_sigmoid(ga.x), (a1_1 * inv_l) * dev_sigmoid(ga.y),
                        (a1_2 * inv_l) * dev_sigmoid(ga.z), (a1_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a1_4 * inv_l) * dev_sigmoid(gb.x), (a1_5 * inv_l) * dev_sigmoid(gb.y),
                        (a1_6 * inv_l) * dev_sigmoid(gb.z), (a1_7 * inv_l) * dev_sigmoid(gb.w)));
    }
}

void launch_attn_sliding_ragged(const __nv_bfloat16* d_q,
                                const __nv_bfloat16* d_ring_k,
                                const __nv_bfloat16* d_ring_v,
                                const __nv_bfloat16* d_chunk_k,
                                const __nv_bfloat16* d_chunk_v,
                                uint32_t swa_idx,
                                const uint32_t* d_seg_slot,
                                const uint32_t* d_seg_start_m,
                                const uint32_t* d_seg_len,
                                const uint32_t* d_seg_start_pos,
                                const __nv_bfloat16* d_rel_logits,
                                const float* d_sinks,
                                const __nv_bfloat16* d_gate,
                                __nv_bfloat16* d_out,
                                uint32_t N_seg,
                                uint32_t max_seg_len,
                                cudaStream_t stream) {
    if (N_seg == 0u || max_seg_len == 0u) return;
    if (max_seg_len >= 16u) {
        dispatch_attn_sliding_prefill_tc<INK2_SWA_KV_BF16, true>(
            d_q, d_ring_k, d_ring_v, nullptr, nullptr,
            d_chunk_k, d_chunk_v, swa_idx, N_seg, 0u,
            d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
            d_rel_logits, d_sinks, d_gate, d_out, 0u, max_seg_len, stream);
    } else {
        dim3 grid(INK2_HKV, (max_seg_len + 7u) / 8u, N_seg);
        k_attn_sliding_ragged_bf16<<<grid, 192, 0, stream>>>(
            d_q, d_ring_k, d_ring_v, d_chunk_k, d_chunk_v, swa_idx,
            d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
            d_rel_logits, d_sinks, d_gate, d_out, N_seg);
    }
}

template <bool G32, typename ScaleT>
__global__ void __launch_bounds__(192) k_attn_sliding_ragged_fp8_t(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    const __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    const ScaleT* __restrict__ ring_k_scale,
    const ScaleT* __restrict__ ring_v_scale,
    const __nv_bfloat16* __restrict__ chunk_k,
    const __nv_bfloat16* __restrict__ chunk_v,
    uint32_t swa_idx,
    const uint32_t* __restrict__ seg_slot,
    const uint32_t* __restrict__ seg_start_m,
    const uint32_t* __restrict__ seg_len,
    const uint32_t* __restrict__ seg_start_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t N_seg)
{
    constexpr uint32_t SC_COLS = G32 ? 4u : 1u;
    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];
    __shared__ float s_ks[16][SC_COLS];
    __shared__ float s_vs[16][SC_COLS];

    const uint32_t kvh    = blockIdx.x;
    const uint32_t q_tile = blockIdx.y;
    const uint32_t s      = blockIdx.z;
    if (s >= N_seg || kvh >= INK2_HKV) return;

    const uint32_t slen   = seg_len[s];
    const uint32_t l_base = q_tile * 8u;
    if (l_base >= slen) return;

    const uint32_t slot      = seg_slot ? seg_slot[s] : 0u;
    const uint32_t start_m   = seg_start_m[s];
    const uint32_t start_pos = seg_start_pos[s];

    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;
    const uint32_t hlane    = tid & 15u;
    const uint32_t sc_idx   = G32 ? (hlane >> 2) : 0u;
    const uint32_t hmask    = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
    const uint32_t hbase    = tid & 16u;
    const uint32_t gqa_off  = hw % 3u;
    const uint32_t pair_idx = hw / 3u;
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    const uint32_t l0     = l_base + pair_idx * 2u;
    const uint32_t l1     = l0 + 1u;
    const bool valid0     = (l0 < slen);
    const bool valid1     = (l1 < slen);
    const uint32_t m0     = start_m + l0;
    const uint32_t m1     = start_m + l1;
    const uint32_t qpos0  = start_pos + l0;
    const uint32_t qpos1  = start_pos + l1;

    const uint4 q0_raw = valid0 ? *(const uint4*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1_raw = valid1 ? *(const uint4*)(q + ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);

    const __nv_bfloat16* relp0 = valid0 ? (rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
    const __nv_bfloat16* relp1 = valid1 ? (rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;

    float m_max0 = valid0 ? sinks[(size_t)m0 * INK2_HQ + h] : 0.0f;
    float l_sum0 = 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = valid1 ? sinks[(size_t)m1 * INK2_HQ + h] : 0.0f;
    float l_sum1 = 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const uint32_t l_end     = (l_base + 7u < slen) ? (l_base + 7u) : (slen - 1u);
    const uint32_t q_min_pos = start_pos + l_base;
    const uint32_t k_lo      = (q_min_pos + 1u > INK2_SWA_WINDOW) ? (q_min_pos + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = start_pos + l_end;
    const size_t ring_base   = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    for (uint32_t k_base = k_lo; k_base <= k_hi; k_base += 16u) {
        const uint32_t r_lim = (k_base + 15u <= k_hi) ? 16u : (k_hi - k_base + 1u);
        const bool all_past  = (k_base + r_lim <= start_pos);

        if (all_past) {
            if (tid < 128u) {
                const uint32_t r  = tid >> 3;
                const uint32_t c  = tid & 7u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (r < r_lim) {
                    const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                    const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                    const size_t off      = head_idx * INK2_D + c * 16u;
                    kv = *(const uint4*)(ring_k_fp8 + off);
                    vv = *(const uint4*)(ring_v_fp8 + off);
                    if (c == 0u) {
                        if constexpr (G32) {
                            load_half4_to_f32(ring_k_scale + head_idx * 4u, s_ks[r]);
                            load_half4_to_f32(ring_v_scale + head_idx * 4u, s_vs[r]);
                        } else {
                            s_ks[r][0] = ring_k_scale[head_idx];
                            s_vs[r][0] = ring_v_scale[head_idx];
                        }
                    }
                } else if (c < SC_COLS) {
                    s_ks[r][c] = 0.0f;
                    s_vs[r][c] = 0.0f;
                }
                s_k[r][c] = kv;
                s_v[r][c] = vv;
            }
            __syncthreads();

            float my_s0 = -FLT_MAX;
            float my_s1 = -FLT_MAX;
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const uint32_t kp = k_base + r;
                const uint2 kv8   = ((const uint2*)s_k[r])[hlane];
                const float ks    = s_ks[r][sc_idx];
                if (valid0 && kp <= qpos0) {
                    const uint32_t dist = qpos0 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float qk = G32 ? halfwarp_sum(fp8_oct_dot_u4(kv8, q0_raw) * ks)
                                             : (halfwarp_sum(fp8_oct_dot_u4(kv8, q0_raw)) * ks);
                        const float sc = fmaf(qk, INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                        if (hlane == r) my_s0 = sc;
                    }
                }
                if (valid1 && kp <= qpos1) {
                    const uint32_t dist = qpos1 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float qk = G32 ? halfwarp_sum(fp8_oct_dot_u4(kv8, q1_raw) * ks)
                                             : (halfwarp_sum(fp8_oct_dot_u4(kv8, q1_raw)) * ks);
                        const float sc = fmaf(qk, INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                        if (hlane == r) my_s1 = sc;
                    }
                }
            }

            const float tm0 = halfwarp_max(my_s0);
            const float tm1 = halfwarp_max(my_s1);
            float my_p0 = 0.0f, my_p1 = 0.0f;
            const bool any0 = (tm0 > -1.0e30f);
            const bool any1 = (tm1 > -1.0e30f);
            if (any0) {
                const float nm = fmaxf(m_max0, tm0);
                const float al = expf(m_max0 - nm);
                my_p0 = (my_s0 > -1.0e30f) ? expf(my_s0 - nm) : 0.0f;
                l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
                a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
                a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
                m_max0 = nm;
            }
            if (any1) {
                const float nm = fmaxf(m_max1, tm1);
                const float al = expf(m_max1 - nm);
                my_p1 = (my_s1 > -1.0e30f) ? expf(my_s1 - nm) : 0.0f;
                l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
                a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
                a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
                m_max1 = nm;
            }
            if (any0 || any1) {
                #pragma unroll 1
                for (uint32_t r = 0u; r < r_lim; ++r) {
                    const float vs  = s_vs[r][sc_idx];
                    const float pv0 = __shfl_sync(hmask, my_p0, (int)(hbase + r)) * vs;
                    const float pv1 = __shfl_sync(hmask, my_p1, (int)(hbase + r)) * vs;
                    const uint2 vv8 = ((const uint2*)s_v[r])[hlane];
                    const float4 vl = e4m3x4_to_f32x4_fast(vv8.x);
                    const float4 vh = e4m3x4_to_f32x4_fast(vv8.y);
                    a0_0 = fmaf(pv0, vl.x, a0_0); a0_1 = fmaf(pv0, vl.y, a0_1);
                    a0_2 = fmaf(pv0, vl.z, a0_2); a0_3 = fmaf(pv0, vl.w, a0_3);
                    a0_4 = fmaf(pv0, vh.x, a0_4); a0_5 = fmaf(pv0, vh.y, a0_5);
                    a0_6 = fmaf(pv0, vh.z, a0_6); a0_7 = fmaf(pv0, vh.w, a0_7);
                    a1_0 = fmaf(pv1, vl.x, a1_0); a1_1 = fmaf(pv1, vl.y, a1_1);
                    a1_2 = fmaf(pv1, vl.z, a1_2); a1_3 = fmaf(pv1, vl.w, a1_3);
                    a1_4 = fmaf(pv1, vh.x, a1_4); a1_5 = fmaf(pv1, vh.y, a1_5);
                    a1_6 = fmaf(pv1, vh.z, a1_6); a1_7 = fmaf(pv1, vh.w, a1_7);
                }
            }
            __syncthreads();
        } else {
            for (uint32_t idx = tid; idx < 256u; idx += 192u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c  = idx & 15u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (r < r_lim) {
                    if (kp < start_pos) {
                        const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                        const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                        const size_t off      = head_idx * INK2_D + c * 8u;
                        kv = e4m3x8_to_bf16x8_fast(*(const uint2*)(ring_k_fp8 + off));
                        vv = e4m3x8_to_bf16x8_fast(*(const uint2*)(ring_v_fp8 + off));
                        if (c == 0u) {
                            if constexpr (G32) {
                                load_half4_to_f32(ring_k_scale + head_idx * 4u, s_ks[r]);
                                load_half4_to_f32(ring_v_scale + head_idx * 4u, s_vs[r]);
                            } else {
                                s_ks[r][0] = ring_k_scale[head_idx];
                                s_vs[r][0] = ring_v_scale[head_idx];
                            }
                        }
                    } else {
                        const uint32_t cm = start_m + (kp - start_pos);
                        const size_t off  = ((size_t)cm * INK2_HKV + kvh) * INK2_D + c * 8u;
                        kv = *(const uint4*)(chunk_k + off);
                        vv = *(const uint4*)(chunk_v + off);
                        if (c < SC_COLS) {
                            s_ks[r][c] = 1.0f;
                            s_vs[r][c] = 1.0f;
                        }
                    }
                } else if (c < SC_COLS) {
                    s_ks[r][c] = 0.0f;
                    s_vs[r][c] = 0.0f;
                }
                s_k[r][c] = kv;
                s_v[r][c] = vv;
            }
            __syncthreads();

            float my_s0 = -FLT_MAX;
            float my_s1 = -FLT_MAX;
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const uint32_t kp = k_base + r;
                const uint4 kv    = s_k[r][hlane];
                const float ks    = s_ks[r][sc_idx];
                if (valid0 && kp <= qpos0) {
                    const uint32_t dist = qpos0 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float qk = G32 ? halfwarp_sum(bf16_oct_dot_u4(kv, q0_raw) * ks)
                                             : (halfwarp_sum(bf16_oct_dot_u4(kv, q0_raw)) * ks);
                        const float sc = fmaf(qk, INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                        if (hlane == r) my_s0 = sc;
                    }
                }
                if (valid1 && kp <= qpos1) {
                    const uint32_t dist = qpos1 - kp;
                    if (dist < INK2_SWA_WINDOW) {
                        const float qk = G32 ? halfwarp_sum(bf16_oct_dot_u4(kv, q1_raw) * ks)
                                             : (halfwarp_sum(bf16_oct_dot_u4(kv, q1_raw)) * ks);
                        const float sc = fmaf(qk, INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                        if (hlane == r) my_s1 = sc;
                    }
                }
            }

            const float tm0 = halfwarp_max(my_s0);
            const float tm1 = halfwarp_max(my_s1);
            float my_p0 = 0.0f, my_p1 = 0.0f;
            const bool any0 = (tm0 > -1.0e30f);
            const bool any1 = (tm1 > -1.0e30f);
            if (any0) {
                const float nm = fmaxf(m_max0, tm0);
                const float al = expf(m_max0 - nm);
                my_p0 = (my_s0 > -1.0e30f) ? expf(my_s0 - nm) : 0.0f;
                l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
                a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
                a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
                m_max0 = nm;
            }
            if (any1) {
                const float nm = fmaxf(m_max1, tm1);
                const float al = expf(m_max1 - nm);
                my_p1 = (my_s1 > -1.0e30f) ? expf(my_s1 - nm) : 0.0f;
                l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
                a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
                a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
                m_max1 = nm;
            }
            if (any0 || any1) {
                #pragma unroll 1
                for (uint32_t r = 0u; r < r_lim; ++r) {
                    const float vs  = s_vs[r][sc_idx];
                    const float pv0 = __shfl_sync(hmask, my_p0, (int)(hbase + r)) * vs;
                    const float pv1 = __shfl_sync(hmask, my_p1, (int)(hbase + r)) * vs;
                    const uint4 vv  = s_v[r][hlane];
                    const float v0 = bf16x2_lo_f32(vv.x), v1 = bf16x2_hi_f32(vv.x);
                    const float v2 = bf16x2_lo_f32(vv.y), v3 = bf16x2_hi_f32(vv.y);
                    const float v4 = bf16x2_lo_f32(vv.z), v5 = bf16x2_hi_f32(vv.z);
                    const float v6 = bf16x2_lo_f32(vv.w), v7 = bf16x2_hi_f32(vv.w);
                    a0_0 = fmaf(pv0, v0, a0_0); a0_1 = fmaf(pv0, v1, a0_1);
                    a0_2 = fmaf(pv0, v2, a0_2); a0_3 = fmaf(pv0, v3, a0_3);
                    a0_4 = fmaf(pv0, v4, a0_4); a0_5 = fmaf(pv0, v5, a0_5);
                    a0_6 = fmaf(pv0, v6, a0_6); a0_7 = fmaf(pv0, v7, a0_7);
                    a1_0 = fmaf(pv1, v0, a1_0); a1_1 = fmaf(pv1, v1, a1_1);
                    a1_2 = fmaf(pv1, v2, a1_2); a1_3 = fmaf(pv1, v3, a1_3);
                    a1_4 = fmaf(pv1, v4, a1_4); a1_5 = fmaf(pv1, v5, a1_5);
                    a1_6 = fmaf(pv1, v6, a1_6); a1_7 = fmaf(pv1, v7, a1_7);
                }
            }
            __syncthreads();
        }
    }

    if (valid0) {
        const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum0;
        float4 ga, gb;
        load_bf16x8_f32(gate + q0_off, ga, gb);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l) * dev_sigmoid(ga.x), (a0_1 * inv_l) * dev_sigmoid(ga.y),
                        (a0_2 * inv_l) * dev_sigmoid(ga.z), (a0_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a0_4 * inv_l) * dev_sigmoid(gb.x), (a0_5 * inv_l) * dev_sigmoid(gb.y),
                        (a0_6 * inv_l) * dev_sigmoid(gb.z), (a0_7 * inv_l) * dev_sigmoid(gb.w)));
    }
    if (valid1) {
        const size_t q1_off = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum1;
        float4 ga, gb;
        load_bf16x8_f32(gate + q1_off, ga, gb);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l) * dev_sigmoid(ga.x), (a1_1 * inv_l) * dev_sigmoid(ga.y),
                        (a1_2 * inv_l) * dev_sigmoid(ga.z), (a1_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a1_4 * inv_l) * dev_sigmoid(gb.x), (a1_5 * inv_l) * dev_sigmoid(gb.y),
                        (a1_6 * inv_l) * dev_sigmoid(gb.z), (a1_7 * inv_l) * dev_sigmoid(gb.w)));
    }
}

void launch_attn_sliding_ragged_fp8(const __nv_bfloat16* d_q,
                                    const __nv_fp8_e4m3* d_ring_k_fp8,
                                    const __nv_fp8_e4m3* d_ring_v_fp8,
                                    const float* d_ring_k_scale,
                                    const float* d_ring_v_scale,
                                    const __nv_bfloat16* d_chunk_k,
                                    const __nv_bfloat16* d_chunk_v,
                                    uint32_t swa_idx,
                                    const uint32_t* d_seg_slot,
                                    const uint32_t* d_seg_start_m,
                                    const uint32_t* d_seg_len,
                                    const uint32_t* d_seg_start_pos,
                                    const __nv_bfloat16* d_rel_logits,
                                    const float* d_sinks,
                                    const __nv_bfloat16* d_gate,
                                    __nv_bfloat16* d_out,
                                    uint32_t N_seg,
                                    uint32_t max_seg_len,
                                    cudaStream_t stream) {
    if (N_seg == 0u || max_seg_len == 0u) return;
    if (max_seg_len >= 16u) {
        dispatch_attn_sliding_prefill_tc<INK2_SWA_KV_FP8_G128, true>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_chunk_k, d_chunk_v, swa_idx, N_seg, 0u,
            d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
            d_rel_logits, d_sinks, d_gate, d_out, 0u, max_seg_len, stream);
    } else {
        dim3 grid(INK2_HKV, (max_seg_len + 7u) / 8u, N_seg);
        k_attn_sliding_ragged_fp8_t<false, float><<<grid, 192, 0, stream>>>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_chunk_k, d_chunk_v, swa_idx,
            d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
            d_rel_logits, d_sinks, d_gate, d_out, N_seg);
    }
}

void launch_attn_sliding_ragged_fp8_g32(const __nv_bfloat16* d_q,
                                        const __nv_fp8_e4m3* d_ring_k_fp8,
                                        const __nv_fp8_e4m3* d_ring_v_fp8,
                                        const __half* d_ring_k_scale,
                                        const __half* d_ring_v_scale,
                                        const __nv_bfloat16* d_chunk_k,
                                        const __nv_bfloat16* d_chunk_v,
                                        uint32_t swa_idx,
                                        const uint32_t* d_seg_slot,
                                        const uint32_t* d_seg_start_m,
                                        const uint32_t* d_seg_len,
                                        const uint32_t* d_seg_start_pos,
                                        const __nv_bfloat16* d_rel_logits,
                                        const float* d_sinks,
                                        const __nv_bfloat16* d_gate,
                                        __nv_bfloat16* d_out,
                                        uint32_t N_seg,
                                        uint32_t max_seg_len,
                                        cudaStream_t stream) {
    if (N_seg == 0u || max_seg_len == 0u) return;
    if (max_seg_len >= 16u) {
        dispatch_attn_sliding_prefill_tc<INK2_SWA_KV_FP8_G32, true>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_chunk_k, d_chunk_v, swa_idx, N_seg, 0u,
            d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
            d_rel_logits, d_sinks, d_gate, d_out, 0u, max_seg_len, stream);
    } else {
        dim3 grid(INK2_HKV, (max_seg_len + 7u) / 8u, N_seg);
        k_attn_sliding_ragged_fp8_t<true, __half><<<grid, 192, 0, stream>>>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_chunk_k, d_chunk_v, swa_idx,
            d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
            d_rel_logits, d_sinks, d_gate, d_out, N_seg);
    }
}

/* 18D. Fused Ragged Full Paged Prefill Attention (SM121 BF16 TC FlashAttention-2 for BF16 & FP8-g32) */
void launch_attn_full_ragged(const __nv_bfloat16* d_q,
                             const __nv_bfloat16* d_pool_k,
                             const __nv_bfloat16* d_pool_v,
                             uint32_t full_idx,
                             const int32_t* d_page_tables,
                             uint32_t max_pages_per_seq,
                             const uint32_t* d_seg_slot,
                             const uint32_t* d_seg_start_m,
                             const uint32_t* d_seg_len,
                             const uint32_t* d_seg_start_pos,
                             const __nv_bfloat16* d_rel_logits,
                             const float* d_sinks,
                             const __nv_bfloat16* d_gate,
                             __nv_bfloat16* d_out,
                             uint32_t N_seg,
                             uint32_t max_seg_len,
                             cudaStream_t stream) {
    if (N_seg == 0u || max_seg_len == 0u) return;
    dispatch_attn_full_prefill_tc<false, true>(
        d_q, d_pool_k, d_pool_v, nullptr, nullptr,
        full_idx, d_page_tables, max_pages_per_seq,
        d_rel_logits, d_sinks, d_gate,
        d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
        d_out, N_seg, max_seg_len, stream);
}

template <bool G32, typename ScaleT>
__global__ void __launch_bounds__(192) k_attn_full_ragged_fp8_t(
    const __nv_bfloat16* __restrict__ q,
    const __nv_fp8_e4m3* __restrict__ pool_k_fp8,
    const __nv_fp8_e4m3* __restrict__ pool_v_fp8,
    const ScaleT* __restrict__ pool_k_scale,
    const ScaleT* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const uint32_t* __restrict__ seg_slot,
    const uint32_t* __restrict__ seg_start_m,
    const uint32_t* __restrict__ seg_len,
    const uint32_t* __restrict__ seg_start_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t N_seg)
{
    constexpr uint32_t SC_COLS = G32 ? 4u : 1u;
    __shared__ uint4 s_k[16][8];
    __shared__ uint4 s_v[16][8];
    __shared__ float s_ks[16][SC_COLS];
    __shared__ float s_vs[16][SC_COLS];

    const uint32_t kvh    = blockIdx.x;
    const uint32_t q_tile = blockIdx.y;
    const uint32_t s      = blockIdx.z;
    if (s >= N_seg || kvh >= INK2_HKV) return;

    const uint32_t slen   = seg_len[s];
    const uint32_t l_base = q_tile * 8u;
    if (l_base >= slen) return;

    const uint32_t slot      = seg_slot ? seg_slot[s] : 0u;
    const uint32_t start_m   = seg_start_m[s];
    const uint32_t start_pos = seg_start_pos[s];

    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;
    const uint32_t hlane    = tid & 15u;
    const uint32_t sc_idx   = G32 ? (hlane >> 2) : 0u;
    const uint32_t hmask    = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
    const uint32_t hbase    = tid & 16u;
    const uint32_t gqa_off  = hw % 3u;
    const uint32_t pair_idx = hw / 3u;
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    const uint32_t l0    = l_base + pair_idx * 2u;
    const uint32_t l1    = l0 + 1u;
    const bool valid0    = (l0 < slen);
    const bool valid1    = (l1 < slen);
    const uint32_t m0    = start_m + l0;
    const uint32_t m1    = start_m + l1;
    const uint32_t qpos0 = start_pos + l0;
    const uint32_t qpos1 = start_pos + l1;

    const uint4 q0_raw = valid0 ? *(const uint4*)(q + ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1_raw = valid1 ? *(const uint4*)(q + ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u) : make_uint4(0u, 0u, 0u, 0u);

    const __nv_bfloat16* relp0 = valid0 ? (rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
    const __nv_bfloat16* relp1 = valid1 ? (rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;

    float m_max0 = valid0 ? sinks[(size_t)m0 * INK2_HQ + h] : 0.0f;
    float l_sum0 = 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = valid1 ? sinks[(size_t)m1 * INK2_HQ + h] : 0.0f;
    float l_sum1 = 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const uint32_t l_end     = (l_base + 7u < slen) ? (l_base + 7u) : (slen - 1u);
    const uint32_t max_qpos  = start_pos + l_end;
    const int32_t* pt        = page_tables + (size_t)slot * max_pages_per_seq;
    const uint32_t num_pages = (max_qpos / INK2_KV_PAGE_TOKENS) + 1u;

    for (uint32_t lp = 0u; lp < num_pages; ++lp) {
        const uint32_t k_base  = lp * INK2_KV_PAGE_TOKENS;
        const int32_t  ppage   = pt[lp];
        const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;

        if (tid < 128u) {
            const uint32_t r  = tid >> 3;
            const uint32_t c  = tid & 7u;
            const uint32_t kp = k_base + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (kp <= max_qpos) {
                const size_t head_idx = ((page_base + r) * INK2_HKV) + kvh;
                const size_t off      = head_idx * INK2_D + c * 16u;
                kv = *(const uint4*)(pool_k_fp8 + off);
                vv = *(const uint4*)(pool_v_fp8 + off);
                if (c == 0u) {
                    if constexpr (G32) {
                        load_half4_to_f32(pool_k_scale + head_idx * 4u, s_ks[r]);
                        load_half4_to_f32(pool_v_scale + head_idx * 4u, s_vs[r]);
                    } else {
                        s_ks[r][0] = pool_k_scale[head_idx];
                        s_vs[r][0] = pool_v_scale[head_idx];
                    }
                }
            } else if (c < SC_COLS) {
                s_ks[r][c] = 0.0f;
                s_vs[r][c] = 0.0f;
            }
            s_k[r][c] = kv;
            s_v[r][c] = vv;
        }
        __syncthreads();

        const uint32_t r_lim = (k_base + 15u <= max_qpos) ? 16u : (max_qpos - k_base + 1u);
        float my_s0 = -FLT_MAX;
        float my_s1 = -FLT_MAX;
        #pragma unroll 1
        for (uint32_t r = 0u; r < r_lim; ++r) {
            const uint32_t kp = k_base + r;
            const uint2 kv8   = ((const uint2*)s_k[r])[hlane];
            const float ks    = s_ks[r][sc_idx];
            if (valid0 && kp <= qpos0) {
                const float qk = G32 ? halfwarp_sum(fp8_oct_dot_u4(kv8, q0_raw) * ks)
                                     : (halfwarp_sum(fp8_oct_dot_u4(kv8, q0_raw)) * ks);
                float sc = qk * INK2_INV_SQRT_D;
                const uint32_t dist = qpos0 - kp;
                if (dist < INK2_REL_EXTENT) sc += bf16_to_f32(relp0[dist]);
                if (hlane == r) my_s0 = sc;
            }
            if (valid1 && kp <= qpos1) {
                const float qk = G32 ? halfwarp_sum(fp8_oct_dot_u4(kv8, q1_raw) * ks)
                                     : (halfwarp_sum(fp8_oct_dot_u4(kv8, q1_raw)) * ks);
                float sc = qk * INK2_INV_SQRT_D;
                const uint32_t dist = qpos1 - kp;
                if (dist < INK2_REL_EXTENT) sc += bf16_to_f32(relp1[dist]);
                if (hlane == r) my_s1 = sc;
            }
        }

        const float tm0 = halfwarp_max(my_s0);
        const float tm1 = halfwarp_max(my_s1);
        float my_p0 = 0.0f, my_p1 = 0.0f;
        const bool any0 = (tm0 > -1.0e30f);
        const bool any1 = (tm1 > -1.0e30f);
        if (any0) {
            const float nm = fmaxf(m_max0, tm0);
            const float al = expf(m_max0 - nm);
            my_p0 = (my_s0 > -1.0e30f) ? expf(my_s0 - nm) : 0.0f;
            l_sum0 = fmaf(l_sum0, al, halfwarp_sum(my_p0));
            a0_0 *= al; a0_1 *= al; a0_2 *= al; a0_3 *= al;
            a0_4 *= al; a0_5 *= al; a0_6 *= al; a0_7 *= al;
            m_max0 = nm;
        }
        if (any1) {
            const float nm = fmaxf(m_max1, tm1);
            const float al = expf(m_max1 - nm);
            my_p1 = (my_s1 > -1.0e30f) ? expf(my_s1 - nm) : 0.0f;
            l_sum1 = fmaf(l_sum1, al, halfwarp_sum(my_p1));
            a1_0 *= al; a1_1 *= al; a1_2 *= al; a1_3 *= al;
            a1_4 *= al; a1_5 *= al; a1_6 *= al; a1_7 *= al;
            m_max1 = nm;
        }
        if (any0 || any1) {
            #pragma unroll 1
            for (uint32_t r = 0u; r < r_lim; ++r) {
                const float vs  = s_vs[r][sc_idx];
                const float pv0 = __shfl_sync(hmask, my_p0, (int)(hbase + r)) * vs;
                const float pv1 = __shfl_sync(hmask, my_p1, (int)(hbase + r)) * vs;
                const uint2 vv8 = ((const uint2*)s_v[r])[hlane];
                const float4 vl = e4m3x4_to_f32x4_fast(vv8.x);
                const float4 vh = e4m3x4_to_f32x4_fast(vv8.y);
                a0_0 = fmaf(pv0, vl.x, a0_0); a0_1 = fmaf(pv0, vl.y, a0_1);
                a0_2 = fmaf(pv0, vl.z, a0_2); a0_3 = fmaf(pv0, vl.w, a0_3);
                a0_4 = fmaf(pv0, vh.x, a0_4); a0_5 = fmaf(pv0, vh.y, a0_5);
                a0_6 = fmaf(pv0, vh.z, a0_6); a0_7 = fmaf(pv0, vh.w, a0_7);
                a1_0 = fmaf(pv1, vl.x, a1_0); a1_1 = fmaf(pv1, vl.y, a1_1);
                a1_2 = fmaf(pv1, vl.z, a1_2); a1_3 = fmaf(pv1, vl.w, a1_3);
                a1_4 = fmaf(pv1, vh.x, a1_4); a1_5 = fmaf(pv1, vh.y, a1_5);
                a1_6 = fmaf(pv1, vh.z, a1_6); a1_7 = fmaf(pv1, vh.w, a1_7);
            }
        }
        __syncthreads();
    }

    if (valid0) {
        const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum0;
        float4 ga, gb;
        load_bf16x8_f32(gate + q0_off, ga, gb);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l) * dev_sigmoid(ga.x), (a0_1 * inv_l) * dev_sigmoid(ga.y),
                        (a0_2 * inv_l) * dev_sigmoid(ga.z), (a0_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a0_4 * inv_l) * dev_sigmoid(gb.x), (a0_5 * inv_l) * dev_sigmoid(gb.y),
                        (a0_6 * inv_l) * dev_sigmoid(gb.z), (a0_7 * inv_l) * dev_sigmoid(gb.w)));
    }
    if (valid1) {
        const size_t q1_off = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
        const float inv_l = 1.0f / l_sum1;
        float4 ga, gb;
        load_bf16x8_f32(gate + q1_off, ga, gb);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l) * dev_sigmoid(ga.x), (a1_1 * inv_l) * dev_sigmoid(ga.y),
                        (a1_2 * inv_l) * dev_sigmoid(ga.z), (a1_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a1_4 * inv_l) * dev_sigmoid(gb.x), (a1_5 * inv_l) * dev_sigmoid(gb.y),
                        (a1_6 * inv_l) * dev_sigmoid(gb.z), (a1_7 * inv_l) * dev_sigmoid(gb.w)));
    }
}

void launch_attn_full_ragged_fp8(const __nv_bfloat16* d_q,
                                 const __nv_fp8_e4m3* d_pool_k_fp8,
                                 const __nv_fp8_e4m3* d_pool_v_fp8,
                                 const float* d_pool_k_scale,
                                 const float* d_pool_v_scale,
                                 uint32_t full_idx,
                                 const int32_t* d_page_tables,
                                 uint32_t max_pages_per_seq,
                                 const uint32_t* d_seg_slot,
                                 const uint32_t* d_seg_start_m,
                                 const uint32_t* d_seg_len,
                                 const uint32_t* d_seg_start_pos,
                                 const __nv_bfloat16* d_rel_logits,
                                 const float* d_sinks,
                                 const __nv_bfloat16* d_gate,
                                 __nv_bfloat16* d_out,
                                 uint32_t N_seg,
                                 uint32_t max_seg_len,
                                 cudaStream_t stream) {
    if (N_seg == 0u || max_seg_len == 0u) return;
    dim3 grid(INK2_HKV, (max_seg_len + 7u) / 8u, N_seg);
    k_attn_full_ragged_fp8_t<false, float><<<grid, 192, 0, stream>>>(
        d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
        full_idx, d_page_tables, max_pages_per_seq,
        d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
        d_rel_logits, d_sinks, d_gate, d_out, N_seg);
}

void launch_attn_full_ragged_fp8_g32(const __nv_bfloat16* d_q,
                                     const __nv_fp8_e4m3* d_pool_k_fp8,
                                     const __nv_fp8_e4m3* d_pool_v_fp8,
                                     const __half* d_pool_k_scale,
                                     const __half* d_pool_v_scale,
                                     uint32_t full_idx,
                                     const int32_t* d_page_tables,
                                     uint32_t max_pages_per_seq,
                                     const uint32_t* d_seg_slot,
                                     const uint32_t* d_seg_start_m,
                                     const uint32_t* d_seg_len,
                                     const uint32_t* d_seg_start_pos,
                                     const __nv_bfloat16* d_rel_logits,
                                     const float* d_sinks,
                                     const __nv_bfloat16* d_gate,
                                     __nv_bfloat16* d_out,
                                     uint32_t N_seg,
                                     uint32_t max_seg_len,
                                     cudaStream_t stream) {
    if (N_seg == 0u || max_seg_len == 0u) return;
    dispatch_attn_full_prefill_tc<true, true>(
        d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
        full_idx, d_page_tables, max_pages_per_seq,
        d_rel_logits, d_sinks, d_gate,
        d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
        d_out, N_seg, max_seg_len, stream);
}

/* ============================================================================
 * 19. Single-Slot Variable-K (K_ver in 1..16) Speculative Verify & Commit Suite
 *     For SuffixIndex + Chained 2-Step DSpark M<=16 verification on slot 0.
 * ============================================================================ */

/* 19A. Zero-sync GPU input prep for K_ver <= 16 contiguous verify tokens on slot 0 */
__global__ void __launch_bounds__(32) k_prep_verify_slot0_k(
    const int32_t* __restrict__ draft_tokens_k,
    const uint32_t* __restrict__ base_pos,
    int32_t* __restrict__ tok_in,
    uint32_t* __restrict__ pos_in,
    uint32_t* __restrict__ slot_in,
    uint32_t K_ver)
{
    const uint32_t k = threadIdx.x;
    if (k >= K_ver) return;
    tok_in[k]  = draft_tokens_k[k];
    pos_in[k]  = base_pos[0] + k;
    slot_in[k] = 0u;
}

void launch_prep_verify_slot0_k(const int32_t* d_draft_tokens_k,
                                const uint32_t* d_base_pos,
                                int32_t* d_tok_in,
                                uint32_t* d_pos_in,
                                uint32_t* d_slot_in,
                                uint32_t K_ver,
                                cudaStream_t stream) {
    if (K_ver == 0u) return;
    k_prep_verify_slot0_k<<<1, 32, 0, stream>>>(
        d_draft_tokens_k, d_base_pos, d_tok_in, d_pos_in, d_slot_in, K_ver);
}

/* 19B. Read-only static & dynamic ShortConvolution across K_ver <= 16 tokens on slot 0 */
__global__ void __launch_bounds__(128) k_static_sconv_verify_slot0_k(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ state_slot0,
    uint32_t state_offset,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ save_in,
    uint32_t K_ver,
    uint32_t C)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float* st = state_slot0 + state_offset;
    const float4 wv = *(const float4*)(w + c * 4u);
    float s0 = st[0u * C + c];
    float s1 = st[1u * C + c];
    float s2 = st[2u * C + c];

    for (uint32_t k = 0u; k < K_ver; ++k) {
        const size_t idx = (size_t)k * C + c;
        const __nv_bfloat16 raw = x[idx];
        if (save_in) save_in[idx] = raw;
        const float cur = bf16_to_f32(raw);
        const float conv = fmaf(wv.x, s0, fmaf(wv.y, s1, fmaf(wv.z, s2, wv.w * cur)));
        out[idx] = f32_to_bf16((conv + cur) * INK2_INV_SQRT_5);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
}

__global__ void __launch_bounds__(128) k_dynamic_sconv_verify_slot0_k(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ dyn_w,
    const __nv_bfloat16* __restrict__ stat_w,
    const float* __restrict__ state_slot0,
    uint32_t state_offset,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ save_in,
    uint32_t K_ver)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= INK2_KV_DIM) return;
    const uint32_t h = c >> 7;
    const float* st  = state_slot0 + state_offset;

    const float sw0 = bf16_to_f32(stat_w[0u * INK2_KV_DIM + c]);
    const float sw1 = bf16_to_f32(stat_w[1u * INK2_KV_DIM + c]);
    const float sw2 = bf16_to_f32(stat_w[2u * INK2_KV_DIM + c]);
    const float sw3 = bf16_to_f32(stat_w[3u * INK2_KV_DIM + c]);

    float s0 = st[0u * INK2_KV_DIM + c];
    float s1 = st[1u * INK2_KV_DIM + c];
    float s2 = st[2u * INK2_KV_DIM + c];

    for (uint32_t k = 0u; k < K_ver; ++k) {
        const size_t idx = (size_t)k * INK2_KV_DIM + c;
        const __nv_bfloat16 raw = x[idx];
        if (save_in) save_in[idx] = raw;
        const float cur = bf16_to_f32(raw);
        const float4 dw = *(const float4*)(dyn_w + ((size_t)k * INK2_HKV + h) * 4u);
        const float conv = fmaf(sw0 + dw.x, cur,
                           fmaf(sw1 + dw.y, s2,
                           fmaf(sw2 + dw.z, s1, (sw3 + dw.w) * s0)));
        out[idx] = f32_to_bf16((conv + cur) * INK2_INV_3);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
}

void launch_sconv_verify_slot0_k(const __nv_bfloat16* d_x,
                                 const float* d_static_w,
                                 const float* d_dyn_w,
                                 const __nv_bfloat16* d_dyn_stat_w,
                                 const float* d_state_slot0,
                                 uint32_t state_offset,
                                 __nv_bfloat16* d_out,
                                 __nv_bfloat16* d_save_in,
                                 uint32_t K_ver,
                                 uint32_t C,
                                 cudaStream_t stream) {
    if (K_ver == 0u || C == 0u) return;
    if (d_dyn_w != nullptr) {
        k_dynamic_sconv_verify_slot0_k<<<INK2_KV_DIM / 128u, 128, 0, stream>>>(
            d_x, d_dyn_w, d_dyn_stat_w, d_state_slot0, state_offset, d_out, d_save_in, K_ver);
    } else {
        k_static_sconv_verify_slot0_k<<<(C + 127u) / 128u, 128, 0, stream>>>(
            d_x, d_static_w, d_state_slot0, state_offset, d_out, d_save_in, K_ver, C);
    }
}

/* 19C. Single-launch exact sconv prefix commit across all 48 logical layers for accept_len in 1..vin_k_cap */
__global__ void __launch_bounds__(128) k_sconv_commit_prefix_slot0_k(
    float* __restrict__ sconv_slot0,
    const __nv_bfloat16* __restrict__ verify_in,
    uint32_t vin_k_cap,
    const uint32_t* __restrict__ accept_len)
{
    const uint32_t log_idx = blockIdx.y;
    const uint32_t g       = blockIdx.x * blockDim.x + threadIdx.x;
    if (log_idx >= INK2_N_LOGICAL || g >= 6656u) return;

    const uint32_t acc = accept_len[0];
    if (acc == 0u || acc > vin_k_cap) return;

    uint32_t state_off, C, c;
    size_t vin_stream_off;
    if (g < 1024u) {
        state_off = 0u;
        vin_stream_off = 0u;
        C = 1024u; c = g;
    } else if (g < 2048u) {
        state_off = 3072u;
        vin_stream_off = (size_t)vin_k_cap * 1024u;
        C = 1024u; c = g - 1024u;
    } else if (g < 4352u) {
        state_off = 6144u;
        vin_stream_off = (size_t)vin_k_cap * 2048u;
        C = 2304u; c = g - 2048u;
    } else {
        state_off = 13056u;
        vin_stream_off = (size_t)vin_k_cap * 4352u;
        C = 2304u; c = g - 4352u;
    }

    float* st = sconv_slot0 + (size_t)log_idx * 19968u + state_off;
    const __nv_bfloat16* vin = verify_in + (size_t)log_idx * ((size_t)vin_k_cap * 6656u) + vin_stream_off;

    const float s1 = st[1u * C + c];
    const float s2 = st[2u * C + c];
    float n0, n1, n2;
    if (acc == 1u) {
        n0 = s1;
        n1 = s2;
        n2 = bf16_to_f32(vin[0u * C + c]);
    } else if (acc == 2u) {
        n0 = s2;
        n1 = bf16_to_f32(vin[0u * C + c]);
        n2 = bf16_to_f32(vin[1u * C + c]);
    } else {
        n0 = bf16_to_f32(vin[(size_t)(acc - 3u) * C + c]);
        n1 = bf16_to_f32(vin[(size_t)(acc - 2u) * C + c]);
        n2 = bf16_to_f32(vin[(size_t)(acc - 1u) * C + c]);
    }
    st[0u * C + c] = n0;
    st[1u * C + c] = n1;
    st[2u * C + c] = n2;
}

void launch_sconv_commit_prefix_slot0_k(float* d_sconv_slot0,
                                        const __nv_bfloat16* d_verify_in,
                                        uint32_t vin_k_cap,
                                        const uint32_t* d_accept_len,
                                        cudaStream_t stream) {
    if (vin_k_cap == 0u) return;
    dim3 grid((6656u + 127u) / 128u, INK2_N_LOGICAL);
    k_sconv_commit_prefix_slot0_k<<<grid, 128, 0, stream>>>(
        d_sconv_slot0, d_verify_in, vin_k_cap, d_accept_len);
}

/* 19D. Read-only Causal Sliding-Window Verify Attention for K_ver <= 16 tokens on slot 0
 *      SM121 BF16 Tensor-Core GQA=3 SMEM Split-K (BF16 Ring & FP8-g32 Ring + BF16 Verify Scratch). */
template <bool IS_FP8_G32>
__global__ void __launch_bounds__(256, 2) k_attn_sliding_verify_slot0_k_tc(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ ring_k_raw,
    const void* __restrict__ ring_v_raw,
    const __half* __restrict__ ring_k_scale,
    const __half* __restrict__ ring_v_scale,
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t swa_idx,
    const uint32_t* __restrict__ base_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    uint32_t n_splits,
    uint32_t K_ver)
{
    __shared__ union {
        struct {
            uint4 q[48][16];
            uint4 k[32][16];
            uint4 v[32][16];
        } kv;
        struct {
            float o[3][16][128];
            float m[3][16];
            float l[3][16];
        } merge;
    } smem;

    const uint32_t kvh   = blockIdx.x;
    const uint32_t split = blockIdx.y;
    if (kvh >= INK2_HKV || split >= n_splits) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t w     = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t wg    = w / INK2_GQA;
    const uint32_t gqa   = w % INK2_GQA;
    const uint32_t h     = kvh * INK2_GQA + gqa;

    const uint32_t base      = base_pos[0];
    const uint32_t k_lo      = (base + 1u > INK2_SWA_WINDOW) ? (base + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = base + K_ver - 1u;
    const uint32_t num_t16   = ((k_hi - k_lo) / 16u) + 1u;
    const uint32_t num_pairs = (num_t16 + 1u) >> 1;
    const size_t   ring_base = (size_t)swa_idx * INK2_SWA_WINDOW; /* slot 0 */

    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t idx = tid + step * 192u;
        const uint32_t row = idx >> 4;
        const uint32_t c   = idx & 15u;
        const uint32_t g   = row >> 4;
        const uint32_t tok = row & 15u;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (tok < K_ver) {
            const uint32_t qh = kvh * INK2_GQA + g;
            qv = *(const uint4*)(q + ((size_t)tok * INK2_HQ + qh) * INK2_D + c * 8u);
        }
        smem.kv.q[row][c ^ (row & 7u)] = qv;
    }

    const uint32_t group_id     = lane >> 2;
    const uint32_t tid_in_group = lane & 3u;

    float m_max0 = -FLT_MAX, l_sum0 = 0.0f;
    float m_max1 = -FLT_MAX, l_sum1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 16u; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f;
    }

    __syncthreads();

    for (uint32_t pp = split; pp < num_pairs; pp += n_splits) {
        const uint32_t t0     = pp * 2u;
        const uint32_t t1     = t0 + 1u;
        const uint32_t k_base = k_lo + t0 * 16u;

        if constexpr (IS_FP8_G32) {
            const __nv_fp8_e4m3* rk = (const __nv_fp8_e4m3*)ring_k_raw;
            const __nv_fp8_e4m3* rv = (const __nv_fp8_e4m3*)ring_v_raw;
            for (uint32_t idx = tid; idx < 256u; idx += 192u) {
                const uint32_t r   = idx >> 3;
                const uint32_t c8  = idx & 7u;
                const uint32_t kp  = k_base + r;
                const uint32_t sw0 = (c8 * 2u) ^ (r & 7u);
                const uint32_t sw1 = (c8 * 2u + 1u) ^ (r & 7u);
                if (kp <= k_hi) {
                    if (kp < base) {
                        const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                        const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                        const size_t off      = head_idx * INK2_D + c8 * 16u;
                        const uint4 k_raw     = ld_cs_u4(rk + off);
                        const uint4 v_raw     = ld_cs_u4(rv + off);
                        const float ks        = __half2float(__ldg(&ring_k_scale[head_idx * 4u + (c8 >> 1)]));
                        const float vs        = __half2float(__ldg(&ring_v_scale[head_idx * 4u + (c8 >> 1)]));
                        smem.kv.k[r][sw0]     = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.x, k_raw.y), ks);
                        smem.kv.k[r][sw1]     = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.z, k_raw.w), ks);
                        smem.kv.v[r][sw0]     = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.x, v_raw.y), vs);
                        smem.kv.v[r][sw1]     = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.z, v_raw.w), vs);
                    } else {
                        const uint32_t vm = kp - base;
                        const size_t off  = ((size_t)vm * INK2_HKV + kvh) * INK2_D + c8 * 16u;
                        smem.kv.k[r][sw0] = *(const uint4*)(verify_k + off);
                        smem.kv.k[r][sw1] = *(const uint4*)(verify_k + off + 8u);
                        smem.kv.v[r][sw0] = *(const uint4*)(verify_v + off);
                        smem.kv.v[r][sw1] = *(const uint4*)(verify_v + off + 8u);
                    }
                } else {
                    smem.kv.k[r][sw0] = make_uint4(0u, 0u, 0u, 0u);
                    smem.kv.k[r][sw1] = make_uint4(0u, 0u, 0u, 0u);
                    smem.kv.v[r][sw0] = make_uint4(0u, 0u, 0u, 0u);
                    smem.kv.v[r][sw1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const __nv_bfloat16* rk = (const __nv_bfloat16*)ring_k_raw;
            const __nv_bfloat16* rv = (const __nv_bfloat16*)ring_v_raw;
            for (uint32_t idx = tid; idx < 512u; idx += 192u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c  = idx & 15u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (kp <= k_hi) {
                    if (kp < base) {
                        const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
                        const size_t off  = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + c * 8u;
                        kv = ld_cs_u4(rk + off);
                        vv = ld_cs_u4(rv + off);
                    } else {
                        const uint32_t vm = kp - base;
                        const size_t off  = ((size_t)vm * INK2_HKV + kvh) * INK2_D + c * 8u;
                        kv = *(const uint4*)(verify_k + off);
                        vv = *(const uint4*)(verify_v + off);
                    }
                }
                smem.kv.k[r][c ^ (r & 7u)] = kv;
                smem.kv.v[r][c ^ (r & 7u)] = vv;
            }
        }
        __syncthreads();

        const uint32_t t_my = (wg == 0u) ? t0 : t1;
        if (t_my < num_t16) {
            const uint32_t k_base_my = k_lo + t_my * 16u;
            const uint32_t q_ld_r    = gqa * 16u + (lane & 15u);
            const uint32_t k_ld_r    = wg * 16u + ((lane >> 4) << 3) + (lane & 7u);
            float s0_0 = 0.f, s1_0 = 0.f, s2_0 = 0.f, s3_0 = 0.f;
            float s0_1 = 0.f, s1_1 = 0.f, s2_1 = 0.f, s3_1 = 0.f;
            #pragma unroll 1
            for (uint32_t k_step = 0u; k_step < 8u; ++k_step) {
                uint32_t qa0, qa1, qa2, qa3;
                const uint32_t q_ld_c = k_step * 2u + (lane >> 4);
                ldmatrix_x4(qa0, qa1, qa2, qa3, &smem.kv.q[q_ld_r][q_ld_c ^ (q_ld_r & 7u)]);

                uint32_t kb0, kb1, kb2, kb3;
                const uint32_t k_ld_c = k_step * 2u + ((lane >> 3) & 1u);
                ldmatrix_x4(kb0, kb1, kb2, kb3, &smem.kv.k[k_ld_r][k_ld_c ^ (k_ld_r & 7u)]);
                mma_m16n8k16_bf16_f32(s0_0, s1_0, s2_0, s3_0, qa0, qa1, qa2, qa3, kb0, kb1);
                mma_m16n8k16_bf16_f32(s0_1, s1_1, s2_1, s3_1, qa0, qa1, qa2, qa3, kb2, kb3);
            }

            const uint32_t row0  = group_id;
            const uint32_t row1  = group_id + 8u;
            const bool valid0    = (row0 < K_ver);
            const bool valid1    = (row1 < K_ver);
            const uint32_t qpos0 = base + row0;
            const uint32_t qpos1 = base + row1;
            const __nv_bfloat16* relp0 = valid0 ? (rel_logits + ((size_t)row0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
            const __nv_bfloat16* relp1 = valid1 ? (rel_logits + ((size_t)row1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
            const uint32_t kp0_e = k_base_my + tid_in_group * 2u;
            const uint32_t kp0_o = kp0_e + 1u;
            const uint32_t kp1_e = kp0_e + 8u;
            const uint32_t kp1_o = kp1_e + 1u;

            auto mask_swa = [](float raw, bool val, uint32_t qpos, uint32_t kp, const __nv_bfloat16* relp) -> float {
                if (!val || kp > qpos) return -FLT_MAX;
                const uint32_t dist = qpos - kp;
                if (dist >= INK2_SWA_WINDOW) return -FLT_MAX;
                return fmaf(raw, INK2_INV_SQRT_D, bf16_to_f32(relp[dist]));
            };

            s0_0 = mask_swa(s0_0, valid0, qpos0, kp0_e, relp0);
            s1_0 = mask_swa(s1_0, valid0, qpos0, kp0_o, relp0);
            s0_1 = mask_swa(s0_1, valid0, qpos0, kp1_e, relp0);
            s1_1 = mask_swa(s1_1, valid0, qpos0, kp1_o, relp0);

            s2_0 = mask_swa(s2_0, valid1, qpos1, kp0_e, relp1);
            s3_0 = mask_swa(s3_0, valid1, qpos1, kp0_o, relp1);
            s2_1 = mask_swa(s2_1, valid1, qpos1, kp1_e, relp1);
            s3_1 = mask_swa(s3_1, valid1, qpos1, kp1_o, relp1);

            const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
            const bool active0 = (tm0 > -1.0e30f);
            const float nm0    = active0 ? fmaxf(m_max0, tm0) : m_max0;
            const float al0    = (active0 && l_sum0 > 0.0f) ? exp2f((m_max0 - nm0) * INK2_LOG2E) : (active0 ? 0.0f : 1.0f);
            const float nm0_l2 = nm0 * INK2_LOG2E;
            s0_0 = (s0_0 > -1.0e30f) ? exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
            s1_0 = (s1_0 > -1.0e30f) ? exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
            s0_1 = (s0_1 > -1.0e30f) ? exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
            s1_1 = (s1_1 > -1.0e30f) ? exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
            const float rs0 = quad_sum((s0_0 + s1_0) + (s0_1 + s1_1));
            if (active0) {
                l_sum0 = fmaf(l_sum0, al0, rs0);
                m_max0 = nm0;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 16u; ++nt) { o0[nt] *= al0; o1[nt] *= al0; }
            }

            const float tm1    = quad_max(fmaxf(fmaxf(s2_0, s3_0), fmaxf(s2_1, s3_1)));
            const bool active1 = (tm1 > -1.0e30f);
            const float nm1    = active1 ? fmaxf(m_max1, tm1) : m_max1;
            const float al1    = (active1 && l_sum1 > 0.0f) ? exp2f((m_max1 - nm1) * INK2_LOG2E) : (active1 ? 0.0f : 1.0f);
            const float nm1_l2 = nm1 * INK2_LOG2E;
            s2_0 = (s2_0 > -1.0e30f) ? exp2f(fmaf(s2_0, INK2_LOG2E, -nm1_l2)) : 0.0f;
            s3_0 = (s3_0 > -1.0e30f) ? exp2f(fmaf(s3_0, INK2_LOG2E, -nm1_l2)) : 0.0f;
            s2_1 = (s2_1 > -1.0e30f) ? exp2f(fmaf(s2_1, INK2_LOG2E, -nm1_l2)) : 0.0f;
            s3_1 = (s3_1 > -1.0e30f) ? exp2f(fmaf(s3_1, INK2_LOG2E, -nm1_l2)) : 0.0f;
            const float rs1 = quad_sum((s2_0 + s3_0) + (s2_1 + s3_1));
            if (active1) {
                l_sum1 = fmaf(l_sum1, al1, rs1);
                m_max1 = nm1;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 16u; ++nt) { o2[nt] *= al1; o3[nt] *= al1; }
            }

            const uint32_t pa0 = pack_bf16x2_rn(s0_0, s1_0);
            const uint32_t pa1 = pack_bf16x2_rn(s2_0, s3_0);
            const uint32_t pa2 = pack_bf16x2_rn(s0_1, s1_1);
            const uint32_t pa3 = pack_bf16x2_rn(s2_1, s3_1);
            const uint32_t v_ld_r = wg * 16u + (lane & 15u);

            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                uint32_t vb0, vb1, vb2, vb3;
                const uint32_t v_ld_c = dt * 2u + (lane >> 4);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &smem.kv.v[v_ld_r][v_ld_c ^ (v_ld_r & 7u)]);
                mma_m16n8k16_bf16_f32(o0[dt * 2u],      o1[dt * 2u],      o2[dt * 2u],      o3[dt * 2u],
                                      pa0, pa1, pa2, pa3, vb0, vb1);
                mma_m16n8k16_bf16_f32(o0[dt * 2u + 1u], o1[dt * 2u + 1u], o2[dt * 2u + 1u], o3[dt * 2u + 1u],
                                      pa0, pa1, pa2, pa3, vb2, vb3);
            }
        }
        __syncthreads();
    }

    const uint32_t row0 = group_id;
    const uint32_t row1 = group_id + 8u;
    const bool valid0   = (row0 < K_ver);
    const bool valid1   = (row1 < K_ver);
    if (wg == 1u) {
        if (valid0) {
            if (tid_in_group == 0u) {
                smem.merge.m[gqa][row0] = m_max0;
                smem.merge.l[gqa][row0] = l_sum0;
            }
            #pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) {
                *(float2*)(&smem.merge.o[gqa][row0][nt * 8u + tid_in_group * 2u]) = make_float2(o0[nt], o1[nt]);
            }
        }
        if (valid1) {
            if (tid_in_group == 0u) {
                smem.merge.m[gqa][row1] = m_max1;
                smem.merge.l[gqa][row1] = l_sum1;
            }
            #pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) {
                *(float2*)(&smem.merge.o[gqa][row1][nt * 8u + tid_in_group * 2u]) = make_float2(o2[nt], o3[nt]);
            }
        }
    }
    __syncthreads();

    if (wg == 0u) {
        auto emit_partial = [&](uint32_t row, float my_m, float my_l, const float* oa, const float* ob) {
            const float m_o = smem.merge.m[gqa][row];
            const float l_o = smem.merge.l[gqa][row];
            float gm = -FLT_MAX, gl = 0.0f, s0 = 0.0f, s1 = 0.0f;
            if (my_l > 0.0f || l_o > 0.0f) {
                gm = (my_l > 0.0f && l_o > 0.0f) ? fmaxf(my_m, m_o) : ((my_l > 0.0f) ? my_m : m_o);
                s0 = (my_l > 0.0f) ? exp2f((my_m - gm) * INK2_LOG2E) : 0.0f;
                s1 = (l_o > 0.0f)  ? exp2f((m_o  - gm) * INK2_LOG2E) : 0.0f;
                gl = my_l * s0 + l_o * s1;
            }
            float* dst = g_verify_attn_partial + (((size_t)row * INK2_HQ + h) * n_splits + split) * 132u;
            if (tid_in_group == 0u) { dst[0] = gm; dst[1] = gl; }
            #pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) {
                const float2 r1 = *(const float2*)(&smem.merge.o[gqa][row][nt * 8u + tid_in_group * 2u]);
                *(float2*)(dst + 4u + nt * 8u + tid_in_group * 2u) =
                    make_float2(fmaf(oa[nt], s0, r1.x * s1), fmaf(ob[nt], s0, r1.y * s1));
            }
        };
        if (valid0) emit_partial(row0, m_max0, l_sum0, o0, o1);
        if (valid1) emit_partial(row1, m_max1, l_sum1, o2, o3);
    }
}

void launch_attn_sliding_verify_slot0_k(const __nv_bfloat16* d_q,
                                        const __nv_bfloat16* d_ring_k,
                                        const __nv_bfloat16* d_ring_v,
                                        const __nv_bfloat16* d_verify_k,
                                        const __nv_bfloat16* d_verify_v,
                                        uint32_t swa_idx,
                                        const uint32_t* d_base_pos,
                                        const __nv_bfloat16* d_rel_logits,
                                        const float* d_sinks,
                                        const __nv_bfloat16* d_gate,
                                        __nv_bfloat16* d_out,
                                        uint32_t K_ver,
                                        cudaStream_t stream) {
    if (K_ver == 0u) return;
    constexpr uint32_t n_splits = 6u; /* 48 CTAs = 1 full wave across 48 SMs */
    dim3 g1(INK2_HKV, n_splits);
    k_attn_sliding_verify_slot0_k_tc<false><<<g1, 192, 0, stream>>>(
        d_q, d_ring_k, d_ring_v, nullptr, nullptr, d_verify_k, d_verify_v,
        swa_idx, d_base_pos, d_rel_logits, n_splits, K_ver);
    dim3 g2(INK2_HQ, K_ver);
    k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, K_ver);
}

void launch_attn_sliding_verify_slot0_k_fp8_g32(const __nv_bfloat16* d_q,
                                                const __nv_fp8_e4m3* d_ring_k_fp8,
                                                const __nv_fp8_e4m3* d_ring_v_fp8,
                                                const __half* d_ring_k_scale,
                                                const __half* d_ring_v_scale,
                                                const __nv_bfloat16* d_verify_k,
                                                const __nv_bfloat16* d_verify_v,
                                                uint32_t swa_idx,
                                                const uint32_t* d_base_pos,
                                                const __nv_bfloat16* d_rel_logits,
                                                const float* d_sinks,
                                                const __nv_bfloat16* d_gate,
                                                __nv_bfloat16* d_out,
                                                uint32_t K_ver,
                                                cudaStream_t stream) {
    if (K_ver == 0u) return;
    constexpr uint32_t n_splits = 6u; /* 48 CTAs = 1 full wave across 48 SMs */
    dim3 g1(INK2_HKV, n_splits);
    k_attn_sliding_verify_slot0_k_tc<true><<<g1, 192, 0, stream>>>(
        d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale, d_verify_k, d_verify_v,
        swa_idx, d_base_pos, d_rel_logits, n_splits, K_ver);
    dim3 g2(INK2_HQ, K_ver);
    k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, K_ver);
}

/* 19E. Single-launch SWA Ring Commit across all 40 SWA layers for accept_len in 1..verify_k_cap (slot 0) */
__global__ void __launch_bounds__(128) k_swa_verify_commit_slot0_k(
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t verify_k_cap,
    __nv_bfloat16* __restrict__ ring_k,
    __nv_bfloat16* __restrict__ ring_v,
    const uint32_t* __restrict__ base_pos,
    const uint32_t* __restrict__ accept_len)
{
    const uint32_t swa_idx = blockIdx.x;
    const uint32_t k       = blockIdx.y;
    const uint32_t c       = threadIdx.x;
    if (swa_idx >= INK2_N_SWA_LOGICAL || k >= accept_len[0] || k >= verify_k_cap) return;

    const uint32_t rt    = (base_pos[0] + k) & (INK2_SWA_WINDOW - 1u);
    const size_t src_tok = (size_t)swa_idx * verify_k_cap + k;
    const size_t dst_tok = (size_t)swa_idx * INK2_SWA_WINDOW + rt; /* slot 0 */
    ((uint4*)ring_k)[dst_tok * 128u + c] = ((const uint4*)verify_k)[src_tok * 128u + c];
    ((uint4*)ring_v)[dst_tok * 128u + c] = ((const uint4*)verify_v)[src_tok * 128u + c];
}

void launch_swa_verify_commit_slot0_k(const __nv_bfloat16* d_verify_k,
                                      const __nv_bfloat16* d_verify_v,
                                      uint32_t verify_k_cap,
                                      __nv_bfloat16* d_ring_k,
                                      __nv_bfloat16* d_ring_v,
                                      const uint32_t* d_base_pos,
                                      const uint32_t* d_accept_len,
                                      cudaStream_t stream) {
    if (verify_k_cap == 0u) return;
    dim3 grid(INK2_N_SWA_LOGICAL, verify_k_cap);
    k_swa_verify_commit_slot0_k<<<grid, 128, 0, stream>>>(
        d_verify_k, d_verify_v, verify_k_cap, d_ring_k, d_ring_v, d_base_pos, d_accept_len);
}

__global__ void __launch_bounds__(256) k_swa_verify_commit_slot0_k_fp8_g32(
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t verify_k_cap,
    __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    __half* __restrict__ ring_k_scale,
    __half* __restrict__ ring_v_scale,
    const uint32_t* __restrict__ base_pos,
    const uint32_t* __restrict__ accept_len)
{
    const uint32_t swa_idx = blockIdx.x;
    const uint32_t k       = blockIdx.y;
    if (swa_idx >= INK2_N_SWA_LOGICAL || k >= accept_len[0] || k >= verify_k_cap) return;

    const uint32_t h    = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    const uint32_t rt     = (base_pos[0] + k) & (INK2_SWA_WINDOW - 1u);
    const size_t src_tok  = (size_t)swa_idx * verify_k_cap + k;
    const size_t src_off  = (src_tok * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = (((size_t)swa_idx * INK2_SWA_WINDOW + rt) * INK2_HKV) + h; /* slot 0 */

    quant_store_fp8_g32_warp(load_bf16x4_f32(verify_k + src_off), ring_k_fp8, ring_k_scale, head_idx, lane);
    quant_store_fp8_g32_warp(load_bf16x4_f32(verify_v + src_off), ring_v_fp8, ring_v_scale, head_idx, lane);
}

void launch_swa_verify_commit_slot0_k_fp8_g32(const __nv_bfloat16* d_verify_k,
                                              const __nv_bfloat16* d_verify_v,
                                              uint32_t verify_k_cap,
                                              __nv_fp8_e4m3* d_ring_k_fp8,
                                              __nv_fp8_e4m3* d_ring_v_fp8,
                                              __half* d_ring_k_scale,
                                              __half* d_ring_v_scale,
                                              const uint32_t* d_base_pos,
                                              const uint32_t* d_accept_len,
                                              cudaStream_t stream) {
    if (verify_k_cap == 0u) return;
    dim3 grid(INK2_N_SWA_LOGICAL, verify_k_cap);
    k_swa_verify_commit_slot0_k_fp8_g32<<<grid, 256, 0, stream>>>(
        d_verify_k, d_verify_v, verify_k_cap,
        d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale, d_base_pos, d_accept_len);
}

/* 19F. KV-Shared GQA=3 SMEM TC Split-K Full-Attention Verify for K_ver <= 16 tokens on slot 0 */
void launch_attn_full_verify_slot0_k(const __nv_bfloat16* d_q,
                                     const __nv_bfloat16* d_pool_k,
                                     const __nv_bfloat16* d_pool_v,
                                     uint32_t full_idx,
                                     const int32_t* d_page_tables,
                                     uint32_t max_pages_per_seq,
                                     const __nv_bfloat16* d_rel_logits,
                                     const float* d_sinks,
                                     const __nv_bfloat16* d_gate,
                                     const uint32_t* d_base_pos,
                                     __nv_bfloat16* d_out,
                                     uint32_t K_ver,
                                     cudaStream_t stream) {
    if (K_ver == 0u) return;
    const uint32_t n_splits = verify_full_tc_splits(1u); /* 18 splits = 144 CTAs = 3.00 exact waves */
    dim3 g1(INK2_HKV, 1u, n_splits);
    k_attn_full_verify_tc<false, true, false><<<g1, 192, 0, stream>>>(
        d_q, d_pool_k, d_pool_v, nullptr, nullptr,
        full_idx, d_page_tables, max_pages_per_seq,
        d_rel_logits, d_sinks, d_gate, nullptr, d_base_pos, d_out, n_splits, 1u, K_ver);
    dim3 g2(INK2_HQ, K_ver);
    k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, K_ver);
}

void launch_attn_full_verify_slot0_k_fp8_g32(const __nv_bfloat16* d_q,
                                             const __nv_fp8_e4m3* d_pool_k_fp8,
                                             const __nv_fp8_e4m3* d_pool_v_fp8,
                                             const __half* d_pool_k_scale,
                                             const __half* d_pool_v_scale,
                                             uint32_t full_idx,
                                             const int32_t* d_page_tables,
                                             uint32_t max_pages_per_seq,
                                             const __nv_bfloat16* d_rel_logits,
                                             const float* d_sinks,
                                             const __nv_bfloat16* d_gate,
                                             const uint32_t* d_base_pos,
                                             __nv_bfloat16* d_out,
                                             uint32_t K_ver,
                                             cudaStream_t stream) {
    if (K_ver == 0u) return;
    const uint32_t n_splits = verify_full_tc_splits(1u); /* 18 splits = 144 CTAs = 3.00 exact waves */
    dim3 g1(INK2_HKV, 1u, n_splits);
    k_attn_full_verify_tc<true, true, false><<<g1, 192, 0, stream>>>(
        d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
        full_idx, d_page_tables, max_pages_per_seq,
        d_rel_logits, d_sinks, d_gate, nullptr, d_base_pos, d_out, n_splits, 1u, K_ver);
    dim3 g2(INK2_HQ, K_ver);
    k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, K_ver);
}

/* ============================================================================
 * 20. Parameterized Multi-Slot Batched Verify (B <= 32, K_ver in {4, 8},
 *     M = B * K_ver <= 128) & On-Device Greedy Speculative Acceptance
 * ============================================================================ */

/* 20A. Zero-sync GPU input prep packing k=0..K_ver-1 from stride-8 draft buffer into [B * K_ver] */
__global__ void __launch_bounds__(256) k_prep_verify_batch_inputs_k_cta(
    const int32_t* __restrict__ anchor_toks,
    const int32_t* __restrict__ draft_out_stride8,
    const uint32_t* __restrict__ base_pos,
    const uint32_t* __restrict__ batch_slots,
    int32_t* __restrict__ tok_in,
    uint32_t* __restrict__ pos_in,
    uint32_t* __restrict__ slot_in,
    uint32_t M,
    uint32_t K_ver)
{
    const uint32_t m = threadIdx.x;
    int32_t  tok  = 0;
    uint32_t pos  = 0u;
    uint32_t slot = 0u;
    if (m < M) {
        const uint32_t b = m / K_ver;
        const uint32_t k = m - b * K_ver;
        tok  = (k == 0u && anchor_toks != nullptr)
               ? anchor_toks[b]
               : draft_out_stride8[(size_t)b * 8u + k];
        pos  = base_pos[b] + k;
        slot = batch_slots ? batch_slots[b] : 0u;
    }
    /* Barrier makes in-place compaction (tok_in == draft_out_stride8) race-free for M <= 256. */
    __syncthreads();
    if (m < M) {
        tok_in[m]  = tok;
        pos_in[m]  = pos;
        slot_in[m] = slot;
    }
}

__global__ void __launch_bounds__(128) k_prep_verify_batch_inputs_k_grid(
    const int32_t* __restrict__ anchor_toks,
    const int32_t* __restrict__ draft_out_stride8,
    const uint32_t* __restrict__ base_pos,
    const uint32_t* __restrict__ batch_slots,
    int32_t* __restrict__ tok_in,
    uint32_t* __restrict__ pos_in,
    uint32_t* __restrict__ slot_in,
    uint32_t M,
    uint32_t K_ver)
{
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const uint32_t b = m / K_ver;
    const uint32_t k = m - b * K_ver;
    tok_in[m]  = (k == 0u && anchor_toks != nullptr)
                 ? anchor_toks[b]
                 : draft_out_stride8[(size_t)b * 8u + k];
    pos_in[m]  = base_pos[b] + k;
    slot_in[m] = batch_slots ? batch_slots[b] : 0u;
}

void launch_prep_verify_batch_inputs_k(const int32_t* d_anchor_toks,
                                       const int32_t* d_draft_out_stride8,
                                       const uint32_t* d_base_pos,
                                       const uint32_t* d_batch_slots,
                                       int32_t* d_tok_in,
                                       uint32_t* d_pos_in,
                                       uint32_t* d_slot_in,
                                       uint32_t B,
                                       uint32_t K_ver,
                                       cudaStream_t stream) {
    if (B == 0u || K_ver == 0u) return;
    const uint32_t M = B * K_ver;
    if (M <= 256u) {
        k_prep_verify_batch_inputs_k_cta<<<1, 256, 0, stream>>>(
            d_anchor_toks, d_draft_out_stride8, d_base_pos, d_batch_slots,
            d_tok_in, d_pos_in, d_slot_in, M, K_ver);
    } else {
        k_prep_verify_batch_inputs_k_grid<<<(M + 127u) / 128u, 128, 0, stream>>>(
            d_anchor_toks, d_draft_out_stride8, d_base_pos, d_batch_slots,
            d_tok_in, d_pos_in, d_slot_in, M, K_ver);
    }
}

/* 20B. Read-only Static & Dynamic ShortConvolution across B <= 32 slots x K_ver tokens */
template <uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_static_sconv_verify_batch_k(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ state_pool,
    uint32_t state_stride,
    uint32_t state_offset,
    const uint32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ save_in,
    uint32_t B,
    uint32_t K_ver_arg,
    uint32_t C)
{
    const uint32_t b = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= C) return;

    const uint32_t K_ver = (K_FIXED > 0u) ? K_FIXED : K_ver_arg;
    const uint32_t slot  = slot_ids ? slot_ids[b] : 0u;
    const float* st      = state_pool + (size_t)slot * state_stride + state_offset;

    const float4 wv = *(const float4*)(w + c * 4u);
    float s0 = st[0u * C + c];
    float s1 = st[1u * C + c];
    float s2 = st[2u * C + c];

    #pragma unroll
    for (uint32_t k = 0u; k < K_ver; ++k) {
        const size_t idx = (size_t)(b * K_ver + k) * C + c;
        const __nv_bfloat16 raw = x[idx];
        if (save_in) save_in[idx] = raw;
        const float cur  = bf16_to_f32(raw);
        const float conv = fmaf(wv.x, s0, fmaf(wv.y, s1, fmaf(wv.z, s2, wv.w * cur)));
        out[idx] = f32_to_bf16((conv + cur) * INK2_INV_SQRT_5);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
}

template <uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_dynamic_sconv_verify_batch_k(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ dyn_w,
    const __nv_bfloat16* __restrict__ stat_w,
    const float* __restrict__ state_pool,
    uint32_t state_stride,
    uint32_t state_offset,
    const uint32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ save_in,
    uint32_t B,
    uint32_t K_ver_arg)
{
    const uint32_t b = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= INK2_KV_DIM) return;

    const uint32_t K_ver = (K_FIXED > 0u) ? K_FIXED : K_ver_arg;
    const uint32_t h     = c >> 7;
    const uint32_t slot  = slot_ids ? slot_ids[b] : 0u;
    const float* st      = state_pool + (size_t)slot * state_stride + state_offset;

    const float sw0 = bf16_to_f32(stat_w[0u * INK2_KV_DIM + c]);
    const float sw1 = bf16_to_f32(stat_w[1u * INK2_KV_DIM + c]);
    const float sw2 = bf16_to_f32(stat_w[2u * INK2_KV_DIM + c]);
    const float sw3 = bf16_to_f32(stat_w[3u * INK2_KV_DIM + c]);

    float s0 = st[0u * INK2_KV_DIM + c];
    float s1 = st[1u * INK2_KV_DIM + c];
    float s2 = st[2u * INK2_KV_DIM + c];

    #pragma unroll
    for (uint32_t k = 0u; k < K_ver; ++k) {
        const uint32_t m = b * K_ver + k;
        const size_t idx = (size_t)m * INK2_KV_DIM + c;
        const __nv_bfloat16 raw = x[idx];
        if (save_in) save_in[idx] = raw;
        const float cur = bf16_to_f32(raw);
        const float4 dw = *(const float4*)(dyn_w + ((size_t)m * INK2_HKV + h) * 4u);
        const float conv = fmaf(sw0 + dw.x, cur,
                           fmaf(sw1 + dw.y, s2,
                           fmaf(sw2 + dw.z, s1, (sw3 + dw.w) * s0)));
        out[idx] = f32_to_bf16((conv + cur) * INK2_INV_3);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
}

void launch_sconv_verify_batch_k(const __nv_bfloat16* d_x,
                                 const float* d_static_w,
                                 const float* d_dyn_w,
                                 const __nv_bfloat16* d_dyn_stat_w,
                                 const float* d_state_pool,
                                 uint32_t state_stride,
                                 uint32_t state_offset,
                                 const uint32_t* d_slot_ids,
                                 __nv_bfloat16* d_out,
                                 __nv_bfloat16* d_save_in,
                                 uint32_t B,
                                 uint32_t K_ver,
                                 uint32_t C,
                                 cudaStream_t stream) {
    if (B == 0u || K_ver == 0u || C == 0u) return;
    if (d_dyn_w != nullptr) {
        dim3 grid(INK2_KV_DIM / 128u, B);
        if (K_ver == 4u) {
            k_dynamic_sconv_verify_batch_k<4u><<<grid, 128, 0, stream>>>(
                d_x, d_dyn_w, d_dyn_stat_w, d_state_pool, state_stride, state_offset,
                d_slot_ids, d_out, d_save_in, B, 4u);
        } else if (K_ver == 8u) {
            k_dynamic_sconv_verify_batch_k<8u><<<grid, 128, 0, stream>>>(
                d_x, d_dyn_w, d_dyn_stat_w, d_state_pool, state_stride, state_offset,
                d_slot_ids, d_out, d_save_in, B, 8u);
        } else {
            k_dynamic_sconv_verify_batch_k<0u><<<grid, 128, 0, stream>>>(
                d_x, d_dyn_w, d_dyn_stat_w, d_state_pool, state_stride, state_offset,
                d_slot_ids, d_out, d_save_in, B, K_ver);
        }
    } else {
        dim3 grid((C + 127u) / 128u, B);
        if (K_ver == 4u) {
            k_static_sconv_verify_batch_k<4u><<<grid, 128, 0, stream>>>(
                d_x, d_static_w, d_state_pool, state_stride, state_offset,
                d_slot_ids, d_out, d_save_in, B, 4u, C);
        } else if (K_ver == 8u) {
            k_static_sconv_verify_batch_k<8u><<<grid, 128, 0, stream>>>(
                d_x, d_static_w, d_state_pool, state_stride, state_offset,
                d_slot_ids, d_out, d_save_in, B, 8u, C);
        } else {
            k_static_sconv_verify_batch_k<0u><<<grid, 128, 0, stream>>>(
                d_x, d_static_w, d_state_pool, state_stride, state_offset,
                d_slot_ids, d_out, d_save_in, B, K_ver, C);
        }
    }
}

/* 20C. Single-launch exact sconv prefix commit across all 48 logical layers & B <= 32 slots */
__global__ void __launch_bounds__(128) k_sconv_commit_prefix_batch_k(
    float* __restrict__ sconv_pool,
    uint32_t state_stride,
    const __nv_bfloat16* __restrict__ verify_in,
    uint32_t vin_max_rows,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ accept_lens,
    uint32_t B,
    uint32_t K_ver)
{
    const uint32_t b       = blockIdx.z;
    const uint32_t log_idx = blockIdx.y;
    const uint32_t g       = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || log_idx >= INK2_N_LOGICAL || g >= 6656u) return;

    const uint32_t acc = accept_lens[b];
    if (acc == 0u || acc > K_ver) return;

    const uint32_t slot = slot_ids ? slot_ids[b] : 0u;
    const size_t row_base = (size_t)b * K_ver;
    uint32_t state_off, C, c;
    size_t vin_stream_off;
    if (g < 1024u) {
        state_off      = 0u;
        vin_stream_off = row_base * 1024u;
        C = 1024u; c = g;
    } else if (g < 2048u) {
        state_off      = 3072u;
        vin_stream_off = ((size_t)vin_max_rows + row_base) * 1024u;
        C = 1024u; c = g - 1024u;
    } else if (g < 4352u) {
        state_off      = 6144u;
        vin_stream_off = (size_t)vin_max_rows * 2048u + row_base * 2304u;
        C = 2304u; c = g - 2048u;
    } else {
        state_off      = 13056u;
        vin_stream_off = (size_t)vin_max_rows * 4352u + row_base * 2304u;
        C = 2304u; c = g - 4352u;
    }

    float* st = sconv_pool + (size_t)slot * state_stride + (size_t)log_idx * 19968u + state_off;
    const __nv_bfloat16* vin = verify_in + (size_t)log_idx * ((size_t)vin_max_rows * 6656u) + vin_stream_off;

    const float s1 = st[1u * C + c];
    const float s2 = st[2u * C + c];
    float n0, n1, n2;
    if (acc == 1u) {
        n0 = s1;
        n1 = s2;
        n2 = bf16_to_f32(vin[0u * C + c]);
    } else if (acc == 2u) {
        n0 = s2;
        n1 = bf16_to_f32(vin[0u * C + c]);
        n2 = bf16_to_f32(vin[1u * C + c]);
    } else {
        n0 = bf16_to_f32(vin[(size_t)(acc - 3u) * C + c]);
        n1 = bf16_to_f32(vin[(size_t)(acc - 2u) * C + c]);
        n2 = bf16_to_f32(vin[(size_t)(acc - 1u) * C + c]);
    }
    st[0u * C + c] = n0;
    st[1u * C + c] = n1;
    st[2u * C + c] = n2;
}

void launch_sconv_commit_prefix_batch_k(float* d_sconv_pool,
                                        uint32_t state_stride,
                                        const __nv_bfloat16* d_verify_in,
                                        uint32_t vin_max_rows,
                                        const uint32_t* d_slot_ids,
                                        const uint32_t* d_accept_lens,
                                        uint32_t B,
                                        uint32_t K_ver,
                                        cudaStream_t stream) {
    if (B == 0u || K_ver == 0u || vin_max_rows == 0u) return;
    dim3 grid((6656u + 127u) / 128u, INK2_N_LOGICAL, B);
    k_sconv_commit_prefix_batch_k<<<grid, 128, 0, stream>>>(
        d_sconv_pool, state_stride, d_verify_in, vin_max_rows,
        d_slot_ids, d_accept_lens, B, K_ver);
}

/* 20D. Causal-Within-Block-K Sliding-Window Batched Verify Attention (B <= 32, K_ver <= 8)
 *      22 KiB union SMEM GQA=3 BF16 Tensor-Core (BF16 Ring & FP8-g32 Ring + BF16 Verify Scratch).
 *      ZERO ring mutation during verify; all 6 warps active for both K_ver=4 and K_ver=8! */
static inline uint32_t verify_swa_tc_splits(uint32_t B) {
    if (B == 1u) return 6u;
    if (B == 2u) return 3u;
    if (B <= 6u) return 2u;
    return 1u;
}

template <bool IS_FP8_G32, bool USE_SPLITK>
__global__ void __launch_bounds__(256, 2)
k_attn_sliding_verify_batch_k_tc(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ ring_k_raw,
    const void* __restrict__ ring_v_raw,
    const __half* __restrict__ ring_k_scale,
    const __half* __restrict__ ring_v_scale,
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t swa_idx,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_splits,
    uint32_t B,
    uint32_t K_ver)
{
    __shared__ union {
        struct {
            uint4 q[24][16]; /* 6 KiB: 3 GQA heads x 8 rows x 128 BF16 (XOR-swizzled) */
            uint4 k[32][16]; /* 8 KiB: 2 x 16-key tiles = 32 keys x 128 BF16 (XOR-swizzled) */
            uint4 v[32][16]; /* 8 KiB: 2 x 16-val tiles = 32 vals x 128 BF16 (XOR-swizzled) */
        } kv;
        struct {
            float o[3][8][128]; /* 12 KiB */
            float m[3][8];      /* 96 B */
            float l[3][8];      /* 96 B */
        } merge;
    } smem;

    const uint32_t kvh   = blockIdx.x;
    const uint32_t b     = blockIdx.y;
    const uint32_t split = USE_SPLITK ? blockIdx.z : 0u;
    if (b >= B || kvh >= INK2_HKV) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t w     = tid >> 5;       /* 0..5 */
    const uint32_t lane  = tid & 31u;      /* 0..31 */
    const uint32_t wg    = w / INK2_GQA;   /* 0 or 1 */
    const uint32_t gqa   = w % INK2_GQA;   /* 0, 1, 2 */
    const uint32_t h     = kvh * INK2_GQA + gqa;

    const uint32_t slot      = slot_ids ? slot_ids[b] : 0u;
    const uint32_t base      = base_pos[b];
    const uint32_t k_lo      = (base + 1u > INK2_SWA_WINDOW) ? (base + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = base + K_ver - 1u;
    const uint32_t num_t16   = ((k_hi - k_lo) / 16u) + 1u;
    const uint32_t num_pairs = (num_t16 + 1u) >> 1;
    const size_t   ring_base = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;
    const uint32_t p_step    = USE_SPLITK ? n_splits : 1u;

    /* Cooperative load of Q[3 GQA x K_ver][128] into XOR-swizzled smem.kv.q[24][16] */
    #pragma unroll
    for (uint32_t step = 0u; step < 2u; ++step) {
        const uint32_t idx = tid + step * 192u; /* 0..383 = 24 * 16 */
        const uint32_t row = idx >> 4;          /* 0..23 */
        const uint32_t c   = idx & 15u;
        const uint32_t g   = row >> 3;          /* 0..2 */
        const uint32_t tok = row & 7u;          /* 0..7 */
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (tok < K_ver) {
            const uint32_t mm = b * K_ver + tok;
            const uint32_t qh = kvh * INK2_GQA + g;
            qv = *(const uint4*)(q + ((size_t)mm * INK2_HQ + qh) * INK2_D + c * 8u);
        }
        smem.kv.q[row][c ^ (row & 7u)] = qv;
    }

    const uint32_t group_id     = lane >> 2;  /* 0..7 */
    const uint32_t tid_in_group = lane & 3u;  /* 0..3 */

    float m_max0 = -FLT_MAX, l_sum0 = 0.0f;
    float o0[16], o1[16];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 16u; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f;
    }

    __syncthreads();

    for (uint32_t pp = split; pp < num_pairs; pp += p_step) {
        const uint32_t t0     = pp * 2u;
        const uint32_t t1     = t0 + 1u;
        const uint32_t k_base = k_lo + t0 * 16u;

        if constexpr (IS_FP8_G32) {
            const __nv_fp8_e4m3* rk = (const __nv_fp8_e4m3*)ring_k_raw;
            const __nv_fp8_e4m3* rv = (const __nv_fp8_e4m3*)ring_v_raw;
            for (uint32_t idx = tid; idx < 256u; idx += 192u) {
                const uint32_t r   = idx >> 3;
                const uint32_t c8  = idx & 7u;
                const uint32_t kp  = k_base + r;
                const uint32_t sw0 = (c8 * 2u) ^ (r & 7u);
                const uint32_t sw1 = (c8 * 2u + 1u) ^ (r & 7u);
                if (kp <= k_hi) {
                    if (kp < base) {
                        const uint32_t rt     = kp & (INK2_SWA_WINDOW - 1u);
                        const size_t head_idx = ((ring_base + rt) * INK2_HKV) + kvh;
                        const size_t off      = head_idx * INK2_D + c8 * 16u;
                        const uint4 k_raw     = ld_cs_u4(rk + off);
                        const uint4 v_raw     = ld_cs_u4(rv + off);
                        const float ks        = __half2float(__ldg(&ring_k_scale[head_idx * 4u + (c8 >> 1)]));
                        const float vs        = __half2float(__ldg(&ring_v_scale[head_idx * 4u + (c8 >> 1)]));
                        smem.kv.k[r][sw0]     = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.x, k_raw.y), ks);
                        smem.kv.k[r][sw1]     = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.z, k_raw.w), ks);
                        smem.kv.v[r][sw0]     = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.x, v_raw.y), vs);
                        smem.kv.v[r][sw1]     = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.z, v_raw.w), vs);
                    } else {
                        const uint32_t vm = b * K_ver + (kp - base);
                        const size_t off  = ((size_t)vm * INK2_HKV + kvh) * INK2_D + c8 * 16u;
                        smem.kv.k[r][sw0] = *(const uint4*)(verify_k + off);
                        smem.kv.k[r][sw1] = *(const uint4*)(verify_k + off + 8u);
                        smem.kv.v[r][sw0] = *(const uint4*)(verify_v + off);
                        smem.kv.v[r][sw1] = *(const uint4*)(verify_v + off + 8u);
                    }
                } else {
                    smem.kv.k[r][sw0] = make_uint4(0u, 0u, 0u, 0u);
                    smem.kv.k[r][sw1] = make_uint4(0u, 0u, 0u, 0u);
                    smem.kv.v[r][sw0] = make_uint4(0u, 0u, 0u, 0u);
                    smem.kv.v[r][sw1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const __nv_bfloat16* rk = (const __nv_bfloat16*)ring_k_raw;
            const __nv_bfloat16* rv = (const __nv_bfloat16*)ring_v_raw;
            for (uint32_t idx = tid; idx < 512u; idx += 192u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c  = idx & 15u;
                const uint32_t kp = k_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (kp <= k_hi) {
                    if (kp < base) {
                        const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
                        const size_t off  = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + c * 8u;
                        kv = ld_cs_u4(rk + off);
                        vv = ld_cs_u4(rv + off);
                    } else {
                        const uint32_t vm = b * K_ver + (kp - base);
                        const size_t off  = ((size_t)vm * INK2_HKV + kvh) * INK2_D + c * 8u;
                        kv = *(const uint4*)(verify_k + off);
                        vv = *(const uint4*)(verify_v + off);
                    }
                }
                smem.kv.k[r][c ^ (r & 7u)] = kv;
                smem.kv.v[r][c ^ (r & 7u)] = vv;
            }
        }
        __syncthreads();

        const uint32_t t_my = (wg == 0u) ? t0 : t1;
        if (t_my < num_t16) {
            const uint32_t k_base_my = k_lo + t_my * 16u;
            const uint32_t q_ld_r    = gqa * 8u + (lane & 7u);
            const uint32_t k_ld_r    = wg * 16u + ((lane >> 4) << 3) + (lane & 7u);
            float s0_0 = 0.f, s1_0 = 0.f, s2_0 = 0.f, s3_0 = 0.f;
            float s0_1 = 0.f, s1_1 = 0.f, s2_1 = 0.f, s3_1 = 0.f;
            #pragma unroll 1
            for (uint32_t k_step = 0u; k_step < 8u; ++k_step) {
                uint32_t qa0, qa1, qa2, qa3;
                const uint32_t q_ld_c = k_step * 2u + (lane >> 4);
                ldmatrix_x4(qa0, qa1, qa2, qa3, &smem.kv.q[q_ld_r][q_ld_c ^ (q_ld_r & 7u)]);

                uint32_t kb0, kb1, kb2, kb3;
                const uint32_t k_ld_c = k_step * 2u + ((lane >> 3) & 1u);
                ldmatrix_x4(kb0, kb1, kb2, kb3, &smem.kv.k[k_ld_r][k_ld_c ^ (k_ld_r & 7u)]);
                mma_m16n8k16_bf16_f32(s0_0, s1_0, s2_0, s3_0, qa0, qa1, qa2, qa3, kb0, kb1);
                mma_m16n8k16_bf16_f32(s0_1, s1_1, s2_1, s3_1, qa0, qa1, qa2, qa3, kb2, kb3);
            }

            const uint32_t row0  = group_id;
            const bool valid0    = (row0 < K_ver);
            const uint32_t qpos0 = base + row0;
            const __nv_bfloat16* relp0 = valid0
                ? (rel_logits + ((size_t)(b * K_ver + row0) * INK2_HQ + h) * INK2_REL_EXTENT)
                : nullptr;
            const uint32_t kp0_e = k_base_my + tid_in_group * 2u;
            const uint32_t kp0_o = kp0_e + 1u;
            const uint32_t kp1_e = kp0_e + 8u;
            const uint32_t kp1_o = kp1_e + 1u;

            auto mask_swa = [](float raw, bool val, uint32_t qpos, uint32_t kp, const __nv_bfloat16* relp) -> float {
                if (!val || kp > qpos) return -FLT_MAX;
                const uint32_t dist = qpos - kp;
                if (dist >= INK2_SWA_WINDOW) return -FLT_MAX;
                return fmaf(raw, INK2_INV_SQRT_D, bf16_to_f32(relp[dist]));
            };

            s0_0 = mask_swa(s0_0, valid0, qpos0, kp0_e, relp0);
            s1_0 = mask_swa(s1_0, valid0, qpos0, kp0_o, relp0);
            s0_1 = mask_swa(s0_1, valid0, qpos0, kp1_e, relp0);
            s1_1 = mask_swa(s1_1, valid0, qpos0, kp1_o, relp0);

            const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
            const bool active0 = (tm0 > -1.0e30f);
            const float nm0    = active0 ? fmaxf(m_max0, tm0) : m_max0;
            const float al0    = (active0 && l_sum0 > 0.0f) ? exp2f((m_max0 - nm0) * INK2_LOG2E) : (active0 ? 0.0f : 1.0f);
            const float nm0_l2 = nm0 * INK2_LOG2E;
            s0_0 = (s0_0 > -1.0e30f) ? exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
            s1_0 = (s1_0 > -1.0e30f) ? exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
            s0_1 = (s0_1 > -1.0e30f) ? exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
            s1_1 = (s1_1 > -1.0e30f) ? exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
            const float rs0 = quad_sum((s0_0 + s1_0) + (s0_1 + s1_1));
            if (active0) {
                l_sum0 = fmaf(l_sum0, al0, rs0);
                m_max0 = nm0;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 16u; ++nt) { o0[nt] *= al0; o1[nt] *= al0; }
            }

            const uint32_t pa0 = pack_bf16x2_rn(s0_0, s1_0);
            const uint32_t pa2 = pack_bf16x2_rn(s0_1, s1_1);
            const uint32_t v_ld_r = wg * 16u + (lane & 15u);
            float d2 = 0.0f, d3 = 0.0f;

            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                uint32_t vb0, vb1, vb2, vb3;
                const uint32_t v_ld_c = dt * 2u + (lane >> 4);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &smem.kv.v[v_ld_r][v_ld_c ^ (v_ld_r & 7u)]);
                mma_m16n8k16_bf16_f32(o0[dt * 2u],      o1[dt * 2u],      d2, d3,
                                      pa0, 0u, pa2, 0u, vb0, vb1);
                mma_m16n8k16_bf16_f32(o0[dt * 2u + 1u], o1[dt * 2u + 1u], d2, d3,
                                      pa0, 0u, pa2, 0u, vb2, vb3);
            }
        }
        __syncthreads();
    }

    const uint32_t row0 = group_id;
    const bool valid0   = (row0 < K_ver);
    const uint32_t m0   = b * K_ver + row0;
    if (wg == 1u && valid0) {
        if (tid_in_group == 0u) {
            smem.merge.m[gqa][row0] = m_max0;
            smem.merge.l[gqa][row0] = l_sum0;
        }
        #pragma unroll
        for (uint32_t nt = 0u; nt < 16u; ++nt) {
            *(float2*)(&smem.merge.o[gqa][row0][nt * 8u + tid_in_group * 2u]) = make_float2(o0[nt], o1[nt]);
        }
    }
    __syncthreads();

    if (wg == 0u && valid0) {
        const float m_o = smem.merge.m[gqa][row0];
        const float l_o = smem.merge.l[gqa][row0];
        if constexpr (USE_SPLITK) {
            float gm = -FLT_MAX, gl = 0.0f, s0 = 0.0f, s1 = 0.0f;
            if (l_sum0 > 0.0f || l_o > 0.0f) {
                gm = (l_sum0 > 0.0f && l_o > 0.0f) ? fmaxf(m_max0, m_o) : ((l_sum0 > 0.0f) ? m_max0 : m_o);
                s0 = (l_sum0 > 0.0f) ? exp2f((m_max0 - gm) * INK2_LOG2E) : 0.0f;
                s1 = (l_o > 0.0f)    ? exp2f((m_o    - gm) * INK2_LOG2E) : 0.0f;
                gl = l_sum0 * s0 + l_o * s1;
            }
            float* dst = g_verify_attn_partial + (((size_t)m0 * INK2_HQ + h) * n_splits + split) * 132u;
            if (tid_in_group == 0u) { dst[0] = gm; dst[1] = gl; }
            #pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) {
                const float2 r1 = *(const float2*)(&smem.merge.o[gqa][row0][nt * 8u + tid_in_group * 2u]);
                *(float2*)(dst + 4u + nt * 8u + tid_in_group * 2u) =
                    make_float2(fmaf(o0[nt], s0, r1.x * s1), fmaf(o1[nt], s0, r1.y * s1));
            }
        } else {
            const float sink_m = sinks[(size_t)m0 * INK2_HQ + h];
            float gm = sink_m;
            if (l_sum0 > 0.0f) gm = fmaxf(gm, m_max0);
            if (l_o > 0.0f)    gm = fmaxf(gm, m_o);
            const float s_sink = exp2f((sink_m - gm) * INK2_LOG2E);
            const float s0     = (l_sum0 > 0.0f) ? exp2f((m_max0 - gm) * INK2_LOG2E) : 0.0f;
            const float s1     = (l_o > 0.0f)    ? exp2f((m_o    - gm) * INK2_LOG2E) : 0.0f;
            const float inv_l  = 1.0f / (s_sink + l_sum0 * s0 + l_o * s1);
            const size_t base_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + tid_in_group * 2u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) {
                const float2 r1   = *(const float2*)(&smem.merge.o[gqa][row0][nt * 8u + tid_in_group * 2u]);
                const float v0    = fmaf(o0[nt], s0, r1.x * s1) * inv_l;
                const float v1    = fmaf(o1[nt], s0, r1.y * s1) * inv_l;
                const size_t off  = base_off + nt * 8u;
                const uint32_t gr = *(const uint32_t*)(gate + off);
                *(uint32_t*)(out + off) = pack_bf16x2_rn(
                    v0 * dev_sigmoid(bf16x2_lo_f32(gr)),
                    v1 * dev_sigmoid(bf16x2_hi_f32(gr)));
            }
        }
    }
}

void launch_attn_sliding_verify_batch_k(const __nv_bfloat16* d_q,
                                        const __nv_bfloat16* d_ring_k,
                                        const __nv_bfloat16* d_ring_v,
                                        const __nv_bfloat16* d_verify_k,
                                        const __nv_bfloat16* d_verify_v,
                                        uint32_t swa_idx,
                                        const uint32_t* d_slot_ids,
                                        const uint32_t* d_base_pos,
                                        const __nv_bfloat16* d_rel_logits,
                                        const float* d_sinks,
                                        const __nv_bfloat16* d_gate,
                                        __nv_bfloat16* d_out,
                                        uint32_t B,
                                        uint32_t K_ver,
                                        cudaStream_t stream) {
    if (B == 0u || K_ver == 0u || K_ver > 8u) return;
    const uint32_t n_splits = verify_swa_tc_splits(B);
    if (n_splits > 1u) {
        dim3 g1(INK2_HKV, B, n_splits);
        k_attn_sliding_verify_batch_k_tc<false, true><<<g1, 192, 0, stream>>>(
            d_q, d_ring_k, d_ring_v, nullptr, nullptr, d_verify_k, d_verify_v,
            swa_idx, d_slot_ids, d_base_pos, d_rel_logits, d_sinks, d_gate, d_out,
            n_splits, B, K_ver);
        dim3 g2(INK2_HQ, B * K_ver);
        k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * K_ver);
    } else {
        dim3 g1(INK2_HKV, B, 1u);
        k_attn_sliding_verify_batch_k_tc<false, false><<<g1, 192, 0, stream>>>(
            d_q, d_ring_k, d_ring_v, nullptr, nullptr, d_verify_k, d_verify_v,
            swa_idx, d_slot_ids, d_base_pos, d_rel_logits, d_sinks, d_gate, d_out,
            1u, B, K_ver);
    }
}

void launch_attn_sliding_verify_batch_k_fp8_g32(const __nv_bfloat16* d_q,
                                                const __nv_fp8_e4m3* d_ring_k_fp8,
                                                const __nv_fp8_e4m3* d_ring_v_fp8,
                                                const __half* d_ring_k_scale,
                                                const __half* d_ring_v_scale,
                                                const __nv_bfloat16* d_verify_k,
                                                const __nv_bfloat16* d_verify_v,
                                                uint32_t swa_idx,
                                                const uint32_t* d_slot_ids,
                                                const uint32_t* d_base_pos,
                                                const __nv_bfloat16* d_rel_logits,
                                                const float* d_sinks,
                                                const __nv_bfloat16* d_gate,
                                                __nv_bfloat16* d_out,
                                                uint32_t B,
                                                uint32_t K_ver,
                                                cudaStream_t stream) {
    if (B == 0u || K_ver == 0u || K_ver > 8u) return;
    const uint32_t n_splits = verify_swa_tc_splits(B);
    if (n_splits > 1u) {
        dim3 g1(INK2_HKV, B, n_splits);
        k_attn_sliding_verify_batch_k_tc<true, true><<<g1, 192, 0, stream>>>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_verify_k, d_verify_v, swa_idx, d_slot_ids, d_base_pos,
            d_rel_logits, d_sinks, d_gate, d_out, n_splits, B, K_ver);
        dim3 g2(INK2_HQ, B * K_ver);
        k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * K_ver);
    } else {
        dim3 g1(INK2_HKV, B, 1u);
        k_attn_sliding_verify_batch_k_tc<true, false><<<g1, 192, 0, stream>>>(
            d_q, d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
            d_verify_k, d_verify_v, swa_idx, d_slot_ids, d_base_pos,
            d_rel_logits, d_sinks, d_gate, d_out, 1u, B, K_ver);
    }
}

/* 20E. Single-launch SWA Ring Commit across all 40 SWA layers & B <= 32 slots (BF16 & FP8-g32) */
__global__ void __launch_bounds__(128) k_swa_verify_commit_batch_k(
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t verify_max_rows,
    __nv_bfloat16* __restrict__ ring_k,
    __nv_bfloat16* __restrict__ ring_v,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    const uint32_t* __restrict__ accept_lens,
    uint32_t B,
    uint32_t K_ver)
{
    const uint32_t swa_idx = blockIdx.x;
    const uint32_t k       = blockIdx.y; /* 0..K_ver-1 */
    const uint32_t b       = blockIdx.z; /* 0..B-1 */
    const uint32_t c       = threadIdx.x; /* 0..127 -> 128 x uint4 = 1024 BF16 */
    if (swa_idx >= INK2_N_SWA_LOGICAL || b >= B || k >= K_ver || k >= accept_lens[b]) return;

    const uint32_t slot  = slot_ids ? slot_ids[b] : 0u;
    const uint32_t rt    = (base_pos[b] + k) & (INK2_SWA_WINDOW - 1u);
    const size_t src_tok = (size_t)swa_idx * verify_max_rows + (size_t)b * K_ver + k;
    const size_t dst_tok = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + rt;
    ((uint4*)ring_k)[dst_tok * 128u + c] = ((const uint4*)verify_k)[src_tok * 128u + c];
    ((uint4*)ring_v)[dst_tok * 128u + c] = ((const uint4*)verify_v)[src_tok * 128u + c];
}

void launch_swa_verify_commit_batch_k(const __nv_bfloat16* d_verify_k,
                                      const __nv_bfloat16* d_verify_v,
                                      uint32_t verify_max_rows,
                                      __nv_bfloat16* d_ring_k,
                                      __nv_bfloat16* d_ring_v,
                                      const uint32_t* d_slot_ids,
                                      const uint32_t* d_base_pos,
                                      const uint32_t* d_accept_lens,
                                      uint32_t B,
                                      uint32_t K_ver,
                                      cudaStream_t stream) {
    if (B == 0u || K_ver == 0u || verify_max_rows == 0u) return;
    dim3 grid(INK2_N_SWA_LOGICAL, K_ver, B);
    k_swa_verify_commit_batch_k<<<grid, 128, 0, stream>>>(
        d_verify_k, d_verify_v, verify_max_rows, d_ring_k, d_ring_v,
        d_slot_ids, d_base_pos, d_accept_lens, B, K_ver);
}

__global__ void __launch_bounds__(256) k_swa_verify_commit_batch_k_fp8_g32(
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    uint32_t verify_max_rows,
    __nv_fp8_e4m3* __restrict__ ring_k_fp8,
    __nv_fp8_e4m3* __restrict__ ring_v_fp8,
    __half* __restrict__ ring_k_scale,
    __half* __restrict__ ring_v_scale,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    const uint32_t* __restrict__ accept_lens,
    uint32_t B,
    uint32_t K_ver)
{
    const uint32_t swa_idx = blockIdx.x;
    const uint32_t k       = blockIdx.y; /* 0..K_ver-1 */
    const uint32_t b       = blockIdx.z; /* 0..B-1 */
    if (swa_idx >= INK2_N_SWA_LOGICAL || b >= B || k >= K_ver || k >= accept_lens[b]) return;

    const uint32_t h    = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    const uint32_t slot   = slot_ids ? slot_ids[b] : 0u;
    const uint32_t rt     = (base_pos[b] + k) & (INK2_SWA_WINDOW - 1u);
    const size_t src_tok  = (size_t)swa_idx * verify_max_rows + (size_t)b * K_ver + k;
    const size_t src_off  = (src_tok * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t head_idx = ((((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + rt)
                             * INK2_HKV) + h;

    quant_store_fp8_g32_warp(load_bf16x4_f32(verify_k + src_off), ring_k_fp8, ring_k_scale, head_idx, lane);
    quant_store_fp8_g32_warp(load_bf16x4_f32(verify_v + src_off), ring_v_fp8, ring_v_scale, head_idx, lane);
}

void launch_swa_verify_commit_batch_k_fp8_g32(const __nv_bfloat16* d_verify_k,
                                              const __nv_bfloat16* d_verify_v,
                                              uint32_t verify_max_rows,
                                              __nv_fp8_e4m3* d_ring_k_fp8,
                                              __nv_fp8_e4m3* d_ring_v_fp8,
                                              __half* d_ring_k_scale,
                                              __half* d_ring_v_scale,
                                              const uint32_t* d_slot_ids,
                                              const uint32_t* d_base_pos,
                                              const uint32_t* d_accept_lens,
                                              uint32_t B,
                                              uint32_t K_ver,
                                              cudaStream_t stream) {
    if (B == 0u || K_ver == 0u || verify_max_rows == 0u) return;
    dim3 grid(INK2_N_SWA_LOGICAL, K_ver, B);
    k_swa_verify_commit_batch_k_fp8_g32<<<grid, 256, 0, stream>>>(
        d_verify_k, d_verify_v, verify_max_rows,
        d_ring_k_fp8, d_ring_v_fp8, d_ring_k_scale, d_ring_v_scale,
        d_slot_ids, d_base_pos, d_accept_lens, B, K_ver);
}

/* 20F. Causal Full-Attention Batched Verify across B <= 32 slots x K_ver <= 8 tokens
 *      18.25 KiB SMEM 3-Warp (96-thread) Software-Pipelined cp.async GQA=3 BF16 Tensor-Core:
 *      - __launch_bounds__(96, 5) -> 5 CTAs/SM (240 concurrent CTAs across 48 SMs, 15 warps/SM, REG<=128, STACK:0!)
 *      - 1 KV page (16 keys) per iteration, ZERO cross-warp SMEM merge!
 *      - Hardware cp.async.cg.L2::cache_hint overlaps next page DRAM fetch 100% with current page TC compute! */
struct Ink2Verify96SmemFp8 {
    uint4  q[24][16];    /* 6 KiB */
    uint4  k[16][16];    /* 4 KiB */
    uint4  v[16][16];    /* 4 KiB */
    uint4  raw_k[16][8]; /* 2 KiB: async FP8 staging */
    uint4  raw_v[16][8]; /* 2 KiB: async FP8 staging */
    __half raw_ks[16][4];/* 128 B */
    __half raw_vs[16][4];/* 128 B */
};

struct Ink2Verify96SmemBf16 {
    uint4 q[24][16];     /* 6 KiB */
    uint4 k[2][16][16];  /* 8 KiB: double-buffered K */
    uint4 v[2][16][16];  /* 8 KiB: double-buffered V */
};

template <bool IS_FP8_G32, bool USE_SPLITK>
__global__ void __launch_bounds__(96, IS_FP8_G32 ? 5 : 4)
k_attn_full_verify_batch_k_tc(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ pool_k_raw,
    const void* __restrict__ pool_v_raw,
    const __half* __restrict__ pool_k_scale,
    const __half* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_splits,
    uint32_t B,
    uint32_t K_ver)
{
    __shared__ typename std::conditional<IS_FP8_G32, Ink2Verify96SmemFp8, Ink2Verify96SmemBf16>::type sm;

    const uint32_t kvh   = blockIdx.x;
    const uint32_t b     = blockIdx.y;
    const uint32_t split = USE_SPLITK ? blockIdx.z : 0u;
    if (b >= B || kvh >= INK2_HKV) return;

    const uint32_t tid  = threadIdx.x; /* 0..95 */
    const uint32_t gqa  = tid >> 5;    /* 0, 1, 2 */
    const uint32_t lane = tid & 31u;   /* 0..31 */
    const uint32_t h    = kvh * INK2_GQA + gqa;

    const uint32_t slot      = slot_ids ? slot_ids[b] : 0u;
    const uint32_t base      = base_pos[b];
    const uint32_t max_qpos  = base + K_ver - 1u;
    const int32_t* pt        = page_tables + (size_t)slot * max_pages_per_seq;
    const uint32_t num_pages = (max_qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const uint32_t p_step    = USE_SPLITK ? n_splits : 1u;

    /* Cooperative load of Q[3 GQA x K_ver][128] into XOR-swizzled sm.q[24][16] */
    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t idx = tid + step * 96u;
        const uint32_t row = idx >> 4;
        const uint32_t c   = idx & 15u;
        const uint32_t g   = row >> 3;
        const uint32_t tok = row & 7u;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (tok < K_ver) {
            const uint32_t mm = b * K_ver + tok;
            const uint32_t qh = kvh * INK2_GQA + g;
            qv = *(const uint4*)(q + ((size_t)mm * INK2_HQ + qh) * INK2_D + c * 8u);
        }
        sm.q[row][c ^ (row & 7u)] = qv;
    }

    const uint32_t group_id     = lane >> 2;
    const uint32_t tid_in_group = lane & 3u;

    float m_max0 = -FLT_MAX, l_sum0 = 0.0f;
    float o0[16], o1[16];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 16u; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f;
    }

    const uint64_t kv_pol = l2_evict_first_policy();

    auto issue_page_async = [&](uint32_t lp_arg, uint32_t buf_idx) {
        const uint32_t k_base = lp_arg * INK2_KV_PAGE_TOKENS;
        const int32_t  ppage  = pt[lp_arg];
        const size_t   pbase  = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;
        if constexpr (IS_FP8_G32) {
            (void)buf_idx;
            const __nv_fp8_e4m3* pk = (const __nv_fp8_e4m3*)pool_k_raw;
            const __nv_fp8_e4m3* pv = (const __nv_fp8_e4m3*)pool_v_raw;
            #pragma unroll 1
            for (uint32_t idx = tid; idx < 128u; idx += 96u) {
                const uint32_t r  = idx >> 3; /* 0..15 */
                const uint32_t c8 = idx & 7u; /* 0..7 */
                const bool ok     = (k_base + r <= max_qpos);
                const size_t head_idx = ((pbase + r) * INK2_HKV) + kvh;
                const size_t off      = head_idx * INK2_D + c8 * 16u;
                cp_async_cg_16_hint(&sm.raw_k[r][c8], ok ? (pk + off) : pk, ok ? 16 : 0, kv_pol);
                cp_async_cg_16_hint(&sm.raw_v[r][c8], ok ? (pv + off) : pv, ok ? 16 : 0, kv_pol);
            }
            if (tid < 16u) {
                const uint32_t r = tid;
                const bool ok    = (k_base + r <= max_qpos);
                const size_t head_idx = ((pbase + r) * INK2_HKV) + kvh;
                cp_async_ca_8_hint(&sm.raw_ks[r][0], ok ? (&pool_k_scale[head_idx * 4u]) : pool_k_scale, ok ? 8 : 0, kv_pol);
                cp_async_ca_8_hint(&sm.raw_vs[r][0], ok ? (&pool_v_scale[head_idx * 4u]) : pool_v_scale, ok ? 8 : 0, kv_pol);
            }
        } else {
            const __nv_bfloat16* pk = (const __nv_bfloat16*)pool_k_raw;
            const __nv_bfloat16* pv = (const __nv_bfloat16*)pool_v_raw;
            #pragma unroll 1
            for (uint32_t idx = tid; idx < 256u; idx += 96u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c  = idx & 15u;
                const bool ok     = (k_base + r <= max_qpos);
                const size_t off  = (((pbase + r) * INK2_HKV) + kvh) * INK2_D + c * 8u;
                const uint32_t sw = c ^ (r & 7u);
                cp_async_cg_16_hint(&sm.k[buf_idx][r][sw], ok ? (pk + off) : pk, ok ? 16 : 0, kv_pol);
                cp_async_cg_16_hint(&sm.v[buf_idx][r][sw], ok ? (pv + off) : pv, ok ? 16 : 0, kv_pol);
            }
        }
        cp_async_commit();
    };

    if (split < num_pages) {
        issue_page_async(split, 0u);
    }

    uint32_t cur_buf = 0u;
    for (uint32_t lp = split; lp < num_pages; lp += p_step) {
        const uint32_t k_base = lp * INK2_KV_PAGE_TOKENS;

        cp_async_wait_all();
        __syncthreads();

        if constexpr (IS_FP8_G32) {
            #pragma unroll 1
            for (uint32_t idx = tid; idx < 128u; idx += 96u) {
                const uint32_t r   = idx >> 3;
                const uint32_t c8  = idx & 7u;
                const uint32_t sw0 = (c8 * 2u) ^ (r & 7u);
                const uint32_t sw1 = (c8 * 2u + 1u) ^ (r & 7u);
                const uint4 k_raw  = sm.raw_k[r][c8];
                const float ks     = __half2float(sm.raw_ks[r][c8 >> 1]);
                sm.k[r][sw0]       = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.x, k_raw.y), ks);
                sm.k[r][sw1]       = e4m3x8_scaled_to_bf16x8(make_uint2(k_raw.z, k_raw.w), ks);
                const uint4 v_raw  = sm.raw_v[r][c8];
                const float vs     = __half2float(sm.raw_vs[r][c8 >> 1]);
                sm.v[r][sw0]       = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.x, v_raw.y), vs);
                sm.v[r][sw1]       = e4m3x8_scaled_to_bf16x8(make_uint2(v_raw.z, v_raw.w), vs);
            }
            __syncthreads();
        }

        const uint32_t lp_next = lp + p_step;
        if (lp_next < num_pages) {
            issue_page_async(lp_next, cur_buf ^ 1u);
        }

        const uint32_t q_ld_r = gqa * 8u + (lane & 7u);
        const uint32_t k_ld_r = ((lane >> 4) << 3) + (lane & 7u);
        float s0_0 = 0.f, s1_0 = 0.f, s0_1 = 0.f, s1_1 = 0.f;
        float d2 = 0.f, d3 = 0.f;
        #pragma unroll 1
        for (uint32_t k_step = 0u; k_step < 8u; ++k_step) {
            uint32_t qa0, qa1, qa2, qa3;
            const uint32_t q_ld_c = k_step * 2u + (lane >> 4);
            ldmatrix_x4(qa0, qa1, qa2, qa3, &sm.q[q_ld_r][q_ld_c ^ (q_ld_r & 7u)]);

            uint32_t kb0, kb1, kb2, kb3;
            const uint32_t k_ld_c = k_step * 2u + ((lane >> 3) & 1u);
            if constexpr (IS_FP8_G32) {
                ldmatrix_x4(kb0, kb1, kb2, kb3, &sm.k[k_ld_r][k_ld_c ^ (k_ld_r & 7u)]);
            } else {
                ldmatrix_x4(kb0, kb1, kb2, kb3, &sm.k[cur_buf][k_ld_r][k_ld_c ^ (k_ld_r & 7u)]);
            }
            mma_m16n8k16_bf16_f32(s0_0, s1_0, d2, d3, qa0, qa1, qa2, qa3, kb0, kb1);
            mma_m16n8k16_bf16_f32(s0_1, s1_1, d2, d3, qa0, qa1, qa2, qa3, kb2, kb3);
        }

        const bool far_past = (k_base + 15u + INK2_REL_EXTENT <= base);
        if (far_past) {
            s0_0 *= INK2_INV_SQRT_D; s1_0 *= INK2_INV_SQRT_D;
            s0_1 *= INK2_INV_SQRT_D; s1_1 *= INK2_INV_SQRT_D;
            const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
            const float nm0    = fmaxf(m_max0, tm0);
            const float al0    = (l_sum0 > 0.0f) ? exp2f((m_max0 - nm0) * INK2_LOG2E) : 0.0f;
            const float nm0_l2 = nm0 * INK2_LOG2E;
            s0_0 = exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2));
            s1_0 = exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2));
            s0_1 = exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2));
            s1_1 = exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2));
            l_sum0 = fmaf(l_sum0, al0, quad_sum((s0_0 + s1_0) + (s0_1 + s1_1)));
            m_max0 = nm0;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) { o0[nt] *= al0; o1[nt] *= al0; }
        } else {
            const uint32_t row0  = group_id;
            const bool valid0    = (row0 < K_ver);
            const uint32_t qpos0 = base + row0;
            const __nv_bfloat16* relp0 = valid0
                ? (rel_logits + ((size_t)(b * K_ver + row0) * INK2_HQ + h) * INK2_REL_EXTENT)
                : nullptr;
            const uint32_t kp0_e = k_base + tid_in_group * 2u;
            const uint32_t kp0_o = kp0_e + 1u;
            const uint32_t kp1_e = kp0_e + 8u;
            const uint32_t kp1_o = kp1_e + 1u;

            auto mask_rel = [](float raw, bool val, uint32_t qpos, uint32_t kp, const __nv_bfloat16* relp) -> float {
                if (!val || kp > qpos) return -FLT_MAX;
                float sc = raw * INK2_INV_SQRT_D;
                const uint32_t dist = qpos - kp;
                if (dist < INK2_REL_EXTENT) sc += bf16_to_f32(relp[dist]);
                return sc;
            };
            s0_0 = mask_rel(s0_0, valid0, qpos0, kp0_e, relp0);
            s1_0 = mask_rel(s1_0, valid0, qpos0, kp0_o, relp0);
            s0_1 = mask_rel(s0_1, valid0, qpos0, kp1_e, relp0);
            s1_1 = mask_rel(s1_1, valid0, qpos0, kp1_o, relp0);

            const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
            const bool active0 = (tm0 > -1.0e30f);
            const float nm0    = active0 ? fmaxf(m_max0, tm0) : m_max0;
            const float al0    = (active0 && l_sum0 > 0.0f) ? exp2f((m_max0 - nm0) * INK2_LOG2E) : (active0 ? 0.0f : 1.0f);
            const float nm0_l2 = nm0 * INK2_LOG2E;
            s0_0 = (s0_0 > -1.0e30f) ? exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
            s1_0 = (s1_0 > -1.0e30f) ? exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
            s0_1 = (s0_1 > -1.0e30f) ? exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
            s1_1 = (s1_1 > -1.0e30f) ? exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
            const float rs0 = quad_sum((s0_0 + s1_0) + (s0_1 + s1_1));
            if (active0) {
                l_sum0 = fmaf(l_sum0, al0, rs0);
                m_max0 = nm0;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 16u; ++nt) { o0[nt] *= al0; o1[nt] *= al0; }
            }
        }

        const uint32_t pa0 = pack_bf16x2_rn(s0_0, s1_0);
        const uint32_t pa2 = pack_bf16x2_rn(s0_1, s1_1);
        const uint32_t v_ld_r = lane & 15u;

        #pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            uint32_t vb0, vb1, vb2, vb3;
            const uint32_t v_ld_c = dt * 2u + (lane >> 4);
            if constexpr (IS_FP8_G32) {
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sm.v[v_ld_r][v_ld_c ^ (v_ld_r & 7u)]);
            } else {
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sm.v[cur_buf][v_ld_r][v_ld_c ^ (v_ld_r & 7u)]);
            }
            mma_m16n8k16_bf16_f32(o0[dt * 2u],      o1[dt * 2u],      d2, d3,
                                  pa0, 0u, pa2, 0u, vb0, vb1);
            mma_m16n8k16_bf16_f32(o0[dt * 2u + 1u], o1[dt * 2u + 1u], d2, d3,
                                  pa0, 0u, pa2, 0u, vb2, vb3);
        }
        cur_buf ^= 1u;
    }

    const uint32_t row0 = group_id;
    if (row0 < K_ver) {
        const uint32_t m0 = b * K_ver + row0;
        if constexpr (USE_SPLITK) {
            float* dst = g_verify_attn_partial + (((size_t)m0 * INK2_HQ + h) * n_splits + split) * 132u;
            if (tid_in_group == 0u) { dst[0] = m_max0; dst[1] = l_sum0; }
            #pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) {
                *(float2*)(dst + 4u + nt * 8u + tid_in_group * 2u) = make_float2(o0[nt], o1[nt]);
            }
        } else {
            const float sink_m = sinks[(size_t)m0 * INK2_HQ + h];
            const float gm     = (l_sum0 > 0.0f) ? fmaxf(sink_m, m_max0) : sink_m;
            const float s_sink = exp2f((sink_m - gm) * INK2_LOG2E);
            const float s0     = (l_sum0 > 0.0f) ? exp2f((m_max0 - gm) * INK2_LOG2E) : 0.0f;
            const float inv_l  = 1.0f / (s_sink + l_sum0 * s0);
            const float scale  = s0 * inv_l;
            const size_t base_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + tid_in_group * 2u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) {
                const size_t off  = base_off + nt * 8u;
                const uint32_t gr = *(const uint32_t*)(gate + off);
                *(uint32_t*)(out + off) = pack_bf16x2_rn(
                    (o0[nt] * scale) * dev_sigmoid(bf16x2_lo_f32(gr)),
                    (o1[nt] * scale) * dev_sigmoid(bf16x2_hi_f32(gr)));
            }
        }
    }
}

/* 20F-B. High-Batch (B >= 4, K_ver <= 8) 192-Thread (6-Warp) 22 KiB Union SMEM BF16 Tensor-Core Verify:
 *        - 256-bit L2::evict_first KV page streaming (1 LDG.256 = 1 exact Group-32 block, 2x fewer scale loads)
 *        - __launch_bounds__(256, 2) -> 2 CTAs/SM (96 CTAs/wave, REG<=128, STACK:0 LOCAL:0) */
template <bool IS_FP8_G32, bool USE_SPLITK>
__global__ void __launch_bounds__(256, 2)
k_attn_full_verify_batch_k_tc_w6(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ pool_k_raw,
    const void* __restrict__ pool_v_raw,
    const __half* __restrict__ pool_k_scale,
    const __half* __restrict__ pool_v_scale,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ base_pos,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_splits,
    uint32_t B,
    uint32_t K_ver)
{
    __shared__ union {
        struct {
            uint4 q[24][16];
            uint4 k[32][16];
            uint4 v[32][16];
        } kv;
        struct {
            float o[3][8][128];
            float m[3][8];
            float l[3][8];
        } merge;
    } smem;

    const uint32_t kvh   = blockIdx.x;
    const uint32_t b     = blockIdx.y;
    const uint32_t split = USE_SPLITK ? blockIdx.z : 0u;
    if (b >= B || kvh >= INK2_HKV) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t w     = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t wg    = w / INK2_GQA;
    const uint32_t gqa   = w % INK2_GQA;
    const uint32_t h     = kvh * INK2_GQA + gqa;

    const uint32_t slot           = slot_ids ? slot_ids[b] : 0u;
    const uint32_t base           = base_pos[b];
    const uint32_t max_qpos       = base + K_ver - 1u;
    const int32_t* pt             = page_tables + (size_t)slot * max_pages_per_seq;
    const uint32_t num_pages      = (max_qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const uint32_t num_page_pairs = (num_pages + 1u) >> 1;
    const uint32_t p_step         = USE_SPLITK ? n_splits : 1u;

    #pragma unroll
    for (uint32_t step = 0u; step < 2u; ++step) {
        const uint32_t idx = tid + step * 192u;
        const uint32_t row = idx >> 4;
        const uint32_t c   = idx & 15u;
        const uint32_t g   = row >> 3;
        const uint32_t tok = row & 7u;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (tok < K_ver) {
            const uint32_t mm = b * K_ver + tok;
            const uint32_t qh = kvh * INK2_GQA + g;
            qv = *(const uint4*)(q + ((size_t)mm * INK2_HQ + qh) * INK2_D + c * 8u);
        }
        smem.kv.q[row][c ^ (row & 7u)] = qv;
    }

    const uint32_t group_id     = lane >> 2;
    const uint32_t tid_in_group = lane & 3u;

    float m_max0 = -FLT_MAX, l_sum0 = 0.0f;
    float o0[16], o1[16];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 16u; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f;
    }

    const uint64_t kv_pol = l2_evict_first_policy();
    __syncthreads();

    for (uint32_t pp = split; pp < num_page_pairs; pp += p_step) {
        const uint32_t lp0     = pp * 2u;
        const uint32_t lp1     = lp0 + 1u;
        const uint32_t k_base0 = lp0 * INK2_KV_PAGE_TOKENS;
        const int32_t  ppage0  = pt[lp0];
        const int32_t  ppage1  = (lp1 < num_pages) ? pt[lp1] : 0;

        if constexpr (IS_FP8_G32) {
            const __nv_fp8_e4m3* pk = (const __nv_fp8_e4m3*)pool_k_raw;
            const __nv_fp8_e4m3* pv = (const __nv_fp8_e4m3*)pool_v_raw;
            #pragma unroll 1
            for (uint32_t idx = tid; idx < 256u; idx += 192u) {
                const bool     is_v = (idx >= 128u);
                const uint32_t b128 = is_v ? (idx - 128u) : idx;
                const uint32_t r    = b128 >> 2;
                const uint32_t g32  = b128 & 3u;
                const uint32_t kp   = k_base0 + r;
                const uint32_t r7   = r & 7u;
                const uint32_t c4   = g32 * 4u;
                uint4 (*dst_kv)[16] = is_v ? smem.kv.v : smem.kv.k;
                if (kp <= max_qpos) {
                    const int32_t ppage   = (r < 16u) ? ppage0 : ppage1;
                    const size_t head_idx = ((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + (r & 15u)) * INK2_HKV) + kvh;
                    const size_t off      = head_idx * INK2_D + g32 * 32u;
                    uint4 raw_lo, raw_hi;
                    ld_evict_first_256b_u8((is_v ? pv : pk) + off, kv_pol, raw_lo, raw_hi);
                    const __half* sp = is_v ? pool_v_scale : pool_k_scale;
                    const float sc   = __half2float(__ldg(&sp[head_idx * 4u + g32]));
                    dst_kv[r][c4 ^ r7]        = e4m3x8_scaled_to_bf16x8(make_uint2(raw_lo.x, raw_lo.y), sc);
                    dst_kv[r][(c4 + 1u) ^ r7] = e4m3x8_scaled_to_bf16x8(make_uint2(raw_lo.z, raw_lo.w), sc);
                    dst_kv[r][(c4 + 2u) ^ r7] = e4m3x8_scaled_to_bf16x8(make_uint2(raw_hi.x, raw_hi.y), sc);
                    dst_kv[r][(c4 + 3u) ^ r7] = e4m3x8_scaled_to_bf16x8(make_uint2(raw_hi.z, raw_hi.w), sc);
                } else {
                    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                    dst_kv[r][c4 ^ r7]        = z4;
                    dst_kv[r][(c4 + 1u) ^ r7] = z4;
                    dst_kv[r][(c4 + 2u) ^ r7] = z4;
                    dst_kv[r][(c4 + 3u) ^ r7] = z4;
                }
            }
        } else {
            const __nv_bfloat16* pk = (const __nv_bfloat16*)pool_k_raw;
            const __nv_bfloat16* pv = (const __nv_bfloat16*)pool_v_raw;
            #pragma unroll 1
            for (uint32_t idx = tid; idx < 256u; idx += 192u) {
                const uint32_t r  = idx >> 3;
                const uint32_t c8 = idx & 7u;
                const uint32_t kp = k_base0 + r;
                const uint32_t r7 = r & 7u;
                const uint32_t c2 = c8 * 2u;
                if (kp <= max_qpos) {
                    const int32_t ppage = (r < 16u) ? ppage0 : ppage1;
                    const size_t off    = (((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + (r & 15u)) * INK2_HKV) + kvh) * INK2_D + c8 * 16u;
                    uint4 lo, hi;
                    ld_evict_first_256b_u8(pk + off, kv_pol, lo, hi);
                    smem.kv.k[r][c2 ^ r7]        = lo;
                    smem.kv.k[r][(c2 + 1u) ^ r7] = hi;
                    ld_evict_first_256b_u8(pv + off, kv_pol, lo, hi);
                    smem.kv.v[r][c2 ^ r7]        = lo;
                    smem.kv.v[r][(c2 + 1u) ^ r7] = hi;
                } else {
                    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                    smem.kv.k[r][c2 ^ r7]        = z4;
                    smem.kv.k[r][(c2 + 1u) ^ r7] = z4;
                    smem.kv.v[r][c2 ^ r7]        = z4;
                    smem.kv.v[r][(c2 + 1u) ^ r7] = z4;
                }
            }
        }
        __syncthreads();

        const uint32_t lp_my = (wg == 0u) ? lp0 : lp1;
        if (lp_my < num_pages) {
            const uint32_t k_base_my = lp_my * INK2_KV_PAGE_TOKENS;
            const uint32_t q_ld_r    = gqa * 8u + (lane & 7u);
            const uint32_t k_ld_r    = wg * 16u + ((lane >> 4) << 3) + (lane & 7u);
            float s0_0 = 0.f, s1_0 = 0.f, s0_1 = 0.f, s1_1 = 0.f;
            float d2 = 0.f, d3 = 0.f;
            #pragma unroll 1
            for (uint32_t k_step = 0u; k_step < 8u; ++k_step) {
                uint32_t qa0, qa1, qa2, qa3;
                const uint32_t q_ld_c = k_step * 2u + (lane >> 4);
                ldmatrix_x4(qa0, qa1, qa2, qa3, &smem.kv.q[q_ld_r][q_ld_c ^ (q_ld_r & 7u)]);

                uint32_t kb0, kb1, kb2, kb3;
                const uint32_t k_ld_c = k_step * 2u + ((lane >> 3) & 1u);
                ldmatrix_x4(kb0, kb1, kb2, kb3, &smem.kv.k[k_ld_r][k_ld_c ^ (k_ld_r & 7u)]);
                mma_m16n8k16_bf16_f32(s0_0, s1_0, d2, d3, qa0, qa1, qa2, qa3, kb0, kb1);
                mma_m16n8k16_bf16_f32(s0_1, s1_1, d2, d3, qa0, qa1, qa2, qa3, kb2, kb3);
            }

            const bool far_past = (k_base_my + 15u + INK2_REL_EXTENT <= base);
            if (far_past) {
                s0_0 *= INK2_INV_SQRT_D; s1_0 *= INK2_INV_SQRT_D;
                s0_1 *= INK2_INV_SQRT_D; s1_1 *= INK2_INV_SQRT_D;
                const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
                const float nm0    = fmaxf(m_max0, tm0);
                const float al0    = (l_sum0 > 0.0f) ? exp2f((m_max0 - nm0) * INK2_LOG2E) : 0.0f;
                const float nm0_l2 = nm0 * INK2_LOG2E;
                s0_0 = exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2));
                s1_0 = exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2));
                s0_1 = exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2));
                s1_1 = exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2));
                l_sum0 = fmaf(l_sum0, al0, quad_sum((s0_0 + s1_0) + (s0_1 + s1_1)));
                m_max0 = nm0;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 16u; ++nt) { o0[nt] *= al0; o1[nt] *= al0; }
            } else {
                const uint32_t row0  = group_id;
                const bool valid0    = (row0 < K_ver);
                const uint32_t qpos0 = base + row0;
                const __nv_bfloat16* relp0 = valid0
                    ? (rel_logits + ((size_t)(b * K_ver + row0) * INK2_HQ + h) * INK2_REL_EXTENT)
                    : nullptr;
                const uint32_t kp0_e = k_base_my + tid_in_group * 2u;
                const uint32_t kp0_o = kp0_e + 1u;
                const uint32_t kp1_e = kp0_e + 8u;
                const uint32_t kp1_o = kp1_e + 1u;

                auto mask_rel = [](float raw, bool val, uint32_t qpos, uint32_t kp, const __nv_bfloat16* relp) -> float {
                    if (!val || kp > qpos) return -FLT_MAX;
                    float sc = raw * INK2_INV_SQRT_D;
                    const uint32_t dist = qpos - kp;
                    if (dist < INK2_REL_EXTENT) sc += bf16_to_f32(relp[dist]);
                    return sc;
                };
                s0_0 = mask_rel(s0_0, valid0, qpos0, kp0_e, relp0);
                s1_0 = mask_rel(s1_0, valid0, qpos0, kp0_o, relp0);
                s0_1 = mask_rel(s0_1, valid0, qpos0, kp1_e, relp0);
                s1_1 = mask_rel(s1_1, valid0, qpos0, kp1_o, relp0);

                const float tm0    = quad_max(fmaxf(fmaxf(s0_0, s1_0), fmaxf(s0_1, s1_1)));
                const bool active0 = (tm0 > -1.0e30f);
                const float nm0    = active0 ? fmaxf(m_max0, tm0) : m_max0;
                const float al0    = (active0 && l_sum0 > 0.0f) ? exp2f((m_max0 - nm0) * INK2_LOG2E) : (active0 ? 0.0f : 1.0f);
                const float nm0_l2 = nm0 * INK2_LOG2E;
                s0_0 = (s0_0 > -1.0e30f) ? exp2f(fmaf(s0_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
                s1_0 = (s1_0 > -1.0e30f) ? exp2f(fmaf(s1_0, INK2_LOG2E, -nm0_l2)) : 0.0f;
                s0_1 = (s0_1 > -1.0e30f) ? exp2f(fmaf(s0_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
                s1_1 = (s1_1 > -1.0e30f) ? exp2f(fmaf(s1_1, INK2_LOG2E, -nm0_l2)) : 0.0f;
                const float rs0 = quad_sum((s0_0 + s1_0) + (s0_1 + s1_1));
                if (active0) {
                    l_sum0 = fmaf(l_sum0, al0, rs0);
                    m_max0 = nm0;
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 16u; ++nt) { o0[nt] *= al0; o1[nt] *= al0; }
                }
            }

            const uint32_t pa0 = pack_bf16x2_rn(s0_0, s1_0);
            const uint32_t pa2 = pack_bf16x2_rn(s0_1, s1_1);
            const uint32_t v_ld_r = wg * 16u + (lane & 15u);

            #pragma unroll
            for (uint32_t dt = 0u; dt < 8u; ++dt) {
                uint32_t vb0, vb1, vb2, vb3;
                const uint32_t v_ld_c = dt * 2u + (lane >> 4);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &smem.kv.v[v_ld_r][v_ld_c ^ (v_ld_r & 7u)]);
                mma_m16n8k16_bf16_f32(o0[dt * 2u],      o1[dt * 2u],      d2, d3,
                                      pa0, 0u, pa2, 0u, vb0, vb1);
                mma_m16n8k16_bf16_f32(o0[dt * 2u + 1u], o1[dt * 2u + 1u], d2, d3,
                                      pa0, 0u, pa2, 0u, vb2, vb3);
            }
        }
        __syncthreads();
    }

    const uint32_t row0 = group_id;
    const bool valid0   = (row0 < K_ver);
    const uint32_t m0   = b * K_ver + row0;
    if (wg == 1u && valid0) {
        if (tid_in_group == 0u) {
            smem.merge.m[gqa][row0] = m_max0;
            smem.merge.l[gqa][row0] = l_sum0;
        }
        #pragma unroll
        for (uint32_t nt = 0u; nt < 16u; ++nt) {
            *(float2*)(&smem.merge.o[gqa][row0][nt * 8u + tid_in_group * 2u]) = make_float2(o0[nt], o1[nt]);
        }
    }
    __syncthreads();

    if (wg == 0u && valid0) {
        const float m_o = smem.merge.m[gqa][row0];
        const float l_o = smem.merge.l[gqa][row0];
        if constexpr (USE_SPLITK) {
            float gm = -FLT_MAX, gl = 0.0f, s0 = 0.0f, s1 = 0.0f;
            if (l_sum0 > 0.0f || l_o > 0.0f) {
                gm = (l_sum0 > 0.0f && l_o > 0.0f) ? fmaxf(m_max0, m_o) : ((l_sum0 > 0.0f) ? m_max0 : m_o);
                s0 = (l_sum0 > 0.0f) ? exp2f((m_max0 - gm) * INK2_LOG2E) : 0.0f;
                s1 = (l_o > 0.0f)    ? exp2f((m_o    - gm) * INK2_LOG2E) : 0.0f;
                gl = l_sum0 * s0 + l_o * s1;
            }
            float* dst = g_verify_attn_partial + (((size_t)m0 * INK2_HQ + h) * n_splits + split) * 132u;
            if (tid_in_group == 0u) { dst[0] = gm; dst[1] = gl; }
            #pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) {
                const float2 r1 = *(const float2*)(&smem.merge.o[gqa][row0][nt * 8u + tid_in_group * 2u]);
                *(float2*)(dst + 4u + nt * 8u + tid_in_group * 2u) =
                    make_float2(fmaf(o0[nt], s0, r1.x * s1), fmaf(o1[nt], s0, r1.y * s1));
            }
        } else {
            const float sink_m = sinks[(size_t)m0 * INK2_HQ + h];
            float gm = sink_m;
            if (l_sum0 > 0.0f) gm = fmaxf(gm, m_max0);
            if (l_o > 0.0f)    gm = fmaxf(gm, m_o);
            const float s_sink = exp2f((sink_m - gm) * INK2_LOG2E);
            const float s0     = (l_sum0 > 0.0f) ? exp2f((m_max0 - gm) * INK2_LOG2E) : 0.0f;
            const float s1     = (l_o > 0.0f)    ? exp2f((m_o    - gm) * INK2_LOG2E) : 0.0f;
            const float inv_l  = 1.0f / (s_sink + l_sum0 * s0 + l_o * s1);
            const size_t base_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + tid_in_group * 2u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) {
                const float2 r1   = *(const float2*)(&smem.merge.o[gqa][row0][nt * 8u + tid_in_group * 2u]);
                const float v0    = fmaf(o0[nt], s0, r1.x * s1) * inv_l;
                const float v1    = fmaf(o1[nt], s0, r1.y * s1) * inv_l;
                const size_t off  = base_off + nt * 8u;
                const uint32_t gr = *(const uint32_t*)(gate + off);
                *(uint32_t*)(out + off) = pack_bf16x2_rn(
                    v0 * dev_sigmoid(bf16x2_lo_f32(gr)),
                    v1 * dev_sigmoid(bf16x2_hi_f32(gr)));
            }
        }
    }
}

void launch_attn_full_verify_batch_k(const __nv_bfloat16* d_q,
                                     const __nv_bfloat16* d_pool_k,
                                     const __nv_bfloat16* d_pool_v,
                                     uint32_t full_idx,
                                     const int32_t* d_page_tables,
                                     uint32_t max_pages_per_seq,
                                     const __nv_bfloat16* d_rel_logits,
                                     const float* d_sinks,
                                     const __nv_bfloat16* d_gate,
                                     const uint32_t* d_slot_ids,
                                     const uint32_t* d_base_pos,
                                     __nv_bfloat16* d_out,
                                     uint32_t B,
                                     uint32_t K_ver,
                                     cudaStream_t stream) {
    if (B == 0u || K_ver == 0u || K_ver > 16u) return;
    const uint32_t n_splits = verify_full_tc_splits_batch_k(B, K_ver);
    if (K_ver <= 8u) {
        if (B <= 3u) {
            dim3 g1(INK2_HKV, B, n_splits);
            k_attn_full_verify_batch_k_tc<false, true><<<g1, 96, 0, stream>>>(
                d_q, d_pool_k, d_pool_v, nullptr, nullptr,
                full_idx, d_page_tables, max_pages_per_seq,
                d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out,
                n_splits, B, K_ver);
            dim3 g2(INK2_HQ, B * K_ver);
            k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * K_ver);
        } else if (n_splits > 1u) {
            dim3 g1(INK2_HKV, B, n_splits);
            k_attn_full_verify_batch_k_tc_w6<false, true><<<g1, 192, 0, stream>>>(
                d_q, d_pool_k, d_pool_v, nullptr, nullptr,
                full_idx, d_page_tables, max_pages_per_seq,
                d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out,
                n_splits, B, K_ver);
            dim3 g2(INK2_HQ, B * K_ver);
            k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * K_ver);
        } else {
            dim3 g1(INK2_HKV, B, 1u);
            k_attn_full_verify_batch_k_tc_w6<false, false><<<g1, 192, 0, stream>>>(
                d_q, d_pool_k, d_pool_v, nullptr, nullptr,
                full_idx, d_page_tables, max_pages_per_seq,
                d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out,
                1u, B, K_ver);
        }
    } else {
        const bool can_split = (n_splits > 1u) &&
            ((size_t)B * K_ver * INK2_HQ * n_splits <= INK2_VERIFY_PARTIAL_MAX);
        if (can_split) {
            dim3 g1(INK2_HKV, B, n_splits);
            k_attn_full_verify_tc<false, true, false><<<g1, 192, 0, stream>>>(
                d_q, d_pool_k, d_pool_v, nullptr, nullptr,
                full_idx, d_page_tables, max_pages_per_seq,
                d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out,
                n_splits, B, K_ver);
            dim3 g2(INK2_HQ, B * K_ver);
            k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * K_ver);
        } else {
            dim3 g1(INK2_HKV, B, 1u);
            k_attn_full_verify_tc<false, false, false><<<g1, 192, 0, stream>>>(
                d_q, d_pool_k, d_pool_v, nullptr, nullptr,
                full_idx, d_page_tables, max_pages_per_seq,
                d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out,
                1u, B, K_ver);
        }
    }
}

void launch_attn_full_verify_batch_k_fp8_g32(const __nv_bfloat16* d_q,
                                             const __nv_fp8_e4m3* d_pool_k_fp8,
                                             const __nv_fp8_e4m3* d_pool_v_fp8,
                                             const __half* d_pool_k_scale,
                                             const __half* d_pool_v_scale,
                                             uint32_t full_idx,
                                             const int32_t* d_page_tables,
                                             uint32_t max_pages_per_seq,
                                             const __nv_bfloat16* d_rel_logits,
                                             const float* d_sinks,
                                             const __nv_bfloat16* d_gate,
                                             const uint32_t* d_slot_ids,
                                             const uint32_t* d_base_pos,
                                             __nv_bfloat16* d_out,
                                             uint32_t B,
                                             uint32_t K_ver,
                                             cudaStream_t stream) {
    if (B == 0u || K_ver == 0u || K_ver > 16u) return;
    const uint32_t n_splits = verify_full_tc_splits_batch_k(B, K_ver);
    if (K_ver <= 8u) {
        if (B <= 3u) {
            dim3 g1(INK2_HKV, B, n_splits);
            k_attn_full_verify_batch_k_tc<true, true><<<g1, 96, 0, stream>>>(
                d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
                full_idx, d_page_tables, max_pages_per_seq,
                d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out,
                n_splits, B, K_ver);
            dim3 g2(INK2_HQ, B * K_ver);
            k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * K_ver);
        } else if (n_splits > 1u) {
            dim3 g1(INK2_HKV, B, n_splits);
            k_attn_full_verify_batch_k_tc_w6<true, true><<<g1, 192, 0, stream>>>(
                d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
                full_idx, d_page_tables, max_pages_per_seq,
                d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out,
                n_splits, B, K_ver);
            dim3 g2(INK2_HQ, B * K_ver);
            k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * K_ver);
        } else {
            dim3 g1(INK2_HKV, B, 1u);
            k_attn_full_verify_batch_k_tc_w6<true, false><<<g1, 192, 0, stream>>>(
                d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
                full_idx, d_page_tables, max_pages_per_seq,
                d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out,
                1u, B, K_ver);
        }
    } else {
        const bool can_split = (n_splits > 1u) &&
            ((size_t)B * K_ver * INK2_HQ * n_splits <= INK2_VERIFY_PARTIAL_MAX);
        if (can_split) {
            dim3 g1(INK2_HKV, B, n_splits);
            k_attn_full_verify_tc<true, true, false><<<g1, 192, 0, stream>>>(
                d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
                full_idx, d_page_tables, max_pages_per_seq,
                d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out,
                n_splits, B, K_ver);
            dim3 g2(INK2_HQ, B * K_ver);
            k_attn_verify_splitk_reduce<<<g2, 32, 0, stream>>>(d_sinks, d_gate, d_out, n_splits, B * K_ver);
        } else {
            dim3 g1(INK2_HKV, B, 1u);
            k_attn_full_verify_tc<true, false, false><<<g1, 192, 0, stream>>>(
                d_q, d_pool_k_fp8, d_pool_v_fp8, d_pool_k_scale, d_pool_v_scale,
                full_idx, d_page_tables, max_pages_per_seq,
                d_rel_logits, d_sinks, d_gate, d_slot_ids, d_base_pos, d_out,
                1u, B, K_ver);
        }
    }
}

/* 20G. Zero-sync 1-CTA On-Device Greedy Speculative Acceptance Kernel
 *      Supports B=1 (K_ver in 1..16) and B<=32 (K_ver in {4, 8}); REG <= 32, STACK:0 LOCAL:0. */
__global__ void __launch_bounds__(32) k_spec_accept_greedy_k(
    const int32_t* __restrict__ draft_toks,
    uint32_t draft_stride,
    const int32_t* __restrict__ target_argmax,
    const uint32_t* __restrict__ max_emit,
    int32_t* __restrict__ out_tokens,
    uint32_t out_stride,
    uint32_t* __restrict__ accept_lens,
    uint32_t* __restrict__ total_drafted_acc,
    uint32_t B,
    uint32_t K_ver,
    int32_t eos_token_id,
    uint32_t ignore_eos_mask)
{
    const uint32_t lane = threadIdx.x;
    uint32_t sum_checked  = 0u;
    uint32_t sum_accepted = 0u;

    for (uint32_t b = lane; b < B; b += 32u) {
        uint32_t limit = K_ver;
        if (max_emit) {
            const uint32_t me = max_emit[b];
            if (me < limit) limit = me;
        }
        if (limit < 1u) limit = 1u;

        const uint32_t checked = limit - 1u;
        const bool slot_ignore_eos = ((b < 32u) && (((ignore_eos_mask >> b) & 1u) != 0u));
        const int32_t* d_row   = draft_toks    + (size_t)b * draft_stride;
        const int32_t* t_row   = target_argmax + (size_t)b * K_ver;
        int32_t*       o_row   = out_tokens    + (size_t)b * out_stride;

        uint32_t accepted    = 0u;
        uint32_t checked_eff = checked;
        uint32_t emit_len    = 0u;
        bool     matched_all = true;

        for (uint32_t k = 0u; k < checked; ++k) {
            const int32_t t_tok = t_row[k];
            o_row[k] = t_tok;
            if (t_tok == d_row[k + 1u]) {
                ++accepted;
                if (!slot_ignore_eos && eos_token_id >= 0 && t_tok == eos_token_id) {
                    checked_eff = k + 1u;
                    emit_len    = k + 1u;
                    matched_all = false;
                    break;
                }
            } else {
                emit_len    = k + 1u;
                matched_all = false;
                break;
            }
        }
        if (matched_all) {
            o_row[checked] = t_row[checked];
            emit_len       = checked + 1u;
        }

        accept_lens[b] = emit_len;
        sum_checked   += checked_eff;
        sum_accepted  += accepted;
    }

    if (total_drafted_acc) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_checked  += __shfl_down_sync(0xffffffffu, sum_checked,  off);
            sum_accepted += __shfl_down_sync(0xffffffffu, sum_accepted, off);
        }
        if (lane == 0u) {
            total_drafted_acc[0] = sum_checked;
            total_drafted_acc[1] = sum_accepted;
        }
    }
}

void launch_spec_accept_greedy_k(const int32_t* d_draft_toks,
                                 uint32_t draft_stride,
                                 const int32_t* d_target_argmax,
                                 const uint32_t* d_max_emit,
                                 int32_t* d_out_tokens,
                                 uint32_t out_stride,
                                 uint32_t* d_accept_lens,
                                 uint32_t* d_total_drafted_acc,
                                 uint32_t B,
                                 uint32_t K_ver,
                                 cudaStream_t stream,
                                 int32_t eos_token_id,
                                 uint32_t ignore_eos_mask) {
    if (B == 0u || K_ver == 0u) return;
    k_spec_accept_greedy_k<<<1, 32, 0, stream>>>(
        d_draft_toks, draft_stride, d_target_argmax, d_max_emit,
        d_out_tokens, out_stride, d_accept_lens, d_total_drafted_acc,
        B, K_ver, eos_token_id, ignore_eos_mask);
}

/* ============================================================================
 * 21. Zero-D2H GPU Stochastic + Presence-Penalty Sampler, Mixed Batch
 *     Speculative Rejection, and Runtime .svec Activation Steering Kernels
 *     (STACK:0 LOCAL:0 across 100% of kernels; CUDA-Graph safe)
 * ============================================================================ */

static constexpr uint32_t S21_THREADS       = 256u;
static constexpr uint32_t S21_WARPS         = 8u;
static constexpr uint32_t S21_MAX_CAND      = 1024u;
static constexpr uint32_t S21_SPEC_MAX_ROWS = 512u; /* up to B=32 x K_ver=16 */
static constexpr int32_t  S21_INT_MAX       = 0x7FFFFFFF;
static constexpr double   S21_MASS_ONE      = 1099511627776.0; /* 2^40 */

/* Module-scope static device scratch for mixed speculative row results (2.5 KiB, zero leak) */
static __device__ int32_t g_s21_spec_row_tok[S21_SPEC_MAX_ROWS];
static __device__ uint8_t g_s21_spec_row_acc[S21_SPEC_MAX_ROWS];

/* --- 21.0 Shared Device Primitives (100% register / SMEM, zero local memory) --- */

static __device__ __forceinline__ float s21_neg_inf() {
    return __uint_as_float(0xFF800000u);
}

static __device__ __forceinline__ uint32_t s21_float_order_key(float x) {
    if (isnan(x)) x = s21_neg_inf();
    const uint32_t u = __float_as_uint(x);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static __device__ __forceinline__ float s21_order_key_to_float(uint32_t key) {
    const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(key ^ mask);
}

static __device__ __forceinline__ uint32_t s21_radix_pass_mask(int shift) {
    return (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
}

static __device__ __forceinline__ unsigned long long s21_fixed_mass_u64(float p) {
    if (p <= 0.0f || isnan(p)) return 0ULL;
    const double scaled = (double)p * S21_MASS_ONE;
    return (scaled >= (double)(1ULL << 62)) ? (1ULL << 62) : (unsigned long long)scaled;
}

/* Textbook Philox-4x32-10 PRNG (Salmon et al., SC '11) */
static __device__ __forceinline__ uint4 s21_philox4x32_10(uint64_t seed, uint64_t counter) {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    uint32_t c0 = (uint32_t)(counter & 0xFFFFFFFFull);
    uint32_t c1 = (uint32_t)(counter >> 32);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    uint32_t k1 = (uint32_t)(seed >> 32);

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(M0, c0);
        const uint32_t lo0 = M0 * c0;
        const uint32_t hi1 = __umulhi(M1, c2);
        const uint32_t lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return make_uint4(c0, c1, c2, c3);
}

static __device__ __forceinline__ double s21_philox_u01_f64(uint64_t seed, uint64_t counter) {
    const uint4 r = s21_philox4x32_10(seed, counter);
    const uint64_t bits = ((uint64_t)r.x) | (((uint64_t)r.y) << 32);
    return (double)(bits >> 11) * (1.0 / 9007199254740992.0);
}

static __device__ __forceinline__ bool s21_is_greedy(const Ink2GpuSamplingParam& p) {
    return !(p.temperature > 0.0f) || !isfinite(p.temperature) || (p.top_k == 1u);
}

static __device__ __forceinline__ bool s21_is_topk(const Ink2GpuSamplingParam& p, uint32_t V) {
    return !s21_is_greedy(p) && (p.top_k > 1u) && (p.top_k < V);
}

static __device__ __forceinline__ bool s21_is_minp(const Ink2GpuSamplingParam& p) {
    return !s21_is_greedy(p) && isfinite(p.min_p) && (p.min_p > 0.0f) && (p.min_p < 1.0f);
}

static __device__ __forceinline__ bool s21_is_topp(const Ink2GpuSamplingParam& p) {
    return !s21_is_greedy(p) && isfinite(p.top_p) && (p.top_p > 0.0f) && (p.top_p < 1.0f);
}

static __device__ __forceinline__ float s21_centered_scaled(float x, float xmax, float temp) {
    const float diff = x - xmax;
    if (diff == 0.0f) return 0.0f;
    return diff / temp;
}

static __device__ __forceinline__ bool s21_better_pair(float v, int32_t idx, float bv, int32_t bi) {
    return (v > bv) || (v == bv && idx < bi);
}

static __device__ __forceinline__ void s21_update_best(float v, int32_t idx, float& bv, int32_t& bi) {
    if (s21_better_pair(v, idx, bv, bi)) {
        bv = v;
        bi = idx;
    }
}

static __device__ __forceinline__ void s21_warp_argmax(float& v, int32_t& idx) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov   = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, o);
        s21_update_best(ov, oi, v, idx);
    }
}

static __device__ __forceinline__ double s21_warp_sum_f64(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

static __device__ __forceinline__ uint32_t s21_warp_sum_u32(uint32_t v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

struct S21SamplerSmem {
    union {
        struct {
            float   cand_x[S21_MAX_CAND];
            int32_t cand_id[S21_MAX_CAND];
        } c;
        struct {
            uint32_t           hist32[256];
            unsigned long long hist64[256];
            double             thr_sum[S21_THREADS];
        } r;
        struct {
            float   warp_v[S21_WARPS * INK2_LEVIATHAN_MAX_K];
            int32_t warp_id[S21_WARPS * INK2_LEVIATHAN_MAX_K];
            float   top_v[INK2_LEVIATHAN_MAX_K];
            int32_t top_id[INK2_LEVIATHAN_MAX_K];
            float   top_z[INK2_LEVIATHAN_MAX_K];
            double  top_w[INK2_LEVIATHAN_MAX_K];
        } t20;
    } u;
    float    red_f[S21_WARPS];
    int32_t  red_i[S21_WARPS];
    double   red_d[S21_WARPS];
    uint32_t red_u[S21_WARPS];
    int32_t  wave_toks[16];
    int32_t  q_id[INK2_LEVIATHAN_MAX_K];
    double   q_norm[INK2_LEVIATHAN_MAX_K];
    double   q_chosen;
    uint64_t q_bloom0;
    uint64_t q_bloom1;
    uint32_t q_keff;
    uint32_t use_q_res;
    double   z_s_saved;
    uint32_t cand_cnt;
    uint32_t overflow;
    float    cur_xmax;
    float    z_lo;
    float    final_xmax;
    int32_t  final_argmax;
    uint32_t has_finite;
    double   z_all;
    uint32_t kth_key;
    uint32_t kth_max_vid;
    uint32_t minp_z_key;
    uint32_t topp_z_key;
    uint32_t topp_max_vid;
    uint32_t topp_nocut;
    uint32_t fast_done;
    uint32_t win_tid;
    double   win_rem;
    int32_t  out_tok;
    uint8_t  out_acc;
};

static __device__ __forceinline__ void s21_load_draft_dist(
    const Ink2DraftDist* __restrict__ q_dist,
    int32_t draft_cand,
    S21SamplerSmem& sm)
{
    sm.q_keff   = 0u;
    sm.q_chosen = 1.0;
    sm.q_bloom0 = 0ull;
    sm.q_bloom1 = 0ull;
    if (q_dist == nullptr || draft_cand < 0) return;
    const uint32_t ke = q_dist->k_eff;
    if (ke == 0u || ke > INK2_LEVIATHAN_MAX_K) return;
    if (q_dist->chosen_tok != draft_cand) return;
    const float cp = q_dist->chosen_prob;
    if (!isfinite(cp) || !(cp > 0.0f)) return;

    uint32_t uniq = 0u;
    double q_sum = 0.0;
    uint64_t b0 = 0ull, b1 = 0ull;
    for (uint32_t m = 0u; m < ke; ++m) {
        const int32_t id = q_dist->cand_id[m];
        const float   pr = q_dist->cand_prob[m];
        if (id < 0 || !isfinite(pr) || !(pr > 0.0f)) continue;
        q_sum += (double)pr;
        bool found = false;
        for (uint32_t u = 0u; u < uniq; ++u) {
            if (sm.q_id[u] == id) {
                sm.q_norm[u] += (double)pr;
                found = true;
                break;
            }
        }
        if (!found) {
            sm.q_id[uniq]   = id;
            sm.q_norm[uniq] = (double)pr;
            ++uniq;
            const uint32_t uid = (uint32_t)id;
            b0 |= (1ull << (uid & 63u));
            b1 |= (1ull << ((uid >> 6) & 63u));
        }
    }
    if (uniq == 0u || !(q_sum > 0.0)) return;
    const double inv_q = 1.0 / q_sum;
    for (uint32_t u = 0u; u < uniq; ++u) sm.q_norm[u] *= inv_q;
    sm.q_keff   = uniq;
    sm.q_chosen = fmax((double)cp * inv_q, 1e-30);
    sm.q_bloom0 = b0;
    sm.q_bloom1 = b1;
}

static __device__ __forceinline__ double s21_lookup_q(int32_t id, const S21SamplerSmem& sm) {
    if (sm.q_keff == 0u || id < 0) return 0.0;
    const uint32_t uid = (uint32_t)id;
    if (((sm.q_bloom0 >> (uid & 63u)) & 1ull) == 0ull ||
        ((sm.q_bloom1 >> ((uid >> 6) & 63u)) & 1ull) == 0ull) {
        return 0.0;
    }
    for (uint32_t j = 0u; j < sm.q_keff; ++j) {
        if (sm.q_id[j] == id) return sm.q_norm[j];
    }
    return 0.0;
}

/* Branchless __shfl_up_sync insert of (cv, cid) into warp-resident sorted Top-K (K <= 20) */
static __device__ __forceinline__ void s21_warp_top20_insert_known(
    float& my_v, int32_t& my_id, float& tau_v, int32_t& tau_id,
    uint32_t lane, uint32_t K, float cv, int32_t cid)
{
    const bool beat = (lane < K) && s21_better_pair(cv, cid, my_v, my_id);
    const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, beat);
    if (bmask == 0u) return;
    const uint32_t pos   = (uint32_t)__ffs((int)bmask) - 1u;
    const float   up_v   = __shfl_up_sync(0xFFFFFFFFu, my_v, 1u);
    const int32_t up_id  = __shfl_up_sync(0xFFFFFFFFu, my_id, 1u);
    if (lane == pos) {
        my_v  = cv;
        my_id = cid;
    } else if (lane > pos && lane < K) {
        my_v  = up_v;
        my_id = up_id;
    }
    tau_v  = __shfl_sync(0xFFFFFFFFu, my_v,  (int)(K - 1u));
    tau_id = __shfl_sync(0xFFFFFFFFu, my_id, (int)(K - 1u));
}

/* Drain all lanes in warp holding a finite candidate (x, id) better than (tau_v, tau_id) */
static __device__ __forceinline__ void s21_warp_try_insert_lanes(
    float& my_v, int32_t& my_id, float& tau_v, int32_t& tau_id,
    uint32_t lane, uint32_t K, float x, int32_t id)
{
    uint32_t m = __ballot_sync(0xFFFFFFFFu,
        isfinite(x) && s21_better_pair(x, id, tau_v, tau_id));
    while (m != 0u) {
        const uint32_t src = (uint32_t)__ffs((int)m) - 1u;
        m &= (m - 1u);
        const float   cv  = __shfl_sync(0xFFFFFFFFu, x,  (int)src);
        const int32_t cid = __shfl_sync(0xFFFFFFFFu, id, (int)src);
        if (s21_better_pair(cv, cid, tau_v, tau_id)) {
            s21_warp_top20_insert_known(my_v, my_id, tau_v, tau_id, lane, K, cv, cid);
        }
    }
}

/* Provably conservative raw-logit lower bound for monotone softcap (30*tanh(x/30)):
 * every finite raw < raw_lb satisfies dev_softcap(raw) - min(pen, 0) < tau_v strictly in IEEE-754 FP32. */
static __device__ __forceinline__ float s21_softcap_raw_lb(float tau_v, float pen) {
    const float neg_pen = (pen < 0.0f) ? pen : 0.0f;
    const float t_check = tau_v + neg_pen;
    if (!(t_check > -29.99f) || !(t_check < 29.99f)) return s21_neg_inf();
    const float cand = INK2_LOGIT_SOFTCAP * atanhf(t_check / INK2_LOGIT_SOFTCAP) - 0.05f;
    if (isfinite(cand) && (dev_softcap(cand, INK2_LOGIT_SOFTCAP) - neg_pen) < tau_v) {
        return cand;
    }
    return s21_neg_inf();
}

static __device__ __forceinline__ void s21_block_argmax(
    float bv, int32_t bi, S21SamplerSmem& sm, float& out_v, int32_t& out_i)
{
    s21_warp_argmax(bv, bi);
    if ((threadIdx.x & 31u) == 0u) {
        sm.red_f[threadIdx.x >> 5] = bv;
        sm.red_i[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    float cbv   = sm.red_f[0];
    int32_t cbi = sm.red_i[0];
    #pragma unroll
    for (uint32_t w = 1u; w < S21_WARPS; ++w) {
        s21_update_best(sm.red_f[w], sm.red_i[w], cbv, cbi);
    }
    out_v = cbv;
    out_i = cbi;
    __syncthreads();
}

static __device__ __forceinline__ double s21_block_sum_f64(double v, S21SamplerSmem& sm) {
    v = s21_warp_sum_f64(v);
    if ((threadIdx.x & 31u) == 0u) sm.red_d[threadIdx.x >> 5] = v;
    __syncthreads();
    double s = 0.0;
    #pragma unroll
    for (uint32_t w = 0u; w < S21_WARPS; ++w) s += sm.red_d[w];
    __syncthreads();
    return s;
}

static __device__ __forceinline__ uint32_t s21_block_sum_u32(uint32_t v, S21SamplerSmem& sm) {
    v = s21_warp_sum_u32(v);
    if ((threadIdx.x & 31u) == 0u) sm.red_u[threadIdx.x >> 5] = v;
    __syncthreads();
    uint32_t s = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < S21_WARPS; ++w) s += sm.red_u[w];
    __syncthreads();
    return s;
}

static __device__ __forceinline__ uint32_t s21_block_excl_scan_u32(uint32_t v, S21SamplerSmem& sm, uint32_t& total_out) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    uint32_t x = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, x, off);
        if (lane >= (uint32_t)off) x += n;
    }
    if (lane == 31u) sm.red_u[warp] = x;
    __syncthreads();
    uint32_t warp_off = 0u;
    uint32_t tot      = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < S21_WARPS; ++w) {
        if (w < warp) warp_off += sm.red_u[w];
        tot += sm.red_u[w];
    }
    total_out = tot;
    __syncthreads();
    return warp_off + (x - v);
}

/* Presence helper with O(1) 64-bit bloom filter over wave-accepted tokens */
struct S21PresenceView {
    const uint32_t* pbits;
    uint32_t        words;
    float           pen;
    const int32_t*  s_wave;
    uint32_t        n_wave;
    uint64_t        wave_bloom;

    __device__ __forceinline__ uint32_t word_for(uint32_t word_idx) const {
        uint32_t w = (pbits != nullptr && word_idx < words) ? pbits[word_idx] : 0u;
        if (n_wave > 0u && ((wave_bloom >> (word_idx & 63u)) & 1ull) != 0ull) {
            for (uint32_t i = 0u; i < n_wave; ++i) {
                const int32_t t = s_wave[i];
                if (t >= 0 && ((uint32_t)t >> 5) == word_idx) {
                    w |= (1u << ((uint32_t)t & 31u));
                }
            }
        }
        return w;
    }

    template <bool APPLY_SOFTCAP>
    __device__ __forceinline__ float eval_with_word(float raw, uint32_t v, uint32_t word) const {
        float x = APPLY_SOFTCAP ? dev_softcap(raw, INK2_LOGIT_SOFTCAP) : raw;
        if (pen != 0.0f && isfinite(x)) {
            if (((word >> (v & 31u)) & 1u) != 0u) x -= pen;
        }
        return x;
    }

    template <bool APPLY_SOFTCAP>
    __device__ __forceinline__ float eval_scalar(float raw, uint32_t v) const {
        float x = APPLY_SOFTCAP ? dev_softcap(raw, INK2_LOGIT_SOFTCAP) : raw;
        if (pen != 0.0f && isfinite(x)) {
            const uint32_t word = word_for(v >> 5);
            if (((word >> (v & 31u)) & 1u) != 0u) x -= pen;
        }
        return x;
    }
};

/* Alignment-safe quad load at 4-aligned element offset `idx` (row can be 16B, 8B, or 4B aligned) */
static __device__ __forceinline__ float4 s21_load_quad_full(const float* __restrict__ row, uint32_t idx, uint32_t align_mode) {
    if (align_mode == 2u) {
        return *(const float4*)(row + idx);
    } else if (align_mode == 1u) {
        const float2 a = *(const float2*)(row + idx);
        const float2 b = *(const float2*)(row + idx + 2u);
        return make_float4(a.x, a.y, b.x, b.y);
    } else {
        return make_float4(row[idx + 0u], row[idx + 1u], row[idx + 2u], row[idx + 3u]);
    }
}

static __device__ __forceinline__ float4 s21_load_quad_partial(const float* __restrict__ row, uint32_t idx, uint32_t V) {
    const float ninf = s21_neg_inf();
    return make_float4((idx + 0u < V) ? row[idx + 0u] : ninf,
                       (idx + 1u < V) ? row[idx + 1u] : ninf,
                       (idx + 2u < V) ? row[idx + 2u] : ninf,
                       (idx + 3u < V) ? row[idx + 3u] : ninf);
}

template <bool APPLY_SOFTCAP>
static __device__ __forceinline__ float4 s21_apply_quad(
    float4 raw, uint32_t base, uint32_t V, const S21PresenceView& pv, bool full_quad)
{
    const float ninf = s21_neg_inf();
    const uint32_t word = (pv.pen != 0.0f) ? pv.word_for(base >> 5) : 0u;
    float4 out;
    out.x = (full_quad || base + 0u < V) ? pv.eval_with_word<APPLY_SOFTCAP>(raw.x, base + 0u, word) : ninf;
    out.y = (full_quad || base + 1u < V) ? pv.eval_with_word<APPLY_SOFTCAP>(raw.y, base + 1u, word) : ninf;
    out.z = (full_quad || base + 2u < V) ? pv.eval_with_word<APPLY_SOFTCAP>(raw.z, base + 2u, word) : ninf;
    out.w = (full_quad || base + 3u < V) ? pv.eval_with_word<APPLY_SOFTCAP>(raw.w, base + 3u, word) : ninf;
    return out;
}

/* In-place SMEM compaction of u.c.cand_x/id[0..cand_cnt) keeping z >= z_cut (zero local memory!) */
static __device__ __forceinline__ void s21_compact_cands(S21SamplerSmem& sm, float xmax, float temp, float z_cut) {
    const uint32_t n   = sm.cand_cnt;
    const uint32_t tid = threadIdx.x;

    float   kx0 = 0.0f, kx1 = 0.0f, kx2 = 0.0f, kx3 = 0.0f;
    int32_t ki0 = 0,    ki1 = 0,    ki2 = 0,    ki3 = 0;
    uint32_t cnt = 0u;

    auto check_slot = [&](uint32_t idx) {
        if (idx < n) {
            const float x = sm.u.c.cand_x[idx];
            if (s21_centered_scaled(x, xmax, temp) >= z_cut) {
                const int32_t id = sm.u.c.cand_id[idx];
                if (cnt == 0u)      { kx0 = x; ki0 = id; }
                else if (cnt == 1u) { kx1 = x; ki1 = id; }
                else if (cnt == 2u) { kx2 = x; ki2 = id; }
                else                { kx3 = x; ki3 = id; }
                ++cnt;
            }
        }
    };
    check_slot(tid + 0u);
    check_slot(tid + 256u);
    check_slot(tid + 512u);
    check_slot(tid + 768u);

    uint32_t new_n = 0u;
    const uint32_t off = s21_block_excl_scan_u32(cnt, sm, new_n);

    if (cnt > 0u) { sm.u.c.cand_x[off + 0u] = kx0; sm.u.c.cand_id[off + 0u] = ki0; }
    if (cnt > 1u) { sm.u.c.cand_x[off + 1u] = kx1; sm.u.c.cand_id[off + 1u] = ki1; }
    if (cnt > 2u) { sm.u.c.cand_x[off + 2u] = kx2; sm.u.c.cand_id[off + 2u] = ki2; }
    if (cnt > 3u) { sm.u.c.cand_x[off + 3u] = kx3; sm.u.c.cand_id[off + 3u] = ki3; }
    if (tid == 0u) sm.cand_cnt = new_n;
    __syncthreads();
}

/* Parallel bitonic sort of u.c.cand_x/id[0..n-1] descending by value, ascending by token id */
static __device__ __forceinline__ void s21_bitonic_sort_cands(S21SamplerSmem& sm, uint32_t n) {
    if (n <= 1u) return;
    uint32_t np2 = 1u;
    while (np2 < n) np2 <<= 1;

    const float ninf = s21_neg_inf();
    for (uint32_t i = n + threadIdx.x; i < np2; i += S21_THREADS) {
        sm.u.c.cand_x[i]  = ninf;
        sm.u.c.cand_id[i] = S21_INT_MAX;
    }
    __syncthreads();

    const uint32_t half = np2 >> 1;
    for (uint32_t k = 2u; k <= np2; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t pair = threadIdx.x; pair < half; pair += S21_THREADS) {
                const uint32_t block = pair / j;
                const uint32_t rem   = pair - block * j;
                const uint32_t i     = (block * 2u) * j + rem;
                const uint32_t ixj   = i + j;
                const float   xa = sm.u.c.cand_x[i];
                const int32_t ia = sm.u.c.cand_id[i];
                const float   xb = sm.u.c.cand_x[ixj];
                const int32_t ib = sm.u.c.cand_id[ixj];
                const bool want_desc = ((i & k) == 0u);
                const bool b_better  = s21_better_pair(xb, ib, xa, ia);
                if (want_desc ? b_better : !b_better) {
                    sm.u.c.cand_x[i]   = xb;
                    sm.u.c.cand_id[i]  = ib;
                    sm.u.c.cand_x[ixj] = xa;
                    sm.u.c.cand_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

/* Helper: find exact nth smallest token index v among all finite tokens matching predicate */
template <bool APPLY_SOFTCAP, typename PredFn>
static __device__ __forceinline__ uint32_t s21_radix_nth_vid(
    const float* __restrict__ row, uint32_t V, uint32_t align_mode,
    const S21PresenceView& pv, S21SamplerSmem& sm, uint32_t nth, PredFn pred)
{
    uint32_t prefix = 0u;
    uint32_t rem    = nth;
    for (int shift = 16; shift >= 0; shift -= 8) {
        sm.u.r.hist32[threadIdx.x] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 16) ? 0u : ~((1u << (shift + 8)) - 1u);
        uint32_t run_bin = 256u;
        uint32_t run_cnt = 0u;
        for (uint32_t base = threadIdx.x << 2; base < V; base += S21_THREADS << 2) {
            const bool full = (base + 4u <= V);
            const float4 raw = full ? s21_load_quad_full(row, base, align_mode)
                                    : s21_load_quad_partial(row, base, V);
            const float4 q   = s21_apply_quad<APPLY_SOFTCAP>(raw, base, V, pv, full);
            auto proc = [&](float x, uint32_t v) {
                if (v < V && isfinite(x) && pred(x, v) && (v & mask) == prefix) {
                    const uint32_t bin = (v >> shift) & 255u;
                    if (bin != run_bin) {
                        if (run_cnt != 0u) atomicAdd(&sm.u.r.hist32[run_bin], run_cnt);
                        run_bin = bin;
                        run_cnt = 0u;
                    }
                    ++run_cnt;
                }
            };
            proc(q.x, base + 0u);
            proc(q.y, base + 1u);
            proc(q.z, base + 2u);
            proc(q.w, base + 3u);
        }
        if (run_cnt != 0u) atomicAdd(&sm.u.r.hist32[run_bin], run_cnt);
        __syncthreads();
        if (threadIdx.x == 0u) {
            uint32_t r_cur = rem;
            uint32_t chosen = 255u;
            for (uint32_t d = 0u; d < 256u; ++d) {
                const uint32_t c = sm.u.r.hist32[d];
                if (c >= r_cur) {
                    chosen = d;
                    break;
                }
                r_cur -= c;
            }
            sm.red_u[0] = prefix | (chosen << shift);
            sm.red_u[1] = r_cur;
        }
        __syncthreads();
        prefix = sm.red_u[0];
        rem    = sm.red_u[1];
    }
    return prefix;
}

/* Unified single-row sampler & speculative accept/reject evaluator (1 CTA = 256 threads).
 * Fast Path A:     Greedy 1-pass streaming argmax (zero tile barriers).
 * Fast Path Top20: 1-pass register-resident Top-K (K in [2..20]) with zero tile barriers,
 *                  conservative monotone softcap skipping, exact lowest-ID tie-breaking,
 *                  optional min_p/top_p/presence, and exact lossless Leviathan rejection.
 * Fast Path B:     1-pass register-tiled online gather + auto-tightening + SMEM bitonic sort.
 * Exact Fallback:  In-CTA SMEM 8-bit radix Top-K + Top-P + exact tie-break + Philox-4x32-10 inverse-CDF. */
template <bool APPLY_SOFTCAP, bool SPEC_MODE>
static __device__ __forceinline__ void s21_eval_row(
    const float* __restrict__ row,
    uint32_t V,
    const Ink2GpuSamplingParam& p,
    const S21PresenceView& pv,
    int32_t draft_cand,                    /* SPEC_MODE only: draft[k+1] or -1 for bonus row */
    const Ink2DraftDist* __restrict__ q_dist, /* SPEC_MODE only: optional compact Top-Kd draft dist */
    uint64_t ctr_accept,                   /* sample counter (non-spec / bonus) or accept counter (spec) */
    uint64_t ctr_corr,                     /* residual correction counter (spec reject) */
    S21SamplerSmem& sm)
{
    const uint32_t tid = threadIdx.x;
    const uintptr_t addr = (uintptr_t)row;
    const uint32_t align_mode = ((addr & 15u) == 0u) ? 2u : (((addr & 7u) == 0u) ? 1u : 0u);

    const bool greedy  = s21_is_greedy(p);
    const bool is_topk = s21_is_topk(p, V);
    const bool is_minp = s21_is_minp(p);
    const bool is_topp = s21_is_topp(p);

    /* ---------- Fast Path A: Greedy (single streaming pass, zero tile barriers!) ---------- */
    if (greedy) {
        float bv = s21_neg_inf();
        int32_t bi = S21_INT_MAX;
        for (uint32_t base = tid << 2; base < V; base += S21_THREADS << 2) {
            const bool full = (base + 4u <= V);
            const float4 raw = full ? s21_load_quad_full(row, base, align_mode)
                                    : s21_load_quad_partial(row, base, V);
            const float4 q   = s21_apply_quad<APPLY_SOFTCAP>(raw, base, V, pv, full);
            if (isfinite(q.x)) s21_update_best(q.x, (int32_t)(base + 0u), bv, bi);
            if (isfinite(q.y)) s21_update_best(q.y, (int32_t)(base + 1u), bv, bi);
            if (isfinite(q.z)) s21_update_best(q.z, (int32_t)(base + 2u), bv, bi);
            if (isfinite(q.w)) s21_update_best(q.w, (int32_t)(base + 3u), bv, bi);
        }
        float final_v = s21_neg_inf();
        int32_t final_i = S21_INT_MAX;
        s21_block_argmax(bv, bi, sm, final_v, final_i);
        if (tid == 0u) {
            const int32_t tok = (final_i == S21_INT_MAX) ? 0 : final_i;
            sm.out_tok = tok;
            if (SPEC_MODE) {
                sm.out_acc = (draft_cand < 0 || tok == draft_cand) ? 1u : 0u;
            }
        }
        __syncthreads();
        return;
    }

    /* ---------- Fast Path Top-20: 1-Pass Register-Resident Top-K (T > 0, top_k in [2..20]) ---------- */
    if (p.top_k >= 2u && p.top_k <= INK2_LEVIATHAN_MAX_K) {
        const uint32_t K    = (p.top_k < V) ? p.top_k : V;
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        const float    temp = p.temperature;

        float   my_v   = s21_neg_inf();
        int32_t my_id  = S21_INT_MAX;
        float   tau_v  = s21_neg_inf();
        int32_t tau_id = S21_INT_MAX;
        float   raw_lb = s21_neg_inf();
        const float neg_pen = (pv.pen < 0.0f) ? pv.pen : 0.0f;

        const uint32_t tile_stride = S21_THREADS << 2; /* 1024 */
        const uint32_t full_end    = (V / tile_stride) * tile_stride;

        if (pv.pen == 0.0f) {
            for (uint32_t tile = 0u; tile < full_end; tile += tile_stride) {
                const uint32_t base = tile + (tid << 2);
                const float4 raw    = s21_load_quad_full(row, base, align_mode);
                const float  mx_raw = fmaxf(fmaxf(raw.x, raw.y), fmaxf(raw.z, raw.w));
                if constexpr (APPLY_SOFTCAP) {
                    if (__any_sync(0xFFFFFFFFu, mx_raw >= raw_lb)) {
                        const float x0 = dev_softcap(raw.x, INK2_LOGIT_SOFTCAP);
                        const float x1 = dev_softcap(raw.y, INK2_LOGIT_SOFTCAP);
                        const float x2 = dev_softcap(raw.z, INK2_LOGIT_SOFTCAP);
                        const float x3 = dev_softcap(raw.w, INK2_LOGIT_SOFTCAP);
                        const float prev_tau = tau_v;
                        s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, x0, (int32_t)(base + 0u));
                        s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, x1, (int32_t)(base + 1u));
                        s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, x2, (int32_t)(base + 2u));
                        s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, x3, (int32_t)(base + 3u));
                        if (tau_v != prev_tau) raw_lb = s21_softcap_raw_lb(tau_v, 0.0f);
                    }
                } else {
                    const bool may_beat = (mx_raw > tau_v) ||
                                          (mx_raw == tau_v && tau_id != S21_INT_MAX && (int32_t)base < tau_id);
                    if (__any_sync(0xFFFFFFFFu, may_beat)) {
                        s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, raw.x, (int32_t)(base + 0u));
                        s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, raw.y, (int32_t)(base + 1u));
                        s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, raw.z, (int32_t)(base + 2u));
                        s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, raw.w, (int32_t)(base + 3u));
                    }
                }
            }
        } else {
            for (uint32_t tile = 0u; tile < full_end; tile += tile_stride) {
                const uint32_t base = tile + (tid << 2);
                const float4 raw    = s21_load_quad_full(row, base, align_mode);
                const float  mx_raw = fmaxf(fmaxf(raw.x, raw.y), fmaxf(raw.z, raw.w));
                bool may_beat;
                if constexpr (APPLY_SOFTCAP) {
                    may_beat = (mx_raw >= raw_lb);
                } else {
                    const float mx_ub = mx_raw - neg_pen;
                    may_beat = (mx_ub > tau_v) ||
                               (mx_ub == tau_v && tau_id != S21_INT_MAX && (int32_t)base < tau_id);
                }
                if (__any_sync(0xFFFFFFFFu, may_beat)) {
                    const uint32_t word = pv.word_for(base >> 5);
                    const float x0 = pv.eval_with_word<APPLY_SOFTCAP>(raw.x, base + 0u, word);
                    const float x1 = pv.eval_with_word<APPLY_SOFTCAP>(raw.y, base + 1u, word);
                    const float x2 = pv.eval_with_word<APPLY_SOFTCAP>(raw.z, base + 2u, word);
                    const float x3 = pv.eval_with_word<APPLY_SOFTCAP>(raw.w, base + 3u, word);
                    const float prev_tau = tau_v;
                    s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, x0, (int32_t)(base + 0u));
                    s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, x1, (int32_t)(base + 1u));
                    s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, x2, (int32_t)(base + 2u));
                    s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, x3, (int32_t)(base + 3u));
                    if constexpr (APPLY_SOFTCAP) {
                        if (tau_v != prev_tau) raw_lb = s21_softcap_raw_lb(tau_v, pv.pen);
                    }
                }
            }
        }

        if (full_end < V) {
            const uint32_t base = full_end + (tid << 2);
            const float4 raw    = s21_load_quad_partial(row, base, V);
            const float4 q      = s21_apply_quad<APPLY_SOFTCAP>(raw, base, V, pv, false);
            const float  mx     = fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w));
            const bool may_beat = (mx > tau_v) ||
                                  (mx == tau_v && tau_id != S21_INT_MAX && (int32_t)base < tau_id);
            if (__any_sync(0xFFFFFFFFu, may_beat)) {
                s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, q.x, (int32_t)(base + 0u));
                s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, q.y, (int32_t)(base + 1u));
                s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, q.z, (int32_t)(base + 2u));
                s21_warp_try_insert_lanes(my_v, my_id, tau_v, tau_id, lane, K, q.w, (int32_t)(base + 3u));
            }
        }

        /* Merge 8 warps' exact sorted Top-K into Warp 0 */
        if (lane < K) {
            sm.u.t20.warp_v[warp * INK2_LEVIATHAN_MAX_K + lane]  = my_v;
            sm.u.t20.warp_id[warp * INK2_LEVIATHAN_MAX_K + lane] = my_id;
        }
        __syncthreads();

        if (warp == 0u) {
            #pragma unroll
            for (uint32_t ow = 1u; ow < S21_WARPS; ++ow) {
                const uint32_t obase = ow * INK2_LEVIATHAN_MAX_K;
                for (uint32_t j = 0u; j < K; ++j) {
                    const float   cv  = sm.u.t20.warp_v[obase + j];
                    const int32_t cid = sm.u.t20.warp_id[obase + j];
                    if (cid == S21_INT_MAX || !s21_better_pair(cv, cid, tau_v, tau_id)) break;
                    s21_warp_top20_insert_known(my_v, my_id, tau_v, tau_id, lane, K, cv, cid);
                }
            }
            if (lane < K) {
                sm.u.t20.top_v[lane]  = my_v;
                sm.u.t20.top_id[lane] = my_id;
            }
            __syncwarp();

            if (lane == 0u) {
                uint32_t n_found = 0u;
                while (n_found < K && sm.u.t20.top_id[n_found] != S21_INT_MAX) ++n_found;
                if (n_found == 0u) {
                    sm.out_tok = 0;
                    sm.out_acc = SPEC_MODE ? ((draft_cand < 0 || draft_cand == 0) ? 1u : 0u) : 0u;
                } else {
                    const float   xmax   = sm.u.t20.top_v[0];
                    const int32_t argmax = sm.u.t20.top_id[0];
                    uint32_t keep = n_found;

                    for (uint32_t i = 0u; i < keep; ++i) {
                        sm.u.t20.top_z[i] = s21_centered_scaled(sm.u.t20.top_v[i], xmax, temp);
                    }
                    if (is_minp) {
                        const float z_minp = fminf(logf(p.min_p), 0.0f);
                        uint32_t mk = 1u;
                        while (mk < keep && sm.u.t20.top_z[mk] >= z_minp) ++mk;
                        keep = mk;
                    }
                    double Z_km = 0.0;
                    for (uint32_t i = 0u; i < keep; ++i) {
                        const float zi = sm.u.t20.top_z[i];
                        const double wi = (zi >= -40.0f) ? (double)expf(zi) : 0.0;
                        sm.u.t20.top_w[i] = wi;
                        Z_km += wi;
                    }
                    double Z_keep = Z_km;
                    if (is_topp && Z_km > 0.0) {
                        const double target_mass = (double)p.top_p * Z_km;
                        double cum = 0.0;
                        uint32_t pk = keep;
                        for (uint32_t i = 0u; i < keep; ++i) {
                            cum += sm.u.t20.top_w[i];
                            if (cum >= target_mass) { pk = i + 1u; break; }
                        }
                        keep   = pk;
                        Z_keep = cum;
                    }

                    if (!SPEC_MODE || draft_cand < 0) {
                        const double u      = s21_philox_u01_f64(p.seed, ctr_accept);
                        const double target = u * Z_keep;
                        double acc = 0.0;
                        int32_t picked = sm.u.t20.top_id[keep - 1u];
                        for (uint32_t i = 0u; i < keep; ++i) {
                            acc += sm.u.t20.top_w[i];
                            if (acc > target) { picked = sm.u.t20.top_id[i]; break; }
                        }
                        sm.out_tok = picked;
                        sm.out_acc = SPEC_MODE ? 1u : 0u;
                    } else {
                        s21_load_draft_dist(q_dist, draft_cand, sm);
                        const bool use_q = (sm.q_keff > 0u);

                        int32_t cand_pos = -1;
                        double  w_cand   = 0.0;
                        for (uint32_t i = 0u; i < keep; ++i) {
                            if (sm.u.t20.top_id[i] == draft_cand) {
                                cand_pos = (int32_t)i;
                                w_cand   = sm.u.t20.top_w[i];
                                break;
                            }
                        }

                        bool accept = false;
                        if (cand_pos >= 0) {
                            if (!use_q && keep == 1u) {
                                accept = true;
                            } else if (Z_keep > 0.0) {
                                const double p_draft = w_cand / Z_keep;
                                if (use_q) {
                                    if (p_draft >= sm.q_chosen) {
                                        accept = true;
                                    } else {
                                        const double u_acc = s21_philox_u01_f64(p.seed, ctr_accept);
                                        accept = (u_acc * sm.q_chosen < p_draft);
                                    }
                                } else {
                                    const double u_acc = s21_philox_u01_f64(p.seed, ctr_accept);
                                    accept = (u_acc < p_draft);
                                }
                            }
                        }

                        if (accept) {
                            sm.out_tok = draft_cand;
                            sm.out_acc = 1u;
                        } else if (use_q) {
                            /* Exact normalized residual r(v) = max(0, p(v) - q(v)) over Top-K support */
                            const double inv_z = (Z_keep > 0.0) ? (1.0 / Z_keep) : 0.0;
                            double Z_res = 0.0;
                            int32_t last_res_tok = -1;
                            for (uint32_t i = 0u; i < keep; ++i) {
                                const double pi = sm.u.t20.top_w[i] * inv_z;
                                const double qi = s21_lookup_q(sm.u.t20.top_id[i], sm);
                                const double ri = (pi > qi) ? (pi - qi) : 0.0;
                                Z_res += ri;
                                if (ri > 0.0) last_res_tok = sm.u.t20.top_id[i];
                            }
                            const double u_corr = s21_philox_u01_f64(p.seed, ctr_corr);
                            if (Z_res > 1e-12 && last_res_tok >= 0) {
                                const double target = u_corr * Z_res;
                                double acc = 0.0;
                                int32_t picked = last_res_tok;
                                for (uint32_t i = 0u; i < keep; ++i) {
                                    const double pi = sm.u.t20.top_w[i] * inv_z;
                                    const double qi = s21_lookup_q(sm.u.t20.top_id[i], sm);
                                    const double ri = (pi > qi) ? (pi - qi) : 0.0;
                                    if (ri > 0.0) {
                                        picked = sm.u.t20.top_id[i];
                                        acc += ri;
                                        if (acc > target) break;
                                    }
                                }
                                sm.out_tok = picked;
                            } else if (Z_keep > 0.0) {
                                /* Clean fallback to p(v) when sum r(v) <= 1e-12 */
                                const double target = u_corr * Z_keep;
                                double acc = 0.0;
                                int32_t picked = sm.u.t20.top_id[keep - 1u];
                                for (uint32_t i = 0u; i < keep; ++i) {
                                    acc += sm.u.t20.top_w[i];
                                    if (acc > target) { picked = sm.u.t20.top_id[i]; break; }
                                }
                                sm.out_tok = picked;
                            } else {
                                sm.out_tok = argmax;
                            }
                            sm.out_acc = 0u;
                        } else {
                            /* Existing point-mass residual (exclude draft_cand) */
                            double Z_rem = 0.0;
                            int32_t fallback_tok = argmax;
                            bool got_first = false;
                            for (uint32_t i = 0u; i < keep; ++i) {
                                if ((int32_t)i == cand_pos) continue;
                                if (!got_first) { fallback_tok = sm.u.t20.top_id[i]; got_first = true; }
                                Z_rem += sm.u.t20.top_w[i];
                            }
                            if (Z_rem <= 0.0 || !got_first) {
                                sm.out_tok = fallback_tok;
                            } else {
                                const double u_corr = s21_philox_u01_f64(p.seed, ctr_corr);
                                const double target = u_corr * Z_rem;
                                double acc = 0.0;
                                int32_t picked = fallback_tok;
                                for (uint32_t i = 0u; i < keep; ++i) {
                                    if ((int32_t)i == cand_pos) continue;
                                    picked = sm.u.t20.top_id[i];
                                    acc += sm.u.t20.top_w[i];
                                    if (acc > target) break;
                                }
                                sm.out_tok = picked;
                            }
                            sm.out_acc = 0u;
                        }
                    }
                }
            }
        }
        __syncthreads();
        return;
    }

    /* ---------- Stochastic Path: Pass 1 (1-Pass Register-Tiled Online Gather + Exact Softmax) ---------- */
    const float temp              = p.temperature;
    const float z_minp            = is_minp ? fminf(logf(p.min_p), 0.0f) : -1e30f;
    const float z_lo_orig         = is_minp ? z_minp : -12.0f;
    const bool  can_tight         = !is_minp;
    const bool  allow_fast_gather = is_minp || !is_topk || (p.top_k <= S21_MAX_CAND) || is_topp;
    const bool  need_online_zall  = !is_minp;

    if (tid == 0u) {
        sm.cand_cnt  = 0u;
        sm.overflow  = allow_fast_gather ? 0u : 1u;
        sm.cur_xmax  = s21_neg_inf();
        sm.z_lo      = z_lo_orig;
        sm.fast_done = 0u;
        if constexpr (SPEC_MODE) {
            s21_load_draft_dist(q_dist, draft_cand, sm);
        } else {
            sm.q_keff = 0u;
        }
    }
    __syncthreads();

    float   best_v = s21_neg_inf();
    int32_t best_i = S21_INT_MAX;
    double  my_Z   = 0.0;
    float   m_prev = s21_neg_inf();

    for (uint32_t tile = 0u; tile < V; tile += 4096u) {
        const uint32_t i0 = tile + (tid << 2) + 0u;
        const uint32_t i1 = tile + (tid << 2) + 1024u;
        const uint32_t i2 = tile + (tid << 2) + 2048u;
        const uint32_t i3 = tile + (tid << 2) + 3072u;

        const bool full_tile = (tile + 4096u <= V);
        const float4 r0 = full_tile ? s21_load_quad_full(row, i0, align_mode) : s21_load_quad_partial(row, i0, V);
        const float4 r1 = full_tile ? s21_load_quad_full(row, i1, align_mode) : s21_load_quad_partial(row, i1, V);
        const float4 r2 = full_tile ? s21_load_quad_full(row, i2, align_mode) : s21_load_quad_partial(row, i2, V);
        const float4 r3 = full_tile ? s21_load_quad_full(row, i3, align_mode) : s21_load_quad_partial(row, i3, V);

        const float4 q0 = s21_apply_quad<APPLY_SOFTCAP>(r0, i0, V, pv, full_tile);
        const float4 q1 = s21_apply_quad<APPLY_SOFTCAP>(r1, i1, V, pv, full_tile);
        const float4 q2 = s21_apply_quad<APPLY_SOFTCAP>(r2, i2, V, pv, full_tile);
        const float4 q3 = s21_apply_quad<APPLY_SOFTCAP>(r3, i3, V, pv, full_tile);

        float   tmax = s21_neg_inf();
        int32_t tidx = S21_INT_MAX;
        auto upd_q = [&](const float4& q, uint32_t b) {
            if (isfinite(q.x)) s21_update_best(q.x, (int32_t)(b + 0u), tmax, tidx);
            if (isfinite(q.y)) s21_update_best(q.y, (int32_t)(b + 1u), tmax, tidx);
            if (isfinite(q.z)) s21_update_best(q.z, (int32_t)(b + 2u), tmax, tidx);
            if (isfinite(q.w)) s21_update_best(q.w, (int32_t)(b + 3u), tmax, tidx);
        };
        upd_q(q0, i0);
        upd_q(q1, i1);
        upd_q(q2, i2);
        upd_q(q3, i3);

        if (tidx != S21_INT_MAX) s21_update_best(tmax, tidx, best_v, best_i);

        /* Fast hardware BAR.RED.OR: skip block argmax reduction & online rescaling when no thread beats m_prev! */
        const bool beats_m = (tidx != S21_INT_MAX) && (m_prev == s21_neg_inf() || tmax > m_prev);
        float m_new = m_prev;
        if (__syncthreads_or(beats_m ? 1 : 0) != 0) {
            float   tile_bv = s21_neg_inf();
            int32_t tile_bi = S21_INT_MAX;
            s21_block_argmax(tmax, tidx, sm, tile_bv, tile_bi);
            if (tile_bi != S21_INT_MAX) {
                const float m_old = m_prev;
                m_new = (m_old == s21_neg_inf()) ? tile_bv : fmaxf(m_old, tile_bv);
                if (need_online_zall && m_old != s21_neg_inf() && m_new > m_old && my_Z > 0.0) {
                    const double dz = ((double)m_old - (double)m_new) / (double)temp;
                    my_Z = (dz > -700.0) ? (my_Z * exp(dz)) : 0.0;
                }
                if (tid == 0u) {
                    sm.cur_xmax = m_new;
                    /* Exact mid-pass recovery: if m_old is strictly below z_lo_orig relative to m_new,
                     * then ZERO tokens in tiles 0..t-1 can ever pass z_lo_orig! Safely restore z_lo_orig! */
                    if (allow_fast_gather && (sm.overflow != 0u || sm.z_lo > z_lo_orig) &&
                        m_old != s21_neg_inf() &&
                        s21_centered_scaled(m_old, m_new, temp) < z_lo_orig - 1e-3f) {
                        sm.overflow = 0u;
                        sm.cand_cnt = 0u;
                        sm.z_lo     = z_lo_orig;
                    }
                }
                m_prev = m_new;
                __syncthreads();
            }
        }

        if (m_new != s21_neg_inf()) {
            if (need_online_zall) {
                float tile_zsum = 0.0f;
                const float z_thresh_exp = m_new - 32.0f * temp;
                auto acc_z = [&](const float4& q) {
                    if (isfinite(q.x) && q.x >= z_thresh_exp) { const float z = s21_centered_scaled(q.x, m_new, temp); if (z >= -32.0f) tile_zsum += expf(z); }
                    if (isfinite(q.y) && q.y >= z_thresh_exp) { const float z = s21_centered_scaled(q.y, m_new, temp); if (z >= -32.0f) tile_zsum += expf(z); }
                    if (isfinite(q.z) && q.z >= z_thresh_exp) { const float z = s21_centered_scaled(q.z, m_new, temp); if (z >= -32.0f) tile_zsum += expf(z); }
                    if (isfinite(q.w) && q.w >= z_thresh_exp) { const float z = s21_centered_scaled(q.w, m_new, temp); if (z >= -32.0f) tile_zsum += expf(z); }
                };
                acc_z(q0);
                acc_z(q1);
                acc_z(q2);
                acc_z(q3);
                my_Z += (double)tile_zsum;
            }

            if (sm.overflow == 0u) {
                float z_cut = sm.z_lo - 1e-3f;
                auto my_qual_cnt = [&](float zc) -> uint32_t {
                    uint32_t c = 0u;
                    auto cq = [&](const float4& q) {
                        if (isfinite(q.x) && s21_centered_scaled(q.x, m_new, temp) >= zc) ++c;
                        if (isfinite(q.y) && s21_centered_scaled(q.y, m_new, temp) >= zc) ++c;
                        if (isfinite(q.z) && s21_centered_scaled(q.z, m_new, temp) >= zc) ++c;
                        if (isfinite(q.w) && s21_centered_scaled(q.w, m_new, temp) >= zc) ++c;
                    };
                    cq(q0); cq(q1); cq(q2); cq(q3);
                    return c;
                };

                const uint32_t my_c = my_qual_cnt(z_cut);
                if (__syncthreads_or(my_c != 0u ? 1 : 0) != 0) {
                    uint32_t t_qual = s21_block_sum_u32(my_c, sm);
                    while (sm.cand_cnt + t_qual > S21_MAX_CAND && sm.overflow == 0u) {
                        const uint32_t prev_cnt = sm.cand_cnt;
                        const float cur_zlo     = sm.z_lo;
                        s21_compact_cands(sm, m_new, temp, z_cut);
                        if (sm.cand_cnt + t_qual <= S21_MAX_CAND) break;
                        if (!can_tight || cur_zlo >= -1e-4f) {
                            if (tid == 0u) sm.overflow = 1u;
                            __syncthreads();
                            break;
                        }
                        const float next_zlo = cur_zlo * 0.5f;
                        if (tid == 0u) sm.z_lo = next_zlo;
                        __syncthreads();
                        z_cut = next_zlo - 1e-3f;
                        if (prev_cnt > 0u) s21_compact_cands(sm, m_new, temp, z_cut);
                        t_qual = s21_block_sum_u32(my_qual_cnt(z_cut), sm);
                    }

                    if (sm.overflow == 0u && t_qual > 0u) {
                        auto push_q = [&](const float4& q, uint32_t b) {
                            if (isfinite(q.x) && s21_centered_scaled(q.x, m_new, temp) >= z_cut) {
                                const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
                                if (pos < S21_MAX_CAND) { sm.u.c.cand_x[pos] = q.x; sm.u.c.cand_id[pos] = (int32_t)(b + 0u); }
                            }
                            if (isfinite(q.y) && s21_centered_scaled(q.y, m_new, temp) >= z_cut) {
                                const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
                                if (pos < S21_MAX_CAND) { sm.u.c.cand_x[pos] = q.y; sm.u.c.cand_id[pos] = (int32_t)(b + 1u); }
                            }
                            if (isfinite(q.z) && s21_centered_scaled(q.z, m_new, temp) >= z_cut) {
                                const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
                                if (pos < S21_MAX_CAND) { sm.u.c.cand_x[pos] = q.z; sm.u.c.cand_id[pos] = (int32_t)(b + 2u); }
                            }
                            if (isfinite(q.w) && s21_centered_scaled(q.w, m_new, temp) >= z_cut) {
                                const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
                                if (pos < S21_MAX_CAND) { sm.u.c.cand_x[pos] = q.w; sm.u.c.cand_id[pos] = (int32_t)(b + 3u); }
                            }
                        };
                        push_q(q0, i0);
                        push_q(q1, i1);
                        push_q(q2, i2);
                        push_q(q3, i3);
                        __syncthreads();
                    }
                }
            }
        }
    }

    /* Final block argmax and Z_all reduction */
    float final_xmax = s21_neg_inf();
    int32_t final_argmax = S21_INT_MAX;
    s21_block_argmax(best_v, best_i, sm, final_xmax, final_argmax);
    const double Z_all = need_online_zall ? s21_block_sum_f64(my_Z, sm) : 0.0;

    if (tid == 0u) {
        const bool finite = (final_argmax != S21_INT_MAX);
        sm.has_finite   = finite ? 1u : 0u;
        sm.final_xmax   = finite ? final_xmax : s21_neg_inf();
        sm.final_argmax = finite ? final_argmax : 0;
        sm.z_all        = Z_all;
        if (!finite) {
            sm.out_tok   = 0;
            sm.out_acc   = SPEC_MODE ? ((draft_cand < 0 || draft_cand == 0) ? 1u : 0u) : 0u;
            sm.fast_done = 1u;
        }
    }
    __syncthreads();
    if (sm.fast_done != 0u) return;

    /* Fast L2-cached single-pass re-gather if Pass 1 overflowed or over-tightened before seeing final_xmax */
    const bool need_regather = allow_fast_gather && (sm.overflow != 0u || (sm.z_lo > z_lo_orig && sm.cand_cnt < 64u));
    __syncthreads();
    if (need_regather) {
        const float xmax = sm.final_xmax;
        if (tid == 0u) {
            sm.cand_cnt = 0u;
            sm.overflow = 0u;
            sm.z_lo     = z_lo_orig;
        }
        __syncthreads();
        const float z_cut = z_lo_orig - 1e-3f;
        for (uint32_t base = tid << 2; base < V; base += S21_THREADS << 2) {
            const bool full = (base + 4u <= V);
            const float4 raw = full ? s21_load_quad_full(row, base, align_mode)
                                    : s21_load_quad_partial(row, base, V);
            const float4 q   = s21_apply_quad<APPLY_SOFTCAP>(raw, base, V, pv, full);
            auto push1 = [&](float x, uint32_t v) {
                if (v < V && isfinite(x) && s21_centered_scaled(x, xmax, temp) >= z_cut) {
                    const uint32_t pos = atomicAdd(&sm.cand_cnt, 1u);
                    if (pos < S21_MAX_CAND) {
                        sm.u.c.cand_x[pos]  = x;
                        sm.u.c.cand_id[pos] = (int32_t)v;
                    }
                }
            };
            push1(q.x, base + 0u);
            push1(q.y, base + 1u);
            push1(q.z, base + 2u);
            push1(q.w, base + 3u);
        }
        __syncthreads();
        if (sm.cand_cnt > S21_MAX_CAND) {
            if (tid == 0u) sm.overflow = 1u;
            __syncthreads();
        }
    }

    /* ---------- Fast Path B: Exact In-SMEM Bitonic Sort & Sample (0 extra DRAM reads!) ---------- */
    if (sm.overflow == 0u && sm.cand_cnt > 0u && sm.cand_cnt <= S21_MAX_CAND) {
        const float z_lo_final = sm.z_lo;
        s21_compact_cands(sm, sm.final_xmax, temp, z_lo_final);
        const uint32_t n_cand = sm.cand_cnt;

        if (n_cand > 0u) {
            s21_bitonic_sort_cands(sm, n_cand);

            if (tid == 0u) {
                const float xmax = sm.final_xmax;
                bool cert_ok = false;
                uint32_t keep = n_cand;
                double Z_keep = 0.0;

                if (is_minp) {
                    /* can_tight was false => z_lo_final == z_minp => 100% of min_p tokens are in cand!
                     * Even if is_topk && n_cand < top_k, every token outside cand fails min_p anyway! */
                    if (is_topk && p.top_k < keep) keep = p.top_k;
                    uint32_t mk = 1u;
                    while (mk < keep && s21_centered_scaled(sm.u.c.cand_x[mk], xmax, temp) >= z_minp) ++mk;
                    keep = mk;
                    double Z_km = 0.0;
                    for (uint32_t i = 0u; i < keep; ++i) {
                        const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                        if (z >= -40.0f) Z_km += (double)expf(z);
                    }
                    if (is_topp && Z_km > 0.0) {
                        const double target_mass = (double)p.top_p * Z_km;
                        double cum = 0.0;
                        uint32_t pk = keep;
                        for (uint32_t i = 0u; i < keep; ++i) {
                            const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                            if (z >= -40.0f) cum += (double)expf(z);
                            if (cum >= target_mass) { pk = i + 1u; break; }
                        }
                        keep   = pk;
                        Z_keep = cum;
                    } else {
                        Z_keep = Z_km;
                    }
                    cert_ok = true;
                } else if (is_topk && n_cand >= p.top_k) {
                    /* Exact Top-K is guaranteed inside cand[0..p.top_k-1] */
                    keep = p.top_k;
                    double Z_km = 0.0;
                    for (uint32_t i = 0u; i < keep; ++i) {
                        const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                        if (z >= -40.0f) Z_km += (double)expf(z);
                    }
                    if (is_topp && Z_km > 0.0) {
                        const double target_mass = (double)p.top_p * Z_km;
                        double cum = 0.0;
                        uint32_t pk = keep;
                        for (uint32_t i = 0u; i < keep; ++i) {
                            const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                            if (z >= -40.0f) cum += (double)expf(z);
                            if (cum >= target_mass) { pk = i + 1u; break; }
                        }
                        keep   = pk;
                        Z_keep = cum;
                    } else {
                        Z_keep = Z_km;
                    }
                    cert_ok = true;
                } else if (is_topk && is_topp && n_cand < p.top_k) {
                    /* Provably exact sandwich check: Z_topk in [Z_cand, Z_topk_ub]!
                     * If Top-P cuts at identical index pk for both endpoints, result is 100% exact! */
                    double Z_cand = 0.0;
                    for (uint32_t i = 0u; i < keep; ++i) {
                        const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                        if (z >= -40.0f) Z_cand += (double)expf(z);
                    }
                    const double miss_ub = (double)(p.top_k - n_cand) * (double)expf(z_lo_final);
                    const double zall_diff = fmax(0.0, sm.z_all - Z_cand);
                    const double tail_ub = fmin(zall_diff, miss_ub);
                    const double Z_ub = Z_cand + tail_ub;
                    const double t_lo = (double)p.top_p * Z_cand;
                    const double t_hi = (double)p.top_p * Z_ub * (1.0 + 1e-6);
                    if (Z_cand >= t_hi) {
                        double cum = 0.0;
                        uint32_t pk_lo = keep + 1u, pk_hi = keep + 1u;
                        double Z_at_pk = Z_cand;
                        for (uint32_t i = 0u; i < keep; ++i) {
                            const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                            if (z >= -40.0f) cum += (double)expf(z);
                            if (pk_lo > keep && cum >= t_lo) pk_lo = i + 1u;
                            if (pk_hi > keep && cum >= t_hi) { pk_hi = i + 1u; Z_at_pk = cum; break; }
                        }
                        if (pk_lo <= keep && pk_lo == pk_hi) {
                            keep    = pk_lo;
                            Z_keep  = Z_at_pk;
                            cert_ok = true;
                        }
                    }
                } else if (!is_topk && is_topp) {
                    /* Exact Top-P iff cand mass strictly exceeds top_p * Z_all (with safety margin) */
                    double Z_cand = 0.0;
                    for (uint32_t i = 0u; i < keep; ++i) {
                        const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                        if (z >= -40.0f) Z_cand += (double)expf(z);
                    }
                    const double target_mass = (double)p.top_p * sm.z_all;
                    if (sm.z_all > 0.0 && Z_cand >= target_mass * (1.0 + 1e-6)) {
                        double cum = 0.0;
                        uint32_t pk = keep;
                        for (uint32_t i = 0u; i < keep; ++i) {
                            const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                            if (z >= -40.0f) cum += (double)expf(z);
                            if (cum >= target_mass) { pk = i + 1u; break; }
                        }
                        keep    = pk;
                        Z_keep  = cum;
                        cert_ok = true;
                    }
                } else if (!is_topk && !is_topp) {
                    /* Pure temperature softmax (no Top-K, no Min-P, no Top-P):
                     * Exact if sampled target falls inside cand (or spec accept hits cand)! */
                    double Z_cand = 0.0;
                    for (uint32_t i = 0u; i < keep; ++i) {
                        const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                        if (z >= -40.0f) Z_cand += (double)expf(z);
                    }
                    const double Z_tot = (sm.z_all > Z_cand) ? sm.z_all : Z_cand;
                    if (Z_tot > 0.0) {
                        if (!SPEC_MODE || draft_cand < 0) {
                            const double u = s21_philox_u01_f64(p.seed, ctr_accept);
                            const double target = u * Z_tot;
                            if (target < Z_cand) {
                                double acc = 0.0;
                                int32_t picked = sm.u.c.cand_id[keep - 1u];
                                for (uint32_t i = 0u; i < keep; ++i) {
                                    const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                    if (z >= -40.0f) acc += (double)expf(z);
                                    if (acc > target) { picked = sm.u.c.cand_id[i]; break; }
                                }
                                sm.out_tok   = picked;
                                sm.out_acc   = SPEC_MODE ? 1u : 0u;
                                sm.fast_done = 1u;
                            }
                        } else {
                            double w_cand = 0.0;
                            bool cand_valid = false;
                            if ((uint32_t)draft_cand < V) {
                                const float xc = pv.eval_scalar<APPLY_SOFTCAP>(row[(uint32_t)draft_cand], (uint32_t)draft_cand);
                                if (isfinite(xc)) {
                                    cand_valid = true;
                                    const float zc = s21_centered_scaled(xc, xmax, temp);
                                    w_cand = (zc >= -40.0f) ? (double)expf(zc) : 0.0;
                                }
                            }
                            const double p_cand = cand_valid ? (w_cand / Z_tot) : 0.0;
                            const bool use_q = (sm.q_keff > 0u);
                            bool accept = false;
                            if (cand_valid) {
                                if (!use_q && (V == 1u)) {
                                    accept = true;
                                } else if (use_q) {
                                    if (p_cand >= sm.q_chosen) {
                                        accept = true;
                                    } else {
                                        const double u_acc = s21_philox_u01_f64(p.seed, ctr_accept);
                                        accept = (u_acc * sm.q_chosen < p_cand);
                                    }
                                } else {
                                    const double u_acc = s21_philox_u01_f64(p.seed, ctr_accept);
                                    accept = (u_acc < p_cand);
                                }
                            }
                            if (accept) {
                                sm.out_tok   = draft_cand;
                                sm.out_acc   = 1u;
                                sm.fast_done = 1u;
                            } else if (use_q) {
                                /* Exact full-vocab Z_res = 1 - sum_{v in supp(q)} min(p(v), q(v)) */
                                const double inv_zt = 1.0 / Z_tot;
                                double overlap = 0.0;
                                for (uint32_t j = 0u; j < sm.q_keff; ++j) {
                                    const int32_t qid = sm.q_id[j];
                                    if (qid >= 0 && (uint32_t)qid < V) {
                                        const float xq = pv.eval_scalar<APPLY_SOFTCAP>(row[(uint32_t)qid], (uint32_t)qid);
                                        if (isfinite(xq)) {
                                            const float zq = s21_centered_scaled(xq, xmax, temp);
                                            const double pq = ((zq >= -40.0f) ? (double)expf(zq) : 0.0) * inv_zt;
                                            overlap += fmin(pq, sm.q_norm[j]);
                                        }
                                    }
                                }
                                const double Z_res = fmax(0.0, 1.0 - overlap);
                                const double u_corr = s21_philox_u01_f64(p.seed, ctr_corr);
                                if (Z_res <= 1e-12) {
                                    const double target = u_corr * Z_tot;
                                    if (target < Z_cand) {
                                        double acc = 0.0;
                                        int32_t picked = sm.u.c.cand_id[keep - 1u];
                                        for (uint32_t i = 0u; i < keep; ++i) {
                                            const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                            if (z >= -40.0f) acc += (double)expf(z);
                                            if (acc > target) { picked = sm.u.c.cand_id[i]; break; }
                                        }
                                        sm.out_tok   = picked;
                                        sm.out_acc   = 0u;
                                        sm.fast_done = 1u;
                                    }
                                } else {
                                    double Z_cand_res = 0.0;
                                    int32_t last_res = -1;
                                    for (uint32_t i = 0u; i < keep; ++i) {
                                        const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                        const double pi = ((z >= -40.0f) ? (double)expf(z) : 0.0) * inv_zt;
                                        const double qi = s21_lookup_q(sm.u.c.cand_id[i], sm);
                                        const double ri = (pi > qi) ? (pi - qi) : 0.0;
                                        if (ri > 0.0) { Z_cand_res += ri; last_res = sm.u.c.cand_id[i]; }
                                    }
                                    const double target = u_corr * Z_res;
                                    if (target < Z_cand_res && last_res >= 0) {
                                        double acc = 0.0;
                                        int32_t picked = last_res;
                                        for (uint32_t i = 0u; i < keep; ++i) {
                                            const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                            const double pi = ((z >= -40.0f) ? (double)expf(z) : 0.0) * inv_zt;
                                            const double qi = s21_lookup_q(sm.u.c.cand_id[i], sm);
                                            const double ri = (pi > qi) ? (pi - qi) : 0.0;
                                            if (ri > 0.0) {
                                                picked = sm.u.c.cand_id[i];
                                                acc += ri;
                                                if (acc > target) break;
                                            }
                                        }
                                        sm.out_tok   = picked;
                                        sm.out_acc   = 0u;
                                        sm.fast_done = 1u;
                                    }
                                }
                            } else {
                                double Z_cand_excl = 0.0;
                                int32_t first_other = -1;
                                for (uint32_t i = 0u; i < keep; ++i) {
                                    if (sm.u.c.cand_id[i] == draft_cand) continue;
                                    if (first_other < 0) first_other = sm.u.c.cand_id[i];
                                    const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                    if (z >= -40.0f) Z_cand_excl += (double)expf(z);
                                }
                                const double Z_rem = Z_tot - w_cand;
                                if (Z_rem <= 0.0) {
                                    sm.out_tok   = (first_other >= 0) ? first_other : sm.final_argmax;
                                    sm.out_acc   = 0u;
                                    sm.fast_done = 1u;
                                } else {
                                    const double u_corr = s21_philox_u01_f64(p.seed, ctr_corr);
                                    const double target = u_corr * Z_rem;
                                    if (target < Z_cand_excl && first_other >= 0) {
                                        double acc = 0.0;
                                        int32_t picked = first_other;
                                        for (uint32_t i = 0u; i < keep; ++i) {
                                            if (sm.u.c.cand_id[i] == draft_cand) continue;
                                            picked = sm.u.c.cand_id[i];
                                            const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                            if (z >= -40.0f) acc += (double)expf(z);
                                            if (acc > target) break;
                                        }
                                        sm.out_tok   = picked;
                                        sm.out_acc   = 0u;
                                        sm.fast_done = 1u;
                                    }
                                }
                            }
                        }
                    }
                }

                if (cert_ok && sm.fast_done == 0u) {
                    if (!SPEC_MODE || draft_cand < 0) {
                        const double u = s21_philox_u01_f64(p.seed, ctr_accept);
                        const double target = u * Z_keep;
                        double acc = 0.0;
                        int32_t picked = sm.u.c.cand_id[keep - 1u];
                        for (uint32_t i = 0u; i < keep; ++i) {
                            const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                            if (z >= -40.0f) acc += (double)expf(z);
                            if (acc > target) { picked = sm.u.c.cand_id[i]; break; }
                        }
                        sm.out_tok   = picked;
                        sm.out_acc   = SPEC_MODE ? 1u : 0u;
                        sm.fast_done = 1u;
                    } else {
                        int32_t cand_pos = -1;
                        double  w_cand   = 0.0;
                        for (uint32_t i = 0u; i < keep; ++i) {
                            if (sm.u.c.cand_id[i] == draft_cand) {
                                cand_pos = (int32_t)i;
                                const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                w_cand = (z >= -40.0f) ? (double)expf(z) : 0.0;
                                break;
                            }
                        }
                        const bool has_other = (cand_pos < 0) ? (keep > 0u) : (keep > 1u);
                        const bool use_q     = (sm.q_keff > 0u);
                        bool accept = false;
                        if (cand_pos >= 0) {
                            if (!use_q && !has_other) {
                                accept = true;
                            } else if (Z_keep > 0.0) {
                                const double p_draft = w_cand / Z_keep;
                                if (use_q) {
                                    if (p_draft >= sm.q_chosen) {
                                        accept = true;
                                    } else {
                                        const double u_acc = s21_philox_u01_f64(p.seed, ctr_accept);
                                        accept = (u_acc * sm.q_chosen < p_draft);
                                    }
                                } else {
                                    const double u_acc = s21_philox_u01_f64(p.seed, ctr_accept);
                                    accept = (u_acc < p_draft);
                                }
                            }
                        }
                        if (accept) {
                            sm.out_tok   = draft_cand;
                            sm.out_acc   = 1u;
                            sm.fast_done = 1u;
                        } else if (use_q) {
                            const double inv_z = (Z_keep > 0.0) ? (1.0 / Z_keep) : 0.0;
                            double Z_res = 0.0;
                            int32_t last_res = -1;
                            for (uint32_t i = 0u; i < keep; ++i) {
                                const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                const double pi = ((z >= -40.0f) ? (double)expf(z) : 0.0) * inv_z;
                                const double qi = s21_lookup_q(sm.u.c.cand_id[i], sm);
                                const double ri = (pi > qi) ? (pi - qi) : 0.0;
                                if (ri > 0.0) { Z_res += ri; last_res = sm.u.c.cand_id[i]; }
                            }
                            const double u_corr = s21_philox_u01_f64(p.seed, ctr_corr);
                            if (Z_res > 1e-12 && last_res >= 0) {
                                const double target = u_corr * Z_res;
                                double acc = 0.0;
                                int32_t picked = last_res;
                                for (uint32_t i = 0u; i < keep; ++i) {
                                    const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                    const double pi = ((z >= -40.0f) ? (double)expf(z) : 0.0) * inv_z;
                                    const double qi = s21_lookup_q(sm.u.c.cand_id[i], sm);
                                    const double ri = (pi > qi) ? (pi - qi) : 0.0;
                                    if (ri > 0.0) {
                                        picked = sm.u.c.cand_id[i];
                                        acc += ri;
                                        if (acc > target) break;
                                    }
                                }
                                sm.out_tok = picked;
                            } else if (Z_keep > 0.0) {
                                const double target = u_corr * Z_keep;
                                double acc = 0.0;
                                int32_t picked = sm.u.c.cand_id[keep - 1u];
                                for (uint32_t i = 0u; i < keep; ++i) {
                                    const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                    if (z >= -40.0f) acc += (double)expf(z);
                                    if (acc > target) { picked = sm.u.c.cand_id[i]; break; }
                                }
                                sm.out_tok = picked;
                            } else {
                                sm.out_tok = sm.final_argmax;
                            }
                            sm.out_acc   = 0u;
                            sm.fast_done = 1u;
                        } else {
                            double Z_rem = 0.0;
                            int32_t fallback_tok = sm.final_argmax;
                            bool got_first = false;
                            for (uint32_t i = 0u; i < keep; ++i) {
                                if ((int32_t)i == cand_pos) continue;
                                if (!got_first) { fallback_tok = sm.u.c.cand_id[i]; got_first = true; }
                                const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                if (z >= -40.0f) Z_rem += (double)expf(z);
                            }
                            if (Z_rem <= 0.0 || !got_first) {
                                sm.out_tok = fallback_tok;
                            } else {
                                const double u_corr = s21_philox_u01_f64(p.seed, ctr_corr);
                                const double target = u_corr * Z_rem;
                                double acc = 0.0;
                                int32_t picked = fallback_tok;
                                for (uint32_t i = 0u; i < keep; ++i) {
                                    if ((int32_t)i == cand_pos) continue;
                                    picked = sm.u.c.cand_id[i];
                                    const float z = s21_centered_scaled(sm.u.c.cand_x[i], xmax, temp);
                                    if (z >= -40.0f) acc += (double)expf(z);
                                    if (acc > target) break;
                                }
                                sm.out_tok = picked;
                            }
                            sm.out_acc   = 0u;
                            sm.fast_done = 1u;
                        }
                    }
                }
            }
            __syncthreads();
            if (sm.fast_done != 0u) return;
        }
    }

    /* ---------- Exact Fallback Path: In-CTA SMEM Radix Top-K / Min-P / Top-P + Inverse-CDF ---------- */
    const float xmax = sm.final_xmax;
    const uint32_t z0_key = s21_float_order_key(0.0f);
    if (tid == 0u) {
        sm.kth_key      = 0u;
        sm.kth_max_vid  = 0xFFFFFFFFu;
        sm.minp_z_key   = is_minp ? min(s21_float_order_key(z_minp), z0_key) : 0u;
        sm.topp_z_key   = 0u;
        sm.topp_max_vid = 0xFFFFFFFFu;
        sm.topp_nocut   = is_topp ? 0u : 1u;
    }
    __syncthreads();

    /* 1. Exact Radix Top-K (run-length coalesced SMEM histogram + exact lowest-id tie-breaking) */
    if (is_topk) {
        uint32_t prefix = 0u;
        uint32_t rem    = p.top_k;
        uint32_t found_all = 1u;
        for (int shift = 24; shift >= 0; shift -= 8) {
            sm.u.r.hist32[tid] = 0u;
            __syncthreads();
            const uint32_t mask = s21_radix_pass_mask(shift);
            uint32_t run_bin = 256u;
            uint32_t run_cnt = 0u;
            for (uint32_t base = tid << 2; base < V; base += S21_THREADS << 2) {
                const bool full = (base + 4u <= V);
                const float4 raw = full ? s21_load_quad_full(row, base, align_mode)
                                        : s21_load_quad_partial(row, base, V);
                const float4 q   = s21_apply_quad<APPLY_SOFTCAP>(raw, base, V, pv, full);
                auto hadd = [&](float x) {
                    if (isfinite(x)) {
                        const uint32_t key = s21_float_order_key(x);
                        if ((key & mask) == prefix) {
                            const uint32_t bin = (key >> shift) & 255u;
                            if (bin != run_bin) {
                                if (run_cnt != 0u) atomicAdd(&sm.u.r.hist32[run_bin], run_cnt);
                                run_bin = bin;
                                run_cnt = 0u;
                            }
                            ++run_cnt;
                        }
                    }
                };
                hadd(q.x); hadd(q.y); hadd(q.z); hadd(q.w);
            }
            if (run_cnt != 0u) atomicAdd(&sm.u.r.hist32[run_bin], run_cnt);
            __syncthreads();
            if (tid == 0u) {
                uint32_t r_cur = rem;
                int d = 255;
                bool hit = false;
                for (; d >= 0; --d) {
                    const uint32_t c = sm.u.r.hist32[d];
                    if (c >= r_cur) { hit = true; break; }
                    r_cur -= c;
                }
                if (!hit) {
                    sm.red_u[0] = 0u;
                    sm.red_u[1] = 0u;
                    sm.red_u[2] = 0u;
                    sm.red_u[3] = 0u;
                } else {
                    sm.red_u[0] = prefix | ((uint32_t)d << shift);
                    sm.red_u[1] = r_cur;
                    sm.red_u[2] = 1u;
                    sm.red_u[3] = sm.u.r.hist32[d];
                }
            }
            __syncthreads();
            prefix    = sm.red_u[0];
            rem       = sm.red_u[1];
            found_all = sm.red_u[2];
            if (found_all == 0u) break;
        }
        if (found_all != 0u) {
            const uint32_t tie_cnt = sm.red_u[3];
            if (tid == 0u) sm.kth_key = prefix;
            __syncthreads();
            if (tie_cnt > rem && rem > 0u) {
                const uint32_t kkey = prefix;
                const uint32_t max_vid = s21_radix_nth_vid<APPLY_SOFTCAP>(
                    row, V, align_mode, pv, sm, rem,
                    [kkey](float x, uint32_t) { return s21_float_order_key(x) == kkey; });
                if (tid == 0u) sm.kth_max_vid = max_vid;
                __syncthreads();
            }
        }
    }

    const uint32_t kth_key     = sm.kth_key;
    const uint32_t kth_max_vid = sm.kth_max_vid;
    const uint32_t minp_z_key  = sm.minp_z_key;

    auto pass_km = [&](float x, uint32_t v, float& z_out, uint32_t& zk_out) -> bool {
        if (!isfinite(x)) return false;
        const uint32_t xk = s21_float_order_key(x);
        if (xk < kth_key || (xk == kth_key && v > kth_max_vid)) return false;
        z_out  = s21_centered_scaled(x, xmax, temp);
        zk_out = s21_float_order_key(z_out);
        return (zk_out >= minp_z_key);
    };

    /* 2. Exact Radix Top-P (run-length coalesced SMEM histogram + exact lowest-id tie-breaking) */
    if (is_topp) {
        double km_sum = 0.0;
        for (uint32_t base = tid << 2; base < V; base += S21_THREADS << 2) {
            const bool full = (base + 4u <= V);
            const float4 raw = full ? s21_load_quad_full(row, base, align_mode)
                                    : s21_load_quad_partial(row, base, V);
            const float4 q   = s21_apply_quad<APPLY_SOFTCAP>(raw, base, V, pv, full);
            float tsum = 0.0f;
            auto acc_km = [&](float x, uint32_t v) {
                float z; uint32_t zk;
                if (v < V && pass_km(x, v, z, zk) && z >= -32.0f) tsum += expf(z);
            };
            acc_km(q.x, base + 0u);
            acc_km(q.y, base + 1u);
            acc_km(q.z, base + 2u);
            acc_km(q.w, base + 3u);
            km_sum += (double)tsum;
        }
        const double Z_km = s21_block_sum_f64(km_sum, sm);
        if (Z_km > 0.0) {
            const float inv_zkm = (float)(1.0 / Z_km);
            const unsigned long long raw_lim = (unsigned long long)ceil((double)p.top_p * S21_MASS_ONE);
            const unsigned long long limit64 = (raw_lim == 0ULL) ? 1ULL : raw_lim;

            uint32_t prefix = 0u;
            unsigned long long above64 = 0ULL;
            bool hit_topp = true;
            uint32_t last_bin_cnt = 0u;

            for (int shift = 24; shift >= 0; shift -= 8) {
                sm.u.r.hist64[tid] = 0ULL;
                sm.u.r.hist32[tid] = 0u;
                __syncthreads();
                const uint32_t mask = s21_radix_pass_mask(shift);
                uint32_t run_bin = 256u;
                unsigned long long run_m64 = 0ULL;
                uint32_t run_cnt = 0u;
                for (uint32_t base = tid << 2; base < V; base += S21_THREADS << 2) {
                    const bool full = (base + 4u <= V);
                    const float4 raw = full ? s21_load_quad_full(row, base, align_mode)
                                            : s21_load_quad_partial(row, base, V);
                    const float4 q   = s21_apply_quad<APPLY_SOFTCAP>(raw, base, V, pv, full);
                    auto hadd = [&](float x, uint32_t v) {
                        float z; uint32_t zk;
                        if (v < V && pass_km(x, v, z, zk) && z >= -30.0f && (zk & mask) == prefix) {
                            const unsigned long long m64 = s21_fixed_mass_u64(expf(z) * inv_zkm);
                            if (m64 != 0ULL) {
                                const uint32_t bin = (zk >> shift) & 255u;
                                if (bin != run_bin) {
                                    if (run_m64 != 0ULL) {
                                        atomicAdd(&sm.u.r.hist64[run_bin], run_m64);
                                        if (shift == 0) atomicAdd(&sm.u.r.hist32[run_bin], run_cnt);
                                    }
                                    run_bin = bin;
                                    run_m64 = 0ULL;
                                    run_cnt = 0u;
                                }
                                run_m64 += m64;
                                ++run_cnt;
                            }
                        }
                    };
                    hadd(q.x, base + 0u);
                    hadd(q.y, base + 1u);
                    hadd(q.z, base + 2u);
                    hadd(q.w, base + 3u);
                }
                if (run_m64 != 0ULL) {
                    atomicAdd(&sm.u.r.hist64[run_bin], run_m64);
                    if (shift == 0) atomicAdd(&sm.u.r.hist32[run_bin], run_cnt);
                }
                __syncthreads();
                if (tid == 0u) {
                    unsigned long long a = above64;
                    int d = 255;
                    bool hit = false;
                    for (; d >= 0; --d) {
                        if (a + sm.u.r.hist64[d] >= limit64) { hit = true; break; }
                        a += sm.u.r.hist64[d];
                    }
                    if (!hit) {
                        sm.red_u[0] = 0u;
                        sm.red_u[1] = 0u;
                        sm.red_u[2] = 0u;
                    } else {
                        sm.red_u[0] = prefix | ((uint32_t)d << shift);
                        sm.red_u[1] = 1u;
                        sm.red_u[2] = (shift == 0) ? sm.u.r.hist32[d] : 0u;
                        sm.red_d[0] = (double)a;
                    }
                }
                __syncthreads();
                prefix       = sm.red_u[0];
                hit_topp     = (sm.red_u[1] != 0u);
                last_bin_cnt = sm.red_u[2];
                above64      = (unsigned long long)sm.red_d[0];
                if (!hit_topp) break;
            }

            if (!hit_topp) {
                if (tid == 0u) sm.topp_nocut = 1u;
                __syncthreads();
            } else {
                const uint32_t clamped_zk = min(prefix, z0_key);
                if (tid == 0u) sm.topp_z_key = clamped_zk;
                __syncthreads();

                if (last_bin_cnt > 1u && clamped_zk == prefix) {
                    /* Compute exact strict-above mass in FP64 to resolve exact tie cutoff */
                    double strict_sum = 0.0;
                    for (uint32_t base = tid << 2; base < V; base += S21_THREADS << 2) {
                        const bool full = (base + 4u <= V);
                        const float4 raw = full ? s21_load_quad_full(row, base, align_mode)
                                                : s21_load_quad_partial(row, base, V);
                        const float4 q   = s21_apply_quad<APPLY_SOFTCAP>(raw, base, V, pv, full);
                        float tsum = 0.0f;
                        auto acc_s = [&](float x, uint32_t v) {
                            float z; uint32_t zk;
                            if (v < V && pass_km(x, v, z, zk) && zk > clamped_zk && z >= -32.0f) tsum += expf(z);
                        };
                        acc_s(q.x, base + 0u); acc_s(q.y, base + 1u);
                        acc_s(q.z, base + 2u); acc_s(q.w, base + 3u);
                        strict_sum += (double)tsum;
                    }
                    const double tot_strict = s21_block_sum_f64(strict_sum, sm);
                    const double tie_w = (double)expf(s21_order_key_to_float(clamped_zk));
                    const double deficit = (double)p.top_p * Z_km - tot_strict;
                    uint32_t need = 1u;
                    if (tie_w > 0.0 && deficit > 0.0) {
                        const double dn = ceil(deficit / tie_w);
                        need = (dn >= (double)last_bin_cnt) ? last_bin_cnt : ((dn < 1.0) ? 1u : (uint32_t)dn);
                    }
                    if (need < last_bin_cnt) {
                        const uint32_t max_vid = s21_radix_nth_vid<APPLY_SOFTCAP>(
                            row, V, align_mode, pv, sm, need,
                            [&](float x, uint32_t v) {
                                float z; uint32_t zk;
                                return pass_km(x, v, z, zk) && (zk == clamped_zk);
                            });
                        if (tid == 0u) {
                            uint32_t mv = max_vid;
                            if (clamped_zk == z0_key && mv < (uint32_t)sm.final_argmax) mv = (uint32_t)sm.final_argmax;
                            sm.topp_max_vid = mv;
                        }
                        __syncthreads();
                    }
                }
            }
        } else {
            if (tid == 0u) sm.topp_nocut = 1u;
            __syncthreads();
        }
    }

    const uint32_t topp_z_key   = sm.topp_z_key;
    const uint32_t topp_max_vid = sm.topp_max_vid;
    const bool     topp_active  = (sm.topp_nocut == 0u);

    auto in_final_support = [&](float x, uint32_t v, float& z_out) -> bool {
        uint32_t zk;
        if (!pass_km(x, v, z_out, zk)) return false;
        if (!topp_active) return true;
        return (zk > topp_z_key) || (zk == topp_z_key && v <= topp_max_vid);
    };

    /* 3. Exact per-thread filtered sum over final support S (plus non-draft probe for SPEC_MODE) */
    double my_fsum = 0.0;
    uint32_t my_has_other = 0u;
    for (uint32_t base = tid << 2; base < V; base += S21_THREADS << 2) {
        const bool full = (base + 4u <= V);
        const float4 raw = full ? s21_load_quad_full(row, base, align_mode)
                                : s21_load_quad_partial(row, base, V);
        const float4 q   = s21_apply_quad<APPLY_SOFTCAP>(raw, base, V, pv, full);
        double tsum = 0.0;
        auto acc_f = [&](float x, uint32_t v) {
            float z;
            if (v < V && in_final_support(x, v, z)) {
                if (SPEC_MODE && draft_cand >= 0 && (int32_t)v != draft_cand) my_has_other = 1u;
                if (z >= -36.0f) tsum += (double)expf(z);
            }
        };
        acc_f(q.x, base + 0u);
        acc_f(q.y, base + 1u);
        acc_f(q.z, base + 2u);
        acc_f(q.w, base + 3u);
        my_fsum += tsum;
    }

    sm.u.r.thr_sum[tid] = my_fsum;
    const uint32_t any_other = SPEC_MODE ? s21_block_sum_u32(my_has_other, sm) : 1u;
    __syncthreads();

    int32_t excl_tok = -1;
    if (tid == 0u) {
        double Z_S = 0.0;
        for (uint32_t t = 0u; t < S21_THREADS; ++t) Z_S += sm.u.r.thr_sum[t];
        sm.use_q_res = 0u;
        sm.z_s_saved = Z_S;

        bool decided = false;
        double sample_u = 0.0;

        if (SPEC_MODE && draft_cand >= 0) {
            bool cand_in = false;
            double w_cand = 0.0;
            if ((uint32_t)draft_cand < V) {
                const float xc = pv.eval_scalar<APPLY_SOFTCAP>(row[(uint32_t)draft_cand], (uint32_t)draft_cand);
                float zc = 0.0f;
                if (in_final_support(xc, (uint32_t)draft_cand, zc)) {
                    cand_in = true;
                    w_cand  = (zc >= -36.0f) ? (double)expf(zc) : 0.0;
                }
            }
            const bool use_q = (sm.q_keff > 0u);
            bool accept = false;
            if (cand_in) {
                if (!use_q && any_other == 0u) {
                    accept = true;
                } else if (Z_S > 0.0) {
                    const double p_draft = w_cand / Z_S;
                    if (use_q) {
                        if (p_draft >= sm.q_chosen) {
                            accept = true;
                        } else {
                            const double u_acc = s21_philox_u01_f64(p.seed, ctr_accept);
                            accept = (u_acc * sm.q_chosen < p_draft);
                        }
                    } else {
                        const double u_acc = s21_philox_u01_f64(p.seed, ctr_accept);
                        accept = (u_acc < p_draft);
                    }
                }
            }
            if (accept) {
                sm.out_tok = draft_cand;
                sm.out_acc = 1u;
                sm.win_tid = S21_THREADS;
                decided = true;
            } else if (use_q) {
                sm.out_acc = 0u;
                if (Z_S > 0.0) {
                    double delta_total = 0.0;
                    for (uint32_t j = 0u; j < sm.q_keff; ++j) {
                        const int32_t qv_id = sm.q_id[j];
                        if (qv_id >= 0 && (uint32_t)qv_id < V) {
                            const float xq = pv.eval_scalar<APPLY_SOFTCAP>(row[(uint32_t)qv_id], (uint32_t)qv_id);
                            float zq = 0.0f;
                            if (in_final_support(xq, (uint32_t)qv_id, zq)) {
                                const double wq = (zq >= -36.0f) ? (double)expf(zq) : 0.0;
                                delta_total += fmin(wq, sm.q_norm[j] * Z_S);
                            }
                        }
                    }
                    const double Z_res_unnorm = fmax(0.0, Z_S - delta_total);
                    if (Z_res_unnorm > 1e-12 * Z_S) {
                        for (uint32_t j = 0u; j < sm.q_keff; ++j) {
                            const int32_t qv_id = sm.q_id[j];
                            if (qv_id >= 0 && (uint32_t)qv_id < V) {
                                const float xq = pv.eval_scalar<APPLY_SOFTCAP>(row[(uint32_t)qv_id], (uint32_t)qv_id);
                                float zq = 0.0f;
                                if (in_final_support(xq, (uint32_t)qv_id, zq)) {
                                    const double wq = (zq >= -36.0f) ? (double)expf(zq) : 0.0;
                                    const double dw = fmin(wq, sm.q_norm[j] * Z_S);
                                    const uint32_t qtid = ((uint32_t)qv_id >> 2) & (S21_THREADS - 1u);
                                    sm.u.r.thr_sum[qtid] = fmax(0.0, sm.u.r.thr_sum[qtid] - dw);
                                }
                            }
                        }
                        double Z_recheck = 0.0;
                        for (uint32_t t = 0u; t < S21_THREADS; ++t) Z_recheck += sm.u.r.thr_sum[t];
                        Z_S = Z_recheck;
                        sm.use_q_res = 1u;
                    }
                }
                excl_tok = -1;
                sample_u = s21_philox_u01_f64(p.seed, ctr_corr);
            } else {
                sm.out_acc = 0u;
                if (cand_in) {
                    const uint32_t ctid = ((uint32_t)draft_cand >> 2) & (S21_THREADS - 1u);
                    sm.u.r.thr_sum[ctid] = fmax(0.0, sm.u.r.thr_sum[ctid] - w_cand);
                    Z_S = fmax(0.0, Z_S - w_cand);
                }
                excl_tok = draft_cand;
                sample_u = s21_philox_u01_f64(p.seed, ctr_corr);
            }
        } else {
            sm.out_acc = SPEC_MODE ? 1u : 0u;
            sample_u = s21_philox_u01_f64(p.seed, ctr_accept);
        }

        if (!decided) {
            if (Z_S <= 0.0) {
                sm.out_tok = sm.final_argmax;
                sm.win_tid = S21_THREADS;
            } else {
                const double target = sample_u * Z_S;
                double acc = 0.0;
                uint32_t wt = 0u;
                uint32_t last_nz = 0u;
                double rem = target;
                bool found = false;
                for (uint32_t t = 0u; t < S21_THREADS; ++t) {
                    const double ts = sm.u.r.thr_sum[t];
                    if (ts > 0.0) last_nz = t;
                    if (acc + ts > target) {
                        wt    = t;
                        rem   = target - acc;
                        found = true;
                        break;
                    }
                    acc += ts;
                }
                if (!found) {
                    wt  = last_nz;
                    rem = sm.u.r.thr_sum[last_nz];
                }
                sm.win_tid = wt;
                sm.win_rem = rem;
                sm.red_i[0] = excl_tok;
            }
        }
    }
    __syncthreads();

    /* 4. Winning thread locates exact token in its stride-256 slice (L2-warm, ~2 us) */
    const uint32_t win_tid = sm.win_tid;
    if (win_tid < S21_THREADS && tid == win_tid) {
        const double rem_target = sm.win_rem;
        const int32_t excl = sm.red_i[0];
        const bool use_q_res = (SPEC_MODE && sm.use_q_res != 0u);
        const double z_s_orig = sm.z_s_saved;
        double acc = 0.0;
        int32_t picked = sm.final_argmax;
        bool done = false;
        for (uint32_t base = tid << 2; base < V && !done; base += S21_THREADS << 2) {
            const bool full = (base + 4u <= V);
            const float4 raw = full ? s21_load_quad_full(row, base, align_mode)
                                    : s21_load_quad_partial(row, base, V);
            const float4 q   = s21_apply_quad<APPLY_SOFTCAP>(raw, base, V, pv, full);
            auto step = [&](float x, uint32_t v) {
                if (done || v >= V || (int32_t)v == excl) return;
                float z;
                if (in_final_support(x, v, z)) {
                    double w = (z >= -36.0f) ? (double)expf(z) : 0.0;
                    if (use_q_res && w > 0.0) {
                        const double qv = s21_lookup_q((int32_t)v, sm);
                        if (qv > 0.0) w = fmax(0.0, w - qv * z_s_orig);
                    }
                    if (w > 0.0) {
                        picked = (int32_t)v;
                        acc += w;
                        if (acc > rem_target) done = true;
                    }
                }
            };
            step(q.x, base + 0u);
            step(q.y, base + 1u);
            step(q.z, base + 2u);
            step(q.w, base + 3u);
        }
        sm.out_tok = picked;
    }
    __syncthreads();
}

/* --- 21A. GPU Presence-Penalty Bitset Kernels --- */

static __global__ void __launch_bounds__(256) k_s21_presence_clear_slots(
    uint32_t* __restrict__ presence_bits,
    uint32_t words_per_slot,
    const uint32_t* __restrict__ slot_ids,
    const uint8_t* __restrict__ reset_flags)
{
    const uint32_t b = blockIdx.x;
    if (reset_flags != nullptr && reset_flags[b] == 0u) return;
    const uint32_t slot = (slot_ids != nullptr) ? slot_ids[b] : b;
    uint32_t* dst = presence_bits + (size_t)slot * words_per_slot;

    if ((((uintptr_t)dst) & 15u) == 0u) {
        const uint32_t n4 = words_per_slot >> 2;
        uint4* dst4 = (uint4*)dst;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = z4;
        const uint32_t tail = (n4 << 2) + threadIdx.x;
        if (tail < words_per_slot) dst[tail] = 0u;
    } else {
        for (uint32_t i = threadIdx.x; i < words_per_slot; i += blockDim.x) dst[i] = 0u;
    }
}

static __global__ void __launch_bounds__(256) k_s21_presence_clear_from_params(
    uint32_t* __restrict__ presence_bits,
    uint32_t words_per_slot,
    const Ink2GpuSamplingParam* __restrict__ params)
{
    const uint32_t b = blockIdx.x;
    if (params[b].presence_reset == 0u) return;
    const uint32_t slot = params[b].slot_id;
    uint32_t* dst = presence_bits + (size_t)slot * words_per_slot;

    if ((((uintptr_t)dst) & 15u) == 0u) {
        const uint32_t n4 = words_per_slot >> 2;
        uint4* dst4 = (uint4*)dst;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = z4;
        const uint32_t tail = (n4 << 2) + threadIdx.x;
        if (tail < words_per_slot) dst[tail] = 0u;
    } else {
        for (uint32_t i = threadIdx.x; i < words_per_slot; i += blockDim.x) dst[i] = 0u;
    }
}

static __global__ void __launch_bounds__(32) k_s21_presence_mark_tokens(
    uint32_t* __restrict__ presence_bits,
    uint32_t words_per_slot,
    const uint32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ tokens,
    const uint32_t* __restrict__ counts,
    uint32_t tok_stride,
    uint32_t vocab_size)
{
    const uint32_t b    = blockIdx.x;
    const uint32_t slot = (slot_ids != nullptr) ? slot_ids[b] : b;
    const uint32_t cnt  = (counts   != nullptr) ? counts[b]   : 1u;
    uint32_t* dst = presence_bits + (size_t)slot * words_per_slot;
    const int32_t* src = tokens + (size_t)b * tok_stride;
    for (uint32_t k = threadIdx.x; k < cnt; k += 32u) {
        const int32_t tok = src[k];
        if (tok >= 0 && (uint32_t)tok < vocab_size) {
            const uint32_t w = (uint32_t)tok >> 5;
            if (w < words_per_slot) {
                atomicOr(&dst[w], 1u << ((uint32_t)tok & 31u));
            }
        }
    }
}

void launch_presence_clear_slots(uint32_t* d_presence_bits,
                                 uint32_t words_per_slot,
                                 const uint32_t* d_slot_ids,
                                 const uint8_t* d_reset_flags,
                                 uint32_t B,
                                 cudaStream_t stream) {
    if (!d_presence_bits || words_per_slot == 0u || B == 0u) return;
    k_s21_presence_clear_slots<<<B, 256, 0, stream>>>(
        d_presence_bits, words_per_slot, d_slot_ids, d_reset_flags);
}

void launch_presence_mark_tokens(uint32_t* d_presence_bits,
                                 uint32_t words_per_slot,
                                 const uint32_t* d_slot_ids,
                                 const int32_t* d_tokens,
                                 const uint32_t* d_counts,
                                 uint32_t tok_stride,
                                 uint32_t B,
                                 uint32_t vocab_size,
                                 cudaStream_t stream) {
    if (!d_presence_bits || !d_tokens || words_per_slot == 0u || B == 0u || vocab_size == 0u) return;
    k_s21_presence_mark_tokens<<<B, 32, 0, stream>>>(
        d_presence_bits, words_per_slot, d_slot_ids, d_tokens, d_counts, tok_stride, vocab_size);
}

/* --- 21B. Zero-D2H GPU Unified Sampler Kernel --- */

template <bool APPLY_SOFTCAP>
static __global__ void __launch_bounds__(S21_THREADS, 2) k_s21_sample_logits_gpu(
    const float* __restrict__ logits,
    const Ink2GpuSamplingParam* __restrict__ params,
    uint32_t* __restrict__ presence_bits,
    uint32_t words_per_slot,
    int32_t* __restrict__ out_tokens,
    uint32_t V,
    bool mark_presence)
{
    __shared__ S21SamplerSmem sm;
    const uint32_t b = blockIdx.x;
    const Ink2GpuSamplingParam p = params[b];

    S21PresenceView pv{};
    if (presence_bits != nullptr && words_per_slot > 0u &&
        isfinite(p.presence_penalty) && p.presence_penalty != 0.0f) {
        pv.pbits      = presence_bits + (size_t)p.slot_id * words_per_slot;
        pv.words      = words_per_slot;
        pv.pen        = p.presence_penalty;
        pv.s_wave     = nullptr;
        pv.n_wave     = 0u;
        pv.wave_bloom = 0ull;
    }

    const float* row = logits + (size_t)b * V;
    s21_eval_row<APPLY_SOFTCAP, false>(row, V, p, pv, -1, nullptr, p.counter, p.counter, sm);

    if (threadIdx.x == 0u) {
        const int32_t tok = sm.out_tok;
        out_tokens[b] = tok;
        if (mark_presence && presence_bits != nullptr && words_per_slot > 0u &&
            tok >= 0 && (uint32_t)tok < V) {
            const uint32_t w = (uint32_t)tok >> 5;
            if (w < words_per_slot) {
                atomicOr(&presence_bits[(size_t)p.slot_id * words_per_slot + w],
                         1u << ((uint32_t)tok & 31u));
            }
        }
    }
}

void launch_sample_logits_gpu(const float* d_logits,
                              const Ink2GpuSamplingParam* d_params,
                              uint32_t* d_presence_bits,
                              uint32_t words_per_slot,
                              int32_t* d_out_tokens,
                              uint32_t B,
                              uint32_t V,
                              bool apply_softcap,
                              bool mark_presence,
                              cudaStream_t stream) {
    if (!d_logits || !d_params || !d_out_tokens || B == 0u || V == 0u) return;
    if (d_presence_bits != nullptr && words_per_slot > 0u) {
        k_s21_presence_clear_from_params<<<B, 256, 0, stream>>>(
            d_presence_bits, words_per_slot, d_params);
    }
    if (apply_softcap) {
        k_s21_sample_logits_gpu<true><<<B, S21_THREADS, 0, stream>>>(
            d_logits, d_params, d_presence_bits, words_per_slot, d_out_tokens, V, mark_presence);
    } else {
        k_s21_sample_logits_gpu<false><<<B, S21_THREADS, 0, stream>>>(
            d_logits, d_params, d_presence_bits, words_per_slot, d_out_tokens, V, mark_presence);
    }
}

/* --- 21C. Zero-D2H GPU Mixed Speculative Acceptance & Rejection Kernels --- */

template <bool APPLY_SOFTCAP>
static __global__ void __launch_bounds__(S21_THREADS, 2) k_s21_spec_eval_rows(
    const float* __restrict__ logits,
    const int32_t* __restrict__ draft_toks,
    uint32_t draft_stride,
    const Ink2GpuSamplingParam* __restrict__ params,
    const uint32_t* __restrict__ max_emit,
    const uint32_t* __restrict__ presence_bits,
    uint32_t words_per_slot,
    const Ink2DraftDist* __restrict__ draft_dists,
    uint32_t draft_dist_stride,
    uint32_t K_ver,
    uint32_t V)
{
    __shared__ S21SamplerSmem sm;
    const uint32_t r = blockIdx.x;
    const uint32_t b = r / K_ver;
    const uint32_t k = r - b * K_ver;

    uint32_t limit = K_ver;
    if (max_emit != nullptr) {
        const uint32_t me = max_emit[b];
        if (me < limit) limit = me;
    }
    if (limit < 1u) limit = 1u;
    if (k >= limit) return;

    const uint32_t checked = limit - 1u;
    const bool     is_bonus = (k == checked);
    const Ink2GpuSamplingParam p = params[b];
    const int32_t* d_row = draft_toks + (size_t)b * draft_stride;
    const int32_t  cand  = is_bonus ? -1 : d_row[k + 1u];

    const Ink2DraftDist* q_dist = nullptr;
    if (draft_dists != nullptr && !is_bonus && !s21_is_greedy(p)) {
        const bool in_stride = (draft_dist_stride > 0u) ? (k < draft_dist_stride) : (b == 0u);
        if (in_stride) {
            q_dist = draft_dists + (size_t)b * draft_dist_stride + k;
        }
    }

    const bool has_pen = isfinite(p.presence_penalty) && (p.presence_penalty != 0.0f);
    const uint32_t n_wave = (has_pen && k > 0u) ? ((k < 16u) ? k : 15u) : 0u;
    if (n_wave > 0u && threadIdx.x < n_wave) {
        sm.wave_toks[threadIdx.x] = d_row[1u + threadIdx.x];
    }
    if (n_wave > 0u) __syncthreads();

    S21PresenceView pv{};
    if (has_pen) {
        pv.pbits      = (presence_bits != nullptr && words_per_slot > 0u)
                            ? (presence_bits + (size_t)p.slot_id * words_per_slot)
                            : nullptr;
        pv.words      = words_per_slot;
        pv.pen        = p.presence_penalty;
        pv.s_wave     = sm.wave_toks;
        pv.n_wave     = n_wave;
        uint64_t bloom = 0ull;
        for (uint32_t i = 0u; i < n_wave; ++i) {
            const int32_t t = sm.wave_toks[i];
            if (t >= 0 && (uint32_t)t < V) {
                bloom |= (1ull << (((uint32_t)t >> 5) & 63u));
            }
        }
        pv.wave_bloom = bloom;
    }

    const uint64_t ctr_accept = p.counter + (uint64_t)k * 2ull;
    const uint64_t ctr_corr   = ctr_accept + 1ull;
    const float* row = logits + (size_t)r * V;

    s21_eval_row<APPLY_SOFTCAP, true>(row, V, p, pv, cand, q_dist, ctr_accept, ctr_corr, sm);

    if (threadIdx.x == 0u) {
        g_s21_spec_row_tok[r] = sm.out_tok;
        g_s21_spec_row_acc[r] = sm.out_acc;
    }
}

static __global__ void __launch_bounds__(32) k_s21_spec_finalize_mixed(
    const Ink2GpuSamplingParam* __restrict__ params,
    const uint32_t* __restrict__ max_emit,
    uint32_t* __restrict__ presence_bits,
    uint32_t words_per_slot,
    int32_t* __restrict__ out_tokens,
    uint32_t out_stride,
    uint32_t* __restrict__ accept_lens,
    uint32_t* __restrict__ total_drafted_acc,
    uint32_t B,
    uint32_t K_ver,
    uint32_t V,
    int32_t eos_token_id,
    uint32_t ignore_eos_mask)
{
    const uint32_t lane = threadIdx.x;
    uint32_t sum_checked  = 0u;
    uint32_t sum_accepted = 0u;

    for (uint32_t b = lane; b < B; b += 32u) {
        uint32_t limit = K_ver;
        if (max_emit != nullptr) {
            const uint32_t me = max_emit[b];
            if (me < limit) limit = me;
        }
        if (limit < 1u) limit = 1u;

        const uint32_t checked = limit - 1u;
        const bool slot_ignore_eos = ((b < 32u) && (((ignore_eos_mask >> b) & 1u) != 0u));
        const uint32_t r_base  = b * K_ver;
        int32_t* o_row = out_tokens + (size_t)b * out_stride;

        uint32_t accepted    = 0u;
        uint32_t checked_eff = checked;
        uint32_t emit_len    = 0u;
        bool     matched_all = true;

        for (uint32_t k = 0u; k < checked; ++k) {
            const int32_t tok = g_s21_spec_row_tok[r_base + k];
            o_row[k] = tok;
            if (g_s21_spec_row_acc[r_base + k] != 0u) {
                ++accepted;
                if (!slot_ignore_eos && eos_token_id >= 0 && tok == eos_token_id) {
                    checked_eff = k + 1u;
                    emit_len    = k + 1u;
                    matched_all = false;
                    break;
                }
            } else {
                emit_len    = k + 1u;
                matched_all = false;
                break;
            }
        }
        if (matched_all) {
            o_row[checked] = g_s21_spec_row_tok[r_base + checked];
            emit_len       = checked + 1u;
        }

        accept_lens[b] = emit_len;

        /* Mark ONLY the emit_len emitted tokens in d_presence_bits[slot_id] (zero leak on rejected drafts!) */
        if (presence_bits != nullptr && words_per_slot > 0u) {
            const uint32_t slot = params[b].slot_id;
            uint32_t* dst = presence_bits + (size_t)slot * words_per_slot;
            for (uint32_t k = 0u; k < emit_len; ++k) {
                const int32_t tok = o_row[k];
                if (tok >= 0 && (uint32_t)tok < V) {
                    const uint32_t w = (uint32_t)tok >> 5;
                    if (w < words_per_slot) {
                        atomicOr(&dst[w], 1u << ((uint32_t)tok & 31u));
                    }
                }
            }
        }

        sum_checked  += checked_eff;
        sum_accepted += accepted;
    }

    if (total_drafted_acc != nullptr) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_checked  += __shfl_down_sync(0xFFFFFFFFu, sum_checked,  off);
            sum_accepted += __shfl_down_sync(0xFFFFFFFFu, sum_accepted, off);
        }
        if (lane == 0u) {
            total_drafted_acc[0] = sum_checked;
            total_drafted_acc[1] = sum_accepted;
        }
    }
}

void launch_spec_accept_mixed_gpu(const float* d_logits,
                                  const int32_t* d_draft_toks,
                                  uint32_t draft_stride,
                                  const Ink2GpuSamplingParam* d_params,
                                  const uint32_t* d_max_emit,
                                  uint32_t* d_presence_bits,
                                  uint32_t words_per_slot,
                                  int32_t* d_out_tokens,
                                  uint32_t out_stride,
                                  uint32_t* d_accept_lens,
                                  uint32_t* d_total_drafted_acc,
                                  uint32_t B,
                                  uint32_t K_ver,
                                  uint32_t V,
                                  bool apply_softcap,
                                  cudaStream_t stream,
                                  const Ink2DraftDist* d_draft_dists,
                                  uint32_t draft_dist_stride,
                                  int32_t eos_token_id,
                                  uint32_t ignore_eos_mask) {
    if (!d_logits || !d_draft_toks || !d_params || !d_out_tokens || !d_accept_lens ||
        B == 0u || K_ver == 0u || V == 0u || (size_t)B * K_ver > S21_SPEC_MAX_ROWS) {
        return;
    }
    if (d_presence_bits != nullptr && words_per_slot > 0u) {
        k_s21_presence_clear_from_params<<<B, 256, 0, stream>>>(
            d_presence_bits, words_per_slot, d_params);
    }
    const uint32_t total_rows = B * K_ver;
    if (apply_softcap) {
        k_s21_spec_eval_rows<true><<<total_rows, S21_THREADS, 0, stream>>>(
            d_logits, d_draft_toks, draft_stride, d_params, d_max_emit,
            d_presence_bits, words_per_slot, d_draft_dists, draft_dist_stride, K_ver, V);
    } else {
        k_s21_spec_eval_rows<false><<<total_rows, S21_THREADS, 0, stream>>>(
            d_logits, d_draft_toks, draft_stride, d_params, d_max_emit,
            d_presence_bits, words_per_slot, d_draft_dists, draft_dist_stride, K_ver, V);
    }
    k_s21_spec_finalize_mixed<<<1, 32, 0, stream>>>(
        d_params, d_max_emit, d_presence_bits, words_per_slot,
        d_out_tokens, out_stride, d_accept_lens, d_total_drafted_acc,
        B, K_ver, V, eos_token_id, ignore_eos_mask);
}

/* --- 21D. Zero-Overhead Runtime .svec Activation Steering Kernels (288 threads = 9 warps, H=2304 exact) --- */

static __device__ __forceinline__ void s21_steer_fma_bf16x8(
    float4& y0, float4& y1, const uint4& u_u4, float coeff)
{
    y0.x = fmaf(coeff, bf16x2_lo_f32(u_u4.x), y0.x);
    y0.y = fmaf(coeff, bf16x2_hi_f32(u_u4.x), y0.y);
    y0.z = fmaf(coeff, bf16x2_lo_f32(u_u4.y), y0.z);
    y0.w = fmaf(coeff, bf16x2_hi_f32(u_u4.y), y0.w);
    y1.x = fmaf(coeff, bf16x2_lo_f32(u_u4.z), y1.x);
    y1.y = fmaf(coeff, bf16x2_hi_f32(u_u4.z), y1.y);
    y1.z = fmaf(coeff, bf16x2_lo_f32(u_u4.w), y1.z);
    y1.w = fmaf(coeff, bf16x2_hi_f32(u_u4.w), y1.w);
}

template <bool IS_BF16, typename T>
static __global__ void __launch_bounds__(288) k_s21_svec_steer(
    T* __restrict__ h_buf,
    const uint32_t* __restrict__ slot_ids,
    const Ink2SlotSteeringDev* __restrict__ slot_cfg,
    const Ink2SteerBank* __restrict__ bank,
    uint32_t layer_idx,
    bool is_attn)
{
    const uint32_t m    = blockIdx.x;
    const uint32_t slot = (slot_ids != nullptr) ? slot_ids[m] : 0u;
    const Ink2SlotSteeringDev cfg = slot_cfg[slot];
    if (cfg.active == 0u || cfg.vector_id < 0 ||
        (cfg.proj_scale == 0.0f && cfg.add_scale == 0.0f)) {
        return;
    }
    const uint32_t vid = (uint32_t)cfg.vector_id;
    if (vid >= bank->num_vecs || vid >= INK2_STEER_MAX_VECS || layer_idx >= 64u) {
        return;
    }
    const Ink2SteerVecDesc& vd = bank->vecs[vid];
    if (vd.rank == 0u) return;
    const uint64_t lmask = is_attn ? vd.attn_layer_mask : vd.ffn_layer_mask;
    const uint64_t lbit  = 1ull << layer_idx;
    if ((lmask & lbit) == 0ull) return;
    const __nv_bfloat16* payload = is_attn ? vd.attn_data : vd.ffn_data;
    if (!payload) return;

    const uint32_t lidx = (uint32_t)__popcll(lmask & (lbit - 1ull));
    const __nv_bfloat16* u_base = payload + (size_t)lidx * vd.rank * INK2_H;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = tid * 8u;

    __shared__ float s_dot[8][9];

    float4 orig0, orig1;
    T* row_ptr = h_buf + (size_t)m * INK2_H + col8;
    if constexpr (IS_BF16) {
        load_bf16x8_f32(row_ptr, orig0, orig1);
    } else {
        orig0 = *(const float4*)(row_ptr);
        orig1 = *(const float4*)(row_ptr + 4u);
    }

    float4 out0 = orig0;
    float4 out1 = orig1;

    if (vd.rank == 1u) {
        const uint4 u_u4 = __ldg((const uint4*)(u_base + col8));
        const float p = warp_sum(bf16_oct_dot(u_u4, orig0, orig1));
        if (lane == 0u) s_dot[0][warp] = p;
        __syncthreads();
        const float dot   = sum9(s_dot[0]);
        const float coeff = cfg.add_scale - cfg.proj_scale * dot;
        s21_steer_fma_bf16x8(out0, out1, u_u4, coeff);
    } else {
        for (uint32_t r0 = 0u; r0 < vd.rank; r0 += 8u) {
            const uint32_t r_end = (r0 + 8u < vd.rank) ? (r0 + 8u) : vd.rank;
            const uint32_t r_cnt = r_end - r0;
            #pragma unroll 1
            for (uint32_t k = 0u; k < r_cnt; ++k) {
                const uint4 u_u4 = __ldg((const uint4*)(u_base + (size_t)(r0 + k) * INK2_H + col8));
                const float p = warp_sum(bf16_oct_dot(u_u4, orig0, orig1));
                if (lane == 0u) s_dot[k][warp] = p;
            }
            __syncthreads();
            #pragma unroll 1
            for (uint32_t k = 0u; k < r_cnt; ++k) {
                const float dot   = sum9(s_dot[k]);
                const float coeff = cfg.add_scale - cfg.proj_scale * dot;
                const uint4 u_u4  = __ldg((const uint4*)(u_base + (size_t)(r0 + k) * INK2_H + col8));
                s21_steer_fma_bf16x8(out0, out1, u_u4, coeff);
            }
            if (r_end < vd.rank) __syncthreads();
        }
    }

    if constexpr (IS_BF16) {
        *(uint4*)row_ptr = pack_bf16x8(out0, out1);
    } else {
        *(float4*)(row_ptr)      = out0;
        *(float4*)(row_ptr + 4u) = out1;
    }
}

void launch_svec_steer_bf16(__nv_bfloat16* d_h,
                            const uint32_t* d_slot_ids,
                            const Ink2SlotSteeringDev* d_slot_cfg,
                            const Ink2SteerBank* d_bank,
                            uint32_t layer_idx,
                            bool is_attn,
                            uint32_t M,
                            cudaStream_t stream) {
    if (!d_h || !d_slot_cfg || !d_bank || M == 0u || layer_idx >= 64u) return;
    k_s21_svec_steer<true><<<M, 288, 0, stream>>>(
        d_h, d_slot_ids, d_slot_cfg, d_bank, layer_idx, is_attn);
}

void launch_svec_steer_f32(float* d_h,
                           const uint32_t* d_slot_ids,
                           const Ink2SlotSteeringDev* d_slot_cfg,
                           const Ink2SteerBank* d_bank,
                           uint32_t layer_idx,
                           bool is_attn,
                           uint32_t M,
                           cudaStream_t stream) {
    if (!d_h || !d_slot_cfg || !d_bank || M == 0u || layer_idx >= 64u) return;
    k_s21_svec_steer<false><<<M, 288, 0, stream>>>(
        d_h, d_slot_ids, d_slot_cfg, d_bank, layer_idx, is_attn);
}

} /* namespace ink2 */
} /* namespace sparkles */
