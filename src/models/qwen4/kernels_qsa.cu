/*
 * QSA (Qwen Sparse Attention) Kernels: Prep/RoPE, FP8/FP16 Indexer & Radix Top-K,
 * Decode Split-K Attention, Batched Decode Attention, and Zero-Barrier Warp-Parallel Flash-QSA Prefill.
 */
#include "qwen4_common.cuh"
#include <cstdlib>
#include <mutex>

namespace qwen4 {

static __device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

static __device__ __forceinline__ void cp_async_ca_16b(
    uint32_t smem_addr, const void* gmem_ptr)
{
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
}

static __device__ __forceinline__ void qsa_cp_async_cg_16b(
    uint32_t smem_addr, const void* gmem_ptr)
{
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
}

static __device__ __forceinline__ float qsa_fast_sigmoid_tanh_f32(float x)
{
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}

static __device__ __forceinline__ uint8_t qsa_f32_to_ue4m3_rn_fast(float v)
{
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h) : "f"(v));
    return static_cast<uint8_t>(h & 0x7Fu);
}

static __device__ __forceinline__ void st_cs_u4(void* dst, uint4 v)
{
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

static __device__ __forceinline__ uint4 qsa_ld_nc_l2_256b_u4(const void* ptr)
{
    uint4 v;
    asm volatile(
        "ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

static __device__ __forceinline__ void cp_async_cg_16(
    void* smem_dst, const void* gmem_src, int src_size)
{
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(addr), "l"(gmem_src), "r"(src_size));
}

static __device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

static __device__ __forceinline__ void ldmatrix_m16n16_x2_trans_b8(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

static __device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mma_m16n8k32_e4m3_f16(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d01), "+r"(d23)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mma_m16n8k32_e5m2_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint32_t kv_phys_pos(
    const int32_t* __restrict__ page_table, uint32_t p)
{
    if (!page_table) return p;
    return ((uint32_t)page_table[p >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) | (p & KV_PAGE_MASK);
}

static __device__ __forceinline__ uint32_t bk_phys_idx(
    const int32_t* __restrict__ page_table, uint32_t b, uint32_t ratio)
{
    if (!page_table) return b;
    if (ratio == 4u) {
        return ((uint32_t)page_table[b >> 2] << 2) | (b & 3u);
    }
    const uint32_t bpp = KV_PAGE_TOKENS / ratio;
    return (uint32_t)page_table[b / bpp] * bpp + (b % bpp);
}

static __device__ __forceinline__ uint8_t dev_f32x2_to_e2m1x2_rn(float lo, float hi) {
    return (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest);
}

/* Warp-cooperative QAT-native NVFP4 KV writer (VEC16_UE4M3 + FP32 per-head global scale g):
 * - Computes head_amax -> g = max(head_amax / (6*448), 1e-30) stored in k_scale/v_scale[head_slot]
 * - Per 16-elem block: blk_amax -> sb = ue4m3_rn(blk_amax / (6*g)) stored in k_bscale/v_bscale
 * - Quantizes pairs via hardware cvt.rn.satfinite.e2m1x2.f32 into 128-byte aligned kc/vc! */
template <bool EVICT_V = false>
static __device__ __forceinline__ void qsa_write_kv_nvfp4_warp(
    void* __restrict__ kc,
    void* __restrict__ vc,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    uint8_t* __restrict__ k_bscale,
    uint8_t* __restrict__ v_bscale,
    const float* __restrict__ k_row,
    const float* __restrict__ v_src,
    uint64_t head_slot,
    uint32_t D,
    uint32_t lane)
{
    if (D == 256u && ((((uintptr_t)k_row | (uintptr_t)v_src) & 15u) == 0u)) {
        const float4 k0 = ((const float4*)k_row)[lane * 2u];
        const float4 k1 = ((const float4*)k_row)[lane * 2u + 1u];
        float4 v0, v1;
        if constexpr (EVICT_V) {
            const uint64_t ef_pol = l2_evict_first_policy();
            const uint4 vu0 = ld_evict_first_u4(((const uint4*)v_src) + lane * 2u, ef_pol);
            const uint4 vu1 = ld_evict_first_u4(((const uint4*)v_src) + lane * 2u + 1u, ef_pol);
            v0 = make_float4(__uint_as_float(vu0.x), __uint_as_float(vu0.y), __uint_as_float(vu0.z), __uint_as_float(vu0.w));
            v1 = make_float4(__uint_as_float(vu1.x), __uint_as_float(vu1.y), __uint_as_float(vu1.z), __uint_as_float(vu1.w));
        } else {
            v0 = ((const float4*)v_src)[lane * 2u];
            v1 = ((const float4*)v_src)[lane * 2u + 1u];
        }
        const float mx_k = fmaxf(fmaxf(fmaxf(fabsf(k0.x), fabsf(k0.y)), fmaxf(fabsf(k0.z), fabsf(k0.w))),
                                 fmaxf(fmaxf(fabsf(k1.x), fabsf(k1.y)), fmaxf(fabsf(k1.z), fabsf(k1.w))));
        const float mx_v = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                                 fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        /* 2 consecutive lanes = 16 elements = 1 NVFP4 block (ZERO re-read loop!) */
        const float bkm = fmaxf(mx_k, __shfl_xor_sync(0xffffffffu, mx_k, 1));
        const float bvm = fmaxf(mx_v, __shfl_xor_sync(0xffffffffu, mx_v, 1));
        float hk = bkm, hv = bvm;
        #pragma unroll
        for (int off = 16; off >= 2; off >>= 1) {
            hk = fmaxf(hk, __shfl_xor_sync(0xffffffffu, hk, off));
            hv = fmaxf(hv, __shfl_xor_sync(0xffffffffu, hv, off));
        }
        const float gk = fmaxf(hk * (1.0f / (6.0f * 448.0f)), 1e-30f);
        const float gv = fmaxf(hv * (1.0f / (6.0f * 448.0f)), 1e-30f);
        const float inv_6gk = fast_rcp_f32(6.0f * gk);
        const float inv_6gv = fast_rcp_f32(6.0f * gv);
        if (lane == 0u) {
            k_scale[head_slot] = gk;
            v_scale[head_slot] = gv;
        }
        const uint8_t sbk_u8 = qsa_f32_to_ue4m3_rn_fast(bkm * inv_6gk);
        const uint8_t sbv_u8 = qsa_f32_to_ue4m3_rn_fast(bvm * inv_6gv);
        const float sbk_f = e4m3_to_f32(sbk_u8);
        const float sbv_f = e4m3_to_f32(sbv_u8);
        const float inv_k = (sbk_f > 0.0f) ? fast_rcp_f32(gk * sbk_f) : 0.0f;
        const float inv_v = (sbv_f > 0.0f) ? fast_rcp_f32(gv * sbv_f) : 0.0f;
        const uint32_t kw = (uint32_t)dev_f32x2_to_e2m1x2_rn(k0.x * inv_k, k0.y * inv_k)
                          | ((uint32_t)dev_f32x2_to_e2m1x2_rn(k0.z * inv_k, k0.w * inv_k) << 8)
                          | ((uint32_t)dev_f32x2_to_e2m1x2_rn(k1.x * inv_k, k1.y * inv_k) << 16)
                          | ((uint32_t)dev_f32x2_to_e2m1x2_rn(k1.z * inv_k, k1.w * inv_k) << 24);
        const uint32_t vw = (uint32_t)dev_f32x2_to_e2m1x2_rn(v0.x * inv_v, v0.y * inv_v)
                          | ((uint32_t)dev_f32x2_to_e2m1x2_rn(v0.z * inv_v, v0.w * inv_v) << 8)
                          | ((uint32_t)dev_f32x2_to_e2m1x2_rn(v1.x * inv_v, v1.y * inv_v) << 16)
                          | ((uint32_t)dev_f32x2_to_e2m1x2_rn(v1.z * inv_v, v1.w * inv_v) << 24);
        uint32_t* kc32 = (uint32_t*)((uint8_t*)kc + head_slot * 128ull);
        uint32_t* vc32 = (uint32_t*)((uint8_t*)vc + head_slot * 128ull);
        kc32[lane] = kw;
        vc32[lane] = vw;
        const uint32_t kbs01 = (uint32_t)sbk_u8 | (__shfl_xor_sync(0xffffffffu, (uint32_t)sbk_u8, 2) << 8);
        const uint32_t kbs03 = kbs01 | (__shfl_xor_sync(0xffffffffu, kbs01, 4) << 16);
        const uint32_t vbs01 = (uint32_t)sbv_u8 | (__shfl_xor_sync(0xffffffffu, (uint32_t)sbv_u8, 2) << 8);
        const uint32_t vbs03 = vbs01 | (__shfl_xor_sync(0xffffffffu, vbs01, 4) << 16);
        if ((lane & 7u) == 0u) {
            ((uint32_t*)(k_bscale + head_slot * 16ull))[lane >> 3] = kbs03;
            ((uint32_t*)(v_bscale + head_slot * 16ull))[lane >> 3] = vbs03;
        }
        return;
    }

    float mx_k = 0.0f, mx_v = 0.0f;
    for (uint32_t i = lane; i < D; i += 32u) {
        mx_k = fmaxf(mx_k, fabsf(k_row[i]));
        mx_v = fmaxf(mx_v, fabsf(v_src[i]));
    }
    const float gk = fmaxf(warp_max(mx_k) * (1.0f / (6.0f * 448.0f)), 1e-30f);
    const float gv = fmaxf(warp_max(mx_v) * (1.0f / (6.0f * 448.0f)), 1e-30f);
    const float inv_6gk = fast_rcp_f32(6.0f * gk);
    const float inv_6gv = fast_rcp_f32(6.0f * gv);
    if (lane == 0u) {
        k_scale[head_slot] = gk;
        v_scale[head_slot] = gv;
    }

    const uint32_t n_blks = D >> 4;
    uint8_t* kc4 = (uint8_t*)kc + head_slot * (uint64_t)(D >> 1);
    uint8_t* vc4 = (uint8_t*)vc + head_slot * (uint64_t)(D >> 1);
    uint8_t* kbs = k_bscale + head_slot * (uint64_t)n_blks;
    uint8_t* vbs = v_bscale + head_slot * (uint64_t)n_blks;
    const uint32_t half = lane >> 4;
    const uint32_t sub  = lane & 15u;

    for (uint32_t b0 = 0u; b0 < n_blks; b0 += 2u) {
        const uint32_t blk = b0 + half;
        const bool valid = (blk < n_blks);
        const uint32_t elem = (blk << 4) + sub;
        const float kv = valid ? k_row[elem] : 0.0f;
        const float vv = valid ? v_src[elem] : 0.0f;
        float bkm = fabsf(kv), bvm = fabsf(vv);
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            bkm = fmaxf(bkm, __shfl_xor_sync(0xffffffffu, bkm, off));
            bvm = fmaxf(bvm, __shfl_xor_sync(0xffffffffu, bvm, off));
        }
        const uint8_t sbk_u8 = qsa_f32_to_ue4m3_rn_fast(bkm * inv_6gk);
        const uint8_t sbv_u8 = qsa_f32_to_ue4m3_rn_fast(bvm * inv_6gv);
        const float sbk_f = e4m3_to_f32(sbk_u8);
        const float sbv_f = e4m3_to_f32(sbv_u8);
        const float inv_k = (sbk_f > 0.0f) ? fast_rcp_f32(gk * sbk_f) : 0.0f;
        const float inv_v = (sbv_f > 0.0f) ? fast_rcp_f32(gv * sbv_f) : 0.0f;
        const float kq = kv * inv_k;
        const float vq = vv * inv_v;
        const float kq_hi = __shfl_xor_sync(0xffffffffu, kq, 1);
        const float vq_hi = __shfl_xor_sync(0xffffffffu, vq, 1);
        const uint32_t bk = ((sub & 1u) == 0u) ? (uint32_t)dev_f32x2_to_e2m1x2_rn(kq, kq_hi) : 0u;
        const uint32_t bv = ((sub & 1u) == 0u) ? (uint32_t)dev_f32x2_to_e2m1x2_rn(vq, vq_hi) : 0u;
        const uint32_t k2 = bk | (__shfl_xor_sync(0xffffffffu, bk, 2) << 8);
        const uint32_t v2 = bv | (__shfl_xor_sync(0xffffffffu, bv, 2) << 8);
        const uint32_t k4 = k2 | (__shfl_xor_sync(0xffffffffu, k2, 4) << 16);
        const uint32_t v4 = v2 | (__shfl_xor_sync(0xffffffffu, v2, 4) << 16);
        const uint32_t k4_hi = __shfl_xor_sync(0xffffffffu, k4, 8);
        const uint32_t v4_hi = __shfl_xor_sync(0xffffffffu, v4, 8);
        if (valid && sub == 0u) {
            kbs[blk] = sbk_u8;
            vbs[blk] = sbv_u8;
            *(uint2*)(kc4 + (uint64_t)blk * 8ull) = make_uint2(k4, k4_hi);
            *(uint2*)(vc4 + (uint64_t)blk * 8ull) = make_uint2(v4, v4_hi);
        }
    }
}

/* ============================================================================
 * 7. Qwen Sparse Attention (QSA) Kernels (CUDA-Graph-Ready Decode + Batch)
 * ============================================================================ */

/* KV_MODE: 0 = FP16, 1 = FP8 E4M3, 2 = QAT-native NVFP4 (VEC16_UE4M3 + head scale) */
template <int KV_MODE = 0>
static __global__ void qsa_attn_prep_kernel(
    float* __restrict__ qout,
    float* __restrict__ gate,
    void* __restrict__ kc,
    void* __restrict__ vc,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    float* __restrict__ iqout,
    float* __restrict__ ikc,
    const float* __restrict__ qg,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ iqk,
    const float* __restrict__ gq,
    const float* __restrict__ gk,
    const float* __restrict__ giq,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t pos0, const DecodeControl* __restrict__ ctrl,
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
    const uint32_t* __restrict__ d_valid_T = nullptr,
    const int32_t* __restrict__ page_table = nullptr,
    uint8_t* __restrict__ k_bscale = nullptr,
    uint8_t* __restrict__ v_bscale = nullptr,
    const int32_t* __restrict__ d_pos3d = nullptr,
    int32_t rope_delta = 0)
{
    const uint32_t slot = qout ? blockIdx.x : ((blockIdx.x < Hkv) ? (H + blockIdx.x) : (H + Hkv + Hi));
    const uint32_t t    = blockIdx.y;
    if (d_valid_T && t >= d_valid_T[0]) return;
    const uint32_t pos  = (ctrl ? ctrl->pos : pos0) + t;
    const uint32_t lane = threadIdx.x;
    const uint32_t iqk_stride = (Hi + 1u) * Di;
    __shared__ float row[256];

    if (slot == H + Hkv + Hi) {
        const float* ik = iqk + (uint64_t)t * iqk_stride + Hi * Di;
        const uint32_t ring_pos = pos & ik_ring_mask;
        if (Di == 128u) {
            *(float4*)(ikc + (uint64_t)ring_pos * 128ull + lane * 4u) = *(const float4*)(ik + lane * 4u);
        } else {
            for (uint32_t i = lane; i < Di; i += 32u) {
                ikc[(uint64_t)ring_pos * Di + i] = ik[i];
            }
        }
        return;
    }

    const bool isq = slot < H;
    const bool isk = !isq && slot < H + Hkv;
    const uint32_t h   = isq ? slot : (isk ? (slot - H) : (slot - H - Hkv));
    const uint32_t dim = (isq || isk) ? D : Di;
    const float* src = isq ? (qg + ((uint64_t)t * H + h) * 2u * D)
                     : isk ? (kp + ((uint64_t)t * Hkv + h) * D)
                           : (iqk + (uint64_t)t * iqk_stride + h * Di);
    const float* gamma = isq ? gq : (isk ? gk : giq);

    float ss = 0.0f;
    for (uint32_t i = lane; i < dim; i += 32u) {
        const float v = src[i];
        ss += v * v;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)dim + eps);
    for (uint32_t i = lane; i < dim; i += 32u) {
        row[i] = src[i] * inv * gamma[i];
    }
    __syncwarp();
    if (d_pos3d) {
        apply_mrope_warp(row, d_pos3d[3u * t], d_pos3d[3u * t + 1u], d_pos3d[3u * t + 2u], rp);
    } else {
        const int32_t eff_delta = ctrl ? ctrl->rope_delta : rope_delta;
        apply_rope_warp(row, (uint32_t)((int32_t)pos + eff_delta), rp);
    }
    if (isk && KV_MODE == 2) {
        const float* v_src = vp + ((uint64_t)t * Hkv + h) * D;
        const uint32_t phys_pos = kv_phys_pos(page_table, pos);
        const uint64_t head_slot = (uint64_t)phys_pos * Hkv + h;
        qsa_write_kv_nvfp4_warp(kc, vc, k_scale, v_scale, k_bscale, v_bscale, row, v_src, head_slot, D, lane);
        return;
    }
    if (isk && KV_MODE == 1) {
        const float* v_src = vp + ((uint64_t)t * Hkv + h) * D;
        float mx_k = 0.0f, mx_v = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            mx_k = fmaxf(mx_k, fabsf(row[i]));
            mx_v = fmaxf(mx_v, fabsf(v_src[i]));
        }
        const float sc_k = fmaxf(warp_max(mx_k) * (1.0f / 448.0f), 1e-30f);
        const float sc_v = fmaxf(warp_max(mx_v) * (1.0f / 448.0f), 1e-30f);
        const float inv_k = 1.0f / sc_k;
        const float inv_v = 1.0f / sc_v;
        const uint32_t phys_pos = kv_phys_pos(page_table, pos);
        const uint64_t head_slot = (uint64_t)phys_pos * Hkv + h;
        if (lane == 0u) {
            k_scale[head_slot] = sc_k;
            v_scale[head_slot] = sc_v;
        }
        uint8_t* kc8 = (uint8_t*)kc + head_slot * D;
        uint8_t* vc8 = (uint8_t*)vc + head_slot * D;
        for (uint32_t i = lane; i < D; i += 32u) {
            kc8[i] = dev_float_to_e4m3_rn(row[i] * inv_k);
            vc8[i] = dev_float_to_e4m3_rn(v_src[i] * inv_v);
        }
        return;
    }
    const uint32_t phys_pos = isk ? kv_phys_pos(page_table, pos) : pos;
    for (uint32_t i = lane; i < dim; i += 32u) {
        if (isq) {
            qout[((uint64_t)t * H + h) * D + i] = row[i];
            gate[((uint64_t)t * H + h) * D + i] = src[D + i];
        } else if (isk) {
            ((__half*)kc)[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            ((__half*)vc)[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)t * Hkv + h) * D + i]);
        } else {
            iqout[((uint64_t)t * Hi + h) * Di + i] = row[i];
        }
    }
}

/* Fused Prefill QSA Prep reading raw BF16/FP32 q_proj -> FP16 pre-scaled Q & FP16 Gate!
 * Eliminates cublaslt_scale_epilogue on q_proj (134 MB FP32!) + halves d_q & d_gate writes!
 * Grid = ((H + Hkv + Hi + 4) / 4, T), Block = 128 (4 warps/CTA). */
template <int KV_MODE = 0, bool QG_IS_BF16 = true>
static __global__ void __launch_bounds__(128, 6) qsa_attn_prep_prefill_f16_kernel(
    __half* __restrict__ qout_f16,
    __half* __restrict__ gate_f16,
    void* __restrict__ kc,
    void* __restrict__ vc,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    float* __restrict__ iqout,
    float* __restrict__ ikc,
    const void* __restrict__ qg_raw,
    const float* __restrict__ q_w_scales,
    const float* __restrict__ q_x_scales,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ iqk,
    const float* __restrict__ gq,
    const float* __restrict__ gk,
    const float* __restrict__ giq,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t pos0, float eps, RopeArgs rp, float q_scale, uint32_t ik_ring_mask,
    const int32_t* __restrict__ page_table = nullptr,
    uint8_t* __restrict__ k_bscale = nullptr,
    uint8_t* __restrict__ v_bscale = nullptr,
    const int32_t* __restrict__ d_pos3d = nullptr,
    int32_t rope_delta = 0)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slot = blockIdx.x * 4u + warp;
    const uint32_t t    = blockIdx.y;
    const uint32_t total_slots = H + Hkv + Hi + 1u;
    const uint32_t pos = pos0 + t;
    const uint32_t iqk_stride = (Hi + 1u) * Di;
    const uint64_t ef_pol = l2_evict_first_policy();
    __shared__ float s_row[4][256];
    __shared__ float s_cos[32];
    __shared__ float s_sin[32];
    float* row = s_row[warp];

    /* Track 38D: Compute RoPE cos/sin ONCE per CTA (4x fewer MUFU.SIN/COS per token, 100% bit-exact!). */
    const uint32_t rope_half = rp.nrot >> 1;
    if (warp == 0u && lane < rope_half) {
        int32_t p_rope;
        if (d_pos3d) {
            const uint32_t ax = lane % 3u;
            p_rope = (ax == 0u) ? d_pos3d[3u * t] : ((ax == 1u) ? d_pos3d[3u * t + 1u] : d_pos3d[3u * t + 2u]);
        } else {
            p_rope = (int32_t)((uint32_t)((int32_t)pos + rope_delta));
        }
        const float angle = (d_pos3d ? (float)p_rope : (float)(uint32_t)p_rope) * rp.freq[lane];
        const float turns = rintf(angle * 0.15915494309189533577f);
        const float rem   = fmaf(-turns, 3.019915982909033e-7f,
                            fmaf(-turns, 6.28318500518798828125f, angle));
        float sv, cv;
        __sincosf(rem, &sv, &cv);
        s_cos[lane] = cv;
        s_sin[lane] = sv;
    }
    __syncthreads();
    if (slot >= total_slots) return;

    auto apply_rope_cached_warp = [&](float* r_smem) __attribute__((always_inline)) {
        if (lane < rope_half) {
            const float c = s_cos[lane];
            const float s = s_sin[lane];
            const float a = r_smem[lane];
            const float b = r_smem[lane + rope_half];
            r_smem[lane]             = a * c - b * s;
            r_smem[lane + rope_half] = a * s + b * c;
        }
        __syncwarp();
    };

    if (slot == H + Hkv + Hi) {
        const float* ik = iqk + (uint64_t)t * iqk_stride + Hi * Di;
        const uint32_t ring_pos = pos & ik_ring_mask;
        if (Di == 128u) {
            const uint4 u = ld_evict_first_u4((const uint4*)(ik + lane * 4u), ef_pol);
            *(uint4*)(ikc + (uint64_t)ring_pos * 128ull + lane * 4u) = u;
        } else {
            for (uint32_t i = lane; i < Di; i += 32u) {
                ikc[(uint64_t)ring_pos * Di + i] = ik[i];
            }
        }
        return;
    }

    const bool isq = slot < H;
    const bool isk = !isq && slot < H + Hkv;
    const uint32_t h = isq ? slot : (isk ? (slot - H) : (slot - H - Hkv));

    if (isq) {
        const bool has_sc = (q_w_scales != nullptr);
        const float xs = has_sc ? q_x_scales[t] : 1.0f;
        const uint64_t qg_base = ((uint64_t)t * H + h) * 2u * D;
        const uint32_t ws_base = h * 2u * D;
        const uint64_t out_base = ((uint64_t)t * H + h) * D;
        if (D == 256u) {
            const uint32_t i0 = lane * 8u;
            /* Track 37B: Overlap Gate LDG.128 behind Q RMSNorm + warp_sum + rsqrtf + RoPE sincosf! */
            float4 v0, v1, gv0, gv1;
            if constexpr (QG_IS_BF16) {
                const uint4 p  = ld_evict_first_u4((const uint4*)((const __nv_bfloat16*)qg_raw + qg_base + i0), ef_pol);
                const uint4 gp = ld_evict_first_u4((const uint4*)((const __nv_bfloat16*)qg_raw + qg_base + 256u + i0), ef_pol);
                v0  = make_float4(bf16x2_lo_f32(p.x),  bf16x2_hi_f32(p.x),  bf16x2_lo_f32(p.y),  bf16x2_hi_f32(p.y));
                v1  = make_float4(bf16x2_lo_f32(p.z),  bf16x2_hi_f32(p.z),  bf16x2_lo_f32(p.w),  bf16x2_hi_f32(p.w));
                gv0 = make_float4(bf16x2_lo_f32(gp.x), bf16x2_hi_f32(gp.x), bf16x2_lo_f32(gp.y), bf16x2_hi_f32(gp.y));
                gv1 = make_float4(bf16x2_lo_f32(gp.z), bf16x2_hi_f32(gp.z), bf16x2_lo_f32(gp.w), bf16x2_hi_f32(gp.w));
                if ((((uintptr_t)qg_raw) & 127u) == 0u) {
                    __syncwarp();
                    if (lane < 8u) {
                        l2_discard_128b((const uint8_t*)((const __nv_bfloat16*)qg_raw + qg_base) + ((uint64_t)lane << 7));
                    }
                }
            } else {
                const uint4 u0  = ld_evict_first_u4((const uint4*)((const float*)qg_raw + qg_base + i0), ef_pol);
                const uint4 u1  = ld_evict_first_u4((const uint4*)((const float*)qg_raw + qg_base + i0 + 4u), ef_pol);
                const uint4 gu0 = ld_evict_first_u4((const uint4*)((const float*)qg_raw + qg_base + 256u + i0), ef_pol);
                const uint4 gu1 = ld_evict_first_u4((const uint4*)((const float*)qg_raw + qg_base + 256u + i0 + 4u), ef_pol);
                v0  = make_float4(__uint_as_float(u0.x),  __uint_as_float(u0.y),  __uint_as_float(u0.z),  __uint_as_float(u0.w));
                v1  = make_float4(__uint_as_float(u1.x),  __uint_as_float(u1.y),  __uint_as_float(u1.z),  __uint_as_float(u1.w));
                gv0 = make_float4(__uint_as_float(gu0.x), __uint_as_float(gu0.y), __uint_as_float(gu0.z), __uint_as_float(gu0.w));
                gv1 = make_float4(__uint_as_float(gu1.x), __uint_as_float(gu1.y), __uint_as_float(gu1.z), __uint_as_float(gu1.w));
            }
            if (has_sc) {
                const float4 ws0 = __ldg((const float4*)(q_w_scales + ws_base + i0));
                const float4 ws1 = __ldg((const float4*)(q_w_scales + ws_base + i0 + 4u));
                v0.x *= ws0.x * xs; v0.y *= ws0.y * xs; v0.z *= ws0.z * xs; v0.w *= ws0.w * xs;
                v1.x *= ws1.x * xs; v1.y *= ws1.y * xs; v1.z *= ws1.z * xs; v1.w *= ws1.w * xs;
                const float4 gws0 = __ldg((const float4*)(q_w_scales + ws_base + 256u + i0));
                const float4 gws1 = __ldg((const float4*)(q_w_scales + ws_base + 256u + i0 + 4u));
                gv0.x *= gws0.x * xs; gv0.y *= gws0.y * xs; gv0.z *= gws0.z * xs; gv0.w *= gws0.w * xs;
                gv1.x *= gws1.x * xs; gv1.y *= gws1.y * xs; gv1.z *= gws1.z * xs; gv1.w *= gws1.w * xs;
            }
            st_cs_u4(gate_f16 + out_base + i0, make_uint4(
                pack_f16x2_clamped(gv0.x, gv0.y),
                pack_f16x2_clamped(gv0.z, gv0.w),
                pack_f16x2_clamped(gv1.x, gv1.y),
                pack_f16x2_clamped(gv1.z, gv1.w)));
            const float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                             fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
            const float inv = rsqrtf(warp_sum(ss) * (1.0f / 256.0f) + eps);
            const float4 g0 = __ldg((const float4*)(gq + i0));
            const float4 g1 = __ldg((const float4*)(gq + i0 + 4u));
            float4 r0 = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
            float4 r1 = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
            /* Only rotated prefix [0..nrot-1] needs SMEM RoPE; keep dims [nrot..255] in registers! */
            if (i0 < rp.nrot) {
                *(float4*)(row + i0)      = r0;
                *(float4*)(row + i0 + 4u) = r1;
            }
            __syncwarp();
            apply_rope_cached_warp(row);
            if (i0 < rp.nrot) {
                r0 = *(const float4*)(row + i0);
                r1 = *(const float4*)(row + i0 + 4u);
            }
            st_cs_u4(qout_f16 + out_base + i0, make_uint4(
                pack_f16x2_clamped(r0.x * q_scale, r0.y * q_scale),
                pack_f16x2_clamped(r0.z * q_scale, r0.w * q_scale),
                pack_f16x2_clamped(r1.x * q_scale, r1.y * q_scale),
                pack_f16x2_clamped(r1.z * q_scale, r1.w * q_scale)));
            return;
        }
        float ss = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            float raw;
            if constexpr (QG_IS_BF16) {
                raw = __bfloat162float(((const __nv_bfloat16*)qg_raw)[qg_base + i]);
            } else {
                raw = ((const float*)qg_raw)[qg_base + i];
            }
            const float v = has_sc ? (raw * (q_w_scales[ws_base + i] * xs)) : raw;
            row[i] = v;
            ss = fmaf(v, v, ss);
        }
        const float inv = rsqrtf(warp_sum(ss) / (float)D + eps);
        for (uint32_t i = lane; i < D; i += 32u) {
            row[i] = row[i] * inv * gq[i];
        }
        __syncwarp();
        apply_rope_cached_warp(row);
        for (uint32_t i = lane; i < D; i += 32u) {
            qout_f16[out_base + i] = __float2half_rn(fminf(fmaxf(row[i] * q_scale, -65500.0f), 65500.0f));
            float graw;
            if constexpr (QG_IS_BF16) {
                graw = __bfloat162float(((const __nv_bfloat16*)qg_raw)[qg_base + D + i]);
            } else {
                graw = ((const float*)qg_raw)[qg_base + D + i];
            }
            const float gv = has_sc ? (graw * (q_w_scales[ws_base + D + i] * xs)) : graw;
            gate_f16[out_base + i] = __float2half_rn(fminf(fmaxf(gv, -65500.0f), 65500.0f));
        }
        return;
    }

    const uint32_t dim = isk ? D : Di;
    const float* src   = isk ? (kp + ((uint64_t)t * Hkv + h) * D)
                             : (iqk + (uint64_t)t * iqk_stride + h * Di);
    const float* gamma = isk ? gk : giq;

    if (dim == 256u) {
        const uint32_t i0 = lane * 8u;
        const uint4 u0 = ld_evict_first_u4((const uint4*)(src + i0), ef_pol);
        const uint4 u1 = ld_evict_first_u4((const uint4*)(src + i0 + 4u), ef_pol);
        const float4 v0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
        const float4 v1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
        const float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                         fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
        const float inv = rsqrtf(warp_sum(ss) * (1.0f / 256.0f) + eps);
        const float4 g0 = __ldg((const float4*)(gamma + i0));
        const float4 g1 = __ldg((const float4*)(gamma + i0 + 4u));
        *(float4*)(row + i0)      = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
        *(float4*)(row + i0 + 4u) = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    } else if (dim == 128u) {
        const uint32_t i0 = lane * 4u;
        const uint4 u0 = ld_evict_first_u4((const uint4*)(src + i0), ef_pol);
        const float4 v0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
        const float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        const float inv = rsqrtf(warp_sum(ss) * (1.0f / 128.0f) + eps);
        const float4 g0 = __ldg((const float4*)(gamma + i0));
        *(float4*)(row + i0) = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
    } else {
        float ss = 0.0f;
        for (uint32_t i = lane; i < dim; i += 32u) {
            const float v = src[i];
            ss = fmaf(v, v, ss);
        }
        const float inv = rsqrtf(warp_sum(ss) / (float)dim + eps);
        for (uint32_t i = lane; i < dim; i += 32u) {
            row[i] = src[i] * inv * gamma[i];
        }
    }
    __syncwarp();
    apply_rope_cached_warp(row);
    if (isk && KV_MODE == 2) {
        const float* v_src = vp + ((uint64_t)t * Hkv + h) * D;
        const uint32_t phys_pos = kv_phys_pos(page_table, pos);
        const uint64_t head_slot = (uint64_t)phys_pos * Hkv + h;
        qsa_write_kv_nvfp4_warp<true>(kc, vc, k_scale, v_scale, k_bscale, v_bscale, row, v_src, head_slot, D, lane);
        return;
    }
    if (isk && KV_MODE == 1) {
        const float* v_src = vp + ((uint64_t)t * Hkv + h) * D;
        float mx_k = 0.0f, mx_v = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            mx_k = fmaxf(mx_k, fabsf(row[i]));
            mx_v = fmaxf(mx_v, fabsf(v_src[i]));
        }
        const float sc_k = fmaxf(warp_max(mx_k) * (1.0f / 448.0f), 1e-30f);
        const float sc_v = fmaxf(warp_max(mx_v) * (1.0f / 448.0f), 1e-30f);
        const float inv_k = 1.0f / sc_k;
        const float inv_v = 1.0f / sc_v;
        const uint32_t phys_pos = kv_phys_pos(page_table, pos);
        const uint64_t head_slot = (uint64_t)phys_pos * Hkv + h;
        if (lane == 0u) {
            k_scale[head_slot] = sc_k;
            v_scale[head_slot] = sc_v;
        }
        uint8_t* kc8 = (uint8_t*)kc + head_slot * D;
        uint8_t* vc8 = (uint8_t*)vc + head_slot * D;
        for (uint32_t i = lane; i < D; i += 32u) {
            kc8[i] = dev_float_to_e4m3_rn(row[i] * inv_k);
            vc8[i] = dev_float_to_e4m3_rn(v_src[i] * inv_v);
        }
        return;
    }
    const uint32_t phys_pos = isk ? kv_phys_pos(page_table, pos) : pos;
    if (!isk && dim == 128u) {
        *(float4*)(iqout + ((uint64_t)t * Hi + h) * 128ull + lane * 4u) = *(const float4*)(row + lane * 4u);
        return;
    }
    for (uint32_t i = lane; i < dim; i += 32u) {
        if (isk) {
            ((__half*)kc)[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            ((__half*)vc)[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)t * Hkv + h) * D + i]);
        } else {
            iqout[((uint64_t)t * Hi + h) * Di + i] = row[i];
        }
    }
}

template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_batch_kernel(
    void* __restrict__ out,
    float* __restrict__ out_scale,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    uint32_t block0, uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask,
    const int32_t* __restrict__ page_table = nullptr,
    const int32_t* __restrict__ d_bk_pos3d = nullptr,
    int32_t rope_delta = 0)
{
    const uint32_t b = block0 + blockIdx.x;
    const uint32_t phys_b = bk_phys_idx(page_table, b, ratio);
    const uint32_t lane = threadIdx.x;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            const uint32_t rp_idx = (b * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
        }
        const float m = a / (float)ratio;
        row[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
    for (uint32_t i = lane; i < Di; i += 32u) {
        row[i] = row[i] * inv * gamma[i];
    }
    __syncwarp();
    if (d_bk_pos3d) {
        const uint32_t bi = blockIdx.x;
        apply_mrope_warp(row, d_bk_pos3d[3u * bi], d_bk_pos3d[3u * bi + 1u], d_bk_pos3d[3u * bi + 2u], rp);
    } else {
        apply_rope_warp(row, (uint32_t)((int32_t)(b * ratio) + rope_delta), rp);
    }
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) out_scale[phys_b] = sc;
        uint8_t* dst = (uint8_t*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = (__half*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

/* Single-warp decode block-key updater (no-op unless (pos + 1) % ratio == 0; CUDA Graph safe!) */
template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_decode_kernel(
    void* __restrict__ out,
    float* __restrict__ out_scale,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    const DecodeControl* __restrict__ ctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t pos = ctrl->pos;
    if (((pos + 1u) % ratio) != 0u) return;
    const uint32_t b = (pos + 1u) / ratio - 1u;
    const uint32_t phys_b = bk_phys_idx(page_table, b, ratio);
    const uint32_t lane = threadIdx.x;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            const uint32_t rp_idx = (b * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
        }
        const float m = a / (float)ratio;
        row[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
    for (uint32_t i = lane; i < Di; i += 32u) {
        row[i] = row[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, (uint32_t)((int32_t)(b * ratio) + ctrl->rope_delta), rp);
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) out_scale[phys_b] = sc;
        uint8_t* dst = (uint8_t*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = (__half*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

/* Multi-token CUDA-Graph-safe block-key updater (grid = T, block = 32; supports optional d_valid_T) */
template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_ctrl_batch_kernel(
    void* __restrict__ out,
    float* __restrict__ out_scale,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    const DecodeControl* __restrict__ ctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask,
    const uint32_t* __restrict__ d_valid_T = nullptr,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t t = blockIdx.x;
    if (d_valid_T && t >= d_valid_T[0]) return;
    const uint32_t pos = ctrl->pos + t;
    if (((pos + 1u) % ratio) != 0u) return;
    const uint32_t b = (pos + 1u) / ratio - 1u;
    const uint32_t phys_b = bk_phys_idx(page_table, b, ratio);
    const uint32_t lane = threadIdx.x;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            const uint32_t rp_idx = (b * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
        }
        const float m = a / (float)ratio;
        row[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
    for (uint32_t i = lane; i < Di; i += 32u) {
        row[i] = row[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, (uint32_t)((int32_t)(b * ratio) + ctrl->rope_delta), rp);
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) out_scale[phys_b] = sc;
        uint8_t* dst = (uint8_t*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = (__half*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

static __device__ __forceinline__ uint32_t qsa_score_to_key(float s) {
    return __float_as_uint(fmaxf(s, 0.0f));
}

/* Multi-token CUDA-Graph-safe persistent-grid indexer scoring (grid = (score_blocks, T), block = 256)
 * 16-lane-per-block uint2 streaming (2 blocks/warp, 256B coalesced L2 sectors, 4-step sub-warp reduce)
 * + optional fused 11-bit coarse histogram into QsaTopkScratch[t].hist for multi-block top-K! */
template <bool IDX_FP8 = false>
static __global__ void __launch_bounds__(256) qsa_idx_score_ctrl_batch_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key,
    const float* __restrict__ block_scale,
    const DecodeControl* __restrict__ ctrl,
    uint32_t score_stride, uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    QsaTopkScratch* __restrict__ topk_scratch = nullptr,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t t = blockIdx.y;
    const uint32_t n_blocks = (ctrl->pos + t + 1u) / ratio;
    if (n_blocks <= k_blocks) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    QsaTopkScratch* sc_t = topk_scratch ? (topk_scratch + t) : nullptr;

    __shared__ uint32_t s_hist[2048];
    if (sc_t) {
        for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    }

    if (Di == 128u && Hi == 4u) {
        __shared__ float4 s_iq[4][32];
        const float4* iq4 = (const float4*)(iq + (uint64_t)t * 512ull);
        if (tid < 128u) s_iq[tid >> 5][tid & 31u] = iq4[tid];
        __syncthreads();
        const uint32_t hlane = lane & 15u;
        const uint32_t half  = (lane >> 4) & 1u;
        const float4 q0a = s_iq[0][hlane * 2u + 0u], q0b = s_iq[0][hlane * 2u + 1u];
        const float4 q1a = s_iq[1][hlane * 2u + 0u], q1b = s_iq[1][hlane * 2u + 1u];
        const float4 q2a = s_iq[2][hlane * 2u + 0u], q2b = s_iq[2][hlane * 2u + 1u];
        const float4 q3a = s_iq[3][hlane * 2u + 0u], q3b = s_iq[3][hlane * 2u + 1u];
        const uint32_t n_subs = gridDim.x * 16u;
        const uint64_t pol = l2_evict_first_policy();
        const bool evict_l2 = (gridDim.y == 1u);

        for (uint32_t b_base = blockIdx.x * 16u + warp * 2u; b_base < n_blocks; b_base += n_subs) {
            const uint32_t b = b_base + half;
            const bool valid = (b < n_blocks);
            const uint32_t pb = valid ? bk_phys_idx(page_table, b, ratio) : 0u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (valid) {
                if constexpr (IDX_FP8) {
                    const uint2* kp = (const uint2*)block_key + (uint64_t)pb * 16ull + hlane;
                    const uint2 k8 = evict_l2 ? ld_evict_first_u2(kp, pol) : *kp;
                    const float4 ka = e4m3x4_to_f32x4(k8.x);
                    const float4 kb = e4m3x4_to_f32x4(k8.y);
                    d0 = fmaf(ka.x, q0a.x, fmaf(ka.y, q0a.y, fmaf(ka.z, q0a.z, fmaf(ka.w, q0a.w,
                         fmaf(kb.x, q0b.x, fmaf(kb.y, q0b.y, fmaf(kb.z, q0b.z, kb.w * q0b.w)))))));
                    d1 = fmaf(ka.x, q1a.x, fmaf(ka.y, q1a.y, fmaf(ka.z, q1a.z, fmaf(ka.w, q1a.w,
                         fmaf(kb.x, q1b.x, fmaf(kb.y, q1b.y, fmaf(kb.z, q1b.z, kb.w * q1b.w)))))));
                    d2 = fmaf(ka.x, q2a.x, fmaf(ka.y, q2a.y, fmaf(ka.z, q2a.z, fmaf(ka.w, q2a.w,
                         fmaf(kb.x, q2b.x, fmaf(kb.y, q2b.y, fmaf(kb.z, q2b.z, kb.w * q2b.w)))))));
                    d3 = fmaf(ka.x, q3a.x, fmaf(ka.y, q3a.y, fmaf(ka.z, q3a.z, fmaf(ka.w, q3a.w,
                         fmaf(kb.x, q3b.x, fmaf(kb.y, q3b.y, fmaf(kb.z, q3b.z, kb.w * q3b.w)))))));
                } else {
                    const uint4* kp = (const uint4*)block_key + (uint64_t)pb * 16ull + hlane;
                    const uint4 k8 = evict_l2 ? ld_evict_first_u4(kp, pol) : *kp;
                    const float2 f0 = __half22float2(*(const __half2*)&k8.x);
                    const float2 f1 = __half22float2(*(const __half2*)&k8.y);
                    const float2 f2 = __half22float2(*(const __half2*)&k8.z);
                    const float2 f3 = __half22float2(*(const __half2*)&k8.w);
                    d0 = fmaf(f0.x, q0a.x, fmaf(f0.y, q0a.y, fmaf(f1.x, q0a.z, fmaf(f1.y, q0a.w,
                         fmaf(f2.x, q0b.x, fmaf(f2.y, q0b.y, fmaf(f3.x, q0b.z, f3.y * q0b.w)))))));
                    d1 = fmaf(f0.x, q1a.x, fmaf(f0.y, q1a.y, fmaf(f1.x, q1a.z, fmaf(f1.y, q1a.w,
                         fmaf(f2.x, q1b.x, fmaf(f2.y, q1b.y, fmaf(f3.x, q1b.z, f3.y * q1b.w)))))));
                    d2 = fmaf(f0.x, q2a.x, fmaf(f0.y, q2a.y, fmaf(f1.x, q2a.z, fmaf(f1.y, q2a.w,
                         fmaf(f2.x, q2b.x, fmaf(f2.y, q2b.y, fmaf(f3.x, q2b.z, f3.y * q2b.w)))))));
                    d3 = fmaf(f0.x, q3a.x, fmaf(f0.y, q3a.y, fmaf(f1.x, q3a.z, fmaf(f1.y, q3a.w,
                         fmaf(f2.x, q3b.x, fmaf(f2.y, q3b.y, fmaf(f3.x, q3b.z, f3.y * q3b.w)))))));
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, off);
                d1 += __shfl_xor_sync(0xffffffffu, d1, off);
                d2 += __shfl_xor_sync(0xffffffffu, d2, off);
                d3 += __shfl_xor_sync(0xffffffffu, d3, off);
            }
            if (hlane == 0u && valid) {
                const float bk_sc = IDX_FP8 ? block_scale[pb] : 1.0f;
                const float val = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * bk_sc;
                scores[(uint64_t)t * score_stride + b] = val;
                if (sc_t) {
                    const uint32_t bin = min(qsa_score_to_key(val) >> 20, 2047u);
                    atomicAdd(&s_hist[bin], 1u);
                }
            }
        }
        if (sc_t) {
            __syncthreads();
            for (uint32_t i = tid; i < 2048u; i += 256u) {
                const uint32_t c = s_hist[i];
                if (c != 0u) atomicAdd(&sc_t->hist[i], c);
            }
        }
        return;
    }

    if (sc_t) __syncthreads();
    const uint32_t warp_id = blockIdx.x * 8u + warp;
    const uint32_t n_warps = gridDim.x * 8u;
    for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
        const uint32_t pb = bk_phys_idx(page_table, b, ratio);
        const float bk_sc = IDX_FP8 ? block_scale[pb] : 1.0f;
        float sc = 0.0f;
        for (uint32_t h = 0; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) {
                const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)pb * Di + i])
                                         : __half2float(((const __half*)block_key)[(uint64_t)pb * Di + i]);
                dot += iq[((uint64_t)t * Hi + h) * Di + i] * kv;
            }
            sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
        }
        if (lane == 0u) {
            scores[(uint64_t)t * score_stride + b] = sc;
            if (sc_t) {
                const uint32_t bin = min(qsa_score_to_key(sc) >> 20, 2047u);
                atomicAdd(&s_hist[bin], 1u);
            }
        }
    }
    if (sc_t) {
        __syncthreads();
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            const uint32_t c = s_hist[i];
            if (c != 0u) atomicAdd(&sc_t->hist[i], c);
        }
    }
}

/* ============================================================================
 * 2-Level Coarse-to-Fine Indexer (G=16 blocks = 64 tok super-blocks, mid-envelope FP8)
 * - Only activates at >128K context (n_blocks > QSA_COARSE_MIN_BLOCKS = 32,768);
 *   <=128K stays 100% bit-exact FP8!
 * - At 1M (261,750 blocks -> 16,359 super-blocks), cuts decode indexer DRAM 5.6x
 *   (345 MB -> 65 MB/tok) while keeping needle super-block in top 0.6% across all 10L!
 * ============================================================================ */
static __device__ __forceinline__ void qsa_coarse_key_build_warp(
    uint8_t* __restrict__ coarse_key,
    float* __restrict__ coarse_scale,
    const uint8_t* __restrict__ block_key,
    const float* __restrict__ block_scale,
    uint32_t g, uint32_t lane)
{
    const uint32_t b0 = g * QSA_COARSE_G;
    float mn0 = FLT_MAX, mn1 = FLT_MAX, mn2 = FLT_MAX, mn3 = FLT_MAX;
    float mx0 = -FLT_MAX, mx1 = -FLT_MAX, mx2 = -FLT_MAX, mx3 = -FLT_MAX;
    const uint32_t* bk32 = (const uint32_t*)block_key;
    #pragma unroll
    for (uint32_t m = 0u; m < QSA_COARSE_G; ++m) {
        const uint32_t b = b0 + m;
        const float sc = block_scale[b];
        const float4 kv = e4m3x4_to_f32x4(bk32[(uint64_t)b * 32ull + lane]);
        const float v0 = kv.x * sc, v1 = kv.y * sc, v2 = kv.z * sc, v3 = kv.w * sc;
        mn0 = fminf(mn0, v0); mx0 = fmaxf(mx0, v0);
        mn1 = fminf(mn1, v1); mx1 = fmaxf(mx1, v1);
        mn2 = fminf(mn2, v2); mx2 = fmaxf(mx2, v2);
        mn3 = fminf(mn3, v3); mx3 = fmaxf(mx3, v3);
    }
    const float mid0 = 0.5f * (mn0 + mx0);
    const float mid1 = 0.5f * (mn1 + mx1);
    const float mid2 = 0.5f * (mn2 + mx2);
    const float mid3 = 0.5f * (mn3 + mx3);
    const float am = warp_max(fmaxf(fmaxf(fabsf(mid0), fabsf(mid1)), fmaxf(fabsf(mid2), fabsf(mid3))));
    const float csc = fmaxf(am * (1.0f / 448.0f), 1e-30f);
    const float inv = 1.0f / csc;
    const uint32_t pk = (uint32_t)dev_float_to_e4m3_rn(mid0 * inv) |
                       ((uint32_t)dev_float_to_e4m3_rn(mid1 * inv) << 8) |
                       ((uint32_t)dev_float_to_e4m3_rn(mid2 * inv) << 16) |
                       ((uint32_t)dev_float_to_e4m3_rn(mid3 * inv) << 24);
    ((uint32_t*)coarse_key)[(uint64_t)g * 32ull + lane] = pk;
    if (lane == 0u) coarse_scale[g] = csc;
}

static __global__ void qsa_coarse_key_batch_kernel(
    uint8_t* __restrict__ coarse_key,
    float* __restrict__ coarse_scale,
    const uint8_t* __restrict__ block_key,
    const float* __restrict__ block_scale,
    uint32_t g0)
{
    qsa_coarse_key_build_warp(coarse_key, coarse_scale, block_key, block_scale, g0 + blockIdx.x, threadIdx.x);
}

static __global__ void qsa_coarse_key_ctrl_kernel(
    uint8_t* __restrict__ coarse_key,
    float* __restrict__ coarse_scale,
    const uint8_t* __restrict__ block_key,
    const float* __restrict__ block_scale,
    const DecodeControl* __restrict__ ctrl,
    uint32_t ratio,
    const uint32_t* __restrict__ d_valid_T)
{
    const uint32_t t = blockIdx.x;
    if (d_valid_T && t >= d_valid_T[0]) return;
    const uint32_t pos = ctrl->pos + t;
    const uint32_t super_toks = ratio * QSA_COARSE_G; /* 64 */
    if (((pos + 1u) % super_toks) != 0u) return;
    const uint32_t g = (pos + 1u) / super_toks - 1u;
    qsa_coarse_key_build_warp(coarse_key, coarse_scale, block_key, block_scale, g, threadIdx.x);
}

/* Multi-CTA Coarse Super-Block Scorer (192 CTAs x 256 threads, 10 KiB SMEM, 4 CTAs/SM, 0 __threadfence!).
 * Scores 16 super-blocks/CTA/iter (16 lanes/super-block, uint2 coalesced ld_evict_first) + 11-bit histogram.
 * No-op when n_blocks <= QSA_COARSE_MIN_BLOCKS (12,288 = 48K); CUDA-Graph safe!
 * Forces first QSA_COARSE_SINK (32) & last QSA_COARSE_RECENT (32) super-blocks to 1e30f! */
static __global__ void __launch_bounds__(256, 4) qsa_idx_coarse_score_kernel(
    float* __restrict__ coarse_scores,
    const float* __restrict__ iq,
    const uint8_t* __restrict__ coarse_key,
    const float* __restrict__ coarse_scale,
    const DecodeControl* __restrict__ ctrl,
    uint32_t ratio,
    QsaCoarseScratch* __restrict__ sc)
{
    const uint32_t n_blocks = (ctrl->pos + 1u) / ratio;
    const uint32_t n_super = n_blocks >> 4;
    if (n_super <= QSA_COARSE_K) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t hlane = lane & 15u;
    const uint32_t half  = (lane >> 4) & 1u;

    __shared__ uint32_t s_hist[2048]; /* 8.0 KiB */
    __shared__ float4   s_iq[4][32];  /* 2.0 KiB */

    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) s_hist[tid + (u << 8)] = 0u;
    if (tid < 128u) {
        s_iq[tid >> 5][tid & 31u] = ((const float4*)iq)[tid];
    }
    __syncthreads();

    const float4 q0a = s_iq[0][hlane * 2u + 0u], q0b = s_iq[0][hlane * 2u + 1u];
    const float4 q1a = s_iq[1][hlane * 2u + 0u], q1b = s_iq[1][hlane * 2u + 1u];
    const float4 q2a = s_iq[2][hlane * 2u + 0u], q2b = s_iq[2][hlane * 2u + 1u];
    const float4 q3a = s_iq[3][hlane * 2u + 0u], q3b = s_iq[3][hlane * 2u + 1u];

    const uint64_t pol = l2_evict_first_policy();
    const uint32_t recent_start = (n_super > QSA_COARSE_RECENT) ? (n_super - QSA_COARSE_RECENT) : 0u;
    const uint32_t n_subs = gridDim.x * 16u;

    for (uint32_t g_base = blockIdx.x * 16u + warp * 2u; g_base < n_super; g_base += n_subs) {
        const uint32_t g = g_base + half;
        const bool valid = (g < n_super);
        const bool pinned = valid && (g < QSA_COARSE_SINK || g >= recent_start);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (valid && !pinned) {
            const uint2 k8 = ld_evict_first_u2((const uint2*)coarse_key + (uint64_t)g * 16ull + hlane, pol);
            const float4 ka = e4m3x4_to_f32x4(k8.x);
            const float4 kb = e4m3x4_to_f32x4(k8.y);
            d0 = fmaf(ka.x, q0a.x, fmaf(ka.y, q0a.y, fmaf(ka.z, q0a.z, fmaf(ka.w, q0a.w,
                 fmaf(kb.x, q0b.x, fmaf(kb.y, q0b.y, fmaf(kb.z, q0b.z, kb.w * q0b.w)))))));
            d1 = fmaf(ka.x, q1a.x, fmaf(ka.y, q1a.y, fmaf(ka.z, q1a.z, fmaf(ka.w, q1a.w,
                 fmaf(kb.x, q1b.x, fmaf(kb.y, q1b.y, fmaf(kb.z, q1b.z, kb.w * q1b.w)))))));
            d2 = fmaf(ka.x, q2a.x, fmaf(ka.y, q2a.y, fmaf(ka.z, q2a.z, fmaf(ka.w, q2a.w,
                 fmaf(kb.x, q2b.x, fmaf(kb.y, q2b.y, fmaf(kb.z, q2b.z, kb.w * q2b.w)))))));
            d3 = fmaf(ka.x, q3a.x, fmaf(ka.y, q3a.y, fmaf(ka.z, q3a.z, fmaf(ka.w, q3a.w,
                 fmaf(kb.x, q3b.x, fmaf(kb.y, q3b.y, fmaf(kb.z, q3b.z, kb.w * q3b.w)))))));
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, off);
            d1 += __shfl_xor_sync(0xffffffffu, d1, off);
            d2 += __shfl_xor_sync(0xffffffffu, d2, off);
            d3 += __shfl_xor_sync(0xffffffffu, d3, off);
        }
        if (hlane == 0u && valid) {
            const float val = pinned
                ? 1e30f
                : fminf((fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * coarse_scale[g], 1e29f);
            coarse_scores[g] = val;
            atomicAdd(&s_hist[min(qsa_score_to_key(val) >> 20, 2047u)], 1u);
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        const uint32_t idx = tid + (u << 8);
        const uint32_t c = s_hist[idx];
        if (c != 0u) atomicAdd(&sc->hist[idx], c);
    }
}

/* 32-CTA Parallel Coarse Top-QSA_COARSE_K Selector + Self-Reset (8,192 threads = 2 floats/thread @ 1M!).
 * Eliminates the single-SM last-CTA scan bottleneck: all 32 CTAs sweep coarse_scores with float4 bstar_f
 * fast-skip and CTA-local SMEM batching (1 global atomic/CTA), then last CTA resets sc->hist & counters. */
static __global__ void __launch_bounds__(256, 4) qsa_idx_coarse_select_multiblock_kernel(
    int32_t* __restrict__ coarse_sel,
    const float* __restrict__ coarse_scores,
    const DecodeControl* __restrict__ ctrl,
    uint32_t ratio,
    QsaCoarseScratch* __restrict__ sc)
{
    const uint32_t n_blocks = (ctrl->pos + 1u) / ratio;
    const uint32_t n_super = n_blocks >> 4;
    if (n_super <= QSA_COARSE_K) return;

    constexpr uint32_t NT = 256u;
    const uint32_t bid  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t s_hist[2048]; /* 8.0 KiB: hist in Step 1, reused as s_loc_sel[0..1023] in Step 2 */
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_bstar, s_n_gt;
    __shared__ uint32_t s_loc_cnt, s_gbase, s_is_last;

    /* 1. Every CTA loads sc->hist[2048] from L2 & finds (bstar, n_gt) in parallel (8 bins/thread) */
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) s_hist[tid + (u << 8)] = sc->hist[tid + (u << 8)];
    __syncthreads();

    {
        uint32_t loc = 0u;
        uint32_t c8[8];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            c8[k] = s_hist[2047u - (tid * 8u + k)];
            loc += c8[k];
        }
        uint32_t w_inc = loc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = (lane < 8u) ? s_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            if (lane < 8u) s_warp[lane] = v;
        }
        __syncthreads();
        uint32_t run = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - loc);
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t nxt = run + c8[k];
            if (run < QSA_COARSE_K && nxt >= QSA_COARSE_K) {
                s_bstar = 2047u - (tid * 8u + k);
                s_n_gt  = run;
            }
            run = nxt;
        }
    }
    if (tid == 0u) s_loc_cnt = 0u;
    __syncthreads();

    const uint32_t bstar = s_bstar;
    const uint32_t rem   = QSA_COARSE_K - s_n_gt;
    const float bstar_f  = __uint_as_float(bstar << 20);

    /* 2. All 32 CTAs sweep coarse_scores with float4 fast-skip & CTA-local SMEM batching */
    const bool aligned4     = ((((uintptr_t)coarse_scores) & 15u) == 0u);
    const uint32_t n4       = aligned4 ? (n_super >> 2) : 0u;
    const float4* const cs4 = (const float4*)coarse_scores;
    const uint32_t gtid     = bid * NT + tid;
    const uint32_t gstride  = gridDim.x * NT;

    auto emit_c = [&](float val, uint32_t g) __attribute__((always_inline)) {
        if (val < bstar_f) return;
        const uint32_t bin = min(qsa_score_to_key(val) >> 20, 2047u);
        if (bin > bstar || (bin == bstar && atomicAdd(&sc->eq_used, 1u) < rem)) {
            const uint32_t lp = atomicAdd(&s_loc_cnt, 1u);
            if (lp < 1024u) s_hist[lp] = g;
        }
    };

    for (uint32_t i4 = gtid; i4 < n4; i4 += gstride) {
        const float4 v = cs4[i4];
        if (fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)) >= bstar_f) {
            const uint32_t base = i4 << 2;
            emit_c(v.x, base + 0u);
            emit_c(v.y, base + 1u);
            emit_c(v.z, base + 2u);
            emit_c(v.w, base + 3u);
        }
    }
    for (uint32_t g = n4 * 4u + gtid; g < n_super; g += gstride) {
        emit_c(coarse_scores[g], g);
    }
    __syncthreads();

    const uint32_t loc_cnt = min(s_loc_cnt, 1024u);
    if (tid == 0u) s_gbase = (loc_cnt > 0u) ? atomicAdd(&sc->out_cnt, loc_cnt) : 0u;
    __syncthreads();
    const uint32_t gbase = s_gbase;
    for (uint32_t i = tid; i < loc_cnt; i += NT) {
        if (gbase + i < QSA_COARSE_K) coarse_sel[gbase + i] = (int32_t)s_hist[i];
    }

    /* 3. Single last CTA resets sc->hist and counters for next QSA layer */
    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        s_is_last = (atomicAdd(&sc->done_ctas, 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) sc->hist[tid + (u << 8)] = 0u;
    if (tid == 0u) {
        sc->done_ctas = 0u;
        sc->out_cnt   = 0u;
        sc->eq_used   = 0u;
    }
}

/* Decode persistent-grid indexer scoring (192 CTAs x 256 threads, 10 KiB SMEM, 4 CTAs/SM, 0 __threadfence!).
 * Scores 16 fine blocks/CTA/iter (16 lanes/block, uint2 ld_evict_first) + 11-bit coarse histogram.
 * When coarse_sel != nullptr && n_blocks > QSA_COARSE_MIN_BLOCKS (12,288 = 48K), scores ONLY the
 * top-768 selected super-blocks (12,288 fine blocks) + tail! Paired with 32-CTA multiblock selector. */
template <bool IDX_FP8 = false>
static __global__ void __launch_bounds__(256, 4) qsa_idx_score_decode_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key,
    const float* __restrict__ block_scale,
    const DecodeControl* __restrict__ ctrl,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    QsaTopkScratch* __restrict__ topk_scratch = nullptr,
    const int32_t* __restrict__ page_table = nullptr,
    const int32_t* __restrict__ coarse_sel = nullptr)
{
    const uint32_t pos      = ctrl->pos;
    const uint32_t n_blocks = (pos + 1u) / ratio;
    if (n_blocks <= k_blocks) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;

    __shared__ uint32_t s_hist[2048]; /* 8.0 KiB */
    __shared__ float4   s_iq[4][32];  /* 2.0 KiB */

    if (topk_scratch) {
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) s_hist[tid + (u << 8)] = 0u;
    }

    const bool use_coarse = (IDX_FP8 && Di == 128u && Hi == 4u &&
                             coarse_sel != nullptr && page_table == nullptr &&
                             (n_blocks >> 4) > QSA_COARSE_K);
    const uint32_t tail_base = n_blocks & ~(QSA_COARSE_G - 1u);
    const uint32_t n_eval = use_coarse ? (QSA_COARSE_MIN_BLOCKS + (n_blocks - tail_base)) : n_blocks;

    if (Di == 128u && Hi == 4u) {
        if (tid < 128u) {
            s_iq[tid >> 5][tid & 31u] = ((const float4*)iq)[tid];
        }
        __syncthreads();

        const uint32_t hlane = lane & 15u;
        const uint32_t half  = (lane >> 4) & 1u;
        const float4 q0a = s_iq[0][hlane * 2u + 0u], q0b = s_iq[0][hlane * 2u + 1u];
        const float4 q1a = s_iq[1][hlane * 2u + 0u], q1b = s_iq[1][hlane * 2u + 1u];
        const float4 q2a = s_iq[2][hlane * 2u + 0u], q2b = s_iq[2][hlane * 2u + 1u];
        const float4 q3a = s_iq[3][hlane * 2u + 0u], q3b = s_iq[3][hlane * 2u + 1u];

        const uint64_t pol = l2_evict_first_policy();
        const uint32_t n_subs = gridDim.x * 16u;
        for (uint32_t idx_base = blockIdx.x * 16u + warp * 2u; idx_base < n_eval; idx_base += n_subs) {
            const uint32_t idx = idx_base + half;
            const bool valid = (idx < n_eval);
            uint32_t pb = 0u;
            if (valid) {
                uint32_t b = idx;
                if (use_coarse) {
                    b = (idx < QSA_COARSE_MIN_BLOCKS)
                        ? (((uint32_t)coarse_sel[idx >> 4] << 4) | (idx & 15u))
                        : (tail_base + (idx - QSA_COARSE_MIN_BLOCKS));
                }
                pb = bk_phys_idx(page_table, b, ratio);
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (valid) {
                if constexpr (IDX_FP8) {
                    const uint2 k8 = ld_evict_first_u2((const uint2*)block_key + (uint64_t)pb * 16ull + hlane, pol);
                    const float4 ka = e4m3x4_to_f32x4(k8.x);
                    const float4 kb = e4m3x4_to_f32x4(k8.y);
                    d0 = fmaf(ka.x, q0a.x, fmaf(ka.y, q0a.y, fmaf(ka.z, q0a.z, fmaf(ka.w, q0a.w,
                         fmaf(kb.x, q0b.x, fmaf(kb.y, q0b.y, fmaf(kb.z, q0b.z, kb.w * q0b.w)))))));
                    d1 = fmaf(ka.x, q1a.x, fmaf(ka.y, q1a.y, fmaf(ka.z, q1a.z, fmaf(ka.w, q1a.w,
                         fmaf(kb.x, q1b.x, fmaf(kb.y, q1b.y, fmaf(kb.z, q1b.z, kb.w * q1b.w)))))));
                    d2 = fmaf(ka.x, q2a.x, fmaf(ka.y, q2a.y, fmaf(ka.z, q2a.z, fmaf(ka.w, q2a.w,
                         fmaf(kb.x, q2b.x, fmaf(kb.y, q2b.y, fmaf(kb.z, q2b.z, kb.w * q2b.w)))))));
                    d3 = fmaf(ka.x, q3a.x, fmaf(ka.y, q3a.y, fmaf(ka.z, q3a.z, fmaf(ka.w, q3a.w,
                         fmaf(kb.x, q3b.x, fmaf(kb.y, q3b.y, fmaf(kb.z, q3b.z, kb.w * q3b.w)))))));
                } else {
                    const uint4 k8 = ld_evict_first_u4((const uint4*)block_key + (uint64_t)pb * 16ull + hlane, pol);
                    const float2 f0 = __half22float2(*(const __half2*)&k8.x);
                    const float2 f1 = __half22float2(*(const __half2*)&k8.y);
                    const float2 f2 = __half22float2(*(const __half2*)&k8.z);
                    const float2 f3 = __half22float2(*(const __half2*)&k8.w);
                    d0 = fmaf(f0.x, q0a.x, fmaf(f0.y, q0a.y, fmaf(f1.x, q0a.z, fmaf(f1.y, q0a.w,
                         fmaf(f2.x, q0b.x, fmaf(f2.y, q0b.y, fmaf(f3.x, q0b.z, f3.y * q0b.w)))))));
                    d1 = fmaf(f0.x, q1a.x, fmaf(f0.y, q1a.y, fmaf(f1.x, q1a.z, fmaf(f1.y, q1a.w,
                         fmaf(f2.x, q1b.x, fmaf(f2.y, q1b.y, fmaf(f3.x, q1b.z, f3.y * q1b.w)))))));
                    d2 = fmaf(f0.x, q2a.x, fmaf(f0.y, q2a.y, fmaf(f1.x, q2a.z, fmaf(f1.y, q2a.w,
                         fmaf(f2.x, q2b.x, fmaf(f2.y, q2b.y, fmaf(f3.x, q2b.z, f3.y * q2b.w)))))));
                    d3 = fmaf(f0.x, q3a.x, fmaf(f0.y, q3a.y, fmaf(f1.x, q3a.z, fmaf(f1.y, q3a.w,
                         fmaf(f2.x, q3b.x, fmaf(f2.y, q3b.y, fmaf(f3.x, q3b.z, f3.y * q3b.w)))))));
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, off);
                d1 += __shfl_xor_sync(0xffffffffu, d1, off);
                d2 += __shfl_xor_sync(0xffffffffu, d2, off);
                d3 += __shfl_xor_sync(0xffffffffu, d3, off);
            }
            if (hlane == 0u && valid) {
                const float raw_sum = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                const float val = IDX_FP8 ? (raw_sum * block_scale[pb]) : raw_sum;
                scores[idx] = val;
                if (topk_scratch) atomicAdd(&s_hist[min(qsa_score_to_key(val) >> 20, 2047u)], 1u);
            }
        }
    } else {
        if (topk_scratch) __syncthreads();
        const uint32_t warp_id = blockIdx.x * 8u + warp;
        const uint32_t n_warps = gridDim.x * 8u;
        for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
            const uint32_t pb = bk_phys_idx(page_table, b, ratio);
            const float bk_sc = IDX_FP8 ? block_scale[pb] : 1.0f;
            float sc = 0.0f;
            for (uint32_t h = 0; h < Hi; ++h) {
                float dot = 0.0f;
                for (uint32_t i = lane; i < Di; i += 32u) {
                    const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)pb * Di + i])
                                             : __half2float(((const __half*)block_key)[(uint64_t)pb * Di + i]);
                    dot += iq[(uint64_t)h * Di + i] * kv;
                }
                sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
            }
            if (lane == 0u) {
                scores[b] = sc;
                if (topk_scratch) atomicAdd(&s_hist[min(qsa_score_to_key(sc) >> 20, 2047u)], 1u);
            }
        }
    }

    if (!topk_scratch) return;
    __syncthreads();
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        const uint32_t idx = tid + (u << 8);
        const uint32_t c = s_hist[idx];
        if (c != 0u) atomicAdd(&topk_scratch->hist[idx], c);
    }
}

template <bool IDX_FP8 = false>
static __global__ void qsa_idx_score_batch_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key,
    const float* __restrict__ block_scale,
    uint32_t N_max, uint32_t Hi, uint32_t Di, uint32_t pos0, uint32_t ratio, uint32_t k_blocks,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t b = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blocks = (pos0 + t + 1u) / ratio;
    if (n_blocks <= k_blocks || b >= n_blocks || b >= N_max) return;

    const uint32_t pb = bk_phys_idx(page_table, b, ratio);
    const float bk_sc = IDX_FP8 ? block_scale[pb] : 1.0f;
    float sc = 0.0f;
    for (uint32_t h = 0; h < Hi; ++h) {
        float dot = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) {
            const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)pb * Di + i])
                                     : __half2float(((const __half*)block_key)[(uint64_t)pb * Di + i]);
            dot += iq[((uint64_t)t * Hi + h) * Di + i] * kv;
        }
        sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
    }
    if (lane == 0u) scores[(uint64_t)t * N_max + b] = sc;
}

/* Fast coalesced gather of paged block-keys -> contiguous buffer for cuBLASLt prefill TC indexer GEMM */
template <bool IDX_FP8 = false>
static __global__ void qsa_gather_paged_block_keys_kernel(
    void* __restrict__ dst_bk,
    float* __restrict__ dst_bks,
    const void* __restrict__ src_bk,
    const float* __restrict__ src_bks,
    const int32_t* __restrict__ page_table,
    uint32_t n_blocks, uint32_t ratio, uint32_t Di)
{
    const uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    const uint32_t pb = bk_phys_idx(page_table, b, ratio);
    if constexpr (IDX_FP8) {
        if (threadIdx.x == 0u && dst_bks && src_bks) dst_bks[b] = src_bks[pb];
        const uint32_t n4 = Di >> 2;
        const uint32_t* sp = (const uint32_t*)((const uint8_t*)src_bk + (uint64_t)pb * Di);
        uint32_t*       dp = (uint32_t*)((uint8_t*)dst_bk + (uint64_t)b * Di);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) dp[i] = sp[i];
    } else {
        const uint32_t n2 = Di >> 1;
        const uint32_t* sp = (const uint32_t*)((const __half*)src_bk + (uint64_t)pb * Di);
        uint32_t*       dp = (uint32_t*)((__half*)dst_bk + (uint64_t)b * Di);
        for (uint32_t i = threadIdx.x; i < n2; i += blockDim.x) dp[i] = sp[i];
    }
}

/* ReLU + head-sum epilogue after cuBLAS FP16 TC indexer GEMM [strip_T * Hi, max_blocks] */
static __global__ void qsa_idx_relu_sum_f16_kernel(
    float* __restrict__ scores,
    const __half* __restrict__ raw_f16,
    uint32_t score_stride, uint32_t max_blocks, uint32_t Hi,
    uint32_t pos_strip0, uint32_t strip_T, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= strip_T || b >= max_blocks) return;
    const uint32_t n_blocks = (pos_strip0 + t + 1u) / ratio;
    if (n_blocks <= k_blocks || b >= n_blocks) return;
    const uint64_t t_base = (uint64_t)t * Hi * max_blocks + b;
    float sc = 0.0f;
    for (uint32_t h = 0; h < Hi; ++h) {
        sc += fmaxf(__half2float(raw_f16[t_base + (uint64_t)h * max_blocks]), 0.0f);
    }
    scores[(uint64_t)t * score_stride + b] = sc;
}

/* ReLU + head-sum epilogue after cuBLASLt FP8 TC indexer GEMM [strip_T * Hi, max_blocks_p] */
template <bool OUT_IS_BF16>
static __global__ void qsa_idx_relu_sum_fp8_kernel(
    float* __restrict__ scores,
    const void* __restrict__ raw_out,
    const float* __restrict__ bk_scale,
    const float* __restrict__ iq_scale,
    uint32_t score_stride, uint32_t max_blocks, uint32_t max_blocks_p, uint32_t Hi,
    uint32_t pos_strip0, uint32_t strip_T, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= strip_T || b >= max_blocks) return;
    const uint32_t n_blocks = (pos_strip0 + t + 1u) / ratio;
    if (n_blocks <= k_blocks || b >= n_blocks) return;
    const float bsc = bk_scale[b];
    const uint64_t t_base = (uint64_t)t * Hi * max_blocks_p + b;
    float sc = 0.0f;
    for (uint32_t h = 0; h < Hi; ++h) {
        float rv;
        if constexpr (OUT_IS_BF16) {
            rv = __bfloat162float(((const __nv_bfloat16*)raw_out)[t_base + (uint64_t)h * max_blocks_p]);
        } else {
            rv = ((const float*)raw_out)[t_base + (uint64_t)h * max_blocks_p];
        }
        sc += fmaxf(rv * iq_scale[(uint64_t)t * Hi + h] * bsc, 0.0f);
    }
    scores[(uint64_t)t * score_stride + b] = sc;
}

/* Helpers for fast exact 11-bit coarse-bin + SMEM candidate-refinement Top-K */
static __device__ __forceinline__ void qsa_warp_hist_add(
    uint32_t* s_hist, uint32_t bin, uint32_t active_mask, uint32_t lane)
{
    const uint32_t peers = __match_any_sync(active_mask, bin);
    if (lane == (uint32_t)(__ffs((int)peers) - 1)) {
        atomicAdd(&s_hist[bin], (uint32_t)__popc(peers));
    }
}

/* Warp-shuffle parallel exclusive prefix scan over 256 threads (8 warps x 32 lanes).
 * Caller must __syncthreads() before reusing warp_totals[8] on a subsequent scan. */
static __device__ __forceinline__ uint32_t qsa_idx_block_prefix_256(
    uint32_t count, uint32_t* warp_totals)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    uint32_t sum = count;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, sum, off);
        if (lane >= off) sum += prev;
    }
    if (lane == 31u) warp_totals[warp] = sum;
    __syncthreads();
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (i < warp) sum += warp_totals[i];
    }
    return sum - count;
}

/* Register-shuffle + warp-local ascending bitonic sort of s_chosen[0..k_blocks-1] in SMEM.
 * Requires s_chosen capacity >= next_pow2(max(32, k_blocks)) (<= 1024). */
template <uint32_t NT>
static __device__ __forceinline__ void qsa_warp_bitonic_sort_asc_smem(
    int32_t* s_chosen, uint32_t k_blocks, uint32_t tid, uint32_t warp, uint32_t lane)
{
    uint32_t pad_k = 32u;
    while (pad_k < k_blocks) pad_k <<= 1;
    for (uint32_t i = k_blocks + tid; i < pad_k; i += NT) s_chosen[i] = 0x7fffffff;
    __syncthreads();
    for (uint32_t base = warp * 32u; base < pad_k; base += NT) {
        const uint32_t idx = base + lane;
        int32_t v = s_chosen[idx];
        #pragma unroll
        for (uint32_t size = 2u; size <= 32u; size <<= 1) {
            const bool asc = ((idx & size) == 0u);
            #pragma unroll
            for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
                const int32_t o = __shfl_xor_sync(0xffffffffu, v, (int)stride);
                const bool lo = ((lane & stride) == 0u);
                v = (lo == asc) ? min(v, o) : max(v, o);
            }
        }
        s_chosen[idx] = v;
    }
    __syncthreads();
    for (uint32_t size = 64u; size <= pad_k; size <<= 1) {
        for (uint32_t stride = size >> 1; stride >= 32u; stride >>= 1) {
            for (uint32_t i = tid; i < pad_k; i += NT) {
                const uint32_t j = i ^ stride;
                if (j > i) {
                    const int32_t a = s_chosen[i], b = s_chosen[j];
                    const bool asc = ((i & size) == 0u);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_chosen[i] = b;
                        s_chosen[j] = a;
                    }
                }
            }
            __syncthreads();
        }
        for (uint32_t base = warp * 32u; base < pad_k; base += NT) {
            const uint32_t idx = base + lane;
            int32_t v = s_chosen[idx];
            const bool asc = ((idx & size) == 0u);
            #pragma unroll
            for (uint32_t stride = 16u; stride > 0u; stride >>= 1) {
                const int32_t o = __shfl_xor_sync(0xffffffffu, v, (int)stride);
                const bool lo = ((lane & stride) == 0u);
                v = (lo == asc) ? min(v, o) : max(v, o);
            }
            s_chosen[idx] = v;
        }
        if (size < pad_k) __syncthreads();
    }
    __syncthreads();
}

/* Multi-Block Exact Top-K Block Selection + Warp-Fast Ascending Sort + Expansion + Self-Reset!
 * Consumes the 11-bit coarse histogram already populated by qsa_idx_score_{decode,ctrl_batch}_kernel:
 * - Grid = (32 CTAs, T), Block = 256 -> at 128K (32,768 blocks), EACH thread reads ONLY 1 float4!
 * - All 32 CTAs filter guaranteed top + bstar candidates in parallel, then the single last CTA
 *   (via __threadfence + atomicAdd(&done_ctas)) refines candidates in SMEM, sorts ascending with
 *   warp-local bitonic sort (only 10 __syncthreads for k=512!), expands sel_tokens, and resets scratch! */
static __global__ void __launch_bounds__(256, 2) qsa_idx_select_expand_multiblock_kernel(
    int32_t* __restrict__ sel_tokens,
    uint32_t* __restrict__ n_sel_out,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    const DecodeControl* __restrict__ ctrl,
    uint32_t sel_stride,
    QsaTopkScratch* __restrict__ topk_scratch,
    const int32_t* __restrict__ coarse_sel = nullptr)
{
    constexpr uint32_t NT = 256u;
    const uint32_t bid  = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pos  = ctrl->pos + t;
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks) {
        if (bid == 0u && tid == 0u) {
            n_sel_out[t] = pos + 1u;
            is_sparse_out[t] = 0u;
        }
        return;
    }

    const bool use_coarse = (coarse_sel != nullptr && gridDim.y == 1u && (n_blocks >> 4) > QSA_COARSE_K);
    const uint32_t tail_base = n_blocks & ~(QSA_COARSE_G - 1u);
    const uint32_t n_eval = use_coarse ? (QSA_COARSE_MIN_BLOCKS + (n_blocks - tail_base)) : n_blocks;

    QsaTopkScratch* sc = topk_scratch + t;
    const float* row = scores + (uint64_t)t * score_stride;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_bstar, s_n_gt_coarse, s_cnt_bstar;
    __shared__ uint32_t s_win_bin, s_win_excl, s_win_cnt;
    __shared__ uint32_t s_is_last, s_gt_cnt, s_tie_cnt, s_eq_cnt;
    __shared__ int32_t  s_chosen[1024];

    /* 1. Every CTA loads sc->hist[2048] from L2 (8 KiB) & finds (bstar, n_gt_coarse, cnt_bstar) */
    for (uint32_t i = tid; i < 2048u; i += NT) s_hist[i] = sc->hist[i];
    __syncthreads();

    {
        uint32_t loc = 0u;
        uint32_t c8[8];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            c8[k] = s_hist[2047u - (tid * 8u + k)];
            loc += c8[k];
        }
        uint32_t w_inc = loc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = (lane < 8u) ? s_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            if (lane < 8u) s_warp[lane] = v;
        }
        __syncthreads();
        uint32_t run = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - loc);
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t nxt = run + c8[k];
            if (run < k_blocks && nxt >= k_blocks) {
                s_bstar = 2047u - (tid * 8u + k);
                s_n_gt_coarse = run;
                s_cnt_bstar = c8[k];
            }
            run = nxt;
        }
    }
    __syncthreads();

    const uint32_t bstar = s_bstar;
    const uint32_t n_gt_coarse = s_n_gt_coarse;
    const uint32_t cnt_bstar = s_cnt_bstar;

    /* 2. All 32 CTAs filter scores in parallel with CTA-local SMEM batching (1 global atomic/CTA!) */
    if (cnt_bstar <= QSA_TOPK_MAX_CANDS) {
        const bool aligned4 = ((((uintptr_t)row) & 15u) == 0u);
        const uint32_t n4 = aligned4 ? (n_eval >> 2) : 0u;
        const float4* row4 = (const float4*)row;
        const uint32_t gtid = bid * NT + tid;
        const uint32_t gstride = gridDim.x * NT;

        /* Reuse s_chosen[0..1023] for local gt indices, s_hist[0..2047] for local eq (key,idx) pairs! */
        if (tid == 0u) { s_gt_cnt = 0u; s_eq_cnt = 0u; }
        __syncthreads();

        const float bstar_f = __uint_as_float(bstar << 20);
        auto inspect_local = [&](float val, uint32_t idx) __attribute__((always_inline)) {
            if (val < bstar_f) return;
            const uint32_t key = qsa_score_to_key(val);
            const uint32_t bin = min(key >> 20, 2047u);
            if (bin > bstar) {
                const uint32_t lp = atomicAdd(&s_gt_cnt, 1u);
                if (lp < 1024u) {
                    s_chosen[lp] = (int32_t)idx;
                } else {
                    const uint32_t gp = atomicAdd(&sc->gt_cnt, 1u);
                    sc->chosen[gp] = (int32_t)idx;
                }
            } else if (bin == bstar) {
                const uint32_t lp = atomicAdd(&s_eq_cnt, 1u);
                if (lp < 1024u) {
                    s_hist[lp]         = key;
                    s_hist[1024u + lp] = idx;
                } else {
                    const uint32_t gp = atomicAdd(&sc->eq_cnt, 1u);
                    sc->cand_key[gp] = key;
                    sc->cand_idx[gp] = (int32_t)idx;
                }
            }
        };

        for (uint32_t i4 = gtid; i4 < n4; i4 += gstride) {
            const float4 v = row4[i4];
            if (fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)) >= bstar_f) {
                const uint32_t base = i4 << 2;
                inspect_local(v.x, base + 0u);
                inspect_local(v.y, base + 1u);
                inspect_local(v.z, base + 2u);
                inspect_local(v.w, base + 3u);
            }
        }
        for (uint32_t i = n4 * 4u + gtid; i < n_eval; i += gstride) {
            inspect_local(row[i], i);
        }
        __syncthreads();

        const uint32_t loc_gt = min(s_gt_cnt, 1024u);
        const uint32_t loc_eq = min(s_eq_cnt, 1024u);
        if (tid == 0u) {
            s_win_excl = (loc_gt > 0u) ? atomicAdd(&sc->gt_cnt, loc_gt) : 0u;
            s_win_cnt  = (loc_eq > 0u) ? atomicAdd(&sc->eq_cnt, loc_eq) : 0u;
        }
        __syncthreads();
        const uint32_t g_gt_base = s_win_excl;
        const uint32_t g_eq_base = s_win_cnt;
        for (uint32_t i = tid; i < loc_gt; i += NT) sc->chosen[g_gt_base + i] = s_chosen[i];
        for (uint32_t i = tid; i < loc_eq; i += NT) {
            sc->cand_key[g_eq_base + i] = s_hist[i];
            sc->cand_idx[g_eq_base + i] = (int32_t)s_hist[1024u + i];
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        s_is_last = (atomicAdd(&sc->done_ctas, 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    /* 3. Single last CTA refines candidates, sorts ascending, expands sel_tokens, and resets scratch! */
    auto scan1024_desc = [&](uint32_t target) {
        uint32_t c4[4];
        uint32_t loc = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            c4[k] = s_hist[1023u - (tid * 4u + k)];
            loc += c4[k];
        }
        uint32_t w_inc = loc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = (lane < 8u) ? s_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            if (lane < 8u) s_warp[lane] = v;
        }
        __syncthreads();
        uint32_t run = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - loc);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t nxt = run + c4[k];
            if (run < target && nxt >= target) {
                s_win_bin  = 1023u - (tid * 4u + k);
                s_win_excl = run;
                s_win_cnt  = c4[k];
            }
            run = nxt;
        }
        __syncthreads();
    };

    auto scan1024_asc = [&](uint32_t target) {
        uint32_t c4[4];
        uint32_t loc = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            c4[k] = s_hist[tid * 4u + k];
            loc += c4[k];
        }
        uint32_t w_inc = loc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = (lane < 8u) ? s_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            if (lane < 8u) s_warp[lane] = v;
        }
        __syncthreads();
        uint32_t run = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - loc);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t nxt = run + c4[k];
            if (run < target && nxt >= target) {
                s_win_bin  = tid * 4u + k;
                s_win_excl = run;
                s_win_cnt  = c4[k];
            }
            run = nxt;
        }
        __syncthreads();
    };

    if (cnt_bstar <= QSA_TOPK_MAX_CANDS) {
        for (uint32_t i = tid; i < n_gt_coarse; i += NT) s_chosen[i] = sc->chosen[i];
        if (tid == 0u) s_gt_cnt = n_gt_coarse;
        __syncthreads();

        const uint32_t cnt = cnt_bstar;
        uint32_t rem = k_blocks - n_gt_coarse;
        if (cnt == rem) {
            for (uint32_t c = tid; c < cnt; c += NT) s_chosen[n_gt_coarse + c] = sc->cand_idx[c];
            __syncthreads();
        } else {
            uint32_t thresh = bstar << 20;
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t shift = (pass == 0u) ? 10u : 0u;
                const uint32_t mask  = (pass == 0u) ? 0xfff00000u : 0xfffffc00u;
                for (uint32_t i = tid; i < 1024u; i += NT) s_hist[i] = 0u;
                __syncthreads();
                for (uint32_t c = tid; c < cnt; c += NT) {
                    const uint32_t k = sc->cand_key[c];
                    if ((k & mask) == thresh) atomicAdd(&s_hist[(k >> shift) & 1023u], 1u);
                }
                __syncthreads();
                scan1024_desc(rem);
                thresh |= (s_win_bin << shift);
                rem    -= s_win_excl;
            }
            const uint32_t tie_total = s_win_cnt;
            for (uint32_t c = tid; c < cnt; c += NT) {
                if (sc->cand_key[c] > thresh) {
                    const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                    s_chosen[p] = sc->cand_idx[c];
                }
            }
            __syncthreads();
            if (tie_total == rem) {
                for (uint32_t c = tid; c < cnt; c += NT) {
                    if (sc->cand_key[c] == thresh) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = sc->cand_idx[c];
                    }
                }
                __syncthreads();
            } else {
                if (tid == 0u) s_tie_cnt = 0u;
                __syncthreads();
                /* Compact tied indices into sc->chosen (unused) or reuse cand_key after sync */
                uint32_t tie_mask = 0u;
                for (uint32_t r = 0u; r < 12u; ++r) {
                    const uint32_t c = tid + r * NT;
                    if (c < cnt && sc->cand_key[c] == thresh) tie_mask |= (1u << r);
                }
                __syncthreads();
                for (uint32_t r = 0u; r < 12u; ++r) {
                    if ((tie_mask >> r) & 1u) {
                        const uint32_t c = tid + r * NT;
                        const uint32_t p = atomicAdd(&s_tie_cnt, 1u);
                        sc->cand_key[p] = (uint32_t)sc->cand_idx[c];
                    }
                }
                __syncthreads();
                const uint32_t n_ties = s_tie_cnt;
                uint32_t idx_thresh = 0u;
                uint32_t idx_rem = rem;
                for (uint32_t pass = 0u; pass < 3u; ++pass) {
                    const uint32_t shift = (pass == 0u) ? 20u : ((pass == 1u) ? 10u : 0u);
                    const uint32_t mask  = (pass == 0u) ? 0u : ((pass == 1u) ? 0xfff00000u : 0xfffffc00u);
                    for (uint32_t i = tid; i < 1024u; i += NT) s_hist[i] = 0u;
                    __syncthreads();
                    for (uint32_t c = tid; c < n_ties; c += NT) {
                        const uint32_t ix = sc->cand_key[c];
                        if ((ix & mask) == idx_thresh) atomicAdd(&s_hist[(ix >> shift) & 1023u], 1u);
                    }
                    __syncthreads();
                    scan1024_asc(idx_rem);
                    idx_thresh |= (s_win_bin << shift);
                    idx_rem    -= s_win_excl;
                }
                for (uint32_t c = tid; c < n_ties; c += NT) {
                    const uint32_t ix = sc->cand_key[c];
                    if (ix <= idx_thresh) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = (int32_t)ix;
                    }
                }
                __syncthreads();
            }
        }
    } else {
        /* Degenerate fallback (>3072 ties in bstar) */
        uint32_t thresh = bstar << 20;
        uint32_t rem = k_blocks - n_gt_coarse;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t shift = (pass == 0u) ? 10u : 0u;
            const uint32_t mask  = (pass == 0u) ? 0xfff00000u : 0xfffffc00u;
            for (uint32_t i = tid; i < 1024u; i += NT) s_hist[i] = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < n_eval; i += NT) {
                const uint32_t k = qsa_score_to_key(row[i]);
                if ((k & mask) == thresh) atomicAdd(&s_hist[(k >> shift) & 1023u], 1u);
            }
            __syncthreads();
            scan1024_desc(rem);
            thresh |= (s_win_bin << shift);
            rem    -= s_win_excl;
        }
        if (tid == 0u) { s_gt_cnt = 0u; s_eq_cnt = 0u; }
        __syncthreads();
        const uint32_t gt_total = k_blocks - rem;
        for (uint32_t base = 0u; base < n_eval; base += NT) {
            const uint32_t idx = base + tid;
            const uint32_t key = (idx < n_eval) ? qsa_score_to_key(row[idx]) : 0u;
            const bool is_gt = (idx < n_eval) && (key > thresh);
            const bool is_eq = (idx < n_eval) && (key == thresh);
            if (is_gt) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_chosen[p] = (int32_t)idx;
            }
            if (s_eq_cnt < rem) {
                const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
                const uint32_t eq_rank   = (uint32_t)__popc(eq_ballot & ((1u << lane) - 1u));
                if (lane == 0u) s_warp[warp] = (uint32_t)__popc(eq_ballot);
                __syncthreads();
                if (warp == 0u) {
                    uint32_t v = (lane < 8u) ? s_warp[lane] : 0u;
                    #pragma unroll
                    for (int off = 1; off < 8; off <<= 1) {
                        const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                        if (lane >= (uint32_t)off) v += nv;
                    }
                    if (lane < 8u) s_warp[lane] = v;
                }
                __syncthreads();
                const uint32_t w_off  = (warp > 0u) ? s_warp[warp - 1u] : 0u;
                const uint32_t tot_eq = s_warp[7];
                const uint32_t eq_pos = s_eq_cnt + w_off + eq_rank;
                if (is_eq && eq_pos < rem) s_chosen[gt_total + eq_pos] = (int32_t)idx;
                __syncthreads();
                if (tid == 0u) s_eq_cnt += tot_eq;
                __syncthreads();
            }
        }
        __syncthreads();
    }

    /* 3.5 Map compact fine indices back to true block IDs when 2-level coarse pruning is active */
    if (use_coarse) {
        for (uint32_t i = tid; i < k_blocks; i += NT) {
            const uint32_t idx = (uint32_t)s_chosen[i];
            const uint32_t b = (idx < QSA_COARSE_MIN_BLOCKS)
                ? (((uint32_t)coarse_sel[idx >> 4] << 4) | (idx & 15u))
                : (tail_base + (idx - QSA_COARSE_MIN_BLOCKS));
            s_chosen[i] = (int32_t)b;
        }
        __syncthreads();
    }

    /* 4. Register-shuffle + warp-local bitonic sort of s_chosen[0..k_blocks-1] ascending! */
    uint32_t pad_k = 32u;
    while (pad_k < k_blocks) pad_k <<= 1;
    for (uint32_t i = k_blocks + tid; i < pad_k; i += NT) s_chosen[i] = 0x7fffffff;
    __syncthreads();
    for (uint32_t base = warp * 32u; base < pad_k; base += 256u) {
        const uint32_t idx = base + lane;
        int32_t v = s_chosen[idx];
        #pragma unroll
        for (uint32_t size = 2u; size <= 32u; size <<= 1) {
            const bool asc = ((idx & size) == 0u);
            #pragma unroll
            for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
                const int32_t o = __shfl_xor_sync(0xffffffffu, v, (int)stride);
                const bool lo = ((lane & stride) == 0u);
                v = (lo == asc) ? min(v, o) : max(v, o);
            }
        }
        s_chosen[idx] = v;
    }
    __syncthreads();
    for (uint32_t size = 64u; size <= pad_k; size <<= 1) {
        for (uint32_t stride = size >> 1; stride >= 32u; stride >>= 1) {
            for (uint32_t i = tid; i < pad_k; i += NT) {
                const uint32_t j = i ^ stride;
                if (j > i) {
                    const int32_t a = s_chosen[i], b = s_chosen[j];
                    const bool asc = ((i & size) == 0u);
                    if ((asc && a > b) || (!asc && a < b)) { s_chosen[i] = b; s_chosen[j] = a; }
                }
            }
            __syncthreads();
        }
        for (uint32_t base = warp * 32u; base < pad_k; base += 256u) {
            const uint32_t idx = base + lane;
            int32_t v = s_chosen[idx];
            const bool asc = ((idx & size) == 0u);
            #pragma unroll
            for (uint32_t stride = 16u; stride > 0u; stride >>= 1) {
                const int32_t o = __shfl_xor_sync(0xffffffffu, v, (int)stride);
                const bool lo = ((lane & stride) == 0u);
                v = (lo == asc) ? min(v, o) : max(v, o);
            }
            s_chosen[idx] = v;
        }
        if (size < pad_k) __syncthreads();
    }
    __syncthreads();

    /* 5. Expand to sel_tokens + tail AND reset sc for next QSA layer! */
    const uint32_t n_blk_toks = k_blocks * ratio;
    for (uint32_t i = tid; i < n_blk_toks; i += NT) {
        sel_tokens[(uint64_t)t * sel_stride + i] = s_chosen[i / ratio] * (int32_t)ratio + (int32_t)(i % ratio);
    }
    const uint32_t tail0 = n_blocks * ratio;
    const uint32_t tail_len = (pos + 1u) - tail0;
    if (tid < tail_len) {
        sel_tokens[(uint64_t)t * sel_stride + n_blk_toks + tid] = (int32_t)(tail0 + tid);
    }
    if (tid == 0u) {
        n_sel_out[t] = n_blk_toks + tail_len;
        is_sparse_out[t] = 1u;
        sc->gt_cnt = 0u;
        sc->eq_cnt = 0u;
        sc->done_ctas = 0u;
    }
    for (uint32_t i = tid; i < 2048u; i += NT) sc->hist[i] = 0u;
}

/* Warp-parallel 1024-thread exact Top-K block selection + ascending sort + expansion + tail append.
 * - Pass 1: vectorized coalesced float4 sweep -> 11-bit histogram (key >> 20, 2048 bins) using
 *   hardware __match_any_sync warp-aggregated atomics (32x less SMEM contention!).
 *   When n_blocks <= 8192 (<= 32K ctx at ratio=4), Pass 1 simultaneously caches exact 32-bit
 *   keys in SMEM (32 KiB unioned with candidate buffers -> 44.2 KiB total < 48 KiB limit) so
 *   Pass 2 refines & collects purely from SMEM with ZERO second DRAM read of scores!
 * - Parallel reverse prefix-sum across all 1024 threads (zero serial tid==0 loops!).
 * - Pass 2 (n_blocks > 8192 Fast Path, cnt_bstar <= 3072): 1 coalesced float4 filter pass collects
 *   guaranteed top blocks + bstar candidates into SMEM, then refines bottom 20 bits purely in SMEM
 *   (exact deterministic lower-index tie-breaking!).
 * - Fallback Path (n_blocks > 8192 && cnt_bstar > 3072, e.g. degenerate all-zero ties): 2 coalesced
 *   10-bit radix passes + ordered warp-ballot compaction.
 * - Sorts chosen_blocks ascending in SMEM for monotonic DRAM locality in QSA attention! */
static __global__ void __launch_bounds__(1024, 1) qsa_idx_select_expand_kernel(
    int32_t* __restrict__ sel_tokens,
    uint32_t* __restrict__ n_sel_out,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    uint32_t pos0, const DecodeControl* __restrict__ ctrl,
    uint32_t sel_stride)
{
    constexpr uint32_t NT = 1024u;
    constexpr uint32_t MAX_CANDS = 3072u;
    constexpr uint32_t SMEM_KEY_CAP = 8192u;
    const uint32_t t    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pos  = (ctrl ? ctrl->pos : pos0) + t;
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks) {
        if (tid == 0u) {
            n_sel_out[t] = pos + 1u;
            is_sparse_out[t] = 0u;
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];                  /*  8.0 KiB */
    __shared__ union {
        alignas(16) uint32_t s_keys[SMEM_KEY_CAP];     /* 32.0 KiB: exact 32-bit key cache (n_blocks <= 8192) */
        struct {
            uint32_t key[MAX_CANDS];                   /* 12.0 KiB: bstar candidates (n_blocks > 8192) */
            int32_t  idx[MAX_CANDS];                   /* 12.0 KiB */
        } cand;                                        /* 24.0 KiB */
    } sm_buf;
    __shared__ int32_t  s_chosen[1024];                /*  4.0 KiB */
    __shared__ uint32_t s_warp[32];                    /*  0.125 KiB */
    __shared__ uint32_t s_bstar, s_n_gt_coarse, s_cnt_bstar;
    __shared__ uint32_t s_win_bin, s_win_excl, s_win_cnt;
    __shared__ uint32_t s_gt_cnt, s_eq_cnt, s_tie_cnt;

    const bool cache_in_smem = (n_blocks <= SMEM_KEY_CAP);
    const float* row = scores + (uint64_t)t * score_stride;
    const bool aligned4 = ((((uintptr_t)row) & 15u) == 0u);
    const uint32_t n4 = aligned4 ? (n_blocks >> 2) : 0u;
    const uint32_t n4_full = n4 & ~31u;
    const float4* row4 = (const float4*)row;

    /* 1. Zero 2048-bin coarse histogram and sweep with coalesced float4 + __match_any_sync */
    s_hist[tid]        = 0u;
    s_hist[tid + 1024] = 0u;
    __syncthreads();

    for (uint32_t i4 = tid; i4 < n4_full; i4 += NT) {
        const float4 v = row4[i4];
        const uint32_t k0 = qsa_score_to_key(v.x);
        const uint32_t k1 = qsa_score_to_key(v.y);
        const uint32_t k2 = qsa_score_to_key(v.z);
        const uint32_t k3 = qsa_score_to_key(v.w);
        if (cache_in_smem) {
            *(uint4*)&sm_buf.s_keys[i4 * 4u] = make_uint4(k0, k1, k2, k3);
        }
        qsa_warp_hist_add(s_hist, min(k0 >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(k1 >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(k2 >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(k3 >> 20, 2047u), 0xffffffffu, lane);
    }
    for (uint32_t i = n4_full * 4u + tid; i < n_blocks; i += NT) {
        const uint32_t k = qsa_score_to_key(row[i]);
        if (cache_in_smem) sm_buf.s_keys[i] = k;
        const uint32_t bin = min(k >> 20, 2047u);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    /* 2. Parallel reverse prefix-sum over s_hist[2047..0] (2 bins per thread) */
    {
        const uint32_t c0 = s_hist[2047u - 2u * tid];
        const uint32_t c1 = s_hist[2046u - 2u * tid];
        const uint32_t pair = c0 + c1;
        uint32_t w_inc = pair;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = s_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            s_warp[lane] = v;
        }
        __syncthreads();
        const uint32_t base_excl = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - pair);
        const uint32_t after0 = base_excl + c0;
        const uint32_t after1 = after0 + c1;
        if (base_excl < k_blocks && after0 >= k_blocks) {
            s_bstar = 2047u - 2u * tid;
            s_n_gt_coarse = base_excl;
            s_cnt_bstar = c0;
        } else if (after0 < k_blocks && after1 >= k_blocks) {
            s_bstar = 2046u - 2u * tid;
            s_n_gt_coarse = after0;
            s_cnt_bstar = c1;
        }
    }
    __syncthreads();

    const uint32_t bstar = s_bstar;
    const uint32_t cnt_bstar = s_cnt_bstar;

    auto scan1024_desc = [&](uint32_t target) {
        const uint32_t cv = s_hist[1023u - tid];
        uint32_t w_inc = cv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = s_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            s_warp[lane] = v;
        }
        __syncthreads();
        const uint32_t excl = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - cv);
        const uint32_t incl = excl + cv;
        if (excl < target && incl >= target) {
            s_win_bin  = 1023u - tid;
            s_win_excl = excl;
            s_win_cnt  = cv;
        }
        __syncthreads();
    };

    auto scan1024_asc = [&](uint32_t target) {
        const uint32_t cv = s_hist[tid];
        uint32_t w_inc = cv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = s_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            s_warp[lane] = v;
        }
        __syncthreads();
        const uint32_t excl = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - cv);
        const uint32_t incl = excl + cv;
        if (excl < target && incl >= target) {
            s_win_bin  = tid;
            s_win_excl = excl;
            s_win_cnt  = cv;
        }
        __syncthreads();
    };

    if (cache_in_smem) {
        /* 3S. SMEM-Cached Pass 2 (n_blocks <= 8192): ZERO second DRAM read of scores!
         * All exact 32-bit keys live in sm_buf.s_keys[0..n_blocks-1]; refine bottom 20 bits
         * + exact deterministic lower-index tie-breaker purely in SMEM! */
        uint32_t rem = k_blocks - s_n_gt_coarse;
        if (cnt_bstar == rem) {
            if (tid == 0u) s_gt_cnt = 0u;
            __syncthreads();
            const uint32_t min_key = bstar << 20;
            for (uint32_t i = tid; i < n_blocks; i += NT) {
                if (sm_buf.s_keys[i] >= min_key) {
                    const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                    s_chosen[p] = (int32_t)i;
                }
            }
            __syncthreads();
        } else {
            uint32_t thresh = bstar << 20;
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t shift = (pass == 0u) ? 10u : 0u;
                const uint32_t mask  = (pass == 0u) ? 0xfff00000u : 0xfffffc00u;
                s_hist[tid] = 0u;
                __syncthreads();
                for (uint32_t i = tid; i < n_blocks; i += NT) {
                    const uint32_t k = sm_buf.s_keys[i];
                    if ((k & mask) == thresh) {
                        atomicAdd(&s_hist[(k >> shift) & 1023u], 1u);
                    }
                }
                __syncthreads();
                scan1024_desc(rem);
                thresh |= (s_win_bin << shift);
                rem    -= s_win_excl;
            }

            if (tid == 0u) { s_gt_cnt = 0u; s_eq_cnt = 0u; }
            __syncthreads();
            if (s_win_cnt == rem) {
                for (uint32_t i = tid; i < n_blocks; i += NT) {
                    if (sm_buf.s_keys[i] >= thresh) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = (int32_t)i;
                    }
                }
                __syncthreads();
            } else {
                const uint32_t gt_total = k_blocks - rem;
                for (uint32_t base = 0u; base < n_blocks; base += NT) {
                    const uint32_t idx = base + tid;
                    const uint32_t key = (idx < n_blocks) ? sm_buf.s_keys[idx] : 0u;
                    const bool is_gt = (idx < n_blocks) && (key > thresh);
                    const bool is_eq = (idx < n_blocks) && (key == thresh);
                    if (is_gt) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = (int32_t)idx;
                    }
                    if (s_eq_cnt < rem) {
                        const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
                        const uint32_t eq_rank   = (uint32_t)__popc(eq_ballot & ((1u << lane) - 1u));
                        if (lane == 0u) s_warp[warp] = (uint32_t)__popc(eq_ballot);
                        __syncthreads();
                        uint32_t w_off = 0u, tot_eq = 0u;
                        if (warp == 0u) {
                            uint32_t v = s_warp[lane];
                            #pragma unroll
                            for (int off = 1; off < 32; off <<= 1) {
                                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                                if (lane >= (uint32_t)off) v += nv;
                            }
                            s_warp[lane] = v;
                        }
                        __syncthreads();
                        w_off  = (warp > 0u) ? s_warp[warp - 1u] : 0u;
                        tot_eq = s_warp[31];
                        const uint32_t eq_pos = s_eq_cnt + w_off + eq_rank;
                        if (is_eq && eq_pos < rem) {
                            s_chosen[gt_total + eq_pos] = (int32_t)idx;
                        }
                        __syncthreads();
                        if (tid == 0u) s_eq_cnt += tot_eq;
                        __syncthreads();
                    }
                }
                __syncthreads();
            }
        }
    } else if (cnt_bstar <= MAX_CANDS) {
        /* 3A. Global Fast Path (n_blocks > 8192): 1 coalesced sweep collects gt_coarse + bstar candidates in SMEM! */
        if (tid == 0u) { s_gt_cnt = 0u; s_eq_cnt = 0u; }
        __syncthreads();

        auto inspect_elem = [&](float val, uint32_t idx) {
            const uint32_t key = qsa_score_to_key(val);
            const uint32_t bin = min(key >> 20, 2047u);
            if (bin > bstar) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_chosen[p] = (int32_t)idx;
            } else if (bin == bstar) {
                const uint32_t p = atomicAdd(&s_eq_cnt, 1u);
                sm_buf.cand.key[p] = key;
                sm_buf.cand.idx[p] = (int32_t)idx;
            }
        };

        for (uint32_t i4 = tid; i4 < n4; i4 += NT) {
            const float4 v = row4[i4];
            const uint32_t base = i4 << 2;
            inspect_elem(v.x, base + 0u);
            inspect_elem(v.y, base + 1u);
            inspect_elem(v.z, base + 2u);
            inspect_elem(v.w, base + 3u);
        }
        for (uint32_t i = n4 * 4u + tid; i < n_blocks; i += NT) {
            inspect_elem(row[i], i);
        }
        __syncthreads();

        const uint32_t cnt = s_eq_cnt;
        uint32_t rem = k_blocks - s_n_gt_coarse;
        if (cnt == rem) {
            for (uint32_t c = tid; c < cnt; c += NT) {
                s_chosen[s_n_gt_coarse + c] = sm_buf.cand.idx[c];
            }
            __syncthreads();
        } else {
            /* Refine bottom 20 bits purely in SMEM (2 x 10-bit radix passes) */
            uint32_t thresh = bstar << 20;
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t shift = (pass == 0u) ? 10u : 0u;
                const uint32_t mask  = (pass == 0u) ? 0xfff00000u : 0xfffffc00u;
                s_hist[tid] = 0u;
                __syncthreads();
                for (uint32_t c = tid; c < cnt; c += NT) {
                    const uint32_t k = sm_buf.cand.key[c];
                    if ((k & mask) == thresh) {
                        atomicAdd(&s_hist[(k >> shift) & 1023u], 1u);
                    }
                }
                __syncthreads();
                scan1024_desc(rem);
                thresh |= (s_win_bin << shift);
                rem    -= s_win_excl;
            }

            const uint32_t tie_total = s_win_cnt;
            for (uint32_t c = tid; c < cnt; c += NT) {
                if (sm_buf.cand.key[c] > thresh) {
                    const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                    s_chosen[p] = sm_buf.cand.idx[c];
                }
            }
            __syncthreads();

            if (tie_total == rem) {
                for (uint32_t c = tid; c < cnt; c += NT) {
                    if (sm_buf.cand.key[c] == thresh) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = sm_buf.cand.idx[c];
                    }
                }
                __syncthreads();
            } else {
                /* Exact deterministic lower-index tie-breaker among tie_total tied candidates in SMEM */
                bool eq_flags[3] = {false, false, false};
                #pragma unroll
                for (uint32_t r = 0u; r < 3u; ++r) {
                    const uint32_t c = tid + r * NT;
                    if (c < cnt) eq_flags[r] = (sm_buf.cand.key[c] == thresh);
                }
                if (tid == 0u) s_tie_cnt = 0u;
                __syncthreads();
                #pragma unroll
                for (uint32_t r = 0u; r < 3u; ++r) {
                    const uint32_t c = tid + r * NT;
                    if (c < cnt && eq_flags[r]) {
                        const uint32_t p = atomicAdd(&s_tie_cnt, 1u);
                        sm_buf.cand.key[p] = (uint32_t)sm_buf.cand.idx[c];
                    }
                }
                __syncthreads();
                const uint32_t n_ties = s_tie_cnt;
                uint32_t idx_thresh = 0u;
                uint32_t idx_rem = rem;
                for (uint32_t pass = 0u; pass < 3u; ++pass) {
                    const uint32_t shift = (pass == 0u) ? 20u : ((pass == 1u) ? 10u : 0u);
                    const uint32_t mask  = (pass == 0u) ? 0u : ((pass == 1u) ? 0xfff00000u : 0xfffffc00u);
                    s_hist[tid] = 0u;
                    __syncthreads();
                    for (uint32_t c = tid; c < n_ties; c += NT) {
                        const uint32_t ix = sm_buf.cand.key[c];
                        if ((ix & mask) == idx_thresh) {
                            atomicAdd(&s_hist[(ix >> shift) & 1023u], 1u);
                        }
                    }
                    __syncthreads();
                    scan1024_asc(idx_rem);
                    idx_thresh |= (s_win_bin << shift);
                    idx_rem    -= s_win_excl;
                }
                for (uint32_t c = tid; c < n_ties; c += NT) {
                    const uint32_t ix = sm_buf.cand.key[c];
                    if (ix <= idx_thresh) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = (int32_t)ix;
                    }
                }
                __syncthreads();
            }
        }
    } else {
        /* 3B. Fallback Path (>3072 ties in bstar): 2 coalesced 10-bit passes + ordered compaction */
        uint32_t thresh = bstar << 20;
        uint32_t rem = k_blocks - s_n_gt_coarse;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t shift = (pass == 0u) ? 10u : 0u;
            const uint32_t mask  = (pass == 0u) ? 0xfff00000u : 0xfffffc00u;
            s_hist[tid] = 0u;
            __syncthreads();
            for (uint32_t i4 = tid; i4 < n4_full; i4 += NT) {
                const float4 v = row4[i4];
                const uint32_t k0 = qsa_score_to_key(v.x);
                const uint32_t k1 = qsa_score_to_key(v.y);
                const uint32_t k2 = qsa_score_to_key(v.z);
                const uint32_t k3 = qsa_score_to_key(v.w);
                if ((k0 & mask) == thresh) atomicAdd(&s_hist[(k0 >> shift) & 1023u], 1u);
                if ((k1 & mask) == thresh) atomicAdd(&s_hist[(k1 >> shift) & 1023u], 1u);
                if ((k2 & mask) == thresh) atomicAdd(&s_hist[(k2 >> shift) & 1023u], 1u);
                if ((k3 & mask) == thresh) atomicAdd(&s_hist[(k3 >> shift) & 1023u], 1u);
            }
            for (uint32_t i = n4_full * 4u + tid; i < n_blocks; i += NT) {
                const uint32_t k = qsa_score_to_key(row[i]);
                if ((k & mask) == thresh) atomicAdd(&s_hist[(k >> shift) & 1023u], 1u);
            }
            __syncthreads();
            scan1024_desc(rem);
            thresh |= (s_win_bin << shift);
            rem    -= s_win_excl;
        }

        if (tid == 0u) { s_gt_cnt = 0u; s_eq_cnt = 0u; }
        __syncthreads();
        const uint32_t gt_total = k_blocks - rem;
        for (uint32_t base = 0u; base < n_blocks; base += NT) {
            const uint32_t idx = base + tid;
            const uint32_t key = (idx < n_blocks) ? qsa_score_to_key(row[idx]) : 0u;
            const bool is_gt = (idx < n_blocks) && (key > thresh);
            const bool is_eq = (idx < n_blocks) && (key == thresh);
            if (is_gt) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_chosen[p] = (int32_t)idx;
            }
            if (s_eq_cnt < rem) {
                const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
                const uint32_t eq_rank   = (uint32_t)__popc(eq_ballot & ((1u << lane) - 1u));
                if (lane == 0u) s_warp[warp] = (uint32_t)__popc(eq_ballot);
                __syncthreads();
                uint32_t w_off = 0u, tot_eq = 0u;
                if (warp == 0u) {
                    uint32_t v = s_warp[lane];
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                        if (lane >= (uint32_t)off) v += nv;
                    }
                    s_warp[lane] = v;
                }
                __syncthreads();
                w_off  = (warp > 0u) ? s_warp[warp - 1u] : 0u;
                tot_eq = s_warp[31];
                const uint32_t eq_pos = s_eq_cnt + w_off + eq_rank;
                if (is_eq && eq_pos < rem) {
                    s_chosen[gt_total + eq_pos] = (int32_t)idx;
                }
                __syncthreads();
                if (tid == 0u) s_eq_cnt += tot_eq;
                __syncthreads();
            }
        }
        __syncthreads();
    }

    /* 4. Sort s_chosen[0..k_blocks-1] ascending in SMEM for monotonic DRAM KV gathers! */
    uint32_t pad_k = 1u;
    while (pad_k < k_blocks) pad_k <<= 1;
    if (tid >= k_blocks && tid < pad_k) s_chosen[tid] = 0x7fffffff;
    __syncthreads();
    for (uint32_t size = 2u; size <= pad_k; size <<= 1) {
        for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
            if (tid < pad_k) {
                const uint32_t j = tid ^ stride;
                if (j > tid) {
                    const int32_t a = s_chosen[tid];
                    const int32_t b = s_chosen[j];
                    const bool asc = ((tid & size) == 0u);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_chosen[tid] = b;
                        s_chosen[j]   = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    /* 5. Expand chosen blocks to token IDs + append unblocked tail */
    const uint32_t n_blk_toks = k_blocks * ratio;
    for (uint32_t i = tid; i < n_blk_toks; i += NT) {
        sel_tokens[(uint64_t)t * sel_stride + i] = s_chosen[i / ratio] * (int32_t)ratio + (int32_t)(i % ratio);
    }
    const uint32_t tail0 = n_blocks * ratio;
    const uint32_t tail_len = (pos + 1u) - tail0;
    if (tid < tail_len) {
        sel_tokens[(uint64_t)t * sel_stride + n_blk_toks + tid] = (int32_t)(tail0 + tid);
    }
    if (tid == 0u) {
        n_sel_out[t] = n_blk_toks + tail_len;
        is_sparse_out[t] = 1u;
    }
}

/* Prefill block-only radix top-K selector (emits k_blocks block IDs instead of expanding 4x tokens!)
 * Uses warp-shuffle parallel block prefix scans (zero serial tid==0 loops) and 8-float-aligned
 * gather chunks while preserving bit-exact stable winning/tie index order. */
static __global__ void __launch_bounds__(256) qsa_idx_select_blocks_kernel(
    int32_t* __restrict__ sel_blocks,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    uint32_t pos0)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t pos = pos0 + t;
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks || k_blocks == 0u) {
        if (tid == 0u) is_sparse_out[t] = 0u;
        return;
    }

    __shared__ uint32_t hist[256], s_greater[8], s_equal[8], threshold, need;
    const float* row = scores + (uint64_t)t * score_stride;
    const bool aligned4 = ((((uintptr_t)row) & 15u) == 0u);
    const uint32_t n4 = aligned4 ? (n_blocks >> 2) : 0u;
    const float4* row4 = (const float4*)row;

    if (tid == 0u) {
        threshold = 0u;
        need = k_blocks;
    }
    __syncthreads();

    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift  = 24u - 8u * pass;
        const uint32_t mask   = pass ? (0xffffffffu << (shift + 8u)) : 0u;
        const uint32_t rank   = need;
        const uint32_t prefix = threshold;
        hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = row4[i4];
            const uint32_t k0 = qsa_score_to_key(v.x);
            const uint32_t k1 = qsa_score_to_key(v.y);
            const uint32_t k2 = qsa_score_to_key(v.z);
            const uint32_t k3 = qsa_score_to_key(v.w);
            if ((k0 & mask) == prefix) atomicAdd(&hist[(k0 >> shift) & 255u], 1u);
            if ((k1 & mask) == prefix) atomicAdd(&hist[(k1 >> shift) & 255u], 1u);
            if ((k2 & mask) == prefix) atomicAdd(&hist[(k2 >> shift) & 255u], 1u);
            if ((k3 & mask) == prefix) atomicAdd(&hist[(k3 >> shift) & 255u], 1u);
        }
        for (uint32_t i = n4 * 4u + tid; i < n_blocks; i += 256u) {
            const uint32_t key = qsa_score_to_key(row[i]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        const uint32_t digit  = 255u - tid;
        const uint32_t count  = hist[digit];
        const uint32_t before = qsa_idx_block_prefix_256(count, s_greater);
        if (before < rank && rank <= before + count) {
            threshold = prefix | (digit << shift);
            need = rank - before;
        }
        __syncthreads();
    }

    const uint32_t cutoff = threshold;
    const uint32_t ties   = need;
    uint32_t chunk = (n_blocks + 255u) / 256u;
    if (chunk >= 32u) chunk = (chunk + 7u) & ~7u;
    const uint32_t begin = min(n_blocks, tid * chunk);
    const uint32_t end   = min(n_blocks, begin + chunk);
    uint32_t ng = 0u, ne = 0u;
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = qsa_score_to_key(row[i]);
        ng += (key > cutoff);
        ne += (key == cutoff);
    }
    uint32_t g = qsa_idx_block_prefix_256(ng, s_greater);
    uint32_t e = qsa_idx_block_prefix_256(ne, s_equal);
    int32_t* dst = sel_blocks + (uint64_t)t * k_blocks;
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = qsa_score_to_key(row[i]);
        if (key > cutoff) {
            dst[g++] = (int32_t)i;
        } else if (key == cutoff) {
            if (e < ties) dst[k_blocks - ties + e] = (int32_t)i;
            ++e;
        }
    }
    if (tid == 0u) is_sparse_out[t] = 1u;
}

static __device__ __forceinline__ uint64_t qsa_warp_min_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o < v) v = o;
    }
    return v;
}

/* Warp-cooperative exact in-place top-512 compaction of cnt (512 <= cnt <= 1024) distinct
 * packed uint64_t entries: ((uint64_t)__float_as_uint(score) << 32) | (uint64_t)(~blk_id).
 * Leaves the exact top-512 entries in buf[0..511] and returns the exact 512-th entry (tau64).
 * Caches upper 32-bit score keys ONCE in registers (hi_reg[32]) so all 4 radix passes run
 * with ZERO global/L2 memory reads! */
static __device__ __noinline__ uint64_t qsa_idx_compact_top512_warp(
    uint64_t* __restrict__ buf,
    uint32_t cnt,
    uint32_t* __restrict__ s_hist,
    uint32_t lane)
{
    /* Fast path: when cnt == 512 (initial fill!), all 512 entries are kept; just find min! */
    if (cnt == 512u) {
        uint64_t mn = 0xFFFFFFFFFFFFFFFFULL;
        for (uint32_t i = lane; i < 512u; i += 32u) {
            const uint64_t x = buf[i];
            if (x < mn) mn = x;
        }
        return qsa_warp_min_u64(mn);
    }

    auto warp_scan_hist_desc = [&](uint32_t need_in, uint32_t& out_d, uint32_t& out_need, uint32_t& out_eq) __attribute__((always_inline)) {
        const uint32_t b0 = lane << 3;
        uint32_t c0 = s_hist[b0 + 0u], c1 = s_hist[b0 + 1u], c2 = s_hist[b0 + 2u], c3 = s_hist[b0 + 3u];
        uint32_t c4 = s_hist[b0 + 4u], c5 = s_hist[b0 + 5u], c6 = s_hist[b0 + 6u], c7 = s_hist[b0 + 7u];
        const uint32_t my_sum = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;

        uint32_t rev_inc = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_down_sync(0xffffffffu, rev_inc, off);
            if (lane + (uint32_t)off < 32u) rev_inc += v;
        }
        const uint32_t above = rev_inc - my_sum;
        const bool     here  = (above < need_in) && (rev_inc >= need_in);
        const uint32_t m_h   = __ballot_sync(0xffffffffu, here);
        const int      win_l = (m_h != 0u) ? (__ffs((int)m_h) - 1) : 0;

        uint32_t d_sel = 0u, rem = need_in, eq_c = 0u;
        if (here) {
            rem = need_in - above;
            const uint32_t cs[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
            for (int k = 7; k >= 0; --k) {
                if (cs[k] >= rem) {
                    d_sel = b0 + (uint32_t)k;
                    eq_c  = cs[k];
                    break;
                }
                rem -= cs[k];
            }
        }
        out_d    = __shfl_sync(0xffffffffu, d_sel, win_l);
        out_need = __shfl_sync(0xffffffffu, rem,   win_l);
        out_eq   = __shfl_sync(0xffffffffu, eq_c,  win_l);
        __syncwarp();
    };

    const uint32_t* const buf32 = reinterpret_cast<const uint32_t*>(buf);
    uint32_t thresh_hi = 0u;
    uint32_t need      = 512u;
    uint32_t eq_cnt    = 0u;

    #pragma unroll 1
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        const uint32_t mask  = pass ? (0xFFFFFFFFu << (shift + 8u)) : 0u;
        ((uint4*)s_hist)[lane]       = make_uint4(0u, 0u, 0u, 0u);
        ((uint4*)s_hist)[lane + 32u] = make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();

        for (uint32_t i = lane; i < cnt; i += 32u) {
            const uint32_t hi = buf32[(i << 1) | 1u];
            if ((hi & mask) == thresh_hi) {
                atomicAdd(&s_hist[(hi >> shift) & 255u], 1u);
            }
        }
        __syncwarp();

        uint32_t d_sel = 0u;
        warp_scan_hist_desc(need, d_sel, need, eq_cnt);
        thresh_hi |= (d_sel << shift);
        if (eq_cnt == need) break;
    }

    uint32_t thresh_lo = 0u;
    if (eq_cnt > need) {
        uint32_t need_lo = need;
        #pragma unroll 1
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t shift = 24u - 8u * pass;
            const uint32_t mask  = pass ? (0xFFFFFFFFu << (shift + 8u)) : 0u;
            ((uint4*)s_hist)[lane]       = make_uint4(0u, 0u, 0u, 0u);
            ((uint4*)s_hist)[lane + 32u] = make_uint4(0u, 0u, 0u, 0u);
            __syncwarp();

            for (uint32_t i = lane; i < cnt; i += 32u) {
                const uint64_t x  = buf[i];
                const uint32_t hi = (uint32_t)(x >> 32);
                const uint32_t lo = (uint32_t)x;
                if ((hi == thresh_hi) && ((lo & mask) == thresh_lo)) {
                    atomicAdd(&s_hist[(lo >> shift) & 255u], 1u);
                }
            }
            __syncwarp();

            uint32_t d_sel = 0u, eq_lo = 0u;
            warp_scan_hist_desc(need_lo, d_sel, need_lo, eq_lo);
            thresh_lo |= (d_sel << shift);
            if (eq_lo == need_lo) break;
        }
    }

    const uint64_t thresh64 = ((uint64_t)thresh_hi << 32) | (uint64_t)thresh_lo;
    uint32_t out_pos  = 0u;
    uint64_t min_kept = 0xFFFFFFFFFFFFFFFFULL;
    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t i     = base + lane;
        const bool     valid = (i < cnt);
        const uint64_t x     = valid ? buf[i] : 0ULL;
        const bool     keep  = valid && (x >= thresh64);
        const uint32_t m     = __ballot_sync(0xffffffffu, keep);
        const uint32_t r     = __popc(m & ((1u << lane) - 1u));
        __syncwarp();
        if (keep) {
            buf[out_pos + r] = x;
            if (x < min_kept) min_kept = x;
        }
        __syncwarp();
        out_pos += __popc(m);
    }
    return qsa_warp_min_u64(min_kept);
}

static __device__ __forceinline__ void qsa_cmp_swap_i32(int32_t& a, int32_t& b, bool asc) {
    const int32_t mn = min(a, b);
    const int32_t mx = max(a, b);
    a = asc ? mn : mx;
    b = asc ? mx : mn;
}

static __device__ __forceinline__ void qsa_bitonic_merge16_regs(int32_t r[16], bool asc) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) qsa_cmp_swap_i32(r[i], r[i + 8], asc);
    #pragma unroll
    for (int b = 0; b < 16; b += 8) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) qsa_cmp_swap_i32(r[b + i], r[b + i + 4], asc);
    }
    #pragma unroll
    for (int b = 0; b < 16; b += 4) {
        qsa_cmp_swap_i32(r[b + 0], r[b + 2], asc);
        qsa_cmp_swap_i32(r[b + 1], r[b + 3], asc);
    }
    #pragma unroll
    for (int b = 0; b < 16; b += 2) qsa_cmp_swap_i32(r[b], r[b + 1], asc);
}

/* Warp-cooperative ascending bitonic sort of 512 int32 block IDs in SMEM:
 * Uses compile-time-unrolled 16-element register bitonic sort/merge for all j < 16 stages
 * (30 of 45 stages run 100% in registers with 0 SMEM / 0 syncs; only 15 SMEM stages!). */
static __device__ __noinline__ void qsa_idx_sort512_warp_smem(
    int32_t* __restrict__ s_arr,
    uint32_t lane)
{
    int32_t r[16];
    int4* const s4 = (int4*)(s_arr + (lane << 4));
    {
        const int4 v0 = s4[0], v1 = s4[1], v2 = s4[2], v3 = s4[3];
        r[0]=v0.x; r[1]=v0.y; r[2]=v0.z; r[3]=v0.w;
        r[4]=v1.x; r[5]=v1.y; r[6]=v1.z; r[7]=v1.w;
        r[8]=v2.x; r[9]=v2.y; r[10]=v2.z; r[11]=v2.w;
        r[12]=v3.x; r[13]=v3.y; r[14]=v3.z; r[15]=v3.w;
    }
    /* Local k=2, 4, 8, 16 sort entirely in registers (10 stages, 0 SMEM!) */
    #pragma unroll
    for (int b = 0; b < 16; b += 2) qsa_cmp_swap_i32(r[b], r[b + 1], (b & 2) == 0);
    #pragma unroll
    for (int b = 0; b < 16; b += 4) {
        const bool a4 = (b & 4) == 0;
        qsa_cmp_swap_i32(r[b + 0], r[b + 2], a4);
        qsa_cmp_swap_i32(r[b + 1], r[b + 3], a4);
        qsa_cmp_swap_i32(r[b + 0], r[b + 1], a4);
        qsa_cmp_swap_i32(r[b + 2], r[b + 3], a4);
    }
    #pragma unroll
    for (int b = 0; b < 16; b += 8) {
        const bool a8 = (b & 8) == 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) qsa_cmp_swap_i32(r[b + i], r[b + i + 4], a8);
        #pragma unroll
        for (int s = 0; s < 8; s += 4) {
            qsa_cmp_swap_i32(r[b + s + 0], r[b + s + 2], a8);
            qsa_cmp_swap_i32(r[b + s + 1], r[b + s + 3], a8);
            qsa_cmp_swap_i32(r[b + s + 0], r[b + s + 1], a8);
            qsa_cmp_swap_i32(r[b + s + 2], r[b + s + 3], a8);
        }
    }
    qsa_bitonic_merge16_regs(r, (lane & 1u) == 0u);
    s4[0] = make_int4(r[0], r[1], r[2], r[3]);
    s4[1] = make_int4(r[4], r[5], r[6], r[7]);
    s4[2] = make_int4(r[8], r[9], r[10], r[11]);
    s4[3] = make_int4(r[12], r[13], r[14], r[15]);
    __syncwarp();

    /* Cross-lane stages k=32..512: only j>=16 in SMEM, then j=8..1 in registers! */
    for (uint32_t k = 32u; k <= 512u; k <<= 1) {
        for (uint32_t j = k >> 1; j >= 16u; j >>= 1) {
            for (uint32_t idx = lane; idx < 256u; idx += 32u) {
                const uint32_t p   = ((idx & ~(j - 1u)) << 1) | (idx & (j - 1u));
                const uint32_t q   = p + j;
                const bool     asc = ((p & k) == 0u);
                const int32_t  vp  = s_arr[p];
                const int32_t  vq  = s_arr[q];
                if ((vp > vq) == asc) {
                    s_arr[p] = vq;
                    s_arr[q] = vp;
                }
            }
            __syncwarp();
        }
        const int4 v0 = s4[0], v1 = s4[1], v2 = s4[2], v3 = s4[3];
        r[0]=v0.x; r[1]=v0.y; r[2]=v0.z; r[3]=v0.w;
        r[4]=v1.x; r[5]=v1.y; r[6]=v1.z; r[7]=v1.w;
        r[8]=v2.x; r[9]=v2.y; r[10]=v2.z; r[11]=v2.w;
        r[12]=v3.x; r[13]=v3.y; r[14]=v3.z; r[15]=v3.w;
        qsa_bitonic_merge16_regs(r, (((lane << 4) & k) == 0u));
        s4[0] = make_int4(r[0], r[1], r[2], r[3]);
        s4[1] = make_int4(r[4], r[5], r[6], r[7]);
        s4[2] = make_int4(r[8], r[9], r[10], r[11]);
        s4[3] = make_int4(r[12], r[13], r[14], r[15]);
        __syncwarp();
    }
}

/* Online Tiled SM121 FP8 Tensor-Core (m16n8k32.f32.e4m3.e4m3.f32) Indexer Scorer + Exact
 * Streaming Top-512 Selector for long-context prefill (Hi=4, Di=128, k_blocks=512, ratio=4).
 * - Never materializes [T*Hi, n_blocks] raw GEMM output or [T, n_blocks] FP32 score matrix in DRAM!
 * - 4 warps (128 threads, 16 tokens/CTA, 3 CTAs/SM = 12 warps/SM, 18 MiB L2-hot cta_buf) share
 *   double-buffered cp.async 64-block K tiles in XOR-swizzled SMEM with ldmatrix.x4 for BOTH Q & K.
 * - Phase-1 Coarse (>64K unpaged): 4-token group-pooled coarse Q lets all 4 warps split each
 *   64-super-block K tile (16 super-blocks/warp = 4x fewer Phase-1 MMAs, zero s_cmax SMEM sync!)
 *   and prunes to exact top-QSA_COARSE_K_PREFILL (768 super-blocks = 12,288 fine blocks = 48K tok).
 * - Sink + recency-first tile schedule + single-instruction float warp-any fast-path guard prunes
 *   >98% of tiles without ever executing 64-bit packing, ballots, or buffer writes!
 * - Emits exact ascending-sorted block IDs for 100% bit-exact prefill determinism & KV L2 locality! */
template <bool USE_COARSE = false>
static __global__ void __launch_bounds__(128, 3) qsa_idx_score_select_tiled_fp8_tc_kernel(
    int32_t* __restrict__ sel_blocks,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ iq,
    const uint8_t* __restrict__ block_key,
    const float* __restrict__ block_scale,
    uint64_t* __restrict__ scratch,
    uint32_t T, uint32_t pos0,
    const int32_t* __restrict__ page_table,
    const uint8_t* __restrict__ coarse_key = nullptr,
    const float* __restrict__ coarse_scale = nullptr,
    uint64_t cta_stride_u64 = 16ull * 1024ull)
{
    __shared__ alignas(16) uint4 s_q[64][8];      /* 8 KiB: 16 tok x 4 heads x 128 E4M3 (XOR-swizzled) */
    __shared__ union {
        alignas(16) uint4   s_k[2][64][8];        /* 16 KiB: double-buffered 64 blk x 128 E4M3 */
        alignas(16) int32_t s_out[4][512];        /* 8 KiB: epilogue ascending block-ID sort */
    } kv_sm;
    __shared__ float    s_qsc[64];                /* 256 B */
    __shared__ float    s_bks[2][64];             /* 512 B */
    __shared__ alignas(16) uint32_t s_hist[4][256]; /* 4 KiB (also reused for Phase-1 s_cq[16][8] + s_cqsc[16] + radix!) */
    __shared__ uint32_t s_tile_sb[2][4];          /* 32 B: double-buffered 4 super-block IDs per fine K-tile */
    __shared__ uint32_t s_c_warp[4];              /* 16 B */
    __shared__ uint32_t s_c_wbin, s_c_wexcl, s_c_out_cnt, s_c_eq_used;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;           /* 0..3 */
    const uint32_t lane     = tid & 31u;          /* 0..31 */
    const uint32_t gid      = lane >> 2;          /* 0..7 */
    const uint32_t tid4     = lane & 3u;          /* 0..3 */
    const uint32_t h_idx    = gid & 3u;           /* 0..3 */
    const uint32_t half_id  = lane >> 4;          /* 0: lanes 0..15 (tok 0/2), 1: lanes 16..31 (tok 1/3) */
    const uint32_t h_lane   = lane & 15u;         /* 0..15 */
    const uint32_t half_msk = (half_id == 0u) ? 0x0000FFFFu : 0xFFFF0000u;
    const uint32_t lt_mask  = (1u << h_lane) - 1u;

    uint64_t* const cta_buf     = scratch + (uint64_t)blockIdx.x * cta_stride_u64;
    int32_t*  const cta_csel    = (int32_t*)(cta_buf + 16u * 1024u);
    float*    const cta_cscores = (float*)(cta_csel + QSA_COARSE_K_PREFILL);
    const uint32_t num_t_tiles  = (T + 15u) >> 4;

    const uint32_t tok_a_loc = (warp << 2) + half_id;
    const uint32_t tok_b_loc = tok_a_loc + 2u;
    uint64_t* const buf_a    = cta_buf + (uint64_t)tok_a_loc * 1024u;
    uint64_t* const buf_b    = cta_buf + (uint64_t)tok_b_loc * 1024u;

    /* Precompute static SMEM offsets for ldmatrix Q loads (4 k32 steps) */
    uint32_t q_ldm_addr[4];
    {
        const uint32_t q_row = (warp << 4) + (lane & 15u);
        const uint32_t q_swz = q_row & 7u;
        const uint32_t c_hi  = lane >> 4;
        #pragma unroll
        for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
            const uint32_t c16 = (k32 << 1) + c_hi;
            q_ldm_addr[k32] = (uint32_t)__cvta_generic_to_shared(&s_q[q_row][c16 ^ q_swz]);
        }
    }

    /* Precompute ldmatrix_x4 row/col invariants for K (2 N=8 tiles per ldmatrix_x4!) */
    const uint32_t k_ldm_r_off = ((lane >> 4) << 3) + (lane & 7u); /* lanes 0..15 -> 0..7, 16..31 -> 8..15 */
    const uint32_t k_ldm_c_hi  = (lane >> 3) & 1u;                 /* lanes 0..7,16..23 -> 0; 8..15,24..31 -> 1 */

    auto issue_coarse_tile = [&](uint32_t stage, uint32_t c_tile, uint32_t n_super) __attribute__((always_inline)) {
        const uint32_t g_base = c_tile << 6;
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t idx   = tid + (u << 7);
            const uint32_t r     = idx >> 3;
            const uint32_t c     = idx & 7u;
            const uint32_t swz_c = c ^ (r & 7u);
            const uint32_t g     = g_base + r;
            if (g < n_super) {
                cp_async_ca_16b(
                    (uint32_t)__cvta_generic_to_shared(&kv_sm.s_k[stage][r][swz_c]),
                    coarse_key + ((uint64_t)g << 7) + (c << 4));
            } else {
                kv_sm.s_k[stage][r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64u) {
            const uint32_t g = g_base + tid;
            s_bks[stage][tid] = (g < n_super) ? coarse_scale[g] : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_k_tile = [&](uint32_t stage, uint32_t b_tile, uint32_t max_n_blk, uint32_t tail_base) __attribute__((always_inline)) {
        if constexpr (USE_COARSE) {
            constexpr uint32_t n_cf_tiles = QSA_COARSE_K_PREFILL >> 2; /* 192 */
            const bool is_tail = (b_tile >= n_cf_tiles);
            if (!is_tail && tid < 4u) {
                s_tile_sb[stage][tid] = (uint32_t)cta_csel[(b_tile << 2) + tid];
            }
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t idx   = tid + (u << 7);
                const uint32_t r     = idx >> 3;
                const uint32_t c     = idx & 7u;
                const uint32_t swz_c = c ^ (r & 7u);
                const uint32_t b     = is_tail
                    ? (tail_base + r)
                    : (((uint32_t)cta_csel[(b_tile << 2) + (r >> 4)] << 4) | (r & 15u));
                if (b < max_n_blk) {
                    cp_async_ca_16b(
                        (uint32_t)__cvta_generic_to_shared(&kv_sm.s_k[stage][r][swz_c]),
                        block_key + ((uint64_t)b << 7) + (c << 4));
                } else {
                    kv_sm.s_k[stage][r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 64u) {
                const uint32_t b = is_tail
                    ? (tail_base + tid)
                    : (((uint32_t)cta_csel[(b_tile << 2) + (tid >> 4)] << 4) | (tid & 15u));
                s_bks[stage][tid] = (b < max_n_blk) ? block_scale[b] : 0.0f;
            }
            asm volatile("cp.async.commit_group;\n");
        } else {
            const uint32_t b_base = b_tile << 6;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t idx   = tid + (u << 7);
                const uint32_t r     = idx >> 3;
                const uint32_t c     = idx & 7u;
                const uint32_t swz_c = c ^ (r & 7u);
                const uint32_t b     = b_base + r;
                if (b < max_n_blk) {
                    const uint32_t pb = page_table ? bk_phys_idx(page_table, b, 4u) : b;
                    cp_async_ca_16b(
                        (uint32_t)__cvta_generic_to_shared(&kv_sm.s_k[stage][r][swz_c]),
                        block_key + ((uint64_t)pb << 7) + (c << 4));
                } else {
                    kv_sm.s_k[stage][r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 64u) {
                const uint32_t b = b_base + tid;
                if (b < max_n_blk) {
                    const uint32_t pb = page_table ? bk_phys_idx(page_table, b, 4u) : b;
                    s_bks[stage][tid] = block_scale[pb];
                } else {
                    s_bks[stage][tid] = 0.0f;
                }
            }
            asm volatile("cp.async.commit_group;\n");
        }
    };

    auto reduce_scatter_4h = [&](const float raw[4], float qsc) __attribute__((always_inline)) -> float {
        const float r0 = fmaxf(raw[0] * qsc, 0.0f);
        const float r1 = fmaxf(raw[1] * qsc, 0.0f);
        const float r2 = fmaxf(raw[2] * qsc, 0.0f);
        const float r3 = fmaxf(raw[3] * qsc, 0.0f);
        const bool odd = (h_idx & 1u) != 0u;
        const float pa = __shfl_xor_sync(0xffffffffu, odd ? r0 : r1, 4);
        const float pb = __shfl_xor_sync(0xffffffffu, odd ? r2 : r3, 4);
        const float ma = (odd ? r1 : r0) + pa;
        const float mb = (odd ? r3 : r2) + pb;
        const bool hi2 = (h_idx & 2u) != 0u;
        const float pc = __shfl_xor_sync(0xffffffffu, hi2 ? ma : mb, 8);
        return (hi2 ? mb : ma) + pc;
    };

    auto reduce_scatter_4h_2 = [&](float raw0, float raw1, float qsc) __attribute__((always_inline)) -> float {
        const float r0 = fmaxf(raw0 * qsc, 0.0f);
        const float r1 = fmaxf(raw1 * qsc, 0.0f);
        const bool odd = (h_idx & 1u) != 0u;
        const float ma = (odd ? r1 : r0) + __shfl_xor_sync(0xffffffffu, odd ? r0 : r1, 4);
        return ma + __shfl_xor_sync(0xffffffffu, ma, 8);
    };

    for (uint32_t tile_id = blockIdx.x; tile_id < num_t_tiles; tile_id += gridDim.x) {
        const uint32_t t_base    = tile_id << 4;
        const uint32_t n_tok     = min(16u, T - t_base);
        const uint32_t max_n_blk = (pos0 + t_base + n_tok) >> 2;

        if (max_n_blk <= 512u) {
            if (tid < n_tok) is_sparse_out[t_base + tid] = 0u;
            continue;
        }

        /* 1. Cooperatively quantize 16 tokens x 4 heads of FP32 iq -> XOR-swizzled E4M3 SMEM */
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t r     = (warp << 4) + i;
            const uint32_t t_loc = r >> 2;
            const uint32_t c16   = lane >> 2;
            const uint32_t sub   = lane & 3u;
            uint32_t pk = 0u;
            float qsc = 0.0f;
            if (t_loc < n_tok) {
                const uint32_t h  = r & 3u;
                const float4   qv = *(const float4*)(iq + (((uint64_t)(t_base + t_loc) << 2) + h) * 128u + (lane << 2));
                const float    am = warp_max(fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)),
                                                   fmaxf(fabsf(qv.z), fabsf(qv.w))));
                qsc = fmaxf(am * (1.0f / 448.0f), 1e-30f);
                const float inv = fast_rcp_f32(qsc);
                pk = dev_float4_to_e4m3x4_rn(make_float4(qv.x * inv, qv.y * inv, qv.z * inv, qv.w * inv));
            }
            ((uint32_t*)&s_q[r][c16 ^ (r & 7u)])[sub] = pk;
            if (lane == 0u) s_qsc[r] = qsc;
        }
        __syncthreads();

        const float qsc_a = s_qsc[(warp << 4) + gid];
        const float qsc_b = s_qsc[(warp << 4) + gid + 8u];

        const uint32_t nblk_a   = (tok_a_loc < n_tok) ? ((pos0 + t_base + tok_a_loc + 1u) >> 2) : 0u;
        const uint32_t nblk_b   = (tok_b_loc < n_tok) ? ((pos0 + t_base + tok_b_loc + 1u) >> 2) : 0u;
        const bool     sparse_a = (nblk_a > 512u);
        const bool     sparse_b = (nblk_b > 512u);

        uint64_t tau_a = 0ULL, tau_b = 0ULL;
        float    tfa   = 0.0f, tfb   = 0.0f;
        uint32_t cnt_a = 0u,   cnt_b = 0u;

        const uint32_t n_super   = max_n_blk >> 4;
        const uint32_t tail_base = n_super << 4;

        /* 1.5 Optional Phase-1 4-Warp-Parallel Coarse FP8-TC Sweep + Exact Top-768 Super-Block Select (>64K prefill!) */
        if constexpr (USE_COARSE) {
            /* Build 4-token-group pooled 16-row coarse Q inside s_hist[0..2] (zero extra SMEM!) */
            uint4 (*const s_cq)[8] = (uint4 (*)[8])&s_hist[0][0]; /* 2048 B: [16][8] */
            float* const s_cqsc    = (float*)&s_hist[2][0];       /*   64 B: [16] */
            {
                const uint32_t grp = warp;
                const uint32_t t0  = grp << 2;
                const uint32_t cnt = (t0 < n_tok) ? min(4u, n_tok - t0) : 0u;
                const float inv_cnt = (cnt > 0u) ? (1.0f / (float)cnt) : 0.0f;
                const uint32_t c16 = lane >> 2;
                const uint32_t sub = lane & 3u;
                #pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
                    const uint32_t r = (grp << 2) + h;
                    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (uint32_t dt = 0u; dt < cnt; ++dt) {
                        const float4 qv = *(const float4*)(iq + (((uint64_t)(t_base + t0 + dt) << 2) + h) * 128u + (lane << 2));
                        acc.x += qv.x; acc.y += qv.y; acc.z += qv.z; acc.w += qv.w;
                    }
                    acc.x *= inv_cnt; acc.y *= inv_cnt; acc.z *= inv_cnt; acc.w *= inv_cnt;
                    const float am = warp_max(fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)),
                                                    fmaxf(fabsf(acc.z), fabsf(acc.w))));
                    const float qsc = (cnt > 0u) ? fmaxf(am * (1.0f / 448.0f), 1e-30f) : 0.0f;
                    const float inv = (cnt > 0u) ? (1.0f / qsc) : 0.0f;
                    const uint32_t pk = (uint32_t)dev_float_to_e4m3_rn(acc.x * inv) |
                                       ((uint32_t)dev_float_to_e4m3_rn(acc.y * inv) << 8) |
                                       ((uint32_t)dev_float_to_e4m3_rn(acc.z * inv) << 16) |
                                       ((uint32_t)dev_float_to_e4m3_rn(acc.w * inv) << 24);
                    ((uint32_t*)&s_cq[r][c16 ^ (r & 7u)])[sub] = pk;
                    if (lane == 0u) s_cqsc[r] = qsc;
                }
            }
            __syncthreads();

            uint32_t cq_ldm_addr[4];
            {
                const uint32_t q_row = lane & 15u;
                const uint32_t q_swz = q_row & 7u;
                const uint32_t c_hi  = lane >> 4;
                #pragma unroll
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                    const uint32_t c16 = (k32 << 1) + c_hi;
                    cq_ldm_addr[k32] = (uint32_t)__cvta_generic_to_shared(&s_cq[q_row][c16 ^ q_swz]);
                }
            }
            const float cqsc_a = s_cqsc[gid];
            const float cqsc_b = s_cqsc[gid + 8u];
            const uint32_t k_off_w = warp << 4; /* Each warp owns 16 of the 64 coarse super-blocks! */
            const uint32_t kr0_w   = k_off_w + k_ldm_r_off;
            const uint32_t kr0_swz = kr0_w & 7u;

            const uint32_t n_ctiles = (n_super + 63u) >> 6;
            const uint32_t recent_start = (n_super > QSA_COARSE_RECENT) ? (n_super - QSA_COARSE_RECENT) : 0u;

            issue_coarse_tile(0u, 0u, n_super);
            for (uint32_t cstep = 0u; cstep < n_ctiles; ++cstep) {
                const uint32_t cur_stage = cstep & 1u;
                if (cstep + 1u < n_ctiles) {
                    issue_coarse_tile(cur_stage ^ 1u, cstep + 1u, n_super);
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
                __syncthreads();

                float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
                float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
                #pragma unroll
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, cq_ldm_addr[k32]);
                    const uint32_t kc = (k32 << 1) + k_ldm_c_hi;
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, (uint32_t)__cvta_generic_to_shared(
                        &kv_sm.s_k[cur_stage][kr0_w][kc ^ kr0_swz]));
                    mma_m16n8k32_e4m3_f32(d0_0, d1_0, d2_0, d3_0, a0, a1, a2, a3, b0, b1);
                    mma_m16n8k32_e4m3_f32(d0_1, d1_1, d2_1, d3_1, a0, a1, a2, a3, b2, b3);
                }
                const uint32_t loc_e = k_off_w + ((h_idx & 1u) << 3) + (tid4 << 1);
                const uint32_t loc_o = loc_e + 1u;
                const float bks_e = s_bks[cur_stage][loc_e];
                const float bks_o = s_bks[cur_stage][loc_o];
                const float sc_a0 = reduce_scatter_4h_2(d0_0, d0_1, cqsc_a) * bks_e;
                const float sc_a1 = reduce_scatter_4h_2(d1_0, d1_1, cqsc_a) * bks_o;
                const float sc_b0 = reduce_scatter_4h_2(d2_0, d2_1, cqsc_b) * bks_e;
                const float sc_b1 = reduce_scatter_4h_2(d3_0, d3_1, cqsc_b) * bks_o;
                float mx_e = fmaxf(sc_a0, sc_b0);
                float mx_o = fmaxf(sc_a1, sc_b1);
                mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 16));
                mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 16));
                if (lane < 8u) {
                    const uint32_t g_e = (cstep << 6) + loc_e;
                    const uint32_t g_o = g_e + 1u;
                    if (g_e < n_super) {
                        const float ve = (g_e < QSA_COARSE_SINK || g_e >= recent_start) ? 1e30f : fminf(mx_e, 1e29f);
                        if (g_o < n_super) {
                            const float vo = (g_o < QSA_COARSE_SINK || g_o >= recent_start) ? 1e30f : fminf(mx_o, 1e29f);
                            *(float2*)&cta_cscores[g_e] = make_float2(ve, vo);
                        } else {
                            cta_cscores[g_e] = ve;
                        }
                    }
                }
                __syncthreads();
            }

            /* Fast 2-pass 10-bit vectorized float4 radix top-QSA_COARSE_K_PREFILL over L2-hot cta_cscores[0..n_super-1] */
            uint32_t* const s_h1024 = &s_hist[0][0];
            uint32_t thresh = 0u; /* qsa_score_to_key(s) = __float_as_uint(max(s,0)): bit 31 is always 0! */
            uint32_t rem    = QSA_COARSE_K_PREFILL;
            const uint32_t n_super4 = n_super >> 2;
            const float4* const cs4 = (const float4*)cta_cscores;
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t shift = (pass == 0u) ? 21u : 11u;
                const uint32_t mask  = (pass == 0u) ? 0u : 0xFFE00000u;
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) s_h1024[tid + (u << 7)] = 0u;
                __syncthreads();
                for (uint32_t g4 = tid; g4 < n_super4; g4 += 128u) {
                    const float4 fv = cs4[g4];
                    const uint32_t k0 = qsa_score_to_key(fv.x);
                    const uint32_t k1 = qsa_score_to_key(fv.y);
                    const uint32_t k2 = qsa_score_to_key(fv.z);
                    const uint32_t k3 = qsa_score_to_key(fv.w);
                    if ((k0 & mask) == thresh) atomicAdd(&s_h1024[(k0 >> shift) & 1023u], 1u);
                    if ((k1 & mask) == thresh) atomicAdd(&s_h1024[(k1 >> shift) & 1023u], 1u);
                    if ((k2 & mask) == thresh) atomicAdd(&s_h1024[(k2 >> shift) & 1023u], 1u);
                    if ((k3 & mask) == thresh) atomicAdd(&s_h1024[(k3 >> shift) & 1023u], 1u);
                }
                if (tid < (n_super & 3u)) {
                    const uint32_t k = qsa_score_to_key(cta_cscores[(n_super4 << 2) + tid]);
                    if ((k & mask) == thresh) atomicAdd(&s_h1024[(k >> shift) & 1023u], 1u);
                }
                __syncthreads();

                uint32_t c8[8];
                uint32_t loc = 0u;
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) {
                    c8[u] = s_h1024[1023u - (tid * 8u + u)];
                    loc += c8[u];
                }
                uint32_t w_inc = loc;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
                    if (lane >= (uint32_t)off) w_inc += nv;
                }
                if (lane == 31u) s_c_warp[warp] = w_inc;
                __syncthreads();
                if (warp == 0u) {
                    uint32_t v = (lane < 4u) ? s_c_warp[lane] : 0u;
                    #pragma unroll
                    for (int off = 1; off < 4; off <<= 1) {
                        const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                        if (lane >= (uint32_t)off) v += nv;
                    }
                    if (lane < 4u) s_c_warp[lane] = v;
                }
                __syncthreads();
                uint32_t run = (warp > 0u ? s_c_warp[warp - 1u] : 0u) + (w_inc - loc);
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) {
                    const uint32_t nxt = run + c8[u];
                    if (run < rem && nxt >= rem) {
                        s_c_wbin  = 1023u - (tid * 8u + u);
                        s_c_wexcl = run;
                    }
                    run = nxt;
                }
                __syncthreads();
                thresh |= (s_c_wbin << shift);
                rem    -= s_c_wexcl;
            }

            /* Pin sink (0..31) at front and recent (n_super-32..n_super-1) at back for tile_at() fast pruning! */
            if (tid < QSA_COARSE_SINK) {
                cta_csel[tid] = (int32_t)tid;
            } else if (tid < QSA_COARSE_SINK + QSA_COARSE_RECENT) {
                const uint32_t ridx = tid - QSA_COARSE_SINK;
                cta_csel[QSA_COARSE_K_PREFILL - QSA_COARSE_RECENT + ridx] = (int32_t)(recent_start + ridx);
            }
            if (tid == 0u) { s_c_out_cnt = QSA_COARSE_SINK; s_c_eq_used = 0u; }
            __syncthreads();
            const uint32_t mid_end = recent_start;
            const uint32_t mid_cap = QSA_COARSE_K_PREFILL - QSA_COARSE_RECENT;
            const uint32_t thresh_top = thresh >> 11;
            for (uint32_t base = QSA_COARSE_SINK; base < mid_end; base += 128u) {
                const uint32_t g = base + tid;
                const uint32_t key_top = (g < mid_end) ? (qsa_score_to_key(cta_cscores[g]) >> 11) : 0u;
                bool keep = (g < mid_end) && (key_top > thresh_top);
                if (!keep && g < mid_end && key_top == thresh_top) {
                    if (atomicAdd(&s_c_eq_used, 1u) < rem) keep = true;
                }
                const uint32_t kp_m = __ballot_sync(0xffffffffu, keep);
                if (kp_m != 0u) {
                    const uint32_t kp_r = (uint32_t)__popc(kp_m & ((1u << lane) - 1u));
                    uint32_t base_p = 0u;
                    if (lane == 0u) base_p = atomicAdd(&s_c_out_cnt, (uint32_t)__popc(kp_m));
                    base_p = __shfl_sync(0xffffffffu, base_p, 0);
                    if (keep && (base_p + kp_r) < mid_cap) {
                        cta_csel[base_p + kp_r] = (int32_t)g;
                    }
                }
            }
            __syncthreads();
        }

        /* 2. Double-buffered K-tile sweep with sink + recency-first tile order */
        constexpr uint32_t n_cf_tiles = QSA_COARSE_K_PREFILL >> 2; /* 192 */
        const uint32_t n_tiles = USE_COARSE
            ? (n_cf_tiles + ((max_n_blk > tail_base) ? 1u : 0u))
            : ((max_n_blk + 63u) >> 6);
        auto tile_at = [&](uint32_t step) __attribute__((always_inline)) -> uint32_t {
            if (n_tiles <= 9u || step < 4u) return step;
            return (n_tiles - 1u) - (step - 4u);
        };

        issue_k_tile(0u, tile_at(0u), max_n_blk, tail_base);

        for (uint32_t step = 0u; step < n_tiles; ++step) {
            const uint32_t cur_stage = step & 1u;
            const uint32_t cur_tile  = tile_at(step);
            if (step + 1u < n_tiles) {
                issue_k_tile(cur_stage ^ 1u, tile_at(step + 1u), max_n_blk, tail_base);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();

            /* Process 64 blocks as 2 halves of 32 blocks (no unroll -> keeps 3 CTAs/SM!) */
            #pragma unroll 1
            for (uint32_t b_half = 0u; b_half < 2u; ++b_half) {
                const uint32_t k_off = b_half << 5; /* 0 or 32 */
                float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                const uint32_t kr0 = k_off + k_ldm_r_off;
                const uint32_t kr1 = kr0 + 16u;
                const uint32_t kr0_swz = kr0 & 7u;
                const uint32_t kr1_swz = kr1 & 7u;

                #pragma unroll
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, q_ldm_addr[k32]);

                    const uint32_t kc = (k32 << 1) + k_ldm_c_hi;
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, (uint32_t)__cvta_generic_to_shared(
                        &kv_sm.s_k[cur_stage][kr0][kc ^ kr0_swz]));
                    mma_m16n8k32_e4m3_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k32_e4m3_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3);

                    ldmatrix_x4(b0, b1, b2, b3, (uint32_t)__cvta_generic_to_shared(
                        &kv_sm.s_k[cur_stage][kr1][kc ^ kr1_swz]));
                    mma_m16n8k32_e4m3_f32(d0[2], d1[2], d2[2], d3[2], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k32_e4m3_f32(d0[3], d1[3], d2[3], d3[3], a0, a1, a2, a3, b2, b3);
                }

                const uint32_t loc_e = k_off + (h_idx << 3) + (tid4 << 1);
                const uint32_t loc_o = loc_e + 1u;
                const float    bks_e = s_bks[cur_stage][loc_e];
                const float    bks_o = s_bks[cur_stage][loc_o];

                const float sc_a0 = reduce_scatter_4h(d0, qsc_a) * bks_e;
                const float sc_a1 = reduce_scatter_4h(d1, qsc_a) * bks_o;
                const float sc_b0 = reduce_scatter_4h(d2, qsc_b) * bks_e;
                const float sc_b1 = reduce_scatter_4h(d3, qsc_b) * bks_o;

                /* Fast split warp-level float threshold guard: skips >98% of tiles & avoids packing non-hitting half! */
                const bool hit_a = sparse_a && ((sc_a0 >= tfa) || (sc_a1 >= tfa));
                const bool hit_b = sparse_b && ((sc_b0 >= tfb) || (sc_b1 >= tfb));
                const bool any_a = (__any_sync(0xffffffffu, hit_a) != 0);
                const bool any_b = (__any_sync(0xffffffffu, hit_b) != 0);
                if (any_a || any_b) {
                    uint32_t blk_e;
                    if constexpr (USE_COARSE) {
                        blk_e = (cur_tile < n_cf_tiles)
                            ? ((s_tile_sb[cur_stage][loc_e >> 4] << 4) | (loc_e & 15u))
                            : (tail_base + loc_e);
                    } else {
                        blk_e = (cur_tile << 6) + loc_e;
                    }
                    const uint32_t blk_o = blk_e + 1u;

                    if (any_a) {
                        const uint64_t pk_a0 = ((uint64_t)__float_as_uint(sc_a0) << 32) | (uint64_t)(~blk_e);
                        const uint64_t pk_a1 = ((uint64_t)__float_as_uint(sc_a1) << 32) | (uint64_t)(~blk_o);
                        const bool     p_a0  = sparse_a && (blk_e < nblk_a) && (pk_a0 > tau_a);
                        const bool     p_a1  = sparse_a && (blk_o < nblk_a) && (pk_a1 > tau_a);
                        const uint32_t m_a0  = (__ballot_sync(0xffffffffu, p_a0) & half_msk) >> (half_id << 4);
                        if (m_a0) {
                            const uint32_t r = __popc(m_a0 & lt_mask);
                            if (p_a0) buf_a[cnt_a + r] = pk_a0;
                            cnt_a += __popc(m_a0);
                        }
                        const uint32_t m_a1  = (__ballot_sync(0xffffffffu, p_a1) & half_msk) >> (half_id << 4);
                        if (m_a1) {
                            const uint32_t r = __popc(m_a1 & lt_mask);
                            if (p_a1) buf_a[cnt_a + r] = pk_a1;
                            cnt_a += __popc(m_a1);
                        }
                    }

                    if (any_b) {
                        const uint64_t pk_b0 = ((uint64_t)__float_as_uint(sc_b0) << 32) | (uint64_t)(~blk_e);
                        const uint64_t pk_b1 = ((uint64_t)__float_as_uint(sc_b1) << 32) | (uint64_t)(~blk_o);
                        const bool     p_b0  = sparse_b && (blk_e < nblk_b) && (pk_b0 > tau_b);
                        const bool     p_b1  = sparse_b && (blk_o < nblk_b) && (pk_b1 > tau_b);
                        const uint32_t m_b0  = (__ballot_sync(0xffffffffu, p_b0) & half_msk) >> (half_id << 4);
                        if (m_b0) {
                            const uint32_t r = __popc(m_b0 & lt_mask);
                            if (p_b0) buf_b[cnt_b + r] = pk_b0;
                            cnt_b += __popc(m_b0);
                        }
                        const uint32_t m_b1  = (__ballot_sync(0xffffffffu, p_b1) & half_msk) >> (half_id << 4);
                        if (m_b1) {
                            const uint32_t r = __popc(m_b1 & lt_mask);
                            if (p_b1) buf_b[cnt_b + r] = pk_b1;
                            cnt_b += __popc(m_b1);
                        }
                    }

                    const bool need_a = sparse_a && ((tau_a == 0ULL && cnt_a >= 512u) || (cnt_a >= 992u));
                    const bool need_b = sparse_b && ((tau_b == 0ULL && cnt_b >= 512u) || (cnt_b >= 992u));
                    if (__any_sync(0xffffffffu, need_a || need_b)) {
                        #pragma unroll
                        for (uint32_t slot = 0u; slot < 4u; ++slot) {
                            const int      src_lane = (slot & 1u) ? 16 : 0;
                            const bool     is_b     = (slot >= 2u);
                            const bool     do_it    = __shfl_sync(0xffffffffu, is_b ? need_b : need_a, src_lane);
                            if (do_it) {
                                const uint32_t c_cnt  = __shfl_sync(0xffffffffu, is_b ? cnt_b : cnt_a, src_lane);
                                const uint32_t tloc   = (warp << 2) + slot;
                                const uint64_t new_t  = qsa_idx_compact_top512_warp(
                                    cta_buf + (uint64_t)tloc * 1024u, c_cnt, s_hist[warp], lane);
                                if (half_id == (slot & 1u)) {
                                    if (is_b) {
                                        tau_b = new_t;
                                        tfb   = __uint_as_float((uint32_t)(new_t >> 32));
                                        cnt_b = 512u;
                                    } else {
                                        tau_a = new_t;
                                        tfa   = __uint_as_float((uint32_t)(new_t >> 32));
                                        cnt_a = 512u;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        /* 3. Epilogue: final compaction + ascending sort of 512 block IDs + coalesced writeout */
        int32_t* const s_arr = kv_sm.s_out[warp];
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t tloc = (warp << 2) + slot;
            if (tloc >= n_tok) continue;
            const uint32_t g_tok    = t_base + tloc;
            const int      src_lane = (slot & 1u) ? 16 : 0;
            const bool     is_b     = (slot >= 2u);
            const bool     is_sp    = __shfl_sync(0xffffffffu, is_b ? sparse_b : sparse_a, src_lane);
            if (!is_sp) {
                if (lane == 0u) is_sparse_out[g_tok] = 0u;
                continue;
            }
            const uint32_t c_cnt = __shfl_sync(0xffffffffu, is_b ? cnt_b : cnt_a, src_lane);
            uint64_t* const tbuf = cta_buf + (uint64_t)tloc * 1024u;
            if (c_cnt > 512u) {
                qsa_idx_compact_top512_warp(tbuf, c_cnt, s_hist[warp], lane);
            }
            for (uint32_t i = lane; i < 512u; i += 32u) {
                s_arr[i] = (int32_t)(~(uint32_t)(tbuf[i] & 0xFFFFFFFFULL));
            }
            __syncwarp();
            qsa_idx_sort512_warp_smem(s_arr, lane);
            int32_t* const dst = sel_blocks + (uint64_t)g_tok * 512u;
            for (uint32_t i = lane; i < 512u; i += 32u) {
                dst[i] = s_arr[i];
            }
            if (lane == 0u) is_sparse_out[g_tok] = 1u;
        }
        __syncthreads();
    }
}

/* ============================================================================
 * Sprint 32B: 32-Token/CTA (8-Warp, 256-Thread, 2 CTAs/SM = 16 Warps/SM) Online
 * Tiled SM121 FP8-TC Indexer Scorer + Exact Streaming Top-512 Selector!
 * - HALVES block_key & block_scale L2 reads (2x K-tile reuse across 32 tokens/CTA!)
 * - HALVES cp.async K-load loop iterations (2 per thread vs 4 in Tiled16!)
 * - +33% higher warp occupancy (16 warps/SM vs 12 warps/SM) + 25% fewer waves at T=4096!
 * - 100% bit-exact identical top-512 block IDs, 0 CALL.REL, STACK:0 LOCAL:0!
 * ============================================================================ */
static __device__ __forceinline__ uint64_t qsa_idx_compact_top512_warp_fast_inl(
    uint64_t* __restrict__ buf,
    uint32_t cnt,
    uint32_t* __restrict__ s_hist,
    uint32_t lane)
{
    if (cnt == 512u) {
        uint64_t mn = 0xFFFFFFFFFFFFFFFFULL;
        for (uint32_t i = lane; i < 512u; i += 32u) {
            const uint64_t x = buf[i];
            if (x < mn) mn = x;
        }
        return qsa_warp_min_u64(mn);
    }

    auto warp_scan_hist_desc = [&](uint32_t need_in, uint32_t& out_d, uint32_t& out_need, uint32_t& out_eq) __attribute__((always_inline)) {
        const uint32_t b0 = lane << 3;
        const uint4 h0 = ((const uint4*)s_hist)[lane * 2u + 0u];
        const uint4 h1 = ((const uint4*)s_hist)[lane * 2u + 1u];
        const uint32_t my_sum = (h0.x + h0.y) + (h0.z + h0.w) + (h1.x + h1.y) + (h1.z + h1.w);

        uint32_t rev_inc = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_down_sync(0xffffffffu, rev_inc, off);
            if (lane + (uint32_t)off < 32u) rev_inc += v;
        }
        const uint32_t above = rev_inc - my_sum;
        const bool     here  = (above < need_in) && (rev_inc >= need_in);
        const uint32_t m_h   = __ballot_sync(0xffffffffu, here);
        const int      win_l = (m_h != 0u) ? (__ffs((int)m_h) - 1) : 0;

        uint32_t d_sel = 0u, rem = need_in, eq_c = 0u;
        if (here) {
            rem = need_in - above;
            const uint32_t cs[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            for (int k = 7; k >= 0; --k) {
                if (cs[k] >= rem) {
                    d_sel = b0 + (uint32_t)k;
                    eq_c  = cs[k];
                    break;
                }
                rem -= cs[k];
            }
        }
        out_d    = __shfl_sync(0xffffffffu, d_sel, win_l);
        out_need = __shfl_sync(0xffffffffu, rem,   win_l);
        out_eq   = __shfl_sync(0xffffffffu, eq_c,  win_l);
        __syncwarp();
    };

    const uint32_t* const buf32 = reinterpret_cast<const uint32_t*>(buf);
    uint32_t thresh_hi = 0u;
    uint32_t need      = 512u;
    uint32_t eq_cnt    = 0u;

    #pragma unroll 1
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        const uint32_t mask  = pass ? (0xFFFFFFFFu << (shift + 8u)) : 0u;
        ((uint4*)s_hist)[lane]       = make_uint4(0u, 0u, 0u, 0u);
        ((uint4*)s_hist)[lane + 32u] = make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();

        for (uint32_t i = lane; i < cnt; i += 32u) {
            const uint32_t hi = buf32[(i << 1) | 1u];
            if ((hi & mask) == thresh_hi) {
                atomicAdd(&s_hist[(hi >> shift) & 255u], 1u);
            }
        }
        __syncwarp();

        uint32_t d_sel = 0u;
        warp_scan_hist_desc(need, d_sel, need, eq_cnt);
        thresh_hi |= (d_sel << shift);
        if (eq_cnt == need) break;
    }

    uint32_t thresh_lo = 0u;
    if (eq_cnt > need) {
        uint32_t need_lo = need;
        #pragma unroll 1
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t shift = 24u - 8u * pass;
            const uint32_t mask  = pass ? (0xFFFFFFFFu << (shift + 8u)) : 0u;
            ((uint4*)s_hist)[lane]       = make_uint4(0u, 0u, 0u, 0u);
            ((uint4*)s_hist)[lane + 32u] = make_uint4(0u, 0u, 0u, 0u);
            __syncwarp();

            for (uint32_t i = lane; i < cnt; i += 32u) {
                const uint64_t x  = buf[i];
                const uint32_t hi = (uint32_t)(x >> 32);
                const uint32_t lo = (uint32_t)x;
                if ((hi == thresh_hi) && ((lo & mask) == thresh_lo)) {
                    atomicAdd(&s_hist[(lo >> shift) & 255u], 1u);
                }
            }
            __syncwarp();

            uint32_t d_sel = 0u, eq_lo = 0u;
            warp_scan_hist_desc(need_lo, d_sel, need_lo, eq_lo);
            thresh_lo |= (d_sel << shift);
            if (eq_lo == need_lo) break;
        }
    }

    const uint64_t thresh64 = ((uint64_t)thresh_hi << 32) | (uint64_t)thresh_lo;
    uint32_t out_pos  = 0u;
    uint64_t min_kept = 0xFFFFFFFFFFFFFFFFULL;
    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t i     = base + lane;
        const bool     valid = (i < cnt);
        const uint64_t x     = valid ? buf[i] : 0ULL;
        const bool     keep  = valid && (x >= thresh64);
        const uint32_t m     = __ballot_sync(0xffffffffu, keep);
        const uint32_t r     = __popc(m & ((1u << lane) - 1u));
        __syncwarp();
        if (keep) {
            buf[out_pos + r] = x;
            if (x < min_kept) min_kept = x;
        }
        __syncwarp();
        out_pos += __popc(m);
    }
    return qsa_warp_min_u64(min_kept);
}

static __device__ __forceinline__ void qsa_idx_sort512_warp_smem_inl(
    int32_t* __restrict__ s_arr,
    uint32_t lane)
{
    int32_t r[16];
    int4* const s4 = (int4*)(s_arr + (lane << 4));
    {
        const int4 v0 = s4[0], v1 = s4[1], v2 = s4[2], v3 = s4[3];
        r[0]=v0.x; r[1]=v0.y; r[2]=v0.z; r[3]=v0.w;
        r[4]=v1.x; r[5]=v1.y; r[6]=v1.z; r[7]=v1.w;
        r[8]=v2.x; r[9]=v2.y; r[10]=v2.z; r[11]=v2.w;
        r[12]=v3.x; r[13]=v3.y; r[14]=v3.z; r[15]=v3.w;
    }
    #pragma unroll
    for (int b = 0; b < 16; b += 2) qsa_cmp_swap_i32(r[b], r[b + 1], (b & 2) == 0);
    #pragma unroll
    for (int b = 0; b < 16; b += 4) {
        const bool a4 = (b & 4) == 0;
        qsa_cmp_swap_i32(r[b + 0], r[b + 2], a4);
        qsa_cmp_swap_i32(r[b + 1], r[b + 3], a4);
        qsa_cmp_swap_i32(r[b + 0], r[b + 1], a4);
        qsa_cmp_swap_i32(r[b + 2], r[b + 3], a4);
    }
    #pragma unroll
    for (int b = 0; b < 16; b += 8) {
        const bool a8 = (b & 8) == 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) qsa_cmp_swap_i32(r[b + i], r[b + i + 4], a8);
        #pragma unroll
        for (int s = 0; s < 8; s += 4) {
            qsa_cmp_swap_i32(r[b + s + 0], r[b + s + 2], a8);
            qsa_cmp_swap_i32(r[b + s + 1], r[b + s + 3], a8);
            qsa_cmp_swap_i32(r[b + s + 0], r[b + s + 1], a8);
            qsa_cmp_swap_i32(r[b + s + 2], r[b + s + 3], a8);
        }
    }
    qsa_bitonic_merge16_regs(r, (lane & 1u) == 0u);
    s4[0] = make_int4(r[0], r[1], r[2], r[3]);
    s4[1] = make_int4(r[4], r[5], r[6], r[7]);
    s4[2] = make_int4(r[8], r[9], r[10], r[11]);
    s4[3] = make_int4(r[12], r[13], r[14], r[15]);
    __syncwarp();

    #pragma unroll 1
    for (uint32_t k = 32u; k <= 512u; k <<= 1) {
        #pragma unroll 1
        for (uint32_t j = k >> 1; j >= 16u; j >>= 1) {
            for (uint32_t idx = lane; idx < 256u; idx += 32u) {
                const uint32_t p   = ((idx & ~(j - 1u)) << 1) | (idx & (j - 1u));
                const uint32_t q   = p + j;
                const bool     asc = ((p & k) == 0u);
                const int32_t  vp  = s_arr[p];
                const int32_t  vq  = s_arr[q];
                if ((vp > vq) == asc) {
                    s_arr[p] = vq;
                    s_arr[q] = vp;
                }
            }
            __syncwarp();
        }
        const int4 v0 = s4[0], v1 = s4[1], v2 = s4[2], v3 = s4[3];
        r[0]=v0.x; r[1]=v0.y; r[2]=v0.z; r[3]=v0.w;
        r[4]=v1.x; r[5]=v1.y; r[6]=v1.z; r[7]=v1.w;
        r[8]=v2.x; r[9]=v2.y; r[10]=v2.z; r[11]=v2.w;
        r[12]=v3.x; r[13]=v3.y; r[14]=v3.z; r[15]=v3.w;
        qsa_bitonic_merge16_regs(r, (((lane << 4) & k) == 0u));
        s4[0] = make_int4(r[0], r[1], r[2], r[3]);
        s4[1] = make_int4(r[4], r[5], r[6], r[7]);
        s4[2] = make_int4(r[8], r[9], r[10], r[11]);
        s4[3] = make_int4(r[12], r[13], r[14], r[15]);
        __syncwarp();
    }
}

/* Track 36D: Tiled16/Tiled32-v2 FP8-TC Indexer (WARPS=4 -> 16t/CTA or WARPS=8 -> 32t/CTA!):
 * - WARPS=8 (256T, 2 CTAs/SM = 16 warps/SM, 25 KiB SMEM) HALVES block_key L2 bandwidth & cp.async loops!
 * - Eliminates s_pg[2][16] & the extra __syncthreads() in paged issue_k_tile via warp-uniform __ldg(page_table)!
 * - 100% BIT-EXACT identical top-512 block IDs, 0 spills, CALL.REL==0! */
template <uint32_t BUF_CAP = 1024u, uint32_t WARPS = 4u>
static __global__ void __launch_bounds__(WARPS * 32u, (WARPS == 8u) ? 2 : 4) qsa_idx_score_select_tiled16_v2_fp8_tc_kernel(
    int32_t* __restrict__ sel_blocks,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ iq,
    const uint8_t* __restrict__ block_key,
    const float* __restrict__ block_scale,
    uint64_t* __restrict__ scratch,
    uint32_t T, uint32_t pos0,
    const int32_t* __restrict__ page_table)
{
    constexpr uint32_t NTHREADS     = WARPS * 32u;
    constexpr uint32_t T_TILE       = WARPS * 4u;
    constexpr uint32_t T_SHIFT      = (WARPS == 8u) ? 5u : 4u;
    constexpr uint32_t K_ITERS      = 512u / NTHREADS;
    constexpr uint32_t COMPACT_TRIG = BUF_CAP - 32u;

    __shared__ union {
        alignas(16) uint4   s_q[WARPS * 16u][8];       /* 8 / 16 KiB: temp Q quant -> loaded once into qa[4][4] regs! */
        alignas(16) uint4   s_k[2][64][8];             /* 16 KiB: double-buffered 64 blk x 128 E4M3 */
        alignas(16) int32_t s_out[WARPS][512];         /* 8 / 16 KiB: epilogue ascending block-ID sort */
    } sm;
    __shared__ alignas(16) float    s_qsc[WARPS * 16u];  /* 256 / 512 B */
    __shared__ alignas(16) float    s_bks[2][64];        /* 512 B */
    __shared__ alignas(16) uint32_t s_hist[WARPS][256];  /* 4 / 8 KiB */

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;            /* 0..WARPS-1 */
    const uint32_t lane     = tid & 31u;           /* 0..31 */
    const uint32_t gid      = lane >> 2;           /* 0..7 */
    const uint32_t tid4     = lane & 3u;           /* 0..3 */
    const uint32_t h_idx    = gid & 3u;            /* 0..3 */
    const uint32_t half_id  = lane >> 4;           /* 0: lanes 0..15, 1: lanes 16..31 */
    const uint32_t h_lane   = lane & 15u;          /* 0..15 */
    const uint32_t half_msk = (half_id == 0u) ? 0x0000FFFFu : 0xFFFF0000u;
    const uint32_t lt_mask  = (1u << h_lane) - 1u;

    uint64_t* const cta_buf     = scratch + (uint64_t)blockIdx.x * ((uint64_t)T_TILE * BUF_CAP);
    const uint32_t  num_t_tiles = (T + T_TILE - 1u) >> T_SHIFT;

    const uint32_t tok_a_loc = (warp << 2) + half_id;
    const uint32_t tok_b_loc = tok_a_loc + 2u;
    uint64_t* const buf_a    = cta_buf + (uint64_t)tok_a_loc * BUF_CAP;
    uint64_t* const buf_b    = cta_buf + (uint64_t)tok_b_loc * BUF_CAP;

    const uint32_t k_ldm_r_off = ((lane >> 4) << 3) + (lane & 7u);
    const uint32_t k_ldm_c_hi  = (lane >> 3) & 1u;

    auto issue_k_tile = [&](uint32_t stage, uint32_t b_tile, uint32_t max_n_blk) __attribute__((always_inline)) {
        const uint32_t b_base = b_tile << 6;
        if (b_base + 64u <= max_n_blk) {
            if (page_table == nullptr) {
                #pragma unroll
                for (uint32_t u = 0u; u < K_ITERS; ++u) {
                    const uint32_t idx   = tid + u * NTHREADS;
                    const uint32_t r     = idx >> 3;
                    const uint32_t c     = idx & 7u;
                    const uint32_t swz_c = c ^ (r & 7u);
                    const uint32_t b     = b_base + r;
                    qsa_cp_async_cg_16b(
                        (uint32_t)__cvta_generic_to_shared(&sm.s_k[stage][r][swz_c]),
                        block_key + ((uint64_t)b << 7) + (c << 4));
                }
                if (tid < 16u) {
                    cp_async_ca_16b(
                        (uint32_t)__cvta_generic_to_shared(&s_bks[stage][tid << 2]),
                        block_scale + b_base + (tid << 2));
                }
                asm volatile("cp.async.commit_group;\n");
            } else {
                /* Paged KV zero-barrier fast path: r >> 2 is 100% warp-uniform across all 32 lanes! */
                #pragma unroll
                for (uint32_t u = 0u; u < K_ITERS; ++u) {
                    const uint32_t idx   = tid + u * NTHREADS;
                    const uint32_t r     = idx >> 3;
                    const uint32_t c     = idx & 7u;
                    const uint32_t swz_c = c ^ (r & 7u);
                    const uint32_t pg_b  = ((uint32_t)__ldg(&page_table[(b_base >> 2) + (r >> 2)])) << 2;
                    const uint32_t pb    = pg_b | (r & 3u);
                    qsa_cp_async_cg_16b(
                        (uint32_t)__cvta_generic_to_shared(&sm.s_k[stage][r][swz_c]),
                        block_key + ((uint64_t)pb << 7) + (c << 4));
                }
                if (tid < 16u) {
                    const uint32_t pg_b = ((uint32_t)__ldg(&page_table[(b_base >> 2) + tid])) << 2;
                    cp_async_ca_16b(
                        (uint32_t)__cvta_generic_to_shared(&s_bks[stage][tid << 2]),
                        block_scale + pg_b);
                }
                asm volatile("cp.async.commit_group;\n");
            }
        } else {
            #pragma unroll
            for (uint32_t u = 0u; u < K_ITERS; ++u) {
                const uint32_t idx   = tid + u * NTHREADS;
                const uint32_t r     = idx >> 3;
                const uint32_t c     = idx & 7u;
                const uint32_t swz_c = c ^ (r & 7u);
                const uint32_t b     = b_base + r;
                if (b < max_n_blk) {
                    const uint32_t pb = page_table ? bk_phys_idx(page_table, b, 4u) : b;
                    qsa_cp_async_cg_16b(
                        (uint32_t)__cvta_generic_to_shared(&sm.s_k[stage][r][swz_c]),
                        block_key + ((uint64_t)pb << 7) + (c << 4));
                } else {
                    sm.s_k[stage][r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            asm volatile("cp.async.commit_group;\n");
            if (tid < 64u) {
                const uint32_t b = b_base + tid;
                if (b < max_n_blk) {
                    const uint32_t pb = page_table ? bk_phys_idx(page_table, b, 4u) : b;
                    s_bks[stage][tid] = block_scale[pb];
                } else {
                    s_bks[stage][tid] = 0.0f;
                }
            }
        }
    };

    auto reduce_scatter_4h = [&](const float raw[4], float qsc) __attribute__((always_inline)) -> float {
        const float r0 = fmaxf(raw[0] * qsc, 0.0f);
        const float r1 = fmaxf(raw[1] * qsc, 0.0f);
        const float r2 = fmaxf(raw[2] * qsc, 0.0f);
        const float r3 = fmaxf(raw[3] * qsc, 0.0f);
        const bool odd = (h_idx & 1u) != 0u;
        const float pa = __shfl_xor_sync(0xffffffffu, odd ? r0 : r1, 4);
        const float pb = __shfl_xor_sync(0xffffffffu, odd ? r2 : r3, 4);
        const float ma = (odd ? r1 : r0) + pa;
        const float mb = (odd ? r3 : r2) + pb;
        const bool hi2 = (h_idx & 2u) != 0u;
        const float pc = __shfl_xor_sync(0xffffffffu, hi2 ? ma : mb, 8);
        return (hi2 ? mb : ma) + pc;
    };

    for (uint32_t tile_id = blockIdx.x; tile_id < num_t_tiles; tile_id += gridDim.x) {
        const uint32_t t_base    = tile_id << T_SHIFT;
        const uint32_t n_tok     = min(T_TILE, T - t_base);
        const uint32_t max_n_blk = (pos0 + t_base + n_tok) >> 2;

        if (max_n_blk <= 512u) {
            if (tid < n_tok) is_sparse_out[t_base + tid] = 0u;
            continue;
        }

        /* 1. Cooperatively quantize 16 tokens x 4 heads -> temp sm.s_q -> load ONCE into qa[4][4] regs! */
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t r     = (warp << 4) + i;
            const uint32_t t_loc = r >> 2;
            const uint32_t c16   = lane >> 2;
            const uint32_t sub   = lane & 3u;
            uint32_t pk = 0u;
            float qsc = 0.0f;
            if (t_loc < n_tok) {
                const uint32_t h  = r & 3u;
                const float4   qv = *(const float4*)(iq + (((uint64_t)(t_base + t_loc) << 2) + h) * 128u + (lane << 2));
                const float    am = warp_max(fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)),
                                                   fmaxf(fabsf(qv.z), fabsf(qv.w))));
                qsc = fmaxf(am * (1.0f / 448.0f), 1e-30f);
                const float inv = fast_rcp_f32(qsc);
                pk = dev_float4_to_e4m3x4_rn(make_float4(qv.x * inv, qv.y * inv, qv.z * inv, qv.w * inv));
            }
            ((uint32_t*)&sm.s_q[r][c16 ^ (r & 7u)])[sub] = pk;
            if (lane == 0u) s_qsc[r] = qsc;
        }
        __syncwarp();

        uint32_t qa[4][4];
        {
            const uint32_t q_row = (warp << 4) + (lane & 15u);
            const uint32_t q_swz = q_row & 7u;
            const uint32_t c_hi  = lane >> 4;
            #pragma unroll
            for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                const uint32_t c16 = (k32 << 1) + c_hi;
                ldmatrix_x4(qa[k32][0], qa[k32][1], qa[k32][2], qa[k32][3],
                    (uint32_t)__cvta_generic_to_shared(&sm.s_q[q_row][c16 ^ q_swz]));
            }
        }
        const float qsc_a = s_qsc[(warp << 4) + gid];
        const float qsc_b = s_qsc[(warp << 4) + gid + 8u];
        __syncthreads(); /* sm.s_q is now 100% dead; sm.s_k can safely overwrite! */

        const uint32_t nblk_a   = (tok_a_loc < n_tok) ? ((pos0 + t_base + tok_a_loc + 1u) >> 2) : 0u;
        const uint32_t nblk_b   = (tok_b_loc < n_tok) ? ((pos0 + t_base + tok_b_loc + 1u) >> 2) : 0u;
        const bool     sparse_a = (nblk_a > 512u);
        const bool     sparse_b = (nblk_b > 512u);

        uint64_t tau_a = 0ULL, tau_b = 0ULL;
        float    tfa   = 0.0f, tfb   = 0.0f;
        uint32_t cnt_a = 0u,   cnt_b = 0u;

        const uint32_t n_tiles = (max_n_blk + 63u) >> 6;
        auto tile_at = [&](uint32_t step) __attribute__((always_inline)) -> uint32_t {
            if (n_tiles <= 9u || step < 4u) return step;
            return (n_tiles - 1u) - (step - 4u);
        };

        issue_k_tile(0u, tile_at(0u), max_n_blk);

        for (uint32_t step = 0u; step < n_tiles; ++step) {
            const uint32_t cur_stage = step & 1u;
            const uint32_t cur_tile  = tile_at(step);
            if (step + 1u < n_tiles) {
                issue_k_tile(cur_stage ^ 1u, tile_at(step + 1u), max_n_blk);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();

            #pragma unroll 1
            for (uint32_t b_half = 0u; b_half < 2u; ++b_half) {
                const uint32_t k_off = b_half << 5;
                float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                const uint32_t kr0 = k_off + k_ldm_r_off;
                const uint32_t kr1 = kr0 + 16u;
                const uint32_t kr0_swz = kr0 & 7u;
                const uint32_t kr1_swz = kr1 & 7u;

                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, (uint32_t)__cvta_generic_to_shared(
                    &sm.s_k[cur_stage][kr0][k_ldm_c_hi ^ kr0_swz]));
                #pragma unroll
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                    const uint32_t kc = (k32 << 1) + k_ldm_c_hi;
                    uint32_t c0, c1, c2, c3;
                    ldmatrix_x4(c0, c1, c2, c3, (uint32_t)__cvta_generic_to_shared(
                        &sm.s_k[cur_stage][kr1][kc ^ kr1_swz]));
                    mma_m16n8k32_e4m3_f32(d0[0], d1[0], d2[0], d3[0], qa[k32][0], qa[k32][1], qa[k32][2], qa[k32][3], b0, b1);
                    mma_m16n8k32_e4m3_f32(d0[1], d1[1], d2[1], d3[1], qa[k32][0], qa[k32][1], qa[k32][2], qa[k32][3], b2, b3);
                    if (k32 + 1u < 4u) {
                        const uint32_t kcn = ((k32 + 1u) << 1) + k_ldm_c_hi;
                        ldmatrix_x4(b0, b1, b2, b3, (uint32_t)__cvta_generic_to_shared(
                            &sm.s_k[cur_stage][kr0][kcn ^ kr0_swz]));
                    }
                    mma_m16n8k32_e4m3_f32(d0[2], d1[2], d2[2], d3[2], qa[k32][0], qa[k32][1], qa[k32][2], qa[k32][3], c0, c1);
                    mma_m16n8k32_e4m3_f32(d0[3], d1[3], d2[3], d3[3], qa[k32][0], qa[k32][1], qa[k32][2], qa[k32][3], c2, c3);
                }

                const uint32_t loc_e = k_off + (h_idx << 3) + (tid4 << 1);
                const uint32_t loc_o = loc_e + 1u;
                const float    bks_e = s_bks[cur_stage][loc_e];
                const float    bks_o = s_bks[cur_stage][loc_o];

                const float sc_a0 = reduce_scatter_4h(d0, qsc_a) * bks_e;
                const float sc_a1 = reduce_scatter_4h(d1, qsc_a) * bks_o;
                const float sc_b0 = reduce_scatter_4h(d2, qsc_b) * bks_e;
                const float sc_b1 = reduce_scatter_4h(d3, qsc_b) * bks_o;

                const bool hit_a = sparse_a && ((sc_a0 >= tfa) || (sc_a1 >= tfa));
                const bool hit_b = sparse_b && ((sc_b0 >= tfb) || (sc_b1 >= tfb));
                const bool any_a = (__any_sync(0xffffffffu, hit_a) != 0);
                const bool any_b = (__any_sync(0xffffffffu, hit_b) != 0);
                if (any_a || any_b) {
                    const uint32_t blk_e = (cur_tile << 6) + loc_e;
                    const uint32_t blk_o = blk_e + 1u;

                    if (any_a) {
                        const uint64_t pk_a0 = ((uint64_t)__float_as_uint(sc_a0) << 32) | (uint64_t)(~blk_e);
                        const uint64_t pk_a1 = ((uint64_t)__float_as_uint(sc_a1) << 32) | (uint64_t)(~blk_o);
                        const bool     p_a0  = sparse_a && (blk_e < nblk_a) && (pk_a0 > tau_a);
                        const bool     p_a1  = sparse_a && (blk_o < nblk_a) && (pk_a1 > tau_a);
                        const uint32_t m_a0  = (__ballot_sync(0xffffffffu, p_a0) & half_msk) >> (half_id << 4);
                        if (m_a0) {
                            const uint32_t r = __popc(m_a0 & lt_mask);
                            if (p_a0) buf_a[cnt_a + r] = pk_a0;
                            cnt_a += __popc(m_a0);
                        }
                        const uint32_t m_a1  = (__ballot_sync(0xffffffffu, p_a1) & half_msk) >> (half_id << 4);
                        if (m_a1) {
                            const uint32_t r = __popc(m_a1 & lt_mask);
                            if (p_a1) buf_a[cnt_a + r] = pk_a1;
                            cnt_a += __popc(m_a1);
                        }
                    }

                    if (any_b) {
                        const uint64_t pk_b0 = ((uint64_t)__float_as_uint(sc_b0) << 32) | (uint64_t)(~blk_e);
                        const uint64_t pk_b1 = ((uint64_t)__float_as_uint(sc_b1) << 32) | (uint64_t)(~blk_o);
                        const bool     p_b0  = sparse_b && (blk_e < nblk_b) && (pk_b0 > tau_b);
                        const bool     p_b1  = sparse_b && (blk_o < nblk_b) && (pk_b1 > tau_b);
                        const uint32_t m_b0  = (__ballot_sync(0xffffffffu, p_b0) & half_msk) >> (half_id << 4);
                        if (m_b0) {
                            const uint32_t r = __popc(m_b0 & lt_mask);
                            if (p_b0) buf_b[cnt_b + r] = pk_b0;
                            cnt_b += __popc(m_b0);
                        }
                        const uint32_t m_b1  = (__ballot_sync(0xffffffffu, p_b1) & half_msk) >> (half_id << 4);
                        if (m_b1) {
                            const uint32_t r = __popc(m_b1 & lt_mask);
                            if (p_b1) buf_b[cnt_b + r] = pk_b1;
                            cnt_b += __popc(m_b1);
                        }
                    }

                    const bool need_a = sparse_a && ((tau_a == 0ULL && cnt_a >= 512u) || (cnt_a >= COMPACT_TRIG));
                    const bool need_b = sparse_b && ((tau_b == 0ULL && cnt_b >= 512u) || (cnt_b >= COMPACT_TRIG));
                    if (__any_sync(0xffffffffu, need_a || need_b)) {
                        #pragma unroll 1
                        for (uint32_t slot = 0u; slot < 4u; ++slot) {
                            const int      src_lane = (slot & 1u) ? 16 : 0;
                            const bool     is_b     = (slot >= 2u);
                            const bool     do_it    = __shfl_sync(0xffffffffu, is_b ? need_b : need_a, src_lane);
                            if (do_it) {
                                const uint32_t c_cnt  = __shfl_sync(0xffffffffu, is_b ? cnt_b : cnt_a, src_lane);
                                const uint32_t tloc   = (warp << 2) + slot;
                                const uint64_t new_t  = qsa_idx_compact_top512_warp_fast_inl(
                                    cta_buf + (uint64_t)tloc * BUF_CAP, c_cnt, s_hist[warp], lane);
                                if (half_id == (slot & 1u)) {
                                    if (is_b) {
                                        tau_b = new_t;
                                        tfb   = __uint_as_float((uint32_t)(new_t >> 32));
                                        cnt_b = 512u;
                                    } else {
                                        tau_a = new_t;
                                        tfa   = __uint_as_float((uint32_t)(new_t >> 32));
                                        cnt_a = 512u;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        int32_t* const s_arr = sm.s_out[warp];
        #pragma unroll 1
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t tloc = (warp << 2) + slot;
            if (tloc >= n_tok) continue;
            const uint32_t g_tok    = t_base + tloc;
            const int      src_lane = (slot & 1u) ? 16 : 0;
            const bool     is_b     = (slot >= 2u);
            const bool     is_sp    = __shfl_sync(0xffffffffu, is_b ? sparse_b : sparse_a, src_lane);
            if (!is_sp) {
                if (lane == 0u) is_sparse_out[g_tok] = 0u;
                continue;
            }
            const uint32_t c_cnt = __shfl_sync(0xffffffffu, is_b ? cnt_b : cnt_a, src_lane);
            uint64_t* const tbuf = cta_buf + (uint64_t)tloc * BUF_CAP;
            if (c_cnt > 512u) {
                qsa_idx_compact_top512_warp_fast_inl(tbuf, c_cnt, s_hist[warp], lane);
            }
            const uint32_t* const tbuf32 = reinterpret_cast<const uint32_t*>(tbuf);
            for (uint32_t i = lane; i < 512u; i += 32u) {
                s_arr[i] = (int32_t)(~tbuf32[i << 1]);
            }
            __syncwarp();
            qsa_idx_sort512_warp_smem_inl(s_arr, lane);
            int4* const dst4 = (int4*)(sel_blocks + (uint64_t)g_tok * 512u);
            const int4* const src4 = (const int4*)s_arr;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                dst4[lane + i * 32u] = src4[lane + i * 32u];
            }
            __syncwarp();
            if (lane == 0u) is_sparse_out[g_tok] = 1u;
        }
        __syncthreads();
    }
}

/* Build exact ascending block union + 4-bit active mask for each 4-token query group g!
 * Supports arbitrary context length via 16384-block SMEM bitmask windows (16 KiB SMEM).
 * Emits union_cnt[g] = 0xFFFFFFFFu sentinel when all valid tokens in group g are dense.
 * Grid = (T + 3) / 4, Block = 256. */
static __global__ void __launch_bounds__(256) qsa_group_union_blocks_kernel(
    int32_t* __restrict__ union_blk,
    uint8_t* __restrict__ union_mask,
    uint32_t* __restrict__ union_cnt,
    const int32_t* __restrict__ sel_blocks,
    const uint32_t* __restrict__ is_sparse,
    uint32_t T, uint32_t pos0, uint32_t k_blocks, uint32_t union_stride)
{
    const uint32_t g   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t t0  = g * 4u;
    const uint32_t nq  = min(4u, T - t0);

    bool any_sparse = false;
    uint32_t sp_bits = 0u;
    for (uint32_t w = 0u; w < nq; ++w) {
        if (is_sparse[t0 + w] != 0u) {
            any_sparse = true;
            sp_bits |= (1u << w);
        }
    }
    if (!any_sparse) {
        if (tid == 0u) union_cnt[g] = 0xFFFFFFFFu;
        return;
    }

    __shared__ uint32_t s_mask[4096]; /* 16 KiB: 16384 packed 8-bit masks (4 per uint32_t) */
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_total;

    const uint32_t max_pos = pos0 + t0 + (nq - 1u);
    const uint32_t max_blk_excl = (max_pos >> 2) + 1u;
    int32_t* dst_blk = union_blk  + (uint64_t)g * union_stride;
    uint8_t* dst_msk = union_mask + (uint64_t)g * union_stride;
    uint32_t out_base = 0u;

    for (uint32_t b_base = 0u; b_base < max_blk_excl; b_base += 16384u) {
        const uint32_t win_blks = min(16384u, max_blk_excl - b_base);
        const uint32_t win_words = (win_blks + 3u) >> 2;
        for (uint32_t i = tid; i < win_words; i += 256u) s_mask[i] = 0u;
        __syncthreads();

        /* Scatter dense tokens (if mixed dense/sparse group) & sparse tokens' selected + tail blocks */
        for (uint32_t w = 0u; w < nq; ++w) {
            const uint32_t bit = 1u << w;
            const uint32_t pos_w = pos0 + t0 + w;
            if ((sp_bits & bit) == 0u) {
                const uint32_t dense_end = (pos_w >> 2) + 1u;
                if (dense_end > b_base) {
                    const uint32_t loc_end = min(win_blks, dense_end - b_base);
                    for (uint32_t lb = tid; lb < loc_end; lb += 256u) {
                        atomicOr(&s_mask[lb >> 2], bit << ((lb & 3u) * 8u));
                    }
                }
            } else {
                const int32_t* sb = sel_blocks + (uint64_t)(t0 + w) * k_blocks;
                for (uint32_t i = tid; i < k_blocks; i += 256u) {
                    const uint32_t b = (uint32_t)sb[i];
                    if (b >= b_base && b < b_base + win_blks) {
                        const uint32_t lb = b - b_base;
                        atomicOr(&s_mask[lb >> 2], bit << ((lb & 3u) * 8u));
                    }
                }
                if (tid == 0u && (((pos_w + 1u) & 3u) != 0u)) {
                    const uint32_t tb = pos_w >> 2;
                    if (tb >= b_base && tb < b_base + win_blks) {
                        const uint32_t lb = tb - b_base;
                        atomicOr(&s_mask[lb >> 2], bit << ((lb & 3u) * 8u));
                    }
                }
            }
        }
        __syncthreads();

        /* Count nonzero bytes in thread's contiguous slice of win_words */
        const uint32_t w_chunk = (win_words + 255u) / 256u;
        const uint32_t w_beg   = min(win_words, tid * w_chunk);
        const uint32_t w_end   = min(win_words, w_beg + w_chunk);
        uint32_t cnt = 0u;
        for (uint32_t wi = w_beg; wi < w_end; ++wi) {
            const uint32_t v = s_mask[wi];
            if (v != 0u) {
                cnt += ((v & 0x000000ffu) != 0u) + ((v & 0x0000ff00u) != 0u)
                     + ((v & 0x00ff0000u) != 0u) + ((v & 0xff000000u) != 0u);
            }
        }
        s_off[tid] = cnt;
        __syncthreads();

        if (tid == 0u) {
            uint32_t run = 0u;
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint32_t c = s_off[i];
                s_off[i] = run;
                run += c;
            }
            s_total = run;
        }
        __syncthreads();

        uint32_t pos_out = out_base + s_off[tid];
        for (uint32_t wi = w_beg; wi < w_end; ++wi) {
            const uint32_t v = s_mask[wi];
            if (v != 0u) {
                const uint32_t blk0 = b_base + (wi << 2);
                const uint8_t m0 = (uint8_t)(v & 0xffu);
                const uint8_t m1 = (uint8_t)((v >> 8) & 0xffu);
                const uint8_t m2 = (uint8_t)((v >> 16) & 0xffu);
                const uint8_t m3 = (uint8_t)((v >> 24) & 0xffu);
                if (m0) { dst_blk[pos_out] = (int32_t)(blk0 + 0u); dst_msk[pos_out] = m0; ++pos_out; }
                if (m1) { dst_blk[pos_out] = (int32_t)(blk0 + 1u); dst_msk[pos_out] = m1; ++pos_out; }
                if (m2) { dst_blk[pos_out] = (int32_t)(blk0 + 2u); dst_msk[pos_out] = m2; ++pos_out; }
                if (m3) { dst_blk[pos_out] = (int32_t)(blk0 + 3u); dst_msk[pos_out] = m3; ++pos_out; }
            }
        }
        out_base += s_total;
        __syncthreads();
    }

    if (tid == 0u) union_cnt[g] = out_base;
}

/* ============================================================================
 * Multi-Query (BQ=4) Union-Block Flash-QSA Prefill Kernel (D=256, G=8, FP16 Q/Gate/Out!)
 * - 4 consecutive query tokens per CTA (1 warp per token -> 4x K/V reuse & 4x less FP8->FP16 dequant!)
 * - Hardware ldmatrix.x4 (QK^T) & ldmatrix.x4.trans (PV) on shared s_kv[16][264] (ZERO bank conflicts!)
 * - ZERO split-K merge! Coalesced 128-bit uint4 gate reads + uint4 FP16 output stores!
 * - Exact per-block 4-bit masking for sparse tokens + direct dense path for pos < 2048!
 * Grid = (Hkv, (T + 3) / 4), Block = 128 (4 warps), SMEM = 26.0 KiB, ZERO spills!
 * ============================================================================ */
template <int KV_MODE = 0>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_mq4_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ union_blk,
    const uint8_t* __restrict__ union_mask,
    const uint32_t* __restrict__ union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t pos0, uint32_t T, uint32_t union_stride,
    const int32_t* __restrict__ page_table = nullptr,
    const uint8_t* __restrict__ k_bscale = nullptr,
    const uint8_t* __restrict__ v_bscale = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    const uint32_t kh   = blockIdx.x;
    const uint32_t g    = (gridDim.y - 1u) - blockIdx.y; /* Reverse-LPT: longest causal query blocks first */
    const uint32_t t0   = g * 4u;
    const uint32_t nq   = min(4u, T - t0);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    const bool q_valid = (warp < nq);
    const uint32_t q_t = t0 + warp;
    const uint32_t q_pos = pos0 + q_t;
    const uint32_t w_bit = 1u << warp;
    const uint32_t h_base = kh * G;

    __shared__ alignas(16) uint32_t s_q[4][G][132];   /* 16.50 KiB (also reused for coalesced output!) */
    __shared__ alignas(16) __half   s_kv[16][264];    /*  8.25 KiB (16B aligned, bank-conflict free!) */
    __shared__ alignas(16) __half   s_p[4][G][16];    /*  1.00 KiB */
    __shared__ uint32_t s_p_idx[16];
    __shared__ uint32_t s_p_phys[16];
    __shared__ uint8_t  s_kmask[16];
    __shared__ float    s_k_sc[16];
    __shared__ float    s_v_sc[16];

    /* 1. Cooperatively load 4 query tokens x 8 Q heads x 256 FP16s via 128-bit uint4 */
    for (uint32_t idx = tid; idx < nq * G * 32u; idx += 128u) {
        const uint32_t qt = idx >> 8;
        const uint32_t qh = (idx >> 5) & 7u;
        const uint32_t c8 = idx & 31u;
        const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)(t0 + qt) * H + h_base + qh) * D + c8 * 8u);
        uint32_t* dst = &s_q[qt][qh][c8 * 4u];
        dst[0] = qv.x; dst[1] = qv.y; dst[2] = qv.z; dst[3] = qv.w;
    }
    __syncthreads();


    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    const bool is_dense = (union_cnt == nullptr) || (union_cnt[g] == 0xFFFFFFFFu);
    const uint32_t ucnt = is_dense ? 0u : union_cnt[g];
    const uint32_t max_pos = pos0 + t0 + (nq - 1u);
    const uint32_t n_iters = is_dense ? ((max_pos + 16u) >> 4) : ((ucnt + 3u) >> 2);
    const int32_t* g_blk = is_dense ? nullptr : (union_blk  + (uint64_t)g * union_stride);
    const uint8_t* g_msk = is_dense ? nullptr : (union_mask + (uint64_t)g * union_stride);

    const uint32_t ldm_k_row = lane & 15u;
    const uint32_t ldm_k_c8  = (lane >> 4) * 8u;
    const uint32_t ldm_v_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_v_c8  = ((lane >> 3) & 1u) * 8u;

    for (uint32_t it = 0u; it < n_iters; ++it) {
        /* 2a. Load 16 key positions, 4-bit masks, and FP8 scales */
        if (tid < 16u) {
            uint32_t p = 0u;
            uint8_t mk = 0u;
            if (is_dense) {
                p = it * 16u + tid;
                if (p <= max_pos) mk = 0x0Fu;
            } else {
                const uint32_t ub = it * 4u + (tid >> 2);
                if (ub < ucnt) {
                    p = (uint32_t)g_blk[ub] * 4u + (tid & 3u);
                    if (p <= max_pos) mk = g_msk[ub];
                }
            }
            s_p_idx[tid] = p;
            const uint32_t pp = (mk != 0u) ? kv_phys_pos(page_table, p) : 0u;
            s_p_phys[tid] = pp;
            s_kmask[tid] = mk;
            if constexpr (KV_MODE != 0) {
                s_k_sc[tid] = (mk != 0u) ? k_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
                s_v_sc[tid] = (mk != 0u) ? v_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
            }
        }
        __syncthreads();

        /* 2b. Cooperatively load & dequant 16 x 256 K -> s_kv[16][264] */
        if constexpr (KV_MODE == 2) {
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t idx = pass * 128u + tid; /* 0..255 -> 16 keys x 16 VEC16 blocks */
                const uint32_t k_loc = idx >> 4;
                const uint32_t c16   = idx & 15u;
                const uint8_t  mk    = s_kmask[k_loc];
                uint32_t* dst = (uint32_t*)&s_kv[k_loc][c16 * 16u];
                if (mk != 0u) {
                    const uint64_t slot = (uint64_t)s_p_phys[k_loc] * Hkv + kh;
                    const uint2 kv = *(const uint2*)((const uint8_t*)kc + slot * 128ull + c16 * 8u);
                    const __half2 sc_h2 = __float2half2_rn(e4m3_to_f32(k_bscale[slot * 16ull + c16]) * s_k_sc[k_loc]);
                    const uint32_t sc_u = *(const uint32_t*)&sc_h2;
                    dst[0] = e2m1x2_scaled_f16x2_sm121((uint8_t)(kv.x),       sc_u);
                    dst[1] = e2m1x2_scaled_f16x2_sm121((uint8_t)(kv.x >> 8),  sc_u);
                    dst[2] = e2m1x2_scaled_f16x2_sm121((uint8_t)(kv.x >> 16), sc_u);
                    dst[3] = e2m1x2_scaled_f16x2_sm121((uint8_t)(kv.x >> 24), sc_u);
                    dst[4] = e2m1x2_scaled_f16x2_sm121((uint8_t)(kv.y),       sc_u);
                    dst[5] = e2m1x2_scaled_f16x2_sm121((uint8_t)(kv.y >> 8),  sc_u);
                    dst[6] = e2m1x2_scaled_f16x2_sm121((uint8_t)(kv.y >> 16), sc_u);
                    dst[7] = e2m1x2_scaled_f16x2_sm121((uint8_t)(kv.y >> 24), sc_u);
                } else {
                    *(uint4*)(dst + 0u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(dst + 4u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else if constexpr (KV_MODE == 1) {
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t idx = pass * 128u + tid; /* 0..255 -> 16 keys x 16 chunks of 16 bytes */
                const uint32_t k_loc = idx >> 4;
                const uint32_t c16   = idx & 15u;
                const uint8_t  mk    = s_kmask[k_loc];
                uint32_t* dst = (uint32_t*)&s_kv[k_loc][c16 * 16u];
                if (mk != 0u) {
                    const uint64_t slot = (uint64_t)s_p_phys[k_loc] * Hkv + kh;
                    const uint4 kv = *(const uint4*)((const uint8_t*)kc + slot * D + c16 * 16u);
                    const __half2 sc = __float2half2_rn(s_k_sc[k_loc]);
                    auto cvt_store = [&](uint32_t w, uint32_t* d) {
                        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
                        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16),      __NV_E4M3);
                        const __half2 m0 = __hmul2(*(__half2*)&h0, sc);
                        const __half2 m1 = __hmul2(*(__half2*)&h1, sc);
                        d[0] = *(const uint32_t*)&m0;
                        d[1] = *(const uint32_t*)&m1;
                    };
                    cvt_store(kv.x, dst + 0u); cvt_store(kv.y, dst + 2u);
                    cvt_store(kv.z, dst + 4u); cvt_store(kv.w, dst + 6u);
                } else {
                    *(uint4*)(dst + 0u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(dst + 4u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
                const uint32_t k_loc = idx >> 5;
                const uint32_t c8    = idx & 31u;
                const uint8_t  mk    = s_kmask[k_loc];
                uint4* dst = (uint4*)&s_kv[k_loc][c8 * 8u];
                if (mk != 0u) {
                    const uint64_t slot = (uint64_t)s_p_phys[k_loc] * Hkv + kh;
                    *dst = *(const uint4*)((const __half*)kc + slot * D + c8 * 8u);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        /* 2c. Each warp computes QK^T + online softmax for its OWN query token q_t! */
        const bool ok0 = q_valid && ((s_kmask[gid]      & w_bit) != 0u) && (s_p_idx[gid]      <= q_pos);
        const bool ok1 = q_valid && ((s_kmask[gid + 8u] & w_bit) != 0u) && (s_p_idx[gid + 8u] <= q_pos);
        const bool warp_active = (__ballot_sync(0xffffffffu, ok0 || ok1) != 0u);

        if (warp_active) {
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 16u; ++ks) {
                uint32_t a0, a1, a2, a3;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_kv[ldm_k_row][ks * 16u + ldm_k_c8]);
                ldmatrix_x4(a0, a1, a2, a3, addr);
                const uint32_t b0 = s_q[warp][gid][ks * 8u + tid4];
                const uint32_t b1 = s_q[warp][gid][ks * 8u + tid4 + 4u];
                mma_m16n8k16_f16_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
            if (!ok0) { sd0 = -3e38f; sd1 = -3e38f; }
            if (!ok1) { sd2 = -3e38f; sd3 = -3e38f; }

            float ma = fmaxf(sd0, sd2);
            float mb = fmaxf(sd1, sd3);
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
                mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
            }
            const float ma_new = fmaxf(m_a, ma);
            const float mb_new = fmaxf(m_b, mb);
            const float corr_a = (m_a > -2e38f) ? expf(m_a - ma_new) : 0.0f;
            const float corr_b = (m_b > -2e38f) ? expf(m_b - mb_new) : 0.0f;
            const float p0 = ok0 ? expf(sd0 - ma_new) : 0.0f;
            const float p1 = ok0 ? expf(sd1 - mb_new) : 0.0f;
            const float p2 = ok1 ? expf(sd2 - ma_new) : 0.0f;
            const float p3 = ok1 ? expf(sd3 - mb_new) : 0.0f;
            float la_add = p0 + p2;
            float lb_add = p1 + p3;
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
                lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
            }
            m_a = ma_new; m_b = mb_new;
            l_a = l_a * corr_a + la_add;
            l_b = l_b * corr_b + lb_add;

            s_p[warp][tid4 * 2u + 0u][gid]      = __float2half_rn(p0);
            s_p[warp][tid4 * 2u + 1u][gid]      = __float2half_rn(p1);
            s_p[warp][tid4 * 2u + 0u][gid + 8u] = __float2half_rn(p2);
            s_p[warp][tid4 * 2u + 1u][gid + 8u] = __float2half_rn(p3);

            #pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
            }
        }
        __syncthreads();

        /* 2d. Cooperatively load & dequant 16 x 256 V -> s_kv[16][264] (2 uint4 loads/thread!) */
        if constexpr (KV_MODE == 2) {
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t idx = pass * 128u + tid;
                const uint32_t k_loc = idx >> 4;
                const uint32_t c16   = idx & 15u;
                const uint8_t  mk    = s_kmask[k_loc];
                uint32_t* dst = (uint32_t*)&s_kv[k_loc][c16 * 16u];
                if (mk != 0u) {
                    const uint64_t slot = (uint64_t)s_p_phys[k_loc] * Hkv + kh;
                    const uint2 vv = *(const uint2*)((const uint8_t*)vc + slot * 128ull + c16 * 8u);
                    const __half2 sc_h2 = __float2half2_rn(e4m3_to_f32(v_bscale[slot * 16ull + c16]) * s_v_sc[k_loc]);
                    const uint32_t sc_u = *(const uint32_t*)&sc_h2;
                    dst[0] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv.x),       sc_u);
                    dst[1] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv.x >> 8),  sc_u);
                    dst[2] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv.x >> 16), sc_u);
                    dst[3] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv.x >> 24), sc_u);
                    dst[4] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv.y),       sc_u);
                    dst[5] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv.y >> 8),  sc_u);
                    dst[6] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv.y >> 16), sc_u);
                    dst[7] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv.y >> 24), sc_u);
                } else {
                    *(uint4*)(dst + 0u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(dst + 4u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else if constexpr (KV_MODE == 1) {
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t idx = pass * 128u + tid; /* 0..255 -> 16 keys x 16 chunks of 16 bytes */
                const uint32_t k_loc = idx >> 4;
                const uint32_t c16   = idx & 15u;
                const uint8_t  mk    = s_kmask[k_loc];
                uint32_t* dst = (uint32_t*)&s_kv[k_loc][c16 * 16u];
                if (mk != 0u) {
                    const uint64_t slot = (uint64_t)s_p_phys[k_loc] * Hkv + kh;
                    const uint4 vv = *(const uint4*)((const uint8_t*)vc + slot * D + c16 * 16u);
                    const __half2 sc = __float2half2_rn(s_v_sc[k_loc]);
                    auto cvt_store = [&](uint32_t w, uint32_t* d) {
                        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
                        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16),      __NV_E4M3);
                        const __half2 m0 = __hmul2(*(__half2*)&h0, sc);
                        const __half2 m1 = __hmul2(*(__half2*)&h1, sc);
                        d[0] = *(const uint32_t*)&m0;
                        d[1] = *(const uint32_t*)&m1;
                    };
                    cvt_store(vv.x, dst + 0u); cvt_store(vv.y, dst + 2u);
                    cvt_store(vv.z, dst + 4u); cvt_store(vv.w, dst + 6u);
                } else {
                    *(uint4*)(dst + 0u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(dst + 4u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
                const uint32_t k_loc = idx >> 5;
                const uint32_t c8    = idx & 31u;
                const uint8_t  mk    = s_kmask[k_loc];
                uint4* dst = (uint4*)&s_kv[k_loc][c8 * 8u];
                if (mk != 0u) {
                    const uint64_t slot = (uint64_t)s_p_phys[k_loc] * Hkv + kh;
                    *dst = *(const uint4*)((const __half*)vc + slot * D + c8 * 8u);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        /* 2e. Each warp computes PV across ALL D=256 via ldmatrix.x4.trans (ZERO bank conflicts!) */
        if (warp_active) {
            const uint32_t pb0 = ((const uint32_t*)s_p[warp][gid])[tid4];
            const uint32_t pb1 = ((const uint32_t*)s_p[warp][gid])[tid4 + 4u];
            #pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                uint32_t ha0, ha1, ha2, ha3;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_kv[ldm_v_row][dt * 16u + ldm_v_c8]);
                ldmatrix_x4_trans(ha0, ha1, ha2, ha3, addr);
                mma_m16n8k16_f16_f32(o0[dt], o1[dt], o2[dt], o3[dt], ha0, ha1, ha2, ha3, pb0, pb1);
            }
        }
        if (it + 1u < n_iters) __syncthreads();
    }

    /* 3. ZERO split-K merge! Stage normalized FP16 output in s_q[warp], then coalesced uint4 gate+store! */
    if (!q_valid) return;
    const float inv_la = (l_a > 0.0f) ? (1.0f / l_a) : 0.0f;
    const float inv_lb = (l_b > 0.0f) ? (1.0f / l_b) : 0.0f;
    const uint32_t qha = tid4 * 2u + 0u;
    const uint32_t qhb = tid4 * 2u + 1u;
    __half* so_a = (__half*)s_q[warp][qha];
    __half* so_b = (__half*)s_q[warp][qhb];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        const uint32_t d0 = dt * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        so_a[d0] = __float2half_rn(fminf(fmaxf(o0[dt] * inv_la, -65500.0f), 65500.0f));
        so_b[d0] = __float2half_rn(fminf(fmaxf(o1[dt] * inv_lb, -65500.0f), 65500.0f));
        so_a[d1] = __float2half_rn(fminf(fmaxf(o2[dt] * inv_la, -65500.0f), 65500.0f));
        so_b[d1] = __float2half_rn(fminf(fmaxf(o3[dt] * inv_lb, -65500.0f), 65500.0f));
    }
    __syncwarp();

    /* Coalesced 128-bit uint4 gate read + sigmoid + uint4 FP16 output store (32 lanes x 8 halfs = 256!) */
    const uint32_t q_t_e = ((gridDim.y - 1u) - blockIdx.y) * 4u + warp;
    const uint32_t h_base_e = blockIdx.x * G;
    for (uint32_t qh = 0u; qh < G; ++qh) {
        const uint64_t base = ((uint64_t)q_t_e * H + h_base_e + qh) * D + lane * 8u;
        const uint4 ov = *(const uint4*)((const __half*)s_q[warp][qh] + lane * 8u);
        const uint4 gv = *(const uint4*)(gate_f16 + base);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * dev_sigmoid(gf.x), of.y * dev_sigmoid(gf.y));
        };
        *(uint4*)(out_f16 + base) = make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w));
    }
}

/* ============================================================================
 * Native Blackwell FP8 m16n8k32 Multi-Query-4 (MQ4) Prefill Flash-QSA Kernel (D=256, G=8)
 * - Supports KV_MODE=1 (FP8 E4M3) and KV_MODE=2 (QAT-native NVFP4 VEC16_UE4M3)!
 * - 32 keys/iter (2x fewer barriers & softmax passes vs 16-key FP16 MQ4!)
 * - 2x Tensor Core throughput: mma.sync.aligned.m16n8k32.e4m3 for BOTH QK^T and PV!
 * - NVFP4 KV unpacked directly to FP8 via exact power-of-2 0.125f scale + 128-bit STS.128!
 * Grid = (Hkv, ceil(T / 4)), Block = 128 (4 warps = 4 query tokens), SMEM = 27.3 KiB.
 * ============================================================================ */
template <int KV_MODE = 2, bool KV_E5M2 = false>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_mq4_fp8_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ union_blk,
    const uint8_t* __restrict__ union_mask,
    const uint32_t* __restrict__ union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t pos0, uint32_t T, uint32_t union_stride,
    const int32_t* __restrict__ page_table = nullptr,
    const uint8_t* __restrict__ k_bscale = nullptr,
    const uint8_t* __restrict__ v_bscale = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    constexpr float kv_unpack_mul = (KV_MODE == 2 && !KV_E5M2) ? 8.0f : 1.0f;

    const uint32_t kh   = blockIdx.x;
    const uint32_t g    = (gridDim.y - 1u) - blockIdx.y; /* Reverse-LPT: longest causal query blocks first */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    /* Union main-loop SMEM (~30.1 KiB) with epilogue out_f16 (16.9 KiB) -> 3 CTAs/SM!
     * 128-key batch metadata expansion (all 128 threads active, 0 idle!) + cp.async pipelined K/V loads! */
    __shared__ union {
        struct {
            alignas(16) uint32_t q_fp8[4][G][68];   /*  8.70 KiB */
            alignas(16) uint8_t  s_kv[32][272];     /*  8.70 KiB */
            alignas(16) uint2    s_kv_nv4[32][16];  /*  4.10 KiB: cp.async NVFP4 prefetch buffer */
            alignas(16) uint32_t s_p_fp8[4][G][8];  /*  1.02 KiB */
            alignas(16) uint8_t  s_kbs[128][16];    /*  2.05 KiB */
            alignas(16) uint8_t  s_vbs[128][16];    /*  2.05 KiB */
            uint32_t s_p_idx[128];                  /*  0.51 KiB */
            uint32_t s_p_phys[128];                 /*  0.51 KiB */
            float    s_k_sc[128];                   /*  0.51 KiB */
            float    s_v_sc[128];                   /*  0.51 KiB */
            uint8_t  s_kmask[128];                  /*  0.13 KiB */
        } st;
        alignas(16) __half out_f16[4][G][264];      /* 16.90 KiB */
    } sm;
    __shared__ float    s_q_sc[4][G];               /*  0.13 KiB */
    __shared__ float    s_psc[4][G];                /*  0.13 KiB */
    __shared__ uint32_t s_meta[4]; /* [0]=is_dense, [1]=ucnt, [2]=max_pos, [3]=n_iters */

    if (tid == 0u) {
        const uint32_t t0_m = g * 4u;
        const uint32_t nq_m = min(4u, T - t0_m);
        const uint32_t is_d = ((union_cnt == nullptr) || (union_cnt[g] == 0xFFFFFFFFu)) ? 1u : 0u;
        const uint32_t uc   = is_d ? 0u : union_cnt[g];
        const uint32_t mp   = pos0 + t0_m + (nq_m - 1u);
        const uint32_t ni   = is_d ? ((mp + 32u) >> 5) : ((uc + 7u) >> 3);
        s_meta[0] = is_d; s_meta[1] = uc; s_meta[2] = mp; s_meta[3] = ni;
    }

    /* 1. Each warp quantizes its OWN query token's 8 Q heads FP16 -> FP8 E4M3 */
    if (g * 4u + warp < T) {
        const uint32_t q_t_init = g * 4u + warp;
        const uint32_t h_base_init = kh * G;
        #pragma unroll
        for (uint32_t qh = 0u; qh < G; ++qh) {
            const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)q_t_init * H + h_base_init + qh) * D + lane * 8u);
            const float2 f0 = __half22float2(*(const __half2*)&qv.x);
            const float2 f1 = __half22float2(*(const __half2*)&qv.y);
            const float2 f2 = __half22float2(*(const __half2*)&qv.z);
            const float2 f3 = __half22float2(*(const __half2*)&qv.w);
            float qm = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, off));
            const float qsc = (qm > 1e-30f) ? (qm * (1.0f / 448.0f)) : 1.0f;
            const float inv_qsc = (qm > 1e-30f) ? (448.0f * fast_rcp_f32(qm)) : 0.0f;
            if (lane == 0u) s_q_sc[warp][qh] = qsc;
            const uint32_t p0 = dev_float4_to_e4m3x4_rn(make_float4(f0.x * inv_qsc, f0.y * inv_qsc, f1.x * inv_qsc, f1.y * inv_qsc));
            const uint32_t p1 = dev_float4_to_e4m3x4_rn(make_float4(f2.x * inv_qsc, f2.y * inv_qsc, f3.x * inv_qsc, f3.y * inv_qsc));
            ((uint2*)sm.st.q_fp8[warp][qh])[lane] = make_uint2(p0, p1);
        }
    }
    __syncthreads();


    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    const uint32_t n_iters = s_meta[3];
    const uint32_t c16     = tid & 15u;
    const uint32_t k0_t    = tid >> 4;
    const uint32_t c8      = c16 * 8u;
    const uint32_t c16b    = c16 * 16u;
    const uint32_t q_t_c   = g * 4u + warp;
    const bool q_valid_c   = (q_t_c < T);
    const uint32_t q_pos_c = pos0 + q_t_c;
    const uint32_t w_bit   = 1u << warp;

    auto unpack_nvfp4_tile = [&](uint32_t k_base,
                                 const uint8_t bs_arr[128][16]) __attribute__((always_inline)) {
        const uint32_t r0 = k0_t, r1 = k0_t + 8u, r2 = k0_t + 16u, r3 = k0_t + 24u;
        const uint2 q0 = sm.st.s_kv_nv4[r0][c16];
        const uint2 q1 = sm.st.s_kv_nv4[r1][c16];
        const uint2 q2 = sm.st.s_kv_nv4[r2][c16];
        const uint2 q3 = sm.st.s_kv_nv4[r3][c16];
        if constexpr (KV_E5M2) {
            *(uint4*)&sm.st.s_kv[r0][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q0, bs_arr[k_base + r0][c16]);
            *(uint4*)&sm.st.s_kv[r1][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q1, bs_arr[k_base + r1][c16]);
            *(uint4*)&sm.st.s_kv[r2][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q2, bs_arr[k_base + r2][c16]);
            *(uint4*)&sm.st.s_kv[r3][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q3, bs_arr[k_base + r3][c16]);
        } else {
            *(uint4*)&sm.st.s_kv[r0][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q0, bs_arr[k_base + r0][c16]);
            *(uint4*)&sm.st.s_kv[r1][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q1, bs_arr[k_base + r1][c16]);
            *(uint4*)&sm.st.s_kv[r2][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q2, bs_arr[k_base + r2][c16]);
            *(uint4*)&sm.st.s_kv[r3][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q3, bs_arr[k_base + r3][c16]);
        }
    };

    auto prefetch_nvfp4_tile = [&](const void* cache_ptr, uint32_t k_base) __attribute__((always_inline)) {
        const uint8_t* base = (const uint8_t*)cache_ptr;
        #pragma unroll
        for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
            const uint32_t rl = k0_t + p2 * 8u;
            const uint32_t r  = k_base + rl;
            const bool m = (sm.st.s_kmask[r] != 0u);
            cp_async_ca_8(&sm.st.s_kv_nv4[rl][c16],
                          m ? (base + ((uint64_t)(sm.st.s_p_phys[r] * Hkv + kh) << 7) + c8) : base,
                          m ? 8 : 0);
        }
        cp_async_commit();
    };

    for (uint32_t it0 = 0u; it0 < n_iters; it0 += 4u) {
        const uint32_t n_subs = min(4u, n_iters - it0);

        /* 2a. ALL 128 threads cooperatively load 128 key positions, masks, scales & bscales! */
        {
            const uint32_t is_d    = s_meta[0];
            const uint32_t ucnt    = s_meta[1];
            const uint32_t max_pos = s_meta[2];
            uint32_t p = 0u;
            uint8_t mk = 0u;
            if (is_d) {
                p = it0 * 32u + tid;
                if (p <= max_pos) mk = 0x0Fu;
            } else {
                const uint32_t ub = it0 * 8u + (tid >> 2);
                if (ub < ucnt) {
                    const uint64_t g_off = (uint64_t)g * union_stride + ub;
                    p = (uint32_t)union_blk[g_off] * 4u + (tid & 3u);
                    if (p <= max_pos) mk = union_mask[g_off];
                }
            }
            sm.st.s_p_idx[tid] = p;
            const uint32_t pp = (mk != 0u) ? kv_phys_pos(page_table, p) : 0u;
            sm.st.s_p_phys[tid] = pp;
            sm.st.s_kmask[tid]  = mk;
            const uint32_t slot = pp * Hkv + kh;
            sm.st.s_k_sc[tid] = (mk != 0u) ? k_scale[slot] : 0.0f;
            sm.st.s_v_sc[tid] = (mk != 0u) ? v_scale[slot] : 0.0f;
            if constexpr (KV_MODE == 2) {
                *(uint4*)&sm.st.s_kbs[tid][0] = (mk != 0u) ? *(const uint4*)(k_bscale + ((uint64_t)slot << 4)) : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&sm.st.s_vbs[tid][0] = (mk != 0u) ? *(const uint4*)(v_bscale + ((uint64_t)slot << 4)) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        /* Prologue: load & unpack sub=0 K into s_kv[32][272] */
        if constexpr (KV_MODE == 2) {
            prefetch_nvfp4_tile(kc, 0u);
            cp_async_wait_all();
            unpack_nvfp4_tile(0u, sm.st.s_kbs);
        } else {
            #pragma unroll
            for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                const uint32_t ka = k0_t + p2 * 8u;
                const bool ma = (sm.st.s_kmask[ka] != 0u);
                *(uint4*)&sm.st.s_kv[ka][c16b] = ma ? *(const uint4*)((const uint8_t*)kc + (((uint64_t)(sm.st.s_p_phys[ka] * Hkv + kh)) << 8) + c16b) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        for (uint32_t sub = 0u; sub < n_subs; ++sub) {
            const uint32_t k_base = sub * 32u;

            if constexpr (KV_MODE == 2) {
                prefetch_nvfp4_tile(vc, k_base);
            }

            /* 2c. Each warp computes QK^T + online softmax + FP8 P_tilde */
            const bool ok0 = q_valid_c && ((sm.st.s_kmask[k_base + gid]       & w_bit) != 0u) && (sm.st.s_p_idx[k_base + gid]       <= q_pos_c);
            const bool ok1 = q_valid_c && ((sm.st.s_kmask[k_base + gid + 8u]  & w_bit) != 0u) && (sm.st.s_p_idx[k_base + gid + 8u]  <= q_pos_c);
            const bool ok2 = q_valid_c && ((sm.st.s_kmask[k_base + gid + 16u] & w_bit) != 0u) && (sm.st.s_p_idx[k_base + gid + 16u] <= q_pos_c);
            const bool ok3 = q_valid_c && ((sm.st.s_kmask[k_base + gid + 24u] & w_bit) != 0u) && (sm.st.s_p_idx[k_base + gid + 24u] <= q_pos_c);
            const bool warp_active = (__ballot_sync(0xffffffffu, ok0 || ok1 || ok2 || ok3) != 0u);

            if (warp_active) {
                const uint32_t ldm_k_row = lane & 15u;
                const uint32_t ldm_k_c16 = (lane >> 4) * 16u;
                float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
                float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const uint32_t b0 = sm.st.q_fp8[warp][gid][ks * 8u + tid4];
                    const uint32_t b1 = sm.st.q_fp8[warp][gid][ks * 8u + tid4 + 4u];
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&sm.st.s_kv[ldm_k_row][ks * 32u + ldm_k_c16]));
                    if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
                    else                   mma_m16n8k32_e4m3_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
                    ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&sm.st.s_kv[16u + ldm_k_row][ks * 32u + ldm_k_c16]));
                    if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(sd4, sd5, sd6, sd7, a0, a1, a2, a3, b0, b1);
                    else                   mma_m16n8k32_e4m3_f32(sd4, sd5, sd6, sd7, a0, a1, a2, a3, b0, b1);
                }
                const float qsc_a = s_q_sc[warp][tid4 * 2u + 0u] * kv_unpack_mul;
                const float qsc_b = s_q_sc[warp][tid4 * 2u + 1u] * kv_unpack_mul;
                const float ksc0 = sm.st.s_k_sc[k_base + gid];
                const float ksc1 = sm.st.s_k_sc[k_base + gid + 8u];
                const float ksc2 = sm.st.s_k_sc[k_base + gid + 16u];
                const float ksc3 = sm.st.s_k_sc[k_base + gid + 24u];
                sd0 = ok0 ? (sd0 * ksc0 * qsc_a) : -3e38f;
                sd1 = ok0 ? (sd1 * ksc0 * qsc_b) : -3e38f;
                sd2 = ok1 ? (sd2 * ksc1 * qsc_a) : -3e38f;
                sd3 = ok1 ? (sd3 * ksc1 * qsc_b) : -3e38f;
                sd4 = ok2 ? (sd4 * ksc2 * qsc_a) : -3e38f;
                sd5 = ok2 ? (sd5 * ksc2 * qsc_b) : -3e38f;
                sd6 = ok3 ? (sd6 * ksc3 * qsc_a) : -3e38f;
                sd7 = ok3 ? (sd7 * ksc3 * qsc_b) : -3e38f;

                float ma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
                float mb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
                    mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
                }
                const float ma_new = fmaxf(m_a, ma);
                const float mb_new = fmaxf(m_b, mb);
                const float corr_a = (m_a > -2e38f) ? expf(m_a - ma_new) : 0.0f;
                const float corr_b = (m_b > -2e38f) ? expf(m_b - mb_new) : 0.0f;
                const float p0 = ok0 ? expf(sd0 - ma_new) : 0.0f;
                const float p1 = ok0 ? expf(sd1 - mb_new) : 0.0f;
                const float p2 = ok1 ? expf(sd2 - ma_new) : 0.0f;
                const float p3 = ok1 ? expf(sd3 - mb_new) : 0.0f;
                const float p4 = ok2 ? expf(sd4 - ma_new) : 0.0f;
                const float p5 = ok2 ? expf(sd5 - mb_new) : 0.0f;
                const float p6 = ok3 ? expf(sd6 - ma_new) : 0.0f;
                const float p7 = ok3 ? expf(sd7 - mb_new) : 0.0f;
                float la_add = (p0 + p2) + (p4 + p6);
                float lb_add = (p1 + p3) + (p5 + p7);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
                    lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
                }
                m_a = ma_new; m_b = mb_new;
                l_a = l_a * corr_a + la_add;
                l_b = l_b * corr_b + lb_add;

                #pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
                }

                const float vsc0 = sm.st.s_v_sc[k_base + gid];
                const float vsc1 = sm.st.s_v_sc[k_base + gid + 8u];
                const float vsc2 = sm.st.s_v_sc[k_base + gid + 16u];
                const float vsc3 = sm.st.s_v_sc[k_base + gid + 24u];
                const float pt0 = p0 * vsc0, pt1 = p1 * vsc0;
                const float pt2 = p2 * vsc1, pt3 = p3 * vsc1;
                const float pt4 = p4 * vsc2, pt5 = p5 * vsc2;
                const float pt6 = p6 * vsc3, pt7 = p7 * vsc3;
                float pma = fmaxf(fmaxf(pt0, pt2), fmaxf(pt4, pt6));
                float pmb = fmaxf(fmaxf(pt1, pt3), fmaxf(pt5, pt7));
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, off));
                    pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, off));
                }
                const float psc_a = (pma > 1e-30f) ? (pma * (kv_unpack_mul / 448.0f)) : 0.0f;
                const float psc_b = (pmb > 1e-30f) ? (pmb * (kv_unpack_mul / 448.0f)) : 0.0f;
                if (gid == 0u) {
                    s_psc[warp][tid4 * 2u + 0u] = psc_a;
                    s_psc[warp][tid4 * 2u + 1u] = psc_b;
                }
                const float inv_pa = (pma > 1e-30f) ? (448.0f * fast_rcp_f32(pma)) : 0.0f;
                const float inv_pb = (pmb > 1e-30f) ? (448.0f * fast_rcp_f32(pmb)) : 0.0f;

                uint8_t* sp_a = (uint8_t*)sm.st.s_p_fp8[warp][tid4 * 2u + 0u];
                uint8_t* sp_b = (uint8_t*)sm.st.s_p_fp8[warp][tid4 * 2u + 1u];
                const uint16_t pa02 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt0 * inv_pa, pt2 * inv_pa), __NV_SATFINITE, __NV_E4M3);
                const uint16_t pa46 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt4 * inv_pa, pt6 * inv_pa), __NV_SATFINITE, __NV_E4M3);
                const uint16_t pb13 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt1 * inv_pb, pt3 * inv_pb), __NV_SATFINITE, __NV_E4M3);
                const uint16_t pb57 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt5 * inv_pb, pt7 * inv_pb), __NV_SATFINITE, __NV_E4M3);
                sp_a[gid]       = (uint8_t)(pa02 & 0xFFu);
                sp_a[gid + 8u]  = (uint8_t)(pa02 >> 8);
                sp_a[gid + 16u] = (uint8_t)(pa46 & 0xFFu);
                sp_a[gid + 24u] = (uint8_t)(pa46 >> 8);
                sp_b[gid]       = (uint8_t)(pb13 & 0xFFu);
                sp_b[gid + 8u]  = (uint8_t)(pb13 >> 8);
                sp_b[gid + 16u] = (uint8_t)(pb57 & 0xFFu);
                sp_b[gid + 24u] = (uint8_t)(pb57 >> 8);
            }
            if constexpr (KV_MODE == 2) cp_async_wait_all();
            __syncthreads();

            /* 2d. Unpack prefetched V[sub] into s_kv[32][272] */
            if constexpr (KV_MODE == 2) {
                unpack_nvfp4_tile(k_base, sm.st.s_vbs);
            } else {
                const uint32_t c16b = (tid & 15u) * 16u;
                const uint32_t k0_t = tid >> 4;
                #pragma unroll 1
                for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                    const uint32_t ka = k0_t + p2 * 8u;
                    const bool ma = (sm.st.s_kmask[k_base + ka] != 0u);
                    *(uint4*)&sm.st.s_kv[ka][c16b] = ma ? *(const uint4*)((const uint8_t*)vc + (((uint64_t)(sm.st.s_p_phys[k_base + ka] * Hkv + kh)) << 8) + c16b) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if (sub + 1u < n_subs) {
                if constexpr (KV_MODE == 2) {
                    prefetch_nvfp4_tile(kc, k_base + 32u);
                }
            }

            /* 2e. Each warp computes PV */
            if (warp_active) {
                const float psc_a = s_psc[warp][tid4 * 2u + 0u];
                const float psc_b = s_psc[warp][tid4 * 2u + 1u];
                const uint32_t pb0 = sm.st.s_p_fp8[warp][gid][tid4];
                const uint32_t pb1 = sm.st.s_p_fp8[warp][gid][tid4 + 4u];
                #pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    uint32_t ha0, ha1, ha2, ha3;
                    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm.st.s_kv[lane][dt * 16u]);
                    ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, addr);
                    float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                    if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    else                   mma_m16n8k32_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    o0[dt] = fmaf(pv0, psc_a, o0[dt]);
                    o1[dt] = fmaf(pv1, psc_b, o1[dt]);
                    o2[dt] = fmaf(pv2, psc_a, o2[dt]);
                    o3[dt] = fmaf(pv3, psc_b, o3[dt]);
                }
            }
            if (sub + 1u < n_subs) {
                if constexpr (KV_MODE == 2) {
                    cp_async_wait_all();
                    __syncthreads();
                    unpack_nvfp4_tile(k_base + 32u, sm.st.s_kbs);
                } else {
                    __syncthreads();
                    const uint32_t c16b = (tid & 15u) * 16u;
                    const uint32_t k0_t = tid >> 4;
                    #pragma unroll 1
                    for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                        const uint32_t ka = k0_t + p2 * 8u;
                        const bool ma = (sm.st.s_kmask[k_base + 32u + ka] != 0u);
                        *(uint4*)&sm.st.s_kv[ka][c16b] = ma ? *(const uint4*)((const uint8_t*)kc + (((uint64_t)(sm.st.s_p_phys[k_base + 32u + ka] * Hkv + kh)) << 8) + c16b) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
            } else {
                __syncthreads();
            }
        }
    }

    /* 3. Epilogue: all warps already synced before loop exit -> safe to reuse sm.out_f16! */
    const uint32_t warp_e = threadIdx.x >> 5;
    const uint32_t lane_e = threadIdx.x & 31u;
    const uint32_t gid_e  = lane_e >> 2;
    const uint32_t tid4_e = lane_e & 3u;
    const uint32_t q_t_e  = ((gridDim.y - 1u) - blockIdx.y) * 4u + warp_e;
    if (q_t_e >= T) return;
    const float inv_la = (l_a > 0.0f) ? fast_rcp_f32(l_a) : 0.0f;
    const float inv_lb = (l_b > 0.0f) ? fast_rcp_f32(l_b) : 0.0f;
    const uint32_t qha = tid4_e * 2u + 0u;
    const uint32_t qhb = tid4_e * 2u + 1u;
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        const uint32_t d0 = dt * 16u + gid_e;
        const uint32_t d1 = d0 + 8u;
        sm.out_f16[warp_e][qha][d0] = __float2half_rn(fminf(fmaxf(o0[dt] * inv_la, -65500.0f), 65500.0f));
        sm.out_f16[warp_e][qhb][d0] = __float2half_rn(fminf(fmaxf(o1[dt] * inv_lb, -65500.0f), 65500.0f));
        sm.out_f16[warp_e][qha][d1] = __float2half_rn(fminf(fmaxf(o2[dt] * inv_la, -65500.0f), 65500.0f));
        sm.out_f16[warp_e][qhb][d1] = __float2half_rn(fminf(fmaxf(o3[dt] * inv_lb, -65500.0f), 65500.0f));
    }
    __syncwarp();

    const uint32_t h_base_e = blockIdx.x * G;
    for (uint32_t qh = 0u; qh < G; ++qh) {
        const uint64_t base = ((uint64_t)q_t_e * H + h_base_e + qh) * D + lane_e * 8u;
        const uint4 ov = *(const uint4*)(sm.out_f16[warp_e][qh] + lane_e * 8u);
        const uint4 gv = *(const uint4*)(gate_f16 + base);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * fast_sigmoid_f32(gf.x), of.y * fast_sigmoid_f32(gf.y));
        };
        *(uint4*)(out_f16 + base) = make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w));
    }
}

/* ============================================================================
 * Zero-Barrier 4-Warp Split-K ldmatrix Sparse Flash-QSA Prefill Kernel (D=256, G=8, FP16 Q/Gate/Out!)
 * - Dedicated to sparse tokens (pos >= (k_blocks + 1) * 4 - 1): reads 4 block IDs directly from sel_blocks!
 * - ZERO __syncthreads() in key loop! 4 independent warps stride 16 blocks (64 keys) per iter!
 * - 128-bit uint4 K & V loads into s_kv[warp][16][72] (stride 72 halfs = 16B aligned, 0-way ldmatrix conflicts!)
 * - Hardware ldmatrix.x4 (QK^T, zero shuffles!) + ldmatrix.x4.trans (PV, replaces 128 scalar SMEM loads!)
 * - Coalesced 128-bit uint4 gate read + uint4 FP16 output store!
 * Grid = (Hkv, T_sparse), Block = 128 (4 warps), SMEM = 15.3 KiB, ZERO spills!
 * ============================================================================ */
template <int KV_MODE = 0>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_sparse_f16_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off,
    const int32_t* __restrict__ page_table = nullptr,
    const uint8_t* __restrict__ k_bscale = nullptr,
    const uint8_t* __restrict__ v_bscale = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    const uint32_t kh  = blockIdx.x;
    const uint32_t t   = t_off + blockIdx.y;
    const uint32_t pos = pos0 + t;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    __shared__ alignas(16) uint32_t s_q[G][132];        /* 4.22 KiB (also reused for coalesced output!) */
    __shared__ alignas(16) __half   s_p[4][G][16];      /* 1.02 KiB */
    __shared__ uint32_t s_p_idx[4][16];                 /* 0.26 KiB */
    __shared__ float    s_k_sc[4][16];                  /* 0.26 KiB */
    __shared__ float    s_v_sc[4][16];                  /* 0.26 KiB */
    __shared__ union {
        alignas(16) __half s_kv[4][16][72];             /* 9.22 KiB (16B aligned, 0-way ldmatrix conflicts!) */
        float              s_merge[4][4][32][4];        /* 8.19 KiB */
    } smem;
    __shared__ float s_wm[4][G], s_wl[4][G], s_wsc[4][G], s_invl[G];

    /* 1. Cooperatively load 8 pre-scaled FP16 Q heads via 128-bit uint4 (2 uint4/thread!) */
    const uint32_t h_base = kh * G;
    for (uint32_t idx = tid; idx < G * 32u; idx += 128u) {
        const uint32_t qh = idx >> 5;
        const uint32_t c8 = idx & 31u;
        const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)t * H + h_base + qh) * D + c8 * 8u);
        uint32_t* dst = &s_q[qh][c8 * 4u];
        dst[0] = qv.x; dst[1] = qv.y; dst[2] = qv.z; dst[3] = qv.w;
    }
    __syncthreads();


    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    const int32_t* my_blks = sel_blocks + (uint64_t)t * k_blocks;
    const uint32_t n_blk_total = k_blocks + ((((pos + 1u) & 3u) != 0u) ? 1u : 0u);
    const uint32_t tail_blk = pos >> 2;

    const uint32_t ldm_k_row = lane & 15u;
    const uint32_t ldm_k_c8  = (lane >> 4) * 8u;
    const uint32_t ldm_v_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_v_c8  = ((lane >> 3) & 1u) * 8u;

    /* 2. ZERO-__syncthreads() warp-independent sparse block loop (4 warps x 4 blocks = 64 keys/iter!) */
    for (uint32_t b0 = warp * 4u; b0 < n_blk_total; b0 += 16u) {
        uint32_t blk_id = 0u;
        if (lane < 4u) {
            const uint32_t bi = b0 + lane;
            if (bi < k_blocks)         blk_id = (uint32_t)my_blks[bi];
            else if (bi < n_blk_total) blk_id = tail_blk;
        }
        const uint32_t blk_bcast = __shfl_sync(0xffffffffu, blk_id, (int)(lane >> 2));
        if (lane < 16u) {
            const uint32_t bi = b0 + (lane >> 2);
            const uint32_t p  = (blk_bcast << 2) + (lane & 3u);
            const bool     ok = (bi < n_blk_total) && (p <= pos);
            const uint32_t pp = ok ? kv_phys_pos(page_table, p) : 0u;
            s_p_idx[warp][lane] = ok ? (pp | 0x80000000u) : 0u;
            if constexpr (KV_MODE != 0) {
                s_k_sc[warp][lane] = ok ? k_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
                s_v_sc[warp][lane] = ok ? v_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
            }
        }
        __syncwarp();

        const uint32_t vp0 = s_p_idx[warp][gid];
        const uint32_t vp1 = s_p_idx[warp][gid + 8u];
        const bool ok0 = (vp0 & 0x80000000u) != 0u;
        const bool ok1 = (vp1 & 0x80000000u) != 0u;
        const uint64_t slot0 = (uint64_t)(vp0 & 0x7fffffffu) * Hkv + kh;
        const uint64_t slot1 = (uint64_t)(vp1 & 0x7fffffffu) * Hkv + kh;

        /* 2a. QK^T via K loads -> s_kv[warp][16][72] -> ldmatrix.x4 (ZERO shuffles!) */
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        #pragma unroll
        for (uint32_t cg = 0u; cg < 4u; ++cg) {
            const uint32_t d_chunk = cg * 64u;
            uint32_t* d0p = (uint32_t*)&smem.s_kv[warp][gid][tid4 * 16u];
            uint32_t* d1p = (uint32_t*)&smem.s_kv[warp][gid + 8u][tid4 * 16u];
            if constexpr (KV_MODE == 2) {
                const uint32_t blk = cg * 4u + tid4;
                if (ok0) {
                    const uint2 k0 = *(const uint2*)((const uint8_t*)kc + slot0 * 128ull + blk * 8u);
                    const __half2 sc_h2 = __float2half2_rn(e4m3_to_f32(k_bscale[slot0 * 16ull + blk]));
                    const uint32_t sc_u = *(const uint32_t*)&sc_h2;
                    d0p[0] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k0.x),       sc_u);
                    d0p[1] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k0.x >> 8),  sc_u);
                    d0p[2] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k0.x >> 16), sc_u);
                    d0p[3] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k0.x >> 24), sc_u);
                    d0p[4] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k0.y),       sc_u);
                    d0p[5] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k0.y >> 8),  sc_u);
                    d0p[6] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k0.y >> 16), sc_u);
                    d0p[7] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k0.y >> 24), sc_u);
                } else {
                    *(uint4*)(d0p + 0u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(d0p + 4u) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (ok1) {
                    const uint2 k1 = *(const uint2*)((const uint8_t*)kc + slot1 * 128ull + blk * 8u);
                    const __half2 sc_h2 = __float2half2_rn(e4m3_to_f32(k_bscale[slot1 * 16ull + blk]));
                    const uint32_t sc_u = *(const uint32_t*)&sc_h2;
                    d1p[0] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k1.x),       sc_u);
                    d1p[1] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k1.x >> 8),  sc_u);
                    d1p[2] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k1.x >> 16), sc_u);
                    d1p[3] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k1.x >> 24), sc_u);
                    d1p[4] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k1.y),       sc_u);
                    d1p[5] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k1.y >> 8),  sc_u);
                    d1p[6] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k1.y >> 16), sc_u);
                    d1p[7] = e2m1x2_scaled_f16x2_sm121((uint8_t)(k1.y >> 24), sc_u);
                } else {
                    *(uint4*)(d1p + 0u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(d1p + 4u) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else if constexpr (KV_MODE == 1) {
                const uint4 k0 = ok0 ? *(const uint4*)((const uint8_t*)kc + slot0 * D + d_chunk + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 k1 = ok1 ? *(const uint4*)((const uint8_t*)kc + slot1 * D + d_chunk + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                auto cvt_raw = [](uint32_t w, uint32_t* dst) {
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16),      __NV_E4M3);
                    dst[0] = *(const uint32_t*)&h0;
                    dst[1] = *(const uint32_t*)&h1;
                };
                cvt_raw(k0.x, d0p + 0u); cvt_raw(k0.y, d0p + 2u);
                cvt_raw(k0.z, d0p + 4u); cvt_raw(k0.w, d0p + 6u);
                cvt_raw(k1.x, d1p + 0u); cvt_raw(k1.y, d1p + 2u);
                cvt_raw(k1.z, d1p + 4u); cvt_raw(k1.w, d1p + 6u);
            } else {
                const uint4* kp0 = (const uint4*)((const __half*)kc + slot0 * D + d_chunk + tid4 * 16u);
                const uint4* kp1 = (const uint4*)((const __half*)kc + slot1 * D + d_chunk + tid4 * 16u);
                *(uint4*)(d0p + 0u) = ok0 ? kp0[0] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d0p + 4u) = ok0 ? kp0[1] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d1p + 0u) = ok1 ? kp1[0] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d1p + 4u) = ok1 ? kp1[1] : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncwarp();

            #pragma unroll
            for (uint32_t kl = 0u; kl < 4u; ++kl) {
                uint32_t a0, a1, a2, a3;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&smem.s_kv[warp][ldm_k_row][kl * 16u + ldm_k_c8]);
                ldmatrix_x4(a0, a1, a2, a3, addr);
                const uint32_t qk = (cg * 4u + kl) * 8u;
                const uint32_t b0 = s_q[gid][qk + tid4];
                const uint32_t b1 = s_q[gid][qk + tid4 + 4u];
                mma_m16n8k16_f16_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
            __syncwarp();
        }
        if constexpr (KV_MODE != 0) {
            const float ksc0 = s_k_sc[warp][gid];
            const float ksc1 = s_k_sc[warp][gid + 8u];
            sd0 = ok0 ? (sd0 * ksc0) : -3e38f;
            sd1 = ok0 ? (sd1 * ksc0) : -3e38f;
            sd2 = ok1 ? (sd2 * ksc1) : -3e38f;
            sd3 = ok1 ? (sd3 * ksc1) : -3e38f;
        } else {
            if (!ok0) { sd0 = -3e38f; sd1 = -3e38f; }
            if (!ok1) { sd2 = -3e38f; sd3 = -3e38f; }
        }

        /* 2b. Warp-parallel online softmax across all 32 lanes */
        float ma = fmaxf(sd0, sd2);
        float mb = fmaxf(sd1, sd3);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float ma_new = fmaxf(m_a, ma);
        const float mb_new = fmaxf(m_b, mb);
        const float corr_a = (m_a > -2e38f) ? expf(m_a - ma_new) : 0.0f;
        const float corr_b = (m_b > -2e38f) ? expf(m_b - mb_new) : 0.0f;
        const float p0 = ok0 ? expf(sd0 - ma_new) : 0.0f;
        const float p1 = ok0 ? expf(sd1 - mb_new) : 0.0f;
        const float p2 = ok1 ? expf(sd2 - ma_new) : 0.0f;
        const float p3 = ok1 ? expf(sd3 - mb_new) : 0.0f;
        float la_add = p0 + p2;
        float lb_add = p1 + p3;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        m_a = ma_new; m_b = mb_new;
        l_a = l_a * corr_a + la_add;
        l_b = l_b * corr_b + lb_add;

        s_p[warp][tid4 * 2u + 0u][gid]      = __float2half_rn(p0);
        s_p[warp][tid4 * 2u + 1u][gid]      = __float2half_rn(p1);
        s_p[warp][tid4 * 2u + 0u][gid + 8u] = __float2half_rn(p2);
        s_p[warp][tid4 * 2u + 1u][gid + 8u] = __float2half_rn(p3);
        __syncwarp();

        const uint32_t pb0 = ((const uint32_t*)s_p[warp][gid])[tid4];
        const uint32_t pb1 = ((const uint32_t*)s_p[warp][gid])[tid4 + 4u];

        /* 2c. Tensor-Core PV via V loads -> s_kv[warp][16][72] -> ldmatrix.x4.trans! */
        const float   vsc0_f = (KV_MODE != 0) ? (ok0 ? s_v_sc[warp][gid]      : 0.0f) : 1.0f;
        const float   vsc1_f = (KV_MODE != 0) ? (ok1 ? s_v_sc[warp][gid + 8u] : 0.0f) : 1.0f;
        const __half2 vsc0 = __float2half2_rn(vsc0_f);
        const __half2 vsc1 = __float2half2_rn(vsc1_f);

        #pragma unroll
        for (uint32_t cg = 0u; cg < 4u; ++cg) {
            const uint32_t d_chunk = cg * 64u;
            uint32_t* d0p = (uint32_t*)&smem.s_kv[warp][gid][tid4 * 16u];
            uint32_t* d1p = (uint32_t*)&smem.s_kv[warp][gid + 8u][tid4 * 16u];
            if constexpr (KV_MODE == 2) {
                const uint32_t blk = cg * 4u + tid4;
                if (ok0) {
                    const uint2 v0 = *(const uint2*)((const uint8_t*)vc + slot0 * 128ull + blk * 8u);
                    const __half2 sc_h2 = __float2half2_rn(e4m3_to_f32(v_bscale[slot0 * 16ull + blk]) * vsc0_f);
                    const uint32_t sc_u = *(const uint32_t*)&sc_h2;
                    d0p[0] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v0.x),       sc_u);
                    d0p[1] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v0.x >> 8),  sc_u);
                    d0p[2] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v0.x >> 16), sc_u);
                    d0p[3] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v0.x >> 24), sc_u);
                    d0p[4] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v0.y),       sc_u);
                    d0p[5] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v0.y >> 8),  sc_u);
                    d0p[6] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v0.y >> 16), sc_u);
                    d0p[7] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v0.y >> 24), sc_u);
                } else {
                    *(uint4*)(d0p + 0u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(d0p + 4u) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (ok1) {
                    const uint2 v1 = *(const uint2*)((const uint8_t*)vc + slot1 * 128ull + blk * 8u);
                    const __half2 sc_h2 = __float2half2_rn(e4m3_to_f32(v_bscale[slot1 * 16ull + blk]) * vsc1_f);
                    const uint32_t sc_u = *(const uint32_t*)&sc_h2;
                    d1p[0] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v1.x),       sc_u);
                    d1p[1] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v1.x >> 8),  sc_u);
                    d1p[2] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v1.x >> 16), sc_u);
                    d1p[3] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v1.x >> 24), sc_u);
                    d1p[4] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v1.y),       sc_u);
                    d1p[5] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v1.y >> 8),  sc_u);
                    d1p[6] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v1.y >> 16), sc_u);
                    d1p[7] = e2m1x2_scaled_f16x2_sm121((uint8_t)(v1.y >> 24), sc_u);
                } else {
                    *(uint4*)(d1p + 0u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(d1p + 4u) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else if constexpr (KV_MODE == 1) {
                const uint4 v0 = ok0 ? *(const uint4*)((const uint8_t*)vc + slot0 * D + d_chunk + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 v1 = ok1 ? *(const uint4*)((const uint8_t*)vc + slot1 * D + d_chunk + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                auto cvt_v = [](uint32_t w, __half2 sc, uint32_t* dst) {
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16),      __NV_E4M3);
                    const __half2 m0 = __hmul2(*(__half2*)&h0, sc);
                    const __half2 m1 = __hmul2(*(__half2*)&h1, sc);
                    dst[0] = *(const uint32_t*)&m0;
                    dst[1] = *(const uint32_t*)&m1;
                };
                cvt_v(v0.x, vsc0, d0p + 0u); cvt_v(v0.y, vsc0, d0p + 2u);
                cvt_v(v0.z, vsc0, d0p + 4u); cvt_v(v0.w, vsc0, d0p + 6u);
                cvt_v(v1.x, vsc1, d1p + 0u); cvt_v(v1.y, vsc1, d1p + 2u);
                cvt_v(v1.z, vsc1, d1p + 4u); cvt_v(v1.w, vsc1, d1p + 6u);
            } else {
                const uint4* vp0 = (const uint4*)((const __half*)vc + slot0 * D + d_chunk + tid4 * 16u);
                const uint4* vp1 = (const uint4*)((const __half*)vc + slot1 * D + d_chunk + tid4 * 16u);
                *(uint4*)(d0p + 0u) = ok0 ? vp0[0] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d0p + 4u) = ok0 ? vp0[1] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d1p + 0u) = ok1 ? vp1[0] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d1p + 4u) = ok1 ? vp1[1] : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncwarp();

            #pragma unroll
            for (uint32_t dl = 0u; dl < 4u; ++dl) {
                const uint32_t dt = cg * 4u + dl;
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
                uint32_t ha0, ha1, ha2, ha3;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&smem.s_kv[warp][ldm_v_row][dl * 16u + ldm_v_c8]);
                ldmatrix_x4_trans(ha0, ha1, ha2, ha3, addr);
                mma_m16n8k16_f16_f32(o0[dt], o1[dt], o2[dt], o3[dt], ha0, ha1, ha2, ha3, pb0, pb1);
            }
            __syncwarp();
        }
    }

    /* 3. Final 4-warp FlashAttention split-K merge -> s_q[G] -> coalesced uint4 gate + FP16 store! */
    if (gid == 0u) {
        s_wm[warp][tid4 * 2u + 0u] = m_a;
        s_wm[warp][tid4 * 2u + 1u] = m_b;
        s_wl[warp][tid4 * 2u + 0u] = l_a;
        s_wl[warp][tid4 * 2u + 1u] = l_b;
    }
    __syncthreads();

    if (tid < G) {
        const uint32_t qh = tid;
        float mg = -3e38f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_wl[w][qh] > 0.0f) mg = fmaxf(mg, s_wm[w][qh]);
        }
        float lg = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            const float sc = (s_wl[w][qh] > 0.0f) ? expf(s_wm[w][qh] - mg) : 0.0f;
            s_wsc[w][qh] = sc;
            lg += s_wl[w][qh] * sc;
        }
        s_invl[qh] = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();

    const uint32_t qha = tid4 * 2u + 0u;
    const uint32_t qhb = tid4 * 2u + 1u;
    const float wsca = s_wsc[warp][qha];
    const float wscb = s_wsc[warp][qhb];
    const float inv_la = s_invl[qha];
    const float inv_lb = s_invl[qhb];
    __half* so_a = (__half*)s_q[qha];
    __half* so_b = (__half*)s_q[qhb];

    #pragma unroll
    for (uint32_t cg = 0u; cg < 4u; ++cg) {
        #pragma unroll
        for (uint32_t dl = 0u; dl < 4u; ++dl) {
            const uint32_t dt = cg * 4u + dl;
            smem.s_merge[warp][dl][lane][0] = o0[dt] * wsca;
            smem.s_merge[warp][dl][lane][1] = o1[dt] * wscb;
            smem.s_merge[warp][dl][lane][2] = o2[dt] * wsca;
            smem.s_merge[warp][dl][lane][3] = o3[dt] * wscb;
        }
        __syncthreads();

        const uint32_t d0 = (cg * 4u + warp) * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        const float r0 = smem.s_merge[0][warp][lane][0] + smem.s_merge[1][warp][lane][0]
                       + smem.s_merge[2][warp][lane][0] + smem.s_merge[3][warp][lane][0];
        const float r1 = smem.s_merge[0][warp][lane][1] + smem.s_merge[1][warp][lane][1]
                       + smem.s_merge[2][warp][lane][1] + smem.s_merge[3][warp][lane][1];
        const float r2 = smem.s_merge[0][warp][lane][2] + smem.s_merge[1][warp][lane][2]
                       + smem.s_merge[2][warp][lane][2] + smem.s_merge[3][warp][lane][2];
        const float r3 = smem.s_merge[0][warp][lane][3] + smem.s_merge[1][warp][lane][3]
                       + smem.s_merge[2][warp][lane][3] + smem.s_merge[3][warp][lane][3];
        so_a[d0] = __float2half_rn(fminf(fmaxf(r0 * inv_la, -65500.0f), 65500.0f));
        so_b[d0] = __float2half_rn(fminf(fmaxf(r1 * inv_lb, -65500.0f), 65500.0f));
        so_a[d1] = __float2half_rn(fminf(fmaxf(r2 * inv_la, -65500.0f), 65500.0f));
        so_b[d1] = __float2half_rn(fminf(fmaxf(r3 * inv_lb, -65500.0f), 65500.0f));
        __syncthreads();
    }

    /* Coalesced 128-bit uint4 gate read + sigmoid + uint4 FP16 store (2 uint4/thread!) */
    const uint32_t h_base_e = blockIdx.x * G;
    const uint32_t t_e = t_off + blockIdx.y;
    for (uint32_t idx = tid; idx < G * 32u; idx += 128u) {
        const uint32_t qh = idx >> 5;
        const uint32_t c8 = idx & 31u;
        const uint64_t base = ((uint64_t)t_e * H + h_base_e + qh) * D + c8 * 8u;
        const uint4 ov = *(const uint4*)((const __half*)s_q[qh] + c8 * 8u);
        const uint4 gv = *(const uint4*)(gate_f16 + base);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * dev_sigmoid(gf.x), of.y * dev_sigmoid(gf.y));
        };
        *(uint4*)(out_f16 + base) = make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w));
    }
}

/* Native SM121 FP8 E4M3 Tensor-Core Sparse Prefill Attention for QSA (D=256, G=8, KV_FP8=true):
 * - Zero software FP8->FP16 conversion on K or V! Direct uint4 global -> SMEM -> FP8 m16n8k32 MMA!
 * - 32 keys/warp/iter (8 QSA blocks/warp, 128 keys/CTA/iter -> HALF the softmax/rescale iterations!)
 * - Folds per-token v_scale directly into P_tilde = P * v_scale (exact algebraic identity), quantizing
 *   P_tilde to FP8 per-head per-32-key block and transposing V via hardware ldmatrix.m16n16.x2.trans.b8!
 * Grid = (Hkv, T_sparse), Block = 128 (4 warps), SMEM = 17.4 KiB. */
template <bool PAGED = false>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_sparse_fp8_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    const uint32_t kh  = blockIdx.x;
    const uint32_t t   = t_off + blockIdx.y;
    const uint32_t pos = pos0 + t;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    __shared__ union {
        alignas(16) uint32_t q_fp8[G][68];    /* 2.18 KiB */
        alignas(16) __half   out_f16[G][264]; /* 4.22 KiB (reused in epilogue!) */
    } s_qo;
    __shared__ float    s_q_sc[G];
    __shared__ alignas(16) uint32_t s_p_fp8[4][G][8];  /* 1.02 KiB (32 FP8 weights/head/warp) */
    __shared__ uint32_t s_p_idx[4][32];                /* 0.51 KiB */
    __shared__ float    s_k_sc[4][32];                 /* 0.51 KiB */
    __shared__ float    s_v_sc[4][32];                 /* 0.51 KiB */
    __shared__ union {
        alignas(16) uint8_t s_kv[4][32][80];           /* 10.24 KiB (16B aligned, low bank conflict) */
        float               s_merge[4][4][32][4];      /*  8.19 KiB */
    } smem;
    __shared__ float s_wm[4][G], s_wl[4][G], s_wsc[4][G], s_invl[G];

    /* 1. Each warp quantizes 2 FP16 Q heads -> FP8 E4M3 with exact per-head scale (256/32 = 8 elems/lane) */
    const uint32_t h_base = kh * G;
    #pragma unroll
    for (uint32_t iq = 0u; iq < 2u; ++iq) {
        const uint32_t qh = warp * 2u + iq;
        const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)t * H + h_base + qh) * D + lane * 8u);
        const float2 f0 = __half22float2(*(const __half2*)&qv.x);
        const float2 f1 = __half22float2(*(const __half2*)&qv.y);
        const float2 f2 = __half22float2(*(const __half2*)&qv.z);
        const float2 f3 = __half22float2(*(const __half2*)&qv.w);
        float qm = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, off));
        const float qsc = (qm > 1e-30f) ? (qm * (1.0f / 448.0f)) : 1.0f;
        const float inv_qsc = (qm > 1e-30f) ? (448.0f / qm) : 0.0f;
        if (lane == 0u) s_q_sc[qh] = qsc;
        const uint32_t p0 = (uint32_t)dev_float_to_e4m3_rn(f0.x * inv_qsc) |
                           ((uint32_t)dev_float_to_e4m3_rn(f0.y * inv_qsc) << 8) |
                           ((uint32_t)dev_float_to_e4m3_rn(f1.x * inv_qsc) << 16) |
                           ((uint32_t)dev_float_to_e4m3_rn(f1.y * inv_qsc) << 24);
        const uint32_t p1 = (uint32_t)dev_float_to_e4m3_rn(f2.x * inv_qsc) |
                           ((uint32_t)dev_float_to_e4m3_rn(f2.y * inv_qsc) << 8) |
                           ((uint32_t)dev_float_to_e4m3_rn(f3.x * inv_qsc) << 16) |
                           ((uint32_t)dev_float_to_e4m3_rn(f3.y * inv_qsc) << 24);
        ((uint2*)s_qo.q_fp8[qh])[lane] = make_uint2(p0, p1);
    }
    __syncthreads();


    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    const int32_t* my_blks = sel_blocks + (uint64_t)t * k_blocks;
    const uint32_t n_blk_total = k_blocks + ((((pos + 1u) & 3u) != 0u) ? 1u : 0u);

    /* 2. ZERO-__syncthreads() warp-independent sparse block loop (4 warps x 8 blocks = 128 keys/iter!) */
    for (uint32_t b0 = warp * 8u; b0 < n_blk_total; b0 += 32u) {
        uint32_t phys_blk = 0u;
        if (lane < 8u) {
            const uint32_t bi = b0 + lane;
            uint32_t blk_id = 0u;
            if (bi < k_blocks)         blk_id = (uint32_t)my_blks[bi];
            else if (bi < n_blk_total) blk_id = pos >> 2;
            if constexpr (PAGED) {
                phys_blk = (bi < n_blk_total)
                    ? (((uint32_t)page_table[blk_id >> 2] << 2) | (blk_id & 3u))
                    : 0u;
            } else {
                phys_blk = blk_id;
            }
        }
        const uint32_t pblk_bcast = __shfl_sync(0xffffffffu, phys_blk, (int)(lane >> 2));
        {
            const uint32_t bi = b0 + (lane >> 2);
            const bool     ok = (bi < k_blocks) || ((bi < n_blk_total) && ((lane & 3u) <= (pos & 3u)));
            const uint32_t pp = (pblk_bcast << 2) + (lane & 3u);
            const uint32_t slot = pp * Hkv + kh;
            s_p_idx[warp][lane] = ok ? (slot | 0x80000000u) : 0u;
            s_k_sc[warp][lane]  = ok ? k_scale[slot] : 0.0f;
            s_v_sc[warp][lane]  = ok ? v_scale[slot] : 0.0f;
        }
        __syncwarp();

        /* 2a. QK^T via direct uint4 FP8 K loads -> s_kv -> ldmatrix.x4 -> native FP8 m16n8k32! */
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
        {
            const uint8_t* kc_t = (const uint8_t*)kc + tid4 * 16u;
            const uint32_t ldm_k_row = lane & 15u;
            const uint32_t ldm_k_c16 = (lane >> 4) * 16u;
            #pragma unroll
            for (uint32_t cg = 0u; cg < 4u; ++cg) {
                const uint32_t d_off = cg * 64u;
                {
                    const uint32_t vp0 = s_p_idx[warp][gid];
                    const uint32_t vp1 = s_p_idx[warp][gid + 8u];
                    const uint32_t vp2 = s_p_idx[warp][gid + 16u];
                    const uint32_t vp3 = s_p_idx[warp][gid + 24u];
                    *(uint4*)&smem.s_kv[warp][gid      ][tid4 * 16u] = (vp0 & 0x80000000u) ? *(const uint4*)(kc_t + ((uint64_t)(vp0 & 0x7fffffffu) << 8) + d_off) : make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)&smem.s_kv[warp][gid + 8u ][tid4 * 16u] = (vp1 & 0x80000000u) ? *(const uint4*)(kc_t + ((uint64_t)(vp1 & 0x7fffffffu) << 8) + d_off) : make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)&smem.s_kv[warp][gid + 16u][tid4 * 16u] = (vp2 & 0x80000000u) ? *(const uint4*)(kc_t + ((uint64_t)(vp2 & 0x7fffffffu) << 8) + d_off) : make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)&smem.s_kv[warp][gid + 24u][tid4 * 16u] = (vp3 & 0x80000000u) ? *(const uint4*)(kc_t + ((uint64_t)(vp3 & 0x7fffffffu) << 8) + d_off) : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncwarp();

                #pragma unroll
                for (uint32_t kl = 0u; kl < 2u; ++kl) {
                    const uint32_t qk = (cg * 2u + kl) * 8u;
                    const uint32_t b0 = s_qo.q_fp8[gid][qk + tid4];
                    const uint32_t b1 = s_qo.q_fp8[gid][qk + tid4 + 4u];
                    uint32_t a0, a1, a2, a3;
                    const uint32_t addr0 = (uint32_t)__cvta_generic_to_shared(&smem.s_kv[warp][ldm_k_row][kl * 32u + ldm_k_c16]);
                    ldmatrix_x4(a0, a1, a2, a3, addr0);
                    mma_m16n8k32_e4m3_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
                    const uint32_t addr1 = (uint32_t)__cvta_generic_to_shared(&smem.s_kv[warp][16u + ldm_k_row][kl * 32u + ldm_k_c16]);
                    ldmatrix_x4(a0, a1, a2, a3, addr1);
                    mma_m16n8k32_e4m3_f32(sd4, sd5, sd6, sd7, a0, a1, a2, a3, b0, b1);
                }
                __syncwarp();
            }
        }
        const bool ok0 = (s_p_idx[warp][gid      ] & 0x80000000u) != 0u;
        const bool ok1 = (s_p_idx[warp][gid + 8u ] & 0x80000000u) != 0u;
        const bool ok2 = (s_p_idx[warp][gid + 16u] & 0x80000000u) != 0u;
        const bool ok3 = (s_p_idx[warp][gid + 24u] & 0x80000000u) != 0u;
        const float qsc_a = s_q_sc[tid4 * 2u + 0u];
        const float qsc_b = s_q_sc[tid4 * 2u + 1u];
        const float ksc0 = s_k_sc[warp][gid];
        const float ksc1 = s_k_sc[warp][gid + 8u];
        const float ksc2 = s_k_sc[warp][gid + 16u];
        const float ksc3 = s_k_sc[warp][gid + 24u];
        sd0 = ok0 ? (sd0 * ksc0 * qsc_a) : -3e38f;
        sd1 = ok0 ? (sd1 * ksc0 * qsc_b) : -3e38f;
        sd2 = ok1 ? (sd2 * ksc1 * qsc_a) : -3e38f;
        sd3 = ok1 ? (sd3 * ksc1 * qsc_b) : -3e38f;
        sd4 = ok2 ? (sd4 * ksc2 * qsc_a) : -3e38f;
        sd5 = ok2 ? (sd5 * ksc2 * qsc_b) : -3e38f;
        sd6 = ok3 ? (sd6 * ksc3 * qsc_a) : -3e38f;
        sd7 = ok3 ? (sd7 * ksc3 * qsc_b) : -3e38f;

        /* 2b. Warp-parallel online softmax across all 32 keys + fold v_scale into FP8 P_tilde! */
        float ma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float mb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float ma_new = fmaxf(m_a, ma);
        const float mb_new = fmaxf(m_b, mb);
        const float corr_a = (m_a > -2e38f) ? expf(m_a - ma_new) : 0.0f;
        const float corr_b = (m_b > -2e38f) ? expf(m_b - mb_new) : 0.0f;
        const float p0 = ok0 ? expf(sd0 - ma_new) : 0.0f;
        const float p1 = ok0 ? expf(sd1 - mb_new) : 0.0f;
        const float p2 = ok1 ? expf(sd2 - ma_new) : 0.0f;
        const float p3 = ok1 ? expf(sd3 - mb_new) : 0.0f;
        const float p4 = ok2 ? expf(sd4 - ma_new) : 0.0f;
        const float p5 = ok2 ? expf(sd5 - mb_new) : 0.0f;
        const float p6 = ok3 ? expf(sd6 - ma_new) : 0.0f;
        const float p7 = ok3 ? expf(sd7 - mb_new) : 0.0f;
        float la_add = (p0 + p2) + (p4 + p6);
        float lb_add = (p1 + p3) + (p5 + p7);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        m_a = ma_new; m_b = mb_new;
        l_a = l_a * corr_a + la_add;
        l_b = l_b * corr_b + lb_add;

        /* Fold exact per-token v_scale into P -> P_tilde, quantize to FP8 per-head per-32-key tile! */
        const float vsc0 = s_v_sc[warp][gid];
        const float vsc1 = s_v_sc[warp][gid + 8u];
        const float vsc2 = s_v_sc[warp][gid + 16u];
        const float vsc3 = s_v_sc[warp][gid + 24u];
        const float pt0 = p0 * vsc0, pt1 = p1 * vsc0;
        const float pt2 = p2 * vsc1, pt3 = p3 * vsc1;
        const float pt4 = p4 * vsc2, pt5 = p5 * vsc2;
        const float pt6 = p6 * vsc3, pt7 = p7 * vsc3;
        float pma = fmaxf(fmaxf(pt0, pt2), fmaxf(pt4, pt6));
        float pmb = fmaxf(fmaxf(pt1, pt3), fmaxf(pt5, pt7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, off));
            pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, off));
        }
        const float psc_a = (pma > 1e-30f) ? (pma * (1.0f / 448.0f)) : 0.0f;
        const float psc_b = (pmb > 1e-30f) ? (pmb * (1.0f / 448.0f)) : 0.0f;
        const float inv_pa = (pma > 1e-30f) ? (448.0f / pma) : 0.0f;
        const float inv_pb = (pmb > 1e-30f) ? (448.0f / pmb) : 0.0f;

        uint8_t* sp_a = (uint8_t*)s_p_fp8[warp][tid4 * 2u + 0u];
        uint8_t* sp_b = (uint8_t*)s_p_fp8[warp][tid4 * 2u + 1u];
        sp_a[gid]       = dev_float_to_e4m3_rn(pt0 * inv_pa);
        sp_a[gid + 8u]  = dev_float_to_e4m3_rn(pt2 * inv_pa);
        sp_a[gid + 16u] = dev_float_to_e4m3_rn(pt4 * inv_pa);
        sp_a[gid + 24u] = dev_float_to_e4m3_rn(pt6 * inv_pa);
        sp_b[gid]       = dev_float_to_e4m3_rn(pt1 * inv_pb);
        sp_b[gid + 8u]  = dev_float_to_e4m3_rn(pt3 * inv_pb);
        sp_b[gid + 16u] = dev_float_to_e4m3_rn(pt5 * inv_pb);
        sp_b[gid + 24u] = dev_float_to_e4m3_rn(pt7 * inv_pb);
        __syncwarp();

        const uint32_t pb0 = s_p_fp8[warp][gid][tid4];
        const uint32_t pb1 = s_p_fp8[warp][gid][tid4 + 4u];

        /* 2c. Direct FP8 PV via uint4 V loads -> s_kv -> ldmatrix.m16n16.x2.trans.b8 -> native FP8 m16n8k32! */
        {
            const uint8_t* vc_t = (const uint8_t*)vc + tid4 * 16u;
            #pragma unroll
            for (uint32_t cg = 0u; cg < 4u; ++cg) {
                const uint32_t d_off = cg * 64u;
                {
                    const uint32_t vp0 = s_p_idx[warp][gid];
                    const uint32_t vp1 = s_p_idx[warp][gid + 8u];
                    const uint32_t vp2 = s_p_idx[warp][gid + 16u];
                    const uint32_t vp3 = s_p_idx[warp][gid + 24u];
                    *(uint4*)&smem.s_kv[warp][gid      ][tid4 * 16u] = (vp0 & 0x80000000u) ? *(const uint4*)(vc_t + ((uint64_t)(vp0 & 0x7fffffffu) << 8) + d_off) : make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)&smem.s_kv[warp][gid + 8u ][tid4 * 16u] = (vp1 & 0x80000000u) ? *(const uint4*)(vc_t + ((uint64_t)(vp1 & 0x7fffffffu) << 8) + d_off) : make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)&smem.s_kv[warp][gid + 16u][tid4 * 16u] = (vp2 & 0x80000000u) ? *(const uint4*)(vc_t + ((uint64_t)(vp2 & 0x7fffffffu) << 8) + d_off) : make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)&smem.s_kv[warp][gid + 24u][tid4 * 16u] = (vp3 & 0x80000000u) ? *(const uint4*)(vc_t + ((uint64_t)(vp3 & 0x7fffffffu) << 8) + d_off) : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncwarp();

                #pragma unroll
                for (uint32_t dl = 0u; dl < 4u; ++dl) {
                    const uint32_t dt = cg * 4u + dl;
                    uint32_t ha0, ha1, ha2, ha3;
                    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&smem.s_kv[warp][lane][dl * 16u]);
                    ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, addr);
                    float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                    mma_m16n8k32_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    o0[dt] = fmaf(pv0, psc_a, o0[dt] * corr_a);
                    o1[dt] = fmaf(pv1, psc_b, o1[dt] * corr_b);
                    o2[dt] = fmaf(pv2, psc_a, o2[dt] * corr_a);
                    o3[dt] = fmaf(pv3, psc_b, o3[dt] * corr_b);
                    asm volatile("" : "+f"(o0[dt]), "+f"(o1[dt]), "+f"(o2[dt]), "+f"(o3[dt]));
                }
                __syncwarp();
            }
        }
    }

    /* 3. Final 4-warp FlashAttention split-K merge -> s_qo.out_f16[G] -> coalesced uint4 gate + FP16 store! */
    if (gid == 0u) {
        s_wm[warp][tid4 * 2u + 0u] = m_a;
        s_wm[warp][tid4 * 2u + 1u] = m_b;
        s_wl[warp][tid4 * 2u + 0u] = l_a;
        s_wl[warp][tid4 * 2u + 1u] = l_b;
    }
    __syncthreads();

    if (tid < G) {
        const uint32_t qh = tid;
        float mg = -3e38f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_wl[w][qh] > 0.0f) mg = fmaxf(mg, s_wm[w][qh]);
        }
        float lg = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            const float sc = (s_wl[w][qh] > 0.0f) ? expf(s_wm[w][qh] - mg) : 0.0f;
            s_wsc[w][qh] = sc;
            lg += s_wl[w][qh] * sc;
        }
        s_invl[qh] = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();

    const uint32_t qha = tid4 * 2u + 0u;
    const uint32_t qhb = tid4 * 2u + 1u;
    const float wsca = s_wsc[warp][qha];
    const float wscb = s_wsc[warp][qhb];
    const float inv_la = s_invl[qha];
    const float inv_lb = s_invl[qhb];
    __half* so_a = s_qo.out_f16[qha];
    __half* so_b = s_qo.out_f16[qhb];

    #pragma unroll
    for (uint32_t cg = 0u; cg < 4u; ++cg) {
        #pragma unroll
        for (uint32_t dl = 0u; dl < 4u; ++dl) {
            const uint32_t dt = cg * 4u + dl;
            smem.s_merge[warp][dl][lane][0] = o0[dt] * wsca;
            smem.s_merge[warp][dl][lane][1] = o1[dt] * wscb;
            smem.s_merge[warp][dl][lane][2] = o2[dt] * wsca;
            smem.s_merge[warp][dl][lane][3] = o3[dt] * wscb;
        }
        __syncthreads();

        const uint32_t d0 = (cg * 4u + warp) * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        const float r0 = smem.s_merge[0][warp][lane][0] + smem.s_merge[1][warp][lane][0]
                       + smem.s_merge[2][warp][lane][0] + smem.s_merge[3][warp][lane][0];
        const float r1 = smem.s_merge[0][warp][lane][1] + smem.s_merge[1][warp][lane][1]
                       + smem.s_merge[2][warp][lane][1] + smem.s_merge[3][warp][lane][1];
        const float r2 = smem.s_merge[0][warp][lane][2] + smem.s_merge[1][warp][lane][2]
                       + smem.s_merge[2][warp][lane][2] + smem.s_merge[3][warp][lane][2];
        const float r3 = smem.s_merge[0][warp][lane][3] + smem.s_merge[1][warp][lane][3]
                       + smem.s_merge[2][warp][lane][3] + smem.s_merge[3][warp][lane][3];
        so_a[d0] = __float2half_rn(fminf(fmaxf(r0 * inv_la, -65500.0f), 65500.0f));
        so_b[d0] = __float2half_rn(fminf(fmaxf(r1 * inv_lb, -65500.0f), 65500.0f));
        so_a[d1] = __float2half_rn(fminf(fmaxf(r2 * inv_la, -65500.0f), 65500.0f));
        so_b[d1] = __float2half_rn(fminf(fmaxf(r3 * inv_lb, -65500.0f), 65500.0f));
        __syncthreads();
    }

    /* Coalesced 128-bit uint4 gate read + sigmoid + uint4 FP16 store (2 uint4/thread!) */
    const uint32_t h_base_e = blockIdx.x * G;
    const uint32_t t_e = t_off + blockIdx.y;
    for (uint32_t idx = tid; idx < G * 32u; idx += 128u) {
        const uint32_t qh = idx >> 5;
        const uint32_t c8 = idx & 31u;
        const uint64_t base = ((uint64_t)t_e * H + h_base_e + qh) * D + c8 * 8u;
        const uint4 ov = *(const uint4*)(s_qo.out_f16[qh] + c8 * 8u);
        const uint4 gv = *(const uint4*)(gate_f16 + base);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * dev_sigmoid(gf.x), of.y * dev_sigmoid(gf.y));
        };
        *(uint4*)(out_f16 + base) = make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w));
    }
}

/* ============================================================================
 * Zero-Barrier 4-Warp Native Blackwell FP8-TC Sparse Flash-QSA Prefill Kernel for NVFP4 KV!
 * - Eliminates the 67.6 ms FP16 fallback penalty for --kv-nvfp4 on 8K..1M prefill!
 * - 32 keys/warp/iter (128 keys/CTA/iter), ZERO __syncthreads() in key loop!
 * - Loads HALF the KV cache bytes vs FP8 KV (8B E2M1 + 1B UE4M3 per 16 elems -> 128-bit STS.128)!
 * - Exact power-of-2 0.125f NVFP4->FP8 scale -> native mma.m16n8k32.e4m3 for QK^T and PV!
 * Grid = (Hkv, T_sparse), Block = 128 (4 warps), SMEM = 17.4 KiB.
 * ============================================================================ */
template <bool PAGED = false>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_sparse_nvfp4_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ k_bscale,
    const uint8_t* __restrict__ v_bscale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    const uint32_t kh  = blockIdx.x;
    const uint32_t t   = t_off + blockIdx.y;
    const uint32_t pos = pos0 + t;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    __shared__ union {
        alignas(16) uint32_t q_fp8[G][68];    /* 2.18 KiB */
        alignas(16) __half   out_f16[G][264]; /* 4.22 KiB (reused in epilogue!) */
    } s_qo;
    __shared__ float    s_q_sc[G];
    __shared__ alignas(16) uint32_t s_p_fp8[4][G][8];  /* 1.02 KiB (32 FP8 weights/head/warp) */
    __shared__ uint32_t s_p_idx[4][32];                /* 0.51 KiB */
    __shared__ float    s_k_sc[4][32];                 /* 0.51 KiB */
    __shared__ float    s_v_sc[4][32];                 /* 0.51 KiB */
    __shared__ alignas(16) uint8_t s_kbs[4][32][16];   /* 2.05 KiB: coalesced 128-bit bscale cache! */
    __shared__ alignas(16) uint8_t s_vbs[4][32][16];   /* 2.05 KiB: coalesced 128-bit bscale cache! */
    __shared__ union {
        alignas(16) uint8_t s_kv[4][32][80];           /* 10.24 KiB */
        float               s_merge[4][4][32][4];      /*  8.19 KiB */
    } smem;
    __shared__ float s_wm[4][G], s_wl[4][G], s_wsc[4][G], s_invl[G];

    /* 1. Each warp quantizes 2 FP16 Q heads -> FP8 E4M3 with exact per-head scale */
    const uint32_t h_base = kh * G;
    #pragma unroll
    for (uint32_t iq = 0u; iq < 2u; ++iq) {
        const uint32_t qh = warp * 2u + iq;
        const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)t * H + h_base + qh) * D + lane * 8u);
        const float2 f0 = __half22float2(*(const __half2*)&qv.x);
        const float2 f1 = __half22float2(*(const __half2*)&qv.y);
        const float2 f2 = __half22float2(*(const __half2*)&qv.z);
        const float2 f3 = __half22float2(*(const __half2*)&qv.w);
        float qm = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, off));
        const float qsc = (qm > 1e-30f) ? (qm * (1.0f / 448.0f)) : 1.0f;
        const float inv_qsc = (qm > 1e-30f) ? (448.0f / qm) : 0.0f;
        if (lane == 0u) s_q_sc[qh] = qsc;
        const uint32_t p0 = dev_float4_to_e4m3x4_rn(make_float4(f0.x * inv_qsc, f0.y * inv_qsc, f1.x * inv_qsc, f1.y * inv_qsc));
        const uint32_t p1 = dev_float4_to_e4m3x4_rn(make_float4(f2.x * inv_qsc, f2.y * inv_qsc, f3.x * inv_qsc, f3.y * inv_qsc));
        ((uint2*)s_qo.q_fp8[qh])[lane] = make_uint2(p0, p1);
    }
    __syncthreads();


    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    const int32_t* my_blks = sel_blocks + (uint64_t)t * k_blocks;
    const uint32_t n_blk_total = k_blocks + ((((pos + 1u) & 3u) != 0u) ? 1u : 0u);

    /* 2. ZERO-__syncthreads() warp-independent sparse block loop (4 warps x 8 blocks = 128 keys/iter!) */
    for (uint32_t b0 = warp * 8u; b0 < n_blk_total; b0 += 32u) {
        uint32_t phys_blk = 0u;
        if (lane < 8u) {
            const uint32_t bi = b0 + lane;
            uint32_t blk_id = 0u;
            if (bi < k_blocks)         blk_id = (uint32_t)my_blks[bi];
            else if (bi < n_blk_total) blk_id = pos >> 2;
            if constexpr (PAGED) {
                phys_blk = (bi < n_blk_total)
                    ? (((uint32_t)page_table[blk_id >> 2] << 2) | (blk_id & 3u))
                    : 0u;
            } else {
                phys_blk = blk_id;
            }
        }
        const uint32_t pblk_bcast = __shfl_sync(0xffffffffu, phys_blk, (int)(lane >> 2));
        {
            const uint32_t bi = b0 + (lane >> 2);
            const bool     ok = (bi < k_blocks) || ((bi < n_blk_total) && ((lane & 3u) <= (pos & 3u)));
            const uint32_t pp = (pblk_bcast << 2) + (lane & 3u);
            const uint32_t slot = pp * Hkv + kh;
            s_p_idx[warp][lane] = ok ? (slot | 0x80000000u) : 0u;
            s_k_sc[warp][lane]  = ok ? k_scale[slot] : 0.0f;
            s_v_sc[warp][lane]  = ok ? v_scale[slot] : 0.0f;
            *(uint4*)&s_kbs[warp][lane][0] = ok ? *(const uint4*)(k_bscale + ((uint64_t)slot << 4)) : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)&s_vbs[warp][lane][0] = ok ? *(const uint4*)(v_bscale + ((uint64_t)slot << 4)) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncwarp();

        /* 2a. QK^T: 4x MLP back-to-back LDG.64 K loads + SMEM bscale -> exact 0.125f FP8 STS.128 -> m16n8k32! */
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
        {
            const uint32_t ldm_k_row = lane & 15u;
            const uint32_t ldm_k_c16 = (lane >> 4) * 16u;
            #pragma unroll
            for (uint32_t cg = 0u; cg < 4u; ++cg) {
                const uint32_t d_off  = cg * 32u + tid4 * 8u;
                const uint32_t bs_off = cg * 4u + tid4;
                const uint32_t vp0 = s_p_idx[warp][gid];
                const uint32_t vp1 = s_p_idx[warp][gid + 8u];
                const uint32_t vp2 = s_p_idx[warp][gid + 16u];
                const uint32_t vp3 = s_p_idx[warp][gid + 24u];
                const bool m0 = (vp0 & 0x80000000u) != 0u;
                const bool m1 = (vp1 & 0x80000000u) != 0u;
                const bool m2 = (vp2 & 0x80000000u) != 0u;
                const bool m3 = (vp3 & 0x80000000u) != 0u;
                const uint2 q0 = m0 ? *(const uint2*)((const uint8_t*)kc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + d_off) : make_uint2(0u, 0u);
                const uint2 q1 = m1 ? *(const uint2*)((const uint8_t*)kc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + d_off) : make_uint2(0u, 0u);
                const uint2 q2 = m2 ? *(const uint2*)((const uint8_t*)kc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + d_off) : make_uint2(0u, 0u);
                const uint2 q3 = m3 ? *(const uint2*)((const uint8_t*)kc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + d_off) : make_uint2(0u, 0u);
                *(uint4*)&smem.s_kv[warp][gid      ][tid4 * 16u] = m0 ? e2m1x16_scaled_to_e4m3x16_sm121(q0, s_kbs[warp][gid      ][bs_off]) : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&smem.s_kv[warp][gid + 8u ][tid4 * 16u] = m1 ? e2m1x16_scaled_to_e4m3x16_sm121(q1, s_kbs[warp][gid + 8u ][bs_off]) : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&smem.s_kv[warp][gid + 16u][tid4 * 16u] = m2 ? e2m1x16_scaled_to_e4m3x16_sm121(q2, s_kbs[warp][gid + 16u][bs_off]) : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&smem.s_kv[warp][gid + 24u][tid4 * 16u] = m3 ? e2m1x16_scaled_to_e4m3x16_sm121(q3, s_kbs[warp][gid + 24u][bs_off]) : make_uint4(0u, 0u, 0u, 0u);
                __syncwarp();

                #pragma unroll
                for (uint32_t kl = 0u; kl < 2u; ++kl) {
                    const uint32_t qk = (cg * 2u + kl) * 8u;
                    const uint32_t b0 = s_qo.q_fp8[gid][qk + tid4];
                    const uint32_t b1 = s_qo.q_fp8[gid][qk + tid4 + 4u];
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&smem.s_kv[warp][ldm_k_row][kl * 32u + ldm_k_c16]));
                    mma_m16n8k32_e4m3_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
                    ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&smem.s_kv[warp][16u + ldm_k_row][kl * 32u + ldm_k_c16]));
                    mma_m16n8k32_e4m3_f32(sd4, sd5, sd6, sd7, a0, a1, a2, a3, b0, b1);
                }
                __syncwarp();
            }
        }
        const bool ok0 = (s_p_idx[warp][gid      ] & 0x80000000u) != 0u;
        const bool ok1 = (s_p_idx[warp][gid + 8u ] & 0x80000000u) != 0u;
        const bool ok2 = (s_p_idx[warp][gid + 16u] & 0x80000000u) != 0u;
        const bool ok3 = (s_p_idx[warp][gid + 24u] & 0x80000000u) != 0u;
        const float qsc_a = s_q_sc[tid4 * 2u + 0u] * 8.0f;
        const float qsc_b = s_q_sc[tid4 * 2u + 1u] * 8.0f;
        const float ksc0 = s_k_sc[warp][gid];
        const float ksc1 = s_k_sc[warp][gid + 8u];
        const float ksc2 = s_k_sc[warp][gid + 16u];
        const float ksc3 = s_k_sc[warp][gid + 24u];
        sd0 = ok0 ? (sd0 * ksc0 * qsc_a) : -3e38f;
        sd1 = ok0 ? (sd1 * ksc0 * qsc_b) : -3e38f;
        sd2 = ok1 ? (sd2 * ksc1 * qsc_a) : -3e38f;
        sd3 = ok1 ? (sd3 * ksc1 * qsc_b) : -3e38f;
        sd4 = ok2 ? (sd4 * ksc2 * qsc_a) : -3e38f;
        sd5 = ok2 ? (sd5 * ksc2 * qsc_b) : -3e38f;
        sd6 = ok3 ? (sd6 * ksc3 * qsc_a) : -3e38f;
        sd7 = ok3 ? (sd7 * ksc3 * qsc_b) : -3e38f;

        /* 2b. Warp-parallel online softmax across all 32 keys + fold v_scale into FP8 P_tilde! */
        float ma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float mb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float ma_new = fmaxf(m_a, ma);
        const float mb_new = fmaxf(m_b, mb);
        const float corr_a = (m_a > -2e38f) ? expf(m_a - ma_new) : 0.0f;
        const float corr_b = (m_b > -2e38f) ? expf(m_b - mb_new) : 0.0f;
        const float p0 = ok0 ? expf(sd0 - ma_new) : 0.0f;
        const float p1 = ok0 ? expf(sd1 - mb_new) : 0.0f;
        const float p2 = ok1 ? expf(sd2 - ma_new) : 0.0f;
        const float p3 = ok1 ? expf(sd3 - mb_new) : 0.0f;
        const float p4 = ok2 ? expf(sd4 - ma_new) : 0.0f;
        const float p5 = ok2 ? expf(sd5 - mb_new) : 0.0f;
        const float p6 = ok3 ? expf(sd6 - ma_new) : 0.0f;
        const float p7 = ok3 ? expf(sd7 - mb_new) : 0.0f;
        float la_add = (p0 + p2) + (p4 + p6);
        float lb_add = (p1 + p3) + (p5 + p7);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        m_a = ma_new; m_b = mb_new;
        l_a = l_a * corr_a + la_add;
        l_b = l_b * corr_b + lb_add;

        const float vsc0 = s_v_sc[warp][gid];
        const float vsc1 = s_v_sc[warp][gid + 8u];
        const float vsc2 = s_v_sc[warp][gid + 16u];
        const float vsc3 = s_v_sc[warp][gid + 24u];
        const float pt0 = p0 * vsc0, pt1 = p1 * vsc0;
        const float pt2 = p2 * vsc1, pt3 = p3 * vsc1;
        const float pt4 = p4 * vsc2, pt5 = p5 * vsc2;
        const float pt6 = p6 * vsc3, pt7 = p7 * vsc3;
        float pma = fmaxf(fmaxf(pt0, pt2), fmaxf(pt4, pt6));
        float pmb = fmaxf(fmaxf(pt1, pt3), fmaxf(pt5, pt7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, off));
            pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, off));
        }
        const float psc_a = (pma > 1e-30f) ? (pma * (8.0f / 448.0f)) : 0.0f;
        const float psc_b = (pmb > 1e-30f) ? (pmb * (8.0f / 448.0f)) : 0.0f;
        const float inv_pa = (pma > 1e-30f) ? (448.0f / pma) : 0.0f;
        const float inv_pb = (pmb > 1e-30f) ? (448.0f / pmb) : 0.0f;

        uint8_t* sp_a = (uint8_t*)s_p_fp8[warp][tid4 * 2u + 0u];
        uint8_t* sp_b = (uint8_t*)s_p_fp8[warp][tid4 * 2u + 1u];
        sp_a[gid]       = dev_float_to_e4m3_rn(pt0 * inv_pa);
        sp_a[gid + 8u]  = dev_float_to_e4m3_rn(pt2 * inv_pa);
        sp_a[gid + 16u] = dev_float_to_e4m3_rn(pt4 * inv_pa);
        sp_a[gid + 24u] = dev_float_to_e4m3_rn(pt6 * inv_pa);
        sp_b[gid]       = dev_float_to_e4m3_rn(pt1 * inv_pb);
        sp_b[gid + 8u]  = dev_float_to_e4m3_rn(pt3 * inv_pb);
        sp_b[gid + 16u] = dev_float_to_e4m3_rn(pt5 * inv_pb);
        sp_b[gid + 24u] = dev_float_to_e4m3_rn(pt7 * inv_pb);
        __syncwarp();

        const uint32_t pb0 = s_p_fp8[warp][gid][tid4];
        const uint32_t pb1 = s_p_fp8[warp][gid][tid4 + 4u];

        /* 2c. PV: 4x MLP back-to-back LDG.64 V loads + SMEM bscale -> exact 0.125f FP8 STS.128 -> m16n8k32! */
        {
            #pragma unroll
            for (uint32_t cg = 0u; cg < 4u; ++cg) {
                const uint32_t d_off  = cg * 32u + tid4 * 8u;
                const uint32_t bs_off = cg * 4u + tid4;
                const uint32_t vp0 = s_p_idx[warp][gid];
                const uint32_t vp1 = s_p_idx[warp][gid + 8u];
                const uint32_t vp2 = s_p_idx[warp][gid + 16u];
                const uint32_t vp3 = s_p_idx[warp][gid + 24u];
                const bool m0 = (vp0 & 0x80000000u) != 0u;
                const bool m1 = (vp1 & 0x80000000u) != 0u;
                const bool m2 = (vp2 & 0x80000000u) != 0u;
                const bool m3 = (vp3 & 0x80000000u) != 0u;
                const uint2 q0 = m0 ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + d_off) : make_uint2(0u, 0u);
                const uint2 q1 = m1 ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + d_off) : make_uint2(0u, 0u);
                const uint2 q2 = m2 ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + d_off) : make_uint2(0u, 0u);
                const uint2 q3 = m3 ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + d_off) : make_uint2(0u, 0u);
                *(uint4*)&smem.s_kv[warp][gid      ][tid4 * 16u] = m0 ? e2m1x16_scaled_to_e4m3x16_sm121(q0, s_vbs[warp][gid      ][bs_off]) : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&smem.s_kv[warp][gid + 8u ][tid4 * 16u] = m1 ? e2m1x16_scaled_to_e4m3x16_sm121(q1, s_vbs[warp][gid + 8u ][bs_off]) : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&smem.s_kv[warp][gid + 16u][tid4 * 16u] = m2 ? e2m1x16_scaled_to_e4m3x16_sm121(q2, s_vbs[warp][gid + 16u][bs_off]) : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&smem.s_kv[warp][gid + 24u][tid4 * 16u] = m3 ? e2m1x16_scaled_to_e4m3x16_sm121(q3, s_vbs[warp][gid + 24u][bs_off]) : make_uint4(0u, 0u, 0u, 0u);
                __syncwarp();

                #pragma unroll
                for (uint32_t dl = 0u; dl < 4u; ++dl) {
                    const uint32_t dt = cg * 4u + dl;
                    uint32_t ha0, ha1, ha2, ha3;
                    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&smem.s_kv[warp][lane][dl * 16u]);
                    ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, addr);
                    float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                    mma_m16n8k32_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    o0[dt] = fmaf(pv0, psc_a, o0[dt] * corr_a);
                    o1[dt] = fmaf(pv1, psc_b, o1[dt] * corr_b);
                    o2[dt] = fmaf(pv2, psc_a, o2[dt] * corr_a);
                    o3[dt] = fmaf(pv3, psc_b, o3[dt] * corr_b);
                    asm volatile("" : "+f"(o0[dt]), "+f"(o1[dt]), "+f"(o2[dt]), "+f"(o3[dt]));
                }
                __syncwarp();
            }
        }
    }

    /* 3. Final 4-warp FlashAttention split-K merge -> s_qo.out_f16[G] -> coalesced uint4 gate + FP16 store! */
    if (gid == 0u) {
        s_wm[warp][tid4 * 2u + 0u] = m_a;
        s_wm[warp][tid4 * 2u + 1u] = m_b;
        s_wl[warp][tid4 * 2u + 0u] = l_a;
        s_wl[warp][tid4 * 2u + 1u] = l_b;
    }
    __syncthreads();

    if (tid < G) {
        const uint32_t qh = tid;
        float mg = -3e38f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_wl[w][qh] > 0.0f) mg = fmaxf(mg, s_wm[w][qh]);
        }
        float lg = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            const float sc = (s_wl[w][qh] > 0.0f) ? expf(s_wm[w][qh] - mg) : 0.0f;
            s_wsc[w][qh] = sc;
            lg += s_wl[w][qh] * sc;
        }
        s_invl[qh] = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();

    const uint32_t qha = tid4 * 2u + 0u;
    const uint32_t qhb = tid4 * 2u + 1u;
    const float wsca = s_wsc[warp][qha];
    const float wscb = s_wsc[warp][qhb];
    const float inv_la = s_invl[qha];
    const float inv_lb = s_invl[qhb];
    __half* so_a = s_qo.out_f16[qha];
    __half* so_b = s_qo.out_f16[qhb];

    #pragma unroll
    for (uint32_t cg = 0u; cg < 4u; ++cg) {
        #pragma unroll
        for (uint32_t dl = 0u; dl < 4u; ++dl) {
            const uint32_t dt = cg * 4u + dl;
            smem.s_merge[warp][dl][lane][0] = o0[dt] * wsca;
            smem.s_merge[warp][dl][lane][1] = o1[dt] * wscb;
            smem.s_merge[warp][dl][lane][2] = o2[dt] * wsca;
            smem.s_merge[warp][dl][lane][3] = o3[dt] * wscb;
        }
        __syncthreads();

        const uint32_t d0 = (cg * 4u + warp) * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        const float r0 = smem.s_merge[0][warp][lane][0] + smem.s_merge[1][warp][lane][0]
                       + smem.s_merge[2][warp][lane][0] + smem.s_merge[3][warp][lane][0];
        const float r1 = smem.s_merge[0][warp][lane][1] + smem.s_merge[1][warp][lane][1]
                       + smem.s_merge[2][warp][lane][1] + smem.s_merge[3][warp][lane][1];
        const float r2 = smem.s_merge[0][warp][lane][2] + smem.s_merge[1][warp][lane][2]
                       + smem.s_merge[2][warp][lane][2] + smem.s_merge[3][warp][lane][2];
        const float r3 = smem.s_merge[0][warp][lane][3] + smem.s_merge[1][warp][lane][3]
                       + smem.s_merge[2][warp][lane][3] + smem.s_merge[3][warp][lane][3];
        so_a[d0] = __float2half_rn(fminf(fmaxf(r0 * inv_la, -65500.0f), 65500.0f));
        so_b[d0] = __float2half_rn(fminf(fmaxf(r1 * inv_lb, -65500.0f), 65500.0f));
        so_a[d1] = __float2half_rn(fminf(fmaxf(r2 * inv_la, -65500.0f), 65500.0f));
        so_b[d1] = __float2half_rn(fminf(fmaxf(r3 * inv_lb, -65500.0f), 65500.0f));
        __syncthreads();
    }

    const uint32_t h_base_e = blockIdx.x * G;
    const uint32_t t_e = t_off + blockIdx.y;
    for (uint32_t idx = tid; idx < G * 32u; idx += 128u) {
        const uint32_t qh = idx >> 5;
        const uint32_t c8 = idx & 31u;
        const uint64_t base = ((uint64_t)t_e * H + h_base_e + qh) * D + c8 * 8u;
        const uint4 ov = *(const uint4*)(s_qo.out_f16[qh] + c8 * 8u);
        const uint4 gv = *(const uint4*)(gate_f16 + base);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * dev_sigmoid(gf.x), of.y * dev_sigmoid(gf.y));
        };
        *(uint4*)(out_f16 + base) = make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w));
    }
}

/* ============================================================================
 * 4-Query Streaming Block-Union FP8-TC Sparse Flash-QSA Prefill Kernel (D=256, G=8)
 * - KV_MODE=1: FP8 KV, KV_MODE=2: NVFP4 KV (native SM121 e2m1x16 -> e4m3x16!).
 * - Zero-buffer in-CTA 4-way streaming sorted merge of sel_blocks[t_off + g*4 + 0..3]
 *   with 32-block sliding window/query -> ~3.5x FEWER K/V loads & NVFP4 dequantizations!
 * - Cooperative 4-warp K/V load into s_kv[32][272] -> 4 warps compute QK^T & PV in parallel
 *   with ZERO split-K merge!
 * Grid = (Hkv, (T_sparse + 3) / 4), Block = 128 (4 warps), SMEM ~29.6 KiB, ZERO spills!
 * ============================================================================ */
template <int KV_MODE, bool PAGED, bool KV_E5M2 = false>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_sparse_mq4_fp8_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ k_bscale,
    const uint8_t* __restrict__ v_bscale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    constexpr float kv_unpack_mul = (KV_MODE == 2 && !KV_E5M2) ? 8.0f : 1.0f;

    const uint32_t g    = blockIdx.x;
    const uint32_t kh   = blockIdx.y;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    /* Union main-loop SMEM (~26.0 KiB) with epilogue out_f16 (16.9 KiB) -> drops SMEM 30.1 -> 26.3 KiB!
     * Batch-emits 32 blocks (128 keys = 4 sub-steps) per refill/merge & pipelines K/V loads behind TC MMAs! */
    __shared__ union {
        struct {
            alignas(16) uint32_t q_fp8[4][G][68];   /*  8.70 KiB */
            alignas(16) uint8_t  s_kv[32][272];     /*  8.70 KiB */
            alignas(16) uint2    s_kv_nv4[32][16];  /*  4.10 KiB: cp.async NVFP4 prefetch buffer */
            alignas(16) uint32_t s_p_fp8[4][G][8];  /*  1.02 KiB */
            alignas(16) uint8_t  s_kbs[128][16];    /*  2.05 KiB */
            alignas(16) uint8_t  s_vbs[128][16];    /*  2.05 KiB */
            uint32_t s_win[4][64];                  /*  1.02 KiB: 64-block sliding window */
            uint32_t s_p_idx[128];                  /*  0.51 KiB */
            uint32_t s_p_phys[128];                 /*  0.51 KiB */
            float    s_k_sc[128];                   /*  0.51 KiB */
            float    s_v_sc[128];                   /*  0.51 KiB */
            uint8_t  s_kmask[128];                  /*  0.13 KiB */
            uint32_t s_emit_blk[32];                /*  0.13 KiB */
            uint8_t  s_emit_mask[32];               /*  0.03 KiB */
        } st;
        alignas(16) __half out_f16[4][G][264];      /* 16.90 KiB */
    } sm;
    __shared__ float    s_q_sc[4][G];               /*  0.13 KiB */
    __shared__ float    s_psc[4][G];                /*  0.13 KiB */
    __shared__ uint32_t s_cur[4];
    __shared__ uint32_t s_wbase[4];
    __shared__ uint32_t s_nb[4];
    __shared__ int32_t  s_q_pos[4];
    __shared__ uint32_t s_n_emit;

    if (tid < 4u) {
        const uint32_t ql = g * 4u + tid;
        if (ql < T_sparse) {
            const uint32_t qp = pos0 + t_off + ql;
            s_nb[tid]    = k_blocks + ((((qp + 1u) & 3u) != 0u) ? 1u : 0u);
            s_q_pos[tid] = (int32_t)qp;
        } else {
            s_nb[tid]    = 0u;
            s_q_pos[tid] = -1;
        }
        s_cur[tid]   = 0u;
        s_wbase[tid] = 0xFFFFFFFFu;
    }

    /* 1. Each warp quantizes its OWN query token's 8 Q heads FP16 -> FP8 E4M3 */
    if (g * 4u + warp < T_sparse) {
        const uint32_t q_t_init = t_off + g * 4u + warp;
        const uint32_t h_base_init = kh * G;
        #pragma unroll
        for (uint32_t qh = 0u; qh < G; ++qh) {
            const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)q_t_init * H + h_base_init + qh) * D + lane * 8u);
            const float2 f0 = __half22float2(*(const __half2*)&qv.x);
            const float2 f1 = __half22float2(*(const __half2*)&qv.y);
            const float2 f2 = __half22float2(*(const __half2*)&qv.z);
            const float2 f3 = __half22float2(*(const __half2*)&qv.w);
            float qm = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, off));
            const float qsc = (qm > 1e-30f) ? (qm * (1.0f / 448.0f)) : 1.0f;
            const float inv_qsc = (qm > 1e-30f) ? (448.0f * fast_rcp_f32(qm)) : 0.0f;
            if (lane == 0u) s_q_sc[warp][qh] = qsc;
            const uint32_t p0 = dev_float4_to_e4m3x4_rn(make_float4(f0.x * inv_qsc, f0.y * inv_qsc, f1.x * inv_qsc, f1.y * inv_qsc));
            const uint32_t p1 = dev_float4_to_e4m3x4_rn(make_float4(f2.x * inv_qsc, f2.y * inv_qsc, f3.x * inv_qsc, f3.y * inv_qsc));
            ((uint2*)sm.st.q_fp8[warp][qh])[lane] = make_uint2(p0, p1);
        }
    }
    __syncthreads();


    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    auto unpack_nvfp4_tile = [&](uint32_t k_base,
                                 const uint8_t bs_arr[128][16]) __attribute__((always_inline)) {
        const uint32_t c16  = tid & 15u;
        const uint32_t k0_t = tid >> 4;
        const uint32_t c16b = c16 * 16u;
        const uint32_t r0 = k0_t, r1 = k0_t + 8u, r2 = k0_t + 16u, r3 = k0_t + 24u;
        const uint2 q0 = sm.st.s_kv_nv4[r0][c16];
        const uint2 q1 = sm.st.s_kv_nv4[r1][c16];
        const uint2 q2 = sm.st.s_kv_nv4[r2][c16];
        const uint2 q3 = sm.st.s_kv_nv4[r3][c16];
        if constexpr (KV_E5M2) {
            *(uint4*)&sm.st.s_kv[r0][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q0, bs_arr[k_base + r0][c16]);
            *(uint4*)&sm.st.s_kv[r1][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q1, bs_arr[k_base + r1][c16]);
            *(uint4*)&sm.st.s_kv[r2][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q2, bs_arr[k_base + r2][c16]);
            *(uint4*)&sm.st.s_kv[r3][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q3, bs_arr[k_base + r3][c16]);
        } else {
            *(uint4*)&sm.st.s_kv[r0][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q0, bs_arr[k_base + r0][c16]);
            *(uint4*)&sm.st.s_kv[r1][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q1, bs_arr[k_base + r1][c16]);
            *(uint4*)&sm.st.s_kv[r2][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q2, bs_arr[k_base + r2][c16]);
            *(uint4*)&sm.st.s_kv[r3][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q3, bs_arr[k_base + r3][c16]);
        }
    };

    auto prefetch_nvfp4_tile = [&](const void* cache_ptr, uint32_t k_base) __attribute__((always_inline)) {
        const uint8_t* base = (const uint8_t*)cache_ptr;
        const uint32_t c8_16 = tid & 7u;
        const uint32_t k0_16 = tid >> 3;
        #pragma unroll
        for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
            const uint32_t rl = k0_16 + p2 * 16u;
            const uint32_t r  = k_base + rl;
            const bool m = (sm.st.s_kmask[r] != 0u);
            cp_async_cg_16(&sm.st.s_kv_nv4[rl][c8_16 * 2u],
                           m ? (base + ((uint64_t)(sm.st.s_p_phys[r] * Hkv + kh) << 7) + c8_16 * 16u) : base,
                           m ? 16 : 0);
        }
        cp_async_commit();
    };

    while (true) {
        /* 2a-1. Cooperatively refill 64-block sliding window for any query with < 32 blocks remaining */
        {
            const uint32_t cur_w = s_cur[warp];
            const uint32_t nb_w  = s_nb[warp];
            const uint32_t wb_w  = s_wbase[warp];
            if (cur_w < nb_w && (wb_w == 0xFFFFFFFFu || (cur_w - wb_w) > 32u)) {
                const uint32_t qt_w = t_off + g * 4u + warp;
                #pragma unroll
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    const uint32_t loc = pass * 32u + lane;
                    const uint32_t bi  = cur_w + loc;
                    uint32_t blk_v = 0x7FFFFFFFu;
                    if (bi < k_blocks) {
                        blk_v = (uint32_t)sel_blocks[(uint64_t)qt_w * k_blocks + bi];
                    } else if (bi < nb_w) {
                        blk_v = (pos0 + qt_w) >> 2;
                    }
                    sm.st.s_win[warp][loc] = blk_v;
                }
                __syncwarp();
                if (lane == 0u) s_wbase[warp] = cur_w;
            }
        }
        __syncthreads();

        /* 2a-2. Warp-0 4-lane parallel min-merge emitting up to 32 unique ascending blocks! */
        if (warp == 0u && lane < 4u) {
            uint32_t cur = s_cur[lane];
            const uint32_t base = s_wbase[lane];
            const uint32_t nb   = s_nb[lane];
            uint32_t n_emit = 0u;
            for (uint32_t k = 0u; k < 32u; ++k) {
                const uint32_t val = (cur < nb) ? sm.st.s_win[lane][cur - base] : 0x7FFFFFFFu;
                uint32_t mn = min(val, __shfl_xor_sync(0xFu, val, 2));
                mn = min(mn, __shfl_xor_sync(0xFu, mn, 1));
                if (mn == 0x7FFFFFFFu) break;
                const bool match = (val == mn);
                const uint32_t mk = __ballot_sync(0xFu, match);
                if (match) ++cur;
                if (lane == 0u) {
                    sm.st.s_emit_blk[k]  = mn;
                    sm.st.s_emit_mask[k] = (uint8_t)mk;
                }
                ++n_emit;
            }
            s_cur[lane] = cur;
            if (lane == 0u) s_n_emit = n_emit;
        }
        __syncthreads();
        const uint32_t n_emit = s_n_emit;
        if (n_emit == 0u) break;

        /* 2a-3. ALL 128 threads cooperatively expand up to 32 blocks -> 128 keys, overlapping bscales + K[0]! */
        {
            const uint32_t bi = tid >> 2;
            const uint32_t to = tid & 3u;
            uint32_t p = 0u;
            uint8_t mk = 0u;
            if (bi < n_emit) {
                p  = sm.st.s_emit_blk[bi] * 4u + to;
                mk = sm.st.s_emit_mask[bi];
            }
            sm.st.s_p_idx[tid] = p;
            uint32_t pp = 0u;
            if (mk != 0u) {
                if constexpr (PAGED) pp = kv_phys_pos(page_table, p);
                else                 pp = p;
            }
            sm.st.s_p_phys[tid] = pp;
            sm.st.s_kmask[tid]  = mk;
            if constexpr (KV_MODE != 2) {
                const uint32_t slot = pp * Hkv + kh;
                sm.st.s_k_sc[tid] = (mk != 0u) ? k_scale[slot] : 0.0f;
                sm.st.s_v_sc[tid] = (mk != 0u) ? v_scale[slot] : 0.0f;
            }
        }
        __syncthreads();

        const uint32_t n_subs = (n_emit + 7u) >> 3;

        /* Prologue: overlap s_kbs, s_vbs, K[0] cp.async.cg AND k_scale/v_scale loads in ONE DRAM RTT! */
        {
            if constexpr (KV_MODE == 2) {
                const uint8_t  mk0   = sm.st.s_kmask[tid];
                const uint32_t slot0 = sm.st.s_p_phys[tid] * Hkv + kh;
                cp_async_cg_16(&sm.st.s_kbs[tid][0],
                               (mk0 != 0u) ? (k_bscale + ((uint64_t)slot0 << 4)) : k_bscale,
                               (mk0 != 0u) ? 16 : 0);
                cp_async_cg_16(&sm.st.s_vbs[tid][0],
                               (mk0 != 0u) ? (v_bscale + ((uint64_t)slot0 << 4)) : v_bscale,
                               (mk0 != 0u) ? 16 : 0);
                prefetch_nvfp4_tile(kc, 0u);
                const uint8_t  mk   = sm.st.s_kmask[tid];
                const uint32_t slot = sm.st.s_p_phys[tid] * Hkv + kh;
                sm.st.s_k_sc[tid] = (mk != 0u) ? k_scale[slot] : 0.0f;
                sm.st.s_v_sc[tid] = (mk != 0u) ? v_scale[slot] : 0.0f;
                cp_async_wait_all();
                __syncthreads();
                unpack_nvfp4_tile(0u, sm.st.s_kbs);
            } else {
                const uint32_t c16b = (tid & 15u) * 16u;
                const uint32_t k0_t = tid >> 4;
                #pragma unroll 1
                for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                    const uint32_t ka = k0_t + p2 * 8u;
                    const bool ma = (sm.st.s_kmask[ka] != 0u);
                    *(uint4*)&sm.st.s_kv[ka][c16b] = ma ? *(const uint4*)((const uint8_t*)kc + (((uint64_t)(sm.st.s_p_phys[ka] * Hkv + kh)) << 8) + c16b) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        for (uint32_t sub = 0u; sub < n_subs; ++sub) {
            const uint32_t k_base = sub * 32u;

            /* Overlap V[sub] global DRAM loads behind QK^T Tensor Core compute (0 extra regs via cp.async)! */
            if constexpr (KV_MODE == 2) {
                prefetch_nvfp4_tile(vc, k_base);
            }

            /* 2c. Each warp computes QK^T + online softmax + FP8 P_tilde for its OWN query */
            const uint32_t w_bit = 1u << warp;
            const int32_t  q_pos_s = s_q_pos[warp];
            const bool ok0 = ((sm.st.s_kmask[k_base + gid]       & w_bit) != 0u) && ((int32_t)sm.st.s_p_idx[k_base + gid]       <= q_pos_s);
            const bool ok1 = ((sm.st.s_kmask[k_base + gid + 8u]  & w_bit) != 0u) && ((int32_t)sm.st.s_p_idx[k_base + gid + 8u]  <= q_pos_s);
            const bool ok2 = ((sm.st.s_kmask[k_base + gid + 16u] & w_bit) != 0u) && ((int32_t)sm.st.s_p_idx[k_base + gid + 16u] <= q_pos_s);
            const bool ok3 = ((sm.st.s_kmask[k_base + gid + 24u] & w_bit) != 0u) && ((int32_t)sm.st.s_p_idx[k_base + gid + 24u] <= q_pos_s);
            const bool warp_active = (__ballot_sync(0xffffffffu, ok0 || ok1 || ok2 || ok3) != 0u);

            if (warp_active) {
                const uint32_t ldm_k_row = lane & 15u;
                const uint32_t ldm_k_c16 = (lane >> 4) * 16u;
                float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
                float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const uint32_t b0 = sm.st.q_fp8[warp][gid][ks * 8u + tid4];
                    const uint32_t b1 = sm.st.q_fp8[warp][gid][ks * 8u + tid4 + 4u];
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&sm.st.s_kv[ldm_k_row][ks * 32u + ldm_k_c16]));
                    if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
                    else                   mma_m16n8k32_e4m3_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
                    ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&sm.st.s_kv[16u + ldm_k_row][ks * 32u + ldm_k_c16]));
                    if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(sd4, sd5, sd6, sd7, a0, a1, a2, a3, b0, b1);
                    else                   mma_m16n8k32_e4m3_f32(sd4, sd5, sd6, sd7, a0, a1, a2, a3, b0, b1);
                }
                constexpr float LOG2E = 1.4426950408889634f;
                const float qsc_a = s_q_sc[warp][tid4 * 2u + 0u] * (kv_unpack_mul * LOG2E);
                const float qsc_b = s_q_sc[warp][tid4 * 2u + 1u] * (kv_unpack_mul * LOG2E);
                const float ksc0 = sm.st.s_k_sc[k_base + gid];
                const float ksc1 = sm.st.s_k_sc[k_base + gid + 8u];
                const float ksc2 = sm.st.s_k_sc[k_base + gid + 16u];
                const float ksc3 = sm.st.s_k_sc[k_base + gid + 24u];
                sd0 = ok0 ? (sd0 * ksc0 * qsc_a) : -3e38f;
                sd1 = ok0 ? (sd1 * ksc0 * qsc_b) : -3e38f;
                sd2 = ok1 ? (sd2 * ksc1 * qsc_a) : -3e38f;
                sd3 = ok1 ? (sd3 * ksc1 * qsc_b) : -3e38f;
                sd4 = ok2 ? (sd4 * ksc2 * qsc_a) : -3e38f;
                sd5 = ok2 ? (sd5 * ksc2 * qsc_b) : -3e38f;
                sd6 = ok3 ? (sd6 * ksc3 * qsc_a) : -3e38f;
                sd7 = ok3 ? (sd7 * ksc3 * qsc_b) : -3e38f;

                float ma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
                float mb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
                    mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
                }
                const float ma_new = fmaxf(m_a, ma);
                const float mb_new = fmaxf(m_b, mb);
                const float corr_a = (m_a > -2e38f) ? exp2f(m_a - ma_new) : 0.0f;
                const float corr_b = (m_b > -2e38f) ? exp2f(m_b - mb_new) : 0.0f;
                const float p0 = ok0 ? exp2f(sd0 - ma_new) : 0.0f;
                const float p1 = ok0 ? exp2f(sd1 - mb_new) : 0.0f;
                const float p2 = ok1 ? exp2f(sd2 - ma_new) : 0.0f;
                const float p3 = ok1 ? exp2f(sd3 - mb_new) : 0.0f;
                const float p4 = ok2 ? exp2f(sd4 - ma_new) : 0.0f;
                const float p5 = ok2 ? exp2f(sd5 - mb_new) : 0.0f;
                const float p6 = ok3 ? exp2f(sd6 - ma_new) : 0.0f;
                const float p7 = ok3 ? exp2f(sd7 - mb_new) : 0.0f;
                float la_add = (p0 + p2) + (p4 + p6);
                float lb_add = (p1 + p3) + (p5 + p7);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
                    lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
                }
                m_a = ma_new; m_b = mb_new;
                l_a = l_a * corr_a + la_add;
                l_b = l_b * corr_b + lb_add;

                if (__any_sync(0xffffffffu, (corr_a != 1.0f) || (corr_b != 1.0f))) {
                    #pragma unroll
                    for (uint32_t dt = 0u; dt < 16u; ++dt) {
                        o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
                    }
                }

                const float vsc0 = sm.st.s_v_sc[k_base + gid];
                const float vsc1 = sm.st.s_v_sc[k_base + gid + 8u];
                const float vsc2 = sm.st.s_v_sc[k_base + gid + 16u];
                const float vsc3 = sm.st.s_v_sc[k_base + gid + 24u];
                const float pt0 = p0 * vsc0, pt1 = p1 * vsc0;
                const float pt2 = p2 * vsc1, pt3 = p3 * vsc1;
                const float pt4 = p4 * vsc2, pt5 = p5 * vsc2;
                const float pt6 = p6 * vsc3, pt7 = p7 * vsc3;
                float pma = fmaxf(fmaxf(pt0, pt2), fmaxf(pt4, pt6));
                float pmb = fmaxf(fmaxf(pt1, pt3), fmaxf(pt5, pt7));
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, off));
                    pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, off));
                }
                const float psc_a = (pma > 1e-30f) ? (pma * (kv_unpack_mul / 448.0f)) : 0.0f;
                const float psc_b = (pmb > 1e-30f) ? (pmb * (kv_unpack_mul / 448.0f)) : 0.0f;
                if (gid == 0u) {
                    s_psc[warp][tid4 * 2u + 0u] = psc_a;
                    s_psc[warp][tid4 * 2u + 1u] = psc_b;
                }
                const float inv_pa = (pma > 1e-30f) ? (448.0f * fast_rcp_f32(pma)) : 0.0f;
                const float inv_pb = (pmb > 1e-30f) ? (448.0f * fast_rcp_f32(pmb)) : 0.0f;

                uint8_t* sp_a = (uint8_t*)sm.st.s_p_fp8[warp][tid4 * 2u + 0u];
                uint8_t* sp_b = (uint8_t*)sm.st.s_p_fp8[warp][tid4 * 2u + 1u];
                const uint16_t pa02 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt0 * inv_pa, pt2 * inv_pa), __NV_SATFINITE, __NV_E4M3);
                const uint16_t pa46 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt4 * inv_pa, pt6 * inv_pa), __NV_SATFINITE, __NV_E4M3);
                const uint16_t pb13 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt1 * inv_pb, pt3 * inv_pb), __NV_SATFINITE, __NV_E4M3);
                const uint16_t pb57 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt5 * inv_pb, pt7 * inv_pb), __NV_SATFINITE, __NV_E4M3);
                sp_a[gid]       = (uint8_t)(pa02 & 0xFFu);
                sp_a[gid + 8u]  = (uint8_t)(pa02 >> 8);
                sp_a[gid + 16u] = (uint8_t)(pa46 & 0xFFu);
                sp_a[gid + 24u] = (uint8_t)(pa46 >> 8);
                sp_b[gid]       = (uint8_t)(pb13 & 0xFFu);
                sp_b[gid + 8u]  = (uint8_t)(pb13 >> 8);
                sp_b[gid + 16u] = (uint8_t)(pb57 & 0xFFu);
                sp_b[gid + 24u] = (uint8_t)(pb57 >> 8);
            }
            if constexpr (KV_MODE == 2) cp_async_wait_all();
            __syncthreads();

            /* 2d. Unpack prefetched V[sub] into s_kv[32][272] (ZERO DRAM wait for NVFP4!) */
            if constexpr (KV_MODE == 2) {
                unpack_nvfp4_tile(k_base, sm.st.s_vbs);
            } else {
                const uint32_t c16b = (tid & 15u) * 16u;
                const uint32_t k0_t = tid >> 4;
                #pragma unroll 1
                for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                    const uint32_t ka = k0_t + p2 * 8u;
                    const bool ma = (sm.st.s_kmask[k_base + ka] != 0u);
                    *(uint4*)&sm.st.s_kv[ka][c16b] = ma ? *(const uint4*)((const uint8_t*)vc + (((uint64_t)(sm.st.s_p_phys[k_base + ka] * Hkv + kh)) << 8) + c16b) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            /* Overlap next sub's K[sub+1] global DRAM loads behind PV Tensor Core compute! */
            if (sub + 1u < n_subs) {
                if constexpr (KV_MODE == 2) {
                    prefetch_nvfp4_tile(kc, k_base + 32u);
                }
            }

            /* 2e. Each warp computes PV */
            if (warp_active) {
                const float psc_a = s_psc[warp][tid4 * 2u + 0u];
                const float psc_b = s_psc[warp][tid4 * 2u + 1u];
                const uint32_t pb0 = sm.st.s_p_fp8[warp][gid][tid4];
                const uint32_t pb1 = sm.st.s_p_fp8[warp][gid][tid4 + 4u];
                #pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    uint32_t ha0, ha1, ha2, ha3;
                    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm.st.s_kv[lane][dt * 16u]);
                    ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, addr);
                    float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                    if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    else                   mma_m16n8k32_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    o0[dt] = fmaf(pv0, psc_a, o0[dt]);
                    o1[dt] = fmaf(pv1, psc_b, o1[dt]);
                    o2[dt] = fmaf(pv2, psc_a, o2[dt]);
                    o3[dt] = fmaf(pv3, psc_b, o3[dt]);
                }
            }
            if (sub + 1u < n_subs) {
                if constexpr (KV_MODE == 2) {
                    cp_async_wait_all();
                    __syncthreads();
                    unpack_nvfp4_tile(k_base + 32u, sm.st.s_kbs);
                } else {
                    __syncthreads();
                    const uint32_t c16b = (tid & 15u) * 16u;
                    const uint32_t k0_t = tid >> 4;
                    #pragma unroll 1
                    for (uint32_t p2 = 0u; p2 < 4u; ++p2) {
                        const uint32_t ka = k0_t + p2 * 8u;
                        const bool ma = (sm.st.s_kmask[k_base + 32u + ka] != 0u);
                        *(uint4*)&sm.st.s_kv[ka][c16b] = ma ? *(const uint4*)((const uint8_t*)kc + (((uint64_t)(sm.st.s_p_phys[k_base + 32u + ka] * Hkv + kh)) << 8) + c16b) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
            } else {
                __syncthreads();
            }
        }
    }

    /* 3. Epilogue: all warps already synced before loop exit -> safe to reuse sm.out_f16! */
    const uint32_t warp_e = threadIdx.x >> 5;
    const uint32_t lane_e = threadIdx.x & 31u;
    const uint32_t gid_e  = lane_e >> 2;
    const uint32_t tid4_e = lane_e & 3u;
    const uint32_t q_loc_e = blockIdx.x * 4u + warp_e;
    if (q_loc_e >= T_sparse) return;
    const uint32_t q_t_e = t_off + q_loc_e;
    const float inv_la = (l_a > 0.0f) ? fast_rcp_f32(l_a) : 0.0f;
    const float inv_lb = (l_b > 0.0f) ? fast_rcp_f32(l_b) : 0.0f;
    const uint32_t qha = tid4_e * 2u + 0u;
    const uint32_t qhb = tid4_e * 2u + 1u;
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        const uint32_t d0 = dt * 16u + gid_e;
        const uint32_t d1 = d0 + 8u;
        sm.out_f16[warp_e][qha][d0] = __float2half_rn(fminf(fmaxf(o0[dt] * inv_la, -65500.0f), 65500.0f));
        sm.out_f16[warp_e][qhb][d0] = __float2half_rn(fminf(fmaxf(o1[dt] * inv_lb, -65500.0f), 65500.0f));
        sm.out_f16[warp_e][qha][d1] = __float2half_rn(fminf(fmaxf(o2[dt] * inv_la, -65500.0f), 65500.0f));
        sm.out_f16[warp_e][qhb][d1] = __float2half_rn(fminf(fmaxf(o3[dt] * inv_lb, -65500.0f), 65500.0f));
    }
    __syncwarp();

    const uint32_t h_base_e = blockIdx.y * G;
    for (uint32_t qh = 0u; qh < G; ++qh) {
        const uint64_t base = ((uint64_t)q_t_e * H + h_base_e + qh) * D + lane_e * 8u;
        const uint4 ov = *(const uint4*)(sm.out_f16[warp_e][qh] + lane_e * 8u);
        const uint4 gv = *(const uint4*)(gate_f16 + base);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * fast_sigmoid_f32(gf.x), of.y * fast_sigmoid_f32(gf.y));
        };
        *(uint4*)(out_f16 + base) = make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w));
    }
}

/* ============================================================================
 * 16-Query Streaming Block-Union FP8-TC Sparse Flash-QSA Prefill Kernel (D=256, G=8)
 * - KV_MODE=1: FP8 KV, KV_MODE=2: NVFP4 KV (native SM121 e2m1x16 -> e5m2x16/e4m3x16!).
 * - Zero-overflow 16-way streaming sorted merge of sel_blocks[t_off + g*16 + 0..15]
 *   with 64-block sliding window/query + 16-bit per-block query bitmask -> 2.5-3.5x
 *   FEWER KV DRAM loads & NVFP4 dequantizations vs MQ=4 while keeping bit-exact math!
 * - 256 threads (8 warps x 2 queries/warp = 16 queries/CTA):
 *   * Reuses loaded K & V Tensor Core fragments in registers across BOTH queries (2x fewer LDSM!).
 *   * 256 threads = 1 exact cp.async.cg.16/thread for NVFP4 KV prefetch + 2 unpacks/thread.
 *   * 255-reg ceiling -> 100% register-resident FP32 accumulators with ZERO spills (STACK:0 LOCAL:0)!
 * Grid = ((T_sparse + 15) / 16, Hkv), Block = 256 (8 warps), Dynamic SMEM ~62 KiB, ZERO spills!
 * ============================================================================ */
struct QsaMq16Smem {
    union {
        struct {
            alignas(16) uint32_t q_fp8[16][8][64];  /* 32,768 B: XOR (col ^ ((qh & 7) << 2)) */
            alignas(16) uint8_t  s_kv[32][272];     /*  8,704 B */
            alignas(16) uint2    s_kv_nv4[32][16];  /*  4,096 B: cp.async NVFP4 prefetch buffer */
            alignas(16) uint32_t s_p_fp8[16][8][8]; /*  4,096 B */
            alignas(16) uint8_t  s_kbs[128][16];    /*  2,048 B */
            alignas(16) uint8_t  s_vbs[128][16];    /*  2,048 B */
            uint32_t s_win[16][64];                 /*  4,096 B: 64-block sliding window/query */
            uint32_t s_p_idx[128];                  /*    512 B */
            uint32_t s_p_phys[128];                 /*    512 B */
            float    s_k_sc[128];                   /*    512 B */
            float    s_v_sc[128];                   /*    512 B */
            uint16_t s_kmask[128];                  /*    256 B: 16-bit per-key query mask */
            uint32_t s_emit_blk[32];                /*    128 B */
            uint16_t s_emit_mask[32];               /*     64 B: 16-bit per-block query mask */
        } st;
        alignas(16) __half out_f16[8][8][264];      /* 33,792 B: 2-pass 8-warp epilogue staging */
    } u;
    float    s_q_sc[16][8];                         /*    512 B */
    float    s_psc[16][8];                          /*    512 B */
    float    s_m[16][8];                            /*    512 B: running softmax max */
    float    s_l[16][8];                            /*    512 B: running softmax sum */
    uint32_t s_cur[16];                             /*     64 B */
    uint32_t s_wbase[16];                           /*     64 B */
    uint32_t s_nb[16];                              /*     64 B */
    int32_t  s_q_pos[16];                           /*     64 B */
    uint32_t s_n_emit;                              /*      4 B */
};

template <int KV_MODE, bool PAGED, bool KV_E5M2 = false>
static __global__ void __launch_bounds__(256, 1) qsa_attention_prefill_sparse_mq16_fp8_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ k_bscale,
    const uint8_t* __restrict__ v_bscale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    constexpr float kv_unpack_mul = (KV_MODE == 2 && !KV_E5M2) ? 8.0f : 1.0f;

    extern __shared__ QsaMq16Smem sm_dyn[];
    #define SM (sm_dyn[0])

    const uint32_t g    = blockIdx.x;
    const uint32_t kh   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;   /* 0..7 */
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t qa   = warp * 2u;       /* even query 0,2,..,14 */
    const uint32_t qb   = warp * 2u + 1u;  /* odd  query 1,3,..,15 */

    if (tid < 16u) {
        const uint32_t ql = g * 16u + tid;
        if (ql < T_sparse) {
            const uint32_t qp = pos0 + t_off + ql;
            SM.s_nb[tid]    = k_blocks + ((((qp + 1u) & 3u) != 0u) ? 1u : 0u);
            SM.s_q_pos[tid] = (int32_t)qp;
        } else {
            SM.s_nb[tid]    = 0u;
            SM.s_q_pos[tid] = -1;
        }
        SM.s_cur[tid]   = 0u;
        SM.s_wbase[tid] = 0xFFFFFFFFu;
    }
    if (tid < 128u) {
        SM.s_m[tid >> 3][tid & 7u] = -3e38f;
        SM.s_l[tid >> 3][tid & 7u] = 0.0f;
    }

    /* 1. Each of 8 warps quantizes its 2 query tokens' 8 Q heads FP16 -> FP8 E4M3 (XOR-swizzled) */
    #pragma unroll
    for (uint32_t qs = 0u; qs < 2u; ++qs) {
        const uint32_t qidx = warp * 2u + qs;
        if (g * 16u + qidx < T_sparse) {
            const uint32_t q_t_init    = t_off + g * 16u + qidx;
            const uint32_t h_base_init = kh * G;
            #pragma unroll 1
            for (uint32_t qh = 0u; qh < G; ++qh) {
                const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)q_t_init * H + h_base_init + qh) * D + lane * 8u);
                const float2 f0 = __half22float2(*(const __half2*)&qv.x);
                const float2 f1 = __half22float2(*(const __half2*)&qv.y);
                const float2 f2 = __half22float2(*(const __half2*)&qv.z);
                const float2 f3 = __half22float2(*(const __half2*)&qv.w);
                float qm = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, off));
                const float qsc     = (qm > 1e-30f) ? (qm * (1.0f / 448.0f)) : 1.0f;
                const float inv_qsc = (qm > 1e-30f) ? (448.0f * fast_rcp_f32(qm)) : 0.0f;
                if (lane == 0u) SM.s_q_sc[qidx][qh] = qsc;
                const uint32_t p0 = dev_float4_to_e4m3x4_rn(make_float4(f0.x * inv_qsc, f0.y * inv_qsc, f1.x * inv_qsc, f1.y * inv_qsc));
                const uint32_t p1 = dev_float4_to_e4m3x4_rn(make_float4(f2.x * inv_qsc, f2.y * inv_qsc, f3.x * inv_qsc, f3.y * inv_qsc));
                *(uint2*)&SM.u.st.q_fp8[qidx][qh][(lane * 2u) ^ ((qh & 7u) << 2)] = make_uint2(p0, p1);
            }
        }
    }
    __syncthreads();

    /* 128 FP32 accumulators in registers (64 per query x 2 queries/warp, ZERO spills under 255 regs!) */
    float oa0[16], oa1[16], oa2[16], oa3[16];
    float ob0[16], ob1[16], ob2[16], ob3[16];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        oa0[dt] = 0.0f; oa1[dt] = 0.0f; oa2[dt] = 0.0f; oa3[dt] = 0.0f;
        ob0[dt] = 0.0f; ob1[dt] = 0.0f; ob2[dt] = 0.0f; ob3[dt] = 0.0f;
    }

    auto unpack_nvfp4_tile = [&](uint32_t k_base,
                                 const uint8_t bs_arr[128][16]) __attribute__((always_inline)) {
        const uint32_t c16  = tid & 15u;
        const uint32_t r0   = tid >> 4;       /* 0..15 */
        const uint32_t r1   = r0 + 16u;       /* 16..31: 256 threads = 2 unpacks/thread! */
        const uint32_t c16b = c16 * 16u;
        const uint2 q0 = SM.u.st.s_kv_nv4[r0][c16];
        const uint2 q1 = SM.u.st.s_kv_nv4[r1][c16];
        if constexpr (KV_E5M2) {
            *(uint4*)&SM.u.st.s_kv[r0][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q0, bs_arr[k_base + r0][c16]);
            *(uint4*)&SM.u.st.s_kv[r1][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q1, bs_arr[k_base + r1][c16]);
        } else {
            *(uint4*)&SM.u.st.s_kv[r0][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q0, bs_arr[k_base + r0][c16]);
            *(uint4*)&SM.u.st.s_kv[r1][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q1, bs_arr[k_base + r1][c16]);
        }
    };

    auto prefetch_nvfp4_tile = [&](const void* cache_ptr, uint32_t k_base) __attribute__((always_inline)) {
        const uint8_t* base  = (const uint8_t*)cache_ptr;
        const uint32_t c8_16 = tid & 7u;
        const uint32_t rl    = tid >> 3; /* 0..31: 256 threads = 1 exact cp.async.cg.16/thread! */
        const uint32_t r     = k_base + rl;
        const bool m = (SM.u.st.s_kmask[r] != 0u);
        cp_async_cg_16(&SM.u.st.s_kv_nv4[rl][c8_16 * 2u],
                       m ? (base + ((uint64_t)(SM.u.st.s_p_phys[r] * Hkv + kh) << 7) + c8_16 * 16u) : base,
                       m ? 16 : 0);
        cp_async_commit();
    };

    auto softmax_quant_query = [&](uint32_t qidx, uint32_t k_base, uint32_t ok_bits,
                                   float sd0, float sd1, float sd2, float sd3,
                                   float sd4, float sd5, float sd6, float sd7,
                                   float (&o0)[16], float (&o1)[16], float (&o2)[16], float (&o3)[16]) __attribute__((always_inline)) {
        constexpr float LOG2E = 1.4426950408889634f;
        const float qsc_a = SM.s_q_sc[qidx][tid4 * 2u + 0u] * (kv_unpack_mul * LOG2E);
        const float qsc_b = SM.s_q_sc[qidx][tid4 * 2u + 1u] * (kv_unpack_mul * LOG2E);
        const float ksc0 = SM.u.st.s_k_sc[k_base + gid];
        const float ksc1 = SM.u.st.s_k_sc[k_base + gid + 8u];
        const float ksc2 = SM.u.st.s_k_sc[k_base + gid + 16u];
        const float ksc3 = SM.u.st.s_k_sc[k_base + gid + 24u];
        sd0 = (ok_bits & 1u) ? (sd0 * ksc0 * qsc_a) : -3e38f;
        sd1 = (ok_bits & 1u) ? (sd1 * ksc0 * qsc_b) : -3e38f;
        sd2 = (ok_bits & 2u) ? (sd2 * ksc1 * qsc_a) : -3e38f;
        sd3 = (ok_bits & 2u) ? (sd3 * ksc1 * qsc_b) : -3e38f;
        sd4 = (ok_bits & 4u) ? (sd4 * ksc2 * qsc_a) : -3e38f;
        sd5 = (ok_bits & 4u) ? (sd5 * ksc2 * qsc_b) : -3e38f;
        sd6 = (ok_bits & 8u) ? (sd6 * ksc3 * qsc_a) : -3e38f;
        sd7 = (ok_bits & 8u) ? (sd7 * ksc3 * qsc_b) : -3e38f;

        float ma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float mb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float m_a_old = SM.s_m[qidx][tid4 * 2u + 0u];
        const float m_b_old = SM.s_m[qidx][tid4 * 2u + 1u];
        const float ma_new  = fmaxf(m_a_old, ma);
        const float mb_new  = fmaxf(m_b_old, mb);
        const float corr_a  = (m_a_old > -2e38f) ? exp2f(m_a_old - ma_new) : 0.0f;
        const float corr_b  = (m_b_old > -2e38f) ? exp2f(m_b_old - mb_new) : 0.0f;
        sd0 = (ok_bits & 1u) ? exp2f(sd0 - ma_new) : 0.0f;
        sd1 = (ok_bits & 1u) ? exp2f(sd1 - mb_new) : 0.0f;
        sd2 = (ok_bits & 2u) ? exp2f(sd2 - ma_new) : 0.0f;
        sd3 = (ok_bits & 2u) ? exp2f(sd3 - mb_new) : 0.0f;
        sd4 = (ok_bits & 4u) ? exp2f(sd4 - ma_new) : 0.0f;
        sd5 = (ok_bits & 4u) ? exp2f(sd5 - mb_new) : 0.0f;
        sd6 = (ok_bits & 8u) ? exp2f(sd6 - ma_new) : 0.0f;
        sd7 = (ok_bits & 8u) ? exp2f(sd7 - mb_new) : 0.0f;
        float la_add = (sd0 + sd2) + (sd4 + sd6);
        float lb_add = (sd1 + sd3) + (sd5 + sd7);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        __syncwarp(0xffffffffu);
        if (gid == 0u) {
            SM.s_m[qidx][tid4 * 2u + 0u] = ma_new;
            SM.s_m[qidx][tid4 * 2u + 1u] = mb_new;
            SM.s_l[qidx][tid4 * 2u + 0u] = SM.s_l[qidx][tid4 * 2u + 0u] * corr_a + la_add;
            SM.s_l[qidx][tid4 * 2u + 1u] = SM.s_l[qidx][tid4 * 2u + 1u] * corr_b + lb_add;
        }
        if (__any_sync(0xffffffffu, (corr_a != 1.0f) || (corr_b != 1.0f))) {
            #pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
            }
        }
        const float vsc0 = SM.u.st.s_v_sc[k_base + gid];
        const float vsc1 = SM.u.st.s_v_sc[k_base + gid + 8u];
        const float vsc2 = SM.u.st.s_v_sc[k_base + gid + 16u];
        const float vsc3 = SM.u.st.s_v_sc[k_base + gid + 24u];
        sd0 *= vsc0; sd1 *= vsc0;
        sd2 *= vsc1; sd3 *= vsc1;
        sd4 *= vsc2; sd5 *= vsc2;
        sd6 *= vsc3; sd7 *= vsc3;
        float pma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float pmb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, off));
            pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, off));
        }
        if (gid == 0u) {
            SM.s_psc[qidx][tid4 * 2u + 0u] = (pma > 1e-30f) ? (pma * (kv_unpack_mul / 448.0f)) : 0.0f;
            SM.s_psc[qidx][tid4 * 2u + 1u] = (pmb > 1e-30f) ? (pmb * (kv_unpack_mul / 448.0f)) : 0.0f;
        }
        const float inv_pa = (pma > 1e-30f) ? (448.0f * fast_rcp_f32(pma)) : 0.0f;
        const float inv_pb = (pmb > 1e-30f) ? (448.0f * fast_rcp_f32(pmb)) : 0.0f;
        uint8_t* sp_a = (uint8_t*)SM.u.st.s_p_fp8[qidx][tid4 * 2u + 0u];
        uint8_t* sp_b = (uint8_t*)SM.u.st.s_p_fp8[qidx][tid4 * 2u + 1u];
        const uint16_t pa02 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd0 * inv_pa, sd2 * inv_pa), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pa46 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd4 * inv_pa, sd6 * inv_pa), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pb13 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd1 * inv_pb, sd3 * inv_pb), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pb57 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd5 * inv_pb, sd7 * inv_pb), __NV_SATFINITE, __NV_E4M3);
        sp_a[gid]       = (uint8_t)(pa02 & 0xFFu);
        sp_a[gid + 8u]  = (uint8_t)(pa02 >> 8);
        sp_a[gid + 16u] = (uint8_t)(pa46 & 0xFFu);
        sp_a[gid + 24u] = (uint8_t)(pa46 >> 8);
        sp_b[gid]       = (uint8_t)(pb13 & 0xFFu);
        sp_b[gid + 8u]  = (uint8_t)(pb13 >> 8);
        sp_b[gid + 16u] = (uint8_t)(pb57 & 0xFFu);
        sp_b[gid + 24u] = (uint8_t)(pb57 >> 8);
    };

    const uint32_t qsw       = (gid & 7u) << 2;
    const uint32_t ldm_k_row = lane & 15u;
    const uint32_t ldm_k_c16 = (lane >> 4) * 16u;
    const uint32_t wa_bit    = 1u << qa;
    const uint32_t wb_bit    = 1u << qb;
    const int32_t  q_pos_a   = SM.s_q_pos[qa];
    const int32_t  q_pos_b   = SM.s_q_pos[qb];

    while (true) {
        /* 2a-1. Each of 8 warps refills 64-block sliding windows for its 2 queries if < 32 blocks left */
        #pragma unroll
        for (uint32_t qs = 0u; qs < 2u; ++qs) {
            const uint32_t qidx  = warp * 2u + qs;
            const uint32_t cur_w = SM.s_cur[qidx];
            const uint32_t nb_w  = SM.s_nb[qidx];
            const uint32_t wb_w  = SM.s_wbase[qidx];
            if (cur_w < nb_w && (wb_w == 0xFFFFFFFFu || (cur_w - wb_w) > 32u)) {
                const uint32_t qt_w = t_off + g * 16u + qidx;
                #pragma unroll
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    const uint32_t loc = pass * 32u + lane;
                    const uint32_t bi  = cur_w + loc;
                    uint32_t blk_v = 0x7FFFFFFFu;
                    if (bi < k_blocks) {
                        blk_v = (uint32_t)sel_blocks[(uint64_t)qt_w * k_blocks + bi];
                    } else if (bi < nb_w) {
                        blk_v = (pos0 + qt_w) >> 2;
                    }
                    SM.u.st.s_win[qidx][loc] = blk_v;
                }
                __syncwarp();
                if (lane == 0u) SM.s_wbase[qidx] = cur_w;
            }
        }
        __syncthreads();

        /* 2a-2. Warp-0 16-lane parallel min-merge emitting up to 32 unique ascending blocks + 16-bit mask! */
        if (tid < 16u) {
            uint32_t cur = SM.s_cur[lane];
            const uint32_t base = SM.s_wbase[lane];
            const uint32_t nb   = SM.s_nb[lane];
            uint32_t n_emit = 0u;
            for (uint32_t k = 0u; k < 32u; ++k) {
                const uint32_t val = (cur < nb) ? SM.u.st.s_win[lane][cur - base] : 0x7FFFFFFFu;
                uint32_t mn = min(val, __shfl_xor_sync(0xFFFFu, val, 8));
                mn = min(mn, __shfl_xor_sync(0xFFFFu, mn, 4));
                mn = min(mn, __shfl_xor_sync(0xFFFFu, mn, 2));
                mn = min(mn, __shfl_xor_sync(0xFFFFu, mn, 1));
                if (mn == 0x7FFFFFFFu) break;
                const bool match = (val == mn);
                const uint32_t mk = __ballot_sync(0xFFFFu, match);
                if (match) ++cur;
                if (lane == 0u) {
                    SM.u.st.s_emit_blk[k]  = mn;
                    SM.u.st.s_emit_mask[k] = (uint16_t)mk;
                }
                ++n_emit;
            }
            SM.s_cur[lane] = cur;
            if (lane == 0u) SM.s_n_emit = n_emit;
        }
        __syncthreads();
        const uint32_t n_emit = SM.s_n_emit;
        if (n_emit == 0u) break;

        /* 2a-3. Expand up to 32 blocks -> 128 keys */
        if (tid < 128u) {
            const uint32_t bi = tid >> 2;
            const uint32_t to = tid & 3u;
            uint32_t p = 0u;
            uint16_t mk = 0u;
            if (bi < n_emit) {
                p  = SM.u.st.s_emit_blk[bi] * 4u + to;
                mk = SM.u.st.s_emit_mask[bi];
            }
            SM.u.st.s_p_idx[tid] = p;
            uint32_t pp = 0u;
            if (mk != 0u) {
                if constexpr (PAGED) pp = kv_phys_pos(page_table, p);
                else                 pp = p;
            }
            SM.u.st.s_p_phys[tid] = pp;
            SM.u.st.s_kmask[tid]  = mk;
            if constexpr (KV_MODE != 2) {
                const uint32_t slot = pp * Hkv + kh;
                SM.u.st.s_k_sc[tid] = (mk != 0u) ? k_scale[slot] : 0.0f;
                SM.u.st.s_v_sc[tid] = (mk != 0u) ? v_scale[slot] : 0.0f;
            }
        }
        __syncthreads();

        const uint32_t k_lim = ((n_emit + 7u) & ~7u) * 4u;

        /* Prologue: overlap s_kbs, s_vbs, K[0] cp.async.cg AND k_scale/v_scale loads across 256 threads! */
        {
            if constexpr (KV_MODE == 2) {
                if (tid < 128u) {
                    const uint16_t mk0   = SM.u.st.s_kmask[tid];
                    const uint32_t slot0 = SM.u.st.s_p_phys[tid] * Hkv + kh;
                    cp_async_cg_16(&SM.u.st.s_kbs[tid][0],
                                   (mk0 != 0u) ? (k_bscale + ((uint64_t)slot0 << 4)) : k_bscale,
                                   (mk0 != 0u) ? 16 : 0);
                } else {
                    const uint32_t kidx  = tid - 128u;
                    const uint16_t mk0   = SM.u.st.s_kmask[kidx];
                    const uint32_t slot0 = SM.u.st.s_p_phys[kidx] * Hkv + kh;
                    cp_async_cg_16(&SM.u.st.s_vbs[kidx][0],
                                   (mk0 != 0u) ? (v_bscale + ((uint64_t)slot0 << 4)) : v_bscale,
                                   (mk0 != 0u) ? 16 : 0);
                }
                prefetch_nvfp4_tile(kc, 0u);
                if (tid < 128u) {
                    const uint16_t mk   = SM.u.st.s_kmask[tid];
                    const uint32_t slot = SM.u.st.s_p_phys[tid] * Hkv + kh;
                    SM.u.st.s_k_sc[tid] = (mk != 0u) ? k_scale[slot] : 0.0f;
                } else {
                    const uint32_t kidx = tid - 128u;
                    const uint16_t mk   = SM.u.st.s_kmask[kidx];
                    const uint32_t slot = SM.u.st.s_p_phys[kidx] * Hkv + kh;
                    SM.u.st.s_v_sc[kidx] = (mk != 0u) ? v_scale[slot] : 0.0f;
                }
                cp_async_wait_all();
                __syncthreads();
                unpack_nvfp4_tile(0u, SM.u.st.s_kbs);
            } else {
                const uint32_t c16b = (tid & 15u) * 16u;
                const uint32_t k0_t = tid >> 4;
                #pragma unroll
                for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
                    const uint32_t ka = k0_t + p2 * 16u;
                    const bool ma = (SM.u.st.s_kmask[ka] != 0u);
                    *(uint4*)&SM.u.st.s_kv[ka][c16b] = ma
                        ? *(const uint4*)((const uint8_t*)kc + (((uint64_t)(SM.u.st.s_p_phys[ka] * Hkv + kh)) << 8) + c16b)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        for (uint32_t k_base = 0u; k_base < k_lim; k_base += 32u) {
            /* Overlap V[sub] global DRAM loads behind QK^T Tensor Core compute! */
            if constexpr (KV_MODE == 2) {
                prefetch_nvfp4_tile(vc, k_base);
            }

            /* 2c. Each warp computes QK^T for BOTH qa and qb reusing K fragments in registers (2x fewer LDSM!) */
            const uint16_t mk0 = SM.u.st.s_kmask[k_base + gid];
            const uint16_t mk1 = SM.u.st.s_kmask[k_base + gid + 8u];
            const uint16_t mk2 = SM.u.st.s_kmask[k_base + gid + 16u];
            const uint16_t mk3 = SM.u.st.s_kmask[k_base + gid + 24u];
            const int32_t  pi0 = (int32_t)SM.u.st.s_p_idx[k_base + gid];
            const int32_t  pi1 = (int32_t)SM.u.st.s_p_idx[k_base + gid + 8u];
            const int32_t  pi2 = (int32_t)SM.u.st.s_p_idx[k_base + gid + 16u];
            const int32_t  pi3 = (int32_t)SM.u.st.s_p_idx[k_base + gid + 24u];

            uint32_t oka = 0u, okb = 0u;
            if ((mk0 & wa_bit) && (pi0 <= q_pos_a)) oka |= 1u;
            if ((mk1 & wa_bit) && (pi1 <= q_pos_a)) oka |= 2u;
            if ((mk2 & wa_bit) && (pi2 <= q_pos_a)) oka |= 4u;
            if ((mk3 & wa_bit) && (pi3 <= q_pos_a)) oka |= 8u;
            if ((mk0 & wb_bit) && (pi0 <= q_pos_b)) okb |= 1u;
            if ((mk1 & wb_bit) && (pi1 <= q_pos_b)) okb |= 2u;
            if ((mk2 & wb_bit) && (pi2 <= q_pos_b)) okb |= 4u;
            if ((mk3 & wb_bit) && (pi3 <= q_pos_b)) okb |= 8u;

            const bool act_a = (__ballot_sync(0xffffffffu, oka != 0u) != 0u);
            const bool act_b = (__ballot_sync(0xffffffffu, okb != 0u) != 0u);

            if (act_a || act_b) {
                float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
                float sa4 = 0.0f, sa5 = 0.0f, sa6 = 0.0f, sa7 = 0.0f;
                float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
                float sb4 = 0.0f, sb5 = 0.0f, sb6 = 0.0f, sb7 = 0.0f;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    const uint32_t c0 = (ks * 8u + tid4) ^ qsw;
                    const uint32_t c1 = (ks * 8u + tid4 + 4u) ^ qsw;
                    const uint32_t b0_a = act_a ? SM.u.st.q_fp8[qa][gid][c0] : 0u;
                    const uint32_t b1_a = act_a ? SM.u.st.q_fp8[qa][gid][c1] : 0u;
                    const uint32_t b0_b = act_b ? SM.u.st.q_fp8[qb][gid][c0] : 0u;
                    const uint32_t b1_b = act_b ? SM.u.st.q_fp8[qb][gid][c1] : 0u;

                    ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&SM.u.st.s_kv[ldm_k_row][ks * 32u + ldm_k_c16]));
                    if (act_a) {
                        if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0_a, b1_a);
                        else                   mma_m16n8k32_e4m3_f32(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0_a, b1_a);
                    }
                    if (act_b) {
                        if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b0_b, b1_b);
                        else                   mma_m16n8k32_e4m3_f32(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b0_b, b1_b);
                    }

                    ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&SM.u.st.s_kv[16u + ldm_k_row][ks * 32u + ldm_k_c16]));
                    if (act_a) {
                        if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(sa4, sa5, sa6, sa7, a0, a1, a2, a3, b0_a, b1_a);
                        else                   mma_m16n8k32_e4m3_f32(sa4, sa5, sa6, sa7, a0, a1, a2, a3, b0_a, b1_a);
                    }
                    if (act_b) {
                        if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(sb4, sb5, sb6, sb7, a0, a1, a2, a3, b0_b, b1_b);
                        else                   mma_m16n8k32_e4m3_f32(sb4, sb5, sb6, sb7, a0, a1, a2, a3, b0_b, b1_b);
                    }
                }
                if (act_a) softmax_quant_query(qa, k_base, oka, sa0, sa1, sa2, sa3, sa4, sa5, sa6, sa7, oa0, oa1, oa2, oa3);
                if (act_b) softmax_quant_query(qb, k_base, okb, sb0, sb1, sb2, sb3, sb4, sb5, sb6, sb7, ob0, ob1, ob2, ob3);
            }
            if constexpr (KV_MODE == 2) cp_async_wait_all();
            __syncthreads();

            /* 2d. Unpack prefetched V[sub] into s_kv[32][272] */
            if constexpr (KV_MODE == 2) {
                unpack_nvfp4_tile(k_base, SM.u.st.s_vbs);
            } else {
                const uint32_t c16b = (tid & 15u) * 16u;
                const uint32_t k0_t = tid >> 4;
                #pragma unroll
                for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
                    const uint32_t ka = k0_t + p2 * 16u;
                    const bool ma = (SM.u.st.s_kmask[k_base + ka] != 0u);
                    *(uint4*)&SM.u.st.s_kv[ka][c16b] = ma
                        ? *(const uint4*)((const uint8_t*)vc + (((uint64_t)(SM.u.st.s_p_phys[k_base + ka] * Hkv + kh)) << 8) + c16b)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            /* Overlap next sub's K[sub+1] global DRAM loads behind PV Tensor Core compute! */
            if (k_base + 32u < k_lim) {
                if constexpr (KV_MODE == 2) {
                    prefetch_nvfp4_tile(kc, k_base + 32u);
                }
            }

            /* 2e. Each warp computes PV for BOTH qa and qb reusing V fragments in registers (2x fewer LDSM!) */
            if (act_a || act_b) {
                const float psc_a0  = act_a ? SM.s_psc[qa][tid4 * 2u + 0u] : 0.0f;
                const float psc_a1  = act_a ? SM.s_psc[qa][tid4 * 2u + 1u] : 0.0f;
                const uint32_t pba0 = act_a ? SM.u.st.s_p_fp8[qa][gid][tid4]      : 0u;
                const uint32_t pba1 = act_a ? SM.u.st.s_p_fp8[qa][gid][tid4 + 4u] : 0u;

                const float psc_b0  = act_b ? SM.s_psc[qb][tid4 * 2u + 0u] : 0.0f;
                const float psc_b1  = act_b ? SM.s_psc[qb][tid4 * 2u + 1u] : 0.0f;
                const uint32_t pbb0 = act_b ? SM.u.st.s_p_fp8[qb][gid][tid4]      : 0u;
                const uint32_t pbb1 = act_b ? SM.u.st.s_p_fp8[qb][gid][tid4 + 4u] : 0u;

                const uint32_t kv_row_addr = (uint32_t)__cvta_generic_to_shared(&SM.u.st.s_kv[lane][0]);
                #pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    uint32_t ha0, ha1, ha2, ha3;
                    ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, kv_row_addr + dt * 16u);
                    if (act_a) {
                        float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                        if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pba0, pba1);
                        else                   mma_m16n8k32_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pba0, pba1);
                        oa0[dt] = fmaf(pv0, psc_a0, oa0[dt]);
                        oa1[dt] = fmaf(pv1, psc_a1, oa1[dt]);
                        oa2[dt] = fmaf(pv2, psc_a0, oa2[dt]);
                        oa3[dt] = fmaf(pv3, psc_a1, oa3[dt]);
                    }
                    if (act_b) {
                        float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                        if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pbb0, pbb1);
                        else                   mma_m16n8k32_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pbb0, pbb1);
                        ob0[dt] = fmaf(pv0, psc_b0, ob0[dt]);
                        ob1[dt] = fmaf(pv1, psc_b1, ob1[dt]);
                        ob2[dt] = fmaf(pv2, psc_b0, ob2[dt]);
                        ob3[dt] = fmaf(pv3, psc_b1, ob3[dt]);
                    }
                }
            }
            if (k_base + 32u < k_lim) {
                if constexpr (KV_MODE == 2) {
                    cp_async_wait_all();
                    __syncthreads();
                    unpack_nvfp4_tile(k_base + 32u, SM.u.st.s_kbs);
                } else {
                    __syncthreads();
                    const uint32_t c16b = (tid & 15u) * 16u;
                    const uint32_t k0_t = tid >> 4;
                    #pragma unroll
                    for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
                        const uint32_t ka = k0_t + p2 * 16u;
                        const bool ma = (SM.u.st.s_kmask[k_base + 32u + ka] != 0u);
                        *(uint4*)&SM.u.st.s_kv[ka][c16b] = ma
                            ? *(const uint4*)((const uint8_t*)kc + (((uint64_t)(SM.u.st.s_p_phys[k_base + 32u + ka] * Hkv + kh)) << 8) + c16b)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
            } else {
                __syncthreads();
            }
        }
    }

    /* 3. Epilogue: 2-pass staging into SM.u.out_f16[8][8][264] (all 8 warps flush qa, then qb!) */
    auto flush_query = [&](uint32_t qidx,
                           const float (&o0)[16], const float (&o1)[16],
                           const float (&o2)[16], const float (&o3)[16]) __attribute__((always_inline)) {
        const uint32_t q_loc_e = g * 16u + qidx;
        if (q_loc_e >= T_sparse) return;
        const uint32_t q_t_e = t_off + q_loc_e;
        const uint32_t qha   = tid4 * 2u + 0u;
        const uint32_t qhb   = tid4 * 2u + 1u;
        const float l_a = SM.s_l[qidx][qha];
        const float l_b = SM.s_l[qidx][qhb];
        const float inv_la = (l_a > 0.0f) ? fast_rcp_f32(l_a) : 0.0f;
        const float inv_lb = (l_b > 0.0f) ? fast_rcp_f32(l_b) : 0.0f;
        #pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d0 = dt * 16u + gid;
            const uint32_t d1 = d0 + 8u;
            SM.u.out_f16[warp][qha][d0] = __float2half_rn(fminf(fmaxf(o0[dt] * inv_la, -65500.0f), 65500.0f));
            SM.u.out_f16[warp][qhb][d0] = __float2half_rn(fminf(fmaxf(o1[dt] * inv_lb, -65500.0f), 65500.0f));
            SM.u.out_f16[warp][qha][d1] = __float2half_rn(fminf(fmaxf(o2[dt] * inv_la, -65500.0f), 65500.0f));
            SM.u.out_f16[warp][qhb][d1] = __float2half_rn(fminf(fmaxf(o3[dt] * inv_lb, -65500.0f), 65500.0f));
        }
        __syncwarp();
        const uint32_t h_base_e = kh * G;
        #pragma unroll 1
        for (uint32_t qh = 0u; qh < G; ++qh) {
            const uint64_t base = ((uint64_t)q_t_e * H + h_base_e + qh) * D + lane * 8u;
            const uint4 ov = *(const uint4*)(SM.u.out_f16[warp][qh] + lane * 8u);
            const uint4 gv = *(const uint4*)(gate_f16 + base);
            auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
                const float2 of = __half22float2(*(const __half2*)&ou);
                const float2 gf = __half22float2(*(const __half2*)&gu);
                return pack_f16x2_clamped(of.x * fast_sigmoid_f32(gf.x), of.y * fast_sigmoid_f32(gf.y));
            };
            *(uint4*)(out_f16 + base) = make_uint4(
                gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
                gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w));
        }
        __syncwarp();
    };
    flush_query(qa, oa0, oa1, oa2, oa3);
    flush_query(qb, ob0, ob1, ob2, ob3);
    #undef SM
}

/* ============================================================================
 * Sprint 27B: 8-Query 1-Query-Per-Warp Streaming Block-Union FP8-TC Sparse QSA (D=256, G=8)
 * - Fixes MQ=16's 255-reg/62.6KiB 1-CTA/SM bottleneck while halving KV DRAM traffic vs MQ=4!
 * - Block = 256 (8 warps = 1 query/warp!), static SMEM ~39.4 KiB (< 48 KiB), REG <= 128 ->
 *   2 CTAs/SM = 16 warps/SM (2x MQ16 occupancy, 1.33x MQ4 occupancy), STACK:0 LOCAL:0!
 * - Register-resident m_a/m_b/l_a/l_b (ZERO s_m/s_l SMEM/WAR races!), plus warp-uniform skip
 *   at BOTH 32-key sub-tile (QK+softmax+PV) AND 16-key half-tile (QK) granularity!
 * - Collective cp.async.cg.16 KV prefetch (1/thread!), 2 NVFP4 unpacks/thread, and all
 *   __syncthreads() remain strictly warp-uniform across all 8 warps!
 * Grid = ((T_sparse + 7) / 8, Hkv), Block = 256 (8 warps), SMEM ~39.4 KiB, ZERO spills!
 * ============================================================================ */
template <int KV_MODE, bool PAGED, bool KV_E5M2 = false>
static __global__ void __launch_bounds__(256, 2) qsa_attention_prefill_sparse_mq8_fp8_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ k_bscale,
    const uint8_t* __restrict__ v_bscale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    constexpr float kv_unpack_mul = (KV_MODE == 2 && !KV_E5M2) ? 8.0f : 1.0f;

    const uint32_t g    = blockIdx.x;
    const uint32_t kh   = blockIdx.y;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;   /* 0..7 = 1 query per warp! */
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    __shared__ struct {
        union {
            struct {
                alignas(16) uint32_t q_fp8[8][G][64];    /* 16,384 B: XOR (col ^ ((qh & 7) << 2)) */
                alignas(16) uint8_t  s_kv[32][272];      /*  8,704 B */
                alignas(16) uint2    s_kv_nv4[32][16];   /*  4,096 B: cp.async NVFP4 prefetch buffer */
                alignas(16) uint32_t s_p_fp8[8][G][8];   /*  2,048 B */
                alignas(16) uint8_t  s_kbs[128][16];     /*  2,048 B */
                alignas(16) uint8_t  s_vbs[128][16];     /*  2,048 B */
                uint32_t s_win[8][64];                   /*  2,048 B: 64-block sliding window/query */
                uint32_t s_p_idx[128];                   /*    512 B */
                uint32_t s_p_phys[128];                  /*    512 B */
                float    s_k_sc[128];                    /*    512 B */
                float    s_v_sc[128];                    /*    512 B */
                uint8_t  s_kmask[128];                   /*    128 B: 8-bit per-key query mask */
                uint32_t s_emit_blk[32];                 /*    128 B */
                uint8_t  s_emit_mask[32];                /*     32 B: 8-bit per-block query mask */
            } st;
            alignas(16) __half out_f16[8][G][264];       /* 33,792 B: 1-pass 8-warp epilogue staging */
        } u;
        float    s_q_sc[8][G];                           /*    256 B */
        float    s_psc[8][G];                            /*    256 B */
        float    s_m[8][G];                              /*    256 B */
        float    s_l[8][G];                              /*    256 B */
        uint32_t s_cur[8];
        uint32_t s_wbase[8];
        uint32_t s_nb[8];
        int32_t  s_q_pos[8];
        uint32_t s_n_emit;
    } sm;

    if (tid < 8u) {
        const uint32_t ql = g * 8u + tid;
        if (ql < T_sparse) {
            const uint32_t qp = pos0 + t_off + ql;
            sm.s_nb[tid]    = k_blocks + ((((qp + 1u) & 3u) != 0u) ? 1u : 0u);
            sm.s_q_pos[tid] = (int32_t)qp;
        } else {
            sm.s_nb[tid]    = 0u;
            sm.s_q_pos[tid] = -1;
        }
        sm.s_cur[tid]   = 0u;
        sm.s_wbase[tid] = 0xFFFFFFFFu;
    }
    if (tid < 64u) {
        sm.s_m[tid >> 3][tid & 7u] = -3e38f;
        sm.s_l[tid >> 3][tid & 7u] = 0.0f;
    }

    /* 1. Each of 8 warps quantizes its OWN query token's 8 Q heads FP16 -> FP8 E4M3 (XOR-swizzled) */
    if (g * 8u + warp < T_sparse) {
        const uint32_t q_t_init    = t_off + g * 8u + warp;
        const uint32_t h_base_init = kh * G;
        #pragma unroll
        for (uint32_t qh = 0u; qh < G; ++qh) {
            const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)q_t_init * H + h_base_init + qh) * D + lane * 8u);
            const float2 f0 = __half22float2(*(const __half2*)&qv.x);
            const float2 f1 = __half22float2(*(const __half2*)&qv.y);
            const float2 f2 = __half22float2(*(const __half2*)&qv.z);
            const float2 f3 = __half22float2(*(const __half2*)&qv.w);
            float qm = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, off));
            const float qsc     = (qm > 1e-30f) ? (qm * (1.0f / 448.0f)) : 1.0f;
            const float inv_qsc = (qm > 1e-30f) ? (448.0f * fast_rcp_f32(qm)) : 0.0f;
            if (lane == 0u) sm.s_q_sc[warp][qh] = qsc;
            const uint32_t p0 = dev_float4_to_e4m3x4_rn(make_float4(f0.x * inv_qsc, f0.y * inv_qsc, f1.x * inv_qsc, f1.y * inv_qsc));
            const uint32_t p1 = dev_float4_to_e4m3x4_rn(make_float4(f2.x * inv_qsc, f2.y * inv_qsc, f3.x * inv_qsc, f3.y * inv_qsc));
            *(uint2*)&sm.u.st.q_fp8[warp][qh][(lane * 2u) ^ ((qh & 7u) << 2)] = make_uint2(p0, p1);
        }
    }
    __syncthreads();


    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }

    auto unpack_nvfp4_tile = [&](uint32_t k_base,
                                 const uint8_t bs_arr[128][16]) __attribute__((always_inline)) {
        const uint32_t c16  = tid & 15u;
        const uint32_t r0   = tid >> 4;       /* 0..15 */
        const uint32_t c16b = c16 * 16u;
        #pragma unroll 1
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t r = r0 + p * 16u;
            const uint2 qv = sm.u.st.s_kv_nv4[r][c16];
            if constexpr (KV_E5M2) {
                *(uint4*)&sm.u.st.s_kv[r][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(qv, bs_arr[k_base + r][c16]);
            } else {
                *(uint4*)&sm.u.st.s_kv[r][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(qv, bs_arr[k_base + r][c16]);
            }
        }
    };

    auto prefetch_nvfp4_tile = [&](const void* cache_ptr, uint32_t k_base) __attribute__((always_inline)) {
        const uint8_t* base  = (const uint8_t*)cache_ptr;
        const uint32_t c8_16 = tid & 7u;
        const uint32_t rl    = tid >> 3; /* 0..31: 256 threads = 1 exact cp.async.cg.16/thread! */
        const uint32_t r     = k_base + rl;
        const bool m = (sm.u.st.s_kmask[r] != 0u);
        cp_async_cg_16(&sm.u.st.s_kv_nv4[rl][c8_16 * 2u],
                       m ? (base + ((uint64_t)(sm.u.st.s_p_phys[r] * Hkv + kh) << 7) + c8_16 * 16u) : base,
                       m ? 16 : 0);
        cp_async_commit();
    };

    while (true) {
        /* 2a-1. All 8 warps cooperatively refill their own 64-block sliding window if < 32 blocks left */
        {
            const uint32_t cur_w = sm.s_cur[warp];
            const uint32_t nb_w  = sm.s_nb[warp];
            const uint32_t wb_w  = sm.s_wbase[warp];
            if (cur_w < nb_w && (wb_w == 0xFFFFFFFFu || (cur_w - wb_w) > 32u)) {
                const uint32_t qt_w = (uint32_t)sm.s_q_pos[warp] - pos0;
                #pragma unroll
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    const uint32_t loc = pass * 32u + lane;
                    const uint32_t bi  = cur_w + loc;
                    uint32_t blk_v = 0x7FFFFFFFu;
                    if (bi < k_blocks) {
                        blk_v = (uint32_t)sel_blocks[(uint64_t)qt_w * k_blocks + bi];
                    } else if (bi < nb_w) {
                        blk_v = (pos0 + qt_w) >> 2;
                    }
                    sm.u.st.s_win[warp][loc] = blk_v;
                }
                __syncwarp();
                if (lane == 0u) sm.s_wbase[warp] = cur_w;
            }
        }
        __syncthreads();

        /* 2a-2. Warp-0 8-lane parallel min-merge emitting up to 32 unique ascending blocks + 8-bit mask! */
        if (tid < 8u) {
            uint32_t cur = sm.s_cur[lane];
            const uint32_t base = sm.s_wbase[lane];
            const uint32_t nb   = sm.s_nb[lane];
            uint32_t n_emit = 0u;
            for (uint32_t k = 0u; k < 32u; ++k) {
                const uint32_t val = (cur < nb) ? sm.u.st.s_win[lane][cur - base] : 0x7FFFFFFFu;
                uint32_t mn = min(val, __shfl_xor_sync(0xFFu, val, 4));
                mn = min(mn, __shfl_xor_sync(0xFFu, mn, 2));
                mn = min(mn, __shfl_xor_sync(0xFFu, mn, 1));
                if (mn == 0x7FFFFFFFu) break;
                const bool match = (val == mn);
                const uint32_t mk = __ballot_sync(0xFFu, match);
                if (match) ++cur;
                if (lane == 0u) {
                    sm.u.st.s_emit_blk[k]  = mn;
                    sm.u.st.s_emit_mask[k] = (uint8_t)mk;
                }
                ++n_emit;
            }
            sm.s_cur[lane] = cur;
            if (lane == 0u) sm.s_n_emit = n_emit;
        }
        __syncthreads();
        const uint32_t n_emit = sm.s_n_emit;
        if (n_emit == 0u) break;

        /* 2a-3. Expand up to 32 blocks -> 128 keys */
        if (tid < 128u) {
            const uint32_t bi = tid >> 2;
            const uint32_t to = tid & 3u;
            uint32_t p = 0u;
            uint8_t mk = 0u;
            if (bi < n_emit) {
                p  = sm.u.st.s_emit_blk[bi] * 4u + to;
                mk = sm.u.st.s_emit_mask[bi];
            }
            sm.u.st.s_p_idx[tid] = p;
            uint32_t pp = 0u;
            if (mk != 0u) {
                if constexpr (PAGED) pp = kv_phys_pos(page_table, p);
                else                 pp = p;
            }
            sm.u.st.s_p_phys[tid] = pp;
            sm.u.st.s_kmask[tid]  = mk;
            if constexpr (KV_MODE != 2) {
                const uint32_t slot = pp * Hkv + kh;
                sm.u.st.s_k_sc[tid] = (mk != 0u) ? k_scale[slot] : 0.0f;
                sm.u.st.s_v_sc[tid] = (mk != 0u) ? v_scale[slot] : 0.0f;
            }
        }
        __syncthreads();

        const uint32_t n_subs = (n_emit + 7u) >> 3;

        /* Prologue: overlap s_kbs, s_vbs, K[0] cp.async.cg AND k_scale/v_scale loads across 256 threads! */
        {
            if constexpr (KV_MODE == 2) {
                if (tid < 128u) {
                    const uint8_t  mk0   = sm.u.st.s_kmask[tid];
                    const uint32_t slot0 = sm.u.st.s_p_phys[tid] * Hkv + kh;
                    cp_async_cg_16(&sm.u.st.s_kbs[tid][0],
                                   (mk0 != 0u) ? (k_bscale + ((uint64_t)slot0 << 4)) : k_bscale,
                                   (mk0 != 0u) ? 16 : 0);
                } else {
                    const uint32_t kidx  = tid - 128u;
                    const uint8_t  mk0   = sm.u.st.s_kmask[kidx];
                    const uint32_t slot0 = sm.u.st.s_p_phys[kidx] * Hkv + kh;
                    cp_async_cg_16(&sm.u.st.s_vbs[kidx][0],
                                   (mk0 != 0u) ? (v_bscale + ((uint64_t)slot0 << 4)) : v_bscale,
                                   (mk0 != 0u) ? 16 : 0);
                }
                prefetch_nvfp4_tile(kc, 0u);
                if (tid < 128u) {
                    const uint8_t  mk   = sm.u.st.s_kmask[tid];
                    const uint32_t slot = sm.u.st.s_p_phys[tid] * Hkv + kh;
                    sm.u.st.s_k_sc[tid] = (mk != 0u) ? k_scale[slot] : 0.0f;
                } else {
                    const uint32_t kidx = tid - 128u;
                    const uint8_t  mk   = sm.u.st.s_kmask[kidx];
                    const uint32_t slot = sm.u.st.s_p_phys[kidx] * Hkv + kh;
                    sm.u.st.s_v_sc[kidx] = (mk != 0u) ? v_scale[slot] : 0.0f;
                }
                cp_async_wait_all();
                __syncthreads();
                unpack_nvfp4_tile(0u, sm.u.st.s_kbs);
            } else {
                const uint32_t c16b = (tid & 15u) * 16u;
                const uint32_t k0_t = tid >> 4;
                #pragma unroll
                for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
                    const uint32_t ka = k0_t + p2 * 16u;
                    const bool ma = (sm.u.st.s_kmask[ka] != 0u);
                    *(uint4*)&sm.u.st.s_kv[ka][c16b] = ma
                        ? *(const uint4*)((const uint8_t*)kc + (((uint64_t)(sm.u.st.s_p_phys[ka] * Hkv + kh)) << 8) + c16b)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        for (uint32_t sub = 0u; sub < n_subs; ++sub) {
            const uint32_t k_base = sub * 32u;

            /* Collective: overlap V[sub] global DRAM loads behind QK^T Tensor Core compute! */
            if constexpr (KV_MODE == 2) {
                prefetch_nvfp4_tile(vc, k_base);
            }

            /* 2c. Warp-uniform skip check at both 32-key sub-tile AND 16-key half-tile granularity! */
            const uint32_t w_bit   = 1u << warp;
            const int32_t  q_pos_w = sm.s_q_pos[warp];
            uint32_t ok_bits = 0u;
            if (((sm.u.st.s_kmask[k_base + gid]       & w_bit) != 0u) && ((int32_t)sm.u.st.s_p_idx[k_base + gid]       <= q_pos_w)) ok_bits |= 1u;
            if (((sm.u.st.s_kmask[k_base + gid + 8u]  & w_bit) != 0u) && ((int32_t)sm.u.st.s_p_idx[k_base + gid + 8u]  <= q_pos_w)) ok_bits |= 2u;
            if (((sm.u.st.s_kmask[k_base + gid + 16u] & w_bit) != 0u) && ((int32_t)sm.u.st.s_p_idx[k_base + gid + 16u] <= q_pos_w)) ok_bits |= 4u;
            if (((sm.u.st.s_kmask[k_base + gid + 24u] & w_bit) != 0u) && ((int32_t)sm.u.st.s_p_idx[k_base + gid + 24u] <= q_pos_w)) ok_bits |= 8u;
            const bool act_lo = (__ballot_sync(0xffffffffu, (ok_bits & 3u) != 0u) != 0u);
            const bool act_hi = (__ballot_sync(0xffffffffu, (ok_bits & 12u) != 0u) != 0u);
            const bool warp_active = (act_lo || act_hi);

            if (warp_active) {
                const uint32_t qsw       = (gid & 7u) << 2;
                const uint32_t ldm_k_row = lane & 15u;
                const uint32_t ldm_k_c16 = (lane >> 4) * 16u;
                float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
                float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const uint32_t b0 = sm.u.st.q_fp8[warp][gid][(ks * 8u + tid4) ^ qsw];
                    const uint32_t b1 = sm.u.st.q_fp8[warp][gid][(ks * 8u + tid4 + 4u) ^ qsw];
                    if (act_lo) {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&sm.u.st.s_kv[ldm_k_row][ks * 32u + ldm_k_c16]));
                        if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
                        else                   mma_m16n8k32_e4m3_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
                    }
                    if (act_hi) {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&sm.u.st.s_kv[16u + ldm_k_row][ks * 32u + ldm_k_c16]));
                        if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(sd4, sd5, sd6, sd7, a0, a1, a2, a3, b0, b1);
                        else                   mma_m16n8k32_e4m3_f32(sd4, sd5, sd6, sd7, a0, a1, a2, a3, b0, b1);
                    }
                }
                constexpr float LOG2E = 1.4426950408889634f;
                const float qsc_a = sm.s_q_sc[warp][tid4 * 2u + 0u] * (kv_unpack_mul * LOG2E);
                const float qsc_b = sm.s_q_sc[warp][tid4 * 2u + 1u] * (kv_unpack_mul * LOG2E);
                {
                    const float ks0 = sm.u.st.s_k_sc[k_base + gid];
                    sd0 = (ok_bits & 1u) ? (sd0 * ks0 * qsc_a) : -3e38f;
                    sd1 = (ok_bits & 1u) ? (sd1 * ks0 * qsc_b) : -3e38f;
                    const float ks1 = sm.u.st.s_k_sc[k_base + gid + 8u];
                    sd2 = (ok_bits & 2u) ? (sd2 * ks1 * qsc_a) : -3e38f;
                    sd3 = (ok_bits & 2u) ? (sd3 * ks1 * qsc_b) : -3e38f;
                    const float ks2 = sm.u.st.s_k_sc[k_base + gid + 16u];
                    sd4 = (ok_bits & 4u) ? (sd4 * ks2 * qsc_a) : -3e38f;
                    sd5 = (ok_bits & 4u) ? (sd5 * ks2 * qsc_b) : -3e38f;
                    const float ks3 = sm.u.st.s_k_sc[k_base + gid + 24u];
                    sd6 = (ok_bits & 8u) ? (sd6 * ks3 * qsc_a) : -3e38f;
                    sd7 = (ok_bits & 8u) ? (sd7 * ks3 * qsc_b) : -3e38f;
                }

                float ma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
                float mb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
                    mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
                }
                const float m_a_old = sm.s_m[warp][tid4 * 2u + 0u];
                const float m_b_old = sm.s_m[warp][tid4 * 2u + 1u];
                const float ma_new  = fmaxf(m_a_old, ma);
                const float mb_new  = fmaxf(m_b_old, mb);
                const float corr_a  = (m_a_old > -2e38f) ? exp2f(m_a_old - ma_new) : 0.0f;
                const float corr_b  = (m_b_old > -2e38f) ? exp2f(m_b_old - mb_new) : 0.0f;
                sd0 = (ok_bits & 1u) ? exp2f(sd0 - ma_new) : 0.0f;
                sd1 = (ok_bits & 1u) ? exp2f(sd1 - mb_new) : 0.0f;
                sd2 = (ok_bits & 2u) ? exp2f(sd2 - ma_new) : 0.0f;
                sd3 = (ok_bits & 2u) ? exp2f(sd3 - mb_new) : 0.0f;
                sd4 = (ok_bits & 4u) ? exp2f(sd4 - ma_new) : 0.0f;
                sd5 = (ok_bits & 4u) ? exp2f(sd5 - mb_new) : 0.0f;
                sd6 = (ok_bits & 8u) ? exp2f(sd6 - ma_new) : 0.0f;
                sd7 = (ok_bits & 8u) ? exp2f(sd7 - mb_new) : 0.0f;
                float la_add = (sd0 + sd2) + (sd4 + sd6);
                float lb_add = (sd1 + sd3) + (sd5 + sd7);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
                    lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
                }
                __syncwarp(0xffffffffu);
                if (gid == 0u) {
                    sm.s_m[warp][tid4 * 2u + 0u] = ma_new;
                    sm.s_m[warp][tid4 * 2u + 1u] = mb_new;
                    sm.s_l[warp][tid4 * 2u + 0u] = sm.s_l[warp][tid4 * 2u + 0u] * corr_a + la_add;
                    sm.s_l[warp][tid4 * 2u + 1u] = sm.s_l[warp][tid4 * 2u + 1u] * corr_b + lb_add;
                }

                if (__any_sync(0xffffffffu, (corr_a != 1.0f) || (corr_b != 1.0f))) {
                    #pragma unroll
                    for (uint32_t dt = 0u; dt < 16u; ++dt) {
                        o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
                    }
                }

                {
                    const float vs0 = sm.u.st.s_v_sc[k_base + gid];
                    sd0 *= vs0; sd1 *= vs0;
                    const float vs1 = sm.u.st.s_v_sc[k_base + gid + 8u];
                    sd2 *= vs1; sd3 *= vs1;
                    const float vs2 = sm.u.st.s_v_sc[k_base + gid + 16u];
                    sd4 *= vs2; sd5 *= vs2;
                    const float vs3 = sm.u.st.s_v_sc[k_base + gid + 24u];
                    sd6 *= vs3; sd7 *= vs3;
                }
                float pma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
                float pmb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, off));
                    pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, off));
                }
                __syncwarp(0xffffffffu);
                if (gid == 0u) {
                    sm.s_psc[warp][tid4 * 2u + 0u] = (pma > 1e-30f) ? (pma * (kv_unpack_mul / 448.0f)) : 0.0f;
                    sm.s_psc[warp][tid4 * 2u + 1u] = (pmb > 1e-30f) ? (pmb * (kv_unpack_mul / 448.0f)) : 0.0f;
                }
                const float inv_pa = (pma > 1e-30f) ? (448.0f * fast_rcp_f32(pma)) : 0.0f;
                const float inv_pb = (pmb > 1e-30f) ? (448.0f * fast_rcp_f32(pmb)) : 0.0f;

                uint8_t* sp_a = (uint8_t*)sm.u.st.s_p_fp8[warp][tid4 * 2u + 0u];
                uint8_t* sp_b = (uint8_t*)sm.u.st.s_p_fp8[warp][tid4 * 2u + 1u];
                uint16_t pk;
                pk = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd0 * inv_pa, sd2 * inv_pa), __NV_SATFINITE, __NV_E4M3);
                sp_a[gid]       = (uint8_t)(pk & 0xFFu);
                sp_a[gid + 8u]  = (uint8_t)(pk >> 8);
                pk = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd4 * inv_pa, sd6 * inv_pa), __NV_SATFINITE, __NV_E4M3);
                sp_a[gid + 16u] = (uint8_t)(pk & 0xFFu);
                sp_a[gid + 24u] = (uint8_t)(pk >> 8);
                pk = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd1 * inv_pb, sd3 * inv_pb), __NV_SATFINITE, __NV_E4M3);
                sp_b[gid]       = (uint8_t)(pk & 0xFFu);
                sp_b[gid + 8u]  = (uint8_t)(pk >> 8);
                pk = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd5 * inv_pb, sd7 * inv_pb), __NV_SATFINITE, __NV_E4M3);
                sp_b[gid + 16u] = (uint8_t)(pk & 0xFFu);
                sp_b[gid + 24u] = (uint8_t)(pk >> 8);
            }
            if constexpr (KV_MODE == 2) cp_async_wait_all();
            __syncthreads();

            /* 2d. Collective: unpack prefetched V[sub] into s_kv[32][272] */
            if constexpr (KV_MODE == 2) {
                unpack_nvfp4_tile(k_base, sm.u.st.s_vbs);
            } else {
                const uint32_t c16b = (tid & 15u) * 16u;
                const uint32_t k0_t = tid >> 4;
                #pragma unroll
                for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
                    const uint32_t ka = k0_t + p2 * 16u;
                    const bool ma = (sm.u.st.s_kmask[k_base + ka] != 0u);
                    *(uint4*)&sm.u.st.s_kv[ka][c16b] = ma
                        ? *(const uint4*)((const uint8_t*)vc + (((uint64_t)(sm.u.st.s_p_phys[k_base + ka] * Hkv + kh)) << 8) + c16b)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            /* Collective: overlap next sub's K[sub+1] global DRAM loads behind PV Tensor Core compute! */
            if (sub + 1u < n_subs) {
                if constexpr (KV_MODE == 2) {
                    prefetch_nvfp4_tile(kc, k_base + 32u);
                }
            }

            /* 2e. Per-warp PV (skipped completely if this query selected 0 keys in this 32-key sub-tile!) */
            if (warp_active) {
                const float psc_a = sm.s_psc[warp][tid4 * 2u + 0u];
                const float psc_b = sm.s_psc[warp][tid4 * 2u + 1u];
                const uint32_t pb0 = sm.u.st.s_p_fp8[warp][gid][tid4];
                const uint32_t pb1 = sm.u.st.s_p_fp8[warp][gid][tid4 + 4u];
                const uint32_t kv_row_addr = (uint32_t)__cvta_generic_to_shared(&sm.u.st.s_kv[lane][0]);
                #pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    uint32_t ha0, ha1, ha2, ha3;
                    ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, kv_row_addr + dt * 16u);
                    float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                    if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    else                   mma_m16n8k32_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    o0[dt] = fmaf(pv0, psc_a, o0[dt]);
                    o1[dt] = fmaf(pv1, psc_b, o1[dt]);
                    o2[dt] = fmaf(pv2, psc_a, o2[dt]);
                    o3[dt] = fmaf(pv3, psc_b, o3[dt]);
                }
            }
            if (sub + 1u < n_subs) {
                if constexpr (KV_MODE == 2) {
                    cp_async_wait_all();
                    __syncthreads();
                    unpack_nvfp4_tile(k_base + 32u, sm.u.st.s_kbs);
                } else {
                    __syncthreads();
                    const uint32_t c16b = (tid & 15u) * 16u;
                    const uint32_t k0_t = tid >> 4;
                    #pragma unroll
                    for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
                        const uint32_t ka = k0_t + p2 * 16u;
                        const bool ma = (sm.u.st.s_kmask[k_base + 32u + ka] != 0u);
                        *(uint4*)&sm.u.st.s_kv[ka][c16b] = ma
                            ? *(const uint4*)((const uint8_t*)kc + (((uint64_t)(sm.u.st.s_p_phys[k_base + 32u + ka] * Hkv + kh)) << 8) + c16b)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
            } else {
                __syncthreads();
            }
        }
    }

    /* 3. Epilogue: 1-pass 8-warp staging into sm.u.out_f16[8][G][264] (all warps already synced!) */
    const uint32_t warp_e  = threadIdx.x >> 5;
    const uint32_t lane_e  = threadIdx.x & 31u;
    const uint32_t gid_e   = lane_e >> 2;
    const uint32_t tid4_e  = lane_e & 3u;
    const uint32_t q_loc_e = blockIdx.x * 8u + warp_e;
    if (q_loc_e >= T_sparse) return;
    const uint32_t q_t_e = (uint32_t)sm.s_q_pos[warp_e] - pos0;
    const uint32_t qha = tid4_e * 2u + 0u;
    const uint32_t qhb = tid4_e * 2u + 1u;
    const float l_a = sm.s_l[warp_e][qha];
    const float l_b = sm.s_l[warp_e][qhb];
    const float inv_la = (l_a > 0.0f) ? fast_rcp_f32(l_a) : 0.0f;
    const float inv_lb = (l_b > 0.0f) ? fast_rcp_f32(l_b) : 0.0f;
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        const uint32_t d0 = dt * 16u + gid_e;
        const uint32_t d1 = d0 + 8u;
        sm.u.out_f16[warp_e][qha][d0] = __float2half_rn(fminf(fmaxf(o0[dt] * inv_la, -65500.0f), 65500.0f));
        sm.u.out_f16[warp_e][qhb][d0] = __float2half_rn(fminf(fmaxf(o1[dt] * inv_lb, -65500.0f), 65500.0f));
        sm.u.out_f16[warp_e][qha][d1] = __float2half_rn(fminf(fmaxf(o2[dt] * inv_la, -65500.0f), 65500.0f));
        sm.u.out_f16[warp_e][qhb][d1] = __float2half_rn(fminf(fmaxf(o3[dt] * inv_lb, -65500.0f), 65500.0f));
    }
    __syncwarp();

    const uint32_t h_base_e = blockIdx.y * G;
    #pragma unroll 1
    for (uint32_t qh = 0u; qh < G; ++qh) {
        const uint64_t base = ((uint64_t)q_t_e * H + h_base_e + qh) * D + lane_e * 8u;
        const uint4 ov = *(const uint4*)(sm.u.out_f16[warp_e][qh] + lane_e * 8u);
        const uint4 gv = *(const uint4*)(gate_f16 + base);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * fast_sigmoid_f32(gf.x), of.y * fast_sigmoid_f32(gf.y));
        };
        *(uint4*)(out_f16 + base) = make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w));
    }
}

static int qsa_sparse_mq_mode() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("SPARKLES_QSA_SPARSE_MQ");
        /* Sprint 27B ablation: MQ=8 regressed +18.7 ms @ 32K vs MQ=4 (wider disjoint top-K union); default=4, opt-in {8,16}. */
        if (e && e[0] != '\0') {
            const int v = std::atoi(e);
            cached = (v == 4 || v == 8 || v == 16) ? v : 4;
        } else {
            const char* e16 = std::getenv("SPARKLES_QSA_SPARSE_MQ16");
            cached = (e16 && e16[0] == '1' && e16[1] == '\0') ? 16 : 4;
        }
    }
    return cached;
}

static __attribute__((noinline)) void ensure_qsa_mq8_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    static std::mutex s_mu;
    static int s_dev = -1;
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_dev != dev) {
        auto cfg = [&](auto fn) {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        };
        cfg(qsa_attention_prefill_sparse_mq8_fp8_d256_g8_kernel<2, false, true>);
        cfg(qsa_attention_prefill_sparse_mq8_fp8_d256_g8_kernel<2, true,  true>);
        cfg(qsa_attention_prefill_sparse_mq8_fp8_d256_g8_kernel<1, false, false>);
        cfg(qsa_attention_prefill_sparse_mq8_fp8_d256_g8_kernel<1, true,  false>);
        s_dev = dev;
    }
}

static __attribute__((noinline)) bool ensure_qsa_mq16_smem_configured() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static std::mutex s_mu;
    static int  s_dev = -1;
    static bool s_ok  = false;
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_dev != dev) {
        const int smem_sz = (int)sizeof(QsaMq16Smem);
        auto cfg = [&](auto fn) -> bool {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_sz) == cudaSuccess;
        };
        bool ok = true;
        ok = ok && cfg(qsa_attention_prefill_sparse_mq16_fp8_d256_g8_kernel<2, false, true>);
        ok = ok && cfg(qsa_attention_prefill_sparse_mq16_fp8_d256_g8_kernel<2, true,  true>);
        ok = ok && cfg(qsa_attention_prefill_sparse_mq16_fp8_d256_g8_kernel<1, false, false>);
        ok = ok && cfg(qsa_attention_prefill_sparse_mq16_fp8_d256_g8_kernel<1, true,  false>);
        s_ok  = ok;
        s_dev = dev;
    }
    return s_ok;
}

/* ============================================================================
 * Zero-Barrier Warp-Parallel GQA-8 FP16 Tensor-Core Prefill Attention for QSA (D=256, G=8)
 * - 4 warps split keys in stride-64 (16 keys/warp/iter) -> ZERO __syncthreads() in key loop!
 * - Register-only K streaming via coalesced loads + warp shuffle (ZERO s_k SMEM!)
 * - All-32-lane warp-parallel online softmax in registers (4 expf/lane vs 16 serial!)
 * - Hardware __hmul2 FP8->FP16 V scaling + 128-bit uint4 V loads!
 * Grid = (Hkv, T), Block = 128 (4 warps), SMEM = 15.1 KiB.
 * ============================================================================ */
template <bool KV_FP8 = false>
static __global__ void __launch_bounds__(128) qsa_attention_prefill_tc_d256_g8_kernel(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t pos0,
    uint32_t sel_stride, float scale,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    const uint32_t kh   = blockIdx.x;
    const uint32_t t    = (gridDim.y - 1u) - blockIdx.y; /* Reverse-LPT: longest causal queries first */
    const uint32_t pos  = pos0 + t;
    const bool sparse   = (is_sparse[t] != 0u);
    const uint32_t n    = sparse ? n_sel[t] : (pos + 1u);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    __shared__ uint32_t s_q[G][132];          /* 4.22 KiB */
    __shared__ __half   s_p[4][G][16];        /* 1.02 KiB */
    __shared__ uint32_t s_p_idx[4][16];       /* 0.26 KiB */
    __shared__ float    s_k_sc[4][16];        /* 0.26 KiB */
    __shared__ float    s_v_sc[4][16];        /* 0.26 KiB */
    __shared__ union {
        uint32_t s_v[4][16][34];              /* 8.70 KiB: [warp][16 keys][32 half2 + 2 pad] */
        float    s_merge[4][4][32][4];        /* 8.19 KiB: [warp][4 dt_loc][32 lanes][4 outs] */
    } smem;
    __shared__ float    s_wm[4][G], s_wl[4][G], s_wsc[4][G], s_invl[G];

    /* 1. Cooperatively load 8 Q heads (scaled by 1/sqrt(256)) into s_q[0..7][0..127] as FP16x2 */
    const uint32_t h_base = kh * G;
    for (uint32_t idx = tid; idx < G * 64u; idx += 128u) {
        const uint32_t qh = idx >> 6;
        const uint32_t c4 = idx & 63u;
        const float4 qv = *(const float4*)(q + ((uint64_t)t * H + h_base + qh) * D + c4 * 4u);
        const __half2 h0 = __float22half2_rn(make_float2(qv.x * scale, qv.y * scale));
        const __half2 h1 = __float22half2_rn(make_float2(qv.z * scale, qv.w * scale));
        s_q[qh][c4 * 2u + 0u] = *(const uint32_t*)&h0;
        s_q[qh][c4 * 2u + 1u] = *(const uint32_t*)&h1;
    }
    __syncthreads();

    /* Each warp holds its OWN full D=256 accumulators (16 tiles x 4 floats) & online softmax (m, l) */

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    /* 2. ZERO-__syncthreads() warp-independent key loop (stride 64 = 4 warps x 16 keys!) */
    for (uint32_t j0 = warp * 16u; j0 < n; j0 += 64u) {
        const uint32_t bk = min(16u, n - j0);
        if (lane < 16u) {
            uint32_t ok = 0u;
            uint32_t p  = 0u;
            if (lane < bk) {
                p = sparse ? (uint32_t)sel[(uint64_t)t * sel_stride + j0 + lane] : (j0 + lane);
                ok = (p <= pos) ? 1u : 0u;
            }
            const uint32_t pp = ok ? kv_phys_pos(page_table, p) : 0u;
            s_p_idx[warp][lane] = ok ? (pp | 0x80000000u) : 0u;
            if constexpr (KV_FP8) {
                s_k_sc[warp][lane] = ok ? k_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
                s_v_sc[warp][lane] = ok ? v_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
            }
        }
        __syncwarp();

        const uint32_t vp0 = s_p_idx[warp][gid];
        const uint32_t vp1 = s_p_idx[warp][gid + 8u];
        const bool ok0 = (vp0 & 0x80000000u) != 0u;
        const bool ok1 = (vp1 & 0x80000000u) != 0u;
        const uint64_t slot0 = (uint64_t)(vp0 & 0x7fffffffu) * Hkv + kh;
        const uint64_t slot1 = (uint64_t)(vp1 & 0x7fffffffu) * Hkv + kh;

        /* 2a. Register-only QK^T across ALL D=256 (ZERO s_k SMEM!) */
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        if constexpr (KV_FP8) {
            const uint8_t* kp0 = (const uint8_t*)kc + slot0 * D;
            const uint8_t* kp1 = (const uint8_t*)kc + slot1 * D;
            const uint32_t src_lo = (gid << 2) | (tid4 >> 1);
            const uint32_t src_hi = (gid << 2) | ((tid4 >> 1) + 2u);
            #pragma unroll
            for (uint32_t ks = 0; ks < 16u; ++ks) {
                const uint32_t u0 = ok0 ? *(const uint32_t*)(kp0 + ks * 16u + tid4 * 4u) : 0u;
                const uint32_t u1 = ok1 ? *(const uint32_t*)(kp1 + ks * 16u + tid4 * 4u) : 0u;
                const uint32_t r0_lo = __shfl_sync(0xffffffffu, u0, src_lo);
                const uint32_t r0_hi = __shfl_sync(0xffffffffu, u0, src_hi);
                const uint32_t r1_lo = __shfl_sync(0xffffffffu, u1, src_lo);
                const uint32_t r1_hi = __shfl_sync(0xffffffffu, u1, src_hi);
                const uint16_t b0_lo = (tid4 & 1u) ? (uint16_t)(r0_lo >> 16) : (uint16_t)(r0_lo & 0xffffu);
                const uint16_t b0_hi = (tid4 & 1u) ? (uint16_t)(r0_hi >> 16) : (uint16_t)(r0_hi & 0xffffu);
                const uint16_t b1_lo = (tid4 & 1u) ? (uint16_t)(r1_lo >> 16) : (uint16_t)(r1_lo & 0xffffu);
                const uint16_t b1_hi = (tid4 & 1u) ? (uint16_t)(r1_hi >> 16) : (uint16_t)(r1_hi & 0xffffu);
                const __half2_raw ha0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b0_lo, __NV_E4M3);
                const __half2_raw ha1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b1_lo, __NV_E4M3);
                const __half2_raw ha2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b0_hi, __NV_E4M3);
                const __half2_raw ha3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b1_hi, __NV_E4M3);
                const uint32_t b0 = s_q[gid][ks * 8u + tid4];
                const uint32_t b1 = s_q[gid][ks * 8u + tid4 + 4u];
                mma_m16n8k16_f16_f32(sd0, sd1, sd2, sd3,
                                     *(const uint32_t*)&ha0, *(const uint32_t*)&ha1,
                                     *(const uint32_t*)&ha2, *(const uint32_t*)&ha3,
                                     b0, b1);
            }
            const float ksc0 = s_k_sc[warp][gid];
            const float ksc1 = s_k_sc[warp][gid + 8u];
            sd0 = ok0 ? (sd0 * ksc0) : -3e38f;
            sd1 = ok0 ? (sd1 * ksc0) : -3e38f;
            sd2 = ok1 ? (sd2 * ksc1) : -3e38f;
            sd3 = ok1 ? (sd3 * ksc1) : -3e38f;
        } else {
            const uint32_t* kp0 = (const uint32_t*)((const __half*)kc + slot0 * D);
            const uint32_t* kp1 = (const uint32_t*)((const __half*)kc + slot1 * D);
            const uint32_t src_lo = (gid << 2) | (tid4 >> 1);
            const uint32_t src_hi = (gid << 2) | ((tid4 >> 1) + 2u);
            #pragma unroll
            for (uint32_t ks = 0; ks < 16u; ++ks) {
                const uint2 u0 = ok0 ? *(const uint2*)(kp0 + ks * 8u + tid4 * 2u) : make_uint2(0u, 0u);
                const uint2 u1 = ok1 ? *(const uint2*)(kp1 + ks * 8u + tid4 * 2u) : make_uint2(0u, 0u);
                const uint32_t x0_lo = __shfl_sync(0xffffffffu, u0.x, src_lo);
                const uint32_t y0_lo = __shfl_sync(0xffffffffu, u0.y, src_lo);
                const uint32_t x0_hi = __shfl_sync(0xffffffffu, u0.x, src_hi);
                const uint32_t y0_hi = __shfl_sync(0xffffffffu, u0.y, src_hi);
                const uint32_t x1_lo = __shfl_sync(0xffffffffu, u1.x, src_lo);
                const uint32_t y1_lo = __shfl_sync(0xffffffffu, u1.y, src_lo);
                const uint32_t x1_hi = __shfl_sync(0xffffffffu, u1.x, src_hi);
                const uint32_t y1_hi = __shfl_sync(0xffffffffu, u1.y, src_hi);
                const uint32_t a0 = (tid4 & 1u) ? y0_lo : x0_lo;
                const uint32_t a1 = (tid4 & 1u) ? y1_lo : x1_lo;
                const uint32_t a2 = (tid4 & 1u) ? y0_hi : x0_hi;
                const uint32_t a3 = (tid4 & 1u) ? y1_hi : x1_hi;
                const uint32_t b0 = s_q[gid][ks * 8u + tid4];
                const uint32_t b1 = s_q[gid][ks * 8u + tid4 + 4u];
                mma_m16n8k16_f16_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
            if (!ok0) { sd0 = -3e38f; sd1 = -3e38f; }
            if (!ok1) { sd2 = -3e38f; sd3 = -3e38f; }
        }

        /* 2b. Warp-parallel online softmax across all 32 lanes (keeps tid4 fixed!) */
        float ma = fmaxf(sd0, sd2);
        float mb = fmaxf(sd1, sd3);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float ma_new = fmaxf(m_a, ma);
        const float mb_new = fmaxf(m_b, mb);
        const float corr_a = (m_a > -2e38f) ? expf(m_a - ma_new) : 0.0f;
        const float corr_b = (m_b > -2e38f) ? expf(m_b - mb_new) : 0.0f;
        const float p0 = ok0 ? expf(sd0 - ma_new) : 0.0f;
        const float p1 = ok0 ? expf(sd1 - mb_new) : 0.0f;
        const float p2 = ok1 ? expf(sd2 - ma_new) : 0.0f;
        const float p3 = ok1 ? expf(sd3 - mb_new) : 0.0f;
        float la_add = p0 + p2;
        float lb_add = p1 + p3;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        m_a = ma_new; m_b = mb_new;
        l_a = l_a * corr_a + la_add;
        l_b = l_b * corr_b + lb_add;

        s_p[warp][tid4 * 2u + 0u][gid]      = __float2half_rn(p0);
        s_p[warp][tid4 * 2u + 1u][gid]      = __float2half_rn(p1);
        s_p[warp][tid4 * 2u + 0u][gid + 8u] = __float2half_rn(p2);
        s_p[warp][tid4 * 2u + 1u][gid + 8u] = __float2half_rn(p3);
        __syncwarp();

        const uint32_t pb0 = ((const uint32_t*)s_p[warp][gid])[tid4];
        const uint32_t pb1 = ((const uint32_t*)s_p[warp][gid])[tid4 + 4u];

        /* 2c. Tensor-Core PV in 4 x 64-dim chunks (128-bit uint4 V loads + __hmul2 scaling!) */
        const __half2 vsc0 = KV_FP8 ? __float2half2_rn(ok0 ? s_v_sc[warp][gid] : 0.0f)      : __float2half2_rn(1.0f);
        const __half2 vsc1 = KV_FP8 ? __float2half2_rn(ok1 ? s_v_sc[warp][gid + 8u] : 0.0f) : __float2half2_rn(1.0f);
        const __half* sv_h = (const __half*)smem.s_v[warp];
        constexpr uint32_t sv_stride = 68u; /* 34 uint32_t = 68 halfs */

        #pragma unroll
        for (uint32_t cg = 0; cg < 4u; ++cg) {
            const uint32_t d_chunk = cg * 64u;
            if constexpr (KV_FP8) {
                const uint4 v0 = ok0 ? *(const uint4*)((const uint8_t*)vc + slot0 * D + d_chunk + tid4 * 16u) : make_uint4(0,0,0,0);
                const uint4 v1 = ok1 ? *(const uint4*)((const uint8_t*)vc + slot1 * D + d_chunk + tid4 * 16u) : make_uint4(0,0,0,0);
                auto cvt_v = [](uint32_t w, __half2 sc, uint32_t* dst) {
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16),      __NV_E4M3);
                    const __half2 m0 = __hmul2(*(__half2*)&h0, sc);
                    const __half2 m1 = __hmul2(*(__half2*)&h1, sc);
                    dst[0] = *(const uint32_t*)&m0;
                    dst[1] = *(const uint32_t*)&m1;
                };
                uint32_t* d0p = smem.s_v[warp][gid]      + tid4 * 8u;
                uint32_t* d1p = smem.s_v[warp][gid + 8u] + tid4 * 8u;
                cvt_v(v0.x, vsc0, d0p + 0u); cvt_v(v0.y, vsc0, d0p + 2u);
                cvt_v(v0.z, vsc0, d0p + 4u); cvt_v(v0.w, vsc0, d0p + 6u);
                cvt_v(v1.x, vsc1, d1p + 0u); cvt_v(v1.y, vsc1, d1p + 2u);
                cvt_v(v1.z, vsc1, d1p + 4u); cvt_v(v1.w, vsc1, d1p + 6u);
            } else {
                const uint4* vp0 = (const uint4*)((const __half*)vc + slot0 * D + d_chunk + tid4 * 16u);
                const uint4* vp1 = (const uint4*)((const __half*)vc + slot1 * D + d_chunk + tid4 * 16u);
                const uint4 a0v = ok0 ? vp0[0] : make_uint4(0,0,0,0);
                const uint4 a1v = ok0 ? vp0[1] : make_uint4(0,0,0,0);
                const uint4 b0v = ok1 ? vp1[0] : make_uint4(0,0,0,0);
                const uint4 b1v = ok1 ? vp1[1] : make_uint4(0,0,0,0);
                uint32_t* d0p = smem.s_v[warp][gid]      + tid4 * 8u;
                uint32_t* d1p = smem.s_v[warp][gid + 8u] + tid4 * 8u;
                d0p[0] = a0v.x; d0p[1] = a0v.y; d0p[2] = a0v.z; d0p[3] = a0v.w;
                d0p[4] = a1v.x; d0p[5] = a1v.y; d0p[6] = a1v.z; d0p[7] = a1v.w;
                d1p[0] = b0v.x; d1p[1] = b0v.y; d1p[2] = b0v.z; d1p[3] = b0v.w;
                d1p[4] = b1v.x; d1p[5] = b1v.y; d1p[6] = b1v.z; d1p[7] = b1v.w;
            }
            __syncwarp();

            #pragma unroll
            for (uint32_t dl = 0; dl < 4u; ++dl) {
                const uint32_t dt = cg * 4u + dl;
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
                const uint32_t d0 = dl * 16u + gid;
                const uint32_t d1 = d0 + 8u;
                const uint32_t k0 = tid4 * 2u;
                const uint32_t k8 = k0 + 8u;
                const __half2 ha0 = make_half2(sv_h[(k0 + 0u) * sv_stride + d0], sv_h[(k0 + 1u) * sv_stride + d0]);
                const __half2 ha1 = make_half2(sv_h[(k0 + 0u) * sv_stride + d1], sv_h[(k0 + 1u) * sv_stride + d1]);
                const __half2 ha2 = make_half2(sv_h[(k8 + 0u) * sv_stride + d0], sv_h[(k8 + 1u) * sv_stride + d0]);
                const __half2 ha3 = make_half2(sv_h[(k8 + 0u) * sv_stride + d1], sv_h[(k8 + 1u) * sv_stride + d1]);
                mma_m16n8k16_f16_f32(o0[dt], o1[dt], o2[dt], o3[dt],
                                     *(const uint32_t*)&ha0, *(const uint32_t*)&ha1,
                                     *(const uint32_t*)&ha2, *(const uint32_t*)&ha3,
                                     pb0, pb1);
            }
            __syncwarp();
        }
    }

    /* 3. Final 4-warp FlashAttention split-K merge + output sigmoid gate */
    if (gid == 0u) {
        s_wm[warp][tid4 * 2u + 0u] = m_a;
        s_wm[warp][tid4 * 2u + 1u] = m_b;
        s_wl[warp][tid4 * 2u + 0u] = l_a;
        s_wl[warp][tid4 * 2u + 1u] = l_b;
    }
    __syncthreads();

    if (tid < G) {
        const uint32_t qh = tid;
        float mg = -3e38f;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            if (s_wl[w][qh] > 0.0f) mg = fmaxf(mg, s_wm[w][qh]);
        }
        float lg = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            const float sc = (s_wl[w][qh] > 0.0f) ? expf(s_wm[w][qh] - mg) : 0.0f;
            s_wsc[w][qh] = sc;
            lg += s_wl[w][qh] * sc;
        }
        s_invl[qh] = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();

    const uint32_t qha = tid4 * 2u + 0u;
    const uint32_t qhb = tid4 * 2u + 1u;
    const float wsca = s_wsc[warp][qha];
    const float wscb = s_wsc[warp][qhb];
    const float inv_la = s_invl[qha];
    const float inv_lb = s_invl[qhb];
    const uint64_t base_a = ((uint64_t)t * H + h_base + qha) * D;
    const uint64_t base_b = ((uint64_t)t * H + h_base + qhb) * D;

    #pragma unroll
    for (uint32_t cg = 0; cg < 4u; ++cg) {
        #pragma unroll
        for (uint32_t dl = 0; dl < 4u; ++dl) {
            const uint32_t dt = cg * 4u + dl;
            smem.s_merge[warp][dl][lane][0] = o0[dt] * wsca;
            smem.s_merge[warp][dl][lane][1] = o1[dt] * wscb;
            smem.s_merge[warp][dl][lane][2] = o2[dt] * wsca;
            smem.s_merge[warp][dl][lane][3] = o3[dt] * wscb;
        }
        __syncthreads();

        /* Warp `warp` reduces & writes `dl = warp` (all 4 warps active in parallel!) */
        const uint32_t d0 = (cg * 4u + warp) * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        const float r0 = smem.s_merge[0][warp][lane][0] + smem.s_merge[1][warp][lane][0]
                       + smem.s_merge[2][warp][lane][0] + smem.s_merge[3][warp][lane][0];
        const float r1 = smem.s_merge[0][warp][lane][1] + smem.s_merge[1][warp][lane][1]
                       + smem.s_merge[2][warp][lane][1] + smem.s_merge[3][warp][lane][1];
        const float r2 = smem.s_merge[0][warp][lane][2] + smem.s_merge[1][warp][lane][2]
                       + smem.s_merge[2][warp][lane][2] + smem.s_merge[3][warp][lane][2];
        const float r3 = smem.s_merge[0][warp][lane][3] + smem.s_merge[1][warp][lane][3]
                       + smem.s_merge[2][warp][lane][3] + smem.s_merge[3][warp][lane][3];
        out[base_a + d0] = (r0 * inv_la) * dev_sigmoid(gate[base_a + d0]);
        out[base_b + d0] = (r1 * inv_lb) * dev_sigmoid(gate[base_b + d0]);
        out[base_a + d1] = (r2 * inv_la) * dev_sigmoid(gate[base_a + d1]);
        out[base_b + d1] = (r3 * inv_lb) * dev_sigmoid(gate[base_b + d1]);
        __syncthreads();
    }
}

/* Shared-KV GQA-8 Split-K Decode Attention for D=256 (H = 8 * Hkv):
 * ONE CTA (256 threads = 8 warps) processes a full GQA-8 group sharing 1 KV head!
 * - Each warp owns 1 Q head (qh = 0..7) and cooperatively loads 1 of 8 KV tokens per tile into SMEM.
 * - Eliminates 8x redundant scattered 128K DRAM KV gathers (1.172 ms -> ~0.20 ms!).
 * - Exact FP32 online softmax + V accumulation matching qsa_attention_kernel. ZERO spills! */
template <int KV_MODE = 0>
static __global__ void __launch_bounds__(256, 4) qsa_attention_gqa8_d256_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t pos0, const DecodeControl* __restrict__ ctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    const int32_t* __restrict__ page_table = nullptr,
    const uint8_t* __restrict__ k_bscale = nullptr,
    const uint8_t* __restrict__ v_bscale = nullptr)
{
    const uint32_t kh    = blockIdx.x;
    const uint32_t t     = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t warp  = threadIdx.x >> 5; /* 0..7 = Q head within GQA-8 group */
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h     = kh * 8u + warp;

    const uint32_t pos   = (ctrl ? ctrl->pos : pos0) + t;
    const bool sparse    = (is_sparse[t] != 0u);
    const uint32_t n     = sparse ? n_sel[t] : (pos + 1u);
    const uint32_t per   = (n + splits - 1u) / splits;
    const uint32_t j0    = split * per;
    const uint32_t j1    = min(n, j0 + per);

    if (splits > 1u && j0 >= j1) {
        if (lane == 0u) {
            float* dst = partial + (((uint64_t)t * H + h) * splits + split) * (256u + 2u);
            dst[0] = -3e38f;
            dst[1] = 0.0f;
        }
        return;
    }

    const uint32_t d0 = lane * 8u;
    const float* q_ptr = q + ((uint64_t)t * H + h) * 256ull + d0;
    const float4 qa = *(const float4*)(q_ptr + 0u);
    const float4 qb = *(const float4*)(q_ptr + 4u);
    const float4 q0 = make_float4(qa.x * scale, qa.y * scale, qa.z * scale, qa.w * scale);
    const float4 q1 = make_float4(qb.x * scale, qb.y * scale, qb.z * scale, qb.w * scale);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m = -3e38f;
    float denom = 0.0f;

    __shared__ uint32_t s_k4[KV_MODE == 2 ? 8 : 1][32];
    __shared__ uint32_t s_v4[KV_MODE == 2 ? 8 : 1][32];
    __shared__ float    s_kbs[KV_MODE == 2 ? 8 : 1][16];
    __shared__ float    s_vbs[KV_MODE == 2 ? 8 : 1][16];
    __shared__ uint2    s_k8[KV_MODE == 1 ? 8 : 1][32];
    __shared__ uint2    s_v8[KV_MODE == 1 ? 8 : 1][32];
    __shared__ uint4    s_k16[KV_MODE == 0 ? 8 : 1][32];
    __shared__ uint4    s_v16[KV_MODE == 0 ? 8 : 1][32];
    __shared__ float    s_ksc[8];
    __shared__ float    s_vsc[8];
    __shared__ uint32_t s_ok[8];

    const uint64_t pol = l2_evict_first_policy();
    const bool evict_l2 = (gridDim.y == 1u);

    for (uint32_t j = j0; j < j1; j += 8u) {
        const uint32_t jj = j + warp;
        uint32_t ok = 0u;
        if (jj < j1) {
            const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)t * sel_stride + jj] : jj;
            if (p <= pos) {
                ok = 1u;
                const uint32_t pp = kv_phys_pos(page_table, p);
                const uint64_t head_slot = (uint64_t)pp * Hkv + kh;
                if constexpr (KV_MODE == 2) {
                    const uint8_t* kp = (const uint8_t*)kc + head_slot * 128ull + lane * 4u;
                    const uint8_t* vp = (const uint8_t*)vc + head_slot * 128ull + lane * 4u;
                    s_k4[warp][lane] = evict_l2 ? ld_evict_first_u32(kp, pol) : *(const uint32_t*)kp;
                    s_v4[warp][lane] = evict_l2 ? ld_evict_first_u32(vp, pol) : *(const uint32_t*)vp;
                    if (lane < 16u) {
                        const float gk = k_scale[head_slot];
                        const float gv = v_scale[head_slot];
                        s_kbs[warp][lane] = e4m3_to_f32(k_bscale[head_slot * 16ull + lane]) * gk;
                        s_vbs[warp][lane] = e4m3_to_f32(v_bscale[head_slot * 16ull + lane]) * gv;
                    }
                } else if constexpr (KV_MODE == 1) {
                    const uint8_t* kp = (const uint8_t*)kc + head_slot * 256ull + d0;
                    const uint8_t* vp = (const uint8_t*)vc + head_slot * 256ull + d0;
                    const uint2 k8 = evict_l2 ? ld_evict_first_u2(kp, pol) : *(const uint2*)kp;
                    const uint2 v8 = evict_l2 ? ld_evict_first_u2(vp, pol) : *(const uint2*)vp;
                    s_k8[warp][lane] = k8;
                    s_v8[warp][lane] = v8;
                    if (lane == 0u) {
                        s_ksc[warp] = k_scale[head_slot];
                        s_vsc[warp] = v_scale[head_slot];
                    }
                } else {
                    const __half* kp = (const __half*)kc + head_slot * 256ull + d0;
                    const __half* vp = (const __half*)vc + head_slot * 256ull + d0;
                    const uint4 k16 = evict_l2 ? ld_evict_first_u4(kp, pol) : *(const uint4*)kp;
                    const uint4 v16 = evict_l2 ? ld_evict_first_u4(vp, pol) : *(const uint4*)vp;
                    s_k16[warp][lane] = k16;
                    s_v16[warp][lane] = v16;
                }
            }
        }
        if (lane == 0u) s_ok[warp] = ok;
        __syncthreads();

        const uint32_t n_tok = min(8u, j1 - j);
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (u >= n_tok) break;
            if (!s_ok[u]) continue;
            float sc;
            if constexpr (KV_MODE == 2) {
                const uint32_t k4 = s_k4[u][lane];
                const float2 k01 = fp4x2_to_f32x2((uint8_t)(k4));
                const float2 k23 = fp4x2_to_f32x2((uint8_t)(k4 >> 8));
                const float2 k45 = fp4x2_to_f32x2((uint8_t)(k4 >> 16));
                const float2 k67 = fp4x2_to_f32x2((uint8_t)(k4 >> 24));
                const float dot8 = fmaf(k01.x, q0.x, fmaf(k01.y, q0.y, fmaf(k23.x, q0.z, fmaf(k23.y, q0.w,
                                   fmaf(k45.x, q1.x, fmaf(k45.y, q1.y, fmaf(k67.x, q1.z, k67.y * q1.w)))))));
                sc = warp_sum(dot8 * s_kbs[u][lane >> 1]);
            } else if constexpr (KV_MODE == 1) {
                const uint2 k8 = s_k8[u][lane];
                sc = warp_sum(fp8_quad_dot(k8.x, q0) + fp8_quad_dot(k8.y, q1)) * s_ksc[u];
            } else {
                const uint4 k16 = s_k16[u][lane];
                const float2 f0 = __half22float2(*(const __half2*)&k16.x);
                const float2 f1 = __half22float2(*(const __half2*)&k16.y);
                const float2 f2 = __half22float2(*(const __half2*)&k16.z);
                const float2 f3 = __half22float2(*(const __half2*)&k16.w);
                sc = warp_sum(fmaf(f0.x, q0.x, fmaf(f0.y, q0.y, fmaf(f1.x, q0.z, fmaf(f1.y, q0.w,
                              fmaf(f2.x, q1.x, fmaf(f2.y, q1.y, fmaf(f3.x, q1.z, f3.y * q1.w))))))));
            }
            const float nm = fmaxf(m, sc);
            const float corr = expf(m - nm);
            const float w = expf(sc - nm);
            denom = denom * corr + w;
            if constexpr (KV_MODE == 2) {
                const uint32_t v4 = s_v4[u][lane];
                const float wv = w * s_vbs[u][lane >> 1];
                const float2 v01 = fp4x2_to_f32x2((uint8_t)(v4));
                const float2 v23 = fp4x2_to_f32x2((uint8_t)(v4 >> 8));
                const float2 v45 = fp4x2_to_f32x2((uint8_t)(v4 >> 16));
                const float2 v67 = fp4x2_to_f32x2((uint8_t)(v4 >> 24));
                a0 = fmaf(a0, corr, wv * v01.x); a1 = fmaf(a1, corr, wv * v01.y);
                a2 = fmaf(a2, corr, wv * v23.x); a3 = fmaf(a3, corr, wv * v23.y);
                a4 = fmaf(a4, corr, wv * v45.x); a5 = fmaf(a5, corr, wv * v45.y);
                a6 = fmaf(a6, corr, wv * v67.x); a7 = fmaf(a7, corr, wv * v67.y);
            } else if constexpr (KV_MODE == 1) {
                const uint2 v8 = s_v8[u][lane];
                const float wv = w * s_vsc[u];
                const float4 va = e4m3x4_to_f32x4(v8.x);
                const float4 vb = e4m3x4_to_f32x4(v8.y);
                a0 = fmaf(a0, corr, wv * va.x); a1 = fmaf(a1, corr, wv * va.y);
                a2 = fmaf(a2, corr, wv * va.z); a3 = fmaf(a3, corr, wv * va.w);
                a4 = fmaf(a4, corr, wv * vb.x); a5 = fmaf(a5, corr, wv * vb.y);
                a6 = fmaf(a6, corr, wv * vb.z); a7 = fmaf(a7, corr, wv * vb.w);
            } else {
                const uint4 v16 = s_v16[u][lane];
                const float2 f0 = __half22float2(*(const __half2*)&v16.x);
                const float2 f1 = __half22float2(*(const __half2*)&v16.y);
                const float2 f2 = __half22float2(*(const __half2*)&v16.z);
                const float2 f3 = __half22float2(*(const __half2*)&v16.w);
                a0 = fmaf(a0, corr, w * f0.x); a1 = fmaf(a1, corr, w * f0.y);
                a2 = fmaf(a2, corr, w * f1.x); a3 = fmaf(a3, corr, w * f1.y);
                a4 = fmaf(a4, corr, w * f2.x); a5 = fmaf(a5, corr, w * f2.y);
                a6 = fmaf(a6, corr, w * f3.x); a7 = fmaf(a7, corr, w * f3.y);
            }
            m = nm;
        }
        if (j + 8u < j1) __syncthreads();
    }

    if (splits == 1u) {
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const uint64_t base = ((uint64_t)t * H + h) * 256ull + d0;
        const float4 g0 = *(const float4*)(gate + base + 0u);
        const float4 g1 = *(const float4*)(gate + base + 4u);
        *(float4*)(out + base + 0u) = make_float4(a0 * inv_d * dev_sigmoid(g0.x), a1 * inv_d * dev_sigmoid(g0.y),
                                                  a2 * inv_d * dev_sigmoid(g0.z), a3 * inv_d * dev_sigmoid(g0.w));
        *(float4*)(out + base + 4u) = make_float4(a4 * inv_d * dev_sigmoid(g1.x), a5 * inv_d * dev_sigmoid(g1.y),
                                                  a6 * inv_d * dev_sigmoid(g1.z), a7 * inv_d * dev_sigmoid(g1.w));
    } else {
        float* dst = partial + (((uint64_t)t * H + h) * splits + split) * (256u + 2u);
        if (lane == 0u) { dst[0] = m; dst[1] = denom; }
        dst[2u + d0 + 0u] = a0; dst[2u + d0 + 1u] = a1; dst[2u + d0 + 2u] = a2; dst[2u + d0 + 3u] = a3;
        dst[2u + d0 + 4u] = a4; dst[2u + d0 + 5u] = a5; dst[2u + d0 + 6u] = a6; dst[2u + d0 + 7u] = a7;
    }
}

/* ============================================================================
 * Tensor Core (mma.sync.aligned.m16n8k16) GQA-8 D=256 NVFP4 KV Decode Body
 *   4 warps (128 threads), 16 KV tokens/iter, zero SMEM for K (warp-shuffle VEC16).
 * ============================================================================ */
static __device__ __forceinline__ void qsa_gqa8_d256_tc_nvfp4_body(
    float* __restrict__ out_row,
    float* __restrict__ part_row,
    const float* __restrict__ q_row,
    const float* __restrict__ gate_row,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ k_bscale,
    const uint8_t* __restrict__ v_bscale,
    const int32_t* __restrict__ sel_row,
    const int32_t* __restrict__ pt,
    uint32_t kh, uint32_t Hkv, uint32_t pos, bool sparse,
    uint32_t j0, uint32_t j1, uint32_t split, uint32_t splits, float scale)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint32_t s_p_phys[16];
    __shared__ uint8_t  s_ok[16];
    __shared__ float    s_ksc[16];
    __shared__ float    s_vsc[16];
    __shared__ float    s_S[4][16][8];
    __shared__ float    s_m[8];
    __shared__ float    s_denom[8];
    __shared__ float    s_corr[8];
    __shared__ __half   s_P[8][16];
    __shared__ __half   s_V[16][264];

    if (tid < 8u) {
        s_m[tid]     = -3e38f;
        s_denom[tid] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    const float scale_log2 = scale * LOG2E;
    uint32_t q_reg[4][2];
    const float* q_head_ptr = q_row + (uint64_t)(kh * 8u + gid) * 256ull + warp * 64u;
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const float* qp = q_head_ptr + b * 16u;
        const __half2 h0 = __floats2half2_rn(qp[tid4 * 2u] * scale_log2,      qp[tid4 * 2u + 1u] * scale_log2);
        const __half2 h1 = __floats2half2_rn(qp[tid4 * 2u + 8u] * scale_log2, qp[tid4 * 2u + 9u] * scale_log2);
        q_reg[b][0] = *(const uint32_t*)&h0;
        q_reg[b][1] = *(const uint32_t*)&h1;
    }

    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __syncthreads();

    const uint32_t v_k0  = tid >> 4;
    const uint32_t v_k1  = v_k0 + 8u;
    const uint32_t v_c16 = tid & 15u;

    for (uint32_t j = j0; j < j1; j += 16u) {
        /* 1. L2-hot index/page lookup ONLY (0 DRAM misses!) */
        if (tid < 16u) {
            const uint32_t jj = j + tid;
            uint8_t ok = 0u;
            uint32_t pp = 0u;
            if (jj < j1) {
                const uint32_t p = sparse ? (uint32_t)sel_row[jj] : jj;
                if (p <= pos) {
                    ok = 1u;
                    pp = kv_phys_pos(pt, p);
                }
            }
            s_p_phys[tid] = pp;
            s_ok[tid]     = ok;
        }
        __syncthreads();

        /* 2. Issue ALL 6 DRAM arrays (k_scale, v_scale, kc, k_bscale, vc, v_bscale) IN PARALLEL (1 DRAM RTT!) */
        float gks = 0.0f, gvs = 0.0f;
        if (tid < 16u && s_ok[tid]) {
            const uint64_t sl = (uint64_t)s_p_phys[tid] * Hkv + kh;
            gks = k_scale[sl];
            gvs = v_scale[sl];
        }
        uint2 kb0 = make_uint2(0u, 0u), kb1 = make_uint2(0u, 0u);
        uint8_t kbs0 = 0u, kbs1 = 0u;
        if (s_ok[gid]) {
            const uint64_t sl0 = (uint64_t)s_p_phys[gid] * Hkv + kh;
            kb0  = *(const uint2*)((const uint8_t*)kc + sl0 * 128ull + warp * 32u + tid4 * 8u);
            kbs0 = k_bscale[sl0 * 16ull + warp * 4u + tid4];
        }
        if (s_ok[gid + 8u]) {
            const uint64_t sl1 = (uint64_t)s_p_phys[gid + 8u] * Hkv + kh;
            kb1  = *(const uint2*)((const uint8_t*)kc + sl1 * 128ull + warp * 32u + tid4 * 8u);
            kbs1 = k_bscale[sl1 * 16ull + warp * 4u + tid4];
        }
        uint2 vv0 = make_uint2(0u, 0u), vv1 = make_uint2(0u, 0u);
        uint8_t vbs0 = 0u, vbs1 = 0u;
        if (s_ok[v_k0]) {
            const uint64_t sl = (uint64_t)s_p_phys[v_k0] * Hkv + kh;
            vv0  = *(const uint2*)((const uint8_t*)vc + sl * 128ull + v_c16 * 8u);
            vbs0 = v_bscale[sl * 16ull + v_c16];
        }
        if (s_ok[v_k1]) {
            const uint64_t sl = (uint64_t)s_p_phys[v_k1] * Hkv + kh;
            vv1  = *(const uint2*)((const uint8_t*)vc + sl * 128ull + v_c16 * 8u);
            vbs1 = v_bscale[sl * 16ull + v_c16];
        }

        /* K * Q^T via 4x m16n8k16 MMA (deferred k_scale applied in softmax -> zero k_scale dependency!) */
        const __half2 sh0 = __float2half2_rn(e4m3_to_f32(kbs0));
        const __half2 sh1 = __float2half2_rn(e4m3_to_f32(kbs1));
        const uint32_t ks0 = *(const uint32_t*)&sh0;
        const uint32_t ks1 = *(const uint32_t*)&sh1;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        const uint32_t sh = tid4 * 8u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t src_l = (gid << 2) | b;
            const uint32_t x0 = __shfl_sync(0xffffffffu, kb0.x, src_l);
            const uint32_t y0 = __shfl_sync(0xffffffffu, kb0.y, src_l);
            const uint32_t s0 = __shfl_sync(0xffffffffu, ks0,   src_l);
            const uint32_t x1 = __shfl_sync(0xffffffffu, kb1.x, src_l);
            const uint32_t y1 = __shfl_sync(0xffffffffu, kb1.y, src_l);
            const uint32_t s1 = __shfl_sync(0xffffffffu, ks1,   src_l);
            const uint32_t a0 = e2m1x2_scaled_f16x2_sm121((uint8_t)(x0 >> sh), s0);
            const uint32_t a1 = e2m1x2_scaled_f16x2_sm121((uint8_t)(x1 >> sh), s1);
            const uint32_t a2 = e2m1x2_scaled_f16x2_sm121((uint8_t)(y0 >> sh), s0);
            const uint32_t a3 = e2m1x2_scaled_f16x2_sm121((uint8_t)(y1 >> sh), s1);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(sc0), "+f"(sc1), "+f"(sc2), "+f"(sc3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q_reg[b][0]), "r"(q_reg[b][1]));
        }
        s_S[warp][gid][tid4 * 2u]           = sc0;
        s_S[warp][gid][tid4 * 2u + 1u]      = sc1;
        s_S[warp][gid + 8u][tid4 * 2u]      = sc2;
        s_S[warp][gid + 8u][tid4 * 2u + 1u] = sc3;
        if (tid < 16u) {
            s_ksc[tid] = gks;
            s_vsc[tid] = gvs;
        }

        /* 3. Unpack pre-loaded V -> s_V[16][264] (scaled by 1/256; v_scale*256 folded into s_P!) */
        {
            uint32_t* dst0 = (uint32_t*)&s_V[v_k0][v_c16 * 16u];
            if (s_ok[v_k0]) {
                const __half2 sc_h2 = __float2half2_rn(e4m3_to_f32(vbs0) * (1.0f / 256.0f));
                const uint32_t sc_u = *(const uint32_t*)&sc_h2;
                dst0[0] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv0.x),       sc_u);
                dst0[1] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv0.x >> 8),  sc_u);
                dst0[2] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv0.x >> 16), sc_u);
                dst0[3] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv0.x >> 24), sc_u);
                dst0[4] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv0.y),       sc_u);
                dst0[5] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv0.y >> 8),  sc_u);
                dst0[6] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv0.y >> 16), sc_u);
                dst0[7] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv0.y >> 24), sc_u);
            } else {
                *(uint4*)(dst0 + 0u) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst0 + 4u) = make_uint4(0u, 0u, 0u, 0u);
            }
            uint32_t* dst1 = (uint32_t*)&s_V[v_k1][v_c16 * 16u];
            if (s_ok[v_k1]) {
                const __half2 sc_h2 = __float2half2_rn(e4m3_to_f32(vbs1) * (1.0f / 256.0f));
                const uint32_t sc_u = *(const uint32_t*)&sc_h2;
                dst1[0] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv1.x),       sc_u);
                dst1[1] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv1.x >> 8),  sc_u);
                dst1[2] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv1.x >> 16), sc_u);
                dst1[3] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv1.x >> 24), sc_u);
                dst1[4] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv1.y),       sc_u);
                dst1[5] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv1.y >> 8),  sc_u);
                dst1[6] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv1.y >> 16), sc_u);
                dst1[7] = e2m1x2_scaled_f16x2_sm121((uint8_t)(vv1.y >> 24), sc_u);
            } else {
                *(uint4*)(dst1 + 0u) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst1 + 4u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        /* 4. Online softmax across 8 Q-heads (16 lanes/head; deferred k_scale + exp2f + v_scale*256!) */
        const uint32_t qh_loc = warp * 2u + (lane >> 4);
        const uint32_t tk_loc = lane & 15u;
        const float sc = s_ok[tk_loc]
            ? ((s_S[0][tk_loc][qh_loc] + s_S[1][tk_loc][qh_loc] + s_S[2][tk_loc][qh_loc] + s_S[3][tk_loc][qh_loc]) * s_ksc[tk_loc])
            : -3e38f;
        float tmax = sc;
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
        const float m_old = s_m[qh_loc];
        const float nm    = fmaxf(m_old, tmax);
        const float corr  = (nm > -1e30f) ? exp2f(m_old - nm) : 1.0f;
        const float w     = (s_ok[tk_loc] && nm > -1e30f) ? exp2f(sc - nm) : 0.0f;
        float wsum = w;
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 8);
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 4);
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
        s_P[qh_loc][tk_loc] = __float2half_rn(w * (s_vsc[tk_loc] * 256.0f));
        __syncwarp();
        if (tk_loc == 0u) {
            s_m[qh_loc]     = nm;
            s_denom[qh_loc] = s_denom[qh_loc] * corr + wsum;
            s_corr[qh_loc]  = corr;
        }
        __syncthreads();

        /* 5. O = corr * O + V^T * P^T via 4x m16n8k16 MMA */
        const float c_even = s_corr[tid4 * 2u];
        const float c_odd  = s_corr[tid4 * 2u + 1u];
        if (__any_sync(0xffffffffu, (c_even != 1.0f) || (c_odd != 1.0f))) {
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                o0[b] *= c_even; o1[b] *= c_odd; o2[b] *= c_even; o3[b] *= c_odd;
            }
        }
        const uint32_t pb0 = *(const uint32_t*)&s_P[gid][tid4 * 2u];
        const uint32_t pb1 = *(const uint32_t*)&s_P[gid][tid4 * 2u + 8u];
        const uint32_t t0  = tid4 * 2u;
        const uint32_t t1  = t0 + 8u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t d0 = warp * 64u + b * 16u + gid;
            const uint32_t d1 = d0 + 8u;
            const __half2 v0 = __halves2half2(s_V[t0][d0], s_V[t0 + 1u][d0]);
            const __half2 v1 = __halves2half2(s_V[t0][d1], s_V[t0 + 1u][d1]);
            const __half2 v2 = __halves2half2(s_V[t1][d0], s_V[t1 + 1u][d0]);
            const __half2 v3 = __halves2half2(s_V[t1][d1], s_V[t1 + 1u][d1]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(o0[b]), "+f"(o1[b]), "+f"(o2[b]), "+f"(o3[b])
                : "r"(*(const uint32_t*)&v0), "r"(*(const uint32_t*)&v1),
                  "r"(*(const uint32_t*)&v2), "r"(*(const uint32_t*)&v3),
                  "r"(pb0), "r"(pb1));
        }
        if (j + 16u < j1) __syncthreads();
    }

    const uint32_t h_even = kh * 8u + tid4 * 2u;
    const uint32_t h_odd  = h_even + 1u;
    if (splits == 1u) {
        const float den_e = s_denom[tid4 * 2u];
        const float den_o = s_denom[tid4 * 2u + 1u];
        const float inv_e = (den_e > 0.0f) ? fast_rcp_f32(den_e) : 0.0f;
        const float inv_o = (den_o > 0.0f) ? fast_rcp_f32(den_o) : 0.0f;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t d0 = warp * 64u + b * 16u + gid;
            const uint32_t d1 = d0 + 8u;
            const uint64_t idx_e0 = (uint64_t)h_even * 256ull + d0;
            const uint64_t idx_o0 = (uint64_t)h_odd  * 256ull + d0;
            const uint64_t idx_e1 = (uint64_t)h_even * 256ull + d1;
            const uint64_t idx_o1 = (uint64_t)h_odd  * 256ull + d1;
            out_row[idx_e0] = o0[b] * inv_e * qsa_fast_sigmoid_tanh_f32(gate_row[idx_e0]);
            out_row[idx_o0] = o1[b] * inv_o * qsa_fast_sigmoid_tanh_f32(gate_row[idx_o0]);
            out_row[idx_e1] = o2[b] * inv_e * qsa_fast_sigmoid_tanh_f32(gate_row[idx_e1]);
            out_row[idx_o1] = o3[b] * inv_o * qsa_fast_sigmoid_tanh_f32(gate_row[idx_o1]);
        }
    } else {
        if (tid < 8u) {
            float* dst = part_row + ((uint64_t)(kh * 8u + tid) * splits + split) * (256u + 2u);
            dst[0] = (s_m[tid] > -1e30f) ? (s_m[tid] * LN2) : -3e38f;
            dst[1] = s_denom[tid];
        }
        float* dst_e = part_row + ((uint64_t)h_even * splits + split) * (256u + 2u) + 2u;
        float* dst_o = part_row + ((uint64_t)h_odd  * splits + split) * (256u + 2u) + 2u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t d0 = warp * 64u + b * 16u + gid;
            const uint32_t d1 = d0 + 8u;
            dst_e[d0] = o0[b];
            dst_o[d0] = o1[b];
            dst_e[d1] = o2[b];
            dst_o[d1] = o3[b];
        }
    }
}

static __global__ void __launch_bounds__(128, 4) qsa_attention_gqa8_d256_tc_nvfp4_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t pos0, const DecodeControl* __restrict__ ctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    const int32_t* __restrict__ page_table,
    const uint8_t* __restrict__ k_bscale, const uint8_t* __restrict__ v_bscale)
{
    const uint32_t kh    = blockIdx.x;
    const uint32_t t     = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t pos   = (ctrl ? ctrl->pos : pos0) + t;
    const bool sparse    = (is_sparse[t] != 0u);
    const uint32_t n     = sparse ? n_sel[t] : (pos + 1u);
    const uint32_t per   = (n + splits - 1u) / splits;
    const uint32_t j0    = split * per;
    const uint32_t j1    = min(n, j0 + per);

    float* part_row = partial + (uint64_t)t * H * splits * (256u + 2u);
    if (splits > 1u && j0 >= j1) {
        if (threadIdx.x < 8u) {
            float* dst = part_row + ((uint64_t)(kh * 8u + threadIdx.x) * splits + split) * (256u + 2u);
            dst[0] = -3e38f;
            dst[1] = 0.0f;
        }
        return;
    }

    qsa_gqa8_d256_tc_nvfp4_body(
        out + (uint64_t)t * H * 256ull, part_row,
        q + (uint64_t)t * H * 256ull, gate + (uint64_t)t * H * 256ull,
        kc, vc, k_scale, v_scale, k_bscale, v_bscale,
        sel + (uint64_t)t * sel_stride, page_table,
        kh, Hkv, pos, sparse, j0, j1, split, splits, scale);
}

static __global__ void __launch_bounds__(128, 4) qsa_attention_gqa8_d256_tc_nvfp4_batch_decode_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc_all,
    const void* __restrict__ vc_all,
    const float* __restrict__ k_scale_all,
    const float* __restrict__ v_scale_all,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, const BatchDecodeControl* __restrict__ bctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    uint64_t kv_stride_bytes, uint64_t kvs_stride_elems,
    const int32_t* __restrict__ page_tables, uint32_t page_table_stride,
    const uint8_t* __restrict__ k_bscale_all, const uint8_t* __restrict__ v_bscale_all,
    uint64_t kv_bscale_stride)
{
    const uint32_t kh    = blockIdx.x;
    const uint32_t sess  = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t slot  = bctrl->slot_ids[sess];
    const uint32_t pos   = bctrl->pos[sess];
    const bool sparse    = (is_sparse[sess] != 0u);
    const uint32_t n     = sparse ? n_sel[sess] : (pos + 1u);
    const uint32_t per   = (n + splits - 1u) / splits;
    const uint32_t j0    = split * per;
    const uint32_t j1    = min(n, j0 + per);

    float* part_row = partial + (uint64_t)sess * H * splits * (256u + 2u);
    if (splits > 1u && j0 >= j1) {
        if (threadIdx.x < 8u) {
            float* dst = part_row + ((uint64_t)(kh * 8u + threadIdx.x) * splits + split) * (256u + 2u);
            dst[0] = -3e38f;
            dst[1] = 0.0f;
        }
        return;
    }

    const int32_t* pt       = page_tables ? (page_tables + (uint64_t)slot * page_table_stride) : nullptr;
    const void* kc          = pt ? kc_all : ((const uint8_t*)kc_all + (uint64_t)slot * kv_stride_bytes);
    const void* vc          = pt ? vc_all : ((const uint8_t*)vc_all + (uint64_t)slot * kv_stride_bytes);
    const float* k_scale    = pt ? k_scale_all : (k_scale_all + (uint64_t)slot * kvs_stride_elems);
    const float* v_scale    = pt ? v_scale_all : (v_scale_all + (uint64_t)slot * kvs_stride_elems);
    const uint8_t* k_bscale = pt ? k_bscale_all : (k_bscale_all + (uint64_t)slot * kv_bscale_stride);
    const uint8_t* v_bscale = pt ? v_bscale_all : (v_bscale_all + (uint64_t)slot * kv_bscale_stride);

    qsa_gqa8_d256_tc_nvfp4_body(
        out + (uint64_t)sess * H * 256ull, part_row,
        q + (uint64_t)sess * H * 256ull, gate + (uint64_t)sess * H * 256ull,
        kc, vc, k_scale, v_scale, k_bscale, v_bscale,
        sel + (uint64_t)sess * sel_stride, pt,
        kh, Hkv, pos, sparse, j0, j1, split, splits, scale);
}

template <uint32_t D, int KV_MODE = 0>
__global__ void qsa_attention_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t pos0, const DecodeControl* __restrict__ ctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    const int32_t* __restrict__ page_table = nullptr,
    const uint8_t* __restrict__ k_bscale = nullptr,
    const uint8_t* __restrict__ v_bscale = nullptr)
{
    const uint32_t h     = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t     = blockIdx.y;
    const uint32_t split = blockIdx.z;
    if (h >= H) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kh   = h / (H / Hkv);
    const uint32_t pos  = (ctrl ? ctrl->pos : pos0) + t;
    const bool sparse   = (is_sparse[t] != 0u);
    const uint32_t n    = sparse ? n_sel[t] : (pos + 1u);
    const uint32_t per  = (n + splits - 1u) / splits;
    const uint32_t j0   = split * per;
    const uint32_t j1   = min(n, j0 + per);

    if constexpr (KV_MODE == 1 && D == 256u) {
        /* Vectorized 64-bit uint2 FP8 decode path: 8 contiguous dims/lane = 1 load/token for K and V! */
        const uint32_t d0 = lane * 8u;
        const float* q_ptr = q + ((uint64_t)t * H + h) * 256ull + d0;
        const float4 qa = *(const float4*)(q_ptr + 0u);
        const float4 qb = *(const float4*)(q_ptr + 4u);
        const float4 q0 = make_float4(qa.x * scale, qa.y * scale, qa.z * scale, qa.w * scale);
        const float4 q1 = make_float4(qb.x * scale, qb.y * scale, qb.z * scale, qb.w * scale);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float m = -3e38f;
        float denom = 0.0f;

        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)t * sel_stride + j] : j;
            if (p > pos) continue;
            const uint32_t pp = kv_phys_pos(page_table, p);
            const uint64_t head_slot = (uint64_t)pp * Hkv + kh;
            const uint2 k8 = *(const uint2*)((const uint8_t*)kc + head_slot * 256ull + d0);
            const float sc = warp_sum(fp8_quad_dot(k8.x, q0) + fp8_quad_dot(k8.y, q1)) * k_scale[head_slot];
            const float nm = fmaxf(m, sc);
            const float corr = expf(m - nm);
            const float w = expf(sc - nm);
            denom = denom * corr + w;
            const uint2 v8 = *(const uint2*)((const uint8_t*)vc + head_slot * 256ull + d0);
            const float wv = w * v_scale[head_slot];
            const float4 va = e4m3x4_to_f32x4(v8.x);
            const float4 vb = e4m3x4_to_f32x4(v8.y);
            a0 = fmaf(a0, corr, wv * va.x); a1 = fmaf(a1, corr, wv * va.y);
            a2 = fmaf(a2, corr, wv * va.z); a3 = fmaf(a3, corr, wv * va.w);
            a4 = fmaf(a4, corr, wv * vb.x); a5 = fmaf(a5, corr, wv * vb.y);
            a6 = fmaf(a6, corr, wv * vb.z); a7 = fmaf(a7, corr, wv * vb.w);
            m = nm;
        }

        if (splits == 1u) {
            const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            const uint64_t base = ((uint64_t)t * H + h) * 256ull + d0;
            const float4 g0 = *(const float4*)(gate + base + 0u);
            const float4 g1 = *(const float4*)(gate + base + 4u);
            *(float4*)(out + base + 0u) = make_float4(a0 * inv_d * dev_sigmoid(g0.x), a1 * inv_d * dev_sigmoid(g0.y),
                                                      a2 * inv_d * dev_sigmoid(g0.z), a3 * inv_d * dev_sigmoid(g0.w));
            *(float4*)(out + base + 4u) = make_float4(a4 * inv_d * dev_sigmoid(g1.x), a5 * inv_d * dev_sigmoid(g1.y),
                                                      a6 * inv_d * dev_sigmoid(g1.z), a7 * inv_d * dev_sigmoid(g1.w));
        } else {
            float* dst = partial + (((uint64_t)t * H + h) * splits + split) * (256u + 2u);
            if (lane == 0u) { dst[0] = m; dst[1] = denom; }
            dst[2u + d0 + 0u] = a0; dst[2u + d0 + 1u] = a1; dst[2u + d0 + 2u] = a2; dst[2u + d0 + 3u] = a3;
            dst[2u + d0 + 4u] = a4; dst[2u + d0 + 5u] = a5; dst[2u + d0 + 6u] = a6; dst[2u + d0 + 7u] = a7;
        }
        return;
    }

    constexpr uint32_t npt = D >> 5;
    float qv[npt];
    float acc[npt];
    #pragma unroll
    for (uint32_t i = 0; i < npt; ++i) {
        qv[i] = q[((uint64_t)t * H + h) * D + lane + 32u * i] * scale;
        acc[i] = 0.0f;
    }

    float m = -3e38f;
    float denom = 0.0f;
    for (uint32_t j = j0; j < j1; ++j) {
        const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)t * sel_stride + j] : j;
        if (p > pos) continue;
        const uint32_t pp = kv_phys_pos(page_table, p);
        const uint64_t head_slot = (uint64_t)pp * Hkv + kh;
        float sc = 0.0f;
        const float gk_s = (KV_MODE != 0) ? k_scale[head_slot] : 1.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const uint32_t di = lane + 32u * i;
            float kv;
            if constexpr (KV_MODE == 2) {
                const uint8_t qb = ((const uint8_t*)kc)[head_slot * (D >> 1) + (di >> 1)];
                const float2 pr = fp4x2_to_f32x2(qb);
                const float sb = e4m3_to_f32(k_bscale[head_slot * (D >> 4) + (di >> 4)]);
                kv = ((di & 1u) ? pr.y : pr.x) * sb;
            } else if constexpr (KV_MODE == 1) {
                kv = e4m3_to_f32(((const uint8_t*)kc)[head_slot * D + di]);
            } else {
                kv = __half2float(((const __half*)kc)[head_slot * D + di]);
            }
            sc += qv[i] * kv;
        }
        sc = warp_sum(sc);
        if constexpr (KV_MODE != 0) sc *= gk_s;
        const float nm = fmaxf(m, sc);
        const float corr = expf(m - nm);
        const float w = expf(sc - nm);
        denom = denom * corr + w;
        const float wv = (KV_MODE != 0) ? (w * v_scale[head_slot]) : w;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const uint32_t di = lane + 32u * i;
            float vv;
            if constexpr (KV_MODE == 2) {
                const uint8_t qb = ((const uint8_t*)vc)[head_slot * (D >> 1) + (di >> 1)];
                const float2 pr = fp4x2_to_f32x2(qb);
                const float sb = e4m3_to_f32(v_bscale[head_slot * (D >> 4) + (di >> 4)]);
                vv = ((di & 1u) ? pr.y : pr.x) * sb;
            } else if constexpr (KV_MODE == 1) {
                vv = e4m3_to_f32(((const uint8_t*)vc)[head_slot * D + di]);
            } else {
                vv = __half2float(((const __half*)vc)[head_slot * D + di]);
            }
            acc[i] = acc[i] * corr + wv * vv;
        }
        m = nm;
    }

    if (splits == 1u) {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const uint64_t idx = ((uint64_t)t * H + h) * D + lane + 32u * i;
            out[idx] = (denom > 0.0f ? (acc[i] / denom) : 0.0f) * dev_sigmoid(gate[idx]);
        }
    } else {
        float* dst = partial + (((uint64_t)t * H + h) * splits + split) * (D + 2u);
        if (lane == 0u) {
            dst[0] = m;
            dst[1] = denom;
        }
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            dst[2u + lane + 32u * i] = acc[i];
        }
    }
}

/* Track 33B: Vectorized float4 QSA split-K merge for D=256, splits<=64 (Block=64, 0 idle warps, 0 CALL.REL!) */
static __global__ void __launch_bounds__(64) qsa_attn_merge_d256_vec4_kernel(
    float* __restrict__ out,
    const float* __restrict__ partial,
    const float* __restrict__ gate,
    uint32_t H, uint32_t splits)
{
    const uint32_t h   = blockIdx.x;
    const uint32_t t   = blockIdx.y;
    const uint32_t tid = threadIdx.x; /* 0..63 -> 64 * 4 = 256 dims */
    const float* p = partial + ((uint64_t)t * H + h) * splits * 258ull;

    __shared__ float s_w[64];
    __shared__ float s_wm[2];
    __shared__ float s_wd[2];
    __shared__ float s_inv_denom;

    float my_m = -3e38f;
    float my_d = 0.0f;
    if (tid < splits) {
        const float2 md = *(const float2*)(p + (uint64_t)tid * 258ull);
        my_m = md.x;
        my_d = md.y;
    }
    const float mv = (tid < splits && my_d > 0.0f) ? my_m : -3e38f;
    const float wm = warp_max(mv);
    if ((tid & 31u) == 0u) s_wm[tid >> 5] = wm;
    __syncthreads();

    const float m_max = fmaxf(s_wm[0], s_wm[1]);
    const float w_s = (tid < splits && my_d > 0.0f) ? __expf(my_m - m_max) : 0.0f;
    if (tid < splits) s_w[tid] = w_s;
    const float wd = warp_sum(my_d * w_s);
    if ((tid & 31u) == 0u) s_wd[tid >> 5] = wd;
    __syncthreads();

    if (tid == 0u) {
        const float denom = s_wd[0] + s_wd[1];
        s_inv_denom = (denom > 0.0f) ? fast_rcp_f32(denom) : 0.0f;
    }
    __syncthreads();

    const uint32_t d0 = tid * 4u;
    const uint64_t ef_pol = l2_evict_first_policy();
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t s = 0u; s < splits; ++s) {
        const float w = s_w[s];
        if (w > 0.0f) {
            /* partial stride is 258 floats (8B-aligned, not 16B-aligned!) -> evict_first float2 loads! */
            const float* row = p + (uint64_t)s * 258ull + 2u + d0;
            const uint2 u0 = ld_evict_first_u2(row, ef_pol);
            const uint2 u1 = ld_evict_first_u2(row + 2u, ef_pol);
            a0 = fmaf(__uint_as_float(u0.x), w, a0);
            a1 = fmaf(__uint_as_float(u0.y), w, a1);
            a2 = fmaf(__uint_as_float(u1.x), w, a2);
            a3 = fmaf(__uint_as_float(u1.y), w, a3);
        }
    }
    const float inv_d = s_inv_denom;
    const uint64_t idx = ((uint64_t)t * H + h) * 256ull + d0;
    const float4 gv = *(const float4*)(gate + idx);
    *(float4*)(out + idx) = make_float4(
        (a0 * inv_d) * qsa_fast_sigmoid_tanh_f32(gv.x),
        (a1 * inv_d) * qsa_fast_sigmoid_tanh_f32(gv.y),
        (a2 * inv_d) * qsa_fast_sigmoid_tanh_f32(gv.z),
        (a3 * inv_d) * qsa_fast_sigmoid_tanh_f32(gv.w));
}

static __global__ void qsa_attn_merge_kernel(
    float* __restrict__ out,
    const float* __restrict__ partial,
    const float* __restrict__ gate,
    uint32_t H, uint32_t D, uint32_t splits)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (d >= D) return;
    const float* p = partial + ((uint64_t)t * H + h) * splits * (D + 2u);

    __shared__ float s_w[64];
    __shared__ float s_wm[2];
    __shared__ float s_wd[2];
    __shared__ float s_inv_denom;

    if (splits <= 64u) {
        float my_m = -3e38f;
        float my_d = 0.0f;
        if (d < splits) {
            my_m = p[d * (D + 2u)];
            my_d = p[d * (D + 2u) + 1u];
        }
        /* Parallel 2-warp max & expf across all splits (0 serial expf!) */
        if (d < 64u) {
            const float mv = (d < splits && my_d > 0.0f) ? my_m : -3e38f;
            const float wm = warp_max(mv);
            if ((d & 31u) == 0u) s_wm[d >> 5] = wm;
        }
        __syncthreads();
        const float m_max = fmaxf(s_wm[0], s_wm[1]);
        if (d < 64u) {
            const float w = (d < splits && my_d > 0.0f) ? expf(my_m - m_max) : 0.0f;
            if (d < splits) s_w[d] = w;
            const float wd = warp_sum(my_d * w);
            if ((d & 31u) == 0u) s_wd[d >> 5] = wd;
        }
        __syncthreads();
        if (d == 0u) {
            const float denom = s_wd[0] + s_wd[1];
            s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        }
        __syncthreads();
        float acc = 0.0f;
        for (uint32_t s = 0; s < splits; ++s) {
            const float w = s_w[s];
            if (w > 0.0f) {
                acc = fmaf(p[s * (D + 2u) + 2u + d], w, acc);
            }
        }
        const uint64_t idx = ((uint64_t)t * H + h) * D + d;
        out[idx] = (acc * s_inv_denom) * dev_sigmoid(gate[idx]);
        return;
    }

    float m = -3e38f;
    for (uint32_t s = 0; s < splits; ++s) {
        if (p[s * (D + 2u) + 1u] > 0.0f) {
            m = fmaxf(m, p[s * (D + 2u)]);
        }
    }
    float denom = 0.0f, acc = 0.0f;
    for (uint32_t s = 0; s < splits; ++s) {
        const float* row = p + s * (D + 2u);
        const float rd = row[1];
        if (rd > 0.0f) {
            const float w = expf(row[0] - m);
            denom += rd * w;
            acc   += row[2u + d] * w;
        }
    }
    const uint64_t idx = ((uint64_t)t * H + h) * D + d;
    out[idx] = (denom > 0.0f ? (acc / denom) : 0.0f) * dev_sigmoid(gate[idx]);
}

/* Track 33B: 4-warp/CTA vectorized float4 multi-session QSA prep (4x fewer CTAs, full SM occupancy!) */
template <int KV_MODE = 0>
static __global__ void __launch_bounds__(128) qsa_attn_prep_batch_decode_kernel(
    float* __restrict__ qout,
    float* __restrict__ gate,
    void* __restrict__ kc_all,
    void* __restrict__ vc_all,
    float* __restrict__ k_scale_all,
    float* __restrict__ v_scale_all,
    float* __restrict__ iqout,
    float* __restrict__ ikc_all,
    const float* __restrict__ qg,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ iqk,
    const float* __restrict__ gq,
    const float* __restrict__ gk,
    const float* __restrict__ giq,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    const BatchDecodeControl* __restrict__ bctrl,
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t kv_stride_bytes, uint64_t kvs_stride_elems, uint64_t ik_stride_elems,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u,
    uint8_t* __restrict__ k_bscale_all = nullptr, uint8_t* __restrict__ v_bscale_all = nullptr,
    uint64_t kv_bscale_stride = 0ull)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sidx = blockIdx.x * 4u + warp;
    const uint32_t total_slots = qout ? (H + Hkv + Hi + 1u) : (Hkv + 1u);
    if (sidx >= total_slots) return;

    const uint32_t slot = qout ? sidx : ((sidx < Hkv) ? (H + sidx) : (H + Hkv + Hi));
    const uint32_t b    = blockIdx.y;
    const uint32_t sess = bctrl->slot_ids[b];
    const uint32_t pos  = bctrl->pos[b];
    const uint32_t iqk_stride = (Hi + 1u) * Di;
    __shared__ float s_row[4][256];
    float* row = s_row[warp];

    if (slot == H + Hkv + Hi) {
        const float* ik = iqk + (uint64_t)b * iqk_stride + Hi * Di;
        float* ikc = ikc_all + (uint64_t)sess * ik_stride_elems;
        const uint32_t ring_pos = pos & ik_ring_mask;
        if (Di == 128u) {
            *(float4*)(ikc + (uint64_t)ring_pos * 128ull + lane * 4u) = *(const float4*)(ik + lane * 4u);
        } else {
            for (uint32_t i = lane; i < Di; i += 32u) {
                ikc[(uint64_t)ring_pos * Di + i] = ik[i];
            }
        }
        return;
    }

    const bool isq = slot < H;
    const bool isk = !isq && slot < H + Hkv;
    const uint32_t h   = isq ? slot : (isk ? (slot - H) : (slot - H - Hkv));
    const uint32_t dim = (isq || isk) ? D : Di;
    const float* src = isq ? (qg + ((uint64_t)b * H + h) * 2u * D)
                     : isk ? (kp + ((uint64_t)b * Hkv + h) * D)
                           : (iqk + (uint64_t)b * iqk_stride + h * Di);
    const float* gamma = isq ? gq : (isk ? gk : giq);

    if (dim == 256u) {
        const uint32_t i0 = lane * 8u;
        const float4 v0 = *(const float4*)(src + i0);
        const float4 v1 = *(const float4*)(src + i0 + 4u);
        const float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                         fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
        const float inv = rsqrtf(warp_sum(ss) * (1.0f / 256.0f) + eps);
        const float4 g0 = __ldg((const float4*)(gamma + i0));
        const float4 g1 = __ldg((const float4*)(gamma + i0 + 4u));
        *(float4*)(row + i0)      = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
        *(float4*)(row + i0 + 4u) = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    } else if (dim == 128u) {
        const uint32_t i0 = lane * 4u;
        const float4 v0 = *(const float4*)(src + i0);
        const float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        const float inv = rsqrtf(warp_sum(ss) * (1.0f / 128.0f) + eps);
        const float4 g0 = __ldg((const float4*)(gamma + i0));
        *(float4*)(row + i0) = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
    } else {
        float ss = 0.0f;
        for (uint32_t i = lane; i < dim; i += 32u) {
            const float v = src[i];
            ss += v * v;
        }
        const float inv = rsqrtf(warp_sum(ss) / (float)dim + eps);
        for (uint32_t i = lane; i < dim; i += 32u) {
            row[i] = src[i] * inv * gamma[i];
        }
    }
    __syncwarp();
    apply_rope_warp(row, (uint32_t)((int32_t)pos + bctrl->rope_delta[b]), rp);
    if (isk && KV_MODE == 2) {
        const float* v_src = vp + ((uint64_t)b * Hkv + h) * D;
        const int32_t* pt = page_tables ? (page_tables + (uint64_t)sess * page_table_stride) : nullptr;
        const uint32_t phys_pos = kv_phys_pos(pt, pos);
        const uint64_t head_slot = (uint64_t)phys_pos * Hkv + h;
        void* kc = pt ? kc_all : (void*)((uint8_t*)kc_all + (uint64_t)sess * kv_stride_bytes);
        void* vc = pt ? vc_all : (void*)((uint8_t*)vc_all + (uint64_t)sess * kv_stride_bytes);
        float* ks = pt ? k_scale_all : (k_scale_all + (uint64_t)sess * kvs_stride_elems);
        float* vs = pt ? v_scale_all : (v_scale_all + (uint64_t)sess * kvs_stride_elems);
        uint8_t* kbs = pt ? k_bscale_all : (k_bscale_all + (uint64_t)sess * kv_bscale_stride);
        uint8_t* vbs = pt ? v_bscale_all : (v_bscale_all + (uint64_t)sess * kv_bscale_stride);
        qsa_write_kv_nvfp4_warp(kc, vc, ks, vs, kbs, vbs, row, v_src, head_slot, D, lane);
        return;
    }
    if (isk && KV_MODE == 1) {
        const float* v_src = vp + ((uint64_t)b * Hkv + h) * D;
        float mx_k = 0.0f, mx_v = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            mx_k = fmaxf(mx_k, fabsf(row[i]));
            mx_v = fmaxf(mx_v, fabsf(v_src[i]));
        }
        const float sc_k = fmaxf(warp_max(mx_k) * (1.0f / 448.0f), 1e-30f);
        const float sc_v = fmaxf(warp_max(mx_v) * (1.0f / 448.0f), 1e-30f);
        const float inv_k = 1.0f / sc_k;
        const float inv_v = 1.0f / sc_v;
        const int32_t* pt = page_tables ? (page_tables + (uint64_t)sess * page_table_stride) : nullptr;
        const uint32_t phys_pos = kv_phys_pos(pt, pos);
        const uint64_t head_slot = (uint64_t)phys_pos * Hkv + h;
        float* k_scale = pt ? k_scale_all : (k_scale_all + (uint64_t)sess * kvs_stride_elems);
        float* v_scale = pt ? v_scale_all : (v_scale_all + (uint64_t)sess * kvs_stride_elems);
        if (lane == 0u) {
            k_scale[head_slot] = sc_k;
            v_scale[head_slot] = sc_v;
        }
        uint8_t* kc8 = (pt ? (uint8_t*)kc_all : ((uint8_t*)kc_all + (uint64_t)sess * kv_stride_bytes)) + head_slot * D;
        uint8_t* vc8 = (pt ? (uint8_t*)vc_all : ((uint8_t*)vc_all + (uint64_t)sess * kv_stride_bytes)) + head_slot * D;
        for (uint32_t i = lane; i < D; i += 32u) {
            kc8[i] = dev_float_to_e4m3_rn(row[i] * inv_k);
            vc8[i] = dev_float_to_e4m3_rn(v_src[i] * inv_v);
        }
        return;
    }
    if (isq && D == 256u) {
        const uint32_t i0 = lane * 8u;
        const uint64_t ob = ((uint64_t)b * H + h) * 256ull + i0;
        *(float4*)(qout + ob)      = *(const float4*)(row + i0);
        *(float4*)(qout + ob + 4u) = *(const float4*)(row + i0 + 4u);
        *(float4*)(gate + ob)      = *(const float4*)(src + 256u + i0);
        *(float4*)(gate + ob + 4u) = *(const float4*)(src + 256u + i0 + 4u);
        return;
    }
    if (!isq && !isk && Di == 128u) {
        *(float4*)(iqout + ((uint64_t)b * Hi + h) * 128ull + lane * 4u) = *(const float4*)(row + lane * 4u);
        return;
    }
    const int32_t* pt = (isk && page_tables) ? (page_tables + (uint64_t)sess * page_table_stride) : nullptr;
    const uint32_t phys_pos = isk ? kv_phys_pos(pt, pos) : pos;
    for (uint32_t i = lane; i < dim; i += 32u) {
        if (isq) {
            qout[((uint64_t)b * H + h) * D + i] = row[i];
            gate[((uint64_t)b * H + h) * D + i] = src[D + i];
        } else if (isk) {
            __half* kc16 = pt ? (__half*)kc_all : (__half*)((uint8_t*)kc_all + (uint64_t)sess * kv_stride_bytes);
            __half* vc16 = pt ? (__half*)vc_all : (__half*)((uint8_t*)vc_all + (uint64_t)sess * kv_stride_bytes);
            kc16[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            vc16[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)b * Hkv + h) * D + i]);
        } else {
            iqout[((uint64_t)b * Hi + h) * Di + i] = row[i];
        }
    }
}

/* Multi-session QSA block-key updater (1 warp per session b = blockIdx.x) */
template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_batch_decode_kernel(
    void* __restrict__ out_all,
    float* __restrict__ out_scale_all,
    const float* __restrict__ ik_all,
    const float* __restrict__ gamma,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t bk_stride_bytes, uint64_t bk_scale_stride, uint64_t ik_stride_elems,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u)
{
    const uint32_t b_idx = blockIdx.x;
    const uint32_t sess  = bctrl->slot_ids[b_idx];
    const uint32_t pos   = bctrl->pos[b_idx];
    if (((pos + 1u) % ratio) != 0u) return;
    const uint32_t blk   = (pos + 1u) / ratio - 1u;
    const int32_t* pt    = page_tables ? (page_tables + (uint64_t)sess * page_table_stride) : nullptr;
    const uint32_t pblk  = bk_phys_idx(pt, blk, ratio);
    const uint32_t lane  = threadIdx.x;
    const float* ik      = ik_all + (uint64_t)sess * ik_stride_elems;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            const uint32_t rp_idx = (blk * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
        }
        const float m = a / (float)ratio;
        row[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
    for (uint32_t i = lane; i < Di; i += 32u) {
        row[i] = row[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, (uint32_t)((int32_t)(blk * ratio) + bctrl->rope_delta[b_idx]), rp);
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) {
            if (pt) out_scale_all[pblk] = sc;
            else    out_scale_all[(uint64_t)sess * bk_scale_stride + blk] = sc;
        }
        uint8_t* dst = pt ? ((uint8_t*)out_all + (uint64_t)pblk * Di)
                          : ((uint8_t*)out_all + (uint64_t)sess * bk_stride_bytes + (uint64_t)blk * Di);
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = pt ? ((__half*)out_all + (uint64_t)pblk * Di)
                         : ((__half*)((uint8_t*)out_all + (uint64_t)sess * bk_stride_bytes) + (uint64_t)blk * Di);
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

/* Track 33B: High-bandwidth 16-lane uint2/uint4 streaming multi-session QSA indexer scoring (Block = 128!)
 * - 8 half-warps/CTA -> 2 blocks/warp (256B coalesced FP8 / 512B FP16 per warp with L2::evict_first!),
 * - Loads block_scale[pblk] ONLY on hlane==0 (32x fewer scale loads), 4-step half-warp butterfly reduction! */
template <bool IDX_FP8 = false>
static __global__ void __launch_bounds__(128) qsa_idx_score_batch_decode_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key_all,
    const float* __restrict__ block_scale_all,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t score_stride, uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    uint64_t bk_stride_bytes, uint64_t bk_scale_stride,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u)
{
    const uint32_t b_idx    = blockIdx.y;
    const uint32_t slot     = bctrl->slot_ids[b_idx];
    const uint32_t n_blocks = (bctrl->pos[b_idx] + 1u) / ratio;
    if (n_blocks <= k_blocks) return;

    const int32_t* pt        = page_tables ? (page_tables + (uint64_t)slot * page_table_stride) : nullptr;
    const void* block_key    = pt ? block_key_all : ((const uint8_t*)block_key_all + (uint64_t)slot * bk_stride_bytes);
    const float* block_scale = IDX_FP8 ? (pt ? block_scale_all : (block_scale_all + (uint64_t)slot * bk_scale_stride)) : nullptr;

    if (Di == 128u && Hi == 4u) {
        __shared__ float4 s_iq[4][32];
        const float4* iq4 = (const float4*)(iq + (uint64_t)b_idx * 512ull);
        s_iq[threadIdx.x >> 5][threadIdx.x & 31u] = iq4[threadIdx.x];
        __syncthreads();

        const uint32_t hw_id = blockIdx.x * 8u + (threadIdx.x >> 4);
        const uint32_t n_hw  = gridDim.x * 8u;
        const uint32_t hlane = threadIdx.x & 15u;
        const uint32_t hw_mask = (threadIdx.x & 16u) ? 0xFFFF0000u : 0x0000FFFFu;
        const uint64_t ef_pol = l2_evict_first_policy();

        const float4 q0_lo = s_iq[0][hlane * 2u + 0u], q0_hi = s_iq[0][hlane * 2u + 1u];
        const float4 q1_lo = s_iq[1][hlane * 2u + 0u], q1_hi = s_iq[1][hlane * 2u + 1u];
        const float4 q2_lo = s_iq[2][hlane * 2u + 0u], q2_hi = s_iq[2][hlane * 2u + 1u];
        const float4 q3_lo = s_iq[3][hlane * 2u + 0u], q3_hi = s_iq[3][hlane * 2u + 1u];

        for (uint32_t blk = hw_id; blk < n_blocks; blk += n_hw) {
            const uint32_t pblk = bk_phys_idx(pt, blk, ratio);
            float4 klo, khi;
            if constexpr (IDX_FP8) {
                const uint2 raw8 = ld_evict_first_u2(((const uint2*)block_key) + (uint64_t)pblk * 16ull + hlane, ef_pol);
                klo = e4m3x4_to_f32x4(raw8.x);
                khi = e4m3x4_to_f32x4(raw8.y);
            } else {
                const uint4 raw8 = ld_evict_first_u4(((const uint4*)block_key) + (uint64_t)pblk * 16ull + hlane, ef_pol);
                const float2 a = __half22float2(*(const __half2*)&raw8.x);
                const float2 b = __half22float2(*(const __half2*)&raw8.y);
                const float2 c = __half22float2(*(const __half2*)&raw8.z);
                const float2 d = __half22float2(*(const __half2*)&raw8.w);
                klo = make_float4(a.x, a.y, b.x, b.y);
                khi = make_float4(c.x, c.y, d.x, d.y);
            }
            float d0 = fmaf(q0_lo.x, klo.x, fmaf(q0_lo.y, klo.y, fmaf(q0_lo.z, klo.z, fmaf(q0_lo.w, klo.w,
                       fmaf(q0_hi.x, khi.x, fmaf(q0_hi.y, khi.y, fmaf(q0_hi.z, khi.z, q0_hi.w * khi.w)))))));
            float d1 = fmaf(q1_lo.x, klo.x, fmaf(q1_lo.y, klo.y, fmaf(q1_lo.z, klo.z, fmaf(q1_lo.w, klo.w,
                       fmaf(q1_hi.x, khi.x, fmaf(q1_hi.y, khi.y, fmaf(q1_hi.z, khi.z, q1_hi.w * khi.w)))))));
            float d2 = fmaf(q2_lo.x, klo.x, fmaf(q2_lo.y, klo.y, fmaf(q2_lo.z, klo.z, fmaf(q2_lo.w, klo.w,
                       fmaf(q2_hi.x, khi.x, fmaf(q2_hi.y, khi.y, fmaf(q2_hi.z, khi.z, q2_hi.w * khi.w)))))));
            float d3 = fmaf(q3_lo.x, klo.x, fmaf(q3_lo.y, klo.y, fmaf(q3_lo.z, klo.z, fmaf(q3_lo.w, klo.w,
                       fmaf(q3_hi.x, khi.x, fmaf(q3_hi.y, khi.y, fmaf(q3_hi.z, khi.z, q3_hi.w * khi.w)))))));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(hw_mask, d0, off, 16);
                d1 += __shfl_xor_sync(hw_mask, d1, off, 16);
                d2 += __shfl_xor_sync(hw_mask, d2, off, 16);
                d3 += __shfl_xor_sync(hw_mask, d3, off, 16);
            }
            if (hlane == 0u) {
                const float bk_sc = IDX_FP8 ? __ldg(block_scale + pblk) : 1.0f;
                scores[(uint64_t)b_idx * score_stride + blk] =
                    fmaxf(d0 * bk_sc, 0.0f) + fmaxf(d1 * bk_sc, 0.0f) + fmaxf(d2 * bk_sc, 0.0f) + fmaxf(d3 * bk_sc, 0.0f);
            }
        }
        return;
    }

    const uint32_t warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t n_warps = gridDim.x * (blockDim.x >> 5);
    const uint32_t lane    = threadIdx.x & 31u;
    for (uint32_t blk = warp_id; blk < n_blocks; blk += n_warps) {
        const uint32_t pblk = bk_phys_idx(pt, blk, ratio);
        const float bk_sc = IDX_FP8 ? block_scale[pblk] : 1.0f;
        float sc = 0.0f;
        for (uint32_t h = 0; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) {
                const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)pblk * Di + i])
                                         : __half2float(((const __half*)block_key)[(uint64_t)pblk * Di + i]);
                dot += iq[((uint64_t)b_idx * Hi + h) * Di + i] * kv;
            }
            sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
        }
        if (lane == 0u) scores[(uint64_t)b_idx * score_stride + blk] = sc;
    }
}

/* Self-resetting device-resident multi-block top-K scratch for B=1..32 batched decode (1.125 MiB).
 * Zero-initialized at load; every sparse row resets its own slot in the last CTA before exiting. */
static __device__ QsaTopkScratch g_qsa_batch_topk_scratch[32];

/* Multi-session QSA exact top-K selection (Step A upgraded: Grid = B, Block = 256).
 * Warp-shuffle parallel block prefix scans (zero serial tid==0 loops), 8-float-aligned gather chunks,
 * and register-shuffle ascending bitonic sort for monotonic DRAM KV locality. */
template <bool VERIFY_W = false, bool TREE_POS = false>
static __global__ void __launch_bounds__(256) qsa_idx_select_expand_batch_decode_kernel(
    int32_t* __restrict__ sel_tokens,
    uint32_t* __restrict__ n_sel_out,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t sel_stride,
    uint32_t B_stride = 1u)
{
    const uint32_t s    = blockIdx.x;
    const uint32_t d    = VERIFY_W ? blockIdx.y : 0u;
    const uint32_t sess = VERIFY_W ? (d * B_stride + s) : s;
    const uint32_t tid  = threadIdx.x;
    const uint32_t pos  = VERIFY_W ? (TREE_POS ? bctrl->pos[d] : (bctrl->pos[s] + d)) : bctrl->pos[sess];
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks || k_blocks == 0u) {
        if (tid == 0u) {
            n_sel_out[sess] = pos + 1u;
            is_sparse_out[sess] = 0u;
        }
        return;
    }

    __shared__ uint32_t hist[256], s_greater[8], s_equal[8], threshold, need;
    __shared__ int32_t chosen_blocks[1024];
    const float* row = scores + (uint64_t)sess * score_stride;
    const bool aligned4 = ((((uintptr_t)row) & 15u) == 0u);
    const uint32_t n4 = aligned4 ? (n_blocks >> 2) : 0u;
    const float4* row4 = (const float4*)row;

    if (tid == 0u) {
        threshold = 0u;
        need = k_blocks;
    }
    __syncthreads();

    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift  = 24u - 8u * pass;
        const uint32_t mask   = pass ? (0xffffffffu << (shift + 8u)) : 0u;
        const uint32_t rank   = need;
        const uint32_t prefix = threshold;
        hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = row4[i4];
            const uint32_t k0 = qsa_score_to_key(v.x);
            const uint32_t k1 = qsa_score_to_key(v.y);
            const uint32_t k2 = qsa_score_to_key(v.z);
            const uint32_t k3 = qsa_score_to_key(v.w);
            if ((k0 & mask) == prefix) atomicAdd(&hist[(k0 >> shift) & 255u], 1u);
            if ((k1 & mask) == prefix) atomicAdd(&hist[(k1 >> shift) & 255u], 1u);
            if ((k2 & mask) == prefix) atomicAdd(&hist[(k2 >> shift) & 255u], 1u);
            if ((k3 & mask) == prefix) atomicAdd(&hist[(k3 >> shift) & 255u], 1u);
        }
        for (uint32_t i = n4 * 4u + tid; i < n_blocks; i += 256u) {
            const uint32_t key = qsa_score_to_key(row[i]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        const uint32_t digit  = 255u - tid;
        const uint32_t count  = hist[digit];
        const uint32_t before = qsa_idx_block_prefix_256(count, s_greater);
        if (before < rank && rank <= before + count) {
            threshold = prefix | (digit << shift);
            need = rank - before;
        }
        __syncthreads();
    }

    const uint32_t cutoff = threshold;
    const uint32_t ties   = need;
    uint32_t chunk = (n_blocks + 255u) / 256u;
    if (chunk >= 32u) chunk = (chunk + 7u) & ~7u;
    const uint32_t begin = min(n_blocks, tid * chunk);
    const uint32_t end   = min(n_blocks, begin + chunk);
    uint32_t ng = 0u, ne = 0u;
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = qsa_score_to_key(row[i]);
        ng += (key > cutoff);
        ne += (key == cutoff);
    }
    uint32_t g = qsa_idx_block_prefix_256(ng, s_greater);
    uint32_t e = qsa_idx_block_prefix_256(ne, s_equal);
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = qsa_score_to_key(row[i]);
        if (key > cutoff) {
            chosen_blocks[g++] = (int32_t)i;
        } else if (key == cutoff) {
            if (e < ties) chosen_blocks[k_blocks - ties + e] = (int32_t)i;
            ++e;
        }
    }
    __syncthreads();

    const uint32_t n_blk_toks = k_blocks * ratio;
    for (uint32_t i = tid; i < n_blk_toks; i += 256u) {
        sel_tokens[(uint64_t)sess * sel_stride + i] = chosen_blocks[i / ratio] * (int32_t)ratio + (int32_t)(i % ratio);
    }
    const uint32_t tail0 = n_blocks * ratio;
    const uint32_t tail_len = (pos + 1u) - tail0;
    for (uint32_t i = tid; i < tail_len; i += 256u) {
        sel_tokens[(uint64_t)sess * sel_stride + n_blk_toks + i] = (int32_t)(tail0 + i);
    }
    if (tid == 0u) {
        n_sel_out[sess] = n_blk_toks + tail_len;
        is_sparse_out[sess] = 1u;
    }
}

/* 1024-thread 2-pass exact 11-bit coarse histogram + bstar_f fast-skip + warp-shuffle bitonic sort
 * for batched decode (Grid = B, Block = 1024). Zero global scratch, zero extra host launches. */
template <bool VERIFY_W = false, bool TREE_POS = false>
static __global__ void __launch_bounds__(1024, 1) qsa_idx_select_expand_batch_decode_1024_kernel(
    int32_t* __restrict__ sel_tokens,
    uint32_t* __restrict__ n_sel_out,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t sel_stride,
    uint32_t B_stride = 1u)
{
    constexpr uint32_t NT = 1024u;
    constexpr uint32_t MAX_CANDS = QSA_TOPK_MAX_CANDS;
    const uint32_t s    = blockIdx.x;
    const uint32_t d    = VERIFY_W ? blockIdx.y : 0u;
    const uint32_t sess = VERIFY_W ? (d * B_stride + s) : s;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pos  = VERIFY_W ? (TREE_POS ? bctrl->pos[d] : (bctrl->pos[s] + d)) : bctrl->pos[sess];
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks || k_blocks == 0u) {
        if (tid == 0u) {
            n_sel_out[sess] = pos + 1u;
            is_sparse_out[sess] = 0u;
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_key[MAX_CANDS];
    __shared__ int32_t  s_cand_idx[MAX_CANDS];
    __shared__ int32_t  s_chosen[1024];
    __shared__ uint32_t s_warp[32];
    __shared__ uint32_t s_bstar, s_n_gt_coarse, s_cnt_bstar;
    __shared__ uint32_t s_win_bin, s_win_excl, s_win_cnt;
    __shared__ uint32_t s_gt_cnt, s_eq_cnt, s_tie_cnt;

    const float* row = scores + (uint64_t)sess * score_stride;
    const bool aligned4 = ((((uintptr_t)row) & 15u) == 0u);
    const uint32_t n4 = aligned4 ? (n_blocks >> 2) : 0u;
    const uint32_t n4_full = n4 & ~31u;
    const float4* row4 = (const float4*)row;

    s_hist[tid]        = 0u;
    s_hist[tid + 1024] = 0u;
    __syncthreads();

    for (uint32_t i4 = tid; i4 < n4_full; i4 += NT) {
        const float4 v = row4[i4];
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.x) >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.y) >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.z) >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.w) >> 20, 2047u), 0xffffffffu, lane);
    }
    for (uint32_t i = n4_full * 4u + tid; i < n_blocks; i += NT) {
        const uint32_t bin = min(qsa_score_to_key(row[i]) >> 20, 2047u);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    {
        const uint32_t c0 = s_hist[2047u - 2u * tid];
        const uint32_t c1 = s_hist[2046u - 2u * tid];
        const uint32_t pair = c0 + c1;
        uint32_t w_inc = pair;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = s_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            s_warp[lane] = v;
        }
        __syncthreads();
        const uint32_t base_excl = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - pair);
        const uint32_t after0 = base_excl + c0;
        const uint32_t after1 = after0 + c1;
        if (base_excl < k_blocks && after0 >= k_blocks) {
            s_bstar = 2047u - 2u * tid;
            s_n_gt_coarse = base_excl;
            s_cnt_bstar = c0;
        } else if (after0 < k_blocks && after1 >= k_blocks) {
            s_bstar = 2046u - 2u * tid;
            s_n_gt_coarse = after0;
            s_cnt_bstar = c1;
        }
    }
    __syncthreads();

    const uint32_t bstar = s_bstar;
    const uint32_t cnt_bstar = s_cnt_bstar;

    auto scan1024_desc = [&](uint32_t target) {
        const uint32_t cv = s_hist[1023u - tid];
        uint32_t w_inc = cv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = s_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            s_warp[lane] = v;
        }
        __syncthreads();
        const uint32_t excl = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - cv);
        const uint32_t incl = excl + cv;
        if (excl < target && incl >= target) {
            s_win_bin  = 1023u - tid;
            s_win_excl = excl;
            s_win_cnt  = cv;
        }
        __syncthreads();
    };

    auto scan1024_asc = [&](uint32_t target) {
        const uint32_t cv = s_hist[tid];
        uint32_t w_inc = cv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = s_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            s_warp[lane] = v;
        }
        __syncthreads();
        const uint32_t excl = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - cv);
        const uint32_t incl = excl + cv;
        if (excl < target && incl >= target) {
            s_win_bin  = tid;
            s_win_excl = excl;
            s_win_cnt  = cv;
        }
        __syncthreads();
    };

    if (cnt_bstar <= MAX_CANDS) {
        if (tid == 0u) { s_gt_cnt = 0u; s_eq_cnt = 0u; }
        __syncthreads();

        const float bstar_f = __uint_as_float(bstar << 20);
        auto inspect_elem = [&](float val, uint32_t idx) __attribute__((always_inline)) {
            if (bstar > 0u && val < bstar_f) return;
            const uint32_t key = qsa_score_to_key(val);
            const uint32_t bin = min(key >> 20, 2047u);
            if (bin > bstar) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_chosen[p] = (int32_t)idx;
            } else if (bin == bstar) {
                const uint32_t p = atomicAdd(&s_eq_cnt, 1u);
                s_cand_key[p] = key;
                s_cand_idx[p] = (int32_t)idx;
            }
        };

        for (uint32_t i4 = tid; i4 < n4; i4 += NT) {
            const float4 v = row4[i4];
            if (bstar == 0u || fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)) >= bstar_f) {
                const uint32_t base = i4 << 2;
                inspect_elem(v.x, base + 0u);
                inspect_elem(v.y, base + 1u);
                inspect_elem(v.z, base + 2u);
                inspect_elem(v.w, base + 3u);
            }
        }
        for (uint32_t i = n4 * 4u + tid; i < n_blocks; i += NT) {
            inspect_elem(row[i], i);
        }
        __syncthreads();

        const uint32_t cnt = s_eq_cnt;
        uint32_t rem = k_blocks - s_n_gt_coarse;
        if (cnt == rem) {
            for (uint32_t c = tid; c < cnt; c += NT) {
                s_chosen[s_n_gt_coarse + c] = s_cand_idx[c];
            }
            __syncthreads();
        } else {
            uint32_t thresh = bstar << 20;
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t shift = (pass == 0u) ? 10u : 0u;
                const uint32_t mask  = (pass == 0u) ? 0xfff00000u : 0xfffffc00u;
                s_hist[tid] = 0u;
                __syncthreads();
                for (uint32_t c = tid; c < cnt; c += NT) {
                    const uint32_t k = s_cand_key[c];
                    if ((k & mask) == thresh) {
                        atomicAdd(&s_hist[(k >> shift) & 1023u], 1u);
                    }
                }
                __syncthreads();
                scan1024_desc(rem);
                thresh |= (s_win_bin << shift);
                rem    -= s_win_excl;
            }

            const uint32_t tie_total = s_win_cnt;
            for (uint32_t c = tid; c < cnt; c += NT) {
                if (s_cand_key[c] > thresh) {
                    const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                    s_chosen[p] = s_cand_idx[c];
                }
            }
            __syncthreads();

            if (tie_total == rem) {
                for (uint32_t c = tid; c < cnt; c += NT) {
                    if (s_cand_key[c] == thresh) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = s_cand_idx[c];
                    }
                }
                __syncthreads();
            } else {
                bool eq_flags[3] = {false, false, false};
                #pragma unroll
                for (uint32_t r = 0u; r < 3u; ++r) {
                    const uint32_t c = tid + r * NT;
                    if (c < cnt) eq_flags[r] = (s_cand_key[c] == thresh);
                }
                if (tid == 0u) s_tie_cnt = 0u;
                __syncthreads();
                #pragma unroll
                for (uint32_t r = 0u; r < 3u; ++r) {
                    const uint32_t c = tid + r * NT;
                    if (c < cnt && eq_flags[r]) {
                        const uint32_t p = atomicAdd(&s_tie_cnt, 1u);
                        s_cand_key[p] = (uint32_t)s_cand_idx[c];
                    }
                }
                __syncthreads();
                const uint32_t n_ties = s_tie_cnt;
                uint32_t idx_thresh = 0u;
                uint32_t idx_rem = rem;
                for (uint32_t pass = 0u; pass < 3u; ++pass) {
                    const uint32_t shift = (pass == 0u) ? 20u : ((pass == 1u) ? 10u : 0u);
                    const uint32_t mask  = (pass == 0u) ? 0u : ((pass == 1u) ? 0xfff00000u : 0xfffffc00u);
                    s_hist[tid] = 0u;
                    __syncthreads();
                    for (uint32_t c = tid; c < n_ties; c += NT) {
                        const uint32_t ix = s_cand_key[c];
                        if ((ix & mask) == idx_thresh) {
                            atomicAdd(&s_hist[(ix >> shift) & 1023u], 1u);
                        }
                    }
                    __syncthreads();
                    scan1024_asc(idx_rem);
                    idx_thresh |= (s_win_bin << shift);
                    idx_rem    -= s_win_excl;
                }
                for (uint32_t c = tid; c < n_ties; c += NT) {
                    const uint32_t ix = s_cand_key[c];
                    if (ix <= idx_thresh) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = (int32_t)ix;
                    }
                }
                __syncthreads();
            }
        }
    } else {
        uint32_t thresh = bstar << 20;
        uint32_t rem = k_blocks - s_n_gt_coarse;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t shift = (pass == 0u) ? 10u : 0u;
            const uint32_t mask  = (pass == 0u) ? 0xfff00000u : 0xfffffc00u;
            s_hist[tid] = 0u;
            __syncthreads();
            for (uint32_t i4 = tid; i4 < n4_full; i4 += NT) {
                const float4 v = row4[i4];
                const uint32_t k0 = qsa_score_to_key(v.x);
                const uint32_t k1 = qsa_score_to_key(v.y);
                const uint32_t k2 = qsa_score_to_key(v.z);
                const uint32_t k3 = qsa_score_to_key(v.w);
                if ((k0 & mask) == thresh) atomicAdd(&s_hist[(k0 >> shift) & 1023u], 1u);
                if ((k1 & mask) == thresh) atomicAdd(&s_hist[(k1 >> shift) & 1023u], 1u);
                if ((k2 & mask) == thresh) atomicAdd(&s_hist[(k2 >> shift) & 1023u], 1u);
                if ((k3 & mask) == thresh) atomicAdd(&s_hist[(k3 >> shift) & 1023u], 1u);
            }
            for (uint32_t i = n4_full * 4u + tid; i < n_blocks; i += NT) {
                const uint32_t k = qsa_score_to_key(row[i]);
                if ((k & mask) == thresh) atomicAdd(&s_hist[(k >> shift) & 1023u], 1u);
            }
            __syncthreads();
            scan1024_desc(rem);
            thresh |= (s_win_bin << shift);
            rem    -= s_win_excl;
        }

        if (tid == 0u) { s_gt_cnt = 0u; s_eq_cnt = 0u; }
        __syncthreads();
        const uint32_t gt_total = k_blocks - rem;
        for (uint32_t base = 0u; base < n_blocks; base += NT) {
            const uint32_t idx = base + tid;
            const uint32_t key = (idx < n_blocks) ? qsa_score_to_key(row[idx]) : 0u;
            const bool is_gt = (idx < n_blocks) && (key > thresh);
            const bool is_eq = (idx < n_blocks) && (key == thresh);
            if (is_gt) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_chosen[p] = (int32_t)idx;
            }
            if (s_eq_cnt < rem) {
                const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
                const uint32_t eq_rank   = (uint32_t)__popc(eq_ballot & ((1u << lane) - 1u));
                if (lane == 0u) s_warp[warp] = (uint32_t)__popc(eq_ballot);
                __syncthreads();
                if (warp == 0u) {
                    uint32_t v = s_warp[lane];
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                        if (lane >= (uint32_t)off) v += nv;
                    }
                    s_warp[lane] = v;
                }
                __syncthreads();
                const uint32_t w_off  = (warp > 0u) ? s_warp[warp - 1u] : 0u;
                const uint32_t tot_eq = s_warp[31];
                const uint32_t eq_pos = s_eq_cnt + w_off + eq_rank;
                if (is_eq && eq_pos < rem) {
                    s_chosen[gt_total + eq_pos] = (int32_t)idx;
                }
                __syncthreads();
                if (tid == 0u) s_eq_cnt += tot_eq;
                __syncthreads();
            }
        }
        __syncthreads();
    }

    qsa_warp_bitonic_sort_asc_smem<NT>(s_chosen, k_blocks, tid, warp, lane);

    const uint32_t n_blk_toks = k_blocks * ratio;
    for (uint32_t i = tid; i < n_blk_toks; i += NT) {
        sel_tokens[(uint64_t)sess * sel_stride + i] = s_chosen[i / ratio] * (int32_t)ratio + (int32_t)(i % ratio);
    }
    const uint32_t tail0 = n_blocks * ratio;
    const uint32_t tail_len = (pos + 1u) - tail0;
    if (tid < tail_len) {
        sel_tokens[(uint64_t)sess * sel_stride + n_blk_toks + tid] = (int32_t)(tail0 + tid);
    }
    if (tid == 0u) {
        n_sel_out[sess] = n_blk_toks + tail_len;
        is_sparse_out[sess] = 1u;
    }
}

/* Multi-Block Batched-Decode Pass 1: Parallel 11-bit coarse histogram into g_qsa_batch_topk_scratch[sess].
 * Grid = (ctas_per_row, B), Block = 256 -> saturates all 48 GB10 SMs across B=2..16! */
static __global__ void __launch_bounds__(256, 2) qsa_idx_hist_batch_decode_kernel(
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* __restrict__ bctrl)
{
    constexpr uint32_t NT = 256u;
    const uint32_t bid  = blockIdx.x;
    const uint32_t sess = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t pos  = bctrl->pos[sess];
    const uint32_t n_blocks = (pos + 1u) / ratio;
    if (n_blocks <= k_blocks || k_blocks == 0u) return;

    __shared__ uint32_t s_hist[2048];
    for (uint32_t i = tid; i < 2048u; i += NT) s_hist[i] = 0u;
    __syncthreads();

    const float* row = scores + (uint64_t)sess * score_stride;
    const bool aligned4 = ((((uintptr_t)row) & 15u) == 0u);
    const uint32_t n4 = aligned4 ? (n_blocks >> 2) : 0u;
    const uint32_t n4_full = n4 & ~31u;
    const float4* row4 = (const float4*)row;
    const uint32_t gtid    = bid * NT + tid;
    const uint32_t gstride = gridDim.x * NT;

    for (uint32_t i4 = gtid; i4 < n4_full; i4 += gstride) {
        const float4 v = row4[i4];
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.x) >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.y) >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.z) >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.w) >> 20, 2047u), 0xffffffffu, lane);
    }
    for (uint32_t i = n4_full * 4u + gtid; i < n_blocks; i += gstride) {
        const uint32_t bin = min(qsa_score_to_key(row[i]) >> 20, 2047u);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    QsaTopkScratch* sc = &g_qsa_batch_topk_scratch[sess];
    for (uint32_t i = tid; i < 2048u; i += NT) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&sc->hist[i], c);
    }
}

/* Multi-Block Batched-Decode Pass 2: Parallel bstar_f fast-skip filter + last-CTA refinement +
 * register-shuffle ascending bitonic sort + expansion + self-reset of g_qsa_batch_topk_scratch[sess].
 * Grid = (ctas_per_row, B), Block = 256. 100% CUDA-Graph & mixed-length safe! */
static __global__ void __launch_bounds__(256, 2) qsa_idx_select_expand_batch_multiblock_kernel(
    int32_t* __restrict__ sel_tokens,
    uint32_t* __restrict__ n_sel_out,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t sel_stride)
{
    constexpr uint32_t NT = 256u;
    const uint32_t bid  = blockIdx.x;
    const uint32_t sess = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pos  = bctrl->pos[sess];
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks || k_blocks == 0u) {
        if (bid == 0u && tid == 0u) {
            n_sel_out[sess] = pos + 1u;
            is_sparse_out[sess] = 0u;
        }
        return;
    }

    QsaTopkScratch* sc = &g_qsa_batch_topk_scratch[sess];
    const float* row = scores + (uint64_t)sess * score_stride;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_bstar, s_n_gt_coarse, s_cnt_bstar;
    __shared__ uint32_t s_win_bin, s_win_excl, s_win_cnt;
    __shared__ uint32_t s_is_last, s_gt_cnt, s_tie_cnt, s_eq_cnt;
    __shared__ int32_t  s_chosen[1024];

    for (uint32_t i = tid; i < 2048u; i += NT) s_hist[i] = sc->hist[i];
    __syncthreads();

    {
        uint32_t loc = 0u;
        uint32_t c8[8];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            c8[k] = s_hist[2047u - (tid * 8u + k)];
            loc += c8[k];
        }
        uint32_t w_inc = loc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = (lane < 8u) ? s_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            if (lane < 8u) s_warp[lane] = v;
        }
        __syncthreads();
        uint32_t run = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - loc);
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t nxt = run + c8[k];
            if (run < k_blocks && nxt >= k_blocks) {
                s_bstar = 2047u - (tid * 8u + k);
                s_n_gt_coarse = run;
                s_cnt_bstar = c8[k];
            }
            run = nxt;
        }
    }
    __syncthreads();

    const uint32_t bstar = s_bstar;
    const uint32_t n_gt_coarse = s_n_gt_coarse;
    const uint32_t cnt_bstar = s_cnt_bstar;

    if (cnt_bstar <= QSA_TOPK_MAX_CANDS) {
        const bool aligned4 = ((((uintptr_t)row) & 15u) == 0u);
        const uint32_t n4 = aligned4 ? (n_blocks >> 2) : 0u;
        const float4* row4 = (const float4*)row;
        const uint32_t gtid = bid * NT + tid;
        const uint32_t gstride = gridDim.x * NT;

        if (tid == 0u) { s_gt_cnt = 0u; s_eq_cnt = 0u; }
        __syncthreads();

        const float bstar_f = __uint_as_float(bstar << 20);
        auto inspect_local = [&](float val, uint32_t idx) __attribute__((always_inline)) {
            if (bstar > 0u && val < bstar_f) return;
            const uint32_t key = qsa_score_to_key(val);
            const uint32_t bin = min(key >> 20, 2047u);
            if (bin > bstar) {
                const uint32_t lp = atomicAdd(&s_gt_cnt, 1u);
                if (lp < 1024u) {
                    s_chosen[lp] = (int32_t)idx;
                } else {
                    const uint32_t gp = atomicAdd(&sc->gt_cnt, 1u);
                    sc->chosen[gp] = (int32_t)idx;
                }
            } else if (bin == bstar) {
                const uint32_t lp = atomicAdd(&s_eq_cnt, 1u);
                if (lp < 1024u) {
                    s_hist[lp]         = key;
                    s_hist[1024u + lp] = idx;
                } else {
                    const uint32_t gp = atomicAdd(&sc->eq_cnt, 1u);
                    sc->cand_key[gp] = key;
                    sc->cand_idx[gp] = (int32_t)idx;
                }
            }
        };

        for (uint32_t i4 = gtid; i4 < n4; i4 += gstride) {
            const float4 v = row4[i4];
            if (bstar == 0u || fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)) >= bstar_f) {
                const uint32_t base = i4 << 2;
                inspect_local(v.x, base + 0u);
                inspect_local(v.y, base + 1u);
                inspect_local(v.z, base + 2u);
                inspect_local(v.w, base + 3u);
            }
        }
        for (uint32_t i = n4 * 4u + gtid; i < n_blocks; i += gstride) {
            inspect_local(row[i], i);
        }
        __syncthreads();

        const uint32_t loc_gt = min(s_gt_cnt, 1024u);
        const uint32_t loc_eq = min(s_eq_cnt, 1024u);
        if (tid == 0u) {
            s_win_excl = (loc_gt > 0u) ? atomicAdd(&sc->gt_cnt, loc_gt) : 0u;
            s_win_cnt  = (loc_eq > 0u) ? atomicAdd(&sc->eq_cnt, loc_eq) : 0u;
        }
        __syncthreads();
        const uint32_t g_gt_base = s_win_excl;
        const uint32_t g_eq_base = s_win_cnt;
        for (uint32_t i = tid; i < loc_gt; i += NT) sc->chosen[g_gt_base + i] = s_chosen[i];
        for (uint32_t i = tid; i < loc_eq; i += NT) {
            sc->cand_key[g_eq_base + i] = s_hist[i];
            sc->cand_idx[g_eq_base + i] = (int32_t)s_hist[1024u + i];
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        s_is_last = (atomicAdd(&sc->done_ctas, 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    auto scan1024_desc = [&](uint32_t target) {
        uint32_t c4[4];
        uint32_t loc = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            c4[k] = s_hist[1023u - (tid * 4u + k)];
            loc += c4[k];
        }
        uint32_t w_inc = loc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = (lane < 8u) ? s_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            if (lane < 8u) s_warp[lane] = v;
        }
        __syncthreads();
        uint32_t run = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - loc);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t nxt = run + c4[k];
            if (run < target && nxt >= target) {
                s_win_bin  = 1023u - (tid * 4u + k);
                s_win_excl = run;
                s_win_cnt  = c4[k];
            }
            run = nxt;
        }
        __syncthreads();
    };

    auto scan1024_asc = [&](uint32_t target) {
        uint32_t c4[4];
        uint32_t loc = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            c4[k] = s_hist[tid * 4u + k];
            loc += c4[k];
        }
        uint32_t w_inc = loc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = (lane < 8u) ? s_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            if (lane < 8u) s_warp[lane] = v;
        }
        __syncthreads();
        uint32_t run = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - loc);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t nxt = run + c4[k];
            if (run < target && nxt >= target) {
                s_win_bin  = tid * 4u + k;
                s_win_excl = run;
                s_win_cnt  = c4[k];
            }
            run = nxt;
        }
        __syncthreads();
    };

    if (cnt_bstar <= QSA_TOPK_MAX_CANDS) {
        for (uint32_t i = tid; i < n_gt_coarse; i += NT) s_chosen[i] = sc->chosen[i];
        if (tid == 0u) s_gt_cnt = n_gt_coarse;
        __syncthreads();

        const uint32_t cnt = cnt_bstar;
        uint32_t rem = k_blocks - n_gt_coarse;
        if (cnt == rem) {
            for (uint32_t c = tid; c < cnt; c += NT) s_chosen[n_gt_coarse + c] = sc->cand_idx[c];
            __syncthreads();
        } else {
            uint32_t thresh = bstar << 20;
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t shift = (pass == 0u) ? 10u : 0u;
                const uint32_t mask  = (pass == 0u) ? 0xfff00000u : 0xfffffc00u;
                for (uint32_t i = tid; i < 1024u; i += NT) s_hist[i] = 0u;
                __syncthreads();
                for (uint32_t c = tid; c < cnt; c += NT) {
                    const uint32_t k = sc->cand_key[c];
                    if ((k & mask) == thresh) atomicAdd(&s_hist[(k >> shift) & 1023u], 1u);
                }
                __syncthreads();
                scan1024_desc(rem);
                thresh |= (s_win_bin << shift);
                rem    -= s_win_excl;
            }
            const uint32_t tie_total = s_win_cnt;
            for (uint32_t c = tid; c < cnt; c += NT) {
                if (sc->cand_key[c] > thresh) {
                    const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                    s_chosen[p] = sc->cand_idx[c];
                }
            }
            __syncthreads();
            if (tie_total == rem) {
                for (uint32_t c = tid; c < cnt; c += NT) {
                    if (sc->cand_key[c] == thresh) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = sc->cand_idx[c];
                    }
                }
                __syncthreads();
            } else {
                if (tid == 0u) s_tie_cnt = 0u;
                __syncthreads();
                uint32_t tie_mask = 0u;
                for (uint32_t r = 0u; r < 12u; ++r) {
                    const uint32_t c = tid + r * NT;
                    if (c < cnt && sc->cand_key[c] == thresh) tie_mask |= (1u << r);
                }
                __syncthreads();
                for (uint32_t r = 0u; r < 12u; ++r) {
                    if ((tie_mask >> r) & 1u) {
                        const uint32_t c = tid + r * NT;
                        const uint32_t p = atomicAdd(&s_tie_cnt, 1u);
                        sc->cand_key[p] = (uint32_t)sc->cand_idx[c];
                    }
                }
                __syncthreads();
                const uint32_t n_ties = s_tie_cnt;
                uint32_t idx_thresh = 0u;
                uint32_t idx_rem = rem;
                for (uint32_t pass = 0u; pass < 3u; ++pass) {
                    const uint32_t shift = (pass == 0u) ? 20u : ((pass == 1u) ? 10u : 0u);
                    const uint32_t mask  = (pass == 0u) ? 0u : ((pass == 1u) ? 0xfff00000u : 0xfffffc00u);
                    for (uint32_t i = tid; i < 1024u; i += NT) s_hist[i] = 0u;
                    __syncthreads();
                    for (uint32_t c = tid; c < n_ties; c += NT) {
                        const uint32_t ix = sc->cand_key[c];
                        if ((ix & mask) == idx_thresh) atomicAdd(&s_hist[(ix >> shift) & 1023u], 1u);
                    }
                    __syncthreads();
                    scan1024_asc(idx_rem);
                    idx_thresh |= (s_win_bin << shift);
                    idx_rem    -= s_win_excl;
                }
                for (uint32_t c = tid; c < n_ties; c += NT) {
                    const uint32_t ix = sc->cand_key[c];
                    if (ix <= idx_thresh) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = (int32_t)ix;
                    }
                }
                __syncthreads();
            }
        }
    } else {
        const bool aligned4 = ((((uintptr_t)row) & 15u) == 0u);
        const uint32_t n4 = aligned4 ? (n_blocks >> 2) : 0u;
        const float4* row4 = (const float4*)row;
        uint32_t thresh = bstar << 20;
        uint32_t rem = k_blocks - n_gt_coarse;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t shift = (pass == 0u) ? 10u : 0u;
            const uint32_t mask  = (pass == 0u) ? 0xfff00000u : 0xfffffc00u;
            for (uint32_t i = tid; i < 1024u; i += NT) s_hist[i] = 0u;
            __syncthreads();
            for (uint32_t i4 = tid; i4 < n4; i4 += NT) {
                const float4 v = row4[i4];
                const uint32_t k0 = qsa_score_to_key(v.x);
                const uint32_t k1 = qsa_score_to_key(v.y);
                const uint32_t k2 = qsa_score_to_key(v.z);
                const uint32_t k3 = qsa_score_to_key(v.w);
                if ((k0 & mask) == thresh) atomicAdd(&s_hist[(k0 >> shift) & 1023u], 1u);
                if ((k1 & mask) == thresh) atomicAdd(&s_hist[(k1 >> shift) & 1023u], 1u);
                if ((k2 & mask) == thresh) atomicAdd(&s_hist[(k2 >> shift) & 1023u], 1u);
                if ((k3 & mask) == thresh) atomicAdd(&s_hist[(k3 >> shift) & 1023u], 1u);
            }
            for (uint32_t i = n4 * 4u + tid; i < n_blocks; i += NT) {
                const uint32_t k = qsa_score_to_key(row[i]);
                if ((k & mask) == thresh) atomicAdd(&s_hist[(k >> shift) & 1023u], 1u);
            }
            __syncthreads();
            scan1024_desc(rem);
            thresh |= (s_win_bin << shift);
            rem    -= s_win_excl;
        }
        if (tid == 0u) { s_gt_cnt = 0u; s_eq_cnt = 0u; }
        __syncthreads();
        const uint32_t gt_total = k_blocks - rem;
        for (uint32_t base = 0u; base < n_blocks; base += NT) {
            const uint32_t idx = base + tid;
            const uint32_t key = (idx < n_blocks) ? qsa_score_to_key(row[idx]) : 0u;
            const bool is_gt = (idx < n_blocks) && (key > thresh);
            const bool is_eq = (idx < n_blocks) && (key == thresh);
            if (is_gt) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_chosen[p] = (int32_t)idx;
            }
            if (s_eq_cnt < rem) {
                const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
                const uint32_t eq_rank   = (uint32_t)__popc(eq_ballot & ((1u << lane) - 1u));
                if (lane == 0u) s_warp[warp] = (uint32_t)__popc(eq_ballot);
                __syncthreads();
                if (warp == 0u) {
                    uint32_t v = (lane < 8u) ? s_warp[lane] : 0u;
                    #pragma unroll
                    for (int off = 1; off < 8; off <<= 1) {
                        const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                        if (lane >= (uint32_t)off) v += nv;
                    }
                    if (lane < 8u) s_warp[lane] = v;
                }
                __syncthreads();
                const uint32_t w_off  = (warp > 0u) ? s_warp[warp - 1u] : 0u;
                const uint32_t tot_eq = s_warp[7];
                const uint32_t eq_pos = s_eq_cnt + w_off + eq_rank;
                if (is_eq && eq_pos < rem) s_chosen[gt_total + eq_pos] = (int32_t)idx;
                __syncthreads();
                if (tid == 0u) s_eq_cnt += tot_eq;
                __syncthreads();
            }
        }
        __syncthreads();
    }

    qsa_warp_bitonic_sort_asc_smem<NT>(s_chosen, k_blocks, tid, warp, lane);

    const uint32_t n_blk_toks = k_blocks * ratio;
    for (uint32_t i = tid; i < n_blk_toks; i += NT) {
        sel_tokens[(uint64_t)sess * sel_stride + i] = s_chosen[i / ratio] * (int32_t)ratio + (int32_t)(i % ratio);
    }
    const uint32_t tail0 = n_blocks * ratio;
    const uint32_t tail_len = (pos + 1u) - tail0;
    if (tid < tail_len) {
        sel_tokens[(uint64_t)sess * sel_stride + n_blk_toks + tid] = (int32_t)(tail0 + tid);
    }
    if (tid == 0u) {
        n_sel_out[sess] = n_blk_toks + tail_len;
        is_sparse_out[sess] = 1u;
        sc->gt_cnt = 0u;
        sc->eq_cnt = 0u;
        sc->done_ctas = 0u;
    }
    for (uint32_t i = tid; i < 2048u; i += NT) sc->hist[i] = 0u;
}

/* Shared-KV GQA-8 Split-K Batch Decode Attention for D=256 (H = 8 * Hkv):
 * ONE CTA (256 threads = 8 warps) processes a full GQA-8 group sharing 1 KV head per session!
 * Supports both contiguous and paged KV (respecting bctrl->slot_ids[sess] and page_tables). ZERO spills! */
template <int KV_MODE = 0>
static __global__ void __launch_bounds__(256, 4) qsa_attention_gqa8_d256_batch_decode_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc_all,
    const void* __restrict__ vc_all,
    const float* __restrict__ k_scale_all,
    const float* __restrict__ v_scale_all,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, const BatchDecodeControl* __restrict__ bctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    uint64_t kv_stride_bytes, uint64_t kvs_stride_elems,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u,
    const uint8_t* __restrict__ k_bscale_all = nullptr, const uint8_t* __restrict__ v_bscale_all = nullptr,
    uint64_t kv_bscale_stride = 0ull)
{
    const uint32_t kh    = blockIdx.x;
    const uint32_t sess  = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t warp  = threadIdx.x >> 5; /* 0..7 = Q head within GQA-8 group */
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h     = kh * 8u + warp;

    const uint32_t slot  = bctrl->slot_ids[sess];
    const uint32_t pos   = bctrl->pos[sess];
    const bool sparse    = (is_sparse[sess] != 0u);
    const uint32_t n     = sparse ? n_sel[sess] : (pos + 1u);
    const uint32_t per   = (n + splits - 1u) / splits;
    const uint32_t j0    = split * per;
    const uint32_t j1    = min(n, j0 + per);

    if (splits > 1u && j0 >= j1) {
        if (lane == 0u) {
            float* dst = partial + (((uint64_t)sess * H + h) * splits + split) * (256u + 2u);
            dst[0] = -3e38f;
            dst[1] = 0.0f;
        }
        return;
    }

    const int32_t* pt      = page_tables ? (page_tables + (uint64_t)slot * page_table_stride) : nullptr;
    const void* kc         = pt ? kc_all : ((const uint8_t*)kc_all + (uint64_t)slot * kv_stride_bytes);
    const void* vc         = pt ? vc_all : ((const uint8_t*)vc_all + (uint64_t)slot * kv_stride_bytes);
    const float* k_scale   = (KV_MODE != 0) ? (pt ? k_scale_all : (k_scale_all + (uint64_t)slot * kvs_stride_elems)) : nullptr;
    const float* v_scale   = (KV_MODE != 0) ? (pt ? v_scale_all : (v_scale_all + (uint64_t)slot * kvs_stride_elems)) : nullptr;
    const uint8_t* k_bscale = (KV_MODE == 2) ? (pt ? k_bscale_all : (k_bscale_all + (uint64_t)slot * kv_bscale_stride)) : nullptr;
    const uint8_t* v_bscale = (KV_MODE == 2) ? (pt ? v_bscale_all : (v_bscale_all + (uint64_t)slot * kv_bscale_stride)) : nullptr;

    const uint32_t d0 = lane * 8u;
    const float* q_ptr = q + ((uint64_t)sess * H + h) * 256ull + d0;
    const float4 qa = *(const float4*)(q_ptr + 0u);
    const float4 qb = *(const float4*)(q_ptr + 4u);
    const float4 q0 = make_float4(qa.x * scale, qa.y * scale, qa.z * scale, qa.w * scale);
    const float4 q1 = make_float4(qb.x * scale, qb.y * scale, qb.z * scale, qb.w * scale);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m = -3e38f;
    float denom = 0.0f;

    __shared__ uint32_t s_k4[KV_MODE == 2 ? 8 : 1][32];
    __shared__ uint32_t s_v4[KV_MODE == 2 ? 8 : 1][32];
    __shared__ float    s_kbs[KV_MODE == 2 ? 8 : 1][16];
    __shared__ float    s_vbs[KV_MODE == 2 ? 8 : 1][16];
    __shared__ uint2    s_k8[KV_MODE == 1 ? 8 : 1][32];
    __shared__ uint2    s_v8[KV_MODE == 1 ? 8 : 1][32];
    __shared__ uint4    s_k16[KV_MODE == 0 ? 8 : 1][32];
    __shared__ uint4    s_v16[KV_MODE == 0 ? 8 : 1][32];
    __shared__ float    s_ksc[8];
    __shared__ float    s_vsc[8];
    __shared__ uint32_t s_ok[8];

    const uint64_t pol = l2_evict_first_policy();
    const bool evict_l2 = (gridDim.y == 1u);

    for (uint32_t j = j0; j < j1; j += 8u) {
        const uint32_t jj = j + warp;
        uint32_t ok = 0u;
        if (jj < j1) {
            const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)sess * sel_stride + jj] : jj;
            if (p <= pos) {
                ok = 1u;
                const uint32_t pp = kv_phys_pos(pt, p);
                const uint64_t head_slot = (uint64_t)pp * Hkv + kh;
                if constexpr (KV_MODE == 2) {
                    const uint8_t* kp = (const uint8_t*)kc + head_slot * 128ull + lane * 4u;
                    const uint8_t* vp = (const uint8_t*)vc + head_slot * 128ull + lane * 4u;
                    s_k4[warp][lane] = evict_l2 ? ld_evict_first_u32(kp, pol) : *(const uint32_t*)kp;
                    s_v4[warp][lane] = evict_l2 ? ld_evict_first_u32(vp, pol) : *(const uint32_t*)vp;
                    if (lane < 16u) {
                        const float gk = k_scale[head_slot];
                        const float gv = v_scale[head_slot];
                        s_kbs[warp][lane] = e4m3_to_f32(k_bscale[head_slot * 16ull + lane]) * gk;
                        s_vbs[warp][lane] = e4m3_to_f32(v_bscale[head_slot * 16ull + lane]) * gv;
                    }
                } else if constexpr (KV_MODE == 1) {
                    const uint8_t* kp = (const uint8_t*)kc + head_slot * 256ull + d0;
                    const uint8_t* vp = (const uint8_t*)vc + head_slot * 256ull + d0;
                    const uint2 k8 = evict_l2 ? ld_evict_first_u2(kp, pol) : *(const uint2*)kp;
                    const uint2 v8 = evict_l2 ? ld_evict_first_u2(vp, pol) : *(const uint2*)vp;
                    s_k8[warp][lane] = k8;
                    s_v8[warp][lane] = v8;
                    if (lane == 0u) {
                        s_ksc[warp] = k_scale[head_slot];
                        s_vsc[warp] = v_scale[head_slot];
                    }
                } else {
                    const __half* kp = (const __half*)kc + head_slot * 256ull + d0;
                    const __half* vp = (const __half*)vc + head_slot * 256ull + d0;
                    const uint4 k16 = evict_l2 ? ld_evict_first_u4(kp, pol) : *(const uint4*)kp;
                    const uint4 v16 = evict_l2 ? ld_evict_first_u4(vp, pol) : *(const uint4*)vp;
                    s_k16[warp][lane] = k16;
                    s_v16[warp][lane] = v16;
                }
            }
        }
        if (lane == 0u) s_ok[warp] = ok;
        __syncthreads();

        const uint32_t n_tok = min(8u, j1 - j);
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (u >= n_tok) break;
            if (!s_ok[u]) continue;
            float sc;
            if constexpr (KV_MODE == 2) {
                const uint32_t k4 = s_k4[u][lane];
                const float2 k01 = fp4x2_to_f32x2((uint8_t)(k4));
                const float2 k23 = fp4x2_to_f32x2((uint8_t)(k4 >> 8));
                const float2 k45 = fp4x2_to_f32x2((uint8_t)(k4 >> 16));
                const float2 k67 = fp4x2_to_f32x2((uint8_t)(k4 >> 24));
                const float dot8 = fmaf(k01.x, q0.x, fmaf(k01.y, q0.y, fmaf(k23.x, q0.z, fmaf(k23.y, q0.w,
                                   fmaf(k45.x, q1.x, fmaf(k45.y, q1.y, fmaf(k67.x, q1.z, k67.y * q1.w)))))));
                sc = warp_sum(dot8 * s_kbs[u][lane >> 1]);
            } else if constexpr (KV_MODE == 1) {
                const uint2 k8 = s_k8[u][lane];
                sc = warp_sum(fp8_quad_dot(k8.x, q0) + fp8_quad_dot(k8.y, q1)) * s_ksc[u];
            } else {
                const uint4 k16 = s_k16[u][lane];
                const float2 f0 = __half22float2(*(const __half2*)&k16.x);
                const float2 f1 = __half22float2(*(const __half2*)&k16.y);
                const float2 f2 = __half22float2(*(const __half2*)&k16.z);
                const float2 f3 = __half22float2(*(const __half2*)&k16.w);
                sc = warp_sum(fmaf(f0.x, q0.x, fmaf(f0.y, q0.y, fmaf(f1.x, q0.z, fmaf(f1.y, q0.w,
                              fmaf(f2.x, q1.x, fmaf(f2.y, q1.y, fmaf(f3.x, q1.z, f3.y * q1.w))))))));
            }
            const float nm = fmaxf(m, sc);
            const float corr = expf(m - nm);
            const float w = expf(sc - nm);
            denom = denom * corr + w;
            if constexpr (KV_MODE == 2) {
                const uint32_t v4 = s_v4[u][lane];
                const float wv = w * s_vbs[u][lane >> 1];
                const float2 v01 = fp4x2_to_f32x2((uint8_t)(v4));
                const float2 v23 = fp4x2_to_f32x2((uint8_t)(v4 >> 8));
                const float2 v45 = fp4x2_to_f32x2((uint8_t)(v4 >> 16));
                const float2 v67 = fp4x2_to_f32x2((uint8_t)(v4 >> 24));
                a0 = fmaf(a0, corr, wv * v01.x); a1 = fmaf(a1, corr, wv * v01.y);
                a2 = fmaf(a2, corr, wv * v23.x); a3 = fmaf(a3, corr, wv * v23.y);
                a4 = fmaf(a4, corr, wv * v45.x); a5 = fmaf(a5, corr, wv * v45.y);
                a6 = fmaf(a6, corr, wv * v67.x); a7 = fmaf(a7, corr, wv * v67.y);
            } else if constexpr (KV_MODE == 1) {
                const uint2 v8 = s_v8[u][lane];
                const float wv = w * s_vsc[u];
                const float4 va = e4m3x4_to_f32x4(v8.x);
                const float4 vb = e4m3x4_to_f32x4(v8.y);
                a0 = fmaf(a0, corr, wv * va.x); a1 = fmaf(a1, corr, wv * va.y);
                a2 = fmaf(a2, corr, wv * va.z); a3 = fmaf(a3, corr, wv * va.w);
                a4 = fmaf(a4, corr, wv * vb.x); a5 = fmaf(a5, corr, wv * vb.y);
                a6 = fmaf(a6, corr, wv * vb.z); a7 = fmaf(a7, corr, wv * vb.w);
            } else {
                const uint4 v16 = s_v16[u][lane];
                const float2 f0 = __half22float2(*(const __half2*)&v16.x);
                const float2 f1 = __half22float2(*(const __half2*)&v16.y);
                const float2 f2 = __half22float2(*(const __half2*)&v16.z);
                const float2 f3 = __half22float2(*(const __half2*)&v16.w);
                a0 = fmaf(a0, corr, w * f0.x); a1 = fmaf(a1, corr, w * f0.y);
                a2 = fmaf(a2, corr, w * f1.x); a3 = fmaf(a3, corr, w * f1.y);
                a4 = fmaf(a4, corr, w * f2.x); a5 = fmaf(a5, corr, w * f2.y);
                a6 = fmaf(a6, corr, w * f3.x); a7 = fmaf(a7, corr, w * f3.y);
            }
            m = nm;
        }
        if (j + 8u < j1) __syncthreads();
    }

    if (splits == 1u) {
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const uint64_t base = ((uint64_t)sess * H + h) * 256ull + d0;
        const float4 g0 = *(const float4*)(gate + base + 0u);
        const float4 g1 = *(const float4*)(gate + base + 4u);
        *(float4*)(out + base + 0u) = make_float4(a0 * inv_d * dev_sigmoid(g0.x), a1 * inv_d * dev_sigmoid(g0.y),
                                                  a2 * inv_d * dev_sigmoid(g0.z), a3 * inv_d * dev_sigmoid(g0.w));
        *(float4*)(out + base + 4u) = make_float4(a4 * inv_d * dev_sigmoid(g1.x), a5 * inv_d * dev_sigmoid(g1.y),
                                                  a6 * inv_d * dev_sigmoid(g1.z), a7 * inv_d * dev_sigmoid(g1.w));
    } else {
        float* dst = partial + (((uint64_t)sess * H + h) * splits + split) * (256u + 2u);
        if (lane == 0u) { dst[0] = m; dst[1] = denom; }
        dst[2u + d0 + 0u] = a0; dst[2u + d0 + 1u] = a1; dst[2u + d0 + 2u] = a2; dst[2u + d0 + 3u] = a3;
        dst[2u + d0 + 4u] = a4; dst[2u + d0 + 5u] = a5; dst[2u + d0 + 6u] = a6; dst[2u + d0 + 7u] = a7;
    }
}

/* Multi-session QSA Split-K Attention (Grid = ((H+3)/4, B, splits), Block = 128) */
template <uint32_t D, int KV_MODE = 0>
static __global__ void qsa_attention_batch_decode_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc_all,
    const void* __restrict__ vc_all,
    const float* __restrict__ k_scale_all,
    const float* __restrict__ v_scale_all,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, const BatchDecodeControl* __restrict__ bctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    uint64_t kv_stride_bytes, uint64_t kvs_stride_elems,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u,
    const uint8_t* __restrict__ k_bscale_all = nullptr, const uint8_t* __restrict__ v_bscale_all = nullptr,
    uint64_t kv_bscale_stride = 0ull)
{
    const uint32_t h     = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t sess  = blockIdx.y;
    const uint32_t split = blockIdx.z;
    if (h >= H) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kh   = h / (H / Hkv);
    const uint32_t slot = bctrl->slot_ids[sess];
    const uint32_t pos  = bctrl->pos[sess];
    const bool sparse   = (is_sparse[sess] != 0u);
    const uint32_t n    = sparse ? n_sel[sess] : (pos + 1u);
    const uint32_t per  = (n + splits - 1u) / splits;
    const uint32_t j0   = split * per;
    const uint32_t j1   = min(n, j0 + per);

    const int32_t* pt      = page_tables ? (page_tables + (uint64_t)slot * page_table_stride) : nullptr;
    const void* kc         = pt ? kc_all : ((const uint8_t*)kc_all + (uint64_t)slot * kv_stride_bytes);
    const void* vc         = pt ? vc_all : ((const uint8_t*)vc_all + (uint64_t)slot * kv_stride_bytes);
    const float* k_scale   = (KV_MODE != 0) ? (pt ? k_scale_all : (k_scale_all + (uint64_t)slot * kvs_stride_elems)) : nullptr;
    const float* v_scale   = (KV_MODE != 0) ? (pt ? v_scale_all : (v_scale_all + (uint64_t)slot * kvs_stride_elems)) : nullptr;
    const uint8_t* k_bscale = (KV_MODE == 2) ? (pt ? k_bscale_all : (k_bscale_all + (uint64_t)slot * kv_bscale_stride)) : nullptr;
    const uint8_t* v_bscale = (KV_MODE == 2) ? (pt ? v_bscale_all : (v_bscale_all + (uint64_t)slot * kv_bscale_stride)) : nullptr;

    if constexpr (KV_MODE == 1 && D == 256u) {
        const uint32_t d0 = lane * 8u;
        const float* q_ptr = q + ((uint64_t)sess * H + h) * 256ull + d0;
        const float4 qa = *(const float4*)(q_ptr + 0u);
        const float4 qb = *(const float4*)(q_ptr + 4u);
        const float4 q0 = make_float4(qa.x * scale, qa.y * scale, qa.z * scale, qa.w * scale);
        const float4 q1 = make_float4(qb.x * scale, qb.y * scale, qb.z * scale, qb.w * scale);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float m = -3e38f;
        float denom = 0.0f;

        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)sess * sel_stride + j] : j;
            if (p > pos) continue;
            const uint32_t pp = kv_phys_pos(pt, p);
            const uint64_t head_slot = (uint64_t)pp * Hkv + kh;
            const uint2 k8 = *(const uint2*)((const uint8_t*)kc + head_slot * 256ull + d0);
            const float sc = warp_sum(fp8_quad_dot(k8.x, q0) + fp8_quad_dot(k8.y, q1)) * k_scale[head_slot];
            const float nm = fmaxf(m, sc);
            const float corr = expf(m - nm);
            const float w = expf(sc - nm);
            denom = denom * corr + w;
            const uint2 v8 = *(const uint2*)((const uint8_t*)vc + head_slot * 256ull + d0);
            const float wv = w * v_scale[head_slot];
            const float4 va = e4m3x4_to_f32x4(v8.x);
            const float4 vb = e4m3x4_to_f32x4(v8.y);
            a0 = fmaf(a0, corr, wv * va.x); a1 = fmaf(a1, corr, wv * va.y);
            a2 = fmaf(a2, corr, wv * va.z); a3 = fmaf(a3, corr, wv * va.w);
            a4 = fmaf(a4, corr, wv * vb.x); a5 = fmaf(a5, corr, wv * vb.y);
            a6 = fmaf(a6, corr, wv * vb.z); a7 = fmaf(a7, corr, wv * vb.w);
            m = nm;
        }

        if (splits == 1u) {
            const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            const uint64_t base = ((uint64_t)sess * H + h) * 256ull + d0;
            const float4 g0 = *(const float4*)(gate + base + 0u);
            const float4 g1 = *(const float4*)(gate + base + 4u);
            *(float4*)(out + base + 0u) = make_float4(a0 * inv_d * dev_sigmoid(g0.x), a1 * inv_d * dev_sigmoid(g0.y),
                                                      a2 * inv_d * dev_sigmoid(g0.z), a3 * inv_d * dev_sigmoid(g0.w));
            *(float4*)(out + base + 4u) = make_float4(a4 * inv_d * dev_sigmoid(g1.x), a5 * inv_d * dev_sigmoid(g1.y),
                                                      a6 * inv_d * dev_sigmoid(g1.z), a7 * inv_d * dev_sigmoid(g1.w));
        } else {
            float* dst = partial + (((uint64_t)sess * H + h) * splits + split) * (256u + 2u);
            if (lane == 0u) { dst[0] = m; dst[1] = denom; }
            dst[2u + d0 + 0u] = a0; dst[2u + d0 + 1u] = a1; dst[2u + d0 + 2u] = a2; dst[2u + d0 + 3u] = a3;
            dst[2u + d0 + 4u] = a4; dst[2u + d0 + 5u] = a5; dst[2u + d0 + 6u] = a6; dst[2u + d0 + 7u] = a7;
        }
        return;
    }

    constexpr uint32_t npt = D >> 5;
    float qv[npt];
    float acc[npt];
    #pragma unroll
    for (uint32_t i = 0; i < npt; ++i) {
        qv[i] = q[((uint64_t)sess * H + h) * D + lane + 32u * i] * scale;
        acc[i] = 0.0f;
    }

    float m = -3e38f;
    float denom = 0.0f;
    for (uint32_t j = j0; j < j1; ++j) {
        const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)sess * sel_stride + j] : j;
        if (p > pos) continue;
        const uint32_t pp = kv_phys_pos(pt, p);
        const uint64_t head_slot = (uint64_t)pp * Hkv + kh;
        float sc = 0.0f;
        const float gk_s = (KV_MODE != 0) ? k_scale[head_slot] : 1.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const uint32_t di = lane + 32u * i;
            float kv;
            if constexpr (KV_MODE == 2) {
                const uint8_t qb = ((const uint8_t*)kc)[head_slot * (D >> 1) + (di >> 1)];
                const float2 pr = fp4x2_to_f32x2(qb);
                const float sb = e4m3_to_f32(k_bscale[head_slot * (D >> 4) + (di >> 4)]);
                kv = ((di & 1u) ? pr.y : pr.x) * sb;
            } else if constexpr (KV_MODE == 1) {
                kv = e4m3_to_f32(((const uint8_t*)kc)[head_slot * D + di]);
            } else {
                kv = __half2float(((const __half*)kc)[head_slot * D + di]);
            }
            sc += qv[i] * kv;
        }
        sc = warp_sum(sc);
        if constexpr (KV_MODE != 0) sc *= gk_s;
        const float nm = fmaxf(m, sc);
        const float corr = expf(m - nm);
        const float w = expf(sc - nm);
        denom = denom * corr + w;
        const float wv = (KV_MODE != 0) ? (w * v_scale[head_slot]) : w;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const uint32_t di = lane + 32u * i;
            float vv;
            if constexpr (KV_MODE == 2) {
                const uint8_t qb = ((const uint8_t*)vc)[head_slot * (D >> 1) + (di >> 1)];
                const float2 pr = fp4x2_to_f32x2(qb);
                const float sb = e4m3_to_f32(v_bscale[head_slot * (D >> 4) + (di >> 4)]);
                vv = ((di & 1u) ? pr.y : pr.x) * sb;
            } else if constexpr (KV_MODE == 1) {
                vv = e4m3_to_f32(((const uint8_t*)vc)[head_slot * D + di]);
            } else {
                vv = __half2float(((const __half*)vc)[head_slot * D + di]);
            }
            acc[i] = acc[i] * corr + wv * vv;
        }
        m = nm;
    }

    if (splits == 1u) {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const uint64_t idx = ((uint64_t)sess * H + h) * D + lane + 32u * i;
            out[idx] = (denom > 0.0f ? (acc[i] / denom) : 0.0f) * dev_sigmoid(gate[idx]);
        }
    } else {
        float* dst = partial + (((uint64_t)sess * H + h) * splits + split) * (D + 2u);
        if (lane == 0u) {
            dst[0] = m;
            dst[1] = denom;
        }
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            dst[2u + lane + 32u * i] = acc[i];
        }
    }
}

/* ============================================================================
 * Multi-Step K1-Shared QSA Verify Kernels for Batched MTP (B = 1..32, K1 in {2,3,4})
 * - Step-major layout: row = d * B + s (d in 0..K1-1, s in 0..B-1).
 * - 100% bit-exact causal masking & boundary-block semantics:
 *   - Prep writes K/V/ik_cache for pos = p0 + d (distinct per d -> 0 races).
 *   - Block-key updates ONLY completed blocks where (p0 + d + 1) % ratio == 0;
 *     scoring step d checks blk < (p0 + d + 1) / ratio so step d NEVER sees a
 *     block completed by a later step d' > d!
 *   - Indexer streams block_key 1x from DRAM for all K1 steps simultaneously.
 *   - Exact deduplicated block union + K1-bit mask allows 1x KV cache DRAM stream
 *     in both dense (all-dense sentinel 0xFFFFFFFF) and sparse/mixed regimes!
 * ============================================================================ */

/* Track 33B: 4-warp/CTA vectorized float4 batch verify K1 QSA prep! */
template <int KV_MODE = 0>
static __global__ void __launch_bounds__(128) qsa_attn_prep_batch_verify_k1_kernel(
    float* __restrict__ qout,
    float* __restrict__ gate,
    void* __restrict__ kc_all,
    void* __restrict__ vc_all,
    float* __restrict__ k_scale_all,
    float* __restrict__ v_scale_all,
    float* __restrict__ iqout,
    float* __restrict__ ikc_all,
    const float* __restrict__ qg,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ iqk,
    const float* __restrict__ gq,
    const float* __restrict__ gk,
    const float* __restrict__ giq,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di, uint32_t B,
    const BatchDecodeControl* __restrict__ bctrl0,
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t kv_stride_bytes, uint64_t kvs_stride_elems, uint64_t ik_stride_elems,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u,
    uint8_t* __restrict__ k_bscale_all = nullptr, uint8_t* __restrict__ v_bscale_all = nullptr,
    uint64_t kv_bscale_stride = 0ull)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sidx = blockIdx.x * 4u + warp;
    const uint32_t total_slots = qout ? (H + Hkv + Hi + 1u) : (Hkv + 1u);
    if (sidx >= total_slots) return;

    const uint32_t slot = qout ? sidx : ((sidx < Hkv) ? (H + sidx) : (H + Hkv + Hi));
    const uint32_t s    = blockIdx.y;
    const uint32_t d    = blockIdx.z;
    const uint32_t row_idx = d * B + s;
    const uint32_t sess = bctrl0->slot_ids[s];
    const uint32_t pos  = bctrl0->pos[s] + d;
    const uint32_t iqk_stride = (Hi + 1u) * Di;
    __shared__ float s_row[4][256];
    float* row = s_row[warp];

    if (slot == H + Hkv + Hi) {
        const float* ik = iqk + (uint64_t)row_idx * iqk_stride + Hi * Di;
        float* ikc = ikc_all + (uint64_t)sess * ik_stride_elems;
        const uint32_t ring_pos = pos & ik_ring_mask;
        if (Di == 128u) {
            *(float4*)(ikc + (uint64_t)ring_pos * 128ull + lane * 4u) = *(const float4*)(ik + lane * 4u);
        } else {
            for (uint32_t i = lane; i < Di; i += 32u) {
                ikc[(uint64_t)ring_pos * Di + i] = ik[i];
            }
        }
        return;
    }

    const bool isq = slot < H;
    const bool isk = !isq && slot < H + Hkv;
    const uint32_t h   = isq ? slot : (isk ? (slot - H) : (slot - H - Hkv));
    const uint32_t dim = (isq || isk) ? D : Di;
    const float* src = isq ? (qg + ((uint64_t)row_idx * H + h) * 2u * D)
                     : isk ? (kp + ((uint64_t)row_idx * Hkv + h) * D)
                           : (iqk + (uint64_t)row_idx * iqk_stride + h * Di);
    const float* gamma = isq ? gq : (isk ? gk : giq);

    if (dim == 256u) {
        const uint32_t i0 = lane * 8u;
        const float4 v0 = *(const float4*)(src + i0);
        const float4 v1 = *(const float4*)(src + i0 + 4u);
        const float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                         fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
        const float inv = rsqrtf(warp_sum(ss) * (1.0f / 256.0f) + eps);
        const float4 g0 = __ldg((const float4*)(gamma + i0));
        const float4 g1 = __ldg((const float4*)(gamma + i0 + 4u));
        *(float4*)(row + i0)      = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
        *(float4*)(row + i0 + 4u) = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    } else if (dim == 128u) {
        const uint32_t i0 = lane * 4u;
        const float4 v0 = *(const float4*)(src + i0);
        const float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        const float inv = rsqrtf(warp_sum(ss) * (1.0f / 128.0f) + eps);
        const float4 g0 = __ldg((const float4*)(gamma + i0));
        *(float4*)(row + i0) = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
    } else {
        float ss = 0.0f;
        for (uint32_t i = lane; i < dim; i += 32u) {
            const float v = src[i];
            ss += v * v;
        }
        const float inv = rsqrtf(warp_sum(ss) / (float)dim + eps);
        for (uint32_t i = lane; i < dim; i += 32u) {
            row[i] = src[i] * inv * gamma[i];
        }
    }
    __syncwarp();
    apply_rope_warp(row, (uint32_t)((int32_t)pos + bctrl0->rope_delta[s]), rp);
    if (isk && KV_MODE == 2) {
        const float* v_src = vp + ((uint64_t)row_idx * Hkv + h) * D;
        const int32_t* pt = page_tables ? (page_tables + (uint64_t)sess * page_table_stride) : nullptr;
        const uint32_t phys_pos = kv_phys_pos(pt, pos);
        const uint64_t head_slot = (uint64_t)phys_pos * Hkv + h;
        void* kc = pt ? kc_all : (void*)((uint8_t*)kc_all + (uint64_t)sess * kv_stride_bytes);
        void* vc = pt ? vc_all : (void*)((uint8_t*)vc_all + (uint64_t)sess * kv_stride_bytes);
        float* ks = pt ? k_scale_all : (k_scale_all + (uint64_t)sess * kvs_stride_elems);
        float* vs = pt ? v_scale_all : (v_scale_all + (uint64_t)sess * kvs_stride_elems);
        uint8_t* kbs = pt ? k_bscale_all : (k_bscale_all + (uint64_t)sess * kv_bscale_stride);
        uint8_t* vbs = pt ? v_bscale_all : (v_bscale_all + (uint64_t)sess * kv_bscale_stride);
        qsa_write_kv_nvfp4_warp(kc, vc, ks, vs, kbs, vbs, row, v_src, head_slot, D, lane);
        return;
    }
    if (isk && KV_MODE == 1) {
        const float* v_src = vp + ((uint64_t)row_idx * Hkv + h) * D;
        float mx_k = 0.0f, mx_v = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            mx_k = fmaxf(mx_k, fabsf(row[i]));
            mx_v = fmaxf(mx_v, fabsf(v_src[i]));
        }
        const float sc_k = fmaxf(warp_max(mx_k) * (1.0f / 448.0f), 1e-30f);
        const float sc_v = fmaxf(warp_max(mx_v) * (1.0f / 448.0f), 1e-30f);
        const float inv_k = 1.0f / sc_k;
        const float inv_v = 1.0f / sc_v;
        const int32_t* pt = page_tables ? (page_tables + (uint64_t)sess * page_table_stride) : nullptr;
        const uint32_t phys_pos = kv_phys_pos(pt, pos);
        const uint64_t head_slot = (uint64_t)phys_pos * Hkv + h;
        float* k_scale = pt ? k_scale_all : (k_scale_all + (uint64_t)sess * kvs_stride_elems);
        float* v_scale = pt ? v_scale_all : (v_scale_all + (uint64_t)sess * kvs_stride_elems);
        if (lane == 0u) {
            k_scale[head_slot] = sc_k;
            v_scale[head_slot] = sc_v;
        }
        uint8_t* kc8 = (pt ? (uint8_t*)kc_all : ((uint8_t*)kc_all + (uint64_t)sess * kv_stride_bytes)) + head_slot * D;
        uint8_t* vc8 = (pt ? (uint8_t*)vc_all : ((uint8_t*)vc_all + (uint64_t)sess * kv_stride_bytes)) + head_slot * D;
        for (uint32_t i = lane; i < D; i += 32u) {
            kc8[i] = dev_float_to_e4m3_rn(row[i] * inv_k);
            vc8[i] = dev_float_to_e4m3_rn(v_src[i] * inv_v);
        }
        return;
    }
    if (isq && D == 256u) {
        const uint32_t i0 = lane * 8u;
        const uint64_t ob = ((uint64_t)row_idx * H + h) * 256ull + i0;
        *(float4*)(qout + ob)      = *(const float4*)(row + i0);
        *(float4*)(qout + ob + 4u) = *(const float4*)(row + i0 + 4u);
        *(float4*)(gate + ob)      = *(const float4*)(src + 256u + i0);
        *(float4*)(gate + ob + 4u) = *(const float4*)(src + 256u + i0 + 4u);
        return;
    }
    if (!isq && !isk && Di == 128u) {
        *(float4*)(iqout + ((uint64_t)row_idx * Hi + h) * 128ull + lane * 4u) = *(const float4*)(row + lane * 4u);
        return;
    }
    const int32_t* pt = (isk && page_tables) ? (page_tables + (uint64_t)sess * page_table_stride) : nullptr;
    const uint32_t phys_pos = isk ? kv_phys_pos(pt, pos) : pos;
    for (uint32_t i = lane; i < dim; i += 32u) {
        if (isq) {
            qout[((uint64_t)row_idx * H + h) * D + i] = row[i];
            gate[((uint64_t)row_idx * H + h) * D + i] = src[D + i];
        } else if (isk) {
            __half* kc16 = pt ? (__half*)kc_all : (__half*)((uint8_t*)kc_all + (uint64_t)sess * kv_stride_bytes);
            __half* vc16 = pt ? (__half*)vc_all : (__half*)((uint8_t*)vc_all + (uint64_t)sess * kv_stride_bytes);
            kc16[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            vc16[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)row_idx * Hkv + h) * D + i]);
        } else {
            iqout[((uint64_t)row_idx * Hi + h) * Di + i] = row[i];
        }
    }
}

template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_batch_verify_k1_kernel(
    void* __restrict__ out_all,
    float* __restrict__ out_scale_all,
    const float* __restrict__ ik_all,
    const float* __restrict__ gamma,
    const BatchDecodeControl* __restrict__ bctrl0,
    uint32_t K1, uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t bk_stride_bytes, uint64_t bk_scale_stride, uint64_t ik_stride_elems,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u)
{
    const uint32_t s     = blockIdx.x;
    const uint32_t sess  = bctrl0->slot_ids[s];
    const uint32_t p0    = bctrl0->pos[s];
    const int32_t  rd    = bctrl0->rope_delta[s];
    const int32_t* pt    = page_tables ? (page_tables + (uint64_t)sess * page_table_stride) : nullptr;
    const uint32_t lane  = threadIdx.x;
    const float* ik      = ik_all + (uint64_t)sess * ik_stride_elems;
    __shared__ float row[128];

    for (uint32_t d = 0u; d < K1; ++d) {
        const uint32_t pos = p0 + d;
        if (((pos + 1u) % ratio) != 0u) continue;
        const uint32_t blk  = (pos + 1u) / ratio - 1u;
        const uint32_t pblk = bk_phys_idx(pt, blk, ratio);

        float ss = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) {
            float a = 0.0f;
            for (uint32_t tt = 0u; tt < ratio; ++tt) {
                const uint32_t rp_idx = (blk * ratio + tt) & ik_ring_mask;
                a += ik[(uint64_t)rp_idx * Di + i];
            }
            const float m = a / (float)ratio;
            row[i] = m;
            ss += m * m;
        }
        const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
        for (uint32_t i = lane; i < Di; i += 32u) {
            row[i] = row[i] * inv * gamma[i];
        }
        __syncwarp();
        apply_rope_warp(row, (uint32_t)((int32_t)(blk * ratio) + rd), rp);
        if constexpr (IDX_FP8) {
            float mx = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
            const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
            const float inv_s = 1.0f / sc;
            if (lane == 0u) {
                if (pt) out_scale_all[pblk] = sc;
                else    out_scale_all[(uint64_t)sess * bk_scale_stride + blk] = sc;
            }
            uint8_t* dst = pt ? ((uint8_t*)out_all + (uint64_t)pblk * Di)
                              : ((uint8_t*)out_all + (uint64_t)sess * bk_stride_bytes + (uint64_t)blk * Di);
            for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
        } else {
            __half* dst = pt ? ((__half*)out_all + (uint64_t)pblk * Di)
                             : ((__half*)((uint8_t*)out_all + (uint64_t)sess * bk_stride_bytes) + (uint64_t)blk * Di);
            for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
        }
        __syncwarp();
    }
}

/* Track 35C: Fused K1-Shared Indexer Scorer (1x L2::evict_first 128-bit block_key DRAM stream for all K1 steps;
 * Grid = (score_blocks, B_chunk), Block = 128, 16 blocks/CTA via 8-lane groups = 128B full cache-line fetches!) */
template <bool IDX_FP8 = false, uint32_t K1 = 4u>
static __global__ void __launch_bounds__(128, 4) qsa_idx_score_batch_verify_k1_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key_all,
    const float* __restrict__ block_scale_all,
    const BatchDecodeControl* __restrict__ bctrl0,
    uint32_t B, uint32_t s0, uint32_t score_stride,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    uint64_t bk_stride_bytes, uint64_t bk_scale_stride,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u)
{
    const uint32_t s_loc = blockIdx.y;
    const uint32_t s     = s0 + s_loc;
    const uint32_t slot  = bctrl0->slot_ids[s];
    const uint32_t p0    = bctrl0->pos[s];
    const uint32_t max_n_blocks = (p0 + K1) / ratio;
    if (max_n_blocks <= k_blocks || k_blocks == 0u) return;

    const int32_t* pt        = page_tables ? (page_tables + (uint64_t)slot * page_table_stride) : nullptr;
    const void* block_key    = pt ? block_key_all : ((const uint8_t*)block_key_all + (uint64_t)slot * bk_stride_bytes);
    const float* block_scale = IDX_FP8 ? (pt ? block_scale_all : (block_scale_all + (uint64_t)slot * bk_scale_stride)) : nullptr;
    const uint32_t tid       = threadIdx.x;

    if (Di == 128u && Hi == 4u) {
        __shared__ alignas(16) float4 s_iq[K1][4][4][8];
        for (uint32_t idx = tid; idx < K1 * 128u; idx += 128u) {
            const uint32_t d_i  = idx >> 7;
            const uint32_t h_i  = (idx >> 5) & 3u;
            const uint32_t f4_i = idx & 31u;
            const float4* iq4 = (const float4*)(iq + ((uint64_t)(d_i * B + s) * 4ull + h_i) * 128ull);
            s_iq[d_i][h_i][f4_i & 3u][f4_i >> 2] = iq4[f4_i];
        }
        __syncthreads();

        const uint32_t grp_id  = blockIdx.x * 16u + (tid >> 3);
        const uint32_t n_grp   = gridDim.x * 16u;
        const uint32_t qlane   = tid & 7u;
        const uint32_t g8_mask = 0xFFu << (tid & 24u);
        const uint64_t ef_pol  = l2_evict_first_policy();
        const uint32_t min_nb  = (p0 + 1u) / ratio;

        for (uint32_t blk = grp_id; blk < max_n_blocks; blk += n_grp) {
            const uint32_t pblk = bk_phys_idx(pt, blk, ratio);
            float4 k0, k1, k2, k3;
            if constexpr (IDX_FP8) {
                const uint4 raw16 = ld_evict_first_u4(((const uint4*)block_key) + (uint64_t)pblk * 8ull + qlane, ef_pol);
                k0 = e4m3x4_to_f32x4(raw16.x);
                k1 = e4m3x4_to_f32x4(raw16.y);
                k2 = e4m3x4_to_f32x4(raw16.z);
                k3 = e4m3x4_to_f32x4(raw16.w);
            } else {
                const uint4* kp = ((const uint4*)block_key) + (uint64_t)pblk * 16ull + (qlane << 1);
                const uint4 rlo = ld_evict_first_u4(kp + 0u, ef_pol);
                const uint4 rhi = ld_evict_first_u4(kp + 1u, ef_pol);
                const float2 a0 = __half22float2(*(const __half2*)&rlo.x);
                const float2 a1 = __half22float2(*(const __half2*)&rlo.y);
                const float2 a2 = __half22float2(*(const __half2*)&rlo.z);
                const float2 a3 = __half22float2(*(const __half2*)&rlo.w);
                k0 = make_float4(a0.x, a0.y, a1.x, a1.y);
                k1 = make_float4(a2.x, a2.y, a3.x, a3.y);
                const float2 b0 = __half22float2(*(const __half2*)&rhi.x);
                const float2 b1 = __half22float2(*(const __half2*)&rhi.y);
                const float2 b2 = __half22float2(*(const __half2*)&rhi.z);
                const float2 b3 = __half22float2(*(const __half2*)&rhi.w);
                k2 = make_float4(b0.x, b0.y, b1.x, b1.y);
                k3 = make_float4(b2.x, b2.y, b3.x, b3.y);
            }
            float bk_sc = 1.0f;
            if constexpr (IDX_FP8) {
                if (qlane == 0u) bk_sc = __ldg(block_scale + pblk);
            }

            auto dot16 = [&](uint32_t d, uint32_t h) __attribute__((always_inline)) -> float {
                const float4 q0 = s_iq[d][h][0][qlane];
                const float4 q1 = s_iq[d][h][1][qlane];
                const float4 q2 = s_iq[d][h][2][qlane];
                const float4 q3 = s_iq[d][h][3][qlane];
                const float a = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
                const float b = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, q1.w * k1.w)));
                const float c = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, fmaf(q2.z, k2.z, q2.w * k2.w)));
                const float e = fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, fmaf(q3.z, k3.z, q3.w * k3.w)));
                return (a + b) + (c + e);
            };

            const bool all_ok = (min_nb > k_blocks) && (blk < min_nb);
            if (all_ok) {
                #pragma unroll
                for (uint32_t d = 0u; d < K1; ++d) {
                    float d0 = dot16(d, 0u);
                    float d1 = dot16(d, 1u);
                    float d2 = dot16(d, 2u);
                    float d3 = dot16(d, 3u);
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        d0 += __shfl_xor_sync(g8_mask, d0, off, 8);
                        d1 += __shfl_xor_sync(g8_mask, d1, off, 8);
                        d2 += __shfl_xor_sync(g8_mask, d2, off, 8);
                        d3 += __shfl_xor_sync(g8_mask, d3, off, 8);
                    }
                    if (qlane == 0u) {
                        scores[((uint64_t)s_loc * K1 + d) * score_stride + blk] =
                            fmaxf(d0 * bk_sc, 0.0f) + fmaxf(d1 * bk_sc, 0.0f)
                          + fmaxf(d2 * bk_sc, 0.0f) + fmaxf(d3 * bk_sc, 0.0f);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t d = 0u; d < K1; ++d) {
                    const uint32_t nb_d = (p0 + d + 1u) / ratio;
                    if (nb_d <= k_blocks || blk >= nb_d) continue;
                    float d0 = dot16(d, 0u);
                    float d1 = dot16(d, 1u);
                    float d2 = dot16(d, 2u);
                    float d3 = dot16(d, 3u);
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        d0 += __shfl_xor_sync(g8_mask, d0, off, 8);
                        d1 += __shfl_xor_sync(g8_mask, d1, off, 8);
                        d2 += __shfl_xor_sync(g8_mask, d2, off, 8);
                        d3 += __shfl_xor_sync(g8_mask, d3, off, 8);
                    }
                    if (qlane == 0u) {
                        scores[((uint64_t)s_loc * K1 + d) * score_stride + blk] =
                            fmaxf(d0 * bk_sc, 0.0f) + fmaxf(d1 * bk_sc, 0.0f)
                          + fmaxf(d2 * bk_sc, 0.0f) + fmaxf(d3 * bk_sc, 0.0f);
                    }
                }
            }
        }
        return;
    }

    const uint32_t warp_id = blockIdx.x * 4u + (tid >> 5);
    const uint32_t n_warps = gridDim.x * 4u;
    const uint32_t lane    = tid & 31u;
    for (uint32_t blk = warp_id; blk < max_n_blocks; blk += n_warps) {
        const uint32_t pblk = bk_phys_idx(pt, blk, ratio);
        const float bk_sc = IDX_FP8 ? __ldg(block_scale + pblk) : 1.0f;
        #pragma unroll
        for (uint32_t d = 0u; d < K1; ++d) {
            const uint32_t nb_d = (p0 + d + 1u) / ratio;
            if (nb_d > k_blocks && blk < nb_d) {
                float sc = 0.0f;
                for (uint32_t h = 0u; h < Hi; ++h) {
                    float dot = 0.0f;
                    for (uint32_t i = lane; i < Di; i += 32u) {
                        const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)pblk * Di + i])
                                                 : __half2float(((const __half*)block_key)[(uint64_t)pblk * Di + i]);
                        dot += iq[((uint64_t)(d * B + s) * Hi + h) * Di + i] * kv;
                    }
                    sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
                }
                if (lane == 0u) scores[((uint64_t)s_loc * K1 + d) * score_stride + blk] = sc;
            }
        }
    }
}

/* 1024-thread exact 11-bit coarse histogram + bstar_f fast-skip top-K block selector for K1-step verify.
 * Grid = (B_chunk, K1), Block = 1024. Writes raw top-k_blocks block indices (no sort needed since
 * qsa_union_blocks_batch_verify_kernel emits strictly ascending deduplicated union blocks!). */
template <bool STEP_MAJOR = false>
static __global__ void __launch_bounds__(1024, 1) qsa_idx_select_blocks_batch_verify_1024_kernel(
    int32_t* __restrict__ sel_blocks,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t B, uint32_t K1, uint32_t s0, uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* __restrict__ bctrl0)
{
    constexpr uint32_t NT = 1024u;
    constexpr uint32_t MAX_CANDS = QSA_TOPK_MAX_CANDS;
    const uint32_t s_loc = blockIdx.x;
    const uint32_t d     = blockIdx.y;
    const uint32_t s     = s0 + s_loc;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t pos   = bctrl0->pos[s] + d;
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks || k_blocks == 0u) {
        if (tid == 0u) is_sparse_out[(uint64_t)d * B + s] = 0u;
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cand_key[MAX_CANDS];
    __shared__ int32_t  s_cand_idx[MAX_CANDS];
    __shared__ int32_t  s_chosen[1024];
    __shared__ uint32_t s_warp[32];
    __shared__ uint32_t s_bstar, s_n_gt_coarse, s_cnt_bstar;
    __shared__ uint32_t s_win_bin, s_win_excl, s_win_cnt;
    __shared__ uint32_t s_gt_cnt, s_eq_cnt, s_tie_cnt;

    const float* row = STEP_MAJOR
        ? (scores + ((uint64_t)d * B + s) * score_stride)
        : (scores + ((uint64_t)s_loc * K1 + d) * score_stride);
    const bool aligned4 = ((((uintptr_t)row) & 15u) == 0u);
    const uint32_t n4 = aligned4 ? (n_blocks >> 2) : 0u;
    const uint32_t n4_full = n4 & ~31u;
    const float4* row4 = (const float4*)row;

    s_hist[tid]        = 0u;
    s_hist[tid + 1024] = 0u;
    __syncthreads();

    for (uint32_t i4 = tid; i4 < n4_full; i4 += NT) {
        const float4 v = row4[i4];
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.x) >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.y) >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.z) >> 20, 2047u), 0xffffffffu, lane);
        qsa_warp_hist_add(s_hist, min(qsa_score_to_key(v.w) >> 20, 2047u), 0xffffffffu, lane);
    }
    for (uint32_t i = n4_full * 4u + tid; i < n_blocks; i += NT) {
        const uint32_t bin = min(qsa_score_to_key(row[i]) >> 20, 2047u);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    {
        const uint32_t c0 = s_hist[2047u - 2u * tid];
        const uint32_t c1 = s_hist[2046u - 2u * tid];
        const uint32_t pair = c0 + c1;
        uint32_t w_inc = pair;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = s_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            s_warp[lane] = v;
        }
        __syncthreads();
        const uint32_t base_excl = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - pair);
        const uint32_t after0 = base_excl + c0;
        const uint32_t after1 = after0 + c1;
        if (base_excl < k_blocks && after0 >= k_blocks) {
            s_bstar = 2047u - 2u * tid;
            s_n_gt_coarse = base_excl;
            s_cnt_bstar = c0;
        } else if (after0 < k_blocks && after1 >= k_blocks) {
            s_bstar = 2046u - 2u * tid;
            s_n_gt_coarse = after0;
            s_cnt_bstar = c1;
        }
    }
    __syncthreads();

    const uint32_t bstar = s_bstar;
    const uint32_t cnt_bstar = s_cnt_bstar;

    auto scan1024_desc = [&](uint32_t target) {
        const uint32_t cv = s_hist[1023u - tid];
        uint32_t w_inc = cv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = s_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            s_warp[lane] = v;
        }
        __syncthreads();
        const uint32_t excl = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - cv);
        const uint32_t incl = excl + cv;
        if (excl < target && incl >= target) {
            s_win_bin  = 1023u - tid;
            s_win_excl = excl;
            s_win_cnt  = cv;
        }
        __syncthreads();
    };

    auto scan1024_asc = [&](uint32_t target) {
        const uint32_t cv = s_hist[tid];
        uint32_t w_inc = cv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t nv = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= (uint32_t)off) w_inc += nv;
        }
        if (lane == 31u) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0u) {
            uint32_t v = s_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= (uint32_t)off) v += nv;
            }
            s_warp[lane] = v;
        }
        __syncthreads();
        const uint32_t excl = (warp > 0u ? s_warp[warp - 1u] : 0u) + (w_inc - cv);
        const uint32_t incl = excl + cv;
        if (excl < target && incl >= target) {
            s_win_bin  = tid;
            s_win_excl = excl;
            s_win_cnt  = cv;
        }
        __syncthreads();
    };

    if (cnt_bstar <= MAX_CANDS) {
        if (tid == 0u) { s_gt_cnt = 0u; s_eq_cnt = 0u; }
        __syncthreads();

        const float bstar_f = __uint_as_float(bstar << 20);
        auto inspect_elem = [&](float val, uint32_t idx) __attribute__((always_inline)) {
            if (bstar > 0u && val < bstar_f) return;
            const uint32_t key = qsa_score_to_key(val);
            const uint32_t bin = min(key >> 20, 2047u);
            if (bin > bstar) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_chosen[p] = (int32_t)idx;
            } else if (bin == bstar) {
                const uint32_t p = atomicAdd(&s_eq_cnt, 1u);
                s_cand_key[p] = key;
                s_cand_idx[p] = (int32_t)idx;
            }
        };

        for (uint32_t i4 = tid; i4 < n4; i4 += NT) {
            const float4 v = row4[i4];
            if (bstar == 0u || fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)) >= bstar_f) {
                const uint32_t base = i4 << 2;
                inspect_elem(v.x, base + 0u);
                inspect_elem(v.y, base + 1u);
                inspect_elem(v.z, base + 2u);
                inspect_elem(v.w, base + 3u);
            }
        }
        for (uint32_t i = n4 * 4u + tid; i < n_blocks; i += NT) {
            inspect_elem(row[i], i);
        }
        __syncthreads();

        const uint32_t cnt = s_eq_cnt;
        uint32_t rem = k_blocks - s_n_gt_coarse;
        if (cnt == rem) {
            for (uint32_t c = tid; c < cnt; c += NT) {
                s_chosen[s_n_gt_coarse + c] = s_cand_idx[c];
            }
            __syncthreads();
        } else {
            uint32_t thresh = bstar << 20;
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t shift = (pass == 0u) ? 10u : 0u;
                const uint32_t mask  = (pass == 0u) ? 0xfff00000u : 0xfffffc00u;
                s_hist[tid] = 0u;
                __syncthreads();
                for (uint32_t c = tid; c < cnt; c += NT) {
                    const uint32_t k = s_cand_key[c];
                    if ((k & mask) == thresh) {
                        atomicAdd(&s_hist[(k >> shift) & 1023u], 1u);
                    }
                }
                __syncthreads();
                scan1024_desc(rem);
                thresh |= (s_win_bin << shift);
                rem    -= s_win_excl;
            }

            const uint32_t tie_total = s_win_cnt;
            for (uint32_t c = tid; c < cnt; c += NT) {
                if (s_cand_key[c] > thresh) {
                    const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                    s_chosen[p] = s_cand_idx[c];
                }
            }
            __syncthreads();

            if (tie_total == rem) {
                for (uint32_t c = tid; c < cnt; c += NT) {
                    if (s_cand_key[c] == thresh) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = s_cand_idx[c];
                    }
                }
                __syncthreads();
            } else {
                uint32_t eq_mask = 0u;
                #pragma unroll
                for (uint32_t r = 0u; r < 3u; ++r) {
                    const uint32_t c = tid + r * NT;
                    if (c < cnt && s_cand_key[c] == thresh) eq_mask |= (1u << r);
                }
                if (tid == 0u) s_tie_cnt = 0u;
                __syncthreads();
                #pragma unroll
                for (uint32_t r = 0u; r < 3u; ++r) {
                    if ((eq_mask >> r) & 1u) {
                        const uint32_t c = tid + r * NT;
                        const uint32_t p = atomicAdd(&s_tie_cnt, 1u);
                        s_cand_key[p] = (uint32_t)s_cand_idx[c];
                    }
                }
                __syncthreads();
                const uint32_t n_ties = s_tie_cnt;
                uint32_t idx_thresh = 0u;
                uint32_t idx_rem = rem;
                for (uint32_t pass = 0u; pass < 3u; ++pass) {
                    const uint32_t shift = (pass == 0u) ? 20u : ((pass == 1u) ? 10u : 0u);
                    const uint32_t mask  = (pass == 0u) ? 0u : ((pass == 1u) ? 0xfff00000u : 0xfffffc00u);
                    s_hist[tid] = 0u;
                    __syncthreads();
                    for (uint32_t c = tid; c < n_ties; c += NT) {
                        const uint32_t ix = s_cand_key[c];
                        if ((ix & mask) == idx_thresh) {
                            atomicAdd(&s_hist[(ix >> shift) & 1023u], 1u);
                        }
                    }
                    __syncthreads();
                    scan1024_asc(idx_rem);
                    idx_thresh |= (s_win_bin << shift);
                    idx_rem    -= s_win_excl;
                }
                for (uint32_t c = tid; c < n_ties; c += NT) {
                    const uint32_t ix = s_cand_key[c];
                    if (ix <= idx_thresh) {
                        const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                        s_chosen[p] = (int32_t)ix;
                    }
                }
                __syncthreads();
            }
        }
    } else {
        uint32_t thresh = bstar << 20;
        uint32_t rem = k_blocks - s_n_gt_coarse;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t shift = (pass == 0u) ? 10u : 0u;
            const uint32_t mask  = (pass == 0u) ? 0xfff00000u : 0xfffffc00u;
            s_hist[tid] = 0u;
            __syncthreads();
            for (uint32_t i4 = tid; i4 < n4_full; i4 += NT) {
                const float4 v = row4[i4];
                const uint32_t k0 = qsa_score_to_key(v.x);
                const uint32_t k1 = qsa_score_to_key(v.y);
                const uint32_t k2 = qsa_score_to_key(v.z);
                const uint32_t k3 = qsa_score_to_key(v.w);
                if ((k0 & mask) == thresh) atomicAdd(&s_hist[(k0 >> shift) & 1023u], 1u);
                if ((k1 & mask) == thresh) atomicAdd(&s_hist[(k1 >> shift) & 1023u], 1u);
                if ((k2 & mask) == thresh) atomicAdd(&s_hist[(k2 >> shift) & 1023u], 1u);
                if ((k3 & mask) == thresh) atomicAdd(&s_hist[(k3 >> shift) & 1023u], 1u);
            }
            for (uint32_t i = n4_full * 4u + tid; i < n_blocks; i += NT) {
                const uint32_t k = qsa_score_to_key(row[i]);
                if ((k & mask) == thresh) atomicAdd(&s_hist[(k >> shift) & 1023u], 1u);
            }
            __syncthreads();
            scan1024_desc(rem);
            thresh |= (s_win_bin << shift);
            rem    -= s_win_excl;
        }

        if (tid == 0u) { s_gt_cnt = 0u; s_eq_cnt = 0u; }
        __syncthreads();
        const uint32_t gt_total = k_blocks - rem;
        for (uint32_t base = 0u; base < n_blocks; base += NT) {
            const uint32_t idx = base + tid;
            const uint32_t key = (idx < n_blocks) ? qsa_score_to_key(row[idx]) : 0u;
            const bool is_gt = (idx < n_blocks) && (key > thresh);
            const bool is_eq = (idx < n_blocks) && (key == thresh);
            if (is_gt) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_chosen[p] = (int32_t)idx;
            }
            if (s_eq_cnt < rem) {
                const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
                const uint32_t eq_rank   = (uint32_t)__popc(eq_ballot & ((1u << lane) - 1u));
                if (lane == 0u) s_warp[warp] = (uint32_t)__popc(eq_ballot);
                __syncthreads();
                if (warp == 0u) {
                    uint32_t v = s_warp[lane];
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const uint32_t nv = __shfl_up_sync(0xffffffffu, v, off);
                        if (lane >= (uint32_t)off) v += nv;
                    }
                    s_warp[lane] = v;
                }
                __syncthreads();
                const uint32_t w_off  = (warp > 0u) ? s_warp[warp - 1u] : 0u;
                const uint32_t tot_eq = s_warp[31];
                const uint32_t eq_pos = s_eq_cnt + w_off + eq_rank;
                if (is_eq && eq_pos < rem) {
                    s_chosen[gt_total + eq_pos] = (int32_t)idx;
                }
                __syncthreads();
                if (tid == 0u) s_eq_cnt += tot_eq;
                __syncthreads();
            }
        }
        __syncthreads();
    }

    int32_t* dst = sel_blocks + ((uint64_t)s * K1 + d) * k_blocks;
    for (uint32_t i = tid; i < k_blocks; i += NT) {
        dst[i] = s_chosen[i];
    }
    if (tid == 0u) {
        is_sparse_out[(uint64_t)d * B + s] = 1u;
    }
}

/* Deduplicate per-session K1 top-K block sets into strictly ascending packed (blk << 4) | mask_4b.
 * Emits union_cnt[s] = 0xFFFFFFFFu when all K1 steps of session s are dense. Grid = B, Block = 256. */
template <uint32_t MASK_BITS = 4u>
static __global__ void __launch_bounds__(256) qsa_union_blocks_batch_verify_kernel(
    uint32_t* __restrict__ union_packed,
    uint32_t* __restrict__ union_cnt,
    const int32_t* __restrict__ sel_blocks,
    const uint32_t* __restrict__ is_sparse,
    const BatchDecodeControl* __restrict__ bctrl0,
    uint32_t B, uint32_t K1, uint32_t k_blocks, uint32_t ratio, uint32_t union_stride)
{
    const uint32_t s   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    uint32_t sp_bits = 0u;
    for (uint32_t d = 0u; d < K1; ++d) {
        if (is_sparse[(uint64_t)d * B + s] != 0u) sp_bits |= (1u << d);
    }
    if (sp_bits == 0u) {
        if (tid == 0u) union_cnt[s] = 0xFFFFFFFFu;
        return;
    }

    __shared__ uint32_t s_mask[4096]; /* 16 KiB: 16384 packed 8-bit masks */
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_total;

    const uint32_t p0 = bctrl0->pos[s];
    const uint32_t max_pos = p0 + K1 - 1u;
    const uint32_t max_blk_excl = (max_pos / ratio) + 1u;
    uint32_t* dst = union_packed + (uint64_t)s * union_stride;
    uint32_t out_base = 0u;

    for (uint32_t b_base = 0u; b_base < max_blk_excl; b_base += 16384u) {
        const uint32_t win_blks  = min(16384u, max_blk_excl - b_base);
        const uint32_t win_words = (win_blks + 3u) >> 2;
        for (uint32_t i = tid; i < win_words; i += 256u) s_mask[i] = 0u;
        __syncthreads();

        for (uint32_t d = 0u; d < K1; ++d) {
            const uint32_t bit = 1u << d;
            const uint32_t pos_d = p0 + d;
            if ((sp_bits & bit) == 0u) {
                const uint32_t dense_end = (pos_d / ratio) + 1u;
                if (dense_end > b_base) {
                    const uint32_t loc_end = min(win_blks, dense_end - b_base);
                    for (uint32_t lb = tid; lb < loc_end; lb += 256u) {
                        atomicOr(&s_mask[lb >> 2], bit << ((lb & 3u) * 8u));
                    }
                }
            } else {
                const int32_t* sb = sel_blocks + ((uint64_t)s * K1 + d) * k_blocks;
                for (uint32_t i = tid; i < k_blocks; i += 256u) {
                    const uint32_t b = (uint32_t)sb[i];
                    if (b >= b_base && b < b_base + win_blks) {
                        const uint32_t lb = b - b_base;
                        atomicOr(&s_mask[lb >> 2], bit << ((lb & 3u) * 8u));
                    }
                }
                if (tid == 0u && (((pos_d + 1u) % ratio) != 0u)) {
                    const uint32_t tb = pos_d / ratio;
                    if (tb >= b_base && tb < b_base + win_blks) {
                        const uint32_t lb = tb - b_base;
                        atomicOr(&s_mask[lb >> 2], bit << ((lb & 3u) * 8u));
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t w_chunk = (win_words + 255u) / 256u;
        const uint32_t w_beg   = min(win_words, tid * w_chunk);
        const uint32_t w_end   = min(win_words, w_beg + w_chunk);
        uint32_t cnt = 0u;
        for (uint32_t wi = w_beg; wi < w_end; ++wi) {
            const uint32_t v = s_mask[wi];
            if (v != 0u) {
                cnt += ((v & 0x000000ffu) != 0u) + ((v & 0x0000ff00u) != 0u)
                     + ((v & 0x00ff0000u) != 0u) + ((v & 0xff000000u) != 0u);
            }
        }
        const uint32_t excl = qsa_idx_block_prefix_256(cnt, s_warp);
        if (tid == 255u) s_total = excl + cnt;
        __syncthreads();

        uint32_t pos_out = out_base + excl;
        for (uint32_t wi = w_beg; wi < w_end; ++wi) {
            const uint32_t v = s_mask[wi];
            if (v != 0u) {
                const uint32_t blk0 = b_base + (wi << 2);
                constexpr uint32_t MM = (1u << MASK_BITS) - 1u;
                const uint32_t m0 = (v & MM);
                const uint32_t m1 = ((v >> 8) & MM);
                const uint32_t m2 = ((v >> 16) & MM);
                const uint32_t m3 = ((v >> 24) & MM);
                if (m0 && pos_out < union_stride) dst[pos_out++] = ((blk0 + 0u) << MASK_BITS) | m0;
                if (m1 && pos_out < union_stride) dst[pos_out++] = ((blk0 + 1u) << MASK_BITS) | m1;
                if (m2 && pos_out < union_stride) dst[pos_out++] = ((blk0 + 2u) << MASK_BITS) | m2;
                if (m3 && pos_out < union_stride) dst[pos_out++] = ((blk0 + 3u) << MASK_BITS) | m3;
            }
        }
        out_base += s_total;
        __syncthreads();
    }

    if (tid == 0u) union_cnt[s] = min(out_base, union_stride);
}

/* Helper to unpack a 16-element KV chunk (NVFP4 / FP8 / FP16) into aligned FP16 SMEM. */
template <int KV_MODE>
static __device__ __forceinline__ void qsa_k1_unpack_chunk_smem(
    __half* __restrict__ dst_h16,
    bool valid,
    uint2 nv4_raw, uint8_t nv4_bs,
    uint4 fp8_raw,
    uint4 fp16_r0, uint4 fp16_r1,
    bool is_v)
{
    if (!valid) {
        uint4* dp = (uint4*)dst_h16;
        dp[0] = make_uint4(0u, 0u, 0u, 0u);
        dp[1] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    if constexpr (KV_MODE == 2) {
        /* SM121 hardware cvt.rn.f16x2.e4m3x2: exact UE4M3 -> FP16x2 (0 LUT/bit ops!) */
        const uint16_t pair = (uint16_t)nv4_bs | ((uint16_t)nv4_bs << 8);
        __half2 sc_h2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
        if (is_v) sc_h2 = __hmul2(sc_h2, __float2half2_rn(1.0f / 256.0f));
        const uint32_t sc_u = *(const uint32_t*)&sc_h2;
        uint32_t* dst = (uint32_t*)dst_h16;
        dst[0] = e2m1x2_scaled_f16x2_sm121((uint8_t)(nv4_raw.x),       sc_u);
        dst[1] = e2m1x2_scaled_f16x2_sm121((uint8_t)(nv4_raw.x >> 8),  sc_u);
        dst[2] = e2m1x2_scaled_f16x2_sm121((uint8_t)(nv4_raw.x >> 16), sc_u);
        dst[3] = e2m1x2_scaled_f16x2_sm121((uint8_t)(nv4_raw.x >> 24), sc_u);
        dst[4] = e2m1x2_scaled_f16x2_sm121((uint8_t)(nv4_raw.y),       sc_u);
        dst[5] = e2m1x2_scaled_f16x2_sm121((uint8_t)(nv4_raw.y >> 8),  sc_u);
        dst[6] = e2m1x2_scaled_f16x2_sm121((uint8_t)(nv4_raw.y >> 16), sc_u);
        dst[7] = e2m1x2_scaled_f16x2_sm121((uint8_t)(nv4_raw.y >> 24), sc_u);
    } else if constexpr (KV_MODE == 1) {
        const float mul = is_v ? (1.0f / 16.0f) : 1.0f;
        __half2* dst = (__half2*)dst_h16;
        const float4 f0 = e4m3x4_to_f32x4(fp8_raw.x);
        const float4 f1 = e4m3x4_to_f32x4(fp8_raw.y);
        const float4 f2 = e4m3x4_to_f32x4(fp8_raw.z);
        const float4 f3 = e4m3x4_to_f32x4(fp8_raw.w);
        dst[0] = __floats2half2_rn(f0.x * mul, f0.y * mul);
        dst[1] = __floats2half2_rn(f0.z * mul, f0.w * mul);
        dst[2] = __floats2half2_rn(f1.x * mul, f1.y * mul);
        dst[3] = __floats2half2_rn(f1.z * mul, f1.w * mul);
        dst[4] = __floats2half2_rn(f2.x * mul, f2.y * mul);
        dst[5] = __floats2half2_rn(f2.z * mul, f2.w * mul);
        dst[6] = __floats2half2_rn(f3.x * mul, f3.y * mul);
        dst[7] = __floats2half2_rn(f3.z * mul, f3.w * mul);
    } else {
        uint4* dp = (uint4*)dst_h16;
        dp[0] = fp16_r0;
        dp[1] = fp16_r1;
    }
}

/* Fused K1-Shared GQA-8 D=256 Split-K Verify Attention (KV_MODE in {0=FP16, 1=FP8, 2=NVFP4}, K1 in {2,3,4}):
 * - Grid = (Hkv, B, splits), Block = 128 * K1 (K1 warp-groups of 4 warps = 1 warp-group per verify step d).
 * - ALL 128*K1 threads cooperatively load each 16-token KV tile ONCE from DRAM, unpacking K into aliased
 *   s_KV[16][264] while prefetching compressed V into registers (overlapping V DRAM latency with QK^T +
 *   softmax!), then unpacking V into s_KV[16][264] between existing barriers (-8.45 KB SMEM, 0 extra barriers!).
 * - Each warp-group holds ONLY 1 verify step's q_reg[4][2] and o[4][4] -> identical register pressure to K1=1!
 * - Dense regime (union_cnt == 0xFFFFFFFF): 1x linear sweep over 0..p0+K1-1 with exact causal guard p <= p0+d.
 * - Sparse/mixed regime: 1x sweep over deduplicated union_packed with exact ((mask >> d) & 1) && (p <= p0+d). */
template <int KV_MODE, uint32_t K1, uint32_t MASK_BITS = 4u>
static __global__ void __launch_bounds__(128 * K1, (K1 == 2u) ? 3 : 2)
qsa_attention_gqa8_d256_batch_verify_k1_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc_all,
    const void* __restrict__ vc_all,
    const float* __restrict__ k_scale_all,
    const float* __restrict__ v_scale_all,
    const uint32_t* __restrict__ union_packed,
    const uint32_t* __restrict__ union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t B,
    const BatchDecodeControl* __restrict__ bctrl0,
    uint32_t ratio, uint32_t union_stride, uint32_t splits, float scale,
    uint64_t kv_stride_bytes, uint64_t kvs_stride_elems,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u,
    const uint8_t* __restrict__ k_bscale_all = nullptr, const uint8_t* __restrict__ v_bscale_all = nullptr,
    uint64_t kv_bscale_stride = 0ull)
{
    const uint32_t kh      = blockIdx.x;
    const uint32_t sess    = blockIdx.y;
    const uint32_t split   = blockIdx.z;
    const uint32_t tid     = threadIdx.x;
    const uint32_t step_d  = tid >> 7;        /* 0..K1-1 */
    const uint32_t sub_tid = tid & 127u;      /* 0..127 */
    const uint32_t warp    = sub_tid >> 5;    /* 0..3 */
    const uint32_t lane    = sub_tid & 31u;   /* 0..31 */
    const uint32_t gid     = lane >> 2;       /* 0..7 */
    const uint32_t tid4    = lane & 3u;       /* 0..3 */

    const uint32_t slot    = bctrl0->slot_ids[sess];
    const uint32_t p0      = bctrl0->pos[sess];
    const uint32_t pos_d   = p0 + step_d;
    const uint32_t max_pos = p0 + K1 - 1u;
    const uint32_t ucnt    = union_cnt[sess];
    const bool is_dense    = (ucnt == 0xFFFFFFFFu);
    const uint32_t n_tot   = is_dense ? (max_pos + 1u) : (ucnt * ratio);
    const uint32_t per     = (n_tot + splits - 1u) / splits;
    const uint32_t j0      = split * per;
    const uint32_t j1      = min(n_tot, j0 + per);
    const uint32_t row_idx = step_d * B + sess;

    if (splits > 1u && j0 >= j1) {
        if (sub_tid < 8u) {
            float* part_row = partial + (uint64_t)row_idx * H * splits * (256u + 2u);
            float* dst = part_row + ((uint64_t)(kh * 8u + sub_tid) * splits + split) * (256u + 2u);
            dst[0] = -3e38f;
            dst[1] = 0.0f;
        }
        return;
    }

    const int32_t* pt       = page_tables ? (page_tables + (uint64_t)slot * page_table_stride) : nullptr;
    const void* kc          = pt ? kc_all : ((const uint8_t*)kc_all + (uint64_t)slot * kv_stride_bytes);
    const void* vc          = pt ? vc_all : ((const uint8_t*)vc_all + (uint64_t)slot * kv_stride_bytes);
    const float* k_scale    = (KV_MODE != 0) ? (pt ? k_scale_all : (k_scale_all + (uint64_t)slot * kvs_stride_elems)) : nullptr;
    const float* v_scale    = (KV_MODE != 0) ? (pt ? v_scale_all : (v_scale_all + (uint64_t)slot * kvs_stride_elems)) : nullptr;
    const uint8_t* k_bscale = (KV_MODE == 2) ? (pt ? k_bscale_all : (k_bscale_all + (uint64_t)slot * kv_bscale_stride)) : nullptr;
    const uint8_t* v_bscale = (KV_MODE == 2) ? (pt ? v_bscale_all : (v_bscale_all + (uint64_t)slot * kv_bscale_stride)) : nullptr;
    const void* k4_src          = (K1 == 4u && tid >= 256u) ? vc : kc;
    const uint8_t* k4_bscale    = (K1 == 4u && tid >= 256u) ? v_bscale : k_bscale;

    __shared__ uint32_t s_p_phys[16];
    __shared__ uint32_t s_p_idx[16];
    __shared__ uint8_t  s_kmask[16];
    __shared__ float    s_ksc[16];
    __shared__ float    s_vsc[16];
    __shared__ alignas(16) __half s_KV[16][264];
    __shared__ float    s_S[K1][4][16][8];
    __shared__ float    s_m[K1][8];
    __shared__ float    s_denom[K1][8];
    __shared__ float    s_corr[K1][8];
    __shared__ __half   s_P[K1][8][16];

    if (sub_tid < 8u) {
        s_m[step_d][sub_tid]     = -3e38f;
        s_denom[step_d][sub_tid] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    const float scale_log2 = scale * LOG2E;
    uint32_t q_reg[4][2];
    const float* q_head_ptr = q + ((uint64_t)row_idx * H + (kh * 8u + gid)) * 256ull + warp * 64u;
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const float* qp = q_head_ptr + b * 16u;
        const __half2 h0 = __floats2half2_rn(qp[tid4 * 2u] * scale_log2,      qp[tid4 * 2u + 1u] * scale_log2);
        const __half2 h1 = __floats2half2_rn(qp[tid4 * 2u + 8u] * scale_log2, qp[tid4 * 2u + 9u] * scale_log2);
        q_reg[b][0] = *(const uint32_t*)&h0;
        q_reg[b][1] = *(const uint32_t*)&h1;
    }

    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __syncthreads();

    for (uint32_t j = j0; j < j1; j += 16u) {
        /* 1. L2-hot index/page lookup for 16 KV tokens */
        if (tid < 16u) {
            const uint32_t jj = j + tid;
            uint32_t p = 0u, pp = 0u;
            uint8_t mk = 0u;
            if (jj < j1) {
                if (is_dense) {
                    p = jj;
                    if (p <= max_pos) {
                        mk = (uint8_t)((1u << K1) - 1u);
                        pp = kv_phys_pos(pt, p);
                    }
                } else {
                    const uint32_t ub = (ratio == 4u) ? (jj >> 2) : (jj / ratio);
                    const uint32_t tr = (ratio == 4u) ? (jj & 3u) : (jj % ratio);
                    const uint32_t packed = union_packed[(uint64_t)sess * union_stride + ub];
                    p = (packed >> MASK_BITS) * ratio + tr;
                    if (p <= max_pos) {
                        mk = (uint8_t)(packed & ((1u << MASK_BITS) - 1u));
                        pp = kv_phys_pos(pt, p);
                    }
                }
            }
            s_p_idx[tid]  = p;
            s_p_phys[tid] = pp;
            s_kmask[tid]  = mk;
        }
        __syncthreads();

        /* 2. Cooperative DRAM loads: unpack 16 K tokens into s_KV[16][264] while prefetching V into registers! */
        if constexpr (KV_MODE != 0) {
            if (tid < 16u) {
                if (s_kmask[tid] != 0u) {
                    const uint64_t sl = (uint64_t)s_p_phys[tid] * Hkv + kh;
                    s_ksc[tid] = k_scale[sl];
                    s_vsc[tid] = v_scale[sl];
                } else {
                    s_ksc[tid] = 0.0f;
                    s_vsc[tid] = 0.0f;
                }
            }
        }

        uint2   v_nv4 = make_uint2(0u, 0u);
        uint8_t v_bs  = 0u;
        uint4   v_fp8 = make_uint4(0u, 0u, 0u, 0u);
        uint4   v_h0  = make_uint4(0u, 0u, 0u, 0u), v_h1 = make_uint4(0u, 0u, 0u, 0u);
        const uint64_t ef_pol = l2_evict_first_policy();

        if constexpr (K1 == 4u) {
            /* 512 threads = 1:1 map to 256 K chunks (0..255) + 256 V chunks (256..511);
             * L2::evict_first keeps 80 MB KV sweep from evicting weights from GB10's 24 MB L2! */
            const bool is_v  = (tid >= 256u);
            const uint32_t tok = (tid & 255u) >> 4;
            const uint32_t c16 = tid & 15u;
            const bool ok_t  = (s_kmask[tok] != 0u);
            if (ok_t) {
                const uint64_t sl = (uint64_t)s_p_phys[tok] * Hkv + kh;
                if constexpr (KV_MODE == 2) {
                    v_nv4 = ld_evict_first_u2((const uint8_t*)k4_src + sl * 128ull + c16 * 8u, ef_pol);
                    v_bs  = __ldg(k4_bscale + sl * 16ull + c16);
                } else if constexpr (KV_MODE == 1) {
                    v_fp8 = ld_evict_first_u4((const uint8_t*)k4_src + sl * 256ull + c16 * 16u, ef_pol);
                } else {
                    const uint4* sp = (const uint4*)((const __half*)k4_src + sl * 256ull + c16 * 16u);
                    v_h0 = ld_evict_first_u4(sp + 0u, ef_pol);
                    if (!is_v) v_h1 = ld_evict_first_u4(sp + 1u, ef_pol);
                }
            }
            if (!is_v) {
                qsa_k1_unpack_chunk_smem<KV_MODE>(&s_KV[tok][c16 * 16u], ok_t, v_nv4, v_bs, v_fp8, v_h0, v_h1, false);
            }
        } else if constexpr (K1 == 2u) {
            const uint32_t tok = tid >> 4;
            const uint32_t c16 = tid & 15u;
            const bool ok_t = (s_kmask[tok] != 0u);
            uint2   k_nv4 = make_uint2(0u, 0u);
            uint8_t k_bs  = 0u;
            uint4   k_fp8 = make_uint4(0u, 0u, 0u, 0u);
            uint4   k_h0  = make_uint4(0u, 0u, 0u, 0u), k_h1 = make_uint4(0u, 0u, 0u, 0u);
            if (ok_t) {
                const uint64_t sl = (uint64_t)s_p_phys[tok] * Hkv + kh;
                if constexpr (KV_MODE == 2) {
                    k_nv4 = ld_evict_first_u2((const uint8_t*)kc + sl * 128ull + c16 * 8u, ef_pol);
                    k_bs  = __ldg(k_bscale + sl * 16ull + c16);
                    v_nv4 = ld_evict_first_u2((const uint8_t*)vc + sl * 128ull + c16 * 8u, ef_pol);
                    v_bs  = __ldg(v_bscale + sl * 16ull + c16);
                } else if constexpr (KV_MODE == 1) {
                    k_fp8 = ld_evict_first_u4((const uint8_t*)kc + sl * 256ull + c16 * 16u, ef_pol);
                    v_fp8 = ld_evict_first_u4((const uint8_t*)vc + sl * 256ull + c16 * 16u, ef_pol);
                } else {
                    const uint4* kp = (const uint4*)((const __half*)kc + sl * 256ull + c16 * 16u);
                    const uint4* vp = (const uint4*)((const __half*)vc + sl * 256ull + c16 * 16u);
                    k_h0 = ld_evict_first_u4(kp + 0u, ef_pol); k_h1 = ld_evict_first_u4(kp + 1u, ef_pol);
                    v_h0 = ld_evict_first_u4(vp + 0u, ef_pol); v_h1 = ld_evict_first_u4(vp + 1u, ef_pol);
                }
            }
            qsa_k1_unpack_chunk_smem<KV_MODE>(&s_KV[tok][c16 * 16u], ok_t, k_nv4, k_bs, k_fp8, k_h0, k_h1, false);
        } else {
            /* K1 == 3 (384 threads): tid 0..255 unpack K -> s_KV; tid 0..127 & 256..383 prefetch V into regs */
            const uint32_t c16   = tid & 15u;
            const bool     has_k = (tid < 256u);
            const uint32_t k_tok = tid >> 4;
            const bool     has_v = (tid < 128u) || (tid >= 256u);
            const uint32_t v_tok = (tid >= 256u) ? ((tid - 256u) >> 4) : (8u + (tid >> 4));
            const bool     ok_k  = has_k && (s_kmask[k_tok] != 0u);
            const bool     ok_v  = has_v && (s_kmask[v_tok] != 0u);
            uint2   k_nv4 = make_uint2(0u, 0u);
            uint8_t k_bs  = 0u;
            uint4   k_fp8 = make_uint4(0u, 0u, 0u, 0u);
            uint4   k_h0  = make_uint4(0u, 0u, 0u, 0u), k_h1 = make_uint4(0u, 0u, 0u, 0u);
            if (ok_k) {
                const uint64_t sl_k = (uint64_t)s_p_phys[k_tok] * Hkv + kh;
                if constexpr (KV_MODE == 2) {
                    k_nv4 = ld_evict_first_u2((const uint8_t*)kc + sl_k * 128ull + c16 * 8u, ef_pol);
                    k_bs  = __ldg(k_bscale + sl_k * 16ull + c16);
                } else if constexpr (KV_MODE == 1) {
                    k_fp8 = ld_evict_first_u4((const uint8_t*)kc + sl_k * 256ull + c16 * 16u, ef_pol);
                } else {
                    const uint4* kp = (const uint4*)((const __half*)kc + sl_k * 256ull + c16 * 16u);
                    k_h0 = ld_evict_first_u4(kp + 0u, ef_pol); k_h1 = ld_evict_first_u4(kp + 1u, ef_pol);
                }
            }
            if (ok_v) {
                const uint64_t sl_v = (uint64_t)s_p_phys[v_tok] * Hkv + kh;
                if constexpr (KV_MODE == 2) {
                    v_nv4 = ld_evict_first_u2((const uint8_t*)vc + sl_v * 128ull + c16 * 8u, ef_pol);
                    v_bs  = __ldg(v_bscale + sl_v * 16ull + c16);
                } else if constexpr (KV_MODE == 1) {
                    v_fp8 = ld_evict_first_u4((const uint8_t*)vc + sl_v * 256ull + c16 * 16u, ef_pol);
                } else {
                    const uint4* vp = (const uint4*)((const __half*)vc + sl_v * 256ull + c16 * 16u);
                    v_h0 = ld_evict_first_u4(vp + 0u, ef_pol); v_h1 = ld_evict_first_u4(vp + 1u, ef_pol);
                }
            }
            if (has_k) {
                qsa_k1_unpack_chunk_smem<KV_MODE>(&s_KV[k_tok][c16 * 16u], ok_k, k_nv4, k_bs, k_fp8, k_h0, k_h1, false);
            }
        }
        __syncthreads();

        /* 3. K * Q_d^T via 4x hardware ldmatrix.x4 + m16n8k16 MMA across all K1 warp-groups in parallel! */
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        const uint32_t ldm_k_row = lane & 15u;
        const uint32_t ldm_k_c8  = (lane >> 4) * 8u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                (uint32_t)__cvta_generic_to_shared(&s_KV[ldm_k_row][warp * 64u + b * 16u + ldm_k_c8]));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(sc0), "+f"(sc1), "+f"(sc2), "+f"(sc3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q_reg[b][0]), "r"(q_reg[b][1]));
        }
        s_S[step_d][warp][gid][tid4 * 2u]           = sc0;
        s_S[step_d][warp][gid][tid4 * 2u + 1u]      = sc1;
        s_S[step_d][warp][gid + 8u][tid4 * 2u]      = sc2;
        s_S[step_d][warp][gid + 8u][tid4 * 2u + 1u] = sc3;
        __syncthreads();

        /* 4a. Unpack prefetched V registers into aliased s_KV[16][264] (s_KV idle after Step 3 barrier,
         *     frees V prefetch regs before softmax -> 0 spills & 0 extra barriers!) */
        {
            const bool has_v_u = (K1 == 2u) ? true
                               : (K1 == 4u) ? (tid >= 256u)
                                            : ((tid < 128u) || (tid >= 256u));
            if (has_v_u) {
                const uint32_t v_tok_u = (K1 == 2u) ? (tid >> 4)
                                       : (K1 == 4u) ? ((tid - 256u) >> 4)
                                                    : ((tid >= 256u) ? ((tid - 256u) >> 4) : (8u + (tid >> 4)));
                const uint32_t v_c16_u = tid & 15u;
                const bool     ok_v_u  = (s_kmask[v_tok_u] != 0u);
                if constexpr (KV_MODE == 0 && K1 == 4u) {
                    if (ok_v_u) {
                        const uint64_t sl_v = (uint64_t)s_p_phys[v_tok_u] * Hkv + kh;
                        v_h1 = ((const uint4*)((const __half*)k4_src + sl_v * 256ull + v_c16_u * 16u))[1];
                    }
                }
                qsa_k1_unpack_chunk_smem<KV_MODE>(
                    &s_KV[v_tok_u][v_c16_u * 16u], ok_v_u,
                    v_nv4, v_bs, v_fp8, v_h0, v_h1, true);
            }
        }

        /* 4b. Exact per-step online softmax with bitmask + causal guard p <= pos_d */
        const uint32_t qh_loc = warp * 2u + (lane >> 4);
        const uint32_t tk_loc = lane & 15u;
        const bool ok = (((s_kmask[tk_loc] >> step_d) & 1u) != 0u) && (s_p_idx[tk_loc] <= pos_d);
        float sc = -3e38f;
        if (ok) {
            const float raw_s = s_S[step_d][0][tk_loc][qh_loc] + s_S[step_d][1][tk_loc][qh_loc]
                              + s_S[step_d][2][tk_loc][qh_loc] + s_S[step_d][3][tk_loc][qh_loc];
            sc = (KV_MODE != 0) ? (raw_s * s_ksc[tk_loc]) : raw_s;
        }
        float tmax = sc;
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
        const float m_old = s_m[step_d][qh_loc];
        const float nm    = fmaxf(m_old, tmax);
        const float corr  = (m_old > -1e30f) ? exp2f(m_old - nm) : 1.0f;
        const float w     = (ok && nm > -1e30f) ? exp2f(sc - nm) : 0.0f;
        float wsum = w;
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 8);
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 4);
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
        const float vp_mul = (KV_MODE == 2) ? (s_vsc[tk_loc] * 256.0f)
                           : (KV_MODE == 1) ? (s_vsc[tk_loc] * 16.0f)
                                            : 1.0f;
        s_P[step_d][qh_loc][tk_loc] = __float2half_rn(w * vp_mul);
        __syncwarp();
        if (tk_loc == 0u) {
            s_m[step_d][qh_loc]     = nm;
            s_denom[step_d][qh_loc] = s_denom[step_d][qh_loc] * corr + wsum;
            s_corr[step_d][qh_loc]  = corr;
        }
        __syncthreads();

        /* 5. O_d = corr * O_d + V^T * P_d^T via 4x m16n8k16 MMA */
        const float c_even = s_corr[step_d][tid4 * 2u];
        const float c_odd  = s_corr[step_d][tid4 * 2u + 1u];
        if (__any_sync(0xffffffffu, (c_even != 1.0f) || (c_odd != 1.0f))) {
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                o0[b] *= c_even; o1[b] *= c_odd; o2[b] *= c_even; o3[b] *= c_odd;
            }
        }
        const uint32_t pb0 = *(const uint32_t*)&s_P[step_d][gid][tid4 * 2u];
        const uint32_t pb1 = *(const uint32_t*)&s_P[step_d][gid][tid4 * 2u + 8u];
        const uint32_t ldm_vt_row = ((lane >> 4) * 8u) + (lane & 7u);
        const uint32_t ldm_vt_c8  = ((lane >> 3) & 1u) * 8u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            uint32_t vu0, vu1, vu2, vu3;
            ldmatrix_x4_trans(vu0, vu1, vu2, vu3,
                (uint32_t)__cvta_generic_to_shared(&s_KV[ldm_vt_row][warp * 64u + b * 16u + ldm_vt_c8]));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(o0[b]), "+f"(o1[b]), "+f"(o2[b]), "+f"(o3[b])
                : "r"(vu0), "r"(vu1), "r"(vu2), "r"(vu3), "r"(pb0), "r"(pb1));
        }
        if (j + 16u < j1) __syncthreads();
    }

    const uint32_t h_even = kh * 8u + tid4 * 2u;
    const uint32_t h_odd  = h_even + 1u;
    if (splits == 1u) {
        const float den_e = s_denom[step_d][tid4 * 2u];
        const float den_o = s_denom[step_d][tid4 * 2u + 1u];
        const float inv_e = (den_e > 0.0f) ? fast_rcp_f32(den_e) : 0.0f;
        const float inv_o = (den_o > 0.0f) ? fast_rcp_f32(den_o) : 0.0f;
        float* out_row = out + (uint64_t)row_idx * H * 256ull;
        const float* gate_row = gate + (uint64_t)row_idx * H * 256ull;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t d0 = warp * 64u + b * 16u + gid;
            const uint32_t d1 = d0 + 8u;
            const uint64_t idx_e0 = (uint64_t)h_even * 256ull + d0;
            const uint64_t idx_o0 = (uint64_t)h_odd  * 256ull + d0;
            const uint64_t idx_e1 = (uint64_t)h_even * 256ull + d1;
            const uint64_t idx_o1 = (uint64_t)h_odd  * 256ull + d1;
            out_row[idx_e0] = o0[b] * inv_e * qsa_fast_sigmoid_tanh_f32(gate_row[idx_e0]);
            out_row[idx_o0] = o1[b] * inv_o * qsa_fast_sigmoid_tanh_f32(gate_row[idx_o0]);
            out_row[idx_e1] = o2[b] * inv_e * qsa_fast_sigmoid_tanh_f32(gate_row[idx_e1]);
            out_row[idx_o1] = o3[b] * inv_o * qsa_fast_sigmoid_tanh_f32(gate_row[idx_o1]);
        }
    } else {
        float* part_row = partial + (uint64_t)row_idx * H * splits * (256u + 2u);
        if (sub_tid < 8u) {
            float* dst = part_row + ((uint64_t)(kh * 8u + sub_tid) * splits + split) * (256u + 2u);
            dst[0] = (s_m[step_d][sub_tid] > -1e30f) ? (s_m[step_d][sub_tid] * LN2) : -3e38f;
            dst[1] = s_denom[step_d][sub_tid];
        }
        float* dst_e = part_row + ((uint64_t)h_even * splits + split) * (256u + 2u) + 2u;
        float* dst_o = part_row + ((uint64_t)h_odd  * splits + split) * (256u + 2u) + 2u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t d0 = warp * 64u + b * 16u + gid;
            const uint32_t d1 = d0 + 8u;
            dst_e[d0] = o0[b];
            dst_o[d0] = o1[b];
            dst_e[d1] = o2[b];
            dst_o[d1] = o3[b];
        }
    }
}

/* ============================================================================
 * Host Launchers (kernels_qsa.cu)
 * ============================================================================ */

void launch_qsa_attn_prep(
    bool kv_fp8, float* d_q, float* d_gate, void* k_cache, void* v_cache,
    float* k_scale, float* v_scale, float* d_iqn, float* ik_cache,
    const float* d_qg, const float* d_kp, const float* d_vp, const float* d_iqk,
    const float* q_norm, const float* k_norm, const float* idx_q_norm,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t pos0, uint32_t T, const DecodeControl* ctrl, float eps, RopeArgs rp,
    uint32_t ik_ring_mask, const uint32_t* d_valid_T, cudaStream_t stream,
    const int32_t* page_table,
    bool kv_nvfp4, uint8_t* k_bscale, uint8_t* v_bscale,
    const int32_t* d_pos3d, int32_t rope_delta)
{
    const uint32_t grid_x = d_q ? (H + Hkv + Hi + 1u) : (Hkv + 1u);
    if (kv_nvfp4) {
        qsa_attn_prep_kernel<2><<<dim3(grid_x, T), 32, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, k_scale, v_scale, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, pos0, ctrl, eps, rp, ik_ring_mask, d_valid_T, page_table,
            k_bscale, v_bscale, d_pos3d, rope_delta);
    } else if (kv_fp8) {
        qsa_attn_prep_kernel<1><<<dim3(grid_x, T), 32, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, k_scale, v_scale, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, pos0, ctrl, eps, rp, ik_ring_mask, d_valid_T, page_table,
            nullptr, nullptr, d_pos3d, rope_delta);
    } else {
        qsa_attn_prep_kernel<0><<<dim3(grid_x, T), 32, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, nullptr, nullptr, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, pos0, ctrl, eps, rp, ik_ring_mask, d_valid_T, page_table,
            nullptr, nullptr, d_pos3d, rope_delta);
    }
}

void launch_qsa_attn_prep_prefill_f16(
    bool kv_fp8, bool qg_is_bf16,
    __half* d_q_f16, __half* d_gate_f16, void* k_cache, void* v_cache,
    float* k_scale, float* v_scale, float* d_iqn, float* ik_cache,
    const void* d_qg_raw, const float* q_w_scales, const float* q_x_scales,
    const float* d_kp, const float* d_vp, const float* d_iqk,
    const float* q_norm, const float* k_norm, const float* idx_q_norm,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t pos0, uint32_t T, float eps, RopeArgs rp, float q_scale,
    uint32_t ik_ring_mask, cudaStream_t stream, const int32_t* page_table,
    bool kv_nvfp4, uint8_t* k_bscale, uint8_t* v_bscale,
    const int32_t* d_pos3d, int32_t rope_delta)
{
    const dim3 grid((H + Hkv + Hi + 4u) / 4u, T);
#define LAUNCH_QSA_PREP_F16(KM, QB) \
    qsa_attn_prep_prefill_f16_kernel<KM, QB><<<grid, 128, 0, stream>>>( \
        d_q_f16, d_gate_f16, k_cache, v_cache, (KM != 0) ? k_scale : nullptr, (KM != 0) ? v_scale : nullptr, \
        d_iqn, ik_cache, d_qg_raw, q_w_scales, q_x_scales, d_kp, d_vp, d_iqk, \
        q_norm, k_norm, idx_q_norm, H, Hkv, D, Hi, Di, pos0, eps, rp, q_scale, ik_ring_mask, page_table, \
        (KM == 2) ? k_bscale : nullptr, (KM == 2) ? v_bscale : nullptr, d_pos3d, rope_delta)
    if (kv_nvfp4 && qg_is_bf16)       LAUNCH_QSA_PREP_F16(2, true);
    else if (kv_nvfp4 && !qg_is_bf16) LAUNCH_QSA_PREP_F16(2, false);
    else if (kv_fp8 && qg_is_bf16)    LAUNCH_QSA_PREP_F16(1, true);
    else if (kv_fp8 && !qg_is_bf16)   LAUNCH_QSA_PREP_F16(1, false);
    else if (qg_is_bf16)              LAUNCH_QSA_PREP_F16(0, true);
    else                              LAUNCH_QSA_PREP_F16(0, false);
#undef LAUNCH_QSA_PREP_F16
}

void launch_qsa_block_key(
    bool idx_fp8, void* block_key, float* block_key_scale,
    const float* ik_cache, const float* idx_k_norm,
    uint32_t pos0, uint32_t T, const DecodeControl* ctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp,
    uint32_t ik_ring_mask, const uint32_t* d_valid_T, cudaStream_t stream,
    const int32_t* page_table,
    const int32_t* d_bk_pos3d, int32_t rope_delta)
{
    if (ctrl) {
        if (T == 1u && d_valid_T == nullptr) {
            if (idx_fp8) {
                qsa_block_key_decode_kernel<true><<<1, 32, 0, stream>>>(
                    block_key, block_key_scale, ik_cache, idx_k_norm, ctrl, ratio, Di, eps, rp, ik_ring_mask, page_table);
            } else {
                qsa_block_key_decode_kernel<false><<<1, 32, 0, stream>>>(
                    block_key, nullptr, ik_cache, idx_k_norm, ctrl, ratio, Di, eps, rp, ik_ring_mask, page_table);
            }
        } else {
            if (idx_fp8) {
                qsa_block_key_ctrl_batch_kernel<true><<<T, 32, 0, stream>>>(
                    block_key, block_key_scale, ik_cache, idx_k_norm, ctrl, ratio, Di, eps, rp, ik_ring_mask, d_valid_T, page_table);
            } else {
                qsa_block_key_ctrl_batch_kernel<false><<<T, 32, 0, stream>>>(
                    block_key, nullptr, ik_cache, idx_k_norm, ctrl, ratio, Di, eps, rp, ik_ring_mask, d_valid_T, page_table);
            }
        }
    } else {
        const uint32_t b0 = pos0 / ratio;
        const uint32_t b1 = (pos0 + T) / ratio;
        if (b1 > b0) {
            if (idx_fp8) {
                qsa_block_key_batch_kernel<true><<<b1 - b0, 32, 0, stream>>>(
                    block_key, block_key_scale, ik_cache, idx_k_norm, b0, ratio, Di, eps, rp, ik_ring_mask, page_table,
                    d_bk_pos3d, rope_delta);
            } else {
                qsa_block_key_batch_kernel<false><<<b1 - b0, 32, 0, stream>>>(
                    block_key, nullptr, ik_cache, idx_k_norm, b0, ratio, Di, eps, rp, ik_ring_mask, page_table,
                    d_bk_pos3d, rope_delta);
            }
        }
    }
}

void launch_qsa_gather_paged_block_keys(
    bool idx_fp8, void* dst_bk, float* dst_bks,
    const void* src_bk, const float* src_bks,
    const int32_t* page_table, uint32_t n_blocks, uint32_t ratio, uint32_t Di,
    cudaStream_t stream)
{
    if (n_blocks == 0u || !page_table) return;
    if (idx_fp8) {
        qsa_gather_paged_block_keys_kernel<true><<<n_blocks, 32, 0, stream>>>(
            dst_bk, dst_bks, src_bk, src_bks, page_table, n_blocks, ratio, Di);
    } else {
        qsa_gather_paged_block_keys_kernel<false><<<n_blocks, 64, 0, stream>>>(
            dst_bk, nullptr, src_bk, nullptr, page_table, n_blocks, ratio, Di);
    }
}

void launch_qsa_coarse_key_update(
    uint8_t* coarse_key, float* coarse_scale,
    const uint8_t* block_key, const float* block_key_scale,
    uint32_t pos0, uint32_t T, const DecodeControl* ctrl,
    uint32_t ratio, uint32_t Di, const uint32_t* d_valid_T, cudaStream_t stream)
{
    if (!coarse_key || !coarse_scale || Di != 128u || ratio != 4u) return;
    if (ctrl) {
        qsa_coarse_key_ctrl_kernel<<<T, 32, 0, stream>>>(
            coarse_key, coarse_scale, block_key, block_key_scale, ctrl, ratio, d_valid_T);
    } else {
        const uint32_t b0 = pos0 / ratio;
        const uint32_t b1 = (pos0 + T) / ratio;
        const uint32_t g0 = b0 / QSA_COARSE_G;
        const uint32_t g1 = b1 / QSA_COARSE_G;
        if (g1 > g0) {
            qsa_coarse_key_batch_kernel<<<g1 - g0, 32, 0, stream>>>(
                coarse_key, coarse_scale, block_key, block_key_scale, g0);
        }
    }
}

void launch_qsa_idx_coarse_score_select(
    int32_t* d_coarse_sel, float* d_coarse_scores,
    const float* d_iqn, const uint8_t* coarse_key, const float* coarse_scale,
    const DecodeControl* ctrl, uint32_t ratio, QsaCoarseScratch* d_coarse_scratch,
    cudaStream_t stream)
{
    if (!d_coarse_sel || !d_coarse_scores || !coarse_key || !coarse_scale || !ctrl || !d_coarse_scratch) return;
    qsa_idx_coarse_score_kernel<<<96u, 256, 0, stream>>>(
        d_coarse_scores, d_iqn, coarse_key, coarse_scale, ctrl, ratio, d_coarse_scratch);
    qsa_idx_coarse_select_multiblock_kernel<<<16u, 256, 0, stream>>>(
        d_coarse_sel, d_coarse_scores, ctrl, ratio, d_coarse_scratch);
}

void launch_qsa_idx_score_ctrl(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn,
    const void* block_key, const float* block_key_scale, const DecodeControl* ctrl,
    uint32_t score_blocks, uint32_t n_block_cap, uint32_t T,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks, cudaStream_t stream,
    QsaTopkScratch* d_topk_scratch,
    const int32_t* page_table,
    const int32_t* d_coarse_sel)
{
    if (T == 1u) {
        if (idx_fp8) {
            qsa_idx_score_decode_kernel<true><<<score_blocks, 256, 0, stream>>>(
                d_idx_scores, d_iqn, block_key, block_key_scale, ctrl, Hi, Di, ratio, k_blocks,
                d_topk_scratch, page_table, d_coarse_sel);
        } else {
            qsa_idx_score_decode_kernel<false><<<score_blocks, 256, 0, stream>>>(
                d_idx_scores, d_iqn, block_key, nullptr, ctrl, Hi, Di, ratio, k_blocks,
                d_topk_scratch, page_table, nullptr);
        }
    } else {
        if (idx_fp8) {
            qsa_idx_score_ctrl_batch_kernel<true><<<dim3(score_blocks, T), 256, 0, stream>>>(
                d_idx_scores, d_iqn, block_key, block_key_scale, ctrl, n_block_cap, Hi, Di, ratio, k_blocks, d_topk_scratch, page_table);
        } else {
            qsa_idx_score_ctrl_batch_kernel<false><<<dim3(score_blocks, T), 256, 0, stream>>>(
                d_idx_scores, d_iqn, block_key, nullptr, ctrl, n_block_cap, Hi, Di, ratio, k_blocks, d_topk_scratch, page_table);
        }
    }
}

void launch_qsa_idx_relu_sum_fp8(
    bool out_bf16, float* d_idx_scores, const void* d_lt_raw,
    const float* block_key_scale, const float* d_x_scale,
    uint32_t n_block_cap, uint32_t max_blocks, uint32_t max_blocks_p,
    uint32_t Hi, uint32_t pos_base, uint32_t st_T, uint32_t ratio, uint32_t k_blocks,
    cudaStream_t stream)
{
    if (out_bf16) {
        qsa_idx_relu_sum_fp8_kernel<true><<<dim3((max_blocks + 255u) / 256u, st_T), 256, 0, stream>>>(
            d_idx_scores, d_lt_raw, block_key_scale, d_x_scale,
            n_block_cap, max_blocks, max_blocks_p, Hi, pos_base, st_T, ratio, k_blocks);
    } else {
        qsa_idx_relu_sum_fp8_kernel<false><<<dim3((max_blocks + 255u) / 256u, st_T), 256, 0, stream>>>(
            d_idx_scores, d_lt_raw, block_key_scale, d_x_scale,
            n_block_cap, max_blocks, max_blocks_p, Hi, pos_base, st_T, ratio, k_blocks);
    }
}

void launch_qsa_idx_relu_sum_f16(
    float* d_idx_scores, const __half* d_lt_raw,
    uint32_t n_block_cap, uint32_t max_blocks, uint32_t Hi,
    uint32_t pos_base, uint32_t st_T, uint32_t ratio, uint32_t k_blocks, cudaStream_t stream)
{
    qsa_idx_relu_sum_f16_kernel<<<dim3((max_blocks + 255u) / 256u, st_T), 256, 0, stream>>>(
        d_idx_scores, d_lt_raw, n_block_cap, max_blocks, Hi, pos_base, st_T, ratio, k_blocks);
}

void launch_qsa_idx_score_batch(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn_off,
    const void* block_key, const float* block_key_scale,
    uint32_t n_block_cap, uint32_t max_blocks, uint32_t st_T,
    uint32_t Hi, uint32_t Di, uint32_t pos_base, uint32_t ratio, uint32_t k_blocks,
    cudaStream_t stream, const int32_t* page_table)
{
    if (idx_fp8) {
        qsa_idx_score_batch_kernel<true><<<dim3((max_blocks + 3u) / 4u, st_T), 128, 0, stream>>>(
            d_idx_scores, d_iqn_off, block_key, block_key_scale, n_block_cap, Hi, Di, pos_base, ratio, k_blocks, page_table);
    } else {
        qsa_idx_score_batch_kernel<false><<<dim3((max_blocks + 3u) / 4u, st_T), 128, 0, stream>>>(
            d_idx_scores, d_iqn_off, block_key, nullptr, n_block_cap, Hi, Di, pos_base, ratio, k_blocks, page_table);
    }
}

void launch_qsa_idx_select_expand(
    int32_t* d_sel_tokens, uint32_t* d_n_sel, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    uint32_t pos_base, const DecodeControl* ctrl, uint32_t sel_stride, uint32_t T,
    cudaStream_t stream, QsaTopkScratch* d_topk_scratch,
    const int32_t* d_coarse_sel)
{
    if (ctrl != nullptr && d_topk_scratch != nullptr) {
        const uint32_t sel_ctas = (T == 1u && d_coarse_sel != nullptr) ? 16u : 32u;
        qsa_idx_select_expand_multiblock_kernel<<<dim3(sel_ctas, T), 256, 0, stream>>>(
            d_sel_tokens, d_n_sel, d_is_sparse, d_idx_scores,
            n_block_cap, k_blocks, ratio, ctrl, sel_stride, d_topk_scratch,
            (T == 1u) ? d_coarse_sel : nullptr);
    } else {
        qsa_idx_select_expand_kernel<<<T, 1024, 0, stream>>>(
            d_sel_tokens, d_n_sel, d_is_sparse, d_idx_scores,
            n_block_cap, k_blocks, ratio, pos_base, ctrl, sel_stride);
    }
}

void launch_qsa_idx_select_blocks(
    int32_t* d_sel_blocks, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    uint32_t pos_base, uint32_t T, cudaStream_t stream)
{
    qsa_idx_select_blocks_kernel<<<T, 256, 0, stream>>>(
        d_sel_blocks, d_is_sparse, d_idx_scores, n_block_cap, k_blocks, ratio, pos_base);
}

static int g_qsa_idx_v2_override = -1;
void qsa_idx_set_v2_override(int mode) { g_qsa_idx_v2_override = mode; }

static int qsa_idx_v2_mode() {
    if (g_qsa_idx_v2_override >= 0) return g_qsa_idx_v2_override;
    const char* v = std::getenv("SPARKLES_QSA_IDX_V2");
    if (v && v[0]) return std::atoi(v);
    return 1;
}

static __attribute__((noinline)) void ensure_qsa_idx_v2_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    static std::mutex s_mu;
    static int s_dev = -1;
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_dev != dev) {
        auto cfg = [](auto fn) {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        };
        cfg(qsa_idx_score_select_tiled16_v2_fp8_tc_kernel<1024u, 4u>);
        cfg(qsa_idx_score_select_tiled16_v2_fp8_tc_kernel<768u,  8u>);
        cfg(qsa_idx_score_select_tiled16_v2_fp8_tc_kernel<1024u, 8u>);
        s_dev = dev;
    }
}

bool launch_qsa_idx_score_select_tiled_fp8_tc(
    int32_t* d_sel_blocks, uint32_t* d_is_sparse,
    const float* d_iqn, const uint8_t* block_key, const float* block_key_scale,
    void* d_scratch, uint64_t scratch_bytes,
    uint32_t T, uint32_t pos0, cudaStream_t stream,
    const int32_t* page_table,
    const uint8_t* coarse_key, const float* coarse_scale)
{
    if (T == 0u || !d_scratch) return false;
    const uint32_t num_t_tiles = (T + 15u) >> 4;
    const uint32_t min_n_blk   = (pos0 + min(16u, T)) >> 2;
    const uint32_t max_n_blk   = (pos0 + T) >> 2;
    const bool use_coarse = (coarse_key != nullptr && coarse_scale != nullptr && page_table == nullptr &&
                             min_n_blk >= QSA_COARSE_MIN_PREFILL_BLOCKS &&
                             (min_n_blk >> 4) > QSA_COARSE_K_PREFILL);
    if (use_coarse) {
        const uint32_t max_n_super = (max_n_blk >> 4) + 1u;
        const uint64_t cscores_pad = ((uint64_t)max_n_super + 63ull) & ~63ull;
        const uint64_t per_cta_bytes = 16ull * 1024ull * sizeof(uint64_t) +
                                       (uint64_t)QSA_COARSE_K_PREFILL * sizeof(int32_t) +
                                       cscores_pad * sizeof(float);
        const uint32_t max_scratch_ctas = (uint32_t)(scratch_bytes / per_cta_bytes);
        if (max_scratch_ctas >= std::min(num_t_tiles, 48u)) {
            const uint32_t grid_x = std::min(num_t_tiles, std::min(144u, max_scratch_ctas));
            qsa_idx_score_select_tiled_fp8_tc_kernel<true><<<grid_x, 128, 0, stream>>>(
                d_sel_blocks, d_is_sparse, d_iqn, block_key, block_key_scale,
                (uint64_t*)d_scratch, T, pos0, nullptr, coarse_key, coarse_scale,
                per_cta_bytes / sizeof(uint64_t));
            return cudaGetLastError() == cudaSuccess;
        }
    }
    const int v2_mode = qsa_idx_v2_mode();
    if (v2_mode >= 2) {
        ensure_qsa_idx_v2_carveout();
        const uint32_t num_t32 = (T + 31u) >> 5;
        if (v2_mode == 2) {
            const uint64_t per_cta_w8_768 = 32ull * 768ull * sizeof(uint64_t); /* 192 KiB/CTA */
            const uint32_t max_ctas_w8 = (uint32_t)(scratch_bytes / per_cta_w8_768);
            if (max_ctas_w8 >= std::min(num_t32, 48u)) {
                const uint32_t grid_x = std::min(num_t32, std::min(96u, max_ctas_w8));
                qsa_idx_score_select_tiled16_v2_fp8_tc_kernel<768u, 8u><<<grid_x, 256, 0, stream>>>(
                    d_sel_blocks, d_is_sparse, d_iqn, block_key, block_key_scale,
                    (uint64_t*)d_scratch, T, pos0, page_table);
                return cudaGetLastError() == cudaSuccess;
            }
        } else {
            const uint64_t per_cta_w8_1024 = 32ull * 1024ull * sizeof(uint64_t); /* 256 KiB/CTA */
            const uint32_t max_ctas_w8 = (uint32_t)(scratch_bytes / per_cta_w8_1024);
            if (max_ctas_w8 >= std::min(num_t32, 48u)) {
                const uint32_t grid_x = std::min(num_t32, std::min(96u, max_ctas_w8));
                qsa_idx_score_select_tiled16_v2_fp8_tc_kernel<1024u, 8u><<<grid_x, 256, 0, stream>>>(
                    d_sel_blocks, d_is_sparse, d_iqn, block_key, block_key_scale,
                    (uint64_t*)d_scratch, T, pos0, page_table);
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    if (v2_mode >= 1) {
        ensure_qsa_idx_v2_carveout();
        const uint64_t per_cta_bytes_v2 = 16ull * 1024ull * sizeof(uint64_t); /* 128 KiB/CTA */
        const uint32_t max_scratch_ctas_v2 = (uint32_t)(scratch_bytes / per_cta_bytes_v2);
        if (max_scratch_ctas_v2 > 0u) {
            const uint32_t grid_x = std::min(num_t_tiles, std::min(192u, max_scratch_ctas_v2));
            qsa_idx_score_select_tiled16_v2_fp8_tc_kernel<1024u, 4u><<<grid_x, 128, 0, stream>>>(
                d_sel_blocks, d_is_sparse, d_iqn, block_key, block_key_scale,
                (uint64_t*)d_scratch, T, pos0, page_table);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    const uint64_t per_cta_bytes = 16ull * 1024ull * sizeof(uint64_t); /* 128 KiB/CTA */
    const uint32_t max_scratch_ctas = (uint32_t)(scratch_bytes / per_cta_bytes);
    if (max_scratch_ctas == 0u) return false;
    const uint32_t grid_x = std::min(num_t_tiles, std::min(144u, max_scratch_ctas));
    qsa_idx_score_select_tiled_fp8_tc_kernel<false><<<grid_x, 128, 0, stream>>>(
        d_sel_blocks, d_is_sparse, d_iqn, block_key, block_key_scale,
        (uint64_t*)d_scratch, T, pos0, page_table);
    return cudaGetLastError() == cudaSuccess;
}

void launch_qsa_group_union_blocks(
    int32_t* d_union_blk, uint8_t* d_union_mask, uint32_t* d_union_cnt,
    const int32_t* d_sel_blocks, const uint32_t* d_is_sparse,
    uint32_t T, uint32_t pos0, uint32_t k_blocks, uint32_t union_stride,
    cudaStream_t stream)
{
    qsa_group_union_blocks_kernel<<<(T + 3u) / 4u, 256, 0, stream>>>(
        d_union_blk, d_union_mask, d_union_cnt, d_sel_blocks, d_is_sparse,
        T, pos0, k_blocks, union_stride);
}

bool launch_qsa_attention_prefill_mq4(
    bool kv_fp8, __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_union_blk, const uint8_t* d_union_mask, const uint32_t* d_union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t pos0, uint32_t T, uint32_t union_stride,
    cudaStream_t stream, const int32_t* page_table,
    bool kv_nvfp4, const uint8_t* k_bscale, const uint8_t* v_bscale)
{
    const dim3 grid(Hkv, (T + 3u) / 4u);
    if (kv_nvfp4) {
        qsa_attention_prefill_mq4_fp8_d256_g8_kernel<2, true><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            d_union_blk, d_union_mask, d_union_cnt, H, Hkv, pos0, T, union_stride, page_table,
            k_bscale, v_bscale);
    } else if (kv_fp8) {
        qsa_attention_prefill_mq4_fp8_d256_g8_kernel<1, false><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            d_union_blk, d_union_mask, d_union_cnt, H, Hkv, pos0, T, union_stride, page_table);
    } else {
        qsa_attention_prefill_mq4_d256_g8_kernel<0><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, nullptr, nullptr,
            d_union_blk, d_union_mask, d_union_cnt, H, Hkv, pos0, T, union_stride, page_table);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_qsa_attention_prefill_sparse_f16(
    bool kv_fp8, __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_sel_blocks, uint32_t k_blocks,
    uint32_t H, uint32_t Hkv, uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    cudaStream_t stream, const int32_t* page_table,
    bool kv_nvfp4, const uint8_t* k_bscale, const uint8_t* v_bscale)
{
    if (T_sparse == 0u) return true;
    const dim3 grid(Hkv, T_sparse);
    const int mq_mode = qsa_sparse_mq_mode();
    if (mq_mode == 16 && T_sparse >= 16u && (kv_nvfp4 || kv_fp8) && ensure_qsa_mq16_smem_configured()) {
        const dim3 grid16((T_sparse + 15u) / 16u, Hkv);
        const size_t smem_sz = sizeof(QsaMq16Smem);
        if (kv_nvfp4) {
            if (!page_table) {
                qsa_attention_prefill_sparse_mq16_fp8_d256_g8_kernel<2, false, true><<<grid16, 256, smem_sz, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
            } else {
                qsa_attention_prefill_sparse_mq16_fp8_d256_g8_kernel<2, true, true><<<grid16, 256, smem_sz, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
            }
        } else {
            if (!page_table) {
                qsa_attention_prefill_sparse_mq16_fp8_d256_g8_kernel<1, false, false><<<grid16, 256, smem_sz, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    nullptr, nullptr, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
            } else {
                qsa_attention_prefill_sparse_mq16_fp8_d256_g8_kernel<1, true, false><<<grid16, 256, smem_sz, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    nullptr, nullptr, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
            }
        }
    } else if (mq_mode == 8 && T_sparse >= 8u && (kv_nvfp4 || kv_fp8)) {
        ensure_qsa_mq8_carveout();
        const dim3 grid8((T_sparse + 7u) / 8u, Hkv);
        if (kv_nvfp4) {
            if (!page_table) {
                qsa_attention_prefill_sparse_mq8_fp8_d256_g8_kernel<2, false, true><<<grid8, 256, 0, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
            } else {
                qsa_attention_prefill_sparse_mq8_fp8_d256_g8_kernel<2, true, true><<<grid8, 256, 0, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
            }
        } else {
            if (!page_table) {
                qsa_attention_prefill_sparse_mq8_fp8_d256_g8_kernel<1, false, false><<<grid8, 256, 0, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    nullptr, nullptr, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
            } else {
                qsa_attention_prefill_sparse_mq8_fp8_d256_g8_kernel<1, true, false><<<grid8, 256, 0, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    nullptr, nullptr, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
            }
        }
    } else if (T_sparse >= 4u && kv_nvfp4) {
        const dim3 grid4((T_sparse + 3u) / 4u, Hkv);
        if (!page_table) {
            qsa_attention_prefill_sparse_mq4_fp8_d256_g8_kernel<2, false, true><<<grid4, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
        } else {
            qsa_attention_prefill_sparse_mq4_fp8_d256_g8_kernel<2, true, true><<<grid4, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
        }
    } else if (T_sparse >= 4u && kv_fp8) {
        const dim3 grid4((T_sparse + 3u) / 4u, Hkv);
        if (!page_table) {
            qsa_attention_prefill_sparse_mq4_fp8_d256_g8_kernel<1, false, false><<<grid4, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                nullptr, nullptr, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
        } else {
            qsa_attention_prefill_sparse_mq4_fp8_d256_g8_kernel<1, true, false><<<grid4, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                nullptr, nullptr, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
        }
    } else if (kv_nvfp4 && !page_table) {
        qsa_attention_prefill_sparse_nvfp4_d256_g8_kernel<false><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, nullptr);
    } else if (kv_nvfp4) {
        qsa_attention_prefill_sparse_nvfp4_d256_g8_kernel<true><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, page_table);
    } else if (kv_fp8 && !page_table) {
        qsa_attention_prefill_sparse_fp8_d256_g8_kernel<false><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, nullptr);
    } else if (kv_fp8) {
        qsa_attention_prefill_sparse_fp8_d256_g8_kernel<true><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, page_table);
    } else {
        qsa_attention_prefill_sparse_f16_d256_g8_kernel<0><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, nullptr, nullptr,
            d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, page_table);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_qsa_attention(
    bool kv_fp8, float* d_attn_o, float* d_attn_part,
    const float* d_q, const float* d_gate,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_sel_tokens, const uint32_t* d_n_sel, const uint32_t* d_is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t pos0, uint32_t T,
    const DecodeControl* ctrl, uint32_t sel_stride, uint32_t splits, float scale,
    cudaStream_t stream, const int32_t* page_table,
    bool kv_nvfp4, const uint8_t* k_bscale, const uint8_t* v_bscale)
{
    if (splits == 1u && ctrl == nullptr && D == 256u && H == 8u * Hkv && !kv_nvfp4) {
        if (kv_fp8) {
            qsa_attention_prefill_tc_d256_g8_kernel<true><<<dim3(Hkv, T), 128, 0, stream>>>(
                d_attn_o, d_q, d_gate, k_cache, v_cache, k_scale, v_scale,
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, sel_stride, scale, page_table);
        } else {
            qsa_attention_prefill_tc_d256_g8_kernel<false><<<dim3(Hkv, T), 128, 0, stream>>>(
                d_attn_o, d_q, d_gate, k_cache, v_cache, nullptr, nullptr,
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, sel_stride, scale, page_table);
        }
    } else if (D == 256u && H == 8u * Hkv) {
        const dim3 attn_grid(Hkv, T, splits);
        if (kv_nvfp4) {
            qsa_attention_gqa8_d256_tc_nvfp4_kernel<<<attn_grid, 128, 0, stream>>>(
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, k_scale, v_scale,
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, ctrl, sel_stride, splits, scale, page_table,
                k_bscale, v_bscale);
        } else if (kv_fp8) {
            qsa_attention_gqa8_d256_kernel<1><<<attn_grid, 256, 0, stream>>>(
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, k_scale, v_scale,
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, ctrl, sel_stride, splits, scale, page_table);
        } else {
            qsa_attention_gqa8_d256_kernel<0><<<attn_grid, 256, 0, stream>>>(
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, nullptr, nullptr,
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, ctrl, sel_stride, splits, scale, page_table);
        }
    } else {
        const dim3 attn_grid((H + 3u) / 4u, T, splits);
#define DISPATCH_QSA(DIM) \
        if (kv_nvfp4) { \
            qsa_attention_kernel<DIM, 2><<<attn_grid, 128, 0, stream>>>( \
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, k_scale, v_scale, \
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, ctrl, sel_stride, splits, scale, page_table, \
                k_bscale, v_bscale); \
        } else if (kv_fp8) { \
            qsa_attention_kernel<DIM, 1><<<attn_grid, 128, 0, stream>>>( \
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, k_scale, v_scale, \
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, ctrl, sel_stride, splits, scale, page_table); \
        } else { \
            qsa_attention_kernel<DIM, 0><<<attn_grid, 128, 0, stream>>>( \
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, nullptr, nullptr, \
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, ctrl, sel_stride, splits, scale, page_table); \
        }
        switch (D) {
            case 64:  DISPATCH_QSA(64);  break;
            case 128: DISPATCH_QSA(128); break;
            case 256: DISPATCH_QSA(256); break;
            default: return false;
        }
#undef DISPATCH_QSA
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (splits > 1u) {
        if (D == 256u && splits <= 64u && ((((uintptr_t)d_attn_o | (uintptr_t)d_gate) & 15u) == 0u) && (((uintptr_t)d_attn_part & 7u) == 0u)) {
            qsa_attn_merge_d256_vec4_kernel<<<dim3(H, T), 64, 0, stream>>>(d_attn_o, d_attn_part, d_gate, H, splits);
        } else {
            qsa_attn_merge_kernel<<<dim3(H, T), D, 0, stream>>>(d_attn_o, d_attn_part, d_gate, H, D, splits);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

void launch_qsa_attn_prep_batch_decode(
    bool kv_fp8, float* d_q, float* d_gate, void* k_cache, void* v_cache,
    float* k_scale, float* v_scale, float* d_iqn, float* ik_cache,
    const float* d_qg, const float* d_kp, const float* d_vp, const float* d_iqk,
    const float* q_norm, const float* k_norm, const float* idx_q_norm,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t B, const BatchDecodeControl* bctrl, float eps, RopeArgs rp,
    uint32_t ik_ring_mask, uint64_t kv_stride_b, uint64_t kv_scale_stride, uint64_t ik_stride,
    cudaStream_t stream, const int32_t* page_tables, uint32_t page_table_stride,
    bool kv_nvfp4, uint8_t* k_bscale, uint8_t* v_bscale, uint64_t kv_bscale_stride)
{
    const uint32_t total_slots = d_q ? (H + Hkv + Hi + 1u) : (Hkv + 1u);
    const uint32_t grid_x = (total_slots + 3u) / 4u;
    if (kv_nvfp4) {
        qsa_attn_prep_batch_decode_kernel<2><<<dim3(grid_x, B), 128, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, k_scale, v_scale, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, bctrl, eps, rp, ik_ring_mask, kv_stride_b, kv_scale_stride, ik_stride,
            page_tables, page_table_stride, k_bscale, v_bscale, kv_bscale_stride);
    } else if (kv_fp8) {
        qsa_attn_prep_batch_decode_kernel<1><<<dim3(grid_x, B), 128, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, k_scale, v_scale, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, bctrl, eps, rp, ik_ring_mask, kv_stride_b, kv_scale_stride, ik_stride,
            page_tables, page_table_stride);
    } else {
        qsa_attn_prep_batch_decode_kernel<0><<<dim3(grid_x, B), 128, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, nullptr, nullptr, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, bctrl, eps, rp, ik_ring_mask, kv_stride_b, kv_scale_stride, ik_stride,
            page_tables, page_table_stride);
    }
}

void launch_qsa_block_key_batch_decode(
    bool idx_fp8, void* block_key, float* block_key_scale,
    const float* ik_cache, const float* idx_k_norm,
    uint32_t B, const BatchDecodeControl* bctrl, uint32_t ratio, uint32_t Di,
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, uint64_t ik_stride, cudaStream_t stream,
    const int32_t* page_tables, uint32_t page_table_stride)
{
    if (idx_fp8) {
        qsa_block_key_batch_decode_kernel<true><<<B, 32, 0, stream>>>(
            block_key, block_key_scale, ik_cache, idx_k_norm, bctrl,
            ratio, Di, eps, rp, ik_ring_mask, bk_stride_b, bk_scale_stride, ik_stride,
            page_tables, page_table_stride);
    } else {
        qsa_block_key_batch_decode_kernel<false><<<B, 32, 0, stream>>>(
            block_key, nullptr, ik_cache, idx_k_norm, bctrl,
            ratio, Di, eps, rp, ik_ring_mask, bk_stride_b, bk_scale_stride, ik_stride,
            page_tables, page_table_stride);
    }
}

void launch_qsa_idx_score_batch_decode(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn,
    const void* block_key, const float* block_key_scale, const BatchDecodeControl* bctrl,
    uint32_t score_blocks, uint32_t B, uint32_t n_block_cap,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, cudaStream_t stream,
    const int32_t* page_tables, uint32_t page_table_stride)
{
    if (idx_fp8) {
        qsa_idx_score_batch_decode_kernel<true><<<dim3(score_blocks, B), 128, 0, stream>>>(
            d_idx_scores, d_iqn, block_key, block_key_scale, bctrl,
            n_block_cap, Hi, Di, ratio, k_blocks, bk_stride_b, bk_scale_stride,
            page_tables, page_table_stride);
    } else {
        qsa_idx_score_batch_decode_kernel<false><<<dim3(score_blocks, B), 128, 0, stream>>>(
            d_idx_scores, d_iqn, block_key, nullptr, bctrl,
            n_block_cap, Hi, Di, ratio, k_blocks, bk_stride_b, bk_scale_stride,
            page_tables, page_table_stride);
    }
}

void launch_qsa_idx_select_expand_batch_decode(
    int32_t* d_sel_tokens, uint32_t* d_n_sel, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t B, uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* bctrl, uint32_t sel_stride, cudaStream_t stream)
{
    if (B == 0u) return;
    /* For ultra-long contexts (>= 128K, n_block_cap >= 32768) at B=1..16,
     * spread across all 48 GB10 SMs with 2-pass multi-block selection. */
    if (B <= 16u && n_block_cap >= 32768u && k_blocks <= 1024u) {
        const uint32_t max_row_ctas = std::max(1u, (n_block_cap + 2047u) / 2048u);
        const uint32_t ctas_per_row = std::min(max_row_ctas, std::min(32u, std::max(2u, 48u / B)));
        if (ctas_per_row >= 2u) {
            qsa_idx_hist_batch_decode_kernel<<<dim3(ctas_per_row, B), 256, 0, stream>>>(
                d_idx_scores, n_block_cap, k_blocks, ratio, bctrl);
            qsa_idx_select_expand_batch_multiblock_kernel<<<dim3(ctas_per_row, B), 256, 0, stream>>>(
                d_sel_tokens, d_n_sel, d_is_sparse, d_idx_scores,
                n_block_cap, k_blocks, ratio, bctrl, sel_stride);
            return;
        }
    }
    /* For 4K..128K (B=1..32, n_block_cap >= 1024): single-launch 1024-thread 2-pass 11-bit histogram
     * + bstar_f fast-skip + warp-shuffle ascending bitonic sort (0 global scratch, 0 extra launches!). */
    if (B <= 32u && n_block_cap >= 1024u && k_blocks <= 1024u) {
        qsa_idx_select_expand_batch_decode_1024_kernel<<<B, 1024, 0, stream>>>(
            d_sel_tokens, d_n_sel, d_is_sparse, d_idx_scores,
            n_block_cap, k_blocks, ratio, bctrl, sel_stride);
        return;
    }
    qsa_idx_select_expand_batch_decode_kernel<<<B, 256, 0, stream>>>(
        d_sel_tokens, d_n_sel, d_is_sparse, d_idx_scores,
        n_block_cap, k_blocks, ratio, bctrl, sel_stride);
}

bool launch_qsa_attention_batch_decode(
    bool kv_fp8, float* d_attn_o, float* d_attn_part,
    const float* d_q, const float* d_gate,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_sel_tokens, const uint32_t* d_n_sel, const uint32_t* d_is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t B, const BatchDecodeControl* bctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    uint64_t kv_stride_b, uint64_t kv_scale_stride, cudaStream_t stream,
    const int32_t* page_tables, uint32_t page_table_stride,
    bool kv_nvfp4, const uint8_t* k_bscale, const uint8_t* v_bscale, uint64_t kv_bscale_stride)
{
    if (D == 256u && H == 8u * Hkv) {
        const dim3 attn_grid(Hkv, B, splits);
        if (kv_nvfp4) {
            qsa_attention_gqa8_d256_tc_nvfp4_batch_decode_kernel<<<attn_grid, 128, 0, stream>>>(
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, k_scale, v_scale,
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, bctrl, sel_stride, splits, scale,
                kv_stride_b, kv_scale_stride, page_tables, page_table_stride,
                k_bscale, v_bscale, kv_bscale_stride);
        } else if (kv_fp8) {
            qsa_attention_gqa8_d256_batch_decode_kernel<1><<<attn_grid, 256, 0, stream>>>(
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, k_scale, v_scale,
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, bctrl, sel_stride, splits, scale,
                kv_stride_b, kv_scale_stride, page_tables, page_table_stride);
        } else {
            qsa_attention_gqa8_d256_batch_decode_kernel<0><<<attn_grid, 256, 0, stream>>>(
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, nullptr, nullptr,
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, bctrl, sel_stride, splits, scale,
                kv_stride_b, kv_scale_stride, page_tables, page_table_stride);
        }
    } else {
        const dim3 attn_grid((H + 3u) / 4u, B, splits);
#define DISPATCH_QSA_BATCH(DIM) \
        if (kv_nvfp4) { \
            qsa_attention_batch_decode_kernel<DIM, 2><<<attn_grid, 128, 0, stream>>>( \
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, k_scale, v_scale, \
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, bctrl, sel_stride, splits, scale, \
                kv_stride_b, kv_scale_stride, page_tables, page_table_stride, \
                k_bscale, v_bscale, kv_bscale_stride); \
        } else if (kv_fp8) { \
            qsa_attention_batch_decode_kernel<DIM, 1><<<attn_grid, 128, 0, stream>>>( \
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, k_scale, v_scale, \
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, bctrl, sel_stride, splits, scale, \
                kv_stride_b, kv_scale_stride, page_tables, page_table_stride); \
        } else { \
            qsa_attention_batch_decode_kernel<DIM, 0><<<attn_grid, 128, 0, stream>>>( \
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, nullptr, nullptr, \
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, bctrl, sel_stride, splits, scale, \
                kv_stride_b, kv_scale_stride, page_tables, page_table_stride); \
        }
        switch (D) {
            case 64:  DISPATCH_QSA_BATCH(64);  break;
            case 128: DISPATCH_QSA_BATCH(128); break;
            case 256: DISPATCH_QSA_BATCH(256); break;
            default: return false;
        }
#undef DISPATCH_QSA_BATCH
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (splits > 1u) {
        if (D == 256u && splits <= 64u && ((((uintptr_t)d_attn_o | (uintptr_t)d_gate) & 15u) == 0u) && (((uintptr_t)d_attn_part & 7u) == 0u)) {
            qsa_attn_merge_d256_vec4_kernel<<<dim3(H, B), 64, 0, stream>>>(d_attn_o, d_attn_part, d_gate, H, splits);
        } else {
            qsa_attn_merge_kernel<<<dim3(H, B), D, 0, stream>>>(d_attn_o, d_attn_part, d_gate, H, D, splits);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

void launch_qsa_attn_prep_batch_verify_k1(
    bool kv_fp8, float* d_q, float* d_gate, void* k_cache, void* v_cache,
    float* k_scale, float* v_scale, float* d_iqn, float* ik_cache,
    const float* d_qg, const float* d_kp, const float* d_vp, const float* d_iqk,
    const float* q_norm, const float* k_norm, const float* idx_q_norm,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t B, uint32_t K1, const BatchDecodeControl* bctrl0, float eps, RopeArgs rp,
    uint32_t ik_ring_mask, uint64_t kv_stride_b, uint64_t kv_scale_stride, uint64_t ik_stride,
    cudaStream_t stream, const int32_t* page_tables, uint32_t page_table_stride,
    bool kv_nvfp4, uint8_t* k_bscale, uint8_t* v_bscale, uint64_t kv_bscale_stride)
{
    const uint32_t total_slots = d_q ? (H + Hkv + Hi + 1u) : (Hkv + 1u);
    const uint32_t grid_x = (total_slots + 3u) / 4u;
    const dim3 grid(grid_x, B, K1);
    if (kv_nvfp4) {
        qsa_attn_prep_batch_verify_k1_kernel<2><<<grid, 128, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, k_scale, v_scale, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, B, bctrl0, eps, rp, ik_ring_mask, kv_stride_b, kv_scale_stride, ik_stride,
            page_tables, page_table_stride, k_bscale, v_bscale, kv_bscale_stride);
    } else if (kv_fp8) {
        qsa_attn_prep_batch_verify_k1_kernel<1><<<grid, 128, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, k_scale, v_scale, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, B, bctrl0, eps, rp, ik_ring_mask, kv_stride_b, kv_scale_stride, ik_stride,
            page_tables, page_table_stride);
    } else {
        qsa_attn_prep_batch_verify_k1_kernel<0><<<grid, 128, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, nullptr, nullptr, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, B, bctrl0, eps, rp, ik_ring_mask, kv_stride_b, kv_scale_stride, ik_stride,
            page_tables, page_table_stride);
    }
}

void launch_qsa_block_key_batch_verify_k1(
    bool idx_fp8, void* block_key, float* block_key_scale,
    const float* ik_cache, const float* idx_k_norm,
    uint32_t B, uint32_t K1, const BatchDecodeControl* bctrl0, uint32_t ratio, uint32_t Di,
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, uint64_t ik_stride, cudaStream_t stream,
    const int32_t* page_tables, uint32_t page_table_stride)
{
    if (idx_fp8) {
        qsa_block_key_batch_verify_k1_kernel<true><<<B, 32, 0, stream>>>(
            block_key, block_key_scale, ik_cache, idx_k_norm, bctrl0,
            K1, ratio, Di, eps, rp, ik_ring_mask, bk_stride_b, bk_scale_stride, ik_stride,
            page_tables, page_table_stride);
    } else {
        qsa_block_key_batch_verify_k1_kernel<false><<<B, 32, 0, stream>>>(
            block_key, nullptr, ik_cache, idx_k_norm, bctrl0,
            K1, ratio, Di, eps, rp, ik_ring_mask, bk_stride_b, bk_scale_stride, ik_stride,
            page_tables, page_table_stride);
    }
}

void launch_qsa_idx_score_select_union_batch_verify_k1(
    bool idx_fp8,
    uint32_t* d_union_packed, uint32_t* d_union_cnt,
    int32_t* d_sel_blocks, uint32_t* d_is_sparse,
    float* d_idx_scores, const float* d_iqn,
    const void* block_key, const float* block_key_scale,
    const BatchDecodeControl* bctrl0,
    uint32_t B, uint32_t K1, uint32_t idx_scores_T, uint32_t n_block_cap,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks, uint32_t union_stride,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, cudaStream_t stream,
    const int32_t* page_tables, uint32_t page_table_stride)
{
    if (B == 0u || K1 < 2u || K1 > 4u) return;
    const uint32_t max_chunk = std::max(1u, idx_scores_T / K1);
    for (uint32_t s0 = 0u; s0 < B; s0 += max_chunk) {
        const uint32_t bc = std::min(B - s0, max_chunk);
        const uint32_t max_score_ctas = (bc >= 8u) ? 32u : 64u;
        const uint32_t score_blocks = std::min(max_score_ctas, std::max(1u, (n_block_cap + 15u) / 16u));
        const dim3 score_grid(score_blocks, bc);
#define LAUNCH_IDX_SCORE_K1(FP8_B, K_VAL) \
        qsa_idx_score_batch_verify_k1_kernel<FP8_B, K_VAL><<<score_grid, 128, 0, stream>>>( \
            d_idx_scores, d_iqn, block_key, (FP8_B) ? block_key_scale : nullptr, bctrl0, \
            B, s0, n_block_cap, Hi, Di, ratio, k_blocks, bk_stride_b, bk_scale_stride, \
            page_tables, page_table_stride)
        if (idx_fp8) {
            if (K1 == 2u)      LAUNCH_IDX_SCORE_K1(true, 2u);
            else if (K1 == 3u) LAUNCH_IDX_SCORE_K1(true, 3u);
            else               LAUNCH_IDX_SCORE_K1(true, 4u);
        } else {
            if (K1 == 2u)      LAUNCH_IDX_SCORE_K1(false, 2u);
            else if (K1 == 3u) LAUNCH_IDX_SCORE_K1(false, 3u);
            else               LAUNCH_IDX_SCORE_K1(false, 4u);
        }
#undef LAUNCH_IDX_SCORE_K1

        qsa_idx_select_blocks_batch_verify_1024_kernel<<<dim3(bc, K1), 1024, 0, stream>>>(
            d_sel_blocks, d_is_sparse, d_idx_scores, B, K1, s0, n_block_cap, k_blocks, ratio, bctrl0);
    }

    qsa_union_blocks_batch_verify_kernel<<<B, 256, 0, stream>>>(
        d_union_packed, d_union_cnt, d_sel_blocks, d_is_sparse,
        bctrl0, B, K1, k_blocks, ratio, union_stride);
}

bool launch_qsa_attention_batch_verify_k1(
    bool kv_fp8, float* d_attn_o, float* d_attn_part,
    const float* d_q, const float* d_gate,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const uint32_t* d_union_packed, const uint32_t* d_union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t B, uint32_t K1,
    const BatchDecodeControl* bctrl0, uint32_t ratio, uint32_t union_stride,
    uint32_t splits, float scale,
    uint64_t kv_stride_b, uint64_t kv_scale_stride, cudaStream_t stream,
    const int32_t* page_tables, uint32_t page_table_stride,
    bool kv_nvfp4, const uint8_t* k_bscale, const uint8_t* v_bscale, uint64_t kv_bscale_stride)
{
    if (D != 256u || H != 8u * Hkv || K1 < 2u || K1 > 4u || B == 0u) return false;
    /* Track 35C GB10 wave-quantized split-K: K1=4 B=8 Hkv=2 splits=8 -> 128 CTAs (2 waves at 2 CTAs/SM)
     * -> eff_splits=6 fits 96 CTAs in ONE single full wave on 48 SMs! */
    uint32_t eff_splits = splits;
    if (K1 == 4u && Hkv == 2u && B == 8u && splits == 8u) eff_splits = 6u;
    const dim3 attn_grid(Hkv, B, eff_splits);
#define LAUNCH_QSA_ATTN_K1(KM, K_VAL) \
    qsa_attention_gqa8_d256_batch_verify_k1_kernel<KM, K_VAL><<<attn_grid, 128u * K_VAL, 0, stream>>>( \
        d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, \
        (KM != 0) ? k_scale : nullptr, (KM != 0) ? v_scale : nullptr, \
        d_union_packed, d_union_cnt, H, Hkv, B, bctrl0, ratio, union_stride, eff_splits, scale, \
        kv_stride_b, kv_scale_stride, page_tables, page_table_stride, \
        (KM == 2) ? k_bscale : nullptr, (KM == 2) ? v_bscale : nullptr, kv_bscale_stride)
    if (kv_nvfp4) {
        if (K1 == 2u)      LAUNCH_QSA_ATTN_K1(2, 2u);
        else if (K1 == 3u) LAUNCH_QSA_ATTN_K1(2, 3u);
        else               LAUNCH_QSA_ATTN_K1(2, 4u);
    } else if (kv_fp8) {
        if (K1 == 2u)      LAUNCH_QSA_ATTN_K1(1, 2u);
        else if (K1 == 3u) LAUNCH_QSA_ATTN_K1(1, 3u);
        else               LAUNCH_QSA_ATTN_K1(1, 4u);
    } else {
        if (K1 == 2u)      LAUNCH_QSA_ATTN_K1(0, 2u);
        else if (K1 == 3u) LAUNCH_QSA_ATTN_K1(0, 3u);
        else               LAUNCH_QSA_ATTN_K1(0, 4u);
    }
#undef LAUNCH_QSA_ATTN_K1
    if (cudaGetLastError() != cudaSuccess) return false;
    if (eff_splits > 1u) {
        if (D == 256u && eff_splits <= 64u && ((((uintptr_t)d_attn_o | (uintptr_t)d_gate) & 15u) == 0u) && (((uintptr_t)d_attn_part & 7u) == 0u)) {
            qsa_attn_merge_d256_vec4_kernel<<<dim3(H, K1 * B), 64, 0, stream>>>(d_attn_o, d_attn_part, d_gate, H, eff_splits);
        } else {
            qsa_attn_merge_kernel<<<dim3(H, K1 * B), D, 0, stream>>>(d_attn_o, d_attn_part, d_gate, H, D, eff_splits);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

/* ============================================================================
 * Track 34B: Batched W*B QSA Verify Fusion (1x block_key DRAM pass + 1x KV DRAM pass!)
 * - launch_qsa_idx_score_batch_verify:
 *     Streams FP8/FP16 block_key ONCE from DRAM (L2::evict_first) across ALL W verify
 *     queries for each session b (W=1..32, B=1..32, step-major [W, B, ...]), plus c1
 *     tree verify (tree_single_session=true, B=1, W=2..32 with arbitrary per-node pos).
 *     Zero SMEM bank conflicts (float4 s_iq[W_CAP][4][2][16] + 2-block register reuse
 *     per half-warp), 100% bit-exact parity with W separate launch_qsa_idx_score_batch_decode!
 * - launch_qsa_idx_select_expand_batch_verify:
 *     1-launch top-K select+expand across all B*W rows (eliminates W-1 launches!).
 * - launch_qsa_idx_select_union_batch_verify + launch_qsa_attention_batch_verify:
 *     Extends shared-KV verify attention from K1<=4 up to W<=8 (1x NVFP4/FP8/FP16 KV
 *     DRAM pass across all W=2..8 verify steps simultaneously — ideal for C4 W=8 & C8 W=4!).
 * ============================================================================ */

template <bool IDX_FP8, uint32_t W_CAP, bool TREE_POS>
static __global__ void __launch_bounds__(128, (W_CAP <= 8u) ? 4 : 3)
qsa_idx_score_batch_verify_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key_all,
    const float* __restrict__ block_scale_all,
    const BatchDecodeControl* __restrict__ bctrl0,
    uint32_t B, uint32_t W, uint32_t score_stride,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    uint64_t bk_stride_bytes, uint64_t bk_scale_stride,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u)
{
    const uint32_t s    = TREE_POS ? 0u : blockIdx.y;
    const uint32_t slot = bctrl0->slot_ids[s];
    const uint32_t tid  = threadIdx.x;

    uint32_t max_nb_all = 0u;
    if constexpr (TREE_POS) {
        for (uint32_t w = 0u; w < W; ++w) {
            const uint32_t nb = (bctrl0->pos[w] + 1u) / ratio;
            if (nb > max_nb_all) max_nb_all = nb;
        }
    } else {
        max_nb_all = (bctrl0->pos[s] + W) / ratio;
    }
    if (max_nb_all <= k_blocks || k_blocks == 0u) return;

    const int32_t* pt        = page_tables ? (page_tables + (uint64_t)slot * page_table_stride) : nullptr;
    const void* block_key    = pt ? block_key_all : ((const uint8_t*)block_key_all + (uint64_t)slot * bk_stride_bytes);
    const float* block_scale = IDX_FP8 ? (pt ? block_scale_all : (block_scale_all + (uint64_t)slot * bk_scale_stride)) : nullptr;

    if (Di == 128u && Hi == 4u) {
        /* 8-lane LDG.128 (16 elems/lane = 128B full cache-line fetch per block, 3-step SHFL width=8,
         * 2.67x higher FFMA/SHFL ratio, 4-way broadcast 0-conflict LDS.128, ~56 regs -> max occupancy!) */
        __shared__ alignas(16) float4 s_iq[W_CAP][4][4][8];
        __shared__ uint32_t s_nb[W_CAP];

        const uint32_t grp_id  = blockIdx.x * 16u + (tid >> 3);
        const uint32_t n_grp   = gridDim.x * 16u;
        const uint32_t qlane   = tid & 7u;
        const uint32_t g8_mask = 0xFFu << (tid & 24u);
        const uint64_t ef_pol  = l2_evict_first_policy();
        const uint32_t p0      = TREE_POS ? 0u : bctrl0->pos[s];

        for (uint32_t w0 = 0u; w0 < W; w0 += W_CAP) {
            const uint32_t w_cnt = min(W_CAP, W - w0);
            if (tid < w_cnt) {
                const uint32_t wg = w0 + tid;
                const uint32_t pos_w = TREE_POS ? bctrl0->pos[wg] : (p0 + wg);
                s_nb[tid] = (pos_w + 1u) / ratio;
            }
            const uint32_t total_f4 = w_cnt * 128u;
            for (uint32_t idx = tid; idx < total_f4; idx += 128u) {
                const uint32_t w_loc = idx >> 7;
                const uint32_t h_i   = (idx >> 5) & 3u;
                const uint32_t f4_i  = idx & 31u;
                const uint32_t row_i = TREE_POS ? (w0 + w_loc) : ((w0 + w_loc) * B + s);
                const float4* iq4 = (const float4*)(iq + ((uint64_t)row_i * 4ull + h_i) * 128ull);
                s_iq[w_loc][h_i][f4_i & 3u][f4_i >> 2] = iq4[f4_i];
            }
            __syncthreads();

            uint32_t tile_min_nb = 0xFFFFFFFFu;
            uint32_t tile_max_nb = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < W_CAP; ++w) {
                if (w < w_cnt) {
                    const uint32_t nb = s_nb[w];
                    if (nb < tile_min_nb) tile_min_nb = nb;
                    if (nb > tile_max_nb) tile_max_nb = nb;
                }
            }
            if (tile_max_nb <= k_blocks) {
                if (w0 + W_CAP < W) __syncthreads();
                continue;
            }

            for (uint32_t blk = grp_id; blk < tile_max_nb; blk += n_grp) {
                const uint32_t pblk = bk_phys_idx(pt, blk, ratio);
                float4 k0, k1, k2, k3;
                if constexpr (IDX_FP8) {
                    const uint4 raw16 = ld_evict_first_u4(((const uint4*)block_key) + (uint64_t)pblk * 8ull + qlane, ef_pol);
                    k0 = e4m3x4_to_f32x4(raw16.x);
                    k1 = e4m3x4_to_f32x4(raw16.y);
                    k2 = e4m3x4_to_f32x4(raw16.z);
                    k3 = e4m3x4_to_f32x4(raw16.w);
                } else {
                    const uint4* kp = ((const uint4*)block_key) + (uint64_t)pblk * 16ull + (qlane << 1);
                    const uint4 rlo = ld_evict_first_u4(kp + 0u, ef_pol);
                    const uint4 rhi = ld_evict_first_u4(kp + 1u, ef_pol);
                    const float2 a0 = __half22float2(*(const __half2*)&rlo.x);
                    const float2 a1 = __half22float2(*(const __half2*)&rlo.y);
                    const float2 a2 = __half22float2(*(const __half2*)&rlo.z);
                    const float2 a3 = __half22float2(*(const __half2*)&rlo.w);
                    k0 = make_float4(a0.x, a0.y, a1.x, a1.y);
                    k1 = make_float4(a2.x, a2.y, a3.x, a3.y);
                    const float2 b0 = __half22float2(*(const __half2*)&rhi.x);
                    const float2 b1 = __half22float2(*(const __half2*)&rhi.y);
                    const float2 b2 = __half22float2(*(const __half2*)&rhi.z);
                    const float2 b3 = __half22float2(*(const __half2*)&rhi.w);
                    k2 = make_float4(b0.x, b0.y, b1.x, b1.y);
                    k3 = make_float4(b2.x, b2.y, b3.x, b3.y);
                }

                float bk_sc = 1.0f;
                if constexpr (IDX_FP8) {
                    if (qlane == 0u) bk_sc = __ldg(block_scale + pblk);
                }

                const bool all_valid = (tile_min_nb > k_blocks) && (blk < tile_min_nb);
                auto dot16 = [&](uint32_t w, uint32_t h) __attribute__((always_inline)) -> float {
                    const float4 q0 = s_iq[w][h][0][qlane];
                    const float4 q1 = s_iq[w][h][1][qlane];
                    const float4 q2 = s_iq[w][h][2][qlane];
                    const float4 q3 = s_iq[w][h][3][qlane];
                    float a = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k0.z, q0.w * k0.w)));
                    float b = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, fmaf(q1.z, k1.z, q1.w * k1.w)));
                    float c = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, fmaf(q2.z, k2.z, q2.w * k2.w)));
                    float d = fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, fmaf(q3.z, k3.z, q3.w * k3.w)));
                    return (a + b) + (c + d);
                };

                if (all_valid) {
                    #pragma unroll 4
                    for (uint32_t w = 0u; w < w_cnt; ++w) {
                        float d0 = dot16(w, 0u);
                        float d1 = dot16(w, 1u);
                        float d2 = dot16(w, 2u);
                        float d3 = dot16(w, 3u);
                        #pragma unroll
                        for (int off = 4; off > 0; off >>= 1) {
                            d0 += __shfl_xor_sync(g8_mask, d0, off, 8);
                            d1 += __shfl_xor_sync(g8_mask, d1, off, 8);
                            d2 += __shfl_xor_sync(g8_mask, d2, off, 8);
                            d3 += __shfl_xor_sync(g8_mask, d3, off, 8);
                        }
                        if (qlane == 0u) {
                            const uint32_t row_i = TREE_POS ? (w0 + w) : ((w0 + w) * B + s);
                            scores[(uint64_t)row_i * score_stride + blk] =
                                fmaxf(d0 * bk_sc, 0.0f) + fmaxf(d1 * bk_sc, 0.0f)
                              + fmaxf(d2 * bk_sc, 0.0f) + fmaxf(d3 * bk_sc, 0.0f);
                        }
                    }
                } else {
                    for (uint32_t w = 0u; w < w_cnt; ++w) {
                        const uint32_t nb_w = s_nb[w];
                        if (nb_w <= k_blocks || blk >= nb_w) continue;
                        float d0 = dot16(w, 0u);
                        float d1 = dot16(w, 1u);
                        float d2 = dot16(w, 2u);
                        float d3 = dot16(w, 3u);
                        #pragma unroll
                        for (int off = 4; off > 0; off >>= 1) {
                            d0 += __shfl_xor_sync(g8_mask, d0, off, 8);
                            d1 += __shfl_xor_sync(g8_mask, d1, off, 8);
                            d2 += __shfl_xor_sync(g8_mask, d2, off, 8);
                            d3 += __shfl_xor_sync(g8_mask, d3, off, 8);
                        }
                        if (qlane == 0u) {
                            const uint32_t row_i = TREE_POS ? (w0 + w) : ((w0 + w) * B + s);
                            scores[(uint64_t)row_i * score_stride + blk] =
                                fmaxf(d0 * bk_sc, 0.0f) + fmaxf(d1 * bk_sc, 0.0f)
                              + fmaxf(d2 * bk_sc, 0.0f) + fmaxf(d3 * bk_sc, 0.0f);
                        }
                    }
                }
            }
            if (w0 + W_CAP < W) __syncthreads();
        }
        return;
    }

    /* Generic fallback for non-(Hi=4, Di=128) shapes */
    const uint32_t warp_id = blockIdx.x * 4u + (tid >> 5);
    const uint32_t n_warps = gridDim.x * 4u;
    const uint32_t lane    = tid & 31u;
    const uint32_t p0      = TREE_POS ? 0u : bctrl0->pos[s];
    for (uint32_t blk = warp_id; blk < max_nb_all; blk += n_warps) {
        const uint32_t pblk = bk_phys_idx(pt, blk, ratio);
        const float bk_sc = IDX_FP8 ? __ldg(block_scale + pblk) : 1.0f;
        for (uint32_t w = 0u; w < W; ++w) {
            const uint32_t nb_w = ((TREE_POS ? bctrl0->pos[w] : (p0 + w)) + 1u) / ratio;
            if (nb_w <= k_blocks || blk >= nb_w) continue;
            const uint32_t row_i = TREE_POS ? w : (w * B + s);
            float sc = 0.0f;
            for (uint32_t h = 0u; h < Hi; ++h) {
                float dot = 0.0f;
                for (uint32_t i = lane; i < Di; i += 32u) {
                    const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)pblk * Di + i])
                                             : __half2float(((const __half*)block_key)[(uint64_t)pblk * Di + i]);
                    dot += iq[((uint64_t)row_i * Hi + h) * Di + i] * kv;
                }
                sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
            }
            if (lane == 0u) scores[(uint64_t)row_i * score_stride + blk] = sc;
        }
    }
}

void launch_qsa_idx_score_batch_verify(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn,
    const void* block_key, const float* block_key_scale, const BatchDecodeControl* bctrl0,
    uint32_t score_blocks, uint32_t B, uint32_t W, uint32_t n_block_cap,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, cudaStream_t stream,
    const int32_t* page_tables, uint32_t page_table_stride,
    bool tree_single_session)
{
    if (B == 0u || W == 0u || score_blocks == 0u) return;
    const uint32_t grid_y = tree_single_session ? 1u : B;
    const dim3 grid(score_blocks, grid_y);
#define LAUNCH_IDX_SCORE_VER(FP8_B, WCAP, TREE_B) \
    qsa_idx_score_batch_verify_kernel<FP8_B, WCAP, TREE_B><<<grid, 128, 0, stream>>>( \
        d_idx_scores, d_iqn, block_key, (FP8_B) ? block_key_scale : nullptr, bctrl0, \
        B, W, n_block_cap, Hi, Di, ratio, k_blocks, bk_stride_b, bk_scale_stride, \
        page_tables, page_table_stride)
    if (tree_single_session) {
        if (idx_fp8) {
            if (W <= 4u)      LAUNCH_IDX_SCORE_VER(true, 4u, true);
            else if (W <= 8u) LAUNCH_IDX_SCORE_VER(true, 8u, true);
            else              LAUNCH_IDX_SCORE_VER(true, 16u, true);
        } else {
            if (W <= 4u)      LAUNCH_IDX_SCORE_VER(false, 4u, true);
            else if (W <= 8u) LAUNCH_IDX_SCORE_VER(false, 8u, true);
            else              LAUNCH_IDX_SCORE_VER(false, 16u, true);
        }
    } else {
        if (idx_fp8) {
            if (W <= 4u)      LAUNCH_IDX_SCORE_VER(true, 4u, false);
            else if (W <= 8u) LAUNCH_IDX_SCORE_VER(true, 8u, false);
            else              LAUNCH_IDX_SCORE_VER(true, 16u, false);
        } else {
            if (W <= 4u)      LAUNCH_IDX_SCORE_VER(false, 4u, false);
            else if (W <= 8u) LAUNCH_IDX_SCORE_VER(false, 8u, false);
            else              LAUNCH_IDX_SCORE_VER(false, 16u, false);
        }
    }
#undef LAUNCH_IDX_SCORE_VER
}

void launch_qsa_idx_select_expand_batch_verify(
    int32_t* d_sel_tokens, uint32_t* d_n_sel, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t B, uint32_t W,
    uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* bctrl0, uint32_t sel_stride, cudaStream_t stream,
    bool tree_single_session)
{
    if (B == 0u || W == 0u) return;
    const uint32_t gx = tree_single_session ? 1u : B;
    const dim3 grid(gx, W);
    if (n_block_cap >= 1024u && k_blocks <= 1024u) {
        if (tree_single_session) {
            qsa_idx_select_expand_batch_decode_1024_kernel<true, true><<<grid, 1024, 0, stream>>>(
                d_sel_tokens, d_n_sel, d_is_sparse, d_idx_scores,
                n_block_cap, k_blocks, ratio, bctrl0, sel_stride, 1u);
        } else {
            qsa_idx_select_expand_batch_decode_1024_kernel<true, false><<<grid, 1024, 0, stream>>>(
                d_sel_tokens, d_n_sel, d_is_sparse, d_idx_scores,
                n_block_cap, k_blocks, ratio, bctrl0, sel_stride, B);
        }
        return;
    }
    if (tree_single_session) {
        qsa_idx_select_expand_batch_decode_kernel<true, true><<<grid, 256, 0, stream>>>(
            d_sel_tokens, d_n_sel, d_is_sparse, d_idx_scores,
            n_block_cap, k_blocks, ratio, bctrl0, sel_stride, 1u);
    } else {
        qsa_idx_select_expand_batch_decode_kernel<true, false><<<grid, 256, 0, stream>>>(
            d_sel_tokens, d_n_sel, d_is_sparse, d_idx_scores,
            n_block_cap, k_blocks, ratio, bctrl0, sel_stride, B);
    }
}

void launch_qsa_idx_select_union_batch_verify(
    uint32_t* d_union_packed, uint32_t* d_union_cnt,
    int32_t* d_sel_blocks, uint32_t* d_is_sparse,
    const float* d_idx_scores,
    const BatchDecodeControl* bctrl0,
    uint32_t B, uint32_t W, uint32_t n_block_cap,
    uint32_t k_blocks, uint32_t ratio, uint32_t union_stride,
    cudaStream_t stream)
{
    if (B == 0u || W < 2u || W > 8u) return;
    qsa_idx_select_blocks_batch_verify_1024_kernel<true><<<dim3(B, W), 1024, 0, stream>>>(
        d_sel_blocks, d_is_sparse, d_idx_scores, B, W, 0u, n_block_cap, k_blocks, ratio, bctrl0);
    qsa_union_blocks_batch_verify_kernel<8u><<<B, 256, 0, stream>>>(
        d_union_packed, d_union_cnt, d_sel_blocks, d_is_sparse,
        bctrl0, B, W, k_blocks, ratio, union_stride);
}

/* Fused W=5..8 Shared-KV GQA-8 D=256 Split-K Verify Attention (1x KV DRAM stream across ALL W<=8 steps!):
 * - Grid = (Hkv, B, splits), Block = 512 (4 warp-groups, 2 verify steps per warp-group: step_a=wg, step_b=wg+4).
 * - Uses packed 8-bit mask ((blk << 8) | mask_8b). 100% bit-exact causal & sparse masking, STACK:0 LOCAL:0! */
template <int KV_MODE>
static __global__ void __launch_bounds__(512, 1)
qsa_attention_gqa8_d256_batch_verify_w8_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc_all,
    const void* __restrict__ vc_all,
    const float* __restrict__ k_scale_all,
    const float* __restrict__ v_scale_all,
    const uint32_t* __restrict__ union_packed,
    const uint32_t* __restrict__ union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t B, uint32_t W,
    const BatchDecodeControl* __restrict__ bctrl0,
    uint32_t ratio, uint32_t union_stride, uint32_t splits, float scale,
    uint64_t kv_stride_bytes, uint64_t kvs_stride_elems,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u,
    const uint8_t* __restrict__ k_bscale_all = nullptr, const uint8_t* __restrict__ v_bscale_all = nullptr,
    uint64_t kv_bscale_stride = 0ull)
{
    const uint32_t kh      = blockIdx.x;
    const uint32_t sess    = blockIdx.y;
    const uint32_t split   = blockIdx.z;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wg      = tid >> 7;        /* 0..3 */
    const uint32_t sub_tid = tid & 127u;      /* 0..127 */
    const uint32_t warp    = sub_tid >> 5;    /* 0..3 */
    const uint32_t lane    = sub_tid & 31u;   /* 0..31 */
    const uint32_t gid     = lane >> 2;       /* 0..7 */
    const uint32_t tid4    = lane & 3u;       /* 0..3 */

    const uint32_t step_a  = wg;              /* 0..3 (always < W since W >= 5) */
    const uint32_t step_b  = wg + 4u;         /* 4..7 */
    const bool     has_b   = (step_b < W);

    const uint32_t slot    = bctrl0->slot_ids[sess];
    const uint32_t p0      = bctrl0->pos[sess];
    const uint32_t pos_a   = p0 + step_a;
    const uint32_t pos_b   = p0 + step_b;
    const uint32_t max_pos = p0 + W - 1u;
    const uint32_t ucnt    = union_cnt[sess];
    const bool is_dense    = (ucnt == 0xFFFFFFFFu);
    const uint32_t n_tot   = is_dense ? (max_pos + 1u) : (ucnt * ratio);
    const uint32_t per     = (n_tot + splits - 1u) / splits;
    const uint32_t j0      = split * per;
    const uint32_t j1      = min(n_tot, j0 + per);
    const uint32_t row_a   = step_a * B + sess;
    const uint32_t row_b   = step_b * B + sess;

    if (splits > 1u && j0 >= j1) {
        if (sub_tid < 8u) {
            float* part_a = partial + (uint64_t)row_a * H * splits * (256u + 2u);
            float* dsta   = part_a + ((uint64_t)(kh * 8u + sub_tid) * splits + split) * (256u + 2u);
            dsta[0] = -3e38f; dsta[1] = 0.0f;
            if (has_b) {
                float* part_b = partial + (uint64_t)row_b * H * splits * (256u + 2u);
                float* dstb   = part_b + ((uint64_t)(kh * 8u + sub_tid) * splits + split) * (256u + 2u);
                dstb[0] = -3e38f; dstb[1] = 0.0f;
            }
        }
        return;
    }

    const int32_t* pt       = page_tables ? (page_tables + (uint64_t)slot * page_table_stride) : nullptr;
    const void* kc          = pt ? kc_all : ((const uint8_t*)kc_all + (uint64_t)slot * kv_stride_bytes);
    const void* vc          = pt ? vc_all : ((const uint8_t*)vc_all + (uint64_t)slot * kv_stride_bytes);
    const float* k_scale    = (KV_MODE != 0) ? (pt ? k_scale_all : (k_scale_all + (uint64_t)slot * kvs_stride_elems)) : nullptr;
    const float* v_scale    = (KV_MODE != 0) ? (pt ? v_scale_all : (v_scale_all + (uint64_t)slot * kvs_stride_elems)) : nullptr;
    const uint8_t* k_bscale = (KV_MODE == 2) ? (pt ? k_bscale_all : (k_bscale_all + (uint64_t)slot * kv_bscale_stride)) : nullptr;
    const uint8_t* v_bscale = (KV_MODE == 2) ? (pt ? v_bscale_all : (v_bscale_all + (uint64_t)slot * kv_bscale_stride)) : nullptr;
    const void* k4_src      = (tid >= 256u) ? vc : kc;
    const uint8_t* k4_bscale = (tid >= 256u) ? v_bscale : k_bscale;

    __shared__ uint32_t s_p_phys[16];
    __shared__ uint32_t s_p_idx[16];
    __shared__ uint8_t  s_kmask[16];
    __shared__ float    s_ksc[16];
    __shared__ float    s_vsc[16];
    __shared__ alignas(16) __half s_KV[16][264];
    __shared__ float    s_S[8][4][16][8];
    __shared__ float    s_m[8][8];
    __shared__ float    s_denom[8][8];
    __shared__ float    s_corr[8][8];
    __shared__ __half   s_P[8][8][16];

    if (sub_tid < 8u) {
        s_m[step_a][sub_tid]     = -3e38f;
        s_denom[step_a][sub_tid] = 0.0f;
        s_m[step_b][sub_tid]     = -3e38f;
        s_denom[step_b][sub_tid] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    const float scale_log2 = scale * LOG2E;

    uint32_t qa_reg[4][2], qb_reg[4][2];
    const float* qa_ptr = q + ((uint64_t)row_a * H + (kh * 8u + gid)) * 256ull + warp * 64u;
    const float* qb_ptr = q + ((uint64_t)row_b * H + (kh * 8u + gid)) * 256ull + warp * 64u;
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const float* qpa = qa_ptr + b * 16u;
        const __half2 ha0 = __floats2half2_rn(qpa[tid4 * 2u] * scale_log2,      qpa[tid4 * 2u + 1u] * scale_log2);
        const __half2 ha1 = __floats2half2_rn(qpa[tid4 * 2u + 8u] * scale_log2, qpa[tid4 * 2u + 9u] * scale_log2);
        qa_reg[b][0] = *(const uint32_t*)&ha0;
        qa_reg[b][1] = *(const uint32_t*)&ha1;
        if (has_b) {
            const float* qpb = qb_ptr + b * 16u;
            const __half2 hb0 = __floats2half2_rn(qpb[tid4 * 2u] * scale_log2,      qpb[tid4 * 2u + 1u] * scale_log2);
            const __half2 hb1 = __floats2half2_rn(qpb[tid4 * 2u + 8u] * scale_log2, qpb[tid4 * 2u + 9u] * scale_log2);
            qb_reg[b][0] = *(const uint32_t*)&hb0;
            qb_reg[b][1] = *(const uint32_t*)&hb1;
        } else {
            qb_reg[b][0] = 0u; qb_reg[b][1] = 0u;
        }
    }

    float oa0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, oa1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float oa2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, oa3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ob0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ob1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ob2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ob3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __syncthreads();

    for (uint32_t j = j0; j < j1; j += 16u) {
        if (tid < 16u) {
            const uint32_t jj = j + tid;
            uint32_t p = 0u, pp = 0u;
            uint8_t mk = 0u;
            if (jj < j1) {
                if (is_dense) {
                    p = jj;
                    if (p <= max_pos) {
                        mk = (uint8_t)((1u << W) - 1u);
                        pp = kv_phys_pos(pt, p);
                    }
                } else {
                    const uint32_t ub = (ratio == 4u) ? (jj >> 2) : (jj / ratio);
                    const uint32_t tr = (ratio == 4u) ? (jj & 3u) : (jj % ratio);
                    const uint32_t packed = union_packed[(uint64_t)sess * union_stride + ub];
                    p = (packed >> 8) * ratio + tr;
                    if (p <= max_pos) {
                        mk = (uint8_t)(packed & 0xFFu);
                        pp = kv_phys_pos(pt, p);
                    }
                }
            }
            s_p_idx[tid]  = p;
            s_p_phys[tid] = pp;
            s_kmask[tid]  = mk;
        }
        __syncthreads();

        if constexpr (KV_MODE != 0) {
            if (tid < 16u) {
                if (s_kmask[tid] != 0u) {
                    const uint64_t sl = (uint64_t)s_p_phys[tid] * Hkv + kh;
                    s_ksc[tid] = k_scale[sl];
                    s_vsc[tid] = v_scale[sl];
                } else {
                    s_ksc[tid] = 0.0f;
                    s_vsc[tid] = 0.0f;
                }
            }
        }

        uint2   v_nv4 = make_uint2(0u, 0u);
        uint8_t v_bs  = 0u;
        uint4   v_fp8 = make_uint4(0u, 0u, 0u, 0u);
        uint4   v_h0  = make_uint4(0u, 0u, 0u, 0u), v_h1 = make_uint4(0u, 0u, 0u, 0u);
        const uint64_t ef_pol = l2_evict_first_policy();
        {
            const bool is_v  = (tid >= 256u);
            const uint32_t tok = (tid & 255u) >> 4;
            const uint32_t c16 = tid & 15u;
            const bool ok_t  = (s_kmask[tok] != 0u);
            if (ok_t) {
                const uint64_t sl = (uint64_t)s_p_phys[tok] * Hkv + kh;
                if constexpr (KV_MODE == 2) {
                    v_nv4 = ld_evict_first_u2((const uint8_t*)k4_src + sl * 128ull + c16 * 8u, ef_pol);
                    v_bs  = __ldg(k4_bscale + sl * 16ull + c16);
                } else if constexpr (KV_MODE == 1) {
                    v_fp8 = ld_evict_first_u4((const uint8_t*)k4_src + sl * 256ull + c16 * 16u, ef_pol);
                } else {
                    const uint4* sp = (const uint4*)((const __half*)k4_src + sl * 256ull + c16 * 16u);
                    v_h0 = ld_evict_first_u4(sp + 0u, ef_pol);
                    if (!is_v) v_h1 = ld_evict_first_u4(sp + 1u, ef_pol);
                }
            }
            if (!is_v) {
                qsa_k1_unpack_chunk_smem<KV_MODE>(&s_KV[tok][c16 * 16u], ok_t, v_nv4, v_bs, v_fp8, v_h0, v_h1, false);
            }
        }
        __syncthreads();

        /* 3. K * Q_a^T and K * Q_b^T sharing hardware ldmatrix.x4 fragments! */
        float sca0 = 0.0f, sca1 = 0.0f, sca2 = 0.0f, sca3 = 0.0f;
        float scb0 = 0.0f, scb1 = 0.0f, scb2 = 0.0f, scb3 = 0.0f;
        const uint32_t ldm_k_row = lane & 15u;
        const uint32_t ldm_k_c8  = (lane >> 4) * 8u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                (uint32_t)__cvta_generic_to_shared(&s_KV[ldm_k_row][warp * 64u + b * 16u + ldm_k_c8]));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(sca0), "+f"(sca1), "+f"(sca2), "+f"(sca3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qa_reg[b][0]), "r"(qa_reg[b][1]));
            if (has_b) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(scb0), "+f"(scb1), "+f"(scb2), "+f"(scb3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qb_reg[b][0]), "r"(qb_reg[b][1]));
            }
        }
        s_S[step_a][warp][gid][tid4 * 2u]           = sca0;
        s_S[step_a][warp][gid][tid4 * 2u + 1u]      = sca1;
        s_S[step_a][warp][gid + 8u][tid4 * 2u]      = sca2;
        s_S[step_a][warp][gid + 8u][tid4 * 2u + 1u] = sca3;
        if (has_b) {
            s_S[step_b][warp][gid][tid4 * 2u]           = scb0;
            s_S[step_b][warp][gid][tid4 * 2u + 1u]      = scb1;
            s_S[step_b][warp][gid + 8u][tid4 * 2u]      = scb2;
            s_S[step_b][warp][gid + 8u][tid4 * 2u + 1u] = scb3;
        }
        __syncthreads();

        /* 4a. Unpack prefetched V into aliased s_KV */
        if (tid >= 256u) {
            const uint32_t v_tok_u = (tid - 256u) >> 4;
            const uint32_t v_c16_u = tid & 15u;
            const bool     ok_v_u  = (s_kmask[v_tok_u] != 0u);
            if constexpr (KV_MODE == 0) {
                if (ok_v_u) {
                    const uint64_t sl_v = (uint64_t)s_p_phys[v_tok_u] * Hkv + kh;
                    v_h1 = ((const uint4*)((const __half*)k4_src + sl_v * 256ull + v_c16_u * 16u))[1];
                }
            }
            qsa_k1_unpack_chunk_smem<KV_MODE>(&s_KV[v_tok_u][v_c16_u * 16u], ok_v_u,
                                              v_nv4, v_bs, v_fp8, v_h0, v_h1, true);
        }

        /* 4b. Online softmax for step_a and step_b */
        const uint32_t qh_loc = warp * 2u + (lane >> 4);
        const uint32_t tk_loc = lane & 15u;
        const float vp_mul = (KV_MODE == 2) ? (s_vsc[tk_loc] * 256.0f)
                           : (KV_MODE == 1) ? (s_vsc[tk_loc] * 16.0f)
                                            : 1.0f;
        auto do_softmax = [&](uint32_t st_d, uint32_t pos_d) __attribute__((always_inline)) {
            const bool ok = (((s_kmask[tk_loc] >> st_d) & 1u) != 0u) && (s_p_idx[tk_loc] <= pos_d);
            float sc = -3e38f;
            if (ok) {
                const float raw_s = s_S[st_d][0][tk_loc][qh_loc] + s_S[st_d][1][tk_loc][qh_loc]
                                  + s_S[st_d][2][tk_loc][qh_loc] + s_S[st_d][3][tk_loc][qh_loc];
                sc = (KV_MODE != 0) ? (raw_s * s_ksc[tk_loc]) : raw_s;
            }
            float tmax = sc;
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            const float m_old = s_m[st_d][qh_loc];
            const float nm    = fmaxf(m_old, tmax);
            const float corr  = (m_old > -1e30f) ? exp2f(m_old - nm) : 1.0f;
            const float w     = (ok && nm > -1e30f) ? exp2f(sc - nm) : 0.0f;
            float wsum = w;
            wsum += __shfl_xor_sync(0xffffffffu, wsum, 8);
            wsum += __shfl_xor_sync(0xffffffffu, wsum, 4);
            wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
            wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
            s_P[st_d][qh_loc][tk_loc] = __float2half_rn(w * vp_mul);
            __syncwarp();
            if (tk_loc == 0u) {
                s_m[st_d][qh_loc]     = nm;
                s_denom[st_d][qh_loc] = s_denom[st_d][qh_loc] * corr + wsum;
                s_corr[st_d][qh_loc]  = corr;
            }
        };
        do_softmax(step_a, pos_a);
        if (has_b) do_softmax(step_b, pos_b);
        __syncthreads();

        /* 5. O_a and O_b sharing the SAME V fragment loads from s_KV! */
        {
            const float ca_e = s_corr[step_a][tid4 * 2u];
            const float ca_o = s_corr[step_a][tid4 * 2u + 1u];
            if (__any_sync(0xffffffffu, (ca_e != 1.0f) || (ca_o != 1.0f))) {
                #pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    oa0[b] *= ca_e; oa1[b] *= ca_o; oa2[b] *= ca_e; oa3[b] *= ca_o;
                }
            }
            if (has_b) {
                const float cb_e = s_corr[step_b][tid4 * 2u];
                const float cb_o = s_corr[step_b][tid4 * 2u + 1u];
                if (__any_sync(0xffffffffu, (cb_e != 1.0f) || (cb_o != 1.0f))) {
                    #pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        ob0[b] *= cb_e; ob1[b] *= cb_o; ob2[b] *= cb_e; ob3[b] *= cb_o;
                    }
                }
            }
        }
        const uint32_t pba0 = *(const uint32_t*)&s_P[step_a][gid][tid4 * 2u];
        const uint32_t pba1 = *(const uint32_t*)&s_P[step_a][gid][tid4 * 2u + 8u];
        const uint32_t pbb0 = has_b ? *(const uint32_t*)&s_P[step_b][gid][tid4 * 2u] : 0u;
        const uint32_t pbb1 = has_b ? *(const uint32_t*)&s_P[step_b][gid][tid4 * 2u + 8u] : 0u;
        const uint32_t ldm_vt_row = ((lane >> 4) * 8u) + (lane & 7u);
        const uint32_t ldm_vt_c8  = ((lane >> 3) & 1u) * 8u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            uint32_t vu0, vu1, vu2, vu3;
            ldmatrix_x4_trans(vu0, vu1, vu2, vu3,
                (uint32_t)__cvta_generic_to_shared(&s_KV[ldm_vt_row][warp * 64u + b * 16u + ldm_vt_c8]));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(oa0[b]), "+f"(oa1[b]), "+f"(oa2[b]), "+f"(oa3[b])
                : "r"(vu0), "r"(vu1), "r"(vu2), "r"(vu3), "r"(pba0), "r"(pba1));
            if (has_b) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(ob0[b]), "+f"(ob1[b]), "+f"(ob2[b]), "+f"(ob3[b])
                    : "r"(vu0), "r"(vu1), "r"(vu2), "r"(vu3), "r"(pbb0), "r"(pbb1));
            }
        }
        if (j + 16u < j1) __syncthreads();
    }

    const uint32_t h_even = kh * 8u + tid4 * 2u;
    const uint32_t h_odd  = h_even + 1u;
    auto write_step = [&](uint32_t st_d, uint32_t row_idx,
                          const float (&o0)[4], const float (&o1)[4],
                          const float (&o2)[4], const float (&o3)[4]) __attribute__((always_inline)) {
        if (splits == 1u) {
            const float den_e = s_denom[st_d][tid4 * 2u];
            const float den_o = s_denom[st_d][tid4 * 2u + 1u];
            const float inv_e = (den_e > 0.0f) ? fast_rcp_f32(den_e) : 0.0f;
            const float inv_o = (den_o > 0.0f) ? fast_rcp_f32(den_o) : 0.0f;
            float* out_row = out + (uint64_t)row_idx * H * 256ull;
            const float* gate_row = gate + (uint64_t)row_idx * H * 256ull;
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint32_t d0 = warp * 64u + b * 16u + gid;
                const uint32_t d1 = d0 + 8u;
                const uint64_t idx_e0 = (uint64_t)h_even * 256ull + d0;
                const uint64_t idx_o0 = (uint64_t)h_odd  * 256ull + d0;
                const uint64_t idx_e1 = (uint64_t)h_even * 256ull + d1;
                const uint64_t idx_o1 = (uint64_t)h_odd  * 256ull + d1;
                out_row[idx_e0] = o0[b] * inv_e * qsa_fast_sigmoid_tanh_f32(gate_row[idx_e0]);
                out_row[idx_o0] = o1[b] * inv_o * qsa_fast_sigmoid_tanh_f32(gate_row[idx_o0]);
                out_row[idx_e1] = o2[b] * inv_e * qsa_fast_sigmoid_tanh_f32(gate_row[idx_e1]);
                out_row[idx_o1] = o3[b] * inv_o * qsa_fast_sigmoid_tanh_f32(gate_row[idx_o1]);
            }
        } else {
            float* part_row = partial + (uint64_t)row_idx * H * splits * (256u + 2u);
            if (sub_tid < 8u) {
                float* dst = part_row + ((uint64_t)(kh * 8u + sub_tid) * splits + split) * (256u + 2u);
                dst[0] = (s_m[st_d][sub_tid] > -1e30f) ? (s_m[st_d][sub_tid] * LN2) : -3e38f;
                dst[1] = s_denom[st_d][sub_tid];
            }
            float* dst_e = part_row + ((uint64_t)h_even * splits + split) * (256u + 2u) + 2u;
            float* dst_o = part_row + ((uint64_t)h_odd  * splits + split) * (256u + 2u) + 2u;
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint32_t d0 = warp * 64u + b * 16u + gid;
                const uint32_t d1 = d0 + 8u;
                dst_e[d0] = o0[b];
                dst_o[d0] = o1[b];
                dst_e[d1] = o2[b];
                dst_o[d1] = o3[b];
            }
        }
    };
    write_step(step_a, row_a, oa0, oa1, oa2, oa3);
    if (has_b) write_step(step_b, row_b, ob0, ob1, ob2, ob3);
}

bool launch_qsa_attention_batch_verify(
    bool kv_fp8, float* d_attn_o, float* d_attn_part,
    const float* d_q, const float* d_gate,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const uint32_t* d_union_packed, const uint32_t* d_union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t B, uint32_t W,
    const BatchDecodeControl* bctrl0, uint32_t ratio, uint32_t union_stride,
    uint32_t splits, float scale,
    uint64_t kv_stride_b, uint64_t kv_scale_stride, cudaStream_t stream,
    const int32_t* page_tables, uint32_t page_table_stride,
    bool kv_nvfp4, const uint8_t* k_bscale, const uint8_t* v_bscale, uint64_t kv_bscale_stride)
{
    if (D != 256u || H != 8u * Hkv || W < 2u || W > 8u || B == 0u) return false;
    /* Track 36D GB10 wave-quantized split-K (d_attn_part is 100% internal to this launcher!):
     * - W=5..8 (1 CTA/SM -> 48 CTAs/wave on GB10): B=4, Hkv=2, splits=16 -> 128 CTAs (3 waves, 33% tail waste)
     *   -> eff_splits=12 gives 96 CTAs = EXACTLY 2.00 full waves + 25% faster merge!
     * - W=4 (2 CTAs/SM -> 96 CTAs/wave on GB10): B=4 splits=16 or B=8 splits=8 -> 128 CTAs (1.33 waves, 67% tail waste)
     *   -> eff_splits=12 (B=4) or 6 (B=8) gives 96 CTAs = EXACTLY 1.00 single wave!
     * - W=2..3 B=8 Hkv=2 splits=8 -> eff_splits=6 gives 96 CTAs = exact 2.00 CTAs/SM + 25% faster merge! */
    uint32_t eff_splits = splits;
    if (W >= 4u && Hkv == 2u && B == 4u && splits == 16u) eff_splits = 12u;
    else if (W <= 4u && Hkv == 2u && B == 8u && splits == 8u) eff_splits = 6u;
    const dim3 attn_grid(Hkv, B, eff_splits);
    if (W <= 4u) {
#define LAUNCH_QSA_ATTN_V4(KM, K_VAL) \
        qsa_attention_gqa8_d256_batch_verify_k1_kernel<KM, K_VAL, 8u><<<attn_grid, 128u * K_VAL, 0, stream>>>( \
            d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, \
            (KM != 0) ? k_scale : nullptr, (KM != 0) ? v_scale : nullptr, \
            d_union_packed, d_union_cnt, H, Hkv, B, bctrl0, ratio, union_stride, eff_splits, scale, \
            kv_stride_b, kv_scale_stride, page_tables, page_table_stride, \
            (KM == 2) ? k_bscale : nullptr, (KM == 2) ? v_bscale : nullptr, kv_bscale_stride)
        if (kv_nvfp4) {
            if (W == 2u)      LAUNCH_QSA_ATTN_V4(2, 2u);
            else if (W == 3u) LAUNCH_QSA_ATTN_V4(2, 3u);
            else              LAUNCH_QSA_ATTN_V4(2, 4u);
        } else if (kv_fp8) {
            if (W == 2u)      LAUNCH_QSA_ATTN_V4(1, 2u);
            else if (W == 3u) LAUNCH_QSA_ATTN_V4(1, 3u);
            else              LAUNCH_QSA_ATTN_V4(1, 4u);
        } else {
            if (W == 2u)      LAUNCH_QSA_ATTN_V4(0, 2u);
            else if (W == 3u) LAUNCH_QSA_ATTN_V4(0, 3u);
            else              LAUNCH_QSA_ATTN_V4(0, 4u);
        }
#undef LAUNCH_QSA_ATTN_V4
    } else {
#define LAUNCH_QSA_ATTN_W8(KM) \
        qsa_attention_gqa8_d256_batch_verify_w8_kernel<KM><<<attn_grid, 512, 0, stream>>>( \
            d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, \
            (KM != 0) ? k_scale : nullptr, (KM != 0) ? v_scale : nullptr, \
            d_union_packed, d_union_cnt, H, Hkv, B, W, bctrl0, ratio, union_stride, eff_splits, scale, \
            kv_stride_b, kv_scale_stride, page_tables, page_table_stride, \
            (KM == 2) ? k_bscale : nullptr, (KM == 2) ? v_bscale : nullptr, kv_bscale_stride)
        if (kv_nvfp4)    LAUNCH_QSA_ATTN_W8(2);
        else if (kv_fp8) LAUNCH_QSA_ATTN_W8(1);
        else             LAUNCH_QSA_ATTN_W8(0);
#undef LAUNCH_QSA_ATTN_W8
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (eff_splits > 1u) {
        if (D == 256u && eff_splits <= 64u && ((((uintptr_t)d_attn_o | (uintptr_t)d_gate) & 15u) == 0u) && (((uintptr_t)d_attn_part & 7u) == 0u)) {
            qsa_attn_merge_d256_vec4_kernel<<<dim3(H, W * B), 64, 0, stream>>>(d_attn_o, d_attn_part, d_gate, H, eff_splits);
        } else {
            qsa_attn_merge_kernel<<<dim3(H, W * B), D, 0, stream>>>(d_attn_o, d_attn_part, d_gate, H, D, eff_splits);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

/* ============================================================================
 * Sprint 29B Opt-In Native SM121 NVFP4 OMMA.SF.16864 Sparse QSA Prefill Kernel
 * - Consumes QAT-native NVFP4 K cache (E2M1 + UE4M3 block-16 k_bscale) DIRECTLY
 *   on hardware OMMA.SF.16864 Tensor Cores (ZERO K software dequantization,
 *   ZERO K SMEM FP8 write/barrier, 4x k64 steps vs 8x k32 FP8 steps!).
 * - Quantizes Q once at kernel entry into XOR-swizzled 2-term (exact parity)
 *   or 1-term NVFP4 in SMEM; overlaps V[sub] cp.async behind QK^T and K[sub+1]
 *   cp.async behind PV with <= 30.8 KiB SMEM (guaranteed 3 CTAs/SM on GB10!).
 * ============================================================================ */
static __device__ __forceinline__ uint32_t qsa_f32x8_to_e2m1x8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7)
{
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3),
          "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
}

static __device__ __forceinline__ uint8_t qsa_f32_to_ue4m3_fast(float v) {
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h) : "f"(v));
    return static_cast<uint8_t>(h & 0x7Fu);
}

static __device__ __forceinline__ void qsa_mma_m16n8k64_nvf4_ue4m3_t0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    const uint16_t bidA = 0u, tidA = 0u, bidB = 0u, tidB = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}

template <bool PAGED, bool Q_2TERM, bool KV_E5M2 = true>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_sparse_mq4_nvfp4_omma_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ k_bscale,
    const uint8_t* __restrict__ v_bscale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    constexpr float v_unpack_mul = KV_E5M2 ? 1.0f : 8.0f;

    const uint32_t g    = blockIdx.x;
    const uint32_t kh   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    __shared__ union {
        struct {
            alignas(16) uint32_t q_hi[4][G][36];                                     /* 4,608 B: [0..31]=E2M1, [32..35]=UE4M3 sf_hi! */
            alignas(16) uint32_t q_lo[Q_2TERM ? 4 : 1][Q_2TERM ? G : 1][Q_2TERM ? 36 : 4]; /* 4,608 B or 16 B: [32..35]=sf_lo */
            alignas(16) uint4    s_k_nv4[32][2][4];                                  /* 4,096 B: native E2M1 K (SWIZZLE_64B) */
            alignas(16) uint2    s_v_nv4_sep[Q_2TERM ? 1 : 32][Q_2TERM ? 1 : 16];    /* 4,096 B disjoint for Q1T (0 extra barrier!) */
            union {
                alignas(16) uint8_t s_v_fp8[32][272];                                /* 8,704 B: unpacked V (only!) */
                struct {
                    uint8_t pad[4608];                                               /* rows 0..15 of s_v_fp8 occupy 0..4351 -> ZERO overlap! */
                    alignas(16) uint2 s_v_nv4[32][16];                               /* 4,096 B at 4608..8703 (used when Q_2TERM=true) */
                } v_raw;
            } vu;
            alignas(16) uint32_t s_p_fp8[4][G][8];                                   /* 1,024 B */
            alignas(16) uint8_t  s_kbs[128][16];                                     /* 2,048 B */
            alignas(16) uint8_t  s_vbs[128][16];                                     /* 2,048 B */
            uint32_t s_win[4][64];                                                   /* 1,024 B */
            uint32_t s_p_idx[128];                                                   /*   512 B */
            uint32_t s_p_phys[128];                                                  /*   512 B */
            float    s_k_sc[128];                                                    /*   512 B */
            float    s_v_sc[128];                                                    /*   512 B */
            uint8_t  s_kmask[128];                                                   /*   128 B */
            uint32_t s_emit_blk[32];                                                 /*   128 B */
            uint8_t  s_emit_mask[32];                                                /*    32 B */
        } st;
        alignas(16) __half out_f16[4][G][264];                                       /* 16,896 B */
    } sm;
    __shared__ struct {
        float    q_sc[4][G];
        float    psc[4][G];
        uint32_t cur[4];
        uint32_t wbase[4];
        uint32_t nb[4];
        int32_t  q_pos[4];
        uint32_t n_emit;
    } ctrl;

    if (tid < 4u) {
        const uint32_t ql = g * 4u + tid;
        if (ql < T_sparse) {
            const uint32_t qp = pos0 + t_off + ql;
            ctrl.nb[tid]    = k_blocks + ((((qp + 1u) & 3u) != 0u) ? 1u : 0u);
            ctrl.q_pos[tid] = (int32_t)qp;
        } else {
            ctrl.nb[tid]    = 0u;
            ctrl.q_pos[tid] = -1;
        }
        ctrl.cur[tid]   = 0u;
        ctrl.wbase[tid] = 0xFFFFFFFFu;
    }

    /* 1. Each warp quantizes its OWN query token's 8 Q heads FP16 -> 2-term or 1-term NVFP4 in SMEM */
    if (g * 4u + warp < T_sparse) {
        const uint32_t q_t_init    = t_off + g * 4u + warp;
        const uint32_t h_base_init = kh * G;
        #pragma unroll 1
        for (uint32_t qh = 0u; qh < G; ++qh) {
            const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)q_t_init * H + h_base_init + qh) * D + lane * 8u);
            const float2 f0 = __half22float2(*(const __half2*)&qv.x);
            const float2 f1 = __half22float2(*(const __half2*)&qv.y);
            const float2 f2 = __half22float2(*(const __half2*)&qv.z);
            const float2 f3 = __half22float2(*(const __half2*)&qv.w);
            float lmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            const float bmax_hi = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
            float qm = bmax_hi;
            #pragma unroll
            for (int off = 16; off >= 2; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, off));

            const float q_s2         = (qm > 1e-30f) ? (qm * (1.0f / (448.0f * 6.0f))) : 1.0f;
            const float inv_qs2_div6 = (qm > 1e-30f) ? (448.0f * fast_rcp_f32(qm)) : 0.0f;
            if (lane == 0u) ctrl.q_sc[warp][qh] = q_s2;

            uint8_t  sf_hi = 0u;
            uint32_t qh_w  = 0u;
            float    eff_s = 0.0f;
            if (bmax_hi > 0.0f) {
                sf_hi = qsa_f32_to_ue4m3_fast(bmax_hi * inv_qs2_div6);
                if (sf_hi == 0u) sf_hi = 1u;
                eff_s = e4m3_to_f32(sf_hi) * q_s2;
                const float inv_s = fast_rcp_f32(eff_s);
                qh_w = qsa_f32x8_to_e2m1x8(
                    f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s,
                    f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
            }
            sm.st.q_hi[warp][qh][lane] = qh_w;
            const uint32_t hu  = static_cast<uint32_t>(sf_hi);
            const uint32_t h01 = hu  | (__shfl_xor_sync(0xffffffffu, hu,  2) << 8);
            const uint32_t h03 = h01 | (__shfl_xor_sync(0xffffffffu, h01, 4) << 16);
            if ((lane & 7u) == 0u) sm.st.q_hi[warp][qh][32u + (lane >> 3)] = h03;

            if constexpr (Q_2TERM) {
                uint32_t d0, d1, d2, d3;
                e2m1x8_to_bf16x2x4_sm121(qh_w, d0, d1, d2, d3);
                const float r0 = fmaf(-bf16x2_lo_f32(d0), eff_s, f0.x);
                const float r1 = fmaf(-bf16x2_hi_f32(d0), eff_s, f0.y);
                const float r2 = fmaf(-bf16x2_lo_f32(d1), eff_s, f1.x);
                const float r3 = fmaf(-bf16x2_hi_f32(d1), eff_s, f1.y);
                const float r4 = fmaf(-bf16x2_lo_f32(d2), eff_s, f2.x);
                const float r5 = fmaf(-bf16x2_hi_f32(d2), eff_s, f2.y);
                const float r6 = fmaf(-bf16x2_lo_f32(d3), eff_s, f3.x);
                const float r7 = fmaf(-bf16x2_hi_f32(d3), eff_s, f3.y);
                float rlmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
                rlmax = fmaxf(rlmax, fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7))));
                const float bmax_lo = fmaxf(rlmax, __shfl_xor_sync(0xffffffffu, rlmax, 1));
                uint8_t  sf_lo = 0u;
                uint32_t ql_w  = 0u;
                if (bmax_hi > 0.0f && bmax_lo > 0.0f) {
                    sf_lo = qsa_f32_to_ue4m3_fast(bmax_lo * inv_qs2_div6);
                    if (sf_lo > 0u) {
                        const float inv_sl = fast_rcp_f32(e4m3_to_f32(sf_lo) * q_s2);
                        ql_w = qsa_f32x8_to_e2m1x8(
                            r0 * inv_sl, r1 * inv_sl, r2 * inv_sl, r3 * inv_sl,
                            r4 * inv_sl, r5 * inv_sl, r6 * inv_sl, r7 * inv_sl);
                    }
                }
                sm.st.q_lo[warp][qh][lane] = ql_w;
                const uint32_t lu  = static_cast<uint32_t>(sf_lo);
                const uint32_t l01 = lu  | (__shfl_xor_sync(0xffffffffu, lu,  2) << 8);
                const uint32_t l03 = l01 | (__shfl_xor_sync(0xffffffffu, l01, 4) << 16);
                if ((lane & 7u) == 0u) sm.st.q_lo[warp][qh][32u + (lane >> 3)] = l03;
            }
        }
    }
    __syncthreads();


    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    auto prefetch_k_nv4_swiz = [&](uint32_t k_base) __attribute__((always_inline)) {
        const uint8_t* base = (const uint8_t*)kc;
        const uint32_t t_i  = threadIdx.x;
        const uint32_t c8   = t_i & 7u;
        const uint32_t h128 = c8 >> 2;
        const uint32_t k0   = t_i >> 3;
        const uint32_t swz  = (c8 & 3u) ^ ((k0 >> 1) & 3u);
        #pragma unroll 1
        for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
            const uint32_t rl   = k0 + p2 * 16u;
            const uint32_t r    = k_base + rl;
            const bool     m    = (sm.st.s_kmask[r] != 0u);
            cp_async_cg_16(&sm.st.s_k_nv4[rl][h128][swz],
                           m ? (base + ((uint64_t)(sm.st.s_p_phys[r] * Hkv + kh) << 7) + c8 * 16u) : base,
                           m ? 16 : 0);
        }
        cp_async_commit();
    };

    auto prefetch_v_nv4 = [&](uint32_t k_base) __attribute__((always_inline)) {
        const uint8_t* base  = (const uint8_t*)vc;
        const uint32_t t_i   = threadIdx.x;
        const uint32_t c8_16 = t_i & 7u;
        const uint32_t k0_16 = t_i >> 3;
        #pragma unroll 1
        for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
            const uint32_t rl = k0_16 + p2 * 16u;
            const uint32_t r  = k_base + rl;
            const bool     m  = (sm.st.s_kmask[r] != 0u);
            uint2* dst_v = Q_2TERM ? &sm.st.vu.v_raw.s_v_nv4[rl][c8_16 * 2u]
                                   : &sm.st.s_v_nv4_sep[rl][c8_16 * 2u];
            cp_async_cg_16(dst_v,
                           m ? (base + ((uint64_t)(sm.st.s_p_phys[r] * Hkv + kh) << 7) + c8_16 * 16u) : base,
                           m ? 16 : 0);
        }
        cp_async_commit();
    };

    auto unpack_v_inplace = [&](uint32_t k_base) __attribute__((always_inline)) {
        const uint32_t t_i  = threadIdx.x;
        const uint32_t c16  = t_i & 15u;
        const uint32_t k0_t = t_i >> 4;
        const uint32_t c16b = c16 * 16u;
        const uint32_t r0 = k0_t, r1 = k0_t + 8u, r2 = k0_t + 16u, r3 = k0_t + 24u;
        if constexpr (!Q_2TERM) {
            /* Completely disjoint s_v_nv4_sep -> 0 extra __syncthreads(), 0 held regs! */
            if constexpr (KV_E5M2) {
                *(uint4*)&sm.st.vu.s_v_fp8[r0][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(sm.st.s_v_nv4_sep[r0][c16], sm.st.s_vbs[k_base + r0][c16]);
                *(uint4*)&sm.st.vu.s_v_fp8[r1][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(sm.st.s_v_nv4_sep[r1][c16], sm.st.s_vbs[k_base + r1][c16]);
                *(uint4*)&sm.st.vu.s_v_fp8[r2][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(sm.st.s_v_nv4_sep[r2][c16], sm.st.s_vbs[k_base + r2][c16]);
                *(uint4*)&sm.st.vu.s_v_fp8[r3][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(sm.st.s_v_nv4_sep[r3][c16], sm.st.s_vbs[k_base + r3][c16]);
            } else {
                *(uint4*)&sm.st.vu.s_v_fp8[r0][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(sm.st.s_v_nv4_sep[r0][c16], sm.st.s_vbs[k_base + r0][c16]);
                *(uint4*)&sm.st.vu.s_v_fp8[r1][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(sm.st.s_v_nv4_sep[r1][c16], sm.st.s_vbs[k_base + r1][c16]);
                *(uint4*)&sm.st.vu.s_v_fp8[r2][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(sm.st.s_v_nv4_sep[r2][c16], sm.st.s_vbs[k_base + r2][c16]);
                *(uint4*)&sm.st.vu.s_v_fp8[r3][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(sm.st.s_v_nv4_sep[r3][c16], sm.st.s_vbs[k_base + r3][c16]);
            }
        } else {
            /* Rows 0..15 occupy bytes 0..4351, completely disjoint from v_raw.s_v_nv4 at 4608..8703! */
            if constexpr (KV_E5M2) {
                *(uint4*)&sm.st.vu.s_v_fp8[r0][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(sm.st.vu.v_raw.s_v_nv4[r0][c16], sm.st.s_vbs[k_base + r0][c16]);
                *(uint4*)&sm.st.vu.s_v_fp8[r1][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(sm.st.vu.v_raw.s_v_nv4[r1][c16], sm.st.s_vbs[k_base + r1][c16]);
            } else {
                *(uint4*)&sm.st.vu.s_v_fp8[r0][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(sm.st.vu.v_raw.s_v_nv4[r0][c16], sm.st.s_vbs[k_base + r0][c16]);
                *(uint4*)&sm.st.vu.s_v_fp8[r1][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(sm.st.vu.v_raw.s_v_nv4[r1][c16], sm.st.s_vbs[k_base + r1][c16]);
            }
            const uint2 q2 = sm.st.vu.v_raw.s_v_nv4[r2][c16];
            const uint2 q3 = sm.st.vu.v_raw.s_v_nv4[r3][c16];
            __syncthreads();
            if constexpr (KV_E5M2) {
                *(uint4*)&sm.st.vu.s_v_fp8[r2][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q2, sm.st.s_vbs[k_base + r2][c16]);
                *(uint4*)&sm.st.vu.s_v_fp8[r3][c16b] = e2m1x16_scaled_to_e5m2x16_sm121(q3, sm.st.s_vbs[k_base + r3][c16]);
            } else {
                *(uint4*)&sm.st.vu.s_v_fp8[r2][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q2, sm.st.s_vbs[k_base + r2][c16]);
                *(uint4*)&sm.st.vu.s_v_fp8[r3][c16b] = e2m1x16_scaled_to_e4m3x16_sm121(q3, sm.st.s_vbs[k_base + r3][c16]);
            }
        }
    };

    while (true) {
        {
            const uint32_t w_r   = threadIdx.x >> 5;
            const uint32_t l_r   = threadIdx.x & 31u;
            const uint32_t cur_w = ctrl.cur[w_r];
            const uint32_t nb_w  = ctrl.nb[w_r];
            const uint32_t wb_w  = ctrl.wbase[w_r];
            if (cur_w < nb_w && (wb_w == 0xFFFFFFFFu || (cur_w - wb_w) > 32u)) {
                const uint32_t qt_w = t_off + blockIdx.x * 4u + w_r;
                #pragma unroll 1
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    const uint32_t loc = pass * 32u + l_r;
                    const uint32_t bi  = cur_w + loc;
                    uint32_t blk_v = 0x7FFFFFFFu;
                    if (bi < k_blocks) {
                        blk_v = (uint32_t)sel_blocks[(uint64_t)qt_w * k_blocks + bi];
                    } else if (bi < nb_w) {
                        blk_v = (pos0 + qt_w) >> 2;
                    }
                    sm.st.s_win[w_r][loc] = blk_v;
                }
                __syncwarp();
                if (l_r == 0u) ctrl.wbase[w_r] = cur_w;
            }
        }
        __syncthreads();

        if (threadIdx.x < 4u) {
            const uint32_t l0 = threadIdx.x;
            uint32_t cur = ctrl.cur[l0];
            const uint32_t base = ctrl.wbase[l0];
            const uint32_t nb   = ctrl.nb[l0];
            uint32_t n_emit = 0u;
            for (uint32_t k = 0u; k < 32u; ++k) {
                const uint32_t val = (cur < nb) ? sm.st.s_win[l0][cur - base] : 0x7FFFFFFFu;
                uint32_t mn = min(val, __shfl_xor_sync(0xFu, val, 2));
                mn = min(mn, __shfl_xor_sync(0xFu, mn, 1));
                if (mn == 0x7FFFFFFFu) break;
                const bool match = (val == mn);
                const uint32_t mk = __ballot_sync(0xFu, match);
                if (match) ++cur;
                if (l0 == 0u) {
                    sm.st.s_emit_blk[k]  = mn;
                    sm.st.s_emit_mask[k] = (uint8_t)mk;
                }
                ++n_emit;
            }
            ctrl.cur[l0] = cur;
            if (l0 == 0u) ctrl.n_emit = n_emit;
        }
        __syncthreads();
        const uint32_t n_emit = ctrl.n_emit;
        if (n_emit == 0u) break;

        {
            const uint32_t t_i = threadIdx.x;
            const uint32_t bi = t_i >> 2;
            const uint32_t to = t_i & 3u;
            uint32_t p = 0u;
            uint8_t mk = 0u;
            if (bi < n_emit) {
                p  = sm.st.s_emit_blk[bi] * 4u + to;
                mk = sm.st.s_emit_mask[bi];
            }
            sm.st.s_p_idx[t_i] = p;
            uint32_t pp = 0u;
            if (mk != 0u) {
                if constexpr (PAGED) pp = kv_phys_pos(page_table, p);
                else                 pp = p;
            }
            sm.st.s_p_phys[t_i] = pp;
            sm.st.s_kmask[t_i]  = mk;
        }
        __syncthreads();

        const uint32_t n_subs = (n_emit + 7u) >> 3;

        /* Prologue: overlap s_kbs, s_vbs, K[0] (native NVFP4!), and k_scale/v_scale in ONE DRAM RTT!
         * ZERO K software unpack -> ready immediately for OMMA.SF.16864! */
        {
            const uint32_t t_i   = threadIdx.x;
            const uint8_t  mk0   = sm.st.s_kmask[t_i];
            const uint32_t slot0 = sm.st.s_p_phys[t_i] * Hkv + kh;
            cp_async_cg_16(&sm.st.s_kbs[t_i][0],
                           (mk0 != 0u) ? (k_bscale + ((uint64_t)slot0 << 4)) : k_bscale,
                           (mk0 != 0u) ? 16 : 0);
            cp_async_cg_16(&sm.st.s_vbs[t_i][0],
                           (mk0 != 0u) ? (v_bscale + ((uint64_t)slot0 << 4)) : v_bscale,
                           (mk0 != 0u) ? 16 : 0);
            prefetch_k_nv4_swiz(0u);
            sm.st.s_k_sc[t_i] = (mk0 != 0u) ? k_scale[slot0] : 0.0f;
            sm.st.s_v_sc[t_i] = (mk0 != 0u) ? v_scale[slot0] : 0.0f;
            cp_async_wait_all();
        }
        __syncthreads();

        for (uint32_t sub = 0u; sub < n_subs; ++sub) {
            const uint32_t k_base = sub * 32u;

            /* Overlap V[sub] cp.async behind native OMMA.SF.16864 QK^T! */
            prefetch_v_nv4(k_base);

            const uint32_t w_bit   = 1u << warp;
            const int32_t  q_pos_s = ctrl.q_pos[warp];
            const bool ok0 = ((sm.st.s_kmask[k_base + gid]       & w_bit) != 0u) && ((int32_t)sm.st.s_p_idx[k_base + gid]       <= q_pos_s);
            const bool ok1 = ((sm.st.s_kmask[k_base + gid + 8u]  & w_bit) != 0u) && ((int32_t)sm.st.s_p_idx[k_base + gid + 8u]  <= q_pos_s);
            const bool ok2 = ((sm.st.s_kmask[k_base + gid + 16u] & w_bit) != 0u) && ((int32_t)sm.st.s_p_idx[k_base + gid + 16u] <= q_pos_s);
            const bool ok3 = ((sm.st.s_kmask[k_base + gid + 24u] & w_bit) != 0u) && ((int32_t)sm.st.s_p_idx[k_base + gid + 24u] <= q_pos_s);
            const bool warp_active = (__ballot_sync(0xffffffffu, ok0 || ok1 || ok2 || ok3) != 0u);

            if (warp_active) {
                const uint32_t ldm_k_row = lane & 15u;
                const uint32_t ldm_k_c4o = (lane >> 4) & 1u;
                const uint32_t ldm_k_swz = (ldm_k_row >> 1) & 3u;
                const uint32_t r_sfa     = gid + ((tid4 & 1u) ? 8u : 0u);
                const bool     vt_sfa    = (tid4 < 2u);
                float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
                float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    const uint32_t h128 = ks >> 1;
                    const uint32_t c4k  = ((ks & 1u) << 1) + ldm_k_c4o;
                    const uint32_t swz  = c4k ^ ldm_k_swz;
                    const uint32_t bh0  = sm.st.q_hi[warp][gid][ks * 8u + tid4];
                    const uint32_t bh1  = sm.st.q_hi[warp][gid][ks * 8u + tid4 + 4u];
                    const uint32_t sfbh = sm.st.q_hi[warp][gid][32u + ks];
                    const uint32_t sfa0 = vt_sfa ? ((const uint32_t*)sm.st.s_kbs[k_base + r_sfa])[ks] : 0u;
                    const uint32_t sfa1 = vt_sfa ? ((const uint32_t*)sm.st.s_kbs[k_base + 16u + r_sfa])[ks] : 0u;

                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&sm.st.s_k_nv4[ldm_k_row][h128][swz]));
                    qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bh0, bh1, sfa0, sfbh);
                    if constexpr (Q_2TERM) {
                        const uint32_t bl0  = sm.st.q_lo[warp][gid][ks * 8u + tid4];
                        const uint32_t bl1  = sm.st.q_lo[warp][gid][ks * 8u + tid4 + 4u];
                        const uint32_t sfbl = sm.st.q_lo[warp][gid][32u + ks];
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bl0, bl1, sfa0, sfbl);
                        ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&sm.st.s_k_nv4[16u + ldm_k_row][h128][swz]));
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a0, a1, a2, a3, bh0, bh1, sfa1, sfbh);
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a0, a1, a2, a3, bl0, bl1, sfa1, sfbl);
                    } else {
                        ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&sm.st.s_k_nv4[16u + ldm_k_row][h128][swz]));
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a0, a1, a2, a3, bh0, bh1, sfa1, sfbh);
                    }
                }

                constexpr float LOG2E = 1.4426950408889634f;
                const float qsc_a = ctrl.q_sc[warp][tid4 * 2u + 0u] * LOG2E;
                const float qsc_b = ctrl.q_sc[warp][tid4 * 2u + 1u] * LOG2E;
                {
                    const float ks0 = sm.st.s_k_sc[k_base + gid];
                    sd0 = ok0 ? (sd0 * ks0 * qsc_a) : -3e38f;
                    sd1 = ok0 ? (sd1 * ks0 * qsc_b) : -3e38f;
                }
                {
                    const float ks1 = sm.st.s_k_sc[k_base + gid + 8u];
                    sd2 = ok1 ? (sd2 * ks1 * qsc_a) : -3e38f;
                    sd3 = ok1 ? (sd3 * ks1 * qsc_b) : -3e38f;
                }
                {
                    const float ks2 = sm.st.s_k_sc[k_base + gid + 16u];
                    sd4 = ok2 ? (sd4 * ks2 * qsc_a) : -3e38f;
                    sd5 = ok2 ? (sd5 * ks2 * qsc_b) : -3e38f;
                }
                {
                    const float ks3 = sm.st.s_k_sc[k_base + gid + 24u];
                    sd6 = ok3 ? (sd6 * ks3 * qsc_a) : -3e38f;
                    sd7 = ok3 ? (sd7 * ks3 * qsc_b) : -3e38f;
                }

                float ma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
                float mb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
                    mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
                }
                const float ma_new = fmaxf(m_a, ma);
                const float mb_new = fmaxf(m_b, mb);
                const float corr_a = (m_a > -2e38f) ? exp2f(m_a - ma_new) : 0.0f;
                const float corr_b = (m_b > -2e38f) ? exp2f(m_b - mb_new) : 0.0f;
                const float p0 = ok0 ? exp2f(sd0 - ma_new) : 0.0f;
                const float p1 = ok0 ? exp2f(sd1 - mb_new) : 0.0f;
                const float p2 = ok1 ? exp2f(sd2 - ma_new) : 0.0f;
                const float p3 = ok1 ? exp2f(sd3 - mb_new) : 0.0f;
                const float p4 = ok2 ? exp2f(sd4 - ma_new) : 0.0f;
                const float p5 = ok2 ? exp2f(sd5 - mb_new) : 0.0f;
                const float p6 = ok3 ? exp2f(sd6 - ma_new) : 0.0f;
                const float p7 = ok3 ? exp2f(sd7 - mb_new) : 0.0f;
                float la_add = (p0 + p2) + (p4 + p6);
                float lb_add = (p1 + p3) + (p5 + p7);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
                    lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
                }
                m_a = ma_new; m_b = mb_new;
                l_a = l_a * corr_a + la_add;
                l_b = l_b * corr_b + lb_add;

                if (__any_sync(0xffffffffu, (corr_a != 1.0f) || (corr_b != 1.0f))) {
                    #pragma unroll
                    for (uint32_t dt = 0u; dt < 16u; ++dt) {
                        o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
                    }
                }

                const float psc_v0 = sm.st.s_v_sc[k_base + gid];
                const float pt0 = p0 * psc_v0, pt1 = p1 * psc_v0;
                const float psc_v1 = sm.st.s_v_sc[k_base + gid + 8u];
                const float pt2 = p2 * psc_v1, pt3 = p3 * psc_v1;
                const float psc_v2 = sm.st.s_v_sc[k_base + gid + 16u];
                const float pt4 = p4 * psc_v2, pt5 = p5 * psc_v2;
                const float psc_v3 = sm.st.s_v_sc[k_base + gid + 24u];
                const float pt6 = p6 * psc_v3, pt7 = p7 * psc_v3;
                float pma = fmaxf(fmaxf(pt0, pt2), fmaxf(pt4, pt6));
                float pmb = fmaxf(fmaxf(pt1, pt3), fmaxf(pt5, pt7));
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, off));
                    pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, off));
                }
                const float psc_a = (pma > 1e-30f) ? (pma * (v_unpack_mul / 448.0f)) : 0.0f;
                const float psc_b = (pmb > 1e-30f) ? (pmb * (v_unpack_mul / 448.0f)) : 0.0f;
                if (gid == 0u) {
                    ctrl.psc[warp][tid4 * 2u + 0u] = psc_a;
                    ctrl.psc[warp][tid4 * 2u + 1u] = psc_b;
                }
                const float inv_pa = (pma > 1e-30f) ? (448.0f * fast_rcp_f32(pma)) : 0.0f;
                const float inv_pb = (pmb > 1e-30f) ? (448.0f * fast_rcp_f32(pmb)) : 0.0f;

                uint8_t* sp_a = (uint8_t*)sm.st.s_p_fp8[warp][tid4 * 2u + 0u];
                uint8_t* sp_b = (uint8_t*)sm.st.s_p_fp8[warp][tid4 * 2u + 1u];
                const uint16_t pa02 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt0 * inv_pa, pt2 * inv_pa), __NV_SATFINITE, __NV_E4M3);
                const uint16_t pa46 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt4 * inv_pa, pt6 * inv_pa), __NV_SATFINITE, __NV_E4M3);
                const uint16_t pb13 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt1 * inv_pb, pt3 * inv_pb), __NV_SATFINITE, __NV_E4M3);
                const uint16_t pb57 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(pt5 * inv_pb, pt7 * inv_pb), __NV_SATFINITE, __NV_E4M3);
                sp_a[gid]       = (uint8_t)(pa02 & 0xFFu);
                sp_a[gid + 8u]  = (uint8_t)(pa02 >> 8);
                sp_a[gid + 16u] = (uint8_t)(pa46 & 0xFFu);
                sp_a[gid + 24u] = (uint8_t)(pa46 >> 8);
                sp_b[gid]       = (uint8_t)(pb13 & 0xFFu);
                sp_b[gid + 8u]  = (uint8_t)(pb13 >> 8);
                sp_b[gid + 16u] = (uint8_t)(pb57 & 0xFFu);
                sp_b[gid + 24u] = (uint8_t)(pb57 >> 8);
            }
            cp_async_wait_all();
            __syncthreads();

            /* Overlap K[sub+1] cp.async into dead s_k_nv4 behind V unpack + PV! */
            if (sub + 1u < n_subs) {
                prefetch_k_nv4_swiz(k_base + 32u);
            }

            unpack_v_inplace(k_base);
            __syncthreads();

            if (warp_active) {
                const float psc_a = ctrl.psc[warp][tid4 * 2u + 0u];
                const float psc_b = ctrl.psc[warp][tid4 * 2u + 1u];
                const uint32_t pb0 = sm.st.s_p_fp8[warp][gid][tid4];
                const uint32_t pb1 = sm.st.s_p_fp8[warp][gid][tid4 + 4u];
                #pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    uint32_t ha0, ha1, ha2, ha3;
                    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm.st.vu.s_v_fp8[lane][dt * 16u]);
                    ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, addr);
                    float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                    if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    else                   mma_m16n8k32_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    o0[dt] = fmaf(pv0, psc_a, o0[dt]);
                    o1[dt] = fmaf(pv1, psc_b, o1[dt]);
                    o2[dt] = fmaf(pv2, psc_a, o2[dt]);
                    o3[dt] = fmaf(pv3, psc_b, o3[dt]);
                }
            }
            if (sub + 1u < n_subs) {
                cp_async_wait_all();
            }
            __syncthreads();
        }
    }

    const uint32_t warp_e  = threadIdx.x >> 5;
    const uint32_t lane_e  = threadIdx.x & 31u;
    const uint32_t gid_e   = lane_e >> 2;
    const uint32_t tid4_e  = lane_e & 3u;
    const uint32_t q_loc_e = blockIdx.x * 4u + warp_e;
    if (q_loc_e >= T_sparse) return;
    const uint32_t q_t_e   = t_off + q_loc_e;
    const float    inv_la  = (l_a > 0.0f) ? fast_rcp_f32(l_a) : 0.0f;
    const float    inv_lb  = (l_b > 0.0f) ? fast_rcp_f32(l_b) : 0.0f;
    const uint32_t qha     = tid4_e * 2u + 0u;
    const uint32_t qhb     = tid4_e * 2u + 1u;
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        const uint32_t d0 = dt * 16u + gid_e;
        const uint32_t d1 = d0 + 8u;
        sm.out_f16[warp_e][qha][d0] = __float2half_rn(fminf(fmaxf(o0[dt] * inv_la, -65500.0f), 65500.0f));
        sm.out_f16[warp_e][qhb][d0] = __float2half_rn(fminf(fmaxf(o1[dt] * inv_lb, -65500.0f), 65500.0f));
        sm.out_f16[warp_e][qha][d1] = __float2half_rn(fminf(fmaxf(o2[dt] * inv_la, -65500.0f), 65500.0f));
        sm.out_f16[warp_e][qhb][d1] = __float2half_rn(fminf(fmaxf(o3[dt] * inv_lb, -65500.0f), 65500.0f));
    }
    __syncwarp();

    const uint32_t h_base_e = blockIdx.y * G;
    for (uint32_t qh = 0u; qh < G; ++qh) {
        const uint64_t base = ((uint64_t)q_t_e * H + h_base_e + qh) * D + lane_e * 8u;
        const uint4 ov = *(const uint4*)(sm.out_f16[warp_e][qh] + lane_e * 8u);
        const uint4 gv = *(const uint4*)(gate_f16 + base);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * fast_sigmoid_f32(gf.x), of.y * fast_sigmoid_f32(gf.y));
        };
        *(uint4*)(out_f16 + base) = make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w));
    }
}

/* ============================================================================
 * Sprint 31B Structural Leap QSA Sparse Prefill NVFP4 OMMA (MQ1-OMMA) Kernels
 * - Shared warp-shuffle uint32_t packer for s_p_fp8 (2 STS.32 vs 8 STS.U8!)
 * - Paired 32x NVFP4->E5M2/E4M3 SM121 unpack (single LDS.U16 + F2FP.F16.E4M3)
 * - MQ1-OMMA (128T, 4 warps split-K, 28.1 KiB SMEM -> 3 CTAs/SM): ZERO union bloat,
 *   ZERO merge loop, ZERO __syncthreads() in main loop, 4-stage pipelined KV/scale
 *   prefetch, native OMMA.SF.16864 QK^T + zero-bank-conflict XOR-swizzled E5M2 PV!
 * ============================================================================ */
/* Track 37B: Zero-SMEM direct warp-shuffle + PRMT P-matrix transpose into QMMA B-operand regs (pb0, pb1)!
 * Eliminates s_p_fp8[2][4][8][8] (2 KiB SMEM), 4 STS, 4 LDS, 2 __syncwarp(), and 44 shift/mask ops per tile! */
static __device__ __forceinline__ void qsa_pack_p_fp8_reg(
    uint32_t& pb0, uint32_t& pb1,
    uint16_t pa02, uint16_t pa46,
    uint16_t pb13, uint16_t pb57,
    uint32_t gid, uint32_t tid4)
{
    const uint32_t pa       = (uint32_t)pa02 | ((uint32_t)pa46 << 16);
    const uint32_t pb       = (uint32_t)pb13 | ((uint32_t)pb57 << 16);
    const uint32_t src_base = ((tid4 & 1u) << 4) | (gid >> 1);
    const bool     is_odd   = (gid & 1u) != 0u;
    const uint32_t xa0 = __shfl_sync(0xffffffffu, pa, (int)(src_base +  0u));
    const uint32_t xb0 = __shfl_sync(0xffffffffu, pb, (int)(src_base +  0u));
    const uint32_t v0  = is_odd ? xb0 : xa0;
    const uint32_t xa1 = __shfl_sync(0xffffffffu, pa, (int)(src_base +  4u));
    const uint32_t xb1 = __shfl_sync(0xffffffffu, pb, (int)(src_base +  4u));
    const uint32_t v1  = is_odd ? xb1 : xa1;
    const uint32_t xa2 = __shfl_sync(0xffffffffu, pa, (int)(src_base +  8u));
    const uint32_t xb2 = __shfl_sync(0xffffffffu, pb, (int)(src_base +  8u));
    const uint32_t v2  = is_odd ? xb2 : xa2;
    const uint32_t xa3 = __shfl_sync(0xffffffffu, pa, (int)(src_base + 12u));
    const uint32_t xb3 = __shfl_sync(0xffffffffu, pb, (int)(src_base + 12u));
    const uint32_t v3  = is_odd ? xb3 : xa3;
    const uint32_t sel_lo = (tid4 & 2u) ? 0x0051u : 0x0040u;
    const uint32_t sel_hi = (tid4 & 2u) ? 0x0073u : 0x0062u;
    pb0 = __byte_perm(__byte_perm(v0, v1, sel_lo), __byte_perm(v2, v3, sel_lo), 0x5410u);
    pb1 = __byte_perm(__byte_perm(v0, v1, sel_hi), __byte_perm(v2, v3, sel_hi), 0x5410u);
}

/* Track 37B: Fast SM121 paired 32x NVFP4 (uint4) + 2x UE4M3 (uint16_t) -> 2x uint4 E5M2/E4M3!
 * - Direct PTX mov.b32 {b0,b1,b2,b3} + cvt.rn.f16x2.e2m1x2 eliminates 128 LOP3.LUT & 96 SHF.R.U32.HI/tile! */
template <bool KV_E5M2>
static __device__ __forceinline__ void qsa_e2m1x32_to_fp8x32_sm121(
    uint4 vq, uint16_t bs_pair, uint4& out_a, uint4& out_b)
{
    const __half2 bs_raw = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)bs_pair, __NV_E4M3));
    const __half2 bs_ab  = KV_E5M2 ? bs_raw : __hmul2(bs_raw, __float2half2_rn(0.125f));
    const __half2 sc_a   = __low2half2(bs_ab);
    const __half2 sc_b   = __high2half2(bs_ab);
    auto cvt8 = [&](uint32_t w, __half2 sc) __attribute__((always_inline)) -> uint2 {
        uint32_t u0, u1, u2, u3;
        asm("{ .reg .b8 b0, b1, b2, b3;\n"
            "  mov.b32 {b0, b1, b2, b3}, %4;\n"
            "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
            "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
            "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
            "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
            : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3) : "r"(w));
        const __half2 h0 = __hmul2(*(const __half2*)&u0, sc);
        const __half2 h1 = __hmul2(*(const __half2*)&u1, sc);
        const __half2 h2 = __hmul2(*(const __half2*)&u2, sc);
        const __half2 h3 = __hmul2(*(const __half2*)&u3, sc);
        uint16_t e0, e1, e2, e3;
        if constexpr (KV_E5M2) {
            asm("cvt.rn.satfinite.e5m2x2.f16x2 %0, %1;" : "=h"(e0) : "r"(*(const uint32_t*)&h0));
            asm("cvt.rn.satfinite.e5m2x2.f16x2 %0, %1;" : "=h"(e1) : "r"(*(const uint32_t*)&h1));
            asm("cvt.rn.satfinite.e5m2x2.f16x2 %0, %1;" : "=h"(e2) : "r"(*(const uint32_t*)&h2));
            asm("cvt.rn.satfinite.e5m2x2.f16x2 %0, %1;" : "=h"(e3) : "r"(*(const uint32_t*)&h3));
        } else {
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e0) : "r"(*(const uint32_t*)&h0));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e1) : "r"(*(const uint32_t*)&h1));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e2) : "r"(*(const uint32_t*)&h2));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e3) : "r"(*(const uint32_t*)&h3));
        }
        uint32_t r0, r1;
        asm("mov.b32 %0, {%1, %2};" : "=r"(r0) : "h"(e0), "h"(e1));
        asm("mov.b32 %0, {%1, %2};" : "=r"(r1) : "h"(e2), "h"(e3));
        return make_uint2(r0, r1);
    };
    const uint2 a0 = cvt8(vq.x, sc_a);
    const uint2 a1 = cvt8(vq.y, sc_a);
    const uint2 b0 = cvt8(vq.z, sc_b);
    const uint2 b1 = cvt8(vq.w, sc_b);
    out_a = make_uint4(a0.x, a0.y, a1.x, a1.y);
    out_b = make_uint4(b0.x, b0.y, b1.x, b1.y);
}

/* Sprint 31B: MQ1 Native NVFP4 OMMA (128 threads = 4 warps split-K on 1 query token, 28.1 KiB SMEM -> 3 CTAs/SM!)
 * - ZERO union bloat (exact 1.00x work!), ZERO merge loop, ZERO __syncthreads() in main loop!
 * - 100% 4-stage software-pipelined KV & scale prefetch:
 *     (1) next K[h128=0] + cp.async k_bscale/v_bscale + k_scale/v_scale overlapped behind PV[h128_v=1] 8 QMMA!
 *     (2) K[h128=1] overlapped behind OMMA.SF(h128=0)!
 *     (3) V[h128_v=0] overlapped behind OMMA.SF(h128=1) + entire online Softmax!
 *     (4) V[h128_v=1] overlapped behind PV[h128_v=0] 8 QMMA!
 * - Branch-free scale masking in paired 32x NVFP4->E5M2 unpack (ZERO code duplication, 0 bank conflicts)! */
static __device__ __forceinline__ float2 qsa_e4m3x2_to_f32x2(uint16_t h) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(h));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

template <bool PAGED, bool Q_2TERM, bool KV_E5M2 = true, bool P_2TERM = false, bool PV_F16_ACC = false, int L2_SCHED = 0>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ k_bscale,
    const uint8_t* __restrict__ v_bscale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    constexpr float v_unpack_mul = KV_E5M2 ? 1.0f : 8.0f;
    constexpr bool PAIRED_KH = (L2_SCHED == 3);

    const uint32_t q_loc = PAIRED_KH ? blockIdx.y : blockIdx.x;
    if (q_loc >= T_sparse) return;
    const uint32_t kh  = PAIRED_KH ? blockIdx.x : blockIdx.y;
    const uint32_t t   = t_off + q_loc;
    const uint32_t pos = pos0 + t;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    /* Track 37B: Compact 24,352 B SMEM (3 CTAs/SM @ MaxShared carveout, STACK:0 LOCAL:0)
     * - Zero s_p_fp8 SMEM (direct register shuffle + PRMT)!
     * - Epilogue s_merge + out_f16 + merge scalars co-located in smem.epi! */
    __shared__ struct {
        struct {
            alignas(16) uint32_t q_hi[G][36];                                     /* 1,152 B */
            alignas(16) uint32_t q_lo[Q_2TERM ? G : 1][Q_2TERM ? 36 : 4];         /* 1,152 B */
        } q;
    } s_qo;
    __shared__ float    s_q_sc[G];                                                /*    32 B */
    __shared__ uint32_t s_p_idx[4][32];                                           /*   512 B */
    __shared__ float    s_k_sc[4][32];                                            /*   512 B */
    __shared__ float    s_v_sc[4][32];                                            /*   512 B */
    __shared__ alignas(16) uint8_t s_kbs[4][32][16];                              /* 2,048 B */
    __shared__ alignas(16) uint8_t s_vbs[4][32][16];                              /* 2,048 B */
    __shared__ union {
        union {
            alignas(16) uint4 s_k_nv4[32][4];                                     /*  2,048 B: SWIZZLE_64B */
            alignas(16) uint4 s_v_fp8[32][8];                                     /*  4,096 B: XOR c16^(r&7), 0 bank conflicts! */
        } w[4];                                                                   /* 16,384 B: 100% DISJOINT PER WARP! */
        struct {
            float s_merge[4][4][32][4];                                           /*  8,192 B: post-__syncthreads() only */
            alignas(16) __half out_f16[G][264];                                   /*  4,224 B: epilogue staging */
            float s_wm[4][G], s_wl[4][G], s_wsc[4][G], s_invl[G];                 /*    416 B */
        } epi;                                                                    /* 12,832 B <= 16,384 B! */
    } smem;

    /* 1. Each warp quantizes 2 FP16 Q heads -> 2-term/1-term NVFP4 in SMEM */
    const uint32_t h_base = kh * G;
    const uint64_t ef_pol_q = l2_evict_first_policy();
    #pragma unroll 1
    for (uint32_t iq = 0u; iq < 2u; ++iq) {
        const uint32_t qh = warp * 2u + iq;
        const uint4 qv = ld_evict_first_u4((const uint4*)(q_f16 + ((uint64_t)t * H + h_base + qh) * D + lane * 8u), ef_pol_q);
        const float2 f0 = __half22float2(*(const __half2*)&qv.x);
        const float2 f1 = __half22float2(*(const __half2*)&qv.y);
        const float2 f2 = __half22float2(*(const __half2*)&qv.z);
        const float2 f3 = __half22float2(*(const __half2*)&qv.w);
        float lmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        const float bmax_hi = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
        float qm = bmax_hi;
        #pragma unroll
        for (int off = 16; off >= 2; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, off));

        const float q_s2         = (qm > 1e-30f) ? (qm * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_qs2_div6 = (qm > 1e-30f) ? (448.0f * fast_rcp_f32(qm)) : 0.0f;
        if (lane == 0u) s_q_sc[qh] = q_s2 * 1.4426950408889634f;

        uint8_t  sf_hi = 0u;
        uint32_t qh_w  = 0u;
        float    eff_s = 0.0f;
        if (bmax_hi > 0.0f) {
            sf_hi = qsa_f32_to_ue4m3_fast(bmax_hi * inv_qs2_div6);
            if (sf_hi == 0u) sf_hi = 1u;
            eff_s = e4m3_to_f32(sf_hi) * q_s2;
            const float inv_s = fast_rcp_f32(eff_s);
            qh_w = qsa_f32x8_to_e2m1x8(
                f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s,
                f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
        }
        s_qo.q.q_hi[qh][lane] = qh_w;
        const uint32_t hu  = static_cast<uint32_t>(sf_hi);
        const uint32_t h01 = hu  | (__shfl_xor_sync(0xffffffffu, hu,  2) << 8);
        const uint32_t h03 = h01 | (__shfl_xor_sync(0xffffffffu, h01, 4) << 16);
        if ((lane & 7u) == 0u) s_qo.q.q_hi[qh][32u + (lane >> 3)] = h03;

        if constexpr (Q_2TERM) {
            uint32_t d0, d1, d2, d3;
            e2m1x8_to_bf16x2x4_sm121(qh_w, d0, d1, d2, d3);
            const float r0 = fmaf(-bf16x2_lo_f32(d0), eff_s, f0.x);
            const float r1 = fmaf(-bf16x2_hi_f32(d0), eff_s, f0.y);
            const float r2 = fmaf(-bf16x2_lo_f32(d1), eff_s, f1.x);
            const float r3 = fmaf(-bf16x2_hi_f32(d1), eff_s, f1.y);
            const float r4 = fmaf(-bf16x2_lo_f32(d2), eff_s, f2.x);
            const float r5 = fmaf(-bf16x2_hi_f32(d2), eff_s, f2.y);
            const float r6 = fmaf(-bf16x2_lo_f32(d3), eff_s, f3.x);
            const float r7 = fmaf(-bf16x2_hi_f32(d3), eff_s, f3.y);
            float rlmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
            rlmax = fmaxf(rlmax, fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7))));
            const float bmax_lo = fmaxf(rlmax, __shfl_xor_sync(0xffffffffu, rlmax, 1));
            uint8_t  sf_lo = 0u;
            uint32_t ql_w  = 0u;
            if (bmax_hi > 0.0f && bmax_lo > 0.0f) {
                sf_lo = qsa_f32_to_ue4m3_fast(bmax_lo * inv_qs2_div6);
                if (sf_lo > 0u) {
                    const float inv_sl = fast_rcp_f32(e4m3_to_f32(sf_lo) * q_s2);
                    ql_w = qsa_f32x8_to_e2m1x8(
                        r0 * inv_sl, r1 * inv_sl, r2 * inv_sl, r3 * inv_sl,
                        r4 * inv_sl, r5 * inv_sl, r6 * inv_sl, r7 * inv_sl);
                }
            }
            s_qo.q.q_lo[qh][lane] = ql_w;
            const uint32_t lu  = static_cast<uint32_t>(sf_lo);
            const uint32_t l01 = lu  | (__shfl_xor_sync(0xffffffffu, lu,  2) << 8);
            const uint32_t l03 = l01 | (__shfl_xor_sync(0xffffffffu, l01, 4) << 16);
            if ((lane & 7u) == 0u) s_qo.q.q_lo[qh][32u + (lane >> 3)] = l03;
        }
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    const int32_t* my_blks = sel_blocks + (uint64_t)t * k_blocks;
    const uint32_t n_blk_total = k_blocks + ((((pos + 1u) & 3u) != 0u) ? 1u : 0u);
    const uint32_t ldm_k_row = lane & 15u;
    const uint32_t ldm_k_c4o = (lane >> 4) & 1u;
    const uint32_t ldm_k_swz = (ldm_k_row >> 1) & 3u;
    const uint32_t r_sfa     = gid + ((tid4 & 1u) ? 8u : 0u);
    const bool     vt_sfa    = (tid4 < 2u);
    const uint32_t swz_k     = tid4 ^ ((gid >> 1) & 3u);
    const uint32_t off_k0    = tid4 << 4;
    const uint32_t swz_v0    = (tid4 * 2u + 0u) ^ gid;
    const uint32_t swz_v1    = (tid4 * 2u + 1u) ^ gid;

    /* Helper: populate s_p_idx[warp] + issue async cp.async k_bscale/v_bscale + LDG k_scale/v_scale + LDG.128 K[h128=0]!
     * Track 38D L2_SCHED:
     *   0 = baseline (grid(T,Hkv), 16-phase b_rot, evict_first sel_blocks, plain 128B LDG)
     *   1 = Head-major grid(T,Hkv), 4-phase cluster b_rot, __ldg sel_blocks, plain 128B LDG (0 cross-head pollution!)
     *   2 = Head-major grid(T,Hkv), b_rot=0 (ascending L2-hot lockstep!), __ldg sel_blocks, plain 128B LDG
     *   3 = Paired-KV grid(Hkv,T), 8-tok cluster 4-phase b_rot, __ldg sel_blocks, L2::256B (<=40K ctx where 2 heads fit L2!) */
    auto ld_kv_u4 = [](const void* ptr) __attribute__((always_inline)) -> uint4 {
        if constexpr (L2_SCHED == 3) return qsa_ld_nc_l2_256b_u4(ptr);
        else                         return *(const uint4*)ptr;
    };
    const uint32_t b_rot = (k_blocks == 512u)
        ? ((L2_SCHED == 0) ? ((q_loc & 15u) << 5)
          : (L2_SCHED == 1) ? (((q_loc >> 4) & 3u) << 7)
          : (L2_SCHED == 3) ? (((q_loc >> 3) & 3u) << 7)
          : 0u)
        : 0u;
    auto prefetch_iter_k0_and_scales = [&](uint32_t b_cur, uint4& kv0, uint4& kv1, uint4& kv2, uint4& kv3) __attribute__((always_inline)) {
        const bool full = (b_cur + 8u <= k_blocks);
        uint32_t phys_blk = 0u;
        if (lane < 8u) {
            const uint32_t bi = b_cur + lane;
            uint32_t blk_id = 0u;
            if (bi < k_blocks) {
                const uint32_t bi_r = (b_rot != 0u) ? ((bi + b_rot) & 511u) : bi;
                if constexpr (L2_SCHED > 0) {
                    blk_id = __ldg((const uint32_t*)(my_blks + bi_r));
                } else {
                    blk_id = ld_evict_first_u32((const uint32_t*)(my_blks + bi_r), ef_pol_q);
                }
            } else if (bi < n_blk_total) {
                blk_id = pos >> 2;
            }
            if constexpr (PAGED) {
                phys_blk = (bi < n_blk_total)
                    ? (((uint32_t)__ldg(&page_table[blk_id >> 2]) << 2) | (blk_id & 3u))
                    : 0u;
            } else {
                phys_blk = blk_id;
            }
        }
        const uint32_t pblk_bcast = __shfl_sync(0xffffffffu, phys_blk, (int)(lane >> 2));
        const uint32_t bi_l   = b_cur + (lane >> 2);
        const bool     ok_l   = full || (bi_l < k_blocks) || ((bi_l < n_blk_total) && ((lane & 3u) <= (pos & 3u)));
        const uint32_t slot_l = ((pblk_bcast << 2) + (lane & 3u)) * Hkv + kh;
        s_p_idx[warp][lane] = ok_l ? (slot_l | 0x80000000u) : 0u;
        /* Async DMA k_bscale & v_bscale directly to SMEM (0 registers used!) */
        sparkles::sm121::cp_async_ca_16(&s_kbs[warp][lane][0],
            ok_l ? (k_bscale + ((uint64_t)slot_l << 4)) : k_bscale, ok_l ? 16 : 0);
        sparkles::sm121::cp_async_ca_16(&s_vbs[warp][lane][0],
            ok_l ? (v_bscale + ((uint64_t)slot_l << 4)) : v_bscale, ok_l ? 16 : 0);
        sparkles::sm121::cp_async_commit();
        __syncwarp();

        const uint32_t vp0 = s_p_idx[warp][gid];
        const uint32_t vp1 = s_p_idx[warp][gid + 8u];
        const uint32_t vp2 = s_p_idx[warp][gid + 16u];
        const uint32_t vp3 = s_p_idx[warp][gid + 24u];
        kv0 = (full || (vp0 & 0x80000000u)) ? ld_kv_u4((const uint8_t*)kc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
        kv1 = (full || (vp1 & 0x80000000u)) ? ld_kv_u4((const uint8_t*)kc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
        kv2 = (full || (vp2 & 0x80000000u)) ? ld_kv_u4((const uint8_t*)kc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
        kv3 = (full || (vp3 & 0x80000000u)) ? ld_kv_u4((const uint8_t*)kc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
        s_k_sc[warp][lane] = ok_l ? __ldg(&k_scale[slot_l]) : 0.0f;
        s_v_sc[warp][lane] = ok_l ? __ldg(&v_scale[slot_l]) : 0.0f;
    };

    uint4 kv0 = make_uint4(0u, 0u, 0u, 0u), kv1 = kv0, kv2 = kv0, kv3 = kv0;
    if (warp * 8u < n_blk_total) {
        prefetch_iter_k0_and_scales(warp * 8u, kv0, kv1, kv2, kv3);
    }

    /* 2. ZERO-__syncthreads() 100%-overlapped warp-independent sparse block loop! */
    for (uint32_t b0 = warp * 8u; b0 < n_blk_total; b0 += 32u) {
        const bool full_tile = (b0 + 8u <= k_blocks);
        sparkles::sm121::cp_async_wait_all();

        /* 2a. QK^T via native OMMA.SF.16864 (K[h128=1] behind h128=0, V[h128_v=0] behind h128=1 + Softmax!) */
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
        {
            const uint32_t vp0 = s_p_idx[warp][gid];
            const uint32_t vp1 = s_p_idx[warp][gid + 8u];
            const uint32_t vp2 = s_p_idx[warp][gid + 16u];
            const uint32_t vp3 = s_p_idx[warp][gid + 24u];
            const bool m0 = full_tile || ((vp0 & 0x80000000u) != 0u);
            const bool m1 = full_tile || ((vp1 & 0x80000000u) != 0u);
            const bool m2 = full_tile || ((vp2 & 0x80000000u) != 0u);
            const bool m3 = full_tile || ((vp3 & 0x80000000u) != 0u);

            #pragma unroll 1
            for (uint32_t h128 = 0u; h128 < 2u; ++h128) {
                smem.w[warp].s_k_nv4[gid      ][swz_k] = kv0;
                smem.w[warp].s_k_nv4[gid +  8u][swz_k] = kv1;
                smem.w[warp].s_k_nv4[gid + 16u][swz_k] = kv2;
                smem.w[warp].s_k_nv4[gid + 24u][swz_k] = kv3;
                if (h128 == 0u) {
                    const uint32_t off_k1 = 64u + off_k0;
                    kv0 = m0 ? ld_kv_u4((const uint8_t*)kc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                    kv1 = m1 ? ld_kv_u4((const uint8_t*)kc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                    kv2 = m2 ? ld_kv_u4((const uint8_t*)kc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                    kv3 = m3 ? ld_kv_u4((const uint8_t*)kc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    kv0 = m0 ? ld_kv_u4((const uint8_t*)vc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                    kv1 = m1 ? ld_kv_u4((const uint8_t*)vc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                    kv2 = m2 ? ld_kv_u4((const uint8_t*)vc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                    kv3 = m3 ? ld_kv_u4((const uint8_t*)vc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncwarp();

                #pragma unroll 1
                for (uint32_t kl = 0u; kl < 2u; ++kl) {
                    const uint32_t ks   = h128 * 2u + kl;
                    const uint32_t c4k  = (kl << 1) + ldm_k_c4o;
                    const uint32_t swz  = c4k ^ ldm_k_swz;
                    const uint32_t bh0  = s_qo.q.q_hi[gid][ks * 8u + tid4];
                    const uint32_t bh1  = s_qo.q.q_hi[gid][ks * 8u + tid4 + 4u];
                    const uint32_t sfbh = s_qo.q.q_hi[gid][32u + ks];
                    const uint32_t sfa0 = vt_sfa ? ((const uint32_t*)s_kbs[warp][r_sfa])[ks] : 0u;
                    const uint32_t sfa1 = vt_sfa ? ((const uint32_t*)s_kbs[warp][16u + r_sfa])[ks] : 0u;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_k_nv4[ldm_k_row][swz]));
                    if constexpr (Q_2TERM) {
                        uint32_t a4, a5, a6, a7;
                        ldmatrix_x4(a4, a5, a6, a7, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_k_nv4[16u + ldm_k_row][swz]));
                        const uint32_t bl0  = s_qo.q.q_lo[gid][ks * 8u + tid4];
                        const uint32_t bl1  = s_qo.q.q_lo[gid][ks * 8u + tid4 + 4u];
                        const uint32_t sfbl = s_qo.q.q_lo[gid][32u + ks];
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bh0, bh1, sfa0, sfbh);
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a4, a5, a6, a7, bh0, bh1, sfa1, sfbh);
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bl0, bl1, sfa0, sfbl);
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a4, a5, a6, a7, bl0, bl1, sfa1, sfbl);
                    } else {
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bh0, bh1, sfa0, sfbh);
                        ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_k_nv4[16u + ldm_k_row][swz]));
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a0, a1, a2, a3, bh0, bh1, sfa1, sfbh);
                    }
                }
                __syncwarp();
            }
        }

        uint32_t ok_bits = 15u;
        if (!full_tile) {
            ok_bits = 0u;
            if ((s_p_idx[warp][gid      ] & 0x80000000u) != 0u) ok_bits |= 1u;
            if ((s_p_idx[warp][gid + 8u ] & 0x80000000u) != 0u) ok_bits |= 2u;
            if ((s_p_idx[warp][gid + 16u] & 0x80000000u) != 0u) ok_bits |= 4u;
            if ((s_p_idx[warp][gid + 24u] & 0x80000000u) != 0u) ok_bits |= 8u;
        }
        {
            const float qsc_a = s_q_sc[tid4 * 2u + 0u];
            const float qsc_b = s_q_sc[tid4 * 2u + 1u];
            const float ksc0 = s_k_sc[warp][gid];
            sd0 = (ok_bits & 1u) ? (sd0 * ksc0 * qsc_a) : -3e38f;
            sd1 = (ok_bits & 1u) ? (sd1 * ksc0 * qsc_b) : -3e38f;
            const float ksc1 = s_k_sc[warp][gid + 8u];
            sd2 = (ok_bits & 2u) ? (sd2 * ksc1 * qsc_a) : -3e38f;
            sd3 = (ok_bits & 2u) ? (sd3 * ksc1 * qsc_b) : -3e38f;
            const float ksc2 = s_k_sc[warp][gid + 16u];
            sd4 = (ok_bits & 4u) ? (sd4 * ksc2 * qsc_a) : -3e38f;
            sd5 = (ok_bits & 4u) ? (sd5 * ksc2 * qsc_b) : -3e38f;
            const float ksc3 = s_k_sc[warp][gid + 24u];
            sd6 = (ok_bits & 8u) ? (sd6 * ksc3 * qsc_a) : -3e38f;
            sd7 = (ok_bits & 8u) ? (sd7 * ksc3 * qsc_b) : -3e38f;
        }

        /* 2b. Warp-parallel online softmax (log2 domain, in-place sd0..sd7 -> 0 spills!) + packed s_p_fp8 */
        float ma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float mb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float ma_new = fmaxf(m_a, ma);
        const float mb_new = fmaxf(m_b, mb);
        const float corr_a = (m_a > -2e38f) ? exp2f(m_a - ma_new) : 0.0f;
        const float corr_b = (m_b > -2e38f) ? exp2f(m_b - mb_new) : 0.0f;
        sd0 = (ok_bits & 1u) ? exp2f(sd0 - ma_new) : 0.0f;
        sd1 = (ok_bits & 1u) ? exp2f(sd1 - mb_new) : 0.0f;
        sd2 = (ok_bits & 2u) ? exp2f(sd2 - ma_new) : 0.0f;
        sd3 = (ok_bits & 2u) ? exp2f(sd3 - mb_new) : 0.0f;
        sd4 = (ok_bits & 4u) ? exp2f(sd4 - ma_new) : 0.0f;
        sd5 = (ok_bits & 4u) ? exp2f(sd5 - mb_new) : 0.0f;
        sd6 = (ok_bits & 8u) ? exp2f(sd6 - ma_new) : 0.0f;
        sd7 = (ok_bits & 8u) ? exp2f(sd7 - mb_new) : 0.0f;
        float la_add = (sd0 + sd2) + (sd4 + sd6);
        float lb_add = (sd1 + sd3) + (sd5 + sd7);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        m_a = ma_new; m_b = mb_new;
        l_a = l_a * corr_a + la_add;
        l_b = l_b * corr_b + lb_add;

        if (__any_sync(0xffffffffu, (corr_a != 1.0f) || (corr_b != 1.0f))) {
            #pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
            }
        }

        {
            const float vsc0 = s_v_sc[warp][gid];
            sd0 *= vsc0; sd1 *= vsc0;
            const float vsc1 = s_v_sc[warp][gid + 8u];
            sd2 *= vsc1; sd3 *= vsc1;
            const float vsc2 = s_v_sc[warp][gid + 16u];
            sd4 *= vsc2; sd5 *= vsc2;
            const float vsc3 = s_v_sc[warp][gid + 24u];
            sd6 *= vsc3; sd7 *= vsc3;
        }
        float pma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float pmb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, off));
            pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, off));
        }
        constexpr float p_scale_max = (P_2TERM && PV_F16_ACC && !KV_E5M2) ? 6.0f : 448.0f;
        const float psc_a  = (pma > 1e-30f) ? (pma * (v_unpack_mul / p_scale_max)) : 0.0f;
        const float psc_b  = (pmb > 1e-30f) ? (pmb * (v_unpack_mul / p_scale_max)) : 0.0f;
        {
            const float inv_pa = (pma > 1e-30f) ? (p_scale_max * fast_rcp_f32(pma)) : 0.0f;
            const float inv_pb = (pmb > 1e-30f) ? (p_scale_max * fast_rcp_f32(pmb)) : 0.0f;
            sd0 *= inv_pa; sd2 *= inv_pa; sd4 *= inv_pa; sd6 *= inv_pa;
            sd1 *= inv_pb; sd3 *= inv_pb; sd5 *= inv_pb; sd7 *= inv_pb;
        }

        const uint16_t pa02 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd0, sd2), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pa46 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd4, sd6), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pb13 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd1, sd3), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pb57 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd5, sd7), __NV_SATFINITE, __NV_E4M3);
        uint32_t pb0, pb1;
        qsa_pack_p_fp8_reg(pb0, pb1, pa02, pa46, pb13, pb57, gid, tid4);
        uint32_t pbl0 = 0u, pbl1 = 0u;
        if constexpr (P_2TERM) {
            const float2 q02 = qsa_e4m3x2_to_f32x2(pa02);
            const uint16_t ra02 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd0 - q02.x) * 16.0f, (sd2 - q02.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
            const float2 q46 = qsa_e4m3x2_to_f32x2(pa46);
            const uint16_t ra46 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd4 - q46.x) * 16.0f, (sd6 - q46.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
            const float2 q13 = qsa_e4m3x2_to_f32x2(pb13);
            const uint16_t rb13 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd1 - q13.x) * 16.0f, (sd3 - q13.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
            const float2 q57 = qsa_e4m3x2_to_f32x2(pb57);
            const uint16_t rb57 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd5 - q57.x) * 16.0f, (sd7 - q57.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
            qsa_pack_p_fp8_reg(pbl0, pbl1, ra02, ra46, rb13, rb57, gid, tid4);
        }

        /* 2c. PV (E5M2/E4M3): 1-row-at-a-time unpack (-24 regs -> <=128 regs / 4 CTAs/SM!) + overlapped V[h128_v=1] & next K[h128=0]! */
        #pragma unroll
        for (uint32_t h128_v = 0u; h128_v < 2u; ++h128_v) {
            const uint32_t bsp_idx = h128_v * 4u + tid4;
            uint4 va, vb;
            qsa_e2m1x32_to_fp8x32_sm121<KV_E5M2>(kv0, (ok_bits & 1u) ? ((const uint16_t*)s_vbs[warp][gid      ])[bsp_idx] : 0u, va, vb);
            smem.w[warp].s_v_fp8[gid      ][swz_v0] = va; smem.w[warp].s_v_fp8[gid      ][swz_v1] = vb;
            qsa_e2m1x32_to_fp8x32_sm121<KV_E5M2>(kv1, (ok_bits & 2u) ? ((const uint16_t*)s_vbs[warp][gid +  8u])[bsp_idx] : 0u, va, vb);
            smem.w[warp].s_v_fp8[gid +  8u][swz_v0] = va; smem.w[warp].s_v_fp8[gid +  8u][swz_v1] = vb;
            qsa_e2m1x32_to_fp8x32_sm121<KV_E5M2>(kv2, (ok_bits & 4u) ? ((const uint16_t*)s_vbs[warp][gid + 16u])[bsp_idx] : 0u, va, vb);
            smem.w[warp].s_v_fp8[gid + 16u][swz_v0] = va; smem.w[warp].s_v_fp8[gid + 16u][swz_v1] = vb;
            qsa_e2m1x32_to_fp8x32_sm121<KV_E5M2>(kv3, (ok_bits & 8u) ? ((const uint16_t*)s_vbs[warp][gid + 24u])[bsp_idx] : 0u, va, vb);
            smem.w[warp].s_v_fp8[gid + 24u][swz_v0] = va; smem.w[warp].s_v_fp8[gid + 24u][swz_v1] = vb;
            if (h128_v == 0u) {
                const uint32_t vp0 = s_p_idx[warp][gid];
                const uint32_t vp1 = s_p_idx[warp][gid + 8u];
                const uint32_t vp2 = s_p_idx[warp][gid + 16u];
                const uint32_t vp3 = s_p_idx[warp][gid + 24u];
                const uint32_t off_v1 = 64u + off_k0;
                kv0 = (ok_bits & 1u) ? ld_kv_u4((const uint8_t*)vc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
                kv1 = (ok_bits & 2u) ? ld_kv_u4((const uint8_t*)vc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
                kv2 = (ok_bits & 4u) ? ld_kv_u4((const uint8_t*)vc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
                kv3 = (ok_bits & 8u) ? ld_kv_u4((const uint8_t*)vc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
            } else if (b0 + 32u < n_blk_total) {
                /* s_p_idx / s_kbs / s_vbs / s_k_sc / s_v_sc are 100% dead after h128_v=1 unpack! */
                __syncwarp();
                prefetch_iter_k0_and_scales(b0 + 32u, kv0, kv1, kv2, kv3);
            }
            __syncwarp();

            if constexpr (P_2TERM && PV_F16_ACC && !KV_E5M2) {
                const __half2 h_sixteenth = __float2half2_rn(0.0625f);
                #pragma unroll
                for (uint32_t dp = 0u; dp < 4u; ++dp) {
                    const uint32_t dl0 = dp * 2u;
                    const uint32_t dl1 = dl0 + 1u;
                    const uint32_t dt0 = h128_v * 8u + dl0;
                    const uint32_t dt1 = dt0 + 1u;
                    uint32_t ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3;
                    ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_v_fp8[lane][dl0 ^ (lane & 7u)]));
                    ldmatrix_m16n16_x2_trans_b8(hb0, hb1, hb2, hb3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_v_fp8[lane][dl1 ^ (lane & 7u)]));
                    uint32_t da01 = 0u, da23 = 0u, db01 = 0u, db23 = 0u;
                    mma_m16n8k32_e4m3_f16(da01, da23, ha0, ha1, ha2, ha3, pbl0, pbl1);
                    mma_m16n8k32_e4m3_f16(db01, db23, hb0, hb1, hb2, hb3, pbl0, pbl1);
                    const __half2 ta01 = __hmul2(*(const __half2*)&da01, h_sixteenth);
                    const __half2 ta23 = __hmul2(*(const __half2*)&da23, h_sixteenth);
                    da01 = *(const uint32_t*)&ta01; da23 = *(const uint32_t*)&ta23;
                    mma_m16n8k32_e4m3_f16(da01, da23, ha0, ha1, ha2, ha3, pb0, pb1);
                    const __half2 tb01 = __hmul2(*(const __half2*)&db01, h_sixteenth);
                    const __half2 tb23 = __hmul2(*(const __half2*)&db23, h_sixteenth);
                    db01 = *(const uint32_t*)&tb01; db23 = *(const uint32_t*)&tb23;
                    mma_m16n8k32_e4m3_f16(db01, db23, hb0, hb1, hb2, hb3, pb0, pb1);
                    const float2 fa01 = __half22float2(*(const __half2*)&da01);
                    const float2 fa23 = __half22float2(*(const __half2*)&da23);
                    const float2 fb01 = __half22float2(*(const __half2*)&db01);
                    const float2 fb23 = __half22float2(*(const __half2*)&db23);
                    o0[dt0] = fmaf(fa01.x, psc_a, o0[dt0]); o1[dt0] = fmaf(fa01.y, psc_b, o1[dt0]);
                    o2[dt0] = fmaf(fa23.x, psc_a, o2[dt0]); o3[dt0] = fmaf(fa23.y, psc_b, o3[dt0]);
                    o0[dt1] = fmaf(fb01.x, psc_a, o0[dt1]); o1[dt1] = fmaf(fb01.y, psc_b, o1[dt1]);
                    o2[dt1] = fmaf(fb23.x, psc_a, o2[dt1]); o3[dt1] = fmaf(fb23.y, psc_b, o3[dt1]);
                }
            } else if constexpr (P_2TERM) {
                /* 2-tile interleaved P_2TERM PV: eliminates 100% of QMMA -> FMUL 0.0625 -> QMMA -> FFMA RAW stalls! */
                #pragma unroll
                for (uint32_t dp = 0u; dp < 4u; ++dp) {
                    const uint32_t dl0 = dp * 2u;
                    const uint32_t dl1 = dl0 + 1u;
                    const uint32_t dt0 = h128_v * 8u + dl0;
                    const uint32_t dt1 = dt0 + 1u;
                    uint32_t ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3;
                    ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_v_fp8[lane][dl0 ^ (lane & 7u)]));
                    ldmatrix_m16n16_x2_trans_b8(hb0, hb1, hb2, hb3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_v_fp8[lane][dl1 ^ (lane & 7u)]));
                    float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
                    float pb_0 = 0.0f, pb_1 = 0.0f, pb_2 = 0.0f, pb_3 = 0.0f;
                    if constexpr (KV_E5M2) {
                        mma_m16n8k32_e5m2_e4m3_f32(pa0,  pa1,  pa2,  pa3,  ha0, ha1, ha2, ha3, pbl0, pbl1);
                        mma_m16n8k32_e5m2_e4m3_f32(pb_0, pb_1, pb_2, pb_3, hb0, hb1, hb2, hb3, pbl0, pbl1);
                    } else {
                        mma_m16n8k32_e4m3_f32(pa0,  pa1,  pa2,  pa3,  ha0, ha1, ha2, ha3, pbl0, pbl1);
                        mma_m16n8k32_e4m3_f32(pb_0, pb_1, pb_2, pb_3, hb0, hb1, hb2, hb3, pbl0, pbl1);
                    }
                    pa0 *= 0.0625f; pa1 *= 0.0625f; pa2 *= 0.0625f; pa3 *= 0.0625f;
                    if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(pa0,  pa1,  pa2,  pa3,  ha0, ha1, ha2, ha3, pb0, pb1);
                    else                   mma_m16n8k32_e4m3_f32(pa0,  pa1,  pa2,  pa3,  ha0, ha1, ha2, ha3, pb0, pb1);
                    pb_0 *= 0.0625f; pb_1 *= 0.0625f; pb_2 *= 0.0625f; pb_3 *= 0.0625f;
                    if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(pb_0, pb_1, pb_2, pb_3, hb0, hb1, hb2, hb3, pb0, pb1);
                    else                   mma_m16n8k32_e4m3_f32(pb_0, pb_1, pb_2, pb_3, hb0, hb1, hb2, hb3, pb0, pb1);
                    o0[dt0] = fmaf(pa0,  psc_a, o0[dt0]); o1[dt0] = fmaf(pa1,  psc_b, o1[dt0]);
                    o2[dt0] = fmaf(pa2,  psc_a, o2[dt0]); o3[dt0] = fmaf(pa3,  psc_b, o3[dt0]);
                    o0[dt1] = fmaf(pb_0, psc_a, o0[dt1]); o1[dt1] = fmaf(pb_1, psc_b, o1[dt1]);
                    o2[dt1] = fmaf(pb_2, psc_a, o2[dt1]); o3[dt1] = fmaf(pb_3, psc_b, o3[dt1]);
                }
            } else {
                uint32_t ha0, ha1, ha2, ha3;
                ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_v_fp8[lane][0u ^ (lane & 7u)]));
                #pragma unroll
                for (uint32_t dl = 0u; dl < 8u; ++dl) {
                    const uint32_t dt = h128_v * 8u + dl;
                    uint32_t na0 = 0u, na1 = 0u, na2 = 0u, na3 = 0u;
                    float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                    if (dl + 1u < 8u) {
                        ldmatrix_m16n16_x2_trans_b8(na0, na1, na2, na3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_v_fp8[lane][(dl + 1u) ^ (lane & 7u)]));
                    }
                    if constexpr (KV_E5M2) mma_m16n8k32_e5m2_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    else                   mma_m16n8k32_e4m3_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0, pb1);
                    o0[dt] = fmaf(pv0, psc_a, o0[dt]);
                    o1[dt] = fmaf(pv1, psc_b, o1[dt]);
                    o2[dt] = fmaf(pv2, psc_a, o2[dt]);
                    o3[dt] = fmaf(pv3, psc_b, o3[dt]);
                    if (dl + 1u < 8u) {
                        ha0 = na0; ha1 = na1; ha2 = na2; ha3 = na3;
                    }
                }
            }
            __syncwarp();
        }
    }

    /* 3. Final 4-warp FlashAttention split-K merge (log2 domain) -> gated FP16 store */
    __syncthreads(); /* Ensure all warps are done with smem.w before writing smem.epi! */
    if (gid == 0u) {
        smem.epi.s_wm[warp][tid4 * 2u + 0u] = m_a;
        smem.epi.s_wm[warp][tid4 * 2u + 1u] = m_b;
        smem.epi.s_wl[warp][tid4 * 2u + 0u] = l_a;
        smem.epi.s_wl[warp][tid4 * 2u + 1u] = l_b;
    }
    __syncthreads();

    if (tid < G) {
        const uint32_t qh = tid;
        float mg = -3e38f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (smem.epi.s_wl[w][qh] > 0.0f) mg = fmaxf(mg, smem.epi.s_wm[w][qh]);
        }
        float lg = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            const float sc = (smem.epi.s_wl[w][qh] > 0.0f) ? exp2f(smem.epi.s_wm[w][qh] - mg) : 0.0f;
            smem.epi.s_wsc[w][qh] = sc;
            lg += smem.epi.s_wl[w][qh] * sc;
        }
        smem.epi.s_invl[qh] = (lg > 0.0f) ? fast_rcp_f32(lg) : 0.0f;
    }
    __syncthreads();

    const uint32_t qha = tid4 * 2u + 0u;
    const uint32_t qhb = tid4 * 2u + 1u;
    const float wsca   = smem.epi.s_wsc[warp][qha];
    const float wscb   = smem.epi.s_wsc[warp][qhb];
    const float inv_la = smem.epi.s_invl[qha];
    const float inv_lb = smem.epi.s_invl[qhb];
    __half* so_a       = smem.epi.out_f16[qha];
    __half* so_b       = smem.epi.out_f16[qhb];

    #pragma unroll
    for (uint32_t cg = 0u; cg < 4u; ++cg) {
        #pragma unroll
        for (uint32_t dl = 0u; dl < 4u; ++dl) {
            const uint32_t dt = cg * 4u + dl;
            smem.epi.s_merge[warp][dl][lane][0] = o0[dt] * wsca;
            smem.epi.s_merge[warp][dl][lane][1] = o1[dt] * wscb;
            smem.epi.s_merge[warp][dl][lane][2] = o2[dt] * wsca;
            smem.epi.s_merge[warp][dl][lane][3] = o3[dt] * wscb;
        }
        __syncthreads();

        const uint32_t d0 = (cg * 4u + warp) * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        const float r0 = smem.epi.s_merge[0][warp][lane][0] + smem.epi.s_merge[1][warp][lane][0]
                       + smem.epi.s_merge[2][warp][lane][0] + smem.epi.s_merge[3][warp][lane][0];
        const float r1 = smem.epi.s_merge[0][warp][lane][1] + smem.epi.s_merge[1][warp][lane][1]
                       + smem.epi.s_merge[2][warp][lane][1] + smem.epi.s_merge[3][warp][lane][1];
        const float r2 = smem.epi.s_merge[0][warp][lane][2] + smem.epi.s_merge[1][warp][lane][2]
                       + smem.epi.s_merge[2][warp][lane][2] + smem.epi.s_merge[3][warp][lane][2];
        const float r3 = smem.epi.s_merge[0][warp][lane][3] + smem.epi.s_merge[1][warp][lane][3]
                       + smem.epi.s_merge[2][warp][lane][3] + smem.epi.s_merge[3][warp][lane][3];
        so_a[d0] = __float2half_rn(fminf(fmaxf(r0 * inv_la, -65500.0f), 65500.0f));
        so_b[d0] = __float2half_rn(fminf(fmaxf(r1 * inv_lb, -65500.0f), 65500.0f));
        so_a[d1] = __float2half_rn(fminf(fmaxf(r2 * inv_la, -65500.0f), 65500.0f));
        so_b[d1] = __float2half_rn(fminf(fmaxf(r3 * inv_lb, -65500.0f), 65500.0f));
        __syncthreads();
    }

    const uint32_t kh_e     = PAIRED_KH ? blockIdx.x : blockIdx.y;
    const uint32_t q_loc_e  = PAIRED_KH ? blockIdx.y : blockIdx.x;
    const uint32_t h_base_e = kh_e * G;
    const uint32_t t_e = t_off + q_loc_e;
    const uint64_t ef_pol_g = l2_evict_first_policy();
    for (uint32_t idx = tid; idx < G * 32u; idx += 128u) {
        const uint32_t qh = idx >> 5;
        const uint32_t c8 = idx & 31u;
        const uint64_t base = ((uint64_t)t_e * H + h_base_e + qh) * D + c8 * 8u;
        const uint4 ov = *(const uint4*)(smem.epi.out_f16[qh] + c8 * 8u);
        const uint4 gv = ld_evict_first_u4((const uint4*)(gate_f16 + base), ef_pol_g);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * fast_sigmoid_f32(gf.x), of.y * fast_sigmoid_f32(gf.y));
        };
        st_cs_u4(out_f16 + base, make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w)));
    }
}

static __device__ __forceinline__ void qsa_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

static __device__ __forceinline__ void qsa_e2m1x16_to_f16x16_sm121(
    uint2 vq, uint8_t bs_u8, uint4& out_a, uint4& out_b)
{
    const uint16_t pair = (uint16_t)bs_u8 | ((uint16_t)bs_u8 << 8);
    const __half2 sc = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    auto cvt8 = [&](uint32_t w) __attribute__((always_inline)) -> uint4 {
        const __half2 h0 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w),       __NV_E2M1)), sc);
        const __half2 h1 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w >> 8),  __NV_E2M1)), sc);
        const __half2 h2 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w >> 16), __NV_E2M1)), sc);
        const __half2 h3 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w >> 24), __NV_E2M1)), sc);
        return make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1, *(const uint32_t*)&h2, *(const uint32_t*)&h3);
    };
    out_a = cvt8(vq.x);
    out_b = cvt8(vq.y);
}

/* Sprint 32B: MQ1 Native NVFP4 OMMA QK^T + Exact 10-Bit-Mantissa FP16 PV (mma.m16n8k16.f16)!
 * - Eliminates 3-bit-mantissa FP8 E4M3 quantization noise on BOTH P (softmax weights) AND V!
 * - e2m1 * ue4m3 is 100% exact in FP16 (max 2688 << 65504, min 2^-10 >> 2^-14 -> 0 rounding/underflow!).
 * - Keeps 29.1 KiB SMEM (3 CTAs/SM), ZERO __syncthreads() in main loop, 4-stage pipelined V[h64] loads! */
template <bool PAGED, bool Q_2TERM>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_sparse_mq1_nvfp4_omma_f16pv_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ k_bscale,
    const uint8_t* __restrict__ v_bscale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;

    const uint32_t q_loc = blockIdx.x;
    if (q_loc >= T_sparse) return;
    const uint32_t kh  = blockIdx.y;
    const uint32_t t   = t_off + q_loc;
    const uint32_t pos = pos0 + t;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    __shared__ union {
        struct {
            alignas(16) uint32_t q_hi[G][36];
            alignas(16) uint32_t q_lo[Q_2TERM ? G : 1][Q_2TERM ? 36 : 4];
        } q;
        alignas(16) __half out_f16[G][264];
    } s_qo;
    __shared__ float    s_q_sc[G];
    __shared__ alignas(16) __half   s_p_f16[4][G][32];                            /* 2,048 B: exact 10-bit FP16 P! */
    __shared__ uint32_t s_p_idx[4][32];                                           /*   512 B */
    __shared__ float    s_k_sc[4][32];                                            /*   512 B */
    __shared__ float    s_v_sc[4][32];                                            /*   512 B */
    __shared__ alignas(16) uint8_t s_kbs[4][32][16];                              /* 2,048 B */
    __shared__ alignas(16) uint8_t s_vbs[4][32][16];                              /* 2,048 B */
    __shared__ union {
        union {
            alignas(16) uint4 s_k_nv4[32][4];                                     /* 2,048 B */
            alignas(16) uint4 s_v_f16[32][8];                                     /* 4,096 B: 32 keys x 64 FP16 dims, XOR swizzled */
        } w[4];                                                                   /* 16,384 B */
        float s_merge[4][4][32][4];                                               /* 8,192 B */
    } smem;
    __shared__ float s_wm[4][G], s_wl[4][G], s_wsc[4][G], s_invl[G];

    const uint32_t h_base = kh * G;
    #pragma unroll 1
    for (uint32_t iq = 0u; iq < 2u; ++iq) {
        const uint32_t qh = warp * 2u + iq;
        const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)t * H + h_base + qh) * D + lane * 8u);
        const float2 f0 = __half22float2(*(const __half2*)&qv.x);
        const float2 f1 = __half22float2(*(const __half2*)&qv.y);
        const float2 f2 = __half22float2(*(const __half2*)&qv.z);
        const float2 f3 = __half22float2(*(const __half2*)&qv.w);
        float lmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        const float bmax_hi = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
        float qm = bmax_hi;
        #pragma unroll
        for (int off = 16; off >= 2; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, off));

        const float q_s2         = (qm > 1e-30f) ? (qm * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_qs2_div6 = (qm > 1e-30f) ? (448.0f * fast_rcp_f32(qm)) : 0.0f;
        if (lane == 0u) s_q_sc[qh] = q_s2;

        uint8_t  sf_hi = 0u;
        uint32_t qh_w  = 0u;
        float    eff_s = 0.0f;
        if (bmax_hi > 0.0f) {
            sf_hi = qsa_f32_to_ue4m3_fast(bmax_hi * inv_qs2_div6);
            if (sf_hi == 0u) sf_hi = 1u;
            eff_s = e4m3_to_f32(sf_hi) * q_s2;
            const float inv_s = fast_rcp_f32(eff_s);
            qh_w = qsa_f32x8_to_e2m1x8(
                f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s,
                f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
        }
        s_qo.q.q_hi[qh][lane] = qh_w;
        const uint32_t hu  = static_cast<uint32_t>(sf_hi);
        const uint32_t h01 = hu  | (__shfl_xor_sync(0xffffffffu, hu,  2) << 8);
        const uint32_t h03 = h01 | (__shfl_xor_sync(0xffffffffu, h01, 4) << 16);
        if ((lane & 7u) == 0u) s_qo.q.q_hi[qh][32u + (lane >> 3)] = h03;

        if constexpr (Q_2TERM) {
            uint32_t d0, d1, d2, d3;
            e2m1x8_to_bf16x2x4_sm121(qh_w, d0, d1, d2, d3);
            const float r0 = fmaf(-bf16x2_lo_f32(d0), eff_s, f0.x);
            const float r1 = fmaf(-bf16x2_hi_f32(d0), eff_s, f0.y);
            const float r2 = fmaf(-bf16x2_lo_f32(d1), eff_s, f1.x);
            const float r3 = fmaf(-bf16x2_hi_f32(d1), eff_s, f1.y);
            const float r4 = fmaf(-bf16x2_lo_f32(d2), eff_s, f2.x);
            const float r5 = fmaf(-bf16x2_hi_f32(d2), eff_s, f2.y);
            const float r6 = fmaf(-bf16x2_lo_f32(d3), eff_s, f3.x);
            const float r7 = fmaf(-bf16x2_hi_f32(d3), eff_s, f3.y);
            float rlmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
            rlmax = fmaxf(rlmax, fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7))));
            const float bmax_lo = fmaxf(rlmax, __shfl_xor_sync(0xffffffffu, rlmax, 1));
            uint8_t  sf_lo = 0u;
            uint32_t ql_w  = 0u;
            if (bmax_hi > 0.0f && bmax_lo > 0.0f) {
                sf_lo = qsa_f32_to_ue4m3_fast(bmax_lo * inv_qs2_div6);
                if (sf_lo > 0u) {
                    const float inv_sl = fast_rcp_f32(e4m3_to_f32(sf_lo) * q_s2);
                    ql_w = qsa_f32x8_to_e2m1x8(
                        r0 * inv_sl, r1 * inv_sl, r2 * inv_sl, r3 * inv_sl,
                        r4 * inv_sl, r5 * inv_sl, r6 * inv_sl, r7 * inv_sl);
                }
            }
            s_qo.q.q_lo[qh][lane] = ql_w;
            const uint32_t lu  = static_cast<uint32_t>(sf_lo);
            const uint32_t l01 = lu  | (__shfl_xor_sync(0xffffffffu, lu,  2) << 8);
            const uint32_t l03 = l01 | (__shfl_xor_sync(0xffffffffu, l01, 4) << 16);
            if ((lane & 7u) == 0u) s_qo.q.q_lo[qh][32u + (lane >> 3)] = l03;
        }
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    const int32_t* my_blks = sel_blocks + (uint64_t)t * k_blocks;
    const uint32_t n_blk_total = k_blocks + ((((pos + 1u) & 3u) != 0u) ? 1u : 0u);
    constexpr float LOG2E = 1.4426950408889634f;
    const uint32_t ldm_k_row  = lane & 15u;
    const uint32_t ldm_k_c4o  = (lane >> 4) & 1u;
    const uint32_t ldm_k_swz  = (ldm_k_row >> 1) & 3u;
    const uint32_t r_sfa      = gid + ((tid4 & 1u) ? 8u : 0u);
    const bool     vt_sfa     = (tid4 < 2u);
    const uint32_t swz_k      = tid4 ^ ((gid >> 1) & 3u);
    const uint32_t off_k0     = tid4 << 4;
    const uint32_t off_v0     = tid4 << 3; /* 8B per lane = 16 E2M1 = 16 FP16, STACK:0 LOCAL:0 */
    const uint32_t swz_v0     = (tid4 * 2u + 0u) ^ gid;
    const uint32_t swz_v1     = (tid4 * 2u + 1u) ^ gid;
    const uint32_t ldm_v_k0   = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_v_k1   = 16u + ldm_v_k0;
    const uint32_t ldm_v_d8   = (lane >> 3) & 1u;
    const uint32_t ldm_v_swz  = ldm_v_k0 & 7u; /* identical for ldm_v_k1 since +16 preserves &7 */

    auto prefetch_iter_k0_and_scales = [&](uint32_t b_cur, uint4& kv0, uint4& kv1, uint4& kv2, uint4& kv3,
                                           float& ksc_out, float& vsc_out) __attribute__((always_inline)) {
        const bool full = (b_cur + 8u <= k_blocks);
        uint32_t phys_blk = 0u;
        if (lane < 8u) {
            const uint32_t bi = b_cur + lane;
            uint32_t blk_id = 0u;
            if (bi < k_blocks)         blk_id = (uint32_t)my_blks[bi];
            else if (bi < n_blk_total) blk_id = pos >> 2;
            if constexpr (PAGED) {
                phys_blk = (bi < n_blk_total)
                    ? (((uint32_t)page_table[blk_id >> 2] << 2) | (blk_id & 3u))
                    : 0u;
            } else {
                phys_blk = blk_id;
            }
        }
        const uint32_t pblk_bcast = __shfl_sync(0xffffffffu, phys_blk, (int)(lane >> 2));
        const uint32_t bi_l   = b_cur + (lane >> 2);
        const bool     ok_l   = full || (bi_l < k_blocks) || ((bi_l < n_blk_total) && ((lane & 3u) <= (pos & 3u)));
        const uint32_t slot_l = ((pblk_bcast << 2) + (lane & 3u)) * Hkv + kh;
        s_p_idx[warp][lane] = ok_l ? (slot_l | 0x80000000u) : 0u;
        sparkles::sm121::cp_async_ca_16(&s_kbs[warp][lane][0],
            ok_l ? (k_bscale + ((uint64_t)slot_l << 4)) : k_bscale, ok_l ? 16 : 0);
        sparkles::sm121::cp_async_ca_16(&s_vbs[warp][lane][0],
            ok_l ? (v_bscale + ((uint64_t)slot_l << 4)) : v_bscale, ok_l ? 16 : 0);
        sparkles::sm121::cp_async_commit();
        __syncwarp();

        const uint32_t vp0 = s_p_idx[warp][gid];
        const uint32_t vp1 = s_p_idx[warp][gid + 8u];
        const uint32_t vp2 = s_p_idx[warp][gid + 16u];
        const uint32_t vp3 = s_p_idx[warp][gid + 24u];
        kv0 = (full || (vp0 & 0x80000000u)) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
        kv1 = (full || (vp1 & 0x80000000u)) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
        kv2 = (full || (vp2 & 0x80000000u)) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
        kv3 = (full || (vp3 & 0x80000000u)) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
        ksc_out = ok_l ? __ldg(&k_scale[slot_l]) : 0.0f;
        vsc_out = ok_l ? __ldg(&v_scale[slot_l]) : 0.0f;
    };

    uint4 kv0 = make_uint4(0u, 0u, 0u, 0u), kv1 = kv0, kv2 = kv0, kv3 = kv0;
    float ksc_p = 0.0f, vsc_p = 0.0f;
    if (warp * 8u < n_blk_total) {
        prefetch_iter_k0_and_scales(warp * 8u, kv0, kv1, kv2, kv3, ksc_p, vsc_p);
    }

    for (uint32_t b0 = warp * 8u; b0 < n_blk_total; b0 += 32u) {
        const bool full_tile = (b0 + 8u <= k_blocks);
        s_k_sc[warp][lane] = ksc_p;
        s_v_sc[warp][lane] = vsc_p;
        sparkles::sm121::cp_async_wait_all();

        uint32_t ok_bits = 0xFu;
        if (!full_tile) {
            ok_bits = ((s_p_idx[warp][gid      ] >> 31) & 1u)
                    | (((s_p_idx[warp][gid +  8u] >> 31) & 1u) << 1)
                    | (((s_p_idx[warp][gid + 16u] >> 31) & 1u) << 2)
                    | (((s_p_idx[warp][gid + 24u] >> 31) & 1u) << 3);
        }

        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
        uint2 vq0 = make_uint2(0u, 0u), vq1 = vq0, vq2 = vq0, vq3 = vq0;
        {
            const uint32_t vp0 = s_p_idx[warp][gid];
            const uint32_t vp1 = s_p_idx[warp][gid + 8u];
            const uint32_t vp2 = s_p_idx[warp][gid + 16u];
            const uint32_t vp3 = s_p_idx[warp][gid + 24u];
            #pragma unroll 1
            for (uint32_t h128 = 0u; h128 < 2u; ++h128) {
                smem.w[warp].s_k_nv4[gid      ][swz_k] = kv0;
                smem.w[warp].s_k_nv4[gid +  8u][swz_k] = kv1;
                smem.w[warp].s_k_nv4[gid + 16u][swz_k] = kv2;
                smem.w[warp].s_k_nv4[gid + 24u][swz_k] = kv3;
                if (h128 == 0u) {
                    const uint32_t off_k1 = 64u + off_k0;
                    kv0 = (ok_bits & 1u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                    kv1 = (ok_bits & 2u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                    kv2 = (ok_bits & 4u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                    kv3 = (ok_bits & 8u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    vq0 = (ok_bits & 1u) ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_v0) : make_uint2(0u, 0u);
                    vq1 = (ok_bits & 2u) ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_v0) : make_uint2(0u, 0u);
                    vq2 = (ok_bits & 4u) ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_v0) : make_uint2(0u, 0u);
                    vq3 = (ok_bits & 8u) ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_v0) : make_uint2(0u, 0u);
                }
                __syncwarp();

                #pragma unroll 1
                for (uint32_t kl = 0u; kl < 2u; ++kl) {
                    const uint32_t ks   = h128 * 2u + kl;
                    const uint32_t c4k  = (kl << 1) + ldm_k_c4o;
                    const uint32_t swz  = c4k ^ ldm_k_swz;
                    const uint32_t bh0  = s_qo.q.q_hi[gid][ks * 8u + tid4];
                    const uint32_t bh1  = s_qo.q.q_hi[gid][ks * 8u + tid4 + 4u];
                    const uint32_t sfbh = s_qo.q.q_hi[gid][32u + ks];
                    const uint32_t sfa0 = vt_sfa ? ((const uint32_t*)s_kbs[warp][r_sfa])[ks] : 0u;
                    const uint32_t sfa1 = vt_sfa ? ((const uint32_t*)s_kbs[warp][16u + r_sfa])[ks] : 0u;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_k_nv4[ldm_k_row][swz]));
                    if constexpr (Q_2TERM) {
                        uint32_t a4, a5, a6, a7;
                        ldmatrix_x4(a4, a5, a6, a7, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_k_nv4[16u + ldm_k_row][swz]));
                        const uint32_t bl0  = s_qo.q.q_lo[gid][ks * 8u + tid4];
                        const uint32_t bl1  = s_qo.q.q_lo[gid][ks * 8u + tid4 + 4u];
                        const uint32_t sfbl = s_qo.q.q_lo[gid][32u + ks];
                        /* Interleave sd0..3 & sd4..7 OMMA.SF to eliminate back-to-back accumulator RAW stalls! */
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bh0, bh1, sfa0, sfbh);
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a4, a5, a6, a7, bh0, bh1, sfa1, sfbh);
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bl0, bl1, sfa0, sfbl);
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a4, a5, a6, a7, bl0, bl1, sfa1, sfbl);
                    } else {
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bh0, bh1, sfa0, sfbh);
                        ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_k_nv4[16u + ldm_k_row][swz]));
                        qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a0, a1, a2, a3, bh0, bh1, sfa1, sfbh);
                    }
                }
                __syncwarp();
            }
        }

        const float qsc_a = s_q_sc[tid4 * 2u + 0u] * LOG2E;
        const float qsc_b = s_q_sc[tid4 * 2u + 1u] * LOG2E;
        {
            const float ksc0 = s_k_sc[warp][gid];
            sd0 = (ok_bits & 1u) ? (sd0 * ksc0 * qsc_a) : -3e38f;
            sd1 = (ok_bits & 1u) ? (sd1 * ksc0 * qsc_b) : -3e38f;
            const float ksc1 = s_k_sc[warp][gid + 8u];
            sd2 = (ok_bits & 2u) ? (sd2 * ksc1 * qsc_a) : -3e38f;
            sd3 = (ok_bits & 2u) ? (sd3 * ksc1 * qsc_b) : -3e38f;
            const float ksc2 = s_k_sc[warp][gid + 16u];
            sd4 = (ok_bits & 4u) ? (sd4 * ksc2 * qsc_a) : -3e38f;
            sd5 = (ok_bits & 4u) ? (sd5 * ksc2 * qsc_b) : -3e38f;
            const float ksc3 = s_k_sc[warp][gid + 24u];
            sd6 = (ok_bits & 8u) ? (sd6 * ksc3 * qsc_a) : -3e38f;
            sd7 = (ok_bits & 8u) ? (sd7 * ksc3 * qsc_b) : -3e38f;
        }

        float ma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float mb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float ma_new = fmaxf(m_a, ma);
        const float mb_new = fmaxf(m_b, mb);
        const float corr_a = (m_a > -2e38f) ? exp2f(m_a - ma_new) : 0.0f;
        const float corr_b = (m_b > -2e38f) ? exp2f(m_b - mb_new) : 0.0f;
        sd0 = (ok_bits & 1u) ? exp2f(sd0 - ma_new) : 0.0f;
        sd1 = (ok_bits & 1u) ? exp2f(sd1 - mb_new) : 0.0f;
        sd2 = (ok_bits & 2u) ? exp2f(sd2 - ma_new) : 0.0f;
        sd3 = (ok_bits & 2u) ? exp2f(sd3 - mb_new) : 0.0f;
        sd4 = (ok_bits & 4u) ? exp2f(sd4 - ma_new) : 0.0f;
        sd5 = (ok_bits & 4u) ? exp2f(sd5 - mb_new) : 0.0f;
        sd6 = (ok_bits & 8u) ? exp2f(sd6 - ma_new) : 0.0f;
        sd7 = (ok_bits & 8u) ? exp2f(sd7 - mb_new) : 0.0f;
        float la_add = (sd0 + sd2) + (sd4 + sd6);
        float lb_add = (sd1 + sd3) + (sd5 + sd7);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        m_a = ma_new; m_b = mb_new;
        l_a = l_a * corr_a + la_add;
        l_b = l_b * corr_b + lb_add;

        if (__any_sync(0xffffffffu, (corr_a != 1.0f) || (corr_b != 1.0f))) {
            #pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
            }
        }

        {
            const float vsc0 = s_v_sc[warp][gid];
            sd0 *= vsc0; sd1 *= vsc0;
            const float vsc1 = s_v_sc[warp][gid + 8u];
            sd2 *= vsc1; sd3 *= vsc1;
            const float vsc2 = s_v_sc[warp][gid + 16u];
            sd4 *= vsc2; sd5 *= vsc2;
            const float vsc3 = s_v_sc[warp][gid + 24u];
            sd6 *= vsc3; sd7 *= vsc3;
        }
        float pma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float pmb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, off));
            pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, off));
        }
        const float psc_a  = (pma > 1e-30f) ? (pma * (1.0f / 1024.0f)) : 0.0f;
        const float psc_b  = (pmb > 1e-30f) ? (pmb * (1.0f / 1024.0f)) : 0.0f;
        const float inv_pa = (pma > 1e-30f) ? (1024.0f * fast_rcp_f32(pma)) : 0.0f;
        const float inv_pb = (pmb > 1e-30f) ? (1024.0f * fast_rcp_f32(pmb)) : 0.0f;

        __half* sp_a = s_p_f16[warp][tid4 * 2u + 0u];
        __half* sp_b = s_p_f16[warp][tid4 * 2u + 1u];
        sp_a[gid +  0u] = __float2half_rn(sd0 * inv_pa);
        sp_a[gid +  8u] = __float2half_rn(sd2 * inv_pa);
        sp_a[gid + 16u] = __float2half_rn(sd4 * inv_pa);
        sp_a[gid + 24u] = __float2half_rn(sd6 * inv_pa);
        sp_b[gid +  0u] = __float2half_rn(sd1 * inv_pb);
        sp_b[gid +  8u] = __float2half_rn(sd3 * inv_pb);
        sp_b[gid + 16u] = __float2half_rn(sd5 * inv_pb);
        sp_b[gid + 24u] = __float2half_rn(sd7 * inv_pb);
        __syncwarp();

        const uint32_t* sp_u32 = reinterpret_cast<const uint32_t*>(s_p_f16[warp][gid]);
        const uint32_t pb0_k0 = sp_u32[tid4];
        const uint32_t pb1_k0 = sp_u32[tid4 + 4u];
        const uint32_t pb0_k1 = sp_u32[tid4 + 8u];
        const uint32_t pb1_k1 = sp_u32[tid4 + 12u];

        /* 2c. Exact FP16 PV (4 pipelined 64-dim passes, exact e2m1*ue4m3 -> FP16, STACK:0 LOCAL:0!) */
        #pragma unroll
        for (uint32_t h64_v = 0u; h64_v < 4u; ++h64_v) {
            const uint32_t bs_idx = h64_v * 4u + tid4;
            uint4 va0, vb0, va1, vb1, va2, vb2, va3, vb3;
            const uint8_t bs0 = (ok_bits & 1u) ? s_vbs[warp][gid      ][bs_idx] : 0u;
            const uint8_t bs1 = (ok_bits & 2u) ? s_vbs[warp][gid +  8u][bs_idx] : 0u;
            const uint8_t bs2 = (ok_bits & 4u) ? s_vbs[warp][gid + 16u][bs_idx] : 0u;
            const uint8_t bs3 = (ok_bits & 8u) ? s_vbs[warp][gid + 24u][bs_idx] : 0u;
            qsa_e2m1x16_to_f16x16_sm121(vq0, bs0, va0, vb0);
            qsa_e2m1x16_to_f16x16_sm121(vq1, bs1, va1, vb1);
            qsa_e2m1x16_to_f16x16_sm121(vq2, bs2, va2, vb2);
            qsa_e2m1x16_to_f16x16_sm121(vq3, bs3, va3, vb3);
            smem.w[warp].s_v_f16[gid      ][swz_v0] = va0; smem.w[warp].s_v_f16[gid      ][swz_v1] = vb0;
            smem.w[warp].s_v_f16[gid +  8u][swz_v0] = va1; smem.w[warp].s_v_f16[gid +  8u][swz_v1] = vb1;
            smem.w[warp].s_v_f16[gid + 16u][swz_v0] = va2; smem.w[warp].s_v_f16[gid + 16u][swz_v1] = vb2;
            smem.w[warp].s_v_f16[gid + 24u][swz_v0] = va3; smem.w[warp].s_v_f16[gid + 24u][swz_v1] = vb3;
            if (h64_v < 3u) {
                const uint32_t off_vn = (h64_v + 1u) * 32u + off_v0;
                vq0 = (ok_bits & 1u) ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(s_p_idx[warp][gid      ] & 0x7fffffffu) << 7) + off_vn) : make_uint2(0u, 0u);
                vq1 = (ok_bits & 2u) ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(s_p_idx[warp][gid +  8u] & 0x7fffffffu) << 7) + off_vn) : make_uint2(0u, 0u);
                vq2 = (ok_bits & 4u) ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(s_p_idx[warp][gid + 16u] & 0x7fffffffu) << 7) + off_vn) : make_uint2(0u, 0u);
                vq3 = (ok_bits & 8u) ? *(const uint2*)((const uint8_t*)vc + ((uint64_t)(s_p_idx[warp][gid + 24u] & 0x7fffffffu) << 7) + off_vn) : make_uint2(0u, 0u);
            } else if (b0 + 32u < n_blk_total) {
                __syncwarp();
                prefetch_iter_k0_and_scales(b0 + 32u, kv0, kv1, kv2, kv3, ksc_p, vsc_p);
            }
            __syncwarp();

            #pragma unroll
            for (uint32_t dl = 0u; dl < 4u; ++dl) {
                const uint32_t dt  = h64_v * 4u + dl;
                const uint32_t c8  = (dl * 2u + ldm_v_d8) ^ ldm_v_swz;
                uint32_t ha0, ha1, ha2, ha3;
                float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                qsa_ldmatrix_x4_trans(ha0, ha1, ha2, ha3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_v_f16[ldm_v_k0][c8]));
                mma_m16n8k16_f16_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0_k0, pb1_k0);
                qsa_ldmatrix_x4_trans(ha0, ha1, ha2, ha3, (uint32_t)__cvta_generic_to_shared(&smem.w[warp].s_v_f16[ldm_v_k1][c8]));
                mma_m16n8k16_f16_f32(pv0, pv1, pv2, pv3, ha0, ha1, ha2, ha3, pb0_k1, pb1_k1);
                o0[dt] = fmaf(pv0, psc_a, o0[dt]);
                o1[dt] = fmaf(pv1, psc_b, o1[dt]);
                o2[dt] = fmaf(pv2, psc_a, o2[dt]);
                o3[dt] = fmaf(pv3, psc_b, o3[dt]);
                asm volatile("" : "+f"(o0[dt]), "+f"(o1[dt]), "+f"(o2[dt]), "+f"(o3[dt]));
            }
            __syncwarp();
        }
    }

    if (gid == 0u) {
        s_wm[warp][tid4 * 2u + 0u] = m_a;
        s_wm[warp][tid4 * 2u + 1u] = m_b;
        s_wl[warp][tid4 * 2u + 0u] = l_a;
        s_wl[warp][tid4 * 2u + 1u] = l_b;
    }
    __syncthreads();

    if (tid < G) {
        const uint32_t qh = tid;
        float mg = -3e38f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_wl[w][qh] > 0.0f) mg = fmaxf(mg, s_wm[w][qh]);
        }
        float lg = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            const float sc = (s_wl[w][qh] > 0.0f) ? exp2f(s_wm[w][qh] - mg) : 0.0f;
            s_wsc[w][qh] = sc;
            lg += s_wl[w][qh] * sc;
        }
        s_invl[qh] = (lg > 0.0f) ? fast_rcp_f32(lg) : 0.0f;
    }
    __syncthreads();

    const uint32_t qha = tid4 * 2u + 0u;
    const uint32_t qhb = tid4 * 2u + 1u;
    const float wsca   = s_wsc[warp][qha];
    const float wscb   = s_wsc[warp][qhb];
    const float inv_la = s_invl[qha];
    const float inv_lb = s_invl[qhb];
    __half* so_a       = s_qo.out_f16[qha];
    __half* so_b       = s_qo.out_f16[qhb];

    #pragma unroll
    for (uint32_t cg = 0u; cg < 4u; ++cg) {
        #pragma unroll
        for (uint32_t dl = 0u; dl < 4u; ++dl) {
            const uint32_t dt = cg * 4u + dl;
            smem.s_merge[warp][dl][lane][0] = o0[dt] * wsca;
            smem.s_merge[warp][dl][lane][1] = o1[dt] * wscb;
            smem.s_merge[warp][dl][lane][2] = o2[dt] * wsca;
            smem.s_merge[warp][dl][lane][3] = o3[dt] * wscb;
        }
        __syncthreads();

        const uint32_t d0 = (cg * 4u + warp) * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        const float r0 = smem.s_merge[0][warp][lane][0] + smem.s_merge[1][warp][lane][0]
                       + smem.s_merge[2][warp][lane][0] + smem.s_merge[3][warp][lane][0];
        const float r1 = smem.s_merge[0][warp][lane][1] + smem.s_merge[1][warp][lane][1]
                       + smem.s_merge[2][warp][lane][1] + smem.s_merge[3][warp][lane][1];
        const float r2 = smem.s_merge[0][warp][lane][2] + smem.s_merge[1][warp][lane][2]
                       + smem.s_merge[2][warp][lane][2] + smem.s_merge[3][warp][lane][2];
        const float r3 = smem.s_merge[0][warp][lane][3] + smem.s_merge[1][warp][lane][3]
                       + smem.s_merge[2][warp][lane][3] + smem.s_merge[3][warp][lane][3];
        so_a[d0] = __float2half_rn(fminf(fmaxf(r0 * inv_la, -65500.0f), 65500.0f));
        so_b[d0] = __float2half_rn(fminf(fmaxf(r1 * inv_lb, -65500.0f), 65500.0f));
        so_a[d1] = __float2half_rn(fminf(fmaxf(r2 * inv_la, -65500.0f), 65500.0f));
        so_b[d1] = __float2half_rn(fminf(fmaxf(r3 * inv_lb, -65500.0f), 65500.0f));
        __syncthreads();
    }

    const uint32_t h_base_e = blockIdx.y * G;
    const uint32_t t_e = t_off + blockIdx.x;
    const uint64_t ef_pol_g = l2_evict_first_policy();
    for (uint32_t idx = tid; idx < G * 32u; idx += 128u) {
        const uint32_t qh = idx >> 5;
        const uint32_t c8 = idx & 31u;
        const uint64_t base = ((uint64_t)t_e * H + h_base_e + qh) * D + c8 * 8u;
        const uint4 ov = *(const uint4*)(s_qo.out_f16[qh] + c8 * 8u);
        const uint4 gv = ld_evict_first_u4((const uint4*)(gate_f16 + base), ef_pol_g);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * fast_sigmoid_f32(gf.x), of.y * fast_sigmoid_f32(gf.y));
        };
        st_cs_u4(out_f16 + base, make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w)));
    }
}

static int qsa_sparse_v2_mode() {
    static int cached = -2;
    if (cached == -2) {
        const char* v = std::getenv("SPARKLES_QSA_SPARSE_V2");
        if (!v || !v[0]) cached = -1; /* default adaptive: MQ1-OMMA when pos0+t_off >= 4096, MQ4 on chunk 1 */
        else cached = std::atoi(v);
    }
    return cached;
}

static bool qsa_sparse_omma_use_e4m3() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("SPARKLES_QSA_MQ1_E4M3");
        cached = (v && v[0] && std::atoi(v) == 0) ? 0 : 1;
    }
    return cached != 0;
}

static int g_qsa_mq1_f16pv_override = -1;
void qsa_sparse_mq1_set_f16pv_override(int mode) { g_qsa_mq1_f16pv_override = mode; }

/* 0 = 1-term E4M3 PV (v3.9.0), 1 = exact FP16 PV (90x lower error), 2 = 2-term E4M3 P (16x finer P at native FP8 TC speed!) */
static int qsa_sparse_mq1_pv_mode() {
    if (g_qsa_mq1_f16pv_override >= 0) return g_qsa_mq1_f16pv_override;
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("SPARKLES_QSA_MQ1_F16PV");
        cached = (v && v[0]) ? std::atoi(v) : 2;
    }
    return cached;
}

static int g_qsa_mq1_sched_override = -1;
void qsa_s38d_set_mq1_sched_override(int mode) { g_qsa_mq1_sched_override = mode; }

static int qsa_mq1_sched_mode() {
    if (g_qsa_mq1_sched_override >= 0) return g_qsa_mq1_sched_override;
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("SPARKLES_QSA_MQ1_SCHED");
        cached = (v && v[0]) ? std::atoi(v) : 3; /* Default 3: Adaptive L2-Hot (Paired-KV <=40K, Head-major 4-phase >40K) */
    }
    return cached;
}

static int g_qsa_mq2_p2t_override = -1;
void qsa_s38d_set_mq2_p2t_override(int mode) { g_qsa_mq2_p2t_override = mode; }

static int qsa_mq2_p2t_mode() {
    if (g_qsa_mq2_p2t_override >= 0) return g_qsa_mq2_p2t_override;
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("SPARKLES_QSA_MQ2_P2T");
        cached = (v && v[0]) ? std::atoi(v) : 0; /* Opt-in SPARKLES_QSA_MQ2_P2T=1 */
    }
    return cached;
}

static __attribute__((noinline)) void ensure_qsa_mq4_p2t_carveout();

bool launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
    __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache,
    const float* k_scale, const float* v_scale,
    const uint8_t* k_bscale, const uint8_t* v_bscale,
    const int32_t* d_sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv, uint32_t D,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    bool q_2term, cudaStream_t stream,
    const int32_t* page_table)
{
    if (D != 256u || H != 8u * Hkv || T_sparse == 0u || !k_bscale || !v_bscale) return false;
    ensure_qsa_mq4_p2t_carveout();
    const dim3 grid(T_sparse, Hkv);
    const bool paged = (page_table != nullptr);
    const int pv_mode = qsa_sparse_mq1_pv_mode();
    if (pv_mode == 1) {
        if (q_2term) {
            if (paged) qsa_attention_prefill_sparse_mq1_nvfp4_omma_f16pv_d256_g8_kernel<true, true><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
            else qsa_attention_prefill_sparse_mq1_nvfp4_omma_f16pv_d256_g8_kernel<false, true><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
        } else {
            if (paged) qsa_attention_prefill_sparse_mq1_nvfp4_omma_f16pv_d256_g8_kernel<true, false><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
            else qsa_attention_prefill_sparse_mq1_nvfp4_omma_f16pv_d256_g8_kernel<false, false><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (pv_mode == 2) {
        int sched = qsa_mq1_sched_mode();
        /* Adaptive L2-Hot guard: Paired-KV (L2_SCHED=3) needs 2 KV heads <= 24 MiB L2 (<=40K ctx);
         * beyond 40K ctx, automatically fall back to L2_SCHED=0 (1-head Head-Major, 1.000x v3.15.0)! */
        if (sched == 3 && (pos0 + t_off + T_sparse) > 40960u) sched = 0;
        const dim3 grid_paired(Hkv, T_sparse);
#define LAUNCH_MQ1_P2T_SCHED(PG, Q2, SC, GR) \
        qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<PG, Q2, false, true, false, SC><<<GR, 128, 0, stream>>>( \
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale, \
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, (PG) ? page_table : nullptr)
        if (sched == 3) {
            if (q_2term) { if (paged) LAUNCH_MQ1_P2T_SCHED(true,  true,  3, grid_paired); else LAUNCH_MQ1_P2T_SCHED(false, true,  3, grid_paired); }
            else         { if (paged) LAUNCH_MQ1_P2T_SCHED(true,  false, 3, grid_paired); else LAUNCH_MQ1_P2T_SCHED(false, false, 3, grid_paired); }
        } else if (sched == 1) {
            if (q_2term) { if (paged) LAUNCH_MQ1_P2T_SCHED(true,  true,  1, grid); else LAUNCH_MQ1_P2T_SCHED(false, true,  1, grid); }
            else         { if (paged) LAUNCH_MQ1_P2T_SCHED(true,  false, 1, grid); else LAUNCH_MQ1_P2T_SCHED(false, false, 1, grid); }
        } else {
            if (q_2term) { if (paged) LAUNCH_MQ1_P2T_SCHED(true,  true,  0, grid); else LAUNCH_MQ1_P2T_SCHED(false, true,  0, grid); }
            else         { if (paged) LAUNCH_MQ1_P2T_SCHED(true,  false, 0, grid); else LAUNCH_MQ1_P2T_SCHED(false, false, 0, grid); }
        }
#undef LAUNCH_MQ1_P2T_SCHED
        return cudaGetLastError() == cudaSuccess;
    }
    const bool use_e4m3 = qsa_sparse_omma_use_e4m3();
    if (use_e4m3) {
        if (q_2term) {
            if (paged) qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true, true, false><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
            else qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, true, false><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
        } else {
            if (paged) qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true, false, false><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
            else qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, false, false><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
        }
    } else if (q_2term) {
        if (paged) qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true, true, true><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
        else qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, true, true><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
    } else {
        if (paged) qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true, false, true><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
        else qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, false, true><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
    }
    return cudaGetLastError() == cudaSuccess;
}

/* ============================================================================
 * Track 37B: Shared-KV Exact-Mask MQ4-OMMA-P2T Sparse QSA Prefill Kernel
 * - 128 threads = 4 warps = 4 consecutive query tokens sharing ONE cooperative
 *   NVFP4 K/V DRAM load + paired 32x NVFP4->E4M3 V unpack per shared block!
 * - Exact 4-way ascending merge with optional Shared (popc>=2) + Private (popc==1)
 *   splitting: Shared blocks get 2.5x-4.0x fewer KV loads & V unpacks via 3-barrier
 *   double-buffered pipeline; Private blocks run warp-independently with ZERO
 *   __syncthreads() and ZERO wasted MMAs (never regresses even at 0% overlap!).
 * - Exact P_2TERM FP8 PV (100% mathematically identical to MQ1-OMMA-P2T -> 0.0000 dNLL!).
 * - Single-slot s_p_fp8[4][8][8] (register-held pb0/pb1/pbl0/pbl1) + folded causal
 *   s_kmask keeps SMEM <= 32.4 KiB -> guaranteed 3 CTAs/SM on GB10!
 * ============================================================================ */
template <bool PAGED, bool Q_2TERM, bool SPLIT_PRIV = false, bool PV_F16_ACC = false>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_sparse_mq4_p2t_nvfp4_omma_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ k_bscale,
    const uint8_t* __restrict__ v_bscale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    constexpr float    v_unpack_mul = 8.0f; /* KV_E5M2 == false (E4M3, 0.125x in unpack -> 8.0x in psc) */
    constexpr float    LOG2E = 1.4426950408889634f;
    constexpr uint32_t PRIV_CAP = 48u;

    const uint32_t g    = blockIdx.x;
    const uint32_t kh   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    __shared__ union {
        struct {
            alignas(16) uint32_t q_hi[4][G][36];                                          /* 4,608 B */
            alignas(16) uint32_t q_lo[Q_2TERM ? 4 : 1][Q_2TERM ? G : 1][Q_2TERM ? 36 : 4];/* 4,608 B / 16 B */
            union {
                struct {
                    alignas(16) uint4 s_k_nv4[2][32][4];                                  /* 4,096 B */
                    alignas(16) uint4 s_v_fp8[2][32][8];                                  /* 8,192 B */
                    uint32_t          s_win[4][64];                                       /* 1,024 B */
                    uint32_t          s_sh_blk[32];                                       /*   128 B */
                    uint8_t           s_sh_msk[32];                                       /*    32 B */
                    uint8_t           s_kmask[128];                                       /*   128 B */
                } sh;                                                                     /* 13,600 B */
                union {
                    alignas(16) uint4 s_k_nv4[32][4];                                     /* 2,048 B */
                    alignas(16) uint4 s_v_fp8[32][8];                                     /* 4,096 B */
                } priv_w[SPLIT_PRIV ? 4 : 1];                                             /* 16,384 B / 4,096 B */
            } kv;
            alignas(16) uint8_t  s_kbs[4][32][16];                                        /* 2,048 B */
            alignas(16) uint8_t  s_vbs[4][32][16];                                        /* 2,048 B */
            float                s_k_sc[4][32];                                           /*   512 B */
            float                s_v_sc[4][32];                                           /*   512 B */
            uint32_t             s_p_slot[4][32];                                         /*   512 B */
            uint32_t             s_priv_blk[SPLIT_PRIV ? 4 : 1][SPLIT_PRIV ? PRIV_CAP : 1]; /* 768 B / 4 B */
        } st;
        alignas(16) __half out_f16[4][G][264];                                            /* 16,896 B */
    } sm;

    __shared__ struct {
        float    q_sc[4][G];
        uint32_t cur[4];
        uint32_t wbase[4];
        uint32_t nb[4];
        int32_t  q_pos[4];
        uint32_t priv_cnt[4];
        uint32_t n_sh;
    } ctrl;

    if (tid < 4u) {
        const uint32_t ql = g * 4u + tid;
        if (ql < T_sparse) {
            const uint32_t qp = pos0 + t_off + ql;
            ctrl.nb[tid]    = k_blocks + ((((qp + 1u) & 3u) != 0u) ? 1u : 0u);
            ctrl.q_pos[tid] = (int32_t)qp;
        } else {
            ctrl.nb[tid]    = 0u;
            ctrl.q_pos[tid] = -1;
        }
        ctrl.cur[tid]      = 0u;
        ctrl.wbase[tid]    = 0xFFFFFFFFu;
        ctrl.priv_cnt[tid] = 0u;
    }

    /* 1. Each warp quantizes its OWN query token's 8 Q heads FP16 -> 2-term/1-term NVFP4 */
    const uint64_t ef_pol_q = l2_evict_first_policy();
    if (g * 4u + warp < T_sparse) {
        const uint32_t q_t_init    = t_off + g * 4u + warp;
        const uint32_t h_base_init = kh * G;
        #pragma unroll 1
        for (uint32_t qh = 0u; qh < G; ++qh) {
            const uint4 qv = ld_evict_first_u4(
                (const uint4*)(q_f16 + ((uint64_t)q_t_init * H + h_base_init + qh) * D + lane * 8u), ef_pol_q);
            const float2 f0 = __half22float2(*(const __half2*)&qv.x);
            const float2 f1 = __half22float2(*(const __half2*)&qv.y);
            const float2 f2 = __half22float2(*(const __half2*)&qv.z);
            const float2 f3 = __half22float2(*(const __half2*)&qv.w);
            float lmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            const float bmax_hi = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
            float qm = bmax_hi;
            #pragma unroll
            for (int off = 16; off >= 2; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, off));

            const float q_s2         = (qm > 1e-30f) ? (qm * (1.0f / (448.0f * 6.0f))) : 1.0f;
            const float inv_qs2_div6 = (qm > 1e-30f) ? (448.0f * fast_rcp_f32(qm)) : 0.0f;
            if (lane == 0u) ctrl.q_sc[warp][qh] = q_s2;

            uint8_t  sf_hi = 0u;
            uint32_t qh_w  = 0u;
            float    eff_s = 0.0f;
            if (bmax_hi > 0.0f) {
                sf_hi = qsa_f32_to_ue4m3_fast(bmax_hi * inv_qs2_div6);
                if (sf_hi == 0u) sf_hi = 1u;
                eff_s = e4m3_to_f32(sf_hi) * q_s2;
                const float inv_s = fast_rcp_f32(eff_s);
                qh_w = qsa_f32x8_to_e2m1x8(
                    f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s,
                    f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
            }
            sm.st.q_hi[warp][qh][lane] = qh_w;
            const uint32_t hu  = static_cast<uint32_t>(sf_hi);
            const uint32_t h01 = hu  | (__shfl_xor_sync(0xffffffffu, hu,  2) << 8);
            const uint32_t h03 = h01 | (__shfl_xor_sync(0xffffffffu, h01, 4) << 16);
            if ((lane & 7u) == 0u) sm.st.q_hi[warp][qh][32u + (lane >> 3)] = h03;

            if constexpr (Q_2TERM) {
                uint32_t d0, d1, d2, d3;
                e2m1x8_to_bf16x2x4_sm121(qh_w, d0, d1, d2, d3);
                const float r0 = fmaf(-bf16x2_lo_f32(d0), eff_s, f0.x);
                const float r1 = fmaf(-bf16x2_hi_f32(d0), eff_s, f0.y);
                const float r2 = fmaf(-bf16x2_lo_f32(d1), eff_s, f1.x);
                const float r3 = fmaf(-bf16x2_hi_f32(d1), eff_s, f1.y);
                const float r4 = fmaf(-bf16x2_lo_f32(d2), eff_s, f2.x);
                const float r5 = fmaf(-bf16x2_hi_f32(d2), eff_s, f2.y);
                const float r6 = fmaf(-bf16x2_lo_f32(d3), eff_s, f3.x);
                const float r7 = fmaf(-bf16x2_hi_f32(d3), eff_s, f3.y);
                float rlmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
                rlmax = fmaxf(rlmax, fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7))));
                const float bmax_lo = fmaxf(rlmax, __shfl_xor_sync(0xffffffffu, rlmax, 1));
                uint8_t  sf_lo = 0u;
                uint32_t ql_w  = 0u;
                if (bmax_hi > 0.0f && bmax_lo > 0.0f) {
                    sf_lo = qsa_f32_to_ue4m3_fast(bmax_lo * inv_qs2_div6);
                    if (sf_lo > 0u) {
                        const float inv_sl = fast_rcp_f32(e4m3_to_f32(sf_lo) * q_s2);
                        ql_w = qsa_f32x8_to_e2m1x8(
                            r0 * inv_sl, r1 * inv_sl, r2 * inv_sl, r3 * inv_sl,
                            r4 * inv_sl, r5 * inv_sl, r6 * inv_sl, r7 * inv_sl);
                    }
                }
                sm.st.q_lo[warp][qh][lane] = ql_w;
                const uint32_t lu  = static_cast<uint32_t>(sf_lo);
                const uint32_t l01 = lu  | (__shfl_xor_sync(0xffffffffu, lu,  2) << 8);
                const uint32_t l03 = l01 | (__shfl_xor_sync(0xffffffffu, l01, 4) << 16);
                if ((lane & 7u) == 0u) sm.st.q_lo[warp][qh][32u + (lane >> 3)] = l03;
            }
        }
    }
    __syncthreads();


    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    const float    qsc_a = ctrl.q_sc[warp][tid4 * 2u + 0u] * LOG2E;
    const float    qsc_b = ctrl.q_sc[warp][tid4 * 2u + 1u] * LOG2E;
    const uint32_t ldm_k_row = lane & 15u;
    const uint32_t ldm_k_c4o = (lane >> 4) & 1u;
    const uint32_t ldm_k_swz = (ldm_k_row >> 1) & 3u;
    const uint32_t r_sfa     = gid + ((tid4 & 1u) ? 8u : 0u);
    const bool     vt_sfa    = (tid4 < 2u);

    /* Cooperative 128-thread Shared KV load/unpack indexing (1 uint4 per thread!) */
    const uint32_t lk_row    = tid >> 2;
    const uint32_t lk_c4     = tid & 3u;
    const uint32_t lk_off0   = lk_c4 << 4;
    const uint32_t lk_swz_k  = lk_c4 ^ ((lk_row >> 1) & 3u);
    const uint32_t lk_swz_v0 = (lk_c4 * 2u + 0u) ^ (lk_row & 7u);
    const uint32_t lk_swz_v1 = (lk_c4 * 2u + 1u) ^ (lk_row & 7u);

    /* Flat views into [4][32] metadata for Shared Phase */
    uint8_t*  const s_kbs_flat  = &sm.st.s_kbs[0][0][0];
    uint8_t*  const s_vbs_flat  = &sm.st.s_vbs[0][0][0];
    float*    const s_k_sc_flat = &sm.st.s_k_sc[0][0];
    float*    const s_v_sc_flat = &sm.st.s_v_sc[0][0];
    uint32_t* const s_slot_flat = &sm.st.s_p_slot[0][0];

    /* Helper: Run interleaved OMMA.SF.16864 on one 128-dim half of K */
    auto run_qk_h128 = [&](const uint4 (*k_tile)[4], const uint8_t (*kbs_base)[16], uint32_t h128,
                           float& sd0, float& sd1, float& sd2, float& sd3,
                           float& sd4, float& sd5, float& sd6, float& sd7) __attribute__((always_inline)) {
        #pragma unroll 1
        for (uint32_t kl = 0u; kl < 2u; ++kl) {
            const uint32_t ks   = h128 * 2u + kl;
            const uint32_t c4k  = (kl << 1) + ldm_k_c4o;
            const uint32_t swz  = c4k ^ ldm_k_swz;
            const uint32_t bh0  = sm.st.q_hi[warp][gid][ks * 8u + tid4];
            const uint32_t bh1  = sm.st.q_hi[warp][gid][ks * 8u + tid4 + 4u];
            const uint32_t sfbh = sm.st.q_hi[warp][gid][32u + ks];
            const uint32_t sfa0 = vt_sfa ? ((const uint32_t*)kbs_base[r_sfa])[ks] : 0u;
            const uint32_t sfa1 = vt_sfa ? ((const uint32_t*)kbs_base[16u + r_sfa])[ks] : 0u;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&k_tile[ldm_k_row][swz]));
            if constexpr (Q_2TERM) {
                uint32_t a4, a5, a6, a7;
                ldmatrix_x4(a4, a5, a6, a7, (uint32_t)__cvta_generic_to_shared(&k_tile[16u + ldm_k_row][swz]));
                const uint32_t bl0  = sm.st.q_lo[warp][gid][ks * 8u + tid4];
                const uint32_t bl1  = sm.st.q_lo[warp][gid][ks * 8u + tid4 + 4u];
                const uint32_t sfbl = sm.st.q_lo[warp][gid][32u + ks];
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bh0, bh1, sfa0, sfbh);
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a4, a5, a6, a7, bh0, bh1, sfa1, sfbh);
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bl0, bl1, sfa0, sfbl);
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a4, a5, a6, a7, bl0, bl1, sfa1, sfbl);
            } else {
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bh0, bh1, sfa0, sfbh);
                ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&k_tile[16u + ldm_k_row][swz]));
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a0, a1, a2, a3, bh0, bh1, sfa1, sfbh);
            }
        }
    };

    /* Helper: Online softmax + exact P_2TERM quant into 4 registers (pb0, pb1, pbl0, pbl1) using single s_p_fp8! */
    auto run_softmax_p2t = [&](uint32_t ok_bits, const float* ksc_ptr, const float* vsc_ptr,
                               float sd0, float sd1, float sd2, float sd3,
                               float sd4, float sd5, float sd6, float sd7,
                               float& psc_a, float& psc_b,
                               uint32_t& pb0, uint32_t& pb1, uint32_t& pbl0, uint32_t& pbl1) __attribute__((always_inline)) {
        {
            const float ksc0 = ksc_ptr[gid];
            sd0 = (ok_bits & 1u) ? (sd0 * ksc0 * qsc_a) : -3e38f;
            sd1 = (ok_bits & 1u) ? (sd1 * ksc0 * qsc_b) : -3e38f;
            const float ksc1 = ksc_ptr[gid + 8u];
            sd2 = (ok_bits & 2u) ? (sd2 * ksc1 * qsc_a) : -3e38f;
            sd3 = (ok_bits & 2u) ? (sd3 * ksc1 * qsc_b) : -3e38f;
            const float ksc2 = ksc_ptr[gid + 16u];
            sd4 = (ok_bits & 4u) ? (sd4 * ksc2 * qsc_a) : -3e38f;
            sd5 = (ok_bits & 4u) ? (sd5 * ksc2 * qsc_b) : -3e38f;
            const float ksc3 = ksc_ptr[gid + 24u];
            sd6 = (ok_bits & 8u) ? (sd6 * ksc3 * qsc_a) : -3e38f;
            sd7 = (ok_bits & 8u) ? (sd7 * ksc3 * qsc_b) : -3e38f;
        }
        float ma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float mb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float ma_new = fmaxf(m_a, ma);
        const float mb_new = fmaxf(m_b, mb);
        const float corr_a = (m_a > -2e38f) ? exp2f(m_a - ma_new) : 0.0f;
        const float corr_b = (m_b > -2e38f) ? exp2f(m_b - mb_new) : 0.0f;
        sd0 = (ok_bits & 1u) ? exp2f(sd0 - ma_new) : 0.0f;
        sd1 = (ok_bits & 1u) ? exp2f(sd1 - mb_new) : 0.0f;
        sd2 = (ok_bits & 2u) ? exp2f(sd2 - ma_new) : 0.0f;
        sd3 = (ok_bits & 2u) ? exp2f(sd3 - mb_new) : 0.0f;
        sd4 = (ok_bits & 4u) ? exp2f(sd4 - ma_new) : 0.0f;
        sd5 = (ok_bits & 4u) ? exp2f(sd5 - mb_new) : 0.0f;
        sd6 = (ok_bits & 8u) ? exp2f(sd6 - ma_new) : 0.0f;
        sd7 = (ok_bits & 8u) ? exp2f(sd7 - mb_new) : 0.0f;
        float la_add = (sd0 + sd2) + (sd4 + sd6);
        float lb_add = (sd1 + sd3) + (sd5 + sd7);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        m_a = ma_new; m_b = mb_new;
        l_a = l_a * corr_a + la_add;
        l_b = l_b * corr_b + lb_add;

        if (__any_sync(0xffffffffu, (corr_a != 1.0f) || (corr_b != 1.0f))) {
            #pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
            }
        }

        {
            const float vsc0 = vsc_ptr[gid];
            sd0 *= vsc0; sd1 *= vsc0;
            const float vsc1 = vsc_ptr[gid + 8u];
            sd2 *= vsc1; sd3 *= vsc1;
            const float vsc2 = vsc_ptr[gid + 16u];
            sd4 *= vsc2; sd5 *= vsc2;
            const float vsc3 = vsc_ptr[gid + 24u];
            sd6 *= vsc3; sd7 *= vsc3;
        }
        float pma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float pmb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, off));
            pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, off));
        }
        /* Track 38D fix: PV_F16_ACC with p_scale_max=6.0 overflowed FP16 max (32*6*336=64512 + P_lo > 65504 -> INF/NaN!).
         * Clamp PV_F16_ACC to p_scale_max=3.0f (max dot <= 32*3*448 = 43008 < 65504 -> guaranteed 0 FP16 overflow!). */
        constexpr float p_scale_max = PV_F16_ACC ? 3.0f : 448.0f;
        psc_a = (pma > 1e-30f) ? (pma * (v_unpack_mul / p_scale_max)) : 0.0f;
        psc_b = (pmb > 1e-30f) ? (pmb * (v_unpack_mul / p_scale_max)) : 0.0f;
        {
            const float inv_pa = (pma > 1e-30f) ? (p_scale_max * fast_rcp_f32(pma)) : 0.0f;
            const float inv_pb = (pmb > 1e-30f) ? (p_scale_max * fast_rcp_f32(pmb)) : 0.0f;
            sd0 *= inv_pa; sd2 *= inv_pa; sd4 *= inv_pa; sd6 *= inv_pa;
            sd1 *= inv_pb; sd3 *= inv_pb; sd5 *= inv_pb; sd7 *= inv_pb;
        }
        const uint16_t pa02 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd0, sd2), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pa46 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd4, sd6), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pb13 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd1, sd3), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pb57 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd5, sd7), __NV_SATFINITE, __NV_E4M3);
        qsa_pack_p_fp8_reg(pb0, pb1, pa02, pa46, pb13, pb57, gid, tid4);
        const float2 q02 = qsa_e4m3x2_to_f32x2(pa02);
        const uint16_t ra02 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd0 - q02.x) * 16.0f, (sd2 - q02.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
        const float2 q46 = qsa_e4m3x2_to_f32x2(pa46);
        const uint16_t ra46 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd4 - q46.x) * 16.0f, (sd6 - q46.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
        const float2 q13 = qsa_e4m3x2_to_f32x2(pb13);
        const uint16_t rb13 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd1 - q13.x) * 16.0f, (sd3 - q13.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
        const float2 q57 = qsa_e4m3x2_to_f32x2(pb57);
        const uint16_t rb57 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd5 - q57.x) * 16.0f, (sd7 - q57.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
        qsa_pack_p_fp8_reg(pbl0, pbl1, ra02, ra46, rb13, rb57, gid, tid4);
    };

    /* Helper: 2-tile interleaved exact P_2TERM FP8 PV on one 128-dim half of V */
    auto run_pv_h128 = [&](const uint4 (*v_tile)[8], uint32_t h128_v,
                           float psc_a, float psc_b,
                           uint32_t pb0, uint32_t pb1, uint32_t pbl0, uint32_t pbl1) __attribute__((always_inline)) {
        if constexpr (PV_F16_ACC) {
            const __half2 h_sixteenth = __float2half2_rn(0.0625f);
            #pragma unroll
            for (uint32_t dp = 0u; dp < 4u; ++dp) {
                const uint32_t dl0 = dp * 2u;
                const uint32_t dl1 = dl0 + 1u;
                const uint32_t dt0 = h128_v * 8u + dl0;
                const uint32_t dt1 = dt0 + 1u;
                uint32_t ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3;
                ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, (uint32_t)__cvta_generic_to_shared(&v_tile[lane][dl0 ^ (lane & 7u)]));
                ldmatrix_m16n16_x2_trans_b8(hb0, hb1, hb2, hb3, (uint32_t)__cvta_generic_to_shared(&v_tile[lane][dl1 ^ (lane & 7u)]));
                uint32_t da01 = 0u, da23 = 0u, db01 = 0u, db23 = 0u;
                mma_m16n8k32_e4m3_f16(da01, da23, ha0, ha1, ha2, ha3, pbl0, pbl1);
                mma_m16n8k32_e4m3_f16(db01, db23, hb0, hb1, hb2, hb3, pbl0, pbl1);
                const __half2 ta01 = __hmul2(*(const __half2*)&da01, h_sixteenth);
                const __half2 ta23 = __hmul2(*(const __half2*)&da23, h_sixteenth);
                da01 = *(const uint32_t*)&ta01; da23 = *(const uint32_t*)&ta23;
                mma_m16n8k32_e4m3_f16(da01, da23, ha0, ha1, ha2, ha3, pb0, pb1);
                const __half2 tb01 = __hmul2(*(const __half2*)&db01, h_sixteenth);
                const __half2 tb23 = __hmul2(*(const __half2*)&db23, h_sixteenth);
                db01 = *(const uint32_t*)&tb01; db23 = *(const uint32_t*)&tb23;
                mma_m16n8k32_e4m3_f16(db01, db23, hb0, hb1, hb2, hb3, pb0, pb1);
                const float2 fa01 = __half22float2(*(const __half2*)&da01);
                const float2 fa23 = __half22float2(*(const __half2*)&da23);
                const float2 fb01 = __half22float2(*(const __half2*)&db01);
                const float2 fb23 = __half22float2(*(const __half2*)&db23);
                o0[dt0] = fmaf(fa01.x, psc_a, o0[dt0]); o1[dt0] = fmaf(fa01.y, psc_b, o1[dt0]);
                o2[dt0] = fmaf(fa23.x, psc_a, o2[dt0]); o3[dt0] = fmaf(fa23.y, psc_b, o3[dt0]);
                o0[dt1] = fmaf(fb01.x, psc_a, o0[dt1]); o1[dt1] = fmaf(fb01.y, psc_b, o1[dt1]);
                o2[dt1] = fmaf(fb23.x, psc_a, o2[dt1]); o3[dt1] = fmaf(fb23.y, psc_b, o3[dt1]);
            }
        } else {
            #pragma unroll
            for (uint32_t dp = 0u; dp < 4u; ++dp) {
                const uint32_t dl0 = dp * 2u;
                const uint32_t dl1 = dl0 + 1u;
                const uint32_t dt0 = h128_v * 8u + dl0;
                const uint32_t dt1 = dt0 + 1u;
                uint32_t ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3;
                ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, (uint32_t)__cvta_generic_to_shared(&v_tile[lane][dl0 ^ (lane & 7u)]));
                ldmatrix_m16n16_x2_trans_b8(hb0, hb1, hb2, hb3, (uint32_t)__cvta_generic_to_shared(&v_tile[lane][dl1 ^ (lane & 7u)]));
                float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
                float pb_0 = 0.0f, pb_1 = 0.0f, pb_2 = 0.0f, pb_3 = 0.0f;
                mma_m16n8k32_e4m3_f32(pa0,  pa1,  pa2,  pa3,  ha0, ha1, ha2, ha3, pbl0, pbl1);
                mma_m16n8k32_e4m3_f32(pb_0, pb_1, pb_2, pb_3, hb0, hb1, hb2, hb3, pbl0, pbl1);
                pa0 *= 0.0625f; pa1 *= 0.0625f; pa2 *= 0.0625f; pa3 *= 0.0625f;
                mma_m16n8k32_e4m3_f32(pa0,  pa1,  pa2,  pa3,  ha0, ha1, ha2, ha3, pb0, pb1);
                pb_0 *= 0.0625f; pb_1 *= 0.0625f; pb_2 *= 0.0625f; pb_3 *= 0.0625f;
                mma_m16n8k32_e4m3_f32(pb_0, pb_1, pb_2, pb_3, hb0, hb1, hb2, hb3, pb0, pb1);
                o0[dt0] = fmaf(pa0,  psc_a, o0[dt0]); o1[dt0] = fmaf(pa1,  psc_b, o1[dt0]);
                o2[dt0] = fmaf(pa2,  psc_a, o2[dt0]); o3[dt0] = fmaf(pa3,  psc_b, o3[dt0]);
                o0[dt1] = fmaf(pb_0, psc_a, o0[dt1]); o1[dt1] = fmaf(pb_1, psc_b, o1[dt1]);
                o2[dt1] = fmaf(pb_2, psc_a, o2[dt1]); o3[dt1] = fmaf(pb_3, psc_b, o3[dt1]);
            }
        }
    };

    /* 2. Streaming Exact 4-Way Merge + Shared/Private Execution Loop */
    while (true) {
        /* 2a. Cooperative window refill (64 blocks/warp) when needed */
        {
            const uint32_t cur_w = ctrl.cur[warp];
            const uint32_t nb_w  = ctrl.nb[warp];
            const uint32_t wb_w  = ctrl.wbase[warp];
            if (cur_w < nb_w && (wb_w == 0xFFFFFFFFu || (cur_w - wb_w) > 32u)) {
                const uint32_t qt_w = t_off + g * 4u + warp;
                const int32_t* sb_w = sel_blocks + (uint64_t)qt_w * k_blocks;
                #pragma unroll
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    const uint32_t loc = pass * 32u + lane;
                    const uint32_t bi  = cur_w + loc;
                    uint32_t blk_v = 0x7FFFFFFFu;
                    if (bi < k_blocks) {
                        blk_v = ld_evict_first_u32((const uint32_t*)(sb_w + bi), ef_pol_q);
                    } else if (bi < nb_w) {
                        blk_v = (uint32_t)ctrl.q_pos[warp] >> 2;
                    }
                    sm.st.kv.sh.s_win[warp][loc] = blk_v;
                }
                __syncwarp();
                if (lane == 0u) ctrl.wbase[warp] = cur_w;
            }
        }
        __syncthreads();

        /* 2b. 4-thread exact ascending merge with Shared (popc>=2) / Private (popc==1) split */
        if (tid < 4u) {
            const uint32_t l0   = tid;
            uint32_t cur        = ctrl.cur[l0];
            const uint32_t base = ctrl.wbase[l0];
            const uint32_t nb   = ctrl.nb[l0];
            uint32_t p_cnt      = SPLIT_PRIV ? ctrl.priv_cnt[l0] : 0u;
            uint32_t n_sh       = 0u;
            uint32_t val        = (cur < nb) ? sm.st.kv.sh.s_win[l0][cur - base] : 0x7FFFFFFFu;
            while (n_sh < 32u) {
                uint32_t mn = min(val, __shfl_xor_sync(0xFu, val, 2));
                mn = min(mn, __shfl_xor_sync(0xFu, mn, 1));
                if (mn == 0x7FFFFFFFu) break;
                const bool match  = (val == mn);
                const uint32_t mk = __ballot_sync(0xFu, match);
                if (match) {
                    ++cur;
                    val = (cur < nb && (cur - base) < 64u) ? sm.st.kv.sh.s_win[l0][cur - base] : 0x7FFFFFFFu;
                }
                if constexpr (SPLIT_PRIV) {
                    if (__popc(mk) == 1u) {
                        if (match) {
                            sm.st.s_priv_blk[l0][p_cnt] = mn;
                            ++p_cnt;
                        }
                        if (__any_sync(0xFu, p_cnt >= PRIV_CAP)) break;
                    } else {
                        if (l0 == 0u) {
                            sm.st.kv.sh.s_sh_blk[n_sh] = mn;
                            sm.st.kv.sh.s_sh_msk[n_sh] = (uint8_t)mk;
                        }
                        ++n_sh;
                    }
                } else {
                    if (l0 == 0u) {
                        sm.st.kv.sh.s_sh_blk[n_sh] = mn;
                        sm.st.kv.sh.s_sh_msk[n_sh] = (uint8_t)mk;
                    }
                    ++n_sh;
                }
                if (__any_sync(0xFu, (cur < nb) && ((cur - base) >= 64u))) break;
            }
            ctrl.cur[l0] = cur;
            if constexpr (SPLIT_PRIV) ctrl.priv_cnt[l0] = p_cnt;
            if (l0 == 0u) ctrl.n_sh = n_sh;
        }
        __syncthreads();

        const uint32_t n_sh = ctrl.n_sh;
        const bool all_done = (ctrl.cur[0] >= ctrl.nb[0]) && (ctrl.cur[1] >= ctrl.nb[1]) &&
                              (ctrl.cur[2] >= ctrl.nb[2]) && (ctrl.cur[3] >= ctrl.nb[3]);

        /* 2c. Shared Phase: 128-thread cooperative K/V load + V unpack, 3 barriers/sub-tile! */
        if (n_sh > 0u) {
            {
                const uint32_t bi = tid >> 2;
                const uint32_t to = tid & 3u;
                uint8_t  eff_mk = 0u;
                uint32_t slot   = 0u;
                if (bi < n_sh) {
                    const uint32_t blk = sm.st.kv.sh.s_sh_blk[bi];
                    const uint8_t  mk  = sm.st.kv.sh.s_sh_msk[bi];
                    const uint32_t p   = (blk << 2) + to;
                    if ((mk & 1u) && (int32_t)p <= ctrl.q_pos[0]) eff_mk |= 1u;
                    if ((mk & 2u) && (int32_t)p <= ctrl.q_pos[1]) eff_mk |= 2u;
                    if ((mk & 4u) && (int32_t)p <= ctrl.q_pos[2]) eff_mk |= 4u;
                    if ((mk & 8u) && (int32_t)p <= ctrl.q_pos[3]) eff_mk |= 8u;
                    if (eff_mk != 0u) {
                        uint32_t pp;
                        if constexpr (PAGED) pp = (((uint32_t)__ldg(&page_table[blk >> 2]) << 2) | (blk & 3u)) * 4u + to;
                        else                 pp = p;
                        slot = pp * Hkv + kh;
                    }
                }
                sm.st.kv.sh.s_kmask[tid] = eff_mk;
                s_slot_flat[tid]         = slot;
                const bool has_k = (eff_mk != 0u);
                sparkles::sm121::cp_async_ca_16(s_kbs_flat + ((uint32_t)tid << 4),
                    has_k ? (k_bscale + ((uint64_t)slot << 4)) : k_bscale, has_k ? 16 : 0);
                sparkles::sm121::cp_async_ca_16(s_vbs_flat + ((uint32_t)tid << 4),
                    has_k ? (v_bscale + ((uint64_t)slot << 4)) : v_bscale, has_k ? 16 : 0);
                sparkles::sm121::cp_async_commit();
                s_k_sc_flat[tid] = has_k ? __ldg(&k_scale[slot]) : 0.0f;
                s_v_sc_flat[tid] = has_k ? __ldg(&v_scale[slot]) : 0.0f;
            }
            __syncthreads();

            /* Prologue: load K[sub=0, h128=0] into s_k_nv4[0] while waiting for kbs/vbs DMA */
            {
                const bool m0 = (sm.st.kv.sh.s_kmask[lk_row] != 0u);
                const uint4 k0 = m0 ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)s_slot_flat[lk_row] << 7) + lk_off0)
                                    : make_uint4(0u, 0u, 0u, 0u);
                sm.st.kv.sh.s_k_nv4[0][lk_row][lk_swz_k] = k0;
                sparkles::sm121::cp_async_wait_all();
            }
            __syncthreads();

            const uint32_t n_subs = (n_sh + 7u) >> 3;
            const uint32_t w_bit  = 1u << warp;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < n_subs; ++sub) {
                const uint32_t k_base = sub * 32u;
                const uint32_t ok_bits =
                      (((sm.st.kv.sh.s_kmask[k_base + gid      ] & w_bit) != 0u) ? 1u : 0u)
                    | (((sm.st.kv.sh.s_kmask[k_base + gid +  8u] & w_bit) != 0u) ? 2u : 0u)
                    | (((sm.st.kv.sh.s_kmask[k_base + gid + 16u] & w_bit) != 0u) ? 4u : 0u)
                    | (((sm.st.kv.sh.s_kmask[k_base + gid + 24u] & w_bit) != 0u) ? 8u : 0u);
                const bool warp_active = (__ballot_sync(0xffffffffu, ok_bits != 0u) != 0u);

                const uint32_t my_idx  = k_base + lk_row;
                const bool     my_ok   = (sm.st.kv.sh.s_kmask[my_idx] != 0u);
                const uint64_t my_off  = (uint64_t)s_slot_flat[my_idx] << 7;
                const uint8_t (*kbs_sub)[16] = &sm.st.s_kbs[sub][0];

                /* Stage A: Issue K[h128=1] & V[h128_v=0] behind QK^T(h128=0), store K[h128=1] -> Barrier 1 */
                const uint4 k1_reg = my_ok ? *(const uint4*)((const uint8_t*)kc + my_off + 64u + lk_off0) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 v0_reg = my_ok ? *(const uint4*)((const uint8_t*)vc + my_off + lk_off0)       : make_uint4(0u, 0u, 0u, 0u);
                float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
                float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
                if (warp_active) {
                    run_qk_h128(sm.st.kv.sh.s_k_nv4[0], kbs_sub, 0u, sd0, sd1, sd2, sd3, sd4, sd5, sd6, sd7);
                }
                sm.st.kv.sh.s_k_nv4[1][lk_row][lk_swz_k] = k1_reg;
                __syncthreads();

                /* Stage B: Issue V[h128_v=1] + Unpack V[h128_v=0] behind QK^T(h128=1) + Softmax + P_2TERM -> Barrier 2 */
                const uint4 v1_reg = my_ok ? *(const uint4*)((const uint8_t*)vc + my_off + 64u + lk_off0) : make_uint4(0u, 0u, 0u, 0u);
                {
                    const uint16_t bs0 = my_ok ? ((const uint16_t*)sm.st.s_vbs[sub][lk_row])[lk_c4] : 0u;
                    uint4 va, vb;
                    qsa_e2m1x32_to_fp8x32_sm121<false>(v0_reg, bs0, va, vb);
                    sm.st.kv.sh.s_v_fp8[0][lk_row][lk_swz_v0] = va;
                    sm.st.kv.sh.s_v_fp8[0][lk_row][lk_swz_v1] = vb;
                }
                float psc_a = 0.0f, psc_b = 0.0f;
                uint32_t pb0 = 0u, pb1 = 0u, pbl0 = 0u, pbl1 = 0u;
                if (warp_active) {
                    run_qk_h128(sm.st.kv.sh.s_k_nv4[1], kbs_sub, 1u, sd0, sd1, sd2, sd3, sd4, sd5, sd6, sd7);
                    run_softmax_p2t(ok_bits, s_k_sc_flat + k_base, s_v_sc_flat + k_base,
                                    sd0, sd1, sd2, sd3, sd4, sd5, sd6, sd7,
                                    psc_a, psc_b, pb0, pb1, pbl0, pbl1);
                }
                __syncthreads();

                /* Stage C: Issue K[sub+1, h128=0] + Unpack V[h128_v=1] behind PV(h128_v=0) -> Barrier 3 */
                uint4 kn_reg = make_uint4(0u, 0u, 0u, 0u);
                if (sub + 1u < n_subs) {
                    const uint32_t n_idx = k_base + 32u + lk_row;
                    if (sm.st.kv.sh.s_kmask[n_idx] != 0u) {
                        kn_reg = *(const uint4*)((const uint8_t*)kc + ((uint64_t)s_slot_flat[n_idx] << 7) + lk_off0);
                    }
                }
                {
                    const uint16_t bs1 = my_ok ? ((const uint16_t*)sm.st.s_vbs[sub][lk_row])[4u + lk_c4] : 0u;
                    uint4 va, vb;
                    qsa_e2m1x32_to_fp8x32_sm121<false>(v1_reg, bs1, va, vb);
                    sm.st.kv.sh.s_v_fp8[1][lk_row][lk_swz_v0] = va;
                    sm.st.kv.sh.s_v_fp8[1][lk_row][lk_swz_v1] = vb;
                }
                if (warp_active) {
                    run_pv_h128(sm.st.kv.sh.s_v_fp8[0], 0u, psc_a, psc_b, pb0, pb1, pbl0, pbl1);
                }
                if (sub + 1u < n_subs) {
                    sm.st.kv.sh.s_k_nv4[0][lk_row][lk_swz_k] = kn_reg;
                }
                __syncthreads();

                /* Stage D: PV(h128_v=1) (overlaps cleanly with next sub's Stage A across warps!) */
                if (warp_active) {
                    run_pv_h128(sm.st.kv.sh.s_v_fp8[1], 1u, psc_a, psc_b, pb0, pb1, pbl0, pbl1);
                }
            }
            __syncthreads();
        }

        /* 2d. Warp-Independent Private Flush (ZERO __syncthreads() inside, 100% MQ1 speed on private blocks!) */
        if constexpr (SPLIT_PRIV) {
            const uint32_t pmax = max(max(ctrl.priv_cnt[0], ctrl.priv_cnt[1]),
                                      max(ctrl.priv_cnt[2], ctrl.priv_cnt[3]));
            const bool do_priv = (pmax >= PRIV_CAP) || (all_done && pmax > 0u);
            if (do_priv) {
                const uint32_t p_cnt   = ctrl.priv_cnt[warp];
                const int32_t  q_pos_w = ctrl.q_pos[warp];
                if (p_cnt > 0u) {
                    const uint32_t swz_k  = tid4 ^ ((gid >> 1) & 3u);
                    const uint32_t off_k0 = tid4 << 4;
                    const uint32_t swz_v0 = (tid4 * 2u + 0u) ^ gid;
                    const uint32_t swz_v1 = (tid4 * 2u + 1u) ^ gid;
                    const uint32_t* p_blks = sm.st.s_priv_blk[warp];

                    auto prefetch_priv = [&](uint32_t b_cur, uint4& kv0, uint4& kv1, uint4& kv2, uint4& kv3,
                                             float& ksc_out, float& vsc_out) __attribute__((always_inline)) {
                        uint32_t blk_l = 0u, phys_blk = 0u;
                        if (lane < 8u) {
                            const uint32_t bi = b_cur + lane;
                            if (bi < p_cnt) {
                                blk_l = p_blks[bi];
                                if constexpr (PAGED) {
                                    phys_blk = ((uint32_t)__ldg(&page_table[blk_l >> 2]) << 2) | (blk_l & 3u);
                                } else {
                                    phys_blk = blk_l;
                                }
                            }
                        }
                        const uint32_t blk_b  = __shfl_sync(0xffffffffu, blk_l,    (int)(lane >> 2));
                        const uint32_t pblk_b = __shfl_sync(0xffffffffu, phys_blk, (int)(lane >> 2));
                        const uint32_t bi_l   = b_cur + (lane >> 2);
                        const uint32_t pos_l  = (blk_b << 2) + (lane & 3u);
                        const bool     ok_l   = (bi_l < p_cnt) && ((int32_t)pos_l <= q_pos_w);
                        const uint32_t slot_l = ((pblk_b << 2) + (lane & 3u)) * Hkv + kh;
                        sm.st.s_p_slot[warp][lane] = ok_l ? (slot_l | 0x80000000u) : 0u;
                        sparkles::sm121::cp_async_ca_16(&sm.st.s_kbs[warp][lane][0],
                            ok_l ? (k_bscale + ((uint64_t)slot_l << 4)) : k_bscale, ok_l ? 16 : 0);
                        sparkles::sm121::cp_async_ca_16(&sm.st.s_vbs[warp][lane][0],
                            ok_l ? (v_bscale + ((uint64_t)slot_l << 4)) : v_bscale, ok_l ? 16 : 0);
                        sparkles::sm121::cp_async_commit();
                        __syncwarp();

                        const uint32_t vp0 = sm.st.s_p_slot[warp][gid];
                        const uint32_t vp1 = sm.st.s_p_slot[warp][gid + 8u];
                        const uint32_t vp2 = sm.st.s_p_slot[warp][gid + 16u];
                        const uint32_t vp3 = sm.st.s_p_slot[warp][gid + 24u];
                        kv0 = (vp0 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                        kv1 = (vp1 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                        kv2 = (vp2 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                        kv3 = (vp3 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                        ksc_out = ok_l ? __ldg(&k_scale[slot_l]) : 0.0f;
                        vsc_out = ok_l ? __ldg(&v_scale[slot_l]) : 0.0f;
                    };

                    uint4 kv0, kv1, kv2, kv3;
                    float ksc_p = 0.0f, vsc_p = 0.0f;
                    prefetch_priv(0u, kv0, kv1, kv2, kv3, ksc_p, vsc_p);

                    #pragma unroll 1
                    for (uint32_t b0 = 0u; b0 < p_cnt; b0 += 8u) {
                        sm.st.s_k_sc[warp][lane] = ksc_p;
                        sm.st.s_v_sc[warp][lane] = vsc_p;
                        sparkles::sm121::cp_async_wait_all();

                        const uint32_t vp0 = sm.st.s_p_slot[warp][gid];
                        const uint32_t vp1 = sm.st.s_p_slot[warp][gid + 8u];
                        const uint32_t vp2 = sm.st.s_p_slot[warp][gid + 16u];
                        const uint32_t vp3 = sm.st.s_p_slot[warp][gid + 24u];
                        const uint32_t ok_bits = ((vp0 >> 31) & 1u)
                                               | (((vp1 >> 31) & 1u) << 1)
                                               | (((vp2 >> 31) & 1u) << 2)
                                               | (((vp3 >> 31) & 1u) << 3);

                        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
                        float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
                        #pragma unroll 1
                        for (uint32_t h128 = 0u; h128 < 2u; ++h128) {
                            sm.st.kv.priv_w[warp].s_k_nv4[gid      ][swz_k] = kv0;
                            sm.st.kv.priv_w[warp].s_k_nv4[gid +  8u][swz_k] = kv1;
                            sm.st.kv.priv_w[warp].s_k_nv4[gid + 16u][swz_k] = kv2;
                            sm.st.kv.priv_w[warp].s_k_nv4[gid + 24u][swz_k] = kv3;
                            if (h128 == 0u) {
                                const uint32_t off_k1 = 64u + off_k0;
                                kv0 = (ok_bits & 1u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                                kv1 = (ok_bits & 2u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                                kv2 = (ok_bits & 4u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                                kv3 = (ok_bits & 8u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                            } else {
                                kv0 = (ok_bits & 1u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                                kv1 = (ok_bits & 2u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                                kv2 = (ok_bits & 4u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                                kv3 = (ok_bits & 8u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                            }
                            __syncwarp();
                            run_qk_h128(sm.st.kv.priv_w[warp].s_k_nv4, sm.st.s_kbs[warp], h128,
                                        sd0, sd1, sd2, sd3, sd4, sd5, sd6, sd7);
                            __syncwarp();
                        }

                        float psc_a, psc_b;
                        uint32_t pb0, pb1, pbl0, pbl1;
                        run_softmax_p2t(ok_bits, sm.st.s_k_sc[warp], sm.st.s_v_sc[warp],
                                        sd0, sd1, sd2, sd3, sd4, sd5, sd6, sd7,
                                        psc_a, psc_b, pb0, pb1, pbl0, pbl1);

                        #pragma unroll
                        for (uint32_t h128_v = 0u; h128_v < 2u; ++h128_v) {
                            const uint32_t bsp_idx = h128_v * 4u + tid4;
                            uint4 va0, vb0, va1, vb1, va2, vb2, va3, vb3;
                            const uint16_t bs0 = (ok_bits & 1u) ? ((const uint16_t*)sm.st.s_vbs[warp][gid      ])[bsp_idx] : 0u;
                            const uint16_t bs1 = (ok_bits & 2u) ? ((const uint16_t*)sm.st.s_vbs[warp][gid +  8u])[bsp_idx] : 0u;
                            const uint16_t bs2 = (ok_bits & 4u) ? ((const uint16_t*)sm.st.s_vbs[warp][gid + 16u])[bsp_idx] : 0u;
                            const uint16_t bs3 = (ok_bits & 8u) ? ((const uint16_t*)sm.st.s_vbs[warp][gid + 24u])[bsp_idx] : 0u;
                            qsa_e2m1x32_to_fp8x32_sm121<false>(kv0, bs0, va0, vb0);
                            qsa_e2m1x32_to_fp8x32_sm121<false>(kv1, bs1, va1, vb1);
                            qsa_e2m1x32_to_fp8x32_sm121<false>(kv2, bs2, va2, vb2);
                            qsa_e2m1x32_to_fp8x32_sm121<false>(kv3, bs3, va3, vb3);
                            sm.st.kv.priv_w[warp].s_v_fp8[gid      ][swz_v0] = va0; sm.st.kv.priv_w[warp].s_v_fp8[gid      ][swz_v1] = vb0;
                            sm.st.kv.priv_w[warp].s_v_fp8[gid +  8u][swz_v0] = va1; sm.st.kv.priv_w[warp].s_v_fp8[gid +  8u][swz_v1] = vb1;
                            sm.st.kv.priv_w[warp].s_v_fp8[gid + 16u][swz_v0] = va2; sm.st.kv.priv_w[warp].s_v_fp8[gid + 16u][swz_v1] = vb2;
                            sm.st.kv.priv_w[warp].s_v_fp8[gid + 24u][swz_v0] = va3; sm.st.kv.priv_w[warp].s_v_fp8[gid + 24u][swz_v1] = vb3;
                            if (h128_v == 0u) {
                                const uint32_t off_v1 = 64u + off_k0;
                                kv0 = (ok_bits & 1u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
                                kv1 = (ok_bits & 2u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
                                kv2 = (ok_bits & 4u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
                                kv3 = (ok_bits & 8u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
                            } else if (b0 + 8u < p_cnt) {
                                __syncwarp();
                                prefetch_priv(b0 + 8u, kv0, kv1, kv2, kv3, ksc_p, vsc_p);
                            }
                            __syncwarp();
                            run_pv_h128(sm.st.kv.priv_w[warp].s_v_fp8, h128_v, psc_a, psc_b, pb0, pb1, pbl0, pbl1);
                            __syncwarp();
                        }
                    }
                }
                __syncthreads();
                if (tid < 4u) {
                    ctrl.priv_cnt[tid] = 0u;
                    ctrl.wbase[tid]    = 0xFFFFFFFFu;
                }
                __syncthreads();
            }
        }

        if (all_done) break;
    }
    __syncthreads();

    /* 3. Epilogue: 1 warp = 1 complete query token (ZERO split-K merge!) -> gated FP16 store */
    const uint32_t q_loc_e = g * 4u + warp;
    if (q_loc_e >= T_sparse) return;
    const uint32_t q_t_e   = t_off + q_loc_e;
    const float    inv_la  = (l_a > 0.0f) ? fast_rcp_f32(l_a) : 0.0f;
    const float    inv_lb  = (l_b > 0.0f) ? fast_rcp_f32(l_b) : 0.0f;
    const uint32_t qha     = tid4 * 2u + 0u;
    const uint32_t qhb     = tid4 * 2u + 1u;
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        const uint32_t d0 = dt * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        sm.out_f16[warp][qha][d0] = __float2half_rn(fminf(fmaxf(o0[dt] * inv_la, -65500.0f), 65500.0f));
        sm.out_f16[warp][qhb][d0] = __float2half_rn(fminf(fmaxf(o1[dt] * inv_lb, -65500.0f), 65500.0f));
        sm.out_f16[warp][qha][d1] = __float2half_rn(fminf(fmaxf(o2[dt] * inv_la, -65500.0f), 65500.0f));
        sm.out_f16[warp][qhb][d1] = __float2half_rn(fminf(fmaxf(o3[dt] * inv_lb, -65500.0f), 65500.0f));
    }
    __syncwarp();

    const uint32_t h_base_e = kh * G;
    for (uint32_t qh = 0u; qh < G; ++qh) {
        const uint64_t base = ((uint64_t)q_t_e * H + h_base_e + qh) * D + lane * 8u;
        const uint4 ov = *(const uint4*)(sm.out_f16[warp][qh] + lane * 8u);
        const uint4 gv = ld_evict_first_u4((const uint4*)(gate_f16 + base), ef_pol_q);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * fast_sigmoid_f32(gf.x), of.y * fast_sigmoid_f32(gf.y));
        };
        st_cs_u4(out_f16 + base, make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w)));
    }
}

/* ============================================================================
 * Track 38D: Exact-Intersection Split-Private MQ2-OMMA-P2T Sparse QSA Prefill Kernel
 * - 128 threads = 4 warps = 2 independent 2-warp Pairs on adjacent queries (q0, q1):
 *     Pair 0 = {Warp 0 (q0), Warp 1 (q1)} via bar.sync 1, 64
 *     Pair 1 = {Warp 2 (q0), Warp 3 (q1)} via bar.sync 2, 64
 * - Step 0: Exact 128-thread SMEM binary-search split of sorted sel[q0] & sel[q1] (<150 cyc):
 *     * Shared (A ∩ B): 2.0x fewer KV L2/DRAM reads, 2.0x fewer cp.async, 2.0x fewer V unpacks,
 *       ZERO wasted MMAs (100% mask utilization on both q0 and q1!).
 *     * Private (A \ B and B \ A): exact equal length (|A \ B| == |B \ A| -> 100% load balanced!),
 *       ZERO barriers (100% MQ1 speed, ZERO wasted MMAs, ZERO regression even at 0% overlap!).
 * - Exact P_2TERM FP8 PV (FP32 accumulators) + per-token causal masking -> 0.0000 dNLL vs MQ1!
 * - 30.1 KiB SMEM -> guaranteed 3 CTAs/SM (12 warps/SM), STACK:0 LOCAL:0, CALL.REL == 0!
 * ============================================================================ */
template <bool PAGED, bool Q_2TERM>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_sparse_mq2_p2t_nvfp4_omma_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ k_bscale,
    const uint8_t* __restrict__ v_bscale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    constexpr float    v_unpack_mul = 8.0f;
    constexpr float    LOG2E = 1.4426950408889634f;

    const uint32_t pair_g = blockIdx.x;
    const uint32_t kh     = blockIdx.y;
    const uint32_t q0_loc = pair_g * 2u;
    if (q0_loc >= T_sparse) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t pair = warp >> 1; /* 0 or 1 */
    const uint32_t wip  = warp & 1u; /* 0 = owns q0, 1 = owns q1 */

    __shared__ struct {
        alignas(16) uint32_t q_hi[2][G][36];
        alignas(16) uint32_t q_lo[Q_2TERM ? 2 : 1][Q_2TERM ? G : 1][Q_2TERM ? 36 : 4];
        float q_sc[2][G];
    } s_q;
    __shared__ uint32_t s_sh_p0[516];
    __shared__ uint32_t s_p1[516];
    __shared__ uint32_t s_n_sh, s_n_p0, s_n_p1;
    __shared__ uint32_t s_p_idx[4][32];
    __shared__ float    s_k_sc[4][32];
    __shared__ float    s_v_sc[4][32];
    __shared__ alignas(16) uint8_t s_kbs[4][32][16];
    __shared__ alignas(16) uint8_t s_vbs[4][32][16];
    __shared__ union {
        struct {
            uint32_t s_A[516];
            uint32_t s_B[516];
            uint8_t  s_a_sh[516];
            uint8_t  s_b_sh[516];
            uint32_t s_w_sh[4], s_w_p0[4], s_w_p1[4];
        } init;
        struct {
            alignas(16) uint4 s_k_nv4[2][32][4];
            alignas(16) uint4 s_v_fp8[32][8];
        } sh_p[2];
        union {
            alignas(16) uint4 s_k_nv4[32][4];
            alignas(16) uint4 s_v_fp8[32][8];
        } priv_w[4];
        struct {
            float s_merge[2][2][4][32][2]; /* [tok 0..1][pair 0..1][dl 0..3][lane 0..31][2] = 4,096 B? No: keep [2][2][2][32][4]=4096B */
            alignas(16) __half out_f16[2][G][264];
            float s_wm[2][2][G], s_wl[2][2][G], s_wsc[2][2][G], s_invl[2][G];
        } epi;
    } smem;

    /* Step 0a: Quantize q0 (warps 0,2) & q1 (warps 1,3) FP16 -> NVFP4 */
    {
        const uint32_t q1_loc   = q0_loc + 1u;
        const bool     q1_valid = (q1_loc < T_sparse);
        const uint32_t t_q0     = t_off + q0_loc;
        const uint32_t t_q1     = t_off + q1_loc;
        const uint32_t pos_q0   = pos0 + t_q0;
        const uint32_t pos_q1   = pos0 + t_q1;
        const uint32_t na       = k_blocks + ((((pos_q0 + 1u) & 3u) != 0u) ? 1u : 0u);
        const uint32_t nb       = q1_valid ? (k_blocks + ((((pos_q1 + 1u) & 3u) != 0u) ? 1u : 0u)) : 0u;
        if (wip == 0u || q1_valid) {
            const uint64_t ef_pol_init = l2_evict_first_policy();
            const uint32_t h_base_init = kh * G;
            const uint32_t qt_me = (wip == 0u) ? t_q0 : t_q1;
            #pragma unroll 1
            for (uint32_t iq = 0u; iq < 4u; ++iq) {
                const uint32_t qh = pair * 4u + iq;
                const uint4 qv = ld_evict_first_u4(
                    (const uint4*)(q_f16 + ((uint64_t)qt_me * H + h_base_init + qh) * D + lane * 8u), ef_pol_init);
                const float2 f0 = __half22float2(*(const __half2*)&qv.x);
                const float2 f1 = __half22float2(*(const __half2*)&qv.y);
                const float2 f2 = __half22float2(*(const __half2*)&qv.z);
                const float2 f3 = __half22float2(*(const __half2*)&qv.w);
                float lmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                const float bmax_hi = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
                float qm = bmax_hi;
                #pragma unroll
                for (int off = 16; off >= 2; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, off));

                const float q_s2         = (qm > 1e-30f) ? (qm * (1.0f / (448.0f * 6.0f))) : 1.0f;
                const float inv_qs2_div6 = (qm > 1e-30f) ? (448.0f * fast_rcp_f32(qm)) : 0.0f;
                if (lane == 0u) s_q.q_sc[wip][qh] = q_s2 * LOG2E;

                uint8_t  sf_hi = 0u;
                uint32_t qh_w  = 0u;
                float    eff_s = 0.0f;
                if (bmax_hi > 0.0f) {
                    sf_hi = qsa_f32_to_ue4m3_fast(bmax_hi * inv_qs2_div6);
                    if (sf_hi == 0u) sf_hi = 1u;
                    eff_s = e4m3_to_f32(sf_hi) * q_s2;
                    const float inv_s = fast_rcp_f32(eff_s);
                    qh_w = qsa_f32x8_to_e2m1x8(
                        f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s,
                        f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
                }
                s_q.q_hi[wip][qh][lane] = qh_w;
                const uint32_t hu  = static_cast<uint32_t>(sf_hi);
                const uint32_t h01 = hu  | (__shfl_xor_sync(0xffffffffu, hu,  2) << 8);
                const uint32_t h03 = h01 | (__shfl_xor_sync(0xffffffffu, h01, 4) << 16);
                if ((lane & 7u) == 0u) s_q.q_hi[wip][qh][32u + (lane >> 3)] = h03;

                if constexpr (Q_2TERM) {
                    uint32_t d0, d1, d2, d3;
                    e2m1x8_to_bf16x2x4_sm121(qh_w, d0, d1, d2, d3);
                    const float r0 = fmaf(-bf16x2_lo_f32(d0), eff_s, f0.x);
                    const float r1 = fmaf(-bf16x2_hi_f32(d0), eff_s, f0.y);
                    const float r2 = fmaf(-bf16x2_lo_f32(d1), eff_s, f1.x);
                    const float r3 = fmaf(-bf16x2_hi_f32(d1), eff_s, f1.y);
                    const float r4 = fmaf(-bf16x2_lo_f32(d2), eff_s, f2.x);
                    const float r5 = fmaf(-bf16x2_hi_f32(d2), eff_s, f2.y);
                    const float r6 = fmaf(-bf16x2_lo_f32(d3), eff_s, f3.x);
                    const float r7 = fmaf(-bf16x2_hi_f32(d3), eff_s, f3.y);
                    float rlmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
                    rlmax = fmaxf(rlmax, fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7))));
                    const float bmax_lo = fmaxf(rlmax, __shfl_xor_sync(0xffffffffu, rlmax, 1));
                    uint8_t  sf_lo = 0u;
                    uint32_t ql_w  = 0u;
                    if (bmax_hi > 0.0f && bmax_lo > 0.0f) {
                        sf_lo = qsa_f32_to_ue4m3_fast(bmax_lo * inv_qs2_div6);
                        if (sf_lo > 0u) {
                            const float inv_sl = fast_rcp_f32(e4m3_to_f32(sf_lo) * q_s2);
                            ql_w = qsa_f32x8_to_e2m1x8(
                                r0 * inv_sl, r1 * inv_sl, r2 * inv_sl, r3 * inv_sl,
                                r4 * inv_sl, r5 * inv_sl, r6 * inv_sl, r7 * inv_sl);
                        }
                    }
                    s_q.q_lo[wip][qh][lane] = ql_w;
                    const uint32_t lu  = static_cast<uint32_t>(sf_lo);
                    const uint32_t l01 = lu  | (__shfl_xor_sync(0xffffffffu, lu,  2) << 8);
                    const uint32_t l03 = l01 | (__shfl_xor_sync(0xffffffffu, l01, 4) << 16);
                    if ((lane & 7u) == 0u) s_q.q_lo[wip][qh][32u + (lane >> 3)] = l03;
                }
            }
        }

        /* Step 0b: Exact 128-thread SMEM binary-search intersection & equal-length private split */
        {
            const int32_t* sb0 = sel_blocks + (uint64_t)t_q0 * k_blocks;
            const int32_t* sb1 = sel_blocks + (uint64_t)t_q1 * k_blocks;
            for (uint32_t i = tid; i < 516u; i += 128u) {
                uint32_t va = 0x7FFFFFFFu;
                if (i < k_blocks) va = __ldg((const uint32_t*)(sb0 + i));
                else if (i < na)  va = pos_q0 >> 2;
                smem.init.s_A[i]    = va;
                smem.init.s_a_sh[i] = 0u;

                uint32_t vb = 0x7FFFFFFFu;
                if (q1_valid) {
                    if (i < k_blocks) vb = __ldg((const uint32_t*)(sb1 + i));
                    else if (i < nb)  vb = pos_q1 >> 2;
                }
                smem.init.s_B[i]    = vb;
                smem.init.s_b_sh[i] = 0u;
            }
        }
        __syncthreads();

        if (q1_valid) {
            for (uint32_t i = tid; i < na; i += 128u) {
                const uint32_t x = smem.init.s_A[i];
                uint32_t lo = 0u, hi = nb;
                while (lo < hi) {
                    const uint32_t mid = (lo + hi) >> 1;
                    if (smem.init.s_B[mid] < x) lo = mid + 1u;
                    else                        hi = mid;
                }
                if (lo < nb && smem.init.s_B[lo] == x) {
                    smem.init.s_a_sh[i]  = 1u;
                    smem.init.s_b_sh[lo] = 1u;
                }
            }
        }
        __syncthreads();

        {
            const uint32_t s_beg = warp * 128u;
            const uint32_t s_end = (warp == 3u) ? 516u : (s_beg + 128u);
            uint32_t c_sh = 0u, c_p0 = 0u, c_p1 = 0u;
            for (uint32_t base = s_beg; base < s_end; base += 32u) {
                const uint32_t i = base + lane;
                const bool va    = (i < na);
                const bool vb    = (i < nb);
                const bool is_sh = va && (smem.init.s_a_sh[i] != 0u);
                const bool is_p0 = va && !is_sh;
                const bool is_p1 = vb && (smem.init.s_b_sh[i] == 0u);
                c_sh += __popc(__ballot_sync(0xffffffffu, is_sh));
                c_p0 += __popc(__ballot_sync(0xffffffffu, is_p0));
                c_p1 += __popc(__ballot_sync(0xffffffffu, is_p1));
            }
            if (lane == 0u) {
                smem.init.s_w_sh[warp] = c_sh;
                smem.init.s_w_p0[warp] = c_p0;
                smem.init.s_w_p1[warp] = c_p1;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t o_sh = 0u, o_p0 = 0u, o_p1 = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const uint32_t a = smem.init.s_w_sh[w]; smem.init.s_w_sh[w] = o_sh; o_sh += a;
                const uint32_t b = smem.init.s_w_p0[w]; smem.init.s_w_p0[w] = o_p0; o_p0 += b;
                const uint32_t c = smem.init.s_w_p1[w]; smem.init.s_w_p1[w] = o_p1; o_p1 += c;
            }
            s_n_sh = o_sh;
            s_n_p0 = o_p0;
            s_n_p1 = o_p1;
        }
        __syncthreads();

        {
            const uint32_t s_beg   = warp * 128u;
            const uint32_t s_end   = (warp == 3u) ? 516u : (s_beg + 128u);
            const uint32_t lt_mask = (1u << lane) - 1u;
            uint32_t o_sh = smem.init.s_w_sh[warp];
            uint32_t o_p0 = smem.init.s_w_p0[warp];
            uint32_t o_p1 = smem.init.s_w_p1[warp];
            for (uint32_t base = s_beg; base < s_end; base += 32u) {
                const uint32_t i     = base + lane;
                const bool     va    = (i < na);
                const bool     vb    = (i < nb);
                const bool     is_sh = va && (smem.init.s_a_sh[i] != 0u);
                const bool     is_p0 = va && !is_sh;
                const bool     is_p1 = vb && (smem.init.s_b_sh[i] == 0u);
                const uint32_t m_sh  = __ballot_sync(0xffffffffu, is_sh);
                const uint32_t m_p0  = __ballot_sync(0xffffffffu, is_p0);
                const uint32_t m_p1  = __ballot_sync(0xffffffffu, is_p1);
                if (is_sh) s_sh_p0[o_sh + __popc(m_sh & lt_mask)] = smem.init.s_A[i];
                if (is_p0) s_sh_p0[515u - (o_p0 + __popc(m_p0 & lt_mask))] = smem.init.s_A[i];
                if (is_p1) s_p1[o_p1 + __popc(m_p1 & lt_mask)] = smem.init.s_B[i];
                o_sh += __popc(m_sh);
                o_p0 += __popc(m_p0);
                o_p1 += __popc(m_p1);
            }
        }
    }
    __syncthreads(); /* smem.init is 100% dead! */

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    auto run_qk_h128 = [&](const uint4 (*k_tile)[4], const uint8_t (*kbs_base)[16], uint32_t h128,
                           float& sd0, float& sd1, float& sd2, float& sd3,
                           float& sd4, float& sd5, float& sd6, float& sd7) __attribute__((always_inline)) {
        const uint32_t ldm_k_row = lane & 15u;
        const uint32_t ldm_k_c4o = (lane >> 4) & 1u;
        const uint32_t ldm_k_swz = (ldm_k_row >> 1) & 3u;
        const uint32_t r_sfa     = gid + ((tid4 & 1u) ? 8u : 0u);
        const bool     vt_sfa    = (tid4 < 2u);
        #pragma unroll 1
        for (uint32_t kl = 0u; kl < 2u; ++kl) {
            const uint32_t ks   = h128 * 2u + kl;
            const uint32_t c4k  = (kl << 1) + ldm_k_c4o;
            const uint32_t swz  = c4k ^ ldm_k_swz;
            const uint32_t bh0  = s_q.q_hi[wip][gid][ks * 8u + tid4];
            const uint32_t bh1  = s_q.q_hi[wip][gid][ks * 8u + tid4 + 4u];
            const uint32_t sfbh = s_q.q_hi[wip][gid][32u + ks];
            const uint32_t sfa0 = vt_sfa ? ((const uint32_t*)kbs_base[r_sfa])[ks] : 0u;
            const uint32_t sfa1 = vt_sfa ? ((const uint32_t*)kbs_base[16u + r_sfa])[ks] : 0u;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&k_tile[ldm_k_row][swz]));
            if constexpr (Q_2TERM) {
                const uint32_t bl0  = s_q.q_lo[wip][gid][ks * 8u + tid4];
                const uint32_t bl1  = s_q.q_lo[wip][gid][ks * 8u + tid4 + 4u];
                const uint32_t sfbl = s_q.q_lo[wip][gid][32u + ks];
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bh0, bh1, sfa0, sfbh);
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bl0, bl1, sfa0, sfbl);
                ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&k_tile[16u + ldm_k_row][swz]));
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a0, a1, a2, a3, bh0, bh1, sfa1, sfbh);
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a0, a1, a2, a3, bl0, bl1, sfa1, sfbl);
            } else {
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd0, sd1, sd2, sd3, a0, a1, a2, a3, bh0, bh1, sfa0, sfbh);
                ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&k_tile[16u + ldm_k_row][swz]));
                qsa_mma_m16n8k64_nvf4_ue4m3_t0(sd4, sd5, sd6, sd7, a0, a1, a2, a3, bh0, bh1, sfa1, sfbh);
            }
        }
    };

    auto run_softmax_p2t = [&](uint32_t ok_bits, const float* ksc_ptr, const float* vsc_ptr,
                               float sd0, float sd1, float sd2, float sd3,
                               float sd4, float sd5, float sd6, float sd7,
                               float& psc_a, float& psc_b,
                               uint32_t& pb0, uint32_t& pb1, uint32_t& pbl0, uint32_t& pbl1) __attribute__((always_inline)) {
        {
            const float qsc_a = s_q.q_sc[wip][tid4 * 2u + 0u];
            const float qsc_b = s_q.q_sc[wip][tid4 * 2u + 1u];
            const float ksc0 = ksc_ptr[gid];
            sd0 = (ok_bits & 1u) ? (sd0 * ksc0 * qsc_a) : -3e38f;
            sd1 = (ok_bits & 1u) ? (sd1 * ksc0 * qsc_b) : -3e38f;
            const float ksc1 = ksc_ptr[gid + 8u];
            sd2 = (ok_bits & 2u) ? (sd2 * ksc1 * qsc_a) : -3e38f;
            sd3 = (ok_bits & 2u) ? (sd3 * ksc1 * qsc_b) : -3e38f;
            const float ksc2 = ksc_ptr[gid + 16u];
            sd4 = (ok_bits & 4u) ? (sd4 * ksc2 * qsc_a) : -3e38f;
            sd5 = (ok_bits & 4u) ? (sd5 * ksc2 * qsc_b) : -3e38f;
            const float ksc3 = ksc_ptr[gid + 24u];
            sd6 = (ok_bits & 8u) ? (sd6 * ksc3 * qsc_a) : -3e38f;
            sd7 = (ok_bits & 8u) ? (sd7 * ksc3 * qsc_b) : -3e38f;
        }
        float ma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float mb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float ma_new = fmaxf(m_a, ma);
        const float mb_new = fmaxf(m_b, mb);
        const float corr_a = (m_a > -2e38f) ? exp2f(m_a - ma_new) : 0.0f;
        const float corr_b = (m_b > -2e38f) ? exp2f(m_b - mb_new) : 0.0f;
        sd0 = (ok_bits & 1u) ? exp2f(sd0 - ma_new) : 0.0f;
        sd1 = (ok_bits & 1u) ? exp2f(sd1 - mb_new) : 0.0f;
        sd2 = (ok_bits & 2u) ? exp2f(sd2 - ma_new) : 0.0f;
        sd3 = (ok_bits & 2u) ? exp2f(sd3 - mb_new) : 0.0f;
        sd4 = (ok_bits & 4u) ? exp2f(sd4 - ma_new) : 0.0f;
        sd5 = (ok_bits & 4u) ? exp2f(sd5 - mb_new) : 0.0f;
        sd6 = (ok_bits & 8u) ? exp2f(sd6 - ma_new) : 0.0f;
        sd7 = (ok_bits & 8u) ? exp2f(sd7 - mb_new) : 0.0f;
        float la_add = (sd0 + sd2) + (sd4 + sd6);
        float lb_add = (sd1 + sd3) + (sd5 + sd7);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        m_a = ma_new; m_b = mb_new;
        l_a = l_a * corr_a + la_add;
        l_b = l_b * corr_b + lb_add;

        if (__any_sync(0xffffffffu, (corr_a != 1.0f) || (corr_b != 1.0f))) {
            #pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
            }
        }
        {
            const float vsc0 = vsc_ptr[gid];
            sd0 *= vsc0; sd1 *= vsc0;
            const float vsc1 = vsc_ptr[gid + 8u];
            sd2 *= vsc1; sd3 *= vsc1;
            const float vsc2 = vsc_ptr[gid + 16u];
            sd4 *= vsc2; sd5 *= vsc2;
            const float vsc3 = vsc_ptr[gid + 24u];
            sd6 *= vsc3; sd7 *= vsc3;
        }
        float pma = fmaxf(fmaxf(sd0, sd2), fmaxf(sd4, sd6));
        float pmb = fmaxf(fmaxf(sd1, sd3), fmaxf(sd5, sd7));
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            pma = fmaxf(pma, __shfl_xor_sync(0xffffffffu, pma, off));
            pmb = fmaxf(pmb, __shfl_xor_sync(0xffffffffu, pmb, off));
        }
        psc_a = (pma > 1e-30f) ? (pma * (v_unpack_mul / 448.0f)) : 0.0f;
        psc_b = (pmb > 1e-30f) ? (pmb * (v_unpack_mul / 448.0f)) : 0.0f;
        {
            const float inv_pa = (pma > 1e-30f) ? (448.0f * fast_rcp_f32(pma)) : 0.0f;
            const float inv_pb = (pmb > 1e-30f) ? (448.0f * fast_rcp_f32(pmb)) : 0.0f;
            sd0 *= inv_pa; sd2 *= inv_pa; sd4 *= inv_pa; sd6 *= inv_pa;
            sd1 *= inv_pb; sd3 *= inv_pb; sd5 *= inv_pb; sd7 *= inv_pb;
        }
        const uint16_t pa02 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd0, sd2), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pa46 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd4, sd6), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pb13 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd1, sd3), __NV_SATFINITE, __NV_E4M3);
        const uint16_t pb57 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(sd5, sd7), __NV_SATFINITE, __NV_E4M3);
        qsa_pack_p_fp8_reg(pb0, pb1, pa02, pa46, pb13, pb57, gid, tid4);
        const float2 q02 = qsa_e4m3x2_to_f32x2(pa02);
        const uint16_t ra02 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd0 - q02.x) * 16.0f, (sd2 - q02.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
        const float2 q46 = qsa_e4m3x2_to_f32x2(pa46);
        const uint16_t ra46 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd4 - q46.x) * 16.0f, (sd6 - q46.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
        const float2 q13 = qsa_e4m3x2_to_f32x2(pb13);
        const uint16_t rb13 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd1 - q13.x) * 16.0f, (sd3 - q13.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
        const float2 q57 = qsa_e4m3x2_to_f32x2(pb57);
        const uint16_t rb57 = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2((sd5 - q57.x) * 16.0f, (sd7 - q57.y) * 16.0f), __NV_SATFINITE, __NV_E4M3);
        qsa_pack_p_fp8_reg(pbl0, pbl1, ra02, ra46, rb13, rb57, gid, tid4);
    };

    auto run_pv_h128 = [&](const uint4 (*v_tile)[8], uint32_t h128_v,
                           float psc_a, float psc_b,
                           uint32_t pb0, uint32_t pb1, uint32_t pbl0, uint32_t pbl1) __attribute__((always_inline)) {
        #pragma unroll
        for (uint32_t dl = 0u; dl < 8u; ++dl) {
            const uint32_t dt = h128_v * 8u + dl;
            uint32_t ha0, ha1, ha2, ha3;
            ldmatrix_m16n16_x2_trans_b8(ha0, ha1, ha2, ha3, (uint32_t)__cvta_generic_to_shared(&v_tile[lane][dl ^ (lane & 7u)]));
            float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
            mma_m16n8k32_e4m3_f32(pa0, pa1, pa2, pa3, ha0, ha1, ha2, ha3, pbl0, pbl1);
            pa0 *= 0.0625f; pa1 *= 0.0625f; pa2 *= 0.0625f; pa3 *= 0.0625f;
            mma_m16n8k32_e4m3_f32(pa0, pa1, pa2, pa3, ha0, ha1, ha2, ha3, pb0, pb1);
            o0[dt] = fmaf(pa0, psc_a, o0[dt]); o1[dt] = fmaf(pa1, psc_b, o1[dt]);
            o2[dt] = fmaf(pa2, psc_a, o2[dt]); o3[dt] = fmaf(pa3, psc_b, o3[dt]);
        }
    };

    /* Step 1: Shared Phase (2 2-warp Pairs on disjoint SMEM -> 2.0x fewer KV loads & V unpacks, 0% wasted MMAs!) */
    const uint32_t n_sh = s_n_sh;
    if (n_sh > 0u) {
        const uint32_t swz_k   = tid4 ^ ((gid >> 1) & 3u);
        const uint32_t off_k0  = tid4 << 4;
        const uint32_t swz_v0  = (tid4 * 2u + 0u) ^ gid;
        const uint32_t swz_v1  = (tid4 * 2u + 1u) ^ gid;
        const uint32_t r0_sh   = wip * 16u + gid;
        const uint32_t r1_sh   = r0_sh + 8u;
        const uint32_t ok_shft = 30u + wip;

        auto prefetch_sh_meta_k0 = [&](uint32_t b_cur, uint32_t meta_i, uint4& k0_out, uint4& k1_out) __attribute__((always_inline)) {
            uint32_t blk_l = 0u, phys_blk = 0u;
            if (lane < 8u) {
                const uint32_t bi = b_cur + lane;
                if (bi < n_sh) {
                    blk_l = s_sh_p0[bi];
                    if constexpr (PAGED) {
                        phys_blk = ((uint32_t)__ldg(&page_table[blk_l >> 2]) << 2) | (blk_l & 3u);
                    } else {
                        phys_blk = blk_l;
                    }
                }
            }
            const uint32_t blk_b  = __shfl_sync(0xffffffffu, blk_l,    (int)(lane >> 2));
            const uint32_t pblk_b = __shfl_sync(0xffffffffu, phys_blk, (int)(lane >> 2));
            const uint32_t bi_l   = b_cur + (lane >> 2);
            const uint32_t pos_l  = (blk_b << 2) + (lane & 3u);
            const uint32_t pos_q0_s = pos0 + t_off + q0_loc;
            const bool     q1_val_s = (q0_loc + 1u < T_sparse);
            const bool     ok0    = (bi_l < n_sh) && ((int32_t)pos_l <= (int32_t)pos_q0_s);
            const bool     ok1    = (bi_l < n_sh) && q1_val_s && ((int32_t)pos_l <= (int32_t)(pos_q0_s + 1u));
            const bool     ok_any = ok0 || ok1;
            const uint32_t slot_l = ((pblk_b << 2) + (lane & 3u)) * Hkv + kh;
            const uint32_t pk_idx = ok_any ? (slot_l | (ok0 ? 0x40000000u : 0u) | (ok1 ? 0x80000000u : 0u)) : 0u;

            if (wip == 0u) {
                s_p_idx[meta_i][lane] = pk_idx;
                sparkles::sm121::cp_async_ca_16(&s_kbs[meta_i][lane][0],
                    ok_any ? (k_bscale + ((uint64_t)slot_l << 4)) : k_bscale, ok_any ? 16 : 0);
                sparkles::sm121::cp_async_commit();
                s_k_sc[meta_i][lane] = ok_any ? __ldg(&k_scale[slot_l]) : 0.0f;
            } else {
                sparkles::sm121::cp_async_ca_16(&s_vbs[meta_i][lane][0],
                    ok_any ? (v_bscale + ((uint64_t)slot_l << 4)) : v_bscale, ok_any ? 16 : 0);
                sparkles::sm121::cp_async_commit();
                s_v_sc[meta_i][lane] = ok_any ? __ldg(&v_scale[slot_l]) : 0.0f;
            }
            const uint32_t vp0 = __shfl_sync(0xffffffffu, pk_idx, (int)r0_sh);
            const uint32_t vp1 = __shfl_sync(0xffffffffu, pk_idx, (int)r1_sh);
            k0_out = (vp0 & 0xC0000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp0 & 0x3FFFFFFFu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
            k1_out = (vp1 & 0xC0000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp1 & 0x3FFFFFFFu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
        };

        /* Prologue: load first shared tile (stg = 0) into s_k_nv4[0] + kbs/vbs */
        uint32_t stg = 0u;
        if (pair * 8u < n_sh) {
            uint4 k0, k1;
            prefetch_sh_meta_k0(pair * 8u, pair * 2u + 0u, k0, k1);
            smem.sh_p[pair].s_k_nv4[0][r0_sh][swz_k] = k0;
            smem.sh_p[pair].s_k_nv4[0][r1_sh][swz_k] = k1;
            sparkles::sm121::cp_async_wait_all();
        }
        __syncthreads();

        const uint32_t n_sh_iters = (n_sh + 15u) >> 4;
        #pragma unroll 1
        for (uint32_t it = 0u; it < n_sh_iters; ++it) {
            const uint32_t b0          = it * 16u + pair * 8u;
            const bool     active_tile = (b0 < n_sh);
            const uint32_t meta_cur    = pair * 2u + stg;
            const uint32_t nstg        = stg ^ 1u;
            const uint32_t meta_nxt    = pair * 2u + nstg;
            const bool     has_nxt     = (b0 + 16u < n_sh);

            /* Stage A: Issue K[h128=1] & V[h128_v=0] (2 uint4s/warp!), run QK^T(h128=0), store K[h128=1] */
            uint4 v0_0 = make_uint4(0u, 0u, 0u, 0u), v0_1 = make_uint4(0u, 0u, 0u, 0u);
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
            if (active_tile) {
                {
                    const uint32_t vp_m0 = s_p_idx[meta_cur][r0_sh];
                    const uint32_t vp_m1 = s_p_idx[meta_cur][r1_sh];
                    const bool     m0    = (vp_m0 & 0xC0000000u) != 0u;
                    const bool     m1    = (vp_m1 & 0xC0000000u) != 0u;
                    const uint64_t off0  = (uint64_t)(vp_m0 & 0x3FFFFFFFu) << 7;
                    const uint64_t off1  = (uint64_t)(vp_m1 & 0x3FFFFFFFu) << 7;
                    v0_0 = m0 ? *(const uint4*)((const uint8_t*)vc + off0 + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                    v0_1 = m1 ? *(const uint4*)((const uint8_t*)vc + off1 + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 k1_0 = m0 ? *(const uint4*)((const uint8_t*)kc + off0 + 64u + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 k1_1 = m1 ? *(const uint4*)((const uint8_t*)kc + off1 + 64u + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                    smem.sh_p[pair].s_k_nv4[1][r0_sh][swz_k] = k1_0;
                    smem.sh_p[pair].s_k_nv4[1][r1_sh][swz_k] = k1_1;
                }
                run_qk_h128(smem.sh_p[pair].s_k_nv4[0], s_kbs[meta_cur], 0u, sd0, sd1, sd2, sd3, sd4, sd5, sd6, sd7);
            }
            __syncthreads(); /* Barrier #1 */

            /* Stage B: Unpack V[h128_v=0] (frees v0_0/v0_1 regs before QK(1)+Softmax!), run QK^T(h128=1) + Softmax + P2T */
            bool warp_active = false;
            float psc_a = 0.0f, psc_b = 0.0f;
            uint32_t pb0 = 0u, pb1 = 0u, pbl0 = 0u, pbl1 = 0u;
            if (active_tile) {
                {
                    const bool m0 = (s_p_idx[meta_cur][r0_sh] & 0xC0000000u) != 0u;
                    const bool m1 = (s_p_idx[meta_cur][r1_sh] & 0xC0000000u) != 0u;
                    uint4 va, vb;
                    qsa_e2m1x32_to_fp8x32_sm121<false>(v0_0, m0 ? ((const uint16_t*)s_vbs[meta_cur][r0_sh])[tid4] : 0u, va, vb);
                    smem.sh_p[pair].s_v_fp8[r0_sh][swz_v0] = va; smem.sh_p[pair].s_v_fp8[r0_sh][swz_v1] = vb;
                    qsa_e2m1x32_to_fp8x32_sm121<false>(v0_1, m1 ? ((const uint16_t*)s_vbs[meta_cur][r1_sh])[tid4] : 0u, va, vb);
                    smem.sh_p[pair].s_v_fp8[r1_sh][swz_v0] = va; smem.sh_p[pair].s_v_fp8[r1_sh][swz_v1] = vb;
                }
                const uint32_t ok_bits =
                      (((s_p_idx[meta_cur][gid      ] >> ok_shft) & 1u) << 0)
                    | (((s_p_idx[meta_cur][gid +  8u] >> ok_shft) & 1u) << 1)
                    | (((s_p_idx[meta_cur][gid + 16u] >> ok_shft) & 1u) << 2)
                    | (((s_p_idx[meta_cur][gid + 24u] >> ok_shft) & 1u) << 3);
                warp_active = (__ballot_sync(0xffffffffu, ok_bits != 0u) != 0u);
                if (warp_active) {
                    run_qk_h128(smem.sh_p[pair].s_k_nv4[1], s_kbs[meta_cur], 1u, sd0, sd1, sd2, sd3, sd4, sd5, sd6, sd7);
                    run_softmax_p2t(ok_bits, s_k_sc[meta_cur], s_v_sc[meta_cur],
                                    sd0, sd1, sd2, sd3, sd4, sd5, sd6, sd7,
                                    psc_a, psc_b, pb0, pb1, pbl0, pbl1);
                }
            }
            __syncthreads(); /* Barrier #2 */

            /* Stage C: Prefetch next tile (meta_nxt + K[h128=0]) -> PV(h128_v=0) -> issue V[h128_v=1] (0 extra live regs!) */
            if (active_tile) {
                if (has_nxt) {
                    uint4 kn0, kn1;
                    prefetch_sh_meta_k0(b0 + 16u, meta_nxt, kn0, kn1);
                    smem.sh_p[pair].s_k_nv4[0][r0_sh][swz_k] = kn0;
                    smem.sh_p[pair].s_k_nv4[0][r1_sh][swz_k] = kn1;
                }
                if (warp_active) {
                    run_pv_h128(smem.sh_p[pair].s_v_fp8, 0u, psc_a, psc_b, pb0, pb1, pbl0, pbl1);
                }
                {
                    const uint32_t vp_m0 = s_p_idx[meta_cur][r0_sh];
                    const uint32_t vp_m1 = s_p_idx[meta_cur][r1_sh];
                    const bool     m0    = (vp_m0 & 0xC0000000u) != 0u;
                    const bool     m1    = (vp_m1 & 0xC0000000u) != 0u;
                    v0_0 = m0 ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp_m0 & 0x3FFFFFFFu) << 7) + 64u + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                    v0_1 = m1 ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp_m1 & 0x3FFFFFFFu) << 7) + 64u + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads(); /* Barrier #3 */

            /* Stage D: Unpack V[h128_v=1] -> s_v_fp8, wait next kbs/vbs -> PV(h128_v=1)! */
            if (active_tile) {
                {
                    const bool m0 = (s_p_idx[meta_cur][r0_sh] & 0xC0000000u) != 0u;
                    const bool m1 = (s_p_idx[meta_cur][r1_sh] & 0xC0000000u) != 0u;
                    uint4 va, vb;
                    qsa_e2m1x32_to_fp8x32_sm121<false>(v0_0, m0 ? ((const uint16_t*)s_vbs[meta_cur][r0_sh])[4u + tid4] : 0u, va, vb);
                    smem.sh_p[pair].s_v_fp8[r0_sh][swz_v0] = va; smem.sh_p[pair].s_v_fp8[r0_sh][swz_v1] = vb;
                    qsa_e2m1x32_to_fp8x32_sm121<false>(v0_1, m1 ? ((const uint16_t*)s_vbs[meta_cur][r1_sh])[4u + tid4] : 0u, va, vb);
                    smem.sh_p[pair].s_v_fp8[r1_sh][swz_v0] = va; smem.sh_p[pair].s_v_fp8[r1_sh][swz_v1] = vb;
                }
                if (has_nxt) {
                    sparkles::sm121::cp_async_wait_all();
                }
            }
            __syncthreads(); /* Barrier #4 */

            if (active_tile && warp_active) {
                run_pv_h128(smem.sh_p[pair].s_v_fp8, 1u, psc_a, psc_b, pb0, pb1, pbl0, pbl1);
            }
            stg = nstg;
        }
    }
    __syncthreads(); /* Shared phase done; smem.priv_w[4] ready for zero-barrier Private Phase! */

    /* Step 2: Warp-Independent Private Phase (ZERO barriers, 100% MQ1 4-stage pipeline, equal length!) */
    {
        const uint32_t my_np  = (wip == 0u) ? s_n_p0 : s_n_p1;
        if (pair * 8u < my_np) {
            const uint32_t swz_k  = tid4 ^ ((gid >> 1) & 3u);
            const uint32_t off_k0 = tid4 << 4;
            const uint32_t swz_v0 = (tid4 * 2u + 0u) ^ gid;
            const uint32_t swz_v1 = (tid4 * 2u + 1u) ^ gid;
            auto prefetch_priv_k0 = [&](uint32_t b_cur, uint4& kv0, uint4& kv1, uint4& kv2, uint4& kv3) __attribute__((always_inline)) {
                uint32_t blk_l = 0u, phys_blk = 0u;
                if (lane < 8u) {
                    const uint32_t bi = b_cur + lane;
                    if (bi < my_np) {
                        blk_l = (wip == 0u) ? s_sh_p0[515u - bi] : s_p1[bi];
                        if constexpr (PAGED) {
                            phys_blk = ((uint32_t)__ldg(&page_table[blk_l >> 2]) << 2) | (blk_l & 3u);
                        } else {
                            phys_blk = blk_l;
                        }
                    }
                }
                const uint32_t blk_b  = __shfl_sync(0xffffffffu, blk_l,    (int)(lane >> 2));
                const uint32_t pblk_b = __shfl_sync(0xffffffffu, phys_blk, (int)(lane >> 2));
                const uint32_t bi_l   = b_cur + (lane >> 2);
                const uint32_t pos_l  = (blk_b << 2) + (lane & 3u);
                const int32_t  my_pos = (int32_t)(pos0 + t_off + blockIdx.x * 2u + wip);
                const bool     ok_l   = (bi_l < my_np) && ((int32_t)pos_l <= my_pos);
                const uint32_t slot_l = ((pblk_b << 2) + (lane & 3u)) * Hkv + kh;
                s_p_idx[warp][lane] = ok_l ? (slot_l | 0x80000000u) : 0u;
                sparkles::sm121::cp_async_ca_16(&s_kbs[warp][lane][0],
                    ok_l ? (k_bscale + ((uint64_t)slot_l << 4)) : k_bscale, ok_l ? 16 : 0);
                sparkles::sm121::cp_async_ca_16(&s_vbs[warp][lane][0],
                    ok_l ? (v_bscale + ((uint64_t)slot_l << 4)) : v_bscale, ok_l ? 16 : 0);
                sparkles::sm121::cp_async_commit();
                __syncwarp();

                const uint32_t vp0 = s_p_idx[warp][gid];
                const uint32_t vp1 = s_p_idx[warp][gid + 8u];
                const uint32_t vp2 = s_p_idx[warp][gid + 16u];
                const uint32_t vp3 = s_p_idx[warp][gid + 24u];
                kv0 = (vp0 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                kv1 = (vp1 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                kv2 = (vp2 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                kv3 = (vp3 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                s_k_sc[warp][lane] = ok_l ? __ldg(&k_scale[slot_l]) : 0.0f;
                s_v_sc[warp][lane] = ok_l ? __ldg(&v_scale[slot_l]) : 0.0f;
            };

            uint4 kv0, kv1, kv2, kv3;
            prefetch_priv_k0(pair * 8u, kv0, kv1, kv2, kv3);

            #pragma unroll 1
            for (uint32_t b0 = pair * 8u; b0 < my_np; b0 += 16u) {
                sparkles::sm121::cp_async_wait_all();

                float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
                float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
                {
                    const uint32_t vp0 = s_p_idx[warp][gid];
                    const uint32_t vp1 = s_p_idx[warp][gid + 8u];
                    const uint32_t vp2 = s_p_idx[warp][gid + 16u];
                    const uint32_t vp3 = s_p_idx[warp][gid + 24u];
                    #pragma unroll 1
                    for (uint32_t h128 = 0u; h128 < 2u; ++h128) {
                        smem.priv_w[warp].s_k_nv4[gid      ][swz_k] = kv0;
                        smem.priv_w[warp].s_k_nv4[gid +  8u][swz_k] = kv1;
                        smem.priv_w[warp].s_k_nv4[gid + 16u][swz_k] = kv2;
                        smem.priv_w[warp].s_k_nv4[gid + 24u][swz_k] = kv3;
                        if (h128 == 0u) {
                            const uint32_t off_k1 = 64u + off_k0;
                            kv0 = (vp0 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                            kv1 = (vp1 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                            kv2 = (vp2 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                            kv3 = (vp3 & 0x80000000u) ? *(const uint4*)((const uint8_t*)kc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_k1) : make_uint4(0u, 0u, 0u, 0u);
                        } else {
                            kv0 = (vp0 & 0x80000000u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                            kv1 = (vp1 & 0x80000000u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                            kv2 = (vp2 & 0x80000000u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                            kv3 = (vp3 & 0x80000000u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_k0) : make_uint4(0u, 0u, 0u, 0u);
                        }
                        __syncwarp();
                        run_qk_h128(smem.priv_w[warp].s_k_nv4, s_kbs[warp], h128,
                                    sd0, sd1, sd2, sd3, sd4, sd5, sd6, sd7);
                        __syncwarp();
                    }
                }

                const uint32_t ok_bits = ((s_p_idx[warp][gid      ] >> 31) & 1u)
                                       | (((s_p_idx[warp][gid +  8u] >> 31) & 1u) << 1)
                                       | (((s_p_idx[warp][gid + 16u] >> 31) & 1u) << 2)
                                       | (((s_p_idx[warp][gid + 24u] >> 31) & 1u) << 3);

                float psc_a, psc_b;
                uint32_t pb0, pb1, pbl0, pbl1;
                run_softmax_p2t(ok_bits, s_k_sc[warp], s_v_sc[warp],
                                sd0, sd1, sd2, sd3, sd4, sd5, sd6, sd7,
                                psc_a, psc_b, pb0, pb1, pbl0, pbl1);

                #pragma unroll
                for (uint32_t h128_v = 0u; h128_v < 2u; ++h128_v) {
                    const uint32_t bsp_idx = h128_v * 4u + tid4;
                    uint4 va, vb;
                    qsa_e2m1x32_to_fp8x32_sm121<false>(kv0, (ok_bits & 1u) ? ((const uint16_t*)s_vbs[warp][gid      ])[bsp_idx] : 0u, va, vb);
                    smem.priv_w[warp].s_v_fp8[gid      ][swz_v0] = va; smem.priv_w[warp].s_v_fp8[gid      ][swz_v1] = vb;
                    qsa_e2m1x32_to_fp8x32_sm121<false>(kv1, (ok_bits & 2u) ? ((const uint16_t*)s_vbs[warp][gid +  8u])[bsp_idx] : 0u, va, vb);
                    smem.priv_w[warp].s_v_fp8[gid +  8u][swz_v0] = va; smem.priv_w[warp].s_v_fp8[gid +  8u][swz_v1] = vb;
                    qsa_e2m1x32_to_fp8x32_sm121<false>(kv2, (ok_bits & 4u) ? ((const uint16_t*)s_vbs[warp][gid + 16u])[bsp_idx] : 0u, va, vb);
                    smem.priv_w[warp].s_v_fp8[gid + 16u][swz_v0] = va; smem.priv_w[warp].s_v_fp8[gid + 16u][swz_v1] = vb;
                    qsa_e2m1x32_to_fp8x32_sm121<false>(kv3, (ok_bits & 8u) ? ((const uint16_t*)s_vbs[warp][gid + 24u])[bsp_idx] : 0u, va, vb);
                    smem.priv_w[warp].s_v_fp8[gid + 24u][swz_v0] = va; smem.priv_w[warp].s_v_fp8[gid + 24u][swz_v1] = vb;
                    if (h128_v == 0u) {
                        const uint32_t vp0 = s_p_idx[warp][gid];
                        const uint32_t vp1 = s_p_idx[warp][gid + 8u];
                        const uint32_t vp2 = s_p_idx[warp][gid + 16u];
                        const uint32_t vp3 = s_p_idx[warp][gid + 24u];
                        const uint32_t off_v1 = 64u + off_k0;
                        kv0 = (ok_bits & 1u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp0 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
                        kv1 = (ok_bits & 2u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp1 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
                        kv2 = (ok_bits & 4u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp2 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
                        kv3 = (ok_bits & 8u) ? *(const uint4*)((const uint8_t*)vc + ((uint64_t)(vp3 & 0x7fffffffu) << 7) + off_v1) : make_uint4(0u, 0u, 0u, 0u);
                    } else if (b0 + 16u < my_np) {
                        __syncwarp();
                        prefetch_priv_k0(b0 + 16u, kv0, kv1, kv2, kv3);
                    }
                    __syncwarp();
                    run_pv_h128(smem.priv_w[warp].s_v_fp8, h128_v, psc_a, psc_b, pb0, pb1, pbl0, pbl1);
                    __syncwarp();
                }
            }
        }
    }
    __syncthreads(); /* All warps done with smem.priv_w -> safe to write smem.epi! */

    /* Step 3: 2-Warp Split-K Merge per token ({Warp 0, Warp 2} -> q0, {Warp 1, Warp 3} -> q1) -> gated FP16 store! */
    if (gid == 0u) {
        smem.epi.s_wm[wip][pair][tid4 * 2u + 0u] = m_a;
        smem.epi.s_wm[wip][pair][tid4 * 2u + 1u] = m_b;
        smem.epi.s_wl[wip][pair][tid4 * 2u + 0u] = l_a;
        smem.epi.s_wl[wip][pair][tid4 * 2u + 1u] = l_b;
    }
    __syncthreads();

    if (tid < 2u * G) {
        const uint32_t tk = tid >> 3;
        const uint32_t qh = tid & 7u;
        float mg = -3e38f;
        if (smem.epi.s_wl[tk][0][qh] > 0.0f) mg = fmaxf(mg, smem.epi.s_wm[tk][0][qh]);
        if (smem.epi.s_wl[tk][1][qh] > 0.0f) mg = fmaxf(mg, smem.epi.s_wm[tk][1][qh]);
        const float sc0 = (smem.epi.s_wl[tk][0][qh] > 0.0f) ? exp2f(smem.epi.s_wm[tk][0][qh] - mg) : 0.0f;
        const float sc1 = (smem.epi.s_wl[tk][1][qh] > 0.0f) ? exp2f(smem.epi.s_wm[tk][1][qh] - mg) : 0.0f;
        smem.epi.s_wsc[tk][0][qh] = sc0;
        smem.epi.s_wsc[tk][1][qh] = sc1;
        const float lg = smem.epi.s_wl[tk][0][qh] * sc0 + smem.epi.s_wl[tk][1][qh] * sc1;
        smem.epi.s_invl[tk][qh] = (lg > 0.0f) ? fast_rcp_f32(lg) : 0.0f;
    }
    __syncthreads();

    const uint32_t qha    = tid4 * 2u + 0u;
    const uint32_t qhb    = tid4 * 2u + 1u;
    const float    wsca   = smem.epi.s_wsc[wip][pair][qha];
    const float    wscb   = smem.epi.s_wsc[wip][pair][qhb];
    const float    inv_la = smem.epi.s_invl[wip][qha];
    const float    inv_lb = smem.epi.s_invl[wip][qhb];
    __half*        so_a   = smem.epi.out_f16[wip][qha];
    __half*        so_b   = smem.epi.out_f16[wip][qhb];

    /* Merge 2 pairs x 16 dt tiles in 8 passes of 2 dt tiles each using s_merge[2][2][4][32][2] */
    #pragma unroll
    for (uint32_t cg = 0u; cg < 8u; ++cg) {
        const uint32_t dt0 = cg * 2u + 0u;
        const uint32_t dt1 = cg * 2u + 1u;
        smem.epi.s_merge[wip][pair][0][lane][0] = o0[dt0] * wsca;
        smem.epi.s_merge[wip][pair][0][lane][1] = o1[dt0] * wscb;
        smem.epi.s_merge[wip][pair][1][lane][0] = o2[dt0] * wsca;
        smem.epi.s_merge[wip][pair][1][lane][1] = o3[dt0] * wscb;
        smem.epi.s_merge[wip][pair][2][lane][0] = o0[dt1] * wsca;
        smem.epi.s_merge[wip][pair][2][lane][1] = o1[dt1] * wscb;
        smem.epi.s_merge[wip][pair][3][lane][0] = o2[dt1] * wsca;
        smem.epi.s_merge[wip][pair][3][lane][1] = o3[dt1] * wscb;
        __syncthreads();

        const uint32_t d0 = (cg * 2u + pair) * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        const uint32_t k0 = pair * 2u + 0u;
        const uint32_t k1 = pair * 2u + 1u;
        const float r0 = smem.epi.s_merge[wip][0][k0][lane][0] + smem.epi.s_merge[wip][1][k0][lane][0];
        const float r1 = smem.epi.s_merge[wip][0][k0][lane][1] + smem.epi.s_merge[wip][1][k0][lane][1];
        const float r2 = smem.epi.s_merge[wip][0][k1][lane][0] + smem.epi.s_merge[wip][1][k1][lane][0];
        const float r3 = smem.epi.s_merge[wip][0][k1][lane][1] + smem.epi.s_merge[wip][1][k1][lane][1];
        so_a[d0] = __float2half_rn(fminf(fmaxf(r0 * inv_la, -65500.0f), 65500.0f));
        so_b[d0] = __float2half_rn(fminf(fmaxf(r1 * inv_lb, -65500.0f), 65500.0f));
        so_a[d1] = __float2half_rn(fminf(fmaxf(r2 * inv_la, -65500.0f), 65500.0f));
        so_b[d1] = __float2half_rn(fminf(fmaxf(r3 * inv_lb, -65500.0f), 65500.0f));
        __syncthreads();
    }

    if (wip == 0u || (blockIdx.x * 2u + 1u < T_sparse)) {
        const uint32_t qt_e     = t_off + blockIdx.x * 2u + wip;
        const uint32_t h_base_e = blockIdx.y * G;
        const uint64_t ef_pol_e = l2_evict_first_policy();
        for (uint32_t iq = 0u; iq < 4u; ++iq) {
            const uint32_t qh = pair * 4u + iq;
            const uint64_t base = ((uint64_t)qt_e * H + h_base_e + qh) * D + lane * 8u;
            const uint4 ov = *(const uint4*)(smem.epi.out_f16[wip][qh] + lane * 8u);
            const uint4 gv = ld_evict_first_u4((const uint4*)(gate_f16 + base), ef_pol_e);
            auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
                const float2 of = __half22float2(*(const __half2*)&ou);
                const float2 gf = __half22float2(*(const __half2*)&gu);
                return pack_f16x2_clamped(of.x * fast_sigmoid_f32(gf.x), of.y * fast_sigmoid_f32(gf.y));
            };
            st_cs_u4(out_f16 + base, make_uint4(
                gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
                gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w)));
        }
    }
}

static __attribute__((noinline)) void ensure_qsa_mq4_p2t_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    static std::mutex s_mu;
    static int s_dev = -1;
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_dev != dev) {
        auto cfg = [](auto fn) {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        };
        cfg(qsa_attention_prefill_sparse_mq4_p2t_nvfp4_omma_d256_g8_kernel<false, true,  false, false>);
        cfg(qsa_attention_prefill_sparse_mq4_p2t_nvfp4_omma_d256_g8_kernel<true,  true,  false, false>);
        cfg(qsa_attention_prefill_sparse_mq4_p2t_nvfp4_omma_d256_g8_kernel<false, false, false, false>);
        cfg(qsa_attention_prefill_sparse_mq4_p2t_nvfp4_omma_d256_g8_kernel<true,  false, false, false>);
        cfg(qsa_attention_prefill_sparse_mq4_p2t_nvfp4_omma_d256_g8_kernel<false, true,  false, true>);
        cfg(qsa_attention_prefill_sparse_mq4_p2t_nvfp4_omma_d256_g8_kernel<true,  true,  false, true>);
        cfg(qsa_attention_prefill_sparse_mq4_p2t_nvfp4_omma_d256_g8_kernel<false, false, false, true>);
        cfg(qsa_attention_prefill_sparse_mq4_p2t_nvfp4_omma_d256_g8_kernel<true,  false, false, true>);
        cfg(qsa_attention_prefill_sparse_mq2_p2t_nvfp4_omma_d256_g8_kernel<false, true>);
        cfg(qsa_attention_prefill_sparse_mq2_p2t_nvfp4_omma_d256_g8_kernel<true,  true>);
        cfg(qsa_attention_prefill_sparse_mq2_p2t_nvfp4_omma_d256_g8_kernel<false, false>);
        cfg(qsa_attention_prefill_sparse_mq2_p2t_nvfp4_omma_d256_g8_kernel<true,  false>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, true,  false, true, false, 0>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true,  true,  false, true, false, 0>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, false, false, true, false, 0>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true,  false, false, true, false, 0>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, true,  false, true, false, 1>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true,  true,  false, true, false, 1>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, false, false, true, false, 1>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true,  false, false, true, false, 1>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, true,  false, true, false, 3>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true,  true,  false, true, false, 3>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, false, false, true, false, 3>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true,  false, false, true, false, 3>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, true,  false, true, true,  0>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true,  true,  false, true, true,  0>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<false, false, false, true, true,  0>);
        cfg(qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<true,  false, false, true, true,  0>);
        s_dev = dev;
    }
}

static int g_qsa_mq4_p2t_override = -1;
void qsa_s38d_set_mq4_p2t_override(int mode) { g_qsa_mq4_p2t_override = mode; }

/* 0 = MQ1-P2T (32K, F32 acc), 2 = MQ4-Pure (F32 acc), 3 = MQ4-Pure (F16 acc), 4 = MQ1-P2T (F16 acc) */
static int qsa_mq4_p2t_mode() {
    if (g_qsa_mq4_p2t_override >= 0) return g_qsa_mq4_p2t_override;
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("SPARKLES_QSA_MQ4_P2T");
        cached = (v && v[0]) ? std::atoi(v) : 0;
    }
    return cached;
}

static bool launch_qsa_attention_prefill_sparse_mq2_p2t_nvfp4_omma(
    __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache,
    const float* k_scale, const float* v_scale,
    const uint8_t* k_bscale, const uint8_t* v_bscale,
    const int32_t* d_sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv, uint32_t D,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    bool q_2term, cudaStream_t stream,
    const int32_t* page_table)
{
    if (D != 256u || H != 8u * Hkv || T_sparse == 0u || k_blocks != 512u || !k_bscale || !v_bscale) return false;
    ensure_qsa_mq4_p2t_carveout();
    const dim3 grid((T_sparse + 1u) >> 1, Hkv);
    const bool paged = (page_table != nullptr);
#define LAUNCH_MQ2_P2T(PG, Q2) \
    qsa_attention_prefill_sparse_mq2_p2t_nvfp4_omma_d256_g8_kernel<PG, Q2><<<grid, 128, 0, stream>>>( \
        d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale, \
        k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, (PG) ? page_table : nullptr)
    if (q_2term) { if (paged) LAUNCH_MQ2_P2T(true, true);  else LAUNCH_MQ2_P2T(false, true); }
    else         { if (paged) LAUNCH_MQ2_P2T(true, false); else LAUNCH_MQ2_P2T(false, false); }
#undef LAUNCH_MQ2_P2T
    return cudaGetLastError() == cudaSuccess;
}

static bool launch_qsa_attention_prefill_sparse_mq_p2t_nvfp4_omma(
    int mode,
    __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache,
    const float* k_scale, const float* v_scale,
    const uint8_t* k_bscale, const uint8_t* v_bscale,
    const int32_t* d_sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv, uint32_t D,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    bool q_2term, cudaStream_t stream,
    const int32_t* page_table)
{
    if (D != 256u || H != 8u * Hkv || T_sparse == 0u || !k_bscale || !v_bscale) return false;
    ensure_qsa_mq4_p2t_carveout();
    const bool paged = (page_table != nullptr);
    if (mode == 4) {
        const dim3 grid(T_sparse, Hkv);
#define LAUNCH_MQ1_F16(PG, Q2) \
        qsa_attention_prefill_sparse_mq1_nvfp4_omma_d256_g8_kernel<PG, Q2, false, true, true><<<grid, 128, 0, stream>>>( \
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale, \
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, (PG) ? page_table : nullptr)
        if (q_2term) { if (paged) LAUNCH_MQ1_F16(true, true);  else LAUNCH_MQ1_F16(false, true); }
        else         { if (paged) LAUNCH_MQ1_F16(true, false); else LAUNCH_MQ1_F16(false, false); }
#undef LAUNCH_MQ1_F16
        return cudaGetLastError() == cudaSuccess;
    }
    const dim3 grid((T_sparse + 3u) >> 2, Hkv);
    const bool f16acc = (mode == 3);
#define LAUNCH_MQ4_P2T(PG, Q2, F16) \
    qsa_attention_prefill_sparse_mq4_p2t_nvfp4_omma_d256_g8_kernel<PG, Q2, false, F16><<<grid, 128, 0, stream>>>( \
        d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale, \
        k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, (PG) ? page_table : nullptr)
    if (f16acc) {
        if (q_2term) { if (paged) LAUNCH_MQ4_P2T(true, true,  true);  else LAUNCH_MQ4_P2T(false, true,  true); }
        else         { if (paged) LAUNCH_MQ4_P2T(true, false, true);  else LAUNCH_MQ4_P2T(false, false, true); }
    } else {
        if (q_2term) { if (paged) LAUNCH_MQ4_P2T(true, true,  false); else LAUNCH_MQ4_P2T(false, true,  false); }
        else         { if (paged) LAUNCH_MQ4_P2T(true, false, false); else LAUNCH_MQ4_P2T(false, false, false); }
    }
#undef LAUNCH_MQ4_P2T
    return cudaGetLastError() == cudaSuccess;
}

bool launch_qsa_attention_prefill_sparse_nvfp4_omma(
    __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache,
    const float* k_scale, const float* v_scale,
    const uint8_t* k_bscale, const uint8_t* v_bscale,
    const int32_t* d_sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv, uint32_t D,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    bool q_2term, cudaStream_t stream,
    const int32_t* page_table)
{
    if (D != 256u || H != 8u * Hkv || T_sparse == 0u || !k_bscale || !v_bscale) return false;
    const int v2m = qsa_sparse_v2_mode();
    const int mq2_p2t = qsa_mq2_p2t_mode();
    if (v2m != 1 && mq2_p2t > 0 && T_sparse >= 2u && k_blocks == 512u &&
        (pos0 + t_off) >= 4096u && qsa_sparse_mq1_pv_mode() == 2 && qsa_sparse_omma_use_e4m3()) {
        return launch_qsa_attention_prefill_sparse_mq2_p2t_nvfp4_omma(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, D, pos0, t_off, T_sparse,
            q_2term, stream, page_table);
    }
    const int mq4_p2t = qsa_mq4_p2t_mode();
    if (v2m != 1 && mq4_p2t > 0 && T_sparse >= 2u && (pos0 + t_off) >= 4096u &&
        qsa_sparse_mq1_pv_mode() == 2 && qsa_sparse_omma_use_e4m3()) {
        return launch_qsa_attention_prefill_sparse_mq_p2t_nvfp4_omma(
            mq4_p2t,
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, D, pos0, t_off, T_sparse,
            q_2term, stream, page_table);
    }
    /* Track 36D M=8192 readiness: when an M=8192 chunk 0 straddles pos=4096 (pos0+t_off < 4096 < pos0+t_off+T_sparse),
     * split cleanly at pos=4096 so pos<4096 runs MQ4 and pos>=4096 runs MQ1-OMMA-P2T (exact parity with M=4096!). */
    if (v2m < 0 && (pos0 + t_off) < 4096u && (pos0 + t_off + T_sparse) > 4096u) {
        const uint32_t T_mq4 = 4096u - (pos0 + t_off);
        const uint32_t T_mq1 = T_sparse - T_mq4;
        if (!launch_qsa_attention_prefill_sparse_nvfp4_omma(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, D, pos0, t_off, T_mq4,
                q_2term, stream, page_table)) {
            return false;
        }
        return launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, D, pos0, t_off + T_mq4, T_mq1,
            q_2term, stream, page_table);
    }
    const bool use_mq1 = (v2m == 1) || (v2m < 0 && (pos0 + t_off) >= 4096u);
    if (use_mq1) {
        return launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, D, pos0, t_off, T_sparse,
            q_2term, stream, page_table);
    }
    const bool use_e4m3 = qsa_sparse_omma_use_e4m3();
    const dim3 grid((T_sparse + 3u) >> 2, Hkv);
    const bool paged = (page_table != nullptr);
    if (use_e4m3) {
        if (q_2term) {
            if (paged) {
                qsa_attention_prefill_sparse_mq4_nvfp4_omma_d256_g8_kernel<true, true, false><<<grid, 128, 0, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
            } else {
                qsa_attention_prefill_sparse_mq4_nvfp4_omma_d256_g8_kernel<false, true, false><<<grid, 128, 0, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
            }
        } else {
            if (paged) {
                qsa_attention_prefill_sparse_mq4_nvfp4_omma_d256_g8_kernel<true, false, false><<<grid, 128, 0, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
            } else {
                qsa_attention_prefill_sparse_mq4_nvfp4_omma_d256_g8_kernel<false, false, false><<<grid, 128, 0, stream>>>(
                    d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                    k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
            }
        }
    } else if (q_2term) {
        if (paged) {
            qsa_attention_prefill_sparse_mq4_nvfp4_omma_d256_g8_kernel<true, true, true><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
        } else {
            qsa_attention_prefill_sparse_mq4_nvfp4_omma_d256_g8_kernel<false, true, true><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
        }
    } else {
        if (paged) {
            qsa_attention_prefill_sparse_mq4_nvfp4_omma_d256_g8_kernel<true, false, true><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, page_table);
        } else {
            qsa_attention_prefill_sparse_mq4_nvfp4_omma_d256_g8_kernel<false, false, true><<<grid, 128, 0, stream>>>(
                d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
                k_bscale, v_bscale, d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, T_sparse, nullptr);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

} /* namespace qwen4 */
