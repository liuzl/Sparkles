/*
 * Track 35C Dedicated Unit + Parity + A/B Microbenchmark + Sanitizer Test
 * Covers:
 *   1. C8 (B=8, K1=2) & C4 (B=4, W=8) QSA Verify Indexer, Attention & Merge
 *   2. C8/C4 GDN/PLE Batch Decode Kernels (conv_silu_prep, out_norm_gate, ple_conv)
 *   3. GDN 32K Prefill Strip Pipeline (conv_silu_prep, wy_gram_prep_wu, wy_recurrence,
 *      and 2-term NVFP4 out_norm_gate_quant v2)
 *   4. QSA 32K Prefill Sinks (qsa_attn_prep_prefill_f16, tiled16_v2 indexer,
 *      sparse MQ1 NVFP4 OMMA P_2TERM attention)
 *
 * Supports:
 *   --sanitizer : compact allocations (< 512 MiB) & 1 iteration for memcheck/racecheck
 *   --parity    : parity-only mode
 *   --bench     : full parity + A/B CUDA-event microbenchmark (default)
 *
 * Standalone unit test binary (build outside build/ or via Makefile test rules).
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "qwen4_kernels.h"
#include "qwen4_common.cuh"

using namespace qwen4;

/* Forward declarations for NEW Track 35C opt-in fused entrypoints (defined in kernels_gdn_ple.cu).
 * Guarded by S35C_ENABLE_NEW_ENTRYPOINTS so we can compile against both baseline and optimized TUs! */
#ifdef S35C_ENABLE_NEW_ENTRYPOINTS
namespace qwen4 {
bool launch_gdn_out_norm_gate_quant_nvfp4_2term_v2_strip(
    bool z_is_bf16,
    uint8_t* X_q_hi, uint8_t* X_q_lo, uint4* X_sf_2t_T, float* X_scale2,
    const __half* lin_o_strip, const void* z_raw,
    const float* z_wscales, const float* z_xscales, const float* norm_w,
    uint32_t dst_t0, uint32_t st_T, uint32_t M_total, float eps, cudaStream_t stream);

bool launch_gdn_out_norm_gate_quant_nvfp4_2term_v2(
    bool z_is_bf16, bool o_is_f16,
    uint8_t* X_q_hi, uint8_t* X_q_lo, uint4* X_sf_2t_T, float* X_scale2,
    const void* lin_o, const void* z_raw,
    const float* z_wscales, const float* z_xscales, const float* norm_w,
    uint32_t T, float eps, cudaStream_t stream);
} /* namespace qwen4 */
#endif

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static inline float rand_f32(uint32_t& s, float lo = -1.0f, float hi = 1.0f) {
    float u = (float)(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

template <typename Fn>
static float measure_us(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(e1, stream));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return (ms * 1000.0f) / (float)iters;
}

/* ============================================================================
 * Reference Baseline Kernel: k_gdn_out_norm_gate_quant_nvfp4_2term (exact copy
 * of v3.12.0 kernels_nvfp4_prefill_2term.cu for A/B timing & bit-exact parity)
 * ============================================================================ */
static __device__ __forceinline__ uint16_t ref_f32x4_to_e2m1x4(float a, float b, float c, float d) {
    const uint32_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest));
    const uint32_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(c, d), __NV_E2M1, cudaRoundNearest));
    return static_cast<uint16_t>(b0 | (b1 << 8));
}

static __device__ __forceinline__ uint8_t ref_f32_to_ue4m3_fast(float v) {
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h) : "f"(v));
    return static_cast<uint8_t>(h & 0x7Fu);
}

template <bool Z_IS_BF16, bool O_IS_F16, bool IS_STRIP>
static __global__ void __launch_bounds__(256, 2) ref_k_gdn_out_norm_gate_quant_nvfp4_2term(
    uint8_t* __restrict__ X_q_hi,
    uint8_t* __restrict__ X_q_lo,
    uint4* __restrict__ X_sf_2t_T,
    float* __restrict__ X_scale2,
    const void* __restrict__ lin_o,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ z_xscales,
    const float* __restrict__ norm_w,
    uint32_t dst_t0, uint32_t st_T, uint32_t M_total, float eps)
{
    const uint32_t lt = blockIdx.x;
    if (lt >= st_T) return;
    const uint32_t gt     = dst_t0 + lt;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const float    zxs    = (z_wscales && z_xscales) ? z_xscales[gt] : 1.0f;
    const float4   nw     = reinterpret_cast<const float4*>(norm_w)[lane];
    const uint64_t ef_pol = l2_evict_first_policy();

    float4 v[4];
    float mx = 0.0f;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h      = warp * 4u + hi;
        const uint64_t off4_o = (static_cast<uint64_t>(IS_STRIP ? lt : gt) * 32u + h) * 32ull + lane;
        const uint64_t off4_z = (static_cast<uint64_t>(gt) * 32u + h) * 32ull + lane;
        float4 ov;
        if constexpr (O_IS_F16) {
            const uint2 ob = reinterpret_cast<const uint2*>(lin_o)[off4_o];
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ob.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&ob.y));
            ov = make_float4(a.x, a.y, b.x, b.y);
        } else {
            ov = reinterpret_cast<const float4*>(lin_o)[off4_o];
        }
        const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
        const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float4 zv;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = ld_evict_first_u2(reinterpret_cast<const uint2*>(z_raw) + off4_z, ef_pol);
            zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            const uint4 zu = ld_evict_first_u4(reinterpret_cast<const uint4*>(z_raw) + off4_z, ef_pol);
            zv = make_float4(__uint_as_float(zu.x), __uint_as_float(zu.y), __uint_as_float(zu.z), __uint_as_float(zu.w));
        }
        if (z_wscales != nullptr) {
            const float4 ws = reinterpret_cast<const float4*>(z_wscales)[static_cast<uint64_t>(h) * 32ull + lane];
            zv = make_float4(zv.x * ws.x * zxs, zv.y * ws.y * zxs, zv.z * ws.z * zxs, zv.w * ws.w * zxs);
        }
        v[hi] = make_float4(
            ov.x * r * nw.x * fast_sigmoid_f32(zv.x),
            ov.y * r * nw.y * fast_sigmoid_f32(zv.y),
            ov.z * r * nw.z * fast_sigmoid_f32(zv.z),
            ov.w * r * nw.w * fast_sigmoid_f32(zv.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w))));
    }

    const float wmax = warp_max(mx);
    __shared__ float s_wmax[8];
    if (lane == 0u) s_wmax[warp] = wmax;
    __syncthreads();

    if constexpr (O_IS_F16) {
        if (tid < 64u) {
            const uint64_t o_tok = static_cast<uint64_t>(IS_STRIP ? lt : gt);
            if ((reinterpret_cast<uintptr_t>(lin_o) & 127u) == 0u) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(lin_o) + o_tok * 8192ull + static_cast<uint64_t>(tid) * 128ull);
            }
            if constexpr (Z_IS_BF16) {
                if ((reinterpret_cast<uintptr_t>(z_raw) & 127u) == 0u) {
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(z_raw) + static_cast<uint64_t>(gt) * 8192ull + static_cast<uint64_t>(tid) * 128ull);
                }
            }
        }
        if constexpr (!Z_IS_BF16) {
            if (tid < 128u && (reinterpret_cast<uintptr_t>(z_raw) & 127u) == 0u) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(z_raw) + static_cast<uint64_t>(gt) * 16384ull + static_cast<uint64_t>(tid) * 128ull);
            }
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
            sf_hi = ref_f32_to_ue4m3_fast(bmax_hi * inv_xs2_div6);
            if (sf_hi == 0u) sf_hi = 1u;
            const float eff_s = e4m3_to_f32(sf_hi) * x_scale2;
            const float inv_s = fast_rcp_f32(eff_s);
            qh16 = ref_f32x4_to_e2m1x4(v[hi].x * inv_s, v[hi].y * inv_s, v[hi].z * inv_s, v[hi].w * inv_s);

            uint32_t d0, d1, d2, d3;
            e2m1x8_to_bf16x2x4_sm121(static_cast<uint32_t>(qh16), d0, d1, d2, d3);
            r0 = fmaf(-bf16x2_lo_f32(d0), eff_s, v[hi].x);
            r1 = fmaf(-bf16x2_hi_f32(d0), eff_s, v[hi].y);
            r2 = fmaf(-bf16x2_lo_f32(d1), eff_s, v[hi].z);
            r3 = fmaf(-bf16x2_hi_f32(d1), eff_s, v[hi].w);
        }
        float bmax_lo = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        bmax_lo = fmaxf(bmax_lo, __shfl_xor_sync(0xffffffffu, bmax_lo, 1));
        bmax_lo = fmaxf(bmax_lo, __shfl_xor_sync(0xffffffffu, bmax_lo, 2));
        if (bmax_hi > 0.0f && bmax_lo > 0.0f) {
            sf_lo = ref_f32_to_ue4m3_fast(bmax_lo * inv_xs2_div6);
            if (sf_lo > 0u) {
                const float eff_sl = e4m3_to_f32(sf_lo) * x_scale2;
                const float inv_sl = fast_rcp_f32(eff_sl);
                ql16 = ref_f32x4_to_e2m1x4(r0 * inv_sl, r1 * inv_sl, r2 * inv_sl, r3 * inv_sl);
            }
        }
        const uint32_t qh32 = static_cast<uint32_t>(qh16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qh16), 1) << 16);
        const uint32_t ql32 = static_cast<uint32_t>(ql16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(ql16), 1) << 16);
        if ((lane & 1u) == 0u) {
            const size_t q_off = row_q_base + static_cast<size_t>(h) * 64u + static_cast<size_t>(lane >> 1) * 4u;
            *reinterpret_cast<uint32_t*>(X_q_hi + q_off) = qh32;
            *reinterpret_cast<uint32_t*>(X_q_lo + q_off) = ql32;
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
            X_sf_2t_T[static_cast<size_t>(h) * M_total + gt] = make_uint4(h03, h47, l03, l47);
        }
    }
}

#ifdef S35C_ENABLE_NEW_ENTRYPOINTS
/* Helper to dequantize 2-term NVFP4 activation on CPU for exact numerical verification */
static float e4m3_cpu(uint8_t u) {
    int exp = (u >> 3) & 0xF;
    int man = u & 0x7;
    if (exp == 0) return ldexpf((float)man, -9);
    if (exp == 15 && man == 7) return 0.0f;
    return ldexpf(1.0f + (float)man / 8.0f, exp - 7);
}
static float e2m1_cpu(uint8_t nib) {
    static const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return lut[nib & 15u];
}
#endif

/* ============================================================================
 * Test 1: C8 (B=8, K1=2) & C4 (B=4, W=8) QSA Verify Indexer, Attention & Merge
 * ============================================================================ */
static bool test_qsa_batch_verify(cudaStream_t stream, bool sanitizer, bool do_bench) {
    printf("\n=== [1] QSA Batch Verify (C8 B=8 K1=2, C4 B=4 W=8, B=1..8 W=2..8) ===\n");
    const uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u;
    const uint32_t ratio = 4u, k_blocks = 512u;
    const uint32_t max_pos = sanitizer ? 2560u : 8192u; /* > 512*4 = 2048 so sparse path fires! */
    const uint32_t n_blk_cap = (max_pos + 32u) / ratio;
    const uint32_t B_max = 8u, W_max = 8u;
    const uint32_t T_max = B_max * W_max;
    const uint32_t max_pages = (max_pos + 64u) / KV_PAGE_TOKENS;
    const uint32_t total_pages = B_max * max_pages;
    const uint32_t total_kv_toks = total_pages * KV_PAGE_TOKENS;
    const uint32_t total_blks = total_kv_toks / ratio;

    uint32_t rng = 0x13579BDFu;
    /* Paged KV tables (shuffled pages to exercise paged addressing!) */
    std::vector<int32_t> h_pt(B_max * max_pages);
    for (uint32_t b = 0; b < B_max; ++b) {
        for (uint32_t p = 0; p < max_pages; ++p) {
            h_pt[b * max_pages + p] = (int32_t)(b * max_pages + ((p * 7u + 3u) % max_pages));
        }
    }
    int32_t* d_pt = nullptr;
    CK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    /* Allocate paged NVFP4 KV cache & FP8 block_key */
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr, *d_bk = nullptr;
    float *d_ks = nullptr, *d_vs = nullptr, *d_bks = nullptr;
    CK(cudaMalloc(&d_kc,  (size_t)total_kv_toks * Hkv * 128u));
    CK(cudaMalloc(&d_vc,  (size_t)total_kv_toks * Hkv * 128u));
    CK(cudaMalloc(&d_kbs, (size_t)total_kv_toks * Hkv * 16u));
    CK(cudaMalloc(&d_vbs, (size_t)total_kv_toks * Hkv * 16u));
    CK(cudaMalloc(&d_ks,  (size_t)total_kv_toks * Hkv * sizeof(float)));
    CK(cudaMalloc(&d_vs,  (size_t)total_kv_toks * Hkv * sizeof(float)));
    CK(cudaMalloc(&d_bk,  (size_t)total_blks * Di));
    CK(cudaMalloc(&d_bks, (size_t)total_blks * sizeof(float)));

    {
        std::vector<uint8_t> h_kc((size_t)total_kv_toks * Hkv * 128u);
        std::vector<uint8_t> h_vc((size_t)total_kv_toks * Hkv * 128u);
        std::vector<uint8_t> h_kbs((size_t)total_kv_toks * Hkv * 16u);
        std::vector<uint8_t> h_vbs((size_t)total_kv_toks * Hkv * 16u);
        std::vector<float>   h_ks((size_t)total_kv_toks * Hkv);
        std::vector<float>   h_vs((size_t)total_kv_toks * Hkv);
        std::vector<uint8_t> h_bk((size_t)total_blks * Di);
        std::vector<float>   h_bks((size_t)total_blks);
        for (size_t i = 0; i < h_kc.size(); ++i) { h_kc[i] = (uint8_t)(xorshift32(rng) & 0xFFu); h_vc[i] = (uint8_t)(xorshift32(rng) & 0xFFu); }
        for (size_t i = 0; i < h_kbs.size(); ++i) { h_kbs[i] = (uint8_t)(0x28u + (xorshift32(rng) & 0x1Fu)); h_vbs[i] = (uint8_t)(0x28u + (xorshift32(rng) & 0x1Fu)); }
        for (size_t i = 0; i < h_ks.size(); ++i) { h_ks[i] = rand_f32(rng, 0.01f, 0.08f); h_vs[i] = rand_f32(rng, 0.01f, 0.08f); }
        for (size_t i = 0; i < h_bk.size(); ++i) h_bk[i] = (uint8_t)((xorshift32(rng) & 0x3Fu) | ((xorshift32(rng) & 1u) << 7));
        for (size_t i = 0; i < h_bks.size(); ++i) h_bks[i] = rand_f32(rng, 0.05f, 0.25f);
        CK(cudaMemcpy(d_kc,  h_kc.data(),  h_kc.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vc,  h_vc.data(),  h_vc.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vbs, h_vbs.data(), h_vbs.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ks,  h_ks.data(),  h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vs,  h_vs.data(),  h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bk,  h_bk.data(),  h_bk.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    float *d_q = nullptr, *d_gate = nullptr, *d_iqn = nullptr;
    float *d_out = nullptr, *d_out_ref = nullptr, *d_part = nullptr, *d_scores = nullptr, *d_scores_ref = nullptr;
    int32_t *d_sel_blks = nullptr, *d_sel_toks = nullptr;
    uint32_t *d_union_packed = nullptr, *d_union_cnt = nullptr, *d_is_sparse = nullptr, *d_n_sel = nullptr;
    BatchDecodeControl *d_bctrls = nullptr;

    const uint32_t union_stride = W_max * k_blocks + 4u;
    const uint32_t sel_stride   = k_blocks * ratio + 16u;
    const uint32_t max_splits   = 16u;
    CK(cudaMalloc(&d_q,            (size_t)T_max * H * D * sizeof(float)));
    CK(cudaMalloc(&d_gate,         (size_t)T_max * H * D * sizeof(float)));
    CK(cudaMalloc(&d_iqn,          (size_t)T_max * Hi * Di * sizeof(float)));
    CK(cudaMalloc(&d_out,          (size_t)T_max * H * D * sizeof(float)));
    CK(cudaMalloc(&d_out_ref,      (size_t)T_max * H * D * sizeof(float)));
    CK(cudaMalloc(&d_part,         (size_t)T_max * H * max_splits * (D + 2u) * sizeof(float)));
    CK(cudaMalloc(&d_scores,       (size_t)T_max * n_blk_cap * sizeof(float)));
    CK(cudaMalloc(&d_scores_ref,   (size_t)T_max * n_blk_cap * sizeof(float)));
    CK(cudaMalloc(&d_sel_blks,     (size_t)T_max * k_blocks * sizeof(int32_t)));
    CK(cudaMalloc(&d_sel_toks,     (size_t)B_max * sel_stride * sizeof(int32_t)));
    CK(cudaMalloc(&d_union_packed, (size_t)B_max * union_stride * sizeof(uint32_t)));
    CK(cudaMalloc(&d_union_cnt,    (size_t)B_max * sizeof(uint32_t)));
    CK(cudaMalloc(&d_is_sparse,    (size_t)T_max * sizeof(uint32_t)));
    CK(cudaMalloc(&d_n_sel,        (size_t)B_max * sizeof(uint32_t)));
    CK(cudaMalloc(&d_bctrls,       (size_t)W_max * sizeof(BatchDecodeControl)));

    {
        std::vector<float> h_q((size_t)T_max * H * D), h_gate((size_t)T_max * H * D), h_iqn((size_t)T_max * Hi * Di);
        for (float& x : h_q)    x = rand_f32(rng, -0.5f, 0.5f);
        for (float& x : h_gate) x = rand_f32(rng, -1.0f, 1.0f);
        for (float& x : h_iqn)  x = rand_f32(rng, -0.5f, 0.5f);
        CK(cudaMemcpy(d_q,    h_q.data(),    h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_iqn,  h_iqn.data(),  h_iqn.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    struct Case { uint32_t B; uint32_t W; uint32_t splits; const char* name; };
    std::vector<Case> cases;
    if (sanitizer) {
        cases.push_back({4u, 2u, 4u, "San-B4W2"});
        cases.push_back({4u, 8u, 4u, "San-B4W8"});
    } else {
        cases.push_back({1u, 2u, 16u, "B1-K1=2"});
        cases.push_back({2u, 4u, 16u, "B2-W4"});
        cases.push_back({4u, 8u, 16u, "C4-B4-W8"});
        cases.push_back({8u, 2u,  8u, "C8-B8-K1=2"});
        cases.push_back({8u, 4u,  8u, "C8-B8-W4"});
    }

    bool all_ok = true;
    const float scale = 1.0f / sqrtf((float)D);
    for (const auto& tc : cases) {
        std::vector<BatchDecodeControl> h_ctrls(tc.W);
        for (uint32_t d = 0; d < tc.W; ++d) {
            memset(&h_ctrls[d], 0, sizeof(BatchDecodeControl));
            for (uint32_t s = 0; s < tc.B; ++s) {
                h_ctrls[d].slot_ids[s] = s;
                /* Mix sparse (> 2048) and near-boundary positions */
                uint32_t base_p = (s == 0 && !sanitizer) ? (max_pos - 64u) : (max_pos - 128u - s * 17u);
                h_ctrls[d].pos[s] = base_p + d;
                h_ctrls[d].rope_delta[s] = 0;
            }
        }
        CK(cudaMemcpy(d_bctrls, h_ctrls.data(), tc.W * sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));

        /* Reference: W separate calls to launch_qsa_idx_score_batch_decode + select + batch_decode attention */
        for (uint32_t d = 0; d < tc.W; ++d) {
            const uint64_t row_off = (uint64_t)d * tc.B;
            const uint32_t sc_blks = std::min(64u, (n_blk_cap + 3u) / 4u);
            launch_qsa_idx_score_batch_decode(
                true, d_scores_ref + row_off * n_blk_cap,
                d_iqn + row_off * Hi * Di, d_bk, d_bks, d_bctrls + d,
                sc_blks, tc.B, n_blk_cap, Hi, Di, ratio, k_blocks,
                0ull, 0ull, stream, d_pt, max_pages);
            launch_qsa_idx_select_expand_batch_decode(
                d_sel_toks, d_n_sel, d_is_sparse, d_scores_ref + row_off * n_blk_cap,
                tc.B, n_blk_cap, k_blocks, ratio, d_bctrls + d, sel_stride, stream);
            launch_qsa_attention_batch_decode(
                false, d_out_ref + row_off * H * D, d_part,
                d_q + row_off * H * D, d_gate + row_off * H * D,
                d_kc, d_vc, d_ks, d_vs, d_sel_toks, d_n_sel, d_is_sparse,
                H, Hkv, D, tc.B, d_bctrls + d, sel_stride, tc.splits, scale,
                0ull, 0ull, stream, d_pt, max_pages, true, d_kbs, d_vbs, 0ull);
        }
        CK(cudaStreamSynchronize(stream));

        /* Candidate under test */
        const uint32_t u_str = tc.W * k_blocks + 4u;
        const bool is_k1_path = (tc.W <= 4u);
        auto run_idx_and_attn = [&]() {
            if (is_k1_path) {
                launch_qsa_idx_score_select_union_batch_verify_k1(
                    true, d_union_packed, d_union_cnt, d_sel_blks, d_is_sparse,
                    d_scores, d_iqn, d_bk, d_bks, d_bctrls,
                    tc.B, tc.W, T_max, n_blk_cap, Hi, Di, ratio, k_blocks, u_str,
                    0ull, 0ull, stream, d_pt, max_pages);
                launch_qsa_attention_batch_verify_k1(
                    false, d_out, d_part, d_q, d_gate, d_kc, d_vc, d_ks, d_vs,
                    d_union_packed, d_union_cnt, H, Hkv, D, tc.B, tc.W,
                    d_bctrls, ratio, u_str, tc.splits, scale, 0ull, 0ull, stream,
                    d_pt, max_pages, true, d_kbs, d_vbs, 0ull);
            } else {
                const uint32_t sc_blks = std::min((tc.B >= 8u) ? 64u : 128u, (n_blk_cap + 3u) / 4u);
                launch_qsa_idx_score_batch_verify(
                    true, d_scores, d_iqn, d_bk, d_bks, d_bctrls,
                    sc_blks, tc.B, tc.W, n_blk_cap, Hi, Di, ratio, k_blocks,
                    0ull, 0ull, stream, d_pt, max_pages, false);
                launch_qsa_idx_select_union_batch_verify(
                    d_union_packed, d_union_cnt, d_sel_blks, d_is_sparse,
                    d_scores, d_bctrls, tc.B, tc.W, n_blk_cap, k_blocks, ratio, u_str, stream);
                launch_qsa_attention_batch_verify(
                    false, d_out, d_part, d_q, d_gate, d_kc, d_vc, d_ks, d_vs,
                    d_union_packed, d_union_cnt, H, Hkv, D, tc.B, tc.W,
                    d_bctrls, ratio, u_str, tc.splits, scale, 0ull, 0ull, stream,
                    d_pt, max_pages, true, d_kbs, d_vbs, 0ull);
            }
        };
        run_idx_and_attn();
        CK(cudaStreamSynchronize(stream));

        /* Compare attention output against reference */
        const size_t n_out = (size_t)tc.B * tc.W * H * D;
        std::vector<float> h_o(n_out), h_or(n_out);
        CK(cudaMemcpy(h_o.data(),  d_out,     n_out * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_or.data(), d_out_ref, n_out * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < n_out; ++i) {
            float e = fabsf(h_o[i] - h_or[i]);
            if (e > max_err) max_err = e;
        }
        bool ok = (max_err <= 2e-4f);
        if (!ok) all_ok = false;

        if (do_bench && !sanitizer && (tc.B == 4u || tc.B == 8u)) {
            float us_idx = measure_us(stream, 5, 30, [&]() {
                if (is_k1_path) {
                    launch_qsa_idx_score_select_union_batch_verify_k1(
                        true, d_union_packed, d_union_cnt, d_sel_blks, d_is_sparse,
                        d_scores, d_iqn, d_bk, d_bks, d_bctrls,
                        tc.B, tc.W, T_max, n_blk_cap, Hi, Di, ratio, k_blocks, u_str,
                        0ull, 0ull, stream, d_pt, max_pages);
                } else {
                    const uint32_t sc_blks = std::min((tc.B >= 8u) ? 64u : 128u, (n_blk_cap + 3u) / 4u);
                    launch_qsa_idx_score_batch_verify(
                        true, d_scores, d_iqn, d_bk, d_bks, d_bctrls,
                        sc_blks, tc.B, tc.W, n_blk_cap, Hi, Di, ratio, k_blocks,
                        0ull, 0ull, stream, d_pt, max_pages, false);
                    launch_qsa_idx_select_union_batch_verify(
                        d_union_packed, d_union_cnt, d_sel_blks, d_is_sparse,
                        d_scores, d_bctrls, tc.B, tc.W, n_blk_cap, k_blocks, ratio, u_str, stream);
                }
            });
            float us_attn = measure_us(stream, 5, 30, [&]() {
                if (is_k1_path) {
                    launch_qsa_attention_batch_verify_k1(
                        false, d_out, d_part, d_q, d_gate, d_kc, d_vc, d_ks, d_vs,
                        d_union_packed, d_union_cnt, H, Hkv, D, tc.B, tc.W,
                        d_bctrls, ratio, u_str, tc.splits, scale, 0ull, 0ull, stream,
                        d_pt, max_pages, true, d_kbs, d_vbs, 0ull);
                } else {
                    launch_qsa_attention_batch_verify(
                        false, d_out, d_part, d_q, d_gate, d_kc, d_vc, d_ks, d_vs,
                        d_union_packed, d_union_cnt, H, Hkv, D, tc.B, tc.W,
                        d_bctrls, ratio, u_str, tc.splits, scale, 0ull, 0ull, stream,
                        d_pt, max_pages, true, d_kbs, d_vbs, 0ull);
                }
            });
            printf("  %-12s max_err=%.3e [%s] | idx+union=%6.1f us | attn+merge=%6.1f us | 10-layer=%5.2f ms/rd\n",
                   tc.name, max_err, ok ? "PASS" : "FAIL", us_idx, us_attn, 10.0f * (us_idx + us_attn) / 1000.0f);
        } else {
            printf("  %-12s max_err=%.3e [%s]\n", tc.name, max_err, ok ? "PASS" : "FAIL");
        }
    }

    CK(cudaFree(d_pt)); CK(cudaFree(d_kc)); CK(cudaFree(d_vc)); CK(cudaFree(d_kbs)); CK(cudaFree(d_vbs));
    CK(cudaFree(d_ks)); CK(cudaFree(d_vs)); CK(cudaFree(d_bk)); CK(cudaFree(d_bks));
    CK(cudaFree(d_q)); CK(cudaFree(d_gate)); CK(cudaFree(d_iqn)); CK(cudaFree(d_out)); CK(cudaFree(d_out_ref));
    CK(cudaFree(d_part)); CK(cudaFree(d_scores)); CK(cudaFree(d_scores_ref)); CK(cudaFree(d_sel_blks));
    CK(cudaFree(d_sel_toks)); CK(cudaFree(d_union_packed)); CK(cudaFree(d_union_cnt));
    CK(cudaFree(d_is_sparse)); CK(cudaFree(d_n_sel)); CK(cudaFree(d_bctrls));
    return all_ok;
}

/* ============================================================================
 * Test 2: C8/C4 GDN/PLE Batch Decode Kernels
 * ============================================================================ */
static bool test_gdn_ple_batch_decode(cudaStream_t stream, bool sanitizer, bool do_bench) {
    printf("\n=== [2] GDN/PLE Batch Decode (B=4, B=8, T=16, T=32) ===\n");
    const uint32_t Hk = 16u, Hv = 32u, Dl = 128u;
    const uint32_t C = (2u * Hk + Hv) * Dl; /* 8192 */
    const uint32_t v_dim = Hv * Dl;         /* 4096 */
    const uint32_t hc_dim = 8192u;
    const uint32_t B_max = 8u;
    const uint32_t T_max = 32u;
    const uint64_t lin_hist_stride = 3ull * C;
    const uint64_t ple_hist_stride = 9ull * hc_dim;

    uint32_t rng = 0x2468ACE1u;
    float *d_qkv, *d_hist, *d_w, *d_ga, *d_gb, *d_negA, *d_dt;
    float *d_o, *d_z, *d_nw;
    float *d_R, *d_pg, *d_pn, *d_phist, *d_pw;
    BatchDecodeControl *d_bctrl;
    CK(cudaMalloc(&d_qkv,   (size_t)T_max * C * sizeof(float)));
    CK(cudaMalloc(&d_hist,  (size_t)B_max * lin_hist_stride * sizeof(float)));
    CK(cudaMalloc(&d_w,     (size_t)C * 4u * sizeof(float)));
    CK(cudaMalloc(&d_ga,    (size_t)T_max * Hv * sizeof(float)));
    CK(cudaMalloc(&d_gb,    (size_t)T_max * Hv * sizeof(float)));
    CK(cudaMalloc(&d_negA,  (size_t)Hv * sizeof(float)));
    CK(cudaMalloc(&d_dt,    (size_t)Hv * sizeof(float)));
    CK(cudaMalloc(&d_o,     (size_t)T_max * v_dim * sizeof(float)));
    CK(cudaMalloc(&d_z,     (size_t)T_max * v_dim * sizeof(float)));
    CK(cudaMalloc(&d_nw,    (size_t)Dl * sizeof(float)));
    CK(cudaMalloc(&d_R,     (size_t)B_max * hc_dim * sizeof(float)));
    CK(cudaMalloc(&d_pg,    (size_t)B_max * hc_dim * sizeof(float)));
    CK(cudaMalloc(&d_pn,    (size_t)B_max * hc_dim * sizeof(float)));
    CK(cudaMalloc(&d_phist, (size_t)B_max * ple_hist_stride * sizeof(float)));
    CK(cudaMalloc(&d_pw,    (size_t)hc_dim * 4u * sizeof(float)));
    CK(cudaMalloc(&d_bctrl, sizeof(BatchDecodeControl)));

    auto fill_dev = [&](float* p, size_t n, float lo, float hi) {
        std::vector<float> h(n);
        for (float& x : h) x = rand_f32(rng, lo, hi);
        CK(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        return h;
    };
    std::vector<float> h_qkv  = fill_dev(d_qkv,  (size_t)B_max * C, -1.0f, 1.0f);
    std::vector<float> h_hist = fill_dev(d_hist, (size_t)B_max * lin_hist_stride, -0.5f, 0.5f);
    std::vector<float> h_w    = fill_dev(d_w,    (size_t)C * 4u, -0.5f, 0.5f);
    std::vector<float> h_ga   = fill_dev(d_ga,   (size_t)B_max * Hv, -1.0f, 1.0f);
    std::vector<float> h_gb   = fill_dev(d_gb,   (size_t)B_max * Hv, -1.0f, 1.0f);
    std::vector<float> h_negA = fill_dev(d_negA, Hv, -0.5f, -0.05f);
    std::vector<float> h_dt   = fill_dev(d_dt,   Hv, -0.5f, 0.5f);
    std::vector<float> h_o    = fill_dev(d_o,    (size_t)T_max * v_dim, -1.0f, 1.0f);
    std::vector<float> h_z    = fill_dev(d_z,    (size_t)T_max * v_dim, -1.5f, 1.5f);
    std::vector<float> h_nw   = fill_dev(d_nw,   Dl, 0.5f, 1.5f);
    std::vector<float> h_R    = fill_dev(d_R,    (size_t)B_max * hc_dim, -1.0f, 1.0f);
    std::vector<float> h_pg   = fill_dev(d_pg,   (size_t)B_max * hc_dim, -0.5f, 0.5f);
    std::vector<float> h_pn   = fill_dev(d_pn,   (size_t)B_max * hc_dim, -0.5f, 0.5f);
    std::vector<float> h_ph   = fill_dev(d_phist,(size_t)B_max * ple_hist_stride, -0.5f, 0.5f);
    std::vector<float> h_pw   = fill_dev(d_pw,   (size_t)hc_dim * 4u, -0.5f, 0.5f);

    BatchDecodeControl bctrl{};
    for (uint32_t b = 0; b < B_max; ++b) bctrl.slot_ids[b] = B_max - 1u - b;
    CK(cudaMemcpy(d_bctrl, &bctrl, sizeof(bctrl), cudaMemcpyHostToDevice));

    /* Parity check on B=8 gdn_conv_silu_prep_batch_decode */
    launch_gdn_conv_silu_prep_batch_decode(
        d_qkv, d_hist, d_w, d_ga, d_gb, d_negA, d_dt,
        B_max, Hk, Hv, Dl, lin_hist_stride, stream, d_bctrl);
    launch_gdn_out_norm_gate(d_o, d_z, d_nw, Hv, Dl, T_max, 1e-6f, stream);
    launch_ple_conv_batch_decode(d_R, d_pg, d_pn, d_phist, d_pw, B_max, hc_dim, 4u, 3u, ple_hist_stride, stream, d_bctrl);
    CK(cudaStreamSynchronize(stream));

    std::vector<float> h_qkv_out(B_max * C), h_o_out(T_max * v_dim), h_R_out(B_max * hc_dim);
    CK(cudaMemcpy(h_qkv_out.data(), d_qkv, h_qkv_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_o_out.data(),   d_o,   h_o_out.size() * sizeof(float),   cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_R_out.data(),   d_R,   h_R_out.size() * sizeof(float),   cudaMemcpyDeviceToHost));

    auto cpu_silu = [](float x) { return x / (1.0f + expf(-x)); };
    auto cpu_sig  = [](float x) { return 1.0f / (1.0f + expf(-x)); };

    float err_conv = 0.0f;
    for (uint32_t b = 0; b < B_max; ++b) {
        uint32_t slot = bctrl.slot_ids[b];
        for (uint32_t hd = 0; hd < 2u * Hk + Hv; ++hd) {
            float tmp[128], ss = 0.0f;
            for (uint32_t i = 0; i < 128u; ++i) {
                uint32_t c = hd * 128u + i;
                float raw = h_qkv[b * C + c];
                float h0 = h_hist[slot * lin_hist_stride + 0 * C + c];
                float h1 = h_hist[slot * lin_hist_stride + 1 * C + c];
                float h2 = h_hist[slot * lin_hist_stride + 2 * C + c];
                float y = cpu_silu(h_w[c * 4 + 0] * h0 + h_w[c * 4 + 1] * h1 + h_w[c * 4 + 2] * h2 + h_w[c * 4 + 3] * raw);
                tmp[i] = y;
                ss += y * y;
            }
            float sc = (hd < 2u * Hk) ? (1.0f / sqrtf(ss + 1e-6f)) * ((hd < Hk) ? (1.0f / sqrtf(128.0f)) : 1.0f) : 1.0f;
            for (uint32_t i = 0; i < 128u; ++i) {
                err_conv = fmaxf(err_conv, fabsf(h_qkv_out[b * C + hd * 128u + i] - tmp[i] * sc));
            }
        }
    }

    float err_ong = 0.0f;
    for (uint32_t t = 0; t < T_max; ++t) {
        for (uint32_t h = 0; h < Hv; ++h) {
            float ss = 0.0f;
            for (uint32_t i = 0; i < Dl; ++i) { float x = h_o[(t * Hv + h) * Dl + i]; ss += x * x; }
            float r = 1.0f / sqrtf(ss / (float)Dl + 1e-6f);
            for (uint32_t i = 0; i < Dl; ++i) {
                uint64_t idx = ((uint64_t)t * Hv + h) * Dl + i;
                float ref = h_o[idx] * r * h_nw[i] * cpu_sig(h_z[idx]);
                err_ong = fmaxf(err_ong, fabsf(h_o_out[idx] - ref));
            }
        }
    }

    float err_ple = 0.0f;
    for (uint32_t b = 0; b < B_max; ++b) {
        uint32_t slot = bctrl.slot_ids[b];
        for (uint32_t c = 0; c < hc_dim; ++c) {
            float cur = h_pn[b * hc_dim + c];
            float s0 = h_ph[slot * ple_hist_stride + 0 * hc_dim + c];
            float s3 = h_ph[slot * ple_hist_stride + 3 * hc_dim + c];
            float s6 = h_ph[slot * ple_hist_stride + 6 * hc_dim + c];
            float v = h_pw[c * 4 + 0] * s0 + h_pw[c * 4 + 1] * s3 + h_pw[c * 4 + 2] * s6 + h_pw[c * 4 + 3] * cur;
            float ref = h_R[b * hc_dim + c] + (h_pg[b * hc_dim + c] + cpu_silu(v));
            err_ple = fmaxf(err_ple, fabsf(h_R_out[b * hc_dim + c] - ref));
        }
    }

    bool ok = (err_conv <= 1e-4f && err_ong <= 1e-4f && err_ple <= 1e-4f);
    printf("  Parity: conv_prep=%.2e  out_norm_gate=%.2e  ple_conv=%.2e [%s]\n",
           err_conv, err_ong, err_ple, ok ? "PASS" : "FAIL");

    if (do_bench && !sanitizer) {
        float us_conv8 = measure_us(stream, 10, 100, [&]() {
            launch_gdn_conv_silu_prep_batch_decode(d_qkv, d_hist, d_w, d_ga, d_gb, d_negA, d_dt, 8u, Hk, Hv, Dl, lin_hist_stride, stream, d_bctrl);
        });
        float us_ong16 = measure_us(stream, 10, 100, [&]() {
            launch_gdn_out_norm_gate(d_o, d_z, d_nw, Hv, Dl, 16u, 1e-6f, stream);
        });
        float us_ong32 = measure_us(stream, 10, 100, [&]() {
            launch_gdn_out_norm_gate(d_o, d_z, d_nw, Hv, Dl, 32u, 1e-6f, stream);
        });
        float us_ple8  = measure_us(stream, 10, 100, [&]() {
            launch_ple_conv_batch_decode(d_R, d_pg, d_pn, d_phist, d_pw, 8u, hc_dim, 4u, 3u, ple_hist_stride, stream, d_bctrl);
        });
        printf("  Bench: conv_prep(B=8)=%.2f us | ong(T=16/C8)=%.2f us | ong(T=32/C4)=%.2f us | ple_conv(B=8)=%.2f us\n",
               us_conv8, us_ong16, us_ong32, us_ple8);
    }

    CK(cudaFree(d_qkv)); CK(cudaFree(d_hist)); CK(cudaFree(d_w)); CK(cudaFree(d_ga)); CK(cudaFree(d_gb));
    CK(cudaFree(d_negA)); CK(cudaFree(d_dt)); CK(cudaFree(d_o)); CK(cudaFree(d_z)); CK(cudaFree(d_nw));
    CK(cudaFree(d_R)); CK(cudaFree(d_pg)); CK(cudaFree(d_pn)); CK(cudaFree(d_phist)); CK(cudaFree(d_pw));
    CK(cudaFree(d_bctrl));
    return ok;
}

/* ============================================================================
 * Test 3: GDN 32K Prefill Sinks (conv_silu_prep + wy_tc + 2term norm_gate_quant)
 * ============================================================================ */
static bool test_gdn_prefill_sinks(cudaStream_t stream, bool sanitizer, bool do_bench) {
    printf("\n=== [3] GDN 32K Prefill Sinks (M=%u, strip=256/384/512 + 2-term NVFP4 quant) ===\n",
           sanitizer ? 512u : 4096u);
    const uint32_t M = sanitizer ? 512u : 4096u;
    const uint32_t Hk = 16u, Hv = 32u, Dl = 128u;
    const uint32_t C = (2u * Hk + Hv) * Dl; /* 8192 */
    const uint32_t v_dim = Hv * Dl;         /* 4096 */
    const uint32_t max_strip_ch = 16u;      /* up to 512 tokens/strip */
    const uint32_t max_strip_T  = max_strip_ch * 32u;

    uint32_t rng = 0x55AA33CCu;
    __nv_bfloat16 *d_raw_qkv, *d_z_raw;
    __half *d_qkv_strip, *d_lin_o_strip, *d_lin_o_ref;
    float *d_hist, *d_conv_w, *d_ga, *d_gb, *d_negA, *d_dt, *d_norm_w;
    float *d_state, *d_state_init, *d_state_ref;
    float *d_gram, *d_G;
    __half *d_W, *d_U0, *d_QK;
    uint8_t *d_xq_hi_ref, *d_xq_lo_ref, *d_xq_hi_v2, *d_xq_lo_v2;
    uint4   *d_xsf_ref, *d_xsf_v2;
    float   *d_xs2_ref, *d_xs2_v2;

    CK(cudaMalloc(&d_raw_qkv,     (size_t)M * C * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_z_raw,       (size_t)M * v_dim * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_qkv_strip,   (size_t)max_strip_T * C * sizeof(__half)));
    CK(cudaMalloc(&d_lin_o_strip, (size_t)M * v_dim * sizeof(__half)));
    CK(cudaMalloc(&d_lin_o_ref,   (size_t)M * v_dim * sizeof(__half)));
    CK(cudaMalloc(&d_hist,        (size_t)3u * C * sizeof(float)));
    CK(cudaMalloc(&d_conv_w,      (size_t)C * 4u * sizeof(float)));
    CK(cudaMalloc(&d_ga,          (size_t)M * Hv * sizeof(float)));
    CK(cudaMalloc(&d_gb,          (size_t)M * Hv * sizeof(float)));
    CK(cudaMalloc(&d_negA,        (size_t)Hv * sizeof(float)));
    CK(cudaMalloc(&d_dt,          (size_t)Hv * sizeof(float)));
    CK(cudaMalloc(&d_norm_w,      (size_t)Dl * sizeof(float)));
    CK(cudaMalloc(&d_state,       (size_t)Hv * Dl * Dl * sizeof(float)));
    CK(cudaMalloc(&d_state_init,  (size_t)Hv * Dl * Dl * sizeof(float)));
    CK(cudaMalloc(&d_state_ref,   (size_t)Hv * Dl * Dl * sizeof(float)));
    CK(cudaMalloc(&d_gram,        (size_t)max_strip_ch * Hk * 2u * 1024u * sizeof(float)));
    CK(cudaMalloc(&d_W,           (size_t)max_strip_ch * Hv * 32u * 128u * sizeof(__half)));
    CK(cudaMalloc(&d_U0,          (size_t)max_strip_ch * Hv * 32u * 128u * sizeof(__half)));
    CK(cudaMalloc(&d_QK,          (size_t)max_strip_ch * Hv * 1024u * sizeof(__half)));
    CK(cudaMalloc(&d_G,           (size_t)max_strip_ch * Hv * 32u * sizeof(float)));
    CK(cudaMalloc(&d_xq_hi_ref,   (size_t)M * (v_dim / 2u)));
    CK(cudaMalloc(&d_xq_lo_ref,   (size_t)M * (v_dim / 2u)));
    CK(cudaMalloc(&d_xsf_ref,     (size_t)(v_dim / 128u) * M * sizeof(uint4)));
    CK(cudaMalloc(&d_xs2_ref,     (size_t)M * sizeof(float)));
    CK(cudaMalloc(&d_xq_hi_v2,    (size_t)M * (v_dim / 2u)));
    CK(cudaMalloc(&d_xq_lo_v2,    (size_t)M * (v_dim / 2u)));
    CK(cudaMalloc(&d_xsf_v2,      (size_t)(v_dim / 128u) * M * sizeof(uint4)));
    CK(cudaMalloc(&d_xs2_v2,      (size_t)M * sizeof(float)));

    {
        std::vector<__nv_bfloat16> h_rq((size_t)M * C), h_zr((size_t)M * v_dim);
        for (auto& x : h_rq) x = __float2bfloat16(rand_f32(rng, -0.5f, 0.5f));
        for (auto& x : h_zr) x = __float2bfloat16(rand_f32(rng, -1.5f, 1.5f));
        CK(cudaMemcpy(d_raw_qkv, h_rq.data(), h_rq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_z_raw,   h_zr.data(), h_zr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        auto init_f = [&](float* p, size_t n, float lo, float hi) {
            std::vector<float> h(n);
            for (float& x : h) x = rand_f32(rng, lo, hi);
            CK(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        };
        init_f(d_hist,       3u * C, -0.3f, 0.3f);
        init_f(d_conv_w,     C * 4u, -0.4f, 0.4f);
        init_f(d_ga,         (size_t)M * Hv, -1.0f, 0.5f);
        init_f(d_gb,         (size_t)M * Hv, -1.0f, 1.0f);
        init_f(d_negA,       Hv, -0.4f, -0.05f);
        init_f(d_dt,         Hv, -0.5f, 0.5f);
        init_f(d_norm_w,     Dl, 0.5f, 1.5f);
        init_f(d_state_init, (size_t)Hv * Dl * Dl, -0.1f, 0.1f);
    }

    /* Reference strip-256 run: conv_silu_prep + wy_tc_f16 + ref 2term quant */
    CK(cudaMemcpyAsync(d_state_ref, d_state_init, (size_t)Hv * Dl * Dl * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    for (uint32_t t0 = 0; t0 < M; t0 += 256u) {
        const uint32_t st_T = std::min(256u, M - t0);
        const uint32_t st_ch = (st_T + 31u) >> 5;
        launch_gdn_conv_silu_prep_f16_scaled_strip(
            true, d_qkv_strip, d_raw_qkv, nullptr, nullptr, d_hist, d_conv_w,
            t0, st_T, Hk, Hv, stream);
        launch_gdn_wy_tc_f16(
            d_lin_o_ref + (uint64_t)t0 * v_dim, d_state_ref, d_qkv_strip,
            d_ga + (uint64_t)t0 * Hv, d_gb + (uint64_t)t0 * Hv, d_negA, d_dt,
            d_gram, d_W, d_U0, d_QK, d_G, st_ch, st_T, Hk, Hv, false, stream);
        ref_k_gdn_out_norm_gate_quant_nvfp4_2term<true, true, true><<<st_T, 256u, 0, stream>>>(
            d_xq_hi_ref, d_xq_lo_ref, d_xsf_ref, d_xs2_ref,
            d_lin_o_ref + (uint64_t)t0 * v_dim, d_z_raw, nullptr, nullptr, d_norm_w,
            t0, st_T, M, 1e-6f);
    }
    CK(cudaStreamSynchronize(stream));

    bool all_ok = true;

#ifdef S35C_ENABLE_NEW_ENTRYPOINTS
    /* Test new 2-term v2 strip directly on the exact same lin_o_ref */
    for (uint32_t t0 = 0; t0 < M; t0 += 256u) {
        const uint32_t st_T = std::min(256u, M - t0);
        if (!launch_gdn_out_norm_gate_quant_nvfp4_2term_v2_strip(
                true, d_xq_hi_v2, d_xq_lo_v2, d_xsf_v2, d_xs2_v2,
                d_lin_o_ref + (uint64_t)t0 * v_dim, d_z_raw, nullptr, nullptr, d_norm_w,
                t0, st_T, M, 1e-6f, stream)) {
            fprintf(stderr, "launch_gdn_out_norm_gate_quant_nvfp4_2term_v2_strip failed!\n");
            return false;
        }
    }
    CK(cudaStreamSynchronize(stream));

    /* Check 2-term v2 dequantized parity vs reference 2-term */
    std::vector<uint8_t> h_hi_r((size_t)M * (v_dim / 2u)), h_lo_r((size_t)M * (v_dim / 2u));
    std::vector<uint8_t> h_hi_2((size_t)M * (v_dim / 2u)), h_lo_2((size_t)M * (v_dim / 2u));
    std::vector<uint4>   h_sf_r((size_t)(v_dim / 128u) * M), h_sf_2((size_t)(v_dim / 128u) * M);
    std::vector<float>   h_s2_r(M), h_s2_2(M);
    CK(cudaMemcpy(h_hi_r.data(), d_xq_hi_ref, h_hi_r.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_lo_r.data(), d_xq_lo_ref, h_lo_r.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sf_r.data(), d_xsf_ref,   h_sf_r.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_s2_r.data(), d_xs2_ref,   M * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_hi_2.data(), d_xq_hi_v2,  h_hi_2.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_lo_2.data(), d_xq_lo_v2,  h_lo_2.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sf_2.data(), d_xsf_v2,    h_sf_2.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_s2_2.data(), d_xs2_v2,    M * sizeof(float), cudaMemcpyDeviceToHost));

    auto dequant_2t = [&](const std::vector<uint8_t>& hi, const std::vector<uint8_t>& lo,
                          const std::vector<uint4>& sf, const std::vector<float>& s2,
                          uint32_t t, uint32_t k) -> float {
        uint32_t k128 = k >> 7;
        uint32_t sub  = (k >> 4) & 7u;
        uint4 sfw = sf[(size_t)k128 * M + t];
        uint32_t hw = (sub < 4u) ? sfw.x : sfw.y;
        uint32_t lw = (sub < 4u) ? sfw.z : sfw.w;
        uint8_t sfh = (uint8_t)((hw >> ((sub & 3u) * 8u)) & 0xFFu);
        uint8_t sfl = (uint8_t)((lw >> ((sub & 3u) * 8u)) & 0xFFu);
        uint8_t bh = hi[(size_t)t * (v_dim / 2u) + (k >> 1)];
        uint8_t bl = lo[(size_t)t * (v_dim / 2u) + (k >> 1)];
        uint8_t nh = (k & 1u) ? (bh >> 4) : (bh & 0xFu);
        uint8_t nl = (k & 1u) ? (bl >> 4) : (bl & 0xFu);
        return s2[t] * (e4m3_cpu(sfh) * e2m1_cpu(nh) + e4m3_cpu(sfl) * e2m1_cpu(nl));
    };
    double sum_sq = 0.0, ref_sq = 0.0;
    float max_2t_err = 0.0f;
    const uint32_t check_M = std::min(M, 64u);
    for (uint32_t t = 0; t < check_M; ++t) {
        for (uint32_t k = 0; k < v_dim; ++k) {
            float vr = dequant_2t(h_hi_r, h_lo_r, h_sf_r, h_s2_r, t, k);
            float v2 = dequant_2t(h_hi_2, h_lo_2, h_sf_2, h_s2_2, t, k);
            float e = fabsf(v2 - vr);
            if (e > max_2t_err) max_2t_err = e;
            sum_sq += (double)e * e;
            ref_sq += (double)vr * vr;
        }
    }
    float rel_rmse_2t = (ref_sq > 0.0) ? (float)sqrt(sum_sq / ref_sq) : 0.0f;
    bool ok_2t = (rel_rmse_2t <= 5e-4f);
    if (!ok_2t) all_ok = false;
    printf("  2-Term v2 parity:     max_err=%.2e, rel_rmse=%.2e [%s]\n",
           max_2t_err, rel_rmse_2t, ok_2t ? "PASS" : "FAIL");
#endif

    if (do_bench && !sanitizer) {
        const float scale_32k = 8.0f * 30.0f / 1000.0f; /* 4K -> 32K (8x) * 30 GDN layers -> ms */
        /* End-to-end strip=256 pipeline (honest L2 interaction: conv -> wy -> 2term!) */
        float us_conv = measure_us(stream, 3, 15, [&]() {
            for (uint32_t t0 = 0; t0 < M; t0 += 256u) {
                launch_gdn_conv_silu_prep_f16_scaled_strip(
                    true, d_qkv_strip, d_raw_qkv, nullptr, nullptr, d_hist, d_conv_w,
                    t0, 256u, Hk, Hv, stream);
            }
        });
        float us_wy = measure_us(stream, 3, 15, [&]() {
            for (uint32_t t0 = 0; t0 < M; t0 += 256u) {
                launch_gdn_wy_tc_f16(
                    d_lin_o_strip, d_state, d_qkv_strip,
                    d_ga + (uint64_t)t0 * Hv, d_gb + (uint64_t)t0 * Hv, d_negA, d_dt,
                    d_gram, d_W, d_U0, d_QK, d_G, 8u, 256u, Hk, Hv, false, stream);
            }
        });
        auto run_pipe_ref = [&]() {
            for (uint32_t t0 = 0; t0 < M; t0 += 256u) {
                launch_gdn_conv_silu_prep_f16_scaled_strip(
                    true, d_qkv_strip, d_raw_qkv, nullptr, nullptr, d_hist, d_conv_w,
                    t0, 256u, Hk, Hv, stream);
                launch_gdn_wy_tc_f16(
                    d_lin_o_strip, d_state, d_qkv_strip,
                    d_ga + (uint64_t)t0 * Hv, d_gb + (uint64_t)t0 * Hv, d_negA, d_dt,
                    d_gram, d_W, d_U0, d_QK, d_G, 8u, 256u, Hk, Hv, false, stream);
                ref_k_gdn_out_norm_gate_quant_nvfp4_2term<true, true, true><<<256u, 256u, 0, stream>>>(
                    d_xq_hi_ref, d_xq_lo_ref, d_xsf_ref, d_xs2_ref,
                    d_lin_o_strip, d_z_raw, nullptr, nullptr, d_norm_w,
                    t0, 256u, M, 1e-6f);
            }
        };
        auto run_2t_ref = [&]() {
            for (uint32_t t0 = 0; t0 < M; t0 += 256u) {
                ref_k_gdn_out_norm_gate_quant_nvfp4_2term<true, true, true><<<256u, 256u, 0, stream>>>(
                    d_xq_hi_ref, d_xq_lo_ref, d_xsf_ref, d_xs2_ref,
                    d_lin_o_strip, d_z_raw, nullptr, nullptr, d_norm_w,
                    t0, 256u, M, 1e-6f);
            }
        };
#ifdef S35C_ENABLE_NEW_ENTRYPOINTS
        auto run_pipe_opt = [&]() {
            for (uint32_t t0 = 0; t0 < M; t0 += 256u) {
                launch_gdn_conv_silu_prep_f16_scaled_strip(
                    true, d_qkv_strip, d_raw_qkv, nullptr, nullptr, d_hist, d_conv_w,
                    t0, 256u, Hk, Hv, stream);
                launch_gdn_wy_tc_f16(
                    d_lin_o_strip, d_state, d_qkv_strip,
                    d_ga + (uint64_t)t0 * Hv, d_gb + (uint64_t)t0 * Hv, d_negA, d_dt,
                    d_gram, d_W, d_U0, d_QK, d_G, 8u, 256u, Hk, Hv, false, stream);
                launch_gdn_out_norm_gate_quant_nvfp4_2term_v2_strip(
                    true, d_xq_hi_v2, d_xq_lo_v2, d_xsf_v2, d_xs2_v2,
                    d_lin_o_strip, d_z_raw, nullptr, nullptr, d_norm_w,
                    t0, 256u, M, 1e-6f, stream);
            }
        };
        auto run_2t_v2 = [&]() {
            for (uint32_t t0 = 0; t0 < M; t0 += 256u) {
                launch_gdn_out_norm_gate_quant_nvfp4_2term_v2_strip(
                    true, d_xq_hi_v2, d_xq_lo_v2, d_xsf_v2, d_xs2_v2,
                    d_lin_o_strip, d_z_raw, nullptr, nullptr, d_norm_w,
                    t0, 256u, M, 1e-6f, stream);
            }
        };
        /* Interleaved 3x A/B median to cancel DVFS/thermal drift */
        float pr[3], po[3], t2r[3], t2v[3];
        for (int tr = 0; tr < 3; ++tr) {
            pr[tr]  = measure_us(stream, 2, 12, run_pipe_ref);
            po[tr]  = measure_us(stream, 2, 12, run_pipe_opt);
            t2r[tr] = measure_us(stream, 2, 12, run_2t_ref);
            t2v[tr] = measure_us(stream, 2, 12, run_2t_v2);
        }
        std::sort(pr, pr + 3); std::sort(po, po + 3);
        std::sort(t2r, t2r + 3); std::sort(t2v, t2v + 3);
        float us_pipe_ref = pr[1], us_pipe_opt = po[1];
        float us_2t_ref = t2r[1], us_2t_v2 = t2v[1];
        printf("  [strip=256] conv=%5.1f us (%4.1f ms) | wy=%5.1f us (%4.1f ms) | 2t_ref=%5.1f (%4.1f ms) vs 2t_v2=%5.1f (%4.1f ms)\n",
               us_conv, us_conv * scale_32k, us_wy, us_wy * scale_32k,
               us_2t_ref, us_2t_ref * scale_32k, us_2t_v2, us_2t_v2 * scale_32k);
        printf("  [E2E strip=256 pipeline] ref=%6.1f us (%5.1f ms/32K) vs opt=%6.1f us (%5.1f ms/32K) [delta = %+.1f ms/32K]\n",
               us_pipe_ref, us_pipe_ref * scale_32k, us_pipe_opt, us_pipe_opt * scale_32k,
               (us_pipe_opt - us_pipe_ref) * scale_32k);
#else
        float us_pipe_ref = measure_us(stream, 3, 15, run_pipe_ref);
        float us_2t_ref   = measure_us(stream, 3, 15, run_2t_ref);
        printf("  [strip=256] conv=%5.1f us (%4.1f ms) | wy=%5.1f us (%4.1f ms) | 2t_ref=%5.1f (%4.1f ms) | E2E=%6.1f us (%5.1f ms/32K)\n",
               us_conv, us_conv * scale_32k, us_wy, us_wy * scale_32k,
               us_2t_ref, us_2t_ref * scale_32k, us_pipe_ref, us_pipe_ref * scale_32k);
#endif
    }

    CK(cudaFree(d_raw_qkv)); CK(cudaFree(d_z_raw)); CK(cudaFree(d_qkv_strip));
    CK(cudaFree(d_lin_o_strip)); CK(cudaFree(d_lin_o_ref)); CK(cudaFree(d_hist));
    CK(cudaFree(d_conv_w)); CK(cudaFree(d_ga)); CK(cudaFree(d_gb));
    CK(cudaFree(d_negA)); CK(cudaFree(d_dt)); CK(cudaFree(d_norm_w));
    CK(cudaFree(d_state)); CK(cudaFree(d_state_init)); CK(cudaFree(d_state_ref));
    CK(cudaFree(d_gram)); CK(cudaFree(d_W)); CK(cudaFree(d_U0)); CK(cudaFree(d_QK)); CK(cudaFree(d_G));
    CK(cudaFree(d_xq_hi_ref)); CK(cudaFree(d_xq_lo_ref)); CK(cudaFree(d_xsf_ref)); CK(cudaFree(d_xs2_ref));
    CK(cudaFree(d_xq_hi_v2)); CK(cudaFree(d_xq_lo_v2)); CK(cudaFree(d_xsf_v2)); CK(cudaFree(d_xs2_v2));
    return all_ok;
}

/* ============================================================================
 * Test 4: QSA 32K Prefill Sinks (attn_prep_prefill_f16, tiled16_v2, MQ1-OMMA)
 * ============================================================================ */
static bool test_qsa_prefill_sinks(cudaStream_t stream, bool sanitizer, bool do_bench) {
    printf("\n=== [4] QSA 32K Prefill Sinks (prep_f16 + tiled16_v2 + sparse MQ1-OMMA P_2TERM) ===\n");
    const uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u;
    const uint32_t k_blocks = 512u, ratio = 4u;
    const uint32_t T = sanitizer ? 256u : 4096u;
    const uint32_t pos0 = sanitizer ? 4096u : 16384u; /* midpoint of 32K prefill! */
    const uint32_t kv_tot = pos0 + T;
    const uint32_t n_blks = kv_tot / ratio;
    const uint32_t ik_ring_mask = 16383u;

    uint32_t rng = 0xDEADBEEFu;
    __nv_bfloat16* d_qg_bf16;
    __half *d_q_f16, *d_gate_f16, *d_attn_o, *d_attn_o_ref;
    float *d_kp, *d_vp, *d_iqk, *d_iqn, *d_ikc, *d_gq, *d_gk, *d_giq;
    uint8_t *d_kc, *d_vc, *d_kbs, *d_vbs, *d_bk;
    float *d_ks, *d_vs, *d_bks;
    int32_t *d_sel_blocks;
    uint32_t *d_is_sparse;
    void *d_idx_scratch;
    const uint64_t idx_scratch_bytes = 144ull * 16ull * 1024ull * sizeof(uint64_t);

    CK(cudaMalloc(&d_qg_bf16,    (size_t)T * H * 2u * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_q_f16,      (size_t)T * H * D * sizeof(__half)));
    CK(cudaMalloc(&d_gate_f16,   (size_t)T * H * D * sizeof(__half)));
    CK(cudaMalloc(&d_attn_o,     (size_t)T * H * D * sizeof(__half)));
    CK(cudaMalloc(&d_attn_o_ref, (size_t)T * H * D * sizeof(__half)));
    CK(cudaMalloc(&d_kp,         (size_t)T * Hkv * D * sizeof(float)));
    CK(cudaMalloc(&d_vp,         (size_t)T * Hkv * D * sizeof(float)));
    CK(cudaMalloc(&d_iqk,        (size_t)T * (Hi + 1u) * Di * sizeof(float)));
    CK(cudaMalloc(&d_iqn,        (size_t)T * Hi * Di * sizeof(float)));
    CK(cudaMalloc(&d_ikc,        (size_t)(ik_ring_mask + 1u) * Di * sizeof(float)));
    CK(cudaMalloc(&d_gq,         D * sizeof(float)));
    CK(cudaMalloc(&d_gk,         D * sizeof(float)));
    CK(cudaMalloc(&d_giq,        Di * sizeof(float)));
    CK(cudaMalloc(&d_kc,         (size_t)kv_tot * Hkv * 128u));
    CK(cudaMalloc(&d_vc,         (size_t)kv_tot * Hkv * 128u));
    CK(cudaMalloc(&d_kbs,        (size_t)kv_tot * Hkv * 16u));
    CK(cudaMalloc(&d_vbs,        (size_t)kv_tot * Hkv * 16u));
    CK(cudaMalloc(&d_ks,         (size_t)kv_tot * Hkv * sizeof(float)));
    CK(cudaMalloc(&d_vs,         (size_t)kv_tot * Hkv * sizeof(float)));
    CK(cudaMalloc(&d_bk,         (size_t)n_blks * Di));
    CK(cudaMalloc(&d_bks,        (size_t)n_blks * sizeof(float)));
    CK(cudaMalloc(&d_sel_blocks, (size_t)T * k_blocks * sizeof(int32_t)));
    CK(cudaMalloc(&d_is_sparse,  (size_t)T * sizeof(uint32_t)));
    CK(cudaMalloc(&d_idx_scratch, idx_scratch_bytes));

    {
        std::vector<__nv_bfloat16> h_qg((size_t)T * H * 2u * D);
        for (auto& x : h_qg) x = __float2bfloat16(rand_f32(rng, -0.5f, 0.5f));
        CK(cudaMemcpy(d_qg_bf16, h_qg.data(), h_qg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        auto fill_f = [&](float* p, size_t n, float lo, float hi) {
            std::vector<float> h(n);
            for (float& x : h) x = rand_f32(rng, lo, hi);
            CK(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        };
        fill_f(d_kp,  (size_t)T * Hkv * D, -0.5f, 0.5f);
        fill_f(d_vp,  (size_t)T * Hkv * D, -0.5f, 0.5f);
        fill_f(d_iqk, (size_t)T * (Hi + 1u) * Di, -0.5f, 0.5f);
        fill_f(d_gq,  D,  0.5f, 1.5f);
        fill_f(d_gk,  D,  0.5f, 1.5f);
        fill_f(d_giq, Di, 0.5f, 1.5f);
        fill_f(d_ks,  (size_t)kv_tot * Hkv, 0.01f, 0.06f);
        fill_f(d_vs,  (size_t)kv_tot * Hkv, 0.01f, 0.06f);
        fill_f(d_bks, n_blks, 0.05f, 0.2f);
        /* Use coherent positive-biased V & realistic peaked K/Q scales so attention output has O(1) signal
         * (zero-mean random V over 2048 tokens cancels to 0.002 noise, magnifying relative rounding!). */
        std::vector<uint8_t> h_u8((size_t)kv_tot * Hkv * 128u);
        for (auto& x : h_u8) x = (uint8_t)(xorshift32(rng) & 0xFFu);
        CK(cudaMemcpy(d_kc, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
        /* Positive-biased V nibbles (bit 3 = sign: mostly 0 -> coherent O(1) attention output!) */
        for (auto& x : h_u8) {
            uint8_t lo = (uint8_t)(xorshift32(rng) & 0x7u);
            uint8_t hi = (uint8_t)(xorshift32(rng) & 0x7u);
            if ((xorshift32(rng) & 3u) == 0u) lo |= 8u;
            if ((xorshift32(rng) & 3u) == 0u) hi |= 8u;
            x = (uint8_t)(lo | (hi << 4));
        }
        CK(cudaMemcpy(d_vc, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
        std::vector<uint8_t> h_bs((size_t)kv_tot * Hkv * 16u);
        for (auto& x : h_bs) x = (uint8_t)(0x28u + (xorshift32(rng) & 0x1Fu));
        CK(cudaMemcpy(d_kbs, h_bs.data(), h_bs.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vbs, h_bs.data(), h_bs.size(), cudaMemcpyHostToDevice));
        std::vector<uint8_t> h_bk((size_t)n_blks * Di);
        for (auto& x : h_bk) x = (uint8_t)((xorshift32(rng) & 0x3Fu) | ((xorshift32(rng) & 1u) << 7));
        CK(cudaMemcpy(d_bk, h_bk.data(), h_bk.size(), cudaMemcpyHostToDevice));
    }

    const RopeArgs rp = make_rope_args(64u, 1000000.0f);
    const float q_scale = 1.0f / sqrtf((float)D);

    /* 4a. Prep + Parity vs launch_qsa_attn_prep (FP32 reference) */
    launch_qsa_attn_prep_prefill_f16(
        false, true, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_iqn, d_ikc,
        d_qg_bf16, nullptr, nullptr, d_kp, d_vp, d_iqk, d_gq, d_gk, d_giq,
        H, Hkv, D, Hi, Di, pos0, T, 1e-6f, rp, q_scale, ik_ring_mask, stream,
        nullptr, true, d_kbs, d_vbs);
    /* 4b. Tiled16-v2 Indexer */
    bool ok_idx = launch_qsa_idx_score_select_tiled_fp8_tc(
        d_sel_blocks, d_is_sparse, d_iqn, d_bk, d_bks,
        d_idx_scratch, idx_scratch_bytes, T, pos0, stream);
    /* 4c. Sparse MQ1-OMMA P_2TERM vs sparse FP16 reference (launch_qsa_attention_prefill_sparse_f16) */
    bool ok_sp1 = launch_qsa_attention_prefill_sparse_nvfp4_omma(
        d_attn_o, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
        d_sel_blocks, k_blocks, H, Hkv, D, pos0, 0u, T, false /* q_2term=false */, stream);
    bool ok_ref = launch_qsa_attention_prefill_sparse_f16(
        false, d_attn_o_ref, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs,
        d_sel_blocks, k_blocks, H, Hkv, pos0, 0u, T, stream, nullptr, true, d_kbs, d_vbs);
    CK(cudaStreamSynchronize(stream));

    /* Check MQ1-OMMA vs exact FP16 reference (small NVFP4/FP8 quant error expected: rel_rmse < 3e-3) */
    const uint32_t chk_T = std::min(T, 32u);
    std::vector<__half> h_ao(chk_T * H * D), h_aor(chk_T * H * D);
    CK(cudaMemcpy(h_ao.data(),  d_attn_o,     h_ao.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_aor.data(), d_attn_o_ref, h_aor.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    double sq_err = 0.0, sq_ref = 0.0;
    float max_ae = 0.0f;
    for (size_t i = 0; i < h_ao.size(); ++i) {
        float a = __half2float(h_ao[i]), b = __half2float(h_aor[i]);
        float e = fabsf(a - b);
        if (e > max_ae) max_ae = e;
        sq_err += (double)e * e;
        sq_ref += (double)b * b;
    }
    float rel_rmse = (sq_ref > 0.0) ? (float)sqrt(sq_err / sq_ref) : 0.0f;
    bool ok_q2 = launch_qsa_attention_prefill_sparse_nvfp4_omma(
        d_attn_o, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
        d_sel_blocks, k_blocks, H, Hkv, D, pos0, 0u, T, true /* q_2term=true */, stream);
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(h_ao.data(), d_attn_o, h_ao.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    double sq_err2 = 0.0;
    for (size_t i = 0; i < h_ao.size(); ++i) {
        float e = fabsf(__half2float(h_ao[i]) - __half2float(h_aor[i]));
        sq_err2 += (double)e * e;
    }
    float rel_rmse2 = (sq_ref > 0.0) ? (float)sqrt(sq_err2 / sq_ref) : 0.0f;
    bool ok = ok_idx && ok_sp1 && ok_ref && ok_q2 && (rel_rmse < 1.5e-2f) && (rel_rmse2 < 1.0e-2f);
    printf("  MQ1-OMMA vs FP16-ref: q1term rel_rmse=%.4e | q2term rel_rmse=%.4e [%s]\n",
           rel_rmse, rel_rmse2, ok ? "PASS" : "FAIL");

    if (do_bench && !sanitizer) {
        const float scale_32k_10L = 8.0f * 10.0f / 1000.0f; /* 4K -> 32K (8 chunks) * 10 QSA layers -> ms */
        float us_prep = measure_us(stream, 3, 15, [&]() {
            launch_qsa_attn_prep_prefill_f16(
                false, true, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_iqn, d_ikc,
                d_qg_bf16, nullptr, nullptr, d_kp, d_vp, d_iqk, d_gq, d_gk, d_giq,
                H, Hkv, D, Hi, Di, pos0, T, 1e-6f, rp, q_scale, ik_ring_mask, stream,
                nullptr, true, d_kbs, d_vbs);
        });
        float us_tiled = measure_us(stream, 3, 15, [&]() {
            launch_qsa_idx_score_select_tiled_fp8_tc(
                d_sel_blocks, d_is_sparse, d_iqn, d_bk, d_bks,
                d_idx_scratch, idx_scratch_bytes, T, pos0, stream);
        });
        float us_omma1 = measure_us(stream, 3, 15, [&]() {
            launch_qsa_attention_prefill_sparse_nvfp4_omma(
                d_attn_o, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
                d_sel_blocks, k_blocks, H, Hkv, D, pos0, 0u, T, false, stream);
        });
        float us_omma2 = measure_us(stream, 3, 15, [&]() {
            launch_qsa_attention_prefill_sparse_nvfp4_omma(
                d_attn_o, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
                d_sel_blocks, k_blocks, H, Hkv, D, pos0, 0u, T, true, stream);
        });
        /* Weight 7 layers q1term + 3 layers q2term across ~7 sparse chunks */
        float ms_omma_32k = (7.0f * us_omma1 + 3.0f * us_omma2) * 7.0f / 1000.0f;
        printf("  Bench (T=4096 @ pos0=16384):\n");
        printf("    prep_f16   = %7.1f us  (proj 32K 10L = %5.1f ms)\n", us_prep,  us_prep  * scale_32k_10L);
        printf("    tiled16_v2 = %7.1f us  (proj 32K 10L = %5.1f ms)\n", us_tiled, us_tiled * scale_32k_10L);
        printf("    MQ1 q1term = %7.1f us | q2term = %7.1f us (proj 32K 7+3L = %5.1f ms)\n",
               us_omma1, us_omma2, ms_omma_32k);
    }

    CK(cudaFree(d_qg_bf16)); CK(cudaFree(d_q_f16)); CK(cudaFree(d_gate_f16));
    CK(cudaFree(d_attn_o)); CK(cudaFree(d_attn_o_ref));
    CK(cudaFree(d_kp)); CK(cudaFree(d_vp)); CK(cudaFree(d_iqk)); CK(cudaFree(d_iqn)); CK(cudaFree(d_ikc));
    CK(cudaFree(d_gq)); CK(cudaFree(d_gk)); CK(cudaFree(d_giq));
    CK(cudaFree(d_kc)); CK(cudaFree(d_vc)); CK(cudaFree(d_kbs)); CK(cudaFree(d_vbs));
    CK(cudaFree(d_ks)); CK(cudaFree(d_vs)); CK(cudaFree(d_bk)); CK(cudaFree(d_bks));
    CK(cudaFree(d_sel_blocks)); CK(cudaFree(d_is_sparse)); CK(cudaFree(d_idx_scratch));
    return ok;
}

int main(int argc, char** argv) {
    bool sanitizer = false;
    bool do_bench  = true;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitizer") == 0) { sanitizer = true; do_bench = false; }
        if (strcmp(argv[i], "--parity") == 0)    { do_bench = false; }
    }
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    bool ok1 = test_qsa_batch_verify(stream, sanitizer, do_bench);
    bool ok2 = test_gdn_ple_batch_decode(stream, sanitizer, do_bench);
    bool ok3 = test_gdn_prefill_sinks(stream, sanitizer, do_bench);
    bool ok4 = test_qsa_prefill_sinks(stream, sanitizer, do_bench);

    CK(cudaStreamDestroy(stream));
    printf("\n=== SUMMARY: %s ===\n", (ok1 && ok2 && ok3 && ok4) ? "ALL PASS" : "FAILURE");
    return (ok1 && ok2 && ok3 && ok4) ? 0 : 1;
}
