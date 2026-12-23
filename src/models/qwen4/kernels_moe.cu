/*
 * MoE Kernels: Router/TopK, Dual-ILP Decode MoE, Batched B=1..16 MoE,
 * SM121 OMMA.SF.16864 NVFP4 TC Prefill MoE, FP16 TC Prefill MoE, and Fused Reduce+HC.
 */
#include "qwen4_common.cuh"
#include <cstdlib>
#include <cstring>

namespace qwen4 {

/* Fixed-point scale for 100% bit-exact deterministic L2-resident int32 prefill MoE atomicAdd.
 * Clamping each weighted expert contribution to [-4095.75, 4095.75] (0x0FFF0000 < 2^28 = 0x10000000)
 * guarantees sum of <=8 biased u32 values in packed u64 can NEVER carry or overflow int32, while
 * 1/65536 = 1.53e-5 gives 4x finer early-layer residual precision with huge outlier headroom! */
static constexpr float    MOE_ATOMIC_FIXED_SCALE     = 65536.0f;
static constexpr float    MOE_ATOMIC_FIXED_INV_SCALE = 1.0f / 65536.0f;
static constexpr float    MOE_ATOMIC_FIXED_LIM       = 4095.75f * MOE_ATOMIC_FIXED_SCALE;
static constexpr uint32_t MOE_ATOMIC_U64_BIAS        = 0x10000000u; /* 2^28: keeps NS<=8 packed u32 sums carry-free! */

static __device__ __forceinline__ void moe_hc_st_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

static __device__ __forceinline__ void moe_hc_st_cs_f4(void* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

/* Fused Prefill MoE FP16 Reduce + HC Combine + Next-Layer Attn-HC Grouped RMSNorm + FP8 Quant + Inject!
 * SH_MODE: 0=FP32 sh_out, 1=raw BF16 sh_out * sh_w_scales * sh_x_scales, 2=raw FP32 sh_out * sh_w_scales * sh_x_scales.
 * Eliminates a full 67 MB d_R read + 38 kernel launches per prefill chunk across layers 1..38!
 * Grid = Tp, Block = 512 (8.5 KiB SMEM, 0 register spills). */
template <bool XN_BF16 = true, int SH_MODE = 0, bool R_BF16 = false>
static __global__ void __launch_bounds__(512, 2) moe_reduce_hc_norm_quant_inject_prefill_kernel(
    void* __restrict__ R,
    void* __restrict__ xn,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const __half* __restrict__ part_f16,
    const float* __restrict__ router_w,
    const void* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ next_gamma,
    const __nv_bfloat16* __restrict__ next_inj_w,
    uint32_t NS, uint32_t T, uint32_t Tp, float eps,
    const float* __restrict__ sh_w_scales = nullptr,
    const float* __restrict__ sh_x_scales = nullptr,
    uint32_t part_t0 = 0u, uint32_t part_T_total = 0u, uint32_t atomic_bias = 0u)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint32_t* xfp8_4 = (uint32_t*)(x_fp8 + (uint64_t)t * 8192ull);

    if (t >= T) {
        for (uint32_t i = tid; i < 2048u; i += 512u) xfp8_4[i] = 0u;
        if (tid == 0u) x_scales[t] = 1.0f;
        return;
    }

    __shared__ float4 s_moe[512]; /* 8 KiB: reduced MoE output [2048] */
    __shared__ float  s_ss[4][4];
    __shared__ float  s_mx[16];
    __shared__ float  s_inj[4][16];

    /* 1. All 512 threads cooperatively reduce MoE routed + shared outputs ONCE for token t.
     * NS == 0 indicates part_f16 is pre-reduced slice-major [E/128, T_total, 128] int32 fixed-point! */
    const uint64_t ef_pol = l2_evict_first_policy();
    {
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        if (NS == 0u) {
            const uint32_t pt_tot = (part_T_total > 0u) ? part_T_total : T;
            const uint4 p4 = ld_evict_first_u4(
                ((const uint4*)part_f16) + ((uint64_t)(tid >> 5) * pt_tot + (part_t0 + t)) * 32ull + (tid & 31u), ef_pol);
            m0 = (float)(int32_t)(p4.x - atomic_bias) * MOE_ATOMIC_FIXED_INV_SCALE;
            m1 = (float)(int32_t)(p4.y - atomic_bias) * MOE_ATOMIC_FIXED_INV_SCALE;
            m2 = (float)(int32_t)(p4.z - atomic_bias) * MOE_ATOMIC_FIXED_INV_SCALE;
            m3 = (float)(int32_t)(p4.w - atomic_bias) * MOE_ATOMIC_FIXED_INV_SCALE;
        } else {
            for (uint32_t k = 0; k < NS; ++k) {
                const float rw = router_w[(uint64_t)t * NS + k];
                const uint2 p4 = ld_evict_first_u2(((const uint2*)part_f16) + ((uint64_t)t * NS + k) * 512ull + tid, ef_pol);
                const float2 a = __half22float2(*(const __half2*)&p4.x);
                const float2 b = __half22float2(*(const __half2*)&p4.y);
                m0 = fmaf(rw, a.x, m0); m1 = fmaf(rw, a.y, m1);
                m2 = fmaf(rw, b.x, m2); m3 = fmaf(rw, b.y, m3);
            }
        }
        const float sh_g = fast_sigmoid_f32(sh_gate_logit[t]);
        if constexpr (SH_MODE == 0) {
            const uint4 u = ld_evict_first_u4(((const uint4*)sh_out) + (uint64_t)t * 512ull + tid, ef_pol);
            const float4 shv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
            s_moe[tid] = make_float4(fmaf(sh_g, shv.x, m0), fmaf(sh_g, shv.y, m1),
                                     fmaf(sh_g, shv.z, m2), fmaf(sh_g, shv.w, m3));
        } else {
            const float sh_comb = sh_g * (sh_x_scales ? sh_x_scales[t] : 1.0f);
            const float4 ws = sh_w_scales ? ((const float4*)sh_w_scales)[tid] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 shv;
            if constexpr (SH_MODE == 1) {
                const uint2 b = ld_evict_first_u2(((const uint2*)sh_out) + (uint64_t)t * 512ull + tid, ef_pol);
                shv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
            } else {
                const uint4 u = ld_evict_first_u4(((const uint4*)sh_out) + (uint64_t)t * 512ull + tid, ef_pol);
                shv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
            }
            s_moe[tid] = make_float4(fmaf(sh_comb * ws.x, shv.x, m0), fmaf(sh_comb * ws.y, shv.y, m1),
                                     fmaf(sh_comb * ws.z, shv.z, m2), fmaf(sh_comb * ws.w, shv.w, m3));
        }
    }
    __syncthreads();

    /* All 512 threads of CTA t have finished reading CTA-private dead scratch part_f16 and sh_out. */
    if (NS == 0u) {
        const uint32_t pt_tot = (part_T_total > 0u) ? part_T_total : T;
        if ((tid & 31u) < 4u) {
            l2_discard_128b(
                ((const uint8_t*)part_f16) +
                ((uint64_t)(tid >> 5) * pt_tot + (part_t0 + t)) * 512ull +
                (uint64_t)(tid & 31u) * 128ull);
        }
    } else {
        for (uint32_t off = tid * 128u; off < NS * 4096u; off += 512u * 128u) {
            l2_discard_128b((const uint8_t*)part_f16 + (uint64_t)t * NS * 4096ull + off);
        }
    }
    if constexpr (SH_MODE == 1) {
        if (tid < 32u) l2_discard_128b((const uint8_t*)sh_out + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);
    } else {
        if (tid < 64u) l2_discard_128b((const uint8_t*)sh_out + (uint64_t)t * 8192ull + (uint64_t)tid * 128ull);
    }

    /* 2. Combine into R[t, s, :], RMSNorm, write BF16 d_xn, compute next attn_hc inject & x_fp8 */
    const uint32_t s    = tid >> 7;      /* stream 0..3 */
    const uint32_t ltid = tid & 127u;    /* 0..127 within stream */
    const uint32_t sw   = ltid >> 5;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float w_inj = 2.0f * fast_sigmoid_f32(inj_buf[(uint64_t)t * 4u + s] * 0.25f);
    const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
    const uint32_t col16  = ltid * 16u;
    const float4* g4 = (const float4*)(next_gamma + (uint64_t)s * 2048ull + col16);

    auto pack_bf16x8 = [](float4 a, float4 b) -> uint4 {
        const __nv_bfloat162_raw a0 = __float22bfloat162_rn(make_float2(a.x, a.y));
        const __nv_bfloat162_raw a1 = __float22bfloat162_rn(make_float2(a.z, a.w));
        const __nv_bfloat162_raw b0 = __float22bfloat162_rn(make_float2(b.x, b.y));
        const __nv_bfloat162_raw b1 = __float22bfloat162_rn(make_float2(b.z, b.w));
        return make_uint4((uint32_t)a0.x | ((uint32_t)a0.y << 16),
                          (uint32_t)a1.x | ((uint32_t)a1.y << 16),
                          (uint32_t)b0.x | ((uint32_t)b0.y << 16),
                          (uint32_t)b1.x | ((uint32_t)b1.y << 16));
    };

    float4 v0, v1, v2, v3;
    if constexpr (R_BF16) {
        uint4 p0, p1;
        ld_evict_first_256b_u8((const __nv_bfloat16*)R + r_base + col16, ef_pol, p0, p1);
        v0 = make_float4(bf16x2_lo_f32(p0.x), bf16x2_hi_f32(p0.x), bf16x2_lo_f32(p0.y), bf16x2_hi_f32(p0.y));
        v1 = make_float4(bf16x2_lo_f32(p0.z), bf16x2_hi_f32(p0.z), bf16x2_lo_f32(p0.w), bf16x2_hi_f32(p0.w));
        v2 = make_float4(bf16x2_lo_f32(p1.x), bf16x2_hi_f32(p1.x), bf16x2_lo_f32(p1.y), bf16x2_hi_f32(p1.y));
        v3 = make_float4(bf16x2_lo_f32(p1.z), bf16x2_hi_f32(p1.z), bf16x2_lo_f32(p1.w), bf16x2_hi_f32(p1.w));
    } else {
        const float* Rf = (const float*)R + r_base + col16;
        uint4 u0, u1, u2, u3;
        ld_evict_first_256b_u8(Rf + 0u, ef_pol, u0, u1);
        ld_evict_first_256b_u8(Rf + 8u, ef_pol, u2, u3);
        v0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
        v1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
        v2 = make_float4(__uint_as_float(u2.x), __uint_as_float(u2.y), __uint_as_float(u2.z), __uint_as_float(u2.w));
        v3 = make_float4(__uint_as_float(u3.x), __uint_as_float(u3.y), __uint_as_float(u3.z), __uint_as_float(u3.w));
    }
    const float4 b0 = s_moe[ltid * 4u + 0u];
    const float4 b1 = s_moe[ltid * 4u + 1u];
    const float4 b2 = s_moe[ltid * 4u + 2u];
    const float4 b3 = s_moe[ltid * 4u + 3u];

    v0 = make_float4(fmaf(w_inj, b0.x, v0.x), fmaf(w_inj, b0.y, v0.y), fmaf(w_inj, b0.z, v0.z), fmaf(w_inj, b0.w, v0.w));
    v1 = make_float4(fmaf(w_inj, b1.x, v1.x), fmaf(w_inj, b1.y, v1.y), fmaf(w_inj, b1.z, v1.z), fmaf(w_inj, b1.w, v1.w));
    v2 = make_float4(fmaf(w_inj, b2.x, v2.x), fmaf(w_inj, b2.y, v2.y), fmaf(w_inj, b2.z, v2.z), fmaf(w_inj, b2.w, v2.w));
    v3 = make_float4(fmaf(w_inj, b3.x, v3.x), fmaf(w_inj, b3.y, v3.y), fmaf(w_inj, b3.z, v3.z), fmaf(w_inj, b3.w, v3.w));
    if constexpr (R_BF16) {
        uint4* Rb = (uint4*)((__nv_bfloat16*)R + r_base + col16);
        moe_hc_st_cs_u4(Rb + 0u, pack_bf16x8(v0, v1));
        moe_hc_st_cs_u4(Rb + 1u, pack_bf16x8(v2, v3));
    } else {
        float4* R4 = (float4*)((float*)R + r_base + col16);
        moe_hc_st_cs_f4(R4 + 0u, v0);
        moe_hc_st_cs_f4(R4 + 1u, v1);
        moe_hc_st_cs_f4(R4 + 2u, v2);
        moe_hc_st_cs_f4(R4 + 3u, v3);
    }

    float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
    ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
    ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
    ss = warp_sum(ss);
    if (lane == 0u) s_ss[s][sw] = ss;
    __syncthreads();

    const float inv = rsqrtf((s_ss[s][0] + s_ss[s][1] + s_ss[s][2] + s_ss[s][3]) * (1.0f / 2048.0f) + eps);
    const float4 g0 = __ldg(g4 + 0u);
    const float4 g1 = __ldg(g4 + 1u);
    const float4 g2 = __ldg(g4 + 2u);
    const float4 g3 = __ldg(g4 + 3u);
    v0 = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
    v1 = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    v2 = make_float4(v2.x * inv * g2.x, v2.y * inv * g2.y, v2.z * inv * g2.z, v2.w * inv * g2.w);
    v3 = make_float4(v3.x * inv * g3.x, v3.y * inv * g3.y, v3.z * inv * g3.z, v3.w * inv * g3.w);

    if constexpr (!XN_BF16) {
        float4* x4 = (float4*)((float*)xn + ((uint64_t)t * 4u + s) * 2048ull + col16);
        x4[0] = v0;
        x4[1] = v1;
        x4[2] = v2;
        x4[3] = v3;
    }

    float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0u) s_mx[warp] = mx;

    if (next_inj_w && inj_buf) {
        const uint32_t k16_base = s * 2048u + col16;
        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r) {
            const uint4* wp = (const uint4*)(next_inj_w + (uint64_t)r * 8192ull + k16_base);
            const uint4 w0 = __ldg(wp + 0u);
            const uint4 w1 = __ldg(wp + 1u);
            float d = bf16_oct_dot(w0, v0, v1) + bf16_oct_dot(w1, v2, v3);
            d = warp_sum(d);
            if (lane == 0u) s_inj[r][warp] = d;
        }
    }
    __syncthreads();

    if (next_inj_w && inj_buf && tid < 4u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 16u; ++w) sum += s_inj[tid][w];
        inj_buf[(uint64_t)t * 4u + tid] = sum;
    }

    float bmx = s_mx[lane & 15u];
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
    const float sc = bmx * (1.0f / 448.0f);
    const float safe_sc = (sc > 1e-30f) ? sc : 1.0f;
    if (tid == 0u) x_scales[t] = safe_sc;

    const float inv_s = fast_rcp_f32(safe_sc);
    const uint32_t q0 = dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s));
    const uint32_t q1 = dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s));
    const uint32_t q2 = dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s));
    const uint32_t q3 = dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s));
    ((uint4*)(x_fp8 + (uint64_t)t * 8192ull))[s * 128u + ltid] = make_uint4(q0, q1, q2, q3);
}

/* ============================================================================
 * 8. Mixture-of-Experts (MoE) Kernels
 * ============================================================================ */

/* Ultra-fast 1-warp register-only router softmax + top-K (NE <= 256, NS <= 16):
 * Zero __syncthreads(), zero SMEM contention, 6x faster than 256-thread block reduction!
 * topk_norm_mode:
 *   0 = standard renorm over all NS selected experts
 *   1 = Eq. 4 renorm: normalize all NS weights by sum of top-min(NS, 8) weights only */
/* Vectorized 4-warp/CTA (4 tokens/CTA, 128 threads/CTA) warp-per-token softmax + Top-K for NE <= 256, NS <= 16.
 * Uses 128-bit float4 loads (when NE == 256 and 16B-aligned) and higher SM occupancy (48 warps/SM vs 32 warps/SM). */
static __global__ void __launch_bounds__(128) moe_router_topk_warp4_kernel(
    int32_t* __restrict__ selected,
    float* __restrict__ weights,
    const float* __restrict__ logits,
    uint32_t T, uint32_t NE, uint32_t NS, int topk_norm_mode)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.x * 4u + warp;
    if (t >= T) return;

    const float* row = logits + (uint64_t)t * NE;
    const bool vec_layout = (NE == 256u && (((uintptr_t)logits & 15u) == 0u));
    float v[8];
    float mx = -FLT_MAX;
    if (vec_layout) {
        const float4* row4 = (const float4*)row;
        const float4 a = row4[lane];
        const float4 b = row4[lane + 32u];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        mx = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                   fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t e = lane + i * 32u;
            const float val = (e < NE) ? row[e] : -FLT_MAX;
            v[i] = val;
            mx = fmaxf(mx, val);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

    float ps = 0.0f;
    if (vec_layout) {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const float ev = expf(v[i] - mx);
            v[i] = ev;
            ps += ev;
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t e = lane + i * 32u;
            const float ev = (e < NE) ? expf(v[i] - mx) : 0.0f;
            v[i] = ev;
            ps += ev;
        }
    }
    const float inv_tot = fast_rcp_f32(warp_sum(ps));
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t e = vec_layout ? ((i < 4u) ? (lane * 4u + i) : (128u + lane * 4u + (i - 4u))) : (lane + i * 32u);
        v[i] = (e < NE) ? (v[i] * inv_tot) : -1.0f;
    }

    __shared__ float sel_w[4][16];
    const uint32_t norm_k = (topk_norm_mode == 1 && NS > 8u) ? 8u : NS;
    float wsum = 0.0f;

    for (uint32_t s = 0; s < NS; ++s) {
        float best = -1.0f;
        uint32_t id = 0xffffffffu;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t e = vec_layout
                ? ((i < 4u) ? (lane * 4u + i) : (128u + lane * 4u + (i - 4u)))
                : (lane + i * 32u);
            if (v[i] > best) {
                best = v[i];
                id = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
            if (ob > best || (ob == best && oi < id)) {
                best = ob;
                id = oi;
            }
        }
        if (vec_layout) {
            const uint32_t owner_lane = (id & 127u) >> 2;
            if (owner_lane == lane) {
                const uint32_t wi = ((id >> 7) << 2) | (id & 3u);
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    if (i == wi) v[i] = -1.0f;
                }
            }
        } else if ((id & 31u) == lane) {
            const uint32_t wi = id >> 5;
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                if (i == wi) v[i] = -1.0f;
            }
        }
        if (lane == 0u) {
            selected[(uint64_t)t * NS + s] = (int32_t)id;
            sel_w[warp][s] = best;
            if (s < norm_k) wsum += best;
        }
    }

    if (lane == 0u) {
        const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (uint32_t s = 0; s < NS; ++s) {
            weights[(uint64_t)t * NS + s] = sel_w[warp][s] * inv_w;
        }
    }
}

static __global__ void __launch_bounds__(32) moe_router_topk_warp_kernel(
    int32_t* __restrict__ selected,
    float* __restrict__ weights,
    const float* __restrict__ logits,
    uint32_t NE, uint32_t NS, int topk_norm_mode)
{
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const float* row = logits + (uint64_t)t * NE;

    float v[8];
    float mx = -FLT_MAX;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t e = lane + i * 32u;
        const float val = (e < NE) ? row[e] : -FLT_MAX;
        v[i] = val;
        mx = fmaxf(mx, val);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

    float ps = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t e = lane + i * 32u;
        const float ev = (e < NE) ? expf(v[i] - mx) : 0.0f;
        v[i] = ev;
        ps += ev;
    }
    const float inv_tot = (NS <= 8u ? 1.0f / warp_sum(ps) : fast_rcp_f32(warp_sum(ps)));
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t e = lane + i * 32u;
        v[i] = (e < NE) ? (v[i] * inv_tot) : -1.0f;
    }

    __shared__ float sel_w[16];
    const uint32_t norm_k = (topk_norm_mode == 1 && NS > 8u) ? 8u : NS;
    float wsum = 0.0f;

    for (uint32_t s = 0; s < NS; ++s) {
        float best = -1.0f;
        uint32_t id = 0xffffffffu;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t e = lane + i * 32u;
            if (v[i] > best) {
                best = v[i];
                id = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
            if (ob > best || (ob == best && oi < id)) {
                best = ob;
                id = oi;
            }
        }
        if ((id & 31u) == lane) {
            const uint32_t wi = id >> 5;
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                if (i == wi) v[i] = -1.0f;
            }
        }
        if (lane == 0u) {
            selected[(uint64_t)t * NS + s] = (int32_t)id;
            sel_w[s] = best;
            if (s < norm_k) wsum += best;
        }
    }

    if (lane == 0u) {
        const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (uint32_t s = 0; s < NS; ++s) {
            weights[(uint64_t)t * NS + s] = sel_w[s] * inv_w;
        }
    }
}

/* Fused BF16 Router GEMV + Last-CTA 1-Warp Softmax & Top-K (NE <= 256, NS <= 16, E % 16 == 0).
 * - 4-warp cooperative row GEMV matching gemv_coop_row<BF16,4> (Grid = NE = 256 CTAs, Block = 128):
 *   for K=2048, each thread issues ONLY 1x 256-bit ld_stream_256b_u8 load (zero loop latency!).
 * - Single last CTA (via __threadfence + self-resetting atomicAdd) executes exact softmax + top-K on hot L2 logits!
 * - Eliminates 40 kernel launches + 40 grid drains per decode step! ZERO spills, 100% CUDA Graph safe! */
template <int ROWS>
static __global__ void __launch_bounds__(128) moe_router_bf16_topk_fused_kernel(
    int32_t* __restrict__ selected,
    float* __restrict__ weights,
    float* __restrict__ router_logits,
    uint32_t* __restrict__ done_ctas,
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t K,
    int topk_norm_mode = 0,
    uint32_t zero_opaque = 0u)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r    = blockIdx.x;

    __shared__ float s_red[ROWS][4];
    if (r < NE) {
        const __nv_bfloat16* row = w_data + (uint64_t)r * K;
        float acc[ROWS];
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

        if constexpr (ROWS == 1) {
            const uint32_t k0 = tid * 16u;
            uint4 w0_0 = make_uint4(0u, 0u, 0u, 0u), w1_0 = make_uint4(0u, 0u, 0u, 0u);
            if (k0 < K) ld_stream_256b_u8(row + k0, w0_0, w1_0);
            pdl_wait_fenced(zero_opaque);
            if (k0 < K) {
                acc[0] += bf16_oct_dot(w0_0, pdl_load_dep_f4(x + k0),      pdl_load_dep_f4(x + k0 + 4u));
                acc[0] += bf16_oct_dot(w1_0, pdl_load_dep_f4(x + k0 + 8u), pdl_load_dep_f4(x + k0 + 12u));
            }
            for (uint32_t k = k0 + 128u * 16u; k < K; k += 128u * 16u) {
                uint4 w0, w1;
                ld_stream_256b_u8(row + k, w0, w1);
                acc[0] += bf16_oct_dot(w0, pdl_load_dep_f4(x + k),      pdl_load_dep_f4(x + k + 4u));
                acc[0] += bf16_oct_dot(w1, pdl_load_dep_f4(x + k + 8u), pdl_load_dep_f4(x + k + 12u));
            }
        } else {
            for (uint32_t k = tid * 16u; k < K; k += 128u * 16u) {
                uint4 w0, w1;
                ld_stream_256b_u8(row + k, w0, w1);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * K + k;
                        acc[t] += bf16_oct_dot(w0, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                        acc[t] += bf16_oct_dot(w1, *(const float4*)(xt + 8u), *(const float4*)(xt + 12u));
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float v = warp_sum(acc[t]);
                if (lane == 0u) s_red[t][warp] = v;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    router_logits[(uint64_t)t * NE + r] = s_red[t][0] + s_red[t][1] + s_red[t][2] + s_red[t][3];
                }
            }
        }
    }

    __syncthreads();
    __threadfence();
    __shared__ uint32_t s_is_last;
    if (tid == 0u) {
        s_is_last = (atomicAdd(&done_ctas[0], 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (tid == 0u) done_ctas[0] = 0u;

    __shared__ float sel_w[4][16];
    const uint32_t norm_k = (topk_norm_mode == 1 && NS > 8u) ? 8u : NS;

    /* Each warp t = 0..T-1 runs exact register-only softmax + top-K (for T<=4, all T tokens run in parallel!) */
    for (uint32_t t = warp; t < T; t += 4u) {
        const float* row = router_logits + (uint64_t)t * NE;
        float v[8];
        float mx = -FLT_MAX;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t e = lane + i * 32u;
            const float val = (e < NE) ? row[e] : -FLT_MAX;
            v[i] = val;
            mx = fmaxf(mx, val);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

        float ps = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t e = lane + i * 32u;
            const float ev = (e < NE) ? expf(v[i] - mx) : 0.0f;
            v[i] = ev;
            ps += ev;
        }
        const float inv_tot = fast_rcp_f32(warp_sum(ps));
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t e = lane + i * 32u;
            v[i] = (e < NE) ? (v[i] * inv_tot) : -1.0f;
        }

        float wsum = 0.0f;
        for (uint32_t s = 0; s < NS; ++s) {
            float best = -1.0f;
            uint32_t id = 0xffffffffu;
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t e = lane + i * 32u;
                if (v[i] > best) { best = v[i]; id = e; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffffu, best, off);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
                if (ob > best || (ob == best && oi < id)) { best = ob; id = oi; }
            }
            if ((id & 31u) == lane) {
                const uint32_t wi = id >> 5;
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    if (i == wi) v[i] = -1.0f;
                }
            }
            if (lane == 0u) {
                selected[(uint64_t)t * NS + s] = (int32_t)id;
                sel_w[warp][s] = best;
                if (s < norm_k) wsum += best;
            }
        }
        if (lane == 0u) {
            const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            for (uint32_t s = 0; s < NS; ++s) {
                weights[(uint64_t)t * NS + s] = sel_w[warp][s] * inv_w;
            }
        }
    }
}

static __global__ void moe_router_topk_kernel(
    int32_t* __restrict__ selected,
    float* __restrict__ weights,
    const float* __restrict__ logits,
    uint32_t NE, uint32_t NS, int topk_norm_mode)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ float p[512], maxima[256], red[32];
    __shared__ uint32_t ids[256];

    float mx = -FLT_MAX;
    for (uint32_t e = tid; e < NE; e += 256u) {
        mx = fmaxf(mx, logits[(uint64_t)t * NE + e]);
    }
    maxima[tid] = mx;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    mx = maxima[0];

    float ps = 0.0f;
    for (uint32_t e = tid; e < NE; e += 256u) {
        const float v = expf(logits[(uint64_t)t * NE + e] - mx);
        p[e] = v;
        ps += v;
    }
    const float total = block_sum(ps, red);
    for (uint32_t e = tid; e < NE; e += 256u) p[e] /= total;
    __syncthreads();

    for (uint32_t s = 0; s < NS; ++s) {
        float best = -1.0f;
        uint32_t id = 0xffffffffu;
        for (uint32_t e = tid; e < NE; e += 256u) {
            if (p[e] > best) {
                best = p[e];
                id = e;
            }
        }
        maxima[tid] = best;
        ids[tid] = id;
        __syncthreads();
        for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
            if (tid < stride &&
                (maxima[tid + stride] > maxima[tid] ||
                 (maxima[tid + stride] == maxima[tid] && ids[tid + stride] < ids[tid]))) {
                maxima[tid] = maxima[tid + stride];
                ids[tid] = ids[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0u) {
            selected[(uint64_t)t * NS + s] = (int32_t)ids[0];
            weights[(uint64_t)t * NS + s]  = maxima[0];
            p[ids[0]] = -1.0f;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const uint32_t norm_k = (topk_norm_mode == 1 && NS > 8u) ? 8u : NS;
        float wsum = 0.0f;
        for (uint32_t s = 0; s < norm_k; ++s) wsum += weights[(uint64_t)t * NS + s];
        red[0] = wsum > 0.0f ? (1.0f / wsum) : 1.0f;
    }
    __syncthreads();
    if (tid < NS) {
        weights[(uint64_t)t * NS + tid] *= red[0];
    }
}

/* Zero-kernel warp-ballot __match_any_sync expert deduplication for nslots <= 32 (T * NS <= 32).
 * Called by warp 0; writes unique expert IDs to uexp[0..nuniq-1] and slot bitmasks to umask[0..nuniq-1]. */
__device__ __forceinline__ void compact_unique_experts_32(
    const int32_t* __restrict__ selected, uint32_t nslots,
    int32_t* uexp, uint32_t* umask, uint32_t* nuniq)
{
    const uint32_t lane = threadIdx.x & 31u;
    const int32_t e = (lane < nslots) ? selected[lane] : -1;
    const uint32_t match = __match_any_sync(0xffffffffu, e);
    const bool is_first = (e >= 0) && ((__ffs((int)match) - 1) == (int)lane);
    const uint32_t ballot = __ballot_sync(0xffffffffu, is_first);
    if (is_first) {
        const uint32_t u = (uint32_t)__popc(ballot & ((1u << lane) - 1u));
        uexp[u] = e;
        umask[u] = match;
    }
    if (lane == 0u) *nuniq = (uint32_t)__popc(ballot);
}

/* Dual-ILP Fused NVFP4 Gate + Up + SwiGLU for T=1:
 * Loads activation x ONCE into float4 registers and interleaves gate + up FP4 weight loads & FMAs! */
static __global__ void __launch_bounds__(128, 10) moe_gate_up_swiglu_nvfp4_t1_kernel(
    float* __restrict__ mid,
    const float* __restrict__ x,
    const int32_t* __restrict__ selected,
    const uint8_t* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 4u + warp;
    const uint32_t slot = blockIdx.y;
    if (r >= FF || slot >= NS) return;

    const uint32_t e = (uint32_t)selected[slot];
    const uint64_t J = Ep >> 4;
    const uint64_t row_off = (uint64_t)e * exp_data_stride + (uint64_t)r * (Ep >> 1);
    const uint8_t* g_row = gate_data + row_off;
    const uint8_t* u_row = up_data   + row_off;
    const uint8_t* g_sb  = gate_bs + (uint64_t)e * exp_scale_stride;
    const uint8_t* u_sb  = up_bs   + (uint64_t)e * exp_scale_stride;
    const float g_gs = gate_sc[e];
    const float u_gs = up_sc[e];

    const uint64_t l2_pol = l2_evict_first_policy();
    float ag = 0.0f, au = 0.0f;
    for (uint32_t k = lane * 32u; k < E; k += 1024u) {
        const uint64_t j0 = k >> 4;
        const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, j0, J);
        const uint4 qg = ld_evict_first_u4(g_row + (k >> 1), l2_pol);
        const uint4 qu = ld_evict_first_u4(u_row + (k >> 1), l2_pol);
        const float2 sg = fp8x2_to_f32x2(ld_nc_u16(g_sb + sc_off));
        const float2 su = fp8x2_to_f32x2(ld_nc_u16(u_sb + sc_off));

        const float* xt = x + k;
        float pg_a = 0.0f, pu_a = 0.0f;
        { const float4 xv = *(const float4*)(xt + 0u);  pg_a += fp4_quad_dot_reg(qg.x, xv);       pu_a += fp4_quad_dot_reg(qu.x, xv); }
        { const float4 xv = *(const float4*)(xt + 4u);  pg_a += fp4_quad_dot_reg(qg.x >> 16, xv); pu_a += fp4_quad_dot_reg(qu.x >> 16, xv); }
        { const float4 xv = *(const float4*)(xt + 8u);  pg_a += fp4_quad_dot_reg(qg.y, xv);       pu_a += fp4_quad_dot_reg(qu.y, xv); }
        { const float4 xv = *(const float4*)(xt + 12u); pg_a += fp4_quad_dot_reg(qg.y >> 16, xv); pu_a += fp4_quad_dot_reg(qu.y >> 16, xv); }
        ag = fmaf(pg_a, sg.x, ag);
        au = fmaf(pu_a, su.x, au);

        float pg_b = 0.0f, pu_b = 0.0f;
        { const float4 xv = *(const float4*)(xt + 16u); pg_b += fp4_quad_dot_reg(qg.z, xv);       pu_b += fp4_quad_dot_reg(qu.z, xv); }
        { const float4 xv = *(const float4*)(xt + 20u); pg_b += fp4_quad_dot_reg(qg.z >> 16, xv); pu_b += fp4_quad_dot_reg(qu.z >> 16, xv); }
        { const float4 xv = *(const float4*)(xt + 24u); pg_b += fp4_quad_dot_reg(qg.w, xv);       pu_b += fp4_quad_dot_reg(qu.w, xv); }
        { const float4 xv = *(const float4*)(xt + 28u); pg_b += fp4_quad_dot_reg(qg.w >> 16, xv); pu_b += fp4_quad_dot_reg(qu.w >> 16, xv); }
        ag = fmaf(pg_b, sg.y, ag);
        au = fmaf(pu_b, su.y, au);
    }

    ag = warp_sum(ag) * g_gs;
    au = warp_sum(au) * u_gs;
    if (lane == 0u) {
        mid[(uint64_t)slot * FF + r] = dev_silu(ag) * au;
    }
}

/* Zero-kernel warp-ballot __match_any_sync deduplicated NVFP4 Gate + Up + SwiGLU for T=2..4 (MTP verify!).
 * Loads each unique active expert's gate+up weights ONCE across all matching tokens in its bitmask!
 * Grid = ((FF + 3) / 4, T * NS), Block = 128. */
template <int ROWS>
__global__ void __launch_bounds__(128) moe_gate_up_swiglu_nvfp4_dedup_kernel(
    float* __restrict__ mid,
    const float* __restrict__ x,
    const int32_t* __restrict__ selected,
    const uint8_t* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t T, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    __shared__ int32_t  s_uexp[32];
    __shared__ uint32_t s_umask[32];
    __shared__ uint32_t s_nuniq;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp == 0u) {
        compact_unique_experts_32(selected, T * NS, s_uexp, s_umask, &s_nuniq);
    }
    __syncthreads();

    const uint32_t u = blockIdx.y;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (u >= s_nuniq || r >= FF) return;

    const uint32_t e = (uint32_t)s_uexp[u];
    const uint32_t mask = s_umask[u];
    const uint64_t J = Ep >> 4;
    const uint64_t row_off = (uint64_t)e * exp_data_stride + (uint64_t)r * (Ep >> 1);
    const uint8_t* g_row = gate_data + row_off;
    const uint8_t* u_row = up_data   + row_off;
    const uint8_t* g_sb  = gate_bs + (uint64_t)e * exp_scale_stride;
    const uint8_t* u_sb  = up_bs   + (uint64_t)e * exp_scale_stride;
    const float g_gs = gate_sc[e];
    const float u_gs = up_sc[e];

    /* Build token active bitmask (bit t set iff any slot of token t uses expert e) */
    uint32_t tok_mask = 0u;
    const uint32_t slot_mask_1tok = (1u << NS) - 1u;
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T && ((mask >> (t * (int)NS)) & slot_mask_1tok) != 0u) {
            tok_mask |= (1u << t);
        }
    }

    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    const uint64_t l2_pol = l2_evict_first_policy();
    for (uint32_t k = lane * 32u; k < E; k += 1024u) {
        const uint64_t j0 = k >> 4;
        const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, j0, J);
        const uint4 qg = ld_evict_first_u4(g_row + (k >> 1), l2_pol);
        const uint4 qu = ld_evict_first_u4(u_row + (k >> 1), l2_pol);
        const uint16_t sg_u16 = ld_nc_u16(g_sb + sc_off);
        const uint16_t su_u16 = ld_nc_u16(u_sb + sc_off);

        if constexpr (ROWS >= 4) {
            uint32_t sg0, sg1, su0, su1;
            e4m3x2_to_bf16x2_pair_sm121(sg_u16, sg0, sg1);
            e4m3x2_to_bf16x2_pair_sm121(su_u16, su0, su1);
            auto accum_half = [&](uint32_t qw, uint32_t sc_bf16x2, float (&a)[ROWS], uint32_t koff) {
                uint32_t w0, w1, w2, w3;
                e2m1x8_scaled_to_bf16x2x4_sm121(qw, sc_bf16x2, w0, w1, w2, w3);
                const uint4 wv = make_uint4(w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (tok_mask & (1u << t)) {
                        const float* xt = x + (uint64_t)t * E + k + koff;
                        a[t] += bf16_oct_dot(wv, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                    }
                }
            };
            accum_half(qg.x, sg0, ag, 0u);
            accum_half(qg.y, sg0, ag, 8u);
            accum_half(qg.z, sg1, ag, 16u);
            accum_half(qg.w, sg1, ag, 24u);
            accum_half(qu.x, su0, au, 0u);
            accum_half(qu.y, su0, au, 8u);
            accum_half(qu.z, su1, au, 16u);
            accum_half(qu.w, su1, au, 24u);
        } else {
            const float2 sg = fp8x2_to_f32x2(sg_u16);
            const float2 su = fp8x2_to_f32x2(su_u16);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (tok_mask & (1u << t)) {
                    const float* xt = x + (uint64_t)t * E + k;
                    const float4 xa0 = *(const float4*)(xt + 0u),  xa1 = *(const float4*)(xt + 4u);
                    const float4 xa2 = *(const float4*)(xt + 8u),  xa3 = *(const float4*)(xt + 12u);
                    ag[t] = fmaf(fp4_block16_dot_reg(qg.x, qg.y, xa0, xa1, xa2, xa3), sg.x, ag[t]);
                    au[t] = fmaf(fp4_block16_dot_reg(qu.x, qu.y, xa0, xa1, xa2, xa3), su.x, au[t]);

                    const float4 xb0 = *(const float4*)(xt + 16u), xb1 = *(const float4*)(xt + 20u);
                    const float4 xb2 = *(const float4*)(xt + 24u), xb3 = *(const float4*)(xt + 28u);
                    ag[t] = fmaf(fp4_block16_dot_reg(qg.z, qg.w, xb0, xb1, xb2, xb3), sg.y, ag[t]);
                    au[t] = fmaf(fp4_block16_dot_reg(qu.z, qu.w, xb0, xb1, xb2, xb3), su.y, au[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (tok_mask & (1u << t)) {
            const float gv = warp_sum(ag[t]) * g_gs;
            const float uv = warp_sum(au[t]) * u_gs;
            if (lane == 0u) {
                const float val = dev_silu(gv) * uv;
                uint32_t km = (mask >> (t * (int)NS)) & slot_mask_1tok;
                while (km != 0u) {
                    const uint32_t s = (uint32_t)(__ffs((int)km) - 1);
                    km &= (km - 1u);
                    mid[((uint64_t)t * NS + s) * FF + r] = val;
                }
            }
        }
    }
}

/* Fused Decode MoE Gate + Up + SwiGLU (routed experts, generic dtype fallback) */
template <uint32_t DTYPE>
__global__ void moe_gate_up_swiglu_kernel(
    float* __restrict__ mid,
    const float* __restrict__ x,
    const int32_t* __restrict__ selected,
    const void* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const void* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t r    = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t slot = blockIdx.y;
    const uint32_t t    = blockIdx.z;
    if (r >= FF || slot >= NS) return;
    const uint32_t e = (uint32_t)selected[(uint64_t)t * NS + slot];
    const float* xt = x + (uint64_t)t * E;

    float g[1], u[1];
    warp_row_dot_multi<DTYPE, 1>(g, gate_data, gate_bs, gate_sc, xt, 1u, r, E, Ep, e, exp_data_stride, exp_scale_stride);
    warp_row_dot_multi<DTYPE, 1>(u, up_data,   up_bs,   up_sc,   xt, 1u, r, E, Ep, e, exp_data_stride, exp_scale_stride);
    if ((threadIdx.x & 31u) == 0u) {
        mid[((uint64_t)t * NS + slot) * FF + r] = dev_silu(g[0]) * u[0];
    }
}

/* Dual-ILP Fused Shared Expert NVFP4 Gate + Up + SwiGLU */
template <int ROWS>
__global__ void __launch_bounds__(128) moe_shared_gate_up_swiglu_nvfp4_kernel(
    float* __restrict__ sh_mid,
    const float* __restrict__ x,
    const uint8_t* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t T, uint32_t FF, uint32_t E, uint32_t Ep)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (r >= FF) return;

    const uint64_t J = Ep >> 4;
    const uint8_t* g_row = gate_data + (uint64_t)r * (Ep >> 1);
    const uint8_t* u_row = up_data   + (uint64_t)r * (Ep >> 1);
    const float g_gs = gate_sc[0];
    const float u_gs = up_sc[0];

    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    const uint64_t l2_pol = l2_evict_first_policy();
    for (uint32_t k = lane * 32u; k < E; k += 1024u) {
        const uint64_t j0 = k >> 4;
        const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, j0, J);
        const uint4 qg = ld_evict_first_u4(g_row + (k >> 1), l2_pol);
        const uint4 qu = ld_evict_first_u4(u_row + (k >> 1), l2_pol);
        const uint16_t sg_u16 = ld_nc_u16(gate_bs + sc_off);
        const uint16_t su_u16 = ld_nc_u16(up_bs + sc_off);

        if constexpr (ROWS >= 4) {
            uint32_t sg0, sg1, su0, su1;
            e4m3x2_to_bf16x2_pair_sm121(sg_u16, sg0, sg1);
            e4m3x2_to_bf16x2_pair_sm121(su_u16, su0, su1);
            auto accum_half = [&](uint32_t qw, uint32_t sc_bf16x2, float (&a)[ROWS], uint32_t koff) {
                uint32_t w0, w1, w2, w3;
                e2m1x8_scaled_to_bf16x2x4_sm121(qw, sc_bf16x2, w0, w1, w2, w3);
                const uint4 wv = make_uint4(w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * E + k + koff;
                        const float4 x0 = *(const float4*)(xt + 0u);
                        const float4 x1 = *(const float4*)(xt + 4u);
                        a[t] += bf16_oct_dot(wv, x0, x1);
                    }
                }
            };
            accum_half(qg.x, sg0, ag, 0u);
            accum_half(qg.y, sg0, ag, 8u);
            accum_half(qg.z, sg1, ag, 16u);
            accum_half(qg.w, sg1, ag, 24u);
            accum_half(qu.x, su0, au, 0u);
            accum_half(qu.y, su0, au, 8u);
            accum_half(qu.z, su1, au, 16u);
            accum_half(qu.w, su1, au, 24u);
        } else {
            const float2 sg = fp8x2_to_f32x2(sg_u16);
            const float2 su = fp8x2_to_f32x2(su_u16);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = x + (uint64_t)t * E + k;
                    const float4 xa0 = *(const float4*)(xt + 0u),  xa1 = *(const float4*)(xt + 4u);
                    const float4 xa2 = *(const float4*)(xt + 8u),  xa3 = *(const float4*)(xt + 12u);
                    ag[t] = fmaf(fp4_block16_dot_reg(qg.x, qg.y, xa0, xa1, xa2, xa3), sg.x, ag[t]);
                    au[t] = fmaf(fp4_block16_dot_reg(qu.x, qu.y, xa0, xa1, xa2, xa3), su.x, au[t]);

                    const float4 xb0 = *(const float4*)(xt + 16u), xb1 = *(const float4*)(xt + 20u);
                    const float4 xb2 = *(const float4*)(xt + 24u), xb3 = *(const float4*)(xt + 28u);
                    ag[t] = fmaf(fp4_block16_dot_reg(qg.z, qg.w, xb0, xb1, xb2, xb3), sg.y, ag[t]);
                    au[t] = fmaf(fp4_block16_dot_reg(qu.z, qu.w, xb0, xb1, xb2, xb3), su.y, au[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            const float gv = warp_sum(ag[t]) * g_gs;
            const float uv = warp_sum(au[t]) * u_gs;
            if (lane == 0u) sh_mid[(uint64_t)t * FF + r] = dev_silu(gv) * uv;
        }
    }
}

/* Dual-ILP Fused Shared Expert FP8_ROW Gate + Up + SwiGLU (T=1..3):
 * Reads activation x ONCE per K-step into registers and interleaves gate + up 128-bit ld_cs_u4 loads
 * with native Blackwell BF16 E4M3 unpack (replaces sequential 2-pass warp_row_dot_multi!). */
template <int ROWS>
static __global__ void __launch_bounds__(128) moe_shared_gate_up_swiglu_fp8_kernel(
    float* __restrict__ sh_mid,
    const float* __restrict__ x,
    const uint8_t* __restrict__ gate_data, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const float* __restrict__ up_sc,
    uint32_t T, uint32_t FF, uint32_t E)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (r >= FF) return;

    const uint8_t* g_row = gate_data + (uint64_t)r * E;
    const uint8_t* u_row = up_data   + (uint64_t)r * E;
    const float g_rs = gate_sc[r];
    const float u_rs = up_sc[r];

    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (uint32_t k = lane * 16u; k < E; k += 512u) {
        const uint4 wg = ld_cs_u4(g_row + k);
        const uint4 wu = ld_cs_u4(u_row + k);
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float* xt = x + (uint64_t)t * E + k;
                const float4 x0 = *(const float4*)(xt + 0u);
                const float4 x1 = *(const float4*)(xt + 4u);
                const float4 x2 = *(const float4*)(xt + 8u);
                const float4 x3 = *(const float4*)(xt + 12u);
                ag[t] += fp8_quad_dot(wg.x, x0) + fp8_quad_dot(wg.y, x1) +
                         fp8_quad_dot(wg.z, x2) + fp8_quad_dot(wg.w, x3);
                au[t] += fp8_quad_dot(wu.x, x0) + fp8_quad_dot(wu.y, x1) +
                         fp8_quad_dot(wu.z, x2) + fp8_quad_dot(wu.w, x3);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            const float gv = warp_sum(ag[t]) * g_rs;
            const float uv = warp_sum(au[t]) * u_rs;
            if (lane == 0u) sh_mid[(uint64_t)t * FF + r] = dev_silu(gv) * uv;
        }
    }
}

/* Fused Shared Expert Gate + Up + SwiGLU (generic dtype fallback) */
template <uint32_t DTYPE, int ROWS>
__global__ void moe_shared_gate_up_swiglu_kernel(
    float* __restrict__ sh_mid,
    const float* __restrict__ x,
    const void* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const void* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t T, uint32_t FF, uint32_t E, uint32_t Ep)
{
    const uint32_t r = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (r >= FF) return;
    float g[ROWS], u[ROWS];
    warp_row_dot_multi<DTYPE, ROWS>(g, gate_data, gate_bs, gate_sc, x, T, r, E, Ep);
    warp_row_dot_multi<DTYPE, ROWS>(u, up_data,   up_bs,   up_sc,   x, T, r, E, Ep);
    if ((threadIdx.x & 31u) == 0u) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) sh_mid[(uint64_t)t * FF + r] = dev_silu(g[t]) * u[t];
        }
    }
}

/* 2-rows-per-warp + software-prefetched NVFP4/{NVFP4,FP8_ROW} MoE Down + Reduce + Shared + HC Inject (T=1, FF=512):
 * Each warp computes 2 consecutive rows {r0, r0+1} sharing register-cached mid[slot] float4 activations
 * and overlapping next-expert weight prefetch with current-expert FMA!
 * Grid = (E + 7) / 8, Block = 128. */
template <uint32_t SH_DTYPE>
static __global__ void __launch_bounds__(128, 10) moe_down_reduce_hc_nvfp4_t1_kernel(
    float* __restrict__ R,
    const float* __restrict__ mid,
    const float* __restrict__ sh_mid,
    const int32_t* __restrict__ selected,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const uint8_t* __restrict__ down_data, const uint8_t* __restrict__ down_bs, const float* __restrict__ down_sc,
    const uint8_t* __restrict__ sh_data,   const uint8_t* __restrict__ sh_bs,   const float* __restrict__ sh_sc,
    uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t sh_FFp, uint32_t hc,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= E) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < E);

    const uint64_t J = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint32_t k = lane * 16u; /* All 32 lanes active on FF=512! */
    const uint64_t j0 = k >> 4;
    const uint64_t sc_off0 = q4gb10_nvfp4_scale_offset(r0, j0, J);
    const uint64_t sc_off1 = has_r1 ? q4gb10_nvfp4_scale_offset(r1, j0, J) : sc_off0;

    float tot0 = 0.0f, tot1 = 0.0f;

    /* Prefetch slot 0 */
    const uint64_t l2_pol = l2_evict_first_policy();
    uint32_t cur_e = (uint32_t)selected[0];
    uint2 q0 = ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
    uint2 q1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : q0;
    float s0 = e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off0]);
    float s1 = has_r1 ? e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off1]) : 0.0f;
    float gs = down_sc[cur_e];
    float rw = router_w[0];

    for (uint32_t slot = 0; slot < NS; ++slot) {
        const float* mt = mid + (uint64_t)slot * FF + k;

        /* Software-prefetch next slot while computing current slot */
        uint2 nq0 = q0, nq1 = q1;
        float ns0 = 0.0f, ns1 = 0.0f, ngs = 0.0f, nrw = 0.0f;
        if (slot + 1u < NS) {
            const uint32_t ne = (uint32_t)selected[slot + 1u];
            nq0 = ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
            nq1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : nq0;
            ns0 = e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off0]);
            ns1 = has_r1 ? e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off1]) : 0.0f;
            ngs = down_sc[ne];
            nrw = router_w[slot + 1u];
        }

        const float w_scale = rw * gs;
        float p0 = 0.0f, p1 = 0.0f;
        { const float4 xv = *(const float4*)(mt + 0u);  p0 += fp4_quad_dot_reg(q0.x, xv);       if (has_r1) p1 += fp4_quad_dot_reg(q1.x, xv); }
        { const float4 xv = *(const float4*)(mt + 4u);  p0 += fp4_quad_dot_reg(q0.x >> 16, xv); if (has_r1) p1 += fp4_quad_dot_reg(q1.x >> 16, xv); }
        { const float4 xv = *(const float4*)(mt + 8u);  p0 += fp4_quad_dot_reg(q0.y, xv);       if (has_r1) p1 += fp4_quad_dot_reg(q1.y, xv); }
        { const float4 xv = *(const float4*)(mt + 12u); p0 += fp4_quad_dot_reg(q0.y >> 16, xv); if (has_r1) p1 += fp4_quad_dot_reg(q1.y >> 16, xv); }
        tot0 = fmaf(p0, s0 * w_scale, tot0);
        if (has_r1) tot1 = fmaf(p1, s1 * w_scale, tot1);
        q0 = nq0; q1 = nq1; s0 = ns0; s1 = ns1; gs = ngs; rw = nrw;
    }

    /* Shared expert down (NVFP4 or FP8_ROW, same 2-row-per-warp pattern!) */
    {
        const float sh_g = dev_sigmoid(sh_gate_logit[0]);
        const float* smt = sh_mid + k;
        if constexpr (SH_DTYPE == Q4GB10_DTYPE_NVFP4) {
            const uint64_t sh_J = sh_FFp >> 4;
            const uint64_t sh_rb = sh_FFp >> 1;
            const uint2 sq0 = ld_stream_256b_u2(sh_data + (uint64_t)r0 * sh_rb + (k >> 1));
            const uint2 sq1 = has_r1 ? ld_stream_256b_u2(sh_data + (uint64_t)r1 * sh_rb + (k >> 1)) : sq0;
            const float ss0 = e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r0, j0, sh_J)]);
            const float ss1 = has_r1 ? e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r1, j0, sh_J)]) : 0.0f;
            const float sh_w = sh_g * sh_sc[0];
            float p0 = 0.0f, p1 = 0.0f;
            { const float4 xv = *(const float4*)(smt + 0u);  p0 += fp4_quad_dot_reg(sq0.x, xv);       if (has_r1) p1 += fp4_quad_dot_reg(sq1.x, xv); }
            { const float4 xv = *(const float4*)(smt + 4u);  p0 += fp4_quad_dot_reg(sq0.x >> 16, xv); if (has_r1) p1 += fp4_quad_dot_reg(sq1.x >> 16, xv); }
            { const float4 xv = *(const float4*)(smt + 8u);  p0 += fp4_quad_dot_reg(sq0.y, xv);       if (has_r1) p1 += fp4_quad_dot_reg(sq1.y, xv); }
            { const float4 xv = *(const float4*)(smt + 12u); p0 += fp4_quad_dot_reg(sq0.y >> 16, xv); if (has_r1) p1 += fp4_quad_dot_reg(sq1.y >> 16, xv); }
            tot0 = fmaf(p0, ss0 * sh_w, tot0);
            if (has_r1) tot1 = fmaf(p1, ss1 * sh_w, tot1);
        } else if constexpr (SH_DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            const uint4 sq0 = ld_cs_u4(sh_data + (uint64_t)r0 * FF + k);
            const uint4 sq1 = has_r1 ? ld_cs_u4(sh_data + (uint64_t)r1 * FF + k) : sq0;
            float d0 = 0.0f, d1 = 0.0f;
            { const float4 xv = *(const float4*)(smt + 0u);  d0 += fp8_quad_dot(sq0.x, xv); if (has_r1) d1 += fp8_quad_dot(sq1.x, xv); }
            { const float4 xv = *(const float4*)(smt + 4u);  d0 += fp8_quad_dot(sq0.y, xv); if (has_r1) d1 += fp8_quad_dot(sq1.y, xv); }
            { const float4 xv = *(const float4*)(smt + 8u);  d0 += fp8_quad_dot(sq0.z, xv); if (has_r1) d1 += fp8_quad_dot(sq1.z, xv); }
            { const float4 xv = *(const float4*)(smt + 12u); d0 += fp8_quad_dot(sq0.w, xv); if (has_r1) d1 += fp8_quad_dot(sq1.w, xv); }
            tot0 = fmaf(d0, sh_g * sh_sc[r0], tot0);
            if (has_r1) tot1 = fmaf(d1, sh_g * sh_sc[r1], tot1);
        }
    }

    tot0 = warp_sum(tot0);
    tot1 = has_r1 ? warp_sum(tot1) : 0.0f;
    if (lane == 0u) {
        const float inv_hc = 1.0f / (float)hc;
        for (uint32_t s = 0; s < hc; ++s) {
            const float w_inj = 2.0f * dev_sigmoid(inj_logits[s] * inv_hc);
            R[(uint64_t)s * E + r0] += w_inj * tot0;
            if (has_r1) R[(uint64_t)s * E + r1] += w_inj * tot1;
        }
    }
}

/* Zero-kernel warp-ballot __match_any_sync deduplicated NVFP4/{NVFP4,FP8_ROW} MoE Down + Reduce + Shared + HC Inject (T=2..4)!
 * Loads each unique active expert's down weights ONCE across all tokens sharing that expert! */
template <int ROWS, uint32_t SH_DTYPE>
__global__ void __launch_bounds__(128) moe_down_reduce_hc_nvfp4_dedup_kernel(
    float* __restrict__ R,
    const float* __restrict__ mid,
    const float* __restrict__ sh_mid,
    const int32_t* __restrict__ selected,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const uint8_t* __restrict__ down_data, const uint8_t* __restrict__ down_bs, const float* __restrict__ down_sc,
    const uint8_t* __restrict__ sh_data,   const uint8_t* __restrict__ sh_bs,   const float* __restrict__ sh_sc,
    uint32_t T, uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t sh_FFp, uint32_t hc,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    __shared__ int32_t  s_uexp[32];
    __shared__ uint32_t s_umask[32];
    __shared__ uint32_t s_nuniq;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp == 0u) {
        compact_unique_experts_32(selected, T * NS, s_uexp, s_umask, &s_nuniq);
    }
    __syncthreads();

    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= E) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < E);

    const uint64_t J = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint32_t k = lane * 16u;
    const uint64_t j0 = k >> 4;
    const uint64_t sc_off0 = q4gb10_nvfp4_scale_offset(r0, j0, J);
    const uint64_t sc_off1 = has_r1 ? q4gb10_nvfp4_scale_offset(r1, j0, J) : sc_off0;

    float tot0[ROWS], tot1[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) { tot0[t] = 0.0f; tot1[t] = 0.0f; }

    const uint32_t nu = s_nuniq;
    const uint64_t l2_pol = l2_evict_first_policy();
    if (nu > 0u) {
        uint32_t cur_e = (uint32_t)s_uexp[0];
        uint2 q0 = ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
        uint2 q1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : q0;
        float s0 = e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off0]) * down_sc[cur_e];
        float s1 = has_r1 ? (e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off1]) * down_sc[cur_e]) : 0.0f;

        for (uint32_t u = 0; u < nu; ++u) {
            uint32_t mask = s_umask[u];
            uint2 nq0 = q0, nq1 = q1;
            float ns0 = 0.0f, ns1 = 0.0f;
            if (u + 1u < nu) {
                const uint32_t ne = (uint32_t)s_uexp[u + 1u];
                nq0 = ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
                nq1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : nq0;
                const float ngs = down_sc[ne];
                ns0 = e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off0]) * ngs;
                ns1 = has_r1 ? (e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off1]) * ngs) : 0.0f;
            }
            while (mask != 0u) {
                const uint32_t flat = (uint32_t)(__ffs((int)mask) - 1);
                mask &= (mask - 1u);
                const uint32_t t = flat / NS;
                const float rw = router_w[flat];
                const float* mt = mid + (uint64_t)flat * FF + k;
                const float d0 = fp4_block16_dot(q0.x, q0.y, mt) * (s0 * rw);
                const float d1 = has_r1 ? (fp4_block16_dot(q1.x, q1.y, mt) * (s1 * rw)) : 0.0f;
                #pragma unroll
                for (int ti = 0; ti < ROWS; ++ti) {
                    if ((uint32_t)ti == t) { tot0[ti] += d0; tot1[ti] += d1; }
                }
            }
            q0 = nq0; q1 = nq1; s0 = ns0; s1 = ns1;
        }
    }

    /* Shared expert down across all T tokens */
    if constexpr (SH_DTYPE == Q4GB10_DTYPE_NVFP4) {
        const uint64_t sh_J = sh_FFp >> 4;
        const uint64_t sh_rb = sh_FFp >> 1;
        const uint2 sq0 = ld_stream_256b_u2(sh_data + (uint64_t)r0 * sh_rb + (k >> 1));
        const uint2 sq1 = has_r1 ? ld_stream_256b_u2(sh_data + (uint64_t)r1 * sh_rb + (k >> 1)) : sq0;
        const float ss0 = e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r0, j0, sh_J)]) * sh_sc[0];
        const float ss1 = has_r1 ? (e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r1, j0, sh_J)]) * sh_sc[0]) : 0.0f;
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float sh_g = fast_sigmoid_f32(sh_gate_logit[t]);
                const float* smt = sh_mid + (uint64_t)t * FF + k;
                const float4 x0 = *(const float4*)(smt + 0u),  x1 = *(const float4*)(smt + 4u);
                const float4 x2 = *(const float4*)(smt + 8u),  x3 = *(const float4*)(smt + 12u);
                tot0[t] = fmaf(fp4_block16_dot_reg(sq0.x, sq0.y, x0, x1, x2, x3), ss0 * sh_g, tot0[t]);
                if (has_r1) tot1[t] = fmaf(fp4_block16_dot_reg(sq1.x, sq1.y, x0, x1, x2, x3), ss1 * sh_g, tot1[t]);
            }
        }
    } else if constexpr (SH_DTYPE == Q4GB10_DTYPE_FP8_ROW) {
        const uint4 sq0 = ld_cs_u4(sh_data + (uint64_t)r0 * FF + k);
        const float sr0 = sh_sc[r0];
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float sh_g = fast_sigmoid_f32(sh_gate_logit[t]);
                const float* smt = sh_mid + (uint64_t)t * FF + k;
                const float d0 = fp8_quad_dot(sq0.x, *(const float4*)(smt + 0u))
                               + fp8_quad_dot(sq0.y, *(const float4*)(smt + 4u))
                               + fp8_quad_dot(sq0.z, *(const float4*)(smt + 8u))
                               + fp8_quad_dot(sq0.w, *(const float4*)(smt + 12u));
                tot0[t] = fmaf(d0, sr0 * sh_g, tot0[t]);
            }
        }
        if (has_r1) {
            const uint4 sq1 = ld_cs_u4(sh_data + (uint64_t)r1 * FF + k);
            const float sr1 = sh_sc[r1];
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float sh_g = fast_sigmoid_f32(sh_gate_logit[t]);
                    const float* smt = sh_mid + (uint64_t)t * FF + k;
                    const float d1 = fp8_quad_dot(sq1.x, *(const float4*)(smt + 0u))
                                   + fp8_quad_dot(sq1.y, *(const float4*)(smt + 4u))
                                   + fp8_quad_dot(sq1.z, *(const float4*)(smt + 8u))
                                   + fp8_quad_dot(sq1.w, *(const float4*)(smt + 12u));
                    tot1[t] = fmaf(d1, sr1 * sh_g, tot1[t]);
                }
            }
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            const float v0 = warp_sum(tot0[t]);
            const float v1 = has_r1 ? warp_sum(tot1[t]) : 0.0f;
            if (lane == 0u) {
                for (uint32_t s = 0; s < hc; ++s) {
                    const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] * inv_hc);
                    R[((uint64_t)t * hc + s) * E + r0] += w_inj * v0;
                    if (has_r1) R[((uint64_t)t * hc + s) * E + r1] += w_inj * v1;
                }
            }
        }
    }
}

/*
 * Fused Decode MoE Down + Router-Weighted Reduce + Shared Down + HC Stream Inject! (generic fallback)
 */
template <uint32_t EXP_DTYPE, uint32_t SH_DTYPE>
__global__ void moe_down_reduce_hc_kernel(
    float* __restrict__ R,
    const float* __restrict__ mid,
    const float* __restrict__ sh_mid,
    const int32_t* __restrict__ selected,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const void* __restrict__ down_data, const uint8_t* __restrict__ down_bs, const float* __restrict__ down_sc,
    const void* __restrict__ sh_data,   const uint8_t* __restrict__ sh_bs,   const float* __restrict__ sh_sc,
    uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t sh_FFp, uint32_t hc,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t r = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    if (r >= E) return;

    float total = 0.0f;
    for (uint32_t slot = 0; slot < NS; ++slot) {
        const uint32_t e = (uint32_t)selected[(uint64_t)t * NS + slot];
        const float w = router_w[(uint64_t)t * NS + slot];
        const float* mt = mid + ((uint64_t)t * NS + slot) * FF;
        float y[1];
        warp_row_dot_multi<EXP_DTYPE, 1>(y, down_data, down_bs, down_sc, mt, 1u, r, FF, FFp, e, exp_data_stride, exp_scale_stride);
        total += w * y[0];
    }
    {
        float ysh[1];
        warp_row_dot_multi<SH_DTYPE, 1>(ysh, sh_data, sh_bs, sh_sc, sh_mid + (uint64_t)t * FF, 1u, r, FF, sh_FFp);
        total += dev_sigmoid(sh_gate_logit[t]) * ysh[0];
    }
    if ((threadIdx.x & 31u) == 0u) {
        for (uint32_t s = 0; s < hc; ++s) {
            const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] / (float)hc);
            R[((uint64_t)t * hc + s) * E + r] += w_inj * total;
        }
    }
}

/* Prefill MoE helpers: expert routing lists + hot-first descending exp_meta bitonic sort + grouped kernels */
static __global__ void moe_build_lists_kernel(
    int32_t* __restrict__ lists,
    int32_t* __restrict__ counts,
    const int32_t* __restrict__ selected,
    uint32_t pairs, uint32_t NE, uint32_t cap,
    uint32_t* __restrict__ exp_meta,
    uint32_t* __restrict__ exp_off,
    uint32_t n_chunk)
{
    __shared__ uint32_t counters[512];
    __shared__ uint32_t s_sort[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < NE; e += blockDim.x) counters[e] = 0u;
    __syncthreads();
    for (uint32_t p = tid; p < pairs; p += blockDim.x) {
        const uint32_t e = (uint32_t)selected[p];
        if (e < NE) {
            const uint32_t i = atomicAdd(&counters[e], 1u);
            if (i < cap) lists[(uint64_t)e * cap + i] = (int32_t)p;
        }
    }
    __syncthreads();
    for (uint32_t e = tid; e < NE; e += blockDim.x) {
        counts[e] = (int32_t)min(counters[e], cap);
    }
    if (exp_meta != nullptr) {
        if (NE <= 256u) {
            const uint32_t c = (tid < NE) ? min(counters[tid], cap) : 0u;
            /* Pack (cnt << 9) | (255 - e): descending sort puts hottest experts first, ascending e on ties! */
            s_sort[tid] = (tid < NE) ? ((c << 9) | (255u - tid)) : 0u;
            __syncthreads();
            for (uint32_t k = 2u; k <= 256u; k <<= 1) {
                for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                    const uint32_t ixj = tid ^ j;
                    if (ixj > tid) {
                        const uint32_t a = s_sort[tid];
                        const uint32_t b = s_sort[ixj];
                        const bool desc = ((tid & k) == 0u);
                        if (desc ? (a < b) : (a > b)) {
                            s_sort[tid] = b;
                            s_sort[ixj] = a;
                        }
                    }
                    __syncthreads();
                }
            }
            if (n_chunk > 0u) {
                /* Emit split-N hot-first worklist: consecutive chunks of the same hot expert
                 * run concurrently on adjacent SMs (sharing weights in L2!) with ZERO tail stragglers! */
                __syncthreads();
                if (tid == 0u) {
                    uint32_t acc = 0u;
                    uint32_t n_work = 0u;
                    for (uint32_t i = 0u; i < NE; ++i) {
                        const uint32_t e = 255u - (s_sort[i] & 255u);
                        const uint32_t c = s_sort[i] >> 9;
                        if (exp_off != nullptr) exp_off[e] = acc;
                        acc += c;
                        for (uint32_t n0 = 0u; n0 < c; n0 += n_chunk) {
                            exp_meta[1u + n_work++] = (e & 0xFFFFu) | ((n0 >> 7) << 16);
                        }
                    }
                    exp_meta[0] = n_work;
                }
            } else {
                if (tid < NE) {
                    exp_meta[1u + tid] = 255u - (s_sort[tid] & 255u);
                    const uint32_t c_cur = s_sort[tid] >> 9;
                    const uint32_t c_nxt = (tid + 1u < NE) ? (s_sort[tid + 1u] >> 9) : 0u;
                    if (c_cur > 0u && c_nxt == 0u) exp_meta[0] = tid + 1u;
                    else if (tid == 0u && c_cur == 0u) exp_meta[0] = 0u;
                }
                if (exp_off != nullptr) {
                    /* Pack expert-contiguous mid rows in hot-first order (sequential physical memory across waves!) */
                    __syncthreads();
                    if (tid == 0u) {
                        uint32_t acc = 0u;
                        for (uint32_t i = 0u; i < NE; ++i) {
                            const uint32_t e = 255u - (s_sort[i] & 255u);
                            exp_off[e] = acc;
                            acc += (s_sort[i] >> 9);
                        }
                    }
                }
            }
        } else {
            if (tid == 0u) {
                exp_meta[0] = NE;
                if (exp_off != nullptr) {
                    uint32_t acc = 0u;
                    for (uint32_t e = 0u; e < NE; ++e) {
                        exp_off[e] = acc;
                        acc += min(counters[e], cap);
                    }
                }
            }
            for (uint32_t e = tid; e < NE; e += blockDim.x) exp_meta[1u + e] = e;
        }
    } else if (exp_off != nullptr) {
        if (tid == 0u) {
            uint32_t acc = 0u;
            for (uint32_t e = 0u; e < NE; ++e) {
                exp_off[e] = acc;
                acc += min(counters[e], cap);
            }
        }
    }
}

/* ============================================================================
 * Native Blackwell SM121 W4A4 NVFP4 Block-Scaled Tensor-Core Grouped MoE Prefill
 * Uses hardware mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
 * (~490 TFLOPS, 0 unpack/LUT overhead, 0 local spills, K_TILE=128, N_TILE=64!).
 * Per-token dynamic global scale + per-16-elem UE4M3 block scales preserves full
 * dynamic range per token (zero cross-token outlier crushing!).
 * ============================================================================ */

template <uint16_t TID_B = 0u>
__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    const uint16_t bidA = 0, tidA = 0, bidB = 0, tidB = TID_B;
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

static __device__ __forceinline__ void st_cs_u2(void* ptr, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

static __device__ __forceinline__ void st_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

/* Per-token FP32 -> row-major NVFP4 E2M1 + linear UE4M3 block-16 scales + per-token FP32 global scale.
 * 1 block of 128 threads per row (each thread quantizes K/128 blocks of 16 elements; K=2048 -> 1 blk/thr!). */
static __global__ void __launch_bounds__(128) quant_f32_to_nvfp4_pertoken_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    float* __restrict__ dst_gsc,
    const float* __restrict__ src,
    uint32_t nrows, uint32_t K)
{
    const uint32_t r = blockIdx.x;
    if (r >= nrows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t J = K >> 4;
    const float* srow = src + (uint64_t)r * K;
    uint8_t* qrow = dst_q + (uint64_t)r * (K >> 1);
    uint8_t* sfrow = dst_sf + (uint64_t)r * J;
    __shared__ float smem[4];

    if (K == 2048u) {
        const float* xp = srow + (uint64_t)tid * 16u;
        const float4 x0 = *(const float4*)(xp + 0u);
        const float4 x1 = *(const float4*)(xp + 4u);
        const float4 x2 = *(const float4*)(xp + 8u);
        const float4 x3 = *(const float4*)(xp + 12u);
        float bmax = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));
        float rmax = bmax;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
        if ((tid & 31u) == 0u) smem[tid >> 5] = rmax;
        __syncthreads();
        if (tid == 0u) {
            const float mx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
            const float g = mx * (1.0f / (6.0f * 448.0f));
            smem[0] = (g > 1e-30f) ? g : 1.0f;
            dst_gsc[r] = smem[0];
        }
        __syncthreads();
        if (bmax <= 0.0f) {
            sfrow[tid] = 0u;
            ((uint2*)qrow)[tid] = make_uint2(0u, 0u);
            return;
        }
        const float g_x = smem[0];
        uint8_t sc = dev_float_to_ue4m3_rn((bmax * (1.0f / 6.0f)) / g_x);
        if (sc == 0u) sc = 1u;
        sfrow[tid] = sc;
        const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.x * inv_gs, x0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.z * inv_gs, x0.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.x * inv_gs, x1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.z * inv_gs, x1.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.x * inv_gs, x2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.z * inv_gs, x2.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.x * inv_gs, x3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.z * inv_gs, x3.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        ((uint2*)qrow)[tid] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                         b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
        return;
    }

    float rmax = 0.0f;
    for (uint32_t j = tid; j < J; j += 128u) {
        const float* xp = srow + (uint64_t)j * 16u;
        const float4 x0 = *(const float4*)(xp + 0u), x1 = *(const float4*)(xp + 4u);
        const float4 x2 = *(const float4*)(xp + 8u), x3 = *(const float4*)(xp + 12u);
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    if ((tid & 31u) == 0u) smem[tid >> 5] = rmax;
    __syncthreads();
    if (tid == 0u) {
        const float mx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        const float g = mx * (1.0f / (6.0f * 448.0f));
        smem[0] = (g > 1e-30f) ? g : 1.0f;
        dst_gsc[r] = smem[0];
    }
    __syncthreads();
    const float g_x = smem[0];
    for (uint32_t j = tid; j < J; j += 128u) {
        const float* xp = srow + (uint64_t)j * 16u;
        const float4 x0 = *(const float4*)(xp + 0u), x1 = *(const float4*)(xp + 4u);
        const float4 x2 = *(const float4*)(xp + 8u), x3 = *(const float4*)(xp + 12u);
        float bmax = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));
        if (bmax <= 0.0f) {
            sfrow[j] = 0u;
            ((uint2*)qrow)[j] = make_uint2(0u, 0u);
            continue;
        }
        uint8_t sc = dev_float_to_ue4m3_rn((bmax * (1.0f / 6.0f)) / g_x);
        if (sc == 0u) sc = 1u;
        sfrow[j] = sc;
        const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.x * inv_gs, x0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.z * inv_gs, x0.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.x * inv_gs, x1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.z * inv_gs, x1.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.x * inv_gs, x2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.z * inv_gs, x2.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.x * inv_gs, x3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.z * inv_gs, x3.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        ((uint2*)qrow)[j] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                       b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    }
}

/* Per-token FP16 -> row-major NVFP4 E2M1 + linear UE4M3 block-16 scales + per-token FP32 global scale.
 * For FF=512: 1 warp (32 threads) per row, 4 rows/CTA (128 threads/CTA), 1 block of 16 FP16s/lane -> 1-pass! */
static __global__ void __launch_bounds__(128) quant_f16_to_nvfp4_pertoken_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    float* __restrict__ dst_gsc,
    const __half* __restrict__ src,
    uint32_t nrows, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (r >= nrows) return;
    const uint32_t J = K >> 4;
    const __half* srow = src + (uint64_t)r * K;
    uint8_t* qrow = dst_q + (uint64_t)r * (K >> 1);
    uint8_t* sfrow = dst_sf + (uint64_t)r * J;

    if (K == 512u) {
        const uint64_t ef_pol = l2_evict_first_policy();
        uint4 h0, h1;
        ld_evict_first_256b_u8(srow + lane * 16u, ef_pol, h0, h1);
        const float2 a0 = __half22float2(*(const __half2*)&h0.x);
        const float2 a1 = __half22float2(*(const __half2*)&h0.y);
        const float2 a2 = __half22float2(*(const __half2*)&h0.z);
        const float2 a3 = __half22float2(*(const __half2*)&h0.w);
        const float2 a4 = __half22float2(*(const __half2*)&h1.x);
        const float2 a5 = __half22float2(*(const __half2*)&h1.y);
        const float2 a6 = __half22float2(*(const __half2*)&h1.z);
        const float2 a7 = __half22float2(*(const __half2*)&h1.w);
        float bmax = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a4.x), fabsf(a4.y)), fmaxf(fabsf(a5.x), fabsf(a5.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a6.x), fabsf(a6.y)), fmaxf(fabsf(a7.x), fabsf(a7.y))));
        float rmax = bmax;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
        const float g_x = (rmax * (1.0f / (6.0f * 448.0f)) > 1e-30f) ? (rmax * (1.0f / (6.0f * 448.0f))) : 1.0f;
        if (lane == 0u) dst_gsc[r] = g_x;
        if (bmax <= 0.0f) {
            sfrow[lane] = 0u;
            st_cs_u2(((uint2*)qrow) + lane, make_uint2(0u, 0u));
            return;
        }
        uint8_t sc = dev_float_to_ue4m3_rn((bmax * (1.0f / 6.0f)) / g_x);
        if (sc == 0u) sc = 1u;
        sfrow[lane] = sc;
        const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a0.x * inv_gs, a0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a1.x * inv_gs, a1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a2.x * inv_gs, a2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a3.x * inv_gs, a3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a4.x * inv_gs, a4.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a5.x * inv_gs, a5.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a6.x * inv_gs, a6.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a7.x * inv_gs, a7.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        st_cs_u2(((uint2*)qrow) + lane, make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                                    b4 | (b5 << 8) | (b6 << 16) | (b7 << 24)));
        return;
    }

    float rmax = 0.0f;
    for (uint32_t j = lane; j < J; j += 32u) {
        const uint4* hp = (const uint4*)(srow + (uint64_t)j * 16u);
        const uint4 h0 = hp[0], h1 = hp[1];
        const float2 a0 = __half22float2(*(const __half2*)&h0.x), a1 = __half22float2(*(const __half2*)&h0.y);
        const float2 a2 = __half22float2(*(const __half2*)&h0.z), a3 = __half22float2(*(const __half2*)&h0.w);
        const float2 a4 = __half22float2(*(const __half2*)&h1.x), a5 = __half22float2(*(const __half2*)&h1.y);
        const float2 a6 = __half22float2(*(const __half2*)&h1.z), a7 = __half22float2(*(const __half2*)&h1.w);
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(a4.x), fabsf(a4.y)), fmaxf(fabsf(a5.x), fabsf(a5.y))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(a6.x), fabsf(a6.y)), fmaxf(fabsf(a7.x), fabsf(a7.y))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    const float g_x = (rmax * (1.0f / (6.0f * 448.0f)) > 1e-30f) ? (rmax * (1.0f / (6.0f * 448.0f))) : 1.0f;
    if (lane == 0u) dst_gsc[r] = g_x;
    for (uint32_t j = lane; j < J; j += 32u) {
        const uint4* hp = (const uint4*)(srow + (uint64_t)j * 16u);
        const uint4 h0 = hp[0], h1 = hp[1];
        const float2 a0 = __half22float2(*(const __half2*)&h0.x), a1 = __half22float2(*(const __half2*)&h0.y);
        const float2 a2 = __half22float2(*(const __half2*)&h0.z), a3 = __half22float2(*(const __half2*)&h0.w);
        const float2 a4 = __half22float2(*(const __half2*)&h1.x), a5 = __half22float2(*(const __half2*)&h1.y);
        const float2 a6 = __half22float2(*(const __half2*)&h1.z), a7 = __half22float2(*(const __half2*)&h1.w);
        float bmax = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a4.x), fabsf(a4.y)), fmaxf(fabsf(a5.x), fabsf(a5.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a6.x), fabsf(a6.y)), fmaxf(fabsf(a7.x), fabsf(a7.y))));
        if (bmax <= 0.0f) { sfrow[j] = 0u; ((uint2*)qrow)[j] = make_uint2(0u, 0u); continue; }
        uint8_t sc = dev_float_to_ue4m3_rn((bmax * (1.0f / 6.0f)) / g_x);
        if (sc == 0u) sc = 1u;
        sfrow[j] = sc;
        const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a0.x * inv_gs, a0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a1.x * inv_gs, a1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a2.x * inv_gs, a2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a3.x * inv_gs, a3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a4.x * inv_gs, a4.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a5.x * inv_gs, a5.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a6.x * inv_gs, a6.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a7.x * inv_gs, a7.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        ((uint2*)qrow)[j] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                       b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    }
}

/* Native Blackwell NVFP4 m16n8k64 Fused Gate + Up + SwiGLU (M_TILE=64, N_TILE=64, K_TILE=128, Block=256!)
 * Grid = ((FF + 63) / 64, NE), Block = 256 (4 gate + 4 up warps). 1x uint4 x_q load/thread! ZERO spills! */
/* Native Blackwell NVFP4 m16n8k64 MoE Gate+Up+SwiGLU (M_TILE=64, N_TILE=128, K_TILE=128, Block=256!)
 * - Preserves 100% in-CTA L2 weight reuse across n0 tiles + hot-first expert scheduling
 * - Stride-20 SMEM activation tile (16B STS.128 + 0-way MMA bank conflicts)
 * - FUSE_NVFP4=true quantizes 64 cols (4x block-16) directly to mid_q/mid_sf (eliminates mid_f16 + quant kernel!) */
__device__ __forceinline__ uint4 ld_nc_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_nc_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ld_nc_256b_u8(const void* ptr, uint4& lo, uint4& hi) {
    asm volatile("ld.global.nc.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
}

__device__ __forceinline__ void moe_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void moe_transpose_w_k128(
    const uint4& w, uint32_t tid4,
    uint32_t& ks0_lo, uint32_t& ks0_hi, uint32_t& ks1_lo, uint32_t& ks1_hi)
{
    const bool odd = (tid4 & 1u) != 0u;
    const uint32_t s0_a = odd ? w.x : w.y;
    const uint32_t s0_b = odd ? w.z : w.w;
    const uint32_t p0_a = __shfl_xor_sync(0xffffffffu, s0_a, 1);
    const uint32_t p0_b = __shfl_xor_sync(0xffffffffu, s0_b, 1);
    const uint32_t t0 = odd ? p0_a : w.x;
    const uint32_t t1 = odd ? w.y  : p0_a;
    const uint32_t t2 = odd ? p0_b : w.z;
    const uint32_t t3 = odd ? w.w  : p0_b;

    const bool hi2 = (tid4 & 2u) != 0u;
    const uint32_t s1_a = hi2 ? t0 : t2;
    const uint32_t s1_b = hi2 ? t1 : t3;
    const uint32_t p1_a = __shfl_xor_sync(0xffffffffu, s1_a, 2);
    const uint32_t p1_b = __shfl_xor_sync(0xffffffffu, s1_b, 2);
    ks0_lo = hi2 ? p1_a : t0;
    ks0_hi = hi2 ? p1_b : t1;
    ks1_lo = hi2 ? t2   : p1_a;
    ks1_hi = hi2 ? t3   : p1_b;
}

static __device__ __forceinline__ void red_global_add_u64(uint64_t* addr, uint64_t val) {
    asm volatile("red.global.add.u64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
}

/* Native Blackwell NVFP4 m16n8k64 MoE Gate+Up+SwiGLU (M_TILE=128, N_TILE=128, K_TILE=128, Block=512!)
 * - 16 warps/SM (8 gate + 8 up warps): 4 CTAs across FF=512 -> 2x less x_q/x_sf gather traffic!
 * - Double-buffered stride-20 SMEM x[2] (1 uint4/thread!) + software-pipelined ld_nc_u4 weights
 * - Hardware ldmatrix.m8n8.x4 B loads + tidB=0..3 (4x fewer sfb LDS!)
 * - When FUSE_NVFP4=true: quantizes each 128-col chunk directly to NVFP4 (mid_q + mid_sf + per-chunk mid_gsc)
 *   in registers/SMEM with streaming stores (ZERO mid_f16 DRAM traffic, ZERO quant_f16_to_nvfp4 kernel!). */
template <bool FUSE_NVFP4>
static __global__ void __launch_bounds__(512, 1) moe_prefill_nvfp4_tc_gate_up_kernel(
    __half* __restrict__ out_f16,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_sf,
    float* __restrict__ mid_gsc,
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_sf,
    const float* __restrict__ x_gsc,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint32_t* __restrict__ exp_meta,
    const uint32_t* __restrict__ exp_off,
    const uint8_t* __restrict__ g_data, const uint8_t* __restrict__ g_bs, const float* __restrict__ g_sc,
    const uint8_t* __restrict__ u_data, const uint8_t* __restrict__ u_bs, const float* __restrict__ u_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride, uint32_t n_chunk = 0u)
{
    uint32_t e = blockIdx.y;
    uint32_t n_start = 0u;
    if (exp_meta != nullptr) {
        if (blockIdx.y >= exp_meta[0]) return;
        const uint32_t item = exp_meta[1u + blockIdx.y];
        e = item & 0xFFFFu;
        n_start = (item >> 16) * 128u;
    }
    const uint32_t cnt = (uint32_t)counts[e];
    if (n_start >= cnt) return;
    const uint32_t n_end = (n_chunk > 0u) ? min(cnt, n_start + n_chunk) : cnt;
    const uint32_t e_row0 = (exp_off != nullptr) ? exp_off[e] : 0u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const bool is_up = (warp >= 8u);
    const uint32_t sub_w = warp & 7u;
    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t r0 = row_base + sub_w * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < FF);
    const bool valid_r1 = (r1 < FF);

    const uint64_t J = Ep >> 4;
    const uint64_t row_bytes = Ep >> 1;
    const uint8_t* w_e  = (is_up ? u_data : g_data) + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = (is_up ? u_bs   : g_bs)   + (uint64_t)e * exp_scale_stride;

    __shared__ int32_t  s_pairs[128];
    __shared__ uint32_t s_toks[128];
    __shared__ float    s_xsc[128];
    __shared__ union {
        struct {
            alignas(16) uint32_t q[128][20];   /* 10.24 KiB (16B aligned, 0-way MMA bank conflicts) */
            alignas(16) uint32_t sf[128][2];   /*  1.02 KiB */
        } x[2];                                /* 22.53 KiB double-buffered! */
        struct {
            alignas(16) __half s_gate[128][72]; /* 18.43 KiB (64 tokens/half) */
            alignas(16) __half s_out[64][136];  /* 17.41 KiB (16B aligned!) */
        } ep;                                   /* 35.84 KiB <= 48 KiB static SMEM! */
    } smem;

    const uint32_t x_row_bytes = E >> 1;
    const uint32_t x_sf_bytes  = E >> 4;
    const bool ns_is_8 = (NS == 8u);
    const uint32_t r_sf = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf = (tid4 & 1u) ? valid_r1 : valid_r0;
    const uint64_t j_sf_delta = (tid4 & 2u) ? 4ull : 0ull;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc = tid >> 2;  /* 0..127: EXACTLY 1 uint4/thread! */
    const uint32_t x_c16  = tid & 3u;

    for (uint32_t n0 = n_start; n0 < n_end; n0 += 128u) {
        const uint32_t batch = min(128u, n_end - n0);
        if (tid < 128u) {
            if (tid < batch) {
                const int32_t p = lists[(uint64_t)e * cap + n0 + tid];
                const uint32_t tok = ns_is_8 ? ((uint32_t)p >> 3) : ((uint32_t)p / NS);
                s_pairs[tid] = p;
                s_toks[tid]  = tok;
                s_xsc[tid]   = x_gsc[tok];
            } else {
                s_pairs[tid] = 0;
                s_toks[tid]  = 0u;
                s_xsc[tid]   = 0.0f;
            }
        }
        __syncthreads();

        float d0[16], d1[16], d2[16], d3[16];
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

        const uint64_t x_q_row_off  = (uint64_t)s_toks[x_tloc] * x_row_bytes + (uint64_t)x_c16 * 16ull;
        const uint64_t x_sf_row_off = (tid < 128u) ? ((uint64_t)s_toks[tid] * x_sf_bytes) : 0ull;
        const bool evict_w = (n0 + 128u >= n_end);
        const uint64_t ef_pol = l2_evict_first_policy();
        auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
            return evict_w ? ld_evict_first_u4(p, ef_pol) : ld_nc_u4(p);
        };

        /* Prologue: non-blocking cp.async k0=0 activation into smem.x[0] overlapped with k0=0 weights!
         * 16-tok tail-skip: warps whose 16-tok row slice lies >= batch issue zero cp.async traffic. */
        if ((x_tloc & ~15u) < batch) {
            cp_async_ca_16(&smem.x[0].q[x_tloc][x_c16 * 4u],
                (x_tloc < batch) ? (x_q + x_q_row_off) : x_q, (x_tloc < batch) ? 16 : 0);
        }
        if (tid < 128u && (tid & ~15u) < batch) {
            cp_async_ca_8(&smem.x[0].sf[tid][0],
                (tid < batch) ? (x_sf + x_sf_row_off) : x_sf, (tid < batch) ? 8 : 0);
        }
        cp_async_commit();
        uint4 w0 = valid_r0 ? ld_w_u4(w_e + (uint64_t)r0 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = valid_r1 ? ld_w_u4(w_e + (uint64_t)r1 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, j_sf_delta, J)) : 0u;
        cp_async_wait_all();
        __syncthreads();

        for (uint32_t k0 = 0u; k0 < E; k0 += 128u) {
            const uint32_t stage = (k0 >> 7) & 1u;
            const uint32_t next  = stage ^ 1u;
            const uint32_t nk0   = k0 + 128u;

            if (nk0 < E) {
                if ((x_tloc & ~15u) < batch) {
                    cp_async_ca_16(&smem.x[next].q[x_tloc][x_c16 * 4u],
                        (x_tloc < batch) ? (x_q + x_q_row_off + (nk0 >> 1)) : x_q, (x_tloc < batch) ? 16 : 0);
                }
                if (tid < 128u && (tid & ~15u) < batch) {
                    cp_async_ca_8(&smem.x[next].sf[tid][0],
                        (tid < batch) ? (x_sf + x_sf_row_off + (nk0 >> 4)) : x_sf, (tid < batch) ? 8 : 0);
                }
                cp_async_commit();
            }

            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            moe_transpose_w_k128(w0, tid4, a0_0, a2_0, a0_1, a2_1);
            moe_transpose_w_k128(w1, tid4, a1_0, a3_0, a1_1, a3_1);
            const uint32_t sfa_0 = sf_raw;
            const uint32_t sfa_1 = __shfl_xor_sync(0xffffffffu, sf_raw, 2);

            /* ks = 0 (tidB = 0..3 cuts sfb LDS.32 by 4x; 16-tok ldmatrix + 8-tok OMMA tail-skip!) */
            #pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const uint32_t tok_q4 = (uint32_t)q4 * 32u;
                if (tok_q4 < batch) {
                    const uint32_t ns0 = (uint32_t)q4 * 4u;
                    const uint32_t sfb4 = (tid4 < 2u || (tok_q4 + 16u) < batch)
                        ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][0] : 0u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q[ns0 * 8u + ldm_tok_off][ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4);
                    }
                    if ((tok_q4 + 16u) < batch) {
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4);
                        }
                    }
                }
            }

            /* Software-pipeline next K_TILE weights behind ks=1 MMAs! */
            if (nk0 < E) {
                const uint32_t nkb = nk0 >> 1;
                const uint64_t nj0 = (uint64_t)(nk0 >> 4) + j_sf_delta;
                w0 = valid_r0 ? ld_w_u4(w_e + (uint64_t)r0 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                w1 = valid_r1 ? ld_w_u4(w_e + (uint64_t)r1 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, nj0, J)) : 0u;
            }

            /* ks = 1 */
            #pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const uint32_t tok_q4 = (uint32_t)q4 * 32u;
                if (tok_q4 < batch) {
                    const uint32_t ns0 = (uint32_t)q4 * 4u;
                    const uint32_t sfb4 = (tid4 < 2u || (tok_q4 + 16u) < batch)
                        ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][1] : 0u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4);
                    }
                    if ((tok_q4 + 16u) < batch) {
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4);
                        }
                    }
                }
            }
            if (nk0 < E) cp_async_wait_all();
            __syncthreads();
        }

        const float w_gs = (is_up ? u_sc : g_sc)[e];
        const uint32_t lr0 = sub_w * 16u + gid;
        const uint32_t lr1 = lr0 + 8u;
        const uint32_t chunk_id = blockIdx.x;
        const uint32_t n_chunks = FF >> 7;

        for (uint32_t hb = 0u; hb < batch; hb += 64u) {
            const uint32_t h_cnt = min(64u, batch - hb);
            const uint32_t ns0 = hb >> 3;
            if (!is_up) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if ((uint32_t)k * 8u < h_cnt) {
                        const int ns = (int)ns0 + k;
                        const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                        const uint32_t ta = hb + la;
                        if (la < h_cnt) {
                            const float sca = w_gs * s_xsc[ta];
                            smem.ep.s_gate[lr0][la] = __float2half_rn(fminf(fmaxf(fast_silu_f32(d0[ns] * sca), -65500.0f), 65500.0f));
                            smem.ep.s_gate[lr1][la] = __float2half_rn(fminf(fmaxf(fast_silu_f32(d2[ns] * sca), -65500.0f), 65500.0f));
                        }
                        if (la + 1u < h_cnt) {
                            const float scb = w_gs * s_xsc[ta + 1u];
                            smem.ep.s_gate[lr0][la + 1u] = __float2half_rn(fminf(fmaxf(fast_silu_f32(d1[ns] * scb), -65500.0f), 65500.0f));
                            smem.ep.s_gate[lr1][la + 1u] = __float2half_rn(fminf(fmaxf(fast_silu_f32(d3[ns] * scb), -65500.0f), 65500.0f));
                        }
                    }
                }
            }
            __syncthreads();

            if (is_up) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if ((uint32_t)k * 8u < h_cnt) {
                        const int ns = (int)ns0 + k;
                        const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                        const uint32_t ta = hb + la;
                        if (la < h_cnt) {
                            const float sca = w_gs * s_xsc[ta];
                            smem.ep.s_out[la][lr0] = __float2half_rn(fminf(fmaxf(__half2float(smem.ep.s_gate[lr0][la]) * (d0[ns] * sca), -65500.0f), 65500.0f));
                            smem.ep.s_out[la][lr1] = __float2half_rn(fminf(fmaxf(__half2float(smem.ep.s_gate[lr1][la]) * (d2[ns] * sca), -65500.0f), 65500.0f));
                        }
                        if (la + 1u < h_cnt) {
                            const float scb = w_gs * s_xsc[ta + 1u];
                            smem.ep.s_out[la + 1u][lr0] = __float2half_rn(fminf(fmaxf(__half2float(smem.ep.s_gate[lr0][la + 1u]) * (d1[ns] * scb), -65500.0f), 65500.0f));
                            smem.ep.s_out[la + 1u][lr1] = __float2half_rn(fminf(fmaxf(__half2float(smem.ep.s_gate[lr1][la + 1u]) * (d3[ns] * scb), -65500.0f), 65500.0f));
                        }
                    }
                }
            }
            __syncthreads();

            if constexpr (FUSE_NVFP4) {
                /* 512 threads = 64 rows x 8 VEC16 blocks (128 cols)!
                 * 1 single pass, 8-thread sub-warp max reduction (0 extra barriers!), streaming stores!
                 * Warp-uniform guard skips warps whose 4 rows lie >= h_cnt. */
                if ((warp << 2) < h_cnt) {
                    const uint32_t r_loc = tid >> 3;
                    const uint32_t b_blk = tid & 7u;
                    float2 f0 = make_float2(0.0f, 0.0f), f1 = make_float2(0.0f, 0.0f);
                    float2 f2 = make_float2(0.0f, 0.0f), f3 = make_float2(0.0f, 0.0f);
                    float2 f4 = make_float2(0.0f, 0.0f), f5 = make_float2(0.0f, 0.0f);
                    float2 f6 = make_float2(0.0f, 0.0f), f7 = make_float2(0.0f, 0.0f);
                    float bmax = 0.0f;
                    if (r_loc < h_cnt) {
                        const uint4 u0 = *(const uint4*)&smem.ep.s_out[r_loc][b_blk * 16u + 0u];
                        const uint4 u1 = *(const uint4*)&smem.ep.s_out[r_loc][b_blk * 16u + 8u];
                        f0 = __half22float2(*(const __half2*)&u0.x);
                        f1 = __half22float2(*(const __half2*)&u0.y);
                        f2 = __half22float2(*(const __half2*)&u0.z);
                        f3 = __half22float2(*(const __half2*)&u0.w);
                        f4 = __half22float2(*(const __half2*)&u1.x);
                        f5 = __half22float2(*(const __half2*)&u1.y);
                        f6 = __half22float2(*(const __half2*)&u1.z);
                        f7 = __half22float2(*(const __half2*)&u1.w);
                        bmax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                     fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                        bmax = fmaxf(bmax,
                                     fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                                           fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
                    }
                    float rmax = bmax;
                    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
                    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                    const float g_c = fmaxf(rmax * (1.0f / (6.0f * 448.0f)), 1e-8f);
                    uint8_t sc = 0u;
                    if (r_loc < h_cnt && bmax > 0.0f) {
                        sc = dev_float_to_ue4m3_rn(bmax * fast_rcp_f32(6.0f * g_c));
                        if (sc == 0u) sc = 1u;
                    }
                    const uint32_t sc_u32 = (uint32_t)sc;
                    const uint32_t s01    = sc_u32 | (__shfl_xor_sync(0xffffffffu, sc_u32, 1) << 8);
                    const uint32_t s0123  = s01    | (__shfl_xor_sync(0xffffffffu, s01, 2) << 16);
                    const uint32_t s4567  = __shfl_xor_sync(0xffffffffu, s0123, 4);
                    if (r_loc < h_cnt) {
                        const uint64_t row = (exp_off != nullptr) ? (uint64_t)(e_row0 + n0 + hb + r_loc)
                                                                  : (uint64_t)(uint32_t)s_pairs[hb + r_loc];
                        if (b_blk == 0u) {
                            mid_gsc[row * n_chunks + chunk_id] = g_c;
                            st_cs_u2(mid_sf + row * (FF >> 4) + (uint64_t)chunk_id * 8ull, make_uint2(s0123, s4567));
                        }
                        const uint64_t blk_idx = row * (FF >> 4) + (uint64_t)chunk_id * 8ull + b_blk;
                        if (sc == 0u) {
                            st_cs_u2(mid_q + blk_idx * 8ull, make_uint2(0u, 0u));
                        } else {
                            const float inv_gs = fast_rcp_f32(g_c * e4m3_to_f32(sc));
                            const uint32_t q0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(f0.x * inv_gs, f0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
                            const uint32_t q1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(f1.x * inv_gs, f1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
                            const uint32_t q2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(f2.x * inv_gs, f2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
                            const uint32_t q3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(f3.x * inv_gs, f3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
                            const uint32_t q4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(f4.x * inv_gs, f4.y * inv_gs), __NV_E2M1, cudaRoundNearest);
                            const uint32_t q5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(f5.x * inv_gs, f5.y * inv_gs), __NV_E2M1, cudaRoundNearest);
                            const uint32_t q6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(f6.x * inv_gs, f6.y * inv_gs), __NV_E2M1, cudaRoundNearest);
                            const uint32_t q7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(f7.x * inv_gs, f7.y * inv_gs), __NV_E2M1, cudaRoundNearest);
                            st_cs_u2(mid_q + blk_idx * 8ull,
                                make_uint2(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24),
                                           q4 | (q5 << 8) | (q6 << 16) | (q7 << 24)));
                        }
                    }
                }
            } else {
                (void)mid_q; (void)mid_sf; (void)mid_gsc; (void)chunk_id; (void)n_chunks;
                /* 512 threads = 32 rows x 16 uint4s (128 FP16 cols) per iteration -> only 2 iterations for 64 rows! */
                if ((FF & 7u) == 0u) {
                    for (uint32_t base = 0u; base < h_cnt; base += 32u) {
                        const uint32_t l_loc = base + (tid >> 4);
                        const uint32_t c8    = (tid & 15u) * 8u;
                        if (l_loc < h_cnt && (row_base + c8) < FF) {
                            const uint64_t row = (exp_off != nullptr) ? (uint64_t)(e_row0 + n0 + hb + l_loc)
                                                                      : (uint64_t)(uint32_t)s_pairs[hb + l_loc];
                            st_cs_u4(out_f16 + row * FF + row_base + c8,
                                     *(const uint4*)&smem.ep.s_out[l_loc][c8]);
                        }
                    }
                } else {
                    for (uint32_t base = 0u; base < h_cnt; base += 4u) {
                        const uint32_t l_loc = base + (tid >> 7);
                        const uint32_t c1    = tid & 127u;
                        if (l_loc < h_cnt && (row_base + c1) < FF) {
                            const uint64_t row = (exp_off != nullptr) ? (uint64_t)(e_row0 + n0 + hb + l_loc)
                                                                      : (uint64_t)(uint32_t)s_pairs[hb + l_loc];
                            out_f16[row * FF + row_base + c1] = smem.ep.s_out[l_loc][c1];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

/* Native Blackwell NVFP4 m16n8k64 MoE Down Projection (M_TILE=256, N_TILE=128, K_TILE=128, Block=512!)
 * - 16 warps/SM = 256 output rows/CTA -> 8 slices instead of 16 -> 2x FEWER mid_q/mid_sf DRAM sweeps!
 * - Double-buffered SMEM x[2] (1 uint4/thread!) + L2::evict_first on mid_q/mid_sf (pins part_u64 + w_down in L2!)
 * - Supports CHUNK_GSCALE=true (per-128-col dynamic global scale fused from gate_up, ZERO extra registers!)
 * - Keeps exact slice-major [E/128, T, 64] packed 2x32b u64 deterministic int32 fixed-point layout! */
template <bool CHUNK_GSCALE, bool ATOMIC_REDUCE>
static __global__ void __launch_bounds__(512, 1) moe_prefill_nvfp4_tc_down_kernel(
    __half* __restrict__ out_f16,
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_sf,
    const float* __restrict__ x_gsc,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint32_t* __restrict__ exp_meta,
    const uint32_t* __restrict__ exp_off,
    const float* __restrict__ router_w,
    const uint8_t* __restrict__ w_data, const uint8_t* __restrict__ w_bs, const float* __restrict__ w_sc,
    uint32_t T_total, uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride, uint32_t slice_group = 1u, uint32_t n_chunk = 0u)
{
    uint32_t e = ATOMIC_REDUCE ? (blockIdx.x / slice_group) : blockIdx.y;
    const uint32_t slice256 = ATOMIC_REDUCE ? (blockIdx.y * slice_group + (blockIdx.x % slice_group)) : blockIdx.x;
    uint32_t n_start = 0u;
    if (exp_meta != nullptr) {
        if (e >= exp_meta[0]) return;
        const uint32_t item = exp_meta[1u + e];
        e = item & 0xFFFFu;
        n_start = (item >> 16) * 128u;
    }
    const uint32_t cnt = (uint32_t)counts[e];
    if (n_start >= cnt) return;
    const uint32_t n_end = (n_chunk > 0u) ? min(cnt, n_start + n_chunk) : cnt;
    const uint32_t e_row0 = (exp_off != nullptr) ? exp_off[e] : 0u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = slice256 * 256u;
    const uint32_t lr0 = warp * 16u + gid;
    const uint32_t lr1 = lr0 + 8u;
    const uint32_t r0  = row_base + lr0;
    const uint32_t r1  = row_base + lr1;
    const bool valid_r0 = (r0 < E);
    const bool valid_r1 = (r1 < E);

    const uint64_t J = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint8_t* w_e  = w_data + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = w_bs   + (uint64_t)e * exp_scale_stride;

    __shared__ int32_t  s_pairs[128];
    __shared__ uint32_t s_mrows[128];
    __shared__ float    s_xsc[128];
    __shared__ float    s_gsc_r[7][128]; /* 3.58 KiB: per-chunk g_{c-1}/g_c ratios for CHUNK_GSCALE */
    __shared__ union {
        struct {
            alignas(16) uint32_t q[128][20];     /* 10.24 KiB */
            alignas(16) uint32_t sf[128][2];     /*  1.02 KiB */
        } x[2];                                  /* 22.53 KiB double-buffered! */
        alignas(16) __half   s_out[64][264];     /* 33.79 KiB */
        alignas(16) uint32_t s_out_u32[32][260]; /* 33.28 KiB (total static SMEM ~39 KiB <= 48 KiB!) */
    } smem;

    const bool ns_is_8 = (NS == 8u);
    const uint32_t r_sf = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf = (tid4 & 1u) ? valid_r1 : valid_r0;
    const uint64_t j_sf_delta = (tid4 & 2u) ? 4ull : 0ull;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc = tid >> 2;
    const uint32_t x_c16  = tid & 3u;

    for (uint32_t n0 = n_start; n0 < n_end; n0 += 128u) {
        const uint32_t batch = min(128u, n_end - n0);
        if (tid < 128u) {
            if (tid < batch) {
                const int32_t p = lists[(uint64_t)e * cap + n0 + tid];
                const uint32_t mid_row = (exp_off != nullptr) ? (e_row0 + n0 + tid) : (uint32_t)p;
                s_pairs[tid] = ATOMIC_REDUCE ? (int32_t)(ns_is_8 ? ((uint32_t)p >> 3) : ((uint32_t)p / NS)) : p;
                s_mrows[tid] = mid_row;
                if constexpr (CHUNK_GSCALE) {
                    const uint32_t n_chunks = FF >> 7;
                    const float* gp = x_gsc + (uint64_t)mid_row * n_chunks;
                    float g_prev = gp[0];
                    for (uint32_t c = 1u; c < n_chunks; ++c) {
                        const float g_cur = gp[c];
                        s_gsc_r[c - 1u][tid] = g_prev * fast_rcp_f32(g_cur);
                        g_prev = g_cur;
                    }
                    s_xsc[tid] = ATOMIC_REDUCE ? (router_w[(uint32_t)p] * g_prev) : g_prev;
                } else {
                    s_xsc[tid] = ATOMIC_REDUCE ? (router_w[(uint32_t)p] * x_gsc[mid_row]) : x_gsc[mid_row];
                }
            } else {
                s_pairs[tid] = 0;
                s_mrows[tid] = 0u;
                s_xsc[tid] = 0.0f;
                if constexpr (CHUNK_GSCALE) {
                    const uint32_t n_chunks = FF >> 7;
                    for (uint32_t c = 1u; c < n_chunks; ++c) s_gsc_r[c - 1u][tid] = 1.0f;
                }
            }
        }
        __syncthreads();

        float d0[16], d1[16], d2[16], d3[16];
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

        const uint64_t ef_pol = l2_evict_first_policy();
        const bool evict_w = (n0 + 128u >= n_end);
        auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
            return evict_w ? ld_evict_first_u4(p, ef_pol) : ld_nc_u4(p);
        };

        /* Prologue: non-blocking cp.async.L2::cache_hint (evict_first) k0=0 activation overlapped with weights!
         * 16-tok tail-skip: warps whose 16-tok row slice lies >= batch issue zero cp.async traffic. */
        if ((x_tloc & ~15u) < batch) {
            cp_async_cg_16_hint(&smem.x[0].q[x_tloc][x_c16 * 4u],
                (x_tloc < batch) ? (x_q + (uint64_t)s_mrows[x_tloc] * (FF >> 1) + (uint64_t)x_c16 * 16ull) : x_q,
                (x_tloc < batch) ? 16 : 0, ef_pol);
        }
        if (tid < 128u && (tid & ~15u) < batch) {
            cp_async_ca_8_hint(&smem.x[0].sf[tid][0],
                (tid < batch) ? (x_sf + (uint64_t)s_mrows[tid] * (FF >> 4)) : x_sf,
                (tid < batch) ? 8 : 0, ef_pol);
        }
        cp_async_commit();
        uint4 w0 = valid_r0 ? ld_w_u4(w_e + (uint64_t)r0 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = valid_r1 ? ld_w_u4(w_e + (uint64_t)r1 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, j_sf_delta, J)) : 0u;
        cp_async_wait_all();
        __syncthreads();

        for (uint32_t k0 = 0u; k0 < FF; k0 += 128u) {
            const uint32_t stage = (k0 >> 7) & 1u;
            const uint32_t next  = stage ^ 1u;
            const uint32_t nk0   = k0 + 128u;

            /* Issue non-blocking L2::evict_first cp.async BEFORE ks=0 MMAs (overlaps DRAM behind TCs & pins part_u64!) */
            if (nk0 < FF) {
                if ((x_tloc & ~15u) < batch) {
                    cp_async_cg_16_hint(&smem.x[next].q[x_tloc][x_c16 * 4u],
                        (x_tloc < batch) ? (x_q + (uint64_t)s_mrows[x_tloc] * (FF >> 1) + (uint64_t)x_c16 * 16ull + (nk0 >> 1)) : x_q,
                        (x_tloc < batch) ? 16 : 0, ef_pol);
                }
                if (tid < 128u && (tid & ~15u) < batch) {
                    cp_async_ca_8_hint(&smem.x[next].sf[tid][0],
                        (tid < batch) ? (x_sf + (uint64_t)s_mrows[tid] * (FF >> 4) + (nk0 >> 4)) : x_sf,
                        (tid < batch) ? 8 : 0, ef_pol);
                }
                cp_async_commit();
            }

            if constexpr (CHUNK_GSCALE) {
                if (k0 > 0u) {
                    const uint32_t ri = (k0 >> 7) - 1u;
                    #pragma unroll
                    for (int ns = 0; ns < 16; ++ns) {
                        if ((uint32_t)ns * 8u < batch) {
                            const float ra = s_gsc_r[ri][(uint32_t)ns * 8u + tid4 * 2u];
                            const float rb = s_gsc_r[ri][(uint32_t)ns * 8u + tid4 * 2u + 1u];
                            d0[ns] *= ra; d2[ns] *= ra;
                            d1[ns] *= rb; d3[ns] *= rb;
                        }
                    }
                }
            }

            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            moe_transpose_w_k128(w0, tid4, a0_0, a2_0, a0_1, a2_1);
            moe_transpose_w_k128(w1, tid4, a1_0, a3_0, a1_1, a3_1);
            const uint32_t sfa_0 = sf_raw;
            const uint32_t sfa_1 = __shfl_xor_sync(0xffffffffu, sf_raw, 2);

            /* ks = 0 (16-tok ldmatrix + 8-tok OMMA tail-skip!) */
            #pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const uint32_t tok_q4 = (uint32_t)q4 * 32u;
                if (tok_q4 < batch) {
                    const uint32_t ns0 = (uint32_t)q4 * 4u;
                    const uint32_t sfb4 = (tid4 < 2u || (tok_q4 + 16u) < batch)
                        ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][0] : 0u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q[ns0 * 8u + ldm_tok_off][ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4);
                    }
                    if ((tok_q4 + 16u) < batch) {
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4);
                        }
                    }
                }
            }

            if (nk0 < FF) {
                const uint32_t nkb = nk0 >> 1;
                const uint64_t nj0 = (uint64_t)(nk0 >> 4) + j_sf_delta;
                w0 = valid_r0 ? ld_w_u4(w_e + (uint64_t)r0 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                w1 = valid_r1 ? ld_w_u4(w_e + (uint64_t)r1 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, nj0, J)) : 0u;
            }

            /* ks = 1 */
            #pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const uint32_t tok_q4 = (uint32_t)q4 * 32u;
                if (tok_q4 < batch) {
                    const uint32_t ns0 = (uint32_t)q4 * 4u;
                    const uint32_t sfb4 = (tid4 < 2u || (tok_q4 + 16u) < batch)
                        ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][1] : 0u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4);
                    }
                    if ((tok_q4 + 16u) < batch) {
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4);
                        }
                    }
                }
            }
            if (nk0 < FF) cp_async_wait_all();
            __syncthreads();
        }

        const float w_gs = w_sc[e];
        if constexpr (ATOMIC_REDUCE) {
            /* 100% deterministic slice-major [E/128, T, 64] packed 2x32b red.global.add.u64!
             * 512 threads = 4 rows x 128 u64 pairs (2 adjacent 128-col slices) per iteration! */
            const uint32_t c2 = tid & 127u;
            const uint32_t sub_slice = slice256 * 2u + (c2 >> 6);
            const uint32_t sub_c2 = c2 & 63u;
            uint64_t* slice_out = ((uint64_t*)out_f16) + (uint64_t)sub_slice * T_total * 64ull;
            const float w_gs_fix = w_gs * MOE_ATOMIC_FIXED_SCALE;
            constexpr float fix_lim = MOE_ATOMIC_FIXED_LIM;
            for (uint32_t hb = 0u; hb < batch; hb += 32u) {
                const uint32_t h_cnt = min(32u, batch - hb);
                const uint32_t ns0 = hb >> 3;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if ((uint32_t)k * 8u < h_cnt) {
                        const int ns = (int)ns0 + k;
                        const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                        const uint32_t ta = hb + la;
                        if (la < h_cnt) {
                            const float sca = w_gs_fix * s_xsc[ta];
                            smem.s_out_u32[la][lr0] = (uint32_t)(__float2int_rn(fminf(fmaxf(d0[ns] * sca, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                            smem.s_out_u32[la][lr1] = (uint32_t)(__float2int_rn(fminf(fmaxf(d2[ns] * sca, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                        }
                        if (la + 1u < h_cnt) {
                            const float scb = w_gs_fix * s_xsc[ta + 1u];
                            smem.s_out_u32[la + 1u][lr0] = (uint32_t)(__float2int_rn(fminf(fmaxf(d1[ns] * scb, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                            smem.s_out_u32[la + 1u][lr1] = (uint32_t)(__float2int_rn(fminf(fmaxf(d3[ns] * scb, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                        }
                    }
                }
                __syncthreads();
                for (uint32_t base = 0u; base < h_cnt; base += 4u) {
                    const uint32_t l_loc = base + (tid >> 7);
                    if (l_loc < h_cnt && (row_base + c2 * 2u + 1u) < E) {
                        const uint32_t tok = (uint32_t)s_pairs[hb + l_loc];
                        const uint2 v2 = *(const uint2*)&smem.s_out_u32[l_loc][c2 * 2u];
                        const uint64_t packed = (uint64_t)v2.x | ((uint64_t)v2.y << 32);
                        red_global_add_u64(slice_out + (uint64_t)tok * 64ull + sub_c2, packed);
                    }
                }
                __syncthreads();
            }
        } else {
            for (uint32_t hb = 0u; hb < batch; hb += 64u) {
                const uint32_t h_cnt = min(64u, batch - hb);
                const uint32_t ns0 = hb >> 3;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if ((uint32_t)k * 8u < h_cnt) {
                        const int ns = (int)ns0 + k;
                        const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                        const uint32_t ta = hb + la;
                        if (la < h_cnt) {
                            const float sca = w_gs * s_xsc[ta];
                            smem.s_out[la][lr0] = __float2half_rn(fminf(fmaxf(d0[ns] * sca, -65500.0f), 65500.0f));
                            smem.s_out[la][lr1] = __float2half_rn(fminf(fmaxf(d2[ns] * sca, -65500.0f), 65500.0f));
                        }
                        if (la + 1u < h_cnt) {
                            const float scb = w_gs * s_xsc[ta + 1u];
                            smem.s_out[la + 1u][lr0] = __float2half_rn(fminf(fmaxf(d1[ns] * scb, -65500.0f), 65500.0f));
                            smem.s_out[la + 1u][lr1] = __float2half_rn(fminf(fmaxf(d3[ns] * scb, -65500.0f), 65500.0f));
                        }
                    }
                }
                __syncthreads();
                if ((E & 7u) == 0u) {
                    for (uint32_t base = 0u; base < h_cnt; base += 16u) {
                        const uint32_t l_loc = base + (tid >> 5);
                        const uint32_t c8    = (tid & 31u) * 8u;
                        if (l_loc < h_cnt && (row_base + c8) < E) {
                            *(uint4*)(out_f16 + (uint64_t)(uint32_t)s_pairs[hb + l_loc] * E + row_base + c8)
                                = *(const uint4*)&smem.s_out[l_loc][c8];
                        }
                    }
                } else {
                    for (uint32_t base = 0u; base < h_cnt; base += 2u) {
                        const uint32_t l_loc = base + (tid >> 8);
                        const uint32_t c1    = tid & 255u;
                        if (l_loc < h_cnt && (row_base + c1) < E) {
                            out_f16[(uint64_t)(uint32_t)s_pairs[hb + l_loc] * E + row_base + c1] = smem.s_out[l_loc][c1];
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

/* ============================================================================
 * Native Blackwell SM121 W4A8 FP8 Tensor-Core Grouped MoE Prefill
 * Uses QMMA.16832.F32.E4M3.E4M3 + exact power-of-2 * 0.125f NVFP4 -> E4M3
 * in-register weight unpack (0 saturation, 0 subnormals, 0 PRMTs via native
 * cvt.rn.bf16x2.e2m1x2 + mul.bf16x2 + cvt.rn.satfinite.e4m3x2.bf16x2),
 * fused FP32 SwiGLU -> per-128-col E4M3 mid_fp8 epilogue, deterministic
 * ATOMIC_REDUCE part_u64, and slice_group=4 L2 residency tiling on down_proj!
 * ============================================================================ */

static __global__ void __launch_bounds__(512, 1) moe_prefill_w4a8_fp8_tc_gate_up_kernel(
    uint8_t* __restrict__ mid_fp8,
    float* __restrict__ mid_gsc,
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint32_t* __restrict__ exp_meta,
    const uint32_t* __restrict__ exp_off,
    const uint8_t* __restrict__ g_data, const uint8_t* __restrict__ g_bs, const float* __restrict__ g_sc,
    const uint8_t* __restrict__ u_data, const uint8_t* __restrict__ u_bs, const float* __restrict__ u_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride, uint32_t n_chunk = 0u)
{
    uint32_t e = blockIdx.y;
    uint32_t n_start = 0u;
    if (exp_meta != nullptr) {
        if (blockIdx.y >= exp_meta[0]) return;
        const uint32_t item = exp_meta[1u + blockIdx.y];
        e = item & 0xFFFFu;
        n_start = (item >> 16) * 128u;
    }
    const uint32_t cnt = (uint32_t)counts[e];
    if (n_start >= cnt) return;
    const uint32_t n_end = (n_chunk > 0u) ? min(cnt, n_start + n_chunk) : cnt;
    const uint32_t e_row0 = (exp_off != nullptr) ? exp_off[e] : 0u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const bool is_up = (warp >= 8u);
    const uint32_t sub_w = warp & 7u;
    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t r0 = row_base + sub_w * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < FF);
    const bool valid_r1 = (r1 < FF);

    const uint64_t J = Ep >> 4;
    const uint64_t row_bytes = Ep >> 1;
    const uint8_t* w_e  = (is_up ? u_data : g_data) + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = (is_up ? u_bs   : g_bs)   + (uint64_t)e * exp_scale_stride;

    __shared__ int32_t  s_pairs[128];
    __shared__ uint32_t s_toks[128];
    __shared__ float    s_xsc[128];
    __shared__ union {
        alignas(16) uint32_t x[2][128][20];   /* 20.48 KiB: 2 stages x 128 tok x 64B (+16B pad, 0 bank conflicts) */
        alignas(16) float    ep_buf[64][132]; /* 33.79 KiB: 64 tok x 128 cols FP32 in-place SwiGLU (0 bank conflicts) */
    } smem;

    const bool ns_is_8 = (NS == 8u);
    const uint32_t r_sf = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf = (tid4 & 1u) ? valid_r1 : valid_r0;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc = tid >> 2;  /* 0..127: EXACTLY 1 cp.async.16/thread! */
    const uint32_t x_c16  = tid & 3u;

    for (uint32_t n0 = n_start; n0 < n_end; n0 += 128u) {
        const uint32_t batch = min(128u, n_end - n0);
        if (tid < 128u) {
            if (tid < batch) {
                const int32_t p = lists[(uint64_t)e * cap + n0 + tid];
                const uint32_t tok = ns_is_8 ? ((uint32_t)p >> 3) : ((uint32_t)p / NS);
                s_pairs[tid] = p;
                s_toks[tid]  = tok;
                s_xsc[tid]   = x_sc[tok];
            } else {
                s_pairs[tid] = 0;
                s_toks[tid]  = 0u;
                s_xsc[tid]   = 0.0f;
            }
        }
        __syncthreads();

        float d0[16], d1[16], d2[16], d3[16];
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

        const uint64_t x_row_off = (uint64_t)s_toks[x_tloc] * E + (uint64_t)x_c16 * 16ull;
        const bool evict_w = (n0 + 128u >= n_end);
        const uint64_t ef_pol = l2_evict_first_policy();
        auto ld_w_u2 = [&](const void* p) __attribute__((always_inline)) -> uint2 {
            return evict_w ? ld_evict_first_u2(p, ef_pol) : ld_nc_u2(p);
        };

        /* Prologue: cp.async k0=0 activation into smem.x[0] overlapped with k0=0 weights! */
        cp_async_ca_16(&smem.x[0][x_tloc][x_c16 * 4u],
            (x_tloc < batch) ? (x_fp8 + x_row_off) : x_fp8, (x_tloc < batch) ? 16 : 0);
        cp_async_commit();
        uint2 w0 = valid_r0 ? ld_w_u2(w_e + (uint64_t)r0 * row_bytes + tid4 * 8u) : make_uint2(0u, 0u);
        uint2 w1 = valid_r1 ? ld_w_u2(w_e + (uint64_t)r1 * row_bytes + tid4 * 8u) : make_uint2(0u, 0u);
        uint32_t sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, 0ull, J)) : 0u;
        cp_async_wait_all();
        __syncthreads();

        const bool has_hi_half = (batch > 64u);

        for (uint32_t k0 = 0u; k0 < E; k0 += 64u) {
            const uint32_t stage = (k0 >> 6) & 1u;
            const uint32_t next  = stage ^ 1u;
            const uint32_t nk0   = k0 + 64u;

            if (nk0 < E) {
                cp_async_ca_16(&smem.x[next][x_tloc][x_c16 * 4u],
                    (x_tloc < batch) ? (x_fp8 + x_row_off + nk0) : x_fp8, (x_tloc < batch) ? 16 : 0);
                cp_async_commit();
            }

            const uint32_t sf_peer = __shfl_xor_sync(0xffffffffu, sf_raw, 1);
            const uint32_t sf0 = (tid4 & 1u) ? sf_peer : sf_raw;
            const uint32_t sf1 = (tid4 & 1u) ? sf_raw  : sf_peer;
            const uint8_t bs0 = (uint8_t)(sf0 >> (tid4 * 8u));
            const uint8_t bs1 = (uint8_t)(sf1 >> (tid4 * 8u));

            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            {
                const uint4 e0 = e2m1x16_scaled0125_to_e4m3x16_sm121(w0, bs0);
                moe_transpose_w_k128(e0, tid4, a0_0, a2_0, a0_1, a2_1);
                const uint4 e1 = e2m1x16_scaled0125_to_e4m3x16_sm121(w1, bs1);
                moe_transpose_w_k128(e1, tid4, a1_0, a3_0, a1_1, a3_1);
            }

            /* ks = 0 (k0 .. k0 + 31) */
            #pragma unroll
            for (int ns2 = 0; ns2 < 8; ++ns2) {
                if (ns2 < 4 || has_hi_half) {
                    const uint32_t ns0 = (uint32_t)ns2 * 2u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage][ns0 * 8u + ldm_tok_off][ldm_col_off]));
                    mma_m16n8k32_e4m3_f32(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                }
            }

            /* Software-pipeline next K_TILE weights behind ks=1 MMAs! */
            if (nk0 < E) {
                const uint32_t nkb = nk0 >> 1;
                const uint64_t nj0 = (uint64_t)(nk0 >> 4);
                w0 = valid_r0 ? ld_w_u2(w_e + (uint64_t)r0 * row_bytes + nkb + tid4 * 8u) : make_uint2(0u, 0u);
                w1 = valid_r1 ? ld_w_u2(w_e + (uint64_t)r1 * row_bytes + nkb + tid4 * 8u) : make_uint2(0u, 0u);
                sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, nj0, J)) : 0u;
            }

            /* ks = 1 (k0 + 32 .. k0 + 63) */
            #pragma unroll
            for (int ns2 = 0; ns2 < 8; ++ns2) {
                if (ns2 < 4 || has_hi_half) {
                    const uint32_t ns0 = (uint32_t)ns2 * 2u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage][ns0 * 8u + ldm_tok_off][8u + ldm_col_off]));
                    mma_m16n8k32_e4m3_f32(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                }
            }
            if (nk0 < E) cp_async_wait_all();
            __syncthreads();
        }

        /* Fold 8.0f (exact inverse of 0.125f weight unpack scale) once in epilogue! */
        const float w_gs8 = 8.0f * (is_up ? u_sc : g_sc)[e];
        const uint32_t lr0 = sub_w * 16u + gid;
        const uint32_t lr1 = lr0 + 8u;
        const uint32_t chunk_id = blockIdx.x;
        const uint32_t n_chunks = FF >> 7;

        for (uint32_t hb = 0u; hb < batch; hb += 64u) {
            const uint32_t h_cnt = min(64u, batch - hb);
            const uint32_t ns0 = hb >> 3;
            if (!is_up) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int ns = (int)ns0 + k;
                    const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                    const uint32_t ta = hb + la;
                    if (la < h_cnt) {
                        const float sca = w_gs8 * s_xsc[ta];
                        smem.ep_buf[la][lr0] = fast_silu_f32(d0[ns] * sca);
                        smem.ep_buf[la][lr1] = fast_silu_f32(d2[ns] * sca);
                    }
                    if (la + 1u < h_cnt) {
                        const float scb = w_gs8 * s_xsc[ta + 1u];
                        smem.ep_buf[la + 1u][lr0] = fast_silu_f32(d1[ns] * scb);
                        smem.ep_buf[la + 1u][lr1] = fast_silu_f32(d3[ns] * scb);
                    }
                }
            }
            __syncthreads();

            if (is_up) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int ns = (int)ns0 + k;
                    const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                    const uint32_t ta = hb + la;
                    if (la < h_cnt) {
                        const float sca = w_gs8 * s_xsc[ta];
                        smem.ep_buf[la][lr0] *= (d0[ns] * sca);
                        smem.ep_buf[la][lr1] *= (d2[ns] * sca);
                    }
                    if (la + 1u < h_cnt) {
                        const float scb = w_gs8 * s_xsc[ta + 1u];
                        smem.ep_buf[la + 1u][lr0] *= (d1[ns] * scb);
                        smem.ep_buf[la + 1u][lr1] *= (d3[ns] * scb);
                    }
                }
            }
            __syncthreads();

            /* Fused per-128-col E4M3 quantization: 512 threads = 64 rows x 8 blocks of 16 floats! */
            const uint32_t r_loc = tid >> 3;
            const uint32_t b_blk = tid & 7u;
            float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 f2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 f3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float bmax = 0.0f;
            if (r_loc < h_cnt) {
                const float4* bp = (const float4*)&smem.ep_buf[r_loc][b_blk * 16u];
                f0 = bp[0]; f1 = bp[1]; f2 = bp[2]; f3 = bp[3];
                bmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
                bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
                bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
                bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
            }
            float rmax = bmax;
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            const float g_c = fmaxf(rmax * (1.0f / 448.0f), 1e-12f);
            if (r_loc < h_cnt) {
                const float inv_g = fast_rcp_f32(g_c);
                const uint32_t q0 = dev_float4_to_e4m3x4_rn(make_float4(f0.x * inv_g, f0.y * inv_g, f0.z * inv_g, f0.w * inv_g));
                const uint32_t q1 = dev_float4_to_e4m3x4_rn(make_float4(f1.x * inv_g, f1.y * inv_g, f1.z * inv_g, f1.w * inv_g));
                const uint32_t q2 = dev_float4_to_e4m3x4_rn(make_float4(f2.x * inv_g, f2.y * inv_g, f2.z * inv_g, f2.w * inv_g));
                const uint32_t q3 = dev_float4_to_e4m3x4_rn(make_float4(f3.x * inv_g, f3.y * inv_g, f3.z * inv_g, f3.w * inv_g));
                const uint64_t row = (exp_off != nullptr) ? (uint64_t)(e_row0 + n0 + hb + r_loc)
                                                          : (uint64_t)(uint32_t)s_pairs[hb + r_loc];
                if (b_blk == 0u) {
                    mid_gsc[row * n_chunks + chunk_id] = g_c;
                }
                st_cs_u4(mid_fp8 + row * FF + (uint64_t)chunk_id * 128ull + (uint64_t)b_blk * 16ull,
                         make_uint4(q0, q1, q2, q3));
            }
            __syncthreads();
        }
    }
}

template <bool ATOMIC_REDUCE>
static __global__ void __launch_bounds__(512, 1) moe_prefill_w4a8_fp8_tc_down_kernel(
    __half* __restrict__ out_f16,
    const uint8_t* __restrict__ mid_fp8,
    const float* __restrict__ mid_gsc,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint32_t* __restrict__ exp_meta,
    const uint32_t* __restrict__ exp_off,
    const float* __restrict__ router_w,
    const uint8_t* __restrict__ w_data, const uint8_t* __restrict__ w_bs, const float* __restrict__ w_sc,
    uint32_t T_total, uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride, uint32_t slice_group = 1u, uint32_t n_chunk = 0u)
{
    uint32_t e = ATOMIC_REDUCE ? (blockIdx.x / slice_group) : blockIdx.y;
    const uint32_t slice256 = ATOMIC_REDUCE ? (blockIdx.y * slice_group + (blockIdx.x % slice_group)) : blockIdx.x;
    uint32_t n_start = 0u;
    if (exp_meta != nullptr) {
        if (e >= exp_meta[0]) return;
        const uint32_t item = exp_meta[1u + e];
        e = item & 0xFFFFu;
        n_start = (item >> 16) * 128u;
    }
    const uint32_t cnt = (uint32_t)counts[e];
    if (n_start >= cnt) return;
    const uint32_t n_end = (n_chunk > 0u) ? min(cnt, n_start + n_chunk) : cnt;
    const uint32_t e_row0 = (exp_off != nullptr) ? exp_off[e] : 0u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = slice256 * 256u;
    const uint32_t lr0 = warp * 16u + gid;
    const uint32_t lr1 = lr0 + 8u;
    const uint32_t r0  = row_base + lr0;
    const uint32_t r1  = row_base + lr1;
    const bool valid_r0 = (r0 < E);
    const bool valid_r1 = (r1 < E);

    const uint64_t J = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint8_t* w_e  = w_data + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = w_bs   + (uint64_t)e * exp_scale_stride;

    __shared__ int32_t  s_pairs[128];
    __shared__ uint32_t s_mrows[128];
    __shared__ float    s_xsc[128];
    __shared__ float    s_gsc_r[7][128]; /* 3.58 KiB: per-128-col chunk g_{c-1}/g_c ratios */
    __shared__ union {
        alignas(16) uint32_t x[2][128][20];      /* 20.48 KiB double-buffered! */
        alignas(16) __half   s_out[64][264];     /* 33.79 KiB */
        alignas(16) uint32_t s_out_u32[32][260]; /* 33.28 KiB */
    } smem;

    const bool ns_is_8 = (NS == 8u);
    const uint32_t r_sf = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf = (tid4 & 1u) ? valid_r1 : valid_r0;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc = tid >> 2;
    const uint32_t x_c16  = tid & 3u;

    for (uint32_t n0 = n_start; n0 < n_end; n0 += 128u) {
        const uint32_t batch = min(128u, n_end - n0);
        if (tid < 128u) {
            const uint32_t n_chunks = FF >> 7;
            if (tid < batch) {
                const int32_t p = lists[(uint64_t)e * cap + n0 + tid];
                const uint32_t mid_row = (exp_off != nullptr) ? (e_row0 + n0 + tid) : (uint32_t)p;
                s_pairs[tid] = ATOMIC_REDUCE ? (int32_t)(ns_is_8 ? ((uint32_t)p >> 3) : ((uint32_t)p / NS)) : p;
                s_mrows[tid] = mid_row;
                const float* gp = mid_gsc + (uint64_t)mid_row * n_chunks;
                float g_prev = gp[0];
                for (uint32_t c = 1u; c < n_chunks; ++c) {
                    const float g_cur = gp[c];
                    s_gsc_r[c - 1u][tid] = g_prev * fast_rcp_f32(g_cur);
                    g_prev = g_cur;
                }
                s_xsc[tid] = ATOMIC_REDUCE ? (router_w[(uint32_t)p] * g_prev) : g_prev;
            } else {
                s_pairs[tid] = 0;
                s_mrows[tid] = 0u;
                s_xsc[tid] = 0.0f;
                for (uint32_t c = 1u; c < n_chunks; ++c) s_gsc_r[c - 1u][tid] = 1.0f;
            }
        }
        __syncthreads();

        float d0[16], d1[16], d2[16], d3[16];
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

        const uint64_t mid_row_off = (uint64_t)s_mrows[x_tloc] * FF + (uint64_t)x_c16 * 16ull;
        const uint64_t ef_pol = l2_evict_first_policy();
        const bool evict_w = (n0 + 128u >= n_end);
        auto ld_w_u2 = [&](const void* p) __attribute__((always_inline)) -> uint2 {
            return evict_w ? ld_evict_first_u2(p, ef_pol) : ld_nc_u2(p);
        };

        /* Prologue: cp.async.L2::evict_first k0=0 mid_fp8 overlapped with weights (pins part_u64 in L2!). */
        cp_async_cg_16_hint(&smem.x[0][x_tloc][x_c16 * 4u],
            (x_tloc < batch) ? (mid_fp8 + mid_row_off) : mid_fp8, (x_tloc < batch) ? 16 : 0, ef_pol);
        cp_async_commit();
        uint2 w0 = valid_r0 ? ld_w_u2(w_e + (uint64_t)r0 * row_bytes + tid4 * 8u) : make_uint2(0u, 0u);
        uint2 w1 = valid_r1 ? ld_w_u2(w_e + (uint64_t)r1 * row_bytes + tid4 * 8u) : make_uint2(0u, 0u);
        uint32_t sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, 0ull, J)) : 0u;
        cp_async_wait_all();
        __syncthreads();

        const bool has_hi_half = (batch > 64u);

        for (uint32_t k0 = 0u; k0 < FF; k0 += 64u) {
            const uint32_t stage = (k0 >> 6) & 1u;
            const uint32_t next  = stage ^ 1u;
            const uint32_t nk0   = k0 + 64u;

            if (nk0 < FF) {
                cp_async_cg_16_hint(&smem.x[next][x_tloc][x_c16 * 4u],
                    (x_tloc < batch) ? (mid_fp8 + mid_row_off + nk0) : mid_fp8, (x_tloc < batch) ? 16 : 0, ef_pol);
                cp_async_commit();
            }

            /* Rescale accumulators once per 128-col mid_gsc chunk boundary (k0 = 128, 256, 384, ...). */
            if (k0 > 0u && (k0 & 127u) == 0u) {
                const uint32_t ri = (k0 >> 7) - 1u;
                #pragma unroll
                for (int ns = 0; ns < 16; ++ns) {
                    if (ns < 8 || has_hi_half) {
                        const float ra = s_gsc_r[ri][(uint32_t)ns * 8u + tid4 * 2u];
                        const float rb = s_gsc_r[ri][(uint32_t)ns * 8u + tid4 * 2u + 1u];
                        d0[ns] *= ra; d2[ns] *= ra;
                        d1[ns] *= rb; d3[ns] *= rb;
                    }
                }
            }

            const uint32_t sf_peer = __shfl_xor_sync(0xffffffffu, sf_raw, 1);
            const uint32_t sf0 = (tid4 & 1u) ? sf_peer : sf_raw;
            const uint32_t sf1 = (tid4 & 1u) ? sf_raw  : sf_peer;
            const uint8_t bs0 = (uint8_t)(sf0 >> (tid4 * 8u));
            const uint8_t bs1 = (uint8_t)(sf1 >> (tid4 * 8u));

            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            {
                const uint4 e0 = e2m1x16_scaled0125_to_e4m3x16_sm121(w0, bs0);
                moe_transpose_w_k128(e0, tid4, a0_0, a2_0, a0_1, a2_1);
                const uint4 e1 = e2m1x16_scaled0125_to_e4m3x16_sm121(w1, bs1);
                moe_transpose_w_k128(e1, tid4, a1_0, a3_0, a1_1, a3_1);
            }

            /* ks = 0 */
            #pragma unroll
            for (int ns2 = 0; ns2 < 8; ++ns2) {
                if (ns2 < 4 || has_hi_half) {
                    const uint32_t ns0 = (uint32_t)ns2 * 2u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage][ns0 * 8u + ldm_tok_off][ldm_col_off]));
                    mma_m16n8k32_e4m3_f32(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                }
            }

            if (nk0 < FF) {
                const uint32_t nkb = nk0 >> 1;
                const uint64_t nj0 = (uint64_t)(nk0 >> 4);
                w0 = valid_r0 ? ld_w_u2(w_e + (uint64_t)r0 * row_bytes + nkb + tid4 * 8u) : make_uint2(0u, 0u);
                w1 = valid_r1 ? ld_w_u2(w_e + (uint64_t)r1 * row_bytes + nkb + tid4 * 8u) : make_uint2(0u, 0u);
                sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, nj0, J)) : 0u;
            }

            /* ks = 1 */
            #pragma unroll
            for (int ns2 = 0; ns2 < 8; ++ns2) {
                if (ns2 < 4 || has_hi_half) {
                    const uint32_t ns0 = (uint32_t)ns2 * 2u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage][ns0 * 8u + ldm_tok_off][8u + ldm_col_off]));
                    mma_m16n8k32_e4m3_f32(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                }
            }
            if (nk0 < FF) cp_async_wait_all();
            __syncthreads();
        }

        const float w_gs8 = 8.0f * w_sc[e];
        if constexpr (ATOMIC_REDUCE) {
            const uint32_t c2 = tid & 127u;
            const uint32_t sub_slice = slice256 * 2u + (c2 >> 6);
            const uint32_t sub_c2 = c2 & 63u;
            uint64_t* slice_out = ((uint64_t*)out_f16) + (uint64_t)sub_slice * T_total * 64ull;
            const float w_gs_fix = w_gs8 * MOE_ATOMIC_FIXED_SCALE;
            constexpr float fix_lim = MOE_ATOMIC_FIXED_LIM;
            for (uint32_t hb = 0u; hb < batch; hb += 32u) {
                const uint32_t h_cnt = min(32u, batch - hb);
                const uint32_t ns0 = hb >> 3;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int ns = (int)ns0 + k;
                    const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                    const uint32_t ta = hb + la;
                    if (la < h_cnt) {
                        const float sca = w_gs_fix * s_xsc[ta];
                        smem.s_out_u32[la][lr0] = (uint32_t)(__float2int_rn(fminf(fmaxf(d0[ns] * sca, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                        smem.s_out_u32[la][lr1] = (uint32_t)(__float2int_rn(fminf(fmaxf(d2[ns] * sca, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                    }
                    if (la + 1u < h_cnt) {
                        const float scb = w_gs_fix * s_xsc[ta + 1u];
                        smem.s_out_u32[la + 1u][lr0] = (uint32_t)(__float2int_rn(fminf(fmaxf(d1[ns] * scb, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                        smem.s_out_u32[la + 1u][lr1] = (uint32_t)(__float2int_rn(fminf(fmaxf(d3[ns] * scb, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                    }
                }
                __syncthreads();
                for (uint32_t base = 0u; base < h_cnt; base += 4u) {
                    const uint32_t l_loc = base + (tid >> 7);
                    if (l_loc < h_cnt && (row_base + c2 * 2u + 1u) < E) {
                        const uint32_t tok = (uint32_t)s_pairs[hb + l_loc];
                        const uint2 v2 = *(const uint2*)&smem.s_out_u32[l_loc][c2 * 2u];
                        const uint64_t packed = (uint64_t)v2.x | ((uint64_t)v2.y << 32);
                        red_global_add_u64(slice_out + (uint64_t)tok * 64ull + sub_c2, packed);
                    }
                }
                __syncthreads();
            }
        } else {
            for (uint32_t hb = 0u; hb < batch; hb += 64u) {
                const uint32_t h_cnt = min(64u, batch - hb);
                const uint32_t ns0 = hb >> 3;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int ns = (int)ns0 + k;
                    const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                    const uint32_t ta = hb + la;
                    if (la < h_cnt) {
                        const float sca = w_gs8 * s_xsc[ta];
                        smem.s_out[la][lr0] = __float2half_rn(fminf(fmaxf(d0[ns] * sca, -65500.0f), 65500.0f));
                        smem.s_out[la][lr1] = __float2half_rn(fminf(fmaxf(d2[ns] * sca, -65500.0f), 65500.0f));
                    }
                    if (la + 1u < h_cnt) {
                        const float scb = w_gs8 * s_xsc[ta + 1u];
                        smem.s_out[la + 1u][lr0] = __float2half_rn(fminf(fmaxf(d1[ns] * scb, -65500.0f), 65500.0f));
                        smem.s_out[la + 1u][lr1] = __float2half_rn(fminf(fmaxf(d3[ns] * scb, -65500.0f), 65500.0f));
                    }
                }
                __syncthreads();
                if ((E & 7u) == 0u) {
                    for (uint32_t base = 0u; base < h_cnt; base += 16u) {
                        const uint32_t l_loc = base + (tid >> 5);
                        const uint32_t c8    = (tid & 31u) * 8u;
                        if (l_loc < h_cnt && (row_base + c8) < E) {
                            *(uint4*)(out_f16 + (uint64_t)(uint32_t)s_pairs[hb + l_loc] * E + row_base + c8)
                                = *(const uint4*)&smem.s_out[l_loc][c8];
                        }
                    }
                } else {
                    for (uint32_t base = 0u; base < h_cnt; base += 2u) {
                        const uint32_t l_loc = base + (tid >> 8);
                        const uint32_t c1    = tid & 255u;
                        if (l_loc < h_cnt && (row_base + c1) < E) {
                            out_f16[(uint64_t)(uint32_t)s_pairs[hb + l_loc] * E + row_base + c1] = smem.s_out[l_loc][c1];
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

static __device__ __forceinline__ uint32_t e2m1_byte_scaled_bf16x2(
    uint32_t word, uint32_t shift, uint32_t sc_bf16x2)
{
    uint32_t out;
    asm("{\n\t"
        ".reg .b32 t, v;\n\t"
        ".reg .b8 b;\n\t"
        "shr.u32 t, %1, %2;\n\t"
        "cvt.u8.u32 b, t;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v, b;\n\t"
        "mul.bf16x2 %0, v, %3;\n\t"
        "}" : "=r"(out) : "r"(word), "r"(shift), "r"(sc_bf16x2));
    return out;
}

/* ============================================================================
 * High-Occupancy SM121 W4A16 BF16 Tensor-Core Grouped MoE Prefill v4
 * Uses HMMA.16816.BF16 (Block=256, 2 CTAs/SM, M_TILE=64/128, N_TILE=128 with
 * 16-tok Zipfian tail skip, K_TILE=64 double-buffered cp.async SMEM, 128B
 * coalesced loads, ldmatrix.m8n8.x4, on-the-fly per-ks NVFP4->BF16 exact
 * unpack -> REG<=112, STACK:0, LOCAL:0!), fused FP32 SwiGLU -> streaming BF16
 * mid_bf16 epilogue, hot-first split-N exp_meta + exp_off, and deterministic
 * ATOMIC_REDUCE part_u64 (MOE_ATOMIC_FIXED_SCALE = 65536.0f)!
 * ============================================================================ */

static __global__ void __launch_bounds__(256, 2) moe_prefill_w4a16_bf16_tc_gate_up_kernel(
    __nv_bfloat16* __restrict__ mid_bf16,
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint32_t* __restrict__ exp_meta,
    const uint32_t* __restrict__ exp_off,
    const uint8_t* __restrict__ g_data, const uint8_t* __restrict__ g_bs, const float* __restrict__ g_sc,
    const uint8_t* __restrict__ u_data, const uint8_t* __restrict__ u_bs, const float* __restrict__ u_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride, uint32_t n_chunk = 0u)
{
    uint32_t e = blockIdx.y;
    uint32_t n_start = 0u;
    if (exp_meta != nullptr) {
        if (blockIdx.y >= exp_meta[0]) return;
        const uint32_t item = exp_meta[1u + blockIdx.y];
        e = item & 0xFFFFu;
        n_start = (item >> 16) * 128u;
    }
    const uint32_t cnt = (uint32_t)counts[e];
    if (n_start >= cnt) return;
    const uint32_t n_end = (n_chunk > 0u) ? min(cnt, n_start + n_chunk) : cnt;
    const uint32_t e_row0 = (exp_off != nullptr) ? exp_off[e] : 0u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const bool is_up = (warp >= 4u);
    const uint32_t sub_w = warp & 3u;
    const uint32_t row_base = blockIdx.x * 64u;
    const uint32_t r0 = row_base + sub_w * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < FF);
    const bool valid_r1 = (r1 < FF);

    const uint32_t J = Ep >> 4;
    const uint32_t row_bytes = Ep >> 1;
    const uint8_t* w_e  = (is_up ? u_data : g_data) + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = (is_up ? u_bs   : g_bs)   + (uint64_t)e * exp_scale_stride;

    __shared__ int32_t  s_pairs[128];
    __shared__ uint32_t s_toks[128];
    __shared__ union {
        alignas(16) uint32_t x[2][128][36];    /* 36.86 KiB: 2 stages x 128 tok x 64 BF16 (128B + 16B pad, 0 bank conflicts) */
        alignas(16) float    ep_buf[64][68];   /* 17.41 KiB: 64 tok x 64 cols FP32 in-place SwiGLU (0 bank conflicts) */
    } smem;

    const bool ns_is_8 = (NS == 8u);
    const uint32_t r_sf = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf = (tid4 & 1u) ? valid_r1 : valid_r0;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc = tid >> 3;          /* 0..31: 8 adjacent threads = 128B coalesced line! */
    const uint32_t x_c8   = tid & 7u;          /* 0..7 */
    const uint32_t b_sh   = tid4 * 8u;

    for (uint32_t n0 = n_start; n0 < n_end; n0 += 128u) {
        const uint32_t batch = min(128u, n_end - n0);
        if (tid < 128u) {
            if (tid < batch) {
                const int32_t p = lists[(uint64_t)e * cap + n0 + tid];
                const uint32_t tok = ns_is_8 ? ((uint32_t)p >> 3) : ((uint32_t)p / NS);
                s_pairs[tid] = p;
                s_toks[tid]  = tok;
            } else {
                s_pairs[tid] = 0;
                s_toks[tid]  = 0u;
            }
        }
        __syncthreads();

        float d0[16], d1[16], d2[16], d3[16];
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

        const bool evict_w = (n0 + 128u >= n_end);
        const uint64_t ef_pol = l2_evict_first_policy();
        auto ld_w_u2 = [&](const void* p) __attribute__((always_inline)) -> uint2 {
            return evict_w ? ld_evict_first_u2(p, ef_pol) : ld_nc_u2(p);
        };

        /* Prologue: cp.async k=0..63 into smem.x[0] (4x 16B/thread) overlapped with k=0..63 weights & scales! */
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t tl = x_tloc + g * 32u;
            cp_async_ca_16(&smem.x[0][tl][x_c8 * 4u],
                x_bf16 + (uint64_t)s_toks[tl] * E + (uint64_t)x_c8 * 8ull, (tl < batch) ? 16 : 0);
        }
        cp_async_commit();
        uint2 w0 = valid_r0 ? ld_w_u2(w_e + (uint64_t)r0 * row_bytes + tid4 * 8u) : make_uint2(0u, 0u);
        uint2 w1 = valid_r1 ? ld_w_u2(w_e + (uint64_t)r1 * row_bytes + tid4 * 8u) : make_uint2(0u, 0u);
        uint32_t sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, 0ull, J)) : 0u;
        cp_async_wait_all();
        __syncthreads();

        const uint32_t batch_ns2 = (batch + 15u) >> 4;

        for (uint32_t k0 = 0u; k0 < E; k0 += 64u) {
            const uint32_t stage = (k0 >> 6) & 1u;
            const uint32_t next  = stage ^ 1u;
            const uint32_t nk0   = k0 + 64u;

            if (nk0 < E) {
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t tl = x_tloc + g * 32u;
                    cp_async_ca_16(&smem.x[next][tl][x_c8 * 4u],
                        x_bf16 + (uint64_t)s_toks[tl] * E + nk0 + (uint64_t)x_c8 * 8ull, (tl < batch) ? 16 : 0);
                }
                cp_async_commit();
            }

            const uint32_t sf_peer = __shfl_xor_sync(0xffffffffu, sf_raw, 1);
            const uint32_t sf0 = (tid4 & 1u) ? sf_peer : sf_raw;
            const uint32_t sf1 = (tid4 & 1u) ? sf_raw  : sf_peer;

            uint2 nw0, nw1;
            uint32_t nsf = 0u;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t src_l = (gid << 2) | (uint32_t)ks;
                const uint32_t w0_lo = __shfl_sync(0xffffffffu, w0.x, src_l);
                const uint32_t w0_hi = __shfl_sync(0xffffffffu, w0.y, src_l);
                const uint32_t w1_lo = __shfl_sync(0xffffffffu, w1.x, src_l);
                const uint32_t w1_hi = __shfl_sync(0xffffffffu, w1.y, src_l);

                if (ks == 3 && nk0 < E) {
                    const uint32_t nkb = nk0 >> 1;
                    const uint64_t nj0 = (uint64_t)(nk0 >> 4);
                    nw0 = valid_r0 ? ld_w_u2(w_e + (uint64_t)r0 * row_bytes + nkb + tid4 * 8u) : make_uint2(0u, 0u);
                    nw1 = valid_r1 ? ld_w_u2(w_e + (uint64_t)r1 * row_bytes + nkb + tid4 * 8u) : make_uint2(0u, 0u);
                    nsf = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, nj0, J)) : 0u;
                }

                const uint32_t sc0 = e4m3_to_bf16x2_sm121((uint8_t)(sf0 >> ((uint32_t)ks * 8u)));
                const uint32_t sc1 = e4m3_to_bf16x2_sm121((uint8_t)(sf1 >> ((uint32_t)ks * 8u)));
                const uint32_t a0 = e2m1_byte_scaled_bf16x2(w0_lo, b_sh, sc0);
                const uint32_t a2 = e2m1_byte_scaled_bf16x2(w0_hi, b_sh, sc0);
                const uint32_t a1 = e2m1_byte_scaled_bf16x2(w1_lo, b_sh, sc1);
                const uint32_t a3 = e2m1_byte_scaled_bf16x2(w1_hi, b_sh, sc1);

                #pragma unroll
                for (int ns2 = 0; ns2 < 8; ++ns2) {
                    if ((uint32_t)ns2 < batch_ns2) {
                        const uint32_t ns0 = (uint32_t)ns2 * 2u;
                        uint32_t b0_a, b1_a, b0_b, b1_b;
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage][ns0 * 8u + ldm_tok_off][(uint32_t)ks * 8u + ldm_col_off]));
                        mma_m16n8k16_bf16_f32(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0, a1, a2, a3, b0_a, b1_a);
                        mma_m16n8k16_bf16_f32(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0, a1, a2, a3, b0_b, b1_b);
                    }
                }
            }
            if (nk0 < E) {
                w0 = nw0; w1 = nw1; sf_raw = nsf;
                cp_async_wait_all();
            }
            __syncthreads();
        }

        /* Exact FP32 SwiGLU -> streaming BF16 uint4 stores into expert-contiguous mid_bf16 (2 halves of 64 tok!) */
        const float w_gs = (is_up ? u_sc : g_sc)[e];
        const uint32_t lr0 = sub_w * 16u + gid;
        const uint32_t lr1 = lr0 + 8u;

        for (uint32_t hb = 0u; hb < batch; hb += 64u) {
            const uint32_t h_cnt = min(64u, batch - hb);
            const uint32_t ns0 = hb >> 3;
            if (!is_up) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int ns = (int)ns0 + k;
                    const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                    if (la < h_cnt) {
                        smem.ep_buf[la][lr0] = fast_silu_f32(d0[ns] * w_gs);
                        smem.ep_buf[la][lr1] = fast_silu_f32(d2[ns] * w_gs);
                    }
                    if (la + 1u < h_cnt) {
                        smem.ep_buf[la + 1u][lr0] = fast_silu_f32(d1[ns] * w_gs);
                        smem.ep_buf[la + 1u][lr1] = fast_silu_f32(d3[ns] * w_gs);
                    }
                }
            }
            __syncthreads();

            if (is_up) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int ns = (int)ns0 + k;
                    const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                    if (la < h_cnt) {
                        smem.ep_buf[la][lr0] *= (d0[ns] * w_gs);
                        smem.ep_buf[la][lr1] *= (d2[ns] * w_gs);
                    }
                    if (la + 1u < h_cnt) {
                        smem.ep_buf[la + 1u][lr0] *= (d1[ns] * w_gs);
                        smem.ep_buf[la + 1u][lr1] *= (d3[ns] * w_gs);
                    }
                }
            }
            __syncthreads();

            /* 256 threads = 32 rows x 8 uint4s (64 BF16s/row) x 2 steps = 64 rows! */
            const uint32_t c8 = (tid & 7u) * 8u;
            #pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                const uint32_t r_loc = step * 32u + (tid >> 3);
                if (r_loc < h_cnt && (row_base + c8) < FF) {
                    const float4 f0 = *(const float4*)&smem.ep_buf[r_loc][c8 + 0u];
                    const float4 f1 = *(const float4*)&smem.ep_buf[r_loc][c8 + 4u];
                    const uint2 b0 = pack_bf16x4(f0);
                    const uint2 b1 = pack_bf16x4(f1);
                    const uint64_t row = (exp_off != nullptr) ? (uint64_t)(e_row0 + n0 + hb + r_loc)
                                                              : (uint64_t)(uint32_t)s_pairs[hb + r_loc];
                    st_cs_u4(mid_bf16 + row * FF + row_base + c8, make_uint4(b0.x, b0.y, b1.x, b1.y));
                }
            }
            __syncthreads();
        }
    }
}

template <bool ATOMIC_REDUCE>
static __global__ void __launch_bounds__(256, 2) moe_prefill_w4a16_bf16_tc_down_kernel(
    __half* __restrict__ out_f16,
    const __nv_bfloat16* __restrict__ mid_bf16,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint32_t* __restrict__ exp_meta,
    const uint32_t* __restrict__ exp_off,
    const float* __restrict__ router_w,
    const uint8_t* __restrict__ w_data, const uint8_t* __restrict__ w_bs, const float* __restrict__ w_sc,
    uint32_t T_total, uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride, uint32_t slice_group = 1u, uint32_t n_chunk = 0u)
{
    uint32_t e = ATOMIC_REDUCE ? (blockIdx.x / slice_group) : blockIdx.y;
    const uint32_t slice128 = ATOMIC_REDUCE ? (blockIdx.y * slice_group + (blockIdx.x % slice_group)) : blockIdx.x;
    uint32_t n_start = 0u;
    if (exp_meta != nullptr) {
        if (e >= exp_meta[0]) return;
        const uint32_t item = exp_meta[1u + e];
        e = item & 0xFFFFu;
        n_start = (item >> 16) * 128u;
    }
    const uint32_t cnt = (uint32_t)counts[e];
    if (n_start >= cnt) return;
    const uint32_t n_end = (n_chunk > 0u) ? min(cnt, n_start + n_chunk) : cnt;
    const uint32_t e_row0 = (exp_off != nullptr) ? exp_off[e] : 0u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = slice128 * 128u;
    const uint32_t r0 = row_base + warp * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < E);
    const bool valid_r1 = (r1 < E);

    const uint32_t J = FFp >> 4;
    const uint32_t row_bytes = FFp >> 1;
    const uint8_t* w_e  = w_data + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = w_bs   + (uint64_t)e * exp_scale_stride;

    __shared__ int32_t  s_pairs[128];
    __shared__ uint32_t s_mrows[128];
    __shared__ float    s_rw[128];
    __shared__ union {
        alignas(16) uint32_t x[2][128][36];      /* 36.86 KiB double-buffered! */
        alignas(16) __half   s_out[64][136];     /* 17.41 KiB */
        alignas(16) uint32_t s_out_u32[64][132]; /* 33.79 KiB */
    } smem;

    const bool ns_is_8 = (NS == 8u);
    const uint32_t r_sf = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf = (tid4 & 1u) ? valid_r1 : valid_r0;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc = tid >> 3;
    const uint32_t x_c8   = tid & 7u;
    const uint32_t b_sh   = tid4 * 8u;

    for (uint32_t n0 = n_start; n0 < n_end; n0 += 128u) {
        const uint32_t batch = min(128u, n_end - n0);
        if (tid < 128u) {
            if (tid < batch) {
                const int32_t p = lists[(uint64_t)e * cap + n0 + tid];
                const uint32_t mid_row = (exp_off != nullptr) ? (e_row0 + n0 + tid) : (uint32_t)p;
                s_pairs[tid] = ATOMIC_REDUCE ? (int32_t)(ns_is_8 ? ((uint32_t)p >> 3) : ((uint32_t)p / NS)) : p;
                s_mrows[tid] = mid_row;
                if constexpr (ATOMIC_REDUCE) s_rw[tid] = router_w[(uint32_t)p];
            } else {
                s_pairs[tid] = 0;
                s_mrows[tid] = 0u;
                if constexpr (ATOMIC_REDUCE) s_rw[tid] = 0.0f;
            }
        }
        __syncthreads();

        float d0[16], d1[16], d2[16], d3[16];
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

        const uint64_t ef_pol = l2_evict_first_policy();
        const bool evict_w = (n0 + 128u >= n_end);
        auto ld_w_u2 = [&](const void* p) __attribute__((always_inline)) -> uint2 {
            return evict_w ? ld_evict_first_u2(p, ef_pol) : ld_nc_u2(p);
        };

        /* Prologue: cp.async.ca k=0..63 mid_bf16 into smem.x[0] (stays L2-hot across slice_group=4 sibling CTAs!) */
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t tl = x_tloc + g * 32u;
            cp_async_ca_16(&smem.x[0][tl][x_c8 * 4u],
                mid_bf16 + (uint64_t)s_mrows[tl] * FF + (uint64_t)x_c8 * 8ull, (tl < batch) ? 16 : 0);
        }
        cp_async_commit();
        uint2 w0 = valid_r0 ? ld_w_u2(w_e + (uint64_t)r0 * row_bytes + tid4 * 8u) : make_uint2(0u, 0u);
        uint2 w1 = valid_r1 ? ld_w_u2(w_e + (uint64_t)r1 * row_bytes + tid4 * 8u) : make_uint2(0u, 0u);
        uint32_t sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, 0ull, J)) : 0u;
        cp_async_wait_all();
        __syncthreads();

        const uint32_t batch_ns2 = (batch + 15u) >> 4;

        for (uint32_t k0 = 0u; k0 < FF; k0 += 64u) {
            const uint32_t stage = (k0 >> 6) & 1u;
            const uint32_t next  = stage ^ 1u;
            const uint32_t nk0   = k0 + 64u;

            if (nk0 < FF) {
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t tl = x_tloc + g * 32u;
                    cp_async_ca_16(&smem.x[next][tl][x_c8 * 4u],
                        mid_bf16 + (uint64_t)s_mrows[tl] * FF + nk0 + (uint64_t)x_c8 * 8ull, (tl < batch) ? 16 : 0);
                }
                cp_async_commit();
            }

            const uint32_t sf_peer = __shfl_xor_sync(0xffffffffu, sf_raw, 1);
            const uint32_t sf0 = (tid4 & 1u) ? sf_peer : sf_raw;
            const uint32_t sf1 = (tid4 & 1u) ? sf_raw  : sf_peer;

            uint2 nw0, nw1;
            uint32_t nsf = 0u;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t src_l = (gid << 2) | (uint32_t)ks;
                const uint32_t w0_lo = __shfl_sync(0xffffffffu, w0.x, src_l);
                const uint32_t w0_hi = __shfl_sync(0xffffffffu, w0.y, src_l);
                const uint32_t w1_lo = __shfl_sync(0xffffffffu, w1.x, src_l);
                const uint32_t w1_hi = __shfl_sync(0xffffffffu, w1.y, src_l);

                if (ks == 3 && nk0 < FF) {
                    const uint32_t nkb = nk0 >> 1;
                    const uint64_t nj0 = (uint64_t)(nk0 >> 4);
                    nw0 = valid_r0 ? ld_w_u2(w_e + (uint64_t)r0 * row_bytes + nkb + tid4 * 8u) : make_uint2(0u, 0u);
                    nw1 = valid_r1 ? ld_w_u2(w_e + (uint64_t)r1 * row_bytes + nkb + tid4 * 8u) : make_uint2(0u, 0u);
                    nsf = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, nj0, J)) : 0u;
                }

                const uint32_t sc0 = e4m3_to_bf16x2_sm121((uint8_t)(sf0 >> ((uint32_t)ks * 8u)));
                const uint32_t sc1 = e4m3_to_bf16x2_sm121((uint8_t)(sf1 >> ((uint32_t)ks * 8u)));
                const uint32_t a0 = e2m1_byte_scaled_bf16x2(w0_lo, b_sh, sc0);
                const uint32_t a2 = e2m1_byte_scaled_bf16x2(w0_hi, b_sh, sc0);
                const uint32_t a1 = e2m1_byte_scaled_bf16x2(w1_lo, b_sh, sc1);
                const uint32_t a3 = e2m1_byte_scaled_bf16x2(w1_hi, b_sh, sc1);

                #pragma unroll
                for (int ns2 = 0; ns2 < 8; ++ns2) {
                    if ((uint32_t)ns2 < batch_ns2) {
                        const uint32_t ns0 = (uint32_t)ns2 * 2u;
                        uint32_t b0_a, b1_a, b0_b, b1_b;
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage][ns0 * 8u + ldm_tok_off][(uint32_t)ks * 8u + ldm_col_off]));
                        mma_m16n8k16_bf16_f32(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0, a1, a2, a3, b0_a, b1_a);
                        mma_m16n8k16_bf16_f32(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0, a1, a2, a3, b0_b, b1_b);
                    }
                }
            }
            if (nk0 < FF) {
                w0 = nw0; w1 = nw1; sf_raw = nsf;
                cp_async_wait_all();
            }
            __syncthreads();
        }

        const float w_gs = w_sc[e];
        const uint32_t lr0 = warp * 16u + gid;
        const uint32_t lr1 = lr0 + 8u;
        if constexpr (ATOMIC_REDUCE) {
            const uint32_t c2 = tid & 63u;
            uint64_t* slice_out = ((uint64_t*)out_f16) + (uint64_t)slice128 * T_total * 64ull;
            const float w_gs_fix = w_gs * MOE_ATOMIC_FIXED_SCALE;
            constexpr float fix_lim = MOE_ATOMIC_FIXED_LIM;
            for (uint32_t hb = 0u; hb < batch; hb += 64u) {
                const uint32_t h_cnt = min(64u, batch - hb);
                const uint32_t ns0 = hb >> 3;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int ns = (int)ns0 + k;
                    const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                    const uint32_t ta = hb + la;
                    if (la < h_cnt) {
                        const float sca = w_gs_fix * s_rw[ta];
                        smem.s_out_u32[la][lr0] = (uint32_t)(__float2int_rn(fminf(fmaxf(d0[ns] * sca, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                        smem.s_out_u32[la][lr1] = (uint32_t)(__float2int_rn(fminf(fmaxf(d2[ns] * sca, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                    }
                    if (la + 1u < h_cnt) {
                        const float scb = w_gs_fix * s_rw[ta + 1u];
                        smem.s_out_u32[la + 1u][lr0] = (uint32_t)(__float2int_rn(fminf(fmaxf(d1[ns] * scb, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                        smem.s_out_u32[la + 1u][lr1] = (uint32_t)(__float2int_rn(fminf(fmaxf(d3[ns] * scb, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                    }
                }
                __syncthreads();
                for (uint32_t base = 0u; base < h_cnt; base += 4u) {
                    const uint32_t l_loc = base + (tid >> 6);
                    if (l_loc < h_cnt && (row_base + c2 * 2u + 1u) < E) {
                        const uint32_t tok = (uint32_t)s_pairs[hb + l_loc];
                        const uint2 v2 = *(const uint2*)&smem.s_out_u32[l_loc][c2 * 2u];
                        const uint64_t packed = (uint64_t)v2.x | ((uint64_t)v2.y << 32);
                        red_global_add_u64(slice_out + (uint64_t)tok * 64ull + c2, packed);
                    }
                }
                __syncthreads();
            }
        } else {
            for (uint32_t hb = 0u; hb < batch; hb += 64u) {
                const uint32_t h_cnt = min(64u, batch - hb);
                const uint32_t ns0 = hb >> 3;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int ns = (int)ns0 + k;
                    const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                    if (la < h_cnt) {
                        smem.s_out[la][lr0] = __float2half_rn(fminf(fmaxf(d0[ns] * w_gs, -65500.0f), 65500.0f));
                        smem.s_out[la][lr1] = __float2half_rn(fminf(fmaxf(d2[ns] * w_gs, -65500.0f), 65500.0f));
                    }
                    if (la + 1u < h_cnt) {
                        smem.s_out[la + 1u][lr0] = __float2half_rn(fminf(fmaxf(d1[ns] * w_gs, -65500.0f), 65500.0f));
                        smem.s_out[la + 1u][lr1] = __float2half_rn(fminf(fmaxf(d3[ns] * w_gs, -65500.0f), 65500.0f));
                    }
                }
                __syncthreads();
                if ((E & 7u) == 0u) {
                    for (uint32_t base = 0u; base < h_cnt; base += 16u) {
                        const uint32_t l_loc = base + (tid >> 4);
                        const uint32_t c8    = (tid & 15u) * 8u;
                        if (l_loc < h_cnt && (row_base + c8) < E) {
                            *(uint4*)(out_f16 + (uint64_t)(uint32_t)s_pairs[hb + l_loc] * E + row_base + c8)
                                = *(const uint4*)&smem.s_out[l_loc][c8];
                        }
                    }
                } else {
                    for (uint32_t base = 0u; base < h_cnt; base += 2u) {
                        const uint32_t l_loc = base + (tid >> 7);
                        const uint32_t c1    = tid & 127u;
                        if (l_loc < h_cnt && (row_base + c1) < E) {
                            out_f16[(uint64_t)(uint32_t)s_pairs[hb + l_loc] * E + row_base + c1] = smem.s_out[l_loc][c1];
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

/* ============================================================================
 * 2-Term Residual NVFP4 (OMMA.SF.16864) Grouped MoE Prefill (SPARKLES_PREFILL_MOE=nvfp4_2term)
 * - Decomposes activations x ~= (A_hi * sf_hi + A_lo * sf_lo) * s2 per 16-elem block
 *   using native SM121 E2M1 quantize + exact hardware cvt.rn.bf16x2.e2m1x2 residual.
 * - Reuses weight fragment & weight block scales ONCE per K_TILE=128 across BOTH hi & lo
 *   terms, accumulating directly into the SAME FP32 OMMA.SF.16864 accumulators (0 unpack,
 *   ~245 TFLOPS effective = 2x BF16 HMMA.16816, ~0.9% act RMSE).
 * - ZERO new device allocations & concurrent aux_stream safe:
 *     1) x_2term packed into d_part_raw (dead during gate_up; zeroed before down).
 *     2) mid_bf16 quantized IN-PLACE per row inside d_mid_raw (1024 B -> 580 B for FF=512).
 * - High-occupancy Block=256 (2 CTAs/SM, REG<=128, SHARED<=36 KiB, STACK:0 LOCAL:0).
 * ============================================================================ */

static __device__ __forceinline__ void quant_block16_2term_f32(
    const float (&v)[16],
    float s2,
    float inv_6s2,
    uint2& q_hi_out,
    uint2& q_lo_out,
    uint8_t& sf_hi_out,
    uint8_t& sf_lo_out)
{
    float bmax_hi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        bmax_hi = fmaxf(bmax_hi, fabsf(v[i]));
    }
    if (!(bmax_hi > 0.0f)) {
        q_hi_out  = make_uint2(0u, 0u);
        q_lo_out  = make_uint2(0u, 0u);
        sf_hi_out = 0u;
        sf_lo_out = 0u;
        return;
    }

    uint8_t sf_hi = dev_float_to_ue4m3_rn(fminf(fmaxf(bmax_hi * inv_6s2, 0.0f), 448.0f));
    if (sf_hi == 0u) sf_hi = 1u;
    sf_hi_out = sf_hi;
    const float scale_hi = s2 * e4m3_to_f32(sf_hi);
    const float inv_hi   = fast_rcp_f32(scale_hi);

    float rem[16];
    float bmax_lo = 0.0f;
    uint32_t hi_w0 = 0u, hi_w1 = 0u;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint8_t qb = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(v[2 * p] * inv_hi, v[2 * p + 1] * inv_hi),
            __NV_E2M1, cudaRoundNearest);
        if (p < 4) hi_w0 |= ((uint32_t)qb << (p * 8));
        else       hi_w1 |= ((uint32_t)qb << ((p - 4) * 8));
        const float2 dq = fp4x2_to_f32x2(qb);
        const float r0 = fmaf(-dq.x, scale_hi, v[2 * p]);
        const float r1 = fmaf(-dq.y, scale_hi, v[2 * p + 1]);
        rem[2 * p]     = r0;
        rem[2 * p + 1] = r1;
        bmax_lo = fmaxf(bmax_lo, fmaxf(fabsf(r0), fabsf(r1)));
    }
    q_hi_out = make_uint2(hi_w0, hi_w1);

    if (!(bmax_lo > 0.0f)) {
        q_lo_out  = make_uint2(0u, 0u);
        sf_lo_out = 0u;
        return;
    }
    uint8_t sf_lo = dev_float_to_ue4m3_rn(fminf(fmaxf(bmax_lo * inv_6s2, 0.0f), 448.0f));
    if (sf_lo == 0u) sf_lo = 1u;
    sf_lo_out = sf_lo;
    const float inv_lo = fast_rcp_f32(s2 * e4m3_to_f32(sf_lo));
    uint32_t lo_w0 = 0u, lo_w1 = 0u;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint8_t qb = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(rem[2 * p] * inv_lo, rem[2 * p + 1] * inv_lo),
            __NV_E2M1, cudaRoundNearest);
        if (p < 4) lo_w0 |= ((uint32_t)qb << (p * 8));
        else       lo_w1 |= ((uint32_t)qb << ((p - 4) * 8));
    }
    q_lo_out = make_uint2(lo_w0, lo_w1);
}

static __device__ __forceinline__ void load_bf16_block16_to_f32(
    const __nv_bfloat16* __restrict__ ptr, float (&v)[16])
{
    const uint4 u0 = ld_nc_u4(ptr + 0u);
    const uint4 u1 = ld_nc_u4(ptr + 8u);
    v[0]  = bf16x2_lo_f32(u0.x); v[1]  = bf16x2_hi_f32(u0.x);
    v[2]  = bf16x2_lo_f32(u0.y); v[3]  = bf16x2_hi_f32(u0.y);
    v[4]  = bf16x2_lo_f32(u0.z); v[5]  = bf16x2_hi_f32(u0.z);
    v[6]  = bf16x2_lo_f32(u0.w); v[7]  = bf16x2_hi_f32(u0.w);
    v[8]  = bf16x2_lo_f32(u1.x); v[9]  = bf16x2_hi_f32(u1.x);
    v[10] = bf16x2_lo_f32(u1.y); v[11] = bf16x2_hi_f32(u1.y);
    v[12] = bf16x2_lo_f32(u1.z); v[13] = bf16x2_hi_f32(u1.z);
    v[14] = bf16x2_lo_f32(u1.w); v[15] = bf16x2_hi_f32(u1.w);
}

static __device__ __forceinline__ void load_f32_block16(
    const float* __restrict__ ptr, float (&v)[16])
{
    const float4 f0 = *(const float4*)(ptr + 0u);
    const float4 f1 = *(const float4*)(ptr + 4u);
    const float4 f2 = *(const float4*)(ptr + 8u);
    const float4 f3 = *(const float4*)(ptr + 12u);
    v[0]  = f0.x; v[1]  = f0.y; v[2]  = f0.z; v[3]  = f0.w;
    v[4]  = f1.x; v[5]  = f1.y; v[6]  = f1.z; v[7]  = f1.w;
    v[8]  = f2.x; v[9]  = f2.y; v[10] = f2.z; v[11] = f2.w;
    v[12] = f3.x; v[13] = f3.y; v[14] = f3.z; v[15] = f3.w;
}

/* Pack 8 lanes' (sf_hi, sf_lo) within an 8-thread K_TILE=128 group into 16B uint4:
 * [sf_hi[0..3], sf_hi[4..7], sf_lo[0..3], sf_lo[4..7]]. Must be called warp-uniformly. */
static __device__ __forceinline__ uint4 pack_sf8_2term_subwarp(uint8_t sf_hi, uint8_t sf_lo) {
    const uint32_t hi_u = (uint32_t)sf_hi;
    const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
    const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
    const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);

    const uint32_t lo_u = (uint32_t)sf_lo;
    const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
    const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
    const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
    return make_uint4(h03, h47, l03, l47);
}

/* Per-token BF16/FP32 -> K_TILE=128 interleaved 2-Term Residual NVFP4:
 * - dst_q_2t:  [nrows, K/128, 128B] where [0..63] = q_hi, [64..127] = q_lo (128B coalesced line/tok!)
 * - dst_sf_2t: [nrows, K/128, 16B]  where [0..7]  = sf_hi, [8..15]  = sf_lo (16B single cp.async!)
 * - dst_gsc:   [nrows] shared FP32 global scale s2 = max(rmax / (6*448), 1e-12).
 * K=2048 fast path: 1 CTA of 128 threads/row -> 1 block-16/thread -> 1-PASS in registers! */
template <bool SRC_BF16>
static __global__ void __launch_bounds__(128) quant_x_to_nvfp4_2term_kernel(
    uint8_t* __restrict__ dst_q_2t,
    uint8_t* __restrict__ dst_sf_2t,
    float* __restrict__ dst_gsc,
    const void* __restrict__ src,
    uint32_t nrows, uint32_t K)
{
    const uint32_t r = blockIdx.x;
    if (r >= nrows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t J   = K >> 4;
    uint8_t* qrow  = dst_q_2t  + (uint64_t)r * K;
    uint8_t* sfrow = dst_sf_2t + (uint64_t)r * (K >> 3);
    __shared__ float s_rmax[4];

    if (K == 2048u) {
        float v[16];
        if constexpr (SRC_BF16) {
            load_bf16_block16_to_f32((const __nv_bfloat16*)src + (uint64_t)r * 2048ull + (uint64_t)tid * 16u, v);
        } else {
            load_f32_block16((const float*)src + (uint64_t)r * 2048ull + (uint64_t)tid * 16u, v);
        }
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
        float wmax = warp_max(bmax);
        if ((tid & 31u) == 0u) s_rmax[tid >> 5] = wmax;
        __syncthreads();
        if (tid == 0u) {
            const float mx = fmaxf(fmaxf(s_rmax[0], s_rmax[1]), fmaxf(s_rmax[2], s_rmax[3]));
            const float s2 = fmaxf(mx * (1.0f / (6.0f * 448.0f)), 1e-12f);
            s_rmax[0] = s2;
            dst_gsc[r] = s2;
        }
        __syncthreads();
        const float s2 = s_rmax[0];
        const float inv_6s2 = fast_rcp_f32(6.0f * s2);

        uint2 q_hi, q_lo;
        uint8_t sf_hi, sf_lo;
        quant_block16_2term_f32(v, s2, inv_6s2, q_hi, q_lo, sf_hi, sf_lo);

        const uint32_t k128 = tid >> 3;
        const uint32_t b8   = tid & 7u;
        uint8_t* q_blk = qrow + (uint64_t)k128 * 128ull;
        st_cs_u2(q_blk + (uint64_t)b8 * 8ull, q_hi);
        st_cs_u2(q_blk + 64ull + (uint64_t)b8 * 8ull, q_lo);
        const uint4 sf16 = pack_sf8_2term_subwarp(sf_hi, sf_lo);
        if (b8 == 0u) {
            st_cs_u4(sfrow + (uint64_t)k128 * 16ull, sf16);
        }
        return;
    }

    float t_max = 0.0f;
    for (uint32_t j = tid; j < J; j += 128u) {
        float v[16];
        if constexpr (SRC_BF16) {
            load_bf16_block16_to_f32((const __nv_bfloat16*)src + (uint64_t)r * K + (uint64_t)j * 16u, v);
        } else {
            load_f32_block16((const float*)src + (uint64_t)r * K + (uint64_t)j * 16u, v);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) t_max = fmaxf(t_max, fabsf(v[i]));
    }
    float wmax = warp_max(t_max);
    if ((tid & 31u) == 0u) s_rmax[tid >> 5] = wmax;
    __syncthreads();
    if (tid == 0u) {
        const float mx = fmaxf(fmaxf(s_rmax[0], s_rmax[1]), fmaxf(s_rmax[2], s_rmax[3]));
        const float s2 = fmaxf(mx * (1.0f / (6.0f * 448.0f)), 1e-12f);
        s_rmax[0] = s2;
        dst_gsc[r] = s2;
    }
    __syncthreads();
    const float s2 = s_rmax[0];
    const float inv_6s2 = fast_rcp_f32(6.0f * s2);

    for (uint32_t j_base = 0u; j_base < J; j_base += 128u) {
        const uint32_t j = j_base + tid;
        uint2 q_hi = make_uint2(0u, 0u), q_lo = make_uint2(0u, 0u);
        uint8_t sf_hi = 0u, sf_lo = 0u;
        if (j < J) {
            float v[16];
            if constexpr (SRC_BF16) {
                load_bf16_block16_to_f32((const __nv_bfloat16*)src + (uint64_t)r * K + (uint64_t)j * 16u, v);
            } else {
                load_f32_block16((const float*)src + (uint64_t)r * K + (uint64_t)j * 16u, v);
            }
            quant_block16_2term_f32(v, s2, inv_6s2, q_hi, q_lo, sf_hi, sf_lo);
        }
        const uint4 sf16 = pack_sf8_2term_subwarp(sf_hi, sf_lo);
        if (j < J) {
            const uint32_t k128 = j >> 3;
            const uint32_t b8   = j & 7u;
            uint8_t* q_blk = qrow + (uint64_t)k128 * 128ull;
            st_cs_u2(q_blk + (uint64_t)b8 * 8ull, q_hi);
            st_cs_u2(q_blk + 64ull + (uint64_t)b8 * 8ull, q_lo);
            if (b8 == 0u) {
                st_cs_u4(sfrow + (uint64_t)k128 * 16ull, sf16);
            }
        }
    }
}

/* In-place per-row BF16 -> 2-Term Residual NVFP4 inside d_mid for FF=512 (1024 B -> 580 B/row!).
 * - 1 warp (32 lanes) owns 1 complete 512-elem row (16 elems/lane in registers, 4 rows/CTA!).
 * - __syncwarp() ensures all 1024 B are read into registers before any byte is written back.
 * - Row layout at offset r * 1024:
 *     [0..511]:   q_2t  (4 x 128B K_TILE chunks: [hi(64B), lo(64B)])
 *     [512..575]: sf_2t (4 x 16B  K_TILE chunks: [sf_hi(8B), sf_lo(8B)])
 *     [576..579]: float s2 (shared FP32 global scale)
 *     [640..1023]: unused 3 x 128B L2 lines discarded without DRAM writeback! */
static __global__ void __launch_bounds__(128) quant_mid_bf16_to_nvfp4_2term_inplace_ff512_kernel(
    __nv_bfloat16* __restrict__ mid_bf16,
    uint32_t nrows)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 4u + warp;
    if (r >= nrows) return;

    uint8_t* row_bytes = (uint8_t*)mid_bf16 + (uint64_t)r * 1024ull;
    const __nv_bfloat16* srow = (const __nv_bfloat16*)row_bytes;

    float v[16];
    load_bf16_block16_to_f32(srow + (uint64_t)lane * 16u, v);

    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    const float rmax = warp_max(bmax);
    const float s2   = fmaxf(rmax * (1.0f / (6.0f * 448.0f)), 1e-12f);
    const float inv_6s2 = fast_rcp_f32(6.0f * s2);

    uint2 q_hi, q_lo;
    uint8_t sf_hi, sf_lo;
    quant_block16_2term_f32(v, s2, inv_6s2, q_hi, q_lo, sf_hi, sf_lo);
    const uint4 sf16 = pack_sf8_2term_subwarp(sf_hi, sf_lo);

    __syncwarp();

    const uint32_t k128 = lane >> 3;
    const uint32_t b8   = lane & 7u;
    uint8_t* q_blk = row_bytes + (uint64_t)k128 * 128ull;
    *(uint2*)(q_blk + (uint64_t)b8 * 8ull)         = q_hi;
    *(uint2*)(q_blk + 64ull + (uint64_t)b8 * 8ull) = q_lo;
    if (b8 == 0u) {
        *(uint4*)(row_bytes + 512ull + (uint64_t)k128 * 16ull) = sf16;
    }
    if (lane == 0u) {
        *(float*)(row_bytes + 576ull) = s2;
    }
    if (lane < 3u) {
        l2_discard_128b(row_bytes + 640ull + (uint64_t)lane * 128ull);
    }
}

/* General in-place per-row BF16 -> 2-Term Residual NVFP4 for any FF % 128 == 0, FF <= 2048.
 * 1 CTA of 128 threads/row: every active thread loads its 16 BF16 elements into registers before
 * __syncthreads(), guaranteeing 100% race-free in-place overwrite inside row stride FF * 2 B. */
static __global__ void __launch_bounds__(128) quant_mid_bf16_to_nvfp4_2term_inplace_gen_kernel(
    __nv_bfloat16* __restrict__ mid_bf16,
    uint32_t nrows, uint32_t FF)
{
    const uint32_t r = blockIdx.x;
    if (r >= nrows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t J   = FF >> 4;
    uint8_t* row_bytes = (uint8_t*)mid_bf16 + (uint64_t)r * ((uint64_t)FF * 2ull);
    const __nv_bfloat16* srow = (const __nv_bfloat16*)row_bytes;
    __shared__ float s_rmax[4];

    float v[16];
    float bmax = 0.0f;
    if (tid < J) {
        load_bf16_block16_to_f32(srow + (uint64_t)tid * 16u, v);
        #pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    }
    float wmax = warp_max(bmax);
    if ((tid & 31u) == 0u) s_rmax[tid >> 5] = wmax;
    __syncthreads(); /* All 128 threads have finished reading BF16 row into registers! */

    if (tid == 0u) {
        const float mx = fmaxf(fmaxf(s_rmax[0], s_rmax[1]), fmaxf(s_rmax[2], s_rmax[3]));
        s_rmax[0] = fmaxf(mx * (1.0f / (6.0f * 448.0f)), 1e-12f);
    }
    __syncthreads();
    const float s2 = s_rmax[0];
    const float inv_6s2 = fast_rcp_f32(6.0f * s2);

    uint2 q_hi = make_uint2(0u, 0u), q_lo = make_uint2(0u, 0u);
    uint8_t sf_hi = 0u, sf_lo = 0u;
    if (tid < J) {
        quant_block16_2term_f32(v, s2, inv_6s2, q_hi, q_lo, sf_hi, sf_lo);
    }
    const uint4 sf16 = pack_sf8_2term_subwarp(sf_hi, sf_lo);
    if (tid < J) {
        const uint32_t k128 = tid >> 3;
        const uint32_t b8   = tid & 7u;
        uint8_t* q_blk = row_bytes + (uint64_t)k128 * 128ull;
        *(uint2*)(q_blk + (uint64_t)b8 * 8ull)         = q_hi;
        *(uint2*)(q_blk + 64ull + (uint64_t)b8 * 8ull) = q_lo;
        if (b8 == 0u) {
            *(uint4*)(row_bytes + (uint64_t)FF + (uint64_t)k128 * 16ull) = sf16;
        }
    }
    if (tid == 0u) {
        *(float*)(row_bytes + (uint64_t)FF + (uint64_t)(FF >> 3)) = s2;
    }
}

/* Native Blackwell SM121 2-Term Residual NVFP4 OMMA.SF.16864 MoE Gate+Up+SwiGLU
 * (M_TILE=64, N_TILE=64, K_TILE=128, Block=256, 2 CTAs/SM, ~23.3 KiB SMEM, REG<=112, STACK:0 LOCAL:0!)
 * - 4 gate warps + 4 up warps share double-buffered 2-term (q_hi, q_lo, sf) SMEM tile.
 * - Each K_TILE=128 loads weights ONCE, then issues hi + lo OMMA.SF.16864 into the SAME acc regs!
 * - Exact FP32 SwiGLU epilogue writes streaming BF16 uint4s into mid_bf16. */
static __global__ void __launch_bounds__(256, 2) moe_prefill_nvfp4_2term_gate_up_kernel(
    __nv_bfloat16* __restrict__ mid_bf16,
    const uint8_t* __restrict__ x_q_2t,
    const uint8_t* __restrict__ x_sf_2t,
    const float* __restrict__ x_gsc,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint32_t* __restrict__ exp_meta,
    const uint32_t* __restrict__ exp_off,
    const uint8_t* __restrict__ g_data, const uint8_t* __restrict__ g_bs, const float* __restrict__ g_sc,
    const uint8_t* __restrict__ u_data, const uint8_t* __restrict__ u_bs, const float* __restrict__ u_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride, uint32_t n_chunk = 0u)
{
    uint32_t e = blockIdx.y;
    uint32_t n_start = 0u;
    if (exp_meta != nullptr) {
        if (blockIdx.y >= exp_meta[0]) return;
        const uint32_t item = exp_meta[1u + blockIdx.y];
        e = item & 0xFFFFu;
        n_start = (item >> 16) * 128u;
    }
    const uint32_t cnt = (uint32_t)counts[e];
    if (n_start >= cnt) return;
    const uint32_t n_end  = (n_chunk > 0u) ? min(cnt, n_start + n_chunk) : cnt;
    const uint32_t e_row0 = (exp_off != nullptr) ? exp_off[e] : 0u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const bool is_up      = (warp >= 4u);
    const uint32_t sub_w  = warp & 3u;
    const uint32_t row_base = blockIdx.x * 64u;
    const uint32_t lr0    = sub_w * 16u + gid;
    const uint32_t lr1    = lr0 + 8u;
    const uint32_t r0     = row_base + lr0;
    const uint32_t r1     = row_base + lr1;
    const bool valid_r0   = (r0 < FF);
    const bool valid_r1   = (r1 < FF);

    const uint64_t J         = Ep >> 4;
    const uint64_t row_bytes = Ep >> 1;
    const uint8_t* w_e  = (is_up ? u_data : g_data) + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = (is_up ? u_bs   : g_bs)   + (uint64_t)e * exp_scale_stride;

    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_toks[64];
    __shared__ float    s_xsc[64];
    __shared__ union {
        struct {
            alignas(16) uint32_t q_hi[64][20]; /*  5.12 KiB (16B aligned, 0-way MMA bank conflicts) */
            alignas(16) uint32_t q_lo[64][20]; /*  5.12 KiB */
            alignas(16) uint32_t sf[64][4];    /*  1.02 KiB: [0..1]=sf_hi(ks=0,1), [2..3]=sf_lo(ks=0,1) */
        } x[2];                                /* 22.53 KiB double-buffered! */
        alignas(16) float ep_buf[64][68];      /* 17.41 KiB FP32 SwiGLU scratch (0 bank conflicts) */
    } smem;

    const bool ns_is_8        = (NS == 8u);
    const uint32_t r_sf       = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf       = (tid4 & 1u) ? valid_r1 : valid_r0;
    const uint64_t j_sf_delta = (tid4 & 2u) ? 4ull : 0ull;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc     = tid >> 3;        /* 0..31: 8 threads = 128B coalesced line (hi+lo)! */
    const uint32_t x_c16      = tid & 7u;        /* 0..3 -> q_hi, 4..7 -> q_lo */
    const bool     x_is_lo    = (x_c16 >= 4u);
    const uint32_t x_c4_col   = (x_c16 & 3u) * 4u;
    const uint32_t x_sf_stride = E >> 3;

    for (uint32_t n0 = n_start; n0 < n_end; n0 += 64u) {
        const uint32_t batch = min(64u, n_end - n0);
        if (tid < 64u) {
            if (tid < batch) {
                const int32_t  p   = lists[(uint64_t)e * cap + n0 + tid];
                const uint32_t tok = ns_is_8 ? ((uint32_t)p >> 3) : ((uint32_t)p / NS);
                s_pairs[tid] = p;
                s_toks[tid]  = tok;
                s_xsc[tid]   = x_gsc[tok];
            } else {
                s_pairs[tid] = 0;
                s_toks[tid]  = 0u;
                s_xsc[tid]   = 0.0f;
            }
        }
        __syncthreads();

        float d0[8], d1[8], d2[8], d3[8];
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

        const uint64_t q_off0 = (uint64_t)s_toks[x_tloc] * E + (uint64_t)x_c16 * 16ull;
        const uint64_t q_off1 = (uint64_t)s_toks[x_tloc + 32u] * E + (uint64_t)x_c16 * 16ull;
        const uint64_t sf_off = (tid < 64u) ? ((uint64_t)s_toks[tid] * x_sf_stride) : 0ull;
        const bool evict_w = (n0 + 64u >= n_end);
        const uint64_t ef_pol = l2_evict_first_policy();
        auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
            return evict_w ? ld_evict_first_u4(p, ef_pol) : ld_nc_u4(p);
        };

        /* Prologue: non-blocking cp.async k0=0 2-term (q_hi, q_lo, sf) into smem.x[0] overlapped with weights! */
        if ((x_tloc & ~15u) < batch) {
            uint32_t* dst0 = x_is_lo ? &smem.x[0].q_lo[x_tloc][x_c4_col] : &smem.x[0].q_hi[x_tloc][x_c4_col];
            cp_async_ca_16(dst0, (x_tloc < batch) ? (x_q_2t + q_off0) : x_q_2t, (x_tloc < batch) ? 16 : 0);
        }
        if (((x_tloc + 32u) & ~15u) < batch) {
            const uint32_t tl1 = x_tloc + 32u;
            uint32_t* dst1 = x_is_lo ? &smem.x[0].q_lo[tl1][x_c4_col] : &smem.x[0].q_hi[tl1][x_c4_col];
            cp_async_ca_16(dst1, (tl1 < batch) ? (x_q_2t + q_off1) : x_q_2t, (tl1 < batch) ? 16 : 0);
        }
        if (tid < 64u && (tid & ~15u) < batch) {
            cp_async_ca_16(&smem.x[0].sf[tid][0],
                (tid < batch) ? (x_sf_2t + sf_off) : x_sf_2t, (tid < batch) ? 16 : 0);
        }
        cp_async_commit();

        uint4 w0 = valid_r0 ? ld_w_u4(w_e + (uint64_t)r0 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = valid_r1 ? ld_w_u4(w_e + (uint64_t)r1 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, j_sf_delta, J)) : 0u;
        cp_async_wait_all();
        __syncthreads();

        for (uint32_t k0 = 0u; k0 < E; k0 += 128u) {
            const uint32_t stage = (k0 >> 7) & 1u;
            const uint32_t next  = stage ^ 1u;
            const uint32_t nk0   = k0 + 128u;

            if (nk0 < E) {
                if ((x_tloc & ~15u) < batch) {
                    uint32_t* dst0 = x_is_lo ? &smem.x[next].q_lo[x_tloc][x_c4_col] : &smem.x[next].q_hi[x_tloc][x_c4_col];
                    cp_async_ca_16(dst0, (x_tloc < batch) ? (x_q_2t + q_off0 + nk0) : x_q_2t, (x_tloc < batch) ? 16 : 0);
                }
                if (((x_tloc + 32u) & ~15u) < batch) {
                    const uint32_t tl1 = x_tloc + 32u;
                    uint32_t* dst1 = x_is_lo ? &smem.x[next].q_lo[tl1][x_c4_col] : &smem.x[next].q_hi[tl1][x_c4_col];
                    cp_async_ca_16(dst1, (tl1 < batch) ? (x_q_2t + q_off1 + nk0) : x_q_2t, (tl1 < batch) ? 16 : 0);
                }
                if (tid < 64u && (tid & ~15u) < batch) {
                    cp_async_ca_16(&smem.x[next].sf[tid][0],
                        (tid < batch) ? (x_sf_2t + sf_off + (nk0 >> 3)) : x_sf_2t, (tid < batch) ? 16 : 0);
                }
                cp_async_commit();
            }

            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            moe_transpose_w_k128(w0, tid4, a0_0, a2_0, a0_1, a2_1);
            moe_transpose_w_k128(w1, tid4, a1_0, a3_0, a1_1, a3_1);
            const uint32_t sfa_0 = sf_raw;
            const uint32_t sfa_1 = __shfl_xor_sync(0xffffffffu, sf_raw, 2);

            /* ks = 0: reuse weight fragment (a0_0..a3_0, sfa_0) across BOTH hi and lo terms! */
            #pragma unroll
            for (int q4 = 0; q4 < 2; ++q4) {
                const uint32_t tok_q4 = (uint32_t)q4 * 32u;
                if (tok_q4 < batch) {
                    const uint32_t ns0 = (uint32_t)q4 * 4u;
                    const bool sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                    const uint32_t sfb4_hi = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][0] : 0u;
                    const uint32_t sfb4_lo = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][2] : 0u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4_hi);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4_hi);
                    }
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_lo[ns0 * 8u + ldm_tok_off][ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4_lo);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4_lo);
                    }
                    if ((tok_q4 + 16u) < batch) {
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4_hi);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4_hi);
                        }
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_lo[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4_lo);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4_lo);
                        }
                    }
                }
            }

            /* Software-pipeline next K_TILE weights behind ks=1 MMAs! */
            if (nk0 < E) {
                const uint32_t nkb = nk0 >> 1;
                const uint64_t nj0 = (uint64_t)(nk0 >> 4) + j_sf_delta;
                w0 = valid_r0 ? ld_w_u4(w_e + (uint64_t)r0 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                w1 = valid_r1 ? ld_w_u4(w_e + (uint64_t)r1 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, nj0, J)) : 0u;
            }

            /* ks = 1 */
            #pragma unroll
            for (int q4 = 0; q4 < 2; ++q4) {
                const uint32_t tok_q4 = (uint32_t)q4 * 32u;
                if (tok_q4 < batch) {
                    const uint32_t ns0 = (uint32_t)q4 * 4u;
                    const bool sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                    const uint32_t sfb4_hi = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][1] : 0u;
                    const uint32_t sfb4_lo = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][3] : 0u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4_hi);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4_hi);
                    }
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_lo[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4_lo);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4_lo);
                    }
                    if ((tok_q4 + 16u) < batch) {
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4_hi);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4_hi);
                        }
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_lo[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4_lo);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4_lo);
                        }
                    }
                }
            }

            if (nk0 < E) cp_async_wait_all();
            __syncthreads();
        }

        /* Single-pass FP32 SwiGLU -> streaming BF16 uint4 stores into mid_bf16 (N_TILE=64 -> 0 hb loop!) */
        const float w_gs = (is_up ? u_sc : g_sc)[e];
        if (!is_up) {
            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                const uint32_t la = (uint32_t)ns * 8u + tid4 * 2u;
                if (la < batch) {
                    const float sca = w_gs * s_xsc[la];
                    smem.ep_buf[la][lr0] = fast_silu_f32(d0[ns] * sca);
                    smem.ep_buf[la][lr1] = fast_silu_f32(d2[ns] * sca);
                }
                if (la + 1u < batch) {
                    const float scb = w_gs * s_xsc[la + 1u];
                    smem.ep_buf[la + 1u][lr0] = fast_silu_f32(d1[ns] * scb);
                    smem.ep_buf[la + 1u][lr1] = fast_silu_f32(d3[ns] * scb);
                }
            }
        }
        __syncthreads();

        if (is_up) {
            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                const uint32_t la = (uint32_t)ns * 8u + tid4 * 2u;
                if (la < batch) {
                    const float sca = w_gs * s_xsc[la];
                    smem.ep_buf[la][lr0] *= (d0[ns] * sca);
                    smem.ep_buf[la][lr1] *= (d2[ns] * sca);
                }
                if (la + 1u < batch) {
                    const float scb = w_gs * s_xsc[la + 1u];
                    smem.ep_buf[la + 1u][lr0] *= (d1[ns] * scb);
                    smem.ep_buf[la + 1u][lr1] *= (d3[ns] * scb);
                }
            }
        }
        __syncthreads();

        const uint32_t c8 = (tid & 7u) * 8u;
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t r_loc = step * 32u + (tid >> 3);
            if (r_loc < batch && (row_base + c8) < FF) {
                const float4 f0 = *(const float4*)&smem.ep_buf[r_loc][c8 + 0u];
                const float4 f1 = *(const float4*)&smem.ep_buf[r_loc][c8 + 4u];
                const uint2  b0 = pack_bf16x4(f0);
                const uint2  b1 = pack_bf16x4(f1);
                const uint64_t row = (exp_off != nullptr) ? (uint64_t)(e_row0 + n0 + r_loc)
                                                          : (uint64_t)(uint32_t)s_pairs[r_loc];
                st_cs_u4(mid_bf16 + row * FF + row_base + c8, make_uint4(b0.x, b0.y, b1.x, b1.y));
            }
        }
        __syncthreads();
    }
}

/* Native Blackwell SM121 2-Term Residual NVFP4 OMMA.SF.16864 MoE Down Projection
 * (M_TILE=128, N_TILE=64, K_TILE=128, Block=256, 2 CTAs/SM, ~34.5 KiB SMEM, REG<=112, STACK:0 LOCAL:0!)
 * - Reads in-place row-packed 2-term mid_bytes (row stride FF * 2 B: q_2t[FF], sf_2t[FF/8], gsc[4]).
 * - Writes exact deterministic slice-major [E/128, T, 64] packed 2x32b red.global.add.u64 (MOE_ATOMIC_FIXED_SCALE=65536). */
template <bool ATOMIC_REDUCE>
static __global__ void __launch_bounds__(256, 2) moe_prefill_nvfp4_2term_down_kernel(
    __half* __restrict__ out_f16,
    const uint8_t* __restrict__ mid_bytes,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint32_t* __restrict__ exp_meta,
    const uint32_t* __restrict__ exp_off,
    const float* __restrict__ router_w,
    const uint8_t* __restrict__ w_data, const uint8_t* __restrict__ w_bs, const float* __restrict__ w_sc,
    uint32_t T_total, uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride, uint32_t slice_group = 1u, uint32_t n_chunk = 0u)
{
    uint32_t e = ATOMIC_REDUCE ? (blockIdx.x / slice_group) : blockIdx.y;
    const uint32_t slice128 = ATOMIC_REDUCE ? (blockIdx.y * slice_group + (blockIdx.x % slice_group)) : blockIdx.x;
    uint32_t n_start = 0u;
    if (exp_meta != nullptr) {
        if (e >= exp_meta[0]) return;
        const uint32_t item = exp_meta[1u + e];
        e = item & 0xFFFFu;
        n_start = (item >> 16) * 128u;
    }
    const uint32_t cnt = (uint32_t)counts[e];
    if (n_start >= cnt) return;
    const uint32_t n_end  = (n_chunk > 0u) ? min(cnt, n_start + n_chunk) : cnt;
    const uint32_t e_row0 = (exp_off != nullptr) ? exp_off[e] : 0u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = slice128 * 128u;
    const uint32_t lr0  = warp * 16u + gid;
    const uint32_t lr1  = lr0 + 8u;
    const uint32_t r0   = row_base + lr0;
    const uint32_t r1   = row_base + lr1;
    const bool valid_r0 = (r0 < E);
    const bool valid_r1 = (r1 < E);

    const uint64_t J         = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint8_t* w_e  = w_data + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = w_bs   + (uint64_t)e * exp_scale_stride;

    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_mrows[64];
    __shared__ float    s_xsc[64];
    __shared__ union {
        struct {
            alignas(16) uint32_t q_hi[64][20];   /*  5.12 KiB */
            alignas(16) uint32_t q_lo[64][20];   /*  5.12 KiB */
            alignas(16) uint32_t sf[64][4];      /*  1.02 KiB */
        } x[2];                                  /* 22.53 KiB double-buffered! */
        alignas(16) __half   s_out[64][136];     /* 17.41 KiB */
        alignas(16) uint32_t s_out_u32[64][132]; /* 33.79 KiB (total static SMEM ~34.5 KiB <= 48 KiB!) */
    } smem;

    const bool ns_is_8        = (NS == 8u);
    const uint32_t r_sf       = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf       = (tid4 & 1u) ? valid_r1 : valid_r0;
    const uint64_t j_sf_delta = (tid4 & 2u) ? 4ull : 0ull;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc     = tid >> 3;
    const uint32_t x_c16      = tid & 7u;
    const bool     x_is_lo    = (x_c16 >= 4u);
    const uint32_t x_c4_col   = (x_c16 & 3u) * 4u;
    const uint64_t mid_row_stride = (uint64_t)FF * 2ull;
    const uint64_t mid_gsc_off    = (uint64_t)FF + (uint64_t)(FF >> 3);

    for (uint32_t n0 = n_start; n0 < n_end; n0 += 64u) {
        const uint32_t batch = min(64u, n_end - n0);
        if (tid < 64u) {
            if (tid < batch) {
                const int32_t  p       = lists[(uint64_t)e * cap + n0 + tid];
                const uint32_t mid_row = (exp_off != nullptr) ? (e_row0 + n0 + tid) : (uint32_t)p;
                const float    mid_s2  = *(const float*)(mid_bytes + (uint64_t)mid_row * mid_row_stride + mid_gsc_off);
                s_pairs[tid] = ATOMIC_REDUCE ? (int32_t)(ns_is_8 ? ((uint32_t)p >> 3) : ((uint32_t)p / NS)) : p;
                s_mrows[tid] = mid_row;
                s_xsc[tid]   = ATOMIC_REDUCE ? (router_w[(uint32_t)p] * mid_s2) : mid_s2;
            } else {
                s_pairs[tid] = 0;
                s_mrows[tid] = 0u;
                s_xsc[tid]   = 0.0f;
            }
        }
        __syncthreads();

        float d0[8], d1[8], d2[8], d3[8];
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

        const uint64_t m_off0 = (uint64_t)s_mrows[x_tloc] * mid_row_stride + (uint64_t)x_c16 * 16ull;
        const uint64_t m_off1 = (uint64_t)s_mrows[x_tloc + 32u] * mid_row_stride + (uint64_t)x_c16 * 16ull;
        const uint64_t sf_off = (tid < 64u) ? ((uint64_t)s_mrows[tid] * mid_row_stride + (uint64_t)FF) : 0ull;
        const uint64_t ef_pol = l2_evict_first_policy();
        const bool evict_w = (n0 + 64u >= n_end);
        auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
            return evict_w ? ld_evict_first_u4(p, ef_pol) : ld_nc_u4(p);
        };

        /* Prologue: cp.async.ca k0=0 2-term mid into smem.x[0] (stays L2-hot across slice_group=4 CTAs!) */
        if ((x_tloc & ~15u) < batch) {
            uint32_t* dst0 = x_is_lo ? &smem.x[0].q_lo[x_tloc][x_c4_col] : &smem.x[0].q_hi[x_tloc][x_c4_col];
            cp_async_ca_16(dst0, (x_tloc < batch) ? (mid_bytes + m_off0) : mid_bytes, (x_tloc < batch) ? 16 : 0);
        }
        if (((x_tloc + 32u) & ~15u) < batch) {
            const uint32_t tl1 = x_tloc + 32u;
            uint32_t* dst1 = x_is_lo ? &smem.x[0].q_lo[tl1][x_c4_col] : &smem.x[0].q_hi[tl1][x_c4_col];
            cp_async_ca_16(dst1, (tl1 < batch) ? (mid_bytes + m_off1) : mid_bytes, (tl1 < batch) ? 16 : 0);
        }
        if (tid < 64u && (tid & ~15u) < batch) {
            cp_async_ca_16(&smem.x[0].sf[tid][0],
                (tid < batch) ? (mid_bytes + sf_off) : mid_bytes, (tid < batch) ? 16 : 0);
        }
        cp_async_commit();

        uint4 w0 = valid_r0 ? ld_w_u4(w_e + (uint64_t)r0 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = valid_r1 ? ld_w_u4(w_e + (uint64_t)r1 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, j_sf_delta, J)) : 0u;
        cp_async_wait_all();
        __syncthreads();

        for (uint32_t k0 = 0u; k0 < FF; k0 += 128u) {
            const uint32_t stage = (k0 >> 7) & 1u;
            const uint32_t next  = stage ^ 1u;
            const uint32_t nk0   = k0 + 128u;

            if (nk0 < FF) {
                if ((x_tloc & ~15u) < batch) {
                    uint32_t* dst0 = x_is_lo ? &smem.x[next].q_lo[x_tloc][x_c4_col] : &smem.x[next].q_hi[x_tloc][x_c4_col];
                    cp_async_ca_16(dst0, (x_tloc < batch) ? (mid_bytes + m_off0 + nk0) : mid_bytes, (x_tloc < batch) ? 16 : 0);
                }
                if (((x_tloc + 32u) & ~15u) < batch) {
                    const uint32_t tl1 = x_tloc + 32u;
                    uint32_t* dst1 = x_is_lo ? &smem.x[next].q_lo[tl1][x_c4_col] : &smem.x[next].q_hi[tl1][x_c4_col];
                    cp_async_ca_16(dst1, (tl1 < batch) ? (mid_bytes + m_off1 + nk0) : mid_bytes, (tl1 < batch) ? 16 : 0);
                }
                if (tid < 64u && (tid & ~15u) < batch) {
                    cp_async_ca_16(&smem.x[next].sf[tid][0],
                        (tid < batch) ? (mid_bytes + sf_off + (nk0 >> 3)) : mid_bytes, (tid < batch) ? 16 : 0);
                }
                cp_async_commit();
            }

            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            moe_transpose_w_k128(w0, tid4, a0_0, a2_0, a0_1, a2_1);
            moe_transpose_w_k128(w1, tid4, a1_0, a3_0, a1_1, a3_1);
            const uint32_t sfa_0 = sf_raw;
            const uint32_t sfa_1 = __shfl_xor_sync(0xffffffffu, sf_raw, 2);

            /* ks = 0 */
            #pragma unroll
            for (int q4 = 0; q4 < 2; ++q4) {
                const uint32_t tok_q4 = (uint32_t)q4 * 32u;
                if (tok_q4 < batch) {
                    const uint32_t ns0 = (uint32_t)q4 * 4u;
                    const bool sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                    const uint32_t sfb4_hi = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][0] : 0u;
                    const uint32_t sfb4_lo = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][2] : 0u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4_hi);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4_hi);
                    }
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_lo[ns0 * 8u + ldm_tok_off][ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4_lo);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4_lo);
                    }
                    if ((tok_q4 + 16u) < batch) {
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4_hi);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4_hi);
                        }
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_lo[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_0, sfb4_lo);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_0, sfb4_lo);
                        }
                    }
                }
            }

            if (nk0 < FF) {
                const uint32_t nkb = nk0 >> 1;
                const uint64_t nj0 = (uint64_t)(nk0 >> 4) + j_sf_delta;
                w0 = valid_r0 ? ld_w_u4(w_e + (uint64_t)r0 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                w1 = valid_r1 ? ld_w_u4(w_e + (uint64_t)r1 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                sf_raw = v_sf ? ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r_sf, nj0, J)) : 0u;
            }

            /* ks = 1 */
            #pragma unroll
            for (int q4 = 0; q4 < 2; ++q4) {
                const uint32_t tok_q4 = (uint32_t)q4 * 32u;
                if (tok_q4 < batch) {
                    const uint32_t ns0 = (uint32_t)q4 * 4u;
                    const bool sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                    const uint32_t sfb4_hi = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][1] : 0u;
                    const uint32_t sfb4_lo = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][3] : 0u;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4_hi);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4_hi);
                    }
                    moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_lo[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]));
                    mma_m16n8k64_nvfp4<0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4_lo);
                    if ((tok_q4 + 8u) < batch) {
                        mma_m16n8k64_nvfp4<1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4_lo);
                    }
                    if ((tok_q4 + 16u) < batch) {
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4_hi);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4_hi);
                        }
                        moe_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.x[stage].q_lo[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]));
                        mma_m16n8k64_nvfp4<2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_1, sfb4_lo);
                        if ((tok_q4 + 24u) < batch) {
                            mma_m16n8k64_nvfp4<3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_1, sfb4_lo);
                        }
                    }
                }
            }

            if (nk0 < FF) cp_async_wait_all();
            __syncthreads();
        }

        const float w_gs = w_sc[e];
        if constexpr (ATOMIC_REDUCE) {
            const uint32_t c2 = tid & 63u;
            uint64_t* slice_out = ((uint64_t*)out_f16) + (uint64_t)slice128 * T_total * 64ull;
            const float w_gs_fix = w_gs * MOE_ATOMIC_FIXED_SCALE;
            constexpr float fix_lim = MOE_ATOMIC_FIXED_LIM;
            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                const uint32_t la = (uint32_t)ns * 8u + tid4 * 2u;
                if (la < batch) {
                    const float sca = w_gs_fix * s_xsc[la];
                    smem.s_out_u32[la][lr0] = (uint32_t)(__float2int_rn(fminf(fmaxf(d0[ns] * sca, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                    smem.s_out_u32[la][lr1] = (uint32_t)(__float2int_rn(fminf(fmaxf(d2[ns] * sca, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                }
                if (la + 1u < batch) {
                    const float scb = w_gs_fix * s_xsc[la + 1u];
                    smem.s_out_u32[la + 1u][lr0] = (uint32_t)(__float2int_rn(fminf(fmaxf(d1[ns] * scb, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                    smem.s_out_u32[la + 1u][lr1] = (uint32_t)(__float2int_rn(fminf(fmaxf(d3[ns] * scb, -fix_lim), fix_lim)) + (int32_t)MOE_ATOMIC_U64_BIAS);
                }
            }
            __syncthreads();
            for (uint32_t base = 0u; base < batch; base += 4u) {
                const uint32_t l_loc = base + (tid >> 6);
                if (l_loc < batch && (row_base + c2 * 2u + 1u) < E) {
                    const uint32_t tok = (uint32_t)s_pairs[l_loc];
                    const uint2 v2 = *(const uint2*)&smem.s_out_u32[l_loc][c2 * 2u];
                    const uint64_t packed = (uint64_t)v2.x | ((uint64_t)v2.y << 32);
                    red_global_add_u64(slice_out + (uint64_t)tok * 64ull + c2, packed);
                }
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                const uint32_t la = (uint32_t)ns * 8u + tid4 * 2u;
                if (la < batch) {
                    const float sca = w_gs * s_xsc[la];
                    smem.s_out[la][lr0] = __float2half_rn(fminf(fmaxf(d0[ns] * sca, -65500.0f), 65500.0f));
                    smem.s_out[la][lr1] = __float2half_rn(fminf(fmaxf(d2[ns] * sca, -65500.0f), 65500.0f));
                }
                if (la + 1u < batch) {
                    const float scb = w_gs * s_xsc[la + 1u];
                    smem.s_out[la + 1u][lr0] = __float2half_rn(fminf(fmaxf(d1[ns] * scb, -65500.0f), 65500.0f));
                    smem.s_out[la + 1u][lr1] = __float2half_rn(fminf(fmaxf(d3[ns] * scb, -65500.0f), 65500.0f));
                }
            }
            __syncthreads();
            for (uint32_t base = 0u; base < batch; base += 16u) {
                const uint32_t l_loc = base + (tid >> 4);
                const uint32_t c8    = (tid & 15u) * 8u;
                if (l_loc < batch && (row_base + c8) < E) {
                    *(uint4*)(out_f16 + (uint64_t)(uint32_t)s_pairs[l_loc] * E + row_base + c8)
                        = *(const uint4*)&smem.s_out[l_loc][c8];
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * Single-Launch SM121 W4A16 FP16 Tensor-Core Grouped MoE Prefill (Zero Host Sync!)
 * Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + lossless SM121 PTX
 * F2FP.F16.E2M1. Reuses EVERY expert's weights across 64 tokens in ONE pass
 * (N_TILE=64 for BOTH gate+up AND down!) with FP16 uint4 loads/stores!
 * ============================================================================ */

/* Fused Gate + Up + SwiGLU Tensor-Core Grouped MoE (M_TILE=32, N_TILE=64, K_TILE=64):
 * Warps 0,1 compute gate[0..31, 0..63], Warps 2,3 compute up[0..31, 0..63] sharing the
 * exact same [64, 64] FP16 s_x tile -> HALF the registers, 2x occupancy, 1x weight read!
 * Grid = ((FF + 31) / 32, NE), Block = 128 (4 warps). */
static __global__ void __launch_bounds__(128) moe_prefill_tc_nvfp4_gate_up_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint8_t* __restrict__ g_data, const uint8_t* __restrict__ g_bs, const float* __restrict__ g_sc,
    const uint8_t* __restrict__ u_data, const uint8_t* __restrict__ u_bs, const float* __restrict__ u_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t e = blockIdx.y;
    const uint32_t cnt = (uint32_t)counts[e];
    if (cnt == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t m_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = m_base + gid;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < FF);
    const bool valid_r1 = (r1 < FF);

    const uint64_t J = Ep >> 4;
    const uint64_t row_bytes = Ep >> 1;
    const uint8_t* w_e  = (is_up ? u_data : g_data) + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = (is_up ? u_bs   : g_bs)   + (uint64_t)e * exp_scale_stride;
    const float    w_gs = (is_up ? u_sc   : g_sc)[e];
    const uint8_t* wr0  = w_e + (uint64_t)(valid_r0 ? r0 : 0u) * row_bytes;
    const uint8_t* wr1  = w_e + (uint64_t)(valid_r1 ? r1 : 0u) * row_bytes;

    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_toks[64];
    __shared__ union {
        uint32_t s_x[64][36];     /* 9.2 KiB: [N_TILE=64][K_TILE/2 + pad] fp16x2 */
        float    s_gate[32][65];  /* 8.3 KiB: gate results handed from warps 0,1 -> warps 2,3 */
    } smem;

    for (uint32_t n0 = 0u; n0 < cnt; n0 += 64u) {
        const uint32_t batch = min(64u, cnt - n0);
        if (tid < 64u) {
            if (tid < batch) {
                const int32_t p = lists[(uint64_t)e * cap + n0 + tid];
                s_pairs[tid] = p;
                s_toks[tid]  = (uint32_t)p / NS;
            } else {
                s_pairs[tid] = 0;
                s_toks[tid]  = 0u;
            }
        }
        __syncthreads();

        float d0[8] = {0,0,0,0,0,0,0,0}, d1[8] = {0,0,0,0,0,0,0,0};
        float d2[8] = {0,0,0,0,0,0,0,0}, d3[8] = {0,0,0,0,0,0,0,0};

        for (uint32_t k0 = 0u; k0 < E; k0 += 64u) {
            /* Cooperative 128-bit uint4 load of [batch, 64] FP16 -> s_x (4 uint4 loads/thread!) */
            #pragma unroll
            for (uint32_t step = 0; step < 4u; ++step) {
                const uint32_t idx = tid + step * 128u; /* 0..511 = 64 rows x 8 uint4s */
                const uint32_t t_loc = idx >> 3;
                const uint32_t c8    = idx & 7u;
                if (t_loc < batch) {
                    const uint4 xv = *(const uint4*)(x_f16 + (uint64_t)s_toks[t_loc] * E + k0 + c8 * 8u);
                    smem.s_x[t_loc][c8 * 4u + 0u] = xv.x;
                    smem.s_x[t_loc][c8 * 4u + 1u] = xv.y;
                    smem.s_x[t_loc][c8 * 4u + 2u] = xv.z;
                    smem.s_x[t_loc][c8 * 4u + 3u] = xv.w;
                } else {
                    smem.s_x[t_loc][c8 * 4u + 0u] = 0u;
                    smem.s_x[t_loc][c8 * 4u + 1u] = 0u;
                    smem.s_x[t_loc][c8 * 4u + 2u] = 0u;
                    smem.s_x[t_loc][c8 * 4u + 3u] = 0u;
                }
            }
            __syncthreads();

            const uint64_t j0 = k0 >> 4;
            const uint64_t qoff = (k0 >> 1) + (uint64_t)tid4 * 8u;
            const uint2 q0 = valid_r0 ? ld_stream_256b_u2(wr0 + qoff) : make_uint2(0u, 0u);
            const uint2 q1 = valid_r1 ? ld_stream_256b_u2(wr1 + qoff) : make_uint2(0u, 0u);

            uint32_t sc0[4], sc1[4];
            const uint64_t soff0 = valid_r0 ? q4gb10_nvfp4_scale_offset(r0, j0, J) : 0ull;
            const uint64_t soff1 = valid_r1 ? q4gb10_nvfp4_scale_offset(r1, j0, J) : 0ull;
            e4m3x4_to_f16x2_quad_sm121(valid_r0 ? ld_nc_u32(w_sb + soff0) : 0u, sc0[0], sc0[1], sc0[2], sc0[3]);
            e4m3x4_to_f16x2_quad_sm121(valid_r1 ? ld_nc_u32(w_sb + soff1) : 0u, sc1[0], sc1[1], sc1[2], sc1[3]);

            const uint32_t sh = tid4 * 8u;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const uint32_t src_lane = (gid << 2) | (uint32_t)kb;
                const uint32_t q0_lo = __shfl_sync(0xffffffffu, q0.x, src_lane);
                const uint32_t q0_hi = __shfl_sync(0xffffffffu, q0.y, src_lane);
                const uint32_t q1_lo = __shfl_sync(0xffffffffu, q1.x, src_lane);
                const uint32_t q1_hi = __shfl_sync(0xffffffffu, q1.y, src_lane);

                const uint32_t a0 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q0_lo >> sh), sc0[kb]);
                const uint32_t a1 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q1_lo >> sh), sc1[kb]);
                const uint32_t a2 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q0_hi >> sh), sc0[kb]);
                const uint32_t a3 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q1_hi >> sh), sc1[kb]);

                #pragma unroll
                for (int ns = 0; ns < 8; ++ns) {
                    const uint32_t b0 = smem.s_x[ns * 8u + gid][kb * 8u + tid4];
                    const uint32_t b1 = smem.s_x[ns * 8u + gid][kb * 8u + tid4 + 4u];
                    mma_m16n8k16_f16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        /* Warps 0,1 publish gate into smem.s_gate; Warps 2,3 fuse SiLU(gate) * up -> FP16 out! */
        const uint32_t lr0 = sub_w * 16u + gid;
        const uint32_t lr1 = lr0 + 8u;
        if (!is_up) {
            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                const uint32_t ta = (uint32_t)ns * 8u + tid4 * 2u;
                smem.s_gate[lr0][ta + 0u] = dev_silu(d0[ns] * w_gs);
                smem.s_gate[lr0][ta + 1u] = dev_silu(d1[ns] * w_gs);
                smem.s_gate[lr1][ta + 0u] = dev_silu(d2[ns] * w_gs);
                smem.s_gate[lr1][ta + 1u] = dev_silu(d3[ns] * w_gs);
            }
        }
        __syncthreads();

        if (is_up) {
            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                const uint32_t ta = (uint32_t)ns * 8u + tid4 * 2u;
                const uint32_t tb = ta + 1u;
                if (ta < batch) {
                    const uint64_t pa = (uint64_t)(uint32_t)s_pairs[ta] * FF;
                    if (valid_r0) out_f16[pa + r0] = __float2half_rn(fminf(fmaxf(smem.s_gate[lr0][ta] * (d0[ns] * w_gs), -65500.0f), 65500.0f));
                    if (valid_r1) out_f16[pa + r1] = __float2half_rn(fminf(fmaxf(smem.s_gate[lr1][ta] * (d2[ns] * w_gs), -65500.0f), 65500.0f));
                }
                if (tb < batch) {
                    const uint64_t pb = (uint64_t)(uint32_t)s_pairs[tb] * FF;
                    if (valid_r0) out_f16[pb + r0] = __float2half_rn(fminf(fmaxf(smem.s_gate[lr0][tb] * (d1[ns] * w_gs), -65500.0f), 65500.0f));
                    if (valid_r1) out_f16[pb + r1] = __float2half_rn(fminf(fmaxf(smem.s_gate[lr1][tb] * (d3[ns] * w_gs), -65500.0f), 65500.0f));
                }
            }
        }
        __syncthreads();
    }
}

/* Tensor-Core Grouped MoE Down Projection (M_TILE=64, N_TILE=64, K_TILE=64, FP16 in/out!)
 * Grid = ((E + 63) / 64, NE), Block = 128 (4 warps, 16 rows/warp, 64 tokens/pass!). */
static __global__ void __launch_bounds__(128, 4) moe_prefill_tc_nvfp4_down_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint8_t* __restrict__ w_data, const uint8_t* __restrict__ w_bs, const float* __restrict__ w_sc,
    uint32_t E, uint32_t FF, uint32_t FFp, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t e = blockIdx.y;
    const uint32_t cnt = (uint32_t)counts[e];
    if (cnt == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + gid;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < E);
    const bool valid_r1 = (r1 < E);

    const uint64_t J = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint8_t* w_e  = w_data + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = w_bs   + (uint64_t)e * exp_scale_stride;
    const float w_gs = w_sc[e];

    const uint8_t* wr0 = w_e + (uint64_t)(valid_r0 ? r0 : 0u) * row_bytes;
    const uint8_t* wr1 = w_e + (uint64_t)(valid_r1 ? r1 : 0u) * row_bytes;

    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_x[64][36]; /* [N_TILE=64][K_TILE/2 + pad = 36] fp16x2 = 9.2 KiB */

    for (uint32_t n0 = 0u; n0 < cnt; n0 += 64u) {
        const uint32_t batch = min(64u, cnt - n0);
        if (tid < 64u) {
            s_pairs[tid] = (tid < batch) ? lists[(uint64_t)e * cap + n0 + tid] : 0;
        }
        __syncthreads();

        float d0[8] = {0,0,0,0,0,0,0,0}, d1[8] = {0,0,0,0,0,0,0,0};
        float d2[8] = {0,0,0,0,0,0,0,0}, d3[8] = {0,0,0,0,0,0,0,0};

        for (uint32_t k0 = 0u; k0 < FF; k0 += 64u) {
            /* Cooperative 128-bit uint4 load of [batch, 64] FP16 -> s_x (4 uint4 loads/thread!) */
            #pragma unroll
            for (uint32_t step = 0; step < 4u; ++step) {
                const uint32_t idx = tid + step * 128u; /* 0..511 = 64 rows x 8 uint4s */
                const uint32_t t_loc = idx >> 3;
                const uint32_t c8    = idx & 7u;
                if (t_loc < batch) {
                    const uint4 xv = *(const uint4*)(x_f16 + (uint64_t)(uint32_t)s_pairs[t_loc] * FF + k0 + c8 * 8u);
                    s_x[t_loc][c8 * 4u + 0u] = xv.x;
                    s_x[t_loc][c8 * 4u + 1u] = xv.y;
                    s_x[t_loc][c8 * 4u + 2u] = xv.z;
                    s_x[t_loc][c8 * 4u + 3u] = xv.w;
                } else {
                    s_x[t_loc][c8 * 4u + 0u] = 0u;
                    s_x[t_loc][c8 * 4u + 1u] = 0u;
                    s_x[t_loc][c8 * 4u + 2u] = 0u;
                    s_x[t_loc][c8 * 4u + 3u] = 0u;
                }
            }
            __syncthreads();

            const uint64_t j0 = k0 >> 4;
            const uint64_t qoff = (k0 >> 1) + (uint64_t)tid4 * 8u;
            const uint2 q0 = valid_r0 ? ld_stream_256b_u2(wr0 + qoff) : make_uint2(0u, 0u);
            const uint2 q1 = valid_r1 ? ld_stream_256b_u2(wr1 + qoff) : make_uint2(0u, 0u);

            uint32_t sc0[4], sc1[4];
            const uint64_t soff0 = valid_r0 ? q4gb10_nvfp4_scale_offset(r0, j0, J) : 0ull;
            const uint64_t soff1 = valid_r1 ? q4gb10_nvfp4_scale_offset(r1, j0, J) : 0ull;
            e4m3x4_to_f16x2_quad_sm121(valid_r0 ? ld_nc_u32(w_sb + soff0) : 0u, sc0[0], sc0[1], sc0[2], sc0[3]);
            e4m3x4_to_f16x2_quad_sm121(valid_r1 ? ld_nc_u32(w_sb + soff1) : 0u, sc1[0], sc1[1], sc1[2], sc1[3]);

            const uint32_t sh = tid4 * 8u;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const uint32_t src_lane = (gid << 2) | (uint32_t)kb;
                const uint32_t q0_lo = __shfl_sync(0xffffffffu, q0.x, src_lane);
                const uint32_t q0_hi = __shfl_sync(0xffffffffu, q0.y, src_lane);
                const uint32_t q1_lo = __shfl_sync(0xffffffffu, q1.x, src_lane);
                const uint32_t q1_hi = __shfl_sync(0xffffffffu, q1.y, src_lane);

                const uint32_t a0 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q0_lo >> sh), sc0[kb]);
                const uint32_t a1 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q1_lo >> sh), sc1[kb]);
                const uint32_t a2 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q0_hi >> sh), sc0[kb]);
                const uint32_t a3 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q1_hi >> sh), sc1[kb]);

                #pragma unroll
                for (int ns = 0; ns < 8; ++ns) {
                    const uint32_t b0 = s_x[ns * 8u + gid][kb * 8u + tid4];
                    const uint32_t b1 = s_x[ns * 8u + gid][kb * 8u + tid4 + 4u];
                    mma_m16n8k16_f16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            const uint32_t ta = (uint32_t)ns * 8u + tid4 * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < batch) {
                const uint64_t pa = (uint64_t)(uint32_t)s_pairs[ta] * E;
                if (valid_r0) out_f16[pa + r0] = __float2half_rn(fminf(fmaxf(d0[ns] * w_gs, -65500.0f), 65500.0f));
                if (valid_r1) out_f16[pa + r1] = __float2half_rn(fminf(fmaxf(d2[ns] * w_gs, -65500.0f), 65500.0f));
            }
            if (tb < batch) {
                const uint64_t pb = (uint64_t)(uint32_t)s_pairs[tb] * E;
                if (valid_r0) out_f16[pb + r0] = __float2half_rn(fminf(fmaxf(d1[ns] * w_gs, -65500.0f), 65500.0f));
                if (valid_r1) out_f16[pb + r1] = __float2half_rn(fminf(fmaxf(d3[ns] * w_gs, -65500.0f), 65500.0f));
            }
        }
        __syncthreads();
    }
}

/* Vectorized float4 + FP16-part MoE reduce + shared + HC inject (cuts 47 ms -> ~14 ms!) */
template <int SH_MODE = 0, bool R_BF16 = false>
static __global__ void moe_reduce_hc_f16_kernel(
    void* __restrict__ R,
    const __half* __restrict__ part_f16,
    const float* __restrict__ router_w,
    const void* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    uint32_t NS, uint32_t E, uint32_t hc,
    const float* __restrict__ sh_w_scales = nullptr,
    const float* __restrict__ sh_x_scales = nullptr,
    uint32_t part_t0 = 0u, uint32_t part_T_total = 0u, uint32_t atomic_bias = 0u)
{
    const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t  = blockIdx.y;
    const uint32_t E4 = E >> 2;
    if (d4 >= E4) return;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (NS == 0u) {
        const uint32_t pt_tot = (part_T_total > 0u) ? part_T_total : gridDim.y;
        const uint4 p4 = ((const uint4*)part_f16)[((uint64_t)(d4 >> 5) * pt_tot + (part_t0 + t)) * 32ull + (d4 & 31u)];
        v0 = (float)(int32_t)(p4.x - atomic_bias) * MOE_ATOMIC_FIXED_INV_SCALE;
        v1 = (float)(int32_t)(p4.y - atomic_bias) * MOE_ATOMIC_FIXED_INV_SCALE;
        v2 = (float)(int32_t)(p4.z - atomic_bias) * MOE_ATOMIC_FIXED_INV_SCALE;
        v3 = (float)(int32_t)(p4.w - atomic_bias) * MOE_ATOMIC_FIXED_INV_SCALE;
    } else {
        for (uint32_t s = 0; s < NS; ++s) {
            const float rw = router_w[(uint64_t)t * NS + s];
            const uint2 p4 = ((const uint2*)part_f16)[((uint64_t)t * NS + s) * E4 + d4];
            const float2 a = __half22float2(*(const __half2*)&p4.x);
            const float2 b = __half22float2(*(const __half2*)&p4.y);
            v0 = fmaf(rw, a.x, v0); v1 = fmaf(rw, a.y, v1);
            v2 = fmaf(rw, b.x, v2); v3 = fmaf(rw, b.y, v3);
        }
    }
    const float sh_g = dev_sigmoid(sh_gate_logit[t]);
    if constexpr (SH_MODE == 0) {
        const float4 shv = ((const float4*)sh_out)[(uint64_t)t * E4 + d4];
        v0 = fmaf(sh_g, shv.x, v0); v1 = fmaf(sh_g, shv.y, v1);
        v2 = fmaf(sh_g, shv.z, v2); v3 = fmaf(sh_g, shv.w, v3);
    } else {
        const float sh_comb = sh_g * (sh_x_scales ? sh_x_scales[t] : 1.0f);
        const float4 ws = sh_w_scales ? ((const float4*)sh_w_scales)[d4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float4 shv;
        if constexpr (SH_MODE == 1) {
            const uint2 b = ((const uint2*)sh_out)[(uint64_t)t * E4 + d4];
            shv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            shv = ((const float4*)sh_out)[(uint64_t)t * E4 + d4];
        }
        v0 = fmaf(sh_comb * ws.x, shv.x, v0); v1 = fmaf(sh_comb * ws.y, shv.y, v1);
        v2 = fmaf(sh_comb * ws.z, shv.z, v2); v3 = fmaf(sh_comb * ws.w, shv.w, v3);
    }

    const float inv_hc = 1.0f / (float)hc;
    for (uint32_t s = 0; s < hc; ++s) {
        const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] * inv_hc);
        if constexpr (R_BF16) {
            uint2* dst = ((uint2*)R) + ((uint64_t)t * hc + s) * E4 + d4;
            const uint2 p = *dst;
            const float4 nv = make_float4(
                fmaf(w_inj, v0, bf16x2_lo_f32(p.x)), fmaf(w_inj, v1, bf16x2_hi_f32(p.x)),
                fmaf(w_inj, v2, bf16x2_lo_f32(p.y)), fmaf(w_inj, v3, bf16x2_hi_f32(p.y)));
            const __nv_bfloat162_raw a = __float22bfloat162_rn(make_float2(nv.x, nv.y));
            const __nv_bfloat162_raw b = __float22bfloat162_rn(make_float2(nv.z, nv.w));
            *dst = make_uint2((uint32_t)a.x | ((uint32_t)a.y << 16),
                              (uint32_t)b.x | ((uint32_t)b.y << 16));
        } else {
            float4* dst = ((float4*)R) + ((uint64_t)t * hc + s) * E4 + d4;
            const float4 cur = *dst;
            *dst = make_float4(fmaf(w_inj, v0, cur.x), fmaf(w_inj, v1, cur.y),
                               fmaf(w_inj, v2, cur.z), fmaf(w_inj, v3, cur.w));
        }
    }
}

/* Grouped Prefill MoE: processes expert `e` across all its assigned (tok, slot) pairs,
 * reusing each loaded weight row across up to 4 tokens in registers (4x DRAM read reduction!).
 */
template <uint32_t DTYPE, bool IS_DOWN>
__global__ void moe_prefill_grouped_kernel(
    float* __restrict__ out,
    const float* __restrict__ x,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const void* __restrict__ w0_data, const uint8_t* __restrict__ w0_bs, const float* __restrict__ w0_sc,
    const void* __restrict__ w1_data, const uint8_t* __restrict__ w1_bs, const float* __restrict__ w1_sc,
    uint32_t NS, uint32_t M, uint32_t K, uint32_t Kp, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t r = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t e = blockIdx.y;
    if (r >= M) return;
    const uint32_t cnt = (uint32_t)counts[e];
    if (cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t idx = 0; idx < cnt; idx += 4u) {
        const uint32_t batch = min(4u, cnt - idx);
        const float* xptr[4];
        int32_t pairs[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < (int)batch) {
                const int32_t p = lists[(uint64_t)e * cap + idx + b];
                pairs[b] = p;
                const uint32_t tok = (uint32_t)p / NS;
                xptr[b] = IS_DOWN ? (x + (uint64_t)(uint32_t)p * K) : (x + (uint64_t)tok * K);
            } else {
                pairs[b] = 0;
                xptr[b] = x;
            }
        }

        float a0[4] = {0, 0, 0, 0};
        float a1[4] = {0, 0, 0, 0};

        if constexpr (DTYPE == Q4GB10_DTYPE_BF16) {
            const __nv_bfloat16* row0 =
                (const __nv_bfloat16*)((const uint8_t*)w0_data + (uint64_t)e * exp_data_stride) + (uint64_t)r * K;
            const __nv_bfloat16* row1 = IS_DOWN ? nullptr :
                (const __nv_bfloat16*)((const uint8_t*)w1_data + (uint64_t)e * exp_data_stride) + (uint64_t)r * K;
            for (uint32_t k = lane * 8u; k < K; k += 256u) {
                const uint4 wv0 = ld_cs_u4(row0 + k);
                const __nv_bfloat162* b0 = (const __nv_bfloat162*)&wv0;
                const float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
                const float2 g2 = __bfloat1622float2(b0[2]), g3 = __bfloat1622float2(b0[3]);
                float2 u0, u1, u2, u3;
                if constexpr (!IS_DOWN) {
                    const uint4 wv1 = ld_cs_u4(row1 + k);
                    const __nv_bfloat162* b1 = (const __nv_bfloat162*)&wv1;
                    u0 = __bfloat1622float2(b1[0]); u1 = __bfloat1622float2(b1[1]);
                    u2 = __bfloat1622float2(b1[2]); u3 = __bfloat1622float2(b1[3]);
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (b < (int)batch) {
                        const float4 x0 = *(const float4*)(xptr[b] + k);
                        const float4 x1 = *(const float4*)(xptr[b] + k + 4u);
                        a0[b] += g0.x * x0.x + g0.y * x0.y + g1.x * x0.z + g1.y * x0.w
                               + g2.x * x1.x + g2.y * x1.y + g3.x * x1.z + g3.y * x1.w;
                        if constexpr (!IS_DOWN) {
                            a1[b] += u0.x * x0.x + u0.y * x0.y + u1.x * x0.z + u1.y * x0.w
                                   + u2.x * x1.x + u2.y * x1.y + u3.x * x1.z + u3.y * x1.w;
                        }
                    }
                }
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < (int)batch) {
                    a0[b] = warp_sum(a0[b]);
                    if constexpr (!IS_DOWN) a1[b] = warp_sum(a1[b]);
                }
            }
        } else if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            const uint8_t* row0 = (const uint8_t*)w0_data + (uint64_t)e * exp_data_stride + (uint64_t)r * K;
            const float rs0 = w0_sc[(uint64_t)e * exp_scale_stride + r];
            const uint8_t* row1 = IS_DOWN ? nullptr : (const uint8_t*)w1_data + (uint64_t)e * exp_data_stride + (uint64_t)r * K;
            const float rs1 = IS_DOWN ? 1.0f : w1_sc[(uint64_t)e * exp_scale_stride + r];
            for (uint32_t k = lane * 16u; k < K; k += 512u) {
                const uint4 wv0 = ld_cs_u4(row0 + k);
                const uint32_t w0w[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                float2 f0[8], f1[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    f0[2*i+0] = fp8x2_to_f32x2((uint16_t)(w0w[i] & 0xffffu));
                    f0[2*i+1] = fp8x2_to_f32x2((uint16_t)(w0w[i] >> 16));
                }
                if constexpr (!IS_DOWN) {
                    const uint4 wv1 = ld_cs_u4(row1 + k);
                    const uint32_t w1w[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        f1[2*i+0] = fp8x2_to_f32x2((uint16_t)(w1w[i] & 0xffffu));
                        f1[2*i+1] = fp8x2_to_f32x2((uint16_t)(w1w[i] >> 16));
                    }
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (b < (int)batch) {
                        const float* xt = xptr[b] + k;
                        const float4 x0 = *(const float4*)(xt + 0u), x1 = *(const float4*)(xt + 4u);
                        const float4 x2 = *(const float4*)(xt + 8u), x3 = *(const float4*)(xt + 12u);
                        a0[b] += f0[0].x*x0.x + f0[0].y*x0.y + f0[1].x*x0.z + f0[1].y*x0.w
                               + f0[2].x*x1.x + f0[2].y*x1.y + f0[3].x*x1.z + f0[3].y*x1.w
                               + f0[4].x*x2.x + f0[4].y*x2.y + f0[5].x*x2.z + f0[5].y*x2.w
                               + f0[6].x*x3.x + f0[6].y*x3.y + f0[7].x*x3.z + f0[7].y*x3.w;
                        if constexpr (!IS_DOWN) {
                            a1[b] += f1[0].x*x0.x + f1[0].y*x0.y + f1[1].x*x0.z + f1[1].y*x0.w
                                   + f1[2].x*x1.x + f1[2].y*x1.y + f1[3].x*x1.z + f1[3].y*x1.w
                                   + f1[4].x*x2.x + f1[4].y*x2.y + f1[5].x*x2.z + f1[5].y*x2.w
                                   + f1[6].x*x3.x + f1[6].y*x3.y + f1[7].x*x3.z + f1[7].y*x3.w;
                        }
                    }
                }
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < (int)batch) {
                    a0[b] = warp_sum(a0[b]) * rs0;
                    if constexpr (!IS_DOWN) a1[b] = warp_sum(a1[b]) * rs1;
                }
            }
        } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
            const uint8_t* rq0 = (const uint8_t*)w0_data + (uint64_t)e * exp_data_stride + (uint64_t)r * (Kp >> 1);
            const uint8_t* sb0 = w0_bs + (uint64_t)e * exp_scale_stride;
            const float gs0 = w0_sc[e];
            const uint8_t* rq1 = IS_DOWN ? nullptr : (const uint8_t*)w1_data + (uint64_t)e * exp_data_stride + (uint64_t)r * (Kp >> 1);
            const uint8_t* sb1 = IS_DOWN ? nullptr : w1_bs + (uint64_t)e * exp_scale_stride;
            const float gs1 = IS_DOWN ? 1.0f : w1_sc[e];
            const uint64_t J = Kp >> 4;
            for (uint32_t k = lane * 32u; k < K; k += 1024u) {
                const uint64_t j0 = k >> 4;
                const uint64_t off0 = q4gb10_nvfp4_scale_offset(r, j0, J);
                const uint64_t off1 = q4gb10_nvfp4_scale_offset(r, j0 + 1u, J);

                const uint4 q0 = ld_cs_u4(rq0 + (k >> 1));
                const float s0a = e4m3_to_f32(sb0[off0]), s0b = e4m3_to_f32(sb0[off1]);
                float2 w0a[8], w0b[8];
                w0a[0]=fp4x2_to_f32x2(q0.x);     w0a[1]=fp4x2_to_f32x2(q0.x>>8);
                w0a[2]=fp4x2_to_f32x2(q0.x>>16); w0a[3]=fp4x2_to_f32x2(q0.x>>24);
                w0a[4]=fp4x2_to_f32x2(q0.y);     w0a[5]=fp4x2_to_f32x2(q0.y>>8);
                w0a[6]=fp4x2_to_f32x2(q0.y>>16); w0a[7]=fp4x2_to_f32x2(q0.y>>24);
                w0b[0]=fp4x2_to_f32x2(q0.z);     w0b[1]=fp4x2_to_f32x2(q0.z>>8);
                w0b[2]=fp4x2_to_f32x2(q0.z>>16); w0b[3]=fp4x2_to_f32x2(q0.z>>24);
                w0b[4]=fp4x2_to_f32x2(q0.w);     w0b[5]=fp4x2_to_f32x2(q0.w>>8);
                w0b[6]=fp4x2_to_f32x2(q0.w>>16); w0b[7]=fp4x2_to_f32x2(q0.w>>24);

                float s1a = 0.0f, s1b = 0.0f;
                float2 w1a[8], w1b[8];
                if constexpr (!IS_DOWN) {
                    const uint4 q1 = ld_cs_u4(rq1 + (k >> 1));
                    s1a = e4m3_to_f32(sb1[off0]); s1b = e4m3_to_f32(sb1[off1]);
                    w1a[0]=fp4x2_to_f32x2(q1.x);     w1a[1]=fp4x2_to_f32x2(q1.x>>8);
                    w1a[2]=fp4x2_to_f32x2(q1.x>>16); w1a[3]=fp4x2_to_f32x2(q1.x>>24);
                    w1a[4]=fp4x2_to_f32x2(q1.y);     w1a[5]=fp4x2_to_f32x2(q1.y>>8);
                    w1a[6]=fp4x2_to_f32x2(q1.y>>16); w1a[7]=fp4x2_to_f32x2(q1.y>>24);
                    w1b[0]=fp4x2_to_f32x2(q1.z);     w1b[1]=fp4x2_to_f32x2(q1.z>>8);
                    w1b[2]=fp4x2_to_f32x2(q1.z>>16); w1b[3]=fp4x2_to_f32x2(q1.z>>24);
                    w1b[4]=fp4x2_to_f32x2(q1.w);     w1b[5]=fp4x2_to_f32x2(q1.w>>8);
                    w1b[6]=fp4x2_to_f32x2(q1.w>>16); w1b[7]=fp4x2_to_f32x2(q1.w>>24);
                }

                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (b < (int)batch) {
                        const float* xt = xptr[b] + k;
                        const float4 xa0=*(const float4*)(xt+0u),  xa1=*(const float4*)(xt+4u);
                        const float4 xa2=*(const float4*)(xt+8u),  xa3=*(const float4*)(xt+12u);
                        const float4 xb0=*(const float4*)(xt+16u), xb1=*(const float4*)(xt+20u);
                        const float4 xb2=*(const float4*)(xt+24u), xb3=*(const float4*)(xt+28u);
                        const float p0a = w0a[0].x*xa0.x+w0a[0].y*xa0.y+w0a[1].x*xa0.z+w0a[1].y*xa0.w
                                        + w0a[2].x*xa1.x+w0a[2].y*xa1.y+w0a[3].x*xa1.z+w0a[3].y*xa1.w
                                        + w0a[4].x*xa2.x+w0a[4].y*xa2.y+w0a[5].x*xa2.z+w0a[5].y*xa2.w
                                        + w0a[6].x*xa3.x+w0a[6].y*xa3.y+w0a[7].x*xa3.z+w0a[7].y*xa3.w;
                        const float p0b = w0b[0].x*xb0.x+w0b[0].y*xb0.y+w0b[1].x*xb0.z+w0b[1].y*xb0.w
                                        + w0b[2].x*xb1.x+w0b[2].y*xb1.y+w0b[3].x*xb1.z+w0b[3].y*xb1.w
                                        + w0b[4].x*xb2.x+w0b[4].y*xb2.y+w0b[5].x*xb2.z+w0b[5].y*xb2.w
                                        + w0b[6].x*xb3.x+w0b[6].y*xb3.y+w0b[7].x*xb3.z+w0b[7].y*xb3.w;
                        a0[b] += p0a * s0a + p0b * s0b;
                        if constexpr (!IS_DOWN) {
                            const float p1a = w1a[0].x*xa0.x+w1a[0].y*xa0.y+w1a[1].x*xa0.z+w1a[1].y*xa0.w
                                            + w1a[2].x*xa1.x+w1a[2].y*xa1.y+w1a[3].x*xa1.z+w1a[3].y*xa1.w
                                            + w1a[4].x*xa2.x+w1a[4].y*xa2.y+w1a[5].x*xa2.z+w1a[5].y*xa2.w
                                            + w1a[6].x*xa3.x+w1a[6].y*xa3.y+w1a[7].x*xa3.z+w1a[7].y*xa3.w;
                            const float p1b = w1b[0].x*xb0.x+w1b[0].y*xb0.y+w1b[1].x*xb0.z+w1b[1].y*xb0.w
                                            + w1b[2].x*xb1.x+w1b[2].y*xb1.y+w1b[3].x*xb1.z+w1b[3].y*xb1.w
                                            + w1b[4].x*xb2.x+w1b[4].y*xb2.y+w1b[5].x*xb2.z+w1b[5].y*xb2.w
                                            + w1b[6].x*xb3.x+w1b[6].y*xb3.y+w1b[7].x*xb3.z+w1b[7].y*xb3.w;
                            a1[b] += p1a * s1a + p1b * s1b;
                        }
                    }
                }
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < (int)batch) {
                    a0[b] = warp_sum(a0[b]) * gs0;
                    if constexpr (!IS_DOWN) a1[b] = warp_sum(a1[b]) * gs1;
                }
            }
        }

        if (lane == 0u) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < (int)batch) {
                    out[(uint64_t)(uint32_t)pairs[b] * M + r] = IS_DOWN ? a0[b] : (dev_silu(a0[b]) * a1[b]);
                }
            }
        }
    }
}

static __global__ void swiglu_mul_kernel(float* __restrict__ out, const float* __restrict__ gate, const float* __restrict__ up, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = dev_silu(gate[i]) * up[i];
}

/* Fused Shared-Expert Gate/Up raw cuBLASLt Scale + SwiGLU + Per-Token FP8 Quant for shared_down!
 * Eliminates 2x cublaslt_scale_epilogue + swiglu_mul + quant_f32_to_fp8_pertoken in ONE launch!
 * Grid = Tp, Block = 128 (exact 4 elems/thread for FF=512). */
template <bool G_BF16, bool U_BF16>
static __global__ void __launch_bounds__(128) swiglu_scale_quant_fp8_kernel(
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    const void* __restrict__ gate_raw,
    const float* __restrict__ gate_w_scales,
    const void* __restrict__ up_raw,
    const float* __restrict__ up_w_scales,
    const float* __restrict__ in_x_scales,
    uint32_t T, uint32_t Tp, uint32_t FF)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t FF4 = FF >> 2;
    uint32_t* dst4 = (uint32_t*)(dst_fp8 + (uint64_t)t * FF);
    if (t >= T) {
        for (uint32_t i = tid; i < FF4; i += 128u) dst4[i] = 0u;
        if (tid == 0u) dst_scales[t] = 1.0f;
        return;
    }

    const bool has_gsc = (gate_w_scales != nullptr);
    const bool has_usc = (up_w_scales != nullptr);
    const float xs = ((has_gsc || has_usc) && in_x_scales != nullptr) ? in_x_scales[t] : 1.0f;
    __shared__ float smem[4];

    if (FF == 512u) {
        const uint64_t off4 = (uint64_t)t * 128ull + tid;
        float4 g, u;
        if constexpr (G_BF16) {
            const uint2 b = ((const uint2*)gate_raw)[off4];
            g = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            g = ((const float4*)gate_raw)[off4];
        }
        if constexpr (U_BF16) {
            const uint2 b = ((const uint2*)up_raw)[off4];
            u = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            u = ((const float4*)up_raw)[off4];
        }
        if (has_gsc) {
            const float4 gw = ((const float4*)gate_w_scales)[tid];
            g = make_float4(g.x * gw.x * xs, g.y * gw.y * xs, g.z * gw.z * xs, g.w * gw.w * xs);
        }
        if (has_usc) {
            const float4 uw = ((const float4*)up_w_scales)[tid];
            u = make_float4(u.x * uw.x * xs, u.y * uw.y * xs, u.z * uw.z * xs, u.w * uw.w * xs);
        }
        const float4 v = make_float4(
            dev_silu(g.x) * u.x,
            dev_silu(g.y) * u.y,
            dev_silu(g.z) * u.z,
            dev_silu(g.w) * u.w);
        float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
        __syncthreads();
        /* All 128 threads of CTA t have finished reading dead scratch gate_raw and up_raw. */
        if constexpr (G_BF16) {
            if (tid < 8u) l2_discard_128b((const uint8_t*)gate_raw + (uint64_t)t * 1024ull + (uint64_t)tid * 128ull);
        } else {
            if (tid < 16u) l2_discard_128b((const uint8_t*)gate_raw + (uint64_t)t * 2048ull + (uint64_t)tid * 128ull);
        }
        if constexpr (U_BF16) {
            if (tid < 8u) l2_discard_128b((const uint8_t*)up_raw + (uint64_t)t * 1024ull + (uint64_t)tid * 128ull);
        } else {
            if (tid < 16u) l2_discard_128b((const uint8_t*)up_raw + (uint64_t)t * 2048ull + (uint64_t)tid * 128ull);
        }
        if (tid == 0u) {
            const float bmx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
            const float sc = bmx * (1.0f / 448.0f);
            smem[0] = (sc > 1e-30f) ? sc : 1.0f;
            dst_scales[t] = smem[0];
        }
        __syncthreads();
        const float inv_s = 1.0f / smem[0];
        dst4[tid] = (uint32_t)dev_float_to_e4m3_rn(v.x * inv_s)
                  | ((uint32_t)dev_float_to_e4m3_rn(v.y * inv_s) << 8)
                  | ((uint32_t)dev_float_to_e4m3_rn(v.z * inv_s) << 16)
                  | ((uint32_t)dev_float_to_e4m3_rn(v.w * inv_s) << 24);
        return;
    }

    float mx = 0.0f;
    for (uint32_t i = tid; i < FF4; i += 128u) {
        const uint64_t off4 = (uint64_t)t * FF4 + i;
        float4 g, u;
        if constexpr (G_BF16) {
            const uint2 b = ((const uint2*)gate_raw)[off4];
            g = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            g = ((const float4*)gate_raw)[off4];
        }
        if constexpr (U_BF16) {
            const uint2 b = ((const uint2*)up_raw)[off4];
            u = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            u = ((const float4*)up_raw)[off4];
        }
        if (has_gsc) {
            const float4 gw = ((const float4*)gate_w_scales)[i];
            g = make_float4(g.x * gw.x * xs, g.y * gw.y * xs, g.z * gw.z * xs, g.w * gw.w * xs);
        }
        if (has_usc) {
            const float4 uw = ((const float4*)up_w_scales)[i];
            u = make_float4(u.x * uw.x * xs, u.y * uw.y * xs, u.z * uw.z * xs, u.w * uw.w * xs);
        }
        mx = fmaxf(mx, fabsf(dev_silu(g.x) * u.x));
        mx = fmaxf(mx, fabsf(dev_silu(g.y) * u.y));
        mx = fmaxf(mx, fabsf(dev_silu(g.z) * u.z));
        mx = fmaxf(mx, fabsf(dev_silu(g.w) * u.w));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0u) {
        const float bmx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        const float sc = bmx * (1.0f / 448.0f);
        smem[0] = (sc > 1e-30f) ? sc : 1.0f;
        dst_scales[t] = smem[0];
    }
    __syncthreads();
    const float inv_s = 1.0f / smem[0];
    for (uint32_t i = tid; i < FF4; i += 128u) {
        const uint64_t off4 = (uint64_t)t * FF4 + i;
        float4 g, u;
        if constexpr (G_BF16) {
            const uint2 b = ((const uint2*)gate_raw)[off4];
            g = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            g = ((const float4*)gate_raw)[off4];
        }
        if constexpr (U_BF16) {
            const uint2 b = ((const uint2*)up_raw)[off4];
            u = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            u = ((const float4*)up_raw)[off4];
        }
        if (has_gsc) {
            const float4 gw = ((const float4*)gate_w_scales)[i];
            g = make_float4(g.x * gw.x * xs, g.y * gw.y * xs, g.z * gw.z * xs, g.w * gw.w * xs);
        }
        if (has_usc) {
            const float4 uw = ((const float4*)up_w_scales)[i];
            u = make_float4(u.x * uw.x * xs, u.y * uw.y * xs, u.z * uw.z * xs, u.w * uw.w * xs);
        }
        dst4[i] = (uint32_t)dev_float_to_e4m3_rn(dev_silu(g.x) * u.x * inv_s)
                | ((uint32_t)dev_float_to_e4m3_rn(dev_silu(g.y) * u.y * inv_s) << 8)
                | ((uint32_t)dev_float_to_e4m3_rn(dev_silu(g.z) * u.z * inv_s) << 16)
                | ((uint32_t)dev_float_to_e4m3_rn(dev_silu(g.w) * u.w * inv_s) << 24);
    }
}

static __global__ void moe_reduce_hc_kernel(
    float* __restrict__ R,
    const float* __restrict__ part,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    uint32_t NS, uint32_t E, uint32_t hc)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (d >= E) return;
    float v = 0.0f;
    for (uint32_t s = 0; s < NS; ++s) {
        v += router_w[(uint64_t)t * NS + s] * part[((uint64_t)t * NS + s) * E + d];
    }
    v += dev_sigmoid(sh_gate_logit[t]) * sh_out[(uint64_t)t * E + d];
    for (uint32_t s = 0; s < hc; ++s) {
        const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] / (float)hc);
        R[((uint64_t)t * hc + s) * E + d] += w_inj * v;
    }
}

/* Coalesced SMEM-Staged 8-Warp FP8_ROW Shared Expert Gate+Up+SwiGLU (Recipe B+!, K % 256 == 0).
 * Grid = (FF + 7) / 8, Block = 256 (8 warps). */
/* SM121 Lossless BF16-TC (hi+lo) Batched Shared Expert Gate+Up+SwiGLU (FP8_ROW or NVFP4):
 * N_WARPS=1, K_WARPS=4 (128 threads, 16 rows/CTA -> 32 CTAs on FF=512, K_TILE=256).
 * Streams shared_gate & shared_up weights ONCE across all T tokens, fuses SiLU(gate)*up! */
template <uint32_t DTYPE, int M_TILES>
static __global__ void __launch_bounds__(128, (M_TILES == 1) ? 6 : 4) moe_shared_gate_up_swiglu_tc_batch_kernel(
    float* __restrict__ sh_mid,
    const float* __restrict__ x,
    const uint8_t* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t T, uint32_t FF, uint32_t E, uint32_t Ep)
{
    constexpr int M_MAX = M_TILES * 8;
    constexpr uint32_t K_PER_WARP = 64u;
    constexpr uint32_t K_TILE = 256u;
    constexpr uint32_t K_Q4   = 64u;
    constexpr uint32_t COL_STRIDE = 65u;

    __shared__ union {
        struct {
            uint2 hi[M_MAX][COL_STRIDE];
            uint2 lo[M_MAX][COL_STRIDE];
        } x;
        struct {
            float g[4][M_TILES][16][8];
            float u[4][M_TILES][16][8];
        } red;
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t tok_base = (M_TILES == 1) ? (blockIdx.y * 8u) : 0u;
    const uint32_t r0 = blockIdx.x * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < FF);
    const bool valid_r1 = (r1 < FF);

    float dg[M_TILES][4], du[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        dg[mt][0] = 0.0f; dg[mt][1] = 0.0f; dg[mt][2] = 0.0f; dg[mt][3] = 0.0f;
        du[mt][0] = 0.0f; du[mt][1] = 0.0f; du[mt][2] = 0.0f; du[mt][3] = 0.0f;
    }

    const uint64_t J = (uint64_t)Ep >> 4;
    const uint64_t nvfp4_rb = (uint64_t)Ep >> 1;
    const uint32_t c_warp = kw * 16u;

    for (uint32_t k0 = 0u; k0 < E; k0 += K_TILE) {
        const uint32_t k_warp = k0 + kw * K_PER_WARP;
        const uint32_t k_lane = k_warp + t * 16u;

        /* Prefetch BOTH gate & up weights BEFORE smem.x staging + __syncthreads() (L2-cached across grid.y!) */
        uint4 wg0 = make_uint4(0u, 0u, 0u, 0u), wg1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wu0 = make_uint4(0u, 0u, 0u, 0u), wu1 = make_uint4(0u, 0u, 0u, 0u);
        uint2 qg0 = make_uint2(0u, 0u), qg1 = make_uint2(0u, 0u);
        uint2 qu0 = make_uint2(0u, 0u), qu1 = make_uint2(0u, 0u);
        uint8_t bg0 = 0u, bg1 = 0u, bu0 = 0u, bu1 = 0u;
        if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            if (valid_r0) {
                wg0 = ld_nc_u4(gate_data + (uint64_t)r0 * E + k_lane);
                wu0 = ld_nc_u4(up_data   + (uint64_t)r0 * E + k_lane);
            }
            if (valid_r1) {
                wg1 = ld_nc_u4(gate_data + (uint64_t)r1 * E + k_lane);
                wu1 = ld_nc_u4(up_data   + (uint64_t)r1 * E + k_lane);
            }
        } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
            const uint64_t sc_off0 = valid_r0 ? q4gb10_nvfp4_scale_offset(r0, k_lane >> 4, J) : 0ull;
            const uint64_t sc_off1 = valid_r1 ? q4gb10_nvfp4_scale_offset(r1, k_lane >> 4, J) : 0ull;
            if (valid_r0) {
                qg0 = __ldg((const uint2*)(gate_data + (uint64_t)r0 * nvfp4_rb + (k_lane >> 1)));
                qu0 = __ldg((const uint2*)(up_data   + (uint64_t)r0 * nvfp4_rb + (k_lane >> 1)));
                bg0 = gate_bs[sc_off0];
                bu0 = up_bs[sc_off0];
            }
            if (valid_r1) {
                qg1 = __ldg((const uint2*)(gate_data + (uint64_t)r1 * nvfp4_rb + (k_lane >> 1)));
                qu1 = __ldg((const uint2*)(up_data   + (uint64_t)r1 * nvfp4_rb + (k_lane >> 1)));
                bg1 = gate_bs[sc_off1];
                bu1 = up_bs[sc_off1];
            }
        }

        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
            const uint32_t tok = idx >> 6;
            const uint32_t gtok = tok_base + tok;
            const uint32_t c   = idx & 63u;
            const uint32_t cs  = c ^ ((c & 16u) >> 2);
            if (gtok < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)gtok * E + k0 + c * 4u);
                uint2 hi, lo;
                float4_to_bf16x4_hilo(xv, hi, lo);
                smem.x.hi[tok][cs] = hi;
                smem.x.lo[tok][cs] = lo;
            } else {
                smem.x.hi[tok][cs] = make_uint2(0u, 0u);
                smem.x.lo[tok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            {
                const uint32_t w0a[4] = {wg0.x, wg0.y, wg0.z, wg0.w};
                const uint32_t w1a[4] = {wg1.x, wg1.y, wg1.z, wg1.w};
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint32_t a0, a2, a1, a3;
                    e4m3x4_to_bf16x2x2_sm121(w0a[s], a0, a2);
                    e4m3x4_to_bf16x2x2_sm121(w1a[s], a1, a3);
                    const uint32_t c0 = c_warp + t * 4u + (uint32_t)s;
                    const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint2 xh = smem.x.hi[tok][cs0];
                        const uint2 xl = smem.x.lo[tok][cs0];
                        mma_m16n8k16_bf16_f32(dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                        mma_m16n8k16_bf16_f32(dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                    }
                }
            }
            {
                const uint32_t w0a[4] = {wu0.x, wu0.y, wu0.z, wu0.w};
                const uint32_t w1a[4] = {wu1.x, wu1.y, wu1.z, wu1.w};
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint32_t a0, a2, a1, a3;
                    e4m3x4_to_bf16x2x2_sm121(w0a[s], a0, a2);
                    e4m3x4_to_bf16x2x2_sm121(w1a[s], a1, a3);
                    const uint32_t c0 = c_warp + t * 4u + (uint32_t)s;
                    const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint2 xh = smem.x.hi[tok][cs0];
                        const uint2 xl = smem.x.lo[tok][cs0];
                        mma_m16n8k16_bf16_f32(du[mt][0], du[mt][1], du[mt][2], du[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                        mma_m16n8k16_bf16_f32(du[mt][0], du[mt][1], du[mt][2], du[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                    }
                }
            }
        } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
            {
                const uint32_t sc0 = valid_r0 ? e4m3_to_bf16x2_sm121(bg0) : 0u;
                const uint32_t sc1 = valid_r1 ? e4m3_to_bf16x2_sm121(bg1) : 0u;
                const uint32_t q0a[2] = {qg0.x, qg0.y};
                const uint32_t q1a[2] = {qg1.x, qg1.y};
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                    e2m1x8_scaled_to_bf16x2x4_sm121(q0a[p], sc0, a0_0, a2_0, a0_1, a2_1);
                    e2m1x8_scaled_to_bf16x2x4_sm121(q1a[p], sc1, a1_0, a3_0, a1_1, a3_1);
                    const uint32_t c0 = c_warp + t * 4u + (uint32_t)(p * 2);
                    const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                    const uint32_t c1 = c0 + 1u;
                    const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint2 xh0 = smem.x.hi[tok][cs0], xl0 = smem.x.lo[tok][cs0];
                        mma_m16n8k16_bf16_f32(dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                        mma_m16n8k16_bf16_f32(dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                        const uint2 xh1 = smem.x.hi[tok][cs1], xl1 = smem.x.lo[tok][cs1];
                        mma_m16n8k16_bf16_f32(dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                        mma_m16n8k16_bf16_f32(dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                    }
                }
            }
            {
                const uint32_t sc0 = valid_r0 ? e4m3_to_bf16x2_sm121(bu0) : 0u;
                const uint32_t sc1 = valid_r1 ? e4m3_to_bf16x2_sm121(bu1) : 0u;
                const uint32_t q0a[2] = {qu0.x, qu0.y};
                const uint32_t q1a[2] = {qu1.x, qu1.y};
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                    e2m1x8_scaled_to_bf16x2x4_sm121(q0a[p], sc0, a0_0, a2_0, a0_1, a2_1);
                    e2m1x8_scaled_to_bf16x2x4_sm121(q1a[p], sc1, a1_0, a3_0, a1_1, a3_1);
                    const uint32_t c0 = c_warp + t * 4u + (uint32_t)(p * 2);
                    const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                    const uint32_t c1 = c0 + 1u;
                    const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint2 xh0 = smem.x.hi[tok][cs0], xl0 = smem.x.lo[tok][cs0];
                        mma_m16n8k16_bf16_f32(du[mt][0], du[mt][1], du[mt][2], du[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                        mma_m16n8k16_bf16_f32(du[mt][0], du[mt][1], du[mt][2], du[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                        const uint2 xh1 = smem.x.hi[tok][cs1], xl1 = smem.x.lo[tok][cs1];
                        mma_m16n8k16_bf16_f32(du[mt][0], du[mt][1], du[mt][2], du[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                        mma_m16n8k16_bf16_f32(du[mt][0], du[mt][1], du[mt][2], du[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        smem.red.g[kw][mt][g][2u * t]      = dg[mt][0];
        smem.red.g[kw][mt][g][2u * t + 1u] = dg[mt][1];
        smem.red.g[kw][mt][g + 8u][2u * t]      = dg[mt][2];
        smem.red.g[kw][mt][g + 8u][2u * t + 1u] = dg[mt][3];
        smem.red.u[kw][mt][g][2u * t]      = du[mt][0];
        smem.red.u[kw][mt][g][2u * t + 1u] = du[mt][1];
        smem.red.u[kw][mt][g + 8u][2u * t]      = du[mt][2];
        smem.red.u[kw][mt][g + 8u][2u * t + 1u] = du[mt][3];
    }
    __syncthreads();

    if (kw == 0u) {
        float gsc0, gsc1, usc0, usc1;
        if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            gsc0 = valid_r0 ? gate_sc[r0] : 0.0f;
            gsc1 = valid_r1 ? gate_sc[r1] : 0.0f;
            usc0 = valid_r0 ? up_sc[r0]   : 0.0f;
            usc1 = valid_r1 ? up_sc[r1]   : 0.0f;
        } else {
            gsc0 = gsc1 = gate_sc[0];
            usc0 = usc1 = up_sc[0];
        }
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float sg0 = smem.red.g[0][mt][g][2u * t],           sg1 = smem.red.g[0][mt][g][2u * t + 1u];
            float sg2 = smem.red.g[0][mt][g + 8u][2u * t],      sg3 = smem.red.g[0][mt][g + 8u][2u * t + 1u];
            float su0 = smem.red.u[0][mt][g][2u * t],           su1 = smem.red.u[0][mt][g][2u * t + 1u];
            float su2 = smem.red.u[0][mt][g + 8u][2u * t],      su3 = smem.red.u[0][mt][g + 8u][2u * t + 1u];
            #pragma unroll
            for (int k = 1; k < 4; ++k) {
                sg0 += smem.red.g[k][mt][g][2u * t];           sg1 += smem.red.g[k][mt][g][2u * t + 1u];
                sg2 += smem.red.g[k][mt][g + 8u][2u * t];      sg3 += smem.red.g[k][mt][g + 8u][2u * t + 1u];
                su0 += smem.red.u[k][mt][g][2u * t];           su1 += smem.red.u[k][mt][g][2u * t + 1u];
                su2 += smem.red.u[k][mt][g + 8u][2u * t];      su3 += smem.red.u[k][mt][g + 8u][2u * t + 1u];
            }
            const uint32_t tok0 = tok_base + (uint32_t)mt * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            if (valid_r0) {
                if (tok0 < T) sh_mid[(uint64_t)tok0 * FF + r0] = fast_silu_f32(sg0 * gsc0) * (su0 * usc0);
                if (tok1 < T) sh_mid[(uint64_t)tok1 * FF + r0] = fast_silu_f32(sg1 * gsc0) * (su1 * usc0);
            }
            if (valid_r1) {
                if (tok0 < T) sh_mid[(uint64_t)tok0 * FF + r1] = fast_silu_f32(sg2 * gsc1) * (su2 * usc1);
                if (tok1 < T) sh_mid[(uint64_t)tok1 * FF + r1] = fast_silu_f32(sg3 * gsc1) * (su3 * usc1);
            }
        }
    }
}

/* SM121 Lossless BF16-TC (hi+lo) 1-Pass Multi-Row Shared Expert Gate+Up+SwiGLU (FP8_ROW or NVFP4):
 * Block = 256 (warps 0..3 = gate K-warps, warps 4..7 = up K-warps; 16 rows/CTA -> 32 CTAs on FF=512, K_TILE=256).
 * Keeps K_WARPS=4 exact reduction order (100% bit-exact vs moe_shared_gate_up_swiglu_tc_batch_kernel!),
 * splits gate/up across warp halves (2x fewer accumulator & weight regs/thread), and sub-tiles 32 tokens
 * through a 32.5 KiB SMEM staging buffer so each CTA processes N_SUB*32 tokens (32/64/128) while streaming
 * shared_gate & shared_up weights ONCE from DRAM with L2::evict_first when grid.y == 1! */
template <uint32_t DTYPE, int N_SUB>
static __global__ void __launch_bounds__(256, 2) moe_shared_gate_up_swiglu_tc_multirow_kernel(
    float* __restrict__ sh_mid,
    const float* __restrict__ x,
    const uint8_t* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t T, uint32_t FF, uint32_t E, uint32_t Ep)
{
    constexpr int SUB_M = 32;
    constexpr int TOTAL_MT = N_SUB * 4;
    constexpr uint32_t K_PER_WARP = 64u;
    constexpr uint32_t K_TILE = 256u;
    constexpr uint32_t K_Q4   = 64u;
    constexpr uint32_t COL_STRIDE = 65u;

    __shared__ union {
        struct {
            uint2 hi[SUB_M][COL_STRIDE]; /* 16.64 KiB */
            uint2 lo[SUB_M][COL_STRIDE]; /* 16.64 KiB -> 33.28 KiB total */
        } x;
        struct {
            float g[4][4][16][9];        /*  9.22 KiB */
            float u[4][4][16][9];        /*  9.22 KiB -> 18.43 KiB total */
        } red;
    } smem;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const bool     is_up = (warp >= 4u);
    const uint32_t kw    = warp & 3u;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;

    const uint32_t tok_base = blockIdx.y * (uint32_t)(N_SUB * SUB_M);
    const uint32_t r0 = blockIdx.x * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < FF);
    const bool valid_r1 = (r1 < FF);

    float d[TOTAL_MT][4];
    #pragma unroll
    for (int mt = 0; mt < TOTAL_MT; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint8_t* w_data = is_up ? up_data : gate_data;
    const uint8_t* w_bs   = is_up ? up_bs   : gate_bs;
    const uint64_t J = (uint64_t)Ep >> 4;
    const uint64_t nvfp4_rb = (uint64_t)Ep >> 1;
    const uint32_t c_warp = kw * 16u;
    const bool evict_w = (gridDim.y == 1u);
    const uint64_t ef_pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < E; k0 += K_TILE) {
        const uint32_t k_warp = k0 + kw * K_PER_WARP;
        const uint32_t k_lane = k_warp + t * 16u;

        /* Prefetch weights ONCE for all N_SUB*32 tokens BEFORE sub=0 smem.x staging + __syncthreads()! */
        uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = make_uint4(0u, 0u, 0u, 0u);
        uint2 q0 = make_uint2(0u, 0u), q1 = make_uint2(0u, 0u);
        uint8_t b0 = 0u, b1 = 0u;
        if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            if (valid_r0) {
                w0 = evict_w ? ld_evict_first_u4(w_data + (uint64_t)r0 * E + k_lane, ef_pol)
                             : ld_nc_u4(w_data + (uint64_t)r0 * E + k_lane);
            }
            if (valid_r1) {
                w1 = evict_w ? ld_evict_first_u4(w_data + (uint64_t)r1 * E + k_lane, ef_pol)
                             : ld_nc_u4(w_data + (uint64_t)r1 * E + k_lane);
            }
        } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
            const uint64_t sc_off0 = valid_r0 ? q4gb10_nvfp4_scale_offset(r0, k_lane >> 4, J) : 0ull;
            const uint64_t sc_off1 = valid_r1 ? q4gb10_nvfp4_scale_offset(r1, k_lane >> 4, J) : 0ull;
            if (valid_r0) {
                q0 = evict_w ? ld_evict_first_u2(w_data + (uint64_t)r0 * nvfp4_rb + (k_lane >> 1), ef_pol)
                             : __ldg((const uint2*)(w_data + (uint64_t)r0 * nvfp4_rb + (k_lane >> 1)));
                b0 = w_bs[sc_off0];
            }
            if (valid_r1) {
                q1 = evict_w ? ld_evict_first_u2(w_data + (uint64_t)r1 * nvfp4_rb + (k_lane >> 1), ef_pol)
                             : __ldg((const uint2*)(w_data + (uint64_t)r1 * nvfp4_rb + (k_lane >> 1)));
                b1 = w_bs[sc_off1];
            }
        }

        #pragma unroll
        for (int sub = 0; sub < N_SUB; ++sub) {
            const uint32_t sub_tok_base = tok_base + (uint32_t)sub * (uint32_t)SUB_M;
            if (sub_tok_base < T) {
                const uint32_t sub_rem    = min((uint32_t)SUB_M, T - sub_tok_base);
                const uint32_t sub_active = (sub_rem + 7u) & ~7u;
                const uint32_t n_q4       = sub_active * K_Q4;
                for (uint32_t idx = tid; idx < n_q4; idx += 256u) {
                    const uint32_t tok  = idx >> 6;
                    const uint32_t gtok = sub_tok_base + tok;
                    const uint32_t c    = idx & 63u;
                    const uint32_t cs   = c ^ ((c & 16u) >> 2);
                    if (gtok < T) {
                        const float4 xv = *(const float4*)(x + (uint64_t)gtok * E + k0 + c * 4u);
                        uint2 hi, lo;
                        float4_to_bf16x4_hilo(xv, hi, lo);
                        smem.x.hi[tok][cs] = hi;
                        smem.x.lo[tok][cs] = lo;
                    } else {
                        smem.x.hi[tok][cs] = make_uint2(0u, 0u);
                        smem.x.lo[tok][cs] = make_uint2(0u, 0u);
                    }
                }
                __syncthreads();

                if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
                    const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
                    const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        uint32_t a0, a2, a1, a3;
                        e4m3x4_to_bf16x2x2_sm121(w0a[s], a0, a2);
                        e4m3x4_to_bf16x2x2_sm121(w1a[s], a1, a3);
                        const uint32_t c0  = c_warp + t * 4u + (uint32_t)s;
                        const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                        #pragma unroll
                        for (int mt = 0; mt < 4; ++mt) {
                            if ((uint32_t)mt * 8u < sub_rem) {
                                const uint32_t tok = (uint32_t)mt * 8u + g;
                                const uint2 xh = smem.x.hi[tok][cs0];
                                const uint2 xl = smem.x.lo[tok][cs0];
                                const int idx_m = sub * 4 + mt;
                                mma_m16n8k16_bf16_f32(d[idx_m][0], d[idx_m][1], d[idx_m][2], d[idx_m][3], a0, a1, a2, a3, xh.x, xh.y);
                                mma_m16n8k16_bf16_f32(d[idx_m][0], d[idx_m][1], d[idx_m][2], d[idx_m][3], a0, a1, a2, a3, xl.x, xl.y);
                            }
                        }
                    }
                } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
                    const uint32_t sc0 = valid_r0 ? e4m3_to_bf16x2_sm121(b0) : 0u;
                    const uint32_t sc1 = valid_r1 ? e4m3_to_bf16x2_sm121(b1) : 0u;
                    const uint32_t q0a[2] = {q0.x, q0.y};
                    const uint32_t q1a[2] = {q1.x, q1.y};
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                        e2m1x8_scaled_to_bf16x2x4_sm121(q0a[p], sc0, a0_0, a2_0, a0_1, a2_1);
                        e2m1x8_scaled_to_bf16x2x4_sm121(q1a[p], sc1, a1_0, a3_0, a1_1, a3_1);
                        const uint32_t c0  = c_warp + t * 4u + (uint32_t)(p * 2);
                        const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                        const uint32_t c1  = c0 + 1u;
                        const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2);
                        #pragma unroll
                        for (int mt = 0; mt < 4; ++mt) {
                            if ((uint32_t)mt * 8u < sub_rem) {
                                const uint32_t tok = (uint32_t)mt * 8u + g;
                                const uint2 xh0 = smem.x.hi[tok][cs0], xl0 = smem.x.lo[tok][cs0];
                                const int idx_m = sub * 4 + mt;
                                mma_m16n8k16_bf16_f32(d[idx_m][0], d[idx_m][1], d[idx_m][2], d[idx_m][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                                mma_m16n8k16_bf16_f32(d[idx_m][0], d[idx_m][1], d[idx_m][2], d[idx_m][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                                const uint2 xh1 = smem.x.hi[tok][cs1], xl1 = smem.x.lo[tok][cs1];
                                mma_m16n8k16_bf16_f32(d[idx_m][0], d[idx_m][1], d[idx_m][2], d[idx_m][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                                mma_m16n8k16_bf16_f32(d[idx_m][0], d[idx_m][1], d[idx_m][2], d[idx_m][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    float gsc0 = 0.0f, gsc1 = 0.0f, usc0 = 0.0f, usc1 = 0.0f;
    if (!is_up) {
        if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            gsc0 = valid_r0 ? gate_sc[r0] : 0.0f;
            gsc1 = valid_r1 ? gate_sc[r1] : 0.0f;
            usc0 = valid_r0 ? up_sc[r0]   : 0.0f;
            usc1 = valid_r1 ? up_sc[r1]   : 0.0f;
        } else {
            gsc0 = gsc1 = gate_sc[0];
            usc0 = usc1 = up_sc[0];
        }
    }

    #pragma unroll
    for (int sub = 0; sub < N_SUB; ++sub) {
        const uint32_t sub_tok_base = tok_base + (uint32_t)sub * (uint32_t)SUB_M;
        if (sub_tok_base < T) {
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int idx_m = sub * 4 + mt;
                if (!is_up) {
                    smem.red.g[kw][mt][g][2u * t]           = d[idx_m][0];
                    smem.red.g[kw][mt][g][2u * t + 1u]      = d[idx_m][1];
                    smem.red.g[kw][mt][g + 8u][2u * t]      = d[idx_m][2];
                    smem.red.g[kw][mt][g + 8u][2u * t + 1u] = d[idx_m][3];
                } else {
                    smem.red.u[kw][mt][g][2u * t]           = d[idx_m][0];
                    smem.red.u[kw][mt][g][2u * t + 1u]      = d[idx_m][1];
                    smem.red.u[kw][mt][g + 8u][2u * t]      = d[idx_m][2];
                    smem.red.u[kw][mt][g + 8u][2u * t + 1u] = d[idx_m][3];
                }
            }
            __syncthreads();

            /* Warps 0..3 each reduce 1 of the 4 8-token M-tiles in parallel! */
            if (!is_up) {
                const uint32_t mt   = kw;
                const uint32_t tok0 = sub_tok_base + mt * 8u + 2u * t;
                const uint32_t tok1 = tok0 + 1u;
                if (tok0 < T) {
                    float sg0 = smem.red.g[0][mt][g][2u * t],      sg2 = smem.red.g[0][mt][g + 8u][2u * t];
                    float su0 = smem.red.u[0][mt][g][2u * t],      su2 = smem.red.u[0][mt][g + 8u][2u * t];
                    #pragma unroll
                    for (int k = 1; k < 4; ++k) {
                        sg0 += smem.red.g[k][mt][g][2u * t];       sg2 += smem.red.g[k][mt][g + 8u][2u * t];
                        su0 += smem.red.u[k][mt][g][2u * t];       su2 += smem.red.u[k][mt][g + 8u][2u * t];
                    }
                    if (valid_r0) sh_mid[(uint64_t)tok0 * FF + r0] = fast_silu_f32(sg0 * gsc0) * (su0 * usc0);
                    if (valid_r1) sh_mid[(uint64_t)tok0 * FF + r1] = fast_silu_f32(sg2 * gsc1) * (su2 * usc1);
                }
                if (tok1 < T) {
                    float sg1 = smem.red.g[0][mt][g][2u * t + 1u], sg3 = smem.red.g[0][mt][g + 8u][2u * t + 1u];
                    float su1 = smem.red.u[0][mt][g][2u * t + 1u], su3 = smem.red.u[0][mt][g + 8u][2u * t + 1u];
                    #pragma unroll
                    for (int k = 1; k < 4; ++k) {
                        sg1 += smem.red.g[k][mt][g][2u * t + 1u];  sg3 += smem.red.g[k][mt][g + 8u][2u * t + 1u];
                        su1 += smem.red.u[k][mt][g][2u * t + 1u];  su3 += smem.red.u[k][mt][g + 8u][2u * t + 1u];
                    }
                    if (valid_r0) sh_mid[(uint64_t)tok1 * FF + r0] = fast_silu_f32(sg1 * gsc0) * (su1 * usc0);
                    if (valid_r1) sh_mid[(uint64_t)tok1 * FF + r1] = fast_silu_f32(sg3 * gsc1) * (su3 * usc1);
                }
            }
            if constexpr (N_SUB > 1) {
                if (sub + 1 < N_SUB) __syncthreads();
            }
        }
    }
}

/* Single-CTA parallel warp-scan route packer for Batched Decode MoE (T <= 32, NE <= 256, NS <= 16 -> <=512 slots).
 * CUDA-Graph safe, ZERO global atomics, O(log 256) parallel prefix scan! */
static __global__ void __launch_bounds__(256) moe_pack_active_experts_kernel(
    int32_t* __restrict__ active_exp,
    uint32_t* __restrict__ active_off,
    uint32_t* __restrict__ active_flats,
    uint32_t* __restrict__ n_active_out,
    const int32_t* __restrict__ selected,
    uint32_t total_slots, uint32_t NE)
{
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_cur[256];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_wnz[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    s_cnt[tid] = 0u;
    s_off[tid] = 0u;
    s_cur[tid] = 0u;
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += 256u) {
        const uint32_t e = (uint32_t)selected[idx];
        if (e < NE) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    /* Parallel inclusive prefix scan over 256 experts (count & nonzero flag) */
    const uint32_t c0  = (tid < NE) ? s_cnt[tid] : 0u;
    const uint32_t nz0 = (c0 > 0u) ? 1u : 0u;
    uint32_t sc = c0, snz = nz0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t pc  = __shfl_up_sync(0xffffffffu, sc,  off);
        const uint32_t pnz = __shfl_up_sync(0xffffffffu, snz, off);
        if (lane >= (uint32_t)off) { sc += pc; snz += pnz; }
    }
    if (lane == 31u) {
        s_wcnt[warp] = sc;
        s_wnz[warp]  = snz;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t wc  = (lane < 8u) ? s_wcnt[lane] : 0u;
        uint32_t wnz = (lane < 8u) ? s_wnz[lane]  : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t pwc  = __shfl_up_sync(0xffffffffu, wc,  off);
            const uint32_t pwnz = __shfl_up_sync(0xffffffffu, wnz, off);
            if (lane >= (uint32_t)off) { wc += pwc; wnz += pwnz; }
        }
        if (lane < 8u) {
            s_wcnt[lane] = wc;
            s_wnz[lane]  = wnz;
        }
    }
    __syncthreads();

    const uint32_t base_c  = (warp > 0u) ? s_wcnt[warp - 1u] : 0u;
    const uint32_t base_nz = (warp > 0u) ? s_wnz[warp - 1u]  : 0u;
    const uint32_t incl_c  = base_c  + sc;
    const uint32_t incl_nz = base_nz + snz;
    const uint32_t excl_c  = incl_c  - c0;
    const uint32_t excl_nz = incl_nz - nz0;

    if (c0 > 0u) {
        active_exp[excl_nz] = (int32_t)tid;
        active_off[excl_nz] = excl_c;
        s_off[tid]          = excl_c;
    }
    if (tid == 255u) {
        active_off[incl_nz] = incl_c;
        n_active_out[0]     = incl_nz;
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += 256u) {
        const uint32_t e = (uint32_t)selected[idx];
        if (e < NE) {
            const uint32_t pos = s_off[e] + atomicAdd(&s_cur[e], 1u);
            active_flats[pos] = idx;
        }
    }
}

/* SM121 Lossless W4A16 BF16-TC (hi+lo) Deduplicated NVFP4 Batched MoE Gate+Up+SwiGLU (T in [5, 32]):
 * 128 threads/CTA (4 N-warps x 16 rows = 64 rows/CTA, N_TILE=16 with sub_cnt>8 tail-skip,
 * K_TILE=256 with 256-bit v8.b32 loads + 32-bit 4-scale loads, or K_TILE=128 fallback).
 * Eliminates 100% of cnt in [9..16] weight double-sweeps on T=5..16 DFlash2 verify and
 * overlaps Up weight DRAM fetch behind Gate MMAs (REG<=128, STACK:0, LOCAL:0, SMEM<=17 KiB!).
 * Grid = ((FF + 63) / 64, max_active), Block = 128. */
template <uint32_t K_TILE>
static __global__ void __launch_bounds__(128, 4) moe_gate_up_swiglu_nvfp4_tc_batch_kernel(
    float* __restrict__ mid,
    const float* __restrict__ x,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const uint8_t* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;

    constexpr uint32_t K_Q4 = K_TILE >> 2;
    constexpr uint32_t COL_STRIDE = K_Q4 + 1u;

    __shared__ uint32_t s_flats[32];
    __shared__ uint32_t s_toks[32];
    __shared__ uint32_t s_o0;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_exp;
    __shared__ uint2 s_x_hi[16][COL_STRIDE];
    __shared__ uint2 s_x_lo[16][COL_STRIDE];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    if (tid == 0u) {
        const uint32_t o0 = active_off[u];
        const uint32_t o1 = active_off[u + 1u];
        s_o0  = o0;
        s_cnt = min(o1 - o0, 32u);
        s_exp = (uint32_t)active_exp[u];
    }
    __syncthreads();

    const uint32_t cnt = s_cnt;
    const uint32_t e   = s_exp;
    if (tid < cnt) {
        const uint32_t fl = active_flats[s_o0 + tid];
        s_flats[tid] = fl;
        s_toks[tid]  = fl / NS;
    }
    __syncthreads();

    const uint32_t r0 = blockIdx.x * 64u + warp * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < FF);
    const bool valid_r1 = (r1 < FF);

    const uint64_t J = (uint64_t)Ep >> 4;
    const uint64_t rb = (uint64_t)Ep >> 1;
    const uint64_t e_doff = (uint64_t)e * exp_data_stride;
    const uint64_t row0_doff = e_doff + (uint64_t)(valid_r0 ? r0 : 0u) * rb;
    const uint64_t row1_doff = e_doff + (uint64_t)(valid_r1 ? r1 : 0u) * rb;
    const uint64_t e_soff = (uint64_t)e * exp_scale_stride;
    const uint64_t l2_pol = l2_evict_first_policy();

    /* Unified 16-token chunk loop with sub_cnt>8 tail-skip: 1-pass for ALL cnt<=16! */
    for (uint32_t tb = 0u; tb < cnt; tb += 16u) {
        const uint32_t sub_cnt = min(16u, cnt - tb);
        const bool has_hi = (sub_cnt > 8u);
        const bool evict_w = (tb + 16u >= cnt);
        float dg0_0 = 0.0f, dg1_0 = 0.0f, dg2_0 = 0.0f, dg3_0 = 0.0f;
        float dg0_1 = 0.0f, dg1_1 = 0.0f, dg2_1 = 0.0f, dg3_1 = 0.0f;
        float du0_0 = 0.0f, du1_0 = 0.0f, du2_0 = 0.0f, du3_0 = 0.0f;
        float du0_1 = 0.0f, du1_1 = 0.0f, du2_1 = 0.0f, du3_1 = 0.0f;

        for (uint32_t k0 = 0u; k0 < E; k0 += K_TILE) {
            if constexpr (K_TILE == 256u) {
                const uint32_t k_lane = k0 + t * 64u;
                const uint64_t kb_off0 = row0_doff + (k_lane >> 1);
                const uint64_t kb_off1 = row1_doff + (k_lane >> 1);
                const uint64_t sc_off0 = valid_r0 ? (e_soff + q4gb10_nvfp4_scale_offset(r0, k_lane >> 4, J)) : 0ull;
                const uint64_t sc_off1 = valid_r1 ? (e_soff + q4gb10_nvfp4_scale_offset(r1, k_lane >> 4, J)) : 0ull;

                uint4 qg0_lo = make_uint4(0u, 0u, 0u, 0u), qg0_hi = make_uint4(0u, 0u, 0u, 0u);
                uint4 qg1_lo = make_uint4(0u, 0u, 0u, 0u), qg1_hi = make_uint4(0u, 0u, 0u, 0u);
                uint32_t sg0_u32 = 0u, sg1_u32 = 0u;
                if (valid_r0) {
                    if (evict_w) ld_evict_first_256b_u8(gate_data + kb_off0, l2_pol, qg0_lo, qg0_hi);
                    else         ld_nc_256b_u8(gate_data + kb_off0, qg0_lo, qg0_hi);
                    sg0_u32 = ld_nc_u32(gate_bs + sc_off0);
                }
                if (valid_r1) {
                    if (evict_w) ld_evict_first_256b_u8(gate_data + kb_off1, l2_pol, qg1_lo, qg1_hi);
                    else         ld_nc_256b_u8(gate_data + kb_off1, qg1_lo, qg1_hi);
                    sg1_u32 = ld_nc_u32(gate_bs + sc_off1);
                }

                #pragma unroll
                for (uint32_t idx = tid; idx < 512u; idx += 128u) {
                    const uint32_t ti = idx >> 6;
                    const uint32_t c  = idx & 63u;
                    const uint32_t cs = c ^ ((c & 48u) >> 2);
                    if (ti < sub_cnt) {
                        const float4 xv = *(const float4*)(x + (uint64_t)s_toks[tb + ti] * E + k0 + c * 4u);
                        uint2 hi, lo;
                        float4_to_bf16x4_hilo(xv, hi, lo);
                        s_x_hi[ti][cs] = hi;
                        s_x_lo[ti][cs] = lo;
                    } else {
                        s_x_hi[ti][cs] = make_uint2(0u, 0u);
                        s_x_lo[ti][cs] = make_uint2(0u, 0u);
                    }
                }
                if (has_hi) {
                    #pragma unroll
                    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
                        const uint32_t ti = 8u + (idx >> 6);
                        const uint32_t c  = idx & 63u;
                        const uint32_t cs = c ^ ((c & 48u) >> 2);
                        if (ti < sub_cnt) {
                            const float4 xv = *(const float4*)(x + (uint64_t)s_toks[tb + ti] * E + k0 + c * 4u);
                            uint2 hi, lo;
                            float4_to_bf16x4_hilo(xv, hi, lo);
                            s_x_hi[ti][cs] = hi;
                            s_x_lo[ti][cs] = lo;
                        } else {
                            s_x_hi[ti][cs] = make_uint2(0u, 0u);
                            s_x_lo[ti][cs] = make_uint2(0u, 0u);
                        }
                    }
                }
                __syncthreads();

                /* Gate MMA: 2 halves (unroll 1) prevents ptxas from hoisting all 8 p-steps simultaneously,
                 * keeping REG<=128, STACK:0, LOCAL:0 while overlapping Up row0 prefetch behind Gate half 1! */
                uint4 qu0_lo = make_uint4(0u, 0u, 0u, 0u), qu0_hi = make_uint4(0u, 0u, 0u, 0u);
                uint32_t su0_u32 = 0u;
                #pragma unroll 1
                for (int h = 0; h < 2; ++h) {
                    if (h == 1 && valid_r0) {
                        if (evict_w) ld_evict_first_256b_u8(up_data + kb_off0, l2_pol, qu0_lo, qu0_hi);
                        else         ld_nc_256b_u8(up_data + kb_off0, qu0_lo, qu0_hi);
                        su0_u32 = ld_nc_u32(up_bs + sc_off0);
                    }
                    const uint4 q0h = (h == 0) ? qg0_lo : qg0_hi;
                    const uint4 q1h = (h == 0) ? qg1_lo : qg1_hi;
                    uint32_t s0a, s0b, s1a, s1b;
                    e4m3x2_to_bf16x2_pair_sm121((uint16_t)(sg0_u32 >> (h * 16)), s0a, s0b);
                    e4m3x2_to_bf16x2_pair_sm121((uint16_t)(sg1_u32 >> (h * 16)), s1a, s1b);
                    const uint32_t q0a[4] = {q0h.x, q0h.y, q0h.z, q0h.w};
                    const uint32_t q1a[4] = {q1h.x, q1h.y, q1h.z, q1h.w};
                    const uint32_t sc0a[4] = {s0a, s0a, s0b, s0b};
                    const uint32_t sc1a[4] = {s1a, s1a, s1b, s1b};
                    const uint32_t c_base = t * 16u + (uint32_t)(h * 8);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                        e2m1x8_scaled_to_bf16x2x4_sm121(q0a[p], sc0a[p], a0_0, a2_0, a0_1, a2_1);
                        e2m1x8_scaled_to_bf16x2x4_sm121(q1a[p], sc1a[p], a1_0, a3_0, a1_1, a3_1);
                        const uint32_t c0 = c_base + (uint32_t)(p * 2);
                        const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2);
                        const uint32_t c1 = c0 + 1u;
                        const uint32_t cs1 = c1 ^ ((c1 & 48u) >> 2);
                        const uint2 xh0 = s_x_hi[g][cs0], xl0 = s_x_lo[g][cs0];
                        mma_m16n8k16_bf16_f32(dg0_0, dg1_0, dg2_0, dg3_0, a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                        mma_m16n8k16_bf16_f32(dg0_0, dg1_0, dg2_0, dg3_0, a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                        const uint2 xh1 = s_x_hi[g][cs1], xl1 = s_x_lo[g][cs1];
                        mma_m16n8k16_bf16_f32(dg0_0, dg1_0, dg2_0, dg3_0, a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                        mma_m16n8k16_bf16_f32(dg0_0, dg1_0, dg2_0, dg3_0, a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                        if (has_hi) {
                            const uint2 xh0_b = s_x_hi[g + 8u][cs0], xl0_b = s_x_lo[g + 8u][cs0];
                            mma_m16n8k16_bf16_f32(dg0_1, dg1_1, dg2_1, dg3_1, a0_0, a1_0, a2_0, a3_0, xh0_b.x, xh0_b.y);
                            mma_m16n8k16_bf16_f32(dg0_1, dg1_1, dg2_1, dg3_1, a0_0, a1_0, a2_0, a3_0, xl0_b.x, xl0_b.y);
                            const uint2 xh1_b = s_x_hi[g + 8u][cs1], xl1_b = s_x_lo[g + 8u][cs1];
                            mma_m16n8k16_bf16_f32(dg0_1, dg1_1, dg2_1, dg3_1, a0_1, a1_1, a2_1, a3_1, xh1_b.x, xh1_b.y);
                            mma_m16n8k16_bf16_f32(dg0_1, dg1_1, dg2_1, dg3_1, a0_1, a1_1, a2_1, a3_1, xl1_b.x, xl1_b.y);
                        }
                    }
                }
                /* Up MMA: qg0/qg1 are now dead -> load Up row1 cleanly and process 2 halves (unroll 1)! */
                {
                    uint4 qu1_lo = make_uint4(0u, 0u, 0u, 0u), qu1_hi = make_uint4(0u, 0u, 0u, 0u);
                    uint32_t su1_u32 = 0u;
                    if (valid_r1) {
                        if (evict_w) ld_evict_first_256b_u8(up_data + kb_off1, l2_pol, qu1_lo, qu1_hi);
                        else         ld_nc_256b_u8(up_data + kb_off1, qu1_lo, qu1_hi);
                        su1_u32 = ld_nc_u32(up_bs + sc_off1);
                    }
                    #pragma unroll 1
                    for (int h = 0; h < 2; ++h) {
                        const uint4 q0h = (h == 0) ? qu0_lo : qu0_hi;
                        const uint4 q1h = (h == 0) ? qu1_lo : qu1_hi;
                        uint32_t s0a, s0b, s1a, s1b;
                        e4m3x2_to_bf16x2_pair_sm121((uint16_t)(su0_u32 >> (h * 16)), s0a, s0b);
                        e4m3x2_to_bf16x2_pair_sm121((uint16_t)(su1_u32 >> (h * 16)), s1a, s1b);
                        const uint32_t q0a[4] = {q0h.x, q0h.y, q0h.z, q0h.w};
                        const uint32_t q1a[4] = {q1h.x, q1h.y, q1h.z, q1h.w};
                        const uint32_t sc0a[4] = {s0a, s0a, s0b, s0b};
                        const uint32_t sc1a[4] = {s1a, s1a, s1b, s1b};
                        const uint32_t c_base = t * 16u + (uint32_t)(h * 8);
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                            e2m1x8_scaled_to_bf16x2x4_sm121(q0a[p], sc0a[p], a0_0, a2_0, a0_1, a2_1);
                            e2m1x8_scaled_to_bf16x2x4_sm121(q1a[p], sc1a[p], a1_0, a3_0, a1_1, a3_1);
                            const uint32_t c0 = c_base + (uint32_t)(p * 2);
                            const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2);
                            const uint32_t c1 = c0 + 1u;
                            const uint32_t cs1 = c1 ^ ((c1 & 48u) >> 2);
                            const uint2 xh0 = s_x_hi[g][cs0], xl0 = s_x_lo[g][cs0];
                            mma_m16n8k16_bf16_f32(du0_0, du1_0, du2_0, du3_0, a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                            mma_m16n8k16_bf16_f32(du0_0, du1_0, du2_0, du3_0, a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                            const uint2 xh1 = s_x_hi[g][cs1], xl1 = s_x_lo[g][cs1];
                            mma_m16n8k16_bf16_f32(du0_0, du1_0, du2_0, du3_0, a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                            mma_m16n8k16_bf16_f32(du0_0, du1_0, du2_0, du3_0, a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                            if (has_hi) {
                                const uint2 xh0_b = s_x_hi[g + 8u][cs0], xl0_b = s_x_lo[g + 8u][cs0];
                                mma_m16n8k16_bf16_f32(du0_1, du1_1, du2_1, du3_1, a0_0, a1_0, a2_0, a3_0, xh0_b.x, xh0_b.y);
                                mma_m16n8k16_bf16_f32(du0_1, du1_1, du2_1, du3_1, a0_0, a1_0, a2_0, a3_0, xl0_b.x, xl0_b.y);
                                const uint2 xh1_b = s_x_hi[g + 8u][cs1], xl1_b = s_x_lo[g + 8u][cs1];
                                mma_m16n8k16_bf16_f32(du0_1, du1_1, du2_1, du3_1, a0_1, a1_1, a2_1, a3_1, xh1_b.x, xh1_b.y);
                                mma_m16n8k16_bf16_f32(du0_1, du1_1, du2_1, du3_1, a0_1, a1_1, a2_1, a3_1, xl1_b.x, xl1_b.y);
                            }
                        }
                    }
                }
            } else {
                const uint32_t k_lane = k0 + t * 32u;
                const uint64_t kb_off0 = row0_doff + (k_lane >> 1);
                const uint64_t kb_off1 = row1_doff + (k_lane >> 1);
                const uint64_t sc_off0 = valid_r0 ? (e_soff + q4gb10_nvfp4_scale_offset(r0, k_lane >> 4, J)) : 0ull;
                const uint64_t sc_off1 = valid_r1 ? (e_soff + q4gb10_nvfp4_scale_offset(r1, k_lane >> 4, J)) : 0ull;
                auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
                    return evict_w ? ld_evict_first_u4(p, l2_pol) : ld_nc_u4(p);
                };

                const uint4 qg0 = valid_r0 ? ld_w_u4(gate_data + kb_off0) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 qg1 = valid_r1 ? ld_w_u4(gate_data + kb_off1) : make_uint4(0u, 0u, 0u, 0u);
                const uint16_t sg0_u16 = valid_r0 ? ld_nc_u16(gate_bs + sc_off0) : 0u;
                const uint16_t sg1_u16 = valid_r1 ? ld_nc_u16(gate_bs + sc_off1) : 0u;

                #pragma unroll
                for (uint32_t idx = tid; idx < 256u; idx += 128u) {
                    const uint32_t ti = idx >> 5;
                    const uint32_t c  = idx & 31u;
                    const uint32_t cs = c ^ ((c & 16u) >> 2);
                    if (ti < sub_cnt) {
                        const float4 xv = *(const float4*)(x + (uint64_t)s_toks[tb + ti] * E + k0 + c * 4u);
                        uint2 hi, lo;
                        float4_to_bf16x4_hilo(xv, hi, lo);
                        s_x_hi[ti][cs] = hi;
                        s_x_lo[ti][cs] = lo;
                    } else {
                        s_x_hi[ti][cs] = make_uint2(0u, 0u);
                        s_x_lo[ti][cs] = make_uint2(0u, 0u);
                    }
                }
                if (has_hi) {
                    #pragma unroll
                    for (uint32_t idx = tid; idx < 256u; idx += 128u) {
                        const uint32_t ti = 8u + (idx >> 5);
                        const uint32_t c  = idx & 31u;
                        const uint32_t cs = c ^ ((c & 16u) >> 2);
                        if (ti < sub_cnt) {
                            const float4 xv = *(const float4*)(x + (uint64_t)s_toks[tb + ti] * E + k0 + c * 4u);
                            uint2 hi, lo;
                            float4_to_bf16x4_hilo(xv, hi, lo);
                            s_x_hi[ti][cs] = hi;
                            s_x_lo[ti][cs] = lo;
                        } else {
                            s_x_hi[ti][cs] = make_uint2(0u, 0u);
                            s_x_lo[ti][cs] = make_uint2(0u, 0u);
                        }
                    }
                }
                __syncthreads();

                const uint4 qu0 = valid_r0 ? ld_w_u4(up_data + kb_off0) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 qu1 = valid_r1 ? ld_w_u4(up_data + kb_off1) : make_uint4(0u, 0u, 0u, 0u);
                const uint16_t su0_u16 = valid_r0 ? ld_nc_u16(up_bs + sc_off0) : 0u;
                const uint16_t su1_u16 = valid_r1 ? ld_nc_u16(up_bs + sc_off1) : 0u;

                /* Gate MMA */
                {
                    uint32_t s0a, s0b, s1a, s1b;
                    e4m3x2_to_bf16x2_pair_sm121(sg0_u16, s0a, s0b);
                    e4m3x2_to_bf16x2_pair_sm121(sg1_u16, s1a, s1b);
                    const uint32_t q0a[4] = {qg0.x, qg0.y, qg0.z, qg0.w};
                    const uint32_t q1a[4] = {qg1.x, qg1.y, qg1.z, qg1.w};
                    const uint32_t sc0a[4] = {s0a, s0a, s0b, s0b};
                    const uint32_t sc1a[4] = {s1a, s1a, s1b, s1b};
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                        e2m1x8_scaled_to_bf16x2x4_sm121(q0a[p], sc0a[p], a0_0, a2_0, a0_1, a2_1);
                        e2m1x8_scaled_to_bf16x2x4_sm121(q1a[p], sc1a[p], a1_0, a3_0, a1_1, a3_1);
                        const uint32_t c0 = t * 8u + (uint32_t)(p * 2);
                        const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                        const uint32_t c1 = c0 + 1u;
                        const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2);
                        const uint2 xh0 = s_x_hi[g][cs0], xl0 = s_x_lo[g][cs0];
                        mma_m16n8k16_bf16_f32(dg0_0, dg1_0, dg2_0, dg3_0, a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                        mma_m16n8k16_bf16_f32(dg0_0, dg1_0, dg2_0, dg3_0, a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                        const uint2 xh1 = s_x_hi[g][cs1], xl1 = s_x_lo[g][cs1];
                        mma_m16n8k16_bf16_f32(dg0_0, dg1_0, dg2_0, dg3_0, a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                        mma_m16n8k16_bf16_f32(dg0_0, dg1_0, dg2_0, dg3_0, a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                        if (has_hi) {
                            const uint2 xh0_b = s_x_hi[g + 8u][cs0], xl0_b = s_x_lo[g + 8u][cs0];
                            mma_m16n8k16_bf16_f32(dg0_1, dg1_1, dg2_1, dg3_1, a0_0, a1_0, a2_0, a3_0, xh0_b.x, xh0_b.y);
                            mma_m16n8k16_bf16_f32(dg0_1, dg1_1, dg2_1, dg3_1, a0_0, a1_0, a2_0, a3_0, xl0_b.x, xl0_b.y);
                            const uint2 xh1_b = s_x_hi[g + 8u][cs1], xl1_b = s_x_lo[g + 8u][cs1];
                            mma_m16n8k16_bf16_f32(dg0_1, dg1_1, dg2_1, dg3_1, a0_1, a1_1, a2_1, a3_1, xh1_b.x, xh1_b.y);
                            mma_m16n8k16_bf16_f32(dg0_1, dg1_1, dg2_1, dg3_1, a0_1, a1_1, a2_1, a3_1, xl1_b.x, xl1_b.y);
                        }
                    }
                }
                /* Up MMA */
                {
                    uint32_t s0a, s0b, s1a, s1b;
                    e4m3x2_to_bf16x2_pair_sm121(su0_u16, s0a, s0b);
                    e4m3x2_to_bf16x2_pair_sm121(su1_u16, s1a, s1b);
                    const uint32_t q0a[4] = {qu0.x, qu0.y, qu0.z, qu0.w};
                    const uint32_t q1a[4] = {qu1.x, qu1.y, qu1.z, qu1.w};
                    const uint32_t sc0a[4] = {s0a, s0a, s0b, s0b};
                    const uint32_t sc1a[4] = {s1a, s1a, s1b, s1b};
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                        e2m1x8_scaled_to_bf16x2x4_sm121(q0a[p], sc0a[p], a0_0, a2_0, a0_1, a2_1);
                        e2m1x8_scaled_to_bf16x2x4_sm121(q1a[p], sc1a[p], a1_0, a3_0, a1_1, a3_1);
                        const uint32_t c0 = t * 8u + (uint32_t)(p * 2);
                        const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                        const uint32_t c1 = c0 + 1u;
                        const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2);
                        const uint2 xh0 = s_x_hi[g][cs0], xl0 = s_x_lo[g][cs0];
                        mma_m16n8k16_bf16_f32(du0_0, du1_0, du2_0, du3_0, a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                        mma_m16n8k16_bf16_f32(du0_0, du1_0, du2_0, du3_0, a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                        const uint2 xh1 = s_x_hi[g][cs1], xl1 = s_x_lo[g][cs1];
                        mma_m16n8k16_bf16_f32(du0_0, du1_0, du2_0, du3_0, a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                        mma_m16n8k16_bf16_f32(du0_0, du1_0, du2_0, du3_0, a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                        if (has_hi) {
                            const uint2 xh0_b = s_x_hi[g + 8u][cs0], xl0_b = s_x_lo[g + 8u][cs0];
                            mma_m16n8k16_bf16_f32(du0_1, du1_1, du2_1, du3_1, a0_0, a1_0, a2_0, a3_0, xh0_b.x, xh0_b.y);
                            mma_m16n8k16_bf16_f32(du0_1, du1_1, du2_1, du3_1, a0_0, a1_0, a2_0, a3_0, xl0_b.x, xl0_b.y);
                            const uint2 xh1_b = s_x_hi[g + 8u][cs1], xl1_b = s_x_lo[g + 8u][cs1];
                            mma_m16n8k16_bf16_f32(du0_1, du1_1, du2_1, du3_1, a0_1, a1_1, a2_1, a3_1, xh1_b.x, xh1_b.y);
                            mma_m16n8k16_bf16_f32(du0_1, du1_1, du2_1, du3_1, a0_1, a1_1, a2_1, a3_1, xl1_b.x, xl1_b.y);
                        }
                    }
                }
            }
            __syncthreads();
        }

        const float g_gs = gate_sc[e];
        const float u_gs = up_sc[e];
        const uint32_t ti0 = 2u * t;
        const uint32_t ti1 = ti0 + 1u;
        if (valid_r0) {
            if (ti0 < sub_cnt) mid[(uint64_t)s_flats[tb + ti0] * FF + r0] = fast_silu_f32(dg0_0 * g_gs) * (du0_0 * u_gs);
            if (ti1 < sub_cnt) mid[(uint64_t)s_flats[tb + ti1] * FF + r0] = fast_silu_f32(dg1_0 * g_gs) * (du1_0 * u_gs);
        }
        if (valid_r1) {
            if (ti0 < sub_cnt) mid[(uint64_t)s_flats[tb + ti0] * FF + r1] = fast_silu_f32(dg2_0 * g_gs) * (du2_0 * u_gs);
            if (ti1 < sub_cnt) mid[(uint64_t)s_flats[tb + ti1] * FF + r1] = fast_silu_f32(dg3_0 * g_gs) * (du3_0 * u_gs);
        }
        if (has_hi) {
            const uint32_t ti2 = 8u + ti0;
            const uint32_t ti3 = 8u + ti1;
            if (valid_r0) {
                if (ti2 < sub_cnt) mid[(uint64_t)s_flats[tb + ti2] * FF + r0] = fast_silu_f32(dg0_1 * g_gs) * (du0_1 * u_gs);
                if (ti3 < sub_cnt) mid[(uint64_t)s_flats[tb + ti3] * FF + r0] = fast_silu_f32(dg1_1 * g_gs) * (du1_1 * u_gs);
            }
            if (valid_r1) {
                if (ti2 < sub_cnt) mid[(uint64_t)s_flats[tb + ti2] * FF + r1] = fast_silu_f32(dg2_1 * g_gs) * (du2_1 * u_gs);
                if (ti3 < sub_cnt) mid[(uint64_t)s_flats[tb + ti3] * FF + r1] = fast_silu_f32(dg3_1 * g_gs) * (du3_1 * u_gs);
            }
        }
    }
}

/* SM121 Lossless W4A16 BF16-TC (hi+lo) Expert-Parallel Batched MoE Down Projection (T in [5, 32]):
 * N_TILE=16 (with sub_cnt>8 tail-skip + evict_w L2-keep guard for multi-pass cnt>16!)
 * K_TILE=256 (FF%256==0 -> 256-bit v8.b32 full-cacheline burst, only 2 iterations on FF=512!)
 * or K_TILE=128 (fallback for tiny FF=128 tests). Grid = ((E + 63) / 64, max_active), Block = 128. */
template <uint32_t K_TILE>
static __global__ void __launch_bounds__(128, 4) moe_down_nvfp4_tc_batch_kernel(
    float* __restrict__ part,
    const float* __restrict__ mid,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const float* __restrict__ router_w,
    const uint8_t* __restrict__ down_data, const uint8_t* __restrict__ down_bs, const float* __restrict__ down_sc,
    uint32_t E, uint32_t FF, uint32_t FFp,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;

    constexpr uint32_t K_Q4 = K_TILE >> 2;
    constexpr uint32_t COL_STRIDE = K_Q4 + 1u;

    __shared__ uint32_t s_flats[32];
    __shared__ float    s_rw[32];
    __shared__ uint32_t s_o0;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_exp;
    __shared__ uint2 s_x_hi[16][COL_STRIDE];
    __shared__ uint2 s_x_lo[16][COL_STRIDE];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    if (tid == 0u) {
        const uint32_t o0 = active_off[u];
        const uint32_t o1 = active_off[u + 1u];
        s_o0  = o0;
        s_cnt = min(o1 - o0, 32u);
        s_exp = (uint32_t)active_exp[u];
    }
    __syncthreads();

    const uint32_t cnt = s_cnt;
    const uint32_t e   = s_exp;
    if (tid < cnt) {
        const uint32_t fl = active_flats[s_o0 + tid];
        s_flats[tid] = fl;
        s_rw[tid]    = router_w[fl];
    }
    __syncthreads();

    const uint32_t r0 = blockIdx.x * 64u + warp * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < E);
    const bool valid_r1 = (r1 < E);

    const uint64_t J = (uint64_t)FFp >> 4;
    const uint64_t rb = (uint64_t)FFp >> 1;
    const uint64_t e_doff = (uint64_t)e * exp_data_stride;
    const uint8_t* d_row0 = down_data + e_doff + (uint64_t)(valid_r0 ? r0 : 0u) * rb;
    const uint8_t* d_row1 = down_data + e_doff + (uint64_t)(valid_r1 ? r1 : 0u) * rb;
    const uint8_t* d_sb   = down_bs   + (uint64_t)e * exp_scale_stride;
    const float d_gs = down_sc[e];
    const uint64_t l2_pol = l2_evict_first_policy();

    /* Unified 16-token chunk loop with sub_cnt>8 tail-skip & L2-cached pass-1 loads for cnt>16! */
    for (uint32_t tb = 0u; tb < cnt; tb += 16u) {
        const uint32_t sub_cnt = min(16u, cnt - tb);
        const bool has_hi = (sub_cnt > 8u);
        const bool evict_w = (tb + 16u >= cnt);
        float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
        float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
        for (uint32_t k0 = 0u; k0 < FF; k0 += K_TILE) {
            if constexpr (K_TILE == 256u) {
                const uint32_t k_lane = k0 + t * 64u;
                uint4 q0_lo = make_uint4(0u, 0u, 0u, 0u), q0_hi = make_uint4(0u, 0u, 0u, 0u);
                uint4 q1_lo = make_uint4(0u, 0u, 0u, 0u), q1_hi = make_uint4(0u, 0u, 0u, 0u);
                uint32_t s0_u32 = 0u, s1_u32 = 0u;
                if (valid_r0) {
                    if (evict_w) ld_evict_first_256b_u8(d_row0 + (k_lane >> 1), l2_pol, q0_lo, q0_hi);
                    else         ld_nc_256b_u8(d_row0 + (k_lane >> 1), q0_lo, q0_hi);
                    s0_u32 = ld_nc_u32(d_sb + q4gb10_nvfp4_scale_offset(r0, k_lane >> 4, J));
                }
                if (valid_r1) {
                    if (evict_w) ld_evict_first_256b_u8(d_row1 + (k_lane >> 1), l2_pol, q1_lo, q1_hi);
                    else         ld_nc_256b_u8(d_row1 + (k_lane >> 1), q1_lo, q1_hi);
                    s1_u32 = ld_nc_u32(d_sb + q4gb10_nvfp4_scale_offset(r1, k_lane >> 4, J));
                }
                #pragma unroll
                for (uint32_t idx = tid; idx < 512u; idx += 128u) {
                    const uint32_t ti = idx >> 6;
                    const uint32_t c  = idx & 63u;
                    const uint32_t cs = c ^ ((c & 48u) >> 2);
                    if (ti < sub_cnt) {
                        const float4 xv = *(const float4*)(mid + (uint64_t)s_flats[tb + ti] * FF + k0 + c * 4u);
                        uint2 hi, lo;
                        float4_to_bf16x4_hilo(xv, hi, lo);
                        s_x_hi[ti][cs] = hi;
                        s_x_lo[ti][cs] = lo;
                    } else {
                        s_x_hi[ti][cs] = make_uint2(0u, 0u);
                        s_x_lo[ti][cs] = make_uint2(0u, 0u);
                    }
                }
                if (has_hi) {
                    #pragma unroll
                    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
                        const uint32_t ti = 8u + (idx >> 6);
                        const uint32_t c  = idx & 63u;
                        const uint32_t cs = c ^ ((c & 48u) >> 2);
                        if (ti < sub_cnt) {
                            const float4 xv = *(const float4*)(mid + (uint64_t)s_flats[tb + ti] * FF + k0 + c * 4u);
                            uint2 hi, lo;
                            float4_to_bf16x4_hilo(xv, hi, lo);
                            s_x_hi[ti][cs] = hi;
                            s_x_lo[ti][cs] = lo;
                        } else {
                            s_x_hi[ti][cs] = make_uint2(0u, 0u);
                            s_x_lo[ti][cs] = make_uint2(0u, 0u);
                        }
                    }
                }
                __syncthreads();

                uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
                e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
                e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);
                const uint32_t q0a[8] = {q0_lo.x, q0_lo.y, q0_lo.z, q0_lo.w, q0_hi.x, q0_hi.y, q0_hi.z, q0_hi.w};
                const uint32_t q1a[8] = {q1_lo.x, q1_lo.y, q1_lo.z, q1_lo.w, q1_hi.x, q1_hi.y, q1_hi.z, q1_hi.w};
                const uint32_t sc0a[8] = {s0a, s0a, s0b, s0b, s0c, s0c, s0d, s0d};
                const uint32_t sc1a[8] = {s1a, s1a, s1b, s1b, s1c, s1c, s1d, s1d};
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                    e2m1x8_scaled_to_bf16x2x4_sm121(q0a[p], sc0a[p], a0_0, a2_0, a0_1, a2_1);
                    e2m1x8_scaled_to_bf16x2x4_sm121(q1a[p], sc1a[p], a1_0, a3_0, a1_1, a3_1);
                    const uint32_t c0 = t * 16u + (uint32_t)(p * 2);
                    const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2);
                    const uint32_t c1 = c0 + 1u;
                    const uint32_t cs1 = c1 ^ ((c1 & 48u) >> 2);
                    const uint2 xh0 = s_x_hi[g][cs0], xl0 = s_x_lo[g][cs0];
                    mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                    mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                    const uint2 xh1 = s_x_hi[g][cs1], xl1 = s_x_lo[g][cs1];
                    mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                    mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                    if (has_hi) {
                        const uint2 xh0_b = s_x_hi[g + 8u][cs0], xl0_b = s_x_lo[g + 8u][cs0];
                        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, a0_0, a1_0, a2_0, a3_0, xh0_b.x, xh0_b.y);
                        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, a0_0, a1_0, a2_0, a3_0, xl0_b.x, xl0_b.y);
                        const uint2 xh1_b = s_x_hi[g + 8u][cs1], xl1_b = s_x_lo[g + 8u][cs1];
                        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, a0_1, a1_1, a2_1, a3_1, xh1_b.x, xh1_b.y);
                        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, a0_1, a1_1, a2_1, a3_1, xl1_b.x, xl1_b.y);
                    }
                }
            } else {
                const uint32_t k_lane = k0 + t * 32u;
                auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
                    return evict_w ? ld_evict_first_u4(p, l2_pol) : ld_nc_u4(p);
                };
                const uint4 q0 = valid_r0 ? ld_w_u4(d_row0 + (k_lane >> 1)) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 q1 = valid_r1 ? ld_w_u4(d_row1 + (k_lane >> 1)) : make_uint4(0u, 0u, 0u, 0u);
                const uint16_t s0u = valid_r0 ? ld_nc_u16(d_sb + q4gb10_nvfp4_scale_offset(r0, k_lane >> 4, J)) : 0u;
                const uint16_t s1u = valid_r1 ? ld_nc_u16(d_sb + q4gb10_nvfp4_scale_offset(r1, k_lane >> 4, J)) : 0u;
                #pragma unroll
                for (uint32_t idx = tid; idx < 256u; idx += 128u) {
                    const uint32_t ti = idx >> 5;
                    const uint32_t c  = idx & 31u;
                    const uint32_t cs = c ^ ((c & 16u) >> 2);
                    if (ti < sub_cnt) {
                        const float4 xv = *(const float4*)(mid + (uint64_t)s_flats[tb + ti] * FF + k0 + c * 4u);
                        uint2 hi, lo;
                        float4_to_bf16x4_hilo(xv, hi, lo);
                        s_x_hi[ti][cs] = hi;
                        s_x_lo[ti][cs] = lo;
                    } else {
                        s_x_hi[ti][cs] = make_uint2(0u, 0u);
                        s_x_lo[ti][cs] = make_uint2(0u, 0u);
                    }
                }
                if (has_hi) {
                    #pragma unroll
                    for (uint32_t idx = tid; idx < 256u; idx += 128u) {
                        const uint32_t ti = 8u + (idx >> 5);
                        const uint32_t c  = idx & 31u;
                        const uint32_t cs = c ^ ((c & 16u) >> 2);
                        if (ti < sub_cnt) {
                            const float4 xv = *(const float4*)(mid + (uint64_t)s_flats[tb + ti] * FF + k0 + c * 4u);
                            uint2 hi, lo;
                            float4_to_bf16x4_hilo(xv, hi, lo);
                            s_x_hi[ti][cs] = hi;
                            s_x_lo[ti][cs] = lo;
                        } else {
                            s_x_hi[ti][cs] = make_uint2(0u, 0u);
                            s_x_lo[ti][cs] = make_uint2(0u, 0u);
                        }
                    }
                }
                __syncthreads();

                uint32_t sc0a, sc0b, sc1a, sc1b;
                e4m3x2_to_bf16x2_pair_sm121(s0u, sc0a, sc0b);
                e4m3x2_to_bf16x2_pair_sm121(s1u, sc1a, sc1b);
                const uint32_t q0a[4] = {q0.x, q0.y, q0.z, q0.w};
                const uint32_t q1a[4] = {q1.x, q1.y, q1.z, q1.w};
                const uint32_t sc0a_arr[4] = {sc0a, sc0a, sc0b, sc0b};
                const uint32_t sc1a_arr[4] = {sc1a, sc1a, sc1b, sc1b};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                    e2m1x8_scaled_to_bf16x2x4_sm121(q0a[p], sc0a_arr[p], a0_0, a2_0, a0_1, a2_1);
                    e2m1x8_scaled_to_bf16x2x4_sm121(q1a[p], sc1a_arr[p], a1_0, a3_0, a1_1, a3_1);
                    const uint32_t c0 = t * 8u + (uint32_t)(p * 2);
                    const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                    const uint32_t c1 = c0 + 1u;
                    const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2);
                    const uint2 xh0 = s_x_hi[g][cs0], xl0 = s_x_lo[g][cs0];
                    mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                    mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                    const uint2 xh1 = s_x_hi[g][cs1], xl1 = s_x_lo[g][cs1];
                    mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                    mma_m16n8k16_bf16_f32(d0_0, d1_0, d2_0, d3_0, a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                    if (has_hi) {
                        const uint2 xh0_b = s_x_hi[g + 8u][cs0], xl0_b = s_x_lo[g + 8u][cs0];
                        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, a0_0, a1_0, a2_0, a3_0, xh0_b.x, xh0_b.y);
                        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, a0_0, a1_0, a2_0, a3_0, xl0_b.x, xl0_b.y);
                        const uint2 xh1_b = s_x_hi[g + 8u][cs1], xl1_b = s_x_lo[g + 8u][cs1];
                        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, a0_1, a1_1, a2_1, a3_1, xh1_b.x, xh1_b.y);
                        mma_m16n8k16_bf16_f32(d0_1, d1_1, d2_1, d3_1, a0_1, a1_1, a2_1, a3_1, xl1_b.x, xl1_b.y);
                    }
                }
            }
            __syncthreads();
        }

        const uint32_t ti0 = 2u * t;
        const uint32_t ti1 = ti0 + 1u;
        const float w0 = (ti0 < sub_cnt) ? (d_gs * s_rw[tb + ti0]) : 0.0f;
        const float w1 = (ti1 < sub_cnt) ? (d_gs * s_rw[tb + ti1]) : 0.0f;
        if (valid_r0) {
            if (ti0 < sub_cnt) part[(uint64_t)s_flats[tb + ti0] * E + r0] = d0_0 * w0;
            if (ti1 < sub_cnt) part[(uint64_t)s_flats[tb + ti1] * E + r0] = d1_0 * w1;
        }
        if (valid_r1) {
            if (ti0 < sub_cnt) part[(uint64_t)s_flats[tb + ti0] * E + r1] = d2_0 * w0;
            if (ti1 < sub_cnt) part[(uint64_t)s_flats[tb + ti1] * E + r1] = d3_0 * w1;
        }
        if (has_hi) {
            const uint32_t ti2 = 8u + ti0;
            const uint32_t ti3 = 8u + ti1;
            const float w2 = (ti2 < sub_cnt) ? (d_gs * s_rw[tb + ti2]) : 0.0f;
            const float w3 = (ti3 < sub_cnt) ? (d_gs * s_rw[tb + ti3]) : 0.0f;
            if (valid_r0) {
                if (ti2 < sub_cnt) part[(uint64_t)s_flats[tb + ti2] * E + r0] = d0_1 * w2;
                if (ti3 < sub_cnt) part[(uint64_t)s_flats[tb + ti3] * E + r0] = d1_1 * w3;
            }
            if (valid_r1) {
                if (ti2 < sub_cnt) part[(uint64_t)s_flats[tb + ti2] * E + r1] = d2_1 * w2;
                if (ti3 < sub_cnt) part[(uint64_t)s_flats[tb + ti3] * E + r1] = d3_1 * w3;
            }
        }
    }
}

/* Fused Shared Expert Down BF16-TC + Deterministic L2-Hot Routed Reduce + HC Stream Inject!
 * N_WARPS=2, K_WARPS=2 (128 threads, 32 rows/CTA -> 64 CTAs on E=2048, K_TILE=128). */
template <uint32_t SH_DTYPE, int M_TILES>
static __global__ void __launch_bounds__(128, 4) moe_reduce_shared_hc_tc_batch_kernel(
    float* __restrict__ R,
    const float* __restrict__ part,
    const float* __restrict__ sh_mid,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const uint8_t* __restrict__ sh_data, const uint8_t* __restrict__ sh_bs, const float* __restrict__ sh_sc,
    uint32_t T, uint32_t NS, uint32_t E, uint32_t FF, uint32_t sh_FFp, uint32_t hc)
{
    constexpr int M_MAX = M_TILES * 8;
    constexpr uint32_t K_PER_WARP = 64u;
    constexpr uint32_t K_TILE = 128u;
    constexpr uint32_t K_Q4   = 32u;
    constexpr uint32_t COL_STRIDE = 33u;

    __shared__ union {
        struct {
            uint2 hi[M_MAX][COL_STRIDE];
            uint2 lo[M_MAX][COL_STRIDE];
        } x;
        float red[2][2][M_TILES][16][9];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nw   = warp & 1u;
    const uint32_t kw   = warp >> 1;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 32u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < E);
    const bool valid_r1 = (r1 < E);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint64_t sh_J = (uint64_t)sh_FFp >> 4;
    const uint64_t sh_rb = (uint64_t)sh_FFp >> 1;

    for (uint32_t k0 = 0u; k0 < FF; k0 += K_TILE) {
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            const uint32_t cs  = c ^ ((c & 16u) >> 2);
            if (tok < T) {
                const float4 xv = *(const float4*)(sh_mid + (uint64_t)tok * FF + k0 + c * 4u);
                uint2 hi, lo;
                float4_to_bf16x4_hilo(xv, hi, lo);
                smem.x.hi[tok][cs] = hi;
                smem.x.lo[tok][cs] = lo;
            } else {
                smem.x.hi[tok][cs] = make_uint2(0u, 0u);
                smem.x.lo[tok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t k_warp = k0 + kw * K_PER_WARP;
        const uint32_t c_warp = kw * 16u;
        const uint32_t k_lane = k_warp + t * 16u;

        if constexpr (SH_DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            const uint4 w0 = valid_r0 ? ld_cs_u4(sh_data + (uint64_t)r0 * FF + k_lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = valid_r1 ? ld_cs_u4(sh_data + (uint64_t)r1 * FF + k_lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a2, a1, a3;
                e4m3x4_to_bf16x2x2_sm121(w0a[s], a0, a2);
                e4m3x4_to_bf16x2x2_sm121(w1a[s], a1, a3);
                const uint32_t c0 = c_warp + t * 4u + (uint32_t)s;
                const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint32_t tok = (uint32_t)mt * 8u + g;
                    const uint2 xh = smem.x.hi[tok][cs0], xl = smem.x.lo[tok][cs0];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                }
            }
        } else if constexpr (SH_DTYPE == Q4GB10_DTYPE_NVFP4) {
            const uint2 q0 = valid_r0 ? ld_stream_256b_u2(sh_data + (uint64_t)r0 * sh_rb + (k_lane >> 1)) : make_uint2(0u, 0u);
            const uint2 q1 = valid_r1 ? ld_stream_256b_u2(sh_data + (uint64_t)r1 * sh_rb + (k_lane >> 1)) : make_uint2(0u, 0u);
            const uint32_t sc0 = valid_r0 ? e4m3_to_bf16x2_sm121(sh_bs[q4gb10_nvfp4_scale_offset(r0, k_lane >> 4, sh_J)]) : 0u;
            const uint32_t sc1 = valid_r1 ? e4m3_to_bf16x2_sm121(sh_bs[q4gb10_nvfp4_scale_offset(r1, k_lane >> 4, sh_J)]) : 0u;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t q0p = (p == 0) ? q0.x : q0.y;
                const uint32_t q1p = (p == 0) ? q1.x : q1.y;
                uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                e2m1x8_scaled_to_bf16x2x4_sm121(q0p, sc0, a0_0, a2_0, a0_1, a2_1);
                e2m1x8_scaled_to_bf16x2x4_sm121(q1p, sc1, a1_0, a3_0, a1_1, a3_1);
                const uint32_t c0 = c_warp + t * 4u + (uint32_t)(p * 2);
                const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                const uint32_t c1 = c0 + 1u;
                const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint32_t tok = (uint32_t)mt * 8u + g;
                    const uint2 xh0 = smem.x.hi[tok][cs0], xl0 = smem.x.lo[tok][cs0];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                    const uint2 xh1 = smem.x.hi[tok][cs1], xl1 = smem.x.lo[tok][cs1];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        smem.red[kw][nw][mt][g][2u * t]      = d[mt][0];
        smem.red[kw][nw][mt][g][2u * t + 1u] = d[mt][1];
        smem.red[kw][nw][mt][g + 8u][2u * t]      = d[mt][2];
        smem.red[kw][nw][mt][g + 8u][2u * t + 1u] = d[mt][3];
    }
    __syncthreads();

    /* All 4 warps participate with 100% coalesced 128-byte cacheline loads/stores on part & R! */
    const uint32_t r_col = blockIdx.x * 32u + lane;
    if (r_col < E) {
        const uint32_t nw_e = lane >> 4;
        const uint32_t lr   = lane & 15u;
        const float sr = (SH_DTYPE == Q4GB10_DTYPE_FP8_ROW) ? sh_sc[r_col] : sh_sc[0];
        const float inv_hc = fast_rcp_f32((float)hc);
        for (uint32_t tok = warp; tok < T; tok += 4u) {
            const uint32_t mt = tok >> 3;
            const uint32_t lt = tok & 7u;
            const float sh_g = fast_sigmoid_f32(sh_gate_logit[tok]);
            float v = (smem.red[0][nw_e][mt][lr][lt] + smem.red[1][nw_e][mt][lr][lt]) * sr * sh_g;
            const uint64_t pbase = (uint64_t)tok * NS * E + r_col;
            for (uint32_t k = 0; k < NS; ++k) {
                v += part[pbase + (uint64_t)k * E];
            }
            for (uint32_t s = 0; s < hc; ++s) {
                const float w_inj = 2.0f * fast_sigmoid_f32(inj_logits[(uint64_t)tok * hc + s] * inv_hc);
                R[((uint64_t)tok * hc + s) * E + r_col] += w_inj * v;
            }
        }
    }
}

/* 2-rows-per-warp SMEM-metadata-cached Deduplicated NVFP4/{NVFP4,FP8_ROW} Batched MoE Down + Reduce + Shared + HC Inject!
 * Grid = (E + 7) / 8, Block = 128 (4 warps x 2 rows = 8 rows/CTA). Zero spills, 2x less d_mid traffic! */
template <int ROWS, uint32_t SH_DTYPE>
static __global__ void __launch_bounds__(128) moe_down_reduce_hc_nvfp4_batch_kernel(
    float* __restrict__ R,
    const float* __restrict__ mid,
    const float* __restrict__ sh_mid,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const uint8_t* __restrict__ down_data, const uint8_t* __restrict__ down_bs, const float* __restrict__ down_sc,
    const uint8_t* __restrict__ sh_data,   const uint8_t* __restrict__ sh_bs,   const float* __restrict__ sh_sc,
    uint32_t T, uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t sh_FFp, uint32_t hc,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    __shared__ uint16_t s_exp[256];
    __shared__ uint16_t s_off[257];
    __shared__ uint16_t s_flats[256];
    __shared__ float    s_rw[256];
    __shared__ uint32_t s_nu;
    __shared__ float    s_tot0[4][ROWS][32];
    __shared__ float    s_tot1[4][ROWS][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t total_slots = T * NS;

    if (tid == 0u) s_nu = min(n_active[0], 256u);
    __syncthreads();
    const uint32_t nu = s_nu;
    for (uint32_t i = tid; i < nu; i += 128u) s_exp[i] = (uint16_t)active_exp[i];
    for (uint32_t i = tid; i <= nu; i += 128u) s_off[i] = (uint16_t)active_off[i];
    for (uint32_t i = tid; i < total_slots && i < 256u; i += 128u) {
        const uint32_t fl = active_flats[i];
        s_flats[i] = (uint16_t)fl;
        s_rw[i]    = router_w[fl];
    }
    for (uint32_t t = 0; t < T; ++t) {
        s_tot0[warp][t][lane] = 0.0f;
        s_tot1[warp][t][lane] = 0.0f;
    }
    __syncthreads();

    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= E) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < E);

    const uint64_t J = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint32_t k = lane * 16u; /* All 32 lanes active on FF=512 */
    const uint64_t j0 = k >> 4;
    const uint64_t sc_off0 = q4gb10_nvfp4_scale_offset(r0, j0, J);
    const uint64_t sc_off1 = has_r1 ? q4gb10_nvfp4_scale_offset(r1, j0, J) : sc_off0;

    const uint64_t l2_pol = l2_evict_first_policy();
    if (nu > 0u) {
        uint32_t cur_e = s_exp[0];
        uint2 q0 = ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
        uint2 q1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : q0;
        const float gs0 = down_sc[cur_e];
        float s0 = e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off0]) * gs0;
        float s1 = has_r1 ? (e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off1]) * gs0) : 0.0f;

        for (uint32_t u = 0; u < nu; ++u) {
            const uint32_t o0 = s_off[u];
            const uint32_t o1 = s_off[u + 1u];

            uint2 nq0 = q0, nq1 = q1;
            float ns0 = 0.0f, ns1 = 0.0f;
            if (u + 1u < nu) {
                const uint32_t ne = s_exp[u + 1u];
                nq0 = ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
                nq1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : nq0;
                const float ngs = down_sc[ne];
                ns0 = e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off0]) * ngs;
                ns1 = has_r1 ? (e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off1]) * ngs) : 0.0f;
            }

            for (uint32_t j = o0; j < o1; ++j) {
                const uint32_t fl = s_flats[j];
                const uint32_t t  = fl / NS;
                const float rw    = s_rw[j];
                const float* mt   = mid + (uint64_t)fl * FF + k;
                const float4 x0 = *(const float4*)(mt + 0u),  x1 = *(const float4*)(mt + 4u);
                const float4 x2 = *(const float4*)(mt + 8u),  x3 = *(const float4*)(mt + 12u);
                s_tot0[warp][t][lane] = fmaf(fp4_block16_dot_reg(q0.x, q0.y, x0, x1, x2, x3), s0 * rw, s_tot0[warp][t][lane]);
                if (has_r1) {
                    s_tot1[warp][t][lane] = fmaf(fp4_block16_dot_reg(q1.x, q1.y, x0, x1, x2, x3), s1 * rw, s_tot1[warp][t][lane]);
                }
            }
            q0 = nq0; q1 = nq1; s0 = ns0; s1 = ns1;
        }
    }

    /* Shared expert down across all T tokens (2 rows/warp, loaded ONCE!) */
    if constexpr (SH_DTYPE == Q4GB10_DTYPE_NVFP4) {
        const uint64_t sh_J = sh_FFp >> 4;
        const uint64_t sh_rb = sh_FFp >> 1;
        const uint2 sq0 = ld_stream_256b_u2(sh_data + (uint64_t)r0 * sh_rb + (k >> 1));
        const uint2 sq1 = has_r1 ? ld_stream_256b_u2(sh_data + (uint64_t)r1 * sh_rb + (k >> 1)) : sq0;
        const float ss0 = e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r0, j0, sh_J)]) * sh_sc[0];
        const float ss1 = has_r1 ? (e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r1, j0, sh_J)]) * sh_sc[0]) : 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            const float sh_g = fast_sigmoid_f32(sh_gate_logit[t]);
            const float* smt = sh_mid + (uint64_t)t * FF + k;
            const float4 x0 = *(const float4*)(smt + 0u),  x1 = *(const float4*)(smt + 4u);
            const float4 x2 = *(const float4*)(smt + 8u),  x3 = *(const float4*)(smt + 12u);
            s_tot0[warp][t][lane] = fmaf(fp4_block16_dot_reg(sq0.x, sq0.y, x0, x1, x2, x3), ss0 * sh_g, s_tot0[warp][t][lane]);
            if (has_r1) {
                s_tot1[warp][t][lane] = fmaf(fp4_block16_dot_reg(sq1.x, sq1.y, x0, x1, x2, x3), ss1 * sh_g, s_tot1[warp][t][lane]);
            }
        }
    } else if constexpr (SH_DTYPE == Q4GB10_DTYPE_FP8_ROW) {
        const uint4 sq0 = ld_cs_u4(sh_data + (uint64_t)r0 * FF + k);
        const uint4 sq1 = has_r1 ? ld_cs_u4(sh_data + (uint64_t)r1 * FF + k) : sq0;
        const float sr0 = sh_sc[r0];
        const float sr1 = has_r1 ? sh_sc[r1] : 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            const float sh_g = fast_sigmoid_f32(sh_gate_logit[t]);
            const float* smt = sh_mid + (uint64_t)t * FF + k;
            const float4 x0 = *(const float4*)(smt + 0u),  x1 = *(const float4*)(smt + 4u);
            const float4 x2 = *(const float4*)(smt + 8u),  x3 = *(const float4*)(smt + 12u);
            const float d0 = fp8_quad_dot(sq0.x, x0) + fp8_quad_dot(sq0.y, x1) +
                             fp8_quad_dot(sq0.z, x2) + fp8_quad_dot(sq0.w, x3);
            s_tot0[warp][t][lane] = fmaf(d0, sr0 * sh_g, s_tot0[warp][t][lane]);
            if (has_r1) {
                const float d1 = fp8_quad_dot(sq1.x, x0) + fp8_quad_dot(sq1.y, x1) +
                                 fp8_quad_dot(sq1.z, x2) + fp8_quad_dot(sq1.w, x3);
                s_tot1[warp][t][lane] = fmaf(d1, sr1 * sh_g, s_tot1[warp][t][lane]);
            }
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    for (uint32_t t = 0; t < T; ++t) {
        const float v0 = warp_sum(s_tot0[warp][t][lane]);
        const float v1 = has_r1 ? warp_sum(s_tot1[warp][t][lane]) : 0.0f;
        if (lane == 0u) {
            for (uint32_t s = 0; s < hc; ++s) {
                const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] * inv_hc);
                R[((uint64_t)t * hc + s) * E + r0] += w_inj * v0;
                if (has_r1) R[((uint64_t)t * hc + s) * E + r1] += w_inj * v1;
            }
        }
    }
}

/* ============================================================================
 * Host Launchers (kernels_moe.cu)
 * ============================================================================ */

bool launch_moe_shared_gate_up_swiglu(
    float* d_sh_mid, const float* d_mixed,
    uint32_t gate_dtype, const void* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    uint32_t up_dtype,   const void* up_data,   const uint8_t* up_bs,   const float* up_sc,
    uint32_t T, uint32_t FF, uint32_t E, uint32_t sh_Ep, cudaStream_t stream)
{
    if (T >= 4u && (E & 255u) == 0u && (((uintptr_t)d_mixed & 15u) == 0u) &&
        ((gate_dtype == Q4GB10_DTYPE_FP8_ROW && up_dtype == Q4GB10_DTYPE_FP8_ROW) ||
         (gate_dtype == Q4GB10_DTYPE_NVFP4   && up_dtype == Q4GB10_DTYPE_NVFP4))) {
        const uint32_t gx = (FF + 15u) / 16u;
#define DISPATCH_SH_GU_TC(DT) do { \
        if (T <= 8u) { \
            moe_shared_gate_up_swiglu_tc_batch_kernel<DT, 1><<<dim3(gx, 1u, 1u), 128, 0, stream>>>( \
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_bs, gate_sc, \
                (const uint8_t*)up_data, up_bs, up_sc, T, FF, E, sh_Ep); \
        } else if (T <= 16u) { \
            moe_shared_gate_up_swiglu_tc_batch_kernel<DT, 2><<<dim3(gx, 1u, 1u), 128, 0, stream>>>( \
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_bs, gate_sc, \
                (const uint8_t*)up_data, up_bs, up_sc, T, FF, E, sh_Ep); \
        } else if (T <= 32u) { \
            moe_shared_gate_up_swiglu_tc_multirow_kernel<DT, 1><<<dim3(gx, 1u, 1u), 256, 0, stream>>>( \
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_bs, gate_sc, \
                (const uint8_t*)up_data, up_bs, up_sc, T, FF, E, sh_Ep); \
        } else if (T <= 64u) { \
            moe_shared_gate_up_swiglu_tc_multirow_kernel<DT, 2><<<dim3(gx, 1u, 1u), 256, 0, stream>>>( \
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_bs, gate_sc, \
                (const uint8_t*)up_data, up_bs, up_sc, T, FF, E, sh_Ep); \
        } else { \
            moe_shared_gate_up_swiglu_tc_multirow_kernel<DT, 4><<<dim3(gx, (T + 127u) / 128u, 1u), 256, 0, stream>>>( \
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_bs, gate_sc, \
                (const uint8_t*)up_data, up_bs, up_sc, T, FF, E, sh_Ep); \
        } \
    } while (0)
        if (gate_dtype == Q4GB10_DTYPE_FP8_ROW) {
            DISPATCH_SH_GU_TC(Q4GB10_DTYPE_FP8_ROW);
        } else {
            DISPATCH_SH_GU_TC(Q4GB10_DTYPE_NVFP4);
        }
#undef DISPATCH_SH_GU_TC
        return cudaGetLastError() == cudaSuccess;
    }
    const dim3 sgrid((FF + 3u) / 4u, 1u, 1u);
    if (T <= 3u && gate_dtype == Q4GB10_DTYPE_FP8_ROW && up_dtype == Q4GB10_DTYPE_FP8_ROW &&
        (E & 15u) == 0u && (((uintptr_t)gate_data & 15u) == 0u) &&
        (((uintptr_t)up_data & 15u) == 0u) && (((uintptr_t)d_mixed & 15u) == 0u)) {
        if (T == 1u) {
            moe_shared_gate_up_swiglu_fp8_kernel<1><<<sgrid, 128, 0, stream>>>(
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_sc,
                (const uint8_t*)up_data, up_sc, 1u, FF, E);
        } else if (T == 2u) {
            moe_shared_gate_up_swiglu_fp8_kernel<2><<<sgrid, 128, 0, stream>>>(
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_sc,
                (const uint8_t*)up_data, up_sc, 2u, FF, E);
        } else {
            moe_shared_gate_up_swiglu_fp8_kernel<3><<<sgrid, 128, 0, stream>>>(
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_sc,
                (const uint8_t*)up_data, up_sc, T, FF, E);
        }
    } else if (T <= 16u && gate_dtype == Q4GB10_DTYPE_NVFP4 && up_dtype == Q4GB10_DTYPE_NVFP4 && (E & 31u) == 0u) {
        if (T == 1u) {
            moe_shared_gate_up_swiglu_nvfp4_kernel<1><<<sgrid, 128, 0, stream>>>(
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_bs, gate_sc,
                (const uint8_t*)up_data, up_bs, up_sc, 1u, FF, E, sh_Ep);
        } else if (T == 2u) {
            moe_shared_gate_up_swiglu_nvfp4_kernel<2><<<sgrid, 128, 0, stream>>>(
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_bs, gate_sc,
                (const uint8_t*)up_data, up_bs, up_sc, 2u, FF, E, sh_Ep);
        } else if (T <= 4u) {
            moe_shared_gate_up_swiglu_nvfp4_kernel<4><<<sgrid, 128, 0, stream>>>(
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_bs, gate_sc,
                (const uint8_t*)up_data, up_bs, up_sc, T, FF, E, sh_Ep);
        } else if (T <= 8u) {
            moe_shared_gate_up_swiglu_nvfp4_kernel<8><<<sgrid, 128, 0, stream>>>(
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_bs, gate_sc,
                (const uint8_t*)up_data, up_bs, up_sc, T, FF, E, sh_Ep);
        } else {
            moe_shared_gate_up_swiglu_nvfp4_kernel<16><<<sgrid, 128, 0, stream>>>(
                d_sh_mid, d_mixed, (const uint8_t*)gate_data, gate_bs, gate_sc,
                (const uint8_t*)up_data, up_bs, up_sc, T, FF, E, sh_Ep);
        }
    } else {
#define DISPATCH_SH_GU(DT) \
        if (T == 1u) moe_shared_gate_up_swiglu_kernel<DT, 1><<<sgrid, 128, 0, stream>>>( \
            d_sh_mid, d_mixed, gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc, 1u, FF, E, sh_Ep); \
        else if (T <= 4u) moe_shared_gate_up_swiglu_kernel<DT, 4><<<sgrid, 128, 0, stream>>>( \
            d_sh_mid, d_mixed, gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc, T, FF, E, sh_Ep); \
        else if (T <= 8u) moe_shared_gate_up_swiglu_kernel<DT, 8><<<sgrid, 128, 0, stream>>>( \
            d_sh_mid, d_mixed, gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc, T, FF, E, sh_Ep); \
        else if (T <= 16u) moe_shared_gate_up_swiglu_kernel<DT, 16><<<sgrid, 128, 0, stream>>>( \
            d_sh_mid, d_mixed, gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc, T, FF, E, sh_Ep); \
        else moe_shared_gate_up_swiglu_kernel<DT, 32><<<sgrid, 128, 0, stream>>>( \
            d_sh_mid, d_mixed, gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc, T, FF, E, sh_Ep)

        switch (gate_dtype) {
            case Q4GB10_DTYPE_BF16:    DISPATCH_SH_GU(Q4GB10_DTYPE_BF16);    break;
            case Q4GB10_DTYPE_FP8_ROW: DISPATCH_SH_GU(Q4GB10_DTYPE_FP8_ROW); break;
            case Q4GB10_DTYPE_NVFP4:   DISPATCH_SH_GU(Q4GB10_DTYPE_NVFP4);   break;
            default: return false;
        }
#undef DISPATCH_SH_GU
    }
    return cudaGetLastError() == cudaSuccess;
}

void launch_moe_router_topk_ex(
    int32_t* d_selected, float* d_weights, const float* d_router,
    uint32_t T, uint32_t NE, uint32_t NS, int topk_norm_mode, cudaStream_t stream)
{
    if (NE <= 256u && NS <= 16u) {
        if (T >= 64u && NS > 8u) {
            moe_router_topk_warp4_kernel<<<(T + 3u) / 4u, 128, 0, stream>>>(
                d_selected, d_weights, d_router, T, NE, NS, topk_norm_mode);
        } else {
            moe_router_topk_warp_kernel<<<T, 32, 0, stream>>>(
                d_selected, d_weights, d_router, NE, NS, topk_norm_mode);
        }
    } else {
        moe_router_topk_kernel<<<T, 256, 0, stream>>>(
            d_selected, d_weights, d_router, NE, NS, topk_norm_mode);
    }
}

void launch_moe_router_topk(
    int32_t* d_selected, float* d_weights, const float* d_router,
    uint32_t T, uint32_t NE, uint32_t NS, cudaStream_t stream)
{
    launch_moe_router_topk_ex(d_selected, d_weights, d_router, T, NE, NS, 0, stream);
}

void launch_moe_router_bf16_topk_fused_ex(
    int32_t* d_selected, float* d_weights, float* d_router, uint32_t* d_done,
    const __nv_bfloat16* router_w, const float* d_mixed,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t E, int topk_norm_mode, cudaStream_t stream)
{
    const uint32_t grid = NE;
    if (T == 1u) {
        pdl_launch(moe_router_bf16_topk_fused_kernel<1>, dim3(grid), dim3(128), 0, stream, true,
                   d_selected, d_weights, d_router, d_done, router_w, d_mixed, 1u, NE, NS, E, topk_norm_mode, 0u);
    } else if (T <= 2u) {
        moe_router_bf16_topk_fused_kernel<2><<<grid, 128, 0, stream>>>(
            d_selected, d_weights, d_router, d_done, router_w, d_mixed, T, NE, NS, E, topk_norm_mode);
    } else if (T <= 4u) {
        moe_router_bf16_topk_fused_kernel<4><<<grid, 128, 0, stream>>>(
            d_selected, d_weights, d_router, d_done, router_w, d_mixed, T, NE, NS, E, topk_norm_mode);
    } else {
        moe_router_bf16_topk_fused_kernel<8><<<grid, 128, 0, stream>>>(
            d_selected, d_weights, d_router, d_done, router_w, d_mixed, T, NE, NS, E, topk_norm_mode);
    }
}

void launch_moe_router_bf16_topk_fused(
    int32_t* d_selected, float* d_weights, float* d_router, uint32_t* d_done,
    const __nv_bfloat16* router_w, const float* d_mixed,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t E, cudaStream_t stream)
{
    launch_moe_router_bf16_topk_fused_ex(
        d_selected, d_weights, d_router, d_done, router_w, d_mixed, T, NE, NS, E, 0, stream);
}

bool launch_moe_pack_and_gate_up_batch(
    float* d_mid, const float* d_mixed,
    int32_t* d_active_exp, uint32_t* d_active_off, uint32_t* d_active_flats, uint32_t* d_n_active,
    const int32_t* d_selected,
    const uint8_t* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const uint8_t* up_data,   const uint8_t* up_bs,   const float* up_sc,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t g_eds, uint64_t g_ess, cudaStream_t stream)
{
    const uint32_t max_active = std::min(NE, T * NS);
    moe_pack_active_experts_kernel<<<1, 256, 0, stream>>>(
        d_active_exp, d_active_off, d_active_flats, d_n_active, d_selected, T * NS, NE);
    if (cudaGetLastError() != cudaSuccess) return false;
    if ((E & 255u) == 0u && (Ep & 63u) == 0u &&
        (((uintptr_t)gate_data & 31u) == 0u) && (((uintptr_t)up_data & 31u) == 0u) &&
        ((g_eds & 31ull) == 0ull)) {
        moe_gate_up_swiglu_nvfp4_tc_batch_kernel<256u><<<dim3((FF + 63u) / 64u, max_active, 1u), 128, 0, stream>>>(
            d_mid, d_mixed, d_active_exp, d_active_off, d_active_flats, d_n_active,
            gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc, NS, FF, E, Ep, g_eds, g_ess);
    } else {
        moe_gate_up_swiglu_nvfp4_tc_batch_kernel<128u><<<dim3((FF + 63u) / 64u, max_active, 1u), 128, 0, stream>>>(
            d_mid, d_mixed, d_active_exp, d_active_off, d_active_flats, d_n_active,
            gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc, NS, FF, E, Ep, g_eds, g_ess);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_gate_up_decode(
    float* d_mid, const float* d_mixed, const int32_t* d_selected,
    uint32_t gate_dtype, const void* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    uint32_t up_dtype,   const void* up_data,   const uint8_t* up_bs,   const float* up_sc,
    uint32_t T, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t g_eds, uint64_t g_ess, cudaStream_t stream)
{
    if (gate_dtype == Q4GB10_DTYPE_NVFP4 && up_dtype == Q4GB10_DTYPE_NVFP4 && (E & 31u) == 0u) {
        if (T == 1u) {
            moe_gate_up_swiglu_nvfp4_t1_kernel<<<dim3((FF + 3u) / 4u, NS, 1u), 128, 0, stream>>>(
                d_mid, d_mixed, d_selected,
                (const uint8_t*)gate_data, gate_bs, gate_sc,
                (const uint8_t*)up_data, up_bs, up_sc,
                NS, FF, E, Ep, g_eds, g_ess);
        } else if (T * NS <= 32u) {
            if (T == 2u) {
                moe_gate_up_swiglu_nvfp4_dedup_kernel<2><<<dim3((FF + 3u) / 4u, T * NS, 1u), 128, 0, stream>>>(
                    d_mid, d_mixed, d_selected,
                    (const uint8_t*)gate_data, gate_bs, gate_sc,
                    (const uint8_t*)up_data, up_bs, up_sc,
                    2u, NS, FF, E, Ep, g_eds, g_ess);
            } else {
                moe_gate_up_swiglu_nvfp4_dedup_kernel<4><<<dim3((FF + 3u) / 4u, T * NS, 1u), 128, 0, stream>>>(
                    d_mid, d_mixed, d_selected,
                    (const uint8_t*)gate_data, gate_bs, gate_sc,
                    (const uint8_t*)up_data, up_bs, up_sc,
                    T, NS, FF, E, Ep, g_eds, g_ess);
            }
        } else {
            moe_gate_up_swiglu_kernel<Q4GB10_DTYPE_NVFP4><<<dim3((FF + 3u) / 4u, NS, T), 128, 0, stream>>>(
                d_mid, d_mixed, d_selected,
                gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc,
                NS, FF, E, Ep, g_eds, g_ess);
        }
    } else {
        const dim3 ggrid((FF + 3u) / 4u, NS, T);
#define DISPATCH_GATE_UP(DT) \
        moe_gate_up_swiglu_kernel<DT><<<ggrid, 128, 0, stream>>>( \
            d_mid, d_mixed, d_selected, gate_data, gate_bs, gate_sc, \
            up_data, up_bs, up_sc, NS, FF, E, Ep, g_eds, g_ess)
        switch (gate_dtype) {
            case Q4GB10_DTYPE_BF16:    DISPATCH_GATE_UP(Q4GB10_DTYPE_BF16);    break;
            case Q4GB10_DTYPE_FP8_ROW: DISPATCH_GATE_UP(Q4GB10_DTYPE_FP8_ROW); break;
            case Q4GB10_DTYPE_NVFP4:   DISPATCH_GATE_UP(Q4GB10_DTYPE_NVFP4);   break;
            default: return false;
        }
#undef DISPATCH_GATE_UP
    }
    return cudaGetLastError() == cudaSuccess;
}

template <uint32_t EXP_DTYPE, uint32_t SH_DTYPE>
static bool launch_moe_down_generic_impl(
    float* R_buf, const float* d_mid, const float* d_sh_mid,
    const int32_t* d_selected, const float* d_weights, const float* d_sh_gate_logit, const float* d_inj,
    const void* ed_data, const uint8_t* ed_bs, const float* ed_sc,
    const void* sd_data, const uint8_t* sd_bs, const float* sd_sc,
    uint32_t T, uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t sh_FFp, uint32_t hc,
    uint64_t eds, uint64_t ess, cudaStream_t stream)
{
    moe_down_reduce_hc_kernel<EXP_DTYPE, SH_DTYPE><<<dim3((E + 3u) / 4u, T), 128, 0, stream>>>(
        R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj,
        ed_data, ed_bs, ed_sc, sd_data, sd_bs, sd_sc, NS, E, FF, FFp, sh_FFp, hc, eds, ess);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_down_reduce_hc_decode(
    float* R_buf, float* d_part, const float* d_mid, const float* d_sh_mid,
    const int32_t* d_selected,
    const int32_t* d_active_exp, const uint32_t* d_active_off, const uint32_t* d_active_flats, const uint32_t* d_n_active,
    const float* d_weights, const float* d_sh_gate_logit, const float* d_inj,
    uint32_t exp_dtype, const void* ed_data, const uint8_t* ed_bs, const float* ed_sc,
    uint32_t sh_dtype,  const void* sd_data, const uint8_t* sd_bs, const float* sd_sc,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t sh_FFp, uint32_t hc,
    uint64_t eds, uint64_t ess, bool use_batch_pack, cudaStream_t stream)
{
    if (use_batch_pack && d_part != nullptr &&
        exp_dtype == Q4GB10_DTYPE_NVFP4 &&
        (sh_dtype == Q4GB10_DTYPE_NVFP4 || sh_dtype == Q4GB10_DTYPE_FP8_ROW) &&
        (FF & 127u) == 0u && FF >= 128u && NS >= 1u &&
        (((uintptr_t)d_mid & 15u) == 0u) && (((uintptr_t)d_sh_mid & 15u) == 0u)) {
        const uint32_t max_active = std::min(NE, T * NS);
        if ((FF & 255u) == 0u && (FFp & 63u) == 0u && (((uintptr_t)ed_data & 31u) == 0u) && ((eds & 31ull) == 0ull)) {
            moe_down_nvfp4_tc_batch_kernel<256u><<<dim3((E + 63u) / 64u, max_active, 1u), 128, 0, stream>>>(
                d_part, d_mid, d_active_exp, d_active_off, d_active_flats, d_n_active, d_weights,
                (const uint8_t*)ed_data, ed_bs, ed_sc, E, FF, FFp, eds, ess);
        } else {
            moe_down_nvfp4_tc_batch_kernel<128u><<<dim3((E + 63u) / 64u, max_active, 1u), 128, 0, stream>>>(
                d_part, d_mid, d_active_exp, d_active_off, d_active_flats, d_n_active, d_weights,
                (const uint8_t*)ed_data, ed_bs, ed_sc, E, FF, FFp, eds, ess);
        }
        if (cudaGetLastError() != cudaSuccess) return false;

        const uint32_t rgrid = (E + 31u) / 32u;
        if (sh_dtype == Q4GB10_DTYPE_FP8_ROW) {
            if (T <= 8u) {
                moe_reduce_shared_hc_tc_batch_kernel<Q4GB10_DTYPE_FP8_ROW, 1><<<rgrid, 128, 0, stream>>>(
                    R_buf, d_part, d_sh_mid, d_sh_gate_logit, d_inj,
                    (const uint8_t*)sd_data, sd_bs, sd_sc, T, NS, E, FF, sh_FFp, hc);
            } else if (T <= 16u) {
                moe_reduce_shared_hc_tc_batch_kernel<Q4GB10_DTYPE_FP8_ROW, 2><<<rgrid, 128, 0, stream>>>(
                    R_buf, d_part, d_sh_mid, d_sh_gate_logit, d_inj,
                    (const uint8_t*)sd_data, sd_bs, sd_sc, T, NS, E, FF, sh_FFp, hc);
            } else {
                moe_reduce_shared_hc_tc_batch_kernel<Q4GB10_DTYPE_FP8_ROW, 4><<<rgrid, 128, 0, stream>>>(
                    R_buf, d_part, d_sh_mid, d_sh_gate_logit, d_inj,
                    (const uint8_t*)sd_data, sd_bs, sd_sc, T, NS, E, FF, sh_FFp, hc);
            }
        } else {
            if (T <= 8u) {
                moe_reduce_shared_hc_tc_batch_kernel<Q4GB10_DTYPE_NVFP4, 1><<<rgrid, 128, 0, stream>>>(
                    R_buf, d_part, d_sh_mid, d_sh_gate_logit, d_inj,
                    (const uint8_t*)sd_data, sd_bs, sd_sc, T, NS, E, FF, sh_FFp, hc);
            } else if (T <= 16u) {
                moe_reduce_shared_hc_tc_batch_kernel<Q4GB10_DTYPE_NVFP4, 2><<<rgrid, 128, 0, stream>>>(
                    R_buf, d_part, d_sh_mid, d_sh_gate_logit, d_inj,
                    (const uint8_t*)sd_data, sd_bs, sd_sc, T, NS, E, FF, sh_FFp, hc);
            } else {
                moe_reduce_shared_hc_tc_batch_kernel<Q4GB10_DTYPE_NVFP4, 4><<<rgrid, 128, 0, stream>>>(
                    R_buf, d_part, d_sh_mid, d_sh_gate_logit, d_inj,
                    (const uint8_t*)sd_data, sd_bs, sd_sc, T, NS, E, FF, sh_FFp, hc);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (exp_dtype == Q4GB10_DTYPE_NVFP4 && (sh_dtype == Q4GB10_DTYPE_NVFP4 || sh_dtype == Q4GB10_DTYPE_FP8_ROW) && FF == 512u && NS >= 1u) {
        if (T == 1u) {
            if (sh_dtype == Q4GB10_DTYPE_NVFP4) {
                moe_down_reduce_hc_nvfp4_t1_kernel<Q4GB10_DTYPE_NVFP4><<<(E + 7u) / 8u, 128, 0, stream>>>(
                    R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj,
                    (const uint8_t*)ed_data, ed_bs, ed_sc, (const uint8_t*)sd_data, sd_bs, sd_sc,
                    NS, E, FF, FFp, sh_FFp, hc, eds, ess);
            } else {
                moe_down_reduce_hc_nvfp4_t1_kernel<Q4GB10_DTYPE_FP8_ROW><<<(E + 7u) / 8u, 128, 0, stream>>>(
                    R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj,
                    (const uint8_t*)ed_data, ed_bs, ed_sc, (const uint8_t*)sd_data, sd_bs, sd_sc,
                    NS, E, FF, FFp, sh_FFp, hc, eds, ess);
            }
            return cudaGetLastError() == cudaSuccess;
        } else if (T <= 4u && T * NS <= 32u) {
            if (T == 2u) {
                if (sh_dtype == Q4GB10_DTYPE_NVFP4) {
                    moe_down_reduce_hc_nvfp4_dedup_kernel<2, Q4GB10_DTYPE_NVFP4><<<(E + 7u) / 8u, 128, 0, stream>>>(
                        R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj,
                        (const uint8_t*)ed_data, ed_bs, ed_sc, (const uint8_t*)sd_data, sd_bs, sd_sc,
                        2u, NS, E, FF, FFp, sh_FFp, hc, eds, ess);
                } else {
                    moe_down_reduce_hc_nvfp4_dedup_kernel<2, Q4GB10_DTYPE_FP8_ROW><<<(E + 7u) / 8u, 128, 0, stream>>>(
                        R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj,
                        (const uint8_t*)ed_data, ed_bs, ed_sc, (const uint8_t*)sd_data, sd_bs, sd_sc,
                        2u, NS, E, FF, FFp, sh_FFp, hc, eds, ess);
                }
            } else {
                if (sh_dtype == Q4GB10_DTYPE_NVFP4) {
                    moe_down_reduce_hc_nvfp4_dedup_kernel<4, Q4GB10_DTYPE_NVFP4><<<(E + 7u) / 8u, 128, 0, stream>>>(
                        R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj,
                        (const uint8_t*)ed_data, ed_bs, ed_sc, (const uint8_t*)sd_data, sd_bs, sd_sc,
                        T, NS, E, FF, FFp, sh_FFp, hc, eds, ess);
                } else {
                    moe_down_reduce_hc_nvfp4_dedup_kernel<4, Q4GB10_DTYPE_FP8_ROW><<<(E + 7u) / 8u, 128, 0, stream>>>(
                        R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj,
                        (const uint8_t*)ed_data, ed_bs, ed_sc, (const uint8_t*)sd_data, sd_bs, sd_sc,
                        T, NS, E, FF, FFp, sh_FFp, hc, eds, ess);
                }
            }
            return cudaGetLastError() == cudaSuccess;
        } else if (use_batch_pack && T <= 16u && T * NS <= 256u && NE <= 256u) {
            if (T <= 8u) {
                if (sh_dtype == Q4GB10_DTYPE_NVFP4) {
                    moe_down_reduce_hc_nvfp4_batch_kernel<8, Q4GB10_DTYPE_NVFP4><<<(E + 7u) / 8u, 128, 0, stream>>>(
                        R_buf, d_mid, d_sh_mid, d_active_exp, d_active_off, d_active_flats, d_n_active,
                        d_weights, d_sh_gate_logit, d_inj,
                        (const uint8_t*)ed_data, ed_bs, ed_sc, (const uint8_t*)sd_data, sd_bs, sd_sc,
                        T, NS, E, FF, FFp, sh_FFp, hc, eds, ess);
                } else {
                    moe_down_reduce_hc_nvfp4_batch_kernel<8, Q4GB10_DTYPE_FP8_ROW><<<(E + 7u) / 8u, 128, 0, stream>>>(
                        R_buf, d_mid, d_sh_mid, d_active_exp, d_active_off, d_active_flats, d_n_active,
                        d_weights, d_sh_gate_logit, d_inj,
                        (const uint8_t*)ed_data, ed_bs, ed_sc, (const uint8_t*)sd_data, sd_bs, sd_sc,
                        T, NS, E, FF, FFp, sh_FFp, hc, eds, ess);
                }
            } else {
                if (sh_dtype == Q4GB10_DTYPE_NVFP4) {
                    moe_down_reduce_hc_nvfp4_batch_kernel<16, Q4GB10_DTYPE_NVFP4><<<(E + 7u) / 8u, 128, 0, stream>>>(
                        R_buf, d_mid, d_sh_mid, d_active_exp, d_active_off, d_active_flats, d_n_active,
                        d_weights, d_sh_gate_logit, d_inj,
                        (const uint8_t*)ed_data, ed_bs, ed_sc, (const uint8_t*)sd_data, sd_bs, sd_sc,
                        T, NS, E, FF, FFp, sh_FFp, hc, eds, ess);
                } else {
                    moe_down_reduce_hc_nvfp4_batch_kernel<16, Q4GB10_DTYPE_FP8_ROW><<<(E + 7u) / 8u, 128, 0, stream>>>(
                        R_buf, d_mid, d_sh_mid, d_active_exp, d_active_off, d_active_flats, d_n_active,
                        d_weights, d_sh_gate_logit, d_inj,
                        (const uint8_t*)ed_data, ed_bs, ed_sc, (const uint8_t*)sd_data, sd_bs, sd_sc,
                        T, NS, E, FF, FFp, sh_FFp, hc, eds, ess);
                }
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }
    if (exp_dtype == Q4GB10_DTYPE_NVFP4 && sh_dtype == Q4GB10_DTYPE_NVFP4)      return launch_moe_down_generic_impl<Q4GB10_DTYPE_NVFP4,   Q4GB10_DTYPE_NVFP4>(R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj, ed_data, ed_bs, ed_sc, sd_data, sd_bs, sd_sc, T, NS, E, FF, FFp, sh_FFp, hc, eds, ess, stream);
    if (exp_dtype == Q4GB10_DTYPE_NVFP4 && sh_dtype == Q4GB10_DTYPE_FP8_ROW)    return launch_moe_down_generic_impl<Q4GB10_DTYPE_NVFP4,   Q4GB10_DTYPE_FP8_ROW>(R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj, ed_data, ed_bs, ed_sc, sd_data, sd_bs, sd_sc, T, NS, E, FF, FFp, sh_FFp, hc, eds, ess, stream);
    if (exp_dtype == Q4GB10_DTYPE_NVFP4 && sh_dtype == Q4GB10_DTYPE_BF16)       return launch_moe_down_generic_impl<Q4GB10_DTYPE_NVFP4,   Q4GB10_DTYPE_BF16>(R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj, ed_data, ed_bs, ed_sc, sd_data, sd_bs, sd_sc, T, NS, E, FF, FFp, sh_FFp, hc, eds, ess, stream);
    if (exp_dtype == Q4GB10_DTYPE_FP8_ROW && sh_dtype == Q4GB10_DTYPE_FP8_ROW)  return launch_moe_down_generic_impl<Q4GB10_DTYPE_FP8_ROW, Q4GB10_DTYPE_FP8_ROW>(R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj, ed_data, ed_bs, ed_sc, sd_data, sd_bs, sd_sc, T, NS, E, FF, FFp, sh_FFp, hc, eds, ess, stream);
    if (exp_dtype == Q4GB10_DTYPE_FP8_ROW && sh_dtype == Q4GB10_DTYPE_NVFP4)    return launch_moe_down_generic_impl<Q4GB10_DTYPE_FP8_ROW, Q4GB10_DTYPE_NVFP4>(R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj, ed_data, ed_bs, ed_sc, sd_data, sd_bs, sd_sc, T, NS, E, FF, FFp, sh_FFp, hc, eds, ess, stream);
    if (exp_dtype == Q4GB10_DTYPE_FP8_ROW && sh_dtype == Q4GB10_DTYPE_BF16)     return launch_moe_down_generic_impl<Q4GB10_DTYPE_FP8_ROW, Q4GB10_DTYPE_BF16>(R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj, ed_data, ed_bs, ed_sc, sd_data, sd_bs, sd_sc, T, NS, E, FF, FFp, sh_FFp, hc, eds, ess, stream);
    if (exp_dtype == Q4GB10_DTYPE_BF16 && sh_dtype == Q4GB10_DTYPE_BF16)        return launch_moe_down_generic_impl<Q4GB10_DTYPE_BF16,    Q4GB10_DTYPE_BF16>(R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj, ed_data, ed_bs, ed_sc, sd_data, sd_bs, sd_sc, T, NS, E, FF, FFp, sh_FFp, hc, eds, ess, stream);
    if (exp_dtype == Q4GB10_DTYPE_BF16 && sh_dtype == Q4GB10_DTYPE_FP8_ROW)     return launch_moe_down_generic_impl<Q4GB10_DTYPE_BF16,    Q4GB10_DTYPE_FP8_ROW>(R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj, ed_data, ed_bs, ed_sc, sd_data, sd_bs, sd_sc, T, NS, E, FF, FFp, sh_FFp, hc, eds, ess, stream);
    if (exp_dtype == Q4GB10_DTYPE_BF16 && sh_dtype == Q4GB10_DTYPE_NVFP4)       return launch_moe_down_generic_impl<Q4GB10_DTYPE_BF16,    Q4GB10_DTYPE_NVFP4>(R_buf, d_mid, d_sh_mid, d_selected, d_weights, d_sh_gate_logit, d_inj, ed_data, ed_bs, ed_sc, sd_data, sd_bs, sd_sc, T, NS, E, FF, FFp, sh_FFp, hc, eds, ess, stream);
    return false;
}

void launch_moe_build_lists(
    int32_t* d_lists, int32_t* d_counts, const int32_t* d_selected,
    uint32_t total_pairs, uint32_t NE, uint32_t T_cap, cudaStream_t stream,
    uint32_t* d_exp_meta, uint32_t* d_exp_off, uint32_t n_chunk)
{
    moe_build_lists_kernel<<<1, 256, 0, stream>>>(d_lists, d_counts, d_selected, total_pairs, NE, T_cap, d_exp_meta, d_exp_off, n_chunk);
}

bool launch_moe_prefill_nvfp4_tc(
    uint8_t* d_x_q, uint8_t* d_x_sf, float* d_x_gsc,
    float* d_mid_raw, float* d_part_raw, const float* d_mixed,
    const int32_t* d_lists, const int32_t* d_counts,
    const uint8_t* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const uint8_t* up_data,   const uint8_t* up_bs,   const float* up_sc,
    const uint8_t* down_data, const uint8_t* down_bs, const float* down_sc,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t FFp,
    uint32_t T_cap, uint64_t g_eds, uint64_t g_ess, uint64_t d_eds, uint64_t d_ess,
    cudaStream_t stream, bool x_nvfp4_ready,
    const float* d_router_w, bool* out_part_reduced,
    const uint32_t* d_exp_meta, const uint32_t* d_exp_off, uint32_t n_chunk)
{
    if (out_part_reduced) *out_part_reduced = false;
    if (!x_nvfp4_ready) {
        quant_f32_to_nvfp4_pertoken_kernel<<<T, 128, 0, stream>>>(d_x_q, d_x_sf, d_x_gsc, d_mixed, T, E);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    const bool fuse_mid_nvfp4 = ((FF & 127u) == 0u) && ((FF >> 7) <= 8u);
    __half*  mid_f16  = (__half*)d_mid_raw;
    uint8_t* mid_q    = fuse_mid_nvfp4 ? (uint8_t*)d_mid_raw
                                       : ((uint8_t*)d_mid_raw + (uint64_t)T_cap * NS * FF * 2ull);
    uint8_t* mid_sf   = mid_q + q4gb10_align_up((uint64_t)T_cap * NS * (FF >> 1), 256ull);
    float*   mid_gsc  = fuse_mid_nvfp4
                        ? (float*)(mid_sf + q4gb10_align_up((uint64_t)T_cap * NS * (FF >> 4), 256ull))
                        : (float*)((uint8_t*)d_mid_raw + (uint64_t)T_cap * NS * FF * 3ull);
    __half*  part_f16 = (__half*)d_part_raw;
    /* 100% deterministic & bit-exact L2-resident int32 fixed-point posted red.global.add.u64 reduction.
     * Block=512 (M=128/256, N=128, K=128) double-buffered OMMA.SF.16864 + ldmatrix.m8n8.x4 + tidB=0..3
     * + fused per-128-col dynamic NVFP4 gate_up->down (eliminates 134 MB mid_f16 + quant_f16_to_nvfp4!)
     * + L2::evict_first on mid_q/mid_sf (pins x_q, part_u64 & w_down in L2!). */
    const bool use_atomic_reduce = (d_router_w != nullptr) && (out_part_reduced != nullptr) && (NS > 0u) && (NS <= 8u) && ((E & 1u) == 0u);
    const uint32_t* mid_exp_off = use_atomic_reduce ? d_exp_off : nullptr;
    const uint32_t grid_work = (n_chunk > 0u && d_exp_meta != nullptr) ? (NE + (T * NS) / n_chunk) : NE;

    if (fuse_mid_nvfp4) {
        moe_prefill_nvfp4_tc_gate_up_kernel<true><<<dim3(FF >> 7, grid_work), 512, 0, stream>>>(
            nullptr, mid_q, mid_sf, mid_gsc, d_x_q, d_x_sf, d_x_gsc, d_lists, d_counts, d_exp_meta, mid_exp_off,
            gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc,
            NS, FF, E, Ep, T_cap, g_eds, g_ess, n_chunk);
        if (cudaGetLastError() != cudaSuccess) return false;
    } else {
        moe_prefill_nvfp4_tc_gate_up_kernel<false><<<dim3((FF + 127u) / 128u, grid_work), 512, 0, stream>>>(
            mid_f16, nullptr, nullptr, nullptr, d_x_q, d_x_sf, d_x_gsc, d_lists, d_counts, d_exp_meta, mid_exp_off,
            gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc,
            NS, FF, E, Ep, T_cap, g_eds, g_ess, n_chunk);
        if (cudaGetLastError() != cudaSuccess) return false;

        quant_f16_to_nvfp4_pertoken_kernel<<<(T * NS + 3u) / 4u, 128, 0, stream>>>(
            mid_q, mid_sf, mid_gsc, mid_f16, T * NS, FF);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    if (use_atomic_reduce) {
        if (cudaMemsetAsync(part_f16, 0, (uint64_t)T * E * sizeof(int32_t), stream) != cudaSuccess) return false;
        const uint32_t n_slices256 = (E + 255u) / 256u;
        const uint32_t slice_group = (T <= 4096u && (n_slices256 & 1u) == 0u) ? 2u : 1u;
        if (fuse_mid_nvfp4) {
            moe_prefill_nvfp4_tc_down_kernel<true, true><<<dim3(grid_work * slice_group, n_slices256 / slice_group), 512, 0, stream>>>(
                part_f16, mid_q, mid_sf, mid_gsc, d_lists, d_counts, d_exp_meta, mid_exp_off, d_router_w,
                down_data, down_bs, down_sc, T, NS, E, FF, FFp, T_cap, d_eds, d_ess, slice_group, n_chunk);
        } else {
            moe_prefill_nvfp4_tc_down_kernel<false, true><<<dim3(grid_work * slice_group, n_slices256 / slice_group), 512, 0, stream>>>(
                part_f16, mid_q, mid_sf, mid_gsc, d_lists, d_counts, d_exp_meta, mid_exp_off, d_router_w,
                down_data, down_bs, down_sc, T, NS, E, FF, FFp, T_cap, d_eds, d_ess, slice_group, n_chunk);
        }
        *out_part_reduced = true;
    } else {
        if (fuse_mid_nvfp4) {
            moe_prefill_nvfp4_tc_down_kernel<true, false><<<dim3((E + 255u) / 256u, grid_work), 512, 0, stream>>>(
                part_f16, mid_q, mid_sf, mid_gsc, d_lists, d_counts, d_exp_meta, nullptr, nullptr,
                down_data, down_bs, down_sc, T, NS, E, FF, FFp, T_cap, d_eds, d_ess, 1u, n_chunk);
        } else {
            moe_prefill_nvfp4_tc_down_kernel<false, false><<<dim3((E + 255u) / 256u, grid_work), 512, 0, stream>>>(
                part_f16, mid_q, mid_sf, mid_gsc, d_lists, d_counts, d_exp_meta, nullptr, nullptr,
                down_data, down_bs, down_sc, T, NS, E, FF, FFp, T_cap, d_eds, d_ess, 1u, n_chunk);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_prefill_w4a8_fp8_tc(
    uint8_t* d_x_fp8, float* d_x_sc,
    float* d_mid_raw, float* d_part_raw, const float* d_mixed,
    const int32_t* d_lists, const int32_t* d_counts,
    const uint8_t* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const uint8_t* up_data,   const uint8_t* up_bs,   const float* up_sc,
    const uint8_t* down_data, const uint8_t* down_bs, const float* down_sc,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t FFp,
    uint32_t T_cap, uint64_t g_eds, uint64_t g_ess, uint64_t d_eds, uint64_t d_ess,
    cudaStream_t stream, bool x_fp8_ready,
    const float* d_router_w, bool* out_part_reduced,
    const uint32_t* d_exp_meta, const uint32_t* d_exp_off, uint32_t n_chunk)
{
    if (out_part_reduced) *out_part_reduced = false;
    if ((E & 63u) != 0u || (FF & 127u) != 0u || (FF >> 7) == 0u || (FF >> 7) > 8u) return false;
    if (!x_fp8_ready) {
        launch_quant_f32_to_fp8_pertoken(d_x_fp8, d_x_sc, d_mixed, T, T, E, stream);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    uint8_t* mid_fp8  = (uint8_t*)d_mid_raw;
    float*   mid_gsc  = (float*)(mid_fp8 + q4gb10_align_up((uint64_t)T_cap * NS * FF, 256ull));
    __half*  part_f16 = (__half*)d_part_raw;
    const bool use_atomic_reduce = (d_router_w != nullptr) && (out_part_reduced != nullptr) && (NS > 0u) && (NS <= 8u) && ((E & 1u) == 0u);
    const uint32_t* mid_exp_off = use_atomic_reduce ? d_exp_off : nullptr;
    const uint32_t grid_work = (n_chunk > 0u && d_exp_meta != nullptr) ? (NE + (T * NS) / n_chunk) : NE;

    moe_prefill_w4a8_fp8_tc_gate_up_kernel<<<dim3(FF >> 7, grid_work), 512, 0, stream>>>(
        mid_fp8, mid_gsc, d_x_fp8, d_x_sc, d_lists, d_counts, d_exp_meta, mid_exp_off,
        gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc,
        NS, FF, E, Ep, T_cap, g_eds, g_ess, n_chunk);
    if (cudaGetLastError() != cudaSuccess) return false;

    if (use_atomic_reduce) {
        if (cudaMemsetAsync(part_f16, 0, (uint64_t)T * E * sizeof(int32_t), stream) != cudaSuccess) return false;
        const uint32_t n_slices256 = (E + 255u) / 256u;
        const uint32_t slice_group = (T <= 4096u && (n_slices256 & 1u) == 0u) ? 2u : 1u;
        moe_prefill_w4a8_fp8_tc_down_kernel<true><<<dim3(grid_work * slice_group, n_slices256 / slice_group), 512, 0, stream>>>(
            part_f16, mid_fp8, mid_gsc, d_lists, d_counts, d_exp_meta, mid_exp_off, d_router_w,
            down_data, down_bs, down_sc, T, NS, E, FF, FFp, T_cap, d_eds, d_ess, slice_group, n_chunk);
        *out_part_reduced = true;
    } else {
        moe_prefill_w4a8_fp8_tc_down_kernel<false><<<dim3((E + 255u) / 256u, grid_work), 512, 0, stream>>>(
            part_f16, mid_fp8, mid_gsc, d_lists, d_counts, d_exp_meta, nullptr, nullptr,
            down_data, down_bs, down_sc, T, NS, E, FF, FFp, T_cap, d_eds, d_ess, 1u, n_chunk);
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool prefill_moe_want_nvfp4_2term() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("SPARKLES_PREFILL_MOE");
        cached = (v && std::strcmp(v, "nvfp4_2term") == 0) ? 1 : 0;
    }
    return cached == 1;
}

bool launch_moe_prefill_w4a16_bf16_tc(
    __nv_bfloat16* d_x_bf16,
    float* d_mid_raw, float* d_part_raw, const float* d_mixed,
    const int32_t* d_lists, const int32_t* d_counts,
    const uint8_t* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const uint8_t* up_data,   const uint8_t* up_bs,   const float* up_sc,
    const uint8_t* down_data, const uint8_t* down_bs, const float* down_sc,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t FFp,
    uint32_t T_cap, uint64_t g_eds, uint64_t g_ess, uint64_t d_eds, uint64_t d_ess,
    cudaStream_t stream, bool x_bf16_ready,
    const float* d_router_w, bool* out_part_reduced,
    const uint32_t* d_exp_meta, const uint32_t* d_exp_off, uint32_t n_chunk)
{
    if (out_part_reduced) *out_part_reduced = false;
    if ((E & 63u) != 0u || (FF & 63u) != 0u || FF == 0u || E == 0u) return false;

    __nv_bfloat16* mid_bf16 = (__nv_bfloat16*)d_mid_raw;
    __half*        part_f16 = (__half*)d_part_raw;
    const bool use_atomic_reduce = (d_router_w != nullptr) && (out_part_reduced != nullptr) && (NS > 0u) && (NS <= 8u) && ((E & 1u) == 0u);
    const uint32_t* mid_exp_off = use_atomic_reduce ? d_exp_off : nullptr;
    const uint32_t grid_work = (n_chunk > 0u && d_exp_meta != nullptr) ? (NE + (T * NS) / n_chunk) : NE;

    /* Opt-in 2-Term Residual NVFP4 (OMMA.SF.16864) path: SPARKLES_PREFILL_MOE=nvfp4_2term.
     * Zero new allocations: x_2term lives in d_part_raw during gate_up; mid_bf16 is quantized
     * in-place per row inside d_mid_raw (1024 B -> 580 B for FF=512). Read-only on d_x_bf16/d_mixed. */
    if (prefill_moe_want_nvfp4_2term() &&
        T >= 128u && T <= T_cap && NE > 0u && NE <= 256u && NS > 0u &&
        (E & 127u) == 0u && (Ep & 127u) == 0u &&
        (FF & 127u) == 0u && (FFp & 127u) == 0u && FF <= 2048u &&
        d_exp_meta != nullptr &&
        (x_bf16_ready ? (d_x_bf16 != nullptr) : (d_mixed != nullptr)) &&
        (((uintptr_t)d_mid_raw & 127u) == 0u) &&
        (((uintptr_t)d_part_raw & 15u) == 0u) &&
        (((uintptr_t)gate_data & 15u) == 0u) &&
        (((uintptr_t)up_data & 15u) == 0u) &&
        (((uintptr_t)down_data & 15u) == 0u) &&
        ((g_eds & 15ull) == 0ull) && ((d_eds & 15ull) == 0ull)) {
        const uint64_t x2t_q_bytes   = q4gb10_align_up((uint64_t)T * E, 256ull);
        const uint64_t x2t_sf_bytes  = q4gb10_align_up((uint64_t)T * (E >> 3), 256ull);
        const uint64_t x2t_gsc_bytes = q4gb10_align_up((uint64_t)T * sizeof(float), 256ull);
        const uint64_t x2t_total     = x2t_q_bytes + x2t_sf_bytes + x2t_gsc_bytes;
        const uint64_t part_min_cap  = (uint64_t)T_cap * NS * E * sizeof(__half);
        const uint64_t mid_row_cap   = (uint64_t)FF * sizeof(__nv_bfloat16);
        const uint64_t mid_row_used  = (uint64_t)FF + (uint64_t)(FF >> 3) + sizeof(float);
        const uint64_t mid_total     = (uint64_t)T * NS * mid_row_cap;
        const uint64_t mid_min_cap   = (uint64_t)T_cap * NS * FF * sizeof(__half);

        if (x2t_total <= part_min_cap && mid_row_used <= mid_row_cap && mid_total <= mid_min_cap) {
            uint8_t* x_q_2t  = (uint8_t*)d_part_raw;
            uint8_t* x_sf_2t = x_q_2t + x2t_q_bytes;
            float*   x_gsc   = (float*)(x_sf_2t + x2t_sf_bytes);

            if (x_bf16_ready) {
                quant_x_to_nvfp4_2term_kernel<true><<<T, 128, 0, stream>>>(
                    x_q_2t, x_sf_2t, x_gsc, d_x_bf16, T, E);
            } else {
                quant_x_to_nvfp4_2term_kernel<false><<<T, 128, 0, stream>>>(
                    x_q_2t, x_sf_2t, x_gsc, d_mixed, T, E);
            }
            if (cudaGetLastError() != cudaSuccess) return false;

            moe_prefill_nvfp4_2term_gate_up_kernel<<<dim3(FF >> 6, grid_work), 256, 0, stream>>>(
                mid_bf16, x_q_2t, x_sf_2t, x_gsc, d_lists, d_counts, d_exp_meta, mid_exp_off,
                gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc,
                NS, FF, E, Ep, T_cap, g_eds, g_ess, n_chunk);
            if (cudaGetLastError() != cudaSuccess) return false;

            const uint32_t mid_nrows = T * NS;
            if (FF == 512u) {
                quant_mid_bf16_to_nvfp4_2term_inplace_ff512_kernel<<<(mid_nrows + 3u) / 4u, 128, 0, stream>>>(
                    mid_bf16, mid_nrows);
            } else {
                quant_mid_bf16_to_nvfp4_2term_inplace_gen_kernel<<<mid_nrows, 128, 0, stream>>>(
                    mid_bf16, mid_nrows, FF);
            }
            if (cudaGetLastError() != cudaSuccess) return false;

            const uint8_t* mid_2t_bytes = (const uint8_t*)d_mid_raw;
            if (use_atomic_reduce) {
                if (cudaMemsetAsync(part_f16, 0, (uint64_t)T * E * sizeof(int32_t), stream) != cudaSuccess) return false;
                const uint32_t n_slices128 = (E + 127u) / 128u;
                const uint32_t slice_group =
                    (T <= 8192u && (n_slices128 & 3u) == 0u) ? 4u :
                    (((n_slices128 & 1u) == 0u) ? 2u : 1u);
                moe_prefill_nvfp4_2term_down_kernel<true><<<dim3(grid_work * slice_group, n_slices128 / slice_group), 256, 0, stream>>>(
                    part_f16, mid_2t_bytes, d_lists, d_counts, d_exp_meta, mid_exp_off, d_router_w,
                    down_data, down_bs, down_sc, T, NS, E, FF, FFp, T_cap, d_eds, d_ess, slice_group, n_chunk);
                *out_part_reduced = true;
            } else {
                moe_prefill_nvfp4_2term_down_kernel<false><<<dim3((E + 127u) / 128u, grid_work), 256, 0, stream>>>(
                    part_f16, mid_2t_bytes, d_lists, d_counts, d_exp_meta, nullptr, nullptr,
                    down_data, down_bs, down_sc, T, NS, E, FF, FFp, T_cap, d_eds, d_ess, 1u, n_chunk);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }

    if (!x_bf16_ready) {
        launch_f32_to_bf16(d_x_bf16, d_mixed, (uint64_t)T * E, stream);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    moe_prefill_w4a16_bf16_tc_gate_up_kernel<<<dim3(FF >> 6, grid_work), 256, 0, stream>>>(
        mid_bf16, d_x_bf16, d_lists, d_counts, d_exp_meta, mid_exp_off,
        gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc,
        NS, FF, E, Ep, T_cap, g_eds, g_ess, n_chunk);
    if (cudaGetLastError() != cudaSuccess) return false;

    if (use_atomic_reduce) {
        if (cudaMemsetAsync(part_f16, 0, (uint64_t)T * E * sizeof(int32_t), stream) != cudaSuccess) return false;
        const uint32_t n_slices128 = (E + 127u) / 128u;
        const uint32_t slice_group =
            (T <= 8192u && (n_slices128 & 3u) == 0u) ? 4u :
            (((n_slices128 & 1u) == 0u) ? 2u : 1u);
        moe_prefill_w4a16_bf16_tc_down_kernel<true><<<dim3(grid_work * slice_group, n_slices128 / slice_group), 256, 0, stream>>>(
            part_f16, mid_bf16, d_lists, d_counts, d_exp_meta, mid_exp_off, d_router_w,
            down_data, down_bs, down_sc, T, NS, E, FF, FFp, T_cap, d_eds, d_ess, slice_group, n_chunk);
        *out_part_reduced = true;
    } else {
        moe_prefill_w4a16_bf16_tc_down_kernel<false><<<dim3((E + 127u) / 128u, grid_work), 256, 0, stream>>>(
            part_f16, mid_bf16, d_lists, d_counts, d_exp_meta, nullptr, nullptr,
            down_data, down_bs, down_sc, T, NS, E, FF, FFp, T_cap, d_eds, d_ess, 1u, n_chunk);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_prefill_fp16_tc(
    __half* mid_f16, __half* part_f16, const __half* x_f16,
    const int32_t* d_lists, const int32_t* d_counts,
    const uint8_t* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const uint8_t* up_data,   const uint8_t* up_bs,   const float* up_sc,
    const uint8_t* down_data, const uint8_t* down_bs, const float* down_sc,
    uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t FFp,
    uint32_t T_cap, uint64_t g_eds, uint64_t g_ess, uint64_t d_eds, uint64_t d_ess,
    cudaStream_t stream)
{
    moe_prefill_tc_nvfp4_gate_up_kernel<<<dim3((FF + 31u) / 32u, NE), 128, 0, stream>>>(
        mid_f16, x_f16, d_lists, d_counts,
        gate_data, gate_bs, gate_sc, up_data, up_bs, up_sc,
        NS, FF, E, Ep, T_cap, g_eds, g_ess);
    if (cudaGetLastError() != cudaSuccess) return false;

    moe_prefill_tc_nvfp4_down_kernel<<<dim3((E + 63u) / 64u, NE), 128, 0, stream>>>(
        part_f16, mid_f16, d_lists, d_counts,
        down_data, down_bs, down_sc, E, FF, FFp, T_cap, d_eds, d_ess);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_prefill_grouped(
    float* d_mid, float* d_part, const float* d_mixed,
    const int32_t* d_lists, const int32_t* d_counts,
    uint32_t gate_dtype, const void* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const void* up_data,   const uint8_t* up_bs,   const float* up_sc,
    uint32_t down_dtype, const void* down_data, const uint8_t* down_bs, const float* down_sc,
    uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t FFp,
    uint32_t T_cap, uint64_t g_eds, uint64_t g_ess, uint64_t d_eds, uint64_t d_ess,
    cudaStream_t stream)
{
#define DISPATCH_PREFILL_GU(DT) \
    moe_prefill_grouped_kernel<DT, false><<<dim3((FF + 3u) / 4u, NE), 128, 0, stream>>>( \
        d_mid, d_mixed, d_lists, d_counts, gate_data, gate_bs, gate_sc, \
        up_data, up_bs, up_sc, NS, FF, E, Ep, T_cap, g_eds, g_ess)
    switch (gate_dtype) {
        case Q4GB10_DTYPE_BF16:    DISPATCH_PREFILL_GU(Q4GB10_DTYPE_BF16);    break;
        case Q4GB10_DTYPE_FP8_ROW: DISPATCH_PREFILL_GU(Q4GB10_DTYPE_FP8_ROW); break;
        case Q4GB10_DTYPE_NVFP4:   DISPATCH_PREFILL_GU(Q4GB10_DTYPE_NVFP4);   break;
        default: return false;
    }
#undef DISPATCH_PREFILL_GU
    if (cudaGetLastError() != cudaSuccess) return false;

#define DISPATCH_PREFILL_DN(DT) \
    moe_prefill_grouped_kernel<DT, true><<<dim3((E + 3u) / 4u, NE), 128, 0, stream>>>( \
        d_part, d_mid, d_lists, d_counts, down_data, down_bs, down_sc, \
        nullptr, nullptr, nullptr, NS, E, FF, FFp, T_cap, d_eds, d_ess)
    switch (down_dtype) {
        case Q4GB10_DTYPE_BF16:    DISPATCH_PREFILL_DN(Q4GB10_DTYPE_BF16);    break;
        case Q4GB10_DTYPE_FP8_ROW: DISPATCH_PREFILL_DN(Q4GB10_DTYPE_FP8_ROW); break;
        case Q4GB10_DTYPE_NVFP4:   DISPATCH_PREFILL_DN(Q4GB10_DTYPE_NVFP4);   break;
        default: return false;
    }
#undef DISPATCH_PREFILL_DN
    return cudaGetLastError() == cudaSuccess;
}

void launch_swiglu_mul(
    float* out, const float* gate, const float* up, uint64_t n, cudaStream_t stream)
{
    swiglu_mul_kernel<<<(n + 255u) / 256u, 256, 0, stream>>>(out, gate, up, n);
}

void launch_swiglu_scale_quant_fp8(
    bool gate_bf16, bool up_bf16,
    uint8_t* dst_fp8, float* dst_x_scale,
    const void* gate_raw, const float* gate_w_scales,
    const void* up_raw, const float* up_w_scales,
    const float* in_x_scales, uint32_t T, uint32_t Tp, uint32_t FF, cudaStream_t stream)
{
    if (gate_bf16 && up_bf16) {
        swiglu_scale_quant_fp8_kernel<true, true><<<Tp, 128, 0, stream>>>(
            dst_fp8, dst_x_scale, gate_raw, gate_w_scales, up_raw, up_w_scales, in_x_scales, T, Tp, FF);
    } else if (gate_bf16 && !up_bf16) {
        swiglu_scale_quant_fp8_kernel<true, false><<<Tp, 128, 0, stream>>>(
            dst_fp8, dst_x_scale, gate_raw, gate_w_scales, up_raw, up_w_scales, in_x_scales, T, Tp, FF);
    } else if (!gate_bf16 && up_bf16) {
        swiglu_scale_quant_fp8_kernel<false, true><<<Tp, 128, 0, stream>>>(
            dst_fp8, dst_x_scale, gate_raw, gate_w_scales, up_raw, up_w_scales, in_x_scales, T, Tp, FF);
    } else {
        swiglu_scale_quant_fp8_kernel<false, false><<<Tp, 128, 0, stream>>>(
            dst_fp8, dst_x_scale, gate_raw, gate_w_scales, up_raw, up_w_scales, in_x_scales, T, Tp, FF);
    }
}

void launch_moe_reduce_hc_prefill(
    void* R_buf, float* d_xn, uint8_t* d_x_fp8, float* d_lt_x_scale, float* d_inj,
    const void* d_part, const float* d_weights, const void* d_sh_out, const float* d_sh_gate_logit,
    const float* next_hc_norm, const __nv_bfloat16* next_hc_inject_w,
    uint32_t NS, uint32_t E, uint32_t hc, uint32_t T, uint32_t Tp_hc, float eps,
    bool use_tc_f16, bool fuse_next_hc, cudaStream_t stream,
    int sh_mode, const float* sh_w_scales, const float* sh_x_scales,
    bool r_is_bf16, uint32_t part_t0, uint32_t part_T_total, uint32_t atomic_bias)
{
    if (use_tc_f16) {
        if (fuse_next_hc) {
#define LAUNCH_MRH_F(SM, RB) \
            moe_reduce_hc_norm_quant_inject_prefill_kernel<true, SM, RB><<<Tp_hc, 512, 0, stream>>>( \
                R_buf, d_xn, d_x_fp8, d_lt_x_scale, d_inj, \
                (const __half*)d_part, d_weights, d_sh_out, d_sh_gate_logit, \
                next_hc_norm, next_hc_inject_w, NS, T, Tp_hc, eps, sh_w_scales, sh_x_scales, part_t0, part_T_total, atomic_bias)
            if (r_is_bf16) {
                if (sh_mode == 1)      LAUNCH_MRH_F(1, true);
                else if (sh_mode == 2) LAUNCH_MRH_F(2, true);
                else                   LAUNCH_MRH_F(0, true);
            } else {
                if (sh_mode == 1)      LAUNCH_MRH_F(1, false);
                else if (sh_mode == 2) LAUNCH_MRH_F(2, false);
                else                   LAUNCH_MRH_F(0, false);
            }
#undef LAUNCH_MRH_F
        } else {
            const uint32_t E4 = E >> 2;
#define LAUNCH_MRH_S(SM, RB) \
            moe_reduce_hc_f16_kernel<SM, RB><<<dim3((E4 + 255u) / 256u, T), 256, 0, stream>>>( \
                R_buf, (const __half*)d_part, d_weights, d_sh_out, d_sh_gate_logit, d_inj, \
                NS, E, hc, sh_w_scales, sh_x_scales, part_t0, part_T_total, atomic_bias)
            if (r_is_bf16) {
                if (sh_mode == 1)      LAUNCH_MRH_S(1, true);
                else if (sh_mode == 2) LAUNCH_MRH_S(2, true);
                else                   LAUNCH_MRH_S(0, true);
            } else {
                if (sh_mode == 1)      LAUNCH_MRH_S(1, false);
                else if (sh_mode == 2) LAUNCH_MRH_S(2, false);
                else                   LAUNCH_MRH_S(0, false);
            }
#undef LAUNCH_MRH_S
        }
    } else {
        moe_reduce_hc_kernel<<<dim3((E + 255u) / 256u, T), 256, 0, stream>>>(
            (float*)R_buf, (const float*)d_part, d_weights, (const float*)d_sh_out, d_sh_gate_logit, d_inj,
            NS, E, hc);
    }
}

/* ============================================================================
 * Sprint 34C: Fused Single-Pass BF16 Tensor Core Prefill Kernels
 *   1. k_gdn_ab_bf16_prefill_tc: reads d_x_bf16[T, E] ONCE, computes BOTH ga[T,32] & gb[T,32].
 *   2. k_moe_router_bf16_topk_prefill_tc: fused BF16 router GEMM + in-SMEM Softmax + Top-K.
 * ============================================================================ */

static __device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint64_t s34c_l2_evict_last_policy() {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    return (uint64_t)pol;
}

static __global__ void __launch_bounds__(128, 4) k_gdn_ab_bf16_prefill_tc(
    float* __restrict__ d_ga,
    float* __restrict__ d_gb,
    const __nv_bfloat16* __restrict__ d_wa,
    const __nv_bfloat16* __restrict__ d_wb,
    const __nv_bfloat16* __restrict__ d_x,
    uint32_t T,
    uint32_t E)
{
    const uint32_t t0   = blockIdx.x * 32u;
    if (t0 >= T) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = warp >> 1; /* 0 = Wa[0..31], 1 = Wb[0..31] */
    const uint32_t wm   = warp & 1u; /* 0 = tok 0..15, 1 = tok 16..31 */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    /* 2-stage double buffer: 8 KiB s_x + 16 KiB s_w = 24 KiB -> 4 CTAs/SM (16 warps/SM)! */
    __shared__ union {
        struct {
            alignas(128) uint4 s_x[2][32][8]; /* 32 toks x 64 BF16 (8 uint4) */
            alignas(128) uint4 s_w[2][64][8]; /* 64 rows (32 Wa + 32 Wb) x 64 BF16 */
        } p;
        alignas(128) float s_out[32][64];     /* 8 KiB coalesced epilogue transpose */
    } sm;

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = s34c_l2_evict_last_policy();
    const uint32_t E_u4   = E >> 3;
    const uint32_t n_k64  = E >> 6;

    auto load_stage = [&](uint32_t st, uint32_t k64) {
        const uint32_t k_u4 = k64 << 3;
        /* s_x: 256 uint4 = 2 per thread */
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t idx = i * 128u + tid;
            const uint32_t r   = idx >> 3;
            const uint32_t c   = idx & 7u;
            const uint32_t gt  = t0 + r;
            const void* src = (gt < T) ? static_cast<const void*>(reinterpret_cast<const uint4*>(d_x) + static_cast<size_t>(gt) * E_u4 + k_u4 + c)
                                       : static_cast<const void*>(d_x);
            cp_async_cg_16_hint(&sm.p.s_x[st][r][c ^ (r & 7u)], src, (gt < T) ? 16 : 0, ef_pol);
        }
        /* s_w: 512 uint4 = 4 per thread (rows 0..31 = Wa, 32..63 = Wb, L2-pinned!) */
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t idx = i * 128u + tid;
            const uint32_t r   = idx >> 3;
            const uint32_t c   = idx & 7u;
            const __nv_bfloat16* wb = (r < 32u) ? d_wa : d_wb;
            const uint32_t wr  = r & 31u;
            const void* src = static_cast<const void*>(reinterpret_cast<const uint4*>(wb) + static_cast<size_t>(wr) * E_u4 + k_u4 + c);
            cp_async_cg_16_hint(&sm.p.s_w[st][r][c ^ (r & 7u)], src, 16, el_pol);
        }
        cp_async_commit();
    };

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (n_k64 > 0u) load_stage(0u, 0u);

    const uint32_t a_row   = wm * 16u + (lane & 15u);
    const uint32_t a_khalf = (lane >> 4) & 1u;
    const uint32_t b_row0  = wn * 32u + ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t b_khalf = (lane >> 3) & 1u;

    for (uint32_t k64 = 0u; k64 < n_k64; ++k64) {
        const uint32_t st  = k64 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k64 + 1u < n_k64) {
            load_stage(st1, k64 + 1u);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t ac = (ks * 2u + a_khalf) ^ (a_row & 7u);
            uint32_t a0, a1, a2, a3;
            moe_ldmatrix_x4(a0, a1, a2, a3, static_cast<uint32_t>(__cvta_generic_to_shared(&sm.p.s_x[st][a_row][ac])));

            const uint32_t br0 = b_row0;
            const uint32_t br1 = b_row0 + 16u;
            uint32_t b0, b1, b2, b3;
            moe_ldmatrix_x4(b0, b1, b2, b3, static_cast<uint32_t>(__cvta_generic_to_shared(&sm.p.s_w[st][br0][(ks * 2u + b_khalf) ^ (br0 & 7u)])));
            mma_m16n8k16_bf16_f32(acc0[0], acc1[0], acc2[0], acc3[0], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(acc0[1], acc1[1], acc2[1], acc3[1], a0, a1, a2, a3, b2, b3);

            moe_ldmatrix_x4(b0, b1, b2, b3, static_cast<uint32_t>(__cvta_generic_to_shared(&sm.p.s_w[st][br1][(ks * 2u + b_khalf) ^ (br1 & 7u)])));
            mma_m16n8k16_bf16_f32(acc0[2], acc1[2], acc2[2], acc3[2], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(acc0[3], acc1[3], acc2[3], acc3[3], a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();
    }

    const uint32_t r0 = wm * 16u + g;
    const uint32_t r1 = r0 + 8u;
    #pragma unroll
    for (uint32_t n = 0u; n < 4u; ++n) {
        const uint32_t c = wn * 32u + n * 8u + t * 2u;
        sm.s_out[r0][c + 0u] = acc0[n];
        sm.s_out[r0][c + 1u] = acc1[n];
        sm.s_out[r1][c + 0u] = acc2[n];
        sm.s_out[r1][c + 1u] = acc3[n];
    }
    __syncthreads();

    /* Coalesced float4 stores: 32 toks x 16 float4 (8 ga + 8 gb) = 512 float4 = 4 per thread */
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx = i * 128u + tid;
        const uint32_t tok = idx >> 4;
        const uint32_t c4  = idx & 15u;
        const uint32_t gt  = t0 + tok;
        if (gt < T) {
            const float4 v = *reinterpret_cast<const float4*>(&sm.s_out[tok][c4 * 4u]);
            if (c4 < 8u) {
                reinterpret_cast<float4*>(d_ga)[static_cast<size_t>(gt) * 8u + c4] = v;
            } else {
                reinterpret_cast<float4*>(d_gb)[static_cast<size_t>(gt) * 8u + (c4 - 8u)] = v;
            }
        }
    }
}

bool launch_gdn_ab_bf16_prefill_tc(
    float*               d_ga,
    float*               d_gb,
    const __nv_bfloat16* d_wa_bf16,
    const __nv_bfloat16* d_wb_bf16,
    const __nv_bfloat16* d_x_bf16,
    uint32_t             T,
    uint32_t             Hv,
    uint32_t             E,
    cudaStream_t         stream)
{
    if (!d_ga || !d_gb || !d_wa_bf16 || !d_wb_bf16 || !d_x_bf16 || T == 0u || Hv != 32u || (E & 63u) != 0u) {
        return false;
    }
    if ((((reinterpret_cast<uintptr_t>(d_wa_bf16) | reinterpret_cast<uintptr_t>(d_wb_bf16) |
           reinterpret_cast<uintptr_t>(d_x_bf16) | reinterpret_cast<uintptr_t>(d_ga) |
           reinterpret_cast<uintptr_t>(d_gb)) & 15u) != 0u)) {
        return false;
    }
    const uint32_t grid = (T + 31u) >> 5;
    k_gdn_ab_bf16_prefill_tc<<<grid, 128u, 0, stream>>>(d_ga, d_gb, d_wa_bf16, d_wb_bf16, d_x_bf16, T, E);
    return cudaGetLastError() == cudaSuccess;
}

/* Fused BF16 Router GEMM [T, E] x [256, E]^T + inline in-SMEM Softmax + Top-K (NS <= 16).
 * 64 toks x 256 experts per CTA (BK=32, 40 KiB SMEM -> 2 CTAs/SM = 16 warps/SM, halves W L2 traffic!). */
static __global__ void __launch_bounds__(256, 2) k_moe_router_bf16_topk_prefill_tc(
    int32_t* __restrict__ d_selected,
    float* __restrict__ d_weights,
    const __nv_bfloat16* __restrict__ d_w,
    const __nv_bfloat16* __restrict__ d_x,
    uint32_t T,
    uint32_t NS,
    uint32_t E,
    int topk_norm_mode)
{
    const uint32_t t0   = blockIdx.x * 64u;
    if (t0 >= T) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = warp >> 1; /* 0..3 -> 64 experts/warp */
    const uint32_t wm   = warp & 1u; /* 0..1 -> 32 tokens/warp (2 M-tiles of 16) */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    __shared__ union {
        struct {
            alignas(128) uint4 s_x[2][64][4];  /*  8,192 B: 64 toks x 32 BF16 (4 uint4) */
            alignas(128) uint4 s_w[2][256][4]; /* 32,768 B: 256 exps x 32 BF16 (4 uint4) */
        } p;
        struct {
            alignas(128) float s_logits[32][256]; /* 32,768 B (2 passes of 32 toks) */
            alignas(16)  float sel_w[8][16];      /*    512 B */
        } e;
    } sm;

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = s34c_l2_evict_last_policy();
    const uint32_t E_u4   = E >> 3;
    const uint32_t n_k32  = E >> 5;

    auto load_stage = [&](uint32_t st, uint32_t k32) {
        const uint32_t k_u4 = k32 << 2;
        {
            const uint32_t r  = tid >> 2; /* 0..63 */
            const uint32_t c  = tid & 3u;
            const uint32_t gt = t0 + r;
            const void* src = (gt < T) ? static_cast<const void*>(reinterpret_cast<const uint4*>(d_x) + static_cast<size_t>(gt) * E_u4 + k_u4 + c)
                                       : static_cast<const void*>(d_x);
            cp_async_cg_16_hint(&sm.p.s_x[st][r][c ^ ((r >> 1) & 3u)], src, (gt < T) ? 16 : 0, ef_pol);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t idx = i * 256u + tid;
            const uint32_t r   = idx >> 2;
            const uint32_t c   = idx & 3u;
            const void* src = static_cast<const void*>(reinterpret_cast<const uint4*>(d_w) + static_cast<size_t>(r) * E_u4 + k_u4 + c);
            cp_async_cg_16_hint(&sm.p.s_w[st][r][c ^ ((r >> 1) & 3u)], src, 16, el_pol);
        }
        cp_async_commit();
    };

    float acc0[2][8], acc1[2][8], acc2[2][8], acc3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc0[im][n] = 0.0f; acc1[im][n] = 0.0f; acc2[im][n] = 0.0f; acc3[im][n] = 0.0f;
        }
    }

    if (n_k32 > 0u) load_stage(0u, 0u);

    const uint32_t a_row0  = wm * 32u + (lane & 15u);
    const uint32_t a_khalf = (lane >> 4) & 1u;
    const uint32_t b_row0  = wn * 64u + ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t b_khalf = (lane >> 3) & 1u;

    for (uint32_t k32 = 0u; k32 < n_k32; ++k32) {
        const uint32_t st  = k32 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k32 + 1u < n_k32) {
            load_stage(st1, k32 + 1u);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t ar0 = a_row0;
            const uint32_t ar1 = a_row0 + 16u;
            uint32_t a00, a10, a20, a30, a01, a11, a21, a31;
            moe_ldmatrix_x4(a00, a10, a20, a30, static_cast<uint32_t>(__cvta_generic_to_shared(&sm.p.s_x[st][ar0][(ks * 2u + a_khalf) ^ ((ar0 >> 1) & 3u)])));
            moe_ldmatrix_x4(a01, a11, a21, a31, static_cast<uint32_t>(__cvta_generic_to_shared(&sm.p.s_x[st][ar1][(ks * 2u + a_khalf) ^ ((ar1 >> 1) & 3u)])));
            #pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t br = b_row0 + nb * 16u;
                uint32_t b0, b1, b2, b3;
                moe_ldmatrix_x4(b0, b1, b2, b3, static_cast<uint32_t>(__cvta_generic_to_shared(&sm.p.s_w[st][br][(ks * 2u + b_khalf) ^ ((br >> 1) & 3u)])));
                mma_m16n8k16_bf16_f32(acc0[0][nb * 2u + 0u], acc1[0][nb * 2u + 0u], acc2[0][nb * 2u + 0u], acc3[0][nb * 2u + 0u], a00, a10, a20, a30, b0, b1);
                mma_m16n8k16_bf16_f32(acc0[0][nb * 2u + 1u], acc1[0][nb * 2u + 1u], acc2[0][nb * 2u + 1u], acc3[0][nb * 2u + 1u], a00, a10, a20, a30, b2, b3);
                mma_m16n8k16_bf16_f32(acc0[1][nb * 2u + 0u], acc1[1][nb * 2u + 0u], acc2[1][nb * 2u + 0u], acc3[1][nb * 2u + 0u], a01, a11, a21, a31, b0, b1);
                mma_m16n8k16_bf16_f32(acc0[1][nb * 2u + 1u], acc1[1][nb * 2u + 1u], acc2[1][nb * 2u + 1u], acc3[1][nb * 2u + 1u], a01, a11, a21, a31, b2, b3);
            }
        }
        __syncthreads();
    }

    /* Two 32-token SMEM Softmax + Top-K passes (zero DRAM logits bounce!) */
    const uint32_t norm_k = (topk_norm_mode == 1 && NS > 8u) ? 8u : NS;
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        if (wm == pass) {
            #pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t r0 = im * 16u + g;
                const uint32_t r1 = r0 + 8u;
                #pragma unroll
                for (uint32_t n = 0u; n < 8u; ++n) {
                    const uint32_t c = wn * 64u + n * 8u + t * 2u;
                    sm.e.s_logits[r0][c + 0u] = acc0[im][n];
                    sm.e.s_logits[r0][c + 1u] = acc1[im][n];
                    sm.e.s_logits[r1][c + 0u] = acc2[im][n];
                    sm.e.s_logits[r1][c + 1u] = acc3[im][n];
                }
            }
        }
        __syncthreads();

        const uint32_t pass_t0 = t0 + pass * 32u;
        for (uint32_t loc = warp; loc < 32u; loc += 8u) {
            const uint32_t gt = pass_t0 + loc;
            if (gt >= T) continue;

            const float4* row4 = reinterpret_cast<const float4*>(&sm.e.s_logits[loc][0]);
            const float4 fa = row4[lane];
            const float4 fb = row4[lane + 32u];
            float v[8] = {fa.x, fa.y, fa.z, fa.w, fb.x, fb.y, fb.z, fb.w};
            float mx = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                             fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

            float ps = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float ev = __expf(v[i] - mx);
                v[i] = ev;
                ps += ev;
            }
            const float inv_tot = fast_rcp_f32(warp_sum(ps));
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) v[i] *= inv_tot;

            float wsum = 0.0f;
            for (uint32_t s = 0u; s < NS; ++s) {
                float best = -1.0f;
                uint32_t id = 0xffffffffu;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t e = (i < 4u) ? (lane * 4u + i) : (128u + lane * 4u + (i - 4u));
                    if (v[i] > best) {
                        best = v[i];
                        id = e;
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ob = __shfl_xor_sync(0xffffffffu, best, off);
                    const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
                    if (ob > best || (ob == best && oi < id)) {
                        best = ob;
                        id = oi;
                    }
                }
                const uint32_t owner_lane = (id & 127u) >> 2;
                if (owner_lane == lane) {
                    const uint32_t wi = ((id >> 7) << 2) | (id & 3u);
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if (i == wi) v[i] = -1.0f;
                    }
                }
                if (lane == 0u) {
                    d_selected[static_cast<uint64_t>(gt) * NS + s] = static_cast<int32_t>(id);
                    sm.e.sel_w[warp][s] = best;
                    if (s < norm_k) wsum += best;
                }
            }
            if (lane == 0u) {
                const float inv_w = (wsum > 0.0f) ? fast_rcp_f32(wsum) : 1.0f;
                for (uint32_t s = 0u; s < NS; ++s) {
                    d_weights[static_cast<uint64_t>(gt) * NS + s] = sm.e.sel_w[warp][s] * inv_w;
                }
            }
        }
        if (pass == 0u) __syncthreads();
    }
}

bool launch_moe_router_bf16_topk_prefill_tc(
    int32_t*             d_selected,
    float*               d_weights,
    const __nv_bfloat16* d_router_w_bf16,
    const __nv_bfloat16* d_x_bf16,
    uint32_t             T,
    uint32_t             NE,
    uint32_t             NS,
    uint32_t             E,
    int                  topk_norm_mode,
    cudaStream_t         stream)
{
    if (!d_selected || !d_weights || !d_router_w_bf16 || !d_x_bf16 ||
        T == 0u || NE != 256u || NS == 0u || NS > 16u || (E & 31u) != 0u) {
        return false;
    }
    if ((((reinterpret_cast<uintptr_t>(d_router_w_bf16) | reinterpret_cast<uintptr_t>(d_x_bf16)) & 15u) != 0u)) {
        return false;
    }
    const uint32_t grid = (T + 63u) >> 6;
    k_moe_router_bf16_topk_prefill_tc<<<grid, 256u, 0, stream>>>(
        d_selected, d_weights, d_router_w_bf16, d_x_bf16, T, NS, E, topk_norm_mode);
    return cudaGetLastError() == cudaSuccess;
}

} /* namespace qwen4 */
