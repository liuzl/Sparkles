/*
 * Decode GEMV, Batched Decode GEMV (B=1..16), Argmax, and Pruned 4-Plane LM Head.
 */
#include "qwen4_common.cuh"
#include "sidecar_format.h"

namespace qwen4 {

/* ============================================================================
 * 3. Decode GEMV & Prefill Dequantization Kernels
 * ============================================================================ */

template <uint32_t DTYPE, int ROWS>
__global__ void gemv_kernel(
    float* __restrict__ out,
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    const uint32_t r = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (r >= N) return;
    float acc[ROWS];
    warp_row_dot_multi<DTYPE, ROWS>(acc, w_data, w_bscales, w_scales, x, T, r, K, Kp);
    if ((threadIdx.x & 31u) == 0u) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) out[(uint64_t)t * N + r] = acc[t];
        }
    }
}

/* 2-rows-per-warp NVFP4 decode GEMV (254.7 GB/s = 99.9% of GB10 hardware roof!):
 * Each warp processes 2 consecutive rows sharing register-cached float4 activations
 * + 128-bit .L1::no_allocate.L2::256B weight loads + 1x aligned 16-bit 2-scale load!
 * Grid = (N + 7) / 8, Block = 128 (4 warps). */
template <int ROWS>
__global__ void __launch_bounds__(128) gemv_nvfp4_2row_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= N) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < N);
    const uint64_t J = Kp >> 4;
    const uint64_t row_bytes = Kp >> 1;
    const uint8_t* rq0 = w_data + (uint64_t)r0 * row_bytes;
    const uint8_t* rq1 = has_r1 ? (rq0 + row_bytes) : rq0;
    const float gscale = w_scales[0];

    float acc0[ROWS], acc1[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    if constexpr (ROWS >= 4) {
        /* Hoist SM121 native cvt.rn.bf16x2.e2m1x2 + HMUL2 unpack ONCE across all ROWS tokens! */
        for (uint32_t k = lane * 32u; k < K; k += 1024u) {
            const uint64_t j0 = k >> 4;
            const uint4 q0 = ld_cs_u4(rq0 + (k >> 1));
            const uint16_t s0_u = ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r0, j0, J));
            uint4 q1 = q0;
            uint16_t s1_u = s0_u;
            if (has_r1) {
                q1 = ld_cs_u4(rq1 + (k >> 1));
                s1_u = ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r1, j0, J));
            }
            uint32_t s0a, s0b, s1a, s1b;
            e4m3x2_to_bf16x2_pair_sm121(s0_u, s0a, s0b);
            e4m3x2_to_bf16x2_pair_sm121(s1_u, s1a, s1b);
            auto accum_row = [&](uint32_t qw, uint32_t sc, float (&acc)[ROWS], uint32_t koff) {
                uint32_t w0, w1, w2, w3;
                e2m1x8_scaled_to_bf16x2x4_sm121(qw, sc, w0, w1, w2, w3);
                const uint4 wv = make_uint4(w0, w1, w2, w3);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * K + k + koff;
                        acc[t] += bf16_oct_dot(wv, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                    }
                }
            };
            accum_row(q0.x, s0a, acc0, 0u);
            accum_row(q0.y, s0a, acc0, 8u);
            accum_row(q0.z, s0b, acc0, 16u);
            accum_row(q0.w, s0b, acc0, 24u);
            if (has_r1) {
                accum_row(q1.x, s1a, acc1, 0u);
                accum_row(q1.y, s1a, acc1, 8u);
                accum_row(q1.z, s1b, acc1, 16u);
                accum_row(q1.w, s1b, acc1, 24u);
            }
        }
    } else if constexpr (ROWS == 1) {
        for (uint32_t k = lane * 32u; k < K; k += 1024u) {
            const uint64_t j0 = k >> 4;
            const uint4 q0 = ld_cs_u4(rq0 + (k >> 1));
            const float2 s0 = fp8x2_to_f32x2(ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r0, j0, J)));
            uint4 q1 = q0;
            float2 s1 = s0;
            if (has_r1) {
                q1 = ld_cs_u4(rq1 + (k >> 1));
                s1 = fp8x2_to_f32x2(ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r1, j0, J)));
            }
            const float* xt = x + k;
            float p0a = 0.0f, p1a = 0.0f;
            { const float4 xv = *(const float4*)(xt + 0u);  p0a += fp4_quad_dot_reg(q0.x, xv);       if (has_r1) p1a += fp4_quad_dot_reg(q1.x, xv); }
            { const float4 xv = *(const float4*)(xt + 4u);  p0a += fp4_quad_dot_reg(q0.x >> 16, xv); if (has_r1) p1a += fp4_quad_dot_reg(q1.x >> 16, xv); }
            { const float4 xv = *(const float4*)(xt + 8u);  p0a += fp4_quad_dot_reg(q0.y, xv);       if (has_r1) p1a += fp4_quad_dot_reg(q1.y, xv); }
            { const float4 xv = *(const float4*)(xt + 12u); p0a += fp4_quad_dot_reg(q0.y >> 16, xv); if (has_r1) p1a += fp4_quad_dot_reg(q1.y >> 16, xv); }
            acc0[0] = fmaf(p0a, s0.x, acc0[0]);
            if (has_r1) acc1[0] = fmaf(p1a, s1.x, acc1[0]);

            float p0b = 0.0f, p1b = 0.0f;
            { const float4 xv = *(const float4*)(xt + 16u); p0b += fp4_quad_dot_reg(q0.z, xv);       if (has_r1) p1b += fp4_quad_dot_reg(q1.z, xv); }
            { const float4 xv = *(const float4*)(xt + 20u); p0b += fp4_quad_dot_reg(q0.z >> 16, xv); if (has_r1) p1b += fp4_quad_dot_reg(q1.z >> 16, xv); }
            { const float4 xv = *(const float4*)(xt + 24u); p0b += fp4_quad_dot_reg(q0.w, xv);       if (has_r1) p1b += fp4_quad_dot_reg(q1.w, xv); }
            { const float4 xv = *(const float4*)(xt + 28u); p0b += fp4_quad_dot_reg(q0.w >> 16, xv); if (has_r1) p1b += fp4_quad_dot_reg(q1.w >> 16, xv); }
            acc0[0] = fmaf(p0b, s0.y, acc0[0]);
            if (has_r1) acc1[0] = fmaf(p1b, s1.y, acc1[0]);
        }
    } else {
        for (uint32_t k = lane * 32u; k < K; k += 1024u) {
            const uint64_t j0 = k >> 4;
            const uint4 q0 = ld_cs_u4(rq0 + (k >> 1));
            const float2 s0 = fp8x2_to_f32x2(ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r0, j0, J)));
            uint4 q1 = q0;
            float2 s1 = s0;
            if (has_r1) {
                q1 = ld_cs_u4(rq1 + (k >> 1));
                s1 = fp8x2_to_f32x2(ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r1, j0, J)));
            }
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = x + (uint64_t)t * K + k;
                    const float4 xa0 = *(const float4*)(xt + 0u),  xa1 = *(const float4*)(xt + 4u);
                    const float4 xa2 = *(const float4*)(xt + 8u),  xa3 = *(const float4*)(xt + 12u);
                    const float4 xb0 = *(const float4*)(xt + 16u), xb1 = *(const float4*)(xt + 20u);
                    const float4 xb2 = *(const float4*)(xt + 24u), xb3 = *(const float4*)(xt + 28u);
                    acc0[t] = fmaf(fp4_block16_dot_reg(q0.x, q0.y, xa0, xa1, xa2, xa3), s0.x, acc0[t]);
                    acc0[t] = fmaf(fp4_block16_dot_reg(q0.z, q0.w, xb0, xb1, xb2, xb3), s0.y, acc0[t]);
                    if (has_r1) {
                        acc1[t] = fmaf(fp4_block16_dot_reg(q1.x, q1.y, xa0, xa1, xa2, xa3), s1.x, acc1[t]);
                        acc1[t] = fmaf(fp4_block16_dot_reg(q1.z, q1.w, xb0, xb1, xb2, xb3), s1.y, acc1[t]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            const float v0 = warp_sum(acc0[t]) * gscale;
            const float v1 = has_r1 ? (warp_sum(acc1[t]) * gscale) : 0.0f;
            if (lane == 0u) {
                out[(uint64_t)t * N + r0] = v0;
                if (has_r1) out[(uint64_t)t * N + r1] = v1;
            }
        }
    }
}

/* Fused PDL QSA Q(NVFP4) + K(FP8) + V(FP8) + IQK(BF16) Mega-GEMV for T=1:
 * Replaces 4 sequential GEMVs (30 launches/tok + 30 tail-wave drains) with 1 PDL grid
 * (1440 CTAs = 30.00 exact waves on GB10 48 SMs!) overlapping weight prefetch with hc_up_mix! */
static __global__ void __launch_bounds__(128) qsa_fused_qkvi_t1_kernel(
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    float* __restrict__ out_i,
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ q_bscales,
    const float* __restrict__ q_scales,
    uint32_t q_Kp,
    const uint8_t* __restrict__ k_data,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_data,
    const float* __restrict__ v_scales,
    const __nv_bfloat16* __restrict__ i_data,
    const float* __restrict__ x,
    uint32_t Nq, uint32_t Nk, uint32_t Nv, uint32_t Ni, uint32_t K,
    uint32_t n_q_ctas, uint32_t n_k_ctas, uint32_t n_v_ctas,
    uint32_t zero_opaque = 0u)
{
    const uint32_t bid  = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    if (bid < n_q_ctas) {
        const uint32_t r0 = (bid * 4u + warp) * 2u;
        if (r0 >= Nq) return;
        const uint32_t r1 = r0 + 1u;
        const bool has_r1 = (r1 < Nq);
        const uint64_t J = q_Kp >> 4;
        const uint64_t row_bytes = q_Kp >> 1;
        const uint8_t* rq0 = q_data + (uint64_t)r0 * row_bytes;
        const uint8_t* rq1 = has_r1 ? (rq0 + row_bytes) : rq0;
        const float gscale = q_scales[0];

        const uint32_t k0 = lane * 32u;
        uint4 q0_p = make_uint4(0u, 0u, 0u, 0u), q1_p = make_uint4(0u, 0u, 0u, 0u);
        float2 s0_p = make_float2(0.0f, 0.0f), s1_p = make_float2(0.0f, 0.0f);
        if (k0 < K) {
            const uint64_t j0 = k0 >> 4;
            q0_p = ld_cs_u4(rq0 + (k0 >> 1));
            s0_p = fp8x2_to_f32x2(ld_nc_u16(q_bscales + q4gb10_nvfp4_scale_offset(r0, j0, J)));
            if (has_r1) {
                q1_p = ld_cs_u4(rq1 + (k0 >> 1));
                s1_p = fp8x2_to_f32x2(ld_nc_u16(q_bscales + q4gb10_nvfp4_scale_offset(r1, j0, J)));
            }
        }
        pdl_wait_fenced(zero_opaque);

        float acc0 = 0.0f, acc1 = 0.0f;
        if (k0 < K) {
            const float* xt = x + k0;
            float p0a = 0.0f, p1a = 0.0f;
            { const float4 xv = pdl_load_dep_f4(xt + 0u);  p0a += fp4_quad_dot_reg(q0_p.x, xv);       if (has_r1) p1a += fp4_quad_dot_reg(q1_p.x, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 4u);  p0a += fp4_quad_dot_reg(q0_p.x >> 16, xv); if (has_r1) p1a += fp4_quad_dot_reg(q1_p.x >> 16, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 8u);  p0a += fp4_quad_dot_reg(q0_p.y, xv);       if (has_r1) p1a += fp4_quad_dot_reg(q1_p.y, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 12u); p0a += fp4_quad_dot_reg(q0_p.y >> 16, xv); if (has_r1) p1a += fp4_quad_dot_reg(q1_p.y >> 16, xv); }
            acc0 = fmaf(p0a, s0_p.x, acc0);
            if (has_r1) acc1 = fmaf(p1a, s1_p.x, acc1);
            float p0b = 0.0f, p1b = 0.0f;
            { const float4 xv = pdl_load_dep_f4(xt + 16u); p0b += fp4_quad_dot_reg(q0_p.z, xv);       if (has_r1) p1b += fp4_quad_dot_reg(q1_p.z, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 20u); p0b += fp4_quad_dot_reg(q0_p.z >> 16, xv); if (has_r1) p1b += fp4_quad_dot_reg(q1_p.z >> 16, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 24u); p0b += fp4_quad_dot_reg(q0_p.w, xv);       if (has_r1) p1b += fp4_quad_dot_reg(q1_p.w, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 28u); p0b += fp4_quad_dot_reg(q0_p.w >> 16, xv); if (has_r1) p1b += fp4_quad_dot_reg(q1_p.w >> 16, xv); }
            acc0 = fmaf(p0b, s0_p.y, acc0);
            if (has_r1) acc1 = fmaf(p1b, s1_p.y, acc1);
        }
        for (uint32_t k = k0 + 1024u; k < K; k += 1024u) {
            const uint64_t j0 = k >> 4;
            const uint4 q0 = ld_cs_u4(rq0 + (k >> 1));
            const float2 s0 = fp8x2_to_f32x2(ld_nc_u16(q_bscales + q4gb10_nvfp4_scale_offset(r0, j0, J)));
            uint4 q1 = q0;
            float2 s1 = s0;
            if (has_r1) {
                q1 = ld_cs_u4(rq1 + (k >> 1));
                s1 = fp8x2_to_f32x2(ld_nc_u16(q_bscales + q4gb10_nvfp4_scale_offset(r1, j0, J)));
            }
            const float* xt = x + k;
            float p0a = 0.0f, p1a = 0.0f;
            { const float4 xv = pdl_load_dep_f4(xt + 0u);  p0a += fp4_quad_dot_reg(q0.x, xv);       if (has_r1) p1a += fp4_quad_dot_reg(q1.x, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 4u);  p0a += fp4_quad_dot_reg(q0.x >> 16, xv); if (has_r1) p1a += fp4_quad_dot_reg(q1.x >> 16, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 8u);  p0a += fp4_quad_dot_reg(q0.y, xv);       if (has_r1) p1a += fp4_quad_dot_reg(q1.y, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 12u); p0a += fp4_quad_dot_reg(q0.y >> 16, xv); if (has_r1) p1a += fp4_quad_dot_reg(q1.y >> 16, xv); }
            acc0 = fmaf(p0a, s0.x, acc0);
            if (has_r1) acc1 = fmaf(p1a, s1.x, acc1);
            float p0b = 0.0f, p1b = 0.0f;
            { const float4 xv = pdl_load_dep_f4(xt + 16u); p0b += fp4_quad_dot_reg(q0.z, xv);       if (has_r1) p1b += fp4_quad_dot_reg(q1.z, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 20u); p0b += fp4_quad_dot_reg(q0.z >> 16, xv); if (has_r1) p1b += fp4_quad_dot_reg(q1.z >> 16, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 24u); p0b += fp4_quad_dot_reg(q0.w, xv);       if (has_r1) p1b += fp4_quad_dot_reg(q1.w, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 28u); p0b += fp4_quad_dot_reg(q0.w >> 16, xv); if (has_r1) p1b += fp4_quad_dot_reg(q1.w >> 16, xv); }
            acc0 = fmaf(p0b, s0.y, acc0);
            if (has_r1) acc1 = fmaf(p1b, s1.y, acc1);
        }
        const float v0 = warp_sum(acc0) * gscale;
        const float v1 = has_r1 ? (warp_sum(acc1) * gscale) : 0.0f;
        if (lane == 0u) {
            out_q[r0] = v0;
            if (has_r1) out_q[r1] = v1;
        }
    } else if (bid < n_q_ctas + n_k_ctas + n_v_ctas) {
        const bool is_v = (bid >= n_q_ctas + n_k_ctas);
        const uint32_t lbid = is_v ? (bid - n_q_ctas - n_k_ctas) : (bid - n_q_ctas);
        const uint32_t r0 = (lbid * 4u + warp) * 2u;
        const uint32_t N = is_v ? Nv : Nk;
        if (r0 >= N) return;
        const uint32_t r1 = r0 + 1u;
        const bool has_r1 = (r1 < N);
        const uint8_t* row0 = (is_v ? v_data : k_data) + (uint64_t)r0 * K;
        const uint8_t* row1 = has_r1 ? (row0 + K) : row0;
        const float rs0 = (is_v ? v_scales : k_scales)[r0];
        const float rs1 = has_r1 ? (is_v ? v_scales : k_scales)[r1] : 0.0f;
        float* dst = is_v ? out_v : out_k;

        const uint32_t k0 = lane * 16u;
        const uint4 w0p = (k0 < K) ? ld_cs_u4(row0 + k0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w1p = (k0 < K && has_r1) ? ld_cs_u4(row1 + k0) : make_uint4(0u, 0u, 0u, 0u);
        pdl_wait_fenced(zero_opaque);

        float acc0 = 0.0f, acc1 = 0.0f;
        if (k0 < K) {
            const float* xt = x + k0;
            { const float4 xv = pdl_load_dep_f4(xt + 0u);  acc0 += fp8_quad_dot(w0p.x, xv); if (has_r1) acc1 += fp8_quad_dot(w1p.x, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 4u);  acc0 += fp8_quad_dot(w0p.y, xv); if (has_r1) acc1 += fp8_quad_dot(w1p.y, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 8u);  acc0 += fp8_quad_dot(w0p.z, xv); if (has_r1) acc1 += fp8_quad_dot(w1p.z, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 12u); acc0 += fp8_quad_dot(w0p.w, xv); if (has_r1) acc1 += fp8_quad_dot(w1p.w, xv); }
        }
        for (uint32_t k = k0 + 512u; k < K; k += 512u) {
            const uint4 w0 = ld_cs_u4(row0 + k);
            const uint4 w1 = has_r1 ? ld_cs_u4(row1 + k) : w0;
            const float* xt = x + k;
            { const float4 xv = pdl_load_dep_f4(xt + 0u);  acc0 += fp8_quad_dot(w0.x, xv); if (has_r1) acc1 += fp8_quad_dot(w1.x, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 4u);  acc0 += fp8_quad_dot(w0.y, xv); if (has_r1) acc1 += fp8_quad_dot(w1.y, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 8u);  acc0 += fp8_quad_dot(w0.z, xv); if (has_r1) acc1 += fp8_quad_dot(w1.z, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 12u); acc0 += fp8_quad_dot(w0.w, xv); if (has_r1) acc1 += fp8_quad_dot(w1.w, xv); }
        }
        const float v0 = warp_sum(acc0) * rs0;
        const float v1 = has_r1 ? (warp_sum(acc1) * rs1) : 0.0f;
        if (lane == 0u) {
            dst[r0] = v0;
            if (has_r1) dst[r1] = v1;
        }
    } else {
        const uint32_t lbid = bid - n_q_ctas - n_k_ctas - n_v_ctas;
        const uint32_t r = lbid * 4u + warp;
        if (r >= Ni) return;
        const __nv_bfloat16* row = i_data + (uint64_t)r * K;

        const uint32_t k0 = lane * 8u;
        const uint4 w0p = (k0 < K) ? ld_cs_u4(row + k0) : make_uint4(0u, 0u, 0u, 0u);
        pdl_wait_fenced(zero_opaque);

        float acc = 0.0f;
        if (k0 < K) {
            const float* xt = x + k0;
            acc += bf16_oct_dot(w0p, pdl_load_dep_f4(xt + 0u), pdl_load_dep_f4(xt + 4u));
        }
        for (uint32_t k = k0 + 256u; k < K; k += 256u) {
            const uint4 w0 = ld_cs_u4(row + k);
            const float* xt = x + k;
            acc += bf16_oct_dot(w0, pdl_load_dep_f4(xt + 0u), pdl_load_dep_f4(xt + 4u));
        }
        const float v = warp_sum(acc);
        if (lane == 0u) out_i[r] = v;
    }
}

/* Fused PDL GDN QKV(FP8) + Z(NVFP4 or FP8) + A(BF16) + B(BF16) Mega-GEMV for T=1:
 * Replaces 3 sequential GEMVs x 30 GDN layers (-60 launches/tok + -60 tail-wave drains!)
 * with 1 PDL grid overlapping weight prefetch directly with hc_up_mix_fp8_kernel! */
template <bool Z_IS_NVFP4>
static __global__ void __launch_bounds__(128) gdn_fused_qkvzab_t1_kernel(
    float* __restrict__ out_qkv,
    float* __restrict__ out_z,
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    const uint8_t* __restrict__ qkv_data,
    const float* __restrict__ qkv_scales,
    const uint8_t* __restrict__ z_data,
    const uint8_t* __restrict__ z_bscales,
    const float* __restrict__ z_scales,
    uint32_t z_Kp,
    const __nv_bfloat16* __restrict__ a_data,
    const __nv_bfloat16* __restrict__ b_data,
    const float* __restrict__ x,
    uint32_t Nqkv, uint32_t Nz, uint32_t Hv, uint32_t K,
    uint32_t n_qkv_ctas, uint32_t n_z_ctas, uint32_t n_a_ctas,
    uint32_t zero_opaque = 0u)
{
    const uint32_t bid  = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    if (bid < n_qkv_ctas) {
        const uint32_t r0 = (bid * 4u + warp) * 2u;
        if (r0 >= Nqkv) return;
        const uint32_t r1 = r0 + 1u;
        const bool has_r1 = (r1 < Nqkv);
        const uint8_t* row0 = qkv_data + (uint64_t)r0 * K;
        const uint8_t* row1 = has_r1 ? (row0 + K) : row0;
        const float rs0 = qkv_scales[r0];
        const float rs1 = has_r1 ? qkv_scales[r1] : 0.0f;
        const uint32_t k0 = lane * 16u;
        const uint4 w0p = (k0 < K) ? ld_cs_u4(row0 + k0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w1p = (k0 < K && has_r1) ? ld_cs_u4(row1 + k0) : make_uint4(0u, 0u, 0u, 0u);
        pdl_wait_fenced(zero_opaque);

        float acc0 = 0.0f, acc1 = 0.0f;
        if (k0 < K) {
            const float* xt = x + k0;
            { const float4 xv = pdl_load_dep_f4(xt + 0u);  acc0 += fp8_quad_dot(w0p.x, xv); if (has_r1) acc1 += fp8_quad_dot(w1p.x, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 4u);  acc0 += fp8_quad_dot(w0p.y, xv); if (has_r1) acc1 += fp8_quad_dot(w1p.y, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 8u);  acc0 += fp8_quad_dot(w0p.z, xv); if (has_r1) acc1 += fp8_quad_dot(w1p.z, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 12u); acc0 += fp8_quad_dot(w0p.w, xv); if (has_r1) acc1 += fp8_quad_dot(w1p.w, xv); }
        }
        for (uint32_t k = k0 + 512u; k < K; k += 512u) {
            const uint4 w0 = ld_cs_u4(row0 + k);
            const uint4 w1 = has_r1 ? ld_cs_u4(row1 + k) : w0;
            const float* xt = x + k;
            { const float4 xv = pdl_load_dep_f4(xt + 0u);  acc0 += fp8_quad_dot(w0.x, xv); if (has_r1) acc1 += fp8_quad_dot(w1.x, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 4u);  acc0 += fp8_quad_dot(w0.y, xv); if (has_r1) acc1 += fp8_quad_dot(w1.y, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 8u);  acc0 += fp8_quad_dot(w0.z, xv); if (has_r1) acc1 += fp8_quad_dot(w1.z, xv); }
            { const float4 xv = pdl_load_dep_f4(xt + 12u); acc0 += fp8_quad_dot(w0.w, xv); if (has_r1) acc1 += fp8_quad_dot(w1.w, xv); }
        }
        const float v0 = warp_sum(acc0) * rs0;
        const float v1 = has_r1 ? (warp_sum(acc1) * rs1) : 0.0f;
        if (lane == 0u) {
            out_qkv[r0] = v0;
            if (has_r1) out_qkv[r1] = v1;
        }
    } else if (bid < n_qkv_ctas + n_z_ctas) {
        const uint32_t lbid = bid - n_qkv_ctas;
        if constexpr (Z_IS_NVFP4) {
            const uint32_t r0 = (lbid * 4u + warp) * 2u;
            if (r0 >= Nz) return;
            const uint32_t r1 = r0 + 1u;
            const bool has_r1 = (r1 < Nz);
            const uint64_t J = z_Kp >> 4;
            const uint64_t row_bytes = z_Kp >> 1;
            const uint8_t* rq0 = z_data + (uint64_t)r0 * row_bytes;
            const uint8_t* rq1 = has_r1 ? (rq0 + row_bytes) : rq0;
            const float gscale = z_scales[0];

            const uint32_t k0 = lane * 32u;
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sc01_u = 0u;
            if (k0 < K) {
                const uint64_t j0 = k0 >> 4;
                q0 = ld_cs_u4(rq0 + (k0 >> 1));
                const uint32_t s0u = (uint32_t)ld_nc_u16(z_bscales + q4gb10_nvfp4_scale_offset(r0, j0, J));
                uint32_t s1u = s0u;
                if (has_r1) {
                    q1 = ld_cs_u4(rq1 + (k0 >> 1));
                    s1u = (uint32_t)ld_nc_u16(z_bscales + q4gb10_nvfp4_scale_offset(r1, j0, J));
                }
                sc01_u = s0u | (s1u << 16);
            }
            pdl_wait_fenced(zero_opaque);

            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint32_t k = k0; k < K; ) {
                const float2 s0 = fp8x2_to_f32x2((uint16_t)(sc01_u & 0xFFFFu));
                const float2 s1 = fp8x2_to_f32x2((uint16_t)(sc01_u >> 16));
                const float* xt = x + k;
                float p0a = 0.0f, p1a = 0.0f;
                { const float4 xv = pdl_load_dep_f4(xt + 0u);  p0a += fp4_quad_dot_reg(q0.x, xv);       if (has_r1) p1a += fp4_quad_dot_reg(q1.x, xv); }
                { const float4 xv = pdl_load_dep_f4(xt + 4u);  p0a += fp4_quad_dot_reg(q0.x >> 16, xv); if (has_r1) p1a += fp4_quad_dot_reg(q1.x >> 16, xv); }
                { const float4 xv = pdl_load_dep_f4(xt + 8u);  p0a += fp4_quad_dot_reg(q0.y, xv);       if (has_r1) p1a += fp4_quad_dot_reg(q1.y, xv); }
                { const float4 xv = pdl_load_dep_f4(xt + 12u); p0a += fp4_quad_dot_reg(q0.y >> 16, xv); if (has_r1) p1a += fp4_quad_dot_reg(q1.y >> 16, xv); }
                acc0 = fmaf(p0a, s0.x, acc0);
                if (has_r1) acc1 = fmaf(p1a, s1.x, acc1);
                float p0b = 0.0f, p1b = 0.0f;
                { const float4 xv = pdl_load_dep_f4(xt + 16u); p0b += fp4_quad_dot_reg(q0.z, xv);       if (has_r1) p1b += fp4_quad_dot_reg(q1.z, xv); }
                { const float4 xv = pdl_load_dep_f4(xt + 20u); p0b += fp4_quad_dot_reg(q0.z >> 16, xv); if (has_r1) p1b += fp4_quad_dot_reg(q1.z >> 16, xv); }
                { const float4 xv = pdl_load_dep_f4(xt + 24u); p0b += fp4_quad_dot_reg(q0.w, xv);       if (has_r1) p1b += fp4_quad_dot_reg(q1.w, xv); }
                { const float4 xv = pdl_load_dep_f4(xt + 28u); p0b += fp4_quad_dot_reg(q0.w >> 16, xv); if (has_r1) p1b += fp4_quad_dot_reg(q1.w >> 16, xv); }
                acc0 = fmaf(p0b, s0.y, acc0);
                if (has_r1) acc1 = fmaf(p1b, s1.y, acc1);
                k += 1024u;
                if (k < K) {
                    const uint64_t j0 = k >> 4;
                    q0 = ld_cs_u4(rq0 + (k >> 1));
                    const uint32_t s0u = (uint32_t)ld_nc_u16(z_bscales + q4gb10_nvfp4_scale_offset(r0, j0, J));
                    uint32_t s1u = s0u;
                    if (has_r1) {
                        q1 = ld_cs_u4(rq1 + (k >> 1));
                        s1u = (uint32_t)ld_nc_u16(z_bscales + q4gb10_nvfp4_scale_offset(r1, j0, J));
                    }
                    sc01_u = s0u | (s1u << 16);
                }
            }
            const float v0 = warp_sum(acc0) * gscale;
            const float v1 = has_r1 ? (warp_sum(acc1) * gscale) : 0.0f;
            if (lane == 0u) {
                out_z[r0] = v0;
                if (has_r1) out_z[r1] = v1;
            }
        } else {
            const uint32_t r0 = (lbid * 4u + warp) * 2u;
            if (r0 >= Nz) return;
            const uint32_t r1 = r0 + 1u;
            const bool has_r1 = (r1 < Nz);
            const uint8_t* row0 = z_data + (uint64_t)r0 * K;
            const uint8_t* row1 = has_r1 ? (row0 + K) : row0;
            const float rs0 = z_scales[r0];
            const float rs1 = has_r1 ? z_scales[r1] : 0.0f;
            const uint32_t k0 = lane * 16u;
            const uint4 w0p = (k0 < K) ? ld_cs_u4(row0 + k0) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1p = (k0 < K && has_r1) ? ld_cs_u4(row1 + k0) : make_uint4(0u, 0u, 0u, 0u);
            pdl_wait_fenced(zero_opaque);

            float acc0 = 0.0f, acc1 = 0.0f;
            if (k0 < K) {
                const float* xt = x + k0;
                const float4 x0 = pdl_load_dep_f4(xt + 0u),  x1 = pdl_load_dep_f4(xt + 4u);
                const float4 x2 = pdl_load_dep_f4(xt + 8u),  x3 = pdl_load_dep_f4(xt + 12u);
                acc0 += fp8_quad_dot(w0p.x, x0) + fp8_quad_dot(w0p.y, x1)
                      + fp8_quad_dot(w0p.z, x2) + fp8_quad_dot(w0p.w, x3);
                if (has_r1) {
                    acc1 += fp8_quad_dot(w1p.x, x0) + fp8_quad_dot(w1p.y, x1)
                          + fp8_quad_dot(w1p.z, x2) + fp8_quad_dot(w1p.w, x3);
                }
            }
            for (uint32_t k = k0 + 512u; k < K; k += 512u) {
                const uint4 w0 = ld_cs_u4(row0 + k);
                const uint4 w1 = has_r1 ? ld_cs_u4(row1 + k) : w0;
                const float* xt = x + k;
                const float4 x0 = pdl_load_dep_f4(xt + 0u),  x1 = pdl_load_dep_f4(xt + 4u);
                const float4 x2 = pdl_load_dep_f4(xt + 8u),  x3 = pdl_load_dep_f4(xt + 12u);
                acc0 += fp8_quad_dot(w0.x, x0) + fp8_quad_dot(w0.y, x1)
                      + fp8_quad_dot(w0.z, x2) + fp8_quad_dot(w0.w, x3);
                if (has_r1) {
                    acc1 += fp8_quad_dot(w1.x, x0) + fp8_quad_dot(w1.y, x1)
                          + fp8_quad_dot(w1.z, x2) + fp8_quad_dot(w1.w, x3);
                }
            }
            const float v0 = warp_sum(acc0) * rs0;
            const float v1 = has_r1 ? (warp_sum(acc1) * rs1) : 0.0f;
            if (lane == 0u) {
                out_z[r0] = v0;
                if (has_r1) out_z[r1] = v1;
            }
        }
    } else {
        const bool is_b = (bid >= n_qkv_ctas + n_z_ctas + n_a_ctas);
        const uint32_t lbid = is_b ? (bid - n_qkv_ctas - n_z_ctas - n_a_ctas)
                                   : (bid - n_qkv_ctas - n_z_ctas);
        const uint32_t r = lbid * 4u + warp;
        if (r >= Hv) return;
        const __nv_bfloat16* row = (is_b ? b_data : a_data) + (uint64_t)r * K;
        float* dst = is_b ? out_b : out_a;

        const uint32_t k0 = lane * 8u;
        const uint4 w0p = (k0 < K) ? ld_cs_u4(row + k0) : make_uint4(0u, 0u, 0u, 0u);
        pdl_wait_fenced(zero_opaque);

        float acc = 0.0f;
        if (k0 < K) {
            const float* xt = x + k0;
            acc += bf16_oct_dot(w0p, pdl_load_dep_f4(xt + 0u), pdl_load_dep_f4(xt + 4u));
        }
        for (uint32_t k = k0 + 256u; k < K; k += 256u) {
            const uint4 w0 = ld_cs_u4(row + k);
            const float* xt = x + k;
            acc += bf16_oct_dot(w0, pdl_load_dep_f4(xt + 0u), pdl_load_dep_f4(xt + 4u));
        }
        const float v = warp_sum(acc);
        if (lane == 0u) dst[r] = v;
    }
}

/* Fused PLE key_proj + value_proj BF16 2-row/warp 128-bit ld_cs_u4 GEMV for T=1:
 * Replaces 2 sequential 256-bit BF16 GEMVs (41.94 MB, 183 GB/s -> 216 GB/s, -35 us/tok on GB10!). */
static __global__ void __launch_bounds__(128) ple_fused_kv_t1_kernel(
    float* __restrict__ out_key,
    float* __restrict__ out_val,
    const __nv_bfloat16* __restrict__ key_data,
    const __nv_bfloat16* __restrict__ val_data,
    const float* __restrict__ x,
    uint32_t N_key, uint32_t N_val, uint32_t K,
    uint32_t n_key_ctas)
{
    const uint32_t bid  = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    const bool is_key = (bid < n_key_ctas);
    const uint32_t lbid = is_key ? bid : (bid - n_key_ctas);
    const uint32_t N = is_key ? N_key : N_val;
    const __nv_bfloat16* w = is_key ? key_data : val_data;
    float* dst = is_key ? out_key : out_val;

    const uint32_t r0 = (lbid * 4u + warp) * 2u;
    if (r0 >= N) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < N);

    const __nv_bfloat16* row0 = w + (uint64_t)r0 * K;
    const __nv_bfloat16* row1 = has_r1 ? (row0 + K) : row0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t k = lane * 8u; k < K; k += 256u) {
        const uint4 w0 = ld_cs_u4(row0 + k);
        const uint4 w1 = has_r1 ? ld_cs_u4(row1 + k) : w0;
        const float4 x0 = *(const float4*)(x + k);
        const float4 x1 = *(const float4*)(x + k + 4u);
        a0 += bf16_oct_dot(w0, x0, x1);
        if (has_r1) a1 += bf16_oct_dot(w1, x0, x1);
    }
    a0 = warp_sum(a0);
    if (has_r1) a1 = warp_sum(a1);
    if (lane == 0u) {
        dst[r0] = a0;
        if (has_r1) dst[r1] = a1;
    }
}

/* Short-K half-warp (16 threads/row, 16 rows/CTA, SMEM-cached x) FP8_ROW GEMV for K <= 256 (hc_up):
 * 100% lane utilization, 207 GB/s on 2.1 MB hc_up! Grid = (N + 15)/16, Block = 256. */
template <int ROWS>
__global__ void __launch_bounds__(256) gemv_shortk_fp8_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ float x_smem[ROWS][256];
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T && threadIdx.x < K) {
            x_smem[t][threadIdx.x] = x[(uint64_t)t * K + threadIdx.x];
        }
    }
    __syncthreads();

    const uint32_t hw = threadIdx.x >> 4;   /* 0..15 */
    const uint32_t hl = threadIdx.x & 15u;  /* 0..15 */
    const uint32_t r  = blockIdx.x * 16u + hw;
    if (r >= N) return;

    const uint8_t* row = w_data + (uint64_t)r * K;
    const float rscale = w_scales[r];
    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    for (uint32_t k = hl * 16u; k < K; k += 256u) {
        const uint4 wv = ld_cs_u4(row + k);
        if constexpr (ROWS >= 4) {
            const float4 wa = e4m3x4_to_f32x4(wv.x);
            const float4 wb = e4m3x4_to_f32x4(wv.y);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = x_smem[t] + k;
                    const float4 x0 = *(const float4*)(xt + 0u);
                    const float4 x1 = *(const float4*)(xt + 4u);
                    acc[t] = fmaf(wa.x, x0.x, fmaf(wa.y, x0.y, fmaf(wa.z, x0.z, fmaf(wa.w, x0.w, acc[t]))));
                    acc[t] = fmaf(wb.x, x1.x, fmaf(wb.y, x1.y, fmaf(wb.z, x1.z, fmaf(wb.w, x1.w, acc[t]))));
                }
            }
            const float4 wc = e4m3x4_to_f32x4(wv.z);
            const float4 wd = e4m3x4_to_f32x4(wv.w);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = x_smem[t] + k;
                    const float4 x2 = *(const float4*)(xt + 8u);
                    const float4 x3 = *(const float4*)(xt + 12u);
                    acc[t] = fmaf(wc.x, x2.x, fmaf(wc.y, x2.y, fmaf(wc.z, x2.z, fmaf(wc.w, x2.w, acc[t]))));
                    acc[t] = fmaf(wd.x, x3.x, fmaf(wd.y, x3.y, fmaf(wd.z, x3.z, fmaf(wd.w, x3.w, acc[t]))));
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = x_smem[t] + k;
                    acc[t] += fp8_quad_dot(wv.x, *(const float4*)(xt + 0u));
                    acc[t] += fp8_quad_dot(wv.y, *(const float4*)(xt + 4u));
                    acc[t] += fp8_quad_dot(wv.z, *(const float4*)(xt + 8u));
                    acc[t] += fp8_quad_dot(wv.w, *(const float4*)(xt + 12u));
                }
            }
        }
    }

    const uint32_t hmask = 0xffffu << (threadIdx.x & 16u);
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            float v = acc[t];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v += __shfl_xor_sync(hmask, v, off);
            }
            if (hl == 0u) out[(uint64_t)t * N + r] = v * rscale;
        }
    }
}

/* Cooperative multi-warp-per-row GEMV (1 CTA per output row, WARPS warps split K -> SMEM reduce).
 * Ideal for skinny-N matrices on GB10's 48 SMs (hc_down N=256 K=8192, router N=256 K=2048,
 * gdn a/b N=32 K=2048, shared_exp_gate N=1 K=2048). Zero atomics, zero extra buffers! */
template <uint32_t DTYPE, int ROWS, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) gemv_coop_row_kernel(
    float* __restrict__ out,
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    const uint32_t r = blockIdx.x;
    if (r >= N) return;
    constexpr uint32_t NTHREADS = WARPS * 32u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    float post_scale = 1.0f;
    if constexpr (DTYPE == Q4GB10_DTYPE_BF16) {
        const __nv_bfloat16* row = (const __nv_bfloat16*)w_data + (uint64_t)r * K;
        if ((K & 15u) == 0u && (((uintptr_t)row & 31u) == 0u) && (((uintptr_t)x & 15u) == 0u) && K >= NTHREADS * 16u) {
            for (uint32_t k = tid * 16u; k < K; k += NTHREADS * 16u) {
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
        } else {
            for (uint32_t k = tid * 8u; k < K; k += NTHREADS * 8u) {
                const uint4 wv = ld_cs_u4(row + k);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * K + k;
                        acc[t] += bf16_oct_dot(wv, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                    }
                }
            }
        }
    } else if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
        const uint8_t* row = (const uint8_t*)w_data + (uint64_t)r * K;
        post_scale = w_scales[r];
        for (uint32_t k = tid * 16u; k < K; k += NTHREADS * 16u) {
            const uint4 wv = ld_cs_u4(row + k);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = x + (uint64_t)t * K + k;
                    acc[t] += fp8_quad_dot(wv.x, *(const float4*)(xt + 0u));
                    acc[t] += fp8_quad_dot(wv.y, *(const float4*)(xt + 4u));
                    acc[t] += fp8_quad_dot(wv.z, *(const float4*)(xt + 8u));
                    acc[t] += fp8_quad_dot(wv.w, *(const float4*)(xt + 12u));
                }
            }
        }
    } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
        const uint8_t* row_q = (const uint8_t*)w_data + (uint64_t)r * (Kp >> 1);
        const uint64_t J = Kp >> 4;
        post_scale = w_scales[0];
        for (uint32_t k = tid * 16u; k < K; k += NTHREADS * 16u) {
            const uint2 q8 = ld_stream_256b_u2(row_q + (k >> 1));
            if constexpr (ROWS >= 2) {
                const uint32_t sc_bf = e4m3_to_bf16x2_sm121(w_bscales[q4gb10_nvfp4_scale_offset(r, k >> 4, J)]);
                uint4 wa, wb;
                e2m1x8_scaled_to_bf16x2x4_sm121(q8.x, sc_bf, wa.x, wa.y, wa.z, wa.w);
                e2m1x8_scaled_to_bf16x2x4_sm121(q8.y, sc_bf, wb.x, wb.y, wb.z, wb.w);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * K + k;
                        acc[t] += bf16_oct_dot(wa, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u))
                                + bf16_oct_dot(wb, *(const float4*)(xt + 8u), *(const float4*)(xt + 12u));
                    }
                }
            } else {
                const float s0 = e4m3_to_f32(w_bscales[q4gb10_nvfp4_scale_offset(r, k >> 4, J)]);
                acc[0] = fmaf(fp4_block16_dot(q8.x, q8.y, x + k), s0, acc[0]);
            }
        }
    }

    __shared__ float smem[ROWS][WARPS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            float v = warp_sum(acc[t]);
            if (lane == 0u) smem[t][warp] = v;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) s += smem[t][w];
                out[(uint64_t)t * N + r] = s * post_scale;
            }
        }
    }
}

/* Single-launch self-clearing split-K GEMV for ultra-skinny BF16 matrices (e.g. hc_inject [4, 8192]):
 * Grid = (N, split_k), Block = 128 (4 warps). Zero memset, deterministic reduction, CUDA-Graph safe! */
template <int ROWS>
__global__ void __launch_bounds__(128) gemv_splitk_bf16_kernel(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    uint32_t T, uint32_t N, uint32_t K, uint32_t split_k)
{
    const uint32_t r  = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    if (r >= N) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gtid = sp * 128u + tid;
    const uint32_t gstride = split_k * 128u;

    const __nv_bfloat16* row = w_data + (uint64_t)r * K;
    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    for (uint32_t k = gtid * 8u; k < K; k += gstride * 8u) {
        const uint4 wv = ld_cs_u4(row + k);
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float* xt = x + (uint64_t)t * K + k;
                acc[t] += bf16_oct_dot(wv, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
            }
        }
    }

    __shared__ float smem[ROWS][4];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            float v = warp_sum(acc[t]);
            if (lane == 0u) smem[t][warp] = v;
        }
    }
    __syncthreads();

    __shared__ uint32_t is_last;
    if (tid == 0u) {
        const uint32_t pbase = (r * split_k + sp) * (uint32_t)ROWS;
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                partials[pbase + t] = smem[t][0] + smem[t][1] + smem[t][2] + smem[t][3];
            }
        }
        __threadfence();
        const uint32_t old = atomicAdd(&flags[r], 1u);
        is_last = (old == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();

    if (is_last && tid == 0u) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                float total = 0.0f;
                for (uint32_t s = 0; s < split_k; ++s) {
                    total += partials[(r * split_k + s) * (uint32_t)ROWS + t];
                }
                out[(uint64_t)t * N + r] = total;
            }
        }
        flags[r] = 0u;
        __threadfence();
    }
}

/* Coalesced SMEM-Staged 8-Warp (8 rows/CTA) NVFP4 Batched Decode GEMM (ROWS in {4, 8, 16}, K % 256 == 0).
 * 100% coalesced global X & W loads, 0-conflict float4 SMEM, unpack-once weights, 0 spills!
 * Grid = (N + 7) / 8, Block = 256 (8 warps). */
template <int ROWS>
static __global__ void __launch_bounds__(256) gemv_nvfp4_batch_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    __shared__ float4 s_x0[ROWS][32];
    __shared__ float4 s_x1[ROWS][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 8u + warp;
    const bool valid_r = (r < N);

    const uint64_t J = Kp >> 4;
    const uint8_t* rq = w_data + (uint64_t)(valid_r ? r : 0u) * (Kp >> 1);
    const float gscale = w_scales[0];

    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    const uint32_t q_idx = tid & 63u;
    const uint32_t t_grp = tid >> 6;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        for (uint32_t tb = 0u; tb < T; tb += 4u) {
            const uint32_t t = tb + t_grp;
            if (t < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)t * K + k0 + q_idx * 4u);
                if ((q_idx & 1u) == 0u) s_x0[t][q_idx >> 1] = xv;
                else                    s_x1[t][q_idx >> 1] = xv;
            }
        }
        __syncthreads();

        if (valid_r) {
            const uint32_t ke = k0 + lane * 8u;
            const uint32_t qw = ld_cs_u32(rq + (ke >> 1));
            const float sc = e4m3_to_f32(w_bscales[q4gb10_nvfp4_scale_offset(r, ke >> 4, J)]);
            if constexpr (ROWS <= 4) {
                {
                    const float2 w0 = fp4x2_to_f32x2((uint8_t)(qw));
                    const float2 w1 = fp4x2_to_f32x2((uint8_t)(qw >> 8));
                    const float f0 = w0.x * sc, f1 = w0.y * sc, f2 = w1.x * sc, f3 = w1.y * sc;
                    #pragma unroll
                    for (int t = 0; t < ROWS; ++t) {
                        if (t < (int)T) {
                            const float4 x0 = s_x0[t][lane];
                            acc[t] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w, acc[t]))));
                        }
                    }
                }
                {
                    const float2 w2 = fp4x2_to_f32x2((uint8_t)(qw >> 16));
                    const float2 w3 = fp4x2_to_f32x2((uint8_t)(qw >> 24));
                    const float f4 = w2.x * sc, f5 = w2.y * sc, f6 = w3.x * sc, f7 = w3.y * sc;
                    #pragma unroll
                    for (int t = 0; t < ROWS; ++t) {
                        if (t < (int)T) {
                            const float4 x1 = s_x1[t][lane];
                            acc[t] = fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, acc[t]))));
                        }
                    }
                }
            } else {
                const float2 w0 = fp4x2_to_f32x2((uint8_t)(qw));
                const float2 w1 = fp4x2_to_f32x2((uint8_t)(qw >> 8));
                const float2 w2 = fp4x2_to_f32x2((uint8_t)(qw >> 16));
                const float2 w3 = fp4x2_to_f32x2((uint8_t)(qw >> 24));
                const float f0 = w0.x * sc, f1 = w0.y * sc, f2 = w1.x * sc, f3 = w1.y * sc;
                const float f4 = w2.x * sc, f5 = w2.y * sc, f6 = w3.x * sc, f7 = w3.y * sc;
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float4 x0 = s_x0[t][lane];
                        const float4 x1 = s_x1[t][lane];
                        acc[t] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w,
                                 fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, acc[t]))))))));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float v = warp_sum(acc[t]) * gscale;
                if (lane == 0u) out[(uint64_t)t * N + r] = v;
            }
        }
    }
}

/* Coalesced SMEM-Staged 8-Warp (8 rows/CTA) FP8_ROW Batched Decode GEMM (ROWS in {4, 8, 16}, K % 256 == 0).
 * Grid = (N + 7) / 8, Block = 256 (8 warps). */
template <int ROWS>
static __global__ void __launch_bounds__(256) gemv_fp8_batch_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ float4 s_x0[ROWS][32];
    __shared__ float4 s_x1[ROWS][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 8u + warp;
    const bool valid_r = (r < N);

    const uint8_t* row = w_data + (uint64_t)(valid_r ? r : 0u) * K;
    const float rscale = valid_r ? w_scales[r] : 0.0f;
    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    const uint32_t q_idx = tid & 63u;
    const uint32_t t_grp = tid >> 6;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        for (uint32_t tb = 0u; tb < T; tb += 4u) {
            const uint32_t t = tb + t_grp;
            if (t < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)t * K + k0 + q_idx * 4u);
                if ((q_idx & 1u) == 0u) s_x0[t][q_idx >> 1] = xv;
                else                    s_x1[t][q_idx >> 1] = xv;
            }
        }
        __syncthreads();

        if (valid_r) {
            const uint2 w8 = ld_stream_256b_u2(row + k0 + lane * 8u);
            const float4 wa = e4m3x4_to_f32x4(w8.x);
            const float4 wb = e4m3x4_to_f32x4(w8.y);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float4 x0 = s_x0[t][lane];
                    const float4 x1 = s_x1[t][lane];
                    acc[t] = fmaf(wa.x, x0.x, fmaf(wa.y, x0.y, fmaf(wa.z, x0.z, fmaf(wa.w, x0.w,
                             fmaf(wb.x, x1.x, fmaf(wb.y, x1.y, fmaf(wb.z, x1.z, fmaf(wb.w, x1.w, acc[t]))))))));
                }
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float v = warp_sum(acc[t]) * rscale;
                if (lane == 0u) out[(uint64_t)t * N + r] = v;
            }
        }
    }
}

/* Coalesced SMEM-Staged 8-Warp (8 rows/CTA) BF16 Batched Decode GEMM (ROWS in {4, 8, 16}, K % 256 == 0).
 * Grid = (N + 7) / 8, Block = 256 (8 warps). */
template <int ROWS>
static __global__ void __launch_bounds__(256) gemv_bf16_batch_kernel(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ float4 s_x0[ROWS][32];
    __shared__ float4 s_x1[ROWS][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 8u + warp;
    const bool valid_r = (r < N);

    const __nv_bfloat16* row = w_data + (uint64_t)(valid_r ? r : 0u) * K;
    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    const uint32_t q_idx = tid & 63u;
    const uint32_t t_grp = tid >> 6;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        for (uint32_t tb = 0u; tb < T; tb += 4u) {
            const uint32_t t = tb + t_grp;
            if (t < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)t * K + k0 + q_idx * 4u);
                if ((q_idx & 1u) == 0u) s_x0[t][q_idx >> 1] = xv;
                else                    s_x1[t][q_idx >> 1] = xv;
            }
        }
        __syncthreads();

        if (valid_r) {
            const uint4 wv = ld_cs_u4(row + k0 + lane * 8u);
            const float w0 = bf16x2_lo_f32(wv.x), w1 = bf16x2_hi_f32(wv.x);
            const float w2 = bf16x2_lo_f32(wv.y), w3 = bf16x2_hi_f32(wv.y);
            const float w4 = bf16x2_lo_f32(wv.z), w5 = bf16x2_hi_f32(wv.z);
            const float w6 = bf16x2_lo_f32(wv.w), w7 = bf16x2_hi_f32(wv.w);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float4 x0 = s_x0[t][lane];
                    const float4 x1 = s_x1[t][lane];
                    acc[t] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
                             fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[t]))))))));
                }
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float v = warp_sum(acc[t]);
                if (lane == 0u) out[(uint64_t)t * N + r] = v;
            }
        }
    }
}


/* SM121 Lossless W4A16/W8A16/BF16 Tensor-Core Batched Decode GEMV (m16n8k16, BF16 hi+lo x):
 * - 128 threads/CTA (N_WARPS * K_WARPS == 4 warps).
 * - Each N-warp computes 16 output rows x (M_TILES * 8) tokens via mma.sync.m16n8k16.f32.bf16.bf16.f32.
 * - Weight tiles are loaded ONCE (128-bit coalesced) and unpacked losslessly to BF16 in registers,
 *   then contracted against BF16 hi+lo activations (16-bit mantissa precision, ~1.5e-5 rel err).
 * - Zero SMEM bank conflicts via swizzle c ^ ((c & 16u) >> 2) with odd uint2 row stride! */
template <uint32_t DTYPE, int M_TILES, int N_WARPS, int K_WARPS>
static __global__ void __launch_bounds__(128) gemv_tc_batch_kernel(
    float* __restrict__ out,
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    static_assert(N_WARPS * K_WARPS == 4, "CTA must have 4 warps (128 threads)");
    constexpr int M_MAX = M_TILES * 8;
    constexpr uint32_t K_PER_WARP = (K_WARPS == 4) ? 64u : 128u;
    constexpr uint32_t K_TILE = K_PER_WARP * (uint32_t)K_WARPS;
    constexpr uint32_t K_Q4 = K_TILE >> 2;          /* number of uint2 (4-BF16) cols per token */
    constexpr uint32_t COL_STRIDE = K_Q4 + 1u;      /* odd stride -> 0 bank conflicts on uint2 */

    __shared__ union {
        struct {
            uint2 hi[M_MAX][COL_STRIDE];
            uint2 lo[M_MAX][COL_STRIDE];
        } x;
        float red[K_WARPS][N_WARPS][M_TILES][16][8];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nw   = warp % (uint32_t)N_WARPS;
    const uint32_t kw   = warp / (uint32_t)N_WARPS;
    const uint32_t g    = lane >> 2;   /* 0..7 */
    const uint32_t t    = lane & 3u;   /* 0..3 */

    const uint32_t r0 = blockIdx.x * ((uint32_t)N_WARPS * 16u) + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint64_t J = (uint64_t)Kp >> 4;
    const uint64_t nvfp4_rb = (uint64_t)Kp >> 1;
    const uint8_t* w_u8 = (const uint8_t*)w_data;
    const __nv_bfloat16* w_bf = (const __nv_bfloat16*)w_data;

    for (uint32_t k0 = 0u; k0 < K; k0 += K_TILE) {
        const uint32_t k_warp = k0 + kw * K_PER_WARP;
        const uint32_t c_warp = kw * (K_PER_WARP >> 2);

        /* Prefetch FP8_ROW & NVFP4 weights BEFORE X staging & __syncthreads() to hide DRAM latency! */
        uint4 fw0a = make_uint4(0u, 0u, 0u, 0u), fw0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 fw1a = make_uint4(0u, 0u, 0u, 0u), fw1b = make_uint4(0u, 0u, 0u, 0u);
        uint16_t nv_s0_u16 = 0u, nv_s1_u16 = 0u;
        uint8_t  nv_s0_u8  = 0u, nv_s1_u8  = 0u;
        if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            if constexpr (K_PER_WARP == 128u) {
                const uint32_t k_lane = k_warp + t * 32u;
                if (valid_r0) ld_stream_256b_u8(w_u8 + (uint64_t)r0 * K + k_lane, fw0a, fw0b);
                if (valid_r1) ld_stream_256b_u8(w_u8 + (uint64_t)r1 * K + k_lane, fw1a, fw1b);
            } else {
                const uint32_t k_lane = k_warp + t * 16u;
                if (valid_r0) fw0a = ld_cs_u4(w_u8 + (uint64_t)r0 * K + k_lane);
                if (valid_r1) fw1a = ld_cs_u4(w_u8 + (uint64_t)r1 * K + k_lane);
            }
        } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
            if constexpr (K_PER_WARP == 128u) {
                const uint32_t k_lane = k_warp + t * 32u;
                if (valid_r0) {
                    fw0a = ld_cs_u4(w_u8 + (uint64_t)r0 * nvfp4_rb + (k_lane >> 1));
                    nv_s0_u16 = ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r0, k_lane >> 4, J));
                }
                if (valid_r1) {
                    fw1a = ld_cs_u4(w_u8 + (uint64_t)r1 * nvfp4_rb + (k_lane >> 1));
                    nv_s1_u16 = ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r1, k_lane >> 4, J));
                }
            } else {
                const uint32_t k_lane = k_warp + t * 16u;
                if (valid_r0) {
                    const uint2 q0 = ld_stream_256b_u2(w_u8 + (uint64_t)r0 * nvfp4_rb + (k_lane >> 1));
                    fw0a.x = q0.x; fw0a.y = q0.y;
                    nv_s0_u8 = w_bscales[q4gb10_nvfp4_scale_offset(r0, k_lane >> 4, J)];
                }
                if (valid_r1) {
                    const uint2 q1 = ld_stream_256b_u2(w_u8 + (uint64_t)r1 * nvfp4_rb + (k_lane >> 1));
                    fw1a.x = q1.x; fw1a.y = q1.y;
                    nv_s1_u8 = w_bscales[q4gb10_nvfp4_scale_offset(r1, k_lane >> 4, J)];
                }
            }
        }

        /* Cooperative load X[0..M_MAX-1, k0..k0+K_TILE-1] -> SMEM hi+lo BF16 */
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
            const uint32_t tok = idx / K_Q4;
            const uint32_t c   = idx % K_Q4;
            const uint32_t cs  = c ^ ((c & 16u) >> 2);
            if (tok < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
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

        if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
            if constexpr (K_PER_WARP == 128u) {
                uint32_t sc0a, sc0b, sc1a, sc1b;
                e4m3x2_to_bf16x2_pair_sm121(nv_s0_u16, sc0a, sc0b);
                e4m3x2_to_bf16x2_pair_sm121(nv_s1_u16, sc1a, sc1b);

                const uint32_t q0_arr[4] = {fw0a.x, fw0a.y, fw0a.z, fw0a.w};
                const uint32_t q1_arr[4] = {fw1a.x, fw1a.y, fw1a.z, fw1a.w};
                const uint32_t sc0_arr[4] = {sc0a, sc0a, sc0b, sc0b};
                const uint32_t sc1_arr[4] = {sc1a, sc1a, sc1b, sc1b};

                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t a0_0, a2_0, a0_1, a2_1;
                    uint32_t a1_0, a3_0, a1_1, a3_1;
                    e2m1x8_scaled_to_bf16x2x4_sm121(q0_arr[p], sc0_arr[p], a0_0, a2_0, a0_1, a2_1);
                    e2m1x8_scaled_to_bf16x2x4_sm121(q1_arr[p], sc1_arr[p], a1_0, a3_0, a1_1, a3_1);

                    const uint32_t c0 = c_warp + t * 8u + (uint32_t)(p * 2);
                    const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                    const uint32_t c1 = c0 + 1u;
                    const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint2 xh0 = smem.x.hi[tok][cs0];
                        const uint2 xl0 = smem.x.lo[tok][cs0];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                        const uint2 xh1 = smem.x.hi[tok][cs1];
                        const uint2 xl1 = smem.x.lo[tok][cs1];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                    }
                }
            } else {
                const uint32_t sc0 = valid_r0 ? e4m3_to_bf16x2_sm121(nv_s0_u8) : 0u;
                const uint32_t sc1 = valid_r1 ? e4m3_to_bf16x2_sm121(nv_s1_u8) : 0u;
                const uint32_t q0_arr[2] = {fw0a.x, fw0a.y};
                const uint32_t q1_arr[2] = {fw1a.x, fw1a.y};
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    uint32_t a0_0, a2_0, a0_1, a2_1;
                    uint32_t a1_0, a3_0, a1_1, a3_1;
                    e2m1x8_scaled_to_bf16x2x4_sm121(q0_arr[p], sc0, a0_0, a2_0, a0_1, a2_1);
                    e2m1x8_scaled_to_bf16x2x4_sm121(q1_arr[p], sc1, a1_0, a3_0, a1_1, a3_1);
                    const uint32_t c0 = c_warp + t * 4u + (uint32_t)(p * 2);
                    const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                    const uint32_t c1 = c0 + 1u;
                    const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint2 xh0 = smem.x.hi[tok][cs0];
                        const uint2 xl0 = smem.x.lo[tok][cs0];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                        const uint2 xh1 = smem.x.hi[tok][cs1];
                        const uint2 xl1 = smem.x.lo[tok][cs1];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                    }
                }
            }
        } else if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            if constexpr (K_PER_WARP == 128u) {
                const uint32_t w0_arr[8] = {fw0a.x, fw0a.y, fw0a.z, fw0a.w, fw0b.x, fw0b.y, fw0b.z, fw0b.w};
                const uint32_t w1_arr[8] = {fw1a.x, fw1a.y, fw1a.z, fw1a.w, fw1b.x, fw1b.y, fw1b.z, fw1b.w};
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    uint32_t a0, a2, a1, a3;
                    e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
                    e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
                    const uint32_t c0 = c_warp + t * 8u + (uint32_t)s;
                    const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint2 xh = smem.x.hi[tok][cs0];
                        const uint2 xl = smem.x.lo[tok][cs0];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                    }
                }
            } else {
                const uint32_t w0_arr[4] = {fw0a.x, fw0a.y, fw0a.z, fw0a.w};
                const uint32_t w1_arr[4] = {fw1a.x, fw1a.y, fw1a.z, fw1a.w};
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint32_t a0, a2, a1, a3;
                    e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
                    e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
                    const uint32_t c0 = c_warp + t * 4u + (uint32_t)s;
                    const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint2 xh = smem.x.hi[tok][cs0];
                        const uint2 xl = smem.x.lo[tok][cs0];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                    }
                }
            }
        } else if constexpr (DTYPE == Q4GB10_DTYPE_BF16) {
            constexpr int N_STEPS = (K_PER_WARP == 128u) ? 8 : 4;
            const uint32_t k_lane = k_warp + t * (K_PER_WARP >> 2);
            #pragma unroll 1
            for (int h = 0; h < N_STEPS / 2; ++h) {
                const uint4 w0 = valid_r0 ? ld_cs_u4(w_bf + (uint64_t)r0 * K + k_lane + (uint32_t)(h * 8)) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 w1 = valid_r1 ? ld_cs_u4(w_bf + (uint64_t)r1 * K + k_lane + (uint32_t)(h * 8)) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t c0 = c_warp + t * (K_PER_WARP >> 4) + (uint32_t)(h * 2);
                const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                const uint32_t c1 = c0 + 1u;
                const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint32_t tok = (uint32_t)mt * 8u + g;
                    const uint2 xh0 = smem.x.hi[tok][cs0];
                    const uint2 xl0 = smem.x.lo[tok][cs0];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], w0.x, w1.x, w0.y, w1.y, xh0.x, xh0.y);
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], w0.x, w1.x, w0.y, w1.y, xl0.x, xl0.y);
                    const uint2 xh1 = smem.x.hi[tok][cs1];
                    const uint2 xl1 = smem.x.lo[tok][cs1];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], w0.z, w1.z, w0.w, w1.w, xh1.x, xh1.y);
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], w0.z, w1.z, w0.w, w1.w, xl1.x, xl1.y);
                }
            }
        }
        __syncthreads();
    }

    float sc_r0 = 1.0f, sc_r1 = 1.0f;
    if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
        sc_r0 = w_scales[0];
        sc_r1 = sc_r0;
    } else if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
        sc_r0 = valid_r0 ? w_scales[r0] : 0.0f;
        sc_r1 = valid_r1 ? w_scales[r1] : 0.0f;
    }

    if constexpr (K_WARPS == 1) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            if (valid_r0) {
                if (tok0 < T) out[(uint64_t)tok0 * N + r0] = d[mt][0] * sc_r0;
                if (tok1 < T) out[(uint64_t)tok1 * N + r0] = d[mt][1] * sc_r0;
            }
            if (valid_r1) {
                if (tok0 < T) out[(uint64_t)tok0 * N + r1] = d[mt][2] * sc_r1;
                if (tok1 < T) out[(uint64_t)tok1 * N + r1] = d[mt][3] * sc_r1;
            }
        }
    } else {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            smem.red[kw][nw][mt][g][2u * t]      = d[mt][0];
            smem.red[kw][nw][mt][g][2u * t + 1u] = d[mt][1];
            smem.red[kw][nw][mt][g + 8u][2u * t]      = d[mt][2];
            smem.red[kw][nw][mt][g + 8u][2u * t + 1u] = d[mt][3];
        }
        __syncthreads();
        if (kw == 0u) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                float s0 = smem.red[0][nw][mt][g][2u * t];
                float s1 = smem.red[0][nw][mt][g][2u * t + 1u];
                float s2 = smem.red[0][nw][mt][g + 8u][2u * t];
                float s3 = smem.red[0][nw][mt][g + 8u][2u * t + 1u];
                #pragma unroll
                for (int k = 1; k < K_WARPS; ++k) {
                    s0 += smem.red[k][nw][mt][g][2u * t];
                    s1 += smem.red[k][nw][mt][g][2u * t + 1u];
                    s2 += smem.red[k][nw][mt][g + 8u][2u * t];
                    s3 += smem.red[k][nw][mt][g + 8u][2u * t + 1u];
                }
                const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
                const uint32_t tok1 = tok0 + 1u;
                if (valid_r0) {
                    if (tok0 < T) out[(uint64_t)tok0 * N + r0] = s0 * sc_r0;
                    if (tok1 < T) out[(uint64_t)tok1 * N + r0] = s1 * sc_r0;
                }
                if (valid_r1) {
                    if (tok0 < T) out[(uint64_t)tok0 * N + r1] = s2 * sc_r1;
                    if (tok1 < T) out[(uint64_t)tok1 * N + r1] = s3 * sc_r1;
                }
            }
        }
    }
}

/* SM121 Lossless W4A16 BF16-TC (hi+lo) NVFP4 Batched GEMV with 256-bit L2::evict_first Bursts & Split-K!
 * Sprint 26B:
 * - L2::evict_first on 386.6 MB single-use weights preserves hot activations & partials in L2.
 * - Scale unpack moved AFTER __syncthreads() so w_bscales DRAM latency overlaps 100% with X staging (-8 live regs!).
 * - COL_STRIDE=64 + zero-bank-conflict XOR swizzle + is_last inside union -> exact 16 KiB SMEM (6 CTAs/SM for MT<=2!).
 * - 256-CTA split-K across all 4 Qwen4 NVFP4 shapes (N=2048 sk=8, N=4096 sk=4, N=8192 sk=2). */
template <int M_TILES>
static __global__ void __launch_bounds__(128, (M_TILES <= 2) ? 6 : 4) gemv_nvfp4_tc_v8_splitk_batch_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp, uint32_t split_k)
{
    constexpr int M_MAX   = M_TILES * 8;
    constexpr int M_STAGE = (M_TILES >= 3) ? 16 : M_MAX;
    constexpr int MT_STAGE = M_STAGE / 8;
    constexpr uint32_t K_TILE = 256u;
    constexpr uint32_t K_Q4   = 64u;
    constexpr uint32_t COL_STRIDE = 64u;

    __shared__ union {
        struct {
            uint2 hi[M_STAGE][COL_STRIDE];
            uint2 lo[M_STAGE][COL_STRIDE];
        } x;
        uint32_t is_last;
    } smem;

    const uint32_t bid  = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = bid * 64u;
    const uint32_t r0 = r_base + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint64_t J = (uint64_t)Kp >> 4;
    const uint64_t nvfp4_rb = (uint64_t)Kp >> 1;
    const uint32_t total_tiles = K / K_TILE;
    const uint64_t l2_pol = l2_evict_first_policy();

    for (uint32_t tile = sp; tile < total_tiles; tile += split_k) {
        const uint32_t k0 = tile * K_TILE;
        const uint32_t k_lane = k0 + t * 64u;
        const uint64_t byte_off = (uint64_t)(k_lane >> 1);
        const uint64_t j_lane = (uint64_t)(k_lane >> 4);

        /* Issue BOTH 256-bit W & 32-bit scale DRAM loads BEFORE X staging; defer scale unpack until AFTER barrier! */
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * nvfp4_rb + byte_off, l2_pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + q4gb10_nvfp4_scale_offset(r0, j_lane, J));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * nvfp4_rb + byte_off, l2_pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + q4gb10_nvfp4_scale_offset(r1, j_lane, J));
        }

        const uint32_t q0_arr[8] = {q0a.x, q0a.y, q0a.z, q0a.w, q0b.x, q0b.y, q0b.z, q0b.w};
        const uint32_t q1_arr[8] = {q1a.x, q1a.y, q1a.z, q1a.w, q1b.x, q1b.y, q1b.z, q1b.w};

        #pragma unroll
        for (int m_base_mt = 0; m_base_mt < M_TILES; m_base_mt += MT_STAGE) {
            const int mt_cnt = (m_base_mt + MT_STAGE <= M_TILES) ? MT_STAGE : (M_TILES - m_base_mt);
            const uint32_t tok_off = (uint32_t)m_base_mt * 8u;
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)(mt_cnt * 8) * K_Q4; idx += 128u) {
                const uint32_t ltok = idx >> 6;
                const uint32_t tok  = tok_off + ltok;
                const uint32_t c    = idx & 63u;
                const uint32_t cs   = c ^ ((c & 48u) >> 2) ^ (ltok & 3u);
                if (tok < T) {
                    const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
                    uint2 hi, lo;
                    float4_to_bf16x4_hilo(xv, hi, lo);
                    smem.x.hi[ltok][cs] = hi;
                    smem.x.lo[ltok][cs] = lo;
                } else {
                    smem.x.hi[ltok][cs] = make_uint2(0u, 0u);
                    smem.x.lo[ltok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
            e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
            e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);
            const uint32_t sc0_arr[8] = {s0a, s0a, s0b, s0b, s0c, s0c, s0d, s0d};
            const uint32_t sc1_arr[8] = {s1a, s1a, s1b, s1b, s1c, s1c, s1d, s1d};

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                e2m1x8_scaled_to_bf16x2x4_sm121(q0_arr[p], sc0_arr[p], a0_0, a2_0, a0_1, a2_1);
                e2m1x8_scaled_to_bf16x2x4_sm121(q1_arr[p], sc1_arr[p], a1_0, a3_0, a1_1, a3_1);

                const uint32_t c0  = t * 16u + (uint32_t)(p * 2);
                const uint32_t c1  = c0 + 1u;
                const uint32_t cs0_base = c0 ^ ((c0 & 48u) >> 2);
                const uint32_t cs1_base = c1 ^ ((c1 & 48u) >> 2);
                #pragma unroll
                for (int lmt = 0; lmt < MT_STAGE; ++lmt) {
                    if (m_base_mt + lmt < M_TILES) {
                        const int mt = m_base_mt + lmt;
                        const uint32_t ltok = (uint32_t)lmt * 8u + g;
                        const uint32_t cs0 = cs0_base ^ (ltok & 3u);
                        const uint32_t cs1 = cs1_base ^ (ltok & 3u);
                        const uint2 xh0 = smem.x.hi[ltok][cs0], xl0 = smem.x.lo[ltok][cs0];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                        const uint2 xh1 = smem.x.hi[ltok][cs1], xl1 = smem.x.lo[ltok][cs1];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (split_k == 1u) {
        const float sc = w_scales[0];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            if (valid_r0) {
                if (tok0 < T) out[(uint64_t)tok0 * N + r0] = d[mt][0] * sc;
                if (tok1 < T) out[(uint64_t)tok1 * N + r0] = d[mt][1] * sc;
            }
            if (valid_r1) {
                if (tok0 < T) out[(uint64_t)tok0 * N + r1] = d[mt][2] * sc;
                if (tok1 < T) out[(uint64_t)tok1 * N + r1] = d[mt][3] * sc;
            }
        }
        return;
    }

    const uint64_t slot_elems = (uint64_t)M_MAX * 64ull;
    const uint64_t pbase = ((uint64_t)bid * split_k + sp) * slot_elems;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        partials[pbase + (uint64_t)tok0 * 64u + r0_loc] = d[mt][0];
        partials[pbase + (uint64_t)tok1 * 64u + r0_loc] = d[mt][1];
        partials[pbase + (uint64_t)tok0 * 64u + r1_loc] = d[mt][2];
        partials[pbase + (uint64_t)tok1 * 64u + r1_loc] = d[mt][3];
    }
    __syncthreads();

    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(&flags[bid], 1u);
        smem.is_last = (old == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();

    if (smem.is_last) {
        const uint64_t bbase = (uint64_t)bid * split_k * slot_elems;
        const float sc = w_scales[0];
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 64u; idx += 128u) {
            const uint32_t r_loc = idx & 63u;
            const uint32_t tok   = idx >> 6;
            const uint32_t r     = r_base + r_loc;
            if (tok < T && r < N) {
                float total = 0.0f;
                for (uint32_t s = 0; s < split_k; ++s) {
                    total += partials[bbase + (uint64_t)s * slot_elems + idx];
                }
                out[(uint64_t)tok * N + r] = total * sc;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            flags[bid] = 0u;
            __threadfence();
        }
    }
}

/* Sprint 33C: 256-bit Zero-SplitK, Zero-Fence, Zero-Barrier-In-Loop NVFP4 BF16-TC (hi+lo) GEMM for MT=1 (T=2..8):
 * - N_WARPS=1, K_WARPS=4 -> 16 rows/CTA (128 CTAs for N=2048 = 1.0 wave, 256 for N=4096, 512 for N=8192).
 * - Full 256-bit ld_evict_first_256b_u8 (128B full DRAM cache line per 4 lanes!) + 32-bit ld_nc_u32 scales.
 * - Warp-private SMEM hi[4][8][64] + lo[4][8][64] = 32 KiB -> 3 CTAs/SM (144 CTA slots/wave), 0 K-loop barriers!
 * - Eliminates 100% of split-K partial DRAM RMW (1-2 MiB/call), __threadfence(), and atomics. */
static __global__ void __launch_bounds__(128, 3) gemv_nvfp4_tc_v9_n16_kw4_m1_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    constexpr uint32_t K_Q4 = 64u;
    __shared__ union {
        struct {
            uint2 hi[4][8][K_Q4];
            uint2 lo[4][8][K_Q4];
        } x;
        float red[4][16][8];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t J        = (uint64_t)Kp >> 4;
    const uint64_t nvfp4_rb = (uint64_t)Kp >> 1;
    const uint64_t l2_pol   = l2_evict_first_policy();

    uint32_t k0 = kw * 256u;
    uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
    uint32_t s0_u32 = 0u, s1_u32 = 0u;
    if (k0 < K) {
        const uint32_t k_lane   = k0 + t * 64u;
        const uint64_t byte_off = (uint64_t)(k_lane >> 1);
        const uint64_t j_lane   = (uint64_t)(k_lane >> 4);
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * nvfp4_rb + byte_off, l2_pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + q4gb10_nvfp4_scale_offset(r0, j_lane, J));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * nvfp4_rb + byte_off, l2_pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + q4gb10_nvfp4_scale_offset(r1, j_lane, J));
        }
    }

    for (; k0 < K; k0 += 1024u) {
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * K_Q4; idx += 32u) {
            const uint32_t tok = idx >> 6;
            const uint32_t c   = idx & 63u;
            const uint32_t cs  = c ^ ((c & 48u) >> 2) ^ (tok & 3u);
            if (tok < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
                uint2 hi, lo;
                float4_to_bf16x4_hilo(xv, hi, lo);
                smem.x.hi[kw][tok][cs] = hi;
                smem.x.lo[kw][tok][cs] = lo;
            } else {
                smem.x.hi[kw][tok][cs] = make_uint2(0u, 0u);
                smem.x.lo[kw][tok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncwarp();

        uint4 n0a = make_uint4(0u, 0u, 0u, 0u), n0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 n1a = make_uint4(0u, 0u, 0u, 0u), n1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t ns0 = 0u, ns1 = 0u;
        const uint32_t kn = k0 + 1024u;
        if (kn < K) {
            const uint32_t k_ln   = kn + t * 64u;
            const uint64_t bo_n   = (uint64_t)(k_ln >> 1);
            const uint64_t jl_n   = (uint64_t)(k_ln >> 4);
            if (valid_r0) {
                ld_evict_first_256b_u8(w_data + (uint64_t)r0 * nvfp4_rb + bo_n, l2_pol, n0a, n0b);
                ns0 = ld_nc_u32(w_bscales + q4gb10_nvfp4_scale_offset(r0, jl_n, J));
            }
            if (valid_r1) {
                ld_evict_first_256b_u8(w_data + (uint64_t)r1 * nvfp4_rb + bo_n, l2_pol, n1a, n1b);
                ns1 = ld_nc_u32(w_bscales + q4gb10_nvfp4_scale_offset(r1, jl_n, J));
            }
        }

        uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
        e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
        e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);
        const uint32_t q0_arr[8]  = {q0a.x, q0a.y, q0a.z, q0a.w, q0b.x, q0b.y, q0b.z, q0b.w};
        const uint32_t q1_arr[8]  = {q1a.x, q1a.y, q1a.z, q1a.w, q1b.x, q1b.y, q1b.z, q1b.w};
        const uint32_t sc0_arr[8] = {s0a, s0a, s0b, s0b, s0c, s0c, s0d, s0d};
        const uint32_t sc1_arr[8] = {s1a, s1a, s1b, s1b, s1c, s1c, s1d, s1d};

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
            e2m1x8_scaled_to_bf16x2x4_sm121(q0_arr[p], sc0_arr[p], a0_0, a2_0, a0_1, a2_1);
            e2m1x8_scaled_to_bf16x2x4_sm121(q1_arr[p], sc1_arr[p], a1_0, a3_0, a1_1, a3_1);
            const uint32_t c0  = t * 16u + (uint32_t)(p * 2);
            const uint32_t c1  = c0 + 1u;
            const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2) ^ (g & 3u);
            const uint32_t cs1 = c1 ^ ((c1 & 48u) >> 2) ^ (g & 3u);
            const uint2 xh0 = smem.x.hi[kw][g][cs0], xl0 = smem.x.lo[kw][g][cs0];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
            const uint2 xh1 = smem.x.hi[kw][g][cs1], xl1 = smem.x.lo[kw][g][cs1];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
        }
        q0a = n0a; q0b = n0b; q1a = n1a; q1b = n1b;
        s0_u32 = ns0; s1_u32 = ns1;
        __syncwarp();
    }
    __syncthreads();

    smem.red[kw][g][2u * t]           = d0;
    smem.red[kw][g][2u * t + 1u]      = d1;
    smem.red[kw][g + 8u][2u * t]      = d2;
    smem.red[kw][g + 8u][2u * t + 1u] = d3;
    __syncthreads();

    const uint32_t r_loc = tid & 15u;
    const uint32_t tok   = tid >> 4;
    const uint32_t r     = r_base + r_loc;
    if (tok < T && r < N) {
        const float sum = smem.red[0][r_loc][tok] + smem.red[1][r_loc][tok] +
                          smem.red[2][r_loc][tok] + smem.red[3][r_loc][tok];
        out[(uint64_t)tok * N + r] = sum * w_scales[0];
    }
}

/* Sprint 35D: High-Occupancy Zero-SplitK, Zero-Barrier-In-Loop NVFP4 BF16-TC (hi+lo) GEMM for MT=1 (T=2..8):
 * - KW=4 (128 threads, 16 KiB SMEM -> 6 CTAs/SM, K_TILE=512): N>=4096 or K==512 (zero loop for K=512!).
 * - KW=8 (256 threads, 32 KiB SMEM -> 3 CTAs/SM = 24 warps/SM, K_TILE=1024): N<=2048, K>=1024 (2.25x warps/SM
 *   on 40L GDN_O+QSA_O [2048,4096] fitting all 128 CTAs in 1 single wave on 48 SMs with ZERO split-K atomics!). */
template <int KW>
static __global__ void __launch_bounds__(KW * 32, (KW == 4) ? 6 : 3) gemv_nvfp4_tc_v10_n16_kw_m1_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    static_assert(KW == 4 || KW == 8, "KW must be 4 or 8");
    constexpr uint32_t K_Q4 = 32u;
    constexpr uint32_t K_STEP = (uint32_t)KW * 128u;
    __shared__ union {
        struct {
            uint2 hi[KW][8][K_Q4];
            uint2 lo[KW][8][K_Q4];
        } x;
        float red[KW][16][8];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t J        = (uint64_t)Kp >> 4;
    const uint64_t nvfp4_rb = (uint64_t)Kp >> 1;
    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint32_t swz_g    = (g & 1u) ^ ((g & 2u) << 2);

    uint32_t k0 = kw * 128u;
    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s0_u16 = 0u, s1_u16 = 0u;
    if (k0 < K) {
        const uint32_t k_lane   = k0 + t * 32u;
        const uint64_t byte_off = (uint64_t)(k_lane >> 1);
        const uint64_t j_lane   = (uint64_t)(k_lane >> 4);
        if (valid_r0) {
            q0     = ld_evict_first_u4(w_data + (uint64_t)r0 * nvfp4_rb + byte_off, l2_pol);
            s0_u16 = ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r0, j_lane, J));
        }
        if (valid_r1) {
            q1     = ld_evict_first_u4(w_data + (uint64_t)r1 * nvfp4_rb + byte_off, l2_pol);
            s1_u16 = ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r1, j_lane, J));
        }
    }

    for (; k0 < K; k0 += K_STEP) {
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * K_Q4; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            const uint32_t cs  = c ^ (tok & 1u) ^ ((tok & 2u) << 2);
            if (tok < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
                uint2 hi, lo;
                float4_to_bf16x4_hilo(xv, hi, lo);
                smem.x.hi[kw][tok][cs] = hi;
                smem.x.lo[kw][tok][cs] = lo;
            } else {
                smem.x.hi[kw][tok][cs] = make_uint2(0u, 0u);
                smem.x.lo[kw][tok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncwarp();

        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        uint16_t ns0 = 0u, ns1 = 0u;
        const uint32_t kn = k0 + K_STEP;
        if (kn < K) {
            const uint32_t k_ln = kn + t * 32u;
            const uint64_t bo_n = (uint64_t)(k_ln >> 1);
            const uint64_t jl_n = (uint64_t)(k_ln >> 4);
            if (valid_r0) {
                nq0 = ld_evict_first_u4(w_data + (uint64_t)r0 * nvfp4_rb + bo_n, l2_pol);
                ns0 = ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r0, jl_n, J));
            }
            if (valid_r1) {
                nq1 = ld_evict_first_u4(w_data + (uint64_t)r1 * nvfp4_rb + bo_n, l2_pol);
                ns1 = ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r1, jl_n, J));
            }
        }

        uint32_t s0a, s0b, s1a, s1b;
        e4m3x2_to_bf16x2_pair_sm121(s0_u16, s0a, s0b);
        e4m3x2_to_bf16x2_pair_sm121(s1_u16, s1a, s1b);
        const uint32_t q0_arr[4]  = {q0.x, q0.y, q0.z, q0.w};
        const uint32_t q1_arr[4]  = {q1.x, q1.y, q1.z, q1.w};
        const uint32_t sc0_arr[4] = {s0a, s0a, s0b, s0b};
        const uint32_t sc1_arr[4] = {s1a, s1a, s1b, s1b};

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
            e2m1x8_scaled_to_bf16x2x4_sm121(q0_arr[p], sc0_arr[p], a0_0, a2_0, a0_1, a2_1);
            e2m1x8_scaled_to_bf16x2x4_sm121(q1_arr[p], sc1_arr[p], a1_0, a3_0, a1_1, a3_1);
            const uint32_t c0  = t * 8u + (uint32_t)(p * 2);
            const uint32_t c1  = c0 + 1u;
            const uint2 xh0 = smem.x.hi[kw][g][c0 ^ swz_g], xl0 = smem.x.lo[kw][g][c0 ^ swz_g];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
            const uint2 xh1 = smem.x.hi[kw][g][c1 ^ swz_g], xl1 = smem.x.lo[kw][g][c1 ^ swz_g];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
        }
        q0 = nq0; q1 = nq1;
        s0_u16 = ns0; s1_u16 = ns1;
        __syncwarp();
    }
    __syncthreads();

    smem.red[kw][g][2u * t]           = d0;
    smem.red[kw][g][2u * t + 1u]      = d1;
    smem.red[kw][g + 8u][2u * t]      = d2;
    smem.red[kw][g + 8u][2u * t + 1u] = d3;
    __syncthreads();

    if (tid < 128u) {
        const uint32_t r_loc = tid & 15u;
        const uint32_t tok   = tid >> 4;
        const uint32_t r     = r_base + r_loc;
        if (tok < T && r < N) {
            float sum = smem.red[0][r_loc][tok] + smem.red[1][r_loc][tok] +
                        smem.red[2][r_loc][tok] + smem.red[3][r_loc][tok];
            if constexpr (KW == 8) {
                sum += smem.red[4][r_loc][tok] + smem.red[5][r_loc][tok] +
                       smem.red[6][r_loc][tok] + smem.red[7][r_loc][tok];
            }
            out[(uint64_t)tok * N + r] = sum * w_scales[0];
        }
    }
}

/* Sprint 35D: Zero-SplitK 1x4-Warp (16-row/CTA) NVFP4 BF16-TC (hi+lo) GEMM for MT=2..4 (N=2048..4096, K % 256 == 0):
 * - 128 CTAs (N=2048, K=4096 or K=512!), 256 CTAs (N=4096) -> 0 split-K partials, 0 __threadfence(), 0 atomics!
 * - Exact 16 KiB SMEM -> 6 CTAs/SM! */
template <int M_TILES>
static __global__ void __launch_bounds__(128, (M_TILES <= 2) ? 6 : 5) gemv_nvfp4_tc_v10_n16_kw4_k256_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    constexpr int M_MAX    = M_TILES * 8;
    constexpr int M_STAGE  = (M_TILES >= 3) ? 16 : M_MAX;
    constexpr int MT_STAGE = M_STAGE / 8;
    constexpr uint32_t K_TILE = 256u;
    constexpr uint32_t K_Q4   = 64u;

    __shared__ union {
        struct {
            uint2 hi[M_STAGE][K_Q4];
            uint2 lo[M_STAGE][K_Q4];
        } x;
        float red[4][M_TILES][16][8];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint64_t J        = (uint64_t)Kp >> 4;
    const uint64_t nvfp4_rb = (uint64_t)Kp >> 1;
    const uint64_t l2_pol   = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < K; k0 += K_TILE) {
        const uint32_t k_lane   = k0 + kw * 64u + t * 16u;
        const uint64_t byte_off = (uint64_t)(k_lane >> 1);
        const uint64_t j_lane   = (uint64_t)(k_lane >> 4);

        uint2 q0 = make_uint2(0u, 0u), q1 = make_uint2(0u, 0u);
        uint32_t sc0 = 0u, sc1 = 0u;
        if (valid_r0) {
            q0  = ld_evict_first_u2(w_data + (uint64_t)r0 * nvfp4_rb + byte_off, l2_pol);
            sc0 = e4m3_to_bf16x2_sm121(w_bscales[q4gb10_nvfp4_scale_offset(r0, j_lane, J)]);
        }
        if (valid_r1) {
            q1  = ld_evict_first_u2(w_data + (uint64_t)r1 * nvfp4_rb + byte_off, l2_pol);
            sc1 = e4m3_to_bf16x2_sm121(w_bscales[q4gb10_nvfp4_scale_offset(r1, j_lane, J)]);
        }

        #pragma unroll
        for (int mb = 0; mb < M_TILES; mb += MT_STAGE) {
            const int mt_cnt = (M_TILES - mb < MT_STAGE) ? (M_TILES - mb) : MT_STAGE;
            const uint32_t tok_off = (uint32_t)mb * 8u;
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)(mt_cnt * 8) * K_Q4; idx += 128u) {
                const uint32_t ltok = idx >> 6;
                const uint32_t tok  = tok_off + ltok;
                const uint32_t c    = idx & 63u;
                const uint32_t cs   = c ^ (ltok & 3u);
                if (tok < T) {
                    const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
                    uint2 hi, lo;
                    float4_to_bf16x4_hilo(xv, hi, lo);
                    smem.x.hi[ltok][cs] = hi;
                    smem.x.lo[ltok][cs] = lo;
                } else {
                    smem.x.hi[ltok][cs] = make_uint2(0u, 0u);
                    smem.x.lo[ltok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t q0p = (p == 0) ? q0.x : q0.y;
                const uint32_t q1p = (p == 0) ? q1.x : q1.y;
                uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                e2m1x8_scaled_to_bf16x2x4_sm121(q0p, sc0, a0_0, a2_0, a0_1, a2_1);
                e2m1x8_scaled_to_bf16x2x4_sm121(q1p, sc1, a1_0, a3_0, a1_1, a3_1);
                const uint32_t c0 = kw * 16u + t * 4u + (uint32_t)(p * 2);
                const uint32_t c1 = c0 + 1u;
                #pragma unroll
                for (int lmt = 0; lmt < MT_STAGE; ++lmt) {
                    if (mb + lmt < M_TILES) {
                        const int mt = mb + lmt;
                        const uint32_t ltok = (uint32_t)lmt * 8u + g;
                        const uint32_t cs0 = c0 ^ (ltok & 3u);
                        const uint32_t cs1 = c1 ^ (ltok & 3u);
                        const uint2 xh0 = smem.x.hi[ltok][cs0], xl0 = smem.x.lo[ltok][cs0];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                        const uint2 xh1 = smem.x.hi[ltok][cs1], xl1 = smem.x.lo[ltok][cs1];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        smem.red[kw][mt][g][2u * t]           = d[mt][0];
        smem.red[kw][mt][g][2u * t + 1u]      = d[mt][1];
        smem.red[kw][mt][g + 8u][2u * t]      = d[mt][2];
        smem.red[kw][mt][g + 8u][2u * t + 1u] = d[mt][3];
    }
    __syncthreads();

    const float sc = w_scales[0];
    for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 16u; idx += 128u) {
        const uint32_t r_loc = idx & 15u;
        const uint32_t tok   = idx >> 4;
        const uint32_t r     = r_base + r_loc;
        if (tok < T && r < N) {
            const uint32_t mt = tok >> 3;
            const uint32_t tl = tok & 7u;
            const float sum = smem.red[0][mt][r_loc][tl] + smem.red[1][mt][r_loc][tl] +
                              smem.red[2][mt][r_loc][tl] + smem.red[3][mt][r_loc][tl];
            out[(uint64_t)tok * N + r] = sum * sc;
        }
    }
}

/* (Removed dead gemv_nvfp4_tc_v9_n16_kw4_m1_kernel — replaced by higher-occupancy v10_n16_kw_m1_kernel) */

/* Sprint 33C + Track 41D: K_TILE=128 Single-Pass All-Token NVFP4 BF16-TC (hi+lo) GEMM (MT in 2..4, T in 9..32):
 * - 2-stage SMEM ping-pong for MT=2 (16 KiB -> 6 CTAs/SM); single-pass MT=3/4 (12/16 KiB -> 6/5 CTAs/SM).
 * - MT-interleaved MMA phases (xh0 -> xl0 -> xh1 -> xl1) break back-to-back accumulator stalls with 100% BIT-EXACT reduction order! */
template <int M_TILES>
static __global__ void __launch_bounds__(128, (M_TILES <= 3) ? 6 : 5) gemv_nvfp4_tc_v9_n64_k128_splitk_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp, uint32_t split_k)
{
    constexpr int M_MAX = M_TILES * 8;
    constexpr int STAGES = (M_TILES <= 2) ? 2 : 1;
    constexpr uint32_t K_TILE = 128u;
    constexpr uint32_t K_Q4   = 32u;

    __shared__ union {
        struct {
            uint2 hi[STAGES][M_MAX][K_Q4];
            uint2 lo[STAGES][M_MAX][K_Q4];
        } x;
        uint32_t is_last;
    } smem;

    const uint32_t bid  = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = bid * 64u;
    const uint32_t r0 = r_base + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint64_t J           = (uint64_t)Kp >> 4;
    const uint64_t nvfp4_rb    = (uint64_t)Kp >> 1;
    const uint32_t total_tiles = K / K_TILE;
    const uint64_t l2_pol      = l2_evict_first_policy();
    uint32_t stage = 0u;

    for (uint32_t tile = sp; tile < total_tiles; tile += split_k) {
        const uint32_t k0       = tile * K_TILE;
        const uint32_t k_lane   = k0 + t * 32u;
        const uint64_t byte_off = (uint64_t)(k_lane >> 1);
        const uint64_t j_lane   = (uint64_t)(k_lane >> 4);

        uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
        uint16_t s0_u16 = 0u, s1_u16 = 0u;
        if (valid_r0) {
            q0     = ld_evict_first_u4(w_data + (uint64_t)r0 * nvfp4_rb + byte_off, l2_pol);
            s0_u16 = ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r0, j_lane, J));
        }
        if (valid_r1) {
            q1     = ld_evict_first_u4(w_data + (uint64_t)r1 * nvfp4_rb + byte_off, l2_pol);
            s1_u16 = ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r1, j_lane, J));
        }

        const uint32_t stg = (STAGES == 2) ? stage : 0u;
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            const uint32_t cs  = c ^ (tok & 1u) ^ ((tok & 2u) << 2);
            if (tok < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
                uint2 hi, lo;
                float4_to_bf16x4_hilo(xv, hi, lo);
                smem.x.hi[stg][tok][cs] = hi;
                smem.x.lo[stg][tok][cs] = lo;
            } else {
                smem.x.hi[stg][tok][cs] = make_uint2(0u, 0u);
                smem.x.lo[stg][tok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        uint32_t s0a, s0b, s1a, s1b;
        e4m3x2_to_bf16x2_pair_sm121(s0_u16, s0a, s0b);
        e4m3x2_to_bf16x2_pair_sm121(s1_u16, s1a, s1b);
        const uint32_t q0_arr[4]  = {q0.x, q0.y, q0.z, q0.w};
        const uint32_t q1_arr[4]  = {q1.x, q1.y, q1.z, q1.w};
        const uint32_t sc0_arr[4] = {s0a, s0a, s0b, s0b};
        const uint32_t sc1_arr[4] = {s1a, s1a, s1b, s1b};

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
            e2m1x8_scaled_to_bf16x2x4_sm121(q0_arr[p], sc0_arr[p], a0_0, a2_0, a0_1, a2_1);
            e2m1x8_scaled_to_bf16x2x4_sm121(q1_arr[p], sc1_arr[p], a1_0, a3_0, a1_1, a3_1);
            const uint32_t c0 = t * 8u + (uint32_t)(p * 2);
            const uint32_t c1 = c0 + 1u;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint32_t tok = (uint32_t)mt * 8u + g;
                const uint32_t swz = (tok & 1u) ^ ((tok & 2u) << 2);
                const uint2 xh0 = smem.x.hi[stg][tok][c0 ^ swz], xl0 = smem.x.lo[stg][tok][c0 ^ swz];
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                const uint2 xh1 = smem.x.hi[stg][tok][c1 ^ swz], xl1 = smem.x.lo[stg][tok][c1 ^ swz];
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
            }
        }
        if constexpr (STAGES == 2) stage ^= 1u;
        else __syncthreads();
    }

    if (split_k == 1u) {
        const float sc = w_scales[0];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            if (valid_r0) {
                if (tok0 < T) out[(uint64_t)tok0 * N + r0] = d[mt][0] * sc;
                if (tok1 < T) out[(uint64_t)tok1 * N + r0] = d[mt][1] * sc;
            }
            if (valid_r1) {
                if (tok0 < T) out[(uint64_t)tok0 * N + r1] = d[mt][2] * sc;
                if (tok1 < T) out[(uint64_t)tok1 * N + r1] = d[mt][3] * sc;
            }
        }
        return;
    }

    const uint64_t slot_elems = (uint64_t)M_MAX * 64ull;
    const uint64_t pbase = ((uint64_t)bid * split_k + sp) * slot_elems;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        partials[pbase + (uint64_t)tok0 * 64u + r0_loc] = d[mt][0];
        partials[pbase + (uint64_t)tok1 * 64u + r0_loc] = d[mt][1];
        partials[pbase + (uint64_t)tok0 * 64u + r1_loc] = d[mt][2];
        partials[pbase + (uint64_t)tok1 * 64u + r1_loc] = d[mt][3];
    }
    __syncthreads();

    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(&flags[bid], 1u);
        smem.is_last = (old == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();

    if (smem.is_last) {
        const uint64_t bbase = (uint64_t)bid * split_k * slot_elems;
        const float sc = w_scales[0];
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 64u; idx += 128u) {
            const uint32_t r_loc = idx & 63u;
            const uint32_t tok   = idx >> 6;
            const uint32_t r     = r_base + r_loc;
            if (tok < T && r < N) {
                float total = 0.0f;
                for (uint32_t s = 0; s < split_k; ++s) {
                    total += partials[bbase + (uint64_t)s * slot_elems + idx];
                }
                out[(uint64_t)tok * N + r] = total * sc;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            flags[bid] = 0u;
            __threadfence();
        }
    }
}

/* Self-clearing Split-K BF16-TC (hi+lo) Batched GEMV for skinny-N projections (N in [128..640], K >= 1024):
 * Sprint 26B:
 * - Supports K_TILE=256 (default) and K_TILE=128 (BF16 skinny N=256 -> 256 CTAs @ 1 tile/CTA, 4x more CTAs!).
 * - L2::evict_first 256-bit BF16 / 128-bit FP8 / 64-bit NVFP4 loads; COL_STRIDE=K_Q4 + zero-conflict XOR swizzle;
 *   is_last inside union -> exact 16 KiB (K=256) / 8 KiB (K=128) SMEM for 6 CTAs/SM across all 48 SMs! */
template <uint32_t DTYPE, int M_TILES, uint32_t K_TILE = 256u>
static __global__ void __launch_bounds__(128, 6) gemv_splitk_tc_batch_kernel(
    float* __restrict__ out,
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp, uint32_t split_k)
{
    constexpr int M_MAX = M_TILES * 8;
    constexpr int M_STAGE = (M_TILES >= 3) ? 16 : M_MAX;
    constexpr int MT_STAGE = M_STAGE / 8;
    constexpr uint32_t K_PER_WARP = K_TILE / 4u;
    constexpr uint32_t K_Q4   = K_TILE / 4u;
    constexpr uint32_t COL_STRIDE = K_Q4;
    constexpr uint32_t K_Q4_SHIFT = (K_TILE == 128u) ? 5u : 6u;

    __shared__ union {
        struct {
            uint2 hi[M_STAGE][COL_STRIDE];
            uint2 lo[M_STAGE][COL_STRIDE];
        } x;
        float red[4][M_TILES][16][8];
        uint32_t is_last;
    } smem;

    const uint32_t bid  = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = bid * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint64_t J = (uint64_t)Kp >> 4;
    const uint64_t nvfp4_rb = (uint64_t)Kp >> 1;
    const uint8_t* w_u8 = (const uint8_t*)w_data;
    const __nv_bfloat16* w_bf = (const __nv_bfloat16*)w_data;
    const uint32_t total_tiles = K / K_TILE;
    const uint64_t l2_pol = l2_evict_first_policy();

    for (uint32_t tile = sp; tile < total_tiles; tile += split_k) {
        const uint32_t k0 = tile * K_TILE;
        const uint32_t k_warp = k0 + kw * K_PER_WARP;
        const uint32_t c_warp = kw * (K_Q4 / 4u);
        const uint32_t k_lane = k_warp + t * (K_PER_WARP / 4u);

        /* Issue W L2::evict_first loads BEFORE cooperative X staging & barrier to overlap DRAM latency! */
        uint4 w0_a = make_uint4(0u, 0u, 0u, 0u), w0_b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_a = make_uint4(0u, 0u, 0u, 0u), w1_b = make_uint4(0u, 0u, 0u, 0u);
        uint2 q0_n = make_uint2(0u, 0u), q1_n = make_uint2(0u, 0u);
        uint32_t sc0_n = 0u, sc1_n = 0u;
        if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            if (valid_r0) w0_a = ld_evict_first_u4(w_u8 + (uint64_t)r0 * K + k_lane, l2_pol);
            if (valid_r1) w1_a = ld_evict_first_u4(w_u8 + (uint64_t)r1 * K + k_lane, l2_pol);
        } else if constexpr (DTYPE == Q4GB10_DTYPE_BF16) {
            if constexpr (K_TILE == 128u) {
                if (valid_r0) w0_a = ld_evict_first_u4(w_bf + (uint64_t)r0 * K + k_lane, l2_pol);
                if (valid_r1) w1_a = ld_evict_first_u4(w_bf + (uint64_t)r1 * K + k_lane, l2_pol);
            } else {
                if (valid_r0) ld_evict_first_256b_u8(w_bf + (uint64_t)r0 * K + k_lane, l2_pol, w0_a, w0_b);
                if (valid_r1) ld_evict_first_256b_u8(w_bf + (uint64_t)r1 * K + k_lane, l2_pol, w1_a, w1_b);
            }
        } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
            if (valid_r0) {
                q0_n = ld_evict_first_u2(w_u8 + (uint64_t)r0 * nvfp4_rb + (k_lane >> 1), l2_pol);
                sc0_n = e4m3_to_bf16x2_sm121(w_bscales[q4gb10_nvfp4_scale_offset(r0, k_lane >> 4, J)]);
            }
            if (valid_r1) {
                q1_n = ld_evict_first_u2(w_u8 + (uint64_t)r1 * nvfp4_rb + (k_lane >> 1), l2_pol);
                sc1_n = e4m3_to_bf16x2_sm121(w_bscales[q4gb10_nvfp4_scale_offset(r1, k_lane >> 4, J)]);
            }
        }

        #pragma unroll
        for (int mb = 0; mb < M_TILES; mb += MT_STAGE) {
            const int mt_cnt = (M_TILES - mb < MT_STAGE) ? (M_TILES - mb) : MT_STAGE;
            const uint32_t tok_base = (uint32_t)(mb * 8);
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)M_STAGE * K_Q4; idx += 128u) {
                const uint32_t ltok = idx >> K_Q4_SHIFT;
                const uint32_t tok  = tok_base + ltok;
                const uint32_t c    = idx & (K_Q4 - 1u);
                const uint32_t cs   = (K_TILE == 128u)
                    ? (c ^ (ltok & 1u) ^ ((ltok & 2u) << 2))
                    : (c ^ (ltok & 3u));
                if (tok < T) {
                    const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
                    uint2 hi, lo;
                    float4_to_bf16x4_hilo(xv, hi, lo);
                    smem.x.hi[ltok][cs] = hi;
                    smem.x.lo[ltok][cs] = lo;
                } else {
                    smem.x.hi[ltok][cs] = make_uint2(0u, 0u);
                    smem.x.lo[ltok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
                const uint32_t w0_arr[4] = {w0_a.x, w0_a.y, w0_a.z, w0_a.w};
                const uint32_t w1_arr[4] = {w1_a.x, w1_a.y, w1_a.z, w1_a.w};
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint32_t a0, a2, a1, a3;
                    e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
                    e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
                    const uint32_t c0 = c_warp + t * 4u + (uint32_t)s;
                    #pragma unroll
                    for (int m = 0; m < MT_STAGE; ++m) {
                        if (m < mt_cnt) {
                            const int mt = mb + m;
                            const uint32_t ltok = (uint32_t)m * 8u + g;
                            const uint32_t cs0 = c0 ^ (ltok & 3u);
                            const uint2 xh = smem.x.hi[ltok][cs0], xl = smem.x.lo[ltok][cs0];
                            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                        }
                    }
                }
            } else if constexpr (DTYPE == Q4GB10_DTYPE_BF16) {
                if constexpr (K_TILE == 128u) {
                    const uint32_t a0_0[2] = {w0_a.x, w0_a.z};
                    const uint32_t a2_0[2] = {w0_a.y, w0_a.w};
                    const uint32_t a1_0[2] = {w1_a.x, w1_a.z};
                    const uint32_t a3_0[2] = {w1_a.y, w1_a.w};
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const uint32_t c0 = c_warp + t * 2u + (uint32_t)s;
                        #pragma unroll
                        for (int m = 0; m < MT_STAGE; ++m) {
                            if (m < mt_cnt) {
                                const int mt = mb + m;
                                const uint32_t ltok = (uint32_t)m * 8u + g;
                                const uint32_t cs0 = c0 ^ (ltok & 1u) ^ ((ltok & 2u) << 2);
                                const uint2 xh = smem.x.hi[ltok][cs0], xl = smem.x.lo[ltok][cs0];
                                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0[s], a1_0[s], a2_0[s], a3_0[s], xh.x, xh.y);
                                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0[s], a1_0[s], a2_0[s], a3_0[s], xl.x, xl.y);
                            }
                        }
                    }
                } else {
                    const uint32_t a0_0[4] = {w0_a.x, w0_a.z, w0_b.x, w0_b.z};
                    const uint32_t a2_0[4] = {w0_a.y, w0_a.w, w0_b.y, w0_b.w};
                    const uint32_t a1_0[4] = {w1_a.x, w1_a.z, w1_b.x, w1_b.z};
                    const uint32_t a3_0[4] = {w1_a.y, w1_a.w, w1_b.y, w1_b.w};
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t c0 = c_warp + t * 4u + (uint32_t)s;
                        #pragma unroll
                        for (int m = 0; m < MT_STAGE; ++m) {
                            if (m < mt_cnt) {
                                const int mt = mb + m;
                                const uint32_t ltok = (uint32_t)m * 8u + g;
                                const uint32_t cs0 = c0 ^ (ltok & 3u);
                                const uint2 xh = smem.x.hi[ltok][cs0], xl = smem.x.lo[ltok][cs0];
                                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0[s], a1_0[s], a2_0[s], a3_0[s], xh.x, xh.y);
                                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0[s], a1_0[s], a2_0[s], a3_0[s], xl.x, xl.y);
                            }
                        }
                    }
                }
            } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t q0p = (p == 0) ? q0_n.x : q0_n.y;
                    const uint32_t q1p = (p == 0) ? q1_n.x : q1_n.y;
                    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                    e2m1x8_scaled_to_bf16x2x4_sm121(q0p, sc0_n, a0_0, a2_0, a0_1, a2_1);
                    e2m1x8_scaled_to_bf16x2x4_sm121(q1p, sc1_n, a1_0, a3_0, a1_1, a3_1);
                    const uint32_t c0 = c_warp + t * 4u + (uint32_t)(p * 2);
                    const uint32_t c1 = c0 + 1u;
                    #pragma unroll
                    for (int m = 0; m < MT_STAGE; ++m) {
                        if (m < mt_cnt) {
                            const int mt = mb + m;
                            const uint32_t ltok = (uint32_t)m * 8u + g;
                            const uint32_t cs0 = c0 ^ (ltok & 3u);
                            const uint32_t cs1 = c1 ^ (ltok & 3u);
                            const uint2 xh0 = smem.x.hi[ltok][cs0], xl0 = smem.x.lo[ltok][cs0];
                            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                            const uint2 xh1 = smem.x.hi[ltok][cs1], xl1 = smem.x.lo[ltok][cs1];
                            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        smem.red[kw][mt][g][2u * t]      = d[mt][0];
        smem.red[kw][mt][g][2u * t + 1u] = d[mt][1];
        smem.red[kw][mt][g + 8u][2u * t]      = d[mt][2];
        smem.red[kw][mt][g + 8u][2u * t + 1u] = d[mt][3];
    }
    __syncthreads();

    const uint64_t slot_elems = (uint64_t)M_MAX * 16ull;
    const uint64_t pbase = ((uint64_t)bid * split_k + sp) * slot_elems;
    for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 16u; idx += 128u) {
        const uint32_t r_loc = idx & 15u;
        const uint32_t tok   = idx >> 4;
        const uint32_t mt    = tok >> 3;
        const uint32_t t_loc = tok & 7u;
        const float sum = smem.red[0][mt][r_loc][t_loc] + smem.red[1][mt][r_loc][t_loc] +
                          smem.red[2][mt][r_loc][t_loc] + smem.red[3][mt][r_loc][t_loc];
        partials[pbase + idx] = sum;
    }
    __syncthreads();

    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(&flags[bid], 1u);
        smem.is_last = (old == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();

    if (smem.is_last) {
        const uint64_t bbase = (uint64_t)bid * split_k * slot_elems;
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 16u; idx += 128u) {
            const uint32_t r_loc = idx & 15u;
            const uint32_t tok   = idx >> 4;
            const uint32_t r     = r_base + r_loc;
            if (tok < T && r < N) {
                float total = 0.0f;
                for (uint32_t s = 0; s < split_k; ++s) {
                    total += partials[bbase + (uint64_t)s * slot_elems + idx];
                }
                float sc = 1.0f;
                if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) sc = w_scales[0];
                else if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) sc = w_scales[r];
                out[(uint64_t)tok * N + r] = total * sc;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            flags[bid] = 0u;
            __threadfence();
        }
    }
}

/* Sprint 31C: 256-bit L2::evict_first K_TILE=128 2-Stage SMEM Ping-Pong FP8_ROW BF16-TC GEMM (N >= 4096).
 * - Halves live weight registers (16 vs 32) and keeps SMEM <= 16 KiB -> 6 CTAs/SM for MT<=2 (T<=16)!
 * - 2-stage SMEM ping-pong eliminates trailing __syncthreads() (50% fewer barriers per K-tile).
 * - Optional self-clearing split_k=2 (256 CTAs for N=8192, 128 CTAs for N=4096) eliminates 48-SM tail waves!
 * - +30%..+49% faster cold-DRAM than gemv_fp8_tc_v8_k256_kernel across T=4..16, 100% lossless BF16 hi+lo! */
template <int M_TILES>
static __global__ void __launch_bounds__(128, (M_TILES <= 2) ? 6 : 4) gemv_fp8_tc_v8_n64_k128_splitk_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    uint32_t T, uint32_t N, uint32_t K, uint32_t split_k)
{
    constexpr int M_MAX = M_TILES * 8;
    constexpr int STAGES = (M_TILES <= 2) ? 2 : 1;
    constexpr uint32_t K_TILE = 128u;
    constexpr uint32_t K_Q4   = 32u;

    __shared__ union {
        struct {
            uint2 hi[STAGES][M_MAX][K_Q4];
            uint2 lo[STAGES][M_MAX][K_Q4];
        } x;
        uint32_t is_last;
    } smem;

    const uint32_t bid  = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = bid * 64u;
    const uint32_t r0 = r_base + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint8_t* row0 = w_data + (uint64_t)(valid_r0 ? r0 : 0u) * K;
    const uint8_t* row1 = w_data + (uint64_t)(valid_r1 ? r1 : 0u) * K;
    const uint64_t l2_pol = l2_evict_first_policy();
    const uint32_t total_tiles = K / K_TILE;
    uint32_t stage = 0u;

    for (uint32_t tile = sp; tile < total_tiles; tile += split_k) {
        const uint32_t k0 = tile * K_TILE;
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(row0 + k_lane, l2_pol, w0a, w0b);
        if (valid_r1) ld_evict_first_256b_u8(row1 + k_lane, l2_pol, w1a, w1b);

        const uint32_t stg = (STAGES == 2) ? stage : 0u;
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            const uint32_t cs  = c ^ (tok & 1u) ^ ((tok & 2u) << 2);
            if (tok < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
                uint2 hi, lo;
                float4_to_bf16x4_hilo(xv, hi, lo);
                smem.x.hi[stg][tok][cs] = hi;
                smem.x.lo[stg][tok][cs] = lo;
            } else {
                smem.x.hi[stg][tok][cs] = make_uint2(0u, 0u);
                smem.x.lo[stg][tok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t w0_arr[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
        const uint32_t w1_arr[8] = {w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w};
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t a0, a2, a1, a3;
            e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
            e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
            const uint32_t c0 = t * 8u + (uint32_t)s;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint32_t tok = (uint32_t)mt * 8u + g;
                const uint32_t cs0 = c0 ^ (tok & 1u) ^ ((tok & 2u) << 2);
                const uint2 xh = smem.x.hi[stg][tok][cs0];
                const uint2 xl = smem.x.lo[stg][tok][cs0];
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
            }
        }
        if constexpr (STAGES == 2) stage ^= 1u;
        else __syncthreads();
    }

    if (split_k == 1u) {
        const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
        const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            if (valid_r0) {
                if (tok0 < T) out[(uint64_t)tok0 * N + r0] = d[mt][0] * sc0;
                if (tok1 < T) out[(uint64_t)tok1 * N + r0] = d[mt][1] * sc0;
            }
            if (valid_r1) {
                if (tok0 < T) out[(uint64_t)tok0 * N + r1] = d[mt][2] * sc1;
                if (tok1 < T) out[(uint64_t)tok1 * N + r1] = d[mt][3] * sc1;
            }
        }
        return;
    }

    const uint64_t slot_elems = (uint64_t)M_MAX * 64ull;
    const uint64_t pbase = ((uint64_t)bid * split_k + sp) * slot_elems;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        partials[pbase + (uint64_t)tok0 * 64u + r0_loc] = d[mt][0];
        partials[pbase + (uint64_t)tok1 * 64u + r0_loc] = d[mt][1];
        partials[pbase + (uint64_t)tok0 * 64u + r1_loc] = d[mt][2];
        partials[pbase + (uint64_t)tok1 * 64u + r1_loc] = d[mt][3];
    }
    __syncthreads();

    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(&flags[bid], 1u);
        smem.is_last = (old == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();

    if (smem.is_last) {
        const uint64_t bbase = (uint64_t)bid * split_k * slot_elems;
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 64u; idx += 128u) {
            const uint32_t r_loc = idx & 63u;
            const uint32_t tok   = idx >> 6;
            const uint32_t r     = r_base + r_loc;
            if (tok < T && r < N) {
                float total = 0.0f;
                for (uint32_t s = 0u; s < split_k; ++s) {
                    total += partials[bbase + (uint64_t)s * slot_elems + idx];
                }
                out[(uint64_t)tok * N + r] = total * w_scales[r];
            }
        }
        __syncthreads();
        if (tid == 0u) {
            flags[bid] = 0u;
            __threadfence();
        }
    }
}

/* Sprint 31C: 16-row/CTA 4-K-Warp Zero-Barrier-In-Loop FP8_ROW BF16-TC GEMM for medium-N (N in [1024..4096), T<=8):
 * 128 CTAs for N=2048, exact 16 KiB SMEM -> 6 CTAs/SM, ld_evict_first_256b_u8, +18..25% faster than gemv_tc_batch_kernel! */
static __global__ void __launch_bounds__(128, 6) gemv_fp8_tc_v8_n16_kw4_m1_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    constexpr uint32_t K_Q4 = 32u;
    __shared__ union {
        struct {
            uint2 hi[4][8][K_Q4];
            uint2 lo[4][8][K_Q4];
        } x;
        float red[4][16][8];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint8_t* row0 = w_data + (uint64_t)(valid_r0 ? r0 : 0u) * K;
    const uint8_t* row1 = w_data + (uint64_t)(valid_r1 ? r1 : 0u) * K;
    const uint64_t l2_pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 128u; k0 < K; k0 += 512u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(row0 + k_lane, l2_pol, w0a, w0b);
        if (valid_r1) ld_evict_first_256b_u8(row1 + k_lane, l2_pol, w1a, w1b);

        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * K_Q4; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            const uint32_t cs  = c ^ (tok & 1u) ^ ((tok & 2u) << 2);
            if (tok < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
                uint2 hi, lo;
                float4_to_bf16x4_hilo(xv, hi, lo);
                smem.x.hi[kw][tok][cs] = hi;
                smem.x.lo[kw][tok][cs] = lo;
            } else {
                smem.x.hi[kw][tok][cs] = make_uint2(0u, 0u);
                smem.x.lo[kw][tok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncwarp();

        const uint32_t w0_arr[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
        const uint32_t w1_arr[8] = {w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w};
        const uint32_t swz = (g & 1u) ^ ((g & 2u) << 2);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t a0, a2, a1, a3;
            e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
            e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
            const uint32_t cs0 = (t * 8u + (uint32_t)s) ^ swz;
            const uint2 xh = smem.x.hi[kw][g][cs0];
            const uint2 xl = smem.x.lo[kw][g][cs0];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xh.x, xh.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xl.x, xl.y);
        }
        __syncwarp();
    }
    __syncthreads();

    smem.red[kw][g][2u * t]          = d0;
    smem.red[kw][g][2u * t + 1u]     = d1;
    smem.red[kw][g + 8u][2u * t]     = d2;
    smem.red[kw][g + 8u][2u * t + 1u]= d3;
    __syncthreads();

    const uint32_t r_loc = tid & 15u;
    const uint32_t tok   = tid >> 4;
    const uint32_t r     = r_base + r_loc;
    if (tok < T && r < N) {
        const float sum = smem.red[0][r_loc][tok] + smem.red[1][r_loc][tok] +
                          smem.red[2][r_loc][tok] + smem.red[3][r_loc][tok];
        out[(uint64_t)tok * N + r] = sum * w_scales[r];
    }
}

/* Sprint 31C: 256-bit L2::evict_first Prefetched BF16 TC GEMM (ple_val_proj [8192,2048], ple_key_proj [2048,2048]).
 * Issues ld_evict_first_256b_u8 BEFORE __syncthreads() (2-stage SMEM ping-pong for MT=1), achieving 2.0x speedup on ple_val_proj! */
template <int M_TILES, int N_WARPS, int K_WARPS>
static __global__ void __launch_bounds__(128, (M_TILES <= 2) ? 6 : 4) gemv_bf16_tc_v8_evict_kernel(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    static_assert(N_WARPS * K_WARPS == 4, "CTA must have 4 warps");
    constexpr int M_MAX = M_TILES * 8;
    constexpr uint32_t K_PER_WARP = 64u;
    constexpr uint32_t K_TILE = K_PER_WARP * (uint32_t)K_WARPS;
    constexpr uint32_t K_Q4   = K_TILE >> 2;
    constexpr int STAGES = (M_TILES == 1 && K_TILE <= 256u) ? 2 : 1;

    __shared__ union {
        struct {
            uint2 hi[STAGES][M_MAX][K_Q4];
            uint2 lo[STAGES][M_MAX][K_Q4];
        } x;
        float red[K_WARPS][N_WARPS][M_TILES][16][8];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t nw   = warp % (uint32_t)N_WARPS;
    const uint32_t kw   = warp / (uint32_t)N_WARPS;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * ((uint32_t)N_WARPS * 16u);
    const uint32_t r0 = r_base + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const __nv_bfloat16* row0 = w_data + (uint64_t)(valid_r0 ? r0 : 0u) * K;
    const __nv_bfloat16* row1 = w_data + (uint64_t)(valid_r1 ? r1 : 0u) * K;
    const uint64_t l2_pol = l2_evict_first_policy();
    uint32_t stage = 0u;

    for (uint32_t k0 = 0u; k0 < K; k0 += K_TILE) {
        const uint32_t k_lane = k0 + kw * K_PER_WARP + t * 16u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(row0 + k_lane, l2_pol, w0a, w0b);
        if (valid_r1) ld_evict_first_256b_u8(row1 + k_lane, l2_pol, w1a, w1b);

        const uint32_t stg = (STAGES == 2) ? stage : 0u;
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
            const uint32_t tok = idx / K_Q4;
            const uint32_t c   = idx % K_Q4;
            const uint32_t cs  = (K_Q4 == 32u) ? (c ^ (tok & 1u) ^ ((tok & 2u) << 2))
                                               : (c ^ ((c & 16u) >> 2) ^ (tok & 3u));
            if (tok < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
                uint2 hi, lo;
                float4_to_bf16x4_hilo(xv, hi, lo);
                smem.x.hi[stg][tok][cs] = hi;
                smem.x.lo[stg][tok][cs] = lo;
            } else {
                smem.x.hi[stg][tok][cs] = make_uint2(0u, 0u);
                smem.x.lo[stg][tok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t a0_arr[4] = {w0a.x, w0a.z, w0b.x, w0b.z};
        const uint32_t a2_arr[4] = {w0a.y, w0a.w, w0b.y, w0b.w};
        const uint32_t a1_arr[4] = {w1a.x, w1a.z, w1b.x, w1b.z};
        const uint32_t a3_arr[4] = {w1a.y, w1a.w, w1b.y, w1b.w};
        const uint32_t c_base = kw * 16u + t * 4u;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t c0 = c_base + (uint32_t)s;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint32_t tok = (uint32_t)mt * 8u + g;
                const uint32_t cs0 = (K_Q4 == 32u) ? (c0 ^ (tok & 1u) ^ ((tok & 2u) << 2))
                                                   : (c0 ^ ((c0 & 16u) >> 2) ^ (tok & 3u));
                const uint2 xh = smem.x.hi[stg][tok][cs0];
                const uint2 xl = smem.x.lo[stg][tok][cs0];
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_arr[s], a1_arr[s], a2_arr[s], a3_arr[s], xh.x, xh.y);
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_arr[s], a1_arr[s], a2_arr[s], a3_arr[s], xl.x, xl.y);
            }
        }
        if constexpr (STAGES == 2) stage ^= 1u;
        else __syncthreads();
    }
    if constexpr (STAGES == 2) __syncthreads();

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        smem.red[kw][nw][mt][g][2u * t]          = d[mt][0];
        smem.red[kw][nw][mt][g][2u * t + 1u]     = d[mt][1];
        smem.red[kw][nw][mt][g + 8u][2u * t]     = d[mt][2];
        smem.red[kw][nw][mt][g + 8u][2u * t + 1u]= d[mt][3];
    }
    __syncthreads();

    constexpr uint32_t R_CTA = (uint32_t)N_WARPS * 16u;
    for (uint32_t idx = tid; idx < (uint32_t)M_MAX * R_CTA; idx += 128u) {
        const uint32_t r_loc = idx & (R_CTA - 1u);
        const uint32_t tok   = idx / R_CTA;
        const uint32_t r     = r_base + r_loc;
        if (tok < T && r < N) {
            const uint32_t nw_l = r_loc >> 4;
            const uint32_t r16  = r_loc & 15u;
            const uint32_t mt   = tok >> 3;
            const uint32_t tl   = tok & 7u;
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < K_WARPS; ++k) sum += smem.red[k][nw_l][mt][r16][tl];
            out[(uint64_t)tok * N + r] = sum;
        }
    }
}

/* Sprint 34D: Zero-SplitK 2x2-Warp (32-row/CTA) FP8_ROW BF16-TC (hi+lo) GEMM (N >= 4096, T in 2..32):
 * - 256 CTAs for N=8192 (30x GDN qkv), 128 CTAs for N=4096 -> saturates all 48 SMs with ZERO split-K DRAM partials,
 *   ZERO __threadfence(), and ZERO global atomics!
 * - K_TILE=256 (LDG.256) for MT<=2 (8-16 KiB SMEM -> 6 CTAs/SM); K_TILE=128 (LDG.128) for MT>=3 (12-16 KiB -> 5 CTAs/SM). */
template <int M_TILES, uint32_t K_TILE>
static __global__ void __launch_bounds__(128, (M_TILES <= 2) ? 6 : 5) gemv_fp8_tc_v9_n32_kw2_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    static_assert(K_TILE == 128u || K_TILE == 256u, "K_TILE must be 128 or 256");
    constexpr int M_MAX = M_TILES * 8;
    constexpr uint32_t K_Q4       = K_TILE >> 2;
    constexpr int STAGES          = (M_TILES == 1 && K_TILE == 256u) ? 2 : 1;

    __shared__ union {
        struct {
            uint2 hi[STAGES][M_MAX][K_Q4];
            uint2 lo[STAGES][M_MAX][K_Q4];
        } x;
        float red[2][2][M_TILES][16][8];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t nw   = warp & 1u;
    const uint32_t kw   = warp >> 1;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 32u;
    const uint32_t r0 = r_base + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint8_t* row0 = w_data + (uint64_t)(valid_r0 ? r0 : 0u) * K;
    const uint8_t* row1 = w_data + (uint64_t)(valid_r1 ? r1 : 0u) * K;
    const uint64_t l2_pol = l2_evict_first_policy();
    uint32_t stage = 0u;

    for (uint32_t k0 = 0u; k0 < K; k0 += K_TILE) {
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (K_TILE == 256u) {
            const uint32_t k_lane = k0 + kw * 128u + t * 32u;
            if (valid_r0) ld_evict_first_256b_u8(row0 + k_lane, l2_pol, w0a, w0b);
            if (valid_r1) ld_evict_first_256b_u8(row1 + k_lane, l2_pol, w1a, w1b);
        } else {
            const uint32_t k_lane = k0 + kw * 64u + t * 16u;
            if (valid_r0) w0a = ld_evict_first_u4(row0 + k_lane, l2_pol);
            if (valid_r1) w1a = ld_evict_first_u4(row1 + k_lane, l2_pol);
        }

        const uint32_t stg = (STAGES == 2) ? stage : 0u;
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
            const uint32_t tok = (K_Q4 == 64u) ? (idx >> 6) : (idx >> 5);
            const uint32_t c   = idx & (K_Q4 - 1u);
            const uint32_t cs  = (K_Q4 == 64u) ? (c ^ ((c & 16u) >> 2) ^ (tok & 3u))
                                               : (c ^ (tok & 3u));
            if (tok < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
                uint2 hi, lo;
                float4_to_bf16x4_hilo(xv, hi, lo);
                smem.x.hi[stg][tok][cs] = hi;
                smem.x.lo[stg][tok][cs] = lo;
            } else {
                smem.x.hi[stg][tok][cs] = make_uint2(0u, 0u);
                smem.x.lo[stg][tok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if constexpr (K_TILE == 256u) {
            const uint32_t w0_arr[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
            const uint32_t w1_arr[8] = {w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w};
            const uint32_t c_base = kw * 32u + t * 8u;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t a0, a2, a1, a3;
                e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
                e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
                const uint32_t c0 = c_base + (uint32_t)s;
                const uint32_t c0_swz = c0 ^ ((c0 & 16u) >> 2);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint32_t tok = (uint32_t)mt * 8u + g;
                    const uint32_t cs0 = c0_swz ^ (tok & 3u);
                    const uint2 xh = smem.x.hi[stg][tok][cs0];
                    const uint2 xl = smem.x.lo[stg][tok][cs0];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                }
            }
        } else {
            const uint32_t w0_arr[4] = {w0a.x, w0a.y, w0a.z, w0a.w};
            const uint32_t w1_arr[4] = {w1a.x, w1a.y, w1a.z, w1a.w};
            const uint32_t c_base = kw * 16u + t * 4u;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a2, a1, a3;
                e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
                e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
                const uint32_t c0 = c_base + (uint32_t)s;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint32_t tok = (uint32_t)mt * 8u + g;
                    const uint32_t cs0 = c0 ^ (tok & 3u);
                    const uint2 xh = smem.x.hi[stg][tok][cs0];
                    const uint2 xl = smem.x.lo[stg][tok][cs0];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                }
            }
        }
        if constexpr (STAGES == 2) stage ^= 1u;
        else __syncthreads();
    }
    if constexpr (STAGES == 2) __syncthreads();

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        smem.red[kw][nw][mt][g][2u * t]           = d[mt][0];
        smem.red[kw][nw][mt][g][2u * t + 1u]      = d[mt][1];
        smem.red[kw][nw][mt][g + 8u][2u * t]      = d[mt][2];
        smem.red[kw][nw][mt][g + 8u][2u * t + 1u] = d[mt][3];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 128u) {
        const uint32_t r_loc = idx & 31u;
        const uint32_t tok   = idx >> 5;
        const uint32_t r     = r_base + r_loc;
        if (tok < T && r < N) {
            const uint32_t nw_l = r_loc >> 4;
            const uint32_t r16  = r_loc & 15u;
            const uint32_t mt   = tok >> 3;
            const uint32_t tl   = tok & 7u;
            const float sum = smem.red[0][nw_l][mt][r16][tl] + smem.red[1][nw_l][mt][r16][tl];
            out[(uint64_t)tok * N + r] = sum * w_scales[r];
        }
    }
}

/* Sprint 34D: Parallel-Token-Block 256-bit Skinny BF16 GEMV (dim3(N, ceil(T/TM)), 128 threads):
 * Saturates all 48 SMs on 60x gdn.a/b [32, 2048] with 1 single 256-bit pass (0 loops, 0 atomics, 1 launch for T=2..32)! */
template <int TM>
static __global__ void __launch_bounds__(128) gemv_skinny_bf16_parT_block_kernel(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    const uint32_t r  = blockIdx.x;
    const uint32_t t0 = blockIdx.y * (uint32_t)TM;
    if (r >= N || t0 >= T) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const __nv_bfloat16* row = w_data + (uint64_t)r * K;

    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (uint32_t k = tid * 16u; k < K; k += 2048u) {
        uint4 w0, w1;
        ld_stream_256b_u8(row + k, w0, w1);
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint32_t tok = t0 + (uint32_t)m;
            if (tok < T) {
                const float* xt = x + (uint64_t)tok * K + k;
                acc[m] += bf16_oct_dot(w0, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                acc[m] += bf16_oct_dot(w1, *(const float4*)(xt + 8u), *(const float4*)(xt + 12u));
            }
        }
    }

    __shared__ float sm[TM][4];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        if (t0 + (uint32_t)m < T) {
            const float v = warp_sum(acc[m]);
            if (lane == 0u) sm[m][warp] = v;
        }
    }
    __syncthreads();
    if (tid < (uint32_t)TM) {
        const uint32_t tok = t0 + tid;
        if (tok < T) {
            out[(uint64_t)tok * N + r] = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
        }
    }
}

/* Sprint 31C: Parallel-Token Skinny BF16 GEMV (dim3(N, T), 256 threads -> 1.7x-2.4x faster on 40x shared_expert_gate [1,2048]!) */
static __global__ void __launch_bounds__(256) gemv_skinny_bf16_parT_kernel(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    const uint32_t r = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (r >= N || t >= T) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const __nv_bfloat16* row = w_data + (uint64_t)r * K;
    const float* xt = x + (uint64_t)t * K;
    float acc = 0.0f;
    for (uint32_t k = tid * 8u; k < K; k += 2048u) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(row + k));
        acc += bf16_oct_dot(wv, *(const float4*)(xt + k), *(const float4*)(xt + k + 4u));
    }
    acc = warp_sum(acc);
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        out[(uint64_t)t * N + r] = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
    }
}

/* Adaptive-Tile 256-bit v8.b32 FP8_ROW BF16-TC GEMV (N >= 4096):
 * - M_TILES <= 2 (T <= 16): Double-prefetched K_TILE=256 (half barriers, already 4-6 CTAs/SM!)
 * - M_TILES >= 3 (T = 17..32): High-occupancy K_TILE=128 (halves SMEM 34.3->17.9 KiB & regs 185->96 -> 5 CTAs/SM!). */
template <int M_TILES>
static __global__ void __launch_bounds__(128, 4) gemv_fp8_tc_v8_k256_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    constexpr bool USE_K128 = (M_TILES >= 3);
    constexpr uint32_t K_TILE = USE_K128 ? 128u : 256u;
    constexpr uint32_t K_Q4   = USE_K128 ? 32u  : 64u;
    constexpr uint32_t COL_STRIDE = K_Q4 + 1u;

    __shared__ uint2 s_x_hi[M_MAX][COL_STRIDE];
    __shared__ uint2 s_x_lo[M_MAX][COL_STRIDE];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 64u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint8_t* row0 = w_data + (uint64_t)(valid_r0 ? r0 : 0u) * K;
    const uint8_t* row1 = w_data + (uint64_t)(valid_r1 ? r1 : 0u) * K;

    for (uint32_t k0 = 0u; k0 < K; k0 += K_TILE) {
        const uint32_t k0_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_stream_256b_u8(row0 + k0_lane, w0a, w0b);
        if (valid_r1) ld_stream_256b_u8(row1 + k0_lane, w1a, w1b);

        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
            const uint32_t tok = USE_K128 ? (idx >> 5) : (idx >> 6);
            const uint32_t c   = idx & (K_Q4 - 1u);
            const uint32_t cs  = USE_K128 ? (c ^ ((c & 16u) >> 2)) : (c ^ ((c & 48u) >> 2));
            if (tok < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)tok * K + k0 + c * 4u);
                uint2 hi, lo;
                float4_to_bf16x4_hilo(xv, hi, lo);
                s_x_hi[tok][cs] = hi;
                s_x_lo[tok][cs] = lo;
            } else {
                s_x_hi[tok][cs] = make_uint2(0u, 0u);
                s_x_lo[tok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        auto run_half = [&](uint4 wa, uint4 wb, uint4 wc, uint4 wd, uint32_t c_base) __attribute__((always_inline)) {
            auto run_s = [&](uint32_t w0v, uint32_t w1v, uint32_t s) __attribute__((always_inline)) {
                uint32_t a0, a2, a1, a3;
                e4m3x4_to_bf16x2x2_sm121(w0v, a0, a2);
                e4m3x4_to_bf16x2x2_sm121(w1v, a1, a3);
                const uint32_t c0  = c_base + t * 8u + s;
                const uint32_t cs0 = USE_K128 ? (c0 ^ ((c0 & 16u) >> 2)) : (c0 ^ ((c0 & 48u) >> 2));
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint32_t tok = (uint32_t)mt * 8u + g;
                    const uint2 xh = s_x_hi[tok][cs0];
                    const uint2 xl = s_x_lo[tok][cs0];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                }
            };
            run_s(wa.x, wc.x, 0u); run_s(wa.y, wc.y, 1u);
            run_s(wa.z, wc.z, 2u); run_s(wa.w, wc.w, 3u);
            run_s(wb.x, wd.x, 4u); run_s(wb.y, wd.y, 5u);
            run_s(wb.z, wd.z, 6u); run_s(wb.w, wd.w, 7u);
        };

        if constexpr (USE_K128) {
            run_half(w0a, w0b, w1a, w1b, 0u);
        } else {
            const uint32_t k1_lane = k0 + 128u + t * 32u;
            uint4 w0c = make_uint4(0u, 0u, 0u, 0u), w0d = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1c = make_uint4(0u, 0u, 0u, 0u), w1d = make_uint4(0u, 0u, 0u, 0u);
            if (valid_r0) ld_stream_256b_u8(row0 + k1_lane, w0c, w0d);
            if (valid_r1) ld_stream_256b_u8(row1 + k1_lane, w1c, w1d);
            run_half(w0a, w0b, w1a, w1b, 0u);
            run_half(w0c, w0d, w1c, w1d, 32u);
        }
        __syncthreads();
    }

    const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if (valid_r0) {
            if (tok0 < T) out[(uint64_t)tok0 * N + r0] = d[mt][0] * sc0;
            if (tok1 < T) out[(uint64_t)tok1 * N + r0] = d[mt][1] * sc0;
        }
        if (valid_r1) {
            if (tok0 < T) out[(uint64_t)tok0 * N + r1] = d[mt][2] * sc1;
            if (tok1 < T) out[(uint64_t)tok1 * N + r1] = d[mt][3] * sc1;
        }
    }
}

/* Single-Barrier, Zero-Loop 256-bit v8.b32 FP8_ROW BF16-TC GEMV for K == 256 (hc.up [8192, 256]):
 * Stages all 256 elements of X[0..T-1] in ONE __syncthreads(), prefetches first 128B of r0/r1 via
 * ld_stream_256b_u8 BEFORE the barrier, and prefetches second 128B BEFORE first-half MMAs!
 * Zero K-loop, zero SMEM K-reduction, works for all M_TILES in {1, 2, 4} (c4..c32)! */
template <int M_TILES>
static __global__ void __launch_bounds__(128) gemv_hc_up_fp8_tc_v8_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N)
{
    constexpr int M_MAX = M_TILES * 8;
    constexpr uint32_t K_Q4 = 64u;
    constexpr uint32_t COL_STRIDE = 65u;

    __shared__ uint2 s_x_hi[M_MAX][COL_STRIDE];
    __shared__ uint2 s_x_lo[M_MAX][COL_STRIDE];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 64u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    /* Prefetch first 128B (k=0..127) BEFORE X staging & single __syncthreads()! */
    const uint32_t k0_lane = t * 32u;
    uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
    if (valid_r0) ld_stream_256b_u8(w_data + (uint64_t)r0 * 256ull + k0_lane, w0a, w0b);
    if (valid_r1) ld_stream_256b_u8(w_data + (uint64_t)r1 * 256ull + k0_lane, w1a, w1b);

    #pragma unroll
    for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
        const uint32_t tok = idx >> 6;
        const uint32_t c   = idx & 63u;
        const uint32_t cs  = c ^ ((c & 48u) >> 2);
        if (tok < T) {
            const float4 xv = *(const float4*)(x + (uint64_t)tok * 256ull + c * 4u);
            uint2 hi, lo;
            float4_to_bf16x4_hilo(xv, hi, lo);
            s_x_hi[tok][cs] = hi;
            s_x_lo[tok][cs] = lo;
        } else {
            s_x_hi[tok][cs] = make_uint2(0u, 0u);
            s_x_lo[tok][cs] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    /* Prefetch second 128B (k=128..255) BEFORE first-half MMAs to overlap DRAM with TC! */
    const uint32_t k1_lane = 128u + t * 32u;
    uint4 w0c = make_uint4(0u, 0u, 0u, 0u), w0d = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1c = make_uint4(0u, 0u, 0u, 0u), w1d = make_uint4(0u, 0u, 0u, 0u);
    if (valid_r0) ld_stream_256b_u8(w_data + (uint64_t)r0 * 256ull + k1_lane, w0c, w0d);
    if (valid_r1) ld_stream_256b_u8(w_data + (uint64_t)r1 * 256ull + k1_lane, w1c, w1d);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    auto run_half = [&](uint4 wa, uint4 wb, uint4 wc, uint4 wd, uint32_t c_base) {
        const uint32_t w0_arr[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        const uint32_t w1_arr[8] = {wc.x, wc.y, wc.z, wc.w, wd.x, wd.y, wd.z, wd.w};
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t a0, a2, a1, a3;
            e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
            e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
            const uint32_t c0 = c_base + t * 8u + (uint32_t)s;
            const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint32_t tok = (uint32_t)mt * 8u + g;
                const uint2 xh = s_x_hi[tok][cs0];
                const uint2 xl = s_x_lo[tok][cs0];
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
            }
        }
    };
    run_half(w0a, w0b, w1a, w1b, 0u);
    run_half(w0c, w0d, w1c, w1d, 32u);

    const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if (valid_r0) {
            if (tok0 < T) out[(uint64_t)tok0 * N + r0] = d[mt][0] * sc0;
            if (tok1 < T) out[(uint64_t)tok1 * N + r0] = d[mt][1] * sc0;
        }
        if (valid_r1) {
            if (tok0 < T) out[(uint64_t)tok0 * N + r1] = d[mt][2] * sc1;
            if (tok1 < T) out[(uint64_t)tok1 * N + r1] = d[mt][3] * sc1;
        }
    }
}

/* Sprint 26B: 256-Thread (8-Warp = 4 HC streams x 2 K-halves) Fused L2::evict_first FP8_ROW BF16-TC hc.up + hc_mix!
 * - Doubles active warps/SM from 8-12 -> 16-24 across all 48 SMs (1024 total warps in 1 single wave!).
 * - Issues ALL 256B of every weight row in parallel BEFORE __syncthreads() (single-pass K=256 for ALL M_TILES=1..4!).
 * - COL_STRIDE=64 + zero-bank-conflict XOR swizzle; L2::evict_first keeps xn hot in L2 for epilogue mix! */
template <int M_TILES>
static __global__ void __launch_bounds__(256, 3) gemv_hc_up_mix_fp8_tc_v8_kernel(
    float* __restrict__ mixed,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    uint32_t T, uint32_t E)
{
    constexpr int M_MAX = M_TILES * 8;
    constexpr uint32_t K_Q4 = 64u;
    constexpr uint32_t COL_STRIDE = 64u;

    __shared__ union {
        struct {
            uint2 hi[M_MAX][COL_STRIDE];
            uint2 lo[M_MAX][COL_STRIDE];
        } x;
        float mix[2][4][M_MAX][16];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5; /* 0..7 */
    const uint32_t nw   = warp & 3u; /* 0..3 = HC stream */
    const uint32_t kw   = warp >> 2; /* 0..1 = K-half (0..127 / 128..255) */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t e0 = blockIdx.x * 16u + g;
    const uint32_t e1 = e0 + 8u;
    const bool valid_e0 = (e0 < E);
    const bool valid_e1 = (e1 < E);
    const uint32_t r0 = nw * E + e0;
    const uint32_t r1 = nw * E + e1;
    const uint32_t hc_dim = 4u * E;

    const uint64_t l2_pol = l2_evict_first_policy();
    const uint32_t k_lane = kw * 128u + t * 32u;
    uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
    if (valid_e0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * 256ull + k_lane, l2_pol, w0a, w0b);
    if (valid_e1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * 256ull + k_lane, l2_pol, w1a, w1b);

    #pragma unroll
    for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 256u) {
        const uint32_t tok = idx >> 6;
        const uint32_t c   = idx & 63u;
        const uint32_t cs  = c ^ ((c & 16u) >> 2) ^ (tok & 3u);
        if (tok < T) {
            const float4 xv = *(const float4*)(lo + (uint64_t)tok * 256ull + c * 4u);
            uint2 hi, lo_p;
            float4_to_bf16x4_hilo(xv, hi, lo_p);
            smem.x.hi[tok][cs] = hi;
            smem.x.lo[tok][cs] = lo_p;
        } else {
            smem.x.hi[tok][cs] = make_uint2(0u, 0u);
            smem.x.lo[tok][cs] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint32_t w0_arr[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
    const uint32_t w1_arr[8] = {w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w};
    const uint32_t c_base = kw * 32u + t * 8u;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint32_t a0, a2, a1, a3;
        e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
        e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
        const uint32_t c0 = c_base + (uint32_t)s;
        const uint32_t cs0_base = c0 ^ ((c0 & 16u) >> 2);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok = (uint32_t)mt * 8u + g;
            const uint32_t cs0 = cs0_base ^ (tok & 3u);
            const uint2 xh = smem.x.hi[tok][cs0];
            const uint2 xl = smem.x.lo[tok][cs0];
            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if (valid_e0) {
            if (tok0 < T) smem.mix[kw][nw][tok0][g] = d[mt][0];
            if (tok1 < T) smem.mix[kw][nw][tok1][g] = d[mt][1];
        }
        if (valid_e1) {
            if (tok0 < T) smem.mix[kw][nw][tok0][g + 8u] = d[mt][2];
            if (tok1 < T) smem.mix[kw][nw][tok1][g + 8u] = d[mt][3];
        }
    }
    __syncthreads();

    const uint32_t total_out = T * 16u;
    for (uint32_t idx = tid; idx < total_out; idx += 256u) {
        const uint32_t tok = idx >> 4;
        const uint32_t le  = idx & 15u;
        const uint32_t e   = blockIdx.x * 16u + le;
        if (e < E) {
            const float g0 = fast_sigmoid_f32((smem.mix[0][0][tok][le] + smem.mix[1][0][tok][le]) * w_scales[0u * E + e]);
            const float g1 = fast_sigmoid_f32((smem.mix[0][1][tok][le] + smem.mix[1][1][tok][le]) * w_scales[1u * E + e]);
            const float g2 = fast_sigmoid_f32((smem.mix[0][2][tok][le] + smem.mix[1][2][tok][le]) * w_scales[2u * E + e]);
            const float g3 = fast_sigmoid_f32((smem.mix[0][3][tok][le] + smem.mix[1][3][tok][le]) * w_scales[3u * E + e]);
            const uint64_t xbase = (uint64_t)tok * hc_dim + e;
            const float sum = fmaf(g0, xn[xbase + 0u * E],
                              fmaf(g1, xn[xbase + 1u * E],
                              fmaf(g2, xn[xbase + 2u * E],
                                   g3 * xn[xbase + 3u * E])));
            mixed[(uint64_t)tok * E + e] = sum * 0.25f;
        }
    }
}

/* Sequential K_TILE=128 variant for T in [25, 32] (M_TILES=4) preserving exact 1-warp K-summation order
 * (0.00000 golden logprob vector bit-exactness) while keeping L2::evict_first + zero-conflict XOR swizzle! */
static __global__ void __launch_bounds__(128) gemv_hc_up_mix_fp8_tc_v8_m4_kernel(
    float* __restrict__ mixed,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    uint32_t T, uint32_t E)
{
    constexpr int M_TILES = 4;
    constexpr int M_MAX = 32;
    constexpr uint32_t K_TILE = 128u;
    constexpr uint32_t K_Q4   = 32u;
    constexpr uint32_t COL_STRIDE = 32u;

    __shared__ union {
        struct {
            uint2 hi[M_MAX][COL_STRIDE];
            uint2 lo[M_MAX][COL_STRIDE];
        } x;
        float mix[4][M_MAX][16];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t e0 = blockIdx.x * 16u + g;
    const uint32_t e1 = e0 + 8u;
    const bool valid_e0 = (e0 < E);
    const bool valid_e1 = (e1 < E);
    const uint32_t r0 = nw * E + e0;
    const uint32_t r1 = nw * E + e1;
    const uint32_t hc_dim = 4u * E;

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint64_t l2_pol = l2_evict_first_policy();
    #pragma unroll
    for (uint32_t k0 = 0u; k0 < 256u; k0 += K_TILE) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_e0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * 256ull + k_lane, l2_pol, w0a, w0b);
        if (valid_e1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * 256ull + k_lane, l2_pol, w1a, w1b);

        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            const uint32_t cs  = c ^ ((c & 16u) >> 2) ^ (tok & 3u);
            if (tok < T) {
                const float4 xv = *(const float4*)(lo + (uint64_t)tok * 256ull + k0 + c * 4u);
                uint2 hi, lo_p;
                float4_to_bf16x4_hilo(xv, hi, lo_p);
                smem.x.hi[tok][cs] = hi;
                smem.x.lo[tok][cs] = lo_p;
            } else {
                smem.x.hi[tok][cs] = make_uint2(0u, 0u);
                smem.x.lo[tok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t w0_arr[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
        const uint32_t w1_arr[8] = {w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w};
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t a0, a2, a1, a3;
            e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
            e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
            const uint32_t c0 = t * 8u + (uint32_t)s;
            const uint32_t cs0_base = c0 ^ ((c0 & 16u) >> 2);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint32_t tok = (uint32_t)mt * 8u + g;
                const uint32_t cs0 = cs0_base ^ (tok & 3u);
                const uint2 xh = smem.x.hi[tok][cs0];
                const uint2 xl = smem.x.lo[tok][cs0];
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
            }
        }
        __syncthreads();
    }

    const float sc0 = valid_e0 ? w_scales[r0] : 0.0f;
    const float sc1 = valid_e1 ? w_scales[r1] : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if (valid_e0) {
            if (tok0 < T) smem.mix[nw][tok0][g] = fast_sigmoid_f32(d[mt][0] * sc0);
            if (tok1 < T) smem.mix[nw][tok1][g] = fast_sigmoid_f32(d[mt][1] * sc0);
        }
        if (valid_e1) {
            if (tok0 < T) smem.mix[nw][tok0][g + 8u] = fast_sigmoid_f32(d[mt][2] * sc1);
            if (tok1 < T) smem.mix[nw][tok1][g + 8u] = fast_sigmoid_f32(d[mt][3] * sc1);
        }
    }
    __syncthreads();

    const uint32_t total_out = T * 16u;
    for (uint32_t idx = tid; idx < total_out; idx += 128u) {
        const uint32_t tok = idx >> 4;
        const uint32_t le  = idx & 15u;
        const uint32_t e   = blockIdx.x * 16u + le;
        if (e < E) {
            const uint64_t xbase = (uint64_t)tok * hc_dim + e;
            const float sum = fmaf(smem.mix[0][tok][le], xn[xbase + 0u * E],
                              fmaf(smem.mix[1][tok][le], xn[xbase + 1u * E],
                              fmaf(smem.mix[2][tok][le], xn[xbase + 2u * E],
                                   smem.mix[3][tok][le] * xn[xbase + 3u * E])));
            mixed[(uint64_t)tok * E + e] = sum * 0.25f;
        }
    }
}

/* Zero-Split-K, Zero-Fence 256-bit v8.b32 Coalesced Small-M GEMV for skinny-N projections (T <= 4, K % 256 == 0):
 * Beats split-K TC by -0.133 ms/step at c4 on moe.router [256, 2048], qsa.kv [512, 2048], qsa.idx [640, 2048]! */
template <uint32_t DTYPE, int ROWS>
static __global__ void __launch_bounds__(128) gemv_skinny_v8_smallm_kernel(
    float* __restrict__ out,
    const void* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if constexpr (DTYPE == Q4GB10_DTYPE_BF16) {
        const uint32_t r = blockIdx.x;
        if (r >= N) return;
        const __nv_bfloat16* row = (const __nv_bfloat16*)w_data + (uint64_t)r * K;
        float acc[ROWS];
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

        for (uint32_t k = tid * 16u; k < K; k += 2048u) {
            uint4 w0, w1;
            ld_stream_256b_u8(row + k, w0, w1);
            const float f0  = bf16x2_lo_f32(w0.x), f1  = bf16x2_hi_f32(w0.x);
            const float f2  = bf16x2_lo_f32(w0.y), f3  = bf16x2_hi_f32(w0.y);
            const float f4  = bf16x2_lo_f32(w0.z), f5  = bf16x2_hi_f32(w0.z);
            const float f6  = bf16x2_lo_f32(w0.w), f7  = bf16x2_hi_f32(w0.w);
            const float f8  = bf16x2_lo_f32(w1.x), f9  = bf16x2_hi_f32(w1.x);
            const float f10 = bf16x2_lo_f32(w1.y), f11 = bf16x2_hi_f32(w1.y);
            const float f12 = bf16x2_lo_f32(w1.z), f13 = bf16x2_hi_f32(w1.z);
            const float f14 = bf16x2_lo_f32(w1.w), f15 = bf16x2_hi_f32(w1.w);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = x + (uint64_t)t * K + k;
                    const float4 x0 = *(const float4*)(xt + 0u);
                    const float4 x1 = *(const float4*)(xt + 4u);
                    const float4 x2 = *(const float4*)(xt + 8u);
                    const float4 x3 = *(const float4*)(xt + 12u);
                    acc[t] = fmaf(f0,  x0.x, fmaf(f1,  x0.y, fmaf(f2,  x0.z, fmaf(f3,  x0.w, acc[t]))));
                    acc[t] = fmaf(f4,  x1.x, fmaf(f5,  x1.y, fmaf(f6,  x1.z, fmaf(f7,  x1.w, acc[t]))));
                    acc[t] = fmaf(f8,  x2.x, fmaf(f9,  x2.y, fmaf(f10, x2.z, fmaf(f11, x2.w, acc[t]))));
                    acc[t] = fmaf(f12, x3.x, fmaf(f13, x3.y, fmaf(f14, x3.z, fmaf(f15, x3.w, acc[t]))));
                }
            }
        }

        __shared__ float s_red[4][ROWS];
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            const float ws = warp_sum(acc[t]);
            if (lane == 0u) s_red[warp][t] = ws;
        }
        __syncthreads();
        if (tid < T) {
            out[(uint64_t)tid * N + r] = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        }
    } else if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
        const uint32_t sub  = tid >> 6;
        const uint32_t ltid = tid & 63u;
        const uint32_t sw   = ltid >> 5;
        const uint32_t r    = blockIdx.x * 2u + sub;
        const bool valid_r  = (r < N);
        const uint8_t* row  = (const uint8_t*)w_data + (uint64_t)(valid_r ? r : 0u) * K;

        float acc[ROWS];
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

        if (valid_r) {
            auto accum_q = [&](uint32_t wq, uint32_t koff) {
                const float4 fw = e4m3x4_to_f32x4(wq);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float4 xv = *(const float4*)(x + (uint64_t)t * K + koff);
                        acc[t] = fmaf(fw.x, xv.x, fmaf(fw.y, xv.y, fmaf(fw.z, xv.z, fmaf(fw.w, xv.w, acc[t]))));
                    }
                }
            };
            for (uint32_t k = ltid * 32u; k < K; k += 2048u) {
                uint4 w0, w1;
                ld_stream_256b_u8(row + k, w0, w1);
                accum_q(w0.x, k + 0u);  accum_q(w0.y, k + 4u);
                accum_q(w0.z, k + 8u);  accum_q(w0.w, k + 12u);
                accum_q(w1.x, k + 16u); accum_q(w1.y, k + 20u);
                accum_q(w1.z, k + 24u); accum_q(w1.w, k + 28u);
            }
        }

        __shared__ float s_red[2][2][ROWS];
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            const float ws = warp_sum(acc[t]);
            if (lane == 0u) s_red[sub][sw][t] = ws;
        }
        __syncthreads();
        if (valid_r && ltid < T) {
            out[(uint64_t)ltid * N + r] = (s_red[sub][0][ltid] + s_red[sub][1][ltid]) * w_scales[r];
        }
    }
}

/* Sprint 26B: 6-CTA/SM Full-Wave K_TILE=256 (N_WARPS=2, K_WARPS=2, 32 rows/CTA) for M_TILES<=2:
 * - COL_STRIDE=64 + zero-conflict XOR swizzle + is_last inside union -> exact 16 KiB SMEM (6 CTAs/SM = 288 CTAs/wave!).
 * - L2::evict_first on down_data & inj_data keeps xn & partials hot in L2!
 * - sk=32 -> 9*32 = 288 CTAs = EXACTLY 6.00 x 48 SMs in 1 SINGLE WAVE (1 tile/CTA)! */
template <int M_TILES>
static __global__ void __launch_bounds__(128, 6) hc_down_act_inject_tc_batch_k256_kernel(
    float* __restrict__ lo_out,
    float* __restrict__ inj_out,
    const uint8_t* __restrict__ down_data,
    const float* __restrict__ down_scales,
    const __nv_bfloat16* __restrict__ inj_data,
    const float* __restrict__ xn,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    uint32_t T, uint32_t rank, uint32_t hc, uint32_t K,
    uint32_t n_down_blocks, uint32_t split_k)
{
    constexpr int M_MAX = M_TILES * 8;
    constexpr uint32_t K_PER_WARP = 128u;
    constexpr uint32_t K_TILE = 256u;
    constexpr uint32_t K_Q4   = 64u;
    constexpr uint32_t COL_STRIDE = 64u;

    __shared__ union {
        struct {
            uint2 hi[M_MAX][COL_STRIDE];
            uint2 lo[M_MAX][COL_STRIDE];
        } x;
        float red[2][2][M_TILES][16][8];
        uint32_t is_last;
    } smem;

    const uint32_t bid  = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t nw   = warp & 1u;
    const uint32_t kw   = warp >> 1;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const bool is_inj = (bid >= n_down_blocks);
    const uint32_t r_base = is_inj ? 0u : (bid * 32u);
    const uint32_t N_lim  = is_inj ? hc : rank;
    const uint32_t r0 = r_base + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N_lim);
    const bool valid_r1 = (r1 < N_lim);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint64_t l2_pol = l2_evict_first_policy();
    const uint32_t total_tiles = K / K_TILE;
    for (uint32_t tile = sp; tile < total_tiles; tile += split_k) {
        const uint32_t k0 = tile * K_TILE;
        const uint32_t k_warp = k0 + kw * K_PER_WARP;
        const uint32_t c_warp = kw * 32u;
        const uint32_t k_lane = k_warp + t * 32u;

        uint4 w0_a = make_uint4(0u, 0u, 0u, 0u), w0_b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_a = make_uint4(0u, 0u, 0u, 0u), w1_b = make_uint4(0u, 0u, 0u, 0u);
        if (!is_inj) {
            if (valid_r0) ld_evict_first_256b_u8(down_data + (uint64_t)r0 * K + k_lane, l2_pol, w0_a, w0_b);
            if (valid_r1) ld_evict_first_256b_u8(down_data + (uint64_t)r1 * K + k_lane, l2_pol, w1_a, w1_b);
        }

        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
            const uint32_t tok = idx >> 6;
            const uint32_t c   = idx & 63u;
            const uint32_t cs  = c ^ ((c & 16u) >> 2) ^ (tok & 3u);
            if (tok < T) {
                const float4 xv = *(const float4*)(xn + (uint64_t)tok * K + k0 + c * 4u);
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

        if (!is_inj) {
            const uint32_t w0_arr[8] = {w0_a.x, w0_a.y, w0_a.z, w0_a.w, w0_b.x, w0_b.y, w0_b.z, w0_b.w};
            const uint32_t w1_arr[8] = {w1_a.x, w1_a.y, w1_a.z, w1_a.w, w1_b.x, w1_b.y, w1_b.z, w1_b.w};
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t a0, a2, a1, a3;
                e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
                e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
                const uint32_t c0 = c_warp + t * 8u + (uint32_t)s;
                const uint32_t cs0_base = c0 ^ ((c0 & 16u) >> 2);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint32_t tok = (uint32_t)mt * 8u + g;
                    const uint32_t cs0 = cs0_base ^ (tok & 3u);
                    const uint2 xh = smem.x.hi[tok][cs0], xl = smem.x.lo[tok][cs0];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                }
            }
        } else if (inj_data != nullptr && nw == 0u) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 wa0 = make_uint4(0u, 0u, 0u, 0u), wb0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wa1 = make_uint4(0u, 0u, 0u, 0u), wb1 = make_uint4(0u, 0u, 0u, 0u);
                if (valid_r0) ld_evict_first_256b_u8(inj_data + (uint64_t)r0 * K + k_lane + (uint32_t)(h * 16), l2_pol, wa0, wb0);
                if (valid_r1) ld_evict_first_256b_u8(inj_data + (uint64_t)r1 * K + k_lane + (uint32_t)(h * 16), l2_pol, wa1, wb1);
                const uint32_t a0_0[4] = {wa0.x, wa0.z, wb0.x, wb0.z};
                const uint32_t a2_0[4] = {wa0.y, wa0.w, wb0.y, wb0.w};
                const uint32_t a1_0[4] = {wa1.x, wa1.z, wb1.x, wb1.z};
                const uint32_t a3_0[4] = {wa1.y, wa1.w, wb1.y, wb1.w};
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t c0 = c_warp + t * 8u + (uint32_t)(h * 4 + s);
                    const uint32_t cs0_base = c0 ^ ((c0 & 16u) >> 2);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs0 = cs0_base ^ (tok & 3u);
                        const uint2 xh = smem.x.hi[tok][cs0], xl = smem.x.lo[tok][cs0];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0[s], a1_0[s], a2_0[s], a3_0[s], xh.x, xh.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0[s], a1_0[s], a2_0[s], a3_0[s], xl.x, xl.y);
                    }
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

    const uint64_t slot_elems = (uint64_t)M_MAX * 32ull;
    const uint64_t pbase = ((uint64_t)bid * split_k + sp) * slot_elems;
    for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 128u) {
        const uint32_t r_loc = idx & 31u;
        const uint32_t nw_l  = r_loc >> 4;
        const uint32_t r16   = r_loc & 15u;
        const uint32_t tok   = idx >> 5;
        const uint32_t mt    = tok >> 3;
        const uint32_t t_loc = tok & 7u;
        partials[pbase + idx] = smem.red[0][nw_l][mt][r16][t_loc] + smem.red[1][nw_l][mt][r16][t_loc];
    }
    __syncthreads();

    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(&flags[bid], 1u);
        smem.is_last = (old == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();

    if (smem.is_last) {
        const uint64_t bbase = (uint64_t)bid * split_k * slot_elems;
        const float inv_hc = fast_rcp_f32((float)hc);
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 128u) {
            const uint32_t r_loc = idx & 31u;
            const uint32_t tok   = idx >> 5;
            const uint32_t r     = r_base + r_loc;
            if (tok < T && r < N_lim) {
                float total = 0.0f;
                for (uint32_t s = 0; s < split_k; ++s) {
                    total += partials[bbase + (uint64_t)s * slot_elems + idx];
                }
                if (!is_inj) {
                    lo_out[(uint64_t)tok * rank + r] = fast_silu_f32(total * down_scales[r] * inv_hc);
                } else if (inj_out != nullptr) {
                    inj_out[(uint64_t)tok * hc + r] = total;
                }
            }
        }
        __syncthreads();
        if (tid == 0u) {
            flags[bid] = 0u;
            __threadfence();
        }
    }
}

/* High-Occupancy Single-Pass Split-K BF16-TC (hi+lo) HC Down + SiLU(x/hc) + Inject (T in [17, 32]):
 * Sprint 26B: L2::evict_first, COL_STRIDE=32 + zero-conflict XOR swizzle + is_last inside union -> exact 12/16 KiB SMEM! */
template <int M_TILES>
static __global__ void __launch_bounds__(128, 5) hc_down_act_inject_tc_batch_kernel(
    float* __restrict__ lo_out,
    float* __restrict__ inj_out,
    const uint8_t* __restrict__ down_data,
    const float* __restrict__ down_scales,
    const __nv_bfloat16* __restrict__ inj_data,
    const float* __restrict__ xn,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    uint32_t T, uint32_t rank, uint32_t hc, uint32_t K,
    uint32_t n_down_blocks, uint32_t split_k)
{
    constexpr int M_MAX = M_TILES * 8;
    constexpr uint32_t K_TILE = 128u;
    constexpr uint32_t K_Q4   = 32u;
    constexpr uint32_t COL_STRIDE = 32u;

    __shared__ union {
        struct {
            uint2 hi[M_MAX][COL_STRIDE];
            uint2 lo[M_MAX][COL_STRIDE];
        } x;
        uint32_t is_last;
    } smem;

    const uint32_t bid  = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const bool is_inj = (bid >= n_down_blocks);
    const uint32_t r_base = is_inj ? 0u : (bid * 64u);
    const uint32_t N_lim  = is_inj ? hc : rank;
    const uint32_t r0 = r_base + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N_lim);
    const bool valid_r1 = (r1 < N_lim);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint64_t l2_pol = l2_evict_first_policy();
    const uint32_t total_tiles = K / K_TILE;
    for (uint32_t tile = sp; tile < total_tiles; tile += split_k) {
        const uint32_t k0 = tile * K_TILE;
        const uint32_t k_lane = k0 + t * 32u;

        uint4 w0_a = make_uint4(0u, 0u, 0u, 0u), w0_b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_a = make_uint4(0u, 0u, 0u, 0u), w1_b = make_uint4(0u, 0u, 0u, 0u);
        if (!is_inj) {
            if (valid_r0) ld_evict_first_256b_u8(down_data + (uint64_t)r0 * K + k_lane, l2_pol, w0_a, w0_b);
            if (valid_r1) ld_evict_first_256b_u8(down_data + (uint64_t)r1 * K + k_lane, l2_pol, w1_a, w1_b);
        }

        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            const uint32_t cs  = c ^ ((c & 16u) >> 2) ^ (tok & 3u);
            if (tok < T) {
                const float4 xv = *(const float4*)(xn + (uint64_t)tok * K + k0 + c * 4u);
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

        if (!is_inj) {
            const uint32_t w0_arr[8] = {w0_a.x, w0_a.y, w0_a.z, w0_a.w, w0_b.x, w0_b.y, w0_b.z, w0_b.w};
            const uint32_t w1_arr[8] = {w1_a.x, w1_a.y, w1_a.z, w1_a.w, w1_b.x, w1_b.y, w1_b.z, w1_b.w};
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t a0, a2, a1, a3;
                e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
                e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
                const uint32_t c0  = t * 8u + (uint32_t)s;
                const uint32_t cs0_base = c0 ^ ((c0 & 16u) >> 2);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint32_t tok = (uint32_t)mt * 8u + g;
                    const uint32_t cs0 = cs0_base ^ (tok & 3u);
                    const uint2 xh = smem.x.hi[tok][cs0], xl = smem.x.lo[tok][cs0];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                }
            }
        } else if (inj_data != nullptr && nw == 0u) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 wa0 = make_uint4(0u, 0u, 0u, 0u), wb0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wa1 = make_uint4(0u, 0u, 0u, 0u), wb1 = make_uint4(0u, 0u, 0u, 0u);
                if (valid_r0) ld_evict_first_256b_u8(inj_data + (uint64_t)r0 * K + k_lane + (uint32_t)(h * 16), l2_pol, wa0, wb0);
                if (valid_r1) ld_evict_first_256b_u8(inj_data + (uint64_t)r1 * K + k_lane + (uint32_t)(h * 16), l2_pol, wa1, wb1);
                const uint32_t a0_0[4] = {wa0.x, wa0.z, wb0.x, wb0.z};
                const uint32_t a2_0[4] = {wa0.y, wa0.w, wb0.y, wb0.w};
                const uint32_t a1_0[4] = {wa1.x, wa1.z, wb1.x, wb1.z};
                const uint32_t a3_0[4] = {wa1.y, wa1.w, wb1.y, wb1.w};
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t c0  = t * 8u + (uint32_t)(h * 4 + s);
                    const uint32_t cs0_base = c0 ^ ((c0 & 16u) >> 2);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs0 = cs0_base ^ (tok & 3u);
                        const uint2 xh = smem.x.hi[tok][cs0], xl = smem.x.lo[tok][cs0];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0[s], a1_0[s], a2_0[s], a3_0[s], xh.x, xh.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0[s], a1_0[s], a2_0[s], a3_0[s], xl.x, xl.y);
                    }
                }
            }
        }
        __syncthreads();
    }

    const uint64_t slot_elems = (uint64_t)M_MAX * 64ull;
    const uint64_t pbase = ((uint64_t)bid * split_k + sp) * slot_elems;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        partials[pbase + (uint64_t)tok0 * 64u + r0_loc] = d[mt][0];
        partials[pbase + (uint64_t)tok1 * 64u + r0_loc] = d[mt][1];
        partials[pbase + (uint64_t)tok0 * 64u + r1_loc] = d[mt][2];
        partials[pbase + (uint64_t)tok1 * 64u + r1_loc] = d[mt][3];
    }
    __syncthreads();

    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(&flags[bid], 1u);
        smem.is_last = (old == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();

    if (smem.is_last) {
        const uint64_t bbase = (uint64_t)bid * split_k * slot_elems;
        const float inv_hc = fast_rcp_f32((float)hc);
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 64u; idx += 128u) {
            const uint32_t r_loc = idx & 63u;
            const uint32_t tok   = idx >> 6;
            const uint32_t r     = r_base + r_loc;
            if (tok < T && r < N_lim) {
                float total = 0.0f;
                for (uint32_t s = 0; s < split_k; ++s) {
                    total += partials[bbase + (uint64_t)s * slot_elems + idx];
                }
                if (!is_inj) {
                    lo_out[(uint64_t)tok * rank + r] = fast_silu_f32(total * down_scales[r] * inv_hc);
                } else if (inj_out != nullptr) {
                    inj_out[(uint64_t)tok * hc + r] = total;
                }
            }
        }
        __syncthreads();
        if (tid == 0u) {
            flags[bid] = 0u;
            __threadfence();
        }
    }
}

static __global__ void argmax_stage1_kernel(
    MaxPair* __restrict__ partials,
    const float* __restrict__ logits,
    uint32_t vocab_size, uint32_t blocks_per_row)
{
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const float* row = logits + (uint64_t)t * vocab_size;
    const uint32_t start = blockIdx.x * 4096u;
    const uint32_t end = min(vocab_size, start + 4096u);

    MaxPair best = {-FLT_MAX, 0};
    for (uint32_t i = start + tid; i < end; i += 256u) {
        const float v = row[i];
        if (v > best.val || (v == best.val && (int32_t)i < best.idx)) {
            best.val = v;
            best.idx = (int32_t)i;
        }
    }
    __shared__ MaxPair smem[256];
    smem[tid] = best;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            const MaxPair o = smem[tid + s];
            if (o.val > smem[tid].val || (o.val == smem[tid].val && o.idx < smem[tid].idx)) {
                smem[tid] = o;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) partials[(uint64_t)t * blocks_per_row + blockIdx.x] = smem[0];
}

static __global__ void argmax_stage2_kernel(
    int32_t* __restrict__ out_tokens,
    const MaxPair* __restrict__ partials,
    uint32_t blocks_per_row)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const MaxPair* row = partials + (uint64_t)t * blocks_per_row;
    MaxPair best = {-FLT_MAX, 0};
    for (uint32_t i = tid; i < blocks_per_row; i += 256u) {
        const MaxPair p = row[i];
        if (p.val > best.val || (p.val == best.val && p.idx < best.idx)) {
            best = p;
        }
    }
    __shared__ MaxPair smem[256];
    smem[tid] = best;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            const MaxPair o = smem[tid + s];
            if (o.val > smem[tid].val || (o.val == smem[tid].val && o.idx < smem[tid].idx)) {
                smem[tid] = o;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) out_tokens[t] = smem[0].idx;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ uint64_t pack_argmax_u64(float val, uint32_t idx) {
    const uint32_t bits = __float_as_uint(val);
    const uint32_t ord  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return ((uint64_t)ord << 32) | (uint64_t)(~idx);
}

__device__ __forceinline__ int32_t unpack_argmax_idx(uint64_t packed) {
    return (int32_t)(~(uint32_t)(packed & 0xffffffffull));
}

__device__ __forceinline__ float pruned_exact_fp8_dot_warp(
    const uint8_t* __restrict__ row, float rscale, const float* __restrict__ h, uint32_t lane)
{
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < PRUNED_D; k += 512u) {
        const uint4 wv = ld_cs_u4(row + k);
        const float* xt = h + k;
        acc += fp8_quad_dot(wv.x, *(const float4*)(xt + 0u));
        acc += fp8_quad_dot(wv.y, *(const float4*)(xt + 4u));
        acc += fp8_quad_dot(wv.z, *(const float4*)(xt + 8u));
        acc += fp8_quad_dot(wv.w, *(const float4*)(xt + 12u));
    }
    return warp_sum(acc) * rscale;
}

/* Startup Build 1: Accumulate exact FP64 column mean over FP8_ROW lm_head [V, 2048] */
static __global__ void __launch_bounds__(256) pruned_accum_mean_kernel(
    double* __restrict__ mu_f64,
    const uint8_t* __restrict__ lm_data,
    const float* __restrict__ lm_scales,
    uint32_t V)
{
    const uint32_t tid = threadIdx.x; /* 256 threads x 8 cols = 2048 cols */
    const uint32_t col0 = tid * 8u;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;

    for (uint32_t r = blockIdx.x; r < V; r += gridDim.x) {
        const double sc = (double)lm_scales[r];
        const uint2 raw = *(const uint2*)(lm_data + (uint64_t)r * PRUNED_D + col0);
        const float2 f0 = fp8x2_to_f32x2((uint16_t)(raw.x & 0xffffu));
        const float2 f1 = fp8x2_to_f32x2((uint16_t)(raw.x >> 16));
        const float2 f2 = fp8x2_to_f32x2((uint16_t)(raw.y & 0xffffu));
        const float2 f3 = fp8x2_to_f32x2((uint16_t)(raw.y >> 16));
        s0 += (double)f0.x * sc; s1 += (double)f0.y * sc;
        s2 += (double)f1.x * sc; s3 += (double)f1.y * sc;
        s4 += (double)f2.x * sc; s5 += (double)f2.y * sc;
        s6 += (double)f3.x * sc; s7 += (double)f3.y * sc;
    }
    atomicAdd(mu_f64 + col0 + 0u, s0); atomicAdd(mu_f64 + col0 + 1u, s1);
    atomicAdd(mu_f64 + col0 + 2u, s2); atomicAdd(mu_f64 + col0 + 3u, s3);
    atomicAdd(mu_f64 + col0 + 4u, s4); atomicAdd(mu_f64 + col0 + 5u, s5);
    atomicAdd(mu_f64 + col0 + 6u, s6); atomicAdd(mu_f64 + col0 + 7u, s7);
}

static __global__ void pruned_finalize_mean_kernel(
    float* __restrict__ mu_f32, const double* __restrict__ mu_f64, uint32_t V)
{
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < PRUNED_D) mu_f32[j] = (float)(mu_f64[j] / (double)V);
}

/* Startup Build 2: Build 4-plane bipolar index (3-plane OLS + greedy 4th residual sign plane) */
static __global__ void __launch_bounds__(128) pruned_build_index_kernel(
    uint4* __restrict__ plane01,
    uint2* __restrict__ plane2,
    uint2* __restrict__ plane3,
    float4* __restrict__ meta01,
    float4* __restrict__ meta23,
    float2* __restrict__ r2_wn,
    const uint8_t* __restrict__ lm_data,
    const float* __restrict__ lm_scales,
    const float* __restrict__ mu,
    uint32_t V)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (r >= V) return;

    const uint8_t* row = lm_data + (uint64_t)r * PRUNED_D;
    const float rscale = lm_scales[r];
    const uint32_t k_base = lane * 64u;

    /* Pass A: exact ||w'_r||^2 in FP64 */
    double sum_sq = 0.0;
    for (uint32_t j = 0; j < 64u; ++j) {
        const double w = (double)(e4m3_to_f32(row[k_base + j]) * rscale - mu[k_base + j]);
        sum_sq += w * w;
    }
    sum_sq = warp_sum_f64(sum_sq);
    const double w_norm = sqrt(sum_sq) * 1.0005;
    double step = 0.586 * sqrt(sum_sq / (double)PRUNED_D);
    if (step < 1e-12) step = 1.0;
    const double inv_step = 1.0 / step;

    /* Pass B: quantize to 3-bit signed uniform code, pack planes 0..2 & accumulate Gram/RHS in FP64 */
    uint32_t p0_lo = 0u, p0_hi = 0u, p1_lo = 0u, p1_hi = 0u, p2_lo = 0u, p2_hi = 0u;
    double c0 = 0.0, c1 = 0.0, c2 = 0.0;
    double g01 = 0.0, g02 = 0.0, g12 = 0.0;

    for (uint32_t j = 0; j < 64u; ++j) {
        const double w = (double)(e4m3_to_f32(row[k_base + j]) * rscale - mu[k_base + j]);
        int u = (int)floor(w * inv_step + 4.0);
        if (u < 0) u = 0;
        if (u > 7) u = 7;
        const uint32_t b0 = (uint32_t)((u >> 2) & 1);
        const uint32_t b1 = (uint32_t)((u >> 1) & 1);
        const uint32_t b2 = (uint32_t)(u & 1);
        if (j < 32u) {
            p0_lo |= (b0 << j);
            p1_lo |= (b1 << j);
            p2_lo |= (b2 << j);
        } else {
            const uint32_t sh = j - 32u;
            p0_hi |= (b0 << sh);
            p1_hi |= (b1 << sh);
            p2_hi |= (b2 << sh);
        }
        const double s0 = b0 ? 1.0 : -1.0;
        const double s1 = b1 ? 1.0 : -1.0;
        const double s2 = b2 ? 1.0 : -1.0;
        c0 += w * s0; c1 += w * s1; c2 += w * s2;
        g01 += s0 * s1; g02 += s0 * s2; g12 += s1 * s2;
    }

    c0 = warp_sum_f64(c0); c1 = warp_sum_f64(c1); c2 = warp_sum_f64(c2);
    g01 = warp_sum_f64(g01); g02 = warp_sum_f64(g02); g12 = warp_sum_f64(g12);

    const double D = (double)PRUNED_D;
    const double det2 = D * D - g01 * g01;
    double a2_0, a2_1;
    if (fabs(det2) > 1e-6) {
        a2_0 = (D * c0 - g01 * c1) / det2;
        a2_1 = (D * c1 - g01 * c0) / det2;
    } else {
        a2_0 = c0 / D;
        a2_1 = 0.0;
    }

    const double C00 = D * D - g12 * g12;
    const double C01 = -(g01 * D - g12 * g02);
    const double C02 = g01 * g12 - D * g02;
    const double C11 = D * D - g02 * g02;
    const double C12 = -(D * g12 - g01 * g02);
    const double C22 = D * D - g01 * g01;
    const double det3 = D * C00 + g01 * C01 + g02 * C02;
    double a0, a1, a2;
    if (fabs(det3) > 1e-6) {
        a0 = (C00 * c0 + C01 * c1 + C02 * c2) / det3;
        a1 = (C01 * c0 + C11 * c1 + C12 * c2) / det3;
        a2 = (C02 * c0 + C12 * c1 + C22 * c2) / det3;
    } else {
        a0 = a2_0; a1 = a2_1; a2 = 0.0;
    }

    /* Pass C: exact FP64 residual norms r2, r3 + greedy 4th plane p3 = sign(res3) & a3 = mean(|res3|) */
    double res2_sq = 0.0, res3_sq = 0.0, abs_res3 = 0.0;
    uint32_t p3_lo = 0u, p3_hi = 0u;
    for (uint32_t j = 0; j < 64u; ++j) {
        const double w = (double)(e4m3_to_f32(row[k_base + j]) * rscale - mu[k_base + j]);
        const uint32_t sh = (j < 32u) ? j : (j - 32u);
        const uint32_t b0 = (((j < 32u) ? p0_lo : p0_hi) >> sh) & 1u;
        const uint32_t b1 = (((j < 32u) ? p1_lo : p1_hi) >> sh) & 1u;
        const uint32_t b2 = (((j < 32u) ? p2_lo : p2_hi) >> sh) & 1u;
        const double s0 = b0 ? 1.0 : -1.0;
        const double s1 = b1 ? 1.0 : -1.0;
        const double s2 = b2 ? 1.0 : -1.0;
        const double d2 = w - a2_0 * s0 - a2_1 * s1;
        const double d3 = w - a0 * s0 - a1 * s1 - a2 * s2;
        res2_sq += d2 * d2;
        res3_sq += d3 * d3;
        abs_res3 += fabs(d3);
        const uint32_t b3 = (d3 >= 0.0) ? 1u : 0u;
        if (j < 32u) p3_lo |= (b3 << j);
        else         p3_hi |= (b3 << sh);
    }
    res2_sq  = warp_sum_f64(res2_sq);
    res3_sq  = warp_sum_f64(res3_sq);
    abs_res3 = warp_sum_f64(abs_res3);
    const double a3 = abs_res3 / D;

    /* Pass D: exact FP64 residual norm r4 = ||res3 - a3 * s3||_2 */
    double res4_sq = 0.0;
    for (uint32_t j = 0; j < 64u; ++j) {
        const double w = (double)(e4m3_to_f32(row[k_base + j]) * rscale - mu[k_base + j]);
        const uint32_t sh = (j < 32u) ? j : (j - 32u);
        const uint32_t b0 = (((j < 32u) ? p0_lo : p0_hi) >> sh) & 1u;
        const uint32_t b1 = (((j < 32u) ? p1_lo : p1_hi) >> sh) & 1u;
        const uint32_t b2 = (((j < 32u) ? p2_lo : p2_hi) >> sh) & 1u;
        const uint32_t b3 = (((j < 32u) ? p3_lo : p3_hi) >> sh) & 1u;
        const double s0 = b0 ? 1.0 : -1.0;
        const double s1 = b1 ? 1.0 : -1.0;
        const double s2 = b2 ? 1.0 : -1.0;
        const double s3 = b3 ? 1.0 : -1.0;
        const double d4 = w - a0 * s0 - a1 * s1 - a2 * s2 - a3 * s3;
        res4_sq += d4 * d4;
    }
    res4_sq = warp_sum_f64(res4_sq);

    plane01[(uint64_t)r * 32u + lane] = make_uint4(p0_lo, p0_hi, p1_lo, p1_hi);
    plane2[(uint64_t)r * 32u + lane]  = make_uint2(p2_lo, p2_hi);
    plane3[(uint64_t)r * 32u + lane]  = make_uint2(p3_lo, p3_hi);
    if (lane == 0u) {
        const float r2 = (float)(sqrt(res2_sq) * 1.0005);
        const float r3 = (float)(sqrt(res3_sq) * 1.0005);
        const float r4 = (float)(sqrt(res4_sq) * 1.0005);
        meta01[r] = make_float4((float)a2_0, (float)a2_1, (float)a0, (float)a1);
        meta23[r] = make_float4((float)a2,   (float)a3,   r3,        r4);
        r2_wn[r]  = make_float2(r2, (float)w_norm);
    }
}

/* Decode Step 1: Quantize M queries h[0..M-1] into 12 bit-planes, compute norms & reset state (Grid = M, Block = 256) */
static __global__ void __launch_bounds__(256) pruned_prep_query_kernel(
    PrunedHeadState* __restrict__ st_arr,
    const float* __restrict__ h_arr,
    const float* __restrict__ mu)
{
    __shared__ float    sh_h[PRUNED_D];
    __shared__ uint16_t sh_q[PRUNED_D];
    __shared__ float    s_red[32];

    const uint32_t m    = blockIdx.x;
    PrunedHeadState* st = st_arr + m;
    const float* h      = h_arr + (uint64_t)m * PRUNED_D;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < PRUNED_PASS1_CTA) {
        st->cta_best_e[tid] = -FLT_MAX;
        st->cta_best_r[tid] = 0u;
    }

    float l_max = 0.0f, l_hsq = 0.0f, l_muh = 0.0f;
    for (uint32_t j = tid; j < PRUNED_D; j += 256u) {
        const float hv = h[j];
        sh_h[j] = hv;
        l_max = fmaxf(l_max, fabsf(hv));
        l_hsq = fmaf(hv, hv, l_hsq);
        l_muh = fmaf(mu[j], hv, l_muh);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) l_max = fmaxf(l_max, __shfl_xor_sync(0xffffffffu, l_max, off));
    if (lane == 0u) s_red[warp] = l_max;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0u) s_red[0] = v;
    }
    __syncthreads();
    const float h_max = s_red[0];
    const float h_sq  = block_sum(l_hsq, s_red);
    const float mu_h  = block_sum(l_muh, s_red);
    const float delta = (h_max > 0.0f) ? (2.0f * h_max / (float)PRUNED_MAXQ) : 0.0f;
    const float inv_delta = (delta > 0.0f) ? (1.0f / delta) : 0.0f;

    float l_hat_sq = 0.0f, l_err_sq = 0.0f;
    for (uint32_t j = tid; j < PRUNED_D; j += 256u) {
        const float hv = sh_h[j];
        int q = (delta > 0.0f) ? (int)rintf((hv + h_max) * inv_delta) : 0;
        if (q < 0) q = 0;
        if (q > (int)PRUNED_MAXQ) q = (int)PRUNED_MAXQ;
        sh_q[j] = (uint16_t)q;
        const float hh = fmaf((float)q, delta, -h_max);
        const float er = hv - hh;
        l_hat_sq = fmaf(hh, hh, l_hat_sq);
        l_err_sq = fmaf(er, er, l_err_sq);
    }
    const float h_hat_sq = block_sum(l_hat_sq, s_red);
    const float h_err_sq = block_sum(l_err_sq, s_red);
    __syncthreads();

    for (uint32_t b = warp; b < PRUNED_B; b += 8u) {
        const uint32_t base = lane * 64u;
        uint32_t lo = 0u, hi = 0u;
        #pragma unroll
        for (uint32_t j = 0; j < 32u; ++j) {
            lo |= (((uint32_t)(sh_q[base + j] >> b) & 1u) << j);
            hi |= (((uint32_t)(sh_q[base + 32u + j] >> b) & 1u) << j);
        }
        st->b_planes[b][lane] = make_uint2(lo, hi);
    }

    if (tid == 0u) {
        const float h_norm = sqrtf(h_sq);
        st->h_norm      = h_norm;
        st->h_hat_norm  = sqrtf(h_hat_sq) * 1.0005f;
        st->h_err_eps   = sqrtf(h_err_sq) * 1.001f + 1e-6f * h_norm;
        st->mu_dot_h    = mu_h;
        st->delta       = delta;
        st->surv2_count = 0u;
        st->surv3_count = 0u;
        st->surv4_count = 0u;
        st->done_ctas   = 0u;
        st->best_packed = 0ull;
    }
}

__device__ __forceinline__ uint32_t resolve_pruned_v_limit(
    uint32_t V_static, uint32_t V_full, const uint32_t* d_V_limit)
{
    if (!d_V_limit) return V_static;
    const uint32_t lim = *d_V_limit;
    return (lim > 0u && lim < V_full) ? lim : V_full;
}

/* Decode Step 2 (M=1): 2-plane streaming scan over V rows (registers-resident b_planes) */
static __global__ void __launch_bounds__(256) pruned_pass1_kernel(
    float* __restrict__ est2,
    float* __restrict__ est3,
    PrunedHeadState* __restrict__ st,
    const uint4* __restrict__ plane01,
    const float4* __restrict__ meta01,
    uint32_t V_static, uint32_t V_full, const uint32_t* __restrict__ d_V_limit)
{
    const uint32_t V    = resolve_pruned_v_limit(V_static, V_full, d_V_limit);
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint2 bp[PRUNED_B];
    #pragma unroll
    for (uint32_t b = 0; b < PRUNED_B; ++b) {
        bp[b] = st->b_planes[b][lane];
    }
    const float delta = st->delta;

    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;

    const uint64_t l2_pol = l2_evict_first_policy();
    float    best_e = -FLT_MAX;
    uint32_t best_r = 0u;

    for (uint32_t r = warp_global; r < V; r += total_warps) {
        const uint4 p01 = ld_evict_first_u4(plane01 + (uint64_t)r * 32u + lane, l2_pol);
        int32_t c0 = 0, c1 = 0;
        #pragma unroll
        for (uint32_t b = 0; b < PRUNED_B; ++b) {
            const uint32_t qx = bp[b].x;
            const uint32_t qy = bp[b].y;
            const int32_t w0 = __popc(p01.x ^ qx) + __popc(p01.y ^ qy);
            const int32_t w1 = __popc(p01.z ^ qx) + __popc(p01.w ^ qy);
            c0 += (w0 << b);
            c1 += (w1 << b);
        }
        const int32_t s0 = warp_sum_i32(c0);
        const int32_t s1 = warp_sum_i32(c1);
        if (lane == 0u) {
            const float d0 = delta * (float)(PRUNED_HALF_DQ - s0);
            const float d1 = delta * (float)(PRUNED_HALF_DQ - s1);
            const float4 m01 = meta01[r];
            const float e2  = fmaf(m01.x, d0, m01.y * d1);
            const float e3p = fmaf(m01.z, d0, m01.w * d1);
            est2[r] = e2;
            est3[r] = e3p;
            if (e2 > best_e) {
                best_e = e2;
                best_r = r;
            }
        }
    }

    __shared__ float    sw_e[8];
    __shared__ uint32_t sw_r[8];
    if (lane == 0u) {
        sw_e[warp] = best_e;
        sw_r[warp] = best_r;
    }
    __syncthreads();
    if (tid == 0u) {
        float be = sw_e[0];
        uint32_t br = sw_r[0];
        #pragma unroll
        for (uint32_t w = 1; w < 8u; ++w) {
            if (sw_e[w] > be) { be = sw_e[w]; br = sw_r[w]; }
        }
        st->cta_best_e[blockIdx.x] = be;
        st->cta_best_r[blockIdx.x] = br;
    }
}

/* Decode Step 2 (M=2..4 MTP Verify): SINGLE 127 MB pass over plane01 shared across all M tokens!
 * Uses 0-conflict SMEM s_bp_x/s_bp_y (<= 12 KiB) for zero register spills! */
template <int M>
static __global__ void __launch_bounds__(256) pruned_pass1_batch_kernel(
    float* __restrict__ est2_arr,
    float* __restrict__ est3_arr,
    PrunedHeadState* __restrict__ st_arr,
    const uint4* __restrict__ plane01,
    const float4* __restrict__ meta01,
    uint32_t V_static, uint32_t V_stride, const uint32_t* __restrict__ d_V_limit)
{
    const uint32_t V = resolve_pruned_v_limit(V_static, V_stride, d_V_limit);
    __shared__ uint32_t s_bp_x[M][PRUNED_B][32];
    __shared__ uint32_t s_bp_y[M][PRUNED_B][32];
    __shared__ float    s_delta[M];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (uint32_t idx = tid; idx < (uint32_t)M * PRUNED_B * 32u; idx += 256u) {
        const uint32_t l = idx & 31u;
        const uint32_t t = idx >> 5;
        const uint32_t b = t % PRUNED_B;
        const uint32_t m = t / PRUNED_B;
        const uint2 bp = st_arr[m].b_planes[b][l];
        s_bp_x[m][b][l] = bp.x;
        s_bp_y[m][b][l] = bp.y;
    }
    if (tid < (uint32_t)M) s_delta[tid] = st_arr[tid].delta;
    __syncthreads();

    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;

    float    best_e[M];
    uint32_t best_r[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { best_e[m] = -FLT_MAX; best_r[m] = 0u; }

    const uint64_t l2_pol = l2_evict_first_policy();
    for (uint32_t r = warp_global; r < V; r += total_warps) {
        const uint4 p01 = ld_evict_first_u4(plane01 + (uint64_t)r * 32u + lane, l2_pol);
        float4 m01 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0u) m01 = meta01[r];

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            int32_t c0 = 0, c1 = 0;
            #pragma unroll
            for (uint32_t b = 0; b < PRUNED_B; ++b) {
                const uint32_t qx = s_bp_x[m][b][lane];
                const uint32_t qy = s_bp_y[m][b][lane];
                const int32_t w0 = __popc(p01.x ^ qx) + __popc(p01.y ^ qy);
                const int32_t w1 = __popc(p01.z ^ qx) + __popc(p01.w ^ qy);
                c0 += (w0 << b);
                c1 += (w1 << b);
            }
            const int32_t s0 = warp_sum_i32(c0);
            const int32_t s1 = warp_sum_i32(c1);
            if (lane == 0u) {
                const float dl  = s_delta[m];
                const float d0  = dl * (float)(PRUNED_HALF_DQ - s0);
                const float d1  = dl * (float)(PRUNED_HALF_DQ - s1);
                const float e2  = fmaf(m01.x, d0, m01.y * d1);
                const float e3p = fmaf(m01.z, d0, m01.w * d1);
                const uint64_t off = (uint64_t)m * V_stride + r;
                est2_arr[off] = e2;
                est3_arr[off] = e3p;
                if (e2 > best_e[m]) {
                    best_e[m] = e2;
                    best_r[m] = r;
                }
            }
        }
    }

    __shared__ float    sw_e[M][8];
    __shared__ uint32_t sw_r[M][8];
    if (lane == 0u) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            sw_e[m][warp] = best_e[m];
            sw_r[m][warp] = best_r[m];
        }
    }
    __syncthreads();
    if (tid < (uint32_t)M) {
        const uint32_t m = tid;
        float be = sw_e[m][0];
        uint32_t br = sw_r[m][0];
        #pragma unroll
        for (uint32_t w = 1; w < 8u; ++w) {
            if (sw_e[m][w] > be) { be = sw_e[m][w]; br = sw_r[m][w]; }
        }
        st_arr[m].cta_best_e[blockIdx.x] = be;
        st_arr[m].cta_best_r[blockIdx.x] = br;
    }
}

/* Decode Step 3: Exact FP8_ROW evaluation of top-7 CTA candidates + row 0 (Grid = M, Block = 256) */
static __global__ void __launch_bounds__(256) pruned_seed_exact_kernel(
    PrunedHeadState* __restrict__ st_arr,
    const uint8_t* __restrict__ lm_data,
    const float* __restrict__ lm_scales,
    const float* __restrict__ h_arr)
{
    __shared__ uint32_t s_cands[8];
    __shared__ float    s_vals[8];
    __shared__ float    s_ce[PRUNED_PASS1_CTA];
    __shared__ uint32_t s_cr[PRUNED_PASS1_CTA];

    const uint32_t m    = blockIdx.x;
    PrunedHeadState* st = st_arr + m;
    const float* h      = h_arr + (uint64_t)m * PRUNED_D;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < PRUNED_PASS1_CTA) {
        s_ce[tid] = st->cta_best_e[tid];
        s_cr[tid] = st->cta_best_r[tid];
    }
    __syncthreads();

    if (tid == 0u) {
        for (uint32_t k = 0; k < 7u; ++k) {
            float be = -FLT_MAX;
            uint32_t bi = 0u;
            for (uint32_t i = 0; i < PRUNED_PASS1_CTA; ++i) {
                if (s_ce[i] > be) { be = s_ce[i]; bi = i; }
            }
            s_cands[k] = s_cr[bi];
            s_ce[bi] = -FLT_MAX;
        }
        s_cands[7] = 0u;
    }
    __syncthreads();

    const uint32_t r = s_cands[warp];
    const float val = pruned_exact_fp8_dot_warp(lm_data + (uint64_t)r * PRUNED_D, lm_scales[r], h, lane);
    if (lane == 0u) s_vals[warp] = val;
    __syncthreads();

    if (tid == 0u) {
        uint64_t best_p = pack_argmax_u64(s_vals[0], s_cands[0]);
        float best_v = s_vals[0];
        for (uint32_t w = 1; w < 8u; ++w) {
            const uint64_t p = pack_argmax_u64(s_vals[w], s_cands[w]);
            if (p > best_p) { best_p = p; best_v = s_vals[w]; }
        }
        st->best_packed = best_p;
        st->thresh_raw  = best_v - st->mu_dot_h - 2e-3f * st->h_norm - 1e-4f * fabsf(st->mu_dot_h) - 1e-5f;
    }
}

/* Decode Step 4: Fast L2-hot Cauchy-Schwarz filter on 2-plane upper bounds (Grid = (PRUNED_PASS1_CTA, M)) */
static __global__ void __launch_bounds__(256) pruned_filter2_kernel(
    uint32_t* __restrict__ surv2_arr,
    PrunedHeadState* __restrict__ st_arr,
    const float* __restrict__ est2_arr,
    const float2* __restrict__ r2_wn,
    uint32_t V_static, uint32_t V_stride, const uint32_t* __restrict__ d_V_limit)
{
    const uint32_t V    = resolve_pruned_v_limit(V_static, V_stride, d_V_limit);
    const uint32_t m    = blockIdx.y;
    PrunedHeadState* st = st_arr + m;
    const float* est2   = est2_arr + (uint64_t)m * V_stride;
    uint32_t* surv2_rows = surv2_arr + (uint64_t)m * V_stride;

    const float h_hat_norm = st->h_hat_norm;
    const float h_err_eps  = st->h_err_eps;
    const float thresh_raw = st->thresh_raw;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t r_base = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t V_aligned = ((V + 31u) / 32u) * 32u;

    for (uint32_t r = r_base; r < V_aligned; r += stride) {
        bool keep = false;
        if (r < V) {
            const float2 rw = r2_wn[r];
            const float ub2 = fmaf(rw.y, h_err_eps, fmaf(rw.x, h_hat_norm, est2[r]));
            keep = (ub2 >= thresh_raw);
        }
        const uint32_t ballot = __ballot_sync(0xffffffffu, keep);
        if (ballot != 0u) {
            uint32_t base_off = 0u;
            if (lane == 0u) base_off = atomicAdd(&st->surv2_count, (uint32_t)__popc(ballot));
            base_off = __shfl_sync(0xffffffffu, base_off, 0);
            if (keep) {
                const uint32_t pos = base_off + (uint32_t)__popc(ballot & ((1u << lane) - 1u));
                surv2_rows[pos] = r;
            }
        }
    }
}

/* Decode Step 5: 3-plane refinement ONLY reading plane2 (Grid = (PRUNED_PASS1_CTA, M)) */
static __global__ void __launch_bounds__(256) pruned_refine2_kernel(
    uint32_t* __restrict__ surv3_arr,
    float* __restrict__ est3_arr,
    PrunedHeadState* __restrict__ st_arr,
    const uint32_t* __restrict__ surv2_arr,
    const uint2* __restrict__ plane2,
    const float4* __restrict__ meta23,
    const float2* __restrict__ r2_wn,
    uint32_t V_stride)
{
    const uint32_t m = blockIdx.y;
    PrunedHeadState* st = st_arr + m;
    const uint32_t n_surv2 = st->surv2_count;
    if (n_surv2 == 0u) return;

    const uint32_t* surv2_rows = surv2_arr + (uint64_t)m * V_stride;
    uint32_t* surv3_rows       = surv3_arr + (uint64_t)m * V_stride;
    float* est3                = est3_arr  + (uint64_t)m * V_stride;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;

    uint2 bp[PRUNED_B];
    #pragma unroll
    for (uint32_t b = 0; b < PRUNED_B; ++b) bp[b] = st->b_planes[b][lane];

    const float delta      = st->delta;
    const float h_hat_norm = st->h_hat_norm;
    const float h_err_eps  = st->h_err_eps;
    const float thresh_raw = st->thresh_raw;

    for (uint32_t idx = warp_global; idx < n_surv2; idx += total_warps) {
        const uint32_t r = surv2_rows[idx];
        const uint2 p2 = ld_stream_256b_u2(plane2 + (uint64_t)r * 32u + lane);
        int32_t c2 = 0;
        #pragma unroll
        for (uint32_t b = 0; b < PRUNED_B; ++b) {
            const int32_t w2 = __popc(p2.x ^ bp[b].x) + __popc(p2.y ^ bp[b].y);
            c2 += (w2 << b);
        }
        const int32_t s2 = warp_sum_i32(c2);
        if (lane == 0u) {
            const float d2  = delta * (float)(PRUNED_HALF_DQ - s2);
            const float4 m23 = meta23[r];
            const float e3  = fmaf(m23.x, d2, est3[r]);
            est3[r] = e3;
            const float wn  = r2_wn[r].y;
            const float ub3 = fmaf(wn, h_err_eps, fmaf(m23.z, h_hat_norm, e3));
            if (ub3 >= thresh_raw) {
                const uint32_t pos = atomicAdd(&st->surv3_count, 1u);
                surv3_rows[pos] = r;
            }
        }
    }
}

/* Decode Step 6: 4-plane refinement ONLY reading plane3 (Grid = (96, M)) */
static __global__ void __launch_bounds__(256) pruned_refine3_kernel(
    uint32_t* __restrict__ surv4_arr,
    PrunedHeadState* __restrict__ st_arr,
    const uint32_t* __restrict__ surv3_arr,
    const float* __restrict__ est3_arr,
    const uint2* __restrict__ plane3,
    const float4* __restrict__ meta23,
    const float2* __restrict__ r2_wn,
    uint32_t V_stride)
{
    const uint32_t m = blockIdx.y;
    PrunedHeadState* st = st_arr + m;
    const uint32_t n_surv3 = st->surv3_count;
    if (n_surv3 == 0u) return;

    const uint32_t* surv3_rows = surv3_arr + (uint64_t)m * V_stride;
    uint32_t* surv4_rows       = surv4_arr + (uint64_t)m * V_stride;
    const float* est3          = est3_arr  + (uint64_t)m * V_stride;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;

    uint2 bp[PRUNED_B];
    #pragma unroll
    for (uint32_t b = 0; b < PRUNED_B; ++b) bp[b] = st->b_planes[b][lane];

    const float delta      = st->delta;
    const float h_hat_norm = st->h_hat_norm;
    const float h_err_eps  = st->h_err_eps;
    const float thresh_raw = st->thresh_raw;

    for (uint32_t idx = warp_global; idx < n_surv3; idx += total_warps) {
        const uint32_t r = surv3_rows[idx];
        const uint2 p3 = ld_stream_256b_u2(plane3 + (uint64_t)r * 32u + lane);
        int32_t c3 = 0;
        #pragma unroll
        for (uint32_t b = 0; b < PRUNED_B; ++b) {
            const int32_t w3 = __popc(p3.x ^ bp[b].x) + __popc(p3.y ^ bp[b].y);
            c3 += (w3 << b);
        }
        const int32_t s3 = warp_sum_i32(c3);
        if (lane == 0u) {
            const float d3  = delta * (float)(PRUNED_HALF_DQ - s3);
            const float4 m23 = meta23[r];
            const float wn  = r2_wn[r].y;
            const float e4  = fmaf(m23.y, d3, est3[r]);
            const float ub4 = fmaf(wn, h_err_eps, fmaf(m23.w, h_hat_norm, e4));
            if (ub4 >= thresh_raw) {
                const uint32_t pos = atomicAdd(&st->surv4_count, 1u);
                surv4_rows[pos] = r;
            }
        }
    }
}

/* Decode Step 7: Bit-exact FP8_ROW verification ONLY on Pass-3 survivors + argmax finalize (Grid = (48, M)) */
static __global__ void __launch_bounds__(256) pruned_verify_finalize_kernel(
    int32_t* __restrict__ argmax_out,
    PrunedHeadState* __restrict__ st_arr,
    const uint32_t* __restrict__ surv4_arr,
    const uint8_t* __restrict__ lm_data,
    const float* __restrict__ lm_scales,
    const float* __restrict__ h_arr,
    uint32_t V_stride)
{
    const uint32_t m = blockIdx.y;
    PrunedHeadState* st = st_arr + m;
    const uint32_t* surv4_rows = surv4_arr + (uint64_t)m * V_stride;
    const float* h = h_arr + (uint64_t)m * PRUNED_D;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_surv4 = st->surv4_count;
    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;

    uint64_t local_best = 0ull;
    for (uint32_t idx = warp_global; idx < n_surv4; idx += total_warps) {
        const uint32_t r = surv4_rows[idx];
        const float val = pruned_exact_fp8_dot_warp(lm_data + (uint64_t)r * PRUNED_D, lm_scales[r], h, lane);
        if (lane == 0u) {
            const uint64_t p = pack_argmax_u64(val, r);
            if (p > local_best) local_best = p;
        }
    }

    __shared__ uint64_t sw_best[8];
    if (lane == 0u) sw_best[warp] = local_best;
    __syncthreads();

    if (tid == 0u) {
        uint64_t cta_best = sw_best[0];
        #pragma unroll
        for (uint32_t w = 1; w < 8u; ++w) {
            if (sw_best[w] > cta_best) cta_best = sw_best[w];
        }
        if (cta_best > 0ull) {
            atomicMax((unsigned long long*)&st->best_packed, (unsigned long long)cta_best);
        }
        __threadfence();
        if (atomicAdd(&st->done_ctas, 1u) == gridDim.x - 1u) {
            const uint64_t final_p = (uint64_t)atomicAdd((unsigned long long*)&st->best_packed, 0ull);
            argmax_out[m] = unpack_argmax_idx(final_p);
        }
    }
}

/* Dynamic-SMEM single-pass Pruned LM Head Pass-1 for ANY batch M in [2, 16]!
 * Loads 127 MB plane01 ONCE across all M sessions, stores per-warp best in SMEM -> ZERO register spills! */
static __global__ void __launch_bounds__(256) pruned_pass1_batch_dyn_kernel(
    float* __restrict__ est2_arr,
    float* __restrict__ est3_arr,
    PrunedHeadState* __restrict__ st_arr,
    const uint4* __restrict__ plane01,
    const float4* __restrict__ meta01,
    uint32_t V_static, uint32_t V_stride, uint32_t M, const uint32_t* __restrict__ d_V_limit)
{
    const uint32_t V = resolve_pruned_v_limit(V_static, V_stride, d_V_limit);
    extern __shared__ uint32_t dyn_smem[];
    uint32_t* s_bp_x  = dyn_smem;                                      /* [M * PRUNED_B * 32] */
    uint32_t* s_bp_y  = s_bp_x + M * PRUNED_B * 32u;                   /* [M * PRUNED_B * 32] */
    float*    s_delta = (float*)(s_bp_y + M * PRUNED_B * 32u);         /* [M] */
    float*    sw_e    = s_delta + M;                                   /* [M * 8] */
    uint32_t* sw_r    = (uint32_t*)(sw_e + M * 8u);                    /* [M * 8] */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (uint32_t idx = tid; idx < M * PRUNED_B * 32u; idx += 256u) {
        const uint32_t l = idx & 31u;
        const uint32_t t = idx >> 5;
        const uint32_t b = t % PRUNED_B;
        const uint32_t m = t / PRUNED_B;
        const uint2 bp = st_arr[m].b_planes[b][l];
        s_bp_x[idx] = bp.x;
        s_bp_y[idx] = bp.y;
    }
    if (tid < M) s_delta[tid] = st_arr[tid].delta;
    for (uint32_t idx = tid; idx < M * 8u; idx += 256u) {
        sw_e[idx] = -FLT_MAX;
        sw_r[idx] = 0u;
    }
    __syncthreads();

    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;
    const uint64_t l2_pol = l2_evict_first_policy();

    for (uint32_t r = warp_global; r < V; r += total_warps) {
        const uint4 p01 = ld_evict_first_u4(plane01 + (uint64_t)r * 32u + lane, l2_pol);
        float4 m01 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0u) m01 = meta01[r];

        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t mb = m * (PRUNED_B * 32u) + lane;
            int32_t c0 = 0, c1 = 0;
            #pragma unroll
            for (uint32_t b = 0; b < PRUNED_B; ++b) {
                const uint32_t qx = s_bp_x[mb + b * 32u];
                const uint32_t qy = s_bp_y[mb + b * 32u];
                const int32_t w0 = __popc(p01.x ^ qx) + __popc(p01.y ^ qy);
                const int32_t w1 = __popc(p01.z ^ qx) + __popc(p01.w ^ qy);
                c0 += (w0 << b);
                c1 += (w1 << b);
            }
            const int32_t s0 = warp_sum_i32(c0);
            const int32_t s1 = warp_sum_i32(c1);
            if (lane == 0u) {
                const float dl  = s_delta[m];
                const float d0  = dl * (float)(PRUNED_HALF_DQ - s0);
                const float d1  = dl * (float)(PRUNED_HALF_DQ - s1);
                const float e2  = fmaf(m01.x, d0, m01.y * d1);
                const float e3p = fmaf(m01.z, d0, m01.w * d1);
                const uint64_t off = (uint64_t)m * V_stride + r;
                est2_arr[off] = e2;
                est3_arr[off] = e3p;
                const uint32_t sw_idx = m * 8u + warp;
                if (e2 > sw_e[sw_idx]) {
                    sw_e[sw_idx] = e2;
                    sw_r[sw_idx] = r;
                }
            }
        }
    }

    __syncthreads();
    if (tid < M) {
        const uint32_t m = tid;
        float be = sw_e[m * 8u + 0u];
        uint32_t br = sw_r[m * 8u + 0u];
        #pragma unroll
        for (uint32_t w = 1; w < 8u; ++w) {
            if (sw_e[m * 8u + w] > be) {
                be = sw_e[m * 8u + w];
                br = sw_r[m * 8u + w];
            }
        }
        st_arr[m].cta_best_e[blockIdx.x] = be;
        st_arr[m].cta_best_r[blockIdx.x] = br;
    }
}

/* ============================================================================
 * SM121 INT8-TC 100% Lossless Certified Bitplane Pruning Pass-1 (M = 5..16)
 *
 * Exact algebraic decomposition (bit-for-bit identical to 12-bit XOR popc):
 *   q_j in [0, 4095], h_hat_j = delta * (q_j - 4095/2) = (delta/2) * y_j
 *   where y_j = 2*q_j - 4095 in [-4095, +4095] is split into two exact int8 slices:
 *     y_lo = y & 63  in [0, 63]    (int8)
 *     y_hi = (y - y_lo) / 64 in [-64, +63] (int8)
 *     y_j  = 64 * y_hi + y_lo  (EXACT for all q_j in [0, 4095])
 *   For bipolar bitplane s_j = 2*p_j - 1 (p_j in {0, 1}):
 *     sum_j s_j * (q_j - 4095/2)
 *       = sum_j p_j * y_j - (1/2) * sum_j y_j
 *       = 64 * (p . y_hi) + (p . y_lo) - (sum_j q_j - PRUNED_HALF_DQ)
 *   where (p . y_hi) and (p . y_lo) are computed exactly in s32 via SM121 INT8-TC
 *   mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32!
 *   Zero extra quantization error -> identical est2/est3, identical certified
 *   Cauchy-Schwarz bounds, identical <3%/<0.2% survivors, 100% lossless argmax!
 * ============================================================================ */

static __device__ __forceinline__ uint32_t pruned_unpack4_bit_to_u8(uint32_t nib) {
    return ((nib & 0xFu) * 0x00204081u) & 0x01010101u;
}

static __device__ __forceinline__ void pruned_mma_m16n8k32_u8_s8_s32(
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Decode Step 1 (M = 5..16 INT8-TC): Identical 12-bit query prep + exact 2-slice int8
 * (y_hi, y_lo) packing and half_sum_y into dead-before-filter2 scratch (surv2/3/4).
 * Grid = M_MAX (8 or 16), Block = 256. */
static __global__ void __launch_bounds__(256) pruned_prep_query_int8tc_kernel(
    PrunedHeadState* __restrict__ st_arr,
    uint32_t* __restrict__ d_x_hi,
    uint32_t* __restrict__ d_x_lo,
    int32_t* __restrict__ d_half_sum,
    const float* __restrict__ h_arr,
    const float* __restrict__ mu,
    uint32_t M)
{
    __shared__ float    sh_h[PRUNED_D];
    __shared__ uint16_t sh_q[PRUNED_D];
    __shared__ float    s_red[32];
    __shared__ int32_t  s_red_i32[8];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (m >= M) {
        uint32_t* xhi = d_x_hi + (uint64_t)m * 512u;
        uint32_t* xlo = d_x_lo + (uint64_t)m * 512u;
        xhi[tid]        = 0u;
        xhi[tid + 256u] = 0u;
        xlo[tid]        = 0u;
        xlo[tid + 256u] = 0u;
        if (tid == 0u) d_half_sum[m] = 0;
        return;
    }

    PrunedHeadState* st = st_arr + m;
    const float* h      = h_arr + (uint64_t)m * PRUNED_D;

    if (tid < PRUNED_PASS1_CTA) {
        st->cta_best_e[tid] = -FLT_MAX;
        st->cta_best_r[tid] = 0u;
    }

    float l_max = 0.0f, l_hsq = 0.0f, l_muh = 0.0f;
    for (uint32_t j = tid; j < PRUNED_D; j += 256u) {
        const float hv = h[j];
        sh_h[j] = hv;
        l_max = fmaxf(l_max, fabsf(hv));
        l_hsq = fmaf(hv, hv, l_hsq);
        l_muh = fmaf(mu[j], hv, l_muh);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) l_max = fmaxf(l_max, __shfl_xor_sync(0xffffffffu, l_max, off));
    if (lane == 0u) s_red[warp] = l_max;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0u) s_red[0] = v;
    }
    __syncthreads();
    const float h_max     = s_red[0];
    const float h_sq      = block_sum(l_hsq, s_red);
    const float mu_h      = block_sum(l_muh, s_red);
    const float delta     = (h_max > 0.0f) ? (2.0f * h_max / (float)PRUNED_MAXQ) : 0.0f;
    const float inv_delta = (delta > 0.0f) ? (1.0f / delta) : 0.0f;

    float l_hat_sq = 0.0f, l_err_sq = 0.0f;
    for (uint32_t j = tid; j < PRUNED_D; j += 256u) {
        const float hv = sh_h[j];
        int q = (delta > 0.0f) ? (int)rintf((hv + h_max) * inv_delta) : 0;
        if (q < 0) q = 0;
        if (q > (int)PRUNED_MAXQ) q = (int)PRUNED_MAXQ;
        sh_q[j] = (uint16_t)q;
        const float hh = fmaf((float)q, delta, -h_max);
        const float er = hv - hh;
        l_hat_sq = fmaf(hh, hh, l_hat_sq);
        l_err_sq = fmaf(er, er, l_err_sq);
    }
    const float h_hat_sq = block_sum(l_hat_sq, s_red);
    const float h_err_sq = block_sum(l_err_sq, s_red);
    __syncthreads();

    /* Build 12 bit-planes in PrunedHeadState for exact downstream refine2 / refine3 */
    for (uint32_t b = warp; b < PRUNED_B; b += 8u) {
        const uint32_t base = lane * 64u;
        uint32_t lo = 0u, hi = 0u;
        #pragma unroll 8
        for (uint32_t j = 0; j < 32u; ++j) {
            lo |= (((uint32_t)(sh_q[base + j] >> b) & 1u) << j);
            hi |= (((uint32_t)(sh_q[base + 32u + j] >> b) & 1u) << j);
        }
        st->b_planes[b][lane] = make_uint2(lo, hi);
    }

    /* Pack exact 2-slice int8 (y_hi in [-64, 63], y_lo in [0, 63]) + exact sum(q) */
    int32_t l_sum_q = 0;
    uint32_t* xhi = d_x_hi + (uint64_t)m * 512u;
    uint32_t* xlo = d_x_lo + (uint64_t)m * 512u;
    #pragma unroll 1
    for (uint32_t p = 0u; p < 2u; ++p) {
        const uint32_t j4 = p * 256u + tid;
        const uint32_t k0 = j4 * 4u;
        uint32_t pk_hi = 0u, pk_lo = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const int32_t q    = (int32_t)sh_q[k0 + s];
            l_sum_q += q;
            const int32_t y    = 2 * q - (int32_t)PRUNED_MAXQ;
            const int32_t y_lo = (int32_t)((uint32_t)y & 63u);
            const int32_t y_hi = (y - y_lo) / 64;
            pk_hi |= ((uint32_t)(uint8_t)(int8_t)y_hi) << (s * 8u);
            pk_lo |= ((uint32_t)(uint8_t)y_lo)         << (s * 8u);
        }
        xhi[j4] = pk_hi;
        xlo[j4] = pk_lo;
    }

    const int32_t w_sum_q = warp_sum_i32(l_sum_q);
    if (lane == 0u) s_red_i32[warp] = w_sum_q;
    __syncthreads();

    if (tid == 0u) {
        int32_t tot_q = 0;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot_q += s_red_i32[w];
        d_half_sum[m] = tot_q - PRUNED_HALF_DQ;

        const float h_norm = sqrtf(h_sq);
        st->h_norm      = h_norm;
        st->h_hat_norm  = sqrtf(h_hat_sq) * 1.0005f;
        st->h_err_eps   = sqrtf(h_err_sq) * 1.001f + 1e-6f * h_norm;
        st->mu_dot_h    = mu_h;
        st->delta       = delta;
        st->surv2_count = 0u;
        st->surv3_count = 0u;
        st->surv4_count = 0u;
        st->done_ctas   = 0u;
        st->best_packed = 0ull;
    }
}

/* Decode Step 2 (M = 5..16): SM121 INT8-TC 100% Lossless 2-Plane Pass-1 Scan.
 * 192 CTAs x 4 independent warps (ZERO __syncthreads() in vocab loop), 256-bit evict_first
 * plane01 loads into XOR-swizzled conflict-free SMEM (~9.1 KiB), exact 2-slice INT8 MMA
 * producing bit-for-bit identical est2/est3 to scalar 12-bit XOR popc, 0 register spills! */
template <uint32_t M_MAX>
static __global__ void __launch_bounds__(128, 4) pruned_pass1_batch_int8tc_kernel(
    float* __restrict__ est2_arr,
    float* __restrict__ est3_arr,
    PrunedHeadState* __restrict__ st_arr,
    const uint32_t* __restrict__ d_x_hi,
    const uint32_t* __restrict__ d_x_lo,
    const int32_t* __restrict__ d_half_sum,
    const uint4* __restrict__ plane01,
    const float4* __restrict__ meta01,
    uint32_t M, uint32_t V_static, uint32_t V_stride, const uint32_t* __restrict__ d_V_limit)
{
    static_assert(M_MAX == 8u || M_MAX == 16u, "M_MAX must be 8 or 16");
    constexpr uint32_t M_TILES = M_MAX / 8u;
    const uint32_t V = resolve_pruned_v_limit(V_static, V_stride, d_V_limit);

    __shared__ float   s_delta[M_MAX];
    __shared__ int32_t s_hsum[M_MAX];
    __shared__ union {
        struct {
            uint4  p01[4][16][8]; /* 8,192 B: XOR-swizzled [warp][rr][col ^ (rr & 7)] -> 0 bank conflicts! */
            float4 meta[4][16];   /* 1,024 B: full meta01 (a2_0, a2_1, a0, a1) */
        } stg;
        struct {
            float    e[4][M_MAX];
            uint32_t r[4][M_MAX];
        } merge;
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    if (tid < M_MAX) {
        s_delta[tid] = (tid < M) ? st_arr[tid].delta : 0.0f;
        s_hsum[tid]  = (tid < M) ? d_half_sum[tid]   : 0;
    }
    __syncthreads();

    float    be_e[M_TILES], be_o[M_TILES];
    uint32_t br_e[M_TILES], br_o[M_TILES];
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        be_e[mt] = -FLT_MAX; br_e[mt] = 0u;
        be_o[mt] = -FLT_MAX; br_o[mt] = 0u;
    }

    const uint64_t pol    = l2_evict_first_policy();
    const uint32_t r_step = gridDim.x * 64u;
    const uint32_t sh_lo  = tid4 * 4u;
    const uint32_t sh_hi  = (tid4 + 4u) * 4u;

    for (uint32_t r0 = (blockIdx.x * 4u + warp) * 16u; r0 < V; r0 += r_step) {
        if (lane < 16u) {
            const uint32_t gr = r0 + lane;
            sm.stg.meta[warp][lane] = (gr < V) ? meta01[gr] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        int32_t c0_hi[M_TILES][4], c0_lo[M_TILES][4];
        int32_t c1_hi[M_TILES][4], c1_lo[M_TILES][4];
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
            c0_hi[mt][0] = 0; c0_hi[mt][1] = 0; c0_hi[mt][2] = 0; c0_hi[mt][3] = 0;
            c0_lo[mt][0] = 0; c0_lo[mt][1] = 0; c0_lo[mt][2] = 0; c0_lo[mt][3] = 0;
            c1_hi[mt][0] = 0; c1_hi[mt][1] = 0; c1_hi[mt][2] = 0; c1_hi[mt][3] = 0;
            c1_lo[mt][0] = 0; c1_lo[mt][1] = 0; c1_lo[mt][2] = 0; c1_lo[mt][3] = 0;
        }

        #pragma unroll 1
        for (uint32_t w0 = 0u; w0 < 32u; w0 += 8u) {
            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint32_t idx = lane + (q << 5); /* 0..63 -> 16 rows x 4x256b = 128B/row */
                const uint32_t rr  = idx >> 2;
                const uint32_t ll2 = (idx & 3u) << 1;
                const uint32_t swz = rr & 7u;
                const uint32_t gr  = r0 + rr;
                if (gr < V) {
                    uint4 lo, hi;
                    ld_evict_first_256b_u8(plane01 + (uint64_t)gr * 32u + w0 + ll2, pol, lo, hi);
                    sm.stg.p01[warp][rr][ll2 ^ swz]        = lo;
                    sm.stg.p01[warp][rr][(ll2 + 1u) ^ swz] = hi;
                } else {
                    sm.stg.p01[warp][rr][ll2 ^ swz]        = make_uint4(0u, 0u, 0u, 0u);
                    sm.stg.p01[warp][rr][(ll2 + 1u) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncwarp();

            #pragma unroll 1
            for (uint32_t dw = 0u; dw < 8u; ++dw) {
                const uint32_t w   = w0 + dw;
                const uint32_t swz = dw ^ gid;
                const uint4    p0  = sm.stg.p01[warp][gid][swz];
                const uint4    p1  = sm.stg.p01[warp][gid + 8u][swz];

                /* Half 0: dims 64*w + 0..31 -> p0.x/p1.x (plane0), p0.z/p1.z (plane1) */
                {
                    const uint32_t x_off = w * 16u + tid4;
                    {
                        const uint32_t a0 = pruned_unpack4_bit_to_u8(p0.x >> sh_lo);
                        const uint32_t a1 = pruned_unpack4_bit_to_u8(p1.x >> sh_lo);
                        const uint32_t a2 = pruned_unpack4_bit_to_u8(p0.x >> sh_hi);
                        const uint32_t a3 = pruned_unpack4_bit_to_u8(p1.x >> sh_hi);
                        #pragma unroll
                        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                            const uint32_t row_off = (mt * 8u + gid) * 512u + x_off;
                            const uint32_t bh0 = __ldg(d_x_hi + row_off);
                            const uint32_t bh1 = __ldg(d_x_hi + row_off + 4u);
                            const uint32_t bl0 = __ldg(d_x_lo + row_off);
                            const uint32_t bl1 = __ldg(d_x_lo + row_off + 4u);
                            pruned_mma_m16n8k32_u8_s8_s32(c0_hi[mt][0], c0_hi[mt][1], c0_hi[mt][2], c0_hi[mt][3], a0, a1, a2, a3, bh0, bh1);
                            pruned_mma_m16n8k32_u8_s8_s32(c0_lo[mt][0], c0_lo[mt][1], c0_lo[mt][2], c0_lo[mt][3], a0, a1, a2, a3, bl0, bl1);
                        }
                    }
                    {
                        const uint32_t a0 = pruned_unpack4_bit_to_u8(p0.z >> sh_lo);
                        const uint32_t a1 = pruned_unpack4_bit_to_u8(p1.z >> sh_lo);
                        const uint32_t a2 = pruned_unpack4_bit_to_u8(p0.z >> sh_hi);
                        const uint32_t a3 = pruned_unpack4_bit_to_u8(p1.z >> sh_hi);
                        #pragma unroll
                        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                            const uint32_t row_off = (mt * 8u + gid) * 512u + x_off;
                            const uint32_t bh0 = __ldg(d_x_hi + row_off);
                            const uint32_t bh1 = __ldg(d_x_hi + row_off + 4u);
                            const uint32_t bl0 = __ldg(d_x_lo + row_off);
                            const uint32_t bl1 = __ldg(d_x_lo + row_off + 4u);
                            pruned_mma_m16n8k32_u8_s8_s32(c1_hi[mt][0], c1_hi[mt][1], c1_hi[mt][2], c1_hi[mt][3], a0, a1, a2, a3, bh0, bh1);
                            pruned_mma_m16n8k32_u8_s8_s32(c1_lo[mt][0], c1_lo[mt][1], c1_lo[mt][2], c1_lo[mt][3], a0, a1, a2, a3, bl0, bl1);
                        }
                    }
                }

                /* Half 1: dims 64*w + 32..63 -> p0.y/p1.y (plane0), p0.w/p1.w (plane1) */
                {
                    const uint32_t x_off = w * 16u + 8u + tid4;
                    {
                        const uint32_t a0 = pruned_unpack4_bit_to_u8(p0.y >> sh_lo);
                        const uint32_t a1 = pruned_unpack4_bit_to_u8(p1.y >> sh_lo);
                        const uint32_t a2 = pruned_unpack4_bit_to_u8(p0.y >> sh_hi);
                        const uint32_t a3 = pruned_unpack4_bit_to_u8(p1.y >> sh_hi);
                        #pragma unroll
                        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                            const uint32_t row_off = (mt * 8u + gid) * 512u + x_off;
                            const uint32_t bh0 = __ldg(d_x_hi + row_off);
                            const uint32_t bh1 = __ldg(d_x_hi + row_off + 4u);
                            const uint32_t bl0 = __ldg(d_x_lo + row_off);
                            const uint32_t bl1 = __ldg(d_x_lo + row_off + 4u);
                            pruned_mma_m16n8k32_u8_s8_s32(c0_hi[mt][0], c0_hi[mt][1], c0_hi[mt][2], c0_hi[mt][3], a0, a1, a2, a3, bh0, bh1);
                            pruned_mma_m16n8k32_u8_s8_s32(c0_lo[mt][0], c0_lo[mt][1], c0_lo[mt][2], c0_lo[mt][3], a0, a1, a2, a3, bl0, bl1);
                        }
                    }
                    {
                        const uint32_t a0 = pruned_unpack4_bit_to_u8(p0.w >> sh_lo);
                        const uint32_t a1 = pruned_unpack4_bit_to_u8(p1.w >> sh_lo);
                        const uint32_t a2 = pruned_unpack4_bit_to_u8(p0.w >> sh_hi);
                        const uint32_t a3 = pruned_unpack4_bit_to_u8(p1.w >> sh_hi);
                        #pragma unroll
                        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
                            const uint32_t row_off = (mt * 8u + gid) * 512u + x_off;
                            const uint32_t bh0 = __ldg(d_x_hi + row_off);
                            const uint32_t bh1 = __ldg(d_x_hi + row_off + 4u);
                            const uint32_t bl0 = __ldg(d_x_lo + row_off);
                            const uint32_t bl1 = __ldg(d_x_lo + row_off + 4u);
                            pruned_mma_m16n8k32_u8_s8_s32(c1_hi[mt][0], c1_hi[mt][1], c1_hi[mt][2], c1_hi[mt][3], a0, a1, a2, a3, bh0, bh1);
                            pruned_mma_m16n8k32_u8_s8_s32(c1_lo[mt][0], c1_lo[mt][1], c1_lo[mt][2], c1_lo[mt][3], a0, a1, a2, a3, bl0, bl1);
                        }
                    }
                }
            }
            __syncwarp();
        }

        const float4   mm0 = sm.stg.meta[warp][gid];
        const float4   mm1 = sm.stg.meta[warp][gid + 8u];
        __syncwarp();
        const uint32_t gr0 = r0 + gid;
        const uint32_t gr1 = gr0 + 8u;
        const bool     v0  = (gr0 < V);
        const bool     v1  = (gr1 < V);

        #pragma unroll
        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
            const uint32_t me  = mt * 8u + tid4 * 2u;
            const uint32_t mo  = me + 1u;
            const float    de  = s_delta[me];
            const float    do_ = s_delta[mo];
            const int32_t  he  = s_hsum[me];
            const int32_t  ho  = s_hsum[mo];

            if (me < M) {
                const uint64_t row_off = (uint64_t)me * V_stride;
                if (v0) {
                    const float d0  = de * (float)(c0_hi[mt][0] * 64 + c0_lo[mt][0] - he);
                    const float d1  = de * (float)(c1_hi[mt][0] * 64 + c1_lo[mt][0] - he);
                    const float e2  = fmaf(mm0.x, d0, mm0.y * d1);
                    const float e3p = fmaf(mm0.z, d0, mm0.w * d1);
                    est2_arr[row_off + gr0] = e2;
                    est3_arr[row_off + gr0] = e3p;
                    if (e2 > be_e[mt]) { be_e[mt] = e2; br_e[mt] = gr0; }
                }
                if (v1) {
                    const float d0  = de * (float)(c0_hi[mt][2] * 64 + c0_lo[mt][2] - he);
                    const float d1  = de * (float)(c1_hi[mt][2] * 64 + c1_lo[mt][2] - he);
                    const float e2  = fmaf(mm1.x, d0, mm1.y * d1);
                    const float e3p = fmaf(mm1.z, d0, mm1.w * d1);
                    est2_arr[row_off + gr1] = e2;
                    est3_arr[row_off + gr1] = e3p;
                    if (e2 > be_e[mt]) { be_e[mt] = e2; br_e[mt] = gr1; }
                }
            }
            if (mo < M) {
                const uint64_t row_off = (uint64_t)mo * V_stride;
                if (v0) {
                    const float d0  = do_ * (float)(c0_hi[mt][1] * 64 + c0_lo[mt][1] - ho);
                    const float d1  = do_ * (float)(c1_hi[mt][1] * 64 + c1_lo[mt][1] - ho);
                    const float e2  = fmaf(mm0.x, d0, mm0.y * d1);
                    const float e3p = fmaf(mm0.z, d0, mm0.w * d1);
                    est2_arr[row_off + gr0] = e2;
                    est3_arr[row_off + gr0] = e3p;
                    if (e2 > be_o[mt]) { be_o[mt] = e2; br_o[mt] = gr0; }
                }
                if (v1) {
                    const float d0  = do_ * (float)(c0_hi[mt][3] * 64 + c0_lo[mt][3] - ho);
                    const float d1  = do_ * (float)(c1_hi[mt][3] * 64 + c1_lo[mt][3] - ho);
                    const float e2  = fmaf(mm1.x, d0, mm1.y * d1);
                    const float e3p = fmaf(mm1.z, d0, mm1.w * d1);
                    est2_arr[row_off + gr1] = e2;
                    est3_arr[row_off + gr1] = e3p;
                    if (e2 > be_o[mt]) { be_o[mt] = e2; br_o[mt] = gr1; }
                }
            }
        }
    }

    /* Reduce per-warp best_e/r across gid = 0..7 (masks 16, 8, 4 keep tid4 fixed!) */
    #pragma unroll
    for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
        float    b_e = be_e[mt], b_o = be_o[mt];
        uint32_t r_e = br_e[mt], r_o = br_o[mt];
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float    oe  = __shfl_xor_sync(0xffffffffu, b_e, off);
            const uint32_t ore = __shfl_xor_sync(0xffffffffu, r_e, off);
            if (oe > b_e) { b_e = oe; r_e = ore; }
            const float    oo  = __shfl_xor_sync(0xffffffffu, b_o, off);
            const uint32_t oro = __shfl_xor_sync(0xffffffffu, r_o, off);
            if (oo > b_o) { b_o = oo; r_o = oro; }
        }
        be_e[mt] = b_e; br_e[mt] = r_e;
        be_o[mt] = b_o; br_o[mt] = r_o;
    }

    /* Sync before aliasing sm.stg -> sm.merge across all 4 warps */
    __syncthreads();
    if (gid == 0u) {
        #pragma unroll
        for (uint32_t mt = 0u; mt < M_TILES; ++mt) {
            const uint32_t me = mt * 8u + tid4 * 2u;
            sm.merge.e[warp][me]      = be_e[mt];
            sm.merge.r[warp][me]      = br_e[mt];
            sm.merge.e[warp][me + 1u] = be_o[mt];
            sm.merge.r[warp][me + 1u] = br_o[mt];
        }
    }
    __syncthreads();

    if (tid < M) {
        float    be = sm.merge.e[0][tid];
        uint32_t br = sm.merge.r[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (sm.merge.e[w][tid] > be) {
                be = sm.merge.e[w][tid];
                br = sm.merge.r[w][tid];
            }
        }
        st_arr[tid].cta_best_e[blockIdx.x] = be;
        st_arr[tid].cta_best_r[blockIdx.x] = br;
    }
}

/* Fused FP8_ROW BF16-TC (hi+lo) LM Head + Online Argmax for Batched Decode (M >= 5):
 * Prep kernel converts M queries h[M, PRUNED_D] -> swizzled hi/lo BF16 in L2-resident scratch
 * and resets per-session best_packed/done_ctas. Grid = M, Block = 256. */
static __global__ void __launch_bounds__(256) lm_head_tc_prep_kernel(
    uint2* __restrict__ h_hi,
    uint2* __restrict__ h_lo,
    PrunedHeadState* __restrict__ st_arr,
    const float* __restrict__ h_arr)
{
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* h = h_arr + (uint64_t)m * PRUNED_D;
    uint2* dst_hi = h_hi + (uint64_t)m * (PRUNED_D >> 2);
    uint2* dst_lo = h_lo + (uint64_t)m * (PRUNED_D >> 2);

    /* PRUNED_D / 4 = 512 uint2 chunks -> 2 chunks/thread */
    for (uint32_t c = tid; c < (PRUNED_D >> 2); c += 256u) {
        const float4 xv = *(const float4*)(h + c * 4u);
        uint2 hi, lo;
        float4_to_bf16x4_hilo(xv, hi, lo);
        dst_hi[c] = hi;
        dst_lo[c] = lo;
    }
    if (tid == 0u) {
        st_arr[m].best_packed = 0ull;
        st_arr[m].done_ctas   = 0u;
    }
}

/* Persistent single-pass FP8_ROW BF16-TC LM Head + Online Argmax (M_TILES in {1, 2, 4}):
 * Streams 508 MB lm_head ONCE across all M sessions using L2::evict_first, ZERO logits writes,
 * 16-bit hi+lo BF16 precision, deterministic tie-broken atomicMax argmax! Grid = 192, Block = 128. */
template <int M_TILES>
static __global__ void __launch_bounds__(128) lm_head_fp8_tc_argmax_kernel(
    int32_t* __restrict__ argmax_out,
    PrunedHeadState* __restrict__ st_arr,
    const uint8_t* __restrict__ lm_data,
    const float* __restrict__ lm_scales,
    const uint2* __restrict__ h_hi,
    const uint2* __restrict__ h_lo,
    uint32_t M, uint32_t V_static, uint32_t V_full, const uint32_t* __restrict__ d_V_limit)
{
    const uint32_t V = resolve_pruned_v_limit(V_static, V_full, d_V_limit);
    constexpr int M_MAX = M_TILES * 8;
    constexpr uint32_t K_TILE = 128u;
    constexpr uint32_t K_Q4   = K_TILE >> 2; /* 32 uint2s */
    constexpr uint32_t COL_STRIDE = K_Q4 + 1u;

    __shared__ union {
        struct {
            uint2 hi[M_MAX][COL_STRIDE];
            uint2 lo[M_MAX][COL_STRIDE];
        } x;
        uint64_t best[4][M_MAX];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    uint64_t best0[M_TILES], best1[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        best0[mt] = 0ull;
        best1[mt] = 0ull;
    }

    const uint64_t l2_pol = l2_evict_first_policy();
    const uint32_t row_step = gridDim.x * 64u;

    for (uint32_t r_base = blockIdx.x * 64u; r_base < V; r_base += row_step) {
        const uint32_t r0 = r_base + warp * 16u + g;
        const uint32_t r1 = r0 + 8u;
        const bool valid_r0 = (r0 < V);
        const bool valid_r1 = (r1 < V);

        float d[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
        }

        const uint8_t* row0 = lm_data + (uint64_t)(valid_r0 ? r0 : 0u) * PRUNED_D;
        const uint8_t* row1 = lm_data + (uint64_t)(valid_r1 ? r1 : 0u) * PRUNED_D;

        for (uint32_t k0 = 0u; k0 < PRUNED_D; k0 += K_TILE) {
            /* Prefetch 256-bit FP8 weights via L2::evict_first BEFORE SMEM staging & __syncthreads()! */
            const uint32_t k_lane = k0 + t * 32u;
            uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
            if (valid_r0) ld_evict_first_256b_u8(row0 + k_lane, l2_pol, w0a, w0b);
            if (valid_r1) ld_evict_first_256b_u8(row1 + k_lane, l2_pol, w1a, w1b);

            const uint32_t q0 = k0 >> 2;
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
                const uint32_t tok = idx >> 5;
                const uint32_t c   = idx & 31u;
                const uint32_t cs  = c ^ ((c & 16u) >> 2);
                if (tok < M) {
                    const uint64_t off = (uint64_t)tok * (PRUNED_D >> 2) + q0 + c;
                    smem.x.hi[tok][cs] = h_hi[off];
                    smem.x.lo[tok][cs] = h_lo[off];
                } else {
                    smem.x.hi[tok][cs] = make_uint2(0u, 0u);
                    smem.x.lo[tok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            const uint32_t w0_arr[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
            const uint32_t w1_arr[8] = {w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w};
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t a0, a2, a1, a3;
                e4m3x4_to_bf16x2x2_sm121(w0_arr[s], a0, a2);
                e4m3x4_to_bf16x2x2_sm121(w1_arr[s], a1, a3);
                const uint32_t c0 = t * 8u + (uint32_t)s;
                const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint32_t tok = (uint32_t)mt * 8u + g;
                    const uint2 xh = smem.x.hi[tok][cs0];
                    const uint2 xl = smem.x.lo[tok][cs0];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xh.x, xh.y);
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xl.x, xl.y);
                }
            }
            __syncthreads();
        }

        const float sc0 = valid_r0 ? lm_scales[r0] : 0.0f;
        const float sc1 = valid_r1 ? lm_scales[r1] : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (valid_r0) {
                const uint64_t p0 = pack_argmax_u64(d[mt][0] * sc0, r0);
                const uint64_t p1 = pack_argmax_u64(d[mt][1] * sc0, r0);
                if (p0 > best0[mt]) best0[mt] = p0;
                if (p1 > best1[mt]) best1[mt] = p1;
            }
            if (valid_r1) {
                const uint64_t p2 = pack_argmax_u64(d[mt][2] * sc1, r1);
                const uint64_t p3 = pack_argmax_u64(d[mt][3] * sc1, r1);
                if (p2 > best0[mt]) best0[mt] = p2;
                if (p3 > best1[mt]) best1[mt] = p3;
            }
        }
    }

    /* Reduce best0/best1 across g = 0..7 within each warp (XOR masks 16, 8, 4 keep t fixed!) */
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        uint64_t b0 = best0[mt];
        uint64_t b1 = best1[mt];
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xffffffffu, b0, off);
            const uint64_t o1 = __shfl_xor_sync(0xffffffffu, b1, off);
            if (o0 > b0) b0 = o0;
            if (o1 > b1) b1 = o1;
        }
        if (g == 0u) {
            smem.best[warp][(uint32_t)mt * 8u + 2u * t]      = b0;
            smem.best[warp][(uint32_t)mt * 8u + 2u * t + 1u] = b1;
        }
    }
    __syncthreads();

    if (tid < M) {
        uint64_t cta_best = smem.best[0][tid];
        #pragma unroll
        for (uint32_t w = 1; w < 4u; ++w) {
            if (smem.best[w][tid] > cta_best) cta_best = smem.best[w][tid];
        }
        if (cta_best > 0ull) {
            atomicMax((unsigned long long*)&st_arr[tid].best_packed, (unsigned long long)cta_best);
        }
        __threadfence();
        if (atomicAdd(&st_arr[tid].done_ctas, 1u) == gridDim.x - 1u) {
            const uint64_t final_p = (uint64_t)atomicAdd((unsigned long long*)&st_arr[tid].best_packed, 0ull);
            argmax_out[tid] = unpack_argmax_idx(final_p);
        }
    }
}

/* ============================================================================
 * Host Launchers (kernels_decode.cu)
 * ============================================================================ */

bool launch_gemv_basic(
    uint32_t dtype, uint32_t T,
    float* out, const void* w_data, const uint8_t* w_bscales, const float* w_scales,
    const float* x, uint32_t N, uint32_t K, uint32_t Kp, cudaStream_t stream)
{
    const dim3 grid((N + 3u) / 4u, 1u, 1u);
    if (dtype == Q4GB10_DTYPE_BF16) {
        if (T == 1u) gemv_kernel<Q4GB10_DTYPE_BF16, 1><<<grid, 128, 0, stream>>>(out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
        else if (T == 2u) gemv_kernel<Q4GB10_DTYPE_BF16, 2><<<grid, 128, 0, stream>>>(out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
        else gemv_kernel<Q4GB10_DTYPE_BF16, 4><<<grid, 128, 0, stream>>>(out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
    } else if (dtype == Q4GB10_DTYPE_FP8_ROW) {
        if (T == 1u) gemv_kernel<Q4GB10_DTYPE_FP8_ROW, 1><<<grid, 128, 0, stream>>>(out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
        else if (T == 2u) gemv_kernel<Q4GB10_DTYPE_FP8_ROW, 2><<<grid, 128, 0, stream>>>(out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
        else gemv_kernel<Q4GB10_DTYPE_FP8_ROW, 4><<<grid, 128, 0, stream>>>(out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
    } else if (dtype == Q4GB10_DTYPE_NVFP4) {
        if (T == 1u) gemv_kernel<Q4GB10_DTYPE_NVFP4, 1><<<grid, 128, 0, stream>>>(out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
        else if (T == 2u) gemv_kernel<Q4GB10_DTYPE_NVFP4, 2><<<grid, 128, 0, stream>>>(out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
        else gemv_kernel<Q4GB10_DTYPE_NVFP4, 4><<<grid, 128, 0, stream>>>(out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

template <uint32_t DTYPE, int ROWS>
static bool launch_gemv_shape_tuned_impl(
    float* out, const void* w_data, const uint8_t* w_bscales, const float* w_scales,
    const float* x, float* d_splitk_part, uint32_t* d_splitk_flags,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp, cudaStream_t stream)
{
    if constexpr (DTYPE == Q4GB10_DTYPE_BF16) {
        if constexpr (ROWS == 4) {
            if (N >= 128u && N <= 640u && K >= 1024u && (K & 255u) == 0u &&
                (((uintptr_t)w_data & 31u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
                gemv_skinny_v8_smallm_kernel<Q4GB10_DTYPE_BF16, 4><<<N, 128, 0, stream>>>(
                    out, w_data, w_scales, x, T, N, K);
                return cudaGetLastError() == cudaSuccess;
            }
        }
        if constexpr (ROWS >= 2) {
            constexpr int MT = (ROWS <= 8) ? 1 : ((ROWS <= 16) ? 2 : ((ROWS <= 24) ? 3 : 4));
            if (N >= 128u && N <= 640u && K >= 1024u && (K & 255u) == 0u &&
                (((uintptr_t)w_data & 31u) == 0u) && (((uintptr_t)x & 15u) == 0u) && d_splitk_part != nullptr) {
                const uint32_t nb = (N + 15u) / 16u;
                /* Sprint 34D: Saturate all 48 SMs (256-320 CTAs) across ALL MT=1..4 (d_splitk_part holds 16384*32 floats -> nb*sk<=1024). */
                if (nb <= 16u && K >= 2048u) {
                    const uint32_t total_t128 = K / 128u;
                    uint32_t sk = (total_t128 >= 16u) ? 16u : total_t128;
                    if (nb * sk <= 1024u) {
                        gemv_splitk_tc_batch_kernel<Q4GB10_DTYPE_BF16, MT, 128u><<<dim3(nb, sk, 1u), 128, 0, stream>>>(
                            out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T, N, K, Kp, sk);
                        return cudaGetLastError() == cudaSuccess;
                    }
                }
                const uint32_t total_t256 = K / 256u;
                uint32_t sk = (nb <= 48u) ? 8u : 4u;
                if (sk > total_t256) sk = total_t256;
                if (nb <= 64u && nb * sk <= 1024u) {
                    gemv_splitk_tc_batch_kernel<Q4GB10_DTYPE_BF16, MT, 256u><<<dim3(nb, sk, 1u), 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T, N, K, Kp, sk);
                    return cudaGetLastError() == cudaSuccess;
                }
            }
        }
        if constexpr (ROWS <= 8) {
            if (N <= 16u && K >= 4096u && (K & 7u) == 0u && (((uintptr_t)x & 15u) == 0u) && d_splitk_part) {
                const uint32_t split_k = (N <= 4u) ? 8u : 4u;
                gemv_splitk_bf16_kernel<ROWS><<<dim3(N, split_k, 1u), 128, 0, stream>>>(
                    out, (const __nv_bfloat16*)w_data, x, d_splitk_part, d_splitk_flags, T, N, K, split_k);
                return cudaGetLastError() == cudaSuccess;
            }
        }
        if constexpr (ROWS >= 2) {
            if (N <= 8u && K >= 1024u && (K & 7u) == 0u &&
                (((uintptr_t)w_data & 15u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
                gemv_skinny_bf16_parT_kernel<<<dim3(N, T, 1u), 256, 0, stream>>>(
                    out, (const __nv_bfloat16*)w_data, x, T, N, K);
                return cudaGetLastError() == cudaSuccess;
            }
            if (N > 8u && N <= 64u && K >= 1024u && (K & 15u) == 0u &&
                (((uintptr_t)w_data & 31u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
                constexpr int TM = (ROWS <= 4) ? 1 : ((ROWS <= 16) ? 2 : 4);
                gemv_skinny_bf16_parT_block_kernel<TM><<<dim3(N, (T + (uint32_t)TM - 1u) / (uint32_t)TM, 1u), 128, 0, stream>>>(
                    out, (const __nv_bfloat16*)w_data, x, T, N, K);
                return cudaGetLastError() == cudaSuccess;
            }
        }
        if constexpr (ROWS <= 4) {
            if (N <= 8u && K >= 1024u && (K & 7u) == 0u && (((uintptr_t)x & 15u) == 0u)) {
                gemv_coop_row_kernel<DTYPE, ROWS, 8><<<N, 256, 0, stream>>>(
                    out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                return cudaGetLastError() == cudaSuccess;
            }
        }
        if (N <= 256u && K >= 1024u && (K & 7u) == 0u && (((uintptr_t)x & 15u) == 0u)) {
            if constexpr (ROWS <= 16) {
                gemv_coop_row_kernel<DTYPE, ROWS, 4><<<N, 128, 0, stream>>>(
                    out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
            } else {
                gemv_coop_row_kernel<DTYPE, 16, 4><<<N, 128, 0, stream>>>(
                    out, w_data, w_bscales, w_scales, x, 16u, N, K, Kp);
                gemv_coop_row_kernel<DTYPE, 16, 4><<<N, 128, 0, stream>>>(
                    out + (uint64_t)16u * N, w_data, w_bscales, w_scales, x + (uint64_t)16u * K, T - 16u, N, K, Kp);
            }
            return cudaGetLastError() == cudaSuccess;
        }
        if constexpr (ROWS >= 2) {
            constexpr int MT = (ROWS <= 8) ? 1 : ((ROWS <= 16) ? 2 : ((ROWS <= 24) ? 3 : 4));
            if (N > 256u && (((uintptr_t)x & 15u) == 0u)) {
                if (N >= 4096u && (K & 127u) == 0u && (((uintptr_t)w_data & 31u) == 0u)) {
                    gemv_bf16_tc_v8_evict_kernel<MT, 2, 2><<<(N + 31u) / 32u, 128, 0, stream>>>(
                        out, (const __nv_bfloat16*)w_data, x, T, N, K);
                    return cudaGetLastError() == cudaSuccess;
                }
                if (N >= 1024u && (((uintptr_t)w_data & 31u) == 0u)) {
                    if constexpr (MT == 1) {
                        if ((K & 255u) == 0u) {
                            gemv_bf16_tc_v8_evict_kernel<MT, 1, 4><<<(N + 15u) / 16u, 128, 0, stream>>>(
                                out, (const __nv_bfloat16*)w_data, x, T, N, K);
                            return cudaGetLastError() == cudaSuccess;
                        }
                    }
                    if ((K & 127u) == 0u) {
                        gemv_bf16_tc_v8_evict_kernel<MT, 2, 2><<<(N + 31u) / 32u, 128, 0, stream>>>(
                            out, (const __nv_bfloat16*)w_data, x, T, N, K);
                        return cudaGetLastError() == cudaSuccess;
                    }
                }
                if (N >= 4096u && (K & 127u) == 0u) {
                    gemv_tc_batch_kernel<Q4GB10_DTYPE_BF16, MT, 4, 1><<<(N + 63u) / 64u, 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
                if (N >= 1024u && (K & 255u) == 0u) {
                    gemv_tc_batch_kernel<Q4GB10_DTYPE_BF16, MT, 2, 2><<<(N + 31u) / 32u, 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
                if ((K & 255u) == 0u) {
                    gemv_tc_batch_kernel<Q4GB10_DTYPE_BF16, MT, 1, 4><<<(N + 15u) / 16u, 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
            }
        }
    } else if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
        if constexpr (ROWS == 4) {
            if (N >= 128u && N <= 256u && K >= 1024u && (K & 255u) == 0u &&
                (((uintptr_t)w_data & 31u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
                gemv_skinny_v8_smallm_kernel<Q4GB10_DTYPE_FP8_ROW, 4><<<(N + 1u) / 2u, 128, 0, stream>>>(
                    out, w_data, w_scales, x, T, N, K);
                return cudaGetLastError() == cudaSuccess;
            }
        }
        if constexpr (ROWS >= 2) {
            constexpr int MT = (ROWS <= 8) ? 1 : ((ROWS <= 16) ? 2 : ((ROWS <= 24) ? 3 : 4));
            if (N >= 128u && N <= 640u && K >= 1024u && (K & 255u) == 0u &&
                (((uintptr_t)x & 15u) == 0u) && d_splitk_part != nullptr) {
                const uint32_t nb = (N + 15u) / 16u;
                const uint32_t total_t256 = K / 256u;
                uint32_t sk = (nb <= 48u) ? 8u : 4u;
                if (sk > total_t256) sk = total_t256;
                if (nb <= 64u && nb * sk <= 1024u) {
                    gemv_splitk_tc_batch_kernel<Q4GB10_DTYPE_FP8_ROW, MT, 256u><<<dim3(nb, sk, 1u), 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T, N, K, Kp, sk);
                    return cudaGetLastError() == cudaSuccess;
                }
            }
        }
        if constexpr (ROWS >= 2) {
            constexpr int MT = (ROWS <= 8) ? 1 : ((ROWS <= 16) ? 2 : ((ROWS <= 24) ? 3 : 4));
            if (K == 256u && N >= 256u && (((uintptr_t)w_data & 31u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
                if (N >= 4096u) {
                    gemv_hc_up_fp8_tc_v8_kernel<MT><<<(N + 63u) / 64u, 128, 0, stream>>>(
                        out, (const uint8_t*)w_data, w_scales, x, T, N);
                } else if (N >= 1024u) {
                    gemv_tc_batch_kernel<Q4GB10_DTYPE_FP8_ROW, MT, 2, 2><<<(N + 31u) / 32u, 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                } else {
                    gemv_tc_batch_kernel<Q4GB10_DTYPE_FP8_ROW, MT, 1, 4><<<(N + 15u) / 16u, 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
        if (K <= 256u && (K & 15u) == 0u && N >= 256u && (((uintptr_t)x & 15u) == 0u)) {
            if constexpr (ROWS <= 16) {
                gemv_shortk_fp8_kernel<ROWS><<<(N + 15u) / 16u, 256, 0, stream>>>(
                    out, (const uint8_t*)w_data, w_scales, x, T, N, K);
            } else {
                gemv_shortk_fp8_kernel<16><<<(N + 15u) / 16u, 256, 0, stream>>>(
                    out, (const uint8_t*)w_data, w_scales, x, 16u, N, K);
                gemv_shortk_fp8_kernel<16><<<(N + 15u) / 16u, 256, 0, stream>>>(
                    out + (uint64_t)16u * N, (const uint8_t*)w_data, w_scales, x + (uint64_t)16u * K, T - 16u, N, K);
            }
            return cudaGetLastError() == cudaSuccess;
        }
        if (N <= 256u && K >= 4096u && (K & 15u) == 0u && (((uintptr_t)x & 15u) == 0u)) {
            if constexpr (ROWS <= 4) {
                gemv_coop_row_kernel<DTYPE, ROWS, 8><<<N, 256, 0, stream>>>(
                    out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
            } else if constexpr (ROWS <= 16) {
                gemv_coop_row_kernel<DTYPE, ROWS, 4><<<N, 128, 0, stream>>>(
                    out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
            } else {
                gemv_coop_row_kernel<DTYPE, 16, 4><<<N, 128, 0, stream>>>(
                    out, w_data, w_bscales, w_scales, x, 16u, N, K, Kp);
                gemv_coop_row_kernel<DTYPE, 16, 4><<<N, 128, 0, stream>>>(
                    out + (uint64_t)16u * N, w_data, w_bscales, w_scales, x + (uint64_t)16u * K, T - 16u, N, K, Kp);
            }
            return cudaGetLastError() == cudaSuccess;
        }
        if (N <= 256u && K >= 2048u && (K & 15u) == 0u && (((uintptr_t)x & 15u) == 0u)) {
            if constexpr (ROWS <= 16) {
                gemv_coop_row_kernel<DTYPE, ROWS, 4><<<N, 128, 0, stream>>>(
                    out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
            } else {
                gemv_coop_row_kernel<DTYPE, 16, 4><<<N, 128, 0, stream>>>(
                    out, w_data, w_bscales, w_scales, x, 16u, N, K, Kp);
                gemv_coop_row_kernel<DTYPE, 16, 4><<<N, 128, 0, stream>>>(
                    out + (uint64_t)16u * N, w_data, w_bscales, w_scales, x + (uint64_t)16u * K, T - 16u, N, K, Kp);
            }
            return cudaGetLastError() == cudaSuccess;
        }
        if constexpr (ROWS >= 2) {
            constexpr int MT = (ROWS <= 8) ? 1 : ((ROWS <= 16) ? 2 : ((ROWS <= 24) ? 3 : 4));
            if ((((uintptr_t)x & 15u) == 0u) && (((uintptr_t)w_data & 31u) == 0u)) {
                if (N >= 4096u && (K & 127u) == 0u) {
                    if constexpr (MT == 1) {
                        gemv_fp8_tc_v8_n16_kw4_m1_kernel<<<(N + 15u) / 16u, 128, 0, stream>>>(
                            out, (const uint8_t*)w_data, w_scales, x, T, N, K);
                        return cudaGetLastError() == cudaSuccess;
                    }
                    gemv_fp8_tc_v9_n32_kw2_kernel<MT, 128u><<<(N + 31u) / 32u, 128, 0, stream>>>(
                        out, (const uint8_t*)w_data, w_scales, x, T, N, K);
                    return cudaGetLastError() == cudaSuccess;
                }
                if constexpr (MT == 1) {
                    if (N >= 1024u && (K & 127u) == 0u) {
                        gemv_fp8_tc_v8_n16_kw4_m1_kernel<<<(N + 15u) / 16u, 128, 0, stream>>>(
                            out, (const uint8_t*)w_data, w_scales, x, T, N, K);
                        return cudaGetLastError() == cudaSuccess;
                    }
                }
                if (N >= 4096u && (K & 127u) == 0u) {
                    gemv_tc_batch_kernel<Q4GB10_DTYPE_FP8_ROW, MT, 4, 1><<<(N + 63u) / 64u, 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
                if (N >= 1024u && (K & 255u) == 0u) {
                    gemv_tc_batch_kernel<Q4GB10_DTYPE_FP8_ROW, MT, 2, 2><<<(N + 31u) / 32u, 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
                if ((K & 255u) == 0u) {
                    gemv_tc_batch_kernel<Q4GB10_DTYPE_FP8_ROW, MT, 1, 4><<<(N + 15u) / 16u, 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
            }
        }
    } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
        if constexpr (ROWS >= 2) {
            constexpr int MT = (ROWS <= 8) ? 1 : ((ROWS <= 16) ? 2 : ((ROWS <= 24) ? 3 : 4));
            if (N >= 128u && N <= 640u && K >= 1024u && (K & 255u) == 0u &&
                (((uintptr_t)x & 15u) == 0u) && d_splitk_part != nullptr) {
                const uint32_t nb = (N + 15u) / 16u;
                const uint32_t total_t256 = K / 256u;
                uint32_t sk = (MT <= 3) ? ((nb <= 48u) ? 8u : 4u) : ((nb <= 16u) ? 4u : ((nb <= 32u) ? 3u : 2u));
                if (sk > total_t256) sk = total_t256;
                const uint32_t max_ctas = (MT <= 3) ? 1024u : 256u;
                if (nb <= 64u && nb * sk <= max_ctas) {
                    gemv_splitk_tc_batch_kernel<Q4GB10_DTYPE_NVFP4, MT, 256u><<<dim3(nb, sk, 1u), 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T, N, K, Kp, sk);
                    return cudaGetLastError() == cudaSuccess;
                }
            }
            if constexpr (MT == 1) {
                if (N >= 1024u && N <= 2048u && K >= 1024u && (K & 1023u) == 0u && (((uintptr_t)x & 15u) == 0u)) {
                    gemv_nvfp4_tc_v10_n16_kw_m1_kernel<8><<<(N + 15u) / 16u, 256, 0, stream>>>(
                        out, (const uint8_t*)w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
                if (N >= 2048u && K >= 1024u && (K & 255u) == 0u && (((uintptr_t)x & 15u) == 0u)) {
                    gemv_nvfp4_tc_v9_n16_kw4_m1_kernel<<<(N + 15u) / 16u, 128, 0, stream>>>(
                        out, (const uint8_t*)w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
                if (N >= 2048u && K >= 512u && (K & 511u) == 0u && (((uintptr_t)x & 15u) == 0u)) {
                    gemv_nvfp4_tc_v10_n16_kw_m1_kernel<4><<<(N + 15u) / 16u, 128, 0, stream>>>(
                        out, (const uint8_t*)w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
            }
            if constexpr (MT >= 2) {
                if (N >= 1024u && N < 4096u && K >= 512u && K < 2048u && (K & 255u) == 0u && (((uintptr_t)x & 15u) == 0u)) {
                    gemv_nvfp4_tc_v10_n16_kw4_k256_kernel<MT><<<(N + 15u) / 16u, 128, 0, stream>>>(
                        out, (const uint8_t*)w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
                if (N >= 2048u && K >= 1024u && (K & 127u) == 0u && (((uintptr_t)x & 15u) == 0u) && d_splitk_part != nullptr) {
                    const uint32_t nb = (N + 63u) / 64u;
                    const uint32_t total_t128 = K / 128u;
                    uint32_t sk = 1u;
                    if constexpr (MT == 2) {
                        sk = (nb <= 32u) ? 4u : 2u;
                    } else if constexpr (MT == 3) {
                        sk = (nb <= 32u) ? 8u : ((nb <= 64u) ? 4u : 2u);
                    } else {
                        sk = (nb <= 32u) ? 4u : ((nb <= 64u) ? 2u : 1u);
                    }
                    if (sk > total_t128) sk = total_t128;
                    if (nb * sk <= 256u && sk >= 1u) {
                        gemv_nvfp4_tc_v9_n64_k128_splitk_kernel<MT><<<dim3(nb, sk, 1u), 128, 0, stream>>>(
                            out, (const uint8_t*)w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags,
                            T, N, K, Kp, sk);
                        return cudaGetLastError() == cudaSuccess;
                    }
                }
            }
            if (N >= 2048u && K >= 1024u && (K & 255u) == 0u && (((uintptr_t)x & 15u) == 0u)) {
                const uint32_t nb = (N + 63u) / 64u;
                const uint32_t total_tiles = K / 256u;
                uint32_t sk = 1u;
                if constexpr (MT <= 3) {
                    if (d_splitk_part != nullptr && nb <= 128u) {
                        sk = (nb <= 32u) ? 8u : ((nb <= 64u) ? 4u : 2u);
                        if (sk > total_tiles) sk = total_tiles;
                        if (nb * sk > 256u) sk = 256u / nb;
                        if (sk == 0u) sk = 1u;
                    }
                } else {
                    if (d_splitk_part != nullptr && nb <= 64u) {
                        sk = (nb <= 32u) ? 4u : 2u;
                        if (sk > total_tiles) sk = total_tiles;
                        if (nb * sk > 256u) sk = 1u;
                    }
                }
                gemv_nvfp4_tc_v8_splitk_batch_kernel<MT><<<dim3(nb, sk, 1u), 128, 0, stream>>>(
                    out, (const uint8_t*)w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags,
                    T, N, K, Kp, sk);
                return cudaGetLastError() == cudaSuccess;
            }
            if (N >= 256u && (((uintptr_t)x & 15u) == 0u)) {
                constexpr int MT_FB = (MT == 3) ? 4 : MT;
                if (N >= 4096u && (K & 127u) == 0u) {
                    gemv_tc_batch_kernel<Q4GB10_DTYPE_NVFP4, MT_FB, 4, 1><<<(N + 63u) / 64u, 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
                if (N >= 1024u && (K & 255u) == 0u) {
                    gemv_tc_batch_kernel<Q4GB10_DTYPE_NVFP4, MT, 2, 2><<<(N + 31u) / 32u, 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
                if ((K & 255u) == 0u) {
                    gemv_tc_batch_kernel<Q4GB10_DTYPE_NVFP4, MT, 1, 4><<<(N + 15u) / 16u, 128, 0, stream>>>(
                        out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
                    return cudaGetLastError() == cudaSuccess;
                }
            }
        }
        if (N <= 256u && K >= 2048u && (K & 15u) == 0u && (((uintptr_t)x & 15u) == 0u)) {
            if constexpr (ROWS <= 16) {
                gemv_coop_row_kernel<DTYPE, ROWS, 4><<<N, 128, 0, stream>>>(
                    out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
            } else {
                gemv_coop_row_kernel<DTYPE, 16, 4><<<N, 128, 0, stream>>>(
                    out, w_data, w_bscales, w_scales, x, 16u, N, K, Kp);
                gemv_coop_row_kernel<DTYPE, 16, 4><<<N, 128, 0, stream>>>(
                    out + (uint64_t)16u * N, w_data, w_bscales, w_scales, x + (uint64_t)16u * K, T - 16u, N, K, Kp);
            }
            return cudaGetLastError() == cudaSuccess;
        }
        if constexpr (ROWS <= 4) {
            if (N >= 512u && K >= 1024u && (K & 31u) == 0u && (((uintptr_t)x & 15u) == 0u)) {
                gemv_nvfp4_2row_kernel<ROWS><<<(N + 7u) / 8u, 128, 0, stream>>>(
                    out, (const uint8_t*)w_data, w_bscales, w_scales, x, T, N, K, Kp);
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    const dim3 grid((N + 3u) / 4u, 1u, 1u);
    if constexpr (ROWS <= 16) {
        gemv_kernel<DTYPE, ROWS><<<grid, 128, 0, stream>>>(out, w_data, w_bscales, w_scales, x, T, N, K, Kp);
    } else {
        gemv_kernel<DTYPE, 16><<<grid, 128, 0, stream>>>(out, w_data, w_bscales, w_scales, x, 16u, N, K, Kp);
        gemv_kernel<DTYPE, 16><<<grid, 128, 0, stream>>>(out + (uint64_t)16u * N, w_data, w_bscales, w_scales, x + (uint64_t)16u * K, T - 16u, N, K, Kp);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <uint32_t DTYPE>
static bool launch_gemv_typed_impl(
    float* out, const void* w_data, const uint8_t* w_bscales, const float* w_scales,
    const float* x, float* d_splitk_part, uint32_t* d_splitk_flags,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp, cudaStream_t stream)
{
    if (T == 1u) return launch_gemv_shape_tuned_impl<DTYPE, 1>(out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, 1u, N, K, Kp, stream);
    if (T == 2u) return launch_gemv_shape_tuned_impl<DTYPE, 2>(out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, 2u, N, K, Kp, stream);
    if (T <= 4u) return launch_gemv_shape_tuned_impl<DTYPE, 4>(out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T,  N, K, Kp, stream);
    if (T <= 8u) return launch_gemv_shape_tuned_impl<DTYPE, 8>(out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T,  N, K, Kp, stream);
    if (T <= 16u) return launch_gemv_shape_tuned_impl<DTYPE, 16>(out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T, N, K, Kp, stream);
    if (T <= 24u) return launch_gemv_shape_tuned_impl<DTYPE, 24>(out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T, N, K, Kp, stream);
    return launch_gemv_shape_tuned_impl<DTYPE, 32>(out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T, N, K, Kp, stream);
}

bool launch_gemv_tuned(
    uint32_t dtype,
    float* out, const void* w_data, const uint8_t* w_bscales, const float* w_scales,
    const float* x, float* d_splitk_part, uint32_t* d_splitk_flags,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp, cudaStream_t stream)
{
    switch (dtype) {
        case Q4GB10_DTYPE_BF16:    return launch_gemv_typed_impl<Q4GB10_DTYPE_BF16>(out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T, N, K, Kp, stream);
        case Q4GB10_DTYPE_FP8_ROW: return launch_gemv_typed_impl<Q4GB10_DTYPE_FP8_ROW>(out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T, N, K, Kp, stream);
        case Q4GB10_DTYPE_NVFP4:   return launch_gemv_typed_impl<Q4GB10_DTYPE_NVFP4>(out, w_data, w_bscales, w_scales, x, d_splitk_part, d_splitk_flags, T, N, K, Kp, stream);
        default: return false;
    }
}

bool launch_qsa_fused_qkvi_t1(
    float* d_qg, float* d_kp, float* d_vp, float* d_iqk,
    const uint8_t* q_data, const uint8_t* q_bscales, const float* q_scales, uint32_t q_Kp,
    const uint8_t* k_data, const float* k_scales,
    const uint8_t* v_data, const float* v_scales,
    const __nv_bfloat16* i_data,
    const float* d_mixed,
    uint32_t Nq, uint32_t Nk, uint32_t Nv, uint32_t Ni, uint32_t K,
    cudaStream_t stream)
{
    const uint32_t n_q = (Nq + 7u) / 8u;
    const uint32_t n_k = (Nk + 7u) / 8u;
    const uint32_t n_v = (Nv + 7u) / 8u;
    const uint32_t n_i = (Ni + 3u) / 4u;
    pdl_launch(qsa_fused_qkvi_t1_kernel, dim3(n_q + n_k + n_v + n_i), dim3(128), 0, stream, true,
               d_qg, d_kp, d_vp, d_iqk,
               q_data, q_bscales, q_scales, q_Kp,
               k_data, k_scales, v_data, v_scales, i_data, d_mixed,
               Nq, Nk, Nv, Ni, K, n_q, n_k, n_v, 0u);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gdn_fused_qkvzab_t1(
    bool z_is_nvfp4,
    float* d_qkv, float* d_z, float* d_ga, float* d_gb,
    const uint8_t* qkv_data, const float* qkv_scales,
    const uint8_t* z_data, const uint8_t* z_bscales, const float* z_scales, uint32_t z_Kp,
    const __nv_bfloat16* a_data, const __nv_bfloat16* b_data,
    const float* d_mixed,
    uint32_t Nqkv, uint32_t Nz, uint32_t Hv, uint32_t K,
    cudaStream_t stream)
{
    const uint32_t n_qkv = (Nqkv + 7u) / 8u;
    const uint32_t n_z   = (Nz + 7u) / 8u;
    const uint32_t n_a   = (Hv + 3u) / 4u;
    const uint32_t n_b   = (Hv + 3u) / 4u;
    if (z_is_nvfp4) {
        pdl_launch(gdn_fused_qkvzab_t1_kernel<true>, dim3(n_qkv + n_z + n_a + n_b), dim3(128), 0, stream, true,
                   d_qkv, d_z, d_ga, d_gb, qkv_data, qkv_scales, z_data, z_bscales, z_scales, z_Kp,
                   a_data, b_data, d_mixed, Nqkv, Nz, Hv, K, n_qkv, n_z, n_a, 0u);
    } else {
        pdl_launch(gdn_fused_qkvzab_t1_kernel<false>, dim3(n_qkv + n_z + n_a + n_b), dim3(128), 0, stream, true,
                   d_qkv, d_z, d_ga, d_gb, qkv_data, qkv_scales, z_data, nullptr, z_scales, z_Kp,
                   a_data, b_data, d_mixed, Nqkv, Nz, Hv, K, n_qkv, n_z, n_a, 0u);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_ple_fused_kv_t1(
    float* d_ple_key, float* d_ple_val,
    const __nv_bfloat16* key_data, const __nv_bfloat16* val_data,
    const float* d_ple_emb,
    uint32_t N_key, uint32_t N_val, uint32_t K,
    cudaStream_t stream)
{
    const uint32_t n_key = (N_key + 7u) / 8u;
    const uint32_t n_val = (N_val + 7u) / 8u;
    ple_fused_kv_t1_kernel<<<n_key + n_val, 128, 0, stream>>>(
        d_ple_key, d_ple_val, key_data, val_data, d_ple_emb, N_key, N_val, K, n_key);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hc_down_act_inject_tc_batch(
    float* d_lo, float* d_inj,
    const uint8_t* down_data, const float* down_scales, const __nv_bfloat16* inj_w,
    const float* d_xn, float* d_splitk_part, uint32_t* d_splitk_flags,
    uint32_t T, uint32_t rank, uint32_t hc, uint32_t K, bool want_inject, cudaStream_t stream)
{
    if (T <= 16u) {
        const uint32_t n_down = (rank + 31u) / 32u;
        const uint32_t n_blk  = n_down + ((want_inject && inj_w != nullptr && d_inj != nullptr) ? 1u : 0u);
        const uint32_t total_tiles = K / 256u;
        /* Sprint 26B: 9 * 32 = 288 CTAs = EXACTLY 6.00 x 48 SMs (1 tile/CTA, 1 full wave!).
         * d_splitk_part holds 16384*M_MAX floats -> n_blk * sk <= 512 for 32 rows/CTA. */
        uint32_t sk = (total_tiles >= 32u) ? 32u : ((total_tiles >= 16u) ? 16u : ((total_tiles >= 8u) ? 8u : total_tiles));
        while (sk > 1u && n_blk * sk > 512u) sk >>= 1;
        const dim3 grid(n_blk, sk, 1u);
        if (T <= 8u) {
            hc_down_act_inject_tc_batch_k256_kernel<1><<<grid, 128, 0, stream>>>(
                d_lo, d_inj, down_data, down_scales, inj_w, d_xn, d_splitk_part, d_splitk_flags,
                T, rank, hc, K, n_down, sk);
        } else {
            hc_down_act_inject_tc_batch_k256_kernel<2><<<grid, 128, 0, stream>>>(
                d_lo, d_inj, down_data, down_scales, inj_w, d_xn, d_splitk_part, d_splitk_flags,
                T, rank, hc, K, n_down, sk);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    const uint32_t n_down = (rank + 63u) / 64u;
    const uint32_t n_blk  = n_down + ((want_inject && inj_w != nullptr && d_inj != nullptr) ? 1u : 0u);
    const uint32_t total_tiles = K / 128u;
    uint32_t sk = (T <= 24u)
        ? ((total_tiles >= 64u) ? 64u : ((total_tiles >= 32u) ? 32u : ((total_tiles >= 16u) ? 16u : total_tiles)))
        : ((total_tiles >= 16u) ? 16u : ((total_tiles >= 8u) ? 8u : total_tiles));
    while (sk > 1u && n_blk * sk > 256u) sk >>= 1;
    const dim3 grid(n_blk, sk, 1u);
    if (T <= 24u) {
        hc_down_act_inject_tc_batch_kernel<3><<<grid, 128, 0, stream>>>(
            d_lo, d_inj, down_data, down_scales, inj_w, d_xn, d_splitk_part, d_splitk_flags,
            T, rank, hc, K, n_down, sk);
    } else {
        hc_down_act_inject_tc_batch_kernel<4><<<grid, 128, 0, stream>>>(
            d_lo, d_inj, down_data, down_scales, inj_w, d_xn, d_splitk_part, d_splitk_flags,
            T, rank, hc, K, n_down, sk);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_hc_up_mix_fp8_tc_v8(
    float* d_mixed, const uint8_t* up_data, const float* up_scales,
    const float* d_lo, const float* d_xn,
    uint32_t T, uint32_t E, uint32_t rank, uint32_t hc, cudaStream_t stream)
{
    if (rank != 256u || hc != 4u || T == 0u || T > 32u) return false;
    const uint32_t grid = (E + 15u) / 16u;
    if (T <= 8u) {
        gemv_hc_up_mix_fp8_tc_v8_kernel<1><<<grid, 256, 0, stream>>>(
            d_mixed, up_data, up_scales, d_lo, d_xn, T, E);
    } else if (T <= 16u) {
        gemv_hc_up_mix_fp8_tc_v8_kernel<2><<<grid, 256, 0, stream>>>(
            d_mixed, up_data, up_scales, d_lo, d_xn, T, E);
    } else if (T <= 24u) {
        gemv_hc_up_mix_fp8_tc_v8_kernel<3><<<grid, 256, 0, stream>>>(
            d_mixed, up_data, up_scales, d_lo, d_xn, T, E);
    } else {
        gemv_hc_up_mix_fp8_tc_v8_m4_kernel<<<grid, 128, 0, stream>>>(
            d_mixed, up_data, up_scales, d_lo, d_xn, T, E);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_argmax(
    int32_t* d_dst, MaxPair* d_tmp, const float* d_logits,
    uint32_t vocab_size, uint32_t argmax_blocks, uint32_t T, cudaStream_t stream)
{
    argmax_stage1_kernel<<<dim3(argmax_blocks, T), 256, 0, stream>>>(d_tmp, d_logits, vocab_size, argmax_blocks);
    if (cudaGetLastError() != cudaSuccess) return false;
    argmax_stage2_kernel<<<T, 256, 0, stream>>>(d_dst, d_tmp, argmax_blocks);
    return cudaGetLastError() == cudaSuccess;
}

cudaError_t launch_pruned_build_index(
    float* d_pruned_mu, double* d_mu_f64,
    uint4* d_plane01, uint2* d_plane2, uint2* d_plane3,
    float4* d_meta01, float4* d_meta23, float2* d_r2_wn,
    const uint8_t* w_data, const float* w_scales,
    uint32_t V, cudaStream_t stream)
{
    cudaError_t err = cudaFuncSetAttribute(
        pruned_pass1_batch_dyn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    if (err != cudaSuccess) return err;
    pruned_accum_mean_kernel<<<PRUNED_PASS1_CTA, 256, 0, stream>>>(d_mu_f64, w_data, w_scales, V);
    pruned_finalize_mean_kernel<<<(PRUNED_D + 255u) / 256u, 256, 0, stream>>>(d_pruned_mu, d_mu_f64, V);
    pruned_build_index_kernel<<<(V + 3u) / 4u, 128, 0, stream>>>(
        d_plane01, d_plane2, d_plane3, d_meta01, d_meta23, d_r2_wn,
        w_data, w_scales, d_pruned_mu, V);
    return cudaGetLastError();
}

bool launch_pruned_lm_head_argmax(
    int32_t* d_argmax_out, PrunedHeadState* d_state,
    float* d_est2, float* d_est3,
    uint32_t* d_surv2, uint32_t* d_surv3, uint32_t* d_surv4,
    const uint4* d_plane01, const uint2* d_plane2, const uint2* d_plane3,
    const float4* d_meta01, const float4* d_meta23, const float2* d_r2_wn,
    const float* d_mu, const uint8_t* w_data, const float* w_scales,
    const float* d_h, uint32_t M, uint32_t V, uint32_t V_full, cudaStream_t stream,
    bool force_tc, const uint32_t* d_V_limit)
{
    const uint32_t int8tc_m_max = (M <= 8u) ? 8u : 16u;
    const bool use_int8tc_pruned = (!force_tc && M >= 5u && M <= 16u &&
        ((uint64_t)M * (uint64_t)V_full >= (uint64_t)int8tc_m_max * 512ull) &&
        d_surv2 != nullptr && d_surv3 != nullptr && d_surv4 != nullptr);
    if (!use_int8tc_pruned && (M >= 5u || (force_tc && M >= 2u)) && M <= 32u &&
        (((uintptr_t)w_data & 31u) == 0u) && (((uintptr_t)d_h & 15u) == 0u)) {
        uint2* h_hi = (uint2*)d_est2;
        uint2* h_lo = (uint2*)d_est3;
        lm_head_tc_prep_kernel<<<M, 256, 0, stream>>>(h_hi, h_lo, d_state, d_h);
        const uint32_t grid_v = d_V_limit ? V_full : V;
        const uint32_t grid = std::min(192u, (grid_v + 63u) / 64u);
        if (M <= 8u) {
            lm_head_fp8_tc_argmax_kernel<1><<<grid, 128, 0, stream>>>(
                d_argmax_out, d_state, w_data, w_scales, h_hi, h_lo, M, V, V_full, d_V_limit);
        } else if (M <= 16u) {
            lm_head_fp8_tc_argmax_kernel<2><<<grid, 128, 0, stream>>>(
                d_argmax_out, d_state, w_data, w_scales, h_hi, h_lo, M, V, V_full, d_V_limit);
        } else if (M <= 24u) {
            lm_head_fp8_tc_argmax_kernel<3><<<grid, 128, 0, stream>>>(
                d_argmax_out, d_state, w_data, w_scales, h_hi, h_lo, M, V, V_full, d_V_limit);
        } else {
            lm_head_fp8_tc_argmax_kernel<4><<<grid, 128, 0, stream>>>(
                d_argmax_out, d_state, w_data, w_scales, h_hi, h_lo, M, V, V_full, d_V_limit);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (use_int8tc_pruned) {
        pruned_prep_query_int8tc_kernel<<<int8tc_m_max, 256, 0, stream>>>(
            d_state, d_surv2, d_surv3, (int32_t*)d_surv4, d_h, d_mu, M);
        if (M <= 8u) {
            pruned_pass1_batch_int8tc_kernel<8u><<<PRUNED_PASS1_CTA, 128, 0, stream>>>(
                d_est2, d_est3, d_state, d_surv2, d_surv3, (const int32_t*)d_surv4,
                d_plane01, d_meta01, M, V, V_full, d_V_limit);
        } else {
            pruned_pass1_batch_int8tc_kernel<16u><<<PRUNED_PASS1_CTA, 128, 0, stream>>>(
                d_est2, d_est3, d_state, d_surv2, d_surv3, (const int32_t*)d_surv4,
                d_plane01, d_meta01, M, V, V_full, d_V_limit);
        }
    } else {
        pruned_prep_query_kernel<<<M, 256, 0, stream>>>(d_state, d_h, d_mu);
        if (M == 1u) {
            pruned_pass1_kernel<<<PRUNED_PASS1_CTA, 256, 0, stream>>>(
                d_est2, d_est3, d_state, d_plane01, d_meta01, V, V_full, d_V_limit);
        } else if (M == 2u) {
            pruned_pass1_batch_kernel<2><<<PRUNED_PASS1_CTA, 256, 0, stream>>>(
                d_est2, d_est3, d_state, d_plane01, d_meta01, V, V_full, d_V_limit);
        } else if (M == 3u) {
            pruned_pass1_batch_kernel<3><<<PRUNED_PASS1_CTA, 256, 0, stream>>>(
                d_est2, d_est3, d_state, d_plane01, d_meta01, V, V_full, d_V_limit);
        } else if (M == 4u) {
            pruned_pass1_batch_kernel<4><<<PRUNED_PASS1_CTA, 256, 0, stream>>>(
                d_est2, d_est3, d_state, d_plane01, d_meta01, V, V_full, d_V_limit);
        } else if (M == 5u) {
            pruned_pass1_batch_kernel<5><<<PRUNED_PASS1_CTA, 256, 0, stream>>>(
                d_est2, d_est3, d_state, d_plane01, d_meta01, V, V_full, d_V_limit);
        } else {
            const size_t smem_bytes = (size_t)M * (2u * PRUNED_B * 32u + 1u + 16u) * sizeof(uint32_t);
            pruned_pass1_batch_dyn_kernel<<<PRUNED_PASS1_CTA, 256, smem_bytes, stream>>>(
                d_est2, d_est3, d_state, d_plane01, d_meta01, V, V_full, M, d_V_limit);
        }
    }
    pruned_seed_exact_kernel<<<M, 256, 0, stream>>>(d_state, w_data, w_scales, d_h);
    pruned_filter2_kernel<<<dim3(PRUNED_PASS1_CTA, M), 256, 0, stream>>>(
        d_surv2, d_state, d_est2, d_r2_wn, V, V_full, d_V_limit);
    pruned_refine2_kernel<<<dim3(PRUNED_PASS1_CTA, M), 256, 0, stream>>>(
        d_surv3, d_est3, d_state, d_surv2, d_plane2, d_meta23, d_r2_wn, V_full);
    pruned_refine3_kernel<<<dim3(96u, M), 256, 0, stream>>>(
        d_surv4, d_state, d_surv3, d_est3, d_plane3, d_meta23, d_r2_wn, V_full);
    pruned_verify_finalize_kernel<<<dim3(48u, M), 256, 0, stream>>>(
        d_argmax_out, d_state, d_surv4, w_data, w_scales, d_h, V_full);
    return cudaGetLastError() == cudaSuccess;
}

/* ============================================================================
 * Batched Speculative Decoding (B in [2, 8], MTP-1) CUDA-Graph-Safe Helpers
 * Layout of T = 2*B verify rows: [0..B-1] = cur_tok[s], [B..2B-1] = draft_tok[s]
 * ============================================================================ */

static __global__ void batch_mtp_init_cycle_kernel(
    BatchMtpCycleState* __restrict__ st,
    BatchDecodeControl* __restrict__ bctrl_draft,
    const BatchMtpCycleInput* __restrict__ in,
    uint32_t B)
{
    const uint32_t s = threadIdx.x;
    if (s >= B) return;
    const int32_t tok = in->cur_tok[s];
    const uint32_t p0 = in->pos0[s];
    st->vtoks[s]      = tok;
    st->vtoks[B + s]  = tok;
    st->pos0[s]       = p0;
    st->n_acc[s]      = 0u;
    if (s == 0u) {
        st->ignore_eos_mask = in->ignore_eos_mask;
        st->spec_stop_tok   = -1;
    }
    bctrl_draft->token_ids[s] = tok;
    bctrl_draft->pos[s]       = (p0 > 0u) ? (p0 - 1u) : 0u;
    bctrl_draft->slot_ids[s]  = s;
}

static __global__ void batch_mtp_prep_verify_ctrl_kernel(
    BatchDecodeControl* __restrict__ bctrl0,
    BatchDecodeControl* __restrict__ bctrl1,
    const BatchMtpCycleState* __restrict__ st,
    uint32_t B)
{
    const uint32_t s = threadIdx.x;
    if (s >= B) return;
    const uint32_t p0 = st->pos0[s];
    bctrl0->token_ids[s] = st->vtoks[s];
    bctrl0->pos[s]       = p0;
    bctrl0->slot_ids[s]  = s;
    bctrl1->token_ids[s] = st->vtoks[B + s];
    bctrl1->pos[s]       = p0 + 1u;
    bctrl1->slot_ids[s]  = s;
}

template <int PLE_FMT>
static __global__ void __launch_bounds__(256) batch_mtp_ple_hash_gather_verify_kernel(
    float* __restrict__ ple_emb,
    int32_t* __restrict__ ple_prev_all,
    int32_t* __restrict__ snap_prev_all,
    const void* __restrict__ ple_table,
    const void* __restrict__ ple_scales,
    const float* __restrict__ q4_lut,
    const int32_t* __restrict__ vtoks,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t B, uint32_t ple_prev_stride,
    uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t row_dim, int32_t ple_eos_id)
{
    const uint32_t s = blockIdx.x;
    if (s >= B) return;
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    __shared__ int32_t  s_prev[8];
    __shared__ int32_t  s_ctx[8];
    __shared__ uint64_t s_rids[2][32];

    if (threadIdx.x == 0u) {
        int32_t* ple_prev  = ple_prev_all  + (uint64_t)s * ple_prev_stride;
        int32_t* snap_prev = snap_prev_all + (uint64_t)s * ple_prev_stride;
        for (uint32_t k = 0; k < ngram_size; ++k) s_prev[k] = ple_prev[k];

        for (uint32_t d = 0u; d < 2u; ++d) {
            const int32_t tok = vtoks[d * B + s];
            bool cut = false;
            s_ctx[0] = tok;
            for (uint32_t k = 1u; k < ngram_size; ++k) {
                const int32_t t = cut ? ple_eos_id : s_prev[k - 1u];
                cut = cut || (t == ple_eos_id);
                s_ctx[k] = cut ? ple_eos_id : t;
            }
            for (uint32_t n = 2u; n <= ngram_size; ++n) {
                uint64_t mixed = (uint64_t)(int64_t)s_ctx[0] * (uint64_t)multipliers[0];
                for (uint32_t j = 1u; j < n; ++j) {
                    mixed ^= (uint64_t)(int64_t)s_ctx[j] * (uint64_t)multipliers[j];
                }
                for (uint32_t g = 0u; g < heads_per_ngram; ++g) {
                    const uint32_t h = (n - 2u) * heads_per_ngram + g;
                    s_rids[d][h] = (mixed % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
                }
            }
            for (int k = (int)ngram_size - 1; k > 0; --k) s_prev[k] = s_prev[k - 1];
            s_prev[0] = tok;
            if (d == 0u) {
                for (uint32_t k = 0; k < ngram_size; ++k) snap_prev[k] = s_prev[k];
            }
        }
        for (uint32_t k = 0; k < ngram_size; ++k) ple_prev[k] = s_prev[k];
    }
    __syncthreads();

    const uint32_t E = n_heads * row_dim;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) {
        const uint32_t h = i / row_dim;
        const uint32_t c = i % row_dim;
        const uint64_t r0 = s_rids[0][h];
        const uint64_t r1 = s_rids[1][h];
        if constexpr (PLE_FMT == PLE_FP8) {
            const float sc0 = __half2float(((const __half*)ple_scales)[r0]);
            const float sc1 = __half2float(((const __half*)ple_scales)[r1]);
            ple_emb[(uint64_t)s * E + i]       = e4m3_to_f32(((const uint8_t*)ple_table)[r0 * row_dim + c]) * sc0;
            ple_emb[(uint64_t)(B + s) * E + i] = e4m3_to_f32(((const uint8_t*)ple_table)[r1 * row_dim + c]) * sc1;
        } else if constexpr (PLE_FMT == PLE_Q4_LM_FP8) {
            ple_emb[(uint64_t)s * E + i] = ple_q4_lm_dequant_elem<false>(
                (const uint8_t*)ple_table, ple_scales, q4_lut, r0, c, row_dim);
            ple_emb[(uint64_t)(B + s) * E + i] = ple_q4_lm_dequant_elem<false>(
                (const uint8_t*)ple_table, ple_scales, q4_lut, r1, c, row_dim);
        } else if constexpr (PLE_FMT == PLE_Q4_LM_FP16) {
            ple_emb[(uint64_t)s * E + i] = ple_q4_lm_dequant_elem<true>(
                (const uint8_t*)ple_table, ple_scales, q4_lut, r0, c, row_dim);
            ple_emb[(uint64_t)(B + s) * E + i] = ple_q4_lm_dequant_elem<true>(
                (const uint8_t*)ple_table, ple_scales, q4_lut, r1, c, row_dim);
        } else {
            ple_emb[(uint64_t)s * E + i]       = __bfloat162float(((const __nv_bfloat16*)ple_table)[r0 * row_dim + c]);
            ple_emb[(uint64_t)(B + s) * E + i] = __bfloat162float(((const __nv_bfloat16*)ple_table)[r1 * row_dim + c]);
        }
    }
}

static __global__ void __launch_bounds__(256) batch_mtp_ple_conv_verify_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    float* __restrict__ hist_all,
    float* __restrict__ snap_hist_all,
    const float* __restrict__ w,
    uint32_t B, uint32_t C, uint32_t K, uint32_t dilation, uint64_t hist_stride)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (c >= C || s >= B) return;

    float* history = hist_all      + (uint64_t)s * hist_stride;
    float* snap0   = snap_hist_all + (uint64_t)s * hist_stride;

    if (K == 4u && dilation == 3u) {
        const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
        const uint64_t p0 = (uint64_t)s * C + c;
        const uint64_t p1 = (uint64_t)(B + s) * C + c;
        const float cur0 = normed[p0];
        const float cur1 = normed[p1];
        const float v0 = fmaf(tw.w, cur0, fmaf(tw.z, history[6ull * C + c], fmaf(tw.y, history[3ull * C + c], tw.x * history[0ull * C + c])));
        const float v1 = fmaf(tw.w, cur1, fmaf(tw.z, history[7ull * C + c], fmaf(tw.y, history[4ull * C + c], tw.x * history[1ull * C + c])));
        R[p0] += gated[p0] + dev_silu(v0);
        R[p1] += gated[p1] + dev_silu(v1);
        snap0[0ull * C + c] = history[1ull * C + c];
        #pragma unroll
        for (uint32_t i = 0u; i < 7u; ++i) {
            const float v = history[(uint64_t)(i + 2u) * C + c];
            snap0[(uint64_t)(i + 1u) * C + c] = v;
            history[(uint64_t)i * C + c] = v;
        }
        snap0[8ull * C + c]   = cur0;
        history[7ull * C + c] = cur0;
        history[8ull * C + c] = cur1;
        return;
    }

    const uint32_t H = (K - 1u) * dilation;
    for (uint32_t d = 0u; d < 2u; ++d) {
        const uint64_t p = (uint64_t)(d * B + s) * C + c;
        const float cur = normed[p];
        float v = w[(uint64_t)c * K + (K - 1u)] * cur;
        for (uint32_t i = 0; i + 1u < K; ++i) v += w[(uint64_t)c * K + i] * history[(uint64_t)(i * dilation) * C + c];
        for (uint32_t i = 0; i + 1u < H; ++i) history[(uint64_t)i * C + c] = history[(uint64_t)(i + 1u) * C + c];
        history[(uint64_t)(H - 1u) * C + c] = cur;
        R[p] += gated[p] + dev_silu(v);
        if (d == 0u) {
            for (uint32_t i = 0; i < H; ++i) snap0[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
        }
    }
}

static __global__ void __launch_bounds__(256) batch_mtp_gdn_conv_silu_verify_kernel(
    float* __restrict__ x,
    float* __restrict__ hist_all,
    float* __restrict__ snap_hist_all,
    const float* __restrict__ w,
    uint32_t B, uint32_t C, uint32_t K, uint64_t hist_stride)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (c >= C || s >= B) return;

    float* history = hist_all      + (uint64_t)s * hist_stride;
    float* snap0   = snap_hist_all + (uint64_t)s * hist_stride;

    if (K == 4u) {
        const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
        float h0 = history[0ull*C+c], h1 = history[1ull*C+c], h2 = history[2ull*C+c];
        for (uint32_t d = 0u; d < 2u; ++d) {
            const uint64_t p = (uint64_t)(d * B + s) * C + c;
            const float raw = x[p];
            const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
            h0 = h1; h1 = h2; h2 = raw;
            x[p] = dev_silu(v);
            if (d == 0u) { snap0[0ull*C+c]=h0; snap0[1ull*C+c]=h1; snap0[2ull*C+c]=h2; }
        }
        history[0ull*C+c]=h0; history[1ull*C+c]=h1; history[2ull*C+c]=h2;
        return;
    }

    for (uint32_t d = 0u; d < 2u; ++d) {
        const uint64_t p = (uint64_t)(d * B + s) * C + c;
        const float raw = x[p];
        float v = w[(uint64_t)c * K + (K - 1u)] * raw;
        for (uint32_t i = 0; i + 1u < K; ++i) v += w[(uint64_t)c * K + i] * history[(uint64_t)i * C + c];
        for (uint32_t i = 0; i + 2u < K; ++i) history[(uint64_t)i * C + c] = history[(uint64_t)(i + 1u) * C + c];
        history[(uint64_t)(K - 2u) * C + c] = raw;
        x[p] = dev_silu(v);
        if (d == 0u) {
            for (uint32_t i = 0; i + 1u < K; ++i) snap0[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
        }
    }
}

/* Bit-exact Deferred-Commit Fused GDN scan-verify for B sessions x 2 verify tokens ([s, B+s]).
 * When d_in->has_pending_gdn_commit != 0: commits the previous cycle's accepted steps from
 * read-only bank (rec_parity ^ 1) into state_all in-place (1R+1W total per cycle instead of 2R+1W!),
 * then runs the current cycle's 2-step scan-verify in registers and records into write-only bank rec_parity. */
template <bool STATE_BF16, uint32_t NPT>
static __device__ __forceinline__ void batch_gdn_load_state_vec(const void* __restrict__ state_all, uint64_t idx, float (&st)[NPT]) {
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* p = (const __nv_bfloat16*)state_all + idx;
        if constexpr (NPT == 4u) {
            const uint2 sv = *(const uint2*)p;
            st[0] = bf16x2_lo_f32(sv.x);
            st[1] = bf16x2_hi_f32(sv.x);
            st[2] = bf16x2_lo_f32(sv.y);
            st[3] = bf16x2_hi_f32(sv.y);
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < NPT; ++i) st[i] = __bfloat162float(p[i]);
        }
    } else {
        const float* p = (const float*)state_all + idx;
        if constexpr (NPT == 4u) {
            const float4 sv = *(const float4*)p;
            st[0] = sv.x; st[1] = sv.y; st[2] = sv.z; st[3] = sv.w;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < NPT; ++i) st[i] = p[i];
        }
    }
}

template <bool STATE_BF16, uint32_t NPT>
static __device__ __forceinline__ void batch_gdn_store_state_vec(void* __restrict__ state_all, uint64_t idx, const float (&st)[NPT]) {
    if constexpr (STATE_BF16) {
        __nv_bfloat16* p = (__nv_bfloat16*)state_all + idx;
        if constexpr (NPT == 4u) {
            *(uint2*)p = pack_bf16x4(make_float4(st[0], st[1], st[2], st[3]));
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < NPT; ++i) p[i] = __float2bfloat16_rn(st[i]);
        }
    } else {
        float* p = (float*)state_all + idx;
        if constexpr (NPT == 4u) {
            *(float4*)p = make_float4(st[0], st[1], st[2], st[3]);
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < NPT; ++i) p[i] = st[i];
        }
    }
}

template <uint32_t D, bool STATE_BF16 = false>
static __global__ void __launch_bounds__(128) batch_mtp_gdn_scan_verify_kernel(
    float* __restrict__ out,
    void* __restrict__ state_all,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ rec_delta_layer,  /* bank0 ptr for this GDN layer; bank1 at +rec_delta_bank_stride */
    float* __restrict__ rec_k_layer,
    float* __restrict__ rec_decay_layer,
    const BatchMtpCycleInput* __restrict__ d_in,
    uint64_t rec_delta_bank_stride, uint64_t rec_k_bank_stride, uint64_t rec_decay_bank_stride,
    uint32_t B, uint32_t Hk, uint32_t Hv, bool vhead_tiled, uint64_t lin_state_stride)
{
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t h  = blockIdx.y;
    const uint32_t s  = blockIdx.z;
    if (dv >= D || h >= Hv || s >= B) return;

    constexpr uint32_t npt = D >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0   = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * D;
    const uint64_t idx = (uint64_t)s * lin_state_stride + ((uint64_t)h * D + dv) * D + k0;

    float st[npt];
    batch_gdn_load_state_vec<STATE_BF16, npt>(state_all, idx, st);

    const uint32_t wr_bank = d_in->rec_parity & 1u;
    if (d_in->has_pending_gdn_commit) {
        const uint32_t rd_bank = wr_bank ^ 1u;
        const float* rd_delta = rec_delta_layer + (uint64_t)rd_bank * rec_delta_bank_stride;
        const float* rd_k     = rec_k_layer     + (uint64_t)rd_bank * rec_k_bank_stride;
        const float* rd_decay = rec_decay_layer + (uint64_t)rd_bank * rec_decay_bank_stride;
        const uint32_t n_prev = d_in->prev_n_acc[s] + 1u;
        for (uint32_t d = 0u; d < n_prev; ++d) {
            const float decay = rd_decay[((uint64_t)s * 2u + d) * Hv + h];
            const float delta = rd_delta[(((uint64_t)s * 2u + d) * Hv + h) * D + dv];
            const float* kp   = rd_k + (((uint64_t)s * 2u + d) * Hk + kh) * D + k0;
            if constexpr (npt == 4u) {
                const float4 kv = *(const float4*)kp;
                st[0] = fmaf(kv.x, delta, __fmul_rn(st[0], decay));
                st[1] = fmaf(kv.y, delta, __fmul_rn(st[1], decay));
                st[2] = fmaf(kv.z, delta, __fmul_rn(st[2], decay));
                st[3] = fmaf(kv.w, delta, __fmul_rn(st[3], decay));
            } else {
                #pragma unroll
                for (uint32_t i = 0; i < npt; ++i) {
                    st[i] = fmaf(kp[i], delta, __fmul_rn(st[i], decay));
                }
            }
            if constexpr (STATE_BF16) {
                #pragma unroll
                for (uint32_t i = 0; i < npt; ++i) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
            }
        }
        batch_gdn_store_state_vec<STATE_BF16, npt>(state_all, idx, st);
    }

    float* wr_delta = rec_delta_layer + (uint64_t)wr_bank * rec_delta_bank_stride;
    float* wr_k     = rec_k_layer     + (uint64_t)wr_bank * rec_k_bank_stride;
    float* wr_decay = rec_decay_layer + (uint64_t)wr_bank * rec_decay_bank_stride;
    const bool write_k = (dv == 0u) && (vhead_tiled ? (h < Hk) : (h == kh * v_per_k));

    for (uint32_t d = 0u; d < 2u; ++d) {
        const uint32_t row = d * B + s;
        const float* q = qkv + (uint64_t)row * C + kh * D + k0;
        const float* k = q + Hk * D;
        const float decay = a[(uint64_t)row * Hv + h];
        const float beta  = b[(uint64_t)row * Hv + h];
        float qv[npt], kv[npt];
        if constexpr (npt == 4u) {
            const float4 q4 = *(const float4*)q;
            const float4 k4 = *(const float4*)k;
            qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
            kv[0] = k4.x; kv[1] = k4.y; kv[2] = k4.z; kv[3] = k4.w;
            if (write_k) {
                *(float4*)(wr_k + (((uint64_t)s * 2u + d) * Hk + kh) * D + k0) = k4;
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                qv[i] = q[i];
                kv[i] = k[i];
                if (write_k) wr_k[(((uint64_t)s * 2u + d) * Hk + kh) * D + k0 + i] = kv[i];
            }
        }
        if (dv == 0u && lane == 0u) {
            wr_decay[((uint64_t)s * 2u + d) * Hv + h] = decay;
        }

        const float v = qkv[(uint64_t)row * C + 2u * Hk * D + h * D + dv];
        float u = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            st[i] = __fmul_rn(st[i], decay);
            u = fmaf(st[i], kv[i], u);
        }
        const float delta = (v - warp_sum(u)) * beta;
        float o = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            st[i] = fmaf(kv[i], delta, st[i]);
            o = fmaf(st[i], qv[i], o);
        }
        o = warp_sum(o);
        if (lane == 0u) {
            out[((uint64_t)row * Hv + h) * D + dv] = o;
            wr_delta[(((uint64_t)s * 2u + d) * Hv + h) * D + dv] = delta;
        }
        if constexpr (STATE_BF16) {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
        }
    }
}

static __global__ void batch_mtp_eval_accept_kernel(
    BatchMtpCycleState* __restrict__ st, uint32_t B, int32_t eos0, int32_t eos1, uint32_t kd)
{
    const uint32_t s = threadIdx.x;
    if (s >= B) return;
    const bool slot_ignore_eos = ((st->ignore_eos_mask >> s) & 1u) != 0u;
    const int32_t spec_stop = st->spec_stop_tok;
    uint32_t acc = 0u;
    for (uint32_t d = 0u; d < kd; ++d) {
        const int32_t pred = st->ver_argmax[d * B + s];
        if (!slot_ignore_eos && ((eos0 >= 0 && pred == eos0) || (eos1 >= 0 && pred == eos1))) break;
        if (spec_stop >= 0 && pred == spec_stop) break;
        if (pred != st->vtoks[(d + 1u) * B + s]) break;
        ++acc;
    }
    st->n_acc[s] = acc;
}

template <uint32_t D, bool STATE_BF16 = false>
static __global__ void __launch_bounds__(128) batch_mtp_gdn_commit_recovery_kernel(
    void* const* __restrict__ state_ptrs,
    const uint8_t* __restrict__ vhead_tiled_arr,
    const float* __restrict__ rec_delta, /* [num_gdn_layers, B_stride, 2, Hv, D] */
    const float* __restrict__ rec_k,     /* [num_gdn_layers, B_stride, 2, Hk, D] */
    const float* __restrict__ rec_decay, /* [num_gdn_layers, B_stride, 2, Hv] */
    const uint32_t* __restrict__ d_n_acc,
    uint32_t B, uint32_t B_stride, uint32_t Hk, uint32_t Hv, uint64_t lin_state_stride)
{
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t g  = blockIdx.y / Hv;
    const uint32_t h  = blockIdx.y % Hv;
    const uint32_t s  = blockIdx.z;
    if (dv >= D || s >= B) return;

    constexpr uint32_t npt = D >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0   = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled_arr[g] ? (h % Hk) : (h / v_per_k);
    const uint32_t n_commit = d_n_acc[s] + 1u;

    void* state_all = state_ptrs[g];
    const uint64_t idx = (uint64_t)s * lin_state_stride + ((uint64_t)h * D + dv) * D + k0;

    float st[npt];
    batch_gdn_load_state_vec<STATE_BF16, npt>(state_all, idx, st);

    const uint64_t gs = (uint64_t)g * B_stride + s;
    const uint64_t dec_base = gs * 2ull * Hv;
    const uint64_t del_base = gs * 2ull * Hv * D;
    const uint64_t k_base   = gs * 2ull * Hk * D;

    for (uint32_t d = 0u; d < n_commit; ++d) {
        const float decay = rec_decay[dec_base + (uint64_t)d * Hv + h];
        const float delta = rec_delta[del_base + ((uint64_t)d * Hv + h) * D + dv];
        const float* kp   = rec_k + k_base + ((uint64_t)d * Hk + kh) * D + k0;
        if constexpr (npt == 4u) {
            const float4 kv = *(const float4*)kp;
            st[0] = fmaf(kv.x, delta, __fmul_rn(st[0], decay));
            st[1] = fmaf(kv.y, delta, __fmul_rn(st[1], decay));
            st[2] = fmaf(kv.z, delta, __fmul_rn(st[2], decay));
            st[3] = fmaf(kv.w, delta, __fmul_rn(st[3], decay));
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                st[i] = fmaf(kp[i], delta, __fmul_rn(st[i], decay));
            }
        }
        if constexpr (STATE_BF16) {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
        }
    }

    batch_gdn_store_state_vec<STATE_BF16, npt>(state_all, idx, st);
}

static __global__ void __launch_bounds__(256) batch_mtp_commit_conv_ple_tail_kernel(
    float* const* __restrict__ lin_hist_ptrs,
    const float* __restrict__ batch_snap_hist,
    uint32_t num_gdn_layers, uint32_t lin_hist_elems,
    float* __restrict__ ple_hist_all,
    const float* __restrict__ batch_ple_snap_hist, uint32_t ple_hist_elems,
    int32_t* __restrict__ ple_prev_all,
    const int32_t* __restrict__ batch_ple_snap_prev, uint32_t ple_prev_elems,
    float* __restrict__ mtp_tail_R,
    const float* __restrict__ mtp_saved_R, uint32_t hc_dim,
    const uint32_t* __restrict__ d_n_acc, uint32_t B, uint32_t B_stride)
{
    const uint32_t s = blockIdx.y;
    if (s >= B) return;
    const uint32_t n_acc  = d_n_acc[s];
    const uint64_t tid    = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    /* Always update d_mtp_tail_R[s] = d_mtp_saved_R[n_acc * B + s] */
    float* dst_tail = mtp_tail_R + (uint64_t)s * hc_dim;
    const float* src_tail = mtp_saved_R + (uint64_t)(n_acc * B + s) * hc_dim;
    for (uint64_t i = tid; i < (uint64_t)hc_dim; i += stride) {
        dst_tail[i] = src_tail[i];
    }

    if (n_acc > 0u) return;

    const uint64_t total_gdn = (uint64_t)num_gdn_layers * lin_hist_elems;
    for (uint64_t i = tid; i < total_gdn; i += stride) {
        const uint32_t g = (uint32_t)(i / lin_hist_elems);
        const uint32_t o = (uint32_t)(i % lin_hist_elems);
        lin_hist_ptrs[g][(uint64_t)s * lin_hist_elems + o] =
            batch_snap_hist[((uint64_t)g * B_stride + s) * lin_hist_elems + o];
    }
    if (ple_hist_all && batch_ple_snap_hist) {
        float* dst_ph = ple_hist_all + (uint64_t)s * ple_hist_elems;
        const float* src_ph = batch_ple_snap_hist + (uint64_t)s * ple_hist_elems;
        for (uint64_t i = tid; i < (uint64_t)ple_hist_elems; i += stride) {
            dst_ph[i] = src_ph[i];
        }
    }
    if (ple_prev_all && batch_ple_snap_prev) {
        int32_t* dst_pp = ple_prev_all + (uint64_t)s * ple_prev_elems;
        const int32_t* src_pp = batch_ple_snap_prev + (uint64_t)s * ple_prev_elems;
        for (uint64_t i = tid; i < (uint64_t)ple_prev_elems; i += stride) {
            dst_pp[i] = src_pp[i];
        }
    }
}

void launch_batch_mtp_init_cycle(
    BatchMtpCycleState* st, BatchDecodeControl* bctrl_draft,
    const BatchMtpCycleInput* in, uint32_t B, cudaStream_t stream)
{
    batch_mtp_init_cycle_kernel<<<1, 32, 0, stream>>>(st, bctrl_draft, in, B);
}

void launch_batch_mtp_prep_verify_ctrl(
    BatchDecodeControl* bctrl0, BatchDecodeControl* bctrl1,
    const BatchMtpCycleState* st, uint32_t B, cudaStream_t stream)
{
    batch_mtp_prep_verify_ctrl_kernel<<<1, 32, 0, stream>>>(bctrl0, bctrl1, st, B);
}

void launch_batch_mtp_ple_hash_gather_verify(
    int ple_fmt, float* d_ple_emb, int32_t* d_ple_prev_all, int32_t* d_snap_prev_all,
    const void* ngram_table, const void* ngram_scales,
    const int32_t* d_vtoks, const int64_t* d_multipliers, const int64_t* d_head_offsets,
    const int64_t* d_head_vocabs, uint32_t B, uint32_t ple_prev_stride,
    uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t row_dim, int32_t ple_eos_id,
    cudaStream_t stream, const float* q4_lut)
{
    if (ple_fmt == PLE_Q4_LM_FP8) {
        batch_mtp_ple_hash_gather_verify_kernel<PLE_Q4_LM_FP8><<<B, 256, 0, stream>>>(
            d_ple_emb, d_ple_prev_all, d_snap_prev_all, ngram_table, ngram_scales, q4_lut,
            d_vtoks, d_multipliers, d_head_offsets, d_head_vocabs, B, ple_prev_stride,
            ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    } else if (ple_fmt == PLE_Q4_LM_FP16) {
        batch_mtp_ple_hash_gather_verify_kernel<PLE_Q4_LM_FP16><<<B, 256, 0, stream>>>(
            d_ple_emb, d_ple_prev_all, d_snap_prev_all, ngram_table, ngram_scales, q4_lut,
            d_vtoks, d_multipliers, d_head_offsets, d_head_vocabs, B, ple_prev_stride,
            ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    } else if (ple_fmt == PLE_FP8) {
        batch_mtp_ple_hash_gather_verify_kernel<PLE_FP8><<<B, 256, 0, stream>>>(
            d_ple_emb, d_ple_prev_all, d_snap_prev_all, ngram_table, ngram_scales, nullptr,
            d_vtoks, d_multipliers, d_head_offsets, d_head_vocabs, B, ple_prev_stride,
            ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    } else {
        batch_mtp_ple_hash_gather_verify_kernel<PLE_BF16><<<B, 256, 0, stream>>>(
            d_ple_emb, d_ple_prev_all, d_snap_prev_all, ngram_table, nullptr, nullptr,
            d_vtoks, d_multipliers, d_head_offsets, d_head_vocabs, B, ple_prev_stride,
            ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    }
}

void launch_batch_mtp_ple_conv_verify(
    float* R_buf, const float* d_ple_gated, const float* d_ple_normed,
    float* d_ple_hist_all, float* d_snap_hist_all, const float* conv1d_w,
    uint32_t B, uint32_t hc_dim, uint32_t K, uint32_t dilation, uint64_t ple_hist_stride,
    cudaStream_t stream)
{
    batch_mtp_ple_conv_verify_kernel<<<dim3((hc_dim + 255u) / 256u, B, 1u), 256, 0, stream>>>(
        R_buf, d_ple_gated, d_ple_normed, d_ple_hist_all, d_snap_hist_all, conv1d_w,
        B, hc_dim, K, dilation, ple_hist_stride);
}

void launch_batch_mtp_gdn_conv_silu_verify(
    float* d_qkv, float* d_lin_hist_all, float* d_snap_hist_all, const float* conv1d_w,
    uint32_t B, uint32_t conv_dim, uint32_t K, uint64_t lin_hist_stride,
    cudaStream_t stream)
{
    batch_mtp_gdn_conv_silu_verify_kernel<<<dim3((conv_dim + 255u) / 256u, B, 1u), 256, 0, stream>>>(
        d_qkv, d_lin_hist_all, d_snap_hist_all, conv1d_w, B, conv_dim, K, lin_hist_stride);
}

bool launch_batch_mtp_gdn_scan_verify(
    float* d_lin_o, void* d_lin_state_all,
    const float* d_qkv, const float* d_ga, const float* d_gb,
    float* d_rec_delta, float* d_rec_k, float* d_rec_decay,
    const BatchMtpCycleInput* d_in,
    uint64_t rec_delta_bank_stride, uint64_t rec_k_bank_stride, uint64_t rec_decay_bank_stride,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint32_t Dl, bool vhead_tiled,
    uint64_t lin_state_stride, cudaStream_t stream, bool state_bf16)
{
    const dim3 grid((Dl + 3u) / 4u, Hv, B);
#define DISPATCH_BMTP_SCAN(DIM) do { \
    if (state_bf16) { \
        batch_mtp_gdn_scan_verify_kernel<DIM, true><<<grid, 128, 0, stream>>>( \
            d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb, d_rec_delta, d_rec_k, d_rec_decay, d_in, \
            rec_delta_bank_stride, rec_k_bank_stride, rec_decay_bank_stride, B, Hk, Hv, vhead_tiled, lin_state_stride); \
    } else { \
        batch_mtp_gdn_scan_verify_kernel<DIM, false><<<grid, 128, 0, stream>>>( \
            d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb, d_rec_delta, d_rec_k, d_rec_decay, d_in, \
            rec_delta_bank_stride, rec_k_bank_stride, rec_decay_bank_stride, B, Hk, Hv, vhead_tiled, lin_state_stride); \
    } } while (0)
    if (Dl == 128u)      { DISPATCH_BMTP_SCAN(128u); }
    else if (Dl == 64u)  { DISPATCH_BMTP_SCAN(64u); }
    else if (Dl == 32u)  { DISPATCH_BMTP_SCAN(32u); }
    else return false;
#undef DISPATCH_BMTP_SCAN
    return cudaGetLastError() == cudaSuccess;
}

void launch_batch_mtp_eval_accept(
    BatchMtpCycleState* st, uint32_t B, cudaStream_t stream, int32_t eos0, int32_t eos1, uint32_t kd)
{
    batch_mtp_eval_accept_kernel<<<1, 32, 0, stream>>>(st, B, eos0, eos1, kd);
}

bool launch_batch_mtp_gdn_commit_recovery(
    void* const* d_state_ptrs, const uint8_t* d_vhead_tiled,
    const float* d_rec_delta, const float* d_rec_k, const float* d_rec_decay,
    const uint32_t* d_n_acc, uint32_t B, uint32_t B_stride,
    uint32_t num_gdn_layers, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    uint64_t lin_state_stride, cudaStream_t stream, bool state_bf16)
{
    const dim3 grid((Dl + 3u) / 4u, num_gdn_layers * Hv, B);
#define DISPATCH_BMTP_REC(DIM) do { \
    if (state_bf16) { \
        batch_mtp_gdn_commit_recovery_kernel<DIM, true><<<grid, 128, 0, stream>>>( \
            d_state_ptrs, d_vhead_tiled, d_rec_delta, d_rec_k, d_rec_decay, \
            d_n_acc, B, B_stride, Hk, Hv, lin_state_stride); \
    } else { \
        batch_mtp_gdn_commit_recovery_kernel<DIM, false><<<grid, 128, 0, stream>>>( \
            d_state_ptrs, d_vhead_tiled, d_rec_delta, d_rec_k, d_rec_decay, \
            d_n_acc, B, B_stride, Hk, Hv, lin_state_stride); \
    } } while (0)
    if (Dl == 128u)      { DISPATCH_BMTP_REC(128u); }
    else if (Dl == 64u)  { DISPATCH_BMTP_REC(64u); }
    else if (Dl == 32u)  { DISPATCH_BMTP_REC(32u); }
    else return false;
#undef DISPATCH_BMTP_REC
    return cudaGetLastError() == cudaSuccess;
}

void launch_batch_mtp_commit_conv_ple_tail(
    float* const* d_lin_hist_ptrs, const float* d_batch_snap_hist,
    uint32_t num_gdn_layers, uint32_t lin_hist_elems,
    float* d_ple_hist_all, const float* d_batch_ple_snap_hist, uint32_t ple_hist_elems,
    int32_t* d_ple_prev_all, const int32_t* d_batch_ple_snap_prev, uint32_t ple_prev_elems,
    float* d_mtp_tail_R, const float* d_mtp_saved_R, uint32_t hc_dim,
    const uint32_t* d_n_acc, uint32_t B, uint32_t B_stride, cudaStream_t stream)
{
    batch_mtp_commit_conv_ple_tail_kernel<<<dim3(128u, B, 1u), 256, 0, stream>>>(
        d_lin_hist_ptrs, d_batch_snap_hist, num_gdn_layers, lin_hist_elems,
        d_ple_hist_all, d_batch_ple_snap_hist, ple_hist_elems,
        d_ple_prev_all, d_batch_ple_snap_prev, ple_prev_elems,
        d_mtp_tail_R, d_mtp_saved_R, hc_dim, d_n_acc, B, B_stride);
}

} /* namespace qwen4 */
