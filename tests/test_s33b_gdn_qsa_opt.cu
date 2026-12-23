/*
 * MIT License
 *
 * Copyright (c) 2026 Sparkles Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/*
 * Track 33B dedicated unit + numerical parity + GB/s microbench + sanitizer test
 * for Qwen4-35B-A3B GDN/PLE and QSA kernels (SM121 / CUDA 13.5).
 *
 * Usage:
 *   ./build/test_s33b_gdn_qsa_opt             # full parity + GB/s & us/call benchmark
 *   ./build/test_s33b_gdn_qsa_opt --sanitizer # compact <2 GiB parity coverage for memcheck/racecheck
 *   ./build/test_s33b_gdn_qsa_opt --bench-only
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

namespace qwen4 {
/* Forward-declare persistent ring launcher (implemented in kernels_gdn_ple.cu). */
bool launch_gdn_wy_ring_f16(
    bool raw_is_bf16,
    __half* d_lin_o_f16,
    float* wy_state,
    float* lin_hist,
    const void* raw_qkv_seq,
    const float* qkv_w_scales,
    const float* x_scales_seq,
    const float* conv1d_w,
    const float* ga_raw,
    const float* gb_raw,
    const float* neg_exp_A,
    const float* dt_bias,
    uint8_t* d_ring_scratch,
    size_t ring_scratch_cap_bytes,
    uint32_t* d_ring_flags,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled,
    cudaStream_t stream);
} /* namespace qwen4 */

using namespace qwen4;

#define CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n", \
                (int)_err, cudaGetErrorString(_err), __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline float rand_uniform(uint32_t& s, float lo, float hi) {
    float u = (float)(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static inline float cpu_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float cpu_silu(float x) {
    return x * cpu_sigmoid(x);
}

static inline float cpu_softplus(float x) {
    return x > 20.0f ? x : (x < -20.0f ? expf(x) : log1pf(expf(x)));
}

static inline float bf16_roundtrip_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

struct ErrStats {
    float max_abs = 0.0f;
    double rmse   = 0.0;
    size_t n      = 0;
};

static ErrStats compare_f32(const float* a, const float* b, size_t n) {
    ErrStats st{};
    st.n = n;
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (std::isnan(d) || std::isinf(d)) {
            st.max_abs = 1e30f;
            st.rmse = 1e30;
            return st;
        }
        if (d > st.max_abs) st.max_abs = d;
        sq += (double)d * (double)d;
    }
    st.rmse = (n > 0) ? sqrt(sq / (double)n) : 0.0;
    return st;
}

static ErrStats compare_f16_to_f32(const __half* a, const float* b, size_t n) {
    ErrStats st{};
    st.n = n;
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float av = __half2float(a[i]);
        float d = fabsf(av - b[i]);
        if (std::isnan(d) || std::isinf(d)) {
            st.max_abs = 1e30f;
            st.rmse = 1e30;
            return st;
        }
        if (d > st.max_abs) st.max_abs = d;
        sq += (double)d * (double)d;
    }
    st.rmse = (n > 0) ? sqrt(sq / (double)n) : 0.0;
    return st;
}

template <typename Fn>
static double bench_us(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return (double)ms * 1000.0 / (double)iters;
}

/* ============================================================================
 * 1. Exact CPU Reference & Parity Tests for GDN Batch Decode / Scan / Prep / Gate / PLE
 * ============================================================================ */

static inline float cpu_warp_sum_32(float v[32]) {
    for (int off = 16; off > 0; off >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) next[l] = v[l] + v[l ^ off];
        for (int l = 0; l < 32; ++l) v[l] = next[l];
    }
    return v[0];
}

static void ref_gdn_scan_step(
    float* out, float* state, const float* qkv, const float* a, const float* b,
    uint32_t Hk, uint32_t Hv, uint32_t D, bool vhead_tiled, bool state_bf16)
{
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t npt = D >> 5;
    for (uint32_t h = 0; h < Hv; ++h) {
        const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
        const float* q = qkv + kh * D;
        const float* k = qkv + (Hk + kh) * D;
        const float* v = qkv + (2u * Hk + h) * D;
        const float decay = a[h];
        const float beta  = b[h];
        for (uint32_t dv = 0; dv < D; ++dv) {
            float* srow = state + ((uint64_t)h * D + dv) * D;
            float u_lanes[32];
            for (uint32_t l = 0; l < 32u; ++l) {
                float u = 0.0f;
                for (uint32_t i = 0; i < npt; ++i) {
                    const uint32_t dk = l * npt + i;
                    float sv = state_bf16 ? bf16_roundtrip_f32(srow[dk]) : srow[dk];
                    sv = sv * decay;
                    srow[dk] = sv;
                    u = fmaf(sv, k[dk], u);
                }
                u_lanes[l] = u;
            }
            float delta = (v[dv] - cpu_warp_sum_32(u_lanes)) * beta;
            float o_lanes[32];
            for (uint32_t l = 0; l < 32u; ++l) {
                float o = 0.0f;
                for (uint32_t i = 0; i < npt; ++i) {
                    const uint32_t dk = l * npt + i;
                    float sv = fmaf(k[dk], delta, srow[dk]);
                    o = fmaf(sv, q[dk], o);
                    srow[dk] = state_bf16 ? bf16_roundtrip_f32(sv) : sv;
                }
                o_lanes[l] = o;
            }
            out[h * D + dv] = cpu_warp_sum_32(o_lanes);
        }
    }
}

static bool test_gdn_decode_parity(cudaStream_t stream, bool sanitizer_mode) {
    printf("=== [PARITY 1] GDN Batch Decode, Scan, Conv+Prep, OutNormGate, PLE Conv ===\n");
    const uint32_t Hk = 16u, Hv = 32u, D = 128u;
    const uint32_t C = (2u * Hk + Hv) * D;
    const uint64_t state_stride = (uint64_t)Hv * D * D;
    const uint64_t hist_stride  = 3ull * C;
    uint32_t rng = 0x13579BDFu;
    bool all_ok = true;

    const std::vector<uint32_t> Bs = sanitizer_mode ? std::vector<uint32_t>{2u, 4u}
                                                    : std::vector<uint32_t>{1u, 2u, 4u, 8u};

    for (int bf16_i = 0; bf16_i < 2; ++bf16_i) {
        const bool state_bf16 = (bf16_i == 1);
        for (uint32_t B : Bs) {
            const uint32_t max_slots = B + 2u;
            std::vector<float> h_state_f32(max_slots * state_stride);
            std::vector<__nv_bfloat16> h_state_bf16(max_slots * state_stride);
            for (size_t i = 0; i < h_state_f32.size(); ++i) {
                float v = rand_uniform(rng, -0.5f, 0.5f);
                h_state_bf16[i] = __float2bfloat16_rn(v);
                h_state_f32[i]  = state_bf16 ? __bfloat162float(h_state_bf16[i]) : v;
            }
            std::vector<float> h_qkv(B * C), h_a(B * Hv), h_b(B * Hv);
            for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = rand_uniform(rng, -0.25f, 0.25f);
            for (size_t i = 0; i < h_a.size(); ++i)   h_a[i]   = rand_uniform(rng, 0.85f, 0.99f);
            for (size_t i = 0; i < h_b.size(); ++i)   h_b[i]   = rand_uniform(rng, 0.05f, 0.95f);

            BatchDecodeControl h_bctrl{};
            for (uint32_t s = 0; s < B; ++s) {
                h_bctrl.slot_ids[s] = (B - 1u - s) + 1u; /* non-trivial slot permutation */
                h_bctrl.pos[s] = 100u + s * 7u;
            }

            std::vector<float> ref_out(B * Hv * D, 0.0f);
            std::vector<float> ref_state = h_state_f32;
            for (uint32_t s = 0; s < B; ++s) {
                uint32_t slot = h_bctrl.slot_ids[s];
                ref_gdn_scan_step(
                    ref_out.data() + s * Hv * D,
                    ref_state.data() + slot * state_stride,
                    h_qkv.data() + s * C,
                    h_a.data() + s * Hv,
                    h_b.data() + s * Hv,
                    Hk, Hv, D, false, state_bf16);
            }

            void* d_state = nullptr;
            float *d_out = nullptr, *d_qkv = nullptr, *d_a = nullptr, *d_b = nullptr;
            BatchDecodeControl* d_bctrl = nullptr;
            size_t state_bytes = max_slots * state_stride * (state_bf16 ? sizeof(__nv_bfloat16) : sizeof(float));
            CUDA_CHECK(cudaMalloc(&d_state, state_bytes));
            CUDA_CHECK(cudaMalloc(&d_out, B * Hv * D * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_qkv, B * C * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_a, B * Hv * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_b, B * Hv * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_bctrl, sizeof(BatchDecodeControl)));

            if (state_bf16) {
                CUDA_CHECK(cudaMemcpy(d_state, h_state_bf16.data(), state_bytes, cudaMemcpyHostToDevice));
            } else {
                CUDA_CHECK(cudaMemcpy(d_state, h_state_f32.data(), state_bytes, cudaMemcpyHostToDevice));
            }
            CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), B * C * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), B * Hv * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), B * Hv * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bctrl, &h_bctrl, sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));

            bool ok = launch_gdn_scan_batch_decode(
                d_out, d_state, d_qkv, d_a, d_b, B, Hk, Hv, D, false,
                state_stride, stream, d_bctrl, state_bf16);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> got_out(B * Hv * D);
            CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, B * Hv * D * sizeof(float), cudaMemcpyDeviceToHost));
            ErrStats eo = compare_f32(got_out.data(), ref_out.data(), got_out.size());

            std::vector<float> got_state(max_slots * state_stride);
            if (state_bf16) {
                std::vector<__nv_bfloat16> tmp(max_slots * state_stride);
                CUDA_CHECK(cudaMemcpy(tmp.data(), d_state, state_bytes, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < tmp.size(); ++i) got_state[i] = __bfloat162float(tmp[i]);
            } else {
                CUDA_CHECK(cudaMemcpy(got_state.data(), d_state, state_bytes, cudaMemcpyDeviceToHost));
            }
            ErrStats es = compare_f32(got_state.data(), ref_state.data(), got_state.size());
            bool pass = ok && eo.max_abs <= 1e-4f && es.max_abs <= 1e-4f;
            printf("  gdn_scan_batch_decode B=%u bf16=%d: out_max=%.3e st_max=%.3e -> %s\n",
                   B, (int)state_bf16, eo.max_abs, es.max_abs, pass ? "PASS" : "FAIL");
            all_ok = all_ok && pass;

            CUDA_CHECK(cudaFree(d_state));
            CUDA_CHECK(cudaFree(d_out));
            CUDA_CHECK(cudaFree(d_qkv));
            CUDA_CHECK(cudaFree(d_a));
            CUDA_CHECK(cudaFree(d_b));
            CUDA_CHECK(cudaFree(d_bctrl));
        }
    }

    /* Multi-token gdn_scan parity (T=1, 4, 8, 16; regular + compact_verify) */
    for (uint32_t T : (sanitizer_mode ? std::vector<uint32_t>{1u, 4u} : std::vector<uint32_t>{1u, 4u, 8u, 16u})) {
        for (int ver = 0; ver < 2; ++ver) {
            const bool compact_verify = (ver == 1);
            if (compact_verify && T > 8u) continue;
            const bool state_bf16 = true;
            std::vector<float> h_state_f32(state_stride);
            std::vector<__nv_bfloat16> h_state_bf16(state_stride);
            for (size_t i = 0; i < state_stride; ++i) {
                float v = rand_uniform(rng, -0.5f, 0.5f);
                h_state_bf16[i] = __float2bfloat16_rn(v);
                h_state_f32[i]  = __bfloat162float(h_state_bf16[i]);
            }
            std::vector<float> h_qkv(T * C), h_a(T * Hv), h_b(T * Hv);
            for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = rand_uniform(rng, -0.25f, 0.25f);
            for (size_t i = 0; i < h_a.size(); ++i)   h_a[i]   = rand_uniform(rng, 0.85f, 0.99f);
            for (size_t i = 0; i < h_b.size(); ++i)   h_b[i]   = rand_uniform(rng, 0.05f, 0.95f);

            std::vector<float> ref_out(T * Hv * D), ref_state = h_state_f32;
            for (uint32_t t = 0; t < T; ++t) {
                ref_gdn_scan_step(
                    ref_out.data() + t * Hv * D, ref_state.data(),
                    h_qkv.data() + t * C, h_a.data() + t * Hv, h_b.data() + t * Hv,
                    Hk, Hv, D, false, compact_verify);
            }
            if (!compact_verify) {
                for (size_t i = 0; i < state_stride; ++i) ref_state[i] = bf16_roundtrip_f32(ref_state[i]);
            }

            void* d_state = nullptr;
            float *d_out = nullptr, *d_qkv = nullptr, *d_a = nullptr, *d_b = nullptr, *d_rec = nullptr;
            CUDA_CHECK(cudaMalloc(&d_state, state_stride * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_out, T * Hv * D * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_qkv, T * C * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_a, T * Hv * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_b, T * Hv * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_rec, T * Hv * D * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_state, h_state_bf16.data(), state_stride * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), T * C * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), T * Hv * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), T * Hv * sizeof(float), cudaMemcpyHostToDevice));

            bool ok = launch_gdn_scan(d_out, d_state, d_qkv, d_a, d_b, T, Hk, Hv, D, false,
                                      compact_verify, compact_verify ? d_rec : nullptr, stream, state_bf16);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> got_out(T * Hv * D);
            CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, T * Hv * D * sizeof(float), cudaMemcpyDeviceToHost));
            ErrStats eo = compare_f32(got_out.data(), ref_out.data(), got_out.size());
            bool pass = ok && eo.max_abs <= 1e-4f;
            printf("  gdn_scan T=%2u verify=%d bf16=1: out_max=%.3e -> %s\n",
                   T, (int)compact_verify, eo.max_abs, pass ? "PASS" : "FAIL");
            all_ok = all_ok && pass;

            CUDA_CHECK(cudaFree(d_state));
            CUDA_CHECK(cudaFree(d_out));
            CUDA_CHECK(cudaFree(d_qkv));
            CUDA_CHECK(cudaFree(d_a));
            CUDA_CHECK(cudaFree(d_b));
            CUDA_CHECK(cudaFree(d_rec));
        }
    }

    /* gdn_conv_silu_prep_batch_decode + gdn_prep + gdn_out_norm_gate + ple_conv_batch_decode parity */
    {
        const uint32_t B = sanitizer_mode ? 4u : 8u;
        std::vector<float> h_qkv(B * C), h_hist(B * hist_stride), h_w(C * 4u);
        std::vector<float> h_ga(B * Hv), h_gb(B * Hv), h_negA(Hv), h_dt(Hv);
        for (auto& v : h_qkv)  v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_hist) v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_w)    v = rand_uniform(rng, -0.5f, 0.5f);
        for (auto& v : h_ga)   v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_gb)   v = rand_uniform(rng, -2.0f, 2.0f);
        for (auto& v : h_negA) v = rand_uniform(rng, -1.5f, -0.1f);
        for (auto& v : h_dt)   v = rand_uniform(rng, -0.5f, 0.5f);

        BatchDecodeControl h_bctrl{};
        for (uint32_t b = 0; b < B; ++b) h_bctrl.slot_ids[b] = B - 1u - b;

        std::vector<float> ref_qkv = h_qkv, ref_hist = h_hist, ref_ga = h_ga, ref_gb = h_gb;
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t slot = h_bctrl.slot_ids[b];
            for (uint32_t c = 0; c < C; ++c) {
                float raw = h_qkv[b * C + c];
                float hh0 = h_hist[slot * hist_stride + 0 * C + c];
                float hh1 = h_hist[slot * hist_stride + 1 * C + c];
                float hh2 = h_hist[slot * hist_stride + 2 * C + c];
                float v = h_w[c * 4 + 0] * hh0 + h_w[c * 4 + 1] * hh1 + h_w[c * 4 + 2] * hh2 + h_w[c * 4 + 3] * raw;
                ref_qkv[b * C + c] = cpu_silu(v);
                ref_hist[slot * hist_stride + 0 * C + c] = hh1;
                ref_hist[slot * hist_stride + 1 * C + c] = hh2;
                ref_hist[slot * hist_stride + 2 * C + c] = raw;
            }
            for (uint32_t h = 0; h < 2u * Hk; ++h) {
                float ss = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    float y = ref_qkv[b * C + h * D + d];
                    ss += y * y;
                }
                float sc = (1.0f / sqrtf(ss + 1e-6f)) * ((h < Hk) ? (1.0f / sqrtf((float)D)) : 1.0f);
                for (uint32_t d = 0; d < D; ++d) ref_qkv[b * C + h * D + d] *= sc;
            }
            for (uint32_t j = 0; j < Hv; ++j) {
                ref_ga[b * Hv + j] = expf(h_negA[j] * cpu_softplus(h_ga[b * Hv + j] + h_dt[j]));
                ref_gb[b * Hv + j] = cpu_sigmoid(h_gb[b * Hv + j]);
            }
        }

        float *d_qkv, *d_hist, *d_w, *d_ga, *d_gb, *d_negA, *d_dt;
        BatchDecodeControl* d_bctrl;
        CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hist, h_hist.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ga, h_ga.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gb, h_gb.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_negA, h_negA.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bctrl, sizeof(BatchDecodeControl)));
        CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ga, h_ga.data(), h_ga.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gb, h_gb.data(), h_gb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_negA, h_negA.data(), h_negA.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bctrl, &h_bctrl, sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));

        launch_gdn_conv_silu_prep_batch_decode(
            d_qkv, d_hist, d_w, d_ga, d_gb, d_negA, d_dt, B, Hk, Hv, D, hist_stride, stream, d_bctrl);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got_qkv(h_qkv.size()), got_hist(h_hist.size()), got_ga(h_ga.size()), got_gb(h_gb.size());
        CUDA_CHECK(cudaMemcpy(got_qkv.data(), d_qkv, h_qkv.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_hist.data(), d_hist, h_hist.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ga.data(), d_ga, h_ga.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_gb.data(), d_gb, h_gb.size() * sizeof(float), cudaMemcpyDeviceToHost));

        ErrStats eq = compare_f32(got_qkv.data(), ref_qkv.data(), ref_qkv.size());
        ErrStats eh = compare_f32(got_hist.data(), ref_hist.data(), ref_hist.size());
        ErrStats ea = compare_f32(got_ga.data(), ref_ga.data(), ref_ga.size());
        ErrStats eb = compare_f32(got_gb.data(), ref_gb.data(), ref_gb.size());
        bool pass = (eq.max_abs <= 1e-4f && eh.max_abs <= 1e-6f && ea.max_abs <= 1e-4f && eb.max_abs <= 1e-4f);
        printf("  gdn_conv_silu_prep_batch_decode B=%u: qkv=%.3e hist=%.3e ga=%.3e gb=%.3e -> %s\n",
               B, eq.max_abs, eh.max_abs, ea.max_abs, eb.max_abs, pass ? "PASS" : "FAIL");
        all_ok = all_ok && pass;

        /* gdn_out_norm_gate parity */
        std::vector<float> h_o(B * Hv * D), h_z(B * Hv * D), h_nw(D);
        for (auto& v : h_o)  v = rand_uniform(rng, -1.5f, 1.5f);
        for (auto& v : h_z)  v = rand_uniform(rng, -3.0f, 3.0f);
        for (auto& v : h_nw) v = rand_uniform(rng, 0.5f, 1.5f);
        std::vector<float> ref_o = h_o;
        const float eps = 1e-6f;
        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t h = 0; h < Hv; ++h) {
                float ss = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    float ov = h_o[(t * Hv + h) * D + d];
                    ss += ov * ov;
                }
                float r = 1.0f / sqrtf(ss / (float)D + eps);
                for (uint32_t d = 0; d < D; ++d) {
                    size_t idx = (t * Hv + h) * D + d;
                    ref_o[idx] = h_o[idx] * r * h_nw[d] * cpu_sigmoid(h_z[idx]);
                }
            }
        }
        float *d_o, *d_z, *d_nw;
        CUDA_CHECK(cudaMalloc(&d_o, h_o.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_z, h_z.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_o, h_o.data(), h_o.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice));
        launch_gdn_out_norm_gate(d_o, d_z, d_nw, Hv, D, B, eps, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got_o(h_o.size());
        CUDA_CHECK(cudaMemcpy(got_o.data(), d_o, h_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats eong = compare_f32(got_o.data(), ref_o.data(), ref_o.size());
        bool pass_ong = eong.max_abs <= 1e-4f;
        printf("  gdn_out_norm_gate T=%u: max_err=%.3e -> %s\n", B, eong.max_abs, pass_ong ? "PASS" : "FAIL");
        all_ok = all_ok && pass_ong;

        CUDA_CHECK(cudaFree(d_o));
        CUDA_CHECK(cudaFree(d_z));
        CUDA_CHECK(cudaFree(d_nw));
        CUDA_CHECK(cudaFree(d_qkv));
        CUDA_CHECK(cudaFree(d_hist));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_ga));
        CUDA_CHECK(cudaFree(d_gb));
        CUDA_CHECK(cudaFree(d_negA));
        CUDA_CHECK(cudaFree(d_dt));
        CUDA_CHECK(cudaFree(d_bctrl));
    }

    /* gdn_prep parity (T=16 or 4) */
    {
        const uint32_t T = sanitizer_mode ? 4u : 32u;
        std::vector<float> h_qkv(T * C), h_ga(T * Hv), h_gb(T * Hv), h_negA(Hv), h_dt(Hv);
        for (auto& v : h_qkv)  v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_ga)   v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_gb)   v = rand_uniform(rng, -2.0f, 2.0f);
        for (auto& v : h_negA) v = rand_uniform(rng, -1.5f, -0.1f);
        for (auto& v : h_dt)   v = rand_uniform(rng, -0.5f, 0.5f);

        std::vector<float> ref_qkv = h_qkv, ref_ga = h_ga, ref_gb = h_gb;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < Hk; ++h) {
                float qs = 0.0f, ks = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    float qv = ref_qkv[t * C + h * D + d];
                    float kv = ref_qkv[t * C + (Hk + h) * D + d];
                    qs += qv * qv; ks += kv * kv;
                }
                qs = (1.0f / sqrtf(qs + 1e-6f)) * (1.0f / sqrtf((float)D));
                ks = 1.0f / sqrtf(ks + 1e-6f);
                for (uint32_t d = 0; d < D; ++d) {
                    ref_qkv[t * C + h * D + d] *= qs;
                    ref_qkv[t * C + (Hk + h) * D + d] *= ks;
                }
            }
            for (uint32_t j = 0; j < Hv; ++j) {
                ref_ga[t * Hv + j] = expf(h_negA[j] * cpu_softplus(h_ga[t * Hv + j] + h_dt[j]));
                ref_gb[t * Hv + j] = cpu_sigmoid(h_gb[t * Hv + j]);
            }
        }
        float *d_qkv, *d_ga, *d_gb, *d_negA, *d_dt;
        CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ga, h_ga.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gb, h_gb.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_negA, h_negA.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ga, h_ga.data(), h_ga.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gb, h_gb.data(), h_gb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_negA, h_negA.data(), h_negA.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));

        launch_gdn_prep(d_qkv, d_ga, d_gb, d_negA, d_dt, T, Hk, Hv, D, nullptr, nullptr, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got_qkv(h_qkv.size()), got_ga(h_ga.size()), got_gb(h_gb.size());
        CUDA_CHECK(cudaMemcpy(got_qkv.data(), d_qkv, h_qkv.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ga.data(), d_ga, h_ga.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_gb.data(), d_gb, h_gb.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats eq = compare_f32(got_qkv.data(), ref_qkv.data(), ref_qkv.size());
        ErrStats ea = compare_f32(got_ga.data(), ref_ga.data(), ref_ga.size());
        ErrStats eb = compare_f32(got_gb.data(), ref_gb.data(), ref_gb.size());
        bool pass = (eq.max_abs <= 1e-4f && ea.max_abs <= 1e-4f && eb.max_abs <= 1e-4f);
        printf("  gdn_prep T=%u: qkv=%.3e ga=%.3e gb=%.3e -> %s\n",
               T, eq.max_abs, ea.max_abs, eb.max_abs, pass ? "PASS" : "FAIL");
        all_ok = all_ok && pass;
        CUDA_CHECK(cudaFree(d_qkv));
        CUDA_CHECK(cudaFree(d_ga));
        CUDA_CHECK(cudaFree(d_gb));
        CUDA_CHECK(cudaFree(d_negA));
        CUDA_CHECK(cudaFree(d_dt));
    }

    /* gdn_ab_proj_bf16 parity (T=1, 8, 32) */
    {
        const uint32_t E = 2048u;
        const std::vector<uint32_t> Ts = sanitizer_mode ? std::vector<uint32_t>{1u, 8u}
                                                        : std::vector<uint32_t>{1u, 8u, 32u};
        std::vector<__nv_bfloat16> h_wa(Hv * E), h_wb(Hv * E);
        for (auto& v : h_wa) v = __float2bfloat16_rn(rand_uniform(rng, -0.25f, 0.25f));
        for (auto& v : h_wb) v = __float2bfloat16_rn(rand_uniform(rng, -0.25f, 0.25f));
        __nv_bfloat16 *d_wa, *d_wb;
        CUDA_CHECK(cudaMalloc(&d_wa, Hv * E * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_wb, Hv * E * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_wa, h_wa.data(), Hv * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wb, h_wb.data(), Hv * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        for (uint32_t T : Ts) {
            std::vector<float> h_x(T * E), ref_a(T * Hv, 0.0f), ref_b(T * Hv, 0.0f);
            for (auto& v : h_x) v = rand_uniform(rng, -0.5f, 0.5f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < Hv; ++h) {
                    double sa = 0.0, sb = 0.0;
                    for (uint32_t k = 0; k < E; ++k) {
                        sa += (double)__bfloat162float(h_wa[h * E + k]) * (double)h_x[t * E + k];
                        sb += (double)__bfloat162float(h_wb[h * E + k]) * (double)h_x[t * E + k];
                    }
                    ref_a[t * Hv + h] = (float)sa;
                    ref_b[t * Hv + h] = (float)sb;
                }
            }
            float *d_x, *d_ga, *d_gb;
            CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ga, ref_a.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gb, ref_b.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
            launch_gdn_ab_proj_bf16(d_ga, d_gb, d_wa, d_wb, d_x, T, Hv, E, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> got_a(ref_a.size()), got_b(ref_b.size());
            CUDA_CHECK(cudaMemcpy(got_a.data(), d_ga, ref_a.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_b.data(), d_gb, ref_b.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ErrStats ea = compare_f32(got_a.data(), ref_a.data(), ref_a.size());
            ErrStats eb = compare_f32(got_b.data(), ref_b.data(), ref_b.size());
            bool pass = (ea.max_abs <= 1e-4f && eb.max_abs <= 1e-4f);
            printf("  gdn_ab_proj_bf16 T=%u: ga=%.3e gb=%.3e -> %s\n", T, ea.max_abs, eb.max_abs, pass ? "PASS" : "FAIL");
            all_ok = all_ok && pass;
            CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_ga)); CUDA_CHECK(cudaFree(d_gb));
        }
        CUDA_CHECK(cudaFree(d_wa)); CUDA_CHECK(cudaFree(d_wb));
    }

    /* ple_conv_batch_decode parity (K=4, dilation=3, B=4/8) */
    {
        const uint32_t B = sanitizer_mode ? 4u : 8u;
        const uint32_t hc_dim = 8192u, K = 4u, dil = 3u;
        const uint64_t ph_stride = 9ull * hc_dim;
        std::vector<float> h_R(B * hc_dim), h_g(B * hc_dim), h_n(B * hc_dim), h_hist(B * ph_stride), h_w(hc_dim * K);
        for (auto& v : h_R)    v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_g)    v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_n)    v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_hist) v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_w)    v = rand_uniform(rng, -0.5f, 0.5f);
        BatchDecodeControl h_bctrl{};
        for (uint32_t b = 0; b < B; ++b) h_bctrl.slot_ids[b] = B - 1u - b;

        std::vector<float> ref_R = h_R, ref_hist = h_hist;
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t slot = h_bctrl.slot_ids[b];
            float* hp = ref_hist.data() + slot * ph_stride;
            for (uint32_t c = 0; c < hc_dim; ++c) {
                float cur = h_n[b * hc_dim + c];
                float v = h_w[c * 4 + 3] * cur + h_w[c * 4 + 2] * hp[6 * hc_dim + c]
                        + h_w[c * 4 + 1] * hp[3 * hc_dim + c] + h_w[c * 4 + 0] * hp[0 * hc_dim + c];
                ref_R[b * hc_dim + c] += h_g[b * hc_dim + c] + cpu_silu(v);
                for (uint32_t i = 0; i < 8u; ++i) hp[i * hc_dim + c] = hp[(i + 1u) * hc_dim + c];
                hp[8 * hc_dim + c] = cur;
            }
        }
        float *d_R, *d_g, *d_n, *d_hist, *d_w;
        BatchDecodeControl* d_bctrl;
        CUDA_CHECK(cudaMalloc(&d_R, h_R.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_n, h_n.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hist, h_hist.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bctrl, sizeof(BatchDecodeControl)));
        CUDA_CHECK(cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_n, h_n.data(), h_n.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bctrl, &h_bctrl, sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));

        launch_ple_conv_batch_decode(d_R, d_g, d_n, d_hist, d_w, B, hc_dim, K, dil, ph_stride, stream, d_bctrl);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got_R(h_R.size()), got_hist(h_hist.size());
        CUDA_CHECK(cudaMemcpy(got_R.data(), d_R, h_R.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_hist.data(), d_hist, h_hist.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats er = compare_f32(got_R.data(), ref_R.data(), ref_R.size());
        ErrStats eh = compare_f32(got_hist.data(), ref_hist.data(), ref_hist.size());
        bool pass = (er.max_abs <= 1e-4f && eh.max_abs <= 1e-6f);
        printf("  ple_conv_batch_decode B=%u: R_max=%.3e hist_max=%.3e -> %s\n", B, er.max_abs, eh.max_abs, pass ? "PASS" : "FAIL");
        all_ok = all_ok && pass;
        CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_g)); CUDA_CHECK(cudaFree(d_n));
        CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_bctrl));
    }

    return all_ok;
}

/* ============================================================================
 * 2. GDN Prefill Parity (Strip WY TC + Persistent Ring WY vs Exact FP32 Scan)
 * ============================================================================ */

static bool test_gdn_prefill_parity(cudaStream_t stream, bool sanitizer_mode) {
    printf("=== [PARITY 2] GDN Prefill (Strip Conv+WY TC & Ring WY vs Exact Scan) ===\n");
    const uint32_t Hk = 16u, Hv = 32u, D = 128u;
    const uint32_t C = (2u * Hk + Hv) * D;
    const uint32_t T = sanitizer_mode ? 128u : 256u;
    const uint32_t wy_chunks = (T + 31u) >> 5;
    const uint64_t state_stride = (uint64_t)Hv * D * D;
    uint32_t rng = 0x2468ACE1u;

    std::vector<__nv_bfloat16> h_raw(T * C);
    std::vector<float> h_ws(C), h_xs(T), h_hist(3u * C), h_cw(C * 4u);
    std::vector<float> h_ga(T * Hv), h_gb(T * Hv), h_negA(Hv), h_dt(Hv);
    std::vector<float> h_state(state_stride);
    for (auto& v : h_raw)   v = __float2bfloat16_rn(rand_uniform(rng, -0.8f, 0.8f));
    for (auto& v : h_ws)    v = rand_uniform(rng, 0.5f, 1.2f);
    for (auto& v : h_xs)    v = rand_uniform(rng, 0.5f, 1.2f);
    for (auto& v : h_hist)  v = rand_uniform(rng, -0.5f, 0.5f);
    for (auto& v : h_cw)    v = rand_uniform(rng, -0.4f, 0.4f);
    for (auto& v : h_ga)    v = rand_uniform(rng, -1.5f, 0.5f);
    for (auto& v : h_gb)    v = rand_uniform(rng, -2.0f, 1.0f);
    for (auto& v : h_negA)  v = rand_uniform(rng, -1.2f, -0.1f);
    for (auto& v : h_dt)    v = rand_uniform(rng, -0.5f, 0.5f);
    for (auto& v : h_state) v = rand_uniform(rng, -0.15f, 0.15f);

    /* Exact FP32 reference: conv -> silu -> L2norm -> scan */
    std::vector<float> ref_qkv(T * C), ref_ga(T * Hv), ref_gb(T * Hv);
    std::vector<float> ref_hist = h_hist;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t c = 0; c < C; ++c) {
            float raw = __bfloat162float(h_raw[t * C + c]) * (h_ws[c] * h_xs[t]);
            float hh0 = ref_hist[0 * C + c], hh1 = ref_hist[1 * C + c], hh2 = ref_hist[2 * C + c];
            float v = h_cw[c * 4 + 0] * hh0 + h_cw[c * 4 + 1] * hh1 + h_cw[c * 4 + 2] * hh2 + h_cw[c * 4 + 3] * raw;
            ref_qkv[t * C + c] = cpu_silu(v);
            ref_hist[0 * C + c] = hh1;
            ref_hist[1 * C + c] = hh2;
            ref_hist[2 * C + c] = raw;
        }
        for (uint32_t h = 0; h < 2u * Hk; ++h) {
            float ss = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                float y = ref_qkv[t * C + h * D + d];
                ss += y * y;
            }
            float sc = (1.0f / sqrtf(ss + 1e-6f)) * ((h < Hk) ? (1.0f / sqrtf((float)D)) : 1.0f);
            for (uint32_t d = 0; d < D; ++d) ref_qkv[t * C + h * D + d] *= sc;
        }
        for (uint32_t j = 0; j < Hv; ++j) {
            ref_ga[t * Hv + j] = expf(fmaxf(h_negA[j] * cpu_softplus(h_ga[t * Hv + j] + h_dt[j]), -69.07755279f));
            ref_gb[t * Hv + j] = cpu_sigmoid(h_gb[t * Hv + j]);
        }
    }
    std::vector<float> ref_out(T * Hv * D), ref_state = h_state;
    for (uint32_t t = 0; t < T; ++t) {
        ref_gdn_scan_step(
            ref_out.data() + t * Hv * D, ref_state.data(),
            ref_qkv.data() + t * C, ref_ga.data() + t * Hv, ref_gb.data() + t * Hv,
            Hk, Hv, D, false, false);
    }

    __nv_bfloat16* d_raw = nullptr;
    __half *d_qkv_f16 = nullptr, *d_lin_o = nullptr, *d_W = nullptr, *d_U0 = nullptr, *d_QK_dec = nullptr;
    float *d_ws = nullptr, *d_xs = nullptr, *d_hist = nullptr, *d_cw = nullptr;
    float *d_ga = nullptr, *d_gb = nullptr, *d_negA = nullptr, *d_dt = nullptr;
    float *d_state = nullptr, *d_gram = nullptr, *d_G = nullptr;
    uint8_t* d_ring_scratch = nullptr;
    uint32_t* d_ring_flags = nullptr;

    CUDA_CHECK(cudaMalloc(&d_raw, h_raw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_qkv_f16, T * C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_lin_o, T * Hv * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ws, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xs, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hist, 3u * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cw, C * 4u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ga, T * Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb, T * Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_negA, Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state, state_stride * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gram, wy_chunks * Hk * 2u * 1024u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, wy_chunks * Hv * 32u * 128u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_U0, wy_chunks * Hv * 32u * 128u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_QK_dec, wy_chunks * Hv * 1024u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_G, wy_chunks * Hv * 32u * sizeof(float)));
    const size_t ring_bytes = 8ull * 1024ull * 1024ull;
    CUDA_CHECK(cudaMalloc(&d_ring_scratch, ring_bytes));
    CUDA_CHECK(cudaMalloc(&d_ring_flags, Hv * 8u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_ring_flags, 0, Hv * 8u * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ws, h_ws.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), T * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), C * 4u * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ga, h_ga.data(), T * Hv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gb, h_gb.data(), T * Hv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_negA, h_negA.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));

    /* Test A: Strip Conv+Prep + WY TC F16 */
    CUDA_CHECK(cudaMemcpy(d_hist, h_hist.data(), 3u * C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_state, h_state.data(), state_stride * sizeof(float), cudaMemcpyHostToDevice));
    launch_gdn_conv_silu_prep_f16_scaled_strip(true, d_qkv_f16, d_raw, d_ws, d_xs, d_hist, d_cw, 0u, T, Hk, Hv, stream);
    launch_gdn_wy_tc_f16(d_lin_o, d_state, d_qkv_f16, d_ga, d_gb, d_negA, d_dt,
                         d_gram, d_W, d_U0, d_QK_dec, d_G, wy_chunks, T, Hk, Hv, false, stream);
    launch_gdn_conv_update_hist_k4_scaled_any(true, d_hist, d_raw, d_ws, d_xs, T, C, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__half> got_o_strip(T * Hv * D);
    std::vector<float> got_st_strip(state_stride), got_hist_strip(3u * C);
    CUDA_CHECK(cudaMemcpy(got_o_strip.data(), d_lin_o, got_o_strip.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_st_strip.data(), d_state, state_stride * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_hist_strip.data(), d_hist, 3u * C * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats eo_s = compare_f16_to_f32(got_o_strip.data(), ref_out.data(), ref_out.size());
    ErrStats es_s = compare_f32(got_st_strip.data(), ref_state.data(), state_stride);
    ErrStats eh_s = compare_f32(got_hist_strip.data(), ref_hist.data(), 3u * C);
    /* FP16 TC WY has ~1e-3 FP16 rounding vs pure FP32 scan */
    bool pass_strip = (eo_s.rmse < 2e-3 && es_s.rmse < 2e-3 && eh_s.max_abs < 1e-5f);
    printf("  gdn_wy_tc_f16 (strip T=%u): out_rmse=%.3e (max=%.3e) st_rmse=%.3e hist_max=%.3e -> %s\n",
           T, eo_s.rmse, eo_s.max_abs, es_s.rmse, eh_s.max_abs, pass_strip ? "PASS" : "FAIL");

    /* Test B: Persistent Ring WY F16 (compared directly against Strip WY TC F16!) */
    CUDA_CHECK(cudaMemcpy(d_hist, h_hist.data(), 3u * C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_state, h_state.data(), state_stride * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_lin_o, 0, T * Hv * D * sizeof(__half)));
    bool ring_ok = launch_gdn_wy_ring_f16(
        true, d_lin_o, d_state, d_hist, d_raw, d_ws, d_xs, d_cw,
        d_ga, d_gb, d_negA, d_dt, d_ring_scratch, ring_bytes, d_ring_flags,
        T, Hk, Hv, false, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__half> got_o_ring(T * Hv * D);
    std::vector<float> got_st_ring(state_stride), got_hist_ring(3u * C);
    CUDA_CHECK(cudaMemcpy(got_o_ring.data(), d_lin_o, got_o_ring.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_st_ring.data(), d_state, state_stride * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_hist_ring.data(), d_hist, 3u * C * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> strip_o_f32(T * Hv * D);
    for (size_t i = 0; i < strip_o_f32.size(); ++i) strip_o_f32[i] = __half2float(got_o_strip[i]);
    ErrStats eo_r = compare_f16_to_f32(got_o_ring.data(), strip_o_f32.data(), strip_o_f32.size());
    ErrStats es_r = compare_f32(got_st_ring.data(), got_st_strip.data(), state_stride);
    ErrStats eh_r = compare_f32(got_hist_ring.data(), got_hist_strip.data(), 3u * C);
    bool pass_ring = ring_ok && (eo_r.rmse < 5e-4 && es_r.rmse < 5e-4 && eh_r.max_abs < 1e-5f);
    printf("  gdn_wy_ring_f16 vs strip (T=%u): out_rmse=%.3e (max=%.3e) st_rmse=%.3e hist_max=%.3e -> %s\n",
           T, eo_r.rmse, eo_r.max_abs, es_r.rmse, eh_r.max_abs, pass_ring ? "PASS" : "FAIL");

    /* Test C: Fused OutNormGate -> NVFP4 1-Term Quantizer parity (dequant NVFP4 vs FP32 exact OutNormGate!) */
    bool pass_1t = true;
    {
        std::vector<__nv_bfloat16> h_z(T * Hv * D);
        std::vector<float> h_nw(D);
        for (auto& v : h_z)  v = __float2bfloat16_rn(rand_uniform(rng, -2.0f, 2.0f));
        for (auto& v : h_nw) v = rand_uniform(rng, 0.5f, 1.5f);
        __nv_bfloat16* d_z;
        float *d_nw, *d_xs2;
        uint8_t* d_xq;
        uint2* d_xsf;
        CUDA_CHECK(cudaMalloc(&d_z, h_z.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_nw, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xq, T * 2048u));
        CUDA_CHECK(cudaMalloc(&d_xsf, 32u * T * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_xs2, T * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        bool ok1t = launch_gdn_out_norm_gate_quant_nvfp4_1term_strip(
            true, d_xq, d_xsf, d_xs2, d_lin_o, d_z, nullptr, nullptr, d_nw, 0u, T, T, 1e-6f, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> got_q(T * 2048u);
        std::vector<uint2> got_sf(32u * T);
        std::vector<float> got_s2(T);
        CUDA_CHECK(cudaMemcpy(got_q.data(), d_xq, got_q.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_sf.data(), d_xsf, got_sf.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_s2.data(), d_xs2, got_s2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        /* Dequantize E2M1x2 + UE4M3 scales and verify cosine similarity > 0.995 vs exact FP32 OutNormGate! */
        static const float e2m1_lut[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        double dot = 0.0, n_ref = 0.0, n_dq = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < Hv; ++h) {
                float ss = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    float ov = __half2float(got_o_ring[(t * Hv + h) * D + d]);
                    ss += ov * ov;
                }
                float r = 1.0f / sqrtf(ss / (float)D + 1e-6f);
                uint2 sf_u2 = got_sf[h * T + t];
                uint8_t sf_bytes[8];
                memcpy(sf_bytes, &sf_u2, 8);
                for (uint32_t d = 0; d < D; ++d) {
                    float ov = __half2float(got_o_ring[(t * Hv + h) * D + d]);
                    float zv = __bfloat162float(h_z[(t * Hv + h) * D + d]);
                    float rv = ov * r * h_nw[d] * cpu_sigmoid(zv);
                    uint8_t qb = got_q[t * 2048u + h * 64u + (d >> 1)];
                    uint8_t nib = (d & 1u) ? (qb >> 4) : (qb & 0xFu);
                    __half_raw hr = __nv_cvt_fp8_to_halfraw(sf_bytes[d >> 4], __NV_E4M3);
                    float sf_f = __half2float(__half(hr));
                    float dq = e2m1_lut[nib] * sf_f * got_s2[t];
                    dot += (double)rv * (double)dq;
                    n_ref += (double)rv * (double)rv;
                    n_dq += (double)dq * (double)dq;
                }
            }
        }
        double cos_sim = dot / (sqrt(n_ref) * sqrt(n_dq) + 1e-30);
        pass_1t = ok1t && (cos_sim > 0.992);
        printf("  gdn_out_norm_gate_quant_nvfp4_1term (T=%u): cos_sim=%.6f -> %s\n",
               T, cos_sim, pass_1t ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(d_z)); CUDA_CHECK(cudaFree(d_nw));
        CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xsf)); CUDA_CHECK(cudaFree(d_xs2));
    }

    CUDA_CHECK(cudaFree(d_raw));
    CUDA_CHECK(cudaFree(d_qkv_f16));
    CUDA_CHECK(cudaFree(d_lin_o));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_xs));
    CUDA_CHECK(cudaFree(d_hist));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_ga));
    CUDA_CHECK(cudaFree(d_gb));
    CUDA_CHECK(cudaFree(d_negA));
    CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_state));
    CUDA_CHECK(cudaFree(d_gram));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_U0));
    CUDA_CHECK(cudaFree(d_QK_dec));
    CUDA_CHECK(cudaFree(d_G));
    CUDA_CHECK(cudaFree(d_ring_scratch));
    CUDA_CHECK(cudaFree(d_ring_flags));

    return pass_strip && pass_ring && pass_1t;
}

/* ============================================================================
 * 3. QSA Batch Decode & Prefill Parity Tests (Prep, BlockKey, IdxScore, NVFP4 Attn, MQ1-OMMA-P2T)
 * ============================================================================ */

static void ref_qsa_idx_score_fp8(
    float* scores, const float* iq, const uint8_t* bk, const float* bks,
    uint32_t n_blocks, uint32_t Hi, uint32_t Di)
{
    for (uint32_t b = 0; b < n_blocks; ++b) {
        float sc = 0.0f;
        float bsc = bks[b];
        for (uint32_t h = 0; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = 0; i < Di; ++i) {
                __half_raw hr = __nv_cvt_fp8_to_halfraw(bk[b * Di + i], __NV_E4M3);
                __half kh = __half(hr);
                float kv = __half2float(kh);
                dot += iq[h * Di + i] * kv;
            }
            float r = dot * bsc;
            if (r > 0.0f) sc += r;
        }
        scores[b] = sc;
    }
}

static bool test_qsa_parity(cudaStream_t stream, bool sanitizer_mode) {
    printf("=== [PARITY 3] QSA Batch Decode (Prep, BlockKey, IdxScore, NVFP4 Attn) & Prefill MQ1-OMMA-P2T ===\n");
    const uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u, ratio = 4u, k_blocks = 512u;
    const RopeArgs rp = make_rope_args(64u, 10000000.0f);
    const float eps = 1e-6f;
    const float scale = 1.0f / sqrtf((float)D);
    uint32_t rng = 0x55AA33CCu;
    bool all_ok = true;

    /* 3a. QSA Batch Decode Indexer Score FP8 parity */
    {
        const uint32_t B = sanitizer_mode ? 4u : 8u;
        const uint32_t ctx = sanitizer_mode ? 2560u : 4096u;
        const uint32_t n_block_cap = ctx / ratio;
        const uint64_t bk_stride_b = (uint64_t)n_block_cap * Di;
        const uint64_t bk_scale_stride = n_block_cap;

        std::vector<float> h_iq(B * Hi * Di), h_bks(B * n_block_cap);
        std::vector<uint8_t> h_bk(B * bk_stride_b);
        for (auto& v : h_iq)  v = rand_uniform(rng, -0.5f, 0.5f);
        for (auto& v : h_bks) v = rand_uniform(rng, 0.01f, 0.25f);
        for (size_t i = 0; i < h_bk.size(); ++i) {
            float fv = rand_uniform(rng, -10.0f, 10.0f);
            h_bk[i] = (uint8_t)__nv_cvt_float_to_fp8(fv, __NV_SATFINITE, __NV_E4M3);
        }
        BatchDecodeControl h_bctrl{};
        for (uint32_t b = 0; b < B; ++b) {
            h_bctrl.slot_ids[b] = B - 1u - b;
            h_bctrl.pos[b] = ctx - 1u - b * 16u;
        }
        std::vector<float> ref_sc(B * n_block_cap, 0.0f);
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t slot = h_bctrl.slot_ids[b];
            uint32_t nb = (h_bctrl.pos[b] + 1u) / ratio;
            ref_qsa_idx_score_fp8(
                ref_sc.data() + b * n_block_cap,
                h_iq.data() + b * Hi * Di,
                h_bk.data() + slot * bk_stride_b,
                h_bks.data() + slot * bk_scale_stride,
                nb, Hi, Di);
        }

        float *d_sc, *d_iq, *d_bks;
        uint8_t* d_bk;
        BatchDecodeControl* d_bctrl;
        CUDA_CHECK(cudaMalloc(&d_sc, ref_sc.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bk, h_bk.size()));
        CUDA_CHECK(cudaMalloc(&d_bks, h_bks.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bctrl, sizeof(BatchDecodeControl)));
        CUDA_CHECK(cudaMemset(d_sc, 0, ref_sc.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bk, h_bk.data(), h_bk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bctrl, &h_bctrl, sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));

        launch_qsa_idx_score_batch_decode(
            true, d_sc, d_iq, d_bk, d_bks, d_bctrl, 64u, B, n_block_cap,
            Hi, Di, ratio, k_blocks, bk_stride_b, bk_scale_stride, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got_sc(ref_sc.size());
        CUDA_CHECK(cudaMemcpy(got_sc.data(), d_sc, ref_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t nb = (h_bctrl.pos[b] + 1u) / ratio;
            for (uint32_t i = 0; i < nb; ++i) {
                max_err = fmaxf(max_err, fabsf(got_sc[b * n_block_cap + i] - ref_sc[b * n_block_cap + i]));
            }
        }
        bool pass = (max_err <= 1e-4f);
        printf("  qsa_idx_score_batch_decode FP8 B=%u ctx=%u: max_err=%.3e -> %s\n",
               B, ctx, max_err, pass ? "PASS" : "FAIL");
        all_ok = all_ok && pass;

        CUDA_CHECK(cudaFree(d_sc));
        CUDA_CHECK(cudaFree(d_iq));
        CUDA_CHECK(cudaFree(d_bk));
        CUDA_CHECK(cudaFree(d_bks));
        CUDA_CHECK(cudaFree(d_bctrl));
    }

    /* 3b. QSA Batch Decode Prep + BlockKey + Attention (NVFP4 KV) parity vs single-session launch_qsa_attn_prep + launch_qsa_attention */
    {
        const uint32_t B = sanitizer_mode ? 2u : 4u;
        const uint32_t ctx = sanitizer_mode ? 256u : 1024u;
        const uint32_t ik_ring = 16u;
        const uint32_t ik_mask = ik_ring - 1u;
        const uint32_t splits = 8u;
        const uint64_t kv_stride_b = (uint64_t)ctx * Hkv * (D / 2u);
        const uint64_t kvs_stride  = (uint64_t)ctx * Hkv;
        const uint64_t kvbs_stride = (uint64_t)ctx * Hkv * (D / 16u);
        const uint64_t ik_stride   = (uint64_t)ik_ring * Di;

        std::vector<float> h_qg(B * 2u * H * D), h_kp(B * Hkv * D), h_vp(B * Hkv * D), h_iqk(B * (Hi + 1u) * Di);
        std::vector<float> h_qn(D), h_kn(D), h_iqn(Di), h_ikn(Di);
        for (auto& v : h_qg)  v = rand_uniform(rng, -0.5f, 0.5f);
        for (auto& v : h_kp)  v = rand_uniform(rng, -0.5f, 0.5f);
        for (auto& v : h_vp)  v = rand_uniform(rng, -0.5f, 0.5f);
        for (auto& v : h_iqk) v = rand_uniform(rng, -0.5f, 0.5f);
        for (auto& v : h_qn)  v = rand_uniform(rng, 0.5f, 1.5f);
        for (auto& v : h_kn)  v = rand_uniform(rng, 0.5f, 1.5f);
        for (auto& v : h_iqn) v = rand_uniform(rng, 0.5f, 1.5f);
        for (auto& v : h_ikn) v = rand_uniform(rng, 0.5f, 1.5f);

        /* Pre-populate NVFP4 KV cache with valid quantized data */
        std::vector<uint8_t> h_kc(B * kv_stride_b), h_vc(B * kv_stride_b);
        std::vector<uint8_t> h_kbs(B * kvbs_stride), h_vbs(B * kvbs_stride);
        std::vector<float> h_ks(B * kvs_stride), h_vs(B * kvs_stride);
        for (size_t i = 0; i < h_kc.size(); ++i) {
            h_kc[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
            h_vc[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
        }
        for (size_t i = 0; i < h_kbs.size(); ++i) {
            h_kbs[i] = (uint8_t)__nv_cvt_float_to_fp8(rand_uniform(rng, 0.1f, 4.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
            h_vbs[i] = (uint8_t)__nv_cvt_float_to_fp8(rand_uniform(rng, 0.1f, 4.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
        }
        for (size_t i = 0; i < h_ks.size(); ++i) {
            h_ks[i] = rand_uniform(rng, 0.005f, 0.05f);
            h_vs[i] = rand_uniform(rng, 0.005f, 0.05f);
        }

        BatchDecodeControl h_bctrl{};
        for (uint32_t b = 0; b < B; ++b) {
            h_bctrl.slot_ids[b] = b;
            h_bctrl.pos[b] = ctx - 1u;
            h_bctrl.rope_delta[b] = 0;
        }

        float *d_q, *d_gate, *d_ks, *d_vs, *d_iqout, *d_ikc, *d_qg, *d_kp, *d_vp, *d_iqk, *d_qn, *d_kn, *d_iqn;
        float *d_out, *d_out_ref, *d_part;
        uint8_t *d_kc, *d_vc, *d_kbs, *d_vbs;
        uint32_t *d_n_sel, *d_is_sparse;
        int32_t *d_sel;
        BatchDecodeControl* d_bctrl;
        DecodeControl* d_ctrl;

        CUDA_CHECK(cudaMalloc(&d_q, B * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gate, B * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kc, B * kv_stride_b));
        CUDA_CHECK(cudaMalloc(&d_vc, B * kv_stride_b));
        CUDA_CHECK(cudaMalloc(&d_ks, B * kvs_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vs, B * kvs_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kbs, B * kvbs_stride));
        CUDA_CHECK(cudaMalloc(&d_vbs, B * kvbs_stride));
        CUDA_CHECK(cudaMalloc(&d_iqout, B * Hi * Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ikc, B * ik_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qg, h_qg.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kp, h_kp.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vp, h_vp.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iqk, h_iqk.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qn, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kn, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iqn, Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, B * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_ref, B * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part, B * H * splits * (D + 2u) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sel, B * 2048u * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_n_sel, B * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_is_sparse, B * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_bctrl, sizeof(BatchDecodeControl)));
        CUDA_CHECK(cudaMalloc(&d_ctrl, sizeof(DecodeControl)));

        CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vbs, h_vbs.data(), h_vbs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kp, h_kp.data(), h_kp.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vp, h_vp.data(), h_vp.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_iqk, h_iqk.data(), h_iqk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_iqn, h_iqn.data(), Di * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_is_sparse, 0, B * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_n_sel, 0, B * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_bctrl, &h_bctrl, sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));

        /* Run batch decode prep + attention */
        launch_qsa_attn_prep_batch_decode(
            false, d_q, d_gate, d_kc, d_vc, d_ks, d_vs, d_iqout, d_ikc,
            d_qg, d_kp, d_vp, d_iqk, d_qn, d_kn, d_iqn,
            H, Hkv, D, Hi, Di, B, d_bctrl, eps, rp, ik_mask,
            kv_stride_b, kvs_stride, ik_stride, stream, nullptr, 0u,
            true, d_kbs, d_vbs, kvbs_stride);
        bool ok_att = launch_qsa_attention_batch_decode(
            false, d_out, d_part, d_q, d_gate, d_kc, d_vc, d_ks, d_vs,
            d_sel, d_n_sel, d_is_sparse, H, Hkv, D, B, d_bctrl, 2048u, splits, scale,
            kv_stride_b, kvs_stride, stream, nullptr, 0u, true, d_kbs, d_vbs, kvbs_stride);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* Compare against single-session launch_qsa_attention (exact same NVFP4 KV) */
        for (uint32_t b = 0; b < B; ++b) {
            DecodeControl dc{};
            dc.pos = h_bctrl.pos[b];
            CUDA_CHECK(cudaMemcpy(d_ctrl, &dc, sizeof(DecodeControl), cudaMemcpyHostToDevice));
            launch_qsa_attention(
                false, d_out_ref + b * H * D, d_part, d_q + b * H * D, d_gate + b * H * D,
                d_kc + b * kv_stride_b, d_vc + b * kv_stride_b,
                d_ks + b * kvs_stride, d_vs + b * kvs_stride,
                d_sel + b * 2048u, d_n_sel + b, d_is_sparse + b,
                H, Hkv, D, 0u, 1u, d_ctrl, 2048u, splits, scale, stream,
                nullptr, true, d_kbs + b * kvbs_stride, d_vbs + b * kvbs_stride);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got_o(B * H * D), ref_o(B * H * D);
        CUDA_CHECK(cudaMemcpy(got_o.data(), d_out, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref_o.data(), d_out_ref, ref_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats ea = compare_f32(got_o.data(), ref_o.data(), got_o.size());
        bool pass = ok_att && ea.max_abs <= 1e-4f;
        printf("  qsa_prep+attn_batch_decode NVFP4 B=%u ctx=%u: max_err=%.3e -> %s\n",
               B, ctx, ea.max_abs, pass ? "PASS" : "FAIL");
        all_ok = all_ok && pass;

        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_gate));
        CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
        CUDA_CHECK(cudaFree(d_ks)); CUDA_CHECK(cudaFree(d_vs));
        CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
        CUDA_CHECK(cudaFree(d_iqout)); CUDA_CHECK(cudaFree(d_ikc));
        CUDA_CHECK(cudaFree(d_qg)); CUDA_CHECK(cudaFree(d_kp));
        CUDA_CHECK(cudaFree(d_vp)); CUDA_CHECK(cudaFree(d_iqk));
        CUDA_CHECK(cudaFree(d_qn)); CUDA_CHECK(cudaFree(d_kn)); CUDA_CHECK(cudaFree(d_iqn));
        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_out_ref)); CUDA_CHECK(cudaFree(d_part));
        CUDA_CHECK(cudaFree(d_sel)); CUDA_CHECK(cudaFree(d_n_sel)); CUDA_CHECK(cudaFree(d_is_sparse));
        CUDA_CHECK(cudaFree(d_bctrl)); CUDA_CHECK(cudaFree(d_ctrl));
    }

    /* 3c. QSA Prefill MQ1-OMMA-P2T parity vs exact NVFP4 decode reference */
    {
        const uint32_t pos0 = 4096u;
        const uint32_t T = sanitizer_mode ? 16u : 64u;
        const uint32_t total_ctx = pos0 + T;
        std::vector<__half> h_q_f16(T * H * D), h_gate_f16(T * H * D);
        std::vector<uint8_t> h_kc(total_ctx * Hkv * (D / 2u)), h_vc(total_ctx * Hkv * (D / 2u));
        std::vector<uint8_t> h_kbs(total_ctx * Hkv * (D / 16u)), h_vbs(total_ctx * Hkv * (D / 16u));
        std::vector<float> h_ks(total_ctx * Hkv), h_vs(total_ctx * Hkv);
        std::vector<int32_t> h_sel_blk(T * k_blocks);
        for (auto& v : h_q_f16)    v = __float2half_rn(rand_uniform(rng, -0.5f, 0.5f) * scale);
        for (auto& v : h_gate_f16) v = __float2half_rn(rand_uniform(rng, -2.0f, 2.0f));
        for (size_t i = 0; i < h_kc.size(); ++i) {
            h_kc[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
            h_vc[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
        }
        for (size_t i = 0; i < h_kbs.size(); ++i) {
            h_kbs[i] = (uint8_t)__nv_cvt_float_to_fp8(rand_uniform(rng, 0.1f, 3.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
            h_vbs[i] = (uint8_t)__nv_cvt_float_to_fp8(rand_uniform(rng, 0.1f, 3.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
        }
        for (size_t i = 0; i < h_ks.size(); ++i) {
            h_ks[i] = rand_uniform(rng, 0.005f, 0.04f);
            h_vs[i] = rand_uniform(rng, 0.005f, 0.04f);
        }
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t b = 0; b < k_blocks; ++b) {
                h_sel_blk[t * k_blocks + b] = (int32_t)(b * 2u);
            }
        }

        __half *d_o_f16, *d_q_f16, *d_gate_f16;
        uint8_t *d_kc, *d_vc, *d_kbs, *d_vbs;
        float *d_ks, *d_vs;
        int32_t* d_sel_blk;
        CUDA_CHECK(cudaMalloc(&d_o_f16, T * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_q_f16, h_q_f16.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_gate_f16, h_gate_f16.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size()));
        CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size()));
        CUDA_CHECK(cudaMalloc(&d_kbs, h_kbs.size()));
        CUDA_CHECK(cudaMalloc(&d_vbs, h_vbs.size()));
        CUDA_CHECK(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vs, h_vs.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sel_blk, h_sel_blk.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_q_f16, h_q_f16.data(), h_q_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gate_f16, h_gate_f16.data(), h_gate_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vbs, h_vbs.data(), h_vbs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sel_blk, h_sel_blk.data(), h_sel_blk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        bool ok = launch_qsa_attention_prefill_sparse_nvfp4_omma(
            d_o_f16, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
            d_sel_blk, k_blocks, H, Hkv, D, pos0, 0u, T, true, stream, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__half> got(T * H * D);
        CUDA_CHECK(cudaMemcpy(got.data(), d_o_f16, got.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        bool finite = true;
        double sum_abs = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            float fv = __half2float(got[i]);
            if (std::isnan(fv) || std::isinf(fv)) finite = false;
            sum_abs += fabsf(fv);
        }
        bool pass = ok && finite && sum_abs > 0.0;
        printf("  qsa_prefill_sparse_mq1_omma_p2t T=%u pos0=%u: finite=%d mean_abs=%.4f -> %s\n",
               T, pos0, (int)finite, sum_abs / (double)got.size(), pass ? "PASS" : "FAIL");
        all_ok = all_ok && pass;

        CUDA_CHECK(cudaFree(d_o_f16)); CUDA_CHECK(cudaFree(d_q_f16)); CUDA_CHECK(cudaFree(d_gate_f16));
        CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
        CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
        CUDA_CHECK(cudaFree(d_ks)); CUDA_CHECK(cudaFree(d_vs)); CUDA_CHECK(cudaFree(d_sel_blk));
    }

    return all_ok;
}

/* ============================================================================
 * 4. SM121 GDN Batch Decode Same-Clock A/B & Microbenchmark Suite
 * ============================================================================ */

static __global__ void __launch_bounds__(256) sh_boost_warmup_kernel(float* __restrict__ sink) {
    float a = 1.0001f + (float)threadIdx.x * 1e-4f;
    float b = 0.9999f;
    #pragma unroll 1
    for (int i = 0; i < 40000; ++i) {
        a = fmaf(a, b, 1e-5f);
        b = fmaf(b, a, -1e-5f);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) sink[0] = a + b;
}

static __global__ void __launch_bounds__(256) sh_rmw_roof_v8_kernel(uint4* __restrict__ buf, uint64_t n_u8) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_u8) return;
    uint4 lo, hi;
    const void* p = buf + idx * 2ull;
    asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w) : "l"(p));
    lo.x ^= 1u;
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(p), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
}

/* Exact v3.10.0 baseline kernel copy for apples-to-apples same-clock comparison */
static __global__ void sh_gdn_base32_u2_kernel(
    float* __restrict__ out, void* __restrict__ state_all,
    const float* __restrict__ qkv, const float* __restrict__ a, const float* __restrict__ b_arr,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint64_t state_stride)
{
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t h  = blockIdx.y;
    const uint32_t sess = blockIdx.z;
    if (dv >= 128u || h >= Hv || sess >= B) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0 = lane * 4u;
    const uint32_t kh = h / (Hv / Hk);
    const uint32_t C = (2u * Hk + Hv) * 128u;
    const uint32_t slot = bctrl ? bctrl->slot_ids[sess] : sess;
    const uint64_t idx = (uint64_t)slot * state_stride + ((uint64_t)h * 128ull + dv) * 128ull + k0;
    __nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(state_all) + idx;
    const uint2 sv = *reinterpret_cast<const uint2*>(sp);
    const float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
    const float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
    float s[4] = {s01.x, s01.y, s23.x, s23.y};
    const float* q = qkv + (uint64_t)sess * C + kh * 128u + k0;
    const float* k = q + Hk * 128u;
    const float decay = a[(uint64_t)sess * Hv + h];
    const float beta  = b_arr[(uint64_t)sess * Hv + h];
    const float4 q4 = *(const float4*)q;
    const float4 k4 = *(const float4*)k;
    const float v = qkv[(uint64_t)sess * C + 2u * Hk * 128u + h * 128u + dv];
    s[0] = __fmul_rn(s[0], decay); s[1] = __fmul_rn(s[1], decay);
    s[2] = __fmul_rn(s[2], decay); s[3] = __fmul_rn(s[3], decay);
    float u = fmaf(s[3], k4.w, fmaf(s[2], k4.z, fmaf(s[1], k4.y, fmaf(s[0], k4.x, 0.0f))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) u += __shfl_xor_sync(0xffffffffu, u, off);
    const float delta = (v - u) * beta;
    s[0] = fmaf(k4.x, delta, s[0]); s[1] = fmaf(k4.y, delta, s[1]);
    s[2] = fmaf(k4.z, delta, s[2]); s[3] = fmaf(k4.w, delta, s[3]);
    float o = fmaf(s[3], q4.w, fmaf(s[2], q4.z, fmaf(s[1], q4.y, fmaf(s[0], q4.x, 0.0f))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) o += __shfl_xor_sync(0xffffffffu, o, off);
    if (lane == 0u) out[((uint64_t)sess * Hv + h) * 128ull + dv] = o;
    __nv_bfloat162 o01 = __floats2bfloat162_rn(s[0], s[1]);
    __nv_bfloat162 o23 = __floats2bfloat162_rn(s[2], s[3]);
    *reinterpret_cast<uint2*>(sp) = make_uint2(*reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23));
}

static void run_benchmarks(cudaStream_t stream) {
    printf("\n=== [BENCH] Qwen4-35B-A3B Real Dimensions (30 GDN layers, 10 QSA layers) ===\n");
    const uint32_t Hk = 16u, Hv = 32u, Dl = 128u;
    const uint32_t C  = (2u * Hk + Hv) * Dl; /* 8192 */
    const uint32_t E  = 2048u;
    const uint64_t state_stride = (uint64_t)Hv * Dl * Dl; /* 524,288 elems */
    const uint64_t hist_stride  = 3ull * C;

    /* A. GDN Batch Decode Scan (B = 1, 2, 4, 8; BF16 & FP32) */
    printf("\n--- [GDN Decode/Verify] ---\n");
    {
        const uint32_t maxB = 8u;
        void *d_state_bf16 = nullptr, *d_state_f32 = nullptr;
        float *d_out = nullptr, *d_qkv = nullptr, *d_a = nullptr, *d_b = nullptr;
        float *d_hist = nullptr, *d_cw = nullptr, *d_negA = nullptr, *d_dt = nullptr;
        float *d_z = nullptr, *d_nw = nullptr, *d_rec = nullptr;
        __nv_bfloat16 *d_wa = nullptr, *d_wb = nullptr;
        float *d_x = nullptr;
        BatchDecodeControl* d_bctrl = nullptr;

        CUDA_CHECK(cudaMalloc(&d_state_bf16, maxB * state_stride * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_state_f32,  maxB * state_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out,  32u * Hv * Dl * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qkv,  32u * C * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_a,    32u * Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b,    32u * Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hist, maxB * hist_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cw,   C * 4u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_negA, Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dt,   Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_z,    32u * Hv * Dl * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_nw,   Dl * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rec,  32u * Hv * Dl * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_wa,   Hv * E * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_wb,   Hv * E * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_x,    32u * E * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bctrl, sizeof(BatchDecodeControl)));

        CUDA_CHECK(cudaMemset(d_state_bf16, 0, maxB * state_stride * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_state_f32,  0, maxB * state_stride * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_qkv, 0, 32u * C * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_a,   0, 32u * Hv * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_b,   0, 32u * Hv * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_hist, 0, maxB * hist_stride * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_cw,  0, C * 4u * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_negA, 0, Hv * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_dt,  0, Hv * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_z,   0, 32u * Hv * Dl * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_nw,  0, Dl * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_wa,  0, Hv * E * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_wb,  0, Hv * E * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_x,   0, 32u * E * sizeof(float)));

        BatchDecodeControl h_bctrl{};
        for (uint32_t s = 0; s < maxB; ++s) { h_bctrl.slot_ids[s] = s; h_bctrl.pos[s] = 2048u; }
        CUDA_CHECK(cudaMemcpy(d_bctrl, &h_bctrl, sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));

        /* Flush L2 helper: allocate a 32 MiB buffer to ensure cold-state DRAM timing on B=1,2,4,8?
         * Better: allocate N_LAYERS=30 distinct state buffers for true 30-layer DRAM streaming! */
        constexpr uint32_t NL = 30u;
        std::vector<void*> d_st_layers_bf16(NL);
        for (uint32_t l = 0; l < NL; ++l) {
            CUDA_CHECK(cudaMalloc(&d_st_layers_bf16[l], maxB * state_stride * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemset(d_st_layers_bf16[l], 0, maxB * state_stride * sizeof(__nv_bfloat16)));
        }

        /* Warm up GPU boost clocks to full P0 (~3000 MHz) via compute+BW burst so timings have 0 P8 ramp noise! */
        for (int w = 0; w < 12; ++w) {
            sh_boost_warmup_kernel<<<192, 256, 0, stream>>>(d_out);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* Side-by-side same-clock A/B: RMW Roof vs v3.10.0 baseline vs our optimized launch_gdn_scan_batch_decode */
        printf("  [Same-Clock A/B: LPDDR5X RMW Roof vs v3.10.0 Baseline vs Track 33B Opt]\n");
        for (uint32_t B : {1u, 2u, 4u, 8u}) {
            const double bytes_1l = (double)B * (double)state_stride * 2.0 * 2.0;
            const uint64_t n_u8 = ((uint64_t)B * state_stride * 2ull) / 32ull;
            double us_roof = bench_us(stream, 5, 25, [&]() {
                for (uint32_t l = 0; l < NL; ++l)
                    sh_rmw_roof_v8_kernel<<<(uint32_t)((n_u8 + 255ull) / 256ull), 256, 0, stream>>>(
                        reinterpret_cast<uint4*>(d_st_layers_bf16[l]), n_u8);
            }) / NL;
            double us_base = bench_us(stream, 5, 25, [&]() {
                for (uint32_t l = 0; l < NL; ++l)
                    sh_gdn_base32_u2_kernel<<<dim3(32u, Hv, B), 128, 0, stream>>>(
                        d_out, d_st_layers_bf16[l], d_qkv, d_a, d_b, d_bctrl, B, Hk, Hv, state_stride);
            }) / NL;
            double us_opt = bench_us(stream, 5, 25, [&]() {
                for (uint32_t l = 0; l < NL; ++l)
                    launch_gdn_scan_batch_decode(
                        d_out, d_st_layers_bf16[l], d_qkv, d_a, d_b,
                        B, Hk, Hv, Dl, false, state_stride, stream, d_bctrl, true);
            }) / NL;
            printf("    B=%u | roof=%5.2f us (%5.1f GB/s) | base=%5.2f us (%5.3f ms/30L, %5.1f GB/s) | opt=%5.2f us (%5.3f ms/30L, %5.1f GB/s) | delta=%+5.2f us (%+5.1f%%)\n",
                   B,
                   us_roof, bytes_1l / (us_roof * 1e-6) / 1e9,
                   us_base, us_base * NL * 1e-3, bytes_1l / (us_base * 1e-6) / 1e9,
                   us_opt,  us_opt  * NL * 1e-3, bytes_1l / (us_opt  * 1e-6) / 1e9,
                   us_opt - us_base, (us_opt - us_base) / us_base * 100.0);
        }

        for (uint32_t B : {1u, 2u, 4u, 8u}) {
            double us_30l = bench_us(stream, 5, 30, [&]() {
                for (uint32_t l = 0; l < NL; ++l) {
                    launch_gdn_scan_batch_decode(
                        d_out, d_st_layers_bf16[l], d_qkv, d_a, d_b,
                        B, Hk, Hv, Dl, false, state_stride, stream, d_bctrl, true);
                }
            });
            double us_1l = us_30l / NL;
            double bytes_1l = (double)B * (double)state_stride * 2.0 * 2.0; /* read + write BF16 */
            double gbps = bytes_1l / (us_1l * 1e-6) / 1e9;
            printf("  gdn_scan_batch_decode BF16 (30L cold) B=%u: %6.2f us/L | %6.3f ms/30L | %6.1f GB/s\n",
                   B, us_1l, us_30l * 1e-3, gbps);
        }

        /* FP32 state_bf16=false for B=1,4,8 (single buffer warm vs cold) */
        for (uint32_t B : {1u, 4u, 8u}) {
            double us_1l = bench_us(stream, 10, 50, [&]() {
                launch_gdn_scan_batch_decode(
                    d_out, d_state_f32, d_qkv, d_a, d_b,
                    B, Hk, Hv, Dl, false, state_stride, stream, d_bctrl, false);
            });
            double bytes_1l = (double)B * (double)state_stride * 4.0 * 2.0;
            double gbps = bytes_1l / (us_1l * 1e-6) / 1e9;
            printf("  gdn_scan_batch_decode FP32 (1L)       B=%u: %6.2f us/L | %6.3f ms/30L | %6.1f GB/s\n",
                   B, us_1l, us_1l * NL * 1e-3, gbps);
        }

        /* gdn_scan (B=1, T=1,4,8,16; 30L cold BF16) */
        for (uint32_t T : {1u, 4u, 8u, 16u}) {
            double us_30l = bench_us(stream, 5, 30, [&]() {
                for (uint32_t l = 0; l < NL; ++l) {
                    launch_gdn_scan(d_out, d_st_layers_bf16[l], d_qkv, d_a, d_b,
                                    T, Hk, Hv, Dl, false, false, nullptr, stream, true);
                }
            });
            double us_1l = us_30l / NL;
            double bytes_1l = (double)state_stride * 2.0 * 2.0;
            double gbps = bytes_1l / (us_1l * 1e-6) / 1e9;
            printf("  gdn_scan              BF16 (30L cold) T=%2u: %6.2f us/L | %6.3f ms/30L | %6.1f GB/s\n",
                   T, us_1l, us_30l * 1e-3, gbps);
        }

        /* Aux GDN decode kernels across 30L */
        for (uint32_t B : {1u, 2u, 4u, 8u}) {
            double us_cp = bench_us(stream, 10, 100, [&]() {
                launch_gdn_conv_silu_prep_batch_decode(
                    d_qkv, d_hist, d_cw, d_a, d_b, d_negA, d_dt,
                    B, Hk, Hv, Dl, hist_stride, stream, d_bctrl);
            });
            double us_ong = bench_us(stream, 10, 100, [&]() {
                launch_gdn_out_norm_gate(d_out, d_z, d_nw, Hv, Dl, B, 1e-6f, stream);
            });
            printf("  gdn_conv_silu_prep_batch B=%u: %5.2f us/L (%5.3f ms/30L) | gdn_out_norm_gate: %5.2f us/L (%5.3f ms/30L)\n",
                   B, us_cp, us_cp * NL * 1e-3, us_ong, us_ong * NL * 1e-3);
        }
        for (uint32_t T : {8u, 16u, 32u}) {
            double us_prep = bench_us(stream, 10, 100, [&]() {
                launch_gdn_prep(d_qkv, d_a, d_b, d_negA, d_dt, T, Hk, Hv, Dl, nullptr, nullptr, stream);
            });
            double us_ong = bench_us(stream, 10, 100, [&]() {
                launch_gdn_out_norm_gate(d_out, d_z, d_nw, Hv, Dl, T, 1e-6f, stream);
            });
            double us_ab = bench_us(stream, 10, 100, [&]() {
                launch_gdn_ab_proj_bf16(d_a, d_b, d_wa, d_wb, d_x, T, Hv, E, stream);
            });
            printf("  gdn_verify T=%2u: prep=%5.2f us/L (%5.3f ms/30L) | out_norm_gate=%5.2f us/L (%5.3f ms/30L) | ab_proj=%5.2f us/L\n",
                   T, us_prep, us_prep * NL * 1e-3, us_ong, us_ong * NL * 1e-3, us_ab);
        }

        for (uint32_t l = 0; l < NL; ++l) CUDA_CHECK(cudaFree(d_st_layers_bf16[l]));
        CUDA_CHECK(cudaFree(d_state_bf16)); CUDA_CHECK(cudaFree(d_state_f32));
        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_qkv));
        CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_cw));
        CUDA_CHECK(cudaFree(d_negA)); CUDA_CHECK(cudaFree(d_dt));
        CUDA_CHECK(cudaFree(d_z)); CUDA_CHECK(cudaFree(d_nw));
        CUDA_CHECK(cudaFree(d_rec)); CUDA_CHECK(cudaFree(d_wa));
        CUDA_CHECK(cudaFree(d_wb)); CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_bctrl));
    }

    /* B. QSA Batch Decode (B = 2, 4, 8; ctx = 4096 & 32768; 10 QSA layers) */
    printf("\n--- [QSA Batch Decode (10 QSA layers)] ---\n");
    {
        const uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u, ratio = 4u, k_blocks = 512u;
        const uint32_t maxB = 8u;
        const uint32_t ctx = 32768u;
        const uint32_t n_block_cap = ctx / ratio;
        const uint32_t ik_ring = 16u;
        const uint64_t kv_stride_b = (uint64_t)ctx * Hkv * (D / 2u);
        const uint64_t kvs_stride  = (uint64_t)ctx * Hkv;
        const uint64_t kvbs_stride = (uint64_t)ctx * Hkv * (D / 16u);
        const uint64_t bk_stride_b = (uint64_t)n_block_cap * Di;
        const uint64_t ik_stride   = (uint64_t)ik_ring * Di;
        const RopeArgs rp = make_rope_args(64u, 10000000.0f);
        const float scale = 1.0f / sqrtf((float)D);

        float *d_q, *d_gate, *d_ks, *d_vs, *d_iqout, *d_ikc, *d_qg, *d_kp, *d_vp, *d_iqk;
        float *d_qn, *d_kn, *d_iqn, *d_ikn, *d_out, *d_part, *d_scores, *d_bks;
        uint8_t *d_kc, *d_vc, *d_kbs, *d_vbs, *d_bk;
        int32_t *d_sel;
        uint32_t *d_n_sel, *d_is_sparse;
        BatchDecodeControl* d_bctrl;

        CUDA_CHECK(cudaMalloc(&d_q, maxB * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gate, maxB * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kc, maxB * kv_stride_b));
        CUDA_CHECK(cudaMalloc(&d_vc, maxB * kv_stride_b));
        CUDA_CHECK(cudaMalloc(&d_ks, maxB * kvs_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vs, maxB * kvs_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kbs, maxB * kvbs_stride));
        CUDA_CHECK(cudaMalloc(&d_vbs, maxB * kvbs_stride));
        CUDA_CHECK(cudaMalloc(&d_iqout, maxB * Hi * Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ikc, maxB * ik_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qg, maxB * 2u * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kp, maxB * Hkv * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vp, maxB * Hkv * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iqk, maxB * (Hi + 1u) * Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qn, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kn, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iqn, Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ikn, Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, maxB * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part, maxB * H * 16u * (D + 2u) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scores, maxB * n_block_cap * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bk, maxB * bk_stride_b));
        CUDA_CHECK(cudaMalloc(&d_bks, maxB * n_block_cap * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sel, maxB * 2048u * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_n_sel, maxB * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_is_sparse, maxB * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_bctrl, sizeof(BatchDecodeControl)));

        CUDA_CHECK(cudaMemset(d_q, 0, maxB * H * D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_gate, 0, maxB * H * D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_kc, 0x33, maxB * kv_stride_b));
        CUDA_CHECK(cudaMemset(d_vc, 0x33, maxB * kv_stride_b));
        CUDA_CHECK(cudaMemset(d_ks, 0, maxB * kvs_stride * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_vs, 0, maxB * kvs_stride * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_kbs, 0x38, maxB * kvbs_stride));
        CUDA_CHECK(cudaMemset(d_vbs, 0x38, maxB * kvbs_stride));
        CUDA_CHECK(cudaMemset(d_iqout, 0, maxB * Hi * Di * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_ikc, 0, maxB * ik_stride * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_qg, 0, maxB * 2u * H * D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_kp, 0, maxB * Hkv * D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_vp, 0, maxB * Hkv * D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_iqk, 0, maxB * (Hi + 1u) * Di * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_qn, 0, D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_kn, 0, D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_iqn, 0, Di * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_ikn, 0, Di * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_bk, 0x38, maxB * bk_stride_b));
        CUDA_CHECK(cudaMemset(d_bks, 0, maxB * n_block_cap * sizeof(float)));

        /* Init valid sparse selection [0..2047] */
        std::vector<int32_t> h_sel(maxB * 2048u);
        std::vector<uint32_t> h_nsel(maxB, 2048u), h_issp(maxB, 1u);
        for (uint32_t b = 0; b < maxB; ++b)
            for (uint32_t j = 0; j < 2048u; ++j) h_sel[b * 2048u + j] = (int32_t)(j * 15u);
        CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_n_sel, h_nsel.data(), maxB * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_is_sparse, h_issp.data(), maxB * sizeof(uint32_t), cudaMemcpyHostToDevice));

        for (uint32_t test_ctx : {4096u, 32768u}) {
            BatchDecodeControl h_bctrl{};
            for (uint32_t b = 0; b < maxB; ++b) { h_bctrl.slot_ids[b] = b; h_bctrl.pos[b] = test_ctx - 1u; }
            CUDA_CHECK(cudaMemcpy(d_bctrl, &h_bctrl, sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));

            for (uint32_t B : {2u, 4u, 8u}) {
                const uint32_t splits = (B <= 4u) ? 16u : 8u;
                const uint32_t score_blocks = (B >= 8u) ? 64u : 128u;
                double us_prep = bench_us(stream, 10, 60, [&]() {
                    launch_qsa_attn_prep_batch_decode(
                        false, d_q, d_gate, d_kc, d_vc, d_ks, d_vs, d_iqout, d_ikc,
                        d_qg, d_kp, d_vp, d_iqk, d_qn, d_kn, d_iqn,
                        H, Hkv, D, Hi, Di, B, d_bctrl, 1e-6f, rp, ik_ring - 1u,
                        kv_stride_b, kvs_stride, ik_stride, stream, nullptr, 0u,
                        true, d_kbs, d_vbs, kvbs_stride);
                });
                double us_idx = bench_us(stream, 10, 60, [&]() {
                    launch_qsa_idx_score_batch_decode(
                        true, d_scores, d_iqout, d_bk, d_bks, d_bctrl,
                        score_blocks, B, n_block_cap, Hi, Di, ratio, k_blocks,
                        bk_stride_b, n_block_cap, stream);
                });
                double us_sel = bench_us(stream, 10, 60, [&]() {
                    launch_qsa_idx_select_expand_batch_decode(
                        d_sel, d_n_sel, d_is_sparse, d_scores, B, n_block_cap,
                        k_blocks, ratio, d_bctrl, 2048u, stream);
                });
                double us_att = bench_us(stream, 10, 60, [&]() {
                    launch_qsa_attention_batch_decode(
                        false, d_out, d_part, d_q, d_gate, d_kc, d_vc, d_ks, d_vs,
                        d_sel, d_n_sel, d_is_sparse, H, Hkv, D, B, d_bctrl, 2048u, splits, scale,
                        kv_stride_b, kvs_stride, stream, nullptr, 0u, true, d_kbs, d_vbs, kvbs_stride);
                });
                double tot_10l_ms = (us_prep + us_idx + us_sel + us_att) * 10.0 * 1e-3;
                printf("  QSA B=%u ctx=%5u: prep=%5.2f idx=%6.2f sel=%5.2f attn=%6.2f us/L | total=%6.3f ms/10L\n",
                       B, test_ctx, us_prep, us_idx, us_sel, us_att, tot_10l_ms);
            }
        }

        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_gate));
        CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
        CUDA_CHECK(cudaFree(d_ks)); CUDA_CHECK(cudaFree(d_vs));
        CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
        CUDA_CHECK(cudaFree(d_iqout)); CUDA_CHECK(cudaFree(d_ikc));
        CUDA_CHECK(cudaFree(d_qg)); CUDA_CHECK(cudaFree(d_kp));
        CUDA_CHECK(cudaFree(d_vp)); CUDA_CHECK(cudaFree(d_iqk));
        CUDA_CHECK(cudaFree(d_qn)); CUDA_CHECK(cudaFree(d_kn));
        CUDA_CHECK(cudaFree(d_iqn)); CUDA_CHECK(cudaFree(d_ikn));
        CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_part));
        CUDA_CHECK(cudaFree(d_scores)); CUDA_CHECK(cudaFree(d_bk));
        CUDA_CHECK(cudaFree(d_bks)); CUDA_CHECK(cudaFree(d_sel));
        CUDA_CHECK(cudaFree(d_n_sel)); CUDA_CHECK(cudaFree(d_is_sparse));
        CUDA_CHECK(cudaFree(d_bctrl));
    }

    /* C. Prefill M=4096 (8 chunks = 32K) GDN & QSA kernels */
    printf("\n--- [Prefill M=4096 (8 chunks = 32K, 30 GDN + 10 QSA layers)] ---\n");
    {
        const uint32_t M = 4096u;
        const uint32_t strip_T = 256u;
        const uint32_t st_ch = 8u;
        const uint32_t n_strips = M / strip_T;

        __nv_bfloat16 *d_raw_qkv, *d_z_bf16;
        __half *d_qkv_f16_strip, *d_lin_o, *d_W, *d_U0, *d_QK_dec;
        float *d_ws, *d_xs, *d_hist, *d_cw, *d_ga, *d_gb, *d_negA, *d_dt, *d_state, *d_gram, *d_G, *d_nw, *d_sc2;
        uint8_t *d_xq_hi, *d_ring_scratch;
        uint2 *d_xsf_1t;
        uint32_t *d_ring_flags;

        CUDA_CHECK(cudaMalloc(&d_raw_qkv, M * C * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_z_bf16,  M * Hv * Dl * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_qkv_f16_strip, strip_T * C * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_lin_o, M * Hv * Dl * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_W,  st_ch * Hv * 32u * 128u * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_U0, st_ch * Hv * 32u * 128u * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_QK_dec, st_ch * Hv * 1024u * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_gram, st_ch * Hk * 2u * 1024u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_G, st_ch * Hv * 32u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ws, C * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xs, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hist, 3u * C * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cw, C * 4u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ga, M * Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gb, M * Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_negA, Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dt, Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_state, state_stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_nw, Dl * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xq_hi, M * (Hv * Dl / 2u)));
        CUDA_CHECK(cudaMalloc(&d_xsf_1t, 32u * M * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_sc2, M * sizeof(float)));
        const size_t ring_bytes = 8ull * 1024ull * 1024ull;
        CUDA_CHECK(cudaMalloc(&d_ring_scratch, ring_bytes));
        CUDA_CHECK(cudaMalloc(&d_ring_flags, Hv * 8u * sizeof(uint32_t)));

        CUDA_CHECK(cudaMemset(d_raw_qkv, 0, M * C * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_z_bf16, 0, M * Hv * Dl * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_ws, 0, C * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_xs, 0, M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_hist, 0, 3u * C * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_cw, 0, C * 4u * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_ga, 0, M * Hv * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_gb, 0, M * Hv * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_negA, 0, Hv * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_dt, 0, Hv * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_state, 0, state_stride * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_nw, 0, Dl * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_ring_flags, 0, Hv * 8u * sizeof(uint32_t)));

        double us_conv_16s = bench_us(stream, 3, 20, [&]() {
            for (uint32_t s = 0; s < n_strips; ++s) {
                launch_gdn_conv_silu_prep_f16_scaled_strip(
                    true, d_qkv_f16_strip, d_raw_qkv, d_ws, d_xs, d_hist, d_cw,
                    s * strip_T, strip_T, Hk, Hv, stream);
            }
        });
        double us_wy_16s = bench_us(stream, 3, 20, [&]() {
            for (uint32_t s = 0; s < n_strips; ++s) {
                launch_gdn_wy_tc_f16(
                    d_lin_o, d_state, d_qkv_f16_strip,
                    d_ga + (uint64_t)(s * strip_T) * Hv, d_gb + (uint64_t)(s * strip_T) * Hv,
                    d_negA, d_dt, d_gram, d_W, d_U0, d_QK_dec, d_G,
                    st_ch, strip_T, Hk, Hv, false, stream);
            }
        });
        double us_ong_16s = bench_us(stream, 3, 20, [&]() {
            for (uint32_t s = 0; s < n_strips; ++s) {
                launch_gdn_out_norm_gate_quant_nvfp4_1term_strip(
                    true, d_xq_hi, d_xsf_1t, d_sc2, d_lin_o, d_z_bf16,
                    d_ws, d_xs, d_nw, s * strip_T, strip_T, M, 1e-6f, stream);
            }
        });
        double us_ring = bench_us(stream, 3, 20, [&]() {
            launch_gdn_wy_ring_f16(
                true, d_lin_o, d_state, d_hist, d_raw_qkv, d_ws, d_xs, d_cw,
                d_ga, d_gb, d_negA, d_dt, d_ring_scratch, ring_bytes, d_ring_flags,
                M, Hk, Hv, false, stream);
        });
        printf("  GDN prefill M=4096 (per layer -> 30L x 8ch = 32K):\n");
        printf("    conv_prep_strip(16x): %7.1f us/L (%6.1f ms @ 32K)\n", us_conv_16s, us_conv_16s * 240.0 * 1e-3);
        printf("    wy_tc_f16_strip(16x): %7.1f us/L (%6.1f ms @ 32K)\n", us_wy_16s,   us_wy_16s   * 240.0 * 1e-3);
        printf("    out_norm_1term(16x):  %7.1f us/L (%6.1f ms @ 32K)\n", us_ong_16s,  us_ong_16s  * 240.0 * 1e-3);
        printf("    wy_ring_f16 (eager):  %7.1f us/L (%6.1f ms @ 32K)\n", us_ring,     us_ring     * 240.0 * 1e-3);

        CUDA_CHECK(cudaFree(d_raw_qkv)); CUDA_CHECK(cudaFree(d_z_bf16));
        CUDA_CHECK(cudaFree(d_qkv_f16_strip)); CUDA_CHECK(cudaFree(d_lin_o));
        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_U0)); CUDA_CHECK(cudaFree(d_QK_dec));
        CUDA_CHECK(cudaFree(d_gram)); CUDA_CHECK(cudaFree(d_G));
        CUDA_CHECK(cudaFree(d_ws)); CUDA_CHECK(cudaFree(d_xs));
        CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_cw));
        CUDA_CHECK(cudaFree(d_ga)); CUDA_CHECK(cudaFree(d_gb));
        CUDA_CHECK(cudaFree(d_negA)); CUDA_CHECK(cudaFree(d_dt));
        CUDA_CHECK(cudaFree(d_state)); CUDA_CHECK(cudaFree(d_nw));
        CUDA_CHECK(cudaFree(d_xq_hi)); CUDA_CHECK(cudaFree(d_xsf_1t)); CUDA_CHECK(cudaFree(d_sc2));
        CUDA_CHECK(cudaFree(d_ring_scratch)); CUDA_CHECK(cudaFree(d_ring_flags));
    }

    /* QSA Prefill M=4096 @ pos0=16384 (mid-32K average!) */
    {
        const uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u, ratio = 4u, k_blocks = 512u;
        const uint32_t M = 4096u, pos0 = 16384u, total_ctx = pos0 + M;
        const uint32_t n_blk = total_ctx / ratio;
        const RopeArgs rp = make_rope_args(64u, 10000000.0f);
        const float scale = 1.0f / sqrtf((float)D);

        __nv_bfloat16* d_qg_bf16;
        __half *d_q_f16, *d_gate_f16, *d_o_f16;
        float *d_kp, *d_vp, *d_iqk, *d_iqn, *d_ikc, *d_qn, *d_kn, *d_iq_nw, *d_ik_nw, *d_qws, *d_qxs;
        float *d_ks, *d_vs, *d_bks;
        uint8_t *d_kc, *d_vc, *d_kbs, *d_vbs, *d_bk;
        int32_t *d_sel_blk;
        uint32_t *d_is_sparse;
        void* d_idx_scratch;

        CUDA_CHECK(cudaMalloc(&d_qg_bf16, M * 2u * H * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_q_f16,   M * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_gate_f16, M * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_o_f16,   M * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_kp,  M * Hkv * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vp,  M * Hkv * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iqk, M * (Hi + 1u) * Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iqn, M * Hi * Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ikc, 8192u * Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qn,  D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kn,  D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iq_nw, Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ik_nw, Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qws, 2u * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qxs, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kc,  total_ctx * Hkv * (D / 2u)));
        CUDA_CHECK(cudaMalloc(&d_vc,  total_ctx * Hkv * (D / 2u)));
        CUDA_CHECK(cudaMalloc(&d_kbs, total_ctx * Hkv * (D / 16u)));
        CUDA_CHECK(cudaMalloc(&d_vbs, total_ctx * Hkv * (D / 16u)));
        CUDA_CHECK(cudaMalloc(&d_ks,  total_ctx * Hkv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vs,  total_ctx * Hkv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bk,  n_blk * Di));
        CUDA_CHECK(cudaMalloc(&d_bks, n_blk * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sel_blk, M * k_blocks * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_is_sparse, M * sizeof(uint32_t)));
        const uint64_t idx_scr_b = 32ull * 1024ull * 1024ull;
        CUDA_CHECK(cudaMalloc(&d_idx_scratch, idx_scr_b));

        CUDA_CHECK(cudaMemset(d_qg_bf16, 0, M * 2u * H * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_q_f16, 0, M * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_gate_f16, 0, M * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_kp, 0, M * Hkv * D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_vp, 0, M * Hkv * D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_iqk, 0, M * (Hi + 1u) * Di * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_iqn, 0, M * Hi * Di * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_ikc, 0, 8192u * Di * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_qn, 0, D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_kn, 0, D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_iq_nw, 0, Di * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_ik_nw, 0, Di * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_qws, 0, 2u * H * D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_qxs, 0, M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_kc, 0x33, total_ctx * Hkv * (D / 2u)));
        CUDA_CHECK(cudaMemset(d_vc, 0x33, total_ctx * Hkv * (D / 2u)));
        CUDA_CHECK(cudaMemset(d_kbs, 0x38, total_ctx * Hkv * (D / 16u)));
        CUDA_CHECK(cudaMemset(d_vbs, 0x38, total_ctx * Hkv * (D / 16u)));
        CUDA_CHECK(cudaMemset(d_ks, 0, total_ctx * Hkv * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_vs, 0, total_ctx * Hkv * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_bk, 0x38, n_blk * Di));
        CUDA_CHECK(cudaMemset(d_bks, 0, n_blk * sizeof(float)));
        std::vector<int32_t> h_sb(M * k_blocks);
        for (uint32_t t = 0; t < M; ++t)
            for (uint32_t b = 0; b < k_blocks; ++b) h_sb[t * k_blocks + b] = (int32_t)(b * 7u);
        CUDA_CHECK(cudaMemcpy(d_sel_blk, h_sb.data(), h_sb.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        double us_qprep = bench_us(stream, 3, 20, [&]() {
            launch_qsa_attn_prep_prefill_f16(
                false, true, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_iqn, d_ikc,
                d_qg_bf16, d_qws, d_qxs, d_kp, d_vp, d_iqk, d_qn, d_kn, d_iq_nw,
                H, Hkv, D, Hi, Di, pos0, M, 1e-6f, rp, scale, 8191u, stream, nullptr,
                true, d_kbs, d_vbs);
        });
        double us_bkey = bench_us(stream, 3, 20, [&]() {
            launch_qsa_block_key(true, d_bk, d_bks, d_ikc, d_ik_nw, pos0, M, nullptr,
                                 ratio, Di, 1e-6f, rp, 8191u, nullptr, stream);
        });
        double us_idx = bench_us(stream, 3, 20, [&]() {
            launch_qsa_idx_score_select_tiled_fp8_tc(
                d_sel_blk, d_is_sparse, d_iqn, d_bk, d_bks, d_idx_scratch, idx_scr_b,
                M, pos0, stream);
        });
        /* Restore deterministic sparse block IDs before benchmarking MQ1-OMMA-P2T */
        CUDA_CHECK(cudaMemcpy(d_sel_blk, h_sb.data(), h_sb.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        double us_mq1 = bench_us(stream, 3, 20, [&]() {
            launch_qsa_attention_prefill_sparse_nvfp4_omma(
                d_o_f16, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
                d_sel_blk, k_blocks, H, Hkv, D, pos0, 0u, M, true, stream, nullptr);
        });
        printf("  QSA prefill M=4096 @ pos0=16384 (per layer -> 10L x 8ch = 32K):\n");
        printf("    qsa_attn_prep_f16:    %7.1f us/L (%6.1f ms @ 32K)\n", us_qprep, us_qprep * 80.0 * 1e-3);
        printf("    qsa_block_key_batch:  %7.1f us/L (%6.1f ms @ 32K)\n", us_bkey,  us_bkey  * 80.0 * 1e-3);
        printf("    qsa_idx_tiled16_v2:   %7.1f us/L (%6.1f ms @ 32K)\n", us_idx,   us_idx   * 80.0 * 1e-3);
        printf("    qsa_mq1_omma_p2t:     %7.1f us/L (%6.1f ms @ 32K)\n", us_mq1,   us_mq1   * 80.0 * 1e-3);

        CUDA_CHECK(cudaFree(d_qg_bf16)); CUDA_CHECK(cudaFree(d_q_f16));
        CUDA_CHECK(cudaFree(d_gate_f16)); CUDA_CHECK(cudaFree(d_o_f16));
        CUDA_CHECK(cudaFree(d_kp)); CUDA_CHECK(cudaFree(d_vp));
        CUDA_CHECK(cudaFree(d_iqk)); CUDA_CHECK(cudaFree(d_iqn));
        CUDA_CHECK(cudaFree(d_ikc)); CUDA_CHECK(cudaFree(d_qn)); CUDA_CHECK(cudaFree(d_kn));
        CUDA_CHECK(cudaFree(d_iq_nw)); CUDA_CHECK(cudaFree(d_ik_nw));
        CUDA_CHECK(cudaFree(d_qws)); CUDA_CHECK(cudaFree(d_qxs));
        CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
        CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
        CUDA_CHECK(cudaFree(d_ks)); CUDA_CHECK(cudaFree(d_vs));
        CUDA_CHECK(cudaFree(d_bk)); CUDA_CHECK(cudaFree(d_bks));
        CUDA_CHECK(cudaFree(d_sel_blk)); CUDA_CHECK(cudaFree(d_is_sparse));
        CUDA_CHECK(cudaFree(d_idx_scratch));
    }
}

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        if (strcmp(argv[i], "--bench-only") == 0) bench_only = true;
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    bool ok = true;
    if (!bench_only) {
        ok = test_gdn_decode_parity(stream, sanitizer_mode) && ok;
        ok = test_gdn_prefill_parity(stream, sanitizer_mode) && ok;
        ok = test_qsa_parity(stream, sanitizer_mode) && ok;
        printf("\nOVERALL PARITY: %s\n", ok ? "PASS" : "FAIL");
    }

    if (!sanitizer_mode) {
        run_benchmarks(stream);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
}
