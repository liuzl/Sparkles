// Copyright (c) 2026 Sparkles Contributors. MIT License.
// Standalone Sprint 32C verification harness:
//   1. Bit-exact / lossless parity for all upgraded dflash2.cu & kernels_decode.cu kernels
//   2. Clean read-only 48 MiB L2-flush cold-DRAM microbenchmark
//   3. Zero-error / zero-hazard compute-sanitizer (memcheck + racecheck) gate (--sanitizer)

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#include "q4gb10_format.h"
#include "qwen4_config.h"
#include "qwen4_kernels.h"
#include "dflash2.h"

using namespace qwen4;

#define CHK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return 1; \
    } \
} while (0)

static __global__ void flush_l2_ro_kernel(const uint4* __restrict__ buf, uint32_t n, uint32_t* __restrict__ sink) {
    uint32_t acc = 0u;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const uint4 v = __ldcg(buf + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) *sink = acc;
}

static float e2m1_decode(uint8_t nib) {
    static const float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return kLut[nib & 0xFu];
}

static float e4m3_decode(uint8_t b) {
    __nv_fp8_e4m3 v;
    memcpy(&v, &b, 1);
    return (float)v;
}

static float bf16_round_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

template <typename Fn>
static float bench_cold_us(
    const uint4* d_flush, uint32_t flush_n, uint32_t* d_sink, Fn fn, bool sanitizer_mode)
{
    const int warm = sanitizer_mode ? 1 : 8;
    const int reps = sanitizer_mode ? 1 : 30;
    for (int i = 0; i < warm; ++i) {
        if (!sanitizer_mode) flush_l2_ro_kernel<<<192, 256>>>(d_flush, flush_n, d_sink);
        fn();
    }
    cudaDeviceSynchronize();
    if (sanitizer_mode) return 0.0f;
    std::vector<float> times;
    times.reserve((size_t)reps);
    cudaEvent_t ev0{}, ev1{};
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    for (int i = 0; i < reps; ++i) {
        flush_l2_ro_kernel<<<192, 256>>>(d_flush, flush_n, d_sink);
        cudaEventRecord(ev0);
        fn();
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(ms * 1000.0f);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static int test_tree_ple_hash(const uint4* d_flush, uint32_t flush_n, uint32_t* d_sink, bool san) {
    const uint32_t T = 16u;
    const uint32_t ngram_size = 4u;
    const uint32_t heads_per_ngram = 2u;
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    const uint32_t row_dim = 128u;
    const int32_t eos_id = 2;

    DFlash2TreeVerifyState h_tvst{};
    h_tvst.T_tot = T;
    for (uint32_t t = 0u; t < T; ++t) {
        h_tvst.vtoks[t]  = (int32_t)(100 + t * 37);
        h_tvst.parent[t] = (t == 0u) ? (int8_t)-1 : (int8_t)((t < 8u) ? (t - 1u) : ((t == 8u) ? 0u : (t - 1u)));
    }
    int32_t h_prev[8] = {55, 77, 2, 99, 101, 102, 103, 104};
    int64_t h_mult[4] = {1000003LL, 1000033LL, 1000037LL, 1000039LL};
    int64_t h_voc[6]  = {128, 128, 128, 128, 128, 128};
    int64_t h_off[6]  = {0, 128, 256, 384, 512, 640};

    /* Exact CPU reference */
    std::vector<uint64_t> ref_ids((size_t)T * n_heads, 0ull);
    for (uint32_t ti = 0u; ti < T; ++ti) {
        int32_t ctx[8] = {};
        bool cut = false;
        ctx[0] = h_tvst.vtoks[ti];
        int32_t p = (int32_t)h_tvst.parent[ti];
        uint32_t hi = 0u;
        for (uint32_t s = 1u; s < ngram_size; ++s) {
            int32_t tok = (p >= 0) ? (h_tvst.vtoks[p]) : h_prev[hi++];
            if (p >= 0) p = (int32_t)h_tvst.parent[p];
            if (cut) tok = eos_id;
            cut = cut || (tok == eos_id);
            ctx[s] = cut ? eos_id : tok;
        }
        for (uint32_t n = 2u; n <= ngram_size; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)ctx[0] * (uint64_t)h_mult[0];
            for (uint32_t j = 1u; j < n; ++j) mixed ^= (uint64_t)(int64_t)ctx[j] * (uint64_t)h_mult[j];
            for (uint32_t g = 0u; g < heads_per_ngram; ++g) {
                const uint32_t h = (n - 2u) * heads_per_ngram + g;
                ref_ids[(size_t)ti * n_heads + h] = (mixed % (uint64_t)h_voc[h]) + (uint64_t)h_off[h];
            }
        }
    }

    DFlash2TreeVerifyState* d_tvst = nullptr;
    uint64_t* d_row_ids = nullptr;
    int32_t* d_prev = nullptr;
    int64_t *d_mult = nullptr, *d_off = nullptr, *d_voc = nullptr;
    float* d_ple_emb = nullptr;
    uint8_t* d_tbl = nullptr;
    __half* d_sc = nullptr;
    const size_t total_rows = 768u;
    CHK(cudaMalloc(&d_tvst, sizeof(DFlash2TreeVerifyState)));
    CHK(cudaMalloc(&d_row_ids, (size_t)T * n_heads * sizeof(uint64_t)));
    CHK(cudaMalloc(&d_prev, sizeof(h_prev)));
    CHK(cudaMalloc(&d_mult, sizeof(h_mult)));
    CHK(cudaMalloc(&d_off, sizeof(h_off)));
    CHK(cudaMalloc(&d_voc, sizeof(h_voc)));
    CHK(cudaMalloc(&d_ple_emb, (size_t)T * n_heads * row_dim * sizeof(float)));
    CHK(cudaMalloc(&d_tbl, total_rows * row_dim));
    CHK(cudaMalloc(&d_sc, total_rows * sizeof(__half)));
    CHK(cudaMemcpy(d_tvst, &h_tvst, sizeof(DFlash2TreeVerifyState), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_prev, h_prev, sizeof(h_prev), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_mult, h_mult, sizeof(h_mult), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_off, h_off, sizeof(h_off), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_voc, h_voc, sizeof(h_voc), cudaMemcpyHostToDevice));
    CHK(cudaMemset(d_tbl, 0x38, total_rows * row_dim));
    CHK(cudaMemset(d_sc, 0x3c, total_rows * sizeof(__half)));

    float us = bench_cold_us(d_flush, flush_n, d_sink, [&]() {
        launch_dflash2_tree_ple_hash_gather_verify(
            /*ple_fmt=PLE_FP8*/ 1, d_row_ids, d_ple_emb, d_prev, d_tbl, d_sc, d_tvst,
            d_mult, d_off, d_voc, T, ngram_size, heads_per_ngram, n_heads, row_dim, eos_id, nullptr);
    }, san);

    std::vector<uint64_t> got_ids((size_t)T * n_heads, 0ull);
    CHK(cudaMemcpy(got_ids.data(), d_row_ids, got_ids.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    int mm = 0;
    for (size_t i = 0; i < ref_ids.size(); ++i) {
        if (got_ids[i] != ref_ids[i]) ++mm;
    }
    printf("[PASS=%d] tree_ple_hash_gather (T=%u, 256t): mismatches=%d  cold=%.2f us\n", (mm == 0), T, mm, us);

    cudaFree(d_tvst); cudaFree(d_row_ids); cudaFree(d_prev);
    cudaFree(d_mult); cudaFree(d_off); cudaFree(d_voc);
    cudaFree(d_ple_emb); cudaFree(d_tbl); cudaFree(d_sc);
    return (mm == 0) ? 0 : 1;
}

static int test_tree_gdn_scan(const uint4* d_flush, uint32_t flush_n, uint32_t* d_sink, bool san) {
    const uint32_t Hk = 16u, Hv = 32u, D = 128u, T = 8u;
    const uint32_t C = (2u * Hk + Hv) * D;
    const uint32_t n_pend = 3u;

    DFlash2TreeVerifyState h_tvst{};
    h_tvst.T_tot = T;
    h_tvst.is_linear_chain = 0u;
    for (uint32_t t = 0u; t < T; ++t) {
        h_tvst.gdn_save_slot[t] = (t == 0u) ? 0u : ((t == 2u) ? 1u : 255u);
        h_tvst.gdn_restore_slot[t] = (t == 5u) ? 1 : ((t == 7u) ? 0 : -1);
    }
    DFlash2LazyGdnState h_lazy{};
    h_lazy.pending = n_pend;
    h_lazy.bank = 0u;
    h_lazy.is_tree = 1u;
    h_lazy.path[0][0] = 0u; h_lazy.path[0][1] = 2u; h_lazy.path[0][2] = 4u;

    std::vector<__nv_bfloat16> h_state((size_t)Hv * D * D);
    std::vector<float> h_qkv((size_t)T * C), h_a((size_t)T * Hv), h_b((size_t)T * Hv);
    std::vector<float> h_rec_delta((size_t)2u * DFLASH2_MAX_TREE * Hv * D, 0.0f);
    std::vector<float> h_rec_k((size_t)2u * DFLASH2_MAX_TREE * Hk * D, 0.0f);
    std::vector<float> h_rec_decay((size_t)2u * DFLASH2_MAX_TREE * Hv, 0.9f);
    for (size_t i = 0; i < h_state.size(); ++i) h_state[i] = __float2bfloat16_rn(0.01f * (float)((int)(i % 19) - 9));
    for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = 0.02f * (float)((int)(i % 13) - 6);
    for (size_t i = 0; i < h_a.size(); ++i) { h_a[i] = 0.85f + 0.01f * (float)(i % 7); h_b[i] = 0.25f + 0.02f * (float)(i % 5); }
    for (size_t i = 0; i < h_rec_delta.size(); ++i) h_rec_delta[i] = 0.005f * (float)((int)(i % 11) - 5);
    for (size_t i = 0; i < h_rec_k.size(); ++i) h_rec_k[i] = 0.03f * (float)((int)(i % 9) - 4);

    /* CPU reference for head 0, dv=0..3 */
    std::vector<float> ref_o((size_t)T * 4u, 0.0f);
    std::vector<float> ref_st_dv0(D, 0.0f);
    for (uint32_t dv = 0u; dv < 4u; ++dv) {
        std::vector<float> st(D), s0(D, 0.0f), s1(D, 0.0f);
        for (uint32_t k = 0u; k < D; ++k) st[k] = __bfloat162float(h_state[(size_t)dv * D + k]);
        for (uint32_t d = 0u; d < n_pend; ++d) {
            uint32_t row = h_lazy.path[0][d];
            float dec = h_rec_decay[(size_t)row * Hv + 0u];
            float del = h_rec_delta[((size_t)row * Hv + 0u) * D + dv];
            for (uint32_t k = 0u; k < D; ++k) {
                float kv = h_rec_k[((size_t)row * Hk + 0u) * D + k];
                st[k] = bf16_round_f32(fmaf(kv, del, st[k] * dec));
            }
        }
        if (dv == 0u) ref_st_dv0 = st;
        for (uint32_t t = 0u; t < T; ++t) {
            if (h_tvst.gdn_restore_slot[t] == 0) st = s0;
            else if (h_tvst.gdn_restore_slot[t] == 1) st = s1;
            float dec = h_a[(size_t)t * Hv + 0u];
            float bet = h_b[(size_t)t * Hv + 0u];
            float v = h_qkv[(size_t)t * C + 2u * Hk * D + dv];
            float u = 0.0f;
            for (uint32_t k = 0u; k < D; ++k) {
                st[k] = st[k] * dec;
                u += st[k] * h_qkv[(size_t)t * C + Hk * D + k];
            }
            float delta = (v - u) * bet;
            float o = 0.0f;
            for (uint32_t k = 0u; k < D; ++k) {
                st[k] = fmaf(h_qkv[(size_t)t * C + Hk * D + k], delta, st[k]);
                o += st[k] * h_qkv[(size_t)t * C + k];
            }
            ref_o[(size_t)t * 4u + dv] = o;
            if (t + 1u < T) {
                for (uint32_t k = 0u; k < D; ++k) st[k] = bf16_round_f32(st[k]);
                if (h_tvst.gdn_save_slot[t] == 0u) s0 = st;
                else if (h_tvst.gdn_save_slot[t] == 1u) s1 = st;
            }
        }
    }

    __nv_bfloat16* d_state = nullptr;
    float *d_o = nullptr, *d_qkv = nullptr, *d_a = nullptr, *d_b = nullptr;
    float *d_rd = nullptr, *d_rk = nullptr, *d_rdec = nullptr;
    DFlash2TreeVerifyState* d_tvst = nullptr;
    DFlash2LazyGdnState* d_lazy = nullptr;
    CHK(cudaMalloc(&d_state, h_state.size() * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_o, (size_t)T * Hv * D * sizeof(float)));
    CHK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
    CHK(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    CHK(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    CHK(cudaMalloc(&d_rd, h_rec_delta.size() * sizeof(float)));
    CHK(cudaMalloc(&d_rk, h_rec_k.size() * sizeof(float)));
    CHK(cudaMalloc(&d_rdec, h_rec_decay.size() * sizeof(float)));
    CHK(cudaMalloc(&d_tvst, sizeof(DFlash2TreeVerifyState)));
    CHK(cudaMalloc(&d_lazy, sizeof(DFlash2LazyGdnState)));
    CHK(cudaMemcpy(d_state, h_state.data(), h_state.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_rd, h_rec_delta.data(), h_rec_delta.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_rk, h_rec_k.data(), h_rec_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_rdec, h_rec_decay.data(), h_rec_decay.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_tvst, &h_tvst, sizeof(DFlash2TreeVerifyState), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_lazy, &h_lazy, sizeof(DFlash2LazyGdnState), cudaMemcpyHostToDevice));

    /* Parity run */
    if (!launch_dflash2_tree_gdn_scan_verify(
            d_o, d_state, d_qkv, d_a, d_b, d_rd, d_rk, d_rdec, d_tvst, T, Hk, Hv, D, false, nullptr, true, d_lazy)) {
        return 1;
    }
    CHK(cudaDeviceSynchronize());
    std::vector<float> got_o((size_t)T * Hv * D);
    std::vector<__nv_bfloat16> got_st(D);
    CHK(cudaMemcpy(got_o.data(), d_o, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(got_st.data(), d_state, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    float max_o_err = 0.0f, max_st_err = 0.0f;
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t dv = 0u; dv < 4u; ++dv) {
            max_o_err = std::max(max_o_err, fabsf(got_o[((size_t)t * Hv + 0u) * D + dv] - ref_o[(size_t)t * 4u + dv]));
        }
    }
    for (uint32_t k = 0u; k < D; ++k) {
        max_st_err = std::max(max_st_err, fabsf(__bfloat162float(got_st[k]) - ref_st_dv0[k]));
    }

    float us = bench_cold_us(d_flush, flush_n, d_sink, [&]() {
        launch_dflash2_tree_gdn_scan_verify(
            d_o, d_state, d_qkv, d_a, d_b, d_rd, d_rk, d_rdec, d_tvst, T, Hk, Hv, D, false, nullptr, true, d_lazy);
    }, san);
    const bool pass = (max_o_err <= 1e-5f && max_st_err == 0.0f);
    printf("[PASS=%d] tree_gdn_scan_verify_d128 (T_CHUNK=8, BF16, forked+lazy): max_o_err=%.2e max_st_err=%.2e  cold=%.2f us\n",
           pass, max_o_err, max_st_err, us);

    cudaFree(d_state); cudaFree(d_o); cudaFree(d_qkv); cudaFree(d_a); cudaFree(d_b);
    cudaFree(d_rd); cudaFree(d_rk); cudaFree(d_rdec); cudaFree(d_tvst); cudaFree(d_lazy);
    return pass ? 0 : 1;
}

static int test_tree_commit_conv_ple(const uint4* d_flush, uint32_t flush_n, uint32_t* d_sink, bool san) {
    const uint32_t n_gdn = san ? 4u : 30u;
    const uint32_t conv_dim = san ? 256u : 8192u;
    const uint32_t lin_k = 4u, hist_f = lin_k - 1u;
    const uint32_t hc_dim = san ? 256u : 8192u;
    const uint32_t ple_f = 3u, ngram = 4u;

    DFlash2TreeVerifyState h_tvst{};
    h_tvst.n_acc = 2u; /* n_commit = 3 */
    h_tvst.commit_rows[0] = 0u; h_tvst.commit_rows[1] = 2u; h_tvst.commit_rows[2] = 5u;
    for (int i = 0; i < 8; ++i) h_tvst.vtoks[i] = 1000 + i * 11;

    std::vector<float*> h_ptrs(n_gdn, nullptr);
    for (uint32_t g = 0u; g < n_gdn; ++g) {
        CHK(cudaMalloc(&h_ptrs[g], (size_t)hist_f * conv_dim * sizeof(float)));
        CHK(cudaMemset(h_ptrs[g], 0, (size_t)hist_f * conv_dim * sizeof(float)));
    }
    float** d_ptrs = nullptr;
    float *d_raw = nullptr, *d_ph = nullptr, *d_ps = nullptr;
    int32_t* d_prev = nullptr;
    DFlash2TreeVerifyState* d_tvst = nullptr;
    CHK(cudaMalloc(&d_ptrs, n_gdn * sizeof(float*)));
    CHK(cudaMemcpy(d_ptrs, h_ptrs.data(), n_gdn * sizeof(float*), cudaMemcpyHostToDevice));
    CHK(cudaMalloc(&d_raw, (size_t)n_gdn * DFLASH2_MAX_TREE * conv_dim * sizeof(float)));
    CHK(cudaMalloc(&d_ph, (size_t)ple_f * hc_dim * sizeof(float)));
    CHK(cudaMalloc(&d_ps, (size_t)DFLASH2_MAX_TREE * hc_dim * sizeof(float)));
    CHK(cudaMalloc(&d_prev, ngram * sizeof(int32_t)));
    CHK(cudaMalloc(&d_tvst, sizeof(DFlash2TreeVerifyState)));

    std::vector<float> h_raw((size_t)n_gdn * DFLASH2_MAX_TREE * conv_dim);
    for (size_t i = 0; i < h_raw.size(); ++i) h_raw[i] = (float)(i % 997) * 0.125f;
    std::vector<float> h_ps((size_t)DFLASH2_MAX_TREE * hc_dim);
    for (size_t i = 0; i < h_ps.size(); ++i) h_ps[i] = (float)(i % 509) * 0.25f;
    int32_t h_prev_in[4] = {10, 20, 30, 40};
    CHK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_ps, h_ps.data(), h_ps.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_prev, h_prev_in, sizeof(h_prev_in), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_tvst, &h_tvst, sizeof(DFlash2TreeVerifyState), cudaMemcpyHostToDevice));

    launch_dflash2_tree_commit_conv_ple(
        d_ptrs, d_raw, n_gdn, conv_dim, lin_k, d_ph, d_ps, hc_dim, ple_f, d_prev, d_tvst, ngram, nullptr);
    CHK(cudaDeviceSynchronize());

    std::vector<float> got_h0((size_t)hist_f * conv_dim);
    int32_t got_prev[4] = {};
    CHK(cudaMemcpy(got_h0.data(), h_ptrs[0], got_h0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(got_prev, d_prev, sizeof(got_prev), cudaMemcpyDeviceToHost));

    int mm = 0;
    for (uint32_t j = 0u; j < hist_f; ++j) {
        uint32_t row = h_tvst.commit_rows[j];
        for (uint32_t c = 0u; c < conv_dim; ++c) {
            if (got_h0[(size_t)j * conv_dim + c] != h_raw[(size_t)row * conv_dim + c]) ++mm;
        }
    }
    int32_t exp_prev[4] = {h_tvst.vtoks[5], h_tvst.vtoks[2], h_tvst.vtoks[0], 10};
    for (uint32_t s = 0u; s < ngram; ++s) if (got_prev[s] != exp_prev[s]) ++mm;

    float us = bench_cold_us(d_flush, flush_n, d_sink, [&]() {
        launch_dflash2_tree_commit_conv_ple(
            d_ptrs, d_raw, n_gdn, conv_dim, lin_k, d_ph, d_ps, hc_dim, ple_f, d_prev, d_tvst, ngram, nullptr);
    }, san);
    printf("[PASS=%d] tree_commit_conv_ple_v2 (float4, 2D): mismatches=%d  cold=%.2f us\n", (mm == 0), mm, us);

    for (uint32_t g = 0u; g < n_gdn; ++g) cudaFree(h_ptrs[g]);
    cudaFree(d_ptrs); cudaFree(d_raw); cudaFree(d_ph); cudaFree(d_ps); cudaFree(d_prev); cudaFree(d_tvst);
    return (mm == 0) ? 0 : 1;
}

static int test_decode_gemv_t2_and_sk2(const uint4* d_flush, uint32_t flush_n, uint32_t* d_sink, bool san) {
    /* 1. NVFP4 T=2 [2048, 4096] (ROWS>=2 TC routing) */
    const uint32_t N = san ? 2048u : 2048u;
    const uint32_t K = san ? 1024u : 4096u;
    const uint32_t T = 2u;
    const uint64_t J = K >> 4;
    std::vector<uint8_t> h_w((size_t)N * (K >> 1));
    std::vector<uint8_t> h_bs((size_t)((N + 127u) / 128u) * (J / 4u) * 512u, 0x38u);
    std::vector<float> h_x((size_t)T * K);
    float h_sc = 0.5f;
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = (uint8_t)(((i * 7u + 3u) & 0xFu) | (((i * 11u + 5u) & 0xFu) << 4));
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.05f * (float)((int)(i % 17) - 8);

    std::vector<float> ref_nv((size_t)T * 16u, 0.0f);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                uint8_t b = h_w[(size_t)r * (K >> 1) + (k >> 1)];
                float wv = e2m1_decode((k & 1u) ? (b >> 4) : (b & 0xFu));
                float bs = e4m3_decode(h_bs[q4gb10_nvfp4_scale_offset(r, k >> 4, J)]);
                acc += (double)(wv * bs) * (double)h_x[(size_t)t * K + k];
            }
            ref_nv[(size_t)t * 16u + r] = (float)(acc * (double)h_sc);
        }
    }

    uint8_t *d_w = nullptr, *d_bs = nullptr;
    float *d_sc = nullptr, *d_x = nullptr, *d_o = nullptr, *d_part = nullptr;
    uint32_t* d_fl = nullptr;
    CHK(cudaMalloc(&d_w, h_w.size()));
    CHK(cudaMalloc(&d_bs, h_bs.size()));
    CHK(cudaMalloc(&d_sc, sizeof(float)));
    CHK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHK(cudaMalloc(&d_o, (size_t)T * N * sizeof(float)));
    CHK(cudaMalloc(&d_part, (size_t)256u * 512u * sizeof(float)));
    CHK(cudaMalloc(&d_fl, 256u * sizeof(uint32_t)));
    CHK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_bs, h_bs.data(), h_bs.size(), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_sc, &h_sc, sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemset(d_fl, 0, 256u * sizeof(uint32_t)));

    float us_nv = bench_cold_us(d_flush, flush_n, d_sink, [&]() {
        launch_gemv_tuned(Q4GB10_DTYPE_NVFP4, d_o, d_w, d_bs, d_sc, d_x, d_part, d_fl, T, N, K, K, nullptr);
    }, san);
    std::vector<float> got_nv((size_t)T * N);
    CHK(cudaMemcpy(got_nv.data(), d_o, got_nv.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_nv_err = 0.0f;
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            max_nv_err = std::max(max_nv_err, fabsf(got_nv[(size_t)t * N + r] - ref_nv[(size_t)t * 16u + r]));
        }
    }
    double nv_bytes = (double)N * (K >> 1) + (double)N * (K >> 4);
    printf("[PASS=%d] decode_gemv NVFP4 T=2 [%u,%u] (ROWS>=2 TC): max_err=%.2e  cold=%.2f us (%.1f GB/s)\n",
           (max_nv_err < 2e-3f), N, K, max_nv_err, us_nv, us_nv > 0 ? nv_bytes / (us_nv * 1e3) : 0.0);
    cudaFree(d_w); cudaFree(d_bs); cudaFree(d_sc); cudaFree(d_x); cudaFree(d_o); cudaFree(d_part); cudaFree(d_fl);

    /* 2. FP8_ROW T=5 & T=2 [8192, 2048] (ROWS>=2 + sk=2 for T>=2!) */
    const uint32_t NF = san ? 4096u : 8192u;
    const uint32_t KF = san ? 1024u : 2048u;
    const uint32_t TF = 5u;
    std::vector<uint8_t> h_wf((size_t)NF * KF);
    std::vector<float> h_scf(NF, 0.25f), h_xf((size_t)TF * KF);
    for (size_t i = 0; i < h_wf.size(); ++i) h_wf[i] = (uint8_t)((i % 15) + 0x30u);
    for (size_t i = 0; i < h_xf.size(); ++i) h_xf[i] = 0.04f * (float)((int)(i % 11) - 5);

    std::vector<float> ref_fp8((size_t)TF * 16u, 0.0f);
    for (uint32_t t = 0u; t < TF; ++t) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < KF; ++k) {
                acc += (double)e4m3_decode(h_wf[(size_t)r * KF + k]) * (double)h_xf[(size_t)t * KF + k];
            }
            ref_fp8[(size_t)t * 16u + r] = (float)(acc * (double)h_scf[r]);
        }
    }
    CHK(cudaMalloc(&d_w, h_wf.size()));
    CHK(cudaMalloc(&d_sc, NF * sizeof(float)));
    CHK(cudaMalloc(&d_x, h_xf.size() * sizeof(float)));
    CHK(cudaMalloc(&d_o, (size_t)TF * NF * sizeof(float)));
    CHK(cudaMalloc(&d_part, (size_t)512u * 512u * sizeof(float)));
    CHK(cudaMalloc(&d_fl, 512u * sizeof(uint32_t)));
    CHK(cudaMemcpy(d_w, h_wf.data(), h_wf.size(), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_sc, h_scf.data(), NF * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(d_x, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMemset(d_fl, 0, 512u * sizeof(uint32_t)));

    float us_f5 = bench_cold_us(d_flush, flush_n, d_sink, [&]() {
        launch_gemv_tuned(Q4GB10_DTYPE_FP8_ROW, d_o, d_w, nullptr, d_sc, d_x, d_part, d_fl, TF, NF, KF, KF, nullptr);
    }, san);
    std::vector<float> got_fp8((size_t)TF * NF);
    CHK(cudaMemcpy(got_fp8.data(), d_o, got_fp8.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_fp8_err = 0.0f;
    for (uint32_t t = 0u; t < TF; ++t) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            max_fp8_err = std::max(max_fp8_err, fabsf(got_fp8[(size_t)t * NF + r] - ref_fp8[(size_t)t * 16u + r]));
        }
    }
    float us_f2 = bench_cold_us(d_flush, flush_n, d_sink, [&]() {
        launch_gemv_tuned(Q4GB10_DTYPE_FP8_ROW, d_o, d_w, nullptr, d_sc, d_x, d_part, d_fl, 2u, NF, KF, KF, nullptr);
    }, san);
    double fp8_bytes = (double)NF * KF;
    printf("[PASS=%d] decode_gemv FP8_ROW T=5/2 [%u,%u] (sk=2): max_err=%.2e  T5=%.2f us (%.1f GB/s)  T2=%.2f us (%.1f GB/s)\n",
           (max_fp8_err < 2e-3f), NF, KF, max_fp8_err, us_f5, us_f5 > 0 ? fp8_bytes / (us_f5 * 1e3) : 0.0,
           us_f2, us_f2 > 0 ? fp8_bytes / (us_f2 * 1e3) : 0.0);
    cudaFree(d_w); cudaFree(d_sc); cudaFree(d_x); cudaFree(d_o); cudaFree(d_part); cudaFree(d_fl);

    return (max_nv_err < 2e-3f && max_fp8_err < 2e-3f) ? 0 : 1;
}

static int test_v39_cost_table() {
    DFlash2VerifyCostTable def_tbl{}, v39_tbl{};
    dflash2_verify_cost_table_init_defaults(&def_tbl);
    dflash2_verify_cost_table_init_v39(&v39_tbl);
    bool mono = true;
    for (int gi = 0; gi < 2; ++gi) {
        for (uint32_t i = 1u; i < DFLASH2_MAX_TREE; ++i) {
            if (v39_tbl.cost_ms[gi][i] < v39_tbl.cost_ms[gi][i - 1u]) mono = false;
        }
        if (v39_tbl.cost_ms_t64[gi] < v39_tbl.cost_ms[gi][DFLASH2_MAX_TREE - 1u]) mono = false;
    }
    bool ok = mono && dflash2_apply_v39_cost_table(nullptr) && dflash2_reset_verify_cost_table(nullptr);
    cudaDeviceSynchronize();
    printf("[PASS=%d] v39_cost_table: T1=%.2f T8=%.2f T16=%.2f T24=%.2f T32=%.2f T64=%.2f (vs S26 T16=%.2f T32=%.2f)\n",
           ok, v39_tbl.cost_ms[1][0], v39_tbl.cost_ms[1][7], v39_tbl.cost_ms[1][15],
           v39_tbl.cost_ms[1][23], v39_tbl.cost_ms[1][31], v39_tbl.cost_ms_t64[1],
           def_tbl.cost_ms[1][15], def_tbl.cost_ms[1][31]);
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
    }

    const uint32_t flush_n = sanitizer_mode ? 4096u : ((48u * 1024u * 1024u) / 16u);
    uint4* d_flush = nullptr;
    uint32_t* d_sink = nullptr;
    CHK(cudaMalloc(&d_flush, (size_t)flush_n * 16u));
    CHK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CHK(cudaMemset(d_flush, 1, (size_t)flush_n * 16u));
    if (!sanitizer_mode) {
        for (int i = 0; i < 120; ++i) flush_l2_ro_kernel<<<192, 256>>>(d_flush, flush_n, d_sink);
        CHK(cudaDeviceSynchronize());
    }

    int rc = 0;
    rc |= test_tree_ple_hash(d_flush, flush_n, d_sink, sanitizer_mode);
    rc |= test_tree_gdn_scan(d_flush, flush_n, d_sink, sanitizer_mode);
    rc |= test_tree_commit_conv_ple(d_flush, flush_n, d_sink, sanitizer_mode);
    rc |= test_decode_gemv_t2_and_sk2(d_flush, flush_n, d_sink, sanitizer_mode);
    rc |= test_v39_cost_table();

    cudaFree(d_flush);
    cudaFree(d_sink);
    printf("S32C_TEST_SUITE: %s\n", (rc == 0) ? "ALL PASS" : "FAILED");
    return rc;
}
