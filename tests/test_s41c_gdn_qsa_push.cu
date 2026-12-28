#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#include "qwen4_kernels.h"

namespace qwen4 {
void gdn_s38d_set_fuse_prep_wy_override(int mode);
void gdn_s38d_set_rec_v2_override(int mode);
void gdn_s38d_set_discard_qk_override(int mode);
void gdn_s40c_set_conv_mode_override(int mode);
void ple_s38d_set_fused_v2_override(int mode);
void qsa_s38d_set_mq1_sched_override(int mode);
void qsa_s38d_set_mq2_p2t_override(int mode);
void qsa_s38d_set_mq4_p2t_override(int mode);
void qsa_sparse_mq1_set_f16pv_override(int mode);
void qsa_s39c_set_prep_opt_override(int mode);
void qsa_idx_set_v2_override(int mode);
bool launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
    __half* d_attn_o_f16, const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const uint8_t* k_bscale, const uint8_t* v_bscale, const int32_t* d_sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv, uint32_t D,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    bool q_2term, cudaStream_t stream, const int32_t* page_table);
} // namespace qwen4

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

struct NvmlEnergy {
    void* lib = nullptr;
    void* dev = nullptr;
    typedef int (*init_fn)();
    typedef int (*get_handle_fn)(unsigned int, void**);
    typedef int (*get_energy_fn)(void*, unsigned long long*);
    get_energy_fn fn_energy = nullptr;
    NvmlEnergy() {
        lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib) return;
        auto fn_init = (init_fn)dlsym(lib, "nvmlInit_v2");
        auto fn_h    = (get_handle_fn)dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
        fn_energy    = (get_energy_fn)dlsym(lib, "nvmlDeviceGetTotalEnergyConsumption");
        if (!fn_init || !fn_h || !fn_energy || fn_init() != 0 || fn_h(0, &dev) != 0) {
            fn_energy = nullptr;
        }
    }
    unsigned long long read_mj() const {
        unsigned long long mj = 0;
        if (fn_energy && dev) fn_energy(dev, &mj);
        return mj;
    }
};

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static inline float rand_uniform(uint32_t& s, float lo, float hi) {
    return lo + (hi - lo) * ((xorshift32(s) & 0xFFFFFFu) / 16777216.0f);
}

static inline float ue4m3_decode(uint8_t u) {
    __nv_fp8_storage_t s = u;
    return __half2float(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
}

static void quant_nvfp4_row(const float* src, uint8_t* dst_q, uint8_t* dst_bs, float& dst_sc) {
    float amax = 0.0f;
    for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(src[i]));
    float gs = (amax > 1e-30f) ? (amax / (448.0f * 6.0f)) : 1.0f;
    dst_sc = gs;
    for (int b = 0; b < 16; ++b) {
        float bmax = 0.0f;
        for (int j = 0; j < 16; ++j) bmax = std::max(bmax, std::fabs(src[b * 16 + j]));
        uint8_t bs = 0;
        if (bmax > 0.0f) {
            float r = bmax / (gs * 6.0f);
            bs = (uint8_t)__nv_cvt_float_to_fp8(r, __NV_SATFINITE, __NV_E4M3);
            if (bs == 0) bs = 1;
        }
        dst_bs[b] = bs;
        float eff = ue4m3_decode(bs) * gs;
        float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
        for (int j = 0; j < 16; j += 2) {
            auto q4 = [&](float v) -> uint8_t {
                float x = v * inv;
                uint8_t sign = (x < 0.0f) ? 8u : 0u;
                float ax = std::fabs(x);
                uint8_t mag = 0u;
                if      (ax < 0.25f) mag = 0u;
                else if (ax < 0.75f) mag = 1u;
                else if (ax < 1.25f) mag = 2u;
                else if (ax < 1.75f) mag = 3u;
                else if (ax < 2.50f) mag = 4u;
                else if (ax < 3.50f) mag = 5u;
                else if (ax < 5.00f) mag = 6u;
                else                 mag = 7u;
                return (uint8_t)(sign | mag);
            };
            dst_q[b * 8 + (j >> 1)] = (uint8_t)((q4(src[b * 16 + j + 1]) << 4) | q4(src[b * 16 + j]));
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    int gt_1e2 = 0;
    int n_nan  = 0;
};

static ErrStats compare_f16(const __half* a, const __half* b, size_t n) {
    ErrStats s{};
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float av = __half2float(a[i]), bv = __half2float(b[i]);
        if (!std::isfinite(av) || !std::isfinite(bv)) { s.n_nan++; continue; }
        double d = std::fabs((double)av - (double)bv);
        if (d > s.max_abs) s.max_abs = d;
        if (d > 1e-2) s.gt_1e2++;
        d2 += d * d; r2 += (double)bv * (double)bv;
    }
    s.rel_l2 = (r2 > 0.0) ? std::sqrt(d2 / r2) : 0.0;
    return s;
}

static ErrStats compare_f32(const float* a, const float* b, size_t n) {
    ErrStats s{};
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float av = a[i], bv = b[i];
        if (!std::isfinite(av) || !std::isfinite(bv)) { s.n_nan++; continue; }
        double d = std::fabs((double)av - (double)bv);
        if (d > s.max_abs) s.max_abs = d;
        if (d > 1e-2) s.gt_1e2++;
        d2 += d * d; r2 += (double)bv * (double)bv;
    }
    s.rel_l2 = (r2 > 0.0) ? std::sqrt(d2 / r2) : 0.0;
    return s;
}

/* ============================================================================
 * PART 1: GDN Prefill (conv_wy v3 vs v4, rec v2 vs v3)
 * ============================================================================ */
static void run_gdn_suite(bool parity_only, const NvmlEnergy& nvml) {
    printf("\n==================== S41C GDN PREFILL SUITE ====================\n");
    constexpr uint32_t Hk = 16u, Hv = 32u, Dl = 128u;
    constexpr uint32_t C  = (2u * Hk + Hv) * Dl;
    constexpr uint32_t Vd = Hv * Dl;
    const uint32_t T = parity_only ? 512u : 8192u;
    const uint32_t strip_toks = 256u;
    const uint32_t max_ch = 16u;

    uint32_t seed = 0x41C00001u;
    std::vector<__nv_bfloat16> h_raw((size_t)T * C);
    for (auto& x : h_raw) x = __float2bfloat16(rand_uniform(seed, -0.8f, 0.8f));
    std::vector<float> h_hist(3u * C), h_convw(4u * C), h_ga((size_t)T * Hv), h_gb((size_t)T * Hv), h_negA(Hv), h_dt(Hv), h_st0((size_t)Hv * Dl * Dl);
    for (auto& x : h_hist)  x = rand_uniform(seed, -0.5f, 0.5f);
    for (auto& x : h_convw) x = rand_uniform(seed, -0.4f, 0.4f);
    for (auto& x : h_ga)    x = rand_uniform(seed, -2.0f, 1.0f);
    for (auto& x : h_gb)    x = rand_uniform(seed, -2.0f, 2.0f);
    for (auto& x : h_negA)  x = rand_uniform(seed, -0.35f, -0.02f);
    for (auto& x : h_dt)    x = rand_uniform(seed, -1.0f, 0.5f);
    for (auto& x : h_st0)   x = rand_uniform(seed, -0.1f, 0.1f);

    __nv_bfloat16* d_raw = nullptr;
    float *d_hist = nullptr, *d_convw = nullptr, *d_ga = nullptr, *d_gb = nullptr;
    float *d_negA = nullptr, *d_dt = nullptr, *d_state = nullptr, *d_state_init = nullptr;
    __half *d_qkv_strip = nullptr, *d_out_all = nullptr, *d_W = nullptr, *d_U0 = nullptr, *d_QK_dec = nullptr;
    float *d_gram = nullptr, *d_G = nullptr;

    CUDA_CHECK(cudaMalloc(&d_raw, h_raw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_hist, h_hist.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_convw, h_convw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ga, h_ga.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb, h_gb.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_negA, h_negA.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state, h_st0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state_init, h_st0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv_strip, (size_t)max_ch * 32u * C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_all, (size_t)T * Vd * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gram, (size_t)max_ch * Hk * 2u * 1024u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, (size_t)max_ch * Hv * 32u * 128u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_U0, (size_t)max_ch * Hv * 32u * 128u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_QK_dec, (size_t)max_ch * Hv * 1024u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_G, (size_t)max_ch * Hv * 32u * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_convw, h_convw.data(), h_convw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ga, h_ga.data(), h_ga.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gb, h_gb.data(), h_gb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_negA, h_negA.data(), h_negA.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_state_init, h_st0.data(), h_st0.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    auto run_pipe = [&](int cm, int rm, bool reuse_o) {
        qwen4::gdn_s38d_set_fuse_prep_wy_override(1);
        qwen4::gdn_s40c_set_conv_mode_override(cm);
        qwen4::gdn_s38d_set_rec_v2_override(rm);
        qwen4::gdn_s38d_set_discard_qk_override(0);
        for (uint32_t t0 = 0; t0 < T; t0 += strip_toks) {
            uint32_t st_T  = std::min(strip_toks, T - t0);
            uint32_t st_ch = (st_T + 31u) >> 5;
            qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(
                true, d_qkv_strip, d_raw, nullptr, nullptr, d_hist, d_convw, t0, st_T, Hk, Hv, stream);
            __half* o_dst = reuse_o ? d_out_all : (d_out_all + (uint64_t)t0 * Vd);
            qwen4::launch_gdn_wy_tc_f16(
                o_dst, d_state, d_qkv_strip,
                d_ga + (uint64_t)t0 * Hv, d_gb + (uint64_t)t0 * Hv,
                d_negA, d_dt, d_gram, d_W, d_U0, d_QK_dec, d_G,
                st_ch, st_T, Hk, Hv, true, stream);
        }
    };

    /* Reference: v3.18.0 default (c3, r1) */
    CUDA_CHECK(cudaMemcpyAsync(d_state, d_state_init, h_st0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    run_pipe(3, 1, false);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__half> h_ref_o((size_t)T * Vd), h_cur_o((size_t)T * Vd);
    std::vector<float>  h_ref_s(h_st0.size()), h_cur_s(h_st0.size());
    CUDA_CHECK(cudaMemcpy(h_ref_o.data(), d_out_all, h_ref_o.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_s.data(), d_state, h_ref_s.size() * sizeof(float), cudaMemcpyDeviceToHost));

    struct Cfg { const char* name; int cm; int rm; };
    std::vector<Cfg> cfgs = {
        {"v318_c3_r1", 3, 1},
        {"s41c_c4_r1", 4, 1},
        {"s41c_c3_r2", 3, 2},
        {"s41c_c4_r2", 4, 2},
    };
    for (const auto& cfg : cfgs) {
        CUDA_CHECK(cudaMemcpyAsync(d_state, d_state_init, h_st0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_out_all, 0, h_cur_o.size() * sizeof(__half), stream));
        run_pipe(cfg.cm, cfg.rm, false);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_cur_o.data(), d_out_all, h_cur_o.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cur_s.data(), d_state, h_cur_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
        auto eo = compare_f16(h_cur_o.data(), h_ref_o.data(), h_cur_o.size());
        auto es = compare_f32(h_cur_s.data(), h_ref_s.data(), h_cur_s.size());
        printf("  [PARITY] %-12s | out max=%.2e nan=%d | state max=%.2e nan=%d\n",
               cfg.name, eo.max_abs, eo.n_nan, es.max_abs, es.n_nan);
        if (eo.max_abs > 0.0 || es.max_abs > 0.0 || eo.n_nan || es.n_nan) {
            fprintf(stderr, "GDN BIT-EXACT PARITY FAIL on %s!\n", cfg.name);
            std::exit(1);
        }
    }

    /* Edge-T parity sweep (1, 31, 32, 33, 63, 127, 255, 257) x vht={0,1} */
    const uint32_t edge_Ts[] = {1u, 31u, 32u, 33u, 63u, 127u, 255u, 257u};
    double w_o = 0.0, w_s = 0.0;
    for (uint32_t eT : edge_Ts) {
        if (eT > T) continue;
        for (int vht = 0; vht <= 1; ++vht) {
            uint32_t st_ch = (eT + 31u) >> 5;
            CUDA_CHECK(cudaMemcpyAsync(d_state, d_state_init, h_st0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            qwen4::gdn_s38d_set_fuse_prep_wy_override(1);
            qwen4::gdn_s40c_set_conv_mode_override(3);
            qwen4::gdn_s38d_set_rec_v2_override(1);
            qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(true, d_qkv_strip, d_raw, nullptr, nullptr, d_hist, d_convw, 0u, eT, Hk, Hv, stream);
            qwen4::launch_gdn_wy_tc_f16(d_out_all, d_state, d_qkv_strip, d_ga, d_gb, d_negA, d_dt, d_gram, d_W, d_U0, d_QK_dec, d_G, st_ch, eT, Hk, Hv, vht != 0, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__half> ro((size_t)eT * Vd), co((size_t)eT * Vd);
            std::vector<float> rs(h_st0.size()), cs(h_st0.size());
            CUDA_CHECK(cudaMemcpy(ro.data(), d_out_all, ro.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(rs.data(), d_state, rs.size() * sizeof(float), cudaMemcpyDeviceToHost));

            CUDA_CHECK(cudaMemcpyAsync(d_state, d_state_init, h_st0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            qwen4::gdn_s40c_set_conv_mode_override(4);
            qwen4::gdn_s38d_set_rec_v2_override(2);
            qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(true, d_qkv_strip, d_raw, nullptr, nullptr, d_hist, d_convw, 0u, eT, Hk, Hv, stream);
            qwen4::launch_gdn_wy_tc_f16(d_out_all, d_state, d_qkv_strip, d_ga, d_gb, d_negA, d_dt, d_gram, d_W, d_U0, d_QK_dec, d_G, st_ch, eT, Hk, Hv, vht != 0, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(co.data(), d_out_all, co.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cs.data(), d_state, cs.size() * sizeof(float), cudaMemcpyDeviceToHost));
            auto eo = compare_f16(co.data(), ro.data(), ro.size());
            auto es = compare_f32(cs.data(), rs.data(), rs.size());
            w_o = std::max(w_o, eo.max_abs);
            w_s = std::max(w_s, es.max_abs);
            if (eo.max_abs > 0.0 || es.max_abs > 0.0 || eo.n_nan || es.n_nan) {
                fprintf(stderr, "GDN EDGE FAIL T=%u vht=%d out=%.2e st=%.2e\n", eT, vht, eo.max_abs, es.max_abs);
                std::exit(1);
            }
        }
    }
    printf("  [EDGE PARITY 1..257 x vht={0,1} c4_r2 vs c3_r1] PASS | worst out=%.2e state=%.2e\n", w_o, w_s);

    if (!parity_only) {
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        printf("\n  --- 3x Interleaved A/B GDN Prefill (T=8192, 120x=32K, 140 iters/rep, 30 warmup) ---\n");
        for (int w = 0; w < 30; ++w) run_pipe(3, 1, true);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<double> sum_ms(cfgs.size(), 0.0), sum_j(cfgs.size(), 0.0);
        for (int rep = 0; rep < 3; ++rep) {
            for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                for (int w = 0; w < 6; ++w) run_pipe(cfgs[ci].cm, cfgs[ci].rm, true);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const int iters = 140;
                unsigned long long mj0 = nvml.read_mj();
                CUDA_CHECK(cudaEventRecord(e0, stream));
                for (int i = 0; i < iters; ++i) run_pipe(cfgs[ci].cm, cfgs[ci].rm, true);
                CUDA_CHECK(cudaEventRecord(e1, stream));
                CUDA_CHECK(cudaEventSynchronize(e1));
                unsigned long long mj1 = nvml.read_mj();
                float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                double ms32 = (ms / iters) * 120.0;
                double j32  = ((double)(mj1 - mj0) / 1000.0 / iters) * 120.0;
                sum_ms[ci] += ms32; sum_j[ci] += j32;
                printf("    rep%d %-12s : %6.2f ms/32K | %5.2f J/32K\n", rep, cfgs[ci].name, ms32, j32);
            }
        }
        double base_ms = sum_ms[0] / 3.0, base_j = sum_j[0] / 3.0;
        for (size_t ci = 0; ci < cfgs.size(); ++ci) {
            double m = sum_ms[ci] / 3.0, j = sum_j[ci] / 3.0;
            printf("  MEAN %-12s : %6.2f ms/32K (%+6.2f ms) | %5.2f J (%+5.2f J)\n",
                   cfgs[ci].name, m, m - base_ms, j, j - base_j);
        }
        CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    }

    qwen4::gdn_s40c_set_conv_mode_override(-1);
    qwen4::gdn_s38d_set_rec_v2_override(-1);
    qwen4::gdn_s38d_set_fuse_prep_wy_override(-1);
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_raw)); CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_convw));
    CUDA_CHECK(cudaFree(d_ga)); CUDA_CHECK(cudaFree(d_gb)); CUDA_CHECK(cudaFree(d_negA)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_state)); CUDA_CHECK(cudaFree(d_state_init)); CUDA_CHECK(cudaFree(d_qkv_strip));
    CUDA_CHECK(cudaFree(d_out_all)); CUDA_CHECK(cudaFree(d_gram)); CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_U0)); CUDA_CHECK(cudaFree(d_QK_dec)); CUDA_CHECK(cudaFree(d_G));
}

/* ============================================================================
 * PART 2: PLE Gate+Conv (v1 vs v2 2-barrier / 96-CTA / evict-R)
 * ============================================================================ */
static void run_ple_suite(bool parity_only, const NvmlEnergy& nvml) {
    printf("\n==================== S41C PLE GATE+CONV SUITE ====================\n");
    constexpr uint32_t E = 2048u, hc = 4u;
    const uint32_t T = parity_only ? 512u : 8192u;
    uint32_t seed = 0x41C10001u;

    std::vector<float> h_R0((size_t)T * hc * E), h_key((size_t)T * hc * E), h_val((size_t)T * E);
    std::vector<float> h_hist(9u * hc * E), h_gk(hc * E), h_gq(hc * E), h_gc(hc * E), h_w(4u * hc * E);
    for (auto& x : h_R0)   x = rand_uniform(seed, -1.0f, 1.0f);
    for (auto& x : h_key)  x = rand_uniform(seed, -1.0f, 1.0f);
    for (auto& x : h_val)  x = rand_uniform(seed, -1.0f, 1.0f);
    for (auto& x : h_hist) x = rand_uniform(seed, -0.5f, 0.5f);
    for (auto& x : h_gk)   x = rand_uniform(seed, 0.5f, 1.5f);
    for (auto& x : h_gq)   x = rand_uniform(seed, 0.5f, 1.5f);
    for (auto& x : h_gc)   x = rand_uniform(seed, 0.5f, 1.5f);
    for (auto& x : h_w)    x = rand_uniform(seed, -0.3f, 0.3f);

    float *d_R0 = nullptr, *d_R = nullptr, *d_hist0 = nullptr, *d_hist = nullptr, *d_scr = nullptr;
    float *d_key = nullptr, *d_val = nullptr, *d_gk = nullptr, *d_gq = nullptr, *d_gc = nullptr, *d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_R0, h_R0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_R, h_R0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hist0, h_hist.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hist, h_hist.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scr, 4096u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_key, h_key.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gk, h_gk.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gq, h_gq.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gc, h_gc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_R0, h_R0.data(), h_R0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist0, h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gk, h_gk.data(), h_gk.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gq, h_gq.data(), h_gq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gc, h_gc.data(), h_gc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    auto run_ple = [&](int pmode) {
        qwen4::ple_s38d_set_fused_v2_override(pmode);
        qwen4::launch_ple_gate_conv_fused_prefill(
            d_R, d_hist, d_scr, d_key, d_val, d_gk, d_gq, d_gc, d_w,
            E, hc, T, 4u, 3u, 1e-6f, stream);
    };

    CUDA_CHECK(cudaMemcpyAsync(d_R, d_R0, h_R0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_hist, d_hist0, h_hist.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    run_ple(0);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> h_ref_R(h_R0.size()), h_cur_R(h_R0.size()), h_ref_H(h_hist.size()), h_cur_H(h_hist.size());
    CUDA_CHECK(cudaMemcpy(h_ref_R.data(), d_R, h_ref_R.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_H.data(), d_hist, h_ref_H.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const int pmodes[] = {0, 1};
    const char* pnames[] = {"v1_128cta", "v1_96cta"};
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    for (int idx = 0; idx < 2; ++idx) {
        CUDA_CHECK(cudaMemcpyAsync(d_R, d_R0, h_R0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_hist, d_hist0, h_hist.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        run_ple(pmodes[idx]);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_cur_R.data(), d_R, h_cur_R.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cur_H.data(), d_hist, h_cur_H.size() * sizeof(float), cudaMemcpyDeviceToHost));
        auto er = compare_f32(h_cur_R.data(), h_ref_R.data(), h_cur_R.size());
        auto eh = compare_f32(h_cur_H.data(), h_ref_H.data(), h_cur_H.size());
        if (er.rel_l2 > 1e-6 || eh.rel_l2 > 1e-6 || er.n_nan || eh.n_nan) {
            fprintf(stderr, "PLE PARITY FAIL %s: R rel=%.2e H rel=%.2e\n", pnames[idx], er.rel_l2, eh.rel_l2);
            std::exit(1);
        }
        if (parity_only) {
            printf("  [PARITY] %-14s | R rel=%.2e max=%.2e | H rel=%.2e\n", pnames[idx], er.rel_l2, er.max_abs, eh.rel_l2);
            continue;
        }
        for (int w = 0; w < 4; ++w) run_ple(pmodes[idx]);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int iters = 40;
        unsigned long long mj0 = nvml.read_mj();
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) run_ple(pmodes[idx]);
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        unsigned long long mj1 = nvml.read_mj();
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        printf("  %-14s | %6.3f ms/8K | %6.2f ms/32K (4x) | %5.2f J | R rel=%.2e max=%.2e\n",
               pnames[idx], ms / iters, (ms / iters) * 4.0, ((double)(mj1 - mj0) / 1000.0 / iters) * 4.0, er.rel_l2, er.max_abs);
    }

    qwen4::ple_s38d_set_fused_v2_override(-1);
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_R0)); CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_hist0)); CUDA_CHECK(cudaFree(d_hist));
    CUDA_CHECK(cudaFree(d_scr)); CUDA_CHECK(cudaFree(d_key)); CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_gk)); CUDA_CHECK(cudaFree(d_gq)); CUDA_CHECK(cudaFree(d_gc)); CUDA_CHECK(cudaFree(d_w));
}

/* ============================================================================
 * PART 3: QSA Sparse Attention Parity + 2K..256K Scaling Benchmark
 * ============================================================================ */
static void run_qsa_parity_case(
    const char* tag, uint32_t pos0, uint32_t t_off, uint32_t T_sparse, bool paged, float overlap_frac)
{
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, k_blocks = 512u;
    const uint32_t max_pos = pos0 + t_off + T_sparse;
    const uint32_t n_pages = (max_pos + 16u) >> 4;
    const uint32_t kv_slots = n_pages * 16u * Hkv;
    const uint32_t T_tot = t_off + T_sparse;

    uint32_t seed = 0x41C20001u ^ (pos0 * 131u + T_sparse * 17u);
    std::vector<int32_t> h_pt(n_pages);
    for (uint32_t i = 0; i < n_pages; ++i) h_pt[i] = (int32_t)i;
    if (paged) {
        for (uint32_t i = n_pages - 1; i > 0; --i) std::swap(h_pt[i], h_pt[xorshift32(seed) % (i + 1u)]);
    }

    std::vector<__half> h_q((size_t)T_tot * H * D), h_gate((size_t)T_tot * H * D);
    for (size_t i = 0; i < h_q.size(); ++i) {
        h_q[i]    = __float2half_rn(rand_uniform(seed, -0.35f, 0.35f));
        h_gate[i] = __float2half_rn(rand_uniform(seed, -1.5f, 1.5f));
    }
    std::vector<uint8_t> h_kc((size_t)kv_slots * 128u), h_vc((size_t)kv_slots * 128u);
    std::vector<uint8_t> h_kbs((size_t)kv_slots * 16u), h_vbs((size_t)kv_slots * 16u);
    std::vector<float>   h_ksc(kv_slots), h_vsc(kv_slots);
    std::vector<float>   tmp(D);
    for (uint32_t s = 0; s < kv_slots; ++s) {
        const uint32_t p_tok = s / Hkv;
        bool sink = ((p_tok >> 4) == (uint32_t)h_pt[0] && (p_tok & 15u) < 4u);
        float amp = sink ? 2.5f : 0.6f;
        for (uint32_t d = 0; d < D; ++d) tmp[d] = rand_uniform(seed, -amp, amp);
        quant_nvfp4_row(tmp.data(), &h_kc[(size_t)s * 128u], &h_kbs[(size_t)s * 16u], h_ksc[s]);
        for (uint32_t d = 0; d < D; ++d) tmp[d] = rand_uniform(seed, -amp, amp);
        quant_nvfp4_row(tmp.data(), &h_vc[(size_t)s * 128u], &h_vbs[(size_t)s * 16u], h_vsc[s]);
    }

    std::vector<int32_t> h_sel((size_t)T_tot * k_blocks, 0);
    for (uint32_t t = t_off; t < T_tot; ++t) {
        uint32_t max_blk = (pos0 + t + 1u) >> 2;
        std::vector<int32_t> cur;
        cur.reserve(k_blocks);
        std::vector<uint8_t> used(max_blk, 0);
        cur.push_back(0); used[0] = 1;
        if (t > t_off && overlap_frac > 0.0f) {
            uint32_t n_keep = std::min(k_blocks, (uint32_t)(k_blocks * overlap_frac));
            for (uint32_t i = 0; i < k_blocks && cur.size() < n_keep; ++i) {
                uint32_t b = (uint32_t)h_sel[(size_t)(t - 1u) * k_blocks + i];
                if (b < max_blk && !used[b]) { cur.push_back((int32_t)b); used[b] = 1; }
            }
        }
        while (cur.size() < k_blocks) {
            uint32_t b = xorshift32(seed) % max_blk;
            if (!used[b]) { cur.push_back((int32_t)b); used[b] = 1; }
        }
        std::sort(cur.begin(), cur.end());
        memcpy(&h_sel[(size_t)t * k_blocks], cur.data(), k_blocks * sizeof(int32_t));
    }

    __half *d_o1 = nullptr, *d_o2 = nullptr, *d_q = nullptr, *d_gate = nullptr;
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
    float *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_sel = nullptr, *d_pt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_o1, h_q.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_o2, h_q.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size()));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size()));
    CUDA_CHECK(cudaMalloc(&d_ksc, h_ksc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vsc, h_vsc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kbs, h_kbs.size()));
    CUDA_CHECK(cudaMalloc(&d_vbs, h_vbs.size()));
    CUDA_CHECK(cudaMalloc(&d_sel, h_sel.size() * sizeof(int32_t)));
    if (paged) CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vsc, h_vsc.data(), h_vsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vbs, h_vbs.data(), h_vbs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (paged) CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    /* Ref: MQ1-P2T directly (exact 2-term FP8 P reference for ALL pos>=2048!) */
    qwen4::qsa_sparse_mq1_set_f16pv_override(2);
    qwen4::qsa_s38d_set_mq1_sched_override(3);
    qwen4::qsa_s38d_set_mq2_p2t_override(0);
    qwen4::qsa_s38d_set_mq4_p2t_override(0);
    CUDA_CHECK(cudaMemsetAsync(d_o1, 0, h_q.size() * sizeof(__half), stream));
    bool ok1 = qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
        d_o1, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
        d_sel, k_blocks, H, Hkv, D, pos0, t_off, T_sparse, true, stream, d_pt);

    /* Cand: S41C Default (override=-1 -> mode=5: MQ2-P2T v2, pos>=2048, paired<=40K, headmaj+L2::256B>40K!) */
    qwen4::qsa_s38d_set_mq2_p2t_override(-1);
    CUDA_CHECK(cudaMemsetAsync(d_o2, 0, h_q.size() * sizeof(__half), stream));
    bool ok2 = qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
        d_o2, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
        d_sel, k_blocks, H, Hkv, D, pos0, t_off, T_sparse, true, stream, d_pt);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!ok1 || !ok2) { fprintf(stderr, "QSA launch fail ok1=%d ok2=%d\n", ok1, ok2); std::exit(1); }

    std::vector<__half> h_o1(h_q.size()), h_o2(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_o1.data(), d_o1, h_o1.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o2.data(), d_o2, h_o2.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    const size_t off_e = (size_t)t_off * H * D;
    const size_t n_e   = (size_t)T_sparse * H * D;
    auto e12 = compare_f16(h_o2.data() + off_e, h_o1.data() + off_e, n_e);
    printf("  %-26s | MQ2v2 vs MQ1-P2T: rel_l2=%.2e max=%.2e >1e-2:%d nan=%d\n",
           tag, e12.rel_l2, e12.max_abs, e12.gt_1e2, e12.n_nan);
    if (e12.n_nan > 0 || (e12.rel_l2 > 1e-4 && e12.max_abs > 1e-4)) {
        fprintf(stderr, "QSA PARITY FAIL on %s: rel_l2=%.2e max=%.2e nan=%d\n", tag, e12.rel_l2, e12.max_abs, e12.n_nan);
        std::exit(1);
    }

    qwen4::qsa_s38d_set_mq2_p2t_override(-1);
    qwen4::qsa_s38d_set_mq1_sched_override(-1);
    qwen4::qsa_sparse_mq1_set_f16pv_override(-1);
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_o1)); CUDA_CHECK(cudaFree(d_o2));
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
    CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
    CUDA_CHECK(cudaFree(d_sel));
    if (d_pt) CUDA_CHECK(cudaFree(d_pt));
}

static void run_qsa_scaling_bench(const NvmlEnergy& nvml) {
    printf("\n==================== S41C QSA SCALING BENCHMARK (2K..256K) ====================\n");
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, k_blocks = 512u;
    constexpr uint32_t MAX_KV = 262144u; /* Full 256K NVFP4 KV (~160 MB)! */
    constexpr uint32_t T_MAX  = 8192u;
    const uint32_t n_pages  = (MAX_KV + 15u) >> 4;
    const uint32_t kv_slots = n_pages * 16u * Hkv;

    uint32_t seed = 0x41C30001u;
    std::vector<int32_t> h_pt(n_pages);
    for (uint32_t i = 0; i < n_pages; ++i) h_pt[i] = (int32_t)i;
    for (uint32_t i = n_pages - 1; i > 0; --i) std::swap(h_pt[i], h_pt[xorshift32(seed) % (i + 1u)]);

    __half *d_out = nullptr, *d_q = nullptr, *d_gate = nullptr;
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
    float *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_sel = nullptr, *d_pt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_out, (size_t)T_MAX * H * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)T_MAX * H * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gate, (size_t)T_MAX * H * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_kc, (size_t)kv_slots * 128u));
    CUDA_CHECK(cudaMalloc(&d_vc, (size_t)kv_slots * 128u));
    CUDA_CHECK(cudaMalloc(&d_ksc, (size_t)kv_slots * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vsc, (size_t)kv_slots * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kbs, (size_t)kv_slots * 16u));
    CUDA_CHECK(cudaMalloc(&d_vbs, (size_t)kv_slots * 16u));
    CUDA_CHECK(cudaMalloc(&d_sel, (size_t)T_MAX * k_blocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(d_kc, 0x35, (size_t)kv_slots * 128u));
    CUDA_CHECK(cudaMemset(d_vc, 0x24, (size_t)kv_slots * 128u));
    CUDA_CHECK(cudaMemset(d_kbs, 0x38, (size_t)kv_slots * 16u));
    CUDA_CHECK(cudaMemset(d_vbs, 0x38, (size_t)kv_slots * 16u));
    std::vector<float> ones(kv_slots, 0.01f);
    CUDA_CHECK(cudaMemcpy(d_ksc, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vsc, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_q, 0x38, (size_t)T_MAX * H * D * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_gate, 0x3C, (size_t)T_MAX * H * D * sizeof(__half)));

    cudaStream_t stream;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    struct BenchCtx { const char* name; uint32_t pos0; uint32_t t_off; uint32_t T; float ov; };
    std::vector<BenchCtx> ctxs = {
        {"ch0_2K_to_8K",      0u, 2048u, 6144u, 0.89f},
        {"ch1_8K_to_16K",  8192u,    0u, 8192u, 0.85f},
        {"ch2_16K_to_24K",16384u,    0u, 8192u, 0.82f},
        {"ch3_24K_to_32K",24576u,    0u, 8191u, 0.80f},
        {"ch7_56K_to_64K",57344u,    0u, 8192u, 0.72f},
        {"ch15_120_128K",122880u,    0u, 8192u, 0.65f},
        {"ch31_248_256K",253952u,    0u, 8192u, 0.58f},
    };

    std::vector<int32_t> h_sel((size_t)T_MAX * k_blocks, 0);
    for (const auto& c : ctxs) {
        for (uint32_t tl = 0; tl < c.T; ++tl) {
            uint32_t t = c.t_off + tl;
            uint32_t max_blk = (c.pos0 + t + 1u) >> 2;
            uint32_t n_keep  = (uint32_t)(k_blocks * c.ov);
            if (tl == 0) {
                for (uint32_t i = 0; i < k_blocks; ++i)
                    h_sel[(size_t)t * k_blocks + i] = (int32_t)((uint64_t)i * max_blk / k_blocks);
            } else {
                const int32_t* prev = &h_sel[(size_t)(t - 1u) * k_blocks];
                int32_t* cur = &h_sel[(size_t)t * k_blocks];
                uint32_t drop_stride = std::max(1u, k_blocks / std::max(1u, k_blocks - n_keep));
                for (uint32_t i = 0; i < k_blocks; ++i) {
                    if (i == 0) cur[i] = 0;
                    else if ((i % drop_stride) == (tl % drop_stride)) {
                        int32_t lo = prev[i - 1] + 1;
                        int32_t hi = (i + 1u < k_blocks) ? (prev[i + 1] - 1) : (int32_t)(max_blk - 1u);
                        cur[i] = (hi > lo) ? (lo + (int32_t)(xorshift32(seed) % (uint32_t)(hi - lo + 1))) : prev[i];
                    } else cur[i] = prev[i];
                }
                std::sort(cur, cur + k_blocks);
                for (uint32_t i = 1; i < k_blocks; ++i)
                    if (cur[i] <= cur[i - 1]) cur[i] = std::min((int32_t)(max_blk - 1u), cur[i - 1] + 1);
            }
        }
        CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), (size_t)(c.t_off + c.T) * k_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));

        auto bench_mode = [&](const char* mname, int mq2_m) {
            qwen4::qsa_sparse_mq1_set_f16pv_override(2);
            qwen4::qsa_s38d_set_mq1_sched_override(3);
            qwen4::qsa_s38d_set_mq2_p2t_override(mq2_m);
            qwen4::qsa_s38d_set_mq4_p2t_override(0);
            for (int w = 0; w < 3; ++w) {
                qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_out, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
                    d_sel, k_blocks, H, Hkv, D, c.pos0, c.t_off, c.T, true, stream, d_pt);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int iters = (c.pos0 >= 122880u) ? 24 : 40;
            unsigned long long mj0 = nvml.read_mj();
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) {
                qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_out, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
                    d_sel, k_blocks, H, Hkv, D, c.pos0, c.t_off, c.T, true, stream, d_pt);
            }
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            unsigned long long mj1 = nvml.read_mj();
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            printf("  %-15s | %-15s | %6.3f ms/call | %6.2f ms (10L) | %5.2f J (10L)\n",
                   c.name, mname, ms / iters, (ms / iters) * 10.0, ((double)(mj1 - mj0) / 1000.0 / iters) * 10.0);
        };

        if (c.pos0 == 0u) {
            bench_mode("v318_MQ4+MQ2v1", 2);
            bench_mode("s41c_MQ2v2_def", 5);
        } else if (c.pos0 < 40960u) {
            bench_mode("v318_MQ2v1_p",   2);
            bench_mode("s41c_MQ2v2_def", 5);
            bench_mode("s41c_MQ2v2_h",   3);
        } else {
            bench_mode("v318_MQ1_sch3",  0);
            bench_mode("v318_MQ2v1_h",   1);
            bench_mode("s41c_MQ2v2_def", 5);
        }
    }

    qwen4::qsa_s38d_set_mq2_p2t_override(-1);
    qwen4::qsa_s38d_set_mq1_sched_override(-1);
    qwen4::qsa_sparse_mq1_set_f16pv_override(-1);
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
    CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
    CUDA_CHECK(cudaFree(d_sel)); CUDA_CHECK(cudaFree(d_pt));
}

/* ============================================================================
 * PART 4: QSA Indexer + Prep Parity & Benchmark
 * ============================================================================ */
static void run_qsa_idx_prep_suite(bool parity_only, const NvmlEnergy& nvml) {
    printf("\n==================== S41C QSA IDX + PREP SUITE ====================\n");
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u;
    const uint32_t T = parity_only ? 256u : 8192u;
    constexpr uint32_t MAX_BLK = 16384u;
    uint32_t seed = 0x41C40001u;

    /* 1. Indexer tiled16_v2 vs tiled16_v3 (SoA + BUF_CAP=1024/1536/2048) parity (contig + paged!) + bench */
    float *d_iq = nullptr, *d_bks = nullptr;
    uint8_t* d_bk = nullptr;
    int32_t *d_sel_ref = nullptr, *d_sel = nullptr, *d_pt_idx = nullptr;
    uint32_t* d_sp = nullptr;
    void* d_scr = nullptr;
    const uint64_t scr_bytes = 64ull * 1024ull * 1024ull;
    const uint32_t n_idx_pages = MAX_BLK >> 2;
    CUDA_CHECK(cudaMalloc(&d_iq, (size_t)T * Hi * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bk, (size_t)MAX_BLK * Di));
    CUDA_CHECK(cudaMalloc(&d_bks, (size_t)MAX_BLK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel_ref, (size_t)T * 512u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sel, (size_t)T * 512u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sp, (size_t)T * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_scr, scr_bytes));
    CUDA_CHECK(cudaMalloc(&d_pt_idx, n_idx_pages * sizeof(int32_t)));

    std::vector<int32_t> h_pt_idx(n_idx_pages);
    for (uint32_t i = 0; i < n_idx_pages; ++i) h_pt_idx[i] = (int32_t)i;
    for (uint32_t i = n_idx_pages - 1; i > 0; --i) std::swap(h_pt_idx[i], h_pt_idx[xorshift32(seed) % (i + 1u)]);
    std::vector<float> h_iq((size_t)T * Hi * Di);
    for (auto& x : h_iq) x = rand_uniform(seed, -0.5f, 0.5f);
    std::vector<uint8_t> h_bk((size_t)MAX_BLK * Di);
    for (auto& x : h_bk) x = (uint8_t)__nv_cvt_float_to_fp8(rand_uniform(seed, -1.5f, 1.5f), __NV_SATFINITE, __NV_E4M3);
    std::vector<float> h_bks(MAX_BLK, 0.02f);
    CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bk, h_bk.data(), h_bk.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pt_idx, h_pt_idx.data(), h_pt_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    std::vector<int32_t> h_sref((size_t)T * 512u), h_scur((size_t)T * 512u);
    for (int paged = 0; paged <= 1; ++paged) {
        const int32_t* pt_arg = paged ? d_pt_idx : nullptr;
        qwen4::qsa_idx_set_v2_override(1);
        qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel_ref, d_sp, d_iq, d_bk, d_bks, d_scr, scr_bytes, T, 24576u, stream, pt_arg);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_sref.data(), d_sel_ref, h_sref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int mode : {1, 9}) {
            qwen4::qsa_idx_set_v2_override(mode);
            CUDA_CHECK(cudaMemsetAsync(d_sel, 0, h_scur.size() * sizeof(int32_t), stream));
            qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel, d_sp, d_iq, d_bk, d_bks, d_scr, scr_bytes, T, 24576u, stream, pt_arg);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(h_scur.data(), d_sel, h_scur.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            size_t diff = 0;
            for (size_t i = 0; i < h_sref.size(); ++i) if (h_sref[i] != h_scur[i]) diff++;
            if (diff > 0) { fprintf(stderr, "IDX PARITY FAIL paged=%d mode=%d diff=%zu\n", paged, mode, diff); std::exit(1); }
            printf("  [IDX PARITY paged=%d mode=%2d] PASS (0/%zu mismatches)\n", paged, mode, h_sref.size());
        }
    }

    if (!parity_only) {
        for (int mode : {1, 9}) {
            qwen4::qsa_idx_set_v2_override(mode);
            uint32_t pos_list[5] = {0u, 8192u, 16384u, 24576u, 57344u};
            double sum32k_ms = 0.0, sum32k_j = 0.0;
            printf("  [tiled16 mode=%2d]", mode);
            for (int p = 0; p < 5; ++p) {
                for (int w = 0; w < 3; ++w)
                    qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel, d_sp, d_iq, d_bk, d_bks, d_scr, scr_bytes, T, pos_list[p], stream, d_pt_idx);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const int iters = 32;
                unsigned long long mj0 = nvml.read_mj();
                CUDA_CHECK(cudaEventRecord(e0, stream));
                for (int i = 0; i < iters; ++i)
                    qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel, d_sp, d_iq, d_bk, d_bks, d_scr, scr_bytes, T, pos_list[p], stream, d_pt_idx);
                CUDA_CHECK(cudaEventRecord(e1, stream));
                CUDA_CHECK(cudaEventSynchronize(e1));
                unsigned long long mj1 = nvml.read_mj();
                float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                double avg = ms / iters;
                double avg_j = (double)(mj1 - mj0) / 1000.0 / iters;
                if (p < 4) { sum32k_ms += avg * 10.0; sum32k_j += avg_j * 10.0; }
                printf(" | p%u=%.3fms", pos_list[p] / 1024u, avg);
            }
            printf(" || 32K(40x)=%.2f ms | %.2f J\n", sum32k_ms, sum32k_j);
        }
    }
    qwen4::qsa_idx_set_v2_override(-1);
    CUDA_CHECK(cudaFree(d_iq)); CUDA_CHECK(cudaFree(d_bk)); CUDA_CHECK(cudaFree(d_bks));
    CUDA_CHECK(cudaFree(d_sel_ref)); CUDA_CHECK(cudaFree(d_sel)); CUDA_CHECK(cudaFree(d_sp));
    CUDA_CHECK(cudaFree(d_scr)); CUDA_CHECK(cudaFree(d_pt_idx));

    /* 2. qsa_attn_prep_prefill_f16 parity + bench */
    __half *d_q = nullptr, *d_gate = nullptr;
    __nv_bfloat16* d_qg_raw = nullptr;
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
    float *d_ksc = nullptr, *d_vsc = nullptr, *d_iqn = nullptr, *d_ikc = nullptr;
    float *d_kp = nullptr, *d_vp = nullptr, *d_iqk = nullptr, *d_gq = nullptr, *d_gk = nullptr, *d_giq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)T * H * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gate, (size_t)T * H * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_qg_raw, (size_t)T * H * 2u * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_kc, (size_t)T * Hkv * 128u));
    CUDA_CHECK(cudaMalloc(&d_vc, (size_t)T * Hkv * 128u));
    CUDA_CHECK(cudaMalloc(&d_kbs, (size_t)T * Hkv * 16u));
    CUDA_CHECK(cudaMalloc(&d_vbs, (size_t)T * Hkv * 16u));
    CUDA_CHECK(cudaMalloc(&d_ksc, (size_t)T * Hkv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vsc, (size_t)T * Hkv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iqn, (size_t)T * Hi * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ikc, (size_t)T * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kp, (size_t)T * Hkv * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vp, (size_t)T * Hkv * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iqk, (size_t)T * (Hi + 1u) * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gq, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gk, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_giq, Di * sizeof(float)));

    std::vector<__nv_bfloat16> h_qg((size_t)T * H * 2u * D);
    for (auto& x : h_qg) x = __float2bfloat16(rand_uniform(seed, -1.0f, 1.0f));
    std::vector<float> h_kp((size_t)T * Hkv * D), h_vp((size_t)T * Hkv * D), h_iqk((size_t)T * (Hi + 1u) * Di);
    for (auto& x : h_kp)  x = rand_uniform(seed, -1.0f, 1.0f);
    for (auto& x : h_vp)  x = rand_uniform(seed, -1.0f, 1.0f);
    for (auto& x : h_iqk) x = rand_uniform(seed, -1.0f, 1.0f);
    std::vector<float> ones_d(D, 1.0f);
    CUDA_CHECK(cudaMemcpy(d_qg_raw, h_qg.data(), h_qg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kp, h_kp.data(), h_kp.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vp, h_vp.data(), h_vp.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iqk, h_iqk.data(), h_iqk.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gq, ones_d.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gk, ones_d.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_giq, ones_d.data(), Di * sizeof(float), cudaMemcpyHostToDevice));

    qwen4::RopeArgs rp{};
    rp.nrot = 64u;
    for (uint32_t i = 0; i < 32u; ++i) rp.freq[i] = 1.0f / std::pow(1000000.0f, (float)(2u * i) / 64.0f);

    /* Ref: mode=1 (v1 W8) */
    qwen4::qsa_s39c_set_prep_opt_override(1);
    qwen4::launch_qsa_attn_prep_prefill_f16(
        false, true, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_iqn, d_ikc,
        d_qg_raw, nullptr, nullptr, d_kp, d_vp, d_iqk, d_gq, d_gk, d_giq,
        H, Hkv, D, Hi, Di, 0u, T, 1e-6f, rp, 0.0625f, T - 1u, stream, nullptr, true, d_kbs, d_vbs);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__half> r_q((size_t)T * H * D), c_q((size_t)T * H * D);
    std::vector<uint8_t> r_kc((size_t)T * Hkv * 128u), c_kc((size_t)T * Hkv * 128u);
    std::vector<uint8_t> r_vc((size_t)T * Hkv * 128u), c_vc((size_t)T * Hkv * 128u);
    std::vector<float> r_iqn((size_t)T * Hi * Di), c_iqn((size_t)T * Hi * Di);
    CUDA_CHECK(cudaMemcpy(r_q.data(), d_q, r_q.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_kc.data(), d_kc, r_kc.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_vc.data(), d_vc, r_vc.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_iqn.data(), d_iqn, r_iqn.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const char* prep_names[] = {"v1_W4", "v1_W8"};
    for (int pm = 0; pm < 2; ++pm) {
        qwen4::qsa_s39c_set_prep_opt_override(pm);
        CUDA_CHECK(cudaMemsetAsync(d_q, 0, r_q.size() * sizeof(__half), stream));
        CUDA_CHECK(cudaMemsetAsync(d_kc, 0, r_kc.size(), stream));
        CUDA_CHECK(cudaMemsetAsync(d_vc, 0, r_vc.size(), stream));
        CUDA_CHECK(cudaMemsetAsync(d_iqn, 0, r_iqn.size() * sizeof(float), stream));
        qwen4::launch_qsa_attn_prep_prefill_f16(
            false, true, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_iqn, d_ikc,
            d_qg_raw, nullptr, nullptr, d_kp, d_vp, d_iqk, d_gq, d_gk, d_giq,
            H, Hkv, D, Hi, Di, 0u, T, 1e-6f, rp, 0.0625f, T - 1u, stream, nullptr, true, d_kbs, d_vbs);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(c_q.data(), d_q, c_q.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_kc.data(), d_kc, c_kc.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_vc.data(), d_vc, c_vc.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_iqn.data(), d_iqn, c_iqn.size() * sizeof(float), cudaMemcpyDeviceToHost));
        auto eq = compare_f16(c_q.data(), r_q.data(), r_q.size());
        auto ei = compare_f32(c_iqn.data(), r_iqn.data(), r_iqn.size());
        size_t dk = 0, dv = 0;
        for (size_t i = 0; i < r_kc.size(); ++i) { if (c_kc[i] != r_kc[i]) dk++; if (c_vc[i] != r_vc[i]) dv++; }
        if (eq.max_abs > 0.0 || ei.max_abs > 0.0 || dk > 0 || dv > 0) {
            fprintf(stderr, "PREP BIT-EXACT FAIL %s: q=%.2e iqn=%.2e dk=%zu dv=%zu\n", prep_names[pm], eq.max_abs, ei.max_abs, dk, dv);
            std::exit(1);
        }
        if (parity_only) {
            printf("  [PREP PARITY %-10s] PASS BIT-EXACT (0 diffs)\n", prep_names[pm]);
            continue;
        }
        for (int w = 0; w < 4; ++w)
            qwen4::launch_qsa_attn_prep_prefill_f16(
                false, true, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_iqn, d_ikc,
                d_qg_raw, nullptr, nullptr, d_kp, d_vp, d_iqk, d_gq, d_gk, d_giq,
                H, Hkv, D, Hi, Di, 0u, T, 1e-6f, rp, 0.0625f, T - 1u, stream, nullptr, true, d_kbs, d_vbs);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int iters = 40;
        unsigned long long mj0 = nvml.read_mj();
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i)
            qwen4::launch_qsa_attn_prep_prefill_f16(
                false, true, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_iqn, d_ikc,
                d_qg_raw, nullptr, nullptr, d_kp, d_vp, d_iqk, d_gq, d_gk, d_giq,
                H, Hkv, D, Hi, Di, 0u, T, 1e-6f, rp, 0.0625f, T - 1u, stream, nullptr, true, d_kbs, d_vbs);
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        unsigned long long mj1 = nvml.read_mj();
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        printf("  [prep %-10s] %6.3f ms/8K | %6.2f ms/32K (40x) | %5.2f J\n",
               prep_names[pm], ms / iters, (ms / iters) * 40.0, ((double)(mj1 - mj0) / 1000.0 / iters) * 40.0);
    }

    qwen4::qsa_s39c_set_prep_opt_override(-1);
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_gate)); CUDA_CHECK(cudaFree(d_qg_raw));
    CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc)); CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
    CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc)); CUDA_CHECK(cudaFree(d_iqn)); CUDA_CHECK(cudaFree(d_ikc));
    CUDA_CHECK(cudaFree(d_kp)); CUDA_CHECK(cudaFree(d_vp)); CUDA_CHECK(cudaFree(d_iqk));
    CUDA_CHECK(cudaFree(d_gq)); CUDA_CHECK(cudaFree(d_gk)); CUDA_CHECK(cudaFree(d_giq));
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

int main(int argc, char** argv) {
    bool parity_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--parity-only") == 0) parity_only = true;
    }
    NvmlEnergy nvml;
    run_gdn_suite(parity_only, nvml);
    run_ple_suite(parity_only, nvml);
    printf("\n==================== S41C QSA PARITY SUITE ====================\n");
    run_qsa_parity_case("ch0_2048_T32_paged_ov92",   0u, 2048u, 32u, true,  0.92f);
    run_qsa_parity_case("ch0_4096_T31_paged_ov75",   0u, 4096u, 31u, true,  0.75f);
    run_qsa_parity_case("ch1_8195_T33_paged_ov00", 8195u,   0u, 33u, true,  0.00f);
    run_qsa_parity_case("ch1_8192_T32_paged_ov100",8192u,   0u, 32u, true,  1.00f);
    run_qsa_parity_case("ch2_16385_T31_contig_ov51",16385u, 0u, 31u, false, 0.51f);
    run_qsa_parity_case("ch7_57344_T31_paged_ov72",57344u,  0u, 31u, true,  0.72f);
    if (!parity_only) {
        run_qsa_scaling_bench(nvml);
    }
    run_qsa_idx_prep_suite(parity_only, nvml);
    printf("\nALL S41C TESTS PASSED.\n");
    return 0;
}
