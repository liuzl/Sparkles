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
void qsa_s38d_set_mq1_sched_override(int mode);
void qsa_s38d_set_mq2_p2t_override(int mode);
void qsa_s38d_set_mq4_p2t_override(int mode);
void qsa_sparse_mq1_set_f16pv_override(int mode);
void qsa_s39c_set_prep_opt_override(int mode);
void qsa_idx_set_v2_override(int mode);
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

/* Decode single NVFP4 E2M1 nibble [0..15] */
static inline float e2m1_decode(uint8_t nib) {
    static const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return lut[nib & 15u];
}

static inline float ue4m3_decode(uint8_t u) {
    __nv_fp8_storage_t s = u;
    return __half2float(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
}

/* Quantize 256-dim FP32 vector to NVFP4 (128 bytes + 16 UE4M3 block scales + 1 FP32 global scale) */
static void quant_nvfp4_row(
    const float* src, uint8_t* dst_q, uint8_t* dst_bs, float& dst_sc)
{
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
            uint8_t lo = q4(src[b * 16 + j]);
            uint8_t hi = q4(src[b * 16 + j + 1]);
            dst_q[b * 8 + (j >> 1)] = (uint8_t)((hi << 4) | lo);
        }
    }
}

/* Exact FP32 CPU reference for sparse QSA attention on selected token indices */
static void cpu_ref_sparse_qsa_tok(
    std::vector<float>& out_tok, /* [H, D] */
    const __half* h_q_f16, const __half* h_gate_f16,
    const uint8_t* h_kc, const uint8_t* h_vc,
    const float* h_ksc, const float* h_vsc,
    const uint8_t* h_kbs, const uint8_t* h_vbs,
    const int32_t* sel_blks, uint32_t k_blocks,
    uint32_t H, uint32_t Hkv, uint32_t pos, uint32_t t,
    const int32_t* page_table)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    out_tok.assign(H * D, 0.0f);
    std::vector<uint32_t> blks(sel_blks, sel_blks + k_blocks);
    if (((pos + 1u) & 3u) != 0u) blks.push_back(pos >> 2);

    std::vector<uint32_t> valid_pos;
    for (uint32_t b : blks) {
        for (uint32_t sub = 0; sub < 4u; ++sub) {
            uint32_t p = (b << 2) + sub;
            if (p <= pos) valid_pos.push_back(p);
        }
    }

    std::vector<float> k_dec(D), v_dec(D);
    for (uint32_t kh = 0; kh < Hkv; ++kh) {
        std::vector<double> m(G, -1e300), l(G, 0.0);
        std::vector<std::vector<double>> acc(G, std::vector<double>(D, 0.0));
        std::vector<float> qf(G * D);
        for (uint32_t qh = 0; qh < G; ++qh) {
            const __half* qp = h_q_f16 + ((uint64_t)t * H + kh * G + qh) * D;
            for (uint32_t d = 0; d < D; ++d) qf[qh * D + d] = __half2float(qp[d]);
        }
        std::vector<std::vector<double>> logits(G, std::vector<double>(valid_pos.size(), 0.0));
        for (size_t idx = 0; idx < valid_pos.size(); ++idx) {
            uint32_t lp = valid_pos[idx];
            uint32_t pp = page_table ? (((uint32_t)page_table[lp >> 4] << 4) | (lp & 15u)) : lp;
            uint64_t slot = (uint64_t)pp * Hkv + kh;
            const uint8_t* kq = h_kc + (slot << 7);
            const uint8_t* kbs = h_kbs + (slot << 4);
            float ksc = h_ksc[slot];
            for (uint32_t b = 0; b < 16u; ++b) {
                float eff = ue4m3_decode(kbs[b]) * ksc;
                for (uint32_t j = 0; j < 16u; j += 2) {
                    uint8_t byte = kq[b * 8 + (j >> 1)];
                    k_dec[b * 16 + j]     = e2m1_decode(byte & 15u) * eff;
                    k_dec[b * 16 + j + 1] = e2m1_decode(byte >> 4)  * eff;
                }
            }
            for (uint32_t qh = 0; qh < G; ++qh) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) dot += (double)qf[qh * D + d] * (double)k_dec[d];
                logits[qh][idx] = dot;
                if (dot > m[qh]) m[qh] = dot;
            }
        }
        for (size_t idx = 0; idx < valid_pos.size(); ++idx) {
            uint32_t lp = valid_pos[idx];
            uint32_t pp = page_table ? (((uint32_t)page_table[lp >> 4] << 4) | (lp & 15u)) : lp;
            uint64_t slot = (uint64_t)pp * Hkv + kh;
            const uint8_t* vq = h_vc + (slot << 7);
            const uint8_t* vbs = h_vbs + (slot << 4);
            float vsc = h_vsc[slot];
            for (uint32_t b = 0; b < 16u; ++b) {
                float eff = ue4m3_decode(vbs[b]) * vsc;
                for (uint32_t j = 0; j < 16u; j += 2) {
                    uint8_t byte = vq[b * 8 + (j >> 1)];
                    v_dec[b * 16 + j]     = e2m1_decode(byte & 15u) * eff;
                    v_dec[b * 16 + j + 1] = e2m1_decode(byte >> 4)  * eff;
                }
            }
            for (uint32_t qh = 0; qh < G; ++qh) {
                double p = std::exp(logits[qh][idx] - m[qh]);
                l[qh] += p;
                for (uint32_t d = 0; d < D; ++d) acc[qh][d] += p * (double)v_dec[d];
            }
        }
        for (uint32_t qh = 0; qh < G; ++qh) {
            const __half* gp = h_gate_f16 + ((uint64_t)t * H + kh * G + qh) * D;
            double invl = (l[qh] > 0.0) ? (1.0 / l[qh]) : 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                float gv = __half2float(gp[d]);
                float sig = 1.0f / (1.0f + std::exp(-gv));
                out_tok[(kh * G + qh) * D + d] = (float)(acc[qh][d] * invl) * sig;
            }
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double mean_abs = 0.0;
    int gt_1e2 = 0;
    int gt_1e3 = 0;
    int n_nan  = 0;
};

static ErrStats compare_f16_vs_f32(const __half* a, const float* ref, size_t n) {
    ErrStats s{};
    double sum_diff2 = 0.0, sum_ref2 = 0.0, sum_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float av = __half2float(a[i]);
        float rv = ref[i];
        if (!std::isfinite(av)) { s.n_nan++; continue; }
        double d = std::fabs((double)av - (double)rv);
        if (d > s.max_abs) s.max_abs = d;
        if (d > 1e-2) s.gt_1e2++;
        if (d > 1e-3) s.gt_1e3++;
        sum_diff2 += d * d;
        sum_ref2  += (double)rv * (double)rv;
        sum_abs   += d;
    }
    s.rel_l2   = (sum_ref2 > 0.0) ? std::sqrt(sum_diff2 / sum_ref2) : 0.0;
    s.mean_abs = (n > 0) ? (sum_abs / (double)n) : 0.0;
    return s;
}

static ErrStats compare_f16_vs_f16(const __half* a, const __half* b, size_t n) {
    ErrStats s{};
    double sum_diff2 = 0.0, sum_ref2 = 0.0, sum_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float av = __half2float(a[i]);
        float bv = __half2float(b[i]);
        if (!std::isfinite(av) || !std::isfinite(bv)) { s.n_nan++; continue; }
        double d = std::fabs((double)av - (double)bv);
        if (d > s.max_abs) s.max_abs = d;
        if (d > 1e-2) s.gt_1e2++;
        if (d > 1e-3) s.gt_1e3++;
        sum_diff2 += d * d;
        sum_ref2  += (double)bv * (double)bv;
        sum_abs   += d;
    }
    s.rel_l2   = (sum_ref2 > 0.0) ? std::sqrt(sum_diff2 / sum_ref2) : 0.0;
    s.mean_abs = (n > 0) ? (sum_abs / (double)n) : 0.0;
    return s;
}

static ErrStats compare_f32_vs_f32(const float* a, const float* b, size_t n) {
    ErrStats s{};
    double sum_diff2 = 0.0, sum_ref2 = 0.0, sum_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float av = a[i], bv = b[i];
        if (!std::isfinite(av) || !std::isfinite(bv)) { s.n_nan++; continue; }
        double d = std::fabs((double)av - (double)bv);
        if (d > s.max_abs) s.max_abs = d;
        if (d > 1e-2) s.gt_1e2++;
        if (d > 1e-3) s.gt_1e3++;
        sum_diff2 += d * d;
        sum_ref2  += (double)bv * (double)bv;
        sum_abs   += d;
    }
    s.rel_l2   = (sum_ref2 > 0.0) ? std::sqrt(sum_diff2 / sum_ref2) : 0.0;
    s.mean_abs = (n > 0) ? (sum_abs / (double)n) : 0.0;
    return s;
}

/* ============================================================================
 * PART 1: GDN Prefill Core Parity & Benchmark (st_T=256 vs 512 vs 1024, v1 vs v2)
 * ============================================================================ */
static void run_gdn_suite(bool quick, bool parity_only, const NvmlEnergy& nvml) {
    printf("\n==================== GDN PREFILL SUITE ====================\n");
    constexpr uint32_t Hk = 16u, Hv = 32u, Dl = 128u;
    constexpr uint32_t C  = (2u * Hk + Hv) * Dl; /* 8192 */
    constexpr uint32_t Vd = Hv * Dl;             /* 4096 */
    const uint32_t T = (quick || parity_only) ? 512u : 8192u;
    const uint32_t max_strip_ch = (quick || parity_only) ? 16u : 32u; /* up to st_T=1024 */

    uint32_t seed = 0x40C00001u;
    std::vector<__nv_bfloat16> h_raw((size_t)T * C);
    for (size_t i = 0; i < h_raw.size(); ++i) h_raw[i] = __float2bfloat16(rand_uniform(seed, -0.8f, 0.8f));
    std::vector<float> h_hist(3u * C), h_convw(4u * C);
    for (auto& x : h_hist)  x = rand_uniform(seed, -0.5f, 0.5f);
    for (auto& x : h_convw) x = rand_uniform(seed, -0.4f, 0.4f);
    std::vector<float> h_ga((size_t)T * Hv), h_gb((size_t)T * Hv);
    for (auto& x : h_ga) x = rand_uniform(seed, -2.0f, 1.0f);
    for (auto& x : h_gb) x = rand_uniform(seed, -2.0f, 2.0f);
    std::vector<float> h_negA(Hv), h_dt(Hv);
    for (auto& x : h_negA) x = rand_uniform(seed, -0.35f, -0.02f);
    for (auto& x : h_dt)   x = rand_uniform(seed, -1.0f, 0.5f);
    std::vector<float> h_st0((size_t)Hv * Dl * Dl);
    for (auto& x : h_st0) x = rand_uniform(seed, -0.1f, 0.1f);

    __nv_bfloat16* d_raw = nullptr;
    float *d_hist = nullptr, *d_convw = nullptr, *d_ga = nullptr, *d_gb = nullptr;
    float *d_negA = nullptr, *d_dt = nullptr, *d_state = nullptr, *d_state_init = nullptr;
    __half *d_qkv_strip = nullptr, *d_out_all = nullptr;
    float *d_gram = nullptr, *d_G = nullptr;
    __half *d_W = nullptr, *d_U0 = nullptr, *d_QK_dec = nullptr;

    CUDA_CHECK(cudaMalloc(&d_raw, h_raw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_hist, h_hist.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_convw, h_convw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ga, h_ga.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb, h_gb.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_negA, h_negA.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state, h_st0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state_init, h_st0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv_strip, (size_t)max_strip_ch * 32u * C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_all, (size_t)T * Vd * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gram, (size_t)max_strip_ch * Hk * 2u * 1024u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, (size_t)max_strip_ch * Hv * 32u * 128u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_U0, (size_t)max_strip_ch * Hv * 32u * 128u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_QK_dec, (size_t)max_strip_ch * Hv * 1024u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_G, (size_t)max_strip_ch * Hv * 32u * sizeof(float)));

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

    auto run_strip_pipeline = [&](uint32_t strip_toks, int conv_m, int rec_m, int disc_qk, bool reuse_o_strip) {
        qwen4::gdn_s38d_set_fuse_prep_wy_override(1);
        qwen4::gdn_s40c_set_conv_mode_override(conv_m);
        qwen4::gdn_s38d_set_rec_v2_override(rec_m);
        qwen4::gdn_s38d_set_discard_qk_override(disc_qk);
        for (uint32_t t0 = 0; t0 < T; t0 += strip_toks) {
            uint32_t st_T  = std::min(strip_toks, T - t0);
            uint32_t st_ch = (st_T + 31u) >> 5;
            qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(
                true, d_qkv_strip, d_raw, nullptr, nullptr, d_hist, d_convw,
                t0, st_T, Hk, Hv, stream);
            __half* o_dst = reuse_o_strip ? d_out_all : (d_out_all + (uint64_t)t0 * Vd);
            qwen4::launch_gdn_wy_tc_f16(
                o_dst, d_state, d_qkv_strip,
                d_ga + (uint64_t)t0 * Hv, d_gb + (uint64_t)t0 * Hv,
                d_negA, d_dt, d_gram, d_W, d_U0, d_QK_dec, d_G,
                st_ch, st_T, Hk, Hv, true /* vhead_tiled */, stream);
        }
    };

    /* Baseline reference: st_T=256, conv=0, rec=0 */
    CUDA_CHECK(cudaMemcpyAsync(d_state, d_state_init, h_st0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    run_strip_pipeline(256u, 0, 0, 0, false);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__half> h_out_ref((size_t)T * Vd);
    std::vector<float>  h_st_ref(h_st0.size());
    CUDA_CHECK(cudaMemcpy(h_out_ref.data(), d_out_all, h_out_ref.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_st_ref.data(), d_state, h_st_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    struct GdnCfg { const char* name; uint32_t st_T; int conv_m; int rec_m; int disc_qk; };
    std::vector<GdnCfg> cfgs = {
        {"base_256_c0r0",    256u,  0,  0, 0},
        {"256_c3r0_3cta",    256u,  3,  0, 0},
        {"256_c0r1_v2rec",   256u,  0,  1, 0},
        {"256_default_c3r1", 256u, -1, -1, 0},
    };
    if (!quick && !parity_only) {
        cfgs.push_back({"192_c3r1", 192u, -1, -1, 0});
        cfgs.push_back({"384_c3r1", 384u, -1, -1, 0});
        cfgs.push_back({"512_c3r1", 512u, -1, -1, 1});
    }

    std::vector<__half> h_out_cur((size_t)T * Vd);
    std::vector<float>  h_st_cur(h_st0.size());
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    for (const auto& cfg : cfgs) {
        CUDA_CHECK(cudaMemcpyAsync(d_state, d_state_init, h_st0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_out_all, 0, h_out_cur.size() * sizeof(__half), stream));
        run_strip_pipeline(cfg.st_T, cfg.conv_m, cfg.rec_m, cfg.disc_qk, false);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_out_cur.data(), d_out_all, h_out_cur.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_st_cur.data(), d_state, h_st_cur.size() * sizeof(float), cudaMemcpyDeviceToHost));

        auto eo = compare_f16_vs_f16(h_out_cur.data(), h_out_ref.data(), h_out_cur.size());
        auto es = compare_f32_vs_f32(h_st_cur.data(), h_st_ref.data(), h_st_cur.size());

        if (parity_only || quick) {
            printf("  %-16s | out: max=%.2e rel_l2=%.2e nan=%d | state: max=%.2e rel_l2=%.2e nan=%d\n",
                   cfg.name, eo.max_abs, eo.rel_l2, eo.n_nan, es.max_abs, es.rel_l2, es.n_nan);
            continue;
        }

        /* Warmup + timed benchmark (~350ms for accurate NVML Joules, reusing lin_o_strip like production!) */
        const int warmup = 6, iters = 120;
        for (int i = 0; i < warmup; ++i) run_strip_pipeline(cfg.st_T, cfg.conv_m, cfg.rec_m, cfg.disc_qk, true);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        unsigned long long mj0 = nvml.read_mj();
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) run_strip_pipeline(cfg.st_T, cfg.conv_m, cfg.rec_m, cfg.disc_qk, true);
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        unsigned long long mj1 = nvml.read_mj();

        float ms_total = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_total, e0, e1));
        double ms_per_8k  = ms_total / iters;
        double ms_per_32k = ms_per_8k * 120.0; /* 30 GDN layers x 4 chunks of 8K */
        double j_per_32k  = ((double)(mj1 - mj0) / 1000.0 / iters) * 120.0;
        printf("  %-16s | %6.3f ms/8K-layer | %6.2f ms/32K (120x) | %5.2f J/32K | out max=%.2e st max=%.2e\n",
               cfg.name, ms_per_8k, ms_per_32k, j_per_32k, eo.max_abs, es.max_abs);
    }

    /* Edge-case parity sweep for GDN c3+r1 across ragged T (1, 31, 32, 33, 63, 127, 255, 257) + vhead_tiled=false */
    {
        const uint32_t edge_Ts[] = {1u, 31u, 32u, 33u, 63u, 127u, 255u, 257u};
        double worst_out = 0.0, worst_st = 0.0;
        for (uint32_t eT : edge_Ts) {
            if (eT > T) continue;
            for (int vht = 0; vht <= 1; ++vht) {
                uint32_t st_ch = (eT + 31u) >> 5;
                /* Baseline c0r0 */
                CUDA_CHECK(cudaMemcpyAsync(d_state, d_state_init, h_st0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                qwen4::gdn_s38d_set_fuse_prep_wy_override(1);
                qwen4::gdn_s40c_set_conv_mode_override(0);
                qwen4::gdn_s38d_set_rec_v2_override(0);
                qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(true, d_qkv_strip, d_raw, nullptr, nullptr, d_hist, d_convw, 0u, eT, Hk, Hv, stream);
                qwen4::launch_gdn_wy_tc_f16(d_out_all, d_state, d_qkv_strip, d_ga, d_gb, d_negA, d_dt, d_gram, d_W, d_U0, d_QK_dec, d_G, st_ch, eT, Hk, Hv, vht != 0, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__half> ref_o((size_t)eT * Vd);
                std::vector<float>  ref_s(h_st0.size());
                CUDA_CHECK(cudaMemcpy(ref_o.data(), d_out_all, ref_o.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ref_s.data(), d_state, ref_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
                /* Candidate c3r1 */
                CUDA_CHECK(cudaMemcpyAsync(d_state, d_state_init, h_st0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                qwen4::gdn_s40c_set_conv_mode_override(3);
                qwen4::gdn_s38d_set_rec_v2_override(1);
                qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(true, d_qkv_strip, d_raw, nullptr, nullptr, d_hist, d_convw, 0u, eT, Hk, Hv, stream);
                qwen4::launch_gdn_wy_tc_f16(d_out_all, d_state, d_qkv_strip, d_ga, d_gb, d_negA, d_dt, d_gram, d_W, d_U0, d_QK_dec, d_G, st_ch, eT, Hk, Hv, vht != 0, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__half> cur_o((size_t)eT * Vd);
                std::vector<float>  cur_s(h_st0.size());
                CUDA_CHECK(cudaMemcpy(cur_o.data(), d_out_all, cur_o.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(cur_s.data(), d_state, cur_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
                auto eo = compare_f16_vs_f16(cur_o.data(), ref_o.data(), ref_o.size());
                auto es = compare_f32_vs_f32(cur_s.data(), ref_s.data(), ref_s.size());
                worst_out = std::max(worst_out, eo.max_abs);
                worst_st  = std::max(worst_st, es.max_abs);
                if (eo.n_nan > 0 || es.n_nan > 0 || eo.max_abs > 1e-4 || es.max_abs > 1e-4) {
                    fprintf(stderr, "GDN edge FAIL T=%u vht=%d out=%.2e st=%.2e\n", eT, vht, eo.max_abs, es.max_abs);
                    std::exit(1);
                }
            }
        }
        printf("  [GDN edge-T 1..257 x vht={0,1} c3r1 vs c0r0] PASS | worst out=%.2e state=%.2e\n", worst_out, worst_st);
    }

    if (!quick && !parity_only) {
        /* 3x Interleaved A/B (base_256_c0r0 vs 256_c3r1 vs 192_c3r1) for exact clock-matched delta & Joules! */
        printf("\n  --- 3x Interleaved A/B GDN Prefill (T=8192, 120x=32K, 160 iters/rep) ---\n");
        const int iters = 160;
        double sum_ms[3] = {0, 0, 0}, sum_j[3] = {0, 0, 0};
        const GdnCfg ab[3] = {
            {"base_256_c0r0", 256u, 0, 0, 0},
            {"cand_256_c3r1", 256u, 3, 1, 0},
            {"cand_192_c3r1", 192u, 3, 1, 0},
        };
        for (int rep = 0; rep < 3; ++rep) {
            for (int k = 0; k < 3; ++k) {
                for (int w = 0; w < 6; ++w) run_strip_pipeline(ab[k].st_T, ab[k].conv_m, ab[k].rec_m, ab[k].disc_qk, true);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                unsigned long long mj0 = nvml.read_mj();
                CUDA_CHECK(cudaEventRecord(e0, stream));
                for (int i = 0; i < iters; ++i) run_strip_pipeline(ab[k].st_T, ab[k].conv_m, ab[k].rec_m, ab[k].disc_qk, true);
                CUDA_CHECK(cudaEventRecord(e1, stream));
                CUDA_CHECK(cudaEventSynchronize(e1));
                unsigned long long mj1 = nvml.read_mj();
                float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                double m32 = (ms / iters) * 120.0;
                double j32 = ((double)(mj1 - mj0) / 1000.0 / iters) * 120.0;
                sum_ms[k] += m32; sum_j[k] += j32;
                printf("    rep%d %-14s: %6.2f ms/32K | %5.2f J/32K\n", rep, ab[k].name, m32, j32);
            }
        }
        printf("  MEAN base_256_c0r0: %6.2f ms/32K (%5.2f J)\n", sum_ms[0]/3.0, sum_j[0]/3.0);
        printf("  MEAN cand_256_c3r1: %6.2f ms/32K (%5.2f J)  [delta: %+.2f ms, %+.2f J]\n",
               sum_ms[1]/3.0, sum_j[1]/3.0, (sum_ms[1]-sum_ms[0])/3.0, (sum_j[1]-sum_j[0])/3.0);
        printf("  MEAN cand_192_c3r1: %6.2f ms/32K (%5.2f J)  [delta: %+.2f ms, %+.2f J]\n",
               sum_ms[2]/3.0, sum_j[2]/3.0, (sum_ms[2]-sum_ms[0])/3.0, (sum_j[2]-sum_j[0])/3.0);
    }

    qwen4::gdn_s40c_set_conv_mode_override(-1);
    qwen4::gdn_s38d_set_discard_qk_override(-1);
    qwen4::gdn_s38d_set_rec_v2_override(-1);
    qwen4::gdn_s38d_set_fuse_prep_wy_override(-1);
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_raw)); CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_convw));
    CUDA_CHECK(cudaFree(d_ga)); CUDA_CHECK(cudaFree(d_gb)); CUDA_CHECK(cudaFree(d_negA));
    CUDA_CHECK(cudaFree(d_dt)); CUDA_CHECK(cudaFree(d_state)); CUDA_CHECK(cudaFree(d_state_init));
    CUDA_CHECK(cudaFree(d_qkv_strip)); CUDA_CHECK(cudaFree(d_out_all)); CUDA_CHECK(cudaFree(d_gram));
    CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_U0)); CUDA_CHECK(cudaFree(d_QK_dec));
    CUDA_CHECK(cudaFree(d_G));
}

/* ============================================================================
 * PART 2: QSA Sparse Attention Parity (MQ1 vs MQ2 vs Exact FP32) & Benchmarks
 * ============================================================================ */
static void run_qsa_parity_case(
    const char* tag,
    uint32_t pos0, uint32_t T_sparse, bool paged, bool heavy_tail, float overlap_frac)
{
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, k_blocks = 512u;
    const uint32_t total_kv = pos0 + T_sparse + 16u;
    const uint32_t n_pages  = (total_kv + 15u) >> 4;
    const uint32_t kv_slots = n_pages * 16u * Hkv;

    uint32_t seed = 0x40C10001u ^ (pos0 * 131u) ^ (paged ? 0x5555u : 0u) ^ (heavy_tail ? 0xAAAAu : 0u);
    std::vector<int32_t> h_pt(n_pages);
    for (uint32_t i = 0; i < n_pages; ++i) h_pt[i] = (int32_t)i;
    if (paged) {
        /* Deterministic Fisher-Yates permutation */
        for (uint32_t i = n_pages - 1; i > 0; --i) {
            uint32_t j = xorshift32(seed) % (i + 1u);
            std::swap(h_pt[i], h_pt[j]);
        }
    }

    std::vector<uint8_t> h_kc((size_t)kv_slots * 128u);
    std::vector<uint8_t> h_vc((size_t)kv_slots * 128u);
    std::vector<float>   h_ksc(kv_slots), h_vsc(kv_slots);
    std::vector<uint8_t> h_kbs((size_t)kv_slots * 16u), h_vbs((size_t)kv_slots * 16u);
    std::vector<float>   tmp(D);
    for (uint32_t lp = 0; lp < total_kv; ++lp) {
        uint32_t pp = paged ? (((uint32_t)h_pt[lp >> 4] << 4) | (lp & 15u)) : lp;
        for (uint32_t kh = 0; kh < Hkv; ++kh) {
            uint64_t slot = (uint64_t)pp * Hkv + kh;
            for (uint32_t d = 0; d < D; ++d) {
                float v = rand_uniform(seed, -0.5f, 0.5f);
                if (heavy_tail && lp == 0u) v = (d < 32u) ? 2.5f : rand_uniform(seed, -0.3f, 0.3f);
                else if (heavy_tail && (lp % 511u == 17u)) v = (d < 32u) ? 2.0f : rand_uniform(seed, -0.4f, 0.4f);
                tmp[d] = v;
            }
            quant_nvfp4_row(tmp.data(), &h_kc[slot * 128u], &h_kbs[slot * 16u], h_ksc[slot]);
            for (uint32_t d = 0; d < D; ++d) {
                float v = rand_uniform(seed, -0.6f, 0.6f);
                if (heavy_tail && lp == 0u) v = rand_uniform(seed, -3.0f, 3.0f);
                tmp[d] = v;
            }
            quant_nvfp4_row(tmp.data(), &h_vc[slot * 128u], &h_vbs[slot * 16u], h_vsc[slot]);
        }
    }

    std::vector<__half> h_q((size_t)T_sparse * H * D);
    std::vector<__half> h_gate((size_t)T_sparse * H * D);
    for (uint32_t t = 0; t < T_sparse; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t d = 0; d < D; ++d) {
                float qv = rand_uniform(seed, -0.35f, 0.35f);
                if (heavy_tail && d < 32u) qv = 0.25f; /* Strong dot product with sink & needles! */
                h_q[((size_t)t * H + h) * D + d] = __float2half(qv);
                h_gate[((size_t)t * H + h) * D + d] = __float2half(rand_uniform(seed, -1.5f, 1.5f));
            }
        }
    }

    /* Generate strictly ascending top-512 sel_blocks with controlled overlap between adjacent tokens */
    std::vector<int32_t> h_sel((size_t)T_sparse * k_blocks);
    for (uint32_t t = 0; t < T_sparse; ++t) {
        uint32_t pos = pos0 + t;
        uint32_t max_blk = (pos + 1u) >> 2;
        std::vector<int32_t> cur;
        cur.reserve(k_blocks);
        if (t > 0 && overlap_frac > 0.0f) {
            /* Keep overlap_frac of previous token's blocks, replace rest */
            uint32_t n_keep = (uint32_t)(k_blocks * overlap_frac);
            std::vector<uint8_t> used(max_blk, 0);
            /* Always include sink block 0 if heavy_tail */
            if (heavy_tail) { cur.push_back(0); used[0] = 1; }
            for (uint32_t i = 0; i < k_blocks && cur.size() < n_keep; ++i) {
                uint32_t b = (uint32_t)h_sel[(size_t)(t - 1u) * k_blocks + i];
                if (b < max_blk && !used[b]) { cur.push_back((int32_t)b); used[b] = 1; }
            }
            while (cur.size() < k_blocks) {
                uint32_t b = xorshift32(seed) % max_blk;
                if (!used[b]) { cur.push_back((int32_t)b); used[b] = 1; }
            }
        } else {
            std::vector<uint8_t> used(max_blk, 0);
            if (heavy_tail) { cur.push_back(0); used[0] = 1; }
            while (cur.size() < k_blocks) {
                uint32_t b = xorshift32(seed) % max_blk;
                if (!used[b]) { cur.push_back((int32_t)b); used[b] = 1; }
            }
        }
        std::sort(cur.begin(), cur.end());
        memcpy(&h_sel[(size_t)t * k_blocks], cur.data(), k_blocks * sizeof(int32_t));
    }

    __half *d_out1 = nullptr, *d_out2 = nullptr, *d_q = nullptr, *d_gate = nullptr;
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
    float *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_sel = nullptr, *d_pt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_out1, h_q.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out2, h_q.size() * sizeof(__half)));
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

    /* Run MQ1-OMMA-P2T (sched=3) */
    qwen4::qsa_sparse_mq1_set_f16pv_override(2);
    qwen4::qsa_s38d_set_mq1_sched_override(3);
    qwen4::qsa_s38d_set_mq2_p2t_override(0);
    qwen4::qsa_s38d_set_mq4_p2t_override(0);
    CUDA_CHECK(cudaMemsetAsync(d_out1, 0, h_q.size() * sizeof(__half), stream));
    bool ok1 = qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
        d_out1, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
        d_sel, k_blocks, H, Hkv, D, pos0, 0u, T_sparse, true, stream, d_pt);

    /* Run MQ2-OMMA-P2T (Paired-KV) */
    qwen4::qsa_s38d_set_mq2_p2t_override(2);
    CUDA_CHECK(cudaMemsetAsync(d_out2, 0, h_q.size() * sizeof(__half), stream));
    bool ok2 = qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
        d_out2, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
        d_sel, k_blocks, H, Hkv, D, pos0, 0u, T_sparse, true, stream, d_pt);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!ok1 || !ok2) { fprintf(stderr, "QSA launch failed! ok1=%d ok2=%d\n", ok1, ok2); std::exit(1); }

    std::vector<__half> h_o1(h_q.size()), h_o2(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_o1.data(), d_out1, h_o1.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o2.data(), d_out2, h_o2.size() * sizeof(__half), cudaMemcpyDeviceToHost));

    auto e12 = compare_f16_vs_f16(h_o2.data(), h_o1.data(), h_o1.size());

    /* Compare first 8 tokens + last token against exact FP32 CPU reference */
    std::vector<uint32_t> check_toks;
    for (uint32_t t = 0; t < std::min(T_sparse, 8u); ++t) check_toks.push_back(t);
    if (T_sparse > 8u) check_toks.push_back(T_sparse - 1u);
    std::vector<float> ref_all(check_toks.size() * H * D);
    std::vector<__half> o1_sub(check_toks.size() * H * D), o2_sub(check_toks.size() * H * D);
    for (size_t i = 0; i < check_toks.size(); ++i) {
        uint32_t t = check_toks[i];
        std::vector<float> ref_t;
        cpu_ref_sparse_qsa_tok(
            ref_t, h_q.data(), h_gate.data(), h_kc.data(), h_vc.data(),
            h_ksc.data(), h_vsc.data(), h_kbs.data(), h_vbs.data(),
            &h_sel[(size_t)t * k_blocks], k_blocks, H, Hkv, pos0 + t, t, paged ? h_pt.data() : nullptr);
        memcpy(&ref_all[i * H * D], ref_t.data(), H * D * sizeof(float));
        memcpy(&o1_sub[i * H * D], &h_o1[(size_t)t * H * D], H * D * sizeof(__half));
        memcpy(&o2_sub[i * H * D], &h_o2[(size_t)t * H * D], H * D * sizeof(__half));
    }
    auto e1r = compare_f16_vs_f32(o1_sub.data(), ref_all.data(), ref_all.size());
    auto e2r = compare_f16_vs_f32(o2_sub.data(), ref_all.data(), ref_all.size());

    printf("  %-26s | MQ1vRef: rel=%.2e max=%.2e | MQ2vRef: rel=%.2e max=%.2e | MQ2vMQ1: rel=%.2e max=%.2e >1e-2:%d nan=%d\n",
           tag, e1r.rel_l2, e1r.max_abs, e2r.rel_l2, e2r.max_abs, e12.rel_l2, e12.max_abs, e12.gt_1e2, e12.n_nan);

    qwen4::qsa_s38d_set_mq2_p2t_override(-1);
    qwen4::qsa_s38d_set_mq1_sched_override(-1);
    qwen4::qsa_sparse_mq1_set_f16pv_override(-1);
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_out1)); CUDA_CHECK(cudaFree(d_out2));
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
    CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
    CUDA_CHECK(cudaFree(d_sel));
    if (d_pt) CUDA_CHECK(cudaFree(d_pt));
}

static void run_qsa_bench_suite(const NvmlEnergy& nvml) {
    printf("\n==================== QSA BENCHMARK SUITE (T=8192) ====================\n");
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, k_blocks = 512u;
    constexpr uint32_t MAX_KV = 65536u;
    constexpr uint32_t T_MAX  = 8192u;
    const uint32_t n_pages  = (MAX_KV + 15u) >> 4;
    const uint32_t kv_slots = n_pages * 16u * Hkv;

    uint32_t seed = 0x40C20001u;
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

    /* Fill KV with non-zero realistic bit patterns */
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

    struct BenchCtx { const char* name; uint32_t pos0; uint32_t T; float ov; };
    std::vector<BenchCtx> ctxs = {
        {"ctx8K_ch0_hi4K",  4096u, 4096u, 0.88f},
        {"ctx16K_ch1_8K",   8192u, 8192u, 0.85f},
        {"ctx24K_ch2_8K",  16384u, 8192u, 0.82f},
        {"ctx32K_ch3_8K1", 24576u, 8191u, 0.80f},
        {"ctx64K_ch7_8K",  57344u, 8192u, 0.72f},
    };

    std::vector<int32_t> h_sel((size_t)T_MAX * k_blocks);
    for (const auto& c : ctxs) {
        /* Build realistic sel_blocks with overlap c.ov (block 0 sink + shared neighborhood + random) */
        for (uint32_t t = 0; t < c.T; ++t) {
            uint32_t max_blk = (c.pos0 + t + 1u) >> 2;
            /* Fast deterministic correlated selection */
            uint32_t n_keep = (uint32_t)(k_blocks * c.ov);
            if (t == 0) {
                for (uint32_t i = 0; i < k_blocks; ++i) {
                    h_sel[i] = (int32_t)((uint64_t)i * max_blk / k_blocks);
                }
            } else {
                const int32_t* prev = &h_sel[(size_t)(t - 1u) * k_blocks];
                int32_t* cur = &h_sel[(size_t)t * k_blocks];
                uint32_t drop_stride = std::max(1u, k_blocks / std::max(1u, k_blocks - n_keep));
                for (uint32_t i = 0; i < k_blocks; ++i) {
                    if (i == 0) {
                        cur[i] = 0;
                    } else if ((i % drop_stride) == (t % drop_stride)) {
                        int32_t lo = (i > 0) ? (prev[i - 1] + 1) : 1;
                        int32_t hi = (i + 1u < k_blocks) ? (prev[i + 1] - 1) : (int32_t)(max_blk - 1u);
                        if (hi > lo) cur[i] = lo + (int32_t)(xorshift32(seed) % (uint32_t)(hi - lo + 1));
                        else cur[i] = prev[i];
                    } else {
                        cur[i] = prev[i];
                    }
                }
                std::sort(cur, cur + k_blocks);
                for (uint32_t i = 1; i < k_blocks; ++i) {
                    if (cur[i] <= cur[i - 1]) cur[i] = std::min((int32_t)(max_blk - 1u), cur[i - 1] + 1);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), (size_t)c.T * k_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));

        auto bench_mode = [&](const char* mname, int mq2, int sched) {
            qwen4::qsa_sparse_mq1_set_f16pv_override(2);
            qwen4::qsa_s38d_set_mq1_sched_override(sched);
            qwen4::qsa_s38d_set_mq2_p2t_override(mq2);
            qwen4::qsa_s38d_set_mq4_p2t_override(0);
            for (int w = 0; w < 2; ++w) {
                qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_out, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
                    d_sel, k_blocks, H, Hkv, D, c.pos0, 0u, c.T, true, stream, d_pt);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int iters = 36;
            unsigned long long mj0 = nvml.read_mj();
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) {
                qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_out, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
                    d_sel, k_blocks, H, Hkv, D, c.pos0, 0u, c.T, true, stream, d_pt);
            }
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            unsigned long long mj1 = nvml.read_mj();
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            printf("  %-15s | %-12s | %6.3f ms/call | %6.2f ms (10L) | %5.2f J (10L)\n",
                   c.name, mname, ms / iters, (ms / iters) * 10.0, ((double)(mj1 - mj0) / 1000.0 / iters) * 10.0);
        };

        bench_mode("MQ1_sched3", 0, 3);
        bench_mode("MQ2_headmaj", 1, 3);
        bench_mode("MQ2_paired",  2, 3);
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

static void run_qsa_idx_prep_mq4_bench(const NvmlEnergy& nvml) {
    printf("\n==================== QSA IDX + PREP + MQ4 BENCHMARK (T=8192) ====================\n");
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u, T = 8192u;
    constexpr uint32_t MAX_BLK = 16384u; /* 64K tokens */
    uint32_t seed = 0x40C30001u;

    /* 1. Indexer tiled16_v2 bench @ ctx=8K, 16K, 24K, 32K, 64K */
    float *d_iq = nullptr, *d_bks = nullptr;
    uint8_t* d_bk = nullptr;
    int32_t* d_sel = nullptr;
    uint32_t* d_sp = nullptr;
    void* d_scr = nullptr;
    const uint64_t scr_bytes = 64ull * 1024ull * 1024ull;
    CUDA_CHECK(cudaMalloc(&d_iq, (size_t)T * Hi * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bk, (size_t)MAX_BLK * Di));
    CUDA_CHECK(cudaMalloc(&d_bks, (size_t)MAX_BLK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel, (size_t)T * 512u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sp, (size_t)T * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_scr, scr_bytes));

    std::vector<float> h_iq((size_t)T * Hi * Di);
    for (auto& x : h_iq) x = rand_uniform(seed, -0.5f, 0.5f);
    std::vector<uint8_t> h_bk((size_t)MAX_BLK * Di);
    for (size_t i = 0; i < h_bk.size(); ++i) {
        /* Realistic E4M3 random values in [-2, 2] so top-512 threshold converges naturally */
        float v = rand_uniform(seed, -1.5f, 1.5f);
        h_bk[i] = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
    std::vector<float> h_bks(MAX_BLK, 0.02f);
    CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bk, h_bk.data(), h_bk.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    uint32_t pos_list[5] = {0u, 8192u, 16384u, 24576u, 57344u};
    for (int mode : {1, 2, 3, 9}) {
        qwen4::qsa_idx_set_v2_override(mode);
        double sum32k_ms = 0.0;
        printf("  [tiled16_v2 mode=%d]", mode);
        for (int p = 0; p < 5; ++p) {
            for (int w = 0; w < 3; ++w)
                qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel, d_sp, d_iq, d_bk, d_bks, d_scr, scr_bytes, T, pos_list[p], stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int iters = 20;
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i)
                qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel, d_sp, d_iq, d_bk, d_bks, d_scr, scr_bytes, T, pos_list[p], stream);
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            double avg = ms / iters;
            if (p < 4) sum32k_ms += avg * 10.0;
            printf(" | p%u=%.3fms", pos_list[p]/1024u, avg);
        }
        printf(" || 32K(40x)=%.2f ms\n", sum32k_ms);
    }
    qwen4::qsa_idx_set_v2_override(-1);
    CUDA_CHECK(cudaFree(d_iq)); CUDA_CHECK(cudaFree(d_bk)); CUDA_CHECK(cudaFree(d_bks));
    CUDA_CHECK(cudaFree(d_sel)); CUDA_CHECK(cudaFree(d_sp)); CUDA_CHECK(cudaFree(d_scr));

    /* 2. qsa_attn_prep_prefill_f16 bench @ T=8192 (WARPS_CTA=8 vs 4) */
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
    CUDA_CHECK(cudaMemset(d_qg_raw, 0x3C, (size_t)T * H * 2u * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_kp, 0x3E, (size_t)T * Hkv * D * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_vp, 0x3E, (size_t)T * Hkv * D * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_iqk, 0x3E, (size_t)T * (Hi + 1u) * Di * sizeof(float)));
    std::vector<float> ones_d(D, 1.0f);
    CUDA_CHECK(cudaMemcpy(d_gq, ones_d.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gk, ones_d.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_giq, ones_d.data(), Di * sizeof(float), cudaMemcpyHostToDevice));

    qwen4::RopeArgs rp{};
    rp.nrot = 64u;
    for (uint32_t i = 0; i < 32u; ++i) rp.freq[i] = 1.0f / std::pow(1000000.0f, (float)(2u * i) / 64.0f);
    for (int pm : {0, 1}) {
        qwen4::qsa_s39c_set_prep_opt_override(pm);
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
        printf("  [attn_prep_f16 W%d] %.3f ms/8K | 32K(40x)=%.2f ms | %.2f J\n",
               pm ? 8 : 4, ms / iters, (ms / iters) * 40.0, ((double)(mj1 - mj0) / 1000.0 / iters) * 40.0);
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
    bool quick = false, parity_only = false, only_gdn = false, only_qsa = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--quick") == 0) quick = true;
        else if (strcmp(argv[i], "--parity-only") == 0) parity_only = true;
        else if (strcmp(argv[i], "--gdn") == 0) only_gdn = true;
        else if (strcmp(argv[i], "--qsa") == 0) only_qsa = true;
    }

    NvmlEnergy nvml;
    if (!only_qsa) {
        run_gdn_suite(quick, parity_only, nvml);
    }
    if (!only_gdn) {
        printf("\n==================== QSA PARITY SUITE (MQ1 vs MQ2 vs FP32 REF) ====================\n");
        run_qsa_parity_case("unif_4096_T32_contig",   4096u, 32u, false, false, 0.75f);
        run_qsa_parity_case("unif_4096_T31_paged",    4096u, 31u, true,  false, 0.75f);
        run_qsa_parity_case("heavy_4096_T32_contig",  4096u, 32u, false, true,  0.75f);
        run_qsa_parity_case("heavy_4097_T31_paged",   4097u, 31u, true,  true,  0.75f);
        run_qsa_parity_case("heavy_8195_T33_ov0",     8195u, 33u, true,  true,  0.00f);
        run_qsa_parity_case("heavy_8192_T32_ov100",   8192u, 32u, true,  true,  1.00f);
        run_qsa_parity_case("heavy_8193_T31_ov73",    8193u, 31u, true,  true,  0.73f);
        run_qsa_parity_case("heavy_8194_T30_ov02",    8194u, 30u, true,  true,  0.02f);
        run_qsa_parity_case("heavy_16385_T31_ov51",  16385u, 31u, true,  true,  0.51f);
        if (!quick && !parity_only) {
            run_qsa_bench_suite(nvml);
            run_qsa_idx_prep_mq4_bench(nvml);
        }
    }
    printf("\nDONE.\n");
    return 0;
}
