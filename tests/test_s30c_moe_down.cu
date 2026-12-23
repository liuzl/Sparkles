/*
 * Sprint 30C Accuracy, Fidelity-Proxy, Cold-DRAM Microbench & Sanitizer Gate
 * for Fidelity-Safe MoE `down` Prefill Acceleration (`sm121_nvfp4_prefill.cuh`).
 *
 * Pass `--quick` for fast compute-sanitizer (memcheck / racecheck) runs exercising every kernel.
 */

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "core/sm121_nvfp4_prefill.cuh"

namespace nv4 = sparkles::sm121::nvfp4_prefill;

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

/* 48 MiB L2 flush kernel (2x GB10 24 MiB L2) */
static __global__ void k_flush_l2(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = make_uint4(static_cast<uint32_t>(i) ^ salt, static_cast<uint32_t>(i * 2654435761u), salt, 0u);
    }
}

struct DiffStats {
    double max_abs = 0.0;
    double cosine  = 1.0;
    double rel_l2  = 0.0;
};

static DiffStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    DiffStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = a[i], vb = b[i];
        const double d = std::fabs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        diff2 += d * d;
    }
    s.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    s.rel_l2 = (nb > 0.0) ? std::sqrt(diff2 / nb) : 0.0;
    return s;
}

static std::vector<float> bf16_to_vec(const std::vector<__nv_bfloat16>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
    return out;
}

static float host_e2m1_to_f32(uint8_t nib) {
    static constexpr float lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nib & 0xFu];
}

static float host_ue4m3_to_f32(uint8_t b) {
    b &= 0x7Fu;
    if (b == 0u) return 0.0f;
    const int exp = (b >> 3) & 0xF;
    const int man = b & 0x7;
    if (exp == 0) {
        return std::ldexp(static_cast<float>(man), -9);
    }
    return std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
}

static void fill_rand_nvfp4_swizzled(
    std::mt19937& rng,
    std::vector<uint8_t>& w_data,
    std::vector<uint8_t>& w_scale,
    uint32_t N, uint32_t K,
    int sf_lo = 0x28, int sf_hi = 0x44)
{
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sf_dist(sf_lo, sf_hi);
    w_data.resize(static_cast<size_t>(N) * (K >> 1));
    for (auto& b : w_data) b = static_cast<uint8_t>(byte_dist(rng));
    const uint64_t J = K >> 4;
    w_scale.assign(static_cast<size_t>(N) * J, 0u);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint64_t j = 0; j < J; ++j) {
            w_scale[nv4::swizzled_128x4_scale_offset(r, j, J)] = static_cast<uint8_t>(sf_dist(rng));
        }
    }
}

static std::vector<float> cpu_ref_moe_f32(
    const std::vector<__nv_bfloat16>& h_X,
    const std::vector<int32_t>& h_ids,
    const std::vector<float>& h_wts,
    const std::vector<uint8_t>& h_wg, const std::vector<uint8_t>& h_wgs, const std::vector<float>& h_wg_sc,
    const std::vector<uint8_t>& h_wu, const std::vector<uint8_t>& h_wus, const std::vector<float>& h_wu_sc,
    const std::vector<uint8_t>& h_wd, const std::vector<uint8_t>& h_wds, const std::vector<float>& h_wd_sc,
    uint32_t M, uint32_t top_k, uint32_t E, uint32_t H, uint32_t I,
    double& out_mid_max, double& out_mid_p99, double& out_mid_p50)
{
    const size_t gu_d_e = static_cast<size_t>(I) * (H >> 1);
    const size_t gu_s_e = static_cast<size_t>(I) * (H >> 4);
    const size_t dn_d_e = static_cast<size_t>(H) * (I >> 1);
    const size_t dn_s_e = static_cast<size_t>(H) * (I >> 4);

    auto deq_mat = [&](const uint8_t* wd, const uint8_t* ws, float sc, uint32_t N, uint32_t K) {
        std::vector<float> W(static_cast<size_t>(N) * K);
        const uint64_t J = K >> 4;
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t k = 0; k < K; k += 16u) {
                const float sf = host_ue4m3_to_f32(ws[nv4::swizzled_128x4_scale_offset(r, k >> 4, J)]) * sc;
                const uint8_t* p = wd + static_cast<size_t>(r) * (K >> 1) + (k >> 1);
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint8_t b = p[j];
                    W[static_cast<size_t>(r) * K + k + 2u * j + 0u] = host_e2m1_to_f32(b & 0xFu) * sf;
                    W[static_cast<size_t>(r) * K + k + 2u * j + 1u] = host_e2m1_to_f32(b >> 4) * sf;
                }
            }
        }
        return W;
    };

    std::vector<std::vector<float>> Wg(E), Wu(E), Wd(E);
    for (uint32_t e = 0; e < E; ++e) {
        Wg[e] = deq_mat(h_wg.data() + e * gu_d_e, h_wgs.data() + e * gu_s_e, h_wg_sc[e], I, H);
        Wu[e] = deq_mat(h_wu.data() + e * gu_d_e, h_wus.data() + e * gu_s_e, h_wu_sc[e], I, H);
        Wd[e] = deq_mat(h_wd.data() + e * dn_d_e, h_wds.data() + e * dn_s_e, h_wd_sc[e], H, I);
    }

    std::vector<float> Y(static_cast<size_t>(M) * H, 0.0f);
    std::vector<float> x(H), mid(I), mid_abs_all;
    mid_abs_all.reserve(static_cast<size_t>(M) * top_k * I);
    out_mid_max = 0.0;

    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t k = 0; k < H; ++k) x[k] = __bfloat162float(h_X[static_cast<size_t>(t) * H + k]);
        for (uint32_t s = 0; s < top_k; ++s) {
            const uint32_t e = static_cast<uint32_t>(h_ids[t * top_k + s]);
            const float rw   = h_wts[t * top_k + s];
            const auto& wg = Wg[e];
            const auto& wu = Wu[e];
            const auto& wd = Wd[e];
            for (uint32_t i = 0; i < I; ++i) {
                double g = 0.0, u = 0.0;
                const float* rg = wg.data() + static_cast<size_t>(i) * H;
                const float* ru = wu.data() + static_cast<size_t>(i) * H;
                for (uint32_t k = 0; k < H; ++k) {
                    g += static_cast<double>(rg[k]) * static_cast<double>(x[k]);
                    u += static_cast<double>(ru[k]) * static_cast<double>(x[k]);
                }
                const double sig = 1.0 / (1.0 + std::exp(-g));
                const float mv = static_cast<float>(g * sig * u);
                mid[i] = mv;
                const float am = std::fabs(mv);
                if (am > out_mid_max) out_mid_max = am;
                mid_abs_all.push_back(am);
            }
            for (uint32_t h = 0; h < H; ++h) {
                double acc = 0.0;
                const float* rd = wd.data() + static_cast<size_t>(h) * I;
                for (uint32_t i = 0; i < I; ++i) acc += static_cast<double>(rd[i]) * static_cast<double>(mid[i]);
                Y[static_cast<size_t>(t) * H + h] += static_cast<float>(acc) * rw;
            }
        }
    }
    std::sort(mid_abs_all.begin(), mid_abs_all.end());
    out_mid_p50 = mid_abs_all[static_cast<size_t>(mid_abs_all.size() * 0.50)];
    out_mid_p99 = mid_abs_all[static_cast<size_t>(mid_abs_all.size() * 0.99)];
    return Y;
}

static double read_adaptive_lo_frac(const uint8_t* d_scratch, uint32_t I) {
    uint32_t num_tiles = 0u;
    CUDA_CHECK(cudaMemcpy(&num_tiles, d_scratch, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (num_tiles == 0u) return 0.0;
    std::vector<nv4::MoeTileMeta> tiles(num_tiles);
    CUDA_CHECK(cudaMemcpy(tiles.data(), d_scratch + nv4::align_up_256(4u * sizeof(uint32_t)),
                          num_tiles * sizeof(nv4::MoeTileMeta), cudaMemcpyDeviceToHost));
    const uint32_t n_c64 = I >> 6;
    uint64_t set_bits = 0u;
    for (uint32_t t = 0; t < num_tiles; ++t) {
        set_bits += static_cast<uint64_t>(__builtin_popcount(tiles[t]._pad & ((1u << n_c64) - 1u)));
    }
    return static_cast<double>(set_bits) / static_cast<double>(static_cast<uint64_t>(num_tiles) * n_c64);
}

static bool run_accuracy_case(
    const char* name, float x_std, float outlier_prob, float outlier_scale,
    float row_spike_prob, float row_spike_scale, float quiet_prob, float quiet_scale,
    uint32_t force_bm, bool quick, cudaStream_t stream)
{
    const uint32_t M = quick ? 32u : 64u;
    const uint32_t top_k = 8u, E = 4u, H = 2048u, I = 512u;
    std::mt19937 rng(3001);
    std::normal_distribution<float> nd(0.0f, x_std);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::uniform_int_distribution<int32_t> edist(0, static_cast<int32_t>(E - 1u));

    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * H);
    for (uint32_t t = 0; t < M; ++t) {
        const float r = ud(rng);
        const float rsc = (r < row_spike_prob) ? row_spike_scale
                                               : ((r < row_spike_prob + quiet_prob) ? quiet_scale : 1.0f);
        for (uint32_t k = 0; k < H; ++k) {
            float val = nd(rng) * rsc;
            if (ud(rng) < outlier_prob) val *= outlier_scale;
            h_X[static_cast<size_t>(t) * H + k] = __float2bfloat16_rn(val);
        }
    }
    std::vector<int32_t> h_ids(static_cast<size_t>(M) * top_k);
    std::vector<float>   h_wts(static_cast<size_t>(M) * top_k);
    for (uint32_t t = 0; t < M; ++t) {
        float wsum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            h_ids[t * top_k + k] = (edist(rng) + static_cast<int32_t>(k)) % static_cast<int32_t>(E);
            float w = 0.5f + 0.1f * static_cast<float>(k);
            h_wts[t * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0; k < top_k; ++k) h_wts[t * top_k + k] /= wsum;
    }

    const size_t gu_d_e = static_cast<size_t>(I) * (H >> 1);
    const size_t gu_s_e = static_cast<size_t>(I) * (H >> 4);
    const size_t dn_d_e = static_cast<size_t>(H) * (I >> 1);
    const size_t dn_s_e = static_cast<size_t>(H) * (I >> 4);
    std::vector<uint8_t> h_wg(E * gu_d_e), h_wgs(E * gu_s_e);
    std::vector<uint8_t> h_wu(E * gu_d_e), h_wus(E * gu_s_e);
    std::vector<uint8_t> h_wd(E * dn_d_e), h_wds(E * dn_s_e);
    std::vector<float>   h_sc(E, 0.02f);
    for (uint32_t e = 0; e < E; ++e) {
        std::vector<uint8_t> eg, egs, eu, eus, ed, eds;
        fill_rand_nvfp4_swizzled(rng, eg, egs, I, H);
        fill_rand_nvfp4_swizzled(rng, eu, eus, I, H);
        fill_rand_nvfp4_swizzled(rng, ed, eds, H, I);
        memcpy(h_wg.data() + e * gu_d_e, eg.data(), gu_d_e);
        memcpy(h_wgs.data() + e * gu_s_e, egs.data(), gu_s_e);
        memcpy(h_wu.data() + e * gu_d_e, eu.data(), gu_d_e);
        memcpy(h_wus.data() + e * gu_s_e, eus.data(), gu_s_e);
        memcpy(h_wd.data() + e * dn_d_e, ed.data(), dn_d_e);
        memcpy(h_wds.data() + e * dn_s_e, eds.data(), dn_s_e);
    }

    double mid_max = 0.0, mid_p99 = 0.0, mid_p50 = 0.0;
    auto h_ref = cpu_ref_moe_f32(
        h_X, h_ids, h_wts, h_wg, h_wgs, h_sc, h_wu, h_wus, h_sc, h_wd, h_wds, h_sc,
        M, top_k, E, H, I, mid_max, mid_p99, mid_p50);

    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
    int32_t *d_ids = nullptr;
    float *d_wts = nullptr, *d_sc = nullptr;
    uint8_t *d_wg = nullptr, *d_wgs = nullptr, *d_wu = nullptr, *d_wus = nullptr;
    uint8_t *d_wd = nullptr, *d_wds = nullptr, *d_scratch = nullptr;
    const size_t scratch_b = nv4::moe_prefill_scratch_bytes(M, top_k, E, H, I);

    CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wg, h_wg.size())); CUDA_CHECK(cudaMalloc(&d_wgs, h_wgs.size()));
    CUDA_CHECK(cudaMalloc(&d_wu, h_wu.size())); CUDA_CHECK(cudaMalloc(&d_wus, h_wus.size()));
    CUDA_CHECK(cudaMalloc(&d_wd, h_wd.size())); CUDA_CHECK(cudaMalloc(&d_wds, h_wds.size()));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_b));

    CUDA_CHECK(cudaMemcpyAsync(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_sc, h_sc.data(), E * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wgs, h_wgs.data(), h_wgs.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wus, h_wus.data(), h_wus.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wd, h_wd.data(), h_wd.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wds, h_wds.data(), h_wds.size(), cudaMemcpyHostToDevice, stream));

    nv4::MoeNvfp4WeightsView wv{};
    wv.w_gate = d_wg; wv.w_gate_scale = d_wgs; wv.w_gate_sc = d_sc;
    wv.w_up   = d_wu; wv.w_up_scale   = d_wus; wv.w_up_sc   = d_sc;
    wv.w_down = d_wd; wv.w_down_scale = d_wds; wv.w_down_sc = d_sc;
    wv.E = E; wv.H = H; wv.I = I;
    nv4::MoePrefillScratch sc{d_scratch, scratch_b};

    auto eval_cfg = [&](const char* label, bool ot_gu, bool ot_dn, bool bn256,
                        float ms2, float ot_ms2, float adapt_th, std::vector<float>* out_vec = nullptr) -> DiffStats {
        nv4::MoeLaunchConfig cfg{};
        cfg.force_bm                = force_bm;
        cfg.mid_scale2              = ms2;
        cfg.one_term_gate_up        = ot_gu;
        cfg.one_term_down           = ot_dn;
        cfg.down_bn256              = bn256;
        cfg.one_term_mid_scale2     = ot_ms2;
        cfg.adaptive_down_lo_thresh = adapt_th;
        CUDA_CHECK(cudaMemsetAsync(d_Y, 0, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16), stream));
        CUDA_CHECK((nv4::launch_nvfp4_moe_prefill_2term<
            nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
            d_X, d_ids, d_wts, wv, d_Y, sc, M, top_k, cfg, stream)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_Y(static_cast<size_t>(M) * H);
        CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        auto vf = bf16_to_vec(h_Y);
        if (out_vec) *out_vec = vf;
        auto st = compare_f32(vf, h_ref);
        if (adapt_th > 0.0f) {
            const double lo_pct = 100.0 * read_adaptive_lo_frac(d_scratch, I);
            printf("  %-34s | cos=%.6f relL2=%.5f max_abs=%.3e | lo=%.1f%%\n",
                   label, st.cosine, st.rel_l2, st.max_abs, lo_pct);
        } else {
            printf("  %-34s | cos=%.6f relL2=%.5f max_abs=%.3e\n", label, st.cosine, st.rel_l2, st.max_abs);
        }
        return st;
    };

    printf("\n=== Accuracy: %s (BM=%u | mid p50=%.3f p99=%.2f max=%.2f) ===\n", name, force_bm, mid_p50, mid_p99, mid_max);
    bool ok = true;
    std::vector<float> y_1t_128, y_1t_256;
    eval_cfg("2T-GU + 2T-DN (BN256 s2=0.125)",       false, false, true,  0.125f, 0.0f,  0.0f);
    eval_cfg("1T-GU + 2T-DN (BN256 s2=0.125)",       true,  false, true,  0.125f, 0.0f,  0.0f);
    auto st_1t128 = eval_cfg("1T-GU + 1T-DN (BN128 s2=0.125)", true, true, false, 0.125f, 0.0f, 0.0f, &y_1t_128);
    auto st_1t256 = eval_cfg("1T-GU + 1T-DN (BN256 s2=0.125)", true, true, true,  0.125f, 0.0f, 0.0f, &y_1t_256);
    auto st_1t05  = eval_cfg("1T-GU + 1T-DN (BN256 s2=0.500)", true, true, true,  0.125f, 0.5f, 0.0f);
    auto st_1t10  = eval_cfg("1T-GU + 1T-DN (BN256 s2=1.000)", true, true, true,  0.125f, 1.0f, 0.0f);
    auto st_ad_ov = eval_cfg("1T-GU + Adapt-DN (ovf-only s2=.125)", true, false, true, 0.125f, 0.0f, 1e9f);
    auto st_ad_12 = eval_cfg("1T-GU + Adapt-DN (relL2=.12 s2=.125)", true, false, true, 0.125f, 0.0f, 0.12f);
    auto st_ad_05 = eval_cfg("1T-GU + Adapt-DN (ovf-only s2=.500)", true, false, true, 0.500f, 0.0f, 1e9f);

    auto parity_2cta = compare_f32(y_1t_256, y_1t_128);
    printf("  PARITY 1T BN256 vs BN128           | cos=%.7f max_abs=%.3e\n", parity_2cta.cosine, parity_2cta.max_abs);

    ok &= (parity_2cta.cosine > 0.99999);
    ok &= (st_1t05.cosine > 0.980);
    ok &= (st_1t10.cosine > 0.980);
    ok &= (st_ad_ov.cosine >= st_1t128.cosine - 1e-4);
    ok &= (st_ad_12.cosine >= st_ad_ov.cosine - 1e-4);
    ok &= (st_ad_05.cosine > 0.980);
    (void)st_1t256;

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts)); CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_wg)); CUDA_CHECK(cudaFree(d_wgs));
    CUDA_CHECK(cudaFree(d_wu)); CUDA_CHECK(cudaFree(d_wus));
    CUDA_CHECK(cudaFree(d_wd)); CUDA_CHECK(cudaFree(d_wds));
    CUDA_CHECK(cudaFree(d_scratch));
    return ok;
}

static void run_cold_dram_bench(bool quick, cudaStream_t stream) {
    const uint32_t M = quick ? 256u : 4096u;
    const uint32_t top_k = 8u;
    const uint32_t E = quick ? 32u : 256u;
    const uint32_t H = 2048u, I = 512u;
    printf("\n=== Cold-DRAM Microbench (M=%u, E=%u, H=%u, I=%u, top_k=%u | 48 MiB L2 flush) ===\n", M, E, H, I, top_k);

    std::mt19937 rng(3002);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_int_distribution<int32_t> edist(0, static_cast<int32_t>(E - 1u));

    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * H);
    for (auto& v : h_X) v = __float2bfloat16_rn(nd(rng));
    std::vector<int32_t> h_ids(static_cast<size_t>(M) * top_k);
    std::vector<float>   h_wts(static_cast<size_t>(M) * top_k);
    for (uint32_t t = 0; t < M; ++t) {
        float wsum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            h_ids[t * top_k + k] = (edist(rng) + static_cast<int32_t>(k)) % static_cast<int32_t>(E);
            float w = 0.5f + 0.1f * static_cast<float>(k);
            h_wts[t * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0; k < top_k; ++k) h_wts[t * top_k + k] /= wsum;
    }

    const size_t gu_d_e = static_cast<size_t>(I) * (H >> 1);
    const size_t gu_s_e = static_cast<size_t>(I) * (H >> 4);
    const size_t dn_d_e = static_cast<size_t>(H) * (I >> 1);
    const size_t dn_s_e = static_cast<size_t>(H) * (I >> 4);

    std::vector<uint8_t> eg, egs, eu, eus, ed, eds;
    fill_rand_nvfp4_swizzled(rng, eg, egs, I, H);
    fill_rand_nvfp4_swizzled(rng, eu, eus, I, H);
    fill_rand_nvfp4_swizzled(rng, ed, eds, H, I);
    std::vector<uint8_t> h_wg(E * gu_d_e), h_wgs(E * gu_s_e);
    std::vector<uint8_t> h_wu(E * gu_d_e), h_wus(E * gu_s_e);
    std::vector<uint8_t> h_wd(E * dn_d_e), h_wds(E * dn_s_e);
    for (uint32_t e = 0; e < E; ++e) {
        memcpy(h_wg.data() + e * gu_d_e, eg.data(), gu_d_e);
        memcpy(h_wgs.data() + e * gu_s_e, egs.data(), gu_s_e);
        memcpy(h_wu.data() + e * gu_d_e, eu.data(), gu_d_e);
        memcpy(h_wus.data() + e * gu_s_e, eus.data(), gu_s_e);
        memcpy(h_wd.data() + e * dn_d_e, ed.data(), dn_d_e);
        memcpy(h_wds.data() + e * dn_s_e, eds.data(), dn_s_e);
    }
    std::vector<float> h_sc(E, 0.02f);

    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
    int32_t *d_ids = nullptr;
    float *d_wts = nullptr, *d_sc = nullptr;
    uint8_t *d_wg = nullptr, *d_wgs = nullptr, *d_wu = nullptr, *d_wus = nullptr;
    uint8_t *d_wd = nullptr, *d_wds = nullptr, *d_scratch = nullptr;
    uint4* d_flush = nullptr;
    const size_t flush_u4 = (quick ? (4ull << 20) : (48ull << 20)) / sizeof(uint4);
    const size_t scratch_b = nv4::moe_prefill_scratch_bytes(M, top_k, E, H, I);

    CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wg, h_wg.size())); CUDA_CHECK(cudaMalloc(&d_wgs, h_wgs.size()));
    CUDA_CHECK(cudaMalloc(&d_wu, h_wu.size())); CUDA_CHECK(cudaMalloc(&d_wus, h_wus.size()));
    CUDA_CHECK(cudaMalloc(&d_wd, h_wd.size())); CUDA_CHECK(cudaMalloc(&d_wds, h_wds.size()));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_b));
    CUDA_CHECK(cudaMalloc(&d_flush, flush_u4 * sizeof(uint4)));

    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wgs, h_wgs.data(), h_wgs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wus, h_wus.data(), h_wus.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), h_wd.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wds, h_wds.data(), h_wds.size(), cudaMemcpyHostToDevice));

    nv4::MoeNvfp4WeightsView wv{};
    wv.w_gate = d_wg; wv.w_gate_scale = d_wgs; wv.w_gate_sc = d_sc;
    wv.w_up   = d_wu; wv.w_up_scale   = d_wus; wv.w_up_sc   = d_sc;
    wv.w_down = d_wd; wv.w_down_scale = d_wds; wv.w_down_sc = d_sc;
    wv.E = E; wv.H = H; wv.I = I;
    nv4::MoePrefillScratch sc{d_scratch, scratch_b};

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const int n_wu = quick ? 1 : 2;
    const int n_it = quick ? 2 : 8;
    auto bench_cfg = [&](const char* label, bool ot_gu, bool ot_dn, bool bn256, uint32_t bm,
                         float ot_ms2, float adapt_th, float base_ms) -> float {
        nv4::MoeLaunchConfig cfg{};
        cfg.force_bm                = bm;
        cfg.one_term_gate_up        = ot_gu;
        cfg.one_term_down           = ot_dn;
        cfg.down_bn256              = bn256;
        cfg.one_term_mid_scale2     = ot_ms2;
        cfg.adaptive_down_lo_thresh = adapt_th;
        cfg.skip_bf16_cast          = true;
        for (int i = 0; i < n_wu; ++i) {
            CUDA_CHECK((nv4::launch_nvfp4_moe_prefill_2term<
                nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
                d_X, d_ids, d_wts, wv, d_Y, sc, M, top_k, cfg, stream)));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> times;
        times.reserve(n_it);
        for (int i = 0; i < n_it; ++i) {
            k_flush_l2<<<256, 256, 0, stream>>>(d_flush, flush_u4, static_cast<uint32_t>(i + 1));
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            CUDA_CHECK((nv4::launch_nvfp4_moe_prefill_2term<
                nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
                d_X, d_ids, d_wts, wv, d_Y, sc, M, top_k, cfg, stream)));
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        const float med = (n_it >= 2) ? (0.5f * (times[n_it / 2 - 1] + times[n_it / 2])) : times[0];
        const float delta = (base_ms > 0.0f) ? (med - base_ms) : 0.0f;
        const float proj_32k_37L = delta * 37.0f * 8.0f;
        const float proj_32k_40L = delta * 40.0f * 8.0f;
        printf("  %-36s | %.3f ms/L | delta=%+.3f ms/L | 32K(37L/40L)=%+.1f/%+.1f ms\n",
               label, med, delta, proj_32k_37L, proj_32k_40L);
        return med;
    };

    const float base = bench_cfg("1T-GU + 2T-DN BN256 BM128 (base)", true, false, true,  128u, 0.0f, 0.0f, 0.0f);
    bench_cfg("1T-GU + 2T-DN BN128 BM128",          true, false, false, 128u, 0.0f, 0.0f, base);
    bench_cfg("1T-GU + 1T-DN BN256 BM128 (s2=.5)",  true, true,  true,  128u, 0.5f, 0.0f, base);
    bench_cfg("1T-GU + 1T-DN BN256 BM64 (s2=.5)",   true, true,  true,  64u,  0.5f, 0.0f, base);
    bench_cfg("1T-GU + 1T-DN BN128 BM64 (s2=.5)",   true, true,  false, 64u,  0.5f, 0.0f, base);
    bench_cfg("1T-GU + Adapt-DN BN256 BM128 (ovf)", true, false, true,  128u, 0.0f, 1e9f, base);
    bench_cfg("1T-GU + Adapt-DN BN256 BM64  (ovf)", true, false, true,  64u,  0.0f, 1e9f, base);
    bench_cfg("1T-GU + Adapt-DN BN256 BM128 (.12)", true, false, true,  128u, 0.0f, 0.12f, base);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts)); CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_wg)); CUDA_CHECK(cudaFree(d_wgs));
    CUDA_CHECK(cudaFree(d_wu)); CUDA_CHECK(cudaFree(d_wus));
    CUDA_CHECK(cudaFree(d_wd)); CUDA_CHECK(cudaFree(d_wds));
    CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_flush));
}

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    bool all_ok = true;
    all_ok &= run_accuracy_case("Normal (std=0.35)",                 0.35f, 0.0f,  1.0f,  0.0f,  1.0f,  0.0f, 1.0f, 64u,  quick, stream);
    all_ok &= run_accuracy_case("Normal (std=0.35)",                 0.35f, 0.0f,  1.0f,  0.0f,  1.0f,  0.0f, 1.0f, 128u, quick, stream);
    all_ok &= run_accuracy_case("Heavy-tail (std=0.5, 1% 30x)",      0.5f,  0.01f, 30.0f, 0.0f,  1.0f,  0.0f, 1.0f, 128u, quick, stream);
    all_ok &= run_accuracy_case("Extreme spike (5% rows 10x)",       0.35f, 0.0f,  1.0f,  0.05f, 10.0f, 0.0f, 1.0f, 128u, quick, stream);
    all_ok &= run_accuracy_case("Ultra-wide (50% 0.05x + 5% 12x)",   0.35f, 0.0f,  1.0f,  0.05f, 12.0f, 0.50f,0.05f, 64u, quick, stream);
    run_cold_dram_bench(quick, stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("\nSPRINT 30C UNIT GATE: %s\n", all_ok ? "ALL PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
