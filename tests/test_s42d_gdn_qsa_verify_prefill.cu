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
void qsa_idx_set_v2_override(int mode);
void qsa_s42d_set_verify_v2_override(int mode);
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

static inline float e2m1_decode(uint8_t nib) {
    static constexpr float kTab[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return kTab[nib & 15u];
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
 * AXIS 1A: QSA MQ2-P2T v2 Parity + 32K..256K Benchmark
 * ============================================================================ */
static void run_qsa_mq2_parity_case(
    const char* tag, uint32_t pos0, uint32_t t_off, uint32_t T_sparse, bool paged, float overlap_frac)
{
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, k_blocks = 512u;
    const uint32_t max_pos = pos0 + t_off + T_sparse;
    const uint32_t n_pages = (max_pos + 16u) >> 4;
    const uint32_t kv_slots = n_pages * 16u * Hkv;
    const uint32_t T_tot = t_off + T_sparse;

    uint32_t seed = 0x42D10001u ^ (pos0 * 131u + T_sparse * 17u);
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

    qwen4::qsa_sparse_mq1_set_f16pv_override(2);
    qwen4::qsa_s38d_set_mq1_sched_override(3);
    qwen4::qsa_s38d_set_mq2_p2t_override(0);
    qwen4::qsa_s38d_set_mq4_p2t_override(0);
    CUDA_CHECK(cudaMemsetAsync(d_o1, 0, h_q.size() * sizeof(__half), stream));
    bool ok1 = qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
        d_o1, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
        d_sel, k_blocks, H, Hkv, D, pos0, t_off, T_sparse, true, stream, d_pt);

    qwen4::qsa_s38d_set_mq2_p2t_override(7);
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
        fprintf(stderr, "QSA MQ2 PARITY FAIL on %s: rel_l2=%.2e max=%.2e nan=%d\n", tag, e12.rel_l2, e12.max_abs, e12.n_nan);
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

static void run_qsa_mq2_bench(const NvmlEnergy& nvml) {
    printf("\n==================== S42D AXIS 1A: QSA MQ2-P2T SCALING BENCH ====================\n");
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, k_blocks = 512u;
    constexpr uint32_t MAX_KV = 262144u;
    constexpr uint32_t T_MAX  = 8192u;
    const uint32_t n_pages  = (MAX_KV + 15u) >> 4;
    const uint32_t kv_slots = n_pages * 16u * Hkv;

    uint32_t seed = 0x42D20001u;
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
    double sum32k_m5 = 0.0, sum32k_j5 = 0.0;
    double sum32k_m7 = 0.0, sum32k_j7 = 0.0;
    for (size_t ci = 0; ci < ctxs.size(); ++ci) {
        const auto& c = ctxs[ci];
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

        auto bench_mode = [&](int mq2_m) -> std::pair<double,double> {
            qwen4::qsa_sparse_mq1_set_f16pv_override(2);
            qwen4::qsa_s38d_set_mq1_sched_override(3);
            qwen4::qsa_s38d_set_mq2_p2t_override(mq2_m);
            qwen4::qsa_s38d_set_mq4_p2t_override(0);
            for (int w = 0; w < 2; ++w) {
                qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_out, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
                    d_sel, k_blocks, H, Hkv, D, c.pos0, c.t_off, c.T, true, stream, d_pt);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int iters = (c.pos0 >= 122880u) ? 16 : 24;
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
            return {(ms / iters) * 10.0, ((double)(mj1 - mj0) / 1000.0 / iters) * 10.0};
        };

        /* 3x interleaved A/B */
        double a_ms = 0.0, a_j = 0.0, b_ms = 0.0, b_j = 0.0;
        for (int r = 0; r < 3; ++r) {
            auto ra = bench_mode(5); a_ms += ra.first; a_j += ra.second;
            auto rb = bench_mode(7); b_ms += rb.first; b_j += rb.second;
        }
        a_ms /= 3.0; a_j /= 3.0; b_ms /= 3.0; b_j /= 3.0;
        printf("  %-15s | m5(CTA)=%6.2fms (%5.2fJ) | m7(PAIR)=%6.2fms (%5.2fJ) | delta=%+6.2fms (%+5.2fJ)\n",
               c.name, a_ms, a_j, b_ms, b_j, b_ms - a_ms, b_j - a_j);
        if (ci < 4) { sum32k_m5 += a_ms; sum32k_j5 += a_j; sum32k_m7 += b_ms; sum32k_j7 += b_j; }
    }
    printf("  ==> 32K total (ch0..ch3 x 10L): m5=%.2f ms (%.2f J) vs m7=%.2f ms (%.2f J) | DELTA = %+.2f ms (%+.2f J)\n",
           sum32k_m5, sum32k_j5, sum32k_m7, sum32k_j7, sum32k_m7 - sum32k_m5, sum32k_j7 - sum32k_j5);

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
 * AXIS 1B: QSA Indexer tiled16_v2 Parity + 32K/64K Benchmark
 * ============================================================================ */
static void run_qsa_idx_suite(bool parity_only, const NvmlEnergy& nvml) {
    printf("\n==================== S42D AXIS 1B: QSA INDEXER tiled16_v2 ====================\n");
    constexpr uint32_t Hi = 4u, Di = 128u;
    const uint32_t T = parity_only ? 256u : 8192u;
    constexpr uint32_t MAX_BLK = 16384u;
    uint32_t seed = 0x42D30001u;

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
        qwen4::qsa_idx_set_v2_override(9); /* legacy v3.16 reference */
        qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel_ref, d_sp, d_iq, d_bk, d_bks, d_scr, scr_bytes, T, 24576u, stream, pt_arg);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_sref.data(), d_sel_ref, h_sref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int mode : {1}) {
            qwen4::qsa_idx_set_v2_override(mode);
            CUDA_CHECK(cudaMemsetAsync(d_sel, 0, h_scur.size() * sizeof(int32_t), stream));
            qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel, d_sp, d_iq, d_bk, d_bks, d_scr, scr_bytes, T, 24576u, stream, pt_arg);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(h_scur.data(), d_sel, h_scur.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            size_t diff = 0;
            for (size_t i = 0; i < h_sref.size(); ++i) if (h_sref[i] != h_scur[i]) diff++;
            if (diff > 0) { fprintf(stderr, "IDX PARITY FAIL paged=%d mode=%d diff=%zu\n", paged, mode, diff); std::exit(1); }
            printf("  [IDX PARITY paged=%d mode=%2d] PASS BIT-EXACT (0/%zu mismatches)\n", paged, mode, h_sref.size());
        }
    }

    if (!parity_only) {
        auto run_bench_dist = [&](const char* dist_name) {
            printf("  --- Distribution: %s ---\n", dist_name);
            uint32_t pos_list[5] = {0u, 8192u, 16384u, 24576u, 57344u};
            const int modes[2] = {9, 1};
            double avg_ms[2][5] = {};
            double avg_j[2][5]  = {};
            /* 3x interleaved A/B: mode=9 (v3.16 baseline) vs mode=1 (Track 42D default: OPT_V3 + reg sort + CTA_COORD) */
            for (int r = 0; r < 3; ++r) {
                for (int p = 0; p < 5; ++p) {
                    for (int mi = 0; mi < 2; ++mi) {
                        qwen4::qsa_idx_set_v2_override(modes[mi]);
                        for (int w = 0; w < 2; ++w)
                            qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel, d_sp, d_iq, d_bk, d_bks, d_scr, scr_bytes, T, pos_list[p], stream, d_pt_idx);
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        const int iters = 30;
                        unsigned long long mj0 = nvml.read_mj();
                        CUDA_CHECK(cudaEventRecord(e0, stream));
                        for (int i = 0; i < iters; ++i)
                            qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel, d_sp, d_iq, d_bk, d_bks, d_scr, scr_bytes, T, pos_list[p], stream, d_pt_idx);
                        CUDA_CHECK(cudaEventRecord(e1, stream));
                        CUDA_CHECK(cudaEventSynchronize(e1));
                        unsigned long long mj1 = nvml.read_mj();
                        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                        avg_ms[mi][p] += (ms / iters) / 3.0;
                        avg_j[mi][p]  += ((double)(mj1 - mj0) / 1000.0 / iters) / 3.0;
                    }
                }
            }
            for (int mi = 0; mi < 2; ++mi) {
                double sum32k_ms = 0.0, sum32k_j = 0.0;
                printf("  [tiled16 mode=%2d]", modes[mi]);
                for (int p = 0; p < 5; ++p) {
                    if (p < 4) { sum32k_ms += avg_ms[mi][p] * 10.0; sum32k_j += avg_j[mi][p] * 10.0; }
                    printf(" | p%u=%.3fms", pos_list[p] / 1024u, avg_ms[mi][p]);
                }
                printf(" || 32K(40x)=%.2f ms | %.2f J\n", sum32k_ms, sum32k_j);
            }
            double s9 = 0.0, s1 = 0.0, j9 = 0.0, j1 = 0.0;
            for (int p = 0; p < 4; ++p) { s9 += avg_ms[0][p] * 10.0; s1 += avg_ms[1][p] * 10.0; j9 += avg_j[0][p] * 10.0; j1 += avg_j[1][p] * 10.0; }
            printf("  ==> DELTA (m1 vs m9): 32K=%+.2f ms (%+.2f J) | p56=%+.3f ms\n", s1 - s9, j1 - j9, avg_ms[1][4] - avg_ms[0][4]);
        };
        run_bench_dist("Uniform (worst-case compactions)");

        /* Realistic Qwen4 sink + recency block_scale distribution */
        for (uint32_t b = 0; b < MAX_BLK; ++b) {
            float sc = 0.015f;
            if (b < 256u) sc = 0.055f;
            else if (b > MAX_BLK - 512u) sc = 0.045f;
            h_bks[b] = sc;
        }
        CUDA_CHECK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));
        run_bench_dist("Sink+Recency (realistic)");
    }
    qwen4::qsa_idx_set_v2_override(-1);
    CUDA_CHECK(cudaFree(d_iq)); CUDA_CHECK(cudaFree(d_bk)); CUDA_CHECK(cudaFree(d_bks));
    CUDA_CHECK(cudaFree(d_sel_ref)); CUDA_CHECK(cudaFree(d_sel)); CUDA_CHECK(cudaFree(d_sp));
    CUDA_CHECK(cudaFree(d_scr)); CUDA_CHECK(cudaFree(d_pt_idx));
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

/* ============================================================================
 * AXIS 2: QSA Batch Verify (B=4 W=8 ctx=18000 & B=8 W=4 ctx=18000) Parity + Bench
 * ============================================================================ */
static void run_qsa_batch_verify_case(
    const char* tag, uint32_t B, uint32_t W, uint32_t ctx_pos, uint32_t splits,
    bool paged, bool parity_only, const NvmlEnergy& nvml, bool use_k1_api = false)
{
    (void)nvml;
    const uint32_t mask_bits = use_k1_api ? 4u : 8u;
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, ratio = 4u, k_blocks = 512u;
    const uint32_t max_pos = ctx_pos + W;
    const uint32_t pages_per_seq = (max_pos + 16u) >> 4;
    const uint32_t total_pages = B * pages_per_seq;
    const uint32_t kv_slots_per_seq = pages_per_seq * 16u * Hkv;
    const uint32_t total_kv_slots = total_pages * 16u * Hkv;
    const uint32_t union_stride = W * k_blocks + 4u;
    const float scale = 1.0f / std::sqrt((float)D);

    uint32_t seed = 0x42D40001u ^ (B * 31u + W * 131u + (paged ? 7u : 0u));
    std::vector<int32_t> h_pts((size_t)B * pages_per_seq);
    for (uint32_t i = 0; i < total_pages; ++i) h_pts[i] = (int32_t)i;
    if (paged) {
        for (uint32_t i = total_pages - 1; i > 0; --i)
            std::swap(h_pts[i], h_pts[xorshift32(seed) % (i + 1u)]);
    }

    qwen4::BatchDecodeControl h_ctrl{};
    for (uint32_t s = 0; s < B; ++s) {
        h_ctrl.slot_ids[s] = s;
        h_ctrl.pos[s] = ctx_pos - s * 17u; /* slightly staggered positions */
    }

    std::vector<float> h_q((size_t)W * B * H * D), h_gate((size_t)W * B * H * D);
    for (size_t i = 0; i < h_q.size(); ++i) {
        h_q[i]    = rand_uniform(seed, -0.35f, 0.35f);
        h_gate[i] = rand_uniform(seed, -1.5f, 1.5f);
    }

    /* Realistic union_packed for W verify steps (typical ~80% overlap -> ~750 union blocks for W=8, ~620 for W=4) */
    std::vector<uint32_t> h_union_packed((size_t)B * union_stride, 0u);
    std::vector<uint32_t> h_union_cnt(B, 0u);
    const uint32_t target_ucnt = (ctx_pos < 2048u) ? 0xFFFFFFFFu : ((W == 8u) ? 768u : 640u);
    for (uint32_t s = 0; s < B; ++s) {
        h_union_cnt[s] = target_ucnt;
        if (target_ucnt != 0xFFFFFFFFu) {
            uint32_t max_blk = (h_ctrl.pos[s] + W) / ratio;
            for (uint32_t u = 0; u < target_ucnt; ++u) {
                uint32_t blk = (uint32_t)((uint64_t)u * max_blk / target_ucnt);
                uint32_t msk = ((u < 400u) ? ((1u << W) - 1u) : (1u << (u % W)) | (1u << ((u + 1u) % W)));
                h_union_packed[(size_t)s * union_stride + u] = (blk << mask_bits) | (msk & ((1u << W) - 1u));
            }
        }
    }

    std::vector<uint8_t> h_kc((size_t)total_kv_slots * 128u), h_vc((size_t)total_kv_slots * 128u);
    std::vector<uint8_t> h_kbs((size_t)total_kv_slots * 16u), h_vbs((size_t)total_kv_slots * 16u);
    std::vector<float>   h_ksc(total_kv_slots, 0.01f), h_vsc(total_kv_slots, 0.01f);

    if (parity_only) {
        /* Fill exact quantized NVFP4 rows for parity check */
        std::vector<float> tmp(D);
        for (uint32_t s = 0; s < total_kv_slots; ++s) {
            for (uint32_t d = 0; d < D; ++d) tmp[d] = rand_uniform(seed, -0.6f, 0.6f);
            quant_nvfp4_row(tmp.data(), &h_kc[(size_t)s * 128u], &h_kbs[(size_t)s * 16u], h_ksc[s]);
            for (uint32_t d = 0; d < D; ++d) tmp[d] = rand_uniform(seed, -0.6f, 0.6f);
            quant_nvfp4_row(tmp.data(), &h_vc[(size_t)s * 128u], &h_vbs[(size_t)s * 16u], h_vsc[s]);
        }
    } else {
        for (size_t i = 0; i < h_kc.size(); ++i) { h_kc[i] = 0x35; h_vc[i] = 0x24; }
        for (size_t i = 0; i < h_kbs.size(); ++i) { h_kbs[i] = 0x38; h_vbs[i] = 0x38; }
    }

    float *d_out = nullptr, *d_part = nullptr, *d_q = nullptr, *d_gate = nullptr;
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
    float *d_ksc = nullptr, *d_vsc = nullptr;
    uint32_t *d_up = nullptr, *d_uc = nullptr;
    int32_t *d_pts = nullptr;
    qwen4::BatchDecodeControl* d_ctrl = nullptr;

    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part, (size_t)W * B * H * splits * 258u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size()));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size()));
    CUDA_CHECK(cudaMalloc(&d_ksc, h_ksc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vsc, h_vsc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kbs, h_kbs.size()));
    CUDA_CHECK(cudaMalloc(&d_vbs, h_vbs.size()));
    CUDA_CHECK(cudaMalloc(&d_up, h_union_packed.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_uc, h_union_cnt.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ctrl, sizeof(qwen4::BatchDecodeControl)));
    if (paged) CUDA_CHECK(cudaMalloc(&d_pts, h_pts.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vsc, h_vsc.data(), h_vsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vbs, h_vbs.data(), h_vbs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_union_packed.data(), h_union_packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uc, h_union_cnt.data(), h_union_cnt.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctrl, &h_ctrl, sizeof(qwen4::BatchDecodeControl), cudaMemcpyHostToDevice));
    if (paged) CUDA_CHECK(cudaMemcpy(d_pts, h_pts.data(), h_pts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    const uint64_t kv_stride_b = (uint64_t)kv_slots_per_seq * 128ull;
    const uint64_t kvs_stride  = (uint64_t)kv_slots_per_seq;
    const uint64_t kvbs_stride = (uint64_t)kv_slots_per_seq * 16ull;

    cudaStream_t stream;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    auto do_launch = [&]() -> bool {
        if (use_k1_api) {
            return qwen4::launch_qsa_attention_batch_verify_k1(
                false, d_out, d_part, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc,
                d_up, d_uc, H, Hkv, D, B, W, d_ctrl, ratio, union_stride, splits, scale,
                kv_stride_b, kvs_stride, stream,
                paged ? d_pts : nullptr, paged ? pages_per_seq : 0u,
                true, d_kbs, d_vbs, kvbs_stride);
        }
        return qwen4::launch_qsa_attention_batch_verify(
            false, d_out, d_part, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc,
            d_up, d_uc, H, Hkv, D, B, W, d_ctrl, ratio, union_stride, splits, scale,
            kv_stride_b, kvs_stride, stream,
            paged ? d_pts : nullptr, paged ? pages_per_seq : 0u,
            true, d_kbs, d_vbs, kvbs_stride);
    };

    CUDA_CHECK(cudaMemsetAsync(d_out, 0, h_q.size() * sizeof(float), stream));
    bool ok = do_launch();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!ok) { fprintf(stderr, "QSA verify launch failed on %s\n", tag); std::exit(1); }

    if (parity_only) {
        /* Test default v2_nvfp4 (mode=1, split-u4) against exact CPU FP64 reference */
        for (int vm : {1}) {
            qwen4::qsa_s42d_set_verify_v2_override(vm);
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, h_q.size() * sizeof(float), stream));
            bool ok_v = do_launch();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (!ok_v) { fprintf(stderr, "QSA verify v2(%d) launch failed on %s\n", vm, tag); std::exit(1); }
            std::vector<float> h_out(h_q.size());
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            static std::vector<float> h_ref;
            if (vm == 1) {
                h_ref.assign(h_q.size(), 0.0f);
                for (uint32_t s = 0; s < B; ++s) {
                    const uint32_t ucnt = h_union_cnt[s];
                    const bool is_dense = (ucnt == 0xFFFFFFFFu);
                    const uint32_t p0 = h_ctrl.pos[s];
                    const uint32_t n_tot = is_dense ? (p0 + W) : (ucnt * ratio);
                    for (uint32_t w = 0; w < W; ++w) {
                        const uint32_t row = w * B + s;
                        const uint32_t pos_w = p0 + w;
                        for (uint32_t h = 0; h < H; ++h) {
                            const uint32_t kh = h / 8u;
                            const float* qp = &h_q[((size_t)row * H + h) * D];
                            const float* gp = &h_gate[((size_t)row * H + h) * D];
                            double mmax = -1e30;
                            std::vector<double> scores(n_tot, -1e30);
                            std::vector<uint32_t> ppos(n_tot, 0u);
                            for (uint32_t jj = 0; jj < n_tot; ++jj) {
                                uint32_t p = 0u; bool ok_j = false;
                                if (is_dense) { p = jj; ok_j = (p <= pos_w); }
                                else {
                                    uint32_t pk = h_union_packed[(size_t)s * union_stride + (jj / ratio)];
                                    p = (pk >> mask_bits) * ratio + (jj % ratio);
                                    ok_j = (((pk >> w) & 1u) != 0u) && (p <= pos_w);
                                }
                                if (!ok_j) continue;
                                uint32_t pp = paged ? ((uint32_t)h_pts[(size_t)s * pages_per_seq + (p >> 4)] * 16u + (p & 15u))
                                                    : (s * pages_per_seq * 16u + p);
                                ppos[jj] = pp;
                                uint64_t sl = (uint64_t)pp * Hkv + kh;
                                double dot = 0.0;
                                float ksc = h_ksc[sl];
                                for (uint32_t d = 0; d < D; ++d) {
                                    uint8_t byte = h_kc[sl * 128u + (d >> 1)];
                                    uint8_t nib = (d & 1u) ? (byte >> 4) : (byte & 15u);
                                    float bs = ue4m3_decode(h_kbs[sl * 16u + (d >> 4)]);
                                    dot += (double)qp[d] * (double)(e2m1_decode(nib) * bs * ksc);
                                }
                                double sc = dot * (double)scale;
                                scores[jj] = sc;
                                if (sc > mmax) mmax = sc;
                            }
                            double denom = 0.0;
                            std::vector<double> acc(D, 0.0);
                            for (uint32_t jj = 0; jj < n_tot; ++jj) {
                                if (scores[jj] < -1e20) continue;
                                double w_j = std::exp(scores[jj] - mmax);
                                denom += w_j;
                                uint64_t sl = (uint64_t)ppos[jj] * Hkv + kh;
                                float vsc = h_vsc[sl];
                                for (uint32_t d = 0; d < D; ++d) {
                                    uint8_t byte = h_vc[sl * 128u + (d >> 1)];
                                    uint8_t nib = (d & 1u) ? (byte >> 4) : (byte & 15u);
                                    float bs = ue4m3_decode(h_vbs[sl * 16u + (d >> 4)]);
                                    acc[d] += w_j * (double)(e2m1_decode(nib) * bs * vsc);
                                }
                            }
                            for (uint32_t d = 0; d < D; ++d) {
                                double sig = 1.0 / (1.0 + std::exp(-(double)gp[d]));
                                h_ref[((size_t)row * H + h) * D + d] = (float)((denom > 0.0 ? (acc[d] / denom) : 0.0) * sig);
                            }
                        }
                    }
                }
            }
            auto er = compare_f32(h_out.data(), h_ref.data(), h_ref.size());
            printf("  [VERIFY PARITY %-22s m=%d] rel_l2=%.2e max=%.2e nan=%d\n", tag, vm, er.rel_l2, er.max_abs, er.n_nan);
            if (er.n_nan > 0 || er.rel_l2 > 5e-4) {
                fprintf(stderr, "QSA VERIFY PARITY FAIL on %s m=%d: rel_l2=%.2e max=%.2e nan=%d\n", tag, vm, er.rel_l2, er.max_abs, er.n_nan);
                std::exit(1);
            }
        }
        qwen4::qsa_s42d_set_verify_v2_override(-1);
    } else {
        auto bench_vm = [&](int vm) -> double {
            qwen4::qsa_s42d_set_verify_v2_override(vm);
            for (int w = 0; w < 8; ++w) do_launch();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int iters = 120;
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) do_launch();
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            return (ms / iters) * 10.0; /* ms per 10L cycle */
        };
        double t0 = 0.0, t1 = 0.0;
        for (int r = 0; r < 3; ++r) {
            t0 += bench_vm(0);
            t1 += bench_vm(1);
        }
        t0 /= 3.0; t1 /= 3.0;
        printf("  [VERIFY 3xAB %-22s] old=%.3f | v2(split-u4)=%.3f (%+.3f ms/cyc, %.2fx)\n",
               tag, t0, t1, t1 - t0, t0 / t1);
        qwen4::qsa_s42d_set_verify_v2_override(-1);
    }

    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_part));
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
    CUDA_CHECK(cudaFree(d_ksc)); CUDA_CHECK(cudaFree(d_vsc));
    CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
    CUDA_CHECK(cudaFree(d_up)); CUDA_CHECK(cudaFree(d_uc));
    CUDA_CHECK(cudaFree(d_ctrl));
    if (d_pts) CUDA_CHECK(cudaFree(d_pts));
}

/* ============================================================================
 * AXIS 3: GDN Prefill (conv_wy_v4 + rec_v3) Parity + 32K Bench
 * ============================================================================ */
static void run_gdn_suite(bool parity_only, const NvmlEnergy& nvml) {
    printf("\n==================== S42D AXIS 3: GDN PREFILL SUITE ====================\n");
    constexpr uint32_t Hk = 16u, Hv = 32u, Dl = 128u;
    constexpr uint32_t C  = (2u * Hk + Hv) * Dl;
    constexpr uint32_t Vd = Hv * Dl;
    const uint32_t T = parity_only ? 512u : 8192u;
    const uint32_t strip_toks = 256u;
    const uint32_t max_ch = 16u;

    uint32_t seed = 0x42D50001u;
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
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    auto run_pipe = [&](int cm, int rm) {
        qwen4::gdn_s38d_set_fuse_prep_wy_override(1);
        qwen4::gdn_s40c_set_conv_mode_override(cm);
        qwen4::gdn_s38d_set_rec_v2_override(rm);
        qwen4::gdn_s38d_set_discard_qk_override(0);
        for (uint32_t t0 = 0; t0 < T; t0 += strip_toks) {
            uint32_t st_T  = std::min(strip_toks, T - t0);
            uint32_t st_ch = (st_T + 31u) >> 5;
            qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(
                true, d_qkv_strip, d_raw, nullptr, nullptr, d_hist, d_convw, t0, st_T, Hk, Hv, stream);
            qwen4::launch_gdn_wy_tc_f16(
                d_out_all + (uint64_t)t0 * Vd, d_state, d_qkv_strip,
                d_ga + (uint64_t)t0 * Hv, d_gb + (uint64_t)t0 * Hv,
                d_negA, d_dt, d_gram, d_W, d_U0, d_QK_dec, d_G,
                st_ch, st_T, Hk, Hv, true, stream);
        }
    };

    /* Reference: c3 + r1 (v3.18.0 reference) */
    CUDA_CHECK(cudaMemcpyAsync(d_state, d_state_init, h_st0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    run_pipe(3, 1);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__half> h_ref_o((size_t)T * Vd), h_cur_o((size_t)T * Vd);
    std::vector<float>  h_ref_s(h_st0.size()), h_cur_s(h_st0.size());
    CUDA_CHECK(cudaMemcpy(h_ref_o.data(), d_out_all, h_ref_o.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_s.data(), d_state, h_ref_s.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpyAsync(d_state, d_state_init, h_st0.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    run_pipe(4, 2);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_cur_o.data(), d_out_all, h_cur_o.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cur_s.data(), d_state, h_cur_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    auto eo = compare_f16(h_cur_o.data(), h_ref_o.data(), h_ref_o.size());
    auto es = compare_f32(h_cur_s.data(), h_ref_s.data(), h_ref_s.size());
    printf("  [GDN PARITY c4_r2 vs c3_r1] out_max=%.2e state_max=%.2e nan=%d\n", eo.max_abs, es.max_abs, eo.n_nan + es.n_nan);
    if (eo.max_abs > 0.0 || es.max_abs > 0.0 || eo.n_nan > 0 || es.n_nan > 0) {
        fprintf(stderr, "GDN BIT-EXACT PARITY FAIL!\n");
        std::exit(1);
    }

    if (!parity_only) {
        for (int w = 0; w < 3; ++w) run_pipe(4, 2);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int iters = 16;
        unsigned long long mj0 = nvml.read_mj();
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) run_pipe(4, 2);
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        unsigned long long mj1 = nvml.read_mj();
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        /* 30 GDN layers x 4 chunks (32K) = 120x 8K calls */
        printf("  [GDN BENCH c4_r2] %.3f ms/8K | %.2f ms/32K (120x) | %.2f J\n",
               ms / iters, (ms / iters) * 120.0, ((double)(mj1 - mj0) / 1000.0 / iters) * 120.0);
    }

    qwen4::gdn_s38d_set_fuse_prep_wy_override(-1);
    qwen4::gdn_s40c_set_conv_mode_override(-1);
    qwen4::gdn_s38d_set_rec_v2_override(-1);
    qwen4::gdn_s38d_set_discard_qk_override(-1);
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_raw)); CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_convw));
    CUDA_CHECK(cudaFree(d_ga)); CUDA_CHECK(cudaFree(d_gb)); CUDA_CHECK(cudaFree(d_negA)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_state)); CUDA_CHECK(cudaFree(d_state_init)); CUDA_CHECK(cudaFree(d_qkv_strip));
    CUDA_CHECK(cudaFree(d_out_all)); CUDA_CHECK(cudaFree(d_gram)); CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_U0)); CUDA_CHECK(cudaFree(d_QK_dec)); CUDA_CHECK(cudaFree(d_G));
}

int main(int argc, char** argv) {
    bool parity_only = false;
    bool run_mq2 = true, run_idx = true, run_ver = true, run_gdn = true;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--parity-only") == 0) parity_only = true;
        else if (strcmp(argv[i], "--only-mq2") == 0) { run_mq2 = true; run_idx = run_ver = run_gdn = false; }
        else if (strcmp(argv[i], "--only-idx") == 0) { run_idx = true; run_mq2 = run_ver = run_gdn = false; }
        else if (strcmp(argv[i], "--only-verify") == 0) { run_ver = true; run_mq2 = run_idx = run_gdn = false; }
        else if (strcmp(argv[i], "--only-gdn") == 0) { run_gdn = true; run_mq2 = run_idx = run_ver = false; }
    }
    NvmlEnergy nvml;
    if (run_mq2) {
        printf("\n==================== S42D AXIS 1A: QSA MQ2-P2T PARITY ====================\n");
        run_qsa_mq2_parity_case("ch0_2048_T32_paged_ov92",    0u, 2048u, 32u, true,  0.92f);
        run_qsa_mq2_parity_case("ch0_4096_T31_paged_ov75",    0u, 4096u, 31u, true,  0.75f);
        run_qsa_mq2_parity_case("ch1_8195_T33_paged_ov00", 8195u,    0u, 33u, true,  0.00f);
        run_qsa_mq2_parity_case("ch1_8192_T32_paged_ov100",8192u,    0u, 32u, true,  1.00f);
        run_qsa_mq2_parity_case("ch2_16385_T31_contig_ov51",16385u,  0u, 31u, false, 0.51f);
        run_qsa_mq2_parity_case("ch7_57344_T31_paged_ov72",57344u,   0u, 31u, true,  0.72f);
        if (!parity_only) run_qsa_mq2_bench(nvml);
    }
    if (run_idx) {
        run_qsa_idx_suite(parity_only, nvml);
    }
    if (run_ver) {
        printf("\n==================== S42D AXIS 2: QSA BATCH VERIFY ====================\n");
        run_qsa_batch_verify_case("B4_W8_ctx18000_paged",  4u, 8u, parity_only ? 2400u : 18000u, 16u, true,  parity_only, nvml);
        run_qsa_batch_verify_case("B4_W8_ctx18000_contig", 4u, 8u, parity_only ? 2400u : 18000u, 16u, false, parity_only, nvml);
        run_qsa_batch_verify_case("B4_W8_dense_ctx512",    4u, 8u, 512u,                         16u, true,  parity_only, nvml);
        run_qsa_batch_verify_case("B8_W4_ctx18000_paged",  8u, 4u, parity_only ? 2400u : 18000u,  8u, true,  parity_only, nvml);
        run_qsa_batch_verify_case("B8_K1_4_ctx18000_paged",8u, 4u, parity_only ? 2400u : 18000u,  8u, true,  parity_only, nvml, true);
    }
    if (run_gdn) {
        run_gdn_suite(parity_only, nvml);
    }
    printf("\nALL S42D TESTS PASSED.\n");
    return 0;
}
