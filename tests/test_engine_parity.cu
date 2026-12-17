/*
 * Comprehensive numerical parity & integration test suite for the standalone
 * Qwen/Qwen4-35B-A3B GB10 CUDA inference engine.
 *
 * Verifies against an independent FP64 CPU reference:
 *   1. BF16, FP8_ROW, and NVFP4 (adjacent-nibble E2M1 + swizzled 128x4 UE4M3 scales)
 *      decode GEMV (T=1,2,4) & prefill GEMM (T=16).
 *   2. Full 4-layer Qwen4 forward pass (HC, PLE with EOS reset, GDN, QSA dense -> sparse
 *      transition > budget, MoE top-k + shared expert, final HC, LM head).
 *   3. Q4GB10 v1 binary serialization + qwen4_engine_load() with Recipe B mixed precision
 *      (NVFP4 + FP8_ROW + BF16), norm +1 fold flag, A_log -exp flag, and HF/tiled GDN V-head.
 *   4. CUDA Graph vs Eager bit-exact decode parity across dense -> sparse QSA transition.
 *   5. Built-in 1-layer MTP parity + speculative decoding (--mtp 1,2,3) rollback verification.
 */

#include "q4gb10_format.h"
#include "qwen4_config.h"
#include "qwen4_kernels.h"
#include "qwen4_tokenizer.h"
#include "steering_svec.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <unistd.h>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <cassert>

/* ============================================================================
 * Host Quantization / Dequantization Reference Helpers (Exact Q4GB10 v1)
 * ============================================================================ */

static inline uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t u;
    memcpy(&u, &b, 2);
    return u;
}

static inline float bf16_bits_to_f32_host(uint16_t u) {
    uint32_t w = (uint32_t)u << 16;
    float f;
    memcpy(&f, &w, 4);
    return f;
}

static inline float e4m3_code_to_f32(uint8_t c) {
    int sign = (c >> 7) & 1;
    int exp  = (c >> 3) & 0xF;
    int man  = c & 0x7;
    if (exp == 0xF && man == 0x7) return NAN;
    float val;
    if (exp == 0) val = (float)man / 512.0f;
    else          val = (1.0f + (float)man / 8.0f) * ldexpf(1.0f, exp - 7);
    return sign ? -val : val;
}

static inline uint8_t f32_to_e4m3_code(float v) {
    __nv_fp8_e4m3 f(v);
    return f.__x;
}

static inline float e2m1_nibble_to_f32(uint8_t q) {
    static const float L[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = L[q & 7u];
    return (q & 8u) ? -v : v;
}

static inline uint8_t f32_to_e2m1_nibble(float v) {
    uint8_t s = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    static const float L[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t best = 0;
    float best_err = fabsf(a - L[0]);
    for (uint8_t i = 1; i < 8; ++i) {
        float err = fabsf(a - L[i]);
        if (err < best_err || (err == best_err && (i & 1u) == 0u)) {
            best_err = err;
            best = i;
        }
    }
    return s | best;
}

/* Host quantized matrix container + exact dequantized FP32 mirror for CPU oracle */
struct HostMatrix {
    uint32_t dtype = Q4GB10_DTYPE_BF16;
    uint32_t rank = 2;
    uint64_t logical_dims[4] = {0, 0, 0, 0};
    uint64_t stored_dims[4]  = {0, 0, 0, 0};
    uint32_t flags = 0;

    std::vector<uint8_t> data;
    std::vector<uint8_t> block_scales;
    std::vector<float>   scales;
    std::vector<float>   dequant_f32; /* Exact dequantized logical [E?, N, K] */

    WeightTensor upload(std::vector<void*>& dev_ptrs) const {
        WeightTensor wt{};
        wt.dtype = dtype;
        wt.rank = rank;
        for (int i = 0; i < 4; ++i) {
            wt.logical_dims[i] = logical_dims[i];
            wt.stored_dims[i]  = stored_dims[i];
        }
        wt.flags = flags;
        wt.data_bytes = data.size();
        wt.block_scale_bytes = block_scales.size();
        wt.scale_bytes = scales.size() * sizeof(float);
        if (!data.empty()) {
            assert(cudaMalloc(&wt.data, data.size()) == cudaSuccess);
            assert(cudaMemcpy(wt.data, data.data(), data.size(), cudaMemcpyHostToDevice) == cudaSuccess);
            dev_ptrs.push_back(wt.data);
        }
        if (!block_scales.empty()) {
            assert(cudaMalloc(&wt.block_scales, block_scales.size()) == cudaSuccess);
            assert(cudaMemcpy(wt.block_scales, block_scales.data(), block_scales.size(), cudaMemcpyHostToDevice) == cudaSuccess);
            dev_ptrs.push_back(wt.block_scales);
        }
        if (!scales.empty()) {
            assert(cudaMalloc(&wt.scales, scales.size() * sizeof(float)) == cudaSuccess);
            assert(cudaMemcpy(wt.scales, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            dev_ptrs.push_back(wt.scales);
        }
        return wt;
    }
};

static HostMatrix make_matrix_2d(const std::vector<float>& src, uint32_t N, uint32_t K, uint32_t dtype) {
    HostMatrix m;
    m.dtype = dtype;
    m.rank = 2;
    m.logical_dims[0] = N;
    m.logical_dims[1] = K;
    m.dequant_f32.resize((size_t)N * K);

    if (dtype == Q4GB10_DTYPE_BF16) {
        m.stored_dims[0] = N;
        m.stored_dims[1] = K;
        m.data.resize((size_t)N * K * 2);
        uint16_t* dst = (uint16_t*)m.data.data();
        for (size_t i = 0; i < (size_t)N * K; ++i) {
            uint16_t b = f32_to_bf16_bits(src[i]);
            dst[i] = b;
            m.dequant_f32[i] = bf16_bits_to_f32_host(b);
        }
    } else if (dtype == Q4GB10_DTYPE_FP8_ROW) {
        m.stored_dims[0] = N;
        m.stored_dims[1] = K;
        m.data.resize((size_t)N * K);
        m.scales.resize(N);
        for (uint32_t r = 0; r < N; ++r) {
            float amax = 0.0f;
            for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, fabsf(src[(size_t)r * K + k]));
            float rs = amax > 0.0f ? (amax / 448.0f) : 1.0f;
            m.scales[r] = rs;
            for (uint32_t k = 0; k < K; ++k) {
                uint8_t c = f32_to_e4m3_code(src[(size_t)r * K + k] / rs);
                m.data[(size_t)r * K + k] = c;
                m.dequant_f32[(size_t)r * K + k] = e4m3_code_to_f32(c) * rs;
            }
        }
    } else if (dtype == Q4GB10_DTYPE_NVFP4) {
        uint64_t Np = q4gb10_align_up(N, 128ull);
        uint64_t Kp = q4gb10_align_up(K, 64ull);
        uint64_t J  = Kp / 16ull;
        m.stored_dims[0] = Np;
        m.stored_dims[1] = Kp;
        m.data.assign((size_t)(Np * (Kp / 2)), 0);
        m.block_scales.assign((size_t)(Np * J), 0);

        float amax = 0.0f;
        for (float v : src) amax = std::max(amax, fabsf(v));
        float g = amax > 0.0f ? (amax / (6.0f * 448.0f)) : 1.0f;
        m.scales = {g};

        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t j = 0; j < K / 16u; ++j) {
                float bmax = 0.0f;
                for (uint32_t i = 0; i < 16u; ++i) bmax = std::max(bmax, fabsf(src[(size_t)r * K + j * 16u + i]));
                uint8_t sc = 0;
                float sf = 0.0f;
                if (bmax > 0.0f) {
                    float target = (bmax / 6.0f) / g;
                    sc = f32_to_e4m3_code(std::min(target, 448.0f)) & 0x7Fu;
                    if (sc == 0) sc = 1;
                    if (sc == 0x7F) sc = 0x7E;
                    sf = e4m3_code_to_f32(sc);
                }
                m.block_scales[q4gb10_nvfp4_scale_offset(r, j, J)] = sc;
                for (uint32_t i = 0; i < 16u; i += 2u) {
                    uint8_t q0 = (sf > 0.0f) ? f32_to_e2m1_nibble(src[(size_t)r * K + j * 16u + i] / (g * sf)) : 0u;
                    uint8_t q1 = (sf > 0.0f) ? f32_to_e2m1_nibble(src[(size_t)r * K + j * 16u + i + 1u] / (g * sf)) : 0u;
                    m.data[(size_t)r * (Kp / 2) + (j * 16u + i) / 2u] = (uint8_t)(q0 | (q1 << 4));
                    m.dequant_f32[(size_t)r * K + j * 16u + i]      = g * sf * e2m1_nibble_to_f32(q0);
                    m.dequant_f32[(size_t)r * K + j * 16u + i + 1u] = g * sf * e2m1_nibble_to_f32(q1);
                }
            }
        }
    }
    return m;
}

static HostMatrix make_experts_3d(const std::vector<float>& src, uint32_t NE, uint32_t N, uint32_t K, uint32_t dtype) {
    HostMatrix m;
    m.dtype = dtype;
    m.rank = 3;
    m.logical_dims[0] = NE;
    m.logical_dims[1] = N;
    m.logical_dims[2] = K;
    m.dequant_f32.resize((size_t)NE * N * K);

    uint64_t Np = (dtype == Q4GB10_DTYPE_NVFP4) ? q4gb10_align_up(N, 128ull) : N;
    uint64_t Kp = (dtype == Q4GB10_DTYPE_NVFP4) ? q4gb10_align_up(K, 64ull)  : K;
    m.stored_dims[0] = NE;
    m.stored_dims[1] = Np;
    m.stored_dims[2] = Kp;

    for (uint32_t e = 0; e < NE; ++e) {
        std::vector<float> slice(src.begin() + (size_t)e * N * K, src.begin() + (size_t)(e + 1) * N * K);
        HostMatrix sub = make_matrix_2d(slice, N, K, dtype);
        m.data.insert(m.data.end(), sub.data.begin(), sub.data.end());
        m.block_scales.insert(m.block_scales.end(), sub.block_scales.begin(), sub.block_scales.end());
        m.scales.insert(m.scales.end(), sub.scales.begin(), sub.scales.end());
        memcpy(m.dequant_f32.data() + (size_t)e * N * K, sub.dequant_f32.data(), (size_t)N * K * sizeof(float));
    }
    return m;
}

/* ============================================================================
 * Independent FP64 CPU Reference Implementation of Qwen4
 * ============================================================================ */

struct RefHC {
    std::vector<float> norm;
    HostMatrix down, up, inject;
};

struct RefPLE {
    std::vector<uint16_t> table_bf16;
    std::vector<float>    table_f32;
    std::vector<int64_t>  multipliers, head_offsets, head_vocabs;
    HostMatrix key_proj, value_proj;
    std::vector<float> norm_key, norm_query, norm_conv, conv1d;
};

struct RefGDN {
    HostMatrix in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
    std::vector<float> conv1d, A_log_raw, neg_exp_A, dt_bias, norm;
    bool vhead_tiled = false;
};

struct RefQSA {
    HostMatrix q_proj, k_proj, v_proj, o_proj, index_qk_proj;
    std::vector<float> q_norm, k_norm, idx_q_norm, idx_k_norm;
};

struct RefMoE {
    HostMatrix router, exp_gate, exp_up, exp_down;
    HostMatrix shared_gate, shared_up, shared_down, shared_exp_gate;
};

struct RefLayer {
    bool is_full_attn = false;
    bool has_ple = false;
    RefHC attn_hc, mlp_hc;
    RefGDN gdn;
    RefQSA qsa;
    RefMoE moe;
};

struct RefMTP {
    std::vector<float> pre_fc_norm_emb, pre_fc_norm_hid;
    HostMatrix fc_emb, fc_hid;
    RefLayer layer;
    RefHC final_hc;
};

struct RefModel {
    Qwen4Config cfg;
    HostMatrix embed, lm_head;
    RefHC final_hc;
    RefPLE ple;
    std::vector<RefLayer> layers;
    RefMTP mtp;
};

struct RefState {
    std::vector<std::vector<double>> lin_state; /* [L][Hv * Dl * Dl] */
    std::vector<std::vector<double>> lin_hist;  /* [L][(K-1) * conv_dim] */
    std::vector<double>              ple_hist;  /* [hist_frames * hc_dim] */
    std::vector<int32_t>             ple_prev;  /* [ngram_size] */
    std::vector<std::vector<float>>  k_cache, v_cache, ik_cache, block_key;
    std::vector<float>               mtp_k_cache, mtp_v_cache, mtp_ik_cache, mtp_block_key;
    std::vector<double>              last_R;
    uint32_t pos = 0;

    void init(const Qwen4Config& c, uint32_t max_ctx) {
        lin_state.assign(c.num_layers, {});
        lin_hist.assign(c.num_layers, {});
        k_cache.assign(c.num_layers, {});
        v_cache.assign(c.num_layers, {});
        ik_cache.assign(c.num_layers, {});
        block_key.assign(c.num_layers, {});
        for (uint32_t il = 0; il < c.num_layers; ++il) {
            if (c.is_full_attn(il)) {
                k_cache[il].assign((size_t)max_ctx * c.kv_dim(), 0.0f);
                v_cache[il].assign((size_t)max_ctx * c.kv_dim(), 0.0f);
                ik_cache[il].assign((size_t)max_ctx * c.indexer_head_dim, 0.0f);
                block_key[il].assign((size_t)(max_ctx / c.indexer_compress_ratio + 2) * c.indexer_head_dim, 0.0f);
            } else {
                lin_state[il].assign((size_t)c.lin_num_v_heads * c.lin_head_dim * c.lin_head_dim, 0.0);
                lin_hist[il].assign((size_t)(c.lin_conv_k - 1u) * c.lin_conv_dim(), 0.0);
            }
        }
        ple_hist.assign((size_t)c.ple_hist_frames() * c.hc_dim(), 0.0);
        ple_prev.assign(c.ple_ngram_size, c.ple_eos_id);
        mtp_k_cache.assign((size_t)max_ctx * c.kv_dim(), 0.0f);
        mtp_v_cache.assign((size_t)max_ctx * c.kv_dim(), 0.0f);
        mtp_ik_cache.assign((size_t)max_ctx * c.indexer_head_dim, 0.0f);
        mtp_block_key.assign((size_t)(max_ctx / c.indexer_compress_ratio + 2) * c.indexer_head_dim, 0.0f);
        last_R.assign(c.hc_dim(), 0.0);
        pos = 0;
    }
};

static inline double ref_sigmoid(double x) {
    return x >= 0.0 ? (1.0 / (1.0 + exp(-x))) : (exp(x) / (1.0 + exp(x)));
}
static inline double ref_silu(double x) { return x * ref_sigmoid(x); }
static inline double ref_softplus(double x) { return x > 20.0 ? x : log1p(exp(x)); }

static void ref_matvec(const HostMatrix& w, const double* x, double* out, uint32_t e = 0) {
    uint32_t N = (w.rank == 3) ? (uint32_t)w.logical_dims[1] : (uint32_t)w.logical_dims[0];
    uint32_t K = (w.rank == 3) ? (uint32_t)w.logical_dims[2] : (uint32_t)w.logical_dims[1];
    const float* wf = w.dequant_f32.data() + (size_t)e * N * K;
    for (uint32_t r = 0; r < N; ++r) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k) acc += (double)wf[(size_t)r * K + k] * x[k];
        out[r] = acc;
    }
}

static void ref_rmsnorm(double* out, const double* x, const float* g, uint32_t n, double eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    double inv = 1.0 / sqrt(ss / (double)n + eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * (double)g[i];
}

static void ref_rope(double* x, uint32_t nrot, float theta, uint32_t pos) {
    uint32_t half = nrot / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        double freq = pow((double)theta, -2.0 * (double)i / (double)nrot);
        double ang = (double)pos * freq;
        double c = cos(ang), s = sin(ang);
        double a = x[i], b = x[i + half];
        x[i]        = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

static void ref_hc_mix(const Qwen4Config& c, const RefHC& hcw, const double* R, double* mixed, double* inj) {
    const uint32_t E = c.hidden_size, hc = c.hc_count, hc_dim = c.hc_dim(), rank = c.hc_lowrank;
    std::vector<double> xn(hc_dim), lo(rank), up(hc_dim);
    for (uint32_t s = 0; s < hc; ++s) {
        ref_rmsnorm(xn.data() + s * E, R + s * E, hcw.norm.data() + s * E, E, c.rms_norm_eps);
    }
    ref_matvec(hcw.down, xn.data(), lo.data());
    for (uint32_t r = 0; r < rank; ++r) lo[r] = ref_silu(lo[r] / (double)hc);
    ref_matvec(hcw.up, lo.data(), up.data());
    for (uint32_t d = 0; d < E; ++d) {
        double acc = 0.0;
        for (uint32_t s = 0; s < hc; ++s) acc += ref_sigmoid(up[s * E + d]) * xn[s * E + d];
        mixed[d] = acc / (double)hc;
    }
    if (inj && !hcw.inject.data.empty()) {
        ref_matvec(hcw.inject, xn.data(), inj);
        for (uint32_t s = 0; s < hc; ++s) inj[s] = 2.0 * ref_sigmoid(inj[s] / (double)hc);
    }
}

static void ref_hc_combine(const Qwen4Config& c, double* R, const double* blk, const double* inj) {
    for (uint32_t s = 0; s < c.hc_count; ++s)
        for (uint32_t d = 0; d < c.hidden_size; ++d)
            R[s * c.hidden_size + d] += inj[s] * blk[d];
}

static void ref_ple_step(const Qwen4Config& c, const RefPLE& ple, RefState& st, int32_t tok, double* R) {
    const uint32_t E = c.hidden_size, hc = c.hc_count, hc_dim = c.hc_dim();
    std::vector<int32_t> ctx(c.ple_ngram_size);
    bool cut = false;
    ctx[0] = tok;
    for (uint32_t s = 1; s < c.ple_ngram_size; ++s) {
        int32_t t = cut ? c.ple_eos_id : st.ple_prev[s - 1u];
        cut = cut || (t == c.ple_eos_id);
        ctx[s] = cut ? c.ple_eos_id : t;
    }
    std::vector<double> emb(E);
    for (uint32_t n = 2; n <= c.ple_ngram_size; ++n) {
        uint64_t mixed = (uint64_t)(int64_t)ctx[0] * (uint64_t)ple.multipliers[0];
        for (uint32_t j = 1; j < n; ++j) mixed ^= (uint64_t)(int64_t)ctx[j] * (uint64_t)ple.multipliers[j];
        for (uint32_t g = 0; g < c.ple_heads_per_ngram; ++g) {
            uint32_t h = (n - 2u) * c.ple_heads_per_ngram + g;
            uint64_t row = (mixed % (uint64_t)ple.head_vocabs[h]) + (uint64_t)ple.head_offsets[h];
            for (uint32_t d = 0; d < c.ple_row_dim; ++d) {
                emb[h * c.ple_row_dim + d] = (double)ple.table_f32[row * c.ple_row_dim + d];
            }
        }
    }
    for (int s = (int)c.ple_ngram_size - 1; s > 0; --s) st.ple_prev[s] = st.ple_prev[s - 1];
    st.ple_prev[0] = tok;

    std::vector<double> key(hc_dim), keyn(hc_dim), qn(hc_dim), val(E), gated(hc_dim), normed(hc_dim);
    ref_matvec(ple.key_proj, emb.data(), key.data());
    ref_matvec(ple.value_proj, emb.data(), val.data());
    for (uint32_t s = 0; s < hc; ++s) {
        ref_rmsnorm(keyn.data() + s * E, key.data() + s * E, ple.norm_key.data() + s * E, E, c.rms_norm_eps);
        ref_rmsnorm(qn.data() + s * E, R + s * E, ple.norm_query.data() + s * E, E, c.rms_norm_eps);
        double dot = 0.0;
        for (uint32_t d = 0; d < E; ++d) dot += keyn[s * E + d] * qn[s * E + d];
        double a = dot / sqrt((double)E);
        double mag = sqrt(std::max(fabs(a), 1e-6));
        double gate = ref_sigmoid(a > 0.0 ? mag : (a < 0.0 ? -mag : 0.0));
        for (uint32_t d = 0; d < E; ++d) gated[s * E + d] = gate * val[d];
        ref_rmsnorm(normed.data() + s * E, gated.data() + s * E, ple.norm_conv.data() + s * E, E, c.rms_norm_eps);
    }

    const uint32_t H = c.ple_hist_frames();
    for (uint32_t ch = 0; ch < hc_dim; ++ch) {
        double acc = (double)ple.conv1d[(size_t)ch * c.ple_conv_k + (c.ple_conv_k - 1u)] * normed[ch];
        for (uint32_t k = 0; k + 1u < c.ple_conv_k; ++k) {
            acc += (double)ple.conv1d[(size_t)ch * c.ple_conv_k + k] * st.ple_hist[(size_t)(k * c.ple_ngram_size) * hc_dim + ch];
        }
        R[ch] += gated[ch] + ref_silu(acc);
    }
    memmove(st.ple_hist.data(), st.ple_hist.data() + hc_dim, (size_t)(H - 1u) * hc_dim * sizeof(double));
    memcpy(st.ple_hist.data() + (size_t)(H - 1u) * hc_dim, normed.data(), hc_dim * sizeof(double));
}

static void ref_gdn_step(const Qwen4Config& c, const RefGDN& gdn, uint32_t il, RefState& st, const double* x, double* out) {
    const uint32_t Hk = c.lin_num_k_heads, Hv = c.lin_num_v_heads, D = c.lin_head_dim, K = c.lin_conv_k;
    const uint32_t k_dim = Hk * D, v_dim = Hv * D, conv_dim = 2u * k_dim + v_dim;
    std::vector<double> qkv(conv_dim), conv(conv_dim), z(v_dim), a(Hv), b(Hv), o(v_dim);
    ref_matvec(gdn.in_proj_qkv, x, qkv.data());
    ref_matvec(gdn.in_proj_z,   x, z.data());
    ref_matvec(gdn.in_proj_a,   x, a.data());
    ref_matvec(gdn.in_proj_b,   x, b.data());

    double* hist = st.lin_hist[il].data();
    for (uint32_t ch = 0; ch < conv_dim; ++ch) {
        double acc = (double)gdn.conv1d[(size_t)ch * K + (K - 1u)] * qkv[ch];
        for (uint32_t k = 0; k + 1u < K; ++k) acc += (double)gdn.conv1d[(size_t)ch * K + k] * hist[(size_t)k * conv_dim + ch];
        conv[ch] = ref_silu(acc);
    }
    memmove(hist, hist + conv_dim, (size_t)(K - 2u) * conv_dim * sizeof(double));
    memcpy(hist + (size_t)(K - 2u) * conv_dim, qkv.data(), conv_dim * sizeof(double));

    double* q = conv.data();
    double* k = conv.data() + k_dim;
    double* v = conv.data() + 2u * k_dim;
    for (uint32_t h = 0; h < Hk; ++h) {
        double qs = 0.0, ks = 0.0;
        for (uint32_t i = 0; i < D; ++i) { qs += q[h * D + i] * q[h * D + i]; ks += k[h * D + i] * k[h * D + i]; }
        double qinv = 1.0 / (sqrt(qs + 1e-6) * sqrt((double)D));
        double kinv = 1.0 / sqrt(ks + 1e-6);
        for (uint32_t i = 0; i < D; ++i) { q[h * D + i] *= qinv; k[h * D + i] *= kinv; }
    }

    for (uint32_t j = 0; j < Hv; ++j) {
        uint32_t kh = gdn.vhead_tiled ? (j % Hk) : (j / (Hv / Hk));
        double decay = exp((double)gdn.neg_exp_A[j] * ref_softplus(a[j] + (double)gdn.dt_bias[j]));
        double beta  = ref_sigmoid(b[j]);
        double* S = st.lin_state[il].data() + (size_t)j * D * D; /* [dv][dk] */
        for (uint32_t dv = 0; dv < D; ++dv) {
            double u = 0.0;
            for (uint32_t dk = 0; dk < D; ++dk) {
                S[dv * D + dk] *= decay;
                u += S[dv * D + dk] * k[kh * D + dk];
            }
            double delta = (v[j * D + dv] - u) * beta;
            double acc = 0.0;
            for (uint32_t dk = 0; dk < D; ++dk) {
                S[dv * D + dk] += k[kh * D + dk] * delta;
                acc += S[dv * D + dk] * q[kh * D + dk];
            }
            o[j * D + dv] = acc;
        }
        std::vector<double> tmp(D);
        ref_rmsnorm(tmp.data(), o.data() + j * D, gdn.norm.data(), D, c.rms_norm_eps);
        for (uint32_t dv = 0; dv < D; ++dv) o[j * D + dv] = tmp[dv] * ref_sigmoid(z[j * D + dv]);
    }
    ref_matvec(gdn.out_proj, o.data(), out);
}

static void ref_qsa_step(
    const Qwen4Config& c, const RefQSA& qsa,
    std::vector<float>& kc, std::vector<float>& vc,
    std::vector<float>& ikc, std::vector<float>& bk,
    uint32_t pos, const double* x, double* out)
{
    const uint32_t H = c.num_attn_heads, Hkv = c.num_kv_heads, D = c.head_dim;
    const uint32_t Hi = c.indexer_n_heads, Di = c.indexer_head_dim;
    const uint32_t ratio = c.indexer_compress_ratio, k_blocks = c.k_blocks();
    std::vector<double> qg(2u * H * D), kp(Hkv * D), vp(Hkv * D), iqk((Hi + 1u) * Di);
    ref_matvec(qsa.q_proj, x, qg.data());
    ref_matvec(qsa.k_proj, x, kp.data());
    ref_matvec(qsa.v_proj, x, vp.data());
    ref_matvec(qsa.index_qk_proj, x, iqk.data());

    std::vector<double> q(H * D), gate(H * D), iq(Hi * Di);
    for (uint32_t h = 0; h < H; ++h) {
        ref_rmsnorm(q.data() + h * D, qg.data() + h * 2u * D, qsa.q_norm.data(), D, c.rms_norm_eps);
        ref_rope(q.data() + h * D, c.n_rot, c.rope_theta, pos);
        memcpy(gate.data() + h * D, qg.data() + h * 2u * D + D, D * sizeof(double));
    }
    for (uint32_t h = 0; h < Hkv; ++h) {
        std::vector<double> tmp(D);
        ref_rmsnorm(tmp.data(), kp.data() + h * D, qsa.k_norm.data(), D, c.rms_norm_eps);
        ref_rope(tmp.data(), c.n_rot, c.rope_theta, pos);
        for (uint32_t d = 0; d < D; ++d) {
            kc[((size_t)pos * Hkv + h) * D + d] = __half2float(__float2half_rn((float)tmp[d]));
            vc[((size_t)pos * Hkv + h) * D + d] = __half2float(__float2half_rn((float)vp[h * D + d]));
        }
    }
    for (uint32_t h = 0; h < Hi; ++h) {
        ref_rmsnorm(iq.data() + h * Di, iqk.data() + h * Di, qsa.idx_q_norm.data(), Di, c.rms_norm_eps);
        ref_rope(iq.data() + h * Di, c.n_rot, c.rope_theta, pos);
    }
    for (uint32_t d = 0; d < Di; ++d) ikc[(size_t)pos * Di + d] = (float)iqk[Hi * Di + d];

    if (((pos + 1u) % ratio) == 0u) {
        uint32_t b = (pos + 1u) / ratio - 1u;
        std::vector<double> pooled(Di, 0.0), kn(Di);
        for (uint32_t tt = 0; tt < ratio; ++tt)
            for (uint32_t d = 0; d < Di; ++d)
                pooled[d] += (double)ikc[((size_t)b * ratio + tt) * Di + d] / (double)ratio;
        ref_rmsnorm(kn.data(), pooled.data(), qsa.idx_k_norm.data(), Di, c.rms_norm_eps);
        ref_rope(kn.data(), c.n_rot, c.rope_theta, b * ratio);
        for (uint32_t d = 0; d < Di; ++d) bk[(size_t)b * Di + d] = __half2float(__float2half_rn((float)kn[d]));
    }

    std::vector<uint32_t> sel;
    uint32_t n_blocks = (pos + 1u) / ratio;
    if (n_blocks <= k_blocks) {
        for (uint32_t p = 0; p <= pos; ++p) sel.push_back(p);
    } else {
        std::vector<float> scores(n_blocks, 0.0f);
        for (uint32_t b = 0; b < n_blocks; ++b) {
            double sc = 0.0;
            for (uint32_t h = 0; h < Hi; ++h) {
                double dot = 0.0;
                for (uint32_t d = 0; d < Di; ++d) dot += iq[h * Di + d] * (double)bk[(size_t)b * Di + d];
                if (dot > 0.0) sc += dot;
            }
            scores[b] = (float)sc;
        }
        std::vector<bool> taken(n_blocks, false);
        for (uint32_t i = 0; i < k_blocks; ++i) {
            int best = -1;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                if (!taken[b] && (best < 0 || scores[b] > scores[best])) best = (int)b;
            }
            taken[best] = true;
        }
        for (uint32_t b = 0; b < n_blocks; ++b) {
            if (!taken[b]) continue;
            for (uint32_t tt = 0; tt < ratio; ++tt) sel.push_back(b * ratio + tt);
        }
        for (uint32_t p = n_blocks * ratio; p <= pos; ++p) sel.push_back(p);
    }

    std::vector<double> o(H * D, 0.0);
    double scale = 1.0 / sqrt((double)D);
    for (uint32_t h = 0; h < H; ++h) {
        uint32_t kh = h / (H / Hkv);
        std::vector<double> sc(sel.size());
        double mx = -1e300;
        for (size_t i = 0; i < sel.size(); ++i) {
            double dot = 0.0;
            for (uint32_t d = 0; d < D; ++d) dot += q[h * D + d] * (double)kc[((size_t)sel[i] * Hkv + kh) * D + d];
            sc[i] = dot * scale;
            mx = std::max(mx, sc[i]);
        }
        double denom = 0.0;
        for (size_t i = 0; i < sel.size(); ++i) { sc[i] = exp(sc[i] - mx); denom += sc[i]; }
        for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (size_t i = 0; i < sel.size(); ++i) acc += sc[i] * (double)vc[((size_t)sel[i] * Hkv + kh) * D + d];
            o[h * D + d] = (acc / denom) * ref_sigmoid(gate[h * D + d]);
        }
    }
    ref_matvec(qsa.o_proj, o.data(), out);
}

static void ref_moe_step(const Qwen4Config& c, const RefMoE& moe, const double* x, double* out) {
    const uint32_t E = c.hidden_size, NE = c.num_experts, NS = c.num_experts_per_tok, FF = c.moe_ff;
    std::vector<double> rlogits(NE), probs(NE);
    ref_matvec(moe.router, x, rlogits.data());
    double mx = *std::max_element(rlogits.begin(), rlogits.end());
    double psum = 0.0;
    for (uint32_t e = 0; e < NE; ++e) { probs[e] = exp(rlogits[e] - mx); psum += probs[e]; }
    for (uint32_t e = 0; e < NE; ++e) probs[e] /= psum;

    std::vector<uint32_t> sel;
    std::vector<bool> used(NE, false);
    double wsum = 0.0;
    for (uint32_t s = 0; s < NS; ++s) {
        int best = -1;
        for (uint32_t e = 0; e < NE; ++e) {
            if (!used[e] && (best < 0 || probs[e] > probs[best])) best = (int)e;
        }
        used[best] = true;
        sel.push_back((uint32_t)best);
        wsum += probs[best];
    }

    std::fill(out, out + E, 0.0);
    std::vector<double> g(FF), u(FF), y(E);
    for (uint32_t s = 0; s < NS; ++s) {
        uint32_t e = sel[s];
        double w = probs[e] / wsum;
        ref_matvec(moe.exp_gate, x, g.data(), e);
        ref_matvec(moe.exp_up,   x, u.data(), e);
        for (uint32_t f = 0; f < FF; ++f) g[f] = ref_silu(g[f]) * u[f];
        ref_matvec(moe.exp_down, g.data(), y.data(), e);
        for (uint32_t d = 0; d < E; ++d) out[d] += w * y[d];
    }
    ref_matvec(moe.shared_gate, x, g.data());
    ref_matvec(moe.shared_up,   x, u.data());
    for (uint32_t f = 0; f < FF; ++f) g[f] = ref_silu(g[f]) * u[f];
    ref_matvec(moe.shared_down, g.data(), y.data());
    double sg = 0.0;
    ref_matvec(moe.shared_exp_gate, x, &sg);
    sg = ref_sigmoid(sg);
    for (uint32_t d = 0; d < E; ++d) out[d] += sg * y[d];
}

static void ref_forward_token(const RefModel& m, RefState& st, int32_t tok, std::vector<float>& logits_out) {
    const Qwen4Config& c = m.cfg;
    const uint32_t E = c.hidden_size, hc = c.hc_count, hc_dim = c.hc_dim();
    std::vector<double> R(hc_dim), mixed(E), blk(E), inj(hc);
    for (uint32_t d = 0; d < E; ++d) {
        double v = (double)m.embed.dequant_f32[(size_t)tok * E + d];
        for (uint32_t s = 0; s < hc; ++s) R[s * E + d] = v;
    }
    for (uint32_t il = 0; il < c.num_layers; ++il) {
        const RefLayer& l = m.layers[il];
        if (l.has_ple) ref_ple_step(c, m.ple, st, tok, R.data());
        ref_hc_mix(c, l.attn_hc, R.data(), mixed.data(), inj.data());
        if (l.is_full_attn) {
            ref_qsa_step(c, l.qsa, st.k_cache[il], st.v_cache[il], st.ik_cache[il], st.block_key[il],
                         st.pos, mixed.data(), blk.data());
        } else {
            ref_gdn_step(c, l.gdn, il, st, mixed.data(), blk.data());
        }
        ref_hc_combine(c, R.data(), blk.data(), inj.data());
        ref_hc_mix(c, l.mlp_hc, R.data(), mixed.data(), inj.data());
        ref_moe_step(c, l.moe, mixed.data(), blk.data());
        ref_hc_combine(c, R.data(), blk.data(), inj.data());
    }
    st.last_R = R;
    ref_hc_mix(c, m.final_hc, R.data(), mixed.data(), nullptr);
    std::vector<double> l64(c.vocab_size);
    ref_matvec(m.lm_head, mixed.data(), l64.data());
    logits_out.resize(c.vocab_size);
    for (uint32_t v = 0; v < c.vocab_size; ++v) logits_out[v] = (float)l64[v];
    st.pos++;
}

static void ref_mtp_step(const RefModel& m, RefState& st, int32_t next_tok, uint32_t mtp_pos, std::vector<float>& logits_out) {
    const Qwen4Config& c = m.cfg;
    const uint32_t E = c.hidden_size, hc = c.hc_count, hc_dim = c.hc_dim();
    std::vector<double> e(E), en(E), hn(hc_dim), ep(E), hp(hc_dim), R(hc_dim), mixed(E), blk(E), inj(hc);
    for (uint32_t d = 0; d < E; ++d) e[d] = (double)m.embed.dequant_f32[(size_t)next_tok * E + d];
    ref_rmsnorm(en.data(), e.data(), m.mtp.pre_fc_norm_emb.data(), E, c.rms_norm_eps);
    ref_rmsnorm(hn.data(), st.last_R.data(), m.mtp.pre_fc_norm_hid.data(), hc_dim, c.rms_norm_eps);
    ref_matvec(m.mtp.fc_emb, en.data(), ep.data());
    for (uint32_t s = 0; s < hc; ++s) {
        ref_matvec(m.mtp.fc_hid, hn.data() + s * E, hp.data() + s * E);
        for (uint32_t d = 0; d < E; ++d) R[s * E + d] = ep[d] + hp[s * E + d];
    }
    ref_hc_mix(c, m.mtp.layer.attn_hc, R.data(), mixed.data(), inj.data());
    ref_qsa_step(c, m.mtp.layer.qsa, st.mtp_k_cache, st.mtp_v_cache, st.mtp_ik_cache, st.mtp_block_key,
                 mtp_pos, mixed.data(), blk.data());
    ref_hc_combine(c, R.data(), blk.data(), inj.data());
    ref_hc_mix(c, m.mtp.layer.mlp_hc, R.data(), mixed.data(), inj.data());
    ref_moe_step(c, m.mtp.layer.moe, mixed.data(), blk.data());
    ref_hc_combine(c, R.data(), blk.data(), inj.data());
    ref_hc_mix(c, m.mtp.final_hc, R.data(), mixed.data(), nullptr);
    std::vector<double> l64(c.vocab_size);
    ref_matvec(m.lm_head, mixed.data(), l64.data());
    logits_out.resize(c.vocab_size);
    for (uint32_t v = 0; v < c.vocab_size; ++v) logits_out[v] = (float)l64[v];
}

/* ============================================================================
 * Synthetic Model Builder + Q4GB10 v1 Binary Writer
 * ============================================================================ */

static Qwen4Config make_tiny_config() {
    Qwen4Config c{};
    c.vocab_size = 512;
    c.hidden_size = 256;
    c.num_layers = 4;
    c.full_attn_interval = 4; /* Layers 0,1,2 = GDN; Layer 3 = QSA */
    c.hc_count = 4;
    c.hc_lowrank = 64;
    c.num_attn_heads = 4;
    c.num_kv_heads = 2;
    c.head_dim = 64;
    c.n_rot = 16; /* 0.25 * head_dim, matching Qwen4 partial_rotary_factor */
    c.rope_theta = 10000000.0f;
    c.indexer_n_heads = 4;
    c.indexer_kv_heads = 1;
    c.indexer_head_dim = 32;
    c.indexer_compress_ratio = 4;
    c.indexer_budget = 16; /* k_blocks = 4 -> dense for pos < 20, sparse for pos >= 20! */
    c.lin_num_k_heads = 4;
    c.lin_num_v_heads = 8;
    c.lin_head_dim = 32;
    c.lin_conv_k = 4;
    c.num_experts = 16;
    c.num_experts_per_tok = 4;
    c.moe_ff = 128;
    c.shared_ff = 128;
    c.ple_layer_id = 1;
    c.ple_ngram_size = 3;
    c.ple_heads_per_ngram = 4; /* 8 heads * 32 = 256 = hidden_size */
    c.ple_row_dim = 32;
    c.ple_conv_k = 4;
    c.ple_eos_id = 500;
    c.ple_num_shards = 1;
    c.ple_total_rows = 2048;
    c.has_mtp = true;
    c.rms_norm_eps = 1e-6f;
    c.eos_token_id_0 = 510;
    c.eos_token_id_1 = 500;
    return c;
}

static std::vector<float> rand_vec(std::mt19937& rng, size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

static std::vector<float> rand_norm_folded(std::mt19937& rng, size_t n) {
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        /* Round offset to BF16 then add 1.0f to mirror HF zero-centered BF16 norm */
        float raw = bf16_bits_to_f32_host(f32_to_bf16_bits(dist(rng)));
        v[i] = 1.0f + raw;
    }
    return v;
}

static RefModel build_synthetic_model(
    const Qwen4Config& c,
    uint32_t dt_exp, uint32_t dt_dense, uint32_t dt_hc_lm,
    bool vhead_tiled, uint32_t seed)
{
    std::mt19937 rng(seed);
    RefModel m;
    m.cfg = c;
    const uint32_t E = c.hidden_size, hc = c.hc_count, hc_dim = c.hc_dim(), rank = c.hc_lowrank;

    auto mk2 = [&](uint32_t N, uint32_t K, uint32_t dt, float sc) {
        return make_matrix_2d(rand_vec(rng, (size_t)N * K, sc / sqrtf((float)K)), N, K, dt);
    };
    auto mk_hc = [&](bool has_inj) -> RefHC {
        RefHC h;
        h.norm = rand_norm_folded(rng, hc_dim);
        h.down = mk2(rank, hc_dim, dt_hc_lm, 0.8f);
        h.up   = mk2(hc_dim, rank, dt_hc_lm, 0.8f);
        if (has_inj) h.inject = mk2(hc, hc_dim, Q4GB10_DTYPE_BF16, 0.5f);
        return h;
    };
    auto mk_moe = [&]() -> RefMoE {
        RefMoE me;
        me.router = mk2(c.num_experts, E, Q4GB10_DTYPE_BF16, 0.8f);
        me.exp_gate = make_experts_3d(rand_vec(rng, (size_t)c.num_experts * c.moe_ff * E, 0.5f / sqrtf((float)E)), c.num_experts, c.moe_ff, E, dt_exp);
        me.exp_up   = make_experts_3d(rand_vec(rng, (size_t)c.num_experts * c.moe_ff * E, 0.5f / sqrtf((float)E)), c.num_experts, c.moe_ff, E, dt_exp);
        me.exp_down = make_experts_3d(rand_vec(rng, (size_t)c.num_experts * E * c.moe_ff, 0.5f / sqrtf((float)c.moe_ff)), c.num_experts, E, c.moe_ff, dt_exp);
        me.shared_gate = mk2(c.shared_ff, E, dt_dense, 0.5f);
        me.shared_up   = mk2(c.shared_ff, E, dt_dense, 0.5f);
        me.shared_down = mk2(E, c.shared_ff, dt_dense, 0.5f);
        me.shared_exp_gate = mk2(1u, E, Q4GB10_DTYPE_BF16, 0.5f);
        return me;
    };
    auto mk_qsa = [&]() -> RefQSA {
        RefQSA q;
        q.q_proj = mk2(2u * c.q_dim(), E, dt_dense, 0.6f);
        q.k_proj = mk2(c.kv_dim(), E, dt_dense, 0.6f);
        q.v_proj = mk2(c.kv_dim(), E, dt_dense, 0.6f);
        q.o_proj = mk2(E, c.q_dim(), dt_dense, 0.6f);
        q.q_norm = rand_norm_folded(rng, c.head_dim);
        q.k_norm = rand_norm_folded(rng, c.head_dim);
        q.index_qk_proj = mk2(c.iqk_dim(), E, Q4GB10_DTYPE_BF16, 0.6f);
        q.idx_q_norm = rand_norm_folded(rng, c.indexer_head_dim);
        q.idx_k_norm = rand_norm_folded(rng, c.indexer_head_dim);
        return q;
    };

    m.embed = make_matrix_2d(rand_vec(rng, (size_t)c.vocab_size * E, 0.5f), c.vocab_size, E, Q4GB10_DTYPE_BF16);
    m.lm_head = mk2(c.vocab_size, E, dt_hc_lm, 1.0f);
    m.final_hc = mk_hc(false);

    /* PLE */
    {
        auto raw = rand_vec(rng, (size_t)c.ple_total_rows * c.ple_row_dim, 0.3f);
        m.ple.table_bf16.resize(raw.size());
        m.ple.table_f32.resize(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            uint16_t b = f32_to_bf16_bits(raw[i]);
            m.ple.table_bf16[i] = b;
            m.ple.table_f32[i] = bf16_bits_to_f32_host(b);
        }
        m.ple.multipliers = {23703573157769ll, 20109073645365ll, 8052911324071ll};
        uint32_t nh = c.ple_n_heads();
        uint64_t per = c.ple_total_rows / nh;
        for (uint32_t h = 0; h < nh; ++h) {
            m.ple.head_offsets.push_back((int64_t)(h * per));
            m.ple.head_vocabs.push_back((int64_t)(per - (h % 3)));
        }
        m.ple.key_proj   = mk2(hc_dim, E, Q4GB10_DTYPE_BF16, 0.5f);
        m.ple.value_proj = mk2(E, E, Q4GB10_DTYPE_BF16, 0.5f);
        m.ple.norm_key   = rand_norm_folded(rng, hc_dim);
        m.ple.norm_query = rand_norm_folded(rng, hc_dim);
        m.ple.norm_conv  = rand_norm_folded(rng, hc_dim);
        m.ple.conv1d     = rand_vec(rng, (size_t)hc_dim * c.ple_conv_k, 0.25f);
        for (float& x : m.ple.conv1d) x = bf16_bits_to_f32_host(f32_to_bf16_bits(x));
    }

    m.layers.resize(c.num_layers);
    for (uint32_t il = 0; il < c.num_layers; ++il) {
        RefLayer& l = m.layers[il];
        l.is_full_attn = c.is_full_attn(il);
        l.has_ple = ((int32_t)il == c.ple_layer_id);
        l.attn_hc = mk_hc(true);
        l.mlp_hc  = mk_hc(true);
        if (l.is_full_attn) {
            l.qsa = mk_qsa();
        } else {
            l.gdn.vhead_tiled = vhead_tiled;
            l.gdn.in_proj_qkv = mk2(c.lin_conv_dim(), E, dt_dense, 0.6f);
            if (vhead_tiled) l.gdn.in_proj_qkv.flags |= Q4GB10_RFLAG_GDN_VHEAD_TILED;
            l.gdn.in_proj_z = mk2(c.lin_v_dim(), E, dt_dense, 0.6f);
            l.gdn.in_proj_a = mk2(c.lin_num_v_heads, E, Q4GB10_DTYPE_BF16, 0.5f);
            l.gdn.in_proj_b = mk2(c.lin_num_v_heads, E, Q4GB10_DTYPE_BF16, 0.5f);
            l.gdn.out_proj  = mk2(E, c.lin_v_dim(), dt_dense, 0.6f);
            l.gdn.conv1d    = rand_vec(rng, (size_t)c.lin_conv_dim() * c.lin_conv_k, 0.3f);
            for (float& x : l.gdn.conv1d) x = bf16_bits_to_f32_host(f32_to_bf16_bits(x));
            l.gdn.A_log_raw = rand_vec(rng, c.lin_num_v_heads, 1.0f);
            l.gdn.neg_exp_A.resize(c.lin_num_v_heads);
            for (uint32_t j = 0; j < c.lin_num_v_heads; ++j) {
                l.gdn.A_log_raw[j] = bf16_bits_to_f32_host(f32_to_bf16_bits(l.gdn.A_log_raw[j]));
                l.gdn.neg_exp_A[j] = -expf(l.gdn.A_log_raw[j]);
            }
            l.gdn.dt_bias = rand_vec(rng, c.lin_num_v_heads, 0.5f);
            for (float& x : l.gdn.dt_bias) x = bf16_bits_to_f32_host(f32_to_bf16_bits(x));
            /* linear_attn.norm is standard RMSNorm (around 1.0, NOT +1 folded!) */
            l.gdn.norm.resize(c.lin_head_dim);
            std::normal_distribution<float> nd(0.95f, 0.05f);
            for (float& x : l.gdn.norm) x = bf16_bits_to_f32_host(f32_to_bf16_bits(nd(rng)));
        }
        l.moe = mk_moe();
    }

    /* MTP */
    m.mtp.pre_fc_norm_emb = rand_norm_folded(rng, E);
    m.mtp.pre_fc_norm_hid = rand_norm_folded(rng, hc_dim);
    m.mtp.fc_emb = mk2(E, E, dt_hc_lm, 0.6f);
    m.mtp.fc_hid = mk2(E, E, dt_hc_lm, 0.6f);
    m.mtp.layer.is_full_attn = true;
    m.mtp.layer.has_ple = false;
    m.mtp.layer.attn_hc = mk_hc(true);
    m.mtp.layer.mlp_hc  = mk_hc(true);
    m.mtp.layer.qsa     = mk_qsa();
    m.mtp.layer.moe     = mk_moe();
    m.mtp.final_hc      = mk_hc(false);

    return m;
}

/* Upload a RefModel directly into a Qwen4Engine via qwen4_engine_create_custom */
static Qwen4Engine* upload_ref_model(const RefModel& m, const Qwen4RuntimeOptions& opts, std::vector<void*>& dev_ptrs) {
    auto up_f32 = [&](const std::vector<float>& v) -> float* {
        float* d = nullptr;
        assert(cudaMalloc(&d, v.size() * sizeof(float)) == cudaSuccess);
        assert(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        dev_ptrs.push_back(d);
        return d;
    };
    auto up_i64 = [&](const std::vector<int64_t>& v) -> int64_t* {
        int64_t* d = nullptr;
        assert(cudaMalloc(&d, v.size() * sizeof(int64_t)) == cudaSuccess);
        assert(cudaMemcpy(d, v.data(), v.size() * sizeof(int64_t), cudaMemcpyHostToDevice) == cudaSuccess);
        dev_ptrs.push_back(d);
        return d;
    };
    auto up_hc = [&](const RefHC& rh) -> Qwen4HCWeights {
        Qwen4HCWeights h{};
        h.hc_norm = up_f32(rh.norm);
        h.down    = rh.down.upload(dev_ptrs);
        h.up      = rh.up.upload(dev_ptrs);
        if (!rh.inject.data.empty()) h.inject = rh.inject.upload(dev_ptrs);
        return h;
    };
    auto up_moe = [&](const RefMoE& rm) -> Qwen4MoEWeights {
        Qwen4MoEWeights mw{};
        mw.router = rm.router.upload(dev_ptrs);
        mw.exp_gate = rm.exp_gate.upload(dev_ptrs);
        mw.exp_up   = rm.exp_up.upload(dev_ptrs);
        mw.exp_down = rm.exp_down.upload(dev_ptrs);
        mw.shared_gate = rm.shared_gate.upload(dev_ptrs);
        mw.shared_up   = rm.shared_up.upload(dev_ptrs);
        mw.shared_down = rm.shared_down.upload(dev_ptrs);
        mw.shared_exp_gate = rm.shared_exp_gate.upload(dev_ptrs);
        return mw;
    };
    auto up_qsa = [&](const RefQSA& rq) -> Qwen4QSAWeights {
        Qwen4QSAWeights qw{};
        qw.q_proj = rq.q_proj.upload(dev_ptrs);
        qw.k_proj = rq.k_proj.upload(dev_ptrs);
        qw.v_proj = rq.v_proj.upload(dev_ptrs);
        qw.o_proj = rq.o_proj.upload(dev_ptrs);
        qw.q_norm = up_f32(rq.q_norm);
        qw.k_norm = up_f32(rq.k_norm);
        qw.index_qk_proj = rq.index_qk_proj.upload(dev_ptrs);
        qw.idx_q_norm = up_f32(rq.idx_q_norm);
        qw.idx_k_norm = up_f32(rq.idx_k_norm);
        return qw;
    };

    WeightTensor emb = m.embed.upload(dev_ptrs);
    WeightTensor lm  = m.lm_head.upload(dev_ptrs);
    Qwen4HCWeights fhc = up_hc(m.final_hc);

    Qwen4PLEWeights ple{};
    assert(cudaMalloc(&ple.ngram_table, m.ple.table_bf16.size() * 2) == cudaSuccess);
    assert(cudaMemcpy(ple.ngram_table, m.ple.table_bf16.data(), m.ple.table_bf16.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    dev_ptrs.push_back(ple.ngram_table);
    ple.ngram_total_rows = m.cfg.ple_total_rows;
    ple.d_multipliers  = up_i64(m.ple.multipliers);
    ple.d_head_offsets = up_i64(m.ple.head_offsets);
    ple.d_head_vocabs  = up_i64(m.ple.head_vocabs);
    ple.key_proj       = m.ple.key_proj.upload(dev_ptrs);
    ple.value_proj     = m.ple.value_proj.upload(dev_ptrs);
    ple.norm_key       = up_f32(m.ple.norm_key);
    ple.norm_query     = up_f32(m.ple.norm_query);
    ple.norm_conv      = up_f32(m.ple.norm_conv);
    ple.conv1d_weight  = up_f32(m.ple.conv1d);

    std::vector<Qwen4LayerWeights> layers(m.cfg.num_layers);
    for (uint32_t il = 0; il < m.cfg.num_layers; ++il) {
        const RefLayer& rl = m.layers[il];
        Qwen4LayerWeights& lw = layers[il];
        lw.is_full_attn = rl.is_full_attn;
        lw.has_ple = rl.has_ple;
        lw.attn_hc = up_hc(rl.attn_hc);
        lw.mlp_hc  = up_hc(rl.mlp_hc);
        if (rl.is_full_attn) {
            lw.qsa = up_qsa(rl.qsa);
        } else {
            lw.gdn.vhead_tiled   = rl.gdn.vhead_tiled;
            lw.gdn.in_proj_qkv   = rl.gdn.in_proj_qkv.upload(dev_ptrs);
            lw.gdn.in_proj_z     = rl.gdn.in_proj_z.upload(dev_ptrs);
            lw.gdn.in_proj_a     = rl.gdn.in_proj_a.upload(dev_ptrs);
            lw.gdn.in_proj_b     = rl.gdn.in_proj_b.upload(dev_ptrs);
            lw.gdn.out_proj      = rl.gdn.out_proj.upload(dev_ptrs);
            lw.gdn.conv1d_weight = up_f32(rl.gdn.conv1d);
            lw.gdn.neg_exp_A_log = up_f32(rl.gdn.neg_exp_A);
            lw.gdn.dt_bias       = up_f32(rl.gdn.dt_bias);
            lw.gdn.norm          = up_f32(rl.gdn.norm);
        }
        lw.moe = up_moe(rl.moe);
    }

    Qwen4MTPWeights mtp{};
    mtp.present = true;
    mtp.pre_fc_norm_embedding = up_f32(m.mtp.pre_fc_norm_emb);
    mtp.pre_fc_norm_hidden    = up_f32(m.mtp.pre_fc_norm_hid);
    mtp.fc_embedding          = m.mtp.fc_emb.upload(dev_ptrs);
    mtp.fc_hidden             = m.mtp.fc_hid.upload(dev_ptrs);
    mtp.layer.is_full_attn    = true;
    mtp.layer.attn_hc         = up_hc(m.mtp.layer.attn_hc);
    mtp.layer.mlp_hc          = up_hc(m.mtp.layer.mlp_hc);
    mtp.layer.qsa             = up_qsa(m.mtp.layer.qsa);
    mtp.layer.moe             = up_moe(m.mtp.layer.moe);
    mtp.final_hc              = up_hc(m.mtp.final_hc);

    return qwen4_engine_create_custom(m.cfg, opts, emb, lm, fhc, ple, layers, mtp);
}

/* Serialize a RefModel into a valid Q4GB10 v1 binary file to test qwen4_engine_load() */
static bool write_q4gb10_file(const char* path, const RefModel& m, bool pre_fold_norms, bool pre_neg_exp_A) {
    struct Entry {
        q4gb10_record_t rec{};
        std::vector<uint8_t> data, bscales, scales;
    };
    std::vector<Entry> entries;

    auto add_mat = [&](const std::string& name, const HostMatrix& hm) {
        Entry e;
        strncpy(e.rec.name, name.c_str(), sizeof(e.rec.name) - 1);
        e.rec.dtype = hm.dtype;
        e.rec.rank = hm.rank;
        for (int i = 0; i < 4; ++i) {
            e.rec.logical_dims[i] = hm.logical_dims[i];
            e.rec.stored_dims[i]  = hm.stored_dims[i];
        }
        e.rec.flags = hm.flags;
        e.data = hm.data;
        e.bscales = hm.block_scales;
        if (!hm.scales.empty()) {
            e.scales.resize(hm.scales.size() * sizeof(float));
            memcpy(e.scales.data(), hm.scales.data(), e.scales.size());
        }
        entries.push_back(std::move(e));
    };
    auto add_norm = [&](const std::string& name, const std::vector<float>& folded, bool zero_centered) {
        Entry e;
        strncpy(e.rec.name, name.c_str(), sizeof(e.rec.name) - 1);
        e.rec.dtype = Q4GB10_DTYPE_BF16;
        e.rec.rank = 1;
        e.rec.logical_dims[0] = folded.size();
        e.rec.stored_dims[0]  = folded.size();
        e.data.resize(folded.size() * 2);
        uint16_t* dst = (uint16_t*)e.data.data();
        if (zero_centered && !pre_fold_norms) {
            for (size_t i = 0; i < folded.size(); ++i) dst[i] = f32_to_bf16_bits(folded[i] - 1.0f);
        } else {
            if (zero_centered) e.rec.flags |= Q4GB10_RFLAG_NORM_FOLDED_1P;
            e.rec.dtype = Q4GB10_DTYPE_F32;
            e.data.resize(folded.size() * 4);
            memcpy(e.data.data(), folded.data(), folded.size() * 4);
        }
        entries.push_back(std::move(e));
    };
    auto add_f32 = [&](const std::string& name, const std::vector<float>& v, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t flags = 0) {
        Entry e;
        strncpy(e.rec.name, name.c_str(), sizeof(e.rec.name) - 1);
        e.rec.dtype = Q4GB10_DTYPE_F32;
        e.rec.rank = d2 ? 3 : (d1 ? 2 : 1);
        e.rec.logical_dims[0] = d0; e.rec.logical_dims[1] = d1; e.rec.logical_dims[2] = d2;
        e.rec.stored_dims[0]  = d0; e.rec.stored_dims[1]  = d1; e.rec.stored_dims[2]  = d2;
        e.rec.flags = flags;
        e.data.resize(v.size() * 4);
        memcpy(e.data.data(), v.data(), v.size() * 4);
        entries.push_back(std::move(e));
    };
    auto add_i64 = [&](const std::string& name, const std::vector<int64_t>& v) {
        Entry e;
        strncpy(e.rec.name, name.c_str(), sizeof(e.rec.name) - 1);
        e.rec.dtype = Q4GB10_DTYPE_I64;
        e.rec.rank = 1;
        e.rec.logical_dims[0] = v.size();
        e.rec.stored_dims[0]  = v.size();
        e.data.resize(v.size() * 8);
        memcpy(e.data.data(), v.data(), v.size() * 8);
        entries.push_back(std::move(e));
    };
    auto add_hc = [&](const std::string& pref, const RefHC& hc) {
        add_norm(pref + ".hc_norm.weight", hc.norm, true);
        add_mat(pref + ".input_mix_weight_down.weight", hc.down);
        add_mat(pref + ".input_mix_weight_up.weight", hc.up);
        if (!hc.inject.data.empty()) add_mat(pref + ".block_inject_weight.weight", hc.inject);
    };
    auto add_moe = [&](const std::string& pref, const RefMoE& me) {
        add_mat(pref + ".mlp.gate.weight", me.router);
        add_mat(pref + ".mlp.experts.gate_proj", me.exp_gate);
        add_mat(pref + ".mlp.experts.up_proj", me.exp_up);
        add_mat(pref + ".mlp.experts.down_proj", me.exp_down);
        add_mat(pref + ".mlp.shared_expert.gate_proj.weight", me.shared_gate);
        add_mat(pref + ".mlp.shared_expert.up_proj.weight", me.shared_up);
        add_mat(pref + ".mlp.shared_expert.down_proj.weight", me.shared_down);
        add_mat(pref + ".mlp.shared_expert_gate.weight", me.shared_exp_gate);
    };
    auto add_qsa = [&](const std::string& pref, const RefQSA& q) {
        add_mat(pref + ".self_attn.q_proj.weight", q.q_proj);
        add_mat(pref + ".self_attn.k_proj.weight", q.k_proj);
        add_mat(pref + ".self_attn.v_proj.weight", q.v_proj);
        add_mat(pref + ".self_attn.o_proj.weight", q.o_proj);
        add_norm(pref + ".self_attn.q_norm.weight", q.q_norm, true);
        add_norm(pref + ".self_attn.k_norm.weight", q.k_norm, true);
        add_mat(pref + ".self_attn.indexer.index_qk_proj.weight", q.index_qk_proj);
        add_norm(pref + ".self_attn.indexer.q_layernorm.weight", q.idx_q_norm, true);
        add_norm(pref + ".self_attn.indexer.k_layernorm.weight", q.idx_k_norm, true);
    };

    add_mat("model.language_model.embed_tokens.weight", m.embed);
    add_mat("lm_head.weight", m.lm_head);
    add_hc("model.language_model.hyper_connection_mixer", m.final_hc);

    for (uint32_t il = 0; il < m.cfg.num_layers; ++il) {
        std::string p = "model.language_model.layers." + std::to_string(il);
        const RefLayer& l = m.layers[il];
        add_hc(p + ".attn_hyper_connection", l.attn_hc);
        add_hc(p + ".mlp_hyper_connection", l.mlp_hc);
        if (l.is_full_attn) {
            add_qsa(p, l.qsa);
        } else {
            add_mat(p + ".linear_attn.in_proj_qkv.weight", l.gdn.in_proj_qkv);
            add_mat(p + ".linear_attn.in_proj_z.weight", l.gdn.in_proj_z);
            add_mat(p + ".linear_attn.in_proj_a.weight", l.gdn.in_proj_a);
            add_mat(p + ".linear_attn.in_proj_b.weight", l.gdn.in_proj_b);
            add_mat(p + ".linear_attn.out_proj.weight", l.gdn.out_proj);
            add_f32(p + ".linear_attn.conv1d.weight", l.gdn.conv1d, m.cfg.lin_conv_dim(), 1, m.cfg.lin_conv_k);
            if (pre_neg_exp_A) add_f32(p + ".linear_attn.A_log", l.gdn.neg_exp_A, m.cfg.lin_num_v_heads, 0, 0, Q4GB10_RFLAG_A_LOG_NEG_EXP);
            else               add_f32(p + ".linear_attn.A_log", l.gdn.A_log_raw, m.cfg.lin_num_v_heads, 0, 0, 0);
            add_f32(p + ".linear_attn.dt_bias", l.gdn.dt_bias, m.cfg.lin_num_v_heads, 0, 0);
            add_norm(p + ".linear_attn.norm.weight", l.gdn.norm, false);
        }
        add_moe(p, l.moe);
        if (l.has_ple) {
            add_mat(p + ".ple.key_proj.weight", m.ple.key_proj);
            add_mat(p + ".ple.value_proj.weight", m.ple.value_proj);
            add_norm(p + ".ple.norm_key.weight", m.ple.norm_key, true);
            add_norm(p + ".ple.norm_query.weight", m.ple.norm_query, true);
            add_norm(p + ".ple.norm_conv.weight", m.ple.norm_conv, true);
            add_f32(p + ".ple.conv1d.weight", m.ple.conv1d, m.cfg.hc_dim(), 1, m.cfg.ple_conv_k);
            add_i64(p + ".ple.ple_embedding.layer_multipliers", m.ple.multipliers);
            add_i64(p + ".ple.ple_embedding.ngram_heads_offsets", m.ple.head_offsets);
            add_i64(p + ".ple.ple_embedding.ngram_heads_vocab_sizes", m.ple.head_vocabs);
            Entry pe;
            std::string pname = p + ".ple.ple_embedding.ngram_embedding.weight";
            strncpy(pe.rec.name, pname.c_str(), sizeof(pe.rec.name) - 1);
            pe.rec.dtype = Q4GB10_DTYPE_BF16;
            pe.rec.rank = 2;
            pe.rec.logical_dims[0] = m.cfg.ple_total_rows;
            pe.rec.logical_dims[1] = m.cfg.ple_row_dim;
            pe.rec.stored_dims[0]  = m.cfg.ple_total_rows;
            pe.rec.stored_dims[1]  = m.cfg.ple_row_dim;
            pe.data.resize(m.ple.table_bf16.size() * 2);
            memcpy(pe.data.data(), m.ple.table_bf16.data(), pe.data.size());
            entries.push_back(std::move(pe));
        }
    }

    add_norm("mtp.pre_fc_norm_embedding.weight", m.mtp.pre_fc_norm_emb, true);
    add_norm("mtp.pre_fc_norm_hidden.weight", m.mtp.pre_fc_norm_hid, true);
    add_mat("mtp.fc_embedding.weight", m.mtp.fc_emb);
    add_mat("mtp.fc_hidden.weight", m.mtp.fc_hid);
    add_hc("mtp.hyper_connection_mixer", m.mtp.final_hc);
    add_hc("mtp.layers.0.attn_hyper_connection", m.mtp.layer.attn_hc);
    add_hc("mtp.layers.0.mlp_hyper_connection", m.mtp.layer.mlp_hc);
    add_qsa("mtp.layers.0", m.mtp.layer.qsa);
    add_moe("mtp.layers.0", m.mtp.layer.moe);

    uint64_t off = q4gb10_align_up(Q4GB10_HEADER_SIZE + (uint64_t)entries.size() * Q4GB10_RECORD_SIZE, Q4GB10_ALIGN);
    uint64_t data_start = off;
    for (auto& e : entries) {
        if (!e.data.empty()) {
            off = q4gb10_align_up(off, Q4GB10_ALIGN);
            e.rec.data_offset = off;
            e.rec.data_length = e.data.size();
            off += e.data.size();
        }
        if (!e.bscales.empty()) {
            off = q4gb10_align_up(off, Q4GB10_ALIGN);
            e.rec.block_scale_offset = off;
            e.rec.block_scale_length = e.bscales.size();
            off += e.bscales.size();
        }
        if (!e.scales.empty()) {
            off = q4gb10_align_up(off, Q4GB10_ALIGN);
            e.rec.global_or_row_scale_offset = off;
            e.rec.global_or_row_scale_length = e.scales.size();
            off += e.scales.size();
        }
        uint32_t crc = 0u;
        if (!e.data.empty())    crc = q4gb10_crc32_update(crc, e.data.data(), e.data.size());
        if (!e.bscales.empty()) crc = q4gb10_crc32_update(crc, e.bscales.data(), e.bscales.size());
        if (!e.scales.empty())  crc = q4gb10_crc32_update(crc, e.scales.data(), e.scales.size());
        e.rec.crc32 = crc;
    }
    uint64_t file_size = q4gb10_align_up(off, Q4GB10_ALIGN);

    q4gb10_header_t hdr{};
    memcpy(hdr.magic, Q4GB10_MAGIC, 8);
    hdr.version = Q4GB10_VERSION;
    hdr.header_size = Q4GB10_HEADER_SIZE;
    hdr.record_size = Q4GB10_RECORD_SIZE;
    hdr.record_count = (uint32_t)entries.size();
    hdr.file_size = file_size;
    hdr.record_table_offset = Q4GB10_HEADER_SIZE;
    hdr.data_offset = data_start;
    hdr.recipe_id = Q4GB10_RECIPE_B;
    hdr.flags = Q4GB10_HFLAG_PLE_EMBEDDED | Q4GB10_HFLAG_HAS_MTP;

    FILE* fp = fopen(path, "wb");
    if (!fp) return false;
    std::vector<uint8_t> buf(file_size, 0);
    memcpy(buf.data(), &hdr, sizeof(hdr));
    for (size_t i = 0; i < entries.size(); ++i) {
        memcpy(buf.data() + Q4GB10_HEADER_SIZE + i * Q4GB10_RECORD_SIZE, &entries[i].rec, sizeof(q4gb10_record_t));
        if (!entries[i].data.empty())    memcpy(buf.data() + entries[i].rec.data_offset, entries[i].data.data(), entries[i].data.size());
        if (!entries[i].bscales.empty()) memcpy(buf.data() + entries[i].rec.block_scale_offset, entries[i].bscales.data(), entries[i].bscales.size());
        if (!entries[i].scales.empty())  memcpy(buf.data() + entries[i].rec.global_or_row_scale_offset, entries[i].scales.data(), entries[i].scales.size());
    }
    bool ok = (fwrite(buf.data(), 1, file_size, fp) == file_size);
    fclose(fp);
    return ok;
}

static bool write_safetensors_file(const char* path, const std::string& tname,
                                   uint64_t rows, uint64_t cols, const uint16_t* data) {
    uint64_t nbytes = rows * cols * 2ull;
    std::string hdr = "{\"" + tname + "\":{\"dtype\":\"BF16\",\"shape\":[" +
                      std::to_string(rows) + "," + std::to_string(cols) +
                      "],\"data_offsets\":[0," + std::to_string(nbytes) + "]}}";
    while ((hdr.size() % 8) != 0) hdr.push_back(' ');
    uint64_t hlen = hdr.size();
    FILE* fp = fopen(path, "wb");
    if (!fp) return false;
    bool ok = (fwrite(&hlen, 8, 1, fp) == 1) &&
              (fwrite(hdr.data(), 1, hlen, fp) == hlen) &&
              (fwrite(data, 1, nbytes, fp) == nbytes);
    fclose(fp);
    return ok;
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b);
static int32_t cpu_argmax(const std::vector<float>& v);

static bool test_external_ple_shards_and_cli() {
    printf("[Test 5] External PLE safetensors shards (Q4GB10_HFLAG_PLE_EXTERNAL, cudaMalloc & --ple-host-mapped) + CLI --bench/--dump-logits...\n");
    Qwen4Config c = make_tiny_config();
    RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW, false, 31415);

    const char* fpath = "/tmp/test_qwen4_ext_ple.q4gb10";
    assert(write_q4gb10_file(fpath, rm, false, false));

    /* Strip embedded PLE record by flipping header flags to Q4GB10_HFLAG_PLE_EXTERNAL
     * and renaming the embedded PLE record so loader must stream from --ple-dir! */
    {
        FILE* fp = fopen(fpath, "r+b");
        assert(fp != nullptr);
        q4gb10_header_t hdr{};
        assert(fread(&hdr, sizeof(hdr), 1, fp) == 1);
        hdr.flags = Q4GB10_HFLAG_PLE_EXTERNAL | Q4GB10_HFLAG_HAS_MTP;
        fseeko(fp, 0, SEEK_SET);
        assert(fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
        for (uint32_t i = 0; i < hdr.record_count; ++i) {
            q4gb10_record_t r{};
            fseeko(fp, (off_t)(hdr.record_table_offset + (uint64_t)i * sizeof(r)), SEEK_SET);
            assert(fread(&r, sizeof(r), 1, fp) == 1);
            if (strstr(r.name, "ngram_embedding.weight") != nullptr) {
                strncpy(r.name, "ignored.ple.table", sizeof(r.name) - 1);
                fseeko(fp, (off_t)(hdr.record_table_offset + (uint64_t)i * sizeof(r)), SEEK_SET);
                assert(fwrite(&r, sizeof(r), 1, fp) == 1);
            }
        }
        fclose(fp);
    }

    /* Write 2 synthetic BF16 PLE safetensors shards + index.json */
    assert(system("mkdir -p /tmp/test_qwen4_ple_dir") == 0);
    const uint64_t half_rows = c.ple_total_rows / 2ull;
    const std::string n0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const std::string n1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";
    assert(write_safetensors_file("/tmp/test_qwen4_ple_dir/shard0.safetensors", n0, half_rows, c.ple_row_dim,
                                  rm.ple.table_bf16.data()));
    assert(write_safetensors_file("/tmp/test_qwen4_ple_dir/shard1.safetensors", n1, c.ple_total_rows - half_rows, c.ple_row_dim,
                                  rm.ple.table_bf16.data() + half_rows * c.ple_row_dim));
    {
        FILE* fp = fopen("/tmp/test_qwen4_ple_dir/model.safetensors.index.json", "wb");
        assert(fp != nullptr);
        fprintf(fp, "{\"weight_map\":{\"%s\":\"shard0.safetensors\",\"%s\":\"shard1.safetensors\"}}\n",
                n0.c_str(), n1.c_str());
        fclose(fp);
    }

    std::vector<int32_t> prompt = {5, 17, 500, 42, 99, 123, 7, 88};
    RefState rst;
    rst.init(c, 64);
    std::vector<float> ref_logits;
    for (int32_t tok : prompt) ref_forward_token(rm, rst, tok, ref_logits);

    for (int mapped = 0; mapped < 2; ++mapped) {
        Qwen4RuntimeOptions opts;
        opts.max_ctx = 64;
        opts.prefill_chunk = 8;
        opts.use_cuda_graph = true;
        opts.ple_host_mapped = (mapped == 1);
        Qwen4Engine* eng = qwen4_engine_load(fpath, "/tmp/test_qwen4_ple_dir", opts, nullptr);
        assert(eng != nullptr);
        std::vector<float> got(c.vocab_size);
        assert(qwen4_engine_forward_tokens(eng, prompt.data(), (uint32_t)prompt.size(), got.data(), false));
        float err = max_abs_diff(got, ref_logits);
        printf("  External PLE (%s) max_abs_diff vs FP64 CPU = %.3e (argmax %d vs %d)\n",
               mapped ? "cudaHostAllocMapped" : "cudaMalloc", err, cpu_argmax(got), cpu_argmax(ref_logits));
        qwen4_engine_free(eng);
        if (err >= 1e-4f || cpu_argmax(got) != cpu_argmax(ref_logits)) {
            fprintf(stderr, "FAIL: External PLE mapped=%d failed (err=%g)\n", mapped, err);
            return false;
        }
    }

    /* Smoke-test CLI binary end-to-end with --ple-dir, --bench, --dump-logits */
    int rc = system("./build/qwen4_engine --model /tmp/test_qwen4_ext_ple.q4gb10 "
                    "--ple-dir /tmp/test_qwen4_ple_dir --token-ids \"5,17,500,42,99,123,7,88\" "
                    "--max-tokens 6 --greedy --prefill-chunk 8 --dump-logits /tmp/test_qwen4_cli_logits.bin --bench > /tmp/test_qwen4_cli.out");
    assert(rc == 0);
    std::vector<float> cli_logits(c.vocab_size);
    {
        FILE* fp = fopen("/tmp/test_qwen4_cli_logits.bin", "rb");
        assert(fp != nullptr);
        assert(fread(cli_logits.data(), sizeof(float), c.vocab_size, fp) == c.vocab_size);
        fclose(fp);
    }
    float cli_err = max_abs_diff(cli_logits, ref_logits);
    printf("  CLI --dump-logits max_abs_diff vs FP64 CPU = %.3e\n", cli_err);
    assert(cli_err < 1e-4f);

    remove(fpath);
    remove("/tmp/test_qwen4_cli_logits.bin");
    remove("/tmp/test_qwen4_cli.out");
    assert(system("rm -rf /tmp/test_qwen4_ple_dir") == 0);
    return true;
}

/* ============================================================================
 * Tests 1..5
 * ============================================================================ */

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, fabsf(a[i] - b[i]));
    }
    return mx;
}

static int32_t cpu_argmax(const std::vector<float>& v) {
    int32_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = (int32_t)i;
    }
    return best;
}

static bool test_linear_kernels() {
    printf("[Test 1] Vectorized 128-bit GEMV (BF16, FP8_ROW, NVFP4) parity...\n");
    std::mt19937 rng(123);
    const uint32_t N = 384, K = 512;
    const std::vector<float> raw_w = rand_vec(rng, (size_t)N * K, 1.0f / sqrtf((float)K));

    const uint32_t dtypes[3] = {Q4GB10_DTYPE_BF16, Q4GB10_DTYPE_FP8_ROW, Q4GB10_DTYPE_NVFP4};
    const char* names[3] = {"BF16", "FP8_ROW", "NVFP4"};

    for (int di = 0; di < 3; ++di) {
        HostMatrix hm = make_matrix_2d(raw_w, N, K, dtypes[di]);
        std::vector<void*> ptrs;
        WeightTensor wt = hm.upload(ptrs);
        const uint32_t Kp = (wt.dtype == Q4GB10_DTYPE_NVFP4) ? (uint32_t)wt.stored_dims[1] : K;

        for (uint32_t T : {1u, 2u, 4u}) {
            std::vector<float> x = rand_vec(rng, (size_t)T * K, 1.0f);
            float *d_x = nullptr, *d_y = nullptr;
            assert(cudaMalloc(&d_x, x.size() * 4) == cudaSuccess);
            assert(cudaMalloc(&d_y, (size_t)T * N * 4) == cudaSuccess);
            assert(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);

            assert(qwen4::launch_gemv_basic(dtypes[di], T, d_y, wt.data, wt.block_scales, wt.scales, d_x, N, K, Kp, 0));
            assert(cudaDeviceSynchronize() == cudaSuccess);

            std::vector<float> got((size_t)T * N), ref((size_t)T * N);
            assert(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<double> xd(K), yd(N);
                for (uint32_t k = 0; k < K; ++k) xd[k] = x[(size_t)t * K + k];
                ref_matvec(hm, xd.data(), yd.data());
                for (uint32_t r = 0; r < N; ++r) ref[(size_t)t * N + r] = (float)yd[r];
            }
            float err = max_abs_diff(got, ref);
            printf("  %-8s T=%u max_abs_diff = %.3e\n", names[di], T, err);
            cudaFree(d_x);
            cudaFree(d_y);
            if (err >= 1e-4f) { fprintf(stderr, "FAIL: %s T=%u err=%g\n", names[di], T, err); return false; }
        }
        for (void* p : ptrs) cudaFree(p);
    }
    return true;
}

static float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    return (float)(dot / (sqrt(na) * sqrt(nb) + 1e-12));
}

static bool test_full_bf16_forward_and_graph() {
    printf("[Test 2] Full 4-layer BF16 forward (Prefill + Decode pos=18..27, PLE EOS reset, QSA dense->sparse) + CUDA Graph parity...\n");
    Qwen4Config c = make_tiny_config();
    RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_BF16, Q4GB10_DTYPE_BF16, Q4GB10_DTYPE_BF16, false, 777);

    /* Prompt with 18 tokens (includes PLE EOS reset token 500 at pos 5!) */
    std::vector<int32_t> prompt = {12, 45, 7, 108, 33, 500, 91, 204, 15, 66, 301, 42, 88, 19, 250, 77, 134, 5};
    std::vector<int32_t> dec_toks = {11, 22, 33, 500, 44, 55, 66, 77, 88, 99}; /* pos 18..27, crosses sparse threshold at pos=20! */

    /* CPU FP64 Reference */
    RefState rst;
    rst.init(c, 64);
    std::vector<float> ref_prefill_logits;
    for (int32_t tok : prompt) ref_forward_token(rm, rst, tok, ref_prefill_logits);
    std::vector<std::vector<float>> ref_dec_logits(dec_toks.size());
    for (size_t i = 0; i < dec_toks.size(); ++i) ref_forward_token(rm, rst, dec_toks[i], ref_dec_logits[i]);

    /* 2A: Verify exact FP32-activation path (prefill_chunk=8 -> T=8 GEMV + grouped MoE) + Eager vs CUDA Graph decode */
    std::vector<float> eager_prefill(c.vocab_size), graph_prefill(c.vocab_size);
    std::vector<std::vector<float>> eager_dec(dec_toks.size(), std::vector<float>(c.vocab_size));
    std::vector<std::vector<float>> graph_dec(dec_toks.size(), std::vector<float>(c.vocab_size));

    for (int mode = 0; mode < 2; ++mode) {
        Qwen4RuntimeOptions opts;
        opts.max_ctx = 64;
        opts.prefill_chunk = 8;
        opts.use_cuda_graph = (mode == 1);
        opts.greedy = true;

        std::vector<void*> ptrs;
        Qwen4Engine* eng = upload_ref_model(rm, opts, ptrs);
        assert(eng != nullptr);

        auto& pl = (mode == 0) ? eager_prefill : graph_prefill;
        auto& dl = (mode == 0) ? eager_dec : graph_dec;
        assert(qwen4_engine_forward_tokens(eng, prompt.data(), (uint32_t)prompt.size(), pl.data(), false));
        for (size_t i = 0; i < dec_toks.size(); ++i) {
            int32_t next_tok = -1;
            assert(qwen4_engine_decode_step(eng, dec_toks[i], &next_tok, dl[i].data()));
            assert(next_tok == cpu_argmax(dl[i]));
        }
        qwen4_engine_free(eng);
        for (void* p : ptrs) cudaFree(p);
    }

    float pre_err = max_abs_diff(eager_prefill, ref_prefill_logits);
    printf("  Prefill FP32-act (chunk=8, grouped MoE) max_abs_diff vs FP64 CPU = %.3e (argmax %d vs %d)\n",
           pre_err, cpu_argmax(eager_prefill), cpu_argmax(ref_prefill_logits));
    if (pre_err >= 1e-3f || cpu_argmax(eager_prefill) != cpu_argmax(ref_prefill_logits)) {
        fprintf(stderr, "FAIL: Prefill FP32-act parity failed!\n");
        return false;
    }

    float max_dec_err = 0.0f;
    float max_graph_diff = 0.0f;
    for (size_t i = 0; i < dec_toks.size(); ++i) {
        float e_ref = max_abs_diff(eager_dec[i], ref_dec_logits[i]);
        float e_gr  = max_abs_diff(graph_dec[i], eager_dec[i]);
        max_dec_err = std::max(max_dec_err, e_ref);
        max_graph_diff = std::max(max_graph_diff, e_gr);
        if (cpu_argmax(eager_dec[i]) != cpu_argmax(ref_dec_logits[i]) ||
            cpu_argmax(graph_dec[i]) != cpu_argmax(eager_dec[i])) {
            fprintf(stderr, "FAIL: Argmax mismatch at decode step %zu (pos %zu)!\n", i, prompt.size() + i);
            return false;
        }
    }
    printf("  Decode (pos=18..27, dense->sparse@20)   max_abs_diff vs FP64 CPU = %.3e\n", max_dec_err);
    printf("  CUDA Graph vs Eager max_abs_diff across all 10 decode steps      = %.3e\n", max_graph_diff);
    if (max_dec_err >= 1e-3f || max_graph_diff != 0.0f) {
        fprintf(stderr, "FAIL: Decode or Graph parity failed (dec=%.3e, graph=%.3e)\n", max_dec_err, max_graph_diff);
        return false;
    }

    /* 2B: Verify BF16 Tensor Core cuBLAS prefill (T=18 > 8) */
    {
        Qwen4RuntimeOptions opts;
        opts.max_ctx = 64;
        opts.prefill_chunk = 32;
        opts.use_cuda_graph = false;
        std::vector<void*> ptrs;
        Qwen4Engine* eng = upload_ref_model(rm, opts, ptrs);
        assert(eng != nullptr);
        std::vector<float> tc_prefill(c.vocab_size);
        assert(qwen4_engine_forward_tokens(eng, prompt.data(), (uint32_t)prompt.size(), tc_prefill.data(), false));
        float tc_err = max_abs_diff(tc_prefill, ref_prefill_logits);
        float tc_cos = cosine_sim(tc_prefill, ref_prefill_logits);
        printf("  Prefill cuBLAS-BF16 (T=18) max_abs_diff = %.3e, cos = %.6f (argmax %d vs %d)\n",
               tc_err, tc_cos, cpu_argmax(tc_prefill), cpu_argmax(ref_prefill_logits));
        qwen4_engine_free(eng);
        for (void* p : ptrs) cudaFree(p);
        if (tc_cos < 0.9999f || tc_err >= 1e-2f || cpu_argmax(tc_prefill) != cpu_argmax(ref_prefill_logits)) {
            fprintf(stderr, "FAIL: cuBLAS-BF16 prefill failed (err=%g cos=%g)\n", tc_err, tc_cos);
            return false;
        }
    }
    return true;
}

static bool test_q4gb10_file_recipe_b_and_flags() {
    printf("[Test 3] Q4GB10 v1 file round-trip: Recipe B (NVFP4 + FP8_ROW + BF16), norm fold & A_log flags, HF & tiled GDN V-head...\n");
    Qwen4Config c = make_tiny_config();
    std::vector<int32_t> prompt = {3, 19, 500, 42, 101, 202, 7, 88, 99, 12, 34, 56, 78, 90, 111, 222, 333, 444, 15, 25, 35, 45};

    for (int variant = 0; variant < 2; ++variant) {
        const bool pre_fold = (variant == 1);
        const bool pre_neg_A = (variant == 1);
        const bool vhead_tiled = (variant == 1);
        RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW, vhead_tiled, 900 + variant);

        const char* fpath = "/tmp/test_qwen4_recipe_b.q4gb10";
        assert(write_q4gb10_file(fpath, rm, pre_fold, pre_neg_A));

        RefState rst;
        rst.init(c, 64);
        std::vector<float> ref_logits;
        for (int32_t tok : prompt) ref_forward_token(rm, rst, tok, ref_logits);

        Qwen4RuntimeOptions opts;
        opts.max_ctx = 64;
        opts.prefill_chunk = 8;
        opts.use_cuda_graph = true;
        double load_s = 0.0;
        Qwen4Engine* eng = qwen4_engine_load(fpath, nullptr, opts, &load_s);
        assert(eng != nullptr);

        /* Prefill first 18 tokens, then 4 CUDA-Graph decode steps (crossing sparse boundary!) */
        std::vector<float> tmp(c.vocab_size);
        assert(qwen4_engine_forward_tokens(eng, prompt.data(), 18, tmp.data(), false));
        std::vector<float> got_logits(c.vocab_size);
        for (size_t i = 18; i < prompt.size(); ++i) {
            int32_t next_tok = -1;
            assert(qwen4_engine_decode_step(eng, prompt[i], &next_tok, got_logits.data()));
        }

        float err = max_abs_diff(got_logits, ref_logits);
        printf("  Variant %d (fold=%d, negExpA=%d, vTiled=%d, load=%.3fs) max_abs_diff = %.3e (argmax %d vs %d)\n",
               variant, (int)pre_fold, (int)pre_neg_A, (int)vhead_tiled, load_s, err,
               cpu_argmax(got_logits), cpu_argmax(ref_logits));
        qwen4_engine_free(eng);
        /* Also test cuBLAS-BF16 tiled dequant prefill (T=18 > 8) for NVFP4 + FP8_ROW! */
        if (variant == 0) {
            Qwen4RuntimeOptions tc_opts;
            tc_opts.max_ctx = 64;
            tc_opts.prefill_chunk = 32;
            tc_opts.use_cuda_graph = false;
            Qwen4Engine* tc_eng = qwen4_engine_load(fpath, nullptr, tc_opts, nullptr);
            assert(tc_eng != nullptr);
            std::vector<float> tc_logits(c.vocab_size);
            assert(qwen4_engine_forward_tokens(tc_eng, prompt.data(), (uint32_t)prompt.size(), tc_logits.data(), false));
            float tc_err = max_abs_diff(tc_logits, ref_logits);
            float tc_cos = cosine_sim(tc_logits, ref_logits);
            printf("  Recipe B cuBLAS-BF16 tiled-dequant prefill (T=%zu) max_abs_diff = %.3e, cos = %.6f (argmax %d vs %d)\n",
                   prompt.size(), tc_err, tc_cos, cpu_argmax(tc_logits), cpu_argmax(ref_logits));
            qwen4_engine_free(tc_eng);
            if (tc_cos < 0.9999f || tc_err >= 1e-2f || cpu_argmax(tc_logits) != cpu_argmax(ref_logits)) {
                fprintf(stderr, "FAIL: Recipe B cuBLAS-BF16 prefill failed (err=%g cos=%g)\n", tc_err, tc_cos);
                remove(fpath);
                return false;
            }
        }
        remove(fpath);
        if (err >= 1e-3f || cpu_argmax(got_logits) != cpu_argmax(ref_logits)) {
            fprintf(stderr, "FAIL: Recipe B Q4GB10 variant %d failed (err=%g)\n", variant, err);
            return false;
        }
    }
    return true;
}

static bool test_mtp_parity_and_rollback() {
    printf("[Test 4] MTP single-step FP64 parity + speculative decoding (--mtp 1,2,3) forced-rejection rollback...\n");
    Qwen4Config c = make_tiny_config();
    /* Prevent random EOS early stop during rollback stress test */
    c.eos_token_id_0 = 9999;
    c.eos_token_id_1 = 9998;
    RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW, Q4GB10_DTYPE_FP8_ROW, false, 2026);

    std::vector<int32_t> prompt = {10, 20, 30, 500, 40, 50, 60, 70, 80, 90, 100, 110};

    /* 4A: Verify MTP single-step logits at pos = prompt.size()-1 against FP64 CPU reference */
    {
        RefState rst;
        rst.init(c, 64);
        std::vector<float> dummy;
        for (size_t i = 0; i < prompt.size(); ++i) {
            ref_forward_token(rm, rst, prompt[i], dummy);
            if (i + 1 < prompt.size()) {
                /* Populate MTP KV cache for positions 0..P-2 */
                std::vector<float> mlog;
                ref_mtp_step(rm, rst, prompt[i + 1], (uint32_t)i, mlog);
            }
        }
        int32_t next_tok = cpu_argmax(dummy);
        std::vector<float> ref_mtp_logits;
        ref_mtp_step(rm, rst, next_tok, (uint32_t)(prompt.size() - 1), ref_mtp_logits);

        Qwen4RuntimeOptions opts;
        opts.max_ctx = 64;
        opts.prefill_chunk = 8;
        opts.mtp_depth = 1;
        opts.use_cuda_graph = false;

        std::vector<void*> ptrs;
        Qwen4Engine* eng = upload_ref_model(rm, opts, ptrs);
        assert(eng != nullptr);

        /* Run generate with max_new_tokens=0 so prefill warms MTP KV cache identically */
        std::vector<int32_t> out0;
        assert(qwen4_engine_generate(eng, prompt, 0, out0));
        std::vector<float> got_mtp_logits(c.vocab_size);
        int32_t got_argmax = -1;
        assert(qwen4_engine_mtp_step_debug(eng, next_tok, got_mtp_logits.data(), &got_argmax));

        float err = max_abs_diff(got_mtp_logits, ref_mtp_logits);
        printf("  MTP single-step max_abs_diff vs FP64 CPU = %.3e (argmax %d vs %d)\n",
               err, got_argmax, cpu_argmax(ref_mtp_logits));
        qwen4_engine_free(eng);
        for (void* p : ptrs) cudaFree(p);
        if (err >= 1e-3f || got_argmax != cpu_argmax(ref_mtp_logits)) {
            fprintf(stderr, "FAIL: MTP single-step parity failed (err=%g)\n", err);
            return false;
        }
    }

    /* 4B: Compare full generation (--mtp 0 vs --mtp 1, 2, 3) across 14 tokens (with many rejections + sparse boundary!) */
    std::vector<int32_t> baseline_out;
    std::vector<float> baseline_post_logits(c.vocab_size);

    for (uint32_t depth = 0; depth <= 3; ++depth) {
        Qwen4RuntimeOptions opts;
        opts.max_ctx = 64;
        opts.prefill_chunk = 16;
        opts.mtp_depth = depth;
        opts.use_cuda_graph = (depth == 0);
        opts.greedy = true;

        std::vector<void*> ptrs;
        Qwen4Engine* eng = upload_ref_model(rm, opts, ptrs);
        assert(eng != nullptr);

        std::vector<int32_t> out;
        Qwen4BenchStats st{};
        assert(qwen4_engine_generate(eng, prompt, 14, out, &st));

        /* Also do one extra decode step after generation to prove recurrent/PLE/KV state is 100% clean! */
        std::vector<float> post_logits(c.vocab_size);
        int32_t extra_tok = -1;
        assert(qwen4_engine_decode_step(eng, out.back(), &extra_tok, post_logits.data()));

        if (depth == 0) {
            baseline_out = out;
            baseline_post_logits = post_logits;
            printf("  MTP depth=0 baseline: %zu tokens generated, pos=%u\n", out.size(), qwen4_engine_pos(eng));
        } else {
            float post_err = max_abs_diff(post_logits, baseline_post_logits);
            bool match = (out == baseline_out);
            printf("  MTP depth=%u: exact_token_match=%s, drafted=%llu, accepted=%llu, post_rollback_logit_diff=%.3e\n",
                   depth, match ? "YES" : "NO",
                   (unsigned long long)st.mtp_drafted, (unsigned long long)st.mtp_accepted, post_err);
            if (!match || post_err >= 1e-4f) {
                fprintf(stderr, "FAIL: MTP depth=%u diverged from depth=0! match=%d post_err=%g\n",
                        depth, (int)match, post_err);
                fprintf(stderr, "  depth=0: %s\n", qwen4_format_token_ids(baseline_out).c_str());
                fprintf(stderr, "  depth=%u: %s\n", depth, qwen4_format_token_ids(out).c_str());
                qwen4_engine_free(eng);
                for (void* p : ptrs) cudaFree(p);
                return false;
            }
        }
        qwen4_engine_free(eng);
        for (void* p : ptrs) cudaFree(p);
    }
    return true;
}

/* ============================================================================
 * Test 6: Batched Multi-Session Parity (B=4, B=8, B=16 vs independent B=1,
 *         cross-session isolation, QSA dense->sparse + PLE EOS + FP8 KV/Idx,
 *         and CUDA Graph vs Eager 0.000e+00 parity!)
 * ============================================================================ */
static bool test_batched_multisession_parity() {
    printf("[Test 6] Batched Multi-Session Parity (B=4, B=8 BF16 & B=8, B=16 Recipe-B NVFP4+FP8, Graph vs Eager)...\n");

    /* 6A: Full 4-layer BF16 model (GDN + PLE + QSA dense->sparse@20 + MoE) at B=4 and B=8 */
    {
        Qwen4Config c = make_tiny_config();
        RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_BF16, Q4GB10_DTYPE_BF16, Q4GB10_DTYPE_BF16, false, 7777);

        /* 8 distinct prompts of varying lengths (11..23 tokens, crossing sparse threshold 20 & containing PLE EOS!) */
        std::vector<std::vector<int32_t>> all_prompts(8);
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t len = 11u + s * 2u; /* 11, 13, 15, 17, 19, 21, 23, 25 -> mixed dense & sparse! */
            all_prompts[s].resize(len);
            for (uint32_t i = 0; i < len; ++i) {
                if (i == 4u + (s % 3u)) {
                    all_prompts[s][i] = c.ple_eos_id;
                } else {
                    all_prompts[s][i] = (int32_t)(((s + 1u) * 37u + i * 19u + 5u) % (c.vocab_size - 4u));
                }
            }
        }

        const uint32_t N_STEPS = 8u;
        /* Independent B=1 reference runs */
        std::vector<std::vector<int32_t>> ref_tokens(8);
        std::vector<std::vector<std::vector<float>>> ref_logits(8);
        {
            Qwen4RuntimeOptions o1;
            o1.max_ctx = 64;
            o1.max_batch = 1;
            o1.prefill_chunk = 8;
            o1.use_cuda_graph = false;
            o1.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng1 = upload_ref_model(rm, o1, ptrs);
            assert(eng1 != nullptr);

            for (uint32_t s = 0; s < 8u; ++s) {
                qwen4_engine_reset(eng1);
                int32_t tok = 0;
                std::vector<float> lg0(c.vocab_size);
                assert(qwen4_engine_prefill_session(eng1, 0u, all_prompts[s].data(),
                                                     (uint32_t)all_prompts[s].size(), &tok, lg0.data()));
                ref_tokens[s].push_back(tok);
                ref_logits[s].push_back(lg0);
                for (uint32_t step = 1u; step < N_STEPS; ++step) {
                    int32_t next_tok = 0;
                    std::vector<float> lg(c.vocab_size);
                    assert(qwen4_engine_decode_step(eng1, tok, &next_tok, lg.data()));
                    ref_tokens[s].push_back(next_tok);
                    ref_logits[s].push_back(lg);
                    tok = next_tok;
                }
            }
            qwen4_engine_free(eng1);
            for (void* p : ptrs) cudaFree(p);
        }

        for (uint32_t B : {4u, 8u}) {
            /* Eager batched decode with full logit check vs B=1 */
            Qwen4RuntimeOptions ob;
            ob.max_ctx = 64;
            ob.max_batch = B;
            ob.prefill_chunk = 8;
            ob.use_cuda_graph = false;
            ob.greedy = true;
            std::vector<void*> ptrs_e;
            Qwen4Engine* eng_e = upload_ref_model(rm, ob, ptrs_e);
            assert(eng_e != nullptr);

            std::vector<int32_t> cur_toks(B), next_toks(B);
            std::vector<std::vector<int32_t>> eager_toks(B);
            float max_logit_err = 0.0f;
            for (uint32_t s = 0; s < B; ++s) {
                std::vector<float> lg0(c.vocab_size);
                assert(qwen4_engine_prefill_session(eng_e, s, all_prompts[s].data(),
                                                     (uint32_t)all_prompts[s].size(), &cur_toks[s], lg0.data()));
                max_logit_err = std::max(max_logit_err, max_abs_diff(lg0, ref_logits[s][0]));
                eager_toks[s].push_back(cur_toks[s]);
            }
            for (uint32_t step = 1u; step < N_STEPS; ++step) {
                std::vector<float> blg((size_t)B * c.vocab_size);
                assert(qwen4_engine_decode_batch_step(eng_e, B, cur_toks.data(), next_toks.data(), blg.data()));
                for (uint32_t s = 0; s < B; ++s) {
                    std::vector<float> slg(blg.begin() + (size_t)s * c.vocab_size,
                                           blg.begin() + (size_t)(s + 1u) * c.vocab_size);
                    max_logit_err = std::max(max_logit_err, max_abs_diff(slg, ref_logits[s][step]));
                    eager_toks[s].push_back(next_toks[s]);
                    cur_toks[s] = next_toks[s];
                }
            }
            qwen4_engine_free(eng_e);
            for (void* p : ptrs_e) cudaFree(p);

            /* CUDA-Graph batched decode via qwen4_engine_generate_batch + post-step logit check */
            ob.use_cuda_graph = true;
            std::vector<void*> ptrs_g;
            Qwen4Engine* eng_g = upload_ref_model(rm, ob, ptrs_g);
            assert(eng_g != nullptr);

            std::vector<std::vector<int32_t>> sub_prompts(all_prompts.begin(), all_prompts.begin() + B);
            std::vector<std::vector<int32_t>> graph_toks;
            Qwen4BenchStats st{};
            assert(qwen4_engine_generate_batch(eng_g, sub_prompts, N_STEPS, graph_toks, &st));

            /* Verify CUDA Graph vs Eager exact token match + logit parity on next step */
            float graph_vs_eager_err = 0.0f;
            bool tok_match_graph = true;
            {
                std::vector<int32_t> g_cur(B), g_nxt(B);
                for (uint32_t s = 0; s < B; ++s) g_cur[s] = graph_toks[s].back();
                std::vector<float> g_lg((size_t)B * c.vocab_size);
                assert(qwen4_engine_decode_batch_step(eng_g, B, g_cur.data(), g_nxt.data(), g_lg.data()));

                /* Run same extra step in a fresh Eager engine */
                ob.use_cuda_graph = false;
                std::vector<void*> ptrs_e2;
                Qwen4Engine* eng_e2 = upload_ref_model(rm, ob, ptrs_e2);
                assert(eng_e2 != nullptr);
                std::vector<std::vector<int32_t>> e2_toks;
                assert(qwen4_engine_generate_batch(eng_e2, sub_prompts, N_STEPS, e2_toks, nullptr));
                if (e2_toks != graph_toks) tok_match_graph = false;
                std::vector<float> e2_lg((size_t)B * c.vocab_size);
                assert(qwen4_engine_decode_batch_step(eng_e2, B, g_cur.data(), g_nxt.data(), e2_lg.data()));
                graph_vs_eager_err = max_abs_diff(g_lg, e2_lg);
                qwen4_engine_free(eng_e2);
                for (void* p : ptrs_e2) cudaFree(p);
            }
            qwen4_engine_free(eng_g);
            for (void* p : ptrs_g) cudaFree(p);

            bool tok_match_b1 = true;
            for (uint32_t s = 0; s < B; ++s) {
                if (eager_toks[s] != ref_tokens[s]) tok_match_b1 = false;
                /* graph_toks stops at EOS per session, so verify prefix matches ref_tokens exactly */
                if (graph_toks[s].empty() || graph_toks[s].size() > ref_tokens[s].size()) tok_match_graph = false;
                for (size_t i = 0; i < graph_toks[s].size() && i < ref_tokens[s].size(); ++i) {
                    if (graph_toks[s][i] != ref_tokens[s][i]) tok_match_graph = false;
                }
            }
            printf("  BF16     B=%-2u vs B=1 max_abs_diff = %.3e, exact_tokens=%s, Graph_vs_Eager=%.3e (%s)\n",
                   B, max_logit_err, tok_match_b1 ? "YES" : "NO",
                   graph_vs_eager_err, tok_match_graph ? "YES" : "NO");
            if (max_logit_err >= 1e-4f || !tok_match_b1 || graph_vs_eager_err != 0.0f || !tok_match_graph) {
                fprintf(stderr, "FAIL: Batched BF16 parity failed for B=%u!\n", B);
                return false;
            }
        }
    }

    /* 6B: Recipe-B (NVFP4 + FP8_ROW + BF16) + --kv-fp8 --indexer-fp8 at B=4, B=8, B=16, B=32 (exercises dedup + batch-pack MoE!) */
    {
        Qwen4Config c = make_tiny_config();
        RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW, false, 8888);
        const char* path = "/tmp/test_qwen4_batch_recipe_b.q4gb10";
        assert(write_q4gb10_file(path, rm, true, true));

        std::vector<std::vector<int32_t>> all_prompts(32);
        for (uint32_t s = 0; s < 32u; ++s) {
            const uint32_t len = 10u + (s % 6u) * 3u; /* 10..25 tokens */
            all_prompts[s].resize(len);
            for (uint32_t i = 0; i < len; ++i) {
                all_prompts[s][i] = (int32_t)(((s + 3u) * 29u + i * 13u + 7u) % (c.vocab_size - 4u));
            }
        }

        const uint32_t N_STEPS = 6u;
        std::vector<std::vector<int32_t>> ref_tokens(32);
        std::vector<std::vector<float>> ref_last_logits(32);
        {
            Qwen4RuntimeOptions o1;
            o1.max_ctx = 64;
            o1.max_batch = 1;
            o1.prefill_chunk = 16;
            o1.kv_fp8 = true;
            o1.indexer_fp8 = true;
            o1.use_cuda_graph = false;
            o1.greedy = true;
            Qwen4Engine* eng1 = qwen4_engine_load(path, nullptr, o1);
            assert(eng1 != nullptr);
            for (uint32_t s = 0; s < 32u; ++s) {
                qwen4_engine_reset(eng1);
                int32_t tok = 0;
                assert(qwen4_engine_prefill_session(eng1, 0u, all_prompts[s].data(),
                                                     (uint32_t)all_prompts[s].size(), &tok, nullptr));
                ref_tokens[s].push_back(tok);
                for (uint32_t step = 1u; step < N_STEPS; ++step) {
                    int32_t nt = 0;
                    std::vector<float> lg(c.vocab_size);
                    assert(qwen4_engine_decode_step(eng1, tok, &nt, (step + 1u == N_STEPS) ? lg.data() : nullptr));
                    ref_tokens[s].push_back(nt);
                    if (step + 1u == N_STEPS) ref_last_logits[s] = std::move(lg);
                    tok = nt;
                }
            }
            qwen4_engine_free(eng1);
        }

        for (uint32_t B : {4u, 8u, 16u, 32u}) {
            Qwen4RuntimeOptions ob;
            ob.max_ctx = 64;
            ob.max_batch = B;
            ob.prefill_chunk = 16;
            ob.kv_fp8 = true;
            ob.indexer_fp8 = true;
            ob.use_cuda_graph = true;
            ob.greedy = true;
            Qwen4Engine* eng_g = qwen4_engine_load(path, nullptr, ob);
            assert(eng_g != nullptr);

            std::vector<std::vector<int32_t>> sub_prompts(all_prompts.begin(), all_prompts.begin() + B);
            std::vector<std::vector<int32_t>> graph_toks;
            assert(qwen4_engine_generate_batch(eng_g, sub_prompts, N_STEPS, graph_toks, nullptr));

            /* Also verify final step logits vs independent B=1 */
            ob.use_cuda_graph = false;
            Qwen4Engine* eng_e = qwen4_engine_load(path, nullptr, ob);
            assert(eng_e != nullptr);
            std::vector<int32_t> cur(B), nxt(B);
            for (uint32_t s = 0; s < B; ++s) {
                assert(qwen4_engine_prefill_session(eng_e, s, all_prompts[s].data(),
                                                     (uint32_t)all_prompts[s].size(), &cur[s], nullptr));
            }
            float max_err = 0.0f;
            for (uint32_t step = 1u; step < N_STEPS; ++step) {
                std::vector<float> blg((size_t)B * c.vocab_size);
                assert(qwen4_engine_decode_batch_step(eng_e, B, cur.data(), nxt.data(),
                                                      (step + 1u == N_STEPS) ? blg.data() : nullptr));
                if (step + 1u == N_STEPS) {
                    for (uint32_t s = 0; s < B; ++s) {
                        std::vector<float> slg(blg.begin() + (size_t)s * c.vocab_size,
                                               blg.begin() + (size_t)(s + 1u) * c.vocab_size);
                        max_err = std::max(max_err, max_abs_diff(slg, ref_last_logits[s]));
                    }
                }
                cur = nxt;
            }
            qwen4_engine_free(eng_e);
            qwen4_engine_free(eng_g);

            bool match = true;
            for (uint32_t s = 0; s < B; ++s) {
                if (graph_toks[s].empty() || graph_toks[s].size() > ref_tokens[s].size()) match = false;
                for (size_t i = 0; i < graph_toks[s].size() && i < ref_tokens[s].size(); ++i) {
                    if (graph_toks[s][i] != ref_tokens[s][i]) match = false;
                }
            }
            printf("  Recipe-B B=%-2u (FP8 KV+Idx, CUDA Graph) vs B=1 max_abs_diff = %.3e, exact_tokens=%s\n",
                   B, max_err, match ? "YES" : "NO");
            if (max_err >= 1e-4f || !match) {
                fprintf(stderr, "FAIL: Batched Recipe-B parity failed for B=%u!\n", B);
                return false;
            }
        }
        remove(path);
    }

    return true;
}

/* ============================================================================
 * Test 7: P0 Stale-Residual Prefill Write-Back (T=40 > 32, E=2048, r_bf16_active)
 *         + Hygiene #2 (max_ctx guard) & Hygiene #3 (Q4GB10 loader + CRC32)
 * ============================================================================ */
static bool test_p0_bf16_residual_and_hygiene() {
    printf("[Test 7] P0 BF16-residual prefill write-back (T=40, E=2048, --eval-positions + MTP warm-up) + Hygiene checks...\n");

    /* 7A: Construct E=2048, hc=4, 4-layer Recipe-B synthetic model so r_bf16_active == true for T > 32! */
    {
        Qwen4Config c = make_tiny_config();
        c.vocab_size = 256;
        c.hidden_size = 2048;
        c.num_layers = 4;
        c.hc_count = 4;
        c.hc_lowrank = 256;
        c.num_experts = 16;
        c.num_experts_per_tok = 4;
        c.moe_ff = 128;
        c.shared_ff = 128;
        c.ple_heads_per_ngram = 8; /* (3-1)*8 = 16 heads * 128 = 2048 == hidden_size */
        c.ple_row_dim = 128;
        c.ple_eos_id = 250;
        c.eos_token_id_0 = 9999;
        c.eos_token_id_1 = 9998;

        RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW, false, 5050);

        /* T=40 > MAX_BATCH_SESSIONS(32) prompt containing PLE EOS reset token */
        std::vector<int32_t> prompt(40);
        for (uint32_t i = 0; i < 40u; ++i) {
            prompt[i] = (i == 9u || i == 27u) ? c.ple_eos_id : (int32_t)((i * 17u + 11u) % 240u);
        }
        const std::vector<uint32_t> eval_pos = {0u, 1u, 5u, 19u, 31u, 38u, 39u};
        const char* ref_logits_path  = "/tmp/test_p0_eval_ref.bin";
        const char* fast_logits_path = "/tmp/test_p0_eval_fast.bin";

        /* Reference path: prefill_chunk=16, prefill_mode=2 (r_bf16_active == false) */
        std::vector<float> ref_eval_logits(eval_pos.size() * c.vocab_size);
        std::vector<float> ref_mtp_logits(c.vocab_size);
        {
            Qwen4RuntimeOptions o_ref;
            o_ref.max_ctx = 128;
            o_ref.prefill_chunk = 16;
            o_ref.prefill_mode = 2;
            o_ref.mtp_depth = 1;
            o_ref.use_cuda_graph = false;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o_ref, ptrs);
            assert(eng != nullptr);

            std::vector<int32_t> out0;
            assert(qwen4_engine_generate(eng, prompt, 0, out0, nullptr, ref_logits_path, false, &eval_pos));

            FILE* fp = fopen(ref_logits_path, "rb");
            assert(fp != nullptr);
            assert(fread(ref_eval_logits.data(), sizeof(float), ref_eval_logits.size(), fp) == ref_eval_logits.size());
            fclose(fp);
            remove(ref_logits_path);

            int32_t next_tok = 42;
            int32_t ref_mtp_argmax = -1;
            assert(qwen4_engine_mtp_step_debug(eng, next_tok, ref_mtp_logits.data(), &ref_mtp_argmax));

            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }

        /* Fast BF16-residual path: prefill_chunk=64, prefill_mode=1 (T=40 > 32 => r_bf16_active == true!) */
        std::vector<float> fast_eval_logits(eval_pos.size() * c.vocab_size);
        std::vector<float> all_rows_logits((size_t)prompt.size() * c.vocab_size);
        std::vector<float> fast_mtp_logits(c.vocab_size);
        std::vector<int32_t> mtp0_out, mtp1_out;
        {
            Qwen4RuntimeOptions o_fast;
            o_fast.max_ctx = 128;
            o_fast.prefill_chunk = 64;
            o_fast.prefill_mode = 1;
            o_fast.mtp_depth = 1;
            o_fast.use_cuda_graph = false;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o_fast, ptrs);
            assert(eng != nullptr);

            /* all_logit_rows=true reference on exact same r_bf16_active path */
            assert(qwen4_engine_forward_tokens(eng, prompt.data(), (uint32_t)prompt.size(), all_rows_logits.data(), true));

            /* qwen4_engine_generate with all_logit_rows=false + eval_positions + MTP warm-up */
            std::vector<int32_t> out0;
            assert(qwen4_engine_generate(eng, prompt, 0, out0, nullptr, fast_logits_path, false, &eval_pos));

            FILE* fp = fopen(fast_logits_path, "rb");
            assert(fp != nullptr);
            assert(fread(fast_eval_logits.data(), sizeof(float), fast_eval_logits.size(), fp) == fast_eval_logits.size());
            fclose(fp);
            remove(fast_logits_path);

            int32_t next_tok = 42;
            int32_t fast_mtp_argmax = -1;
            assert(qwen4_engine_mtp_step_debug(eng, next_tok, fast_mtp_logits.data(), &fast_mtp_argmax));

            /* Clean test: compare fresh mtp_depth=1 vs fresh mtp_depth=0 on T=40 */
            assert(qwen4_engine_generate(eng, prompt, 8, mtp1_out));

            /* Hygiene #2: verify prompt length > max_ctx fails cleanly */
            std::vector<int32_t> over_prompt(140, 1);
            std::vector<int32_t> over_out;
            if (qwen4_engine_generate(eng, over_prompt, 4, over_out)) {
                fprintf(stderr, "FAIL: Hygiene #2 max_ctx guard did not reject P=140 > max_ctx=128!\n");
                qwen4_engine_free(eng);
                for (void* p : ptrs) cudaFree(p);
                return false;
            }

            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }
        {
            Qwen4RuntimeOptions o_m0;
            o_m0.max_ctx = 128;
            o_m0.prefill_chunk = 64;
            o_m0.prefill_mode = 1;
            o_m0.mtp_depth = 0;
            o_m0.use_cuda_graph = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o_m0, ptrs);
            assert(eng != nullptr);
            assert(qwen4_engine_generate(eng, prompt, 8, mtp0_out));
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }

        float min_all_rows_cos = 1.0f;
        float min_eval_cos = 1.0f;
        for (size_t i = 0; i < eval_pos.size(); ++i) {
            std::vector<float> rv(ref_eval_logits.begin() + i * c.vocab_size, ref_eval_logits.begin() + (i + 1) * c.vocab_size);
            std::vector<float> fv(fast_eval_logits.begin() + i * c.vocab_size, fast_eval_logits.begin() + (i + 1) * c.vocab_size);
            const uint32_t p = eval_pos[i];
            std::vector<float> av(all_rows_logits.begin() + (size_t)p * c.vocab_size, all_rows_logits.begin() + (size_t)(p + 1u) * c.vocab_size);
            min_all_rows_cos = std::min(min_all_rows_cos, cosine_sim(fv, av));
            min_eval_cos = std::min(min_eval_cos, cosine_sim(rv, fv));
        }
        float mtp_cos = cosine_sim(ref_mtp_logits, fast_mtp_logits);
        bool mtp_tok_match = (mtp0_out == mtp1_out);
        printf("  P0 T=40 (r_bf16_active) eval-pos vs all_rows min_cos = %.6f, vs mode2 min_cos = %.6f, MTP warm-up cos = %.6f, mtp1==mtp0: %s\n",
               min_all_rows_cos, min_eval_cos, mtp_cos, mtp_tok_match ? "YES" : "NO");
        if (!mtp_tok_match) {
            fprintf(stderr, "  mtp0_out: %s\n", qwen4_format_token_ids(mtp0_out).c_str());
            fprintf(stderr, "  mtp1_out: %s\n", qwen4_format_token_ids(mtp1_out).c_str());
        }
        if (min_all_rows_cos < 0.99f || min_eval_cos < 0.99f || mtp_cos < 0.99f || !mtp_tok_match) {
            fprintf(stderr, "FAIL: P0 stale-residual regression check failed!\n");
            return false;
        }
    }

    /* 7B: Hygiene #3 (.q4gb10 file_size, bounds check, and --verify-checksum CRC32 validation) */
    {
        Qwen4Config c = make_tiny_config();
        RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW, false, 6060);
        const char* fpath = "/tmp/test_qwen4_crc_hygiene.q4gb10";
        assert(write_q4gb10_file(fpath, rm, true, true));

        Qwen4RuntimeOptions opts;
        opts.max_ctx = 64;
        opts.prefill_chunk = 8;
        opts.verify_checksum = true;
        Qwen4Engine* eng = qwen4_engine_load(fpath, nullptr, opts, nullptr);
        if (!eng) {
            fprintf(stderr, "FAIL: Hygiene #3 valid Q4GB10 failed --verify-checksum load!\n");
            remove(fpath);
            return false;
        }
        qwen4_engine_free(eng);

        /* Corrupt 1 payload byte -> verify_checksum must reject */
        {
            FILE* fp = fopen(fpath, "r+b");
            assert(fp != nullptr);
            q4gb10_header_t hdr{};
            assert(fread(&hdr, sizeof(hdr), 1, fp) == 1);
            assert(fseek(fp, (long)hdr.data_offset, SEEK_SET) == 0);
            uint8_t b = 0;
            assert(fread(&b, 1, 1, fp) == 1);
            b ^= 0xFFu;
            assert(fseek(fp, (long)hdr.data_offset, SEEK_SET) == 0);
            assert(fwrite(&b, 1, 1, fp) == 1);
            fclose(fp);

            Qwen4Engine* bad_crc = qwen4_engine_load(fpath, nullptr, opts, nullptr);
            if (bad_crc != nullptr) {
                fprintf(stderr, "FAIL: Hygiene #3 corrupted byte was NOT caught by --verify-checksum!\n");
                qwen4_engine_free(bad_crc);
                remove(fpath);
                return false;
            }
        }

        /* Truncate file by 16 bytes -> fstat size check must reject even with verify_checksum=false */
        {
            FILE* fp = fopen(fpath, "rb");
            assert(fp != nullptr);
            fseek(fp, 0, SEEK_END);
            long sz = ftell(fp);
            fclose(fp);
            assert(sz > 64);
            assert(truncate(fpath, sz - 16) == 0);

            opts.verify_checksum = false;
            Qwen4Engine* bad_sz = qwen4_engine_load(fpath, nullptr, opts, nullptr);
            if (bad_sz != nullptr) {
                fprintf(stderr, "FAIL: Hygiene #3 truncated file was NOT caught by fstat file_size check!\n");
                qwen4_engine_free(bad_sz);
                remove(fpath);
                return false;
            }
        }
        remove(fpath);
        printf("  Hygiene #2 (max_ctx guard) + Hygiene #3 (fstat size + CRC32 checksum): PASS\n");
    }

    return true;
}

/* ============================================================================
 * Test 8: Batched Speculative Decoding (--batch 4 --mtp 1) Lossless Parity
 *         vs --batch 4 --mtp 0 (CUDA Graph + Eager, Recipe-B NVFP4/FP8 & BF16,
 *         exercising both mixed accept n_acc==1 and reject n_acc==0 rollback!)
 * ============================================================================ */
static bool test_batched_mtp1_lossless_parity() {
    printf("[Test 8] Batched --batch 4 --mtp 1 lossless parity vs --batch 4 --mtp 0 (Graph + Eager)...\n");

    auto run_case = [](const char* label, const Qwen4Config& c,
                       uint32_t dt_exp, uint32_t dt_dense, uint32_t dt_hc_lm,
                       bool vhead_tiled, bool kv_fp8, bool idx_fp8,
                       uint32_t seed,
                       const std::vector<std::vector<int32_t>>& prompts,
                       uint32_t max_new_tokens,
                       bool require_mixed_accept,
                       uint32_t mtp_k = 1u) -> bool
    {
        RefModel rm = build_synthetic_model(c, dt_exp, dt_dense, dt_hc_lm, vhead_tiled, seed);

        auto make_opts = [&](uint32_t mtp_depth, bool use_graph) {
            Qwen4RuntimeOptions o;
            o.max_ctx = 128;
            o.prefill_chunk = 16;
            o.max_batch = (uint32_t)prompts.size();
            o.mtp_depth = mtp_depth;
            o.kv_fp8 = kv_fp8;
            o.indexer_fp8 = idx_fp8;
            o.use_cuda_graph = use_graph;
            o.greedy = true;
            return o;
        };

        std::vector<std::vector<int32_t>> ref_out, mtp_graph_out, mtp_eager_out;
        Qwen4BenchStats st_ref{}, st_graph{}, st_eager{};

        {
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, make_opts(0u, true), ptrs);
            assert(eng != nullptr);
            assert(qwen4_engine_generate_batch(eng, prompts, max_new_tokens, ref_out, &st_ref));
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }
        {
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, make_opts(mtp_k, true), ptrs);
            assert(eng != nullptr);
            assert(qwen4_engine_generate_batch(eng, prompts, max_new_tokens, mtp_graph_out, &st_graph));
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }
        {
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, make_opts(mtp_k, false), ptrs);
            assert(eng != nullptr);
            assert(qwen4_engine_generate_batch(eng, prompts, max_new_tokens, mtp_eager_out, &st_eager));
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }

        const bool graph_ok = (ref_out == mtp_graph_out);
        const bool eager_ok = (ref_out == mtp_eager_out);
        const bool stats_ok = (st_graph.mtp_cycles > 0 && st_graph.mtp_drafted > 0 &&
                               st_eager.mtp_cycles > 0 && st_eager.mtp_drafted > 0 &&
                               st_graph.mtp_accepted == st_eager.mtp_accepted);
        const bool mixed_ok = (!require_mixed_accept) ||
                              (st_graph.mtp_accepted > 0 && st_graph.mtp_accepted < st_graph.mtp_drafted);

        printf("  %s: B=%zu max_new=%u graph_match=%s eager_match=%s accepted=%llu/%llu (avg_acc=%.3f)\n",
               label, prompts.size(), max_new_tokens,
               graph_ok ? "YES" : "NO",
               eager_ok ? "YES" : "NO",
               (unsigned long long)st_graph.mtp_accepted,
               (unsigned long long)st_graph.mtp_drafted,
               st_graph.mtp_cycles > 0
                   ? (double)(st_graph.mtp_accepted + st_graph.mtp_cycles) / (double)st_graph.mtp_cycles
                   : 0.0);

        if (!graph_ok || !eager_ok || !stats_ok || !mixed_ok) {
            for (size_t s = 0; s < prompts.size(); ++s) {
                if (ref_out[s] != mtp_graph_out[s] || ref_out[s] != mtp_eager_out[s]) {
                    fprintf(stderr, "  MISMATCH session %zu:\n", s);
                    fprintf(stderr, "    ref  : %s\n", qwen4_format_token_ids(ref_out[s]).c_str());
                    fprintf(stderr, "    graph: %s\n", qwen4_format_token_ids(mtp_graph_out[s]).c_str());
                    fprintf(stderr, "    eager: %s\n", qwen4_format_token_ids(mtp_eager_out[s]).c_str());
                }
            }
            if (!mixed_ok) {
                fprintf(stderr, "  FAIL: expected both accepted and rejected drafts in %s!\n", label);
            }
            return false;
        }
        return true;
    };

    /* 8A: Recipe-B NVFP4 + FP8 + FP8 KV/Idx, vhead_tiled=true, heterogeneous prompt lengths
     *     (len=1, PLE EOS reset, sparse QSA boundary pos>=20) + odd & even max_new_tokens */
    {
        Qwen4Config c = make_tiny_config();
        c.eos_token_id_0 = 9999;
        c.eos_token_id_1 = 9998;
        std::vector<std::vector<int32_t>> prompts = {
            {7},
            {11, 22, c.ple_eos_id, 33, 44, 55, 66},
            {3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46, 26, 43, 38, 32, 79, 50, 28, 84, 19, 71, 69},
            {101, 202, 303, 404, 12, 23, 34, 45, 56, 67, 78, 89}
        };
        if (!run_case("8A-RecipeB-even16", c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW,
                      true, true, true, 8101, prompts, 16u, false)) return false;
        if (!run_case("8A-RecipeB-odd15",  c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW,
                      true, true, true, 8102, prompts, 15u, false)) return false;
    }

    /* 8B: Small-vocab (V=8) BF16 + Recipe-B mixed-accept stress test:
     *     guarantees simultaneous n_acc==1 (commit + MTP KV absorb) & n_acc==0 (rollback) within the same batch! */
    {
        Qwen4Config c = make_tiny_config();
        c.vocab_size = 8;
        c.ple_eos_id = 7;
        c.eos_token_id_0 = 9999;
        c.eos_token_id_1 = 9998;
        std::vector<std::vector<int32_t>> prompts = {
            {1, 2, 3, 4, 5, 6},
            {0, 7, 2, 4, 1, 3, 5, 6, 0, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6},
            {5, 4, 3},
            {2, 6, 1, 7, 0, 3, 5, 2, 4}
        };
        if (!run_case("8B-MixedAcc-BF16", c, Q4GB10_DTYPE_BF16, Q4GB10_DTYPE_BF16, Q4GB10_DTYPE_BF16,
                      false, false, false, 8201, prompts, 20u, true, 1u)) return false;
        if (!run_case("8B-MixedAcc-RecipeB-FP8KV", c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW,
                      true, true, true, 8202, prompts, 20u, true, 1u)) return false;
        if (!run_case("8C-MixedAcc-MTP2-RecipeB", c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW,
                      true, true, true, 8203, prompts, 21u, true, 2u)) return false;
        if (!run_case("8D-MixedAcc-MTP3-RecipeB", c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW,
                      true, true, true, 8204, prompts, 22u, true, 3u)) return false;
    }

    return true;
}

/* ============================================================================
 * Test 9: Ragged Multi-Request Parallel Prefill Parity vs Sequential Prefill
 *         (Heterogeneous lengths, PLE EOS resets, QSA dense->sparse, multi-round
 *          super-batch chunking, E=2048 r_bf16_active + FP16 WY TC + NVFP4 MoE
 *          + 5/5 bit-exact determinism!)
 * ============================================================================ */
static bool test_ragged_parallel_prefill_parity() {
    printf("[Test 9] Ragged Multi-Request Parallel Prefill parity vs sequential prefill...\n");

    /* 9A: Heterogeneous tiny-config B=4 & B=8 (BF16 mode-2 and Recipe-B FP8 KV+Idx, single & multi-round) */
    {
        Qwen4Config c = make_tiny_config();
        c.eos_token_id_0 = 9999;
        c.eos_token_id_1 = 9998;
        RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW, true, 9001);

        std::vector<std::vector<int32_t>> all_prompts(8);
        const uint32_t lens[8] = {1u, 3u, 11u, 25u, 7u, 19u, 29u, 14u};
        for (uint32_t s = 0; s < 8u; ++s) {
            all_prompts[s].resize(lens[s]);
            for (uint32_t i = 0; i < lens[s]; ++i) {
                if (lens[s] > 5u && i == (s % 4u) + 2u) {
                    all_prompts[s][i] = c.ple_eos_id;
                } else {
                    all_prompts[s][i] = (int32_t)(((s + 2u) * 41u + i * 17u + 3u) % (c.vocab_size - 4u));
                }
            }
        }

        const uint32_t N_STEPS = 6u;
        for (uint32_t B : {4u, 8u}) {
            for (uint32_t chunk : {32u, 128u}) {
                std::vector<std::vector<int32_t>> prompts(all_prompts.begin(), all_prompts.begin() + B);

                /* Sequential reference via qwen4_engine_prefill_session + qwen4_engine_decode_batch_step */
                std::vector<std::vector<int32_t>> seq_toks(B);
                std::vector<float> seq_step0_logits((size_t)B * c.vocab_size);
                std::vector<float> seq_post_logits((size_t)B * c.vocab_size);
                {
                    Qwen4RuntimeOptions o;
                    o.max_ctx = 64;
                    o.max_batch = B;
                    o.prefill_chunk = chunk;
                    o.prefill_mode = 2;
                    o.kv_fp8 = true;
                    o.indexer_fp8 = true;
                    o.use_cuda_graph = false;
                    o.greedy = true;
                    std::vector<void*> ptrs;
                    Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
                    assert(eng != nullptr);
                    std::vector<int32_t> cur(B), nxt(B);
                    for (uint32_t s = 0; s < B; ++s) {
                        assert(qwen4_engine_prefill_session(eng, s, prompts[s].data(), (uint32_t)prompts[s].size(),
                                                            &cur[s], seq_step0_logits.data() + (size_t)s * c.vocab_size));
                        seq_toks[s].push_back(cur[s]);
                    }
                    for (uint32_t step = 1u; step < N_STEPS; ++step) {
                        assert(qwen4_engine_decode_batch_step(eng, B, cur.data(), nxt.data(),
                                                              (step + 1u == N_STEPS) ? seq_post_logits.data() : nullptr));
                        for (uint32_t s = 0; s < B; ++s) seq_toks[s].push_back(nxt[s]);
                        cur = nxt;
                    }
                    qwen4_engine_free(eng);
                    for (void* p : ptrs) cudaFree(p);
                }

                /* Ragged parallel prefill (mode=2 exact activation parity vs sequential short-prompt FP32 decode) */
                std::vector<std::vector<int32_t>> rag_toks;
                std::vector<float> rag_post_logits((size_t)B * c.vocab_size);
                {
                    Qwen4RuntimeOptions o;
                    o.max_ctx = 64;
                    o.max_batch = B;
                    o.prefill_chunk = chunk;
                    o.prefill_mode = 2;
                    o.kv_fp8 = true;
                    o.indexer_fp8 = true;
                    o.use_cuda_graph = false;
                    o.greedy = true;
                    std::vector<void*> ptrs;
                    Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
                    assert(eng != nullptr);
                    assert(qwen4_engine_generate_batch(eng, prompts, N_STEPS - 1u, rag_toks, nullptr));
                    std::vector<int32_t> cur(B), nxt(B);
                    for (uint32_t s = 0; s < B; ++s) cur[s] = rag_toks[s].back();
                    assert(qwen4_engine_decode_batch_step(eng, B, cur.data(), nxt.data(), rag_post_logits.data()));
                    for (uint32_t s = 0; s < B; ++s) rag_toks[s].push_back(nxt[s]);
                    qwen4_engine_free(eng);
                    for (void* p : ptrs) cudaFree(p);
                }

                float min_cos = 1.0f;
                float max_diff = 0.0f;
                bool tok_ok = (seq_toks == rag_toks);
                for (uint32_t s = 0; s < B; ++s) {
                    std::vector<float> sv(seq_post_logits.begin() + (size_t)s * c.vocab_size,
                                          seq_post_logits.begin() + (size_t)(s + 1u) * c.vocab_size);
                    std::vector<float> rv(rag_post_logits.begin() + (size_t)s * c.vocab_size,
                                          rag_post_logits.begin() + (size_t)(s + 1u) * c.vocab_size);
                    min_cos = std::min(min_cos, cosine_sim(sv, rv));
                    max_diff = std::max(max_diff, max_abs_diff(sv, rv));
                }
                printf("  9A Recipe-B B=%u chunk=%-3u (mode2): min_cos=%.6f max_abs_diff=%.3e exact_tokens=%s\n",
                       B, chunk, min_cos, max_diff, tok_ok ? "YES" : "NO");
                if (!tok_ok || min_cos < 0.9999f) {
                    fprintf(stderr, "FAIL: 9A ragged parallel prefill parity failed for B=%u chunk=%u!\n", B, chunk);
                    return false;
                }

                /* Also verify mode=1 (FP8/NVFP4 TC) step-1 post-prefill logit cosine when T_tot > 32 */
                if (chunk == 128u) {
                    Qwen4RuntimeOptions o1;
                    o1.max_ctx = 64;
                    o1.max_batch = B;
                    o1.prefill_chunk = chunk;
                    o1.prefill_mode = 1;
                    o1.kv_fp8 = true;
                    o1.indexer_fp8 = true;
                    o1.use_cuda_graph = false;
                    o1.greedy = true;
                    std::vector<void*> ptrs1;
                    Qwen4Engine* eng1 = upload_ref_model(rm, o1, ptrs1);
                    assert(eng1 != nullptr);
                    std::vector<std::vector<int32_t>> rag1_toks;
                    assert(qwen4_engine_generate_batch(eng1, prompts, 1u, rag1_toks, nullptr));
                    /* Feed the EXACT same seq_toks[s][0] into decode step 1 so we measure pure prefill state parity! */
                    std::vector<int32_t> cur1(B), nxt1(B);
                    for (uint32_t s = 0; s < B; ++s) cur1[s] = seq_toks[s][0];
                    std::vector<float> rag1_step1_logits((size_t)B * c.vocab_size);
                    assert(qwen4_engine_decode_batch_step(eng1, B, cur1.data(), nxt1.data(), rag1_step1_logits.data()));
                    /* Compare against fresh sequential engine at step 1 */
                    std::vector<float> seq_step1_logits((size_t)B * c.vocab_size);
                    {
                        std::vector<void*> ptrs_r;
                        Qwen4Engine* engr = upload_ref_model(rm, o1, ptrs_r);
                        assert(engr != nullptr);
                        std::vector<int32_t> cr(B), nr(B);
                        for (uint32_t s = 0; s < B; ++s) {
                            assert(qwen4_engine_prefill_session(engr, s, prompts[s].data(), (uint32_t)prompts[s].size(), &cr[s], nullptr));
                        }
                        assert(qwen4_engine_decode_batch_step(engr, B, cur1.data(), nr.data(), seq_step1_logits.data()));
                        qwen4_engine_free(engr);
                        for (void* p : ptrs_r) cudaFree(p);
                    }
                    float mc1 = 1.0f;
                    for (uint32_t s = 0; s < B; ++s) {
                        std::vector<float> sv(seq_step1_logits.begin() + (size_t)s * c.vocab_size,
                                              seq_step1_logits.begin() + (size_t)(s + 1u) * c.vocab_size);
                        std::vector<float> rv(rag1_step1_logits.begin() + (size_t)s * c.vocab_size,
                                              rag1_step1_logits.begin() + (size_t)(s + 1u) * c.vocab_size);
                        mc1 = std::min(mc1, cosine_sim(sv, rv));
                    }
                    printf("  9A Recipe-B B=%u chunk=%-3u (mode1 vs FP32-seq state): min_cos=%.6f\n", B, chunk, mc1);
                    qwen4_engine_free(eng1);
                    for (void* p : ptrs1) cudaFree(p);
                    if (mc1 < 0.995f) {
                        fprintf(stderr, "FAIL: 9A mode1 ragged state parity failed for B=%u!\n", B);
                        return false;
                    }
                }
            }
        }
    }

    /* 9B: Full-width Qwen4 prefill fast path (E=2048, hc=4, Hv=32, Dl=128, D=256, H=16, Hkv=2)
     *     Exercises r_bf16_active, fused HC, ragged FP16 WY TC, MQ4+Sparse QSA, NVFP4 int32 MoE,
     *     multi-round chunking, AND 5/5 bit-exact determinism! */
    {
        Qwen4Config c = make_tiny_config();
        c.vocab_size = 256;
        c.hidden_size = 2048;
        c.num_layers = 4;
        c.hc_count = 4;
        c.hc_lowrank = 256;
        c.num_attn_heads = 16;
        c.num_kv_heads = 2;
        c.head_dim = 256;
        c.n_rot = 64;
        c.indexer_n_heads = 4;
        c.indexer_head_dim = 128;
        c.indexer_compress_ratio = 4;
        c.indexer_budget = 64; /* k_blocks=16 -> dense for pos < 67, sparse for pos >= 67! */
        c.lin_num_k_heads = 16;
        c.lin_num_v_heads = 32;
        c.lin_head_dim = 128;
        c.num_experts = 16;
        c.num_experts_per_tok = 4;
        c.moe_ff = 128;
        c.shared_ff = 128;
        c.ple_heads_per_ngram = 8;
        c.ple_row_dim = 128;
        c.ple_eos_id = 250;
        c.eos_token_id_0 = 9999;
        c.eos_token_id_1 = 9998;

        RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW, false, 9003);

        const uint32_t B = 4u;
        const uint32_t lens[4] = {40u, 75u, 64u, 80u}; /* sum = 259; crosses WY=32 & QSA sparse@67! */
        std::vector<std::vector<int32_t>> prompts(B);
        for (uint32_t s = 0; s < B; ++s) {
            prompts[s].resize(lens[s]);
            for (uint32_t i = 0; i < lens[s]; ++i) {
                if (i == 13u + s * 5u) prompts[s][i] = c.ple_eos_id;
                else prompts[s][i] = (int32_t)(((s + 1u) * 31u + i * 19u + 7u) % 240u);
            }
        }

        /* Sequential reference (chunk=128) */
        std::vector<std::vector<int32_t>> seq_toks(B);
        std::vector<float> seq_logits((size_t)B * c.vocab_size);
        {
            Qwen4RuntimeOptions o;
            o.max_ctx = 128;
            o.max_batch = B;
            o.prefill_chunk = 128;
            o.prefill_mode = 1;
            o.kv_fp8 = true;
            o.indexer_fp8 = true;
            o.use_cuda_graph = false;
            o.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);
            std::vector<int32_t> cur(B), nxt(B);
            for (uint32_t s = 0; s < B; ++s) {
                assert(qwen4_engine_prefill_session(eng, s, prompts[s].data(), (uint32_t)prompts[s].size(), &cur[s], nullptr));
                seq_toks[s].push_back(cur[s]);
            }
            for (uint32_t step = 1u; step < 5u; ++step) {
                assert(qwen4_engine_decode_batch_step(eng, B, cur.data(), nxt.data(),
                                                      (step == 4u) ? seq_logits.data() : nullptr));
                for (uint32_t s = 0; s < B; ++s) seq_toks[s].push_back(nxt[s]);
                cur = nxt;
            }
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }

        /* Ragged parallel prefill: test both multi-round (chunk=160) & single-round (chunk=384) + 5/5 determinism */
        std::vector<std::vector<int32_t>> chunk160_toks;
        for (uint32_t chunk : {160u, 384u}) {
            Qwen4RuntimeOptions o;
            o.max_ctx = 128;
            o.max_batch = B;
            o.prefill_chunk = chunk;
            o.prefill_mode = 1;
            o.kv_fp8 = true;
            o.indexer_fp8 = true;
            o.use_cuda_graph = false;
            o.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);

            std::vector<std::vector<int32_t>> ref_rag_toks;
            std::vector<float> ref_rag_logits((size_t)B * c.vocab_size);
            bool det_exact = true;
            for (uint32_t run = 0; run < 5u; ++run) {
                std::vector<std::vector<int32_t>> rag_toks;
                assert(qwen4_engine_generate_batch(eng, prompts, 4u, rag_toks, nullptr));
                std::vector<int32_t> cur(B), nxt(B);
                for (uint32_t s = 0; s < B; ++s) cur[s] = rag_toks[s].back();
                std::vector<float> cur_logits((size_t)B * c.vocab_size);
                assert(qwen4_engine_decode_batch_step(eng, B, cur.data(), nxt.data(), cur_logits.data()));
                for (uint32_t s = 0; s < B; ++s) rag_toks[s].push_back(nxt[s]);
                if (run == 0u) {
                    ref_rag_toks = rag_toks;
                    ref_rag_logits = cur_logits;
                } else {
                    if (rag_toks != ref_rag_toks || max_abs_diff(cur_logits, ref_rag_logits) != 0.0f) {
                        det_exact = false;
                    }
                }
            }
            /* Teacher-forced 4-step decode after ragged prefill verifies exact KV/GDN/PLE state vs sequential W4A16
             * without random-weight 0.25% argmax tie drift between W4A16 (T<96) and W4A8 (T>=96). */
            std::vector<float> tf_rag_logits((size_t)B * c.vocab_size);
            {
                std::vector<std::vector<int32_t>> pre_toks;
                assert(qwen4_engine_generate_batch(eng, prompts, 1u, pre_toks, nullptr));
                std::vector<int32_t> cur(B), nxt(B);
                for (uint32_t step = 1u; step < 5u; ++step) {
                    for (uint32_t s = 0; s < B; ++s) cur[s] = seq_toks[s][step - 1u];
                    assert(qwen4_engine_decode_batch_step(eng, B, cur.data(), nxt.data(),
                                                          (step == 4u) ? tf_rag_logits.data() : nullptr));
                }
            }
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);

            float min_cos = 1.0f;
            bool t0_ok = true;
            for (uint32_t s = 0; s < B; ++s) {
                if (seq_toks[s][0] != ref_rag_toks[s][0]) t0_ok = false;
                std::vector<float> sv(seq_logits.begin() + (size_t)s * c.vocab_size,
                                      seq_logits.begin() + (size_t)(s + 1u) * c.vocab_size);
                std::vector<float> rv(tf_rag_logits.begin() + (size_t)s * c.vocab_size,
                                      tf_rag_logits.begin() + (size_t)(s + 1u) * c.vocab_size);
                min_cos = std::min(min_cos, cosine_sim(sv, rv));
            }
            bool cross_chunk_ok = true;
            if (chunk == 160u) {
                chunk160_toks = ref_rag_toks;
            } else {
                cross_chunk_ok = (chunk160_toks == ref_rag_toks);
            }
            printf("  9B Full-Width E=2048 B=%u chunk=%-3u (WY+MQ4+W4A16MoE): min_cos=%.6f exact_t0=%s chunk_match=%s det_5/5=%s\n",
                   B, chunk, min_cos, t0_ok ? "YES" : "NO", cross_chunk_ok ? "YES" : "NO", det_exact ? "YES" : "NO");
            if (!t0_ok || !cross_chunk_ok || min_cos < 0.9999f || !det_exact) {
                fprintf(stderr, "FAIL: 9B full-width ragged parallel prefill parity failed for chunk=%u!\n", chunk);
                return false;
            }
        }

        /* 9C: Verify L2-tiled HC (T_tot = 1120 > HC_L2_STRIP=1024) matches untiled sequential prefill! */
        {
            const uint32_t lens_l2[4] = {260u, 290u, 280u, 290u}; /* sum = 1120 > 1024 */
            std::vector<std::vector<int32_t>> p_l2(4);
            for (uint32_t s = 0; s < 4u; ++s) {
                p_l2[s].resize(lens_l2[s]);
                for (uint32_t i = 0; i < lens_l2[s]; ++i) {
                    p_l2[s][i] = (int32_t)(((s + 3u) * 37u + i * 23u + 11u) % 240u);
                }
            }
            std::vector<int32_t> seq_t0(4), rag_t0(4);
            std::vector<float> seq_lg((size_t)4u * c.vocab_size), rag_lg((size_t)4u * c.vocab_size);
            {
                Qwen4RuntimeOptions o;
                o.max_ctx = 384; o.max_batch = 4; o.prefill_chunk = 512; o.prefill_mode = 1;
                o.kv_fp8 = true; o.indexer_fp8 = true; o.use_cuda_graph = false; o.greedy = true;
                std::vector<void*> ptrs;
                Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
                assert(eng != nullptr);
                for (uint32_t s = 0; s < 4u; ++s) {
                    assert(qwen4_engine_prefill_session(eng, s, p_l2[s].data(), lens_l2[s], &seq_t0[s],
                                                        seq_lg.data() + (size_t)s * c.vocab_size));
                }
                qwen4_engine_free(eng);
                for (void* p : ptrs) cudaFree(p);
            }
            {
                Qwen4RuntimeOptions o;
                o.max_ctx = 384; o.max_batch = 4; o.prefill_chunk = 1280; o.prefill_mode = 1;
                o.kv_fp8 = true; o.indexer_fp8 = true; o.use_cuda_graph = false; o.greedy = true;
                std::vector<void*> ptrs;
                Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
                assert(eng != nullptr);
                std::vector<std::vector<int32_t>> out;
                assert(qwen4_engine_generate_batch(eng, p_l2, 1u, out, nullptr));
                for (uint32_t s = 0; s < 4u; ++s) rag_t0[s] = out[s][0];
                std::vector<int32_t> nxt(4);
                assert(qwen4_engine_decode_batch_step(eng, 4u, seq_t0.data(), nxt.data(), rag_lg.data()));
                qwen4_engine_free(eng);
                for (void* p : ptrs) cudaFree(p);
            }
            /* Compare step-1 logits vs fresh sequential step-1 logits */
            std::vector<float> seq_lg1((size_t)4u * c.vocab_size);
            {
                Qwen4RuntimeOptions o;
                o.max_ctx = 384; o.max_batch = 4; o.prefill_chunk = 512; o.prefill_mode = 1;
                o.kv_fp8 = true; o.indexer_fp8 = true; o.use_cuda_graph = false; o.greedy = true;
                std::vector<void*> ptrs;
                Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
                assert(eng != nullptr);
                std::vector<int32_t> cur(4), nxt(4);
                for (uint32_t s = 0; s < 4u; ++s) {
                    assert(qwen4_engine_prefill_session(eng, s, p_l2[s].data(), lens_l2[s], &cur[s], nullptr));
                }
                assert(qwen4_engine_decode_batch_step(eng, 4u, seq_t0.data(), nxt.data(), seq_lg1.data()));
                qwen4_engine_free(eng);
                for (void* p : ptrs) cudaFree(p);
            }
            float mc = 1.0f;
            for (uint32_t s = 0; s < 4u; ++s) {
                std::vector<float> sv(seq_lg1.begin() + (size_t)s * c.vocab_size, seq_lg1.begin() + (size_t)(s + 1u) * c.vocab_size);
                std::vector<float> rv(rag_lg.begin() + (size_t)s * c.vocab_size, rag_lg.begin() + (size_t)(s + 1u) * c.vocab_size);
                mc = std::min(mc, cosine_sim(sv, rv));
            }
            bool t0_ok = true;
            for (uint32_t s = 0; s < 4u; ++s) {
                if (seq_t0[s] != rag_t0[s]) {
                    const float* sl = seq_lg.data() + (size_t)s * c.vocab_size;
                    if (fabsf(sl[seq_t0[s]] - sl[rag_t0[s]]) > 0.005f) t0_ok = false;
                }
            }
            printf("  9C L2-Tiled HC (T_tot=1120 > 1024 vs untiled seq): min_cos=%.6f exact_t0=%s\n",
                   mc, (seq_t0 == rag_t0) ? "YES" : (t0_ok ? "NEAR-TIE(<5e-3)" : "NO"));
            if (mc < 0.9999f || !t0_ok) {
                fprintf(stderr, "FAIL: 9C L2-tiled HC parity failed!\n");
                return false;
            }
        }

        /* 9D: Direct unit parity of Lever E fused QMMA.16832 launch_hc_up_mix_prefill_fp8_tc vs
         * exact CPU FP64 + launch_hc_up_scale_mix_fused on non-multiple-of-128 T=300 (Tp=304)! */
        {
            const uint32_t T = 350u, Tp = 352u, E = 2048u, rank = 256u, hc = 4u, hc_dim = 8192u;
            std::mt19937 rng9d(9904);
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
            std::uniform_real_distribution<float> sdist(0.05f, 0.4f);

            auto quant_fp8_vec = [](const std::vector<float>& src, std::vector<uint8_t>& out_q) {
                out_q.resize(src.size());
                for (size_t i = 0; i < src.size(); ++i) {
                    const float v = std::max(-448.0f, std::min(448.0f, src[i]));
                    uint8_t c = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
                    if ((c & 0x7Fu) == 0x7Fu) c = (uint8_t)((c & 0x80u) | 0x7Eu);
                    out_q[i] = c;
                }
            };
            auto dequant_e4m3 = [](uint8_t b) -> float {
                __nv_fp8_e4m3 f;
                f.__x = b;
                return (float)f;
            };

            std::vector<float> lo_raw((size_t)Tp * rank, 0.0f), lo_sc(Tp, 1.0f);
            std::vector<float> up_raw_w((size_t)hc_dim * rank), up_sc(hc_dim);
            std::vector<float> xn_raw((size_t)Tp * hc_dim, 0.0f), xn_sc(Tp, 1.0f);
            std::vector<__nv_bfloat16> sh_gw(E);
            for (uint32_t t = 0; t < T; ++t) {
                lo_sc[t] = sdist(rng9d);
                xn_sc[t] = sdist(rng9d);
                for (uint32_t k = 0; k < rank; ++k) lo_raw[(size_t)t * rank + k] = dist(rng9d) * 4.0f;
                for (uint32_t d = 0; d < hc_dim; ++d) xn_raw[(size_t)t * hc_dim + d] = dist(rng9d) * 4.0f;
            }
            for (size_t i = 0; i < up_raw_w.size(); ++i) up_raw_w[i] = dist(rng9d) * 4.0f;
            for (size_t i = 0; i < up_sc.size(); ++i) up_sc[i] = sdist(rng9d) * 0.05f;
            for (uint32_t d = 0; d < E; ++d) sh_gw[d] = __float2bfloat16_rn(dist(rng9d) * 0.25f);

            std::vector<uint8_t> lo_q, up_q, xn_q;
            quant_fp8_vec(lo_raw, lo_q);
            quant_fp8_vec(up_raw_w, up_q);
            quant_fp8_vec(xn_raw, xn_q);

            /* Exact reference up_raw = BF16(lo_q @ up_q^T) (matching cuBLASLt) + launch_hc_up_scale_mix_fused */
            std::vector<__nv_bfloat16> ref_up_bf16((size_t)Tp * hc_dim, __float2bfloat16_rn(0.0f));
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<float> lt(rank);
                for (uint32_t k = 0; k < rank; ++k) lt[k] = dequant_e4m3(lo_q[(size_t)t * rank + k]);
                for (uint32_t r = 0; r < hc_dim; ++r) {
                    double acc = 0.0;
                    const uint8_t* wr = up_q.data() + (size_t)r * rank;
                    for (uint32_t k = 0; k < rank; ++k) acc += (double)dequant_e4m3(wr[k]) * (double)lt[k];
                    ref_up_bf16[(size_t)t * hc_dim + r] = __float2bfloat16_rn((float)acc);
                }
            }

            uint8_t *d_lo_q = nullptr, *d_up_q = nullptr, *d_xn_q = nullptr;
            float *d_lo_sc = nullptr, *d_up_sc = nullptr, *d_xn_sc = nullptr;
            __nv_bfloat16 *d_ref_up = nullptr, *d_sh_gw = nullptr;
            uint8_t *d_fp8_ref = nullptr, *d_fp8_got = nullptr;
            float *d_fp8_sc_ref = nullptr, *d_fp8_sc_got = nullptr;
            __nv_bfloat16 *d_bf16_ref = nullptr, *d_bf16_got = nullptr;
            float *d_sh_ref = nullptr, *d_sh_got = nullptr;
            float *d_f32_ref = nullptr, *d_f32_got = nullptr;

            auto upload = [](auto** p, const auto& v) {
                assert(cudaMalloc(p, v.size() * sizeof(v[0])) == cudaSuccess);
                assert(cudaMemcpy(*p, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice) == cudaSuccess);
            };
            upload(&d_lo_q, lo_q); upload(&d_up_q, up_q); upload(&d_xn_q, xn_q);
            upload(&d_lo_sc, lo_sc); upload(&d_up_sc, up_sc); upload(&d_xn_sc, xn_sc);
            upload(&d_ref_up, ref_up_bf16); upload(&d_sh_gw, sh_gw);

            assert(cudaMalloc(&d_fp8_ref, (size_t)Tp * E) == cudaSuccess);
            assert(cudaMalloc(&d_fp8_got, (size_t)Tp * E) == cudaSuccess);
            assert(cudaMalloc(&d_fp8_sc_ref, Tp * sizeof(float)) == cudaSuccess);
            assert(cudaMalloc(&d_fp8_sc_got, Tp * sizeof(float)) == cudaSuccess);
            assert(cudaMalloc(&d_bf16_ref, (size_t)Tp * E * sizeof(__nv_bfloat16)) == cudaSuccess);
            assert(cudaMalloc(&d_bf16_got, (size_t)Tp * E * sizeof(__nv_bfloat16)) == cudaSuccess);
            assert(cudaMalloc(&d_sh_ref, Tp * sizeof(float)) == cudaSuccess);
            assert(cudaMalloc(&d_sh_got, Tp * sizeof(float)) == cudaSuccess);
            assert(cudaMalloc(&d_f32_ref, (size_t)Tp * E * sizeof(float)) == cudaSuccess);
            assert(cudaMalloc(&d_f32_got, (size_t)Tp * E * sizeof(float)) == cudaSuccess);

            qwen4::launch_hc_up_scale_mix_fused(
                true, d_ref_up, d_up_sc, d_lo_sc, d_xn_q, d_xn_sc,
                d_fp8_ref, d_fp8_sc_ref, d_bf16_ref, nullptr, nullptr, nullptr,
                d_sh_gw, d_sh_ref, d_f32_ref, T, Tp, 0);
            assert(qwen4::launch_hc_up_mix_prefill_fp8_tc(
                d_lo_q, d_lo_sc, d_up_q, d_up_sc, d_xn_q, d_xn_sc,
                d_fp8_got, d_fp8_sc_got, d_bf16_got, nullptr, nullptr, nullptr,
                d_sh_gw, d_sh_got, d_f32_got, nullptr, T, Tp, E, rank, hc, 0));
            assert(cudaDeviceSynchronize() == cudaSuccess);

            std::vector<float> f32_ref((size_t)T * E), f32_got((size_t)T * E);
            std::vector<__nv_bfloat16> bf16_ref((size_t)T * E), bf16_got((size_t)T * E);
            std::vector<float> sh_ref(T), sh_got(T);
            std::vector<uint8_t> fp8_ref((size_t)Tp * E), fp8_got((size_t)Tp * E);
            std::vector<float> fp8_sc_ref(Tp), fp8_sc_got(Tp);
            assert(cudaMemcpy(f32_ref.data(), d_f32_ref, f32_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(cudaMemcpy(f32_got.data(), d_f32_got, f32_got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(cudaMemcpy(bf16_ref.data(), d_bf16_ref, bf16_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(cudaMemcpy(bf16_got.data(), d_bf16_got, bf16_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(cudaMemcpy(sh_ref.data(), d_sh_ref, T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(cudaMemcpy(sh_got.data(), d_sh_got, T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(cudaMemcpy(fp8_ref.data(), d_fp8_ref, fp8_ref.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(cudaMemcpy(fp8_got.data(), d_fp8_got, fp8_got.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(cudaMemcpy(fp8_sc_ref.data(), d_fp8_sc_ref, Tp * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(cudaMemcpy(fp8_sc_got.data(), d_fp8_sc_got, Tp * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

            std::vector<float> b_ref_f(bf16_ref.size()), b_got_f(bf16_got.size());
            for (size_t i = 0; i < bf16_ref.size(); ++i) {
                b_ref_f[i] = __bfloat162float(bf16_ref[i]);
                b_got_f[i] = __bfloat162float(bf16_got[i]);
            }
            std::vector<float> q_ref_f((size_t)T * E), q_got_f((size_t)T * E);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t d = 0; d < E; ++d) {
                    q_ref_f[(size_t)t * E + d] = dequant_e4m3(fp8_ref[(size_t)t * E + d]) * fp8_sc_ref[t];
                    q_got_f[(size_t)t * E + d] = dequant_e4m3(fp8_got[(size_t)t * E + d]) * fp8_sc_got[t];
                }
            }
            /* Also check scratch-FP32 path (dst_mixed_f32 == nullptr, tmp_bf16 != nullptr) produces exact fp8 & sh_gate! */
            assert(qwen4::launch_hc_up_mix_prefill_fp8_tc(
                d_lo_q, d_lo_sc, d_up_q, d_up_sc, d_xn_q, d_xn_sc,
                d_fp8_got, d_fp8_sc_got, d_bf16_got, nullptr, nullptr, nullptr,
                d_sh_gw, d_sh_got, nullptr, (__nv_bfloat16*)d_f32_got, T, Tp, E, rank, hc, 0));
            assert(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> sh_tmp(T);
            assert(cudaMemcpy(sh_tmp.data(), d_sh_got, T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(cudaMemcpy(fp8_got.data(), d_fp8_got, fp8_got.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(cudaMemcpy(fp8_sc_got.data(), d_fp8_sc_got, Tp * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            bool pad_zero = true;
            for (uint32_t t = T; t < Tp; ++t) {
                if (fp8_sc_got[t] != 1.0f) pad_zero = false;
                for (uint32_t d = 0; d < E; ++d) if (fp8_got[(size_t)t * E + d] != 0u) pad_zero = false;
            }

            const float cos_f32  = cosine_sim(f32_got, f32_ref);
            const float err_f32  = max_abs_diff(f32_got, f32_ref);
            const float cos_bf16 = cosine_sim(b_got_f, b_ref_f);
            const float err_bf16 = max_abs_diff(b_got_f, b_ref_f);
            const float cos_fp8  = cosine_sim(q_got_f, q_ref_f);
            const float cos_sh   = cosine_sim(sh_got, sh_ref);
            const float err_sh   = max_abs_diff(sh_tmp, sh_ref);
            printf("  9D Fused QMMA.16832 HC Up+Mix (T=%u,Tp=%u): f32_cos=%.7f (max=%.2e) bf16_cos=%.7f (max=%.2e) fp8_cos=%.7f sh_cos=%.7f (tmp_err=%.2e) pad=%s\n",
                   T, Tp, cos_f32, err_f32, cos_bf16, err_bf16, cos_fp8, cos_sh, err_sh, pad_zero ? "OK" : "BAD");
            if (cos_f32 < 0.99999f || err_f32 > 1e-2f || cos_bf16 < 0.99999f || cos_fp8 < 0.99999f || cos_sh < 0.99999f || err_sh > 1e-4f || !pad_zero) {
                fprintf(stderr, "FAIL: 9D fused QMMA.16832 HC Up+Mix parity failed!\n");
                return false;
            }

            cudaFree(d_lo_q); cudaFree(d_up_q); cudaFree(d_xn_q);
            cudaFree(d_lo_sc); cudaFree(d_up_sc); cudaFree(d_xn_sc); cudaFree(d_ref_up); cudaFree(d_sh_gw);
            cudaFree(d_fp8_ref); cudaFree(d_fp8_got); cudaFree(d_fp8_sc_ref); cudaFree(d_fp8_sc_got);
            cudaFree(d_bf16_ref); cudaFree(d_bf16_got); cudaFree(d_sh_ref); cudaFree(d_sh_got);
            cudaFree(d_f32_ref); cudaFree(d_f32_got);

            if (cos_f32 < 0.99999f || err_f32 >= 1e-2f || cos_bf16 < 0.99999f || cos_fp8 < 0.9999f || cos_sh < 0.99999f || !pad_zero) {
                fprintf(stderr, "FAIL: 9D Fused QMMA.16832 HC Up+Mix parity failed!\n");
                return false;
            }
        }
    }

    return true;
}

/* ============================================================================
 * Test 10: QAT-Native NVFP4 KV Cache (--kv-nvfp4, VEC16_UE4M3 + head scale)
 *   Verifies write + MQ4 dense prefill + Sparse prefill + GQA-8 decode +
 *   generic D=64 fallback + batch decode + MTP-1 lossless parity + 0 NaN/Inf.
 * ============================================================================ */

static bool check_all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

static bool test_kv_nvfp4_parity() {
    printf("[Test 10] QAT-Native NVFP4 KV cache (--kv-nvfp4, VEC16_UE4M3) roundtrip & parity...\n");

    /* 10A: Full-width GQA-8 D=256 (MQ4 dense + Sparse prefill + GQA-8 decode + batch decode + MTP-1) */
    {
        Qwen4Config c = make_tiny_config();
        c.vocab_size = 256;
        c.hidden_size = 2048;
        c.num_layers = 4;
        c.hc_count = 4;
        c.hc_lowrank = 256;
        c.num_attn_heads = 16;
        c.num_kv_heads = 2;
        c.head_dim = 256;
        c.n_rot = 64;
        c.indexer_n_heads = 4;
        c.indexer_head_dim = 128;
        c.indexer_compress_ratio = 4;
        c.indexer_budget = 64; /* k_blocks=16 -> dense for pos < 67, sparse for pos >= 67! */
        c.lin_num_k_heads = 16;
        c.lin_num_v_heads = 32;
        c.lin_head_dim = 128;
        c.num_experts = 16;
        c.num_experts_per_tok = 4;
        c.moe_ff = 128;
        c.shared_ff = 128;
        c.ple_heads_per_ngram = 8;
        c.ple_row_dim = 128;
        c.ple_eos_id = 250;
        c.eos_token_id_0 = 9999;
        c.eos_token_id_1 = 9998;

        RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW, false, 10001);

        const uint32_t B = 4u;
        const uint32_t lens[4] = {40u, 84u, 72u, 96u};
        std::vector<std::vector<int32_t>> prompts(B);
        for (uint32_t s = 0; s < B; ++s) {
            prompts[s].resize(lens[s]);
            for (uint32_t i = 0; i < lens[s]; ++i) {
                prompts[s][i] = (int32_t)(((s + 2u) * 29u + i * 17u + 5u) % 240u);
            }
        }

        /* Reference FP8 KV single-seq prefill + 6 decode steps on prompt[3] (len=96, sparse) */
        std::vector<float> fp8_prefill_logits(c.vocab_size), fp8_dec_logits(c.vocab_size);
        std::vector<int32_t> fp8_toks;
        {
            Qwen4RuntimeOptions o;
            o.max_ctx = 160; o.max_batch = 1; o.prefill_chunk = 128; o.prefill_mode = 1;
            o.kv_fp8 = true; o.indexer_fp8 = true; o.use_cuda_graph = true; o.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);
            int32_t cur = 0, nxt = 0;
            assert(qwen4_engine_prefill_session(eng, 0u, prompts[3].data(), (uint32_t)prompts[3].size(), &cur, fp8_prefill_logits.data()));
            fp8_toks.push_back(cur);
            for (uint32_t st = 0; st < 6u; ++st) {
                assert(qwen4_engine_decode_step(eng, cur, &nxt, (st == 5u) ? fp8_dec_logits.data() : nullptr));
                fp8_toks.push_back(nxt);
                cur = nxt;
            }
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }

        /* NVFP4 KV single-seq prefill + 6 decode steps (CUDA Graph ON) on prompt[3] */
        std::vector<float> nv4_prefill_logits(c.vocab_size), nv4_dec_logits(c.vocab_size);
        std::vector<int32_t> nv4_toks;
        {
            Qwen4RuntimeOptions o;
            o.max_ctx = 160; o.max_batch = 1; o.prefill_chunk = 128; o.prefill_mode = 1;
            o.kv_nvfp4 = true; o.indexer_fp8 = true; o.use_cuda_graph = true; o.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);
            int32_t cur = 0, nxt = 0;
            assert(qwen4_engine_prefill_session(eng, 0u, prompts[3].data(), (uint32_t)prompts[3].size(), &cur, nv4_prefill_logits.data()));
            nv4_toks.push_back(cur);
            for (uint32_t st = 0; st < 6u; ++st) {
                /* Feed fp8_toks[st] to compare logit fidelity at identical prefix, then also check autoregressive */
                assert(qwen4_engine_decode_step(eng, fp8_toks[st], &nxt, (st == 5u) ? nv4_dec_logits.data() : nullptr));
                nv4_toks.push_back(nxt);
            }
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }

        const float cos_pre = cosine_sim(fp8_prefill_logits, nv4_prefill_logits);
        const float cos_dec = cosine_sim(fp8_dec_logits, nv4_dec_logits);
        printf("  10A-1 GQA8 D=256 NVFP4 vs FP8 KV (len=96 sparse+decode): cos_prefill=%.6f cos_dec6=%.6f finite=%s\n",
               cos_pre, cos_dec, (check_all_finite(nv4_prefill_logits) && check_all_finite(nv4_dec_logits)) ? "YES" : "NO");
        if (!check_all_finite(nv4_prefill_logits) || !check_all_finite(nv4_dec_logits) ||
            cos_pre < 0.990f || cos_dec < 0.990f) {
            fprintf(stderr, "FAIL: 10A-1 NVFP4 vs FP8 KV parity failed!\n");
            return false;
        }

        /* 10A-2: NVFP4 KV single-seq vs batch-4 decode (same sequential prefill -> exact parity!) + ragged prefill */
        std::vector<std::vector<int32_t>> single_nv4_toks(B);
        std::vector<float> single_nv4_logits((size_t)B * c.vocab_size);
        for (uint32_t s = 0; s < B; ++s) {
            Qwen4RuntimeOptions o;
            o.max_ctx = 160; o.max_batch = 1; o.prefill_chunk = 128; o.prefill_mode = 1;
            o.kv_nvfp4 = true; o.indexer_fp8 = true; o.use_cuda_graph = false; o.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);
            int32_t cur = 0, nxt = 0;
            assert(qwen4_engine_prefill_session(eng, 0u, prompts[s].data(), (uint32_t)prompts[s].size(), &cur, nullptr));
            single_nv4_toks[s].push_back(cur);
            for (uint32_t st = 1; st < 6u; ++st) {
                assert(qwen4_engine_decode_step(eng, cur, &nxt,
                                               (st == 5u) ? (single_nv4_logits.data() + (size_t)s * c.vocab_size) : nullptr));
                single_nv4_toks[s].push_back(nxt);
                cur = nxt;
            }
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }

        std::vector<std::vector<int32_t>> batch_seq_toks(B);
        std::vector<float> batch_seq_logits((size_t)B * c.vocab_size);
        {
            Qwen4RuntimeOptions o;
            o.max_ctx = 160; o.max_batch = B; o.prefill_chunk = 128; o.prefill_mode = 1;
            o.kv_nvfp4 = true; o.indexer_fp8 = true; o.use_cuda_graph = true; o.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);
            std::vector<int32_t> cur(B), nxt(B);
            for (uint32_t s = 0; s < B; ++s) {
                assert(qwen4_engine_prefill_session(eng, s, prompts[s].data(), (uint32_t)prompts[s].size(), &cur[s], nullptr));
                batch_seq_toks[s].push_back(cur[s]);
            }
            for (uint32_t st = 1; st < 6u; ++st) {
                assert(qwen4_engine_decode_batch_step(eng, B, cur.data(), nxt.data(),
                                                      (st == 5u) ? batch_seq_logits.data() : nullptr));
                for (uint32_t s = 0; s < B; ++s) batch_seq_toks[s].push_back(nxt[s]);
                cur = nxt;
            }
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }

        const float max_diff_b = max_abs_diff(single_nv4_logits, batch_seq_logits);
        const bool batch_tok_ok = (single_nv4_toks == batch_seq_toks);
        printf("  10A-2a GQA8 NVFP4 single vs B=%u batch_decode (CUDA Graph): max_abs_diff=%.3e exact_tokens=%s\n",
               B, max_diff_b, batch_tok_ok ? "YES" : "NO");
        if (!check_all_finite(batch_seq_logits) || max_diff_b > 1e-4f || !batch_tok_ok) {
            fprintf(stderr, "FAIL: 10A-2a NVFP4 single vs batch decode parity failed!\n");
            return false;
        }

        /* 10A-2b: NVFP4 KV ragged parallel prefill + batch decode + determinism */
        std::vector<std::vector<int32_t>> rag_nv4_toks;
        std::vector<float> rag_nv4_logits((size_t)B * c.vocab_size);
        bool rag_det = true;
        {
            Qwen4RuntimeOptions o;
            o.max_ctx = 160; o.max_batch = B; o.prefill_chunk = 384; o.prefill_mode = 1;
            o.kv_nvfp4 = true; o.indexer_fp8 = true; o.use_cuda_graph = true; o.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);
            for (uint32_t run = 0; run < 3u; ++run) {
                std::vector<std::vector<int32_t>> out_t;
                assert(qwen4_engine_generate_batch(eng, prompts, 5u, out_t, nullptr));
                std::vector<int32_t> cur(B), nxt(B);
                for (uint32_t s = 0; s < B; ++s) cur[s] = single_nv4_toks[s][4];
                std::vector<float> lg((size_t)B * c.vocab_size);
                assert(qwen4_engine_decode_batch_step(eng, B, cur.data(), nxt.data(), lg.data()));
                if (run == 0u) { rag_nv4_toks = out_t; rag_nv4_logits = lg; }
                else if (out_t != rag_nv4_toks || max_abs_diff(lg, rag_nv4_logits) != 0.0f) rag_det = false;
            }
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }
        float min_cos_r = 1.0f;
        for (uint32_t s = 0; s < B; ++s) {
            std::vector<float> sv(single_nv4_logits.begin() + (size_t)s * c.vocab_size,
                                  single_nv4_logits.begin() + (size_t)(s + 1u) * c.vocab_size);
            std::vector<float> rv(rag_nv4_logits.begin() + (size_t)s * c.vocab_size,
                                  rag_nv4_logits.begin() + (size_t)(s + 1u) * c.vocab_size);
            min_cos_r = std::min(min_cos_r, cosine_sim(sv, rv));
        }
        printf("  10A-2b GQA8 NVFP4 B=%u ragged prefill + batch_decode: min_cos=%.6f det_3/3=%s\n",
               B, min_cos_r, rag_det ? "YES" : "NO");
        if (!check_all_finite(rag_nv4_logits) || min_cos_r < 0.999f || !rag_det) {
            fprintf(stderr, "FAIL: 10A-2b NVFP4 ragged prefill parity failed!\n");
            return false;
        }

        /* 10A-3: NVFP4 KV + MTP-1 lossless parity (MTP-1 vs MTP-0 exact token match) */
        {
            std::vector<int32_t> mtp0_out, mtp1_out;
            {
                Qwen4RuntimeOptions o;
                o.max_ctx = 160; o.max_batch = 1; o.prefill_chunk = 128; o.prefill_mode = 1;
                o.kv_nvfp4 = true; o.indexer_fp8 = true; o.use_cuda_graph = true; o.greedy = true; o.mtp_depth = 0;
                std::vector<void*> ptrs;
                Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
                assert(eng != nullptr);
                assert(qwen4_engine_generate(eng, prompts[3], 12u, mtp0_out, nullptr));
                qwen4_engine_free(eng);
                for (void* p : ptrs) cudaFree(p);
            }
            {
                Qwen4RuntimeOptions o;
                o.max_ctx = 160; o.max_batch = 1; o.prefill_chunk = 128; o.prefill_mode = 1;
                o.kv_nvfp4 = true; o.indexer_fp8 = true; o.use_cuda_graph = true; o.greedy = true; o.mtp_depth = 1;
                std::vector<void*> ptrs;
                Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
                assert(eng != nullptr);
                assert(qwen4_engine_generate(eng, prompts[3], 12u, mtp1_out, nullptr));
                qwen4_engine_free(eng);
                for (void* p : ptrs) cudaFree(p);
            }
            const bool mtp_ok = (mtp0_out == mtp1_out);
            printf("  10A-3 GQA8 NVFP4 MTP-1 vs MTP-0 lossless parity (12 toks): %s\n", mtp_ok ? "EXACT" : "DIFF");
            if (!mtp_ok) {
                fprintf(stderr, "FAIL: 10A-3 NVFP4 MTP-1 lossless parity failed!\n");
                return false;
            }
        }
    }

    /* 10B: Generic fallback D=64, H=4, Hkv=2 (prefill_mode=2 -> qsa_attention_kernel<64,2> & batch<64,2>) */
    {
        Qwen4Config c = make_tiny_config();
        c.eos_token_id_0 = 9999;
        c.eos_token_id_1 = 9998;
        RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_FP8_ROW, Q4GB10_DTYPE_FP8_ROW, Q4GB10_DTYPE_BF16, false, 10002);

        std::vector<int32_t> p0(36), p1(28);
        for (size_t i = 0; i < p0.size(); ++i) p0[i] = (int32_t)((i * 13 + 7) % 480);
        for (size_t i = 0; i < p1.size(); ++i) p1[i] = (int32_t)((i * 19 + 3) % 480);

        std::vector<float> fp16_lg(c.vocab_size), nv4_lg(c.vocab_size), nv4_b_lg(2u * c.vocab_size);
        {
            Qwen4RuntimeOptions o;
            o.max_ctx = 96; o.max_batch = 1; o.prefill_chunk = 64; o.prefill_mode = 2;
            o.kv_fp8 = false; o.kv_nvfp4 = false; o.use_cuda_graph = false; o.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);
            int32_t cur = 0, nxt = 0;
            assert(qwen4_engine_prefill_session(eng, 0u, p0.data(), (uint32_t)p0.size(), &cur, nullptr));
            assert(qwen4_engine_decode_step(eng, cur, &nxt, fp16_lg.data()));
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }
        int32_t nv4_cur0 = 0, nv4_cur1 = 0;
        {
            Qwen4RuntimeOptions o;
            o.max_ctx = 96; o.max_batch = 1; o.prefill_chunk = 64; o.prefill_mode = 2;
            o.kv_nvfp4 = true; o.use_cuda_graph = false; o.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);
            int32_t nxt = 0;
            assert(qwen4_engine_prefill_session(eng, 0u, p0.data(), (uint32_t)p0.size(), &nv4_cur0, nullptr));
            assert(qwen4_engine_decode_step(eng, nv4_cur0, &nxt, nv4_lg.data()));
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }
        {
            Qwen4RuntimeOptions o;
            o.max_ctx = 96; o.max_batch = 2; o.prefill_chunk = 64; o.prefill_mode = 2;
            o.kv_nvfp4 = true; o.use_cuda_graph = false; o.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);
            int32_t c0 = 0;
            assert(qwen4_engine_prefill_session(eng, 0, p0.data(), (uint32_t)p0.size(), &c0, nullptr));
            assert(qwen4_engine_prefill_session(eng, 1, p1.data(), (uint32_t)p1.size(), &nv4_cur1, nullptr));
            int32_t cur[2] = {c0, nv4_cur1}, nxt[2] = {0, 0};
            assert(qwen4_engine_decode_batch_step(eng, 2, cur, nxt, nv4_b_lg.data()));
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        }
        std::vector<float> nv4_b0(nv4_b_lg.begin(), nv4_b_lg.begin() + c.vocab_size);
        const float cos_fp16 = cosine_sim(fp16_lg, nv4_lg);
        const float cos_sb   = cosine_sim(nv4_lg, nv4_b0);
        printf("  10B Generic D=64 NVFP4 vs FP16: cos=%.6f; single vs batch: cos=%.6f\n", cos_fp16, cos_sb);
        if (!check_all_finite(nv4_lg) || !check_all_finite(nv4_b_lg) || cos_fp16 < 0.990f || cos_sb < 0.9999f) {
            fprintf(stderr, "FAIL: 10B Generic D=64 NVFP4 KV parity failed!\n");
            return false;
        }
    }

    return true;
}

static bool test_paged_kv_nvfp4_parity() {
    printf("[Test 11] Paged QAT-Native NVFP4 KV cache (--paged-kv --kv-nvfp4) parity, CoW & 1.76x RAM savings...\n");

    Qwen4Config c = make_tiny_config();
    c.vocab_size = 256;
    c.hidden_size = 2048;
    c.num_layers = 4;
    c.hc_count = 4;
    c.hc_lowrank = 256;
    c.num_attn_heads = 16;
    c.num_kv_heads = 2;
    c.head_dim = 256;
    c.n_rot = 64;
    c.indexer_n_heads = 4;
    c.indexer_head_dim = 128;
    c.indexer_compress_ratio = 4;
    c.indexer_budget = 64; /* k_blocks=16 -> dense for pos < 67, sparse for pos >= 67! */
    c.lin_num_k_heads = 16;
    c.lin_num_v_heads = 32;
    c.lin_head_dim = 128;
    c.num_experts = 16;
    c.num_experts_per_tok = 4;
    c.moe_ff = 128;
    c.shared_ff = 128;
    c.ple_heads_per_ngram = 8;
    c.ple_row_dim = 128;
    c.ple_eos_id = 250;
    c.eos_token_id_0 = 9999;
    c.eos_token_id_1 = 9998;

    RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW, false, 11001);

    const uint32_t B = 4u;
    const uint32_t lens[4] = {44u, 88u, 76u, 96u};
    std::vector<std::vector<int32_t>> prompts(B);
    for (uint32_t s = 0; s < B; ++s) {
        prompts[s].resize(lens[s]);
        for (uint32_t i = 0; i < lens[s]; ++i) {
            prompts[s][i] = (int32_t)(((s + 3u) * 31u + i * 19u + 7u) % 240u);
        }
    }

    /* Reference unpaged NVFP4 KV: single-seq prefill + 6 decode steps + B=4 batch decode */
    std::vector<float> unpaged_prefill_lg(c.vocab_size), unpaged_dec_lg(c.vocab_size);
    std::vector<int32_t> unpaged_s0_toks;
    {
        Qwen4RuntimeOptions o;
        o.max_ctx = 160; o.max_batch = 1; o.prefill_chunk = 128; o.prefill_mode = 1;
        o.kv_nvfp4 = true; o.indexer_fp8 = true; o.use_cuda_graph = true; o.greedy = true;
        std::vector<void*> ptrs;
        Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
        assert(eng != nullptr);
        int32_t cur = 0, nxt = 0;
        assert(qwen4_engine_prefill_session(eng, 0u, prompts[3].data(), (uint32_t)prompts[3].size(), &cur, unpaged_prefill_lg.data()));
        unpaged_s0_toks.push_back(cur);
        for (uint32_t st = 0; st < 6u; ++st) {
            assert(qwen4_engine_decode_step(eng, cur, &nxt, (st == 5u) ? unpaged_dec_lg.data() : nullptr));
            unpaged_s0_toks.push_back(nxt);
            cur = nxt;
        }
        qwen4_engine_free(eng);
        for (void* p : ptrs) cudaFree(p);
    }

    std::vector<std::vector<int32_t>> unpaged_b_toks(B);
    std::vector<float> unpaged_b_lg((size_t)B * c.vocab_size);
    {
        Qwen4RuntimeOptions o;
        o.max_ctx = 160; o.max_batch = B; o.prefill_chunk = 128; o.prefill_mode = 1;
        o.kv_nvfp4 = true; o.indexer_fp8 = true; o.use_cuda_graph = true; o.greedy = true;
        std::vector<void*> ptrs;
        Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
        assert(eng != nullptr);
        std::vector<int32_t> cur(B), nxt(B);
        for (uint32_t s = 0; s < B; ++s) {
            assert(qwen4_engine_prefill_session(eng, s, prompts[s].data(), (uint32_t)prompts[s].size(), &cur[s], nullptr));
            unpaged_b_toks[s].push_back(cur[s]);
        }
        for (uint32_t st = 1; st < 6u; ++st) {
            assert(qwen4_engine_decode_batch_step(eng, B, cur.data(), nxt.data(),
                                                  (st == 5u) ? unpaged_b_lg.data() : nullptr));
            for (uint32_t s = 0; s < B; ++s) unpaged_b_toks[s].push_back(nxt[s]);
            cur = nxt;
        }
        qwen4_engine_free(eng);
        for (void* p : ptrs) cudaFree(p);
    }

    /* 11A: Paged NVFP4 single-session prefill (sparse!) + 6 decode steps with scrambled page table */
    std::vector<float> paged_prefill_lg(c.vocab_size), paged_dec_lg(c.vocab_size);
    std::vector<int32_t> paged_s0_toks;
    {
        Qwen4RuntimeOptions o;
        o.max_ctx = 160; o.max_batch = 2; o.prefill_chunk = 128; o.prefill_mode = 1;
        o.paged_kv = true; o.kv_pool_pages = 64;
        o.kv_nvfp4 = true; o.indexer_fp8 = true; o.use_cuda_graph = true; o.greedy = true;
        std::vector<void*> ptrs;
        Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
        assert(eng != nullptr);
        assert(qwen4_engine_is_paged_kv(eng));
        const int32_t pages0[10] = {37, 5, 29, 12, 48, 2, 19, 41, 9, 24};
        assert(qwen4_engine_set_session_pages(eng, 0u, pages0, 10u));
        int32_t cur = 0, nxt = 0;
        assert(qwen4_engine_prefill_session(eng, 0u, prompts[3].data(), (uint32_t)prompts[3].size(), &cur, paged_prefill_lg.data()));
        paged_s0_toks.push_back(cur);
        for (uint32_t st = 0; st < 6u; ++st) {
            assert(qwen4_engine_decode_step(eng, cur, &nxt, (st == 5u) ? paged_dec_lg.data() : nullptr));
            paged_s0_toks.push_back(nxt);
            cur = nxt;
        }
        qwen4_engine_free(eng);
        for (void* p : ptrs) cudaFree(p);
    }
    const float cos_11a_pre = cosine_sim(unpaged_prefill_lg, paged_prefill_lg);
    const float cos_11a_dec = cosine_sim(unpaged_dec_lg, paged_dec_lg);
    const float diff_11a_pre = max_abs_diff(unpaged_prefill_lg, paged_prefill_lg);
    const float diff_11a_dec = max_abs_diff(unpaged_dec_lg, paged_dec_lg);
    const bool  tok_11a_ok   = (unpaged_s0_toks == paged_s0_toks);
    printf("  11A Paged vs Unpaged NVFP4 single (scrambled pages, sparse+dec6): cos_pre=%.6f cos_dec=%.6f max_diff=(%.2e,%.2e) exact=%s\n",
           cos_11a_pre, cos_11a_dec, diff_11a_pre, diff_11a_dec, tok_11a_ok ? "YES" : "NO");
    if (!check_all_finite(paged_prefill_lg) || !check_all_finite(paged_dec_lg) ||
        cos_11a_pre < 0.99999f || cos_11a_dec < 0.99999f || !tok_11a_ok) {
        fprintf(stderr, "FAIL: 11A Paged vs Unpaged NVFP4 single parity failed!\n");
        return false;
    }

    /* 11B: Paged NVFP4 B=4 batch decode (scrambled disjoint page tables) + ragged paged prefill */
    {
        Qwen4RuntimeOptions o;
        o.max_ctx = 160; o.max_batch = B; o.prefill_chunk = 384; o.prefill_mode = 1;
        o.paged_kv = true; o.kv_pool_pages = 80;
        o.kv_nvfp4 = true; o.indexer_fp8 = true; o.use_cuda_graph = true; o.greedy = true;
        std::vector<void*> ptrs;
        Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
        assert(eng != nullptr);

        /* Assign 10 scrambled disjoint pages per session (40 pages out of 80) */
        for (uint32_t s = 0; s < B; ++s) {
            int32_t pt[10];
            for (uint32_t p = 0; p < 10u; ++p) pt[p] = (int32_t)((p * 7u + s * 13u + 3u) % 80u);
            /* Ensure globally unique physical pages via bijective permutation */
            for (uint32_t p = 0; p < 10u; ++p) pt[p] = (int32_t)(((s * 10u + p) * 29u + 7u) % 80u);
            assert(qwen4_engine_set_session_pages(eng, s, pt, 10u));
        }

        /* Sequential paged prefill + paged batch decode -> exact match vs unpaged B=4 */
        std::vector<std::vector<int32_t>> paged_b_toks(B);
        std::vector<float> paged_b_lg((size_t)B * c.vocab_size);
        std::vector<int32_t> cur(B), nxt(B);
        for (uint32_t s = 0; s < B; ++s) {
            assert(qwen4_engine_prefill_session(eng, s, prompts[s].data(), (uint32_t)prompts[s].size(), &cur[s], nullptr));
            paged_b_toks[s].push_back(cur[s]);
        }
        for (uint32_t st = 1; st < 6u; ++st) {
            assert(qwen4_engine_decode_batch_step(eng, B, cur.data(), nxt.data(),
                                                  (st == 5u) ? paged_b_lg.data() : nullptr));
            for (uint32_t s = 0; s < B; ++s) paged_b_toks[s].push_back(nxt[s]);
            cur = nxt;
        }
        const float cos_11b_seq = cosine_sim(unpaged_b_lg, paged_b_lg);
        const float diff_11b_seq = max_abs_diff(unpaged_b_lg, paged_b_lg);
        const bool  tok_11b_seq = (unpaged_b_toks == paged_b_toks);

        /* Now reset & run ragged paged prefill + dynamic slot decode vs unpaged ragged reference */
        for (uint32_t s = 0; s < B; ++s) qwen4_engine_reset_session(eng, s);
        Qwen4RaggedChunkItem items[4];
        for (uint32_t s = 0; s < B; ++s) {
            items[s].sess = s;
            items[s].tokens = prompts[s].data();
            items[s].tok_len = (uint32_t)prompts[s].size();
            items[s].compute_next_token = true;
            items[s].sampling = Qwen4SamplingParams{};
        }
        std::vector<int32_t> rag_cur(B), rag_nxt(B);
        assert(qwen4_engine_prefill_ragged_chunks(eng, B, items, rag_cur.data()));
        std::vector<std::vector<int32_t>> rag_toks(B);
        for (uint32_t s = 0; s < B; ++s) rag_toks[s].push_back(rag_cur[s]);
        const uint32_t slot_ids[4] = {0u, 1u, 2u, 3u};
        const Qwen4SamplingParams greedy_sp[4] = {};
        for (uint32_t st = 1; st < 6u; ++st) {
            assert(qwen4_engine_decode_slots(eng, B, slot_ids, rag_cur.data(), greedy_sp, rag_nxt.data()));
            for (uint32_t s = 0; s < B; ++s) rag_toks[s].push_back(rag_nxt[s]);
            rag_cur = rag_nxt;
        }
        Qwen4RuntimeOptions o_ur = o;
        o_ur.paged_kv = false;
        o_ur.kv_pool_pages = 0;
        std::vector<void*> ur_ptrs;
        Qwen4Engine* eng_ur = upload_ref_model(rm, o_ur, ur_ptrs);
        assert(eng_ur != nullptr);
        std::vector<int32_t> ur_cur(B), ur_nxt(B);
        assert(qwen4_engine_prefill_ragged_chunks(eng_ur, B, items, ur_cur.data()));
        std::vector<std::vector<int32_t>> ur_toks(B);
        for (uint32_t s = 0; s < B; ++s) ur_toks[s].push_back(ur_cur[s]);
        for (uint32_t st = 1; st < 6u; ++st) {
            assert(qwen4_engine_decode_slots(eng_ur, B, slot_ids, ur_cur.data(), greedy_sp, ur_nxt.data()));
            for (uint32_t s = 0; s < B; ++s) ur_toks[s].push_back(ur_nxt[s]);
            ur_cur = ur_nxt;
        }
        qwen4_engine_free(eng_ur);
        for (void* p : ur_ptrs) cudaFree(p);
        const bool tok_11b_rag = (ur_toks == rag_toks);
        printf("  11B Paged NVFP4 B=%u batch_decode: cos=%.6f max_diff=%.2e exact=%s; ragged+decode_slots exact=%s\n",
               B, cos_11b_seq, diff_11b_seq, tok_11b_seq ? "YES" : "NO", tok_11b_rag ? "YES" : "NO");
        qwen4_engine_free(eng);
        for (void* p : ptrs) cudaFree(p);
        if (!check_all_finite(paged_b_lg) || cos_11b_seq < 0.99999f || !tok_11b_seq || !tok_11b_rag) {
            fprintf(stderr, "FAIL: 11B Paged NVFP4 B=4 batch/ragged parity failed!\n");
            return false;
        }
    }

    /* 11C: CoW qwen4_engine_copy_kv_page + Hybrid Snapshot save/restore (with MTP-1!) under paged NVFP4 */
    {
        Qwen4RuntimeOptions o;
        o.max_ctx = 160; o.max_batch = 2; o.prefill_chunk = 128; o.prefill_mode = 1;
        o.paged_kv = true; o.kv_pool_pages = 64; o.mtp_depth = 1;
        o.kv_nvfp4 = true; o.indexer_fp8 = true; o.use_cuda_graph = false; o.greedy = true;
        std::vector<void*> ptrs;
        Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
        assert(eng != nullptr);
        const int32_t pages0[10] = {40, 11, 27, 4, 53, 18, 31, 6, 47, 15};
        const int32_t pages1[10] = {55, 2, 34, 21, 60, 9, 44, 13, 51, 25};
        assert(qwen4_engine_set_session_pages(eng, 0u, pages0, 10u));
        assert(qwen4_engine_set_session_pages(eng, 1u, pages1, 10u));

        int32_t cur0 = 0;
        assert(qwen4_engine_prefill_session(eng, 0u, prompts[3].data(), (uint32_t)prompts[3].size(), &cur0, nullptr));
        const uint32_t saved_pos = qwen4_engine_session_pos(eng, 0u);
        for (uint32_t p = 0; p < 10u; ++p) {
            assert(qwen4_engine_copy_kv_page(eng, pages1[p], pages0[p]));
        }
        Qwen4HybridSnapshot* snap = qwen4_engine_alloc_snapshot(eng);
        assert(snap != nullptr);
        assert(qwen4_engine_save_snapshot(eng, 0u, snap));
        assert(qwen4_engine_restore_snapshot(eng, 1u, snap, saved_pos));

        /* Decode both slot 0 (original pages) and slot 1 (CoW copied pages) and compare bit-exact! */
        int32_t cur[2] = {cur0, cur0}, nxt[2] = {0, 0};
        std::vector<float> cow_lg(2u * c.vocab_size);
        for (uint32_t st = 0; st < 4u; ++st) {
            assert(qwen4_engine_decode_batch_step(eng, 2u, cur, nxt, (st == 3u) ? cow_lg.data() : nullptr));
            assert(nxt[0] == nxt[1]);
            cur[0] = nxt[0]; cur[1] = nxt[1];
        }
        std::vector<float> lg0(cow_lg.begin(), cow_lg.begin() + c.vocab_size);
        std::vector<float> lg1(cow_lg.begin() + c.vocab_size, cow_lg.end());
        const float cow_diff = max_abs_diff(lg0, lg1);
        printf("  11C Paged NVFP4 CoW copy_kv_page + snapshot restore (4 dec steps): max_abs_diff=%.2e\n", cow_diff);
        qwen4_engine_free_snapshot(snap);
        qwen4_engine_free(eng);
        for (void* p : ptrs) cudaFree(p);
        if (cow_diff != 0.0f) {
            fprintf(stderr, "FAIL: 11C Paged NVFP4 CoW page copy not bit-exact (diff=%.3e)!\n", cow_diff);
            return false;
        }
    }

    /* 11D: Verify 1.76x KV page-pool memory savings (Paged NVFP4 vs Paged FP8 on identical pool pages)
     * plus Sprint 22C VMM demand-paged idle UMA savings when VMM is enabled. */
    {
        auto measure_pool_gb = [&](bool use_nvfp4, uint32_t pages, bool disable_vmm) -> double {
            const char* prev_env = getenv("SPARKLES_DISABLE_VMM");
            std::string saved_env = prev_env ? prev_env : "";
            if (disable_vmm) {
                setenv("SPARKLES_DISABLE_VMM", "1", 1);
            } else {
                unsetenv("SPARKLES_DISABLE_VMM");
            }
            Qwen4RuntimeOptions o;
            o.max_ctx = 160; o.max_batch = 1; o.prefill_chunk = 128; o.prefill_mode = 1;
            o.paged_kv = true; o.kv_pool_pages = pages;
            o.kv_nvfp4 = use_nvfp4; o.kv_fp8 = !use_nvfp4; o.indexer_fp8 = true;
            o.use_cuda_graph = false; o.greedy = true;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);
            const double gb = qwen4_engine_gpu_allocated_gb(eng);
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
            if (prev_env) setenv("SPARKLES_DISABLE_VMM", saved_env.c_str(), 1);
            else          unsetenv("SPARKLES_DISABLE_VMM");
            return gb;
        };
        const double fp8_lo = measure_pool_gb(false, 64u,   true);
        const double fp8_hi = measure_pool_gb(false, 4160u, true); /* +4096 pages = +65536 tok */
        const double nv4_lo = measure_pool_gb(true,  64u,   true);
        const double nv4_hi = measure_pool_gb(true,  4160u, true);
        const double fp8_delta_mb = (fp8_hi - fp8_lo) * 1000.0;
        const double nv4_delta_mb = (nv4_hi - nv4_lo) * 1000.0;
        const double ratio_tot = fp8_delta_mb / nv4_delta_mb; /* incl. FP8 indexer: 1073/625 = 1.717x */
        const double kv_only_ratio = (1040.0) / (592.0);      /* pure KV bytes/tok/layer: 1.757x */
        const double nv4_hi_vmm = measure_pool_gb(true, 4160u, false);
        const double vmm_saved_mb = (nv4_hi - nv4_hi_vmm) * 1000.0;
        printf("  11D Paged KV pool RAM (4096 pages, 1 QSA layer): FP8=%.2f MB vs NVFP4=%.2f MB (pool=%.2fx, pure_KV=%.2fx, VMM_idle_saved=%.2f MB)\n",
               fp8_delta_mb, nv4_delta_mb, ratio_tot, kv_only_ratio, vmm_saved_mb);
        if (ratio_tot < 1.65) {
            fprintf(stderr, "FAIL: 11D Paged NVFP4 pool RAM savings too low (%.3fx)!\n", ratio_tot);
            return false;
        }
        if (vmm_saved_mb < 25.0) {
            fprintf(stderr, "FAIL: 11D VMM demand-paged idle UMA savings too low (%.2f MB)!\n", vmm_saved_mb);
            return false;
        }
    }

    return true;
}

/* ============================================================================
 * Test 12: Sparkles-Native Runtime Activation Steering (.svec) Parity
 *   12A: Direct GPU vs CPU FP32 reference check of Rank-1 and Rank-4 BF16
 *        directional projection + additive steering on E=2048 (128-bit uint4)
 *        for steer_apply_hc_kernel (FP32 & BF16), hc_norm_steer_kernel, and
 *        hc_combine_and_norm_steer_kernel (< 1e-3 max abs error).
 *   12B: Full Qwen4Engine checks:
 *        - scale=0 bit-exact identity (0.0f max diff) vs unsteered baseline
 *        - active_layer_mask=0 bit-exact identity (0.0f max diff) vs baseline
 *        - Rank-1 & Rank-4 FFN+Attn steering produces deterministic logits shift
 *        - CUDA Graph / SWITCH (dynamic set_slot_steering, 0 lazy captures)
 *          vs Eager: 0 token diffs & exact logits parity!
 * ============================================================================ */
static std::vector<uint16_t> make_orthonormal_bf16_dirs(uint32_t n_layers, uint32_t rank, uint32_t E, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<uint16_t> out((size_t)n_layers * rank * E);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        std::vector<std::vector<double>> Q(rank, std::vector<double>(E, 0.0));
        for (uint32_t r = 0u; r < rank; ++r) {
            std::vector<double> v(E);
            for (uint32_t e = 0u; e < E; ++e) v[e] = dist(rng);
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t j = 0u; j < r; ++j) {
                    double dot = 0.0;
                    for (uint32_t e = 0u; e < E; ++e) dot += Q[j][e] * v[e];
                    for (uint32_t e = 0u; e < E; ++e) v[e] -= dot * Q[j][e];
                }
            }
            double nrm = 0.0;
            for (uint32_t e = 0u; e < E; ++e) nrm += v[e] * v[e];
            nrm = sqrt(nrm);
            for (uint32_t e = 0u; e < E; ++e) {
                Q[r][e] = v[e] / nrm;
                out[((size_t)l * rank + r) * E + e] = sparkles::svec_f32_to_bf16_rn((float)Q[r][e]);
            }
        }
    }
    return out;
}

static bool test_svec_activation_steering_parity() {
    printf("[Test 12] Sparkles-Native .svec Activation Steering Parity (Rank 1..4, Bit-Exact Identity, Graph vs Eager)...\n");

    /* 12A: Direct GPU vs CPU FP32 reference check on E=2048 (128-bit uint4 path) for Rank 1 & Rank 4 */
    {
        const uint32_t E  = 2048u;
        const uint32_t hc = 4u;
        const uint32_t T  = 3u;
        std::mt19937 rng(20261206u);
        std::normal_distribution<float> dist(0.0f, 1.0f);

        for (uint32_t rank : {1u, 4u}) {
            const uint32_t n_act = 2u;
            const uint64_t mask  = (1ull << 3u) | (1ull << 7u);
            std::vector<uint16_t> dirs_bf16 = make_orthonormal_bf16_dirs(n_act, rank, E, 900u + rank);

            std::vector<float> h_R((size_t)T * hc * E);
            std::vector<float> h_blk((size_t)T * E);
            std::vector<float> h_inj((size_t)T * hc);
            std::vector<float> h_gamma((size_t)hc * E);
            for (float& x : h_R)     x = dist(rng);
            for (float& x : h_blk)   x = dist(rng);
            for (float& x : h_inj)   x = dist(rng);
            for (float& x : h_gamma) x = 1.0f + 0.1f * dist(rng);

            /* Slot 0: unsteered; Slot 1: proj=0.85, add=0.30; Slot 2: proj=1.0, add=-0.25 */
            qwen4::SlotSteerCfg h_cfg[3] = {
                {-1, 0.0f,  0.0f,  0u},
                { 0, 0.85f, 0.30f, 1u},
                { 0, 1.00f, -0.25f, 1u}
            };
            uint32_t h_slots[3] = {0u, 1u, 2u};

            __nv_bfloat16* d_dirs = nullptr;
            qwen4::DeviceSteerBank* d_bank = nullptr;
            qwen4::SlotSteerCfg* d_cfg = nullptr;
            uint32_t* d_slots = nullptr;
            float *d_R = nullptr, *d_xn = nullptr, *d_blk = nullptr, *d_inj = nullptr, *d_gamma = nullptr;
            assert(cudaMalloc(&d_dirs,  dirs_bf16.size() * sizeof(uint16_t)) == cudaSuccess);
            assert(cudaMalloc(&d_bank,  sizeof(qwen4::DeviceSteerBank)) == cudaSuccess);
            assert(cudaMalloc(&d_cfg,   sizeof(h_cfg)) == cudaSuccess);
            assert(cudaMalloc(&d_slots, sizeof(h_slots)) == cudaSuccess);
            assert(cudaMalloc(&d_R,     h_R.size() * sizeof(float)) == cudaSuccess);
            assert(cudaMalloc(&d_xn,    h_R.size() * sizeof(float)) == cudaSuccess);
            assert(cudaMalloc(&d_blk,   h_blk.size() * sizeof(float)) == cudaSuccess);
            assert(cudaMalloc(&d_inj,   h_inj.size() * sizeof(float)) == cudaSuccess);
            assert(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)) == cudaSuccess);

            assert(cudaMemcpy(d_dirs,  dirs_bf16.data(), dirs_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
            assert(cudaMemcpy(d_cfg,   h_cfg, sizeof(h_cfg), cudaMemcpyHostToDevice) == cudaSuccess);
            assert(cudaMemcpy(d_slots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice) == cudaSuccess);
            assert(cudaMemcpy(d_blk,   h_blk.data(), h_blk.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            assert(cudaMemcpy(d_inj,   h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            assert(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

            qwen4::DeviceSteerBank hb{};
            hb.num_vecs        = 1u;
            hb.union_ffn_mask  = mask;
            hb.union_attn_mask = mask;
            hb.vecs[0].ffn_data        = d_dirs;
            hb.vecs[0].attn_data       = d_dirs;
            hb.vecs[0].ffn_layer_mask  = mask;
            hb.vecs[0].attn_layer_mask = mask;
            hb.vecs[0].rank            = rank;
            hb.vecs[0].hidden_size     = E;
            assert(cudaMemcpy(d_bank, &hb, sizeof(hb), cudaMemcpyHostToDevice) == cudaSuccess);

            /* Helper CPU FP64 steering reference on layer index 1 (layer 7 -> compact idx 1) */
            auto cpu_steer_vec = [&](std::vector<float>& y, float ps, float as) {
                const size_t l_off = (size_t)1u * rank * E;
                std::vector<double> dots(rank, 0.0);
                for (uint32_t r = 0u; r < rank; ++r) {
                    double dot = 0.0;
                    for (uint32_t e = 0u; e < E; ++e) {
                        dot += (double)sparkles::svec_bf16_to_f32(dirs_bf16[l_off + (size_t)r * E + e]) * (double)y[e];
                    }
                    dots[r] = dot;
                }
                for (uint32_t r = 0u; r < rank; ++r) {
                    const double coeff = (double)as - (double)ps * dots[r];
                    for (uint32_t e = 0u; e < E; ++e) {
                        y[e] = (float)((double)y[e] + coeff * (double)sparkles::svec_bf16_to_f32(dirs_bf16[l_off + (size_t)r * E + e]));
                    }
                }
            };

            /* (i) steer_apply_hc_kernel<false> (FP32) + hc_norm_steer_kernel */
            qwen4::SteerLaunchCtx sc{d_bank, d_cfg, d_slots, 0u, 0u, 7u, 0u};
            assert(cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            qwen4::launch_steer_apply_hc(false, d_R, E, hc, T, sc, 0);
            assert(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> got_R(h_R.size());
            assert(cudaMemcpy(got_R.data(), d_R, got_R.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

            float max_err_apply = 0.0f;
            float slot0_err = 0.0f;
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t s = 0u; s < hc; ++s) {
                    const size_t off = ((size_t)t * hc + s) * E;
                    std::vector<float> ref(h_R.begin() + (ptrdiff_t)off, h_R.begin() + (ptrdiff_t)(off + E));
                    if (h_cfg[t].flags & 1u) cpu_steer_vec(ref, h_cfg[t].proj_scale, h_cfg[t].add_scale);
                    for (uint32_t e = 0u; e < E; ++e) {
                        const float diff = fabsf(got_R[off + e] - ref[e]);
                        max_err_apply = std::max(max_err_apply, diff);
                        if (t == 0u) slot0_err = std::max(slot0_err, diff);
                    }
                }
            }

            /* (ii) Fused hc_norm_steer_kernel vs CPU reference */
            assert(cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            qwen4::launch_hc_norm(d_xn, d_R, d_gamma, E, hc, T, 1e-6f, 0, &sc, d_R);
            assert(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> got_xn(h_R.size());
            assert(cudaMemcpy(got_xn.data(), d_xn, got_xn.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            float max_err_hcnorm = 0.0f;
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t s = 0u; s < hc; ++s) {
                    const size_t off = ((size_t)t * hc + s) * E;
                    std::vector<float> ref(h_R.begin() + (ptrdiff_t)off, h_R.begin() + (ptrdiff_t)(off + E));
                    if (h_cfg[t].flags & 1u) cpu_steer_vec(ref, h_cfg[t].proj_scale, h_cfg[t].add_scale);
                    double ss = 0.0;
                    for (uint32_t e = 0u; e < E; ++e) ss += (double)ref[e] * (double)ref[e];
                    const double inv = 1.0 / sqrt(ss / (double)E + 1e-6);
                    for (uint32_t e = 0u; e < E; ++e) {
                        const float r = (float)((double)ref[e] * inv * (double)h_gamma[(size_t)s * E + e]);
                        max_err_hcnorm = std::max(max_err_hcnorm, fabsf(got_xn[off + e] - r));
                    }
                }
            }

            /* (iii) Fused hc_combine_and_norm_steer_kernel (Attn hook) vs CPU reference */
            qwen4::SteerLaunchCtx sc_attn{d_bank, d_cfg, d_slots, 0u, 0u, 7u, 1u};
            assert(cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            qwen4::launch_hc_combine_and_norm(d_R, d_xn, d_blk, d_inj, d_gamma, E, hc, T, 1e-6f, 0, &sc_attn);
            assert(cudaDeviceSynchronize() == cudaSuccess);
            assert(cudaMemcpy(got_xn.data(), d_xn, got_xn.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            float max_err_comb = 0.0f;
            for (uint32_t t = 0u; t < T; ++t) {
                std::vector<float> y_attn(h_blk.begin() + (ptrdiff_t)((size_t)t * E),
                                          h_blk.begin() + (ptrdiff_t)(((size_t)t + 1u) * E));
                if (h_cfg[t].flags & 1u) cpu_steer_vec(y_attn, h_cfg[t].proj_scale, h_cfg[t].add_scale);
                for (uint32_t s = 0u; s < hc; ++s) {
                    const size_t off = ((size_t)t * hc + s) * E;
                    const double w_inj = 2.0 / (1.0 + exp(-(double)h_inj[(size_t)t * hc + s] / (double)hc));
                    std::vector<float> nv(E);
                    double ss = 0.0;
                    for (uint32_t e = 0u; e < E; ++e) {
                        nv[e] = (float)((double)h_R[off + e] + w_inj * (double)y_attn[e]);
                        ss += (double)nv[e] * (double)nv[e];
                    }
                    const double inv = 1.0 / sqrt(ss / (double)E + 1e-6);
                    for (uint32_t e = 0u; e < E; ++e) {
                        const float r = (float)((double)nv[e] * inv * (double)h_gamma[(size_t)s * E + e]);
                        max_err_comb = std::max(max_err_comb, fabsf(got_xn[off + e] - r));
                    }
                }
            }

            printf("  12A Rank-%u E=2048 GPU vs CPU FP64 ref: apply=%.2e, hc_norm=%.2e, hc_combine=%.2e, slot0_bit_exact=%.2e\n",
                   rank, max_err_apply, max_err_hcnorm, max_err_comb, slot0_err);

            cudaFree(d_dirs); cudaFree(d_bank); cudaFree(d_cfg); cudaFree(d_slots);
            cudaFree(d_R); cudaFree(d_xn); cudaFree(d_blk); cudaFree(d_inj); cudaFree(d_gamma);

            if (slot0_err != 0.0f || max_err_apply >= 1e-3f || max_err_hcnorm >= 1e-3f || max_err_comb >= 1e-3f) {
                fprintf(stderr, "FAIL: 12A Rank-%u kernel parity check failed!\n", rank);
                return false;
            }
        }
    }

    /* 12B: Full Qwen4Engine multi-layer checks (scale=0 bit-exact, mask=0 bit-exact, Graph vs Eager 0 diffs) */
    {
        Qwen4Config c = make_tiny_config();
        RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_BF16, Q4GB10_DTYPE_BF16, Q4GB10_DTYPE_BF16, false, 121212u);

        const std::vector<int32_t> prompt = {5, 19, 42, 77, 13, 88, 2, 101, 33, 64, 17, 90};
        const uint32_t N_DEC = 8u;

        /* Create 3 synthetic .svec files in /tmp: zero-mask, Rank-1 FFN+Attn, Rank-4 FFN */
        const std::string p_mask0 = "/tmp/test_parity_mask0_" + std::to_string((int)getpid()) + ".svec";
        const std::string p_r1    = "/tmp/test_parity_r1_"    + std::to_string((int)getpid()) + ".svec";
        const std::string p_r4    = "/tmp/test_parity_r4_"    + std::to_string((int)getpid()) + ".svec";
        std::string serr;
        assert(sparkles::save_svec_file(p_mask0, c.num_layers, c.hidden_size, 1u, 0ull, 0ull, "mask0", true, {}, {}, &serr));
        const uint64_t ffn_m  = (1ull << 1u) | (1ull << 2u);
        const uint64_t attn_m = (1ull << 2u) | (1ull << 3u);
        auto d1_ffn  = make_orthonormal_bf16_dirs(2u, 1u, c.hidden_size, 101u);
        auto d1_attn = make_orthonormal_bf16_dirs(2u, 1u, c.hidden_size, 102u);
        auto d4_ffn  = make_orthonormal_bf16_dirs(2u, 4u, c.hidden_size, 104u);
        assert(sparkles::save_svec_file(p_r1, c.num_layers, c.hidden_size, 1u, ffn_m, attn_m, "r1_both", true, d1_ffn, d1_attn, &serr));
        assert(sparkles::save_svec_file(p_r4, c.num_layers, c.hidden_size, 4u, ffn_m, 0ull, "r4_ffn", true, d4_ffn, {}, &serr));

        auto run_seq = [&](const Qwen4RuntimeOptions& o, int32_t vid, float ps, float as, bool prefill_on,
                           std::vector<int32_t>& out_toks, std::vector<float>& out_lg, uint64_t* out_lazy = nullptr) {
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(rm, o, ptrs);
            assert(eng != nullptr);
            if (o.use_cuda_graph) {
                assert(qwen4_engine_warmup_serving_graphs(eng, nullptr));
            }
            if (vid >= 0) {
                qwen4_engine_set_slot_steering(eng, 0u, vid, ps, as, true, prefill_on);
            }
            out_toks.clear();
            out_lg.assign(c.vocab_size, 0.0f);
            int32_t cur = 0, nxt = 0;
            assert(qwen4_engine_prefill_session(eng, 0u, prompt.data(), (uint32_t)prompt.size(), &cur, nullptr));
            out_toks.push_back(cur);
            for (uint32_t st = 0u; st < N_DEC; ++st) {
                assert(qwen4_engine_decode_step(eng, cur, &nxt, (st + 1u == N_DEC) ? out_lg.data() : nullptr));
                out_toks.push_back(nxt);
                cur = nxt;
            }
            if (out_lazy) *out_lazy = qwen4_engine_lazy_graph_captures(eng);
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        };

        Qwen4RuntimeOptions base_o{};
        base_o.max_ctx = 64u; base_o.max_batch = 1u; base_o.prefill_chunk = 32u;
        base_o.use_cuda_graph = false; base_o.greedy = true;

        std::vector<int32_t> tok_base, tok_s0, tok_m0, tok_r1_e, tok_r1_g, tok_r4_e, tok_r4_g;
        std::vector<float>   lg_base,  lg_s0,  lg_m0,  lg_r1_e,  lg_r1_g,  lg_r4_e,  lg_r4_g;
        run_seq(base_o, -1, 0.0f, 0.0f, false, tok_base, lg_base);

        /* scale=0 with vector loaded -> bit-exact identity */
        Qwen4RuntimeOptions s0_o = base_o;
        s0_o.steering_vec_paths = {p_r1, p_r4};
        run_seq(s0_o, 0, 0.0f, 0.0f, false, tok_s0, lg_s0);
        const float diff_s0 = max_abs_diff(lg_base, lg_s0);

        /* active_layer_mask=0 with large scales -> bit-exact identity */
        Qwen4RuntimeOptions m0_o = base_o;
        m0_o.steering_vec_paths = {p_mask0};
        run_seq(m0_o, 0, 0.9f, 0.5f, true, tok_m0, lg_m0);
        const float diff_m0 = max_abs_diff(lg_base, lg_m0);

        /* Rank-1 FFN+Attn & Rank-4 FFN: Eager vs CUDA Graph (SWITCH) exact parity */
        Qwen4RuntimeOptions graph_o = s0_o;
        graph_o.use_cuda_graph = true;
        uint64_t lazy_r1 = 99ull, lazy_r4 = 99ull;
        run_seq(s0_o,    0, 0.85f, 0.35f, false, tok_r1_e, lg_r1_e);
        run_seq(graph_o, 0, 0.85f, 0.35f, false, tok_r1_g, lg_r1_g, &lazy_r1);
        run_seq(s0_o,    1, 0.75f, 0.40f, true,  tok_r4_e, lg_r4_e);
        run_seq(graph_o, 1, 0.75f, 0.40f, true,  tok_r4_g, lg_r4_g, &lazy_r4);

        const float delta_r1 = max_abs_diff(lg_base, lg_r1_e);
        const float delta_r4 = max_abs_diff(lg_base, lg_r4_e);
        const float ge_r1    = max_abs_diff(lg_r1_e, lg_r1_g);
        const float ge_r4    = max_abs_diff(lg_r4_e, lg_r4_g);

        unlink(p_mask0.c_str());
        unlink(p_r1.c_str());
        unlink(p_r4.c_str());

        printf("  12B Engine parity: scale0_diff=%.2e mask0_diff=%.2e r1_delta=%.3e r4_delta=%.3e graph_vs_eager=(%.2e,%.2e) lazy=(%llu,%llu)\n",
               diff_s0, diff_m0, delta_r1, delta_r4, ge_r1, ge_r4,
               (unsigned long long)lazy_r1, (unsigned long long)lazy_r4);

        if (diff_s0 != 0.0f || tok_s0 != tok_base ||
            diff_m0 != 0.0f || tok_m0 != tok_base ||
            !(delta_r1 > 1e-3f) || !(delta_r4 > 1e-3f) ||
            tok_r1_e != tok_r1_g || tok_r4_e != tok_r4_g ||
            ge_r1 > 1e-4f || ge_r4 > 1e-4f) {
            fprintf(stderr, "FAIL: 12B Qwen4Engine steering parity failed!\n");
            return false;
        }
    }

    return true;
}

/* ============================================================================
 * Test 13: Chained 2-Step Adaptive DFlash2 Drafting (kd=10..15, T<=16) Parity
 *   Verifies:
 *     - c1 16-branch Tree SWITCH Graph + CUDA 13.5 Conditional IF Step-2
 *       is 100% bit-exact vs plain T=1 decode, unchained DFlash2, and Eager.
 *     - Step-2 extends draft horizon past kd=7 (T > 8, drafted/cycle > 7)
 *       without polluting persistent DFlash2 kv_ring across rejections.
 *     - Paged-KV serving c1 (qwen4_engine_spec_step_slot0) has 0 lazy graph
 *       captures, 100% greedy parity, and exact Graph vs Eager stochastic
 *       rejection sampling parity.
 *     - Batched B=2 chained DFlash2 (kd <= 14) has 100% bit-exact parity
 *       vs plain T=1 decode in both CUDA Graph SWITCH and Eager modes.
 * ============================================================================ */
static bool write_synthetic_dflash2_dir(
    const std::string& dir,
    uint32_t E, uint32_t V,
    const std::vector<uint32_t>& target_layer_ids,
    uint32_t seed)
{
    std::string mk_cmd = "mkdir -p " + dir;
    if (system(mk_cmd.c_str()) != 0) return false;

    const uint32_t num_layers = 2u;
    const uint32_t inter      = 256u;
    const uint32_t q_heads    = 16u;
    const uint32_t kv_heads   = 2u;
    const uint32_t head_dim   = 128u;
    const uint32_t q_dim      = q_heads * head_dim;
    const uint32_t kv_dim     = kv_heads * head_dim;
    const uint32_t block_size = 8u;
    const uint32_t mask_id    = V - 7u;
    const uint32_t conv_k     = 2u;
    const uint32_t conv_grp   = 16u;
    const uint32_t conv_out   = 2u * conv_k * (E / conv_grp);
    const uint32_t sel_rank   = 16u;
    const uint32_t sel_topk   = 16u;
    const uint32_t tap_cols   = (uint32_t)target_layer_ids.size() * E;

    /* 1. Write config.json */
    {
        FILE* fp = fopen((dir + "/config.json").c_str(), "wb");
        if (!fp) return false;
        fprintf(fp,
            "{\n"
            "  \"hidden_size\": %u,\n"
            "  \"intermediate_size\": %u,\n"
            "  \"num_hidden_layers\": %u,\n"
            "  \"num_attention_heads\": %u,\n"
            "  \"num_key_value_heads\": %u,\n"
            "  \"head_dim\": %u,\n"
            "  \"vocab_size\": %u,\n"
            "  \"sliding_window\": 128,\n"
            "  \"use_sliding_window\": true,\n"
            "  \"is_causal\": true,\n"
            "  \"rms_norm_eps\": 1e-6,\n"
            "  \"rope_theta\": 10000000.0,\n"
            "  \"block_size\": %u,\n"
            "  \"dflash_config\": {\n"
            "    \"block_size\": %u,\n"
            "    \"mask_token_id\": %u,\n"
            "    \"conv_kernel_size\": %u,\n"
            "    \"conv_group_size\": %u,\n"
            "    \"selector_rank\": %u,\n"
            "    \"selector_top_k\": %u,\n"
            "    \"output_multiplier\": 200.0,\n"
            "    \"final_logit_softcapping\": 0.0,\n"
            "    \"shift_label\": false,\n"
            "    \"target_layer_ids\": [",
            E, inter, num_layers, q_heads, kv_heads, head_dim, V,
            block_size, block_size, mask_id, conv_k, conv_grp, sel_rank, sel_topk);
        for (size_t i = 0; i < target_layer_ids.size(); ++i) {
            fprintf(fp, "%s%u", i ? ", " : "", target_layer_ids[i]);
        }
        fprintf(fp, "]\n  }\n}\n");
        fclose(fp);
    }

    /* 2. Build multi-tensor BF16 model.safetensors */
    struct TensorRec {
        std::string name;
        std::vector<uint64_t> shape;
        std::vector<uint16_t> data;
    };
    std::vector<TensorRec> recs;
    std::mt19937 rng(seed);

    auto add_rand = [&](const std::string& name, std::vector<uint64_t> shape, float scale) {
        size_t n = 1;
        for (uint64_t d : shape) n *= (size_t)d;
        std::vector<float> vf = rand_vec(rng, n, scale);
        TensorRec r{name, shape, std::vector<uint16_t>(n)};
        for (size_t i = 0; i < n; ++i) r.data[i] = f32_to_bf16_bits(vf[i]);
        recs.push_back(std::move(r));
    };
    auto add_const = [&](const std::string& name, std::vector<uint64_t> shape, float val) {
        size_t n = 1;
        for (uint64_t d : shape) n *= (size_t)d;
        uint16_t bv = f32_to_bf16_bits(val);
        recs.push_back(TensorRec{name, shape, std::vector<uint16_t>(n, bv)});
    };

    add_rand("fc.weight", {E, tap_cols}, 1.0f / sqrtf((float)tap_cols));
    add_const("hidden_norm.weight", {E}, 1.0f);
    /* Boost final norm so synthetic DFlash2 logits are sharp (top-1 p > 0.90),
     * ensuring Step-2 triggers naturally and adaptive selector chooses kd > 7! */
    add_const("norm.weight", {E}, 2.0f);
    add_rand("candidate_selector.hidden_projection.weight", {sel_rank, E}, 0.25f / sqrtf((float)E));
    add_rand("candidate_selector.predecessor_codebook", {V, sel_rank}, 0.25f);
    add_rand("candidate_selector.successor_codebook",   {V, sel_rank}, 0.25f);

    for (uint32_t l = 0; l < num_layers; ++l) {
        const std::string pfx = "layers." + std::to_string(l) + ".";
        add_const(pfx + "input_layernorm.weight", {E}, 1.0f);
        add_const(pfx + "post_attention_layernorm.weight", {E}, 1.0f);
        add_const(pfx + "self_attn.q_norm.weight", {head_dim}, 1.0f);
        add_const(pfx + "self_attn.k_norm.weight", {head_dim}, 1.0f);
        add_rand(pfx + "self_attn.q_proj.weight", {q_dim, E},  0.5f / sqrtf((float)E));
        add_rand(pfx + "self_attn.k_proj.weight", {kv_dim, E}, 0.5f / sqrtf((float)E));
        add_rand(pfx + "self_attn.v_proj.weight", {kv_dim, E}, 0.5f / sqrtf((float)E));
        add_rand(pfx + "self_attn.o_proj.weight", {E, q_dim},  0.5f / sqrtf((float)q_dim));
        add_rand(pfx + "mlp.gate_proj.weight", {inter, E}, 0.5f / sqrtf((float)E));
        add_rand(pfx + "mlp.up_proj.weight",   {inter, E}, 0.5f / sqrtf((float)E));
        add_rand(pfx + "mlp.down_proj.weight", {E, inter}, 0.5f / sqrtf((float)inter));
        add_rand(pfx + "attention_conv.base_kernel", {2u, conv_k, E}, 0.1f);
        add_rand(pfx + "attention_conv.kernel_projection.weight", {conv_out, E}, 0.1f / sqrtf((float)E));
        add_rand(pfx + "mlp_conv.base_kernel", {2u, conv_k, E}, 0.1f);
        add_rand(pfx + "mlp_conv.kernel_projection.weight", {conv_out, E}, 0.1f / sqrtf((float)E));
    }

    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < recs.size(); ++i) {
        const auto& r = recs[i];
        const uint64_t nbytes = (uint64_t)r.data.size() * 2ull;
        if (i > 0) hdr += ",";
        hdr += "\"" + r.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < r.shape.size(); ++d) {
            if (d > 0) hdr += ",";
            hdr += std::to_string(r.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
        off += nbytes;
    }
    hdr += "}";

    FILE* fp = fopen((dir + "/model.safetensors").c_str(), "wb");
    if (!fp) return false;
    uint64_t hlen = (uint64_t)hdr.size();
    bool ok = (fwrite(&hlen, 8, 1, fp) == 1) && (fwrite(hdr.data(), 1, hdr.size(), fp) == hdr.size());
    for (const auto& r : recs) {
        if (!ok) break;
        ok = (fwrite(r.data.data(), 2, r.data.size(), fp) == r.data.size());
    }
    fclose(fp);
    return ok;
}

static bool test_chained_dflash2_parity() {
    printf("[13] Chained 2-Step Adaptive DFlash2 (kd=10..15, T<=16) parity...\n");

    Qwen4Config c = make_tiny_config();
    /* Production E=2048 width (matches DFlash2 d2048 lm_head) + GQA8 D=256 (16-branch Tree SWITCH) */
    c.hidden_size    = 2048u;
    c.hc_lowrank     = 64u;
    c.num_attn_heads = 8u;
    c.num_kv_heads   = 1u;
    c.head_dim       = 256u;
    c.n_rot          = 64u;
    c.num_experts    = 8u;
    c.num_experts_per_tok = 2u;
    c.moe_ff         = 128u;
    c.shared_ff      = 128u;
    c.ple_layer_id        = 1;
    c.ple_heads_per_ngram = 16u; /* 2 * 16 = 32 heads * 64 = 2048 = E */
    c.ple_row_dim         = 64u;
    c.has_mtp        = false;
    c.eos_token_id_0 = 510;
    c.eos_token_id_1 = 511;

    RefModel m = build_synthetic_model(c, Q4GB10_DTYPE_BF16, Q4GB10_DTYPE_BF16, Q4GB10_DTYPE_BF16, true, 1515u);
    const std::string df_dir = "/tmp/test_chained_dflash2_" + std::to_string((int)getpid());
    assert(write_synthetic_dflash2_dir(df_dir, c.hidden_size, c.vocab_size, {0u, 3u}, 1516u));

    const std::vector<int32_t> prompt0 = {5, 17, 42, 99, 123, 7, 88, 201, 13, 77, 31, 64};
    const std::vector<int32_t> prompt1 = {19, 3, 144, 55, 29, 81, 210, 4, 62, 18, 95, 11};
    const uint32_t N_GEN = 24u;

    /* 13A. Ground truth plain T=1 decode (no DFlash2, eager) */
    std::vector<int32_t> ref_out0, ref_out1;
    {
        Qwen4RuntimeOptions o{};
        o.max_ctx = 256u; o.max_batch = 1u; o.prefill_chunk = 64u;
        o.use_cuda_graph = false; o.greedy = true;
        std::vector<void*> ptrs;
        Qwen4Engine* eng = upload_ref_model(m, o, ptrs);
        assert(eng != nullptr);
        assert(qwen4_engine_generate(eng, prompt0, N_GEN, ref_out0));
        assert(qwen4_engine_generate(eng, prompt1, N_GEN, ref_out1));
        assert(ref_out0.size() == N_GEN && ref_out1.size() == N_GEN);
        qwen4_engine_free(eng);
        for (void* p : ptrs) cudaFree(p);
    }

    auto run_c1_df = [&](bool chain_on, bool use_graph, const std::vector<int32_t>& pr,
                         std::vector<int32_t>& out, Qwen4BenchStats& st_out) {
        setenv("SPARKLES_DFLASH2_CHAIN", chain_on ? "1" : "0", 1);
        setenv("SPARKLES_DFLASH2_CHAIN_THRESH", "0.0", 1);
        Qwen4RuntimeOptions o{};
        o.max_ctx          = 256u;
        o.max_batch        = 1u;
        o.prefill_chunk    = 64u;
        o.use_cuda_graph   = use_graph;
        o.greedy           = true;
        o.dflash2_dir          = df_dir;
        o.dflash2_adaptive     = true;
        o.dflash2_tree_cap     = 16;
        o.dflash2_mtp_fallback = 0;
        std::vector<void*> ptrs;
        Qwen4Engine* eng = upload_ref_model(m, o, ptrs);
        assert(eng != nullptr);
        /* Run twice to also verify zero persistent kv_ring pollution across resets/rejections */
        std::vector<int32_t> out_first;
        assert(qwen4_engine_generate(eng, pr, N_GEN, out_first, &st_out));
        assert(qwen4_engine_generate(eng, pr, N_GEN, out, &st_out));
        assert(out_first == out);
        qwen4_engine_free(eng);
        for (void* p : ptrs) cudaFree(p);
    };

    auto cleanup_df_dir = [&]() {
        unlink((df_dir + "/config.json").c_str());
        unlink((df_dir + "/model.safetensors").c_str());
        rmdir(df_dir.c_str());
    };

    /* 13B. c1 Unchained vs Chained (Eager + CUDA 13.5 IF/SWITCH Graph) bit-exact parity */
    std::vector<int32_t> out_unchain, out_chain_eager, out_chain_graph;
    Qwen4BenchStats st_unchain{}, st_eager{}, st_graph{};
    run_c1_df(false, true,  prompt0, out_unchain,     st_unchain);
    run_c1_df(true,  false, prompt0, out_chain_eager, st_eager);
    run_c1_df(true,  true,  prompt0, out_chain_graph, st_graph);

    const double avg_draft_unchain = st_unchain.mtp_cycles > 0 ? (double)st_unchain.mtp_drafted / (double)st_unchain.mtp_cycles : 0.0;
    const double avg_draft_graph   = st_graph.mtp_cycles > 0 ? (double)st_graph.mtp_drafted / (double)st_graph.mtp_cycles : 0.0;
    printf("  c1 Tree SWITCH: unchained=%s (%.2f/cyc) chain_eager=%s chain_graph=%s (%.2f/cyc, cycles=%llu)\n",
           (out_unchain == ref_out0) ? "EXACT" : "DIFF", avg_draft_unchain,
           (out_chain_eager == ref_out0) ? "EXACT" : "DIFF",
           (out_chain_graph == ref_out0) ? "EXACT" : "DIFF",
           avg_draft_graph, (unsigned long long)st_graph.mtp_cycles);
    if (out_unchain != ref_out0 || out_chain_eager != ref_out0 || out_chain_graph != ref_out0) {
        fprintf(stderr, "FAIL: c1 chained DFlash2 greedy parity mismatch!\n");
        cleanup_df_dir();
        return false;
    }
    if (!(st_graph.mtp_drafted > st_unchain.mtp_drafted)) {
        fprintf(stderr, "FAIL: expected chained Step-2 to extend drafted tokens beyond unchained (%llu vs %llu)\n",
                (unsigned long long)st_graph.mtp_drafted, (unsigned long long)st_unchain.mtp_drafted);
        cleanup_df_dir();
        return false;
    }

    /* 13C. Paged-KV serving c1 (qwen4_engine_spec_step_slot0): 0 lazy captures, exact greedy + stochastic parity */
    {
        setenv("SPARKLES_DFLASH2_CHAIN", "1", 1);
        setenv("SPARKLES_DFLASH2_CHAIN_THRESH", "0.0", 1);
        auto run_srv_c1 = [&](bool use_graph, const Qwen4SamplingParams& sp,
                              std::vector<int32_t>& out_toks, uint64_t* out_lazy, uint64_t* out_max_d) {
            Qwen4RuntimeOptions o{};
            o.max_ctx          = 256u;
            o.max_batch        = 2u;
            o.prefill_chunk    = 64u;
            o.paged_kv         = true;
            o.kv_pool_pages    = 64u;
            o.use_cuda_graph   = use_graph;
            o.greedy           = (sp.temperature <= 0.0f);
            o.dflash2_dir          = df_dir;
            o.dflash2_adaptive     = true;
            o.dflash2_tree_cap     = 16;
            o.dflash2_mtp_fallback = 0;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(m, o, ptrs);
            assert(eng != nullptr);
            if (use_graph) {
                double wms = 0.0;
                assert(qwen4_engine_warmup_serving_graphs(eng, &wms));
                assert(qwen4_engine_lazy_graph_captures(eng) == 0ull);
            }
            qwen4_engine_reset_session(eng, 0u);
            std::vector<int32_t> pages = {31, 17, 45, 9, 23, 51, 12, 38, 6, 40, 19, 27, 3, 55, 14, 29};
            assert(qwen4_engine_set_session_pages(eng, 0u, pages.data(), (uint32_t)pages.size()));
            int32_t cur = 0;
            assert(qwen4_engine_prefill_chunk(eng, 0u, prompt0.data(), (uint32_t)prompt0.size(), true, &sp, &cur, true));
            out_toks.clear();
            out_toks.push_back(cur);
            uint64_t max_d = 0ull;
            while (out_toks.size() < N_GEN) {
                std::vector<int32_t> step_em;
                uint64_t sd = 0ull, sa = 0ull;
                const uint32_t rem = N_GEN - (uint32_t)out_toks.size();
                assert(qwen4_engine_spec_step_slot0(eng, cur, rem, false, true, step_em, &sd, &sa, &sp));
                assert(!step_em.empty());
                if (sd > max_d) max_d = sd;
                for (int32_t t : step_em) {
                    out_toks.push_back(t);
                    cur = t;
                }
            }
            if (out_lazy)  *out_lazy  = qwen4_engine_lazy_graph_captures(eng);
            if (out_max_d) *out_max_d = max_d;
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        };

        Qwen4SamplingParams sp_greedy{};
        sp_greedy.temperature = 0.0f;
        std::vector<int32_t> srv_greedy;
        uint64_t lazy_g = 99ull, max_d_g = 0ull;
        run_srv_c1(true, sp_greedy, srv_greedy, &lazy_g, &max_d_g);

        Qwen4SamplingParams sp_stoch{};
        sp_stoch.temperature = 0.8f;
        sp_stoch.top_p       = 0.95f;
        sp_stoch.seed        = 12345ull;
        std::vector<int32_t> srv_stoch_e, srv_stoch_g;
        uint64_t lazy_s = 99ull;
        run_srv_c1(false, sp_stoch, srv_stoch_e, nullptr, nullptr);
        run_srv_c1(true,  sp_stoch, srv_stoch_g, &lazy_s, nullptr);

        printf("  c1 Paged-KV serving: greedy=%s max_drafted=%llu lazy_g=%llu stoch_graph_vs_eager=%s lazy_s=%llu\n",
               (srv_greedy == ref_out0) ? "EXACT" : "DIFF",
               (unsigned long long)max_d_g, (unsigned long long)lazy_g,
               (srv_stoch_e == srv_stoch_g) ? "EXACT" : "DIFF",
               (unsigned long long)lazy_s);
        if (srv_greedy != ref_out0 || lazy_g != 0ull || max_d_g <= 7ull ||
            srv_stoch_e != srv_stoch_g || lazy_s != 0ull) {
            fprintf(stderr, "FAIL: c1 paged-KV serving chained DFlash2 check failed!\n");
            cleanup_df_dir();
            return false;
        }
    }

    /* 13D. Batched B=2 Chained DFlash2 (kd <= 14, T <= 30) Graph SWITCH vs Eager vs T=1 parity */
    {
        setenv("SPARKLES_DFLASH2_CHAIN", "1", 1);
        setenv("SPARKLES_DFLASH2_CHAIN_THRESH", "0.0", 1);
        auto run_b2 = [&](bool use_df, bool chain_on, bool use_graph, std::vector<std::vector<int32_t>>& outs, Qwen4BenchStats& bst) {
            setenv("SPARKLES_DFLASH2_CHAIN", chain_on ? "1" : "0", 1);
            setenv("SPARKLES_DFLASH2_CHAIN_THRESH", "0.0", 1);
            Qwen4RuntimeOptions o{};
            o.max_ctx              = 256u;
            o.max_batch            = 2u;
            o.prefill_chunk        = 64u;
            o.use_cuda_graph       = use_graph;
            o.greedy               = true;
            o.dflash2_dir          = use_df ? df_dir : "";
            o.dflash2_adaptive     = false; /* Force kd=14 (T=30) on B=2 to stress full chained horizon */
            o.dflash2_mtp_fallback = 0;
            std::vector<void*> ptrs;
            Qwen4Engine* eng = upload_ref_model(m, o, ptrs);
            assert(eng != nullptr);
            std::vector<std::vector<int32_t>> prompts = {prompt0, prompt1};
            assert(qwen4_engine_generate_batch(eng, prompts, N_GEN, outs, &bst));
            qwen4_engine_free(eng);
            for (void* p : ptrs) cudaFree(p);
        };

        std::vector<std::vector<int32_t>> b2_plain, b2_unchain, b2_eager, b2_graph;
        Qwen4BenchStats bst_p{}, bst_u{}, bst_e{}, bst_g{};
        run_b2(false, false, false, b2_plain,   bst_p);
        run_b2(true,  false, true,  b2_unchain, bst_u);
        run_b2(true,  true,  false, b2_eager,   bst_e);
        run_b2(true,  true,  true,  b2_graph,   bst_g);
        const double b2_draft_cyc = bst_g.mtp_cycles > 0 ? (double)bst_g.mtp_drafted / (double)bst_g.mtp_cycles : 0.0;
        const bool ok_e = (b2_eager.size() == 2u && b2_eager == b2_plain);
        const bool ok_g = (b2_graph.size() == 2u && b2_graph == b2_plain && b2_graph == b2_unchain);
        printf("  B=2 Chained SWITCH: vs_b2plain=%s vs_b2unchain=%s eager_vs_graph=%s drafted/cyc=%.2f\n",
               (b2_graph == b2_plain) ? "EXACT" : "DIFF",
               (b2_graph == b2_unchain) ? "EXACT" : "DIFF",
               (b2_eager == b2_graph) ? "EXACT" : "DIFF", b2_draft_cyc);
        if (!ok_e || !ok_g || !(b2_draft_cyc > 7.5)) {
            fprintf(stderr, "FAIL: B=2 chained DFlash2 parity/horizon check failed!\n");
            cleanup_df_dir();
            return false;
        }
    }

    unsetenv("SPARKLES_DFLASH2_CHAIN");
    unsetenv("SPARKLES_DFLASH2_CHAIN_THRESH");
    cleanup_df_dir();
    return true;
}

static bool test_ple_disk_demand_paged_parity() {
    printf("[Test 14] Opt-in --ple-disk demand-paged FP8 PLE vs resident --ple-fp8-file (0.000e+00 prefill/decode/batch/ragged/serving)...\n");
    Qwen4Config c = make_tiny_config();
    c.eos_token_id_0 = 9999;
    c.eos_token_id_1 = 9998;
    RefModel rm = build_synthetic_model(c, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_NVFP4, Q4GB10_DTYPE_FP8_ROW, false, 16161);

    const char* fpath    = "/tmp/test_qwen4_ple_disk.q4gb10";
    const char* ple_dir  = "/tmp/test_qwen4_ple_disk_dir";
    const char* ple_fp8  = "/tmp/test_qwen4_ple_disk.plefp8";
    assert(write_q4gb10_file(fpath, rm, false, false));

    /* Convert model header to Q4GB10_HFLAG_PLE_EXTERNAL so loader uses --ple-fp8-file */
    {
        FILE* fp = fopen(fpath, "r+b");
        assert(fp != nullptr);
        q4gb10_header_t hdr{};
        assert(fread(&hdr, sizeof(hdr), 1, fp) == 1);
        hdr.flags = Q4GB10_HFLAG_PLE_EXTERNAL | Q4GB10_HFLAG_HAS_MTP;
        fseeko(fp, 0, SEEK_SET);
        assert(fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
        for (uint32_t i = 0; i < hdr.record_count; ++i) {
            q4gb10_record_t r{};
            fseeko(fp, (off_t)(hdr.record_table_offset + (uint64_t)i * sizeof(r)), SEEK_SET);
            assert(fread(&r, sizeof(r), 1, fp) == 1);
            if (strstr(r.name, "ngram_embedding.weight") != nullptr) {
                strncpy(r.name, "ignored.ple.table", sizeof(r.name) - 1);
                fseeko(fp, (off_t)(hdr.record_table_offset + (uint64_t)i * sizeof(r)), SEEK_SET);
                assert(fwrite(&r, sizeof(r), 1, fp) == 1);
            }
        }
        fclose(fp);
    }

    /* Write 2 BF16 PLE safetensors shards and convert once on GPU to PLEFP8 binary */
    assert(system("mkdir -p /tmp/test_qwen4_ple_disk_dir") == 0);
    const uint64_t half_rows = c.ple_total_rows / 2ull;
    const std::string n0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const std::string n1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";
    assert(write_safetensors_file("/tmp/test_qwen4_ple_disk_dir/shard0.safetensors", n0, half_rows, c.ple_row_dim,
                                  rm.ple.table_bf16.data()));
    assert(write_safetensors_file("/tmp/test_qwen4_ple_disk_dir/shard1.safetensors", n1, c.ple_total_rows - half_rows, c.ple_row_dim,
                                  rm.ple.table_bf16.data() + half_rows * c.ple_row_dim));
    {
        FILE* fp = fopen("/tmp/test_qwen4_ple_disk_dir/model.safetensors.index.json", "wb");
        assert(fp != nullptr);
        fprintf(fp, "{\"weight_map\":{\"%s\":\"shard0.safetensors\",\"%s\":\"shard1.safetensors\"}}\n",
                n0.c_str(), n1.c_str());
        fclose(fp);
    }
    assert(qwen4_convert_ple_to_fp8_file(ple_dir, ple_fp8, c.ple_layer_id, c.ple_row_dim));

    /* 24-token prompt across 3 chunks (chunk=8) with duplicates + PLE EOS reset (500) */
    std::vector<int32_t> prompt = {
        5, 17, 500, 42, 99, 123, 7, 88,
        5, 17, 42, 99, 200, 300, 500, 11,
        22, 33, 44, 55, 5, 17, 66, 77
    };
    std::vector<int32_t> dec_toks = {13, 27, 500, 41, 89, 102, 13, 27};

    /* 14A: Resident FP8 PLE vs --ple-disk multi-chunk prefill + decode (eager & CUDA Graph) */
    std::vector<float> res_pre(c.vocab_size), disk_pre(c.vocab_size);
    std::vector<std::vector<float>> res_dec(dec_toks.size(), std::vector<float>(c.vocab_size));
    std::vector<std::vector<float>> disk_dec_e(dec_toks.size(), std::vector<float>(c.vocab_size));
    std::vector<std::vector<float>> disk_dec_g(dec_toks.size(), std::vector<float>(c.vocab_size));
    std::vector<int32_t> res_gen, disk_gen;
    double res_gb = 0.0, disk_gb = 0.0;

    for (int mode = 0; mode < 3; ++mode) {
        /* mode 0: resident graph, mode 1: ple_disk eager, mode 2: ple_disk graph */
        Qwen4RuntimeOptions opts{};
        opts.max_ctx        = 128u;
        opts.prefill_chunk  = 8u;
        opts.use_cuda_graph = (mode != 1);
        opts.greedy         = true;
        opts.ple_fp8        = true;
        opts.ple_fp8_file   = ple_fp8;
        opts.ple_disk       = (mode != 0);

        Qwen4Engine* eng = qwen4_engine_load(fpath, nullptr, opts, nullptr);
        assert(eng != nullptr);
        assert(qwen4_engine_is_ple_disk(eng) == (mode != 0));
        if (mode == 0) res_gb  = qwen4_engine_gpu_allocated_gb(eng);
        if (mode == 2) disk_gb = qwen4_engine_gpu_allocated_gb(eng);

        auto& pl = (mode == 0) ? res_pre : disk_pre;
        auto& dl = (mode == 0) ? res_dec : ((mode == 1) ? disk_dec_e : disk_dec_g);
        assert(qwen4_engine_forward_tokens(eng, prompt.data(), (uint32_t)prompt.size(), pl.data(), false));
        for (size_t i = 0; i < dec_toks.size(); ++i) {
            int32_t nt = -1;
            assert(qwen4_engine_decode_step(eng, dec_toks[i], &nt, dl[i].data()));
            assert(nt == cpu_argmax(dl[i]));
        }
        if (mode == 0 || mode == 2) {
            auto& out = (mode == 0) ? res_gen : disk_gen;
            assert(qwen4_engine_generate(eng, prompt, 10u, out, nullptr));
        }
        qwen4_engine_free(eng);
    }

    const float pre_diff = max_abs_diff(res_pre, disk_pre);
    float dec_e_diff = 0.0f, dec_g_diff = 0.0f;
    for (size_t i = 0; i < dec_toks.size(); ++i) {
        dec_e_diff = std::max(dec_e_diff, max_abs_diff(res_dec[i], disk_dec_e[i]));
        dec_g_diff = std::max(dec_g_diff, max_abs_diff(res_dec[i], disk_dec_g[i]));
    }
    printf("  c1 3-chunk prefill diff=%.3e, decode eager diff=%.3e, decode graph diff=%.3e, gen_toks=%s (GPU %.4f -> %.4f GB)\n",
           pre_diff, dec_e_diff, dec_g_diff, (res_gen == disk_gen) ? "EXACT" : "DIFF", res_gb, disk_gb);
    if (pre_diff != 0.0f || dec_e_diff != 0.0f || dec_g_diff != 0.0f || res_gen != disk_gen || !(disk_gb < res_gb)) {
        fprintf(stderr, "FAIL: Test 14A c1 --ple-disk parity failed!\n");
        return false;
    }

    /* 14B: B=4 batched decode + ragged prefill + serving warmup (0 lazy captures) parity */
    std::vector<std::vector<int32_t>> bprompts = {
        {5, 17, 500, 42, 99, 123, 7, 88, 19, 21},
        {11, 22, 33, 44, 55, 66, 77, 88},
        {500, 12, 34, 56, 78, 90, 111, 222, 333, 444, 15, 25},
        {7, 7, 7, 13, 17, 19, 23, 29, 31}
    };
    std::vector<std::vector<int32_t>> b_res_out, b_disk_out;
    std::vector<float> b_res_logits(4u * c.vocab_size), b_disk_logits(4u * c.vocab_size);
    uint64_t disk_lazy = 99ull;
    for (int is_disk = 0; is_disk < 2; ++is_disk) {
        Qwen4RuntimeOptions opts{};
        opts.max_ctx        = 128u;
        opts.max_batch      = 4u;
        opts.prefill_chunk  = 16u;
        opts.use_cuda_graph = true;
        opts.greedy         = true;
        opts.ple_fp8        = true;
        opts.ple_fp8_file   = ple_fp8;
        opts.ple_disk       = (is_disk == 1);
        opts.mtp_depth      = 1u;

        Qwen4Engine* eng = qwen4_engine_load(fpath, nullptr, opts, nullptr);
        assert(eng != nullptr);
        double wms = 0.0;
        assert(qwen4_engine_warmup_serving_graphs(eng, &wms));
        assert(qwen4_engine_lazy_graph_captures(eng) == 0ull);

        /* Prefill 4 sessions individually & run 1 batched decode step checking FP32 logits == 0.000e+00 */
        int32_t next0[4] = {};
        for (uint32_t s = 0u; s < 4u; ++s) {
            assert(qwen4_engine_prefill_session(eng, s, bprompts[s].data(), (uint32_t)bprompts[s].size(), &next0[s], nullptr));
        }
        int32_t next1[4] = {};
        auto& bl = is_disk ? b_disk_logits : b_res_logits;
        assert(qwen4_engine_decode_batch_step(eng, 4u, next0, next1, bl.data()));

        /* Also exercise ragged multi-request prefill + batched decode via generate_batch */
        auto& bo = is_disk ? b_disk_out : b_res_out;
        assert(qwen4_engine_generate_batch(eng, bprompts, 8u, bo, nullptr));
        if (is_disk) disk_lazy = qwen4_engine_lazy_graph_captures(eng);
        qwen4_engine_free(eng);
    }
    const float b_logit_diff = max_abs_diff(b_res_logits, b_disk_logits);
    printf("  B=4 batch decode logits diff=%.3e, ragged+batch_gen=%s, lazy_graph_captures=%llu\n",
           b_logit_diff, (b_res_out == b_disk_out) ? "EXACT" : "DIFF", (unsigned long long)disk_lazy);
    if (b_logit_diff != 0.0f || b_res_out != b_disk_out || disk_lazy != 0ull) {
        fprintf(stderr, "FAIL: Test 14B B=4 --ple-disk parity failed!\n");
        return false;
    }

    remove(fpath);
    remove(ple_fp8);
    assert(system("rm -rf /tmp/test_qwen4_ple_disk_dir") == 0);
    return true;
}

static bool test_w4a8_moe_prefill_parity() {
    printf("\n[Test 15] SM121 W4A8 FP8 Routed MoE Prefill (QMMA.16832 + 0.125f unpack + mid_fp8 + slice_group=2)...\n");
    const uint32_t T  = 260u;
    const uint32_t NE = 16u;
    const uint32_t NS = 8u;
    const uint32_t E  = 2048u;
    const uint32_t FF = 512u;

    std::mt19937 rng(20261207u);
    auto fill_rand = [&](std::vector<float>& v, float scale) {
        std::normal_distribution<float> nd(0.0f, scale);
        for (float& x : v) x = nd(rng);
    };

    std::vector<float> x_h((size_t)T * E);
    fill_rand(x_h, 0.8f);

    std::vector<float> g_raw((size_t)NE * FF * E), u_raw((size_t)NE * FF * E), d_raw((size_t)NE * E * FF);
    fill_rand(g_raw, 0.04f);
    fill_rand(u_raw, 0.04f);
    fill_rand(d_raw, 0.04f);

    HostMatrix wg = make_experts_3d(g_raw, NE, FF, E, Q4GB10_DTYPE_NVFP4);
    HostMatrix wu = make_experts_3d(u_raw, NE, FF, E, Q4GB10_DTYPE_NVFP4);
    HostMatrix wd = make_experts_3d(d_raw, NE, E, FF, Q4GB10_DTYPE_NVFP4);

    /* Skewed routing so experts exercise cnt = 0, <64, 65..127, 128, and >128 (split-N n_chunk=128) */
    std::vector<int32_t> selected((size_t)T * NS);
    std::vector<float>   router_w((size_t)T * NS);
    for (uint32_t t = 0; t < T; ++t) {
        float wsum = 0.0f;
        for (uint32_t s = 0; s < NS; ++s) {
            uint32_t e = (s < 4u) ? s : (4u + ((t * 3u + s) % (NE - 5u))); /* expert 15 stays empty (cnt=0) */
            selected[(size_t)t * NS + s] = (int32_t)e;
            float w = 0.05f + 0.1f * (float)((t + s) % 5u + 1u);
            router_w[(size_t)t * NS + s] = w;
            wsum += w;
        }
        for (uint32_t s = 0; s < NS; ++s) router_w[(size_t)t * NS + s] /= wsum;
    }

    /* Exact FP64 CPU reference using dequantized NVFP4 weights and exact FP32 activations */
    std::vector<float> ref_out((size_t)T * E, 0.0f);
    std::vector<double> mid_ref(FF);
    for (uint32_t t = 0; t < T; ++t) {
        const float* xt = x_h.data() + (size_t)t * E;
        for (uint32_t s = 0; s < NS; ++s) {
            const uint32_t e = (uint32_t)selected[(size_t)t * NS + s];
            const double rw = (double)router_w[(size_t)t * NS + s];
            const float* gwf = wg.dequant_f32.data() + (size_t)e * FF * E;
            const float* uwf = wu.dequant_f32.data() + (size_t)e * FF * E;
            const float* dwf = wd.dequant_f32.data() + (size_t)e * E * FF;
            for (uint32_t r = 0; r < FF; ++r) {
                double gv = 0.0, uv = 0.0;
                const float* gr = gwf + (size_t)r * E;
                const float* ur = uwf + (size_t)r * E;
                for (uint32_t k = 0; k < E; ++k) {
                    gv += (double)gr[k] * (double)xt[k];
                    uv += (double)ur[k] * (double)xt[k];
                }
                mid_ref[r] = (gv / (1.0 + exp(-gv))) * uv;
            }
            for (uint32_t r = 0; r < E; ++r) {
                double dv = 0.0;
                const float* dr = dwf + (size_t)r * FF;
                for (uint32_t k = 0; k < FF; ++k) dv += (double)dr[k] * mid_ref[k];
                ref_out[(size_t)t * E + r] += (float)(rw * dv);
            }
        }
    }

    /* Upload to GPU */
    float *d_x = nullptr, *d_rw = nullptr, *d_x_sc = nullptr, *d_mid = nullptr, *d_part = nullptr;
    uint8_t *d_x_fp8 = nullptr, *d_xq = nullptr, *d_xsf = nullptr;
    float *d_xgsc = nullptr;
    int32_t *d_sel = nullptr, *d_lists = nullptr, *d_counts = nullptr;
    uint32_t *d_exp_meta = nullptr, *d_exp_off = nullptr;
    uint8_t *d_gd = nullptr, *d_gb = nullptr, *d_ud = nullptr, *d_ub = nullptr, *d_dd = nullptr, *d_db = nullptr;
    float *d_gs = nullptr, *d_us = nullptr, *d_ds = nullptr;

    auto dev_upload = [](auto** dst, const auto& vec) {
        size_t bytes = vec.size() * sizeof(vec[0]);
        assert(cudaMalloc(dst, bytes) == cudaSuccess);
        assert(cudaMemcpy(*dst, vec.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    };
    dev_upload(&d_x, x_h);
    dev_upload(&d_rw, router_w);
    dev_upload(&d_sel, selected);
    dev_upload(&d_gd, wg.data); dev_upload(&d_gb, wg.block_scales); dev_upload(&d_gs, wg.scales);
    dev_upload(&d_ud, wu.data); dev_upload(&d_ub, wu.block_scales); dev_upload(&d_us, wu.scales);
    dev_upload(&d_dd, wd.data); dev_upload(&d_db, wd.block_scales); dev_upload(&d_ds, wd.scales);

    assert(cudaMalloc(&d_x_fp8, (size_t)T * E) == cudaSuccess);
    assert(cudaMalloc(&d_x_sc,  (size_t)T * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_xq,    (size_t)T * (E >> 1)) == cudaSuccess);
    assert(cudaMalloc(&d_xsf,   (size_t)T * (E >> 4)) == cudaSuccess);
    assert(cudaMalloc(&d_xgsc,  (size_t)T * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_mid,   (size_t)T * NS * FF * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_part,  (size_t)T * NS * E * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_lists, (size_t)NE * T * sizeof(int32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_counts,(size_t)NE * sizeof(int32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_exp_meta, 2048u * sizeof(uint32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_exp_off,  NE * sizeof(uint32_t)) == cudaSuccess);

    const uint64_t g_eds = wg.data.size() / NE;
    const uint64_t g_ess = wg.block_scales.size() / NE;
    const uint64_t d_eds = wd.data.size() / NE;
    const uint64_t d_ess = wd.block_scales.size() / NE;

    auto decode_atomic_part = [&](std::vector<float>& out) {
        std::vector<uint64_t> raw((size_t)(E / 128u) * T * 64u);
        assert(cudaMemcpy(raw.data(), d_part, raw.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        out.assign((size_t)T * E, 0.0f);
        const uint32_t bias = NS * 0x10000000u;
        const float inv_fix = 1.0f / 65536.0f;
        for (uint32_t sl = 0; sl < E / 128u; ++sl) {
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t c2 = 0; c2 < 64u; ++c2) {
                    const uint64_t v = raw[((size_t)sl * T + t) * 64u + c2];
                    const int32_t lo = (int32_t)((uint32_t)(v & 0xFFFFFFFFull) - bias);
                    const int32_t hi = (int32_t)((uint32_t)(v >> 32) - bias);
                    out[(size_t)t * E + sl * 128u + c2 * 2u + 0u] = (float)lo * inv_fix;
                    out[(size_t)t * E + sl * 128u + c2 * 2u + 1u] = (float)hi * inv_fix;
                }
            }
        }
    };

    /* Case A: W4A8 ATOMIC_REDUCE=true + split-N n_chunk=128 + slice_group=4 */
    qwen4::launch_moe_build_lists(d_lists, d_counts, d_sel, T * NS, NE, T, 0, d_exp_meta, d_exp_off, 128u);
    bool part_reduced = false;
    assert(qwen4::launch_moe_prefill_w4a8_fp8_tc(
        d_x_fp8, d_x_sc, d_mid, d_part, d_x, d_lists, d_counts,
        d_gd, d_gb, d_gs, d_ud, d_ub, d_us, d_dd, d_db, d_ds,
        T, NE, NS, FF, E, E, FF, T, g_eds, g_ess, d_eds, d_ess, 0, false,
        d_rw, &part_reduced, d_exp_meta, d_exp_off, 128u));
    assert(part_reduced);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> got_w4a8_atomic;
    decode_atomic_part(got_w4a8_atomic);
    const float cos_w4a8_atomic = cosine_sim(got_w4a8_atomic, ref_out);
    const float err_w4a8_atomic = max_abs_diff(got_w4a8_atomic, ref_out);

    /* Case B: W4A8 ATOMIC_REDUCE=false (FP16 per-pair output) */
    qwen4::launch_moe_build_lists(d_lists, d_counts, d_sel, T * NS, NE, T, 0, d_exp_meta, d_exp_off, 0u);
    assert(qwen4::launch_moe_prefill_w4a8_fp8_tc(
        d_x_fp8, d_x_sc, d_mid, d_part, d_x, d_lists, d_counts,
        d_gd, d_gb, d_gs, d_ud, d_ub, d_us, d_dd, d_db, d_ds,
        T, NE, NS, FF, E, E, FF, T, g_eds, g_ess, d_eds, d_ess, 0, true,
        nullptr, nullptr, d_exp_meta, nullptr, 0u));
    assert(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<__half> part_f16((size_t)T * NS * E);
    assert(cudaMemcpy(part_f16.data(), d_part, part_f16.size() * sizeof(__half), cudaMemcpyDeviceToHost) == cudaSuccess);
    std::vector<float> got_w4a8_pair((size_t)T * E, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < NS; ++s) {
            const float rw = router_w[(size_t)t * NS + s];
            const __half* pr = part_f16.data() + ((size_t)t * NS + s) * E;
            for (uint32_t r = 0; r < E; ++r) got_w4a8_pair[(size_t)t * E + r] += rw * __half2float(pr[r]);
        }
    }
    const float cos_w4a8_pair = cosine_sim(got_w4a8_pair, ref_out);

    /* Case C: Compare against W4A4 (launch_moe_prefill_nvfp4_tc) on exact same inputs */
    qwen4::launch_moe_build_lists(d_lists, d_counts, d_sel, T * NS, NE, T, 0, d_exp_meta, d_exp_off, 128u);
    bool w4a4_reduced = false;
    assert(qwen4::launch_moe_prefill_nvfp4_tc(
        d_xq, d_xsf, d_xgsc, d_mid, d_part, d_x, d_lists, d_counts,
        d_gd, d_gb, d_gs, d_ud, d_ub, d_us, d_dd, d_db, d_ds,
        T, NE, NS, FF, E, E, FF, T, g_eds, g_ess, d_eds, d_ess, 0, false,
        d_rw, &w4a4_reduced, d_exp_meta, d_exp_off, 128u));
    assert(w4a4_reduced);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> got_w4a4;
    decode_atomic_part(got_w4a4);
    const float cos_w4a4 = cosine_sim(got_w4a4, ref_out);
    const float err_w4a4 = max_abs_diff(got_w4a4, ref_out);

    printf("  W4A8 atomic (slice_group=2, n_chunk=128): cos=%.6f max_err=%.4e\n", cos_w4a8_atomic, err_w4a8_atomic);
    printf("  W4A8 non-atomic (FP16 pair):              cos=%.6f\n", cos_w4a8_pair);
    printf("  W4A4 atomic (baseline compare):           cos=%.6f max_err=%.4e\n", cos_w4a4, err_w4a4);

    cudaFree(d_x); cudaFree(d_rw); cudaFree(d_sel);
    cudaFree(d_gd); cudaFree(d_gb); cudaFree(d_gs);
    cudaFree(d_ud); cudaFree(d_ub); cudaFree(d_us);
    cudaFree(d_dd); cudaFree(d_db); cudaFree(d_ds);
    cudaFree(d_x_fp8); cudaFree(d_x_sc); cudaFree(d_xq); cudaFree(d_xsf); cudaFree(d_xgsc);
    cudaFree(d_mid); cudaFree(d_part); cudaFree(d_lists); cudaFree(d_counts);
    cudaFree(d_exp_meta); cudaFree(d_exp_off);

    const float w4a8_err = 1.0f - cos_w4a8_atomic;
    const float w4a4_err = 1.0f - cos_w4a4;
    if (cos_w4a8_atomic < 0.998f || cos_w4a8_pair < 0.998f ||
        fabsf(cos_w4a8_atomic - cos_w4a8_pair) > 1e-4f || w4a8_err > 0.25f * w4a4_err) {
        fprintf(stderr, "FAIL: Test 15 W4A8 MoE prefill parity failed (cos_atomic=%.6f cos_pair=%.6f vs w4a4=%.6f)!\n",
                cos_w4a8_atomic, cos_w4a8_pair, cos_w4a4);
        return false;
    }
    return true;
}

static bool test_w4a16_bf16_moe_prefill_parity() {
    printf("\n[Test 16] SM121 W4A16 BF16 Routed MoE Prefill (HMMA.16816.BF16 + exact unpack + mid_bf16 + atomic u64)...\n");
    const uint32_t T  = 260u;
    const uint32_t NE = 16u;
    const uint32_t NS = 8u;
    const uint32_t E  = 2048u;
    const uint32_t FF = 512u;

    std::mt19937 rng(20261208u);
    auto fill_rand = [&](std::vector<float>& v, float scale) {
        std::normal_distribution<float> nd(0.0f, scale);
        for (float& x : v) x = nd(rng);
    };

    std::vector<float> x_h((size_t)T * E);
    fill_rand(x_h, 0.8f);

    std::vector<float> g_raw((size_t)NE * FF * E), u_raw((size_t)NE * FF * E), d_raw((size_t)NE * E * FF);
    fill_rand(g_raw, 0.04f);
    fill_rand(u_raw, 0.04f);
    fill_rand(d_raw, 0.04f);

    HostMatrix wg = make_experts_3d(g_raw, NE, FF, E, Q4GB10_DTYPE_NVFP4);
    HostMatrix wu = make_experts_3d(u_raw, NE, FF, E, Q4GB10_DTYPE_NVFP4);
    HostMatrix wd = make_experts_3d(d_raw, NE, E, FF, Q4GB10_DTYPE_NVFP4);

    /* Skewed routing: cnt = 0, <64, 65..127, 128, >128 (split-N n_chunk=128) */
    std::vector<int32_t> selected((size_t)T * NS);
    std::vector<float>   router_w((size_t)T * NS);
    for (uint32_t t = 0; t < T; ++t) {
        float wsum = 0.0f;
        for (uint32_t s = 0; s < NS; ++s) {
            uint32_t e = (s < 4u) ? s : (4u + ((t * 3u + s) % (NE - 5u)));
            selected[(size_t)t * NS + s] = (int32_t)e;
            float w = 0.05f + 0.1f * (float)((t + s) % 5u + 1u);
            router_w[(size_t)t * NS + s] = w;
            wsum += w;
        }
        for (uint32_t s = 0; s < NS; ++s) router_w[(size_t)t * NS + s] /= wsum;
    }

    std::vector<float> ref_out((size_t)T * E, 0.0f);
    std::vector<double> mid_ref(FF);
    for (uint32_t t = 0; t < T; ++t) {
        const float* xt = x_h.data() + (size_t)t * E;
        for (uint32_t s = 0; s < NS; ++s) {
            const uint32_t e = (uint32_t)selected[(size_t)t * NS + s];
            const double rw = (double)router_w[(size_t)t * NS + s];
            const float* gwf = wg.dequant_f32.data() + (size_t)e * FF * E;
            const float* uwf = wu.dequant_f32.data() + (size_t)e * FF * E;
            const float* dwf = wd.dequant_f32.data() + (size_t)e * E * FF;
            for (uint32_t r = 0; r < FF; ++r) {
                double gv = 0.0, uv = 0.0;
                const float* gr = gwf + (size_t)r * E;
                const float* ur = uwf + (size_t)r * E;
                for (uint32_t k = 0; k < E; ++k) {
                    gv += (double)gr[k] * (double)xt[k];
                    uv += (double)ur[k] * (double)xt[k];
                }
                mid_ref[r] = (gv / (1.0 + exp(-gv))) * uv;
            }
            for (uint32_t r = 0; r < E; ++r) {
                double dv = 0.0;
                const float* dr = dwf + (size_t)r * FF;
                for (uint32_t k = 0; k < FF; ++k) dv += (double)dr[k] * mid_ref[k];
                ref_out[(size_t)t * E + r] += (float)(rw * dv);
            }
        }
    }

    float *d_x = nullptr, *d_rw = nullptr, *d_mid = nullptr, *d_part = nullptr;
    __nv_bfloat16 *d_x_bf16 = nullptr;
    int32_t *d_sel = nullptr, *d_lists = nullptr, *d_counts = nullptr;
    uint32_t *d_exp_meta = nullptr, *d_exp_off = nullptr;
    uint8_t *d_gd = nullptr, *d_gb = nullptr, *d_ud = nullptr, *d_ub = nullptr, *d_dd = nullptr, *d_db = nullptr;
    float *d_gs = nullptr, *d_us = nullptr, *d_ds = nullptr;

    auto dev_upload = [](auto** dst, const auto& vec) {
        size_t bytes = vec.size() * sizeof(vec[0]);
        assert(cudaMalloc(dst, bytes) == cudaSuccess);
        assert(cudaMemcpy(*dst, vec.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    };
    dev_upload(&d_x, x_h);
    dev_upload(&d_rw, router_w);
    dev_upload(&d_sel, selected);
    dev_upload(&d_gd, wg.data); dev_upload(&d_gb, wg.block_scales); dev_upload(&d_gs, wg.scales);
    dev_upload(&d_ud, wu.data); dev_upload(&d_ub, wu.block_scales); dev_upload(&d_us, wu.scales);
    dev_upload(&d_dd, wd.data); dev_upload(&d_db, wd.block_scales); dev_upload(&d_ds, wd.scales);

    assert(cudaMalloc(&d_x_bf16, (size_t)T * E * sizeof(__nv_bfloat16)) == cudaSuccess);
    assert(cudaMalloc(&d_mid,    (size_t)T * NS * FF * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_part,   (size_t)T * NS * E * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_lists,  (size_t)NE * T * sizeof(int32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_counts, (size_t)NE * sizeof(int32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_exp_meta, 2048u * sizeof(uint32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_exp_off,  NE * sizeof(uint32_t)) == cudaSuccess);

    const uint64_t g_eds = wg.data.size() / NE;
    const uint64_t g_ess = wg.block_scales.size() / NE;
    const uint64_t d_eds = wd.data.size() / NE;
    const uint64_t d_ess = wd.block_scales.size() / NE;

    auto decode_atomic_part = [&](std::vector<float>& out) {
        std::vector<uint64_t> raw((size_t)(E / 128u) * T * 64u);
        assert(cudaMemcpy(raw.data(), d_part, raw.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        out.assign((size_t)T * E, 0.0f);
        const uint32_t bias = NS * 0x10000000u;
        const float inv_fix = 1.0f / 65536.0f;
        for (uint32_t sl = 0; sl < E / 128u; ++sl) {
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t c2 = 0; c2 < 64u; ++c2) {
                    const uint64_t v = raw[((size_t)sl * T + t) * 64u + c2];
                    const int32_t lo = (int32_t)((uint32_t)(v & 0xFFFFFFFFull) - bias);
                    const int32_t hi = (int32_t)((uint32_t)(v >> 32) - bias);
                    out[(size_t)t * E + sl * 128u + c2 * 2u + 0u] = (float)lo * inv_fix;
                    out[(size_t)t * E + sl * 128u + c2 * 2u + 1u] = (float)hi * inv_fix;
                }
            }
        }
    };

    /* Case A: W4A16 BF16 ATOMIC_REDUCE=true + split-N n_chunk=128 + exp_off + x_bf16_ready=false */
    qwen4::launch_moe_build_lists(d_lists, d_counts, d_sel, T * NS, NE, T, 0, d_exp_meta, d_exp_off, 128u);
    bool part_reduced = false;
    assert(qwen4::launch_moe_prefill_w4a16_bf16_tc(
        d_x_bf16, d_mid, d_part, d_x, d_lists, d_counts,
        d_gd, d_gb, d_gs, d_ud, d_ub, d_us, d_dd, d_db, d_ds,
        T, NE, NS, FF, E, E, FF, T, g_eds, g_ess, d_eds, d_ess, 0, false,
        d_rw, &part_reduced, d_exp_meta, d_exp_off, 128u));
    assert(part_reduced);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> got_atomic;
    decode_atomic_part(got_atomic);
    const float cos_atomic = cosine_sim(got_atomic, ref_out);
    const float err_atomic = max_abs_diff(got_atomic, ref_out);

    /* Case B: W4A16 BF16 ATOMIC_REDUCE=false (FP16 pair output) + x_bf16_ready=true */
    qwen4::launch_moe_build_lists(d_lists, d_counts, d_sel, T * NS, NE, T, 0, d_exp_meta, d_exp_off, 0u);
    assert(qwen4::launch_moe_prefill_w4a16_bf16_tc(
        d_x_bf16, d_mid, d_part, d_x, d_lists, d_counts,
        d_gd, d_gb, d_gs, d_ud, d_ub, d_us, d_dd, d_db, d_ds,
        T, NE, NS, FF, E, E, FF, T, g_eds, g_ess, d_eds, d_ess, 0, true,
        nullptr, nullptr, d_exp_meta, nullptr, 0u));
    assert(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<__half> part_f16((size_t)T * NS * E);
    assert(cudaMemcpy(part_f16.data(), d_part, part_f16.size() * sizeof(__half), cudaMemcpyDeviceToHost) == cudaSuccess);
    std::vector<float> got_pair((size_t)T * E, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < NS; ++s) {
            const float rw = router_w[(size_t)t * NS + s];
            const __half* pr = part_f16.data() + ((size_t)t * NS + s) * E;
            for (uint32_t r = 0; r < E; ++r) got_pair[(size_t)t * E + r] += rw * __half2float(pr[r]);
        }
    }
    const float cos_pair = cosine_sim(got_pair, ref_out);
    const float err_pair = max_abs_diff(got_pair, ref_out);

    printf("  W4A16 BF16 atomic (n_chunk=128, exp_off): cos=%.7f max_err=%.4e\n", cos_atomic, err_atomic);
    printf("  W4A16 BF16 non-atomic (FP16 pair):        cos=%.7f max_err=%.4e\n", cos_pair, err_pair);

    cudaFree(d_x); cudaFree(d_rw); cudaFree(d_sel);
    cudaFree(d_gd); cudaFree(d_gb); cudaFree(d_gs);
    cudaFree(d_ud); cudaFree(d_ub); cudaFree(d_us);
    cudaFree(d_dd); cudaFree(d_db); cudaFree(d_ds);
    cudaFree(d_x_bf16); cudaFree(d_mid); cudaFree(d_part);
    cudaFree(d_lists); cudaFree(d_counts);
    cudaFree(d_exp_meta); cudaFree(d_exp_off);

    if (cos_atomic < 0.99999f || cos_pair < 0.99999f) {
        fprintf(stderr, "FAIL: Test 16 W4A16 BF16 MoE prefill parity failed (cos_atomic=%.7f cos_pair=%.7f)!\n",
                cos_atomic, cos_pair);
        return false;
    }
    return true;
}

int main() {
    printf("=== Qwen4-35B-A3B GB10 Engine Parity Suite ===\n");
    if (!test_linear_kernels()) return 1;
    if (!test_full_bf16_forward_and_graph()) return 1;
    if (!test_q4gb10_file_recipe_b_and_flags()) return 1;
    if (!test_mtp_parity_and_rollback()) return 1;
    if (!test_external_ple_shards_and_cli()) return 1;
    if (!test_batched_multisession_parity()) return 1;
    if (!test_p0_bf16_residual_and_hygiene()) return 1;
    if (!test_batched_mtp1_lossless_parity()) return 1;
    if (!test_ragged_parallel_prefill_parity()) return 1;
    if (!test_kv_nvfp4_parity()) return 1;
    if (!test_paged_kv_nvfp4_parity()) return 1;
    if (!test_svec_activation_steering_parity()) return 1;
    if (!test_chained_dflash2_parity()) return 1;
    if (!test_ple_disk_demand_paged_parity()) return 1;
    if (!test_w4a8_moe_prefill_parity()) return 1;
    if (!test_w4a16_bf16_moe_prefill_parity()) return 1;
    printf("=== ALL PARITY TESTS PASSED ===\n");
    return 0;
}
