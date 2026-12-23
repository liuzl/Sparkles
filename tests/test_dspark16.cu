/*
 * Standalone unit, reference-parity, CUDA-Graph latency, determinism, and memcheck test
 * for the clean-room MIT Q4-DSpark-16 drafter (src/models/qwen4/dspark16.{h,cu}).
 *
 * Zero hardcoded local paths: pass paths via CLI flags:
 *   --model-dir <dir>        Directory containing config.json & model.safetensors (required)
 *   --embed-shard <path>     Optional safetensors file containing model.language_model.embed_tokens.weight
 *   --golden <path>          Optional binary fixture produced by reference BF16 forward pass
 *   --eval-taps <path>       Optional Q4DFTAPS live-target tap dump to measure real acc[0..14] & a/r
 *   --iters <N>              Benchmark iterations (default 200; use e.g. 5 for memcheck)
 *   --skip-bf16              Skip BF16 reference parity mode (default: run when --golden/--eval-taps provided)
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>

#include "dspark16.h"

using namespace qwen4;

static void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}

static bool load_embed_from_safetensors(
    const char* path, uint32_t vocab_size, uint32_t hidden,
    std::vector<__nv_bfloat16>& h_embed)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    uint64_t hlen = 0;
    if (pread(fd, &hlen, 8, 0) != 8 || hlen == 0 || hlen > (64ull << 20)) { close(fd); return false; }
    std::string hdr(hlen, '\0');
    if (pread(fd, &hdr[0], hlen, 8) != (ssize_t)hlen) { close(fd); return false; }

    const char* keys[2] = { "\"model.language_model.embed_tokens.weight\"", "\"embed_tokens.weight\"" };
    size_t pos = std::string::npos;
    for (int k = 0; k < 2; ++k) {
        pos = hdr.find(keys[k]);
        if (pos != std::string::npos) break;
    }
    if (pos == std::string::npos) { close(fd); return false; }
    size_t off_key = hdr.find("\"data_offsets\"", pos);
    if (off_key == std::string::npos) { close(fd); return false; }
    size_t lb = hdr.find('[', off_key);
    if (lb == std::string::npos) { close(fd); return false; }
    char* ep = nullptr;
    const uint64_t off0 = strtoull(hdr.c_str() + lb + 1, &ep, 10);
    while (ep && *ep && (*ep == ' ' || *ep == ',')) ++ep;
    const uint64_t off1 = strtoull(ep, nullptr, 10);
    const size_t expected = (size_t)vocab_size * hidden * sizeof(__nv_bfloat16);
    if (off1 - off0 != expected) {
        fprintf(stderr, "embed size mismatch: %llu vs %zu\n", (unsigned long long)(off1 - off0), expected);
        close(fd);
        return false;
    }

    h_embed.resize((size_t)vocab_size * hidden);
    uint8_t* dst = (uint8_t*)h_embed.data();
    size_t done = 0;
    const uint64_t base = 8ull + hlen + off0;
    while (done < expected) {
        ssize_t r = pread(fd, dst + done, expected - done, (off_t)(base + done));
        if (r <= 0) { close(fd); return false; }
        done += (size_t)r;
    }
    close(fd);
    return true;
}

static float cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return (float)(dot / (sqrt(na) * sqrt(nb) + 1e-12));
}

struct GoldenPass {
    std::vector<float>   h_ctx;
    std::vector<float>   pred_h;
    std::vector<int32_t> topk_ids;
    std::vector<float>   topk_vals;
    std::vector<int32_t> dt_no;
    std::vector<float>   sp_no;
    std::vector<float>   sc_no;
    std::vector<int32_t> dt_en;
    std::vector<float>   sp_en;
    std::vector<float>   sc_en;
};

struct GoldenFixture {
    uint32_t prefix_len = 0;
    uint32_t B          = 0;
    uint32_t E          = 0;
    uint32_t top_k      = 0;
    int32_t  anchor     = 0;
    bool     has_q4_ref = false;
    std::vector<int32_t>  hist_tokens;
    std::vector<uint16_t> taps_bf16;
    std::vector<uint16_t> hc4_bf16;
    GoldenPass bf16;
    GoldenPass q4;
};

static bool read_golden_pass(FILE* fp, uint32_t prefix_len, uint32_t gamma, uint32_t E, uint32_t top_k, GoldenPass& p) {
    p.h_ctx.resize((size_t)prefix_len * E);
    p.pred_h.resize((size_t)gamma * E);
    p.topk_ids.resize((size_t)gamma * top_k);
    p.topk_vals.resize((size_t)gamma * top_k);
    p.dt_no.resize(gamma);
    p.sp_no.resize(gamma);
    p.sc_no.resize((size_t)gamma * top_k);
    p.dt_en.resize(gamma);
    p.sp_en.resize(gamma);
    p.sc_en.resize((size_t)gamma * top_k);
    bool ok = true;
    ok = ok && fread(p.h_ctx.data(),     sizeof(float),   p.h_ctx.size(),     fp) == p.h_ctx.size();
    ok = ok && fread(p.pred_h.data(),    sizeof(float),   p.pred_h.size(),    fp) == p.pred_h.size();
    ok = ok && fread(p.topk_ids.data(),  sizeof(int32_t), p.topk_ids.size(),  fp) == p.topk_ids.size();
    ok = ok && fread(p.topk_vals.data(), sizeof(float),   p.topk_vals.size(), fp) == p.topk_vals.size();
    ok = ok && fread(p.dt_no.data(),     sizeof(int32_t), p.dt_no.size(),     fp) == p.dt_no.size();
    ok = ok && fread(p.sp_no.data(),     sizeof(float),   p.sp_no.size(),     fp) == p.sp_no.size();
    ok = ok && fread(p.sc_no.data(),     sizeof(float),   p.sc_no.size(),     fp) == p.sc_no.size();
    ok = ok && fread(p.dt_en.data(),     sizeof(int32_t), p.dt_en.size(),     fp) == p.dt_en.size();
    ok = ok && fread(p.sp_en.data(),     sizeof(float),   p.sp_en.size(),     fp) == p.sp_en.size();
    ok = ok && fread(p.sc_en.data(),     sizeof(float),   p.sc_en.size(),     fp) == p.sc_en.size();
    return ok;
}

static bool load_golden(const char* path, GoldenFixture& g) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return false;
    uint32_t hdr_u[5] = {};
    int32_t anchor = 0;
    if (fread(hdr_u, sizeof(uint32_t), 5, fp) != 5 || fread(&anchor, sizeof(int32_t), 1, fp) != 1) {
        fclose(fp);
        return false;
    }
    if (hdr_u[0] != 0x44533136u && hdr_u[0] != 0x44533137u) {
        fprintf(stderr, "golden bad magic: 0x%08x\n", hdr_u[0]);
        fclose(fp);
        return false;
    }
    g.prefix_len = hdr_u[1];
    g.B          = hdr_u[2];
    g.E          = hdr_u[3];
    g.top_k      = hdr_u[4];
    g.anchor     = anchor;
    g.has_q4_ref = (hdr_u[0] == 0x44533137u);
    const uint32_t gamma = g.B - 1u;

    g.hist_tokens.resize(g.prefix_len);
    g.taps_bf16.resize((size_t)g.prefix_len * 5u * g.E);
    g.hc4_bf16.resize((size_t)g.prefix_len * 4u * g.E);

    bool ok = true;
    ok = ok && fread(g.hist_tokens.data(), sizeof(int32_t),  g.hist_tokens.size(), fp) == g.hist_tokens.size();
    ok = ok && fread(g.taps_bf16.data(),   sizeof(uint16_t), g.taps_bf16.size(),   fp) == g.taps_bf16.size();
    ok = ok && fread(g.hc4_bf16.data(),    sizeof(uint16_t), g.hc4_bf16.size(),    fp) == g.hc4_bf16.size();
    ok = ok && read_golden_pass(fp, g.prefix_len, gamma, g.E, g.top_k, g.bf16);
    if (g.has_q4_ref) {
        ok = ok && read_golden_pass(fp, g.prefix_len, gamma, g.E, g.top_k, g.q4);
    }
    fclose(fp);
    return ok;
}

static bool run_parity_check(
    const char* label,
    DSpark16Model* model,
    const GoldenFixture& g,
    const GoldenPass& ref,
    float min_pred_h_cos,
    uint32_t min_top1_matches,
    cudaStream_t stream)
{
    const uint32_t gamma = g.B - 1u;
    const size_t taps_bytes = g.taps_bf16.size() * sizeof(uint16_t);
    const size_t hc4_bytes  = g.hc4_bf16.size() * sizeof(uint16_t);
    const size_t tok_bytes  = g.hist_tokens.size() * sizeof(int32_t);

    __nv_bfloat16* d_taps = nullptr;
    __nv_bfloat16* d_hc4  = nullptr;
    int32_t*       d_toks = nullptr;
    check_cuda(cudaMalloc(&d_taps, taps_bytes), "malloc d_taps");
    check_cuda(cudaMalloc(&d_hc4,  hc4_bytes),  "malloc d_hc4");
    check_cuda(cudaMalloc(&d_toks, tok_bytes),  "malloc d_toks");
    check_cuda(cudaMemcpyAsync(d_taps, g.taps_bf16.data(), taps_bytes, cudaMemcpyHostToDevice, stream), "h2d taps");
    check_cuda(cudaMemcpyAsync(d_hc4,  g.hc4_bf16.data(),  hc4_bytes,  cudaMemcpyHostToDevice, stream), "h2d hc4");
    check_cuda(cudaMemcpyAsync(d_toks, g.hist_tokens.data(), tok_bytes, cudaMemcpyHostToDevice, stream), "h2d toks");

    dspark16_set_hc4_enabled(model, true);
    dspark16_reset(model, stream);
    if (!dspark16_commit_taps(model, d_taps, d_hc4, d_toks, g.prefix_len, 0, stream)) {
        fprintf(stderr, "[%s] FAIL: dspark16_commit_taps failed\n", label);
        dspark16_set_hc4_enabled(model, false);
        cudaFree(d_taps); cudaFree(d_hc4); cudaFree(d_toks);
        return false;
    }

    /* 1. Run with WideEngram-56 OFF */
    dspark16_set_engram_enabled(model, false, stream);
    if (!dspark16_draft_block(model, g.anchor, g.prefix_len, stream)) {
        fprintf(stderr, "[%s] FAIL: dspark16_draft_block (no engram) failed\n", label);
        cudaFree(d_taps); cudaFree(d_hc4); cudaFree(d_toks);
        return false;
    }
    DSpark16DeviceParams p_no{};
    dspark16_read_params(model, &p_no, stream);

    /* 2. Run with WideEngram-56 ON */
    dspark16_set_engram_enabled(model, true, stream);
    if (!dspark16_draft_block(model, g.anchor, g.prefix_len, stream)) {
        fprintf(stderr, "[%s] FAIL: dspark16_draft_block (engram) failed\n", label);
        cudaFree(d_taps); cudaFree(d_hc4); cudaFree(d_toks);
        return false;
    }
    DSpark16DeviceParams p_en{};
    dspark16_read_params(model, &p_en, stream);

    std::vector<__nv_bfloat16> h_pred_bf16((size_t)gamma * g.E);
    dspark16_copy_pred_h_to_host(model, h_pred_bf16.data(), stream);
    std::vector<float> h_pred_f32(h_pred_bf16.size());
    for (size_t i = 0; i < h_pred_bf16.size(); ++i) {
        h_pred_f32[i] = __bfloat162float(h_pred_bf16[i]);
    }
    const float pred_cos = cosine_sim(h_pred_f32.data(), ref.pred_h.data(), h_pred_f32.size());

    std::vector<int32_t> h_u_ids((size_t)gamma * g.top_k);
    std::vector<float>   h_u_vals((size_t)gamma * g.top_k);
    dspark16_copy_unary_topk_to_host(model, h_u_ids.data(), h_u_vals.data(), stream);

    uint32_t top1_no = 0u, top1_en = 0u, unary_top1 = 0u;
    float max_engram_delta = 0.0f;
    float max_sc_err_en = 0.0f;
    std::vector<float> sc_en_gpu((size_t)gamma * g.top_k);
    for (uint32_t s = 0u; s < gamma; ++s) {
        if (p_no.draft_tokens[s] == ref.dt_no[s]) ++top1_no;
        if (p_en.draft_tokens[s] == ref.dt_en[s]) ++top1_en;
        if (h_u_ids[(size_t)s * g.top_k] == ref.topk_ids[(size_t)s * g.top_k]) ++unary_top1;
        for (uint32_t c = 0u; c < g.top_k; ++c) {
            const float v_no = p_no.topk_scores[(size_t)s * DSPARK16_MAX_TOPK + c];
            const float v_en = p_en.topk_scores[(size_t)s * DSPARK16_MAX_TOPK + c];
            max_engram_delta = fmaxf(max_engram_delta, fabsf(v_en - v_no));
            sc_en_gpu[(size_t)s * g.top_k + c] = v_en;
            max_sc_err_en = fmaxf(max_sc_err_en, fabsf(v_en - ref.sc_en[(size_t)s * g.top_k + c]));
        }
    }
    const float score_cos = cosine_sim(sc_en_gpu.data(), ref.sc_en.data(), sc_en_gpu.size());

    printf("[%s PARITY] pred_h_cos=%.6f score_cos=%.6f unary_top1=%u/%u draft_top1(no_engram)=%u/%u draft_top1(engram)=%u/%u max_engram_delta=%.4f max_sc_err=%.4f\n",
           label, pred_cos, score_cos, unary_top1, gamma, top1_no, gamma, top1_en, gamma, max_engram_delta, max_sc_err_en);
    printf("[%s slot pred_h cos]:", label);
    for (uint32_t s = 0u; s < gamma; ++s) {
        const float sc = cosine_sim(h_pred_f32.data() + (size_t)s * g.E, ref.pred_h.data() + (size_t)s * g.E, g.E);
        printf(" %.4f", sc);
    }
    printf("\n");

    dspark16_set_hc4_enabled(model, false);
    cudaFree(d_taps);
    cudaFree(d_hc4);
    cudaFree(d_toks);

    if (pred_cos < min_pred_h_cos || top1_en < min_top1_matches || max_engram_delta < 1e-4f) {
        fprintf(stderr, "[%s] PARITY FAILED (cos=%.6f < %.4f or top1=%u < %u or engram_delta=%.6f)\n",
                label, pred_cos, min_pred_h_cos, top1_en, min_top1_matches, max_engram_delta);
        return false;
    }
    return true;
}

struct TapFileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t num_seqs;
    uint32_t num_taps;
    uint32_t hidden_size;
    uint64_t tokens_offset;
    uint64_t payload_offset;
};

struct TapSeqDesc {
    uint32_t seq_len;
    uint32_t pad;
    uint64_t tok_start;
};

struct LiveTapDataset {
    uint32_t num_seqs    = 0u;
    uint32_t num_taps    = 0u;
    uint32_t hidden_size = 0u;
    std::vector<TapSeqDesc>    descs;
    std::vector<int32_t>       tokens;
    std::vector<__nv_bfloat16> taps;
};

static bool load_live_taps(const char* path, LiveTapDataset& ds) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return false;
    TapFileHeader hdr{};
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || memcmp(hdr.magic, "Q4DFTAPS", 8) != 0 || hdr.version != 1u) {
        fclose(fp);
        return false;
    }
    ds.num_seqs    = hdr.num_seqs;
    ds.num_taps    = hdr.num_taps;
    ds.hidden_size = hdr.hidden_size;
    std::vector<uint32_t> tap_layers(hdr.num_taps);
    ds.descs.resize(hdr.num_seqs);
    if (fread(tap_layers.data(), sizeof(uint32_t), hdr.num_taps, fp) != hdr.num_taps ||
        fread(ds.descs.data(), sizeof(TapSeqDesc), hdr.num_seqs, fp) != hdr.num_seqs) {
        fclose(fp);
        return false;
    }
    uint64_t total_toks = 0ull;
    for (const auto& d : ds.descs) total_toks += d.seq_len;
    ds.tokens.resize((size_t)total_toks);
    ds.taps.resize((size_t)total_toks * hdr.num_taps * hdr.hidden_size);
    if (fseeko(fp, (off_t)hdr.tokens_offset, SEEK_SET) != 0 ||
        fread(ds.tokens.data(), sizeof(int32_t), ds.tokens.size(), fp) != ds.tokens.size() ||
        fseeko(fp, (off_t)hdr.payload_offset, SEEK_SET) != 0 ||
        fread(ds.taps.data(), sizeof(__nv_bfloat16), ds.taps.size(), fp) != ds.taps.size()) {
        fclose(fp);
        return false;
    }
    fclose(fp);
    return true;
}

static bool eval_live_taps(
    const char* label,
    DSpark16Model* model,
    const LiveTapDataset& ds,
    cudaStream_t stream,
    std::vector<float>* out_sample_pred_h,
    const std::vector<float>* ref_sample_pred_h)
{
    const DSpark16Config& cfg = dspark16_config(model);
    const uint32_t gamma  = cfg.num_draft();
    const uint32_t E      = cfg.hidden_size;
    const uint32_t stride = ds.num_taps * ds.hidden_size;
    if (ds.num_taps != cfg.num_taps() || ds.hidden_size != E) {
        fprintf(stderr, "[%s] tap dims mismatch (%u x %u vs %u x %u)\n",
                label, ds.num_taps, ds.hidden_size, cfg.num_taps(), E);
        return false;
    }

    uint32_t max_seq = 0u;
    for (const auto& d : ds.descs) max_seq = std::max(max_seq, d.seq_len);
    __nv_bfloat16* d_taps = nullptr;
    int32_t*       d_toks = nullptr;
    check_cuda(cudaMalloc(&d_taps, (size_t)max_seq * stride * sizeof(__nv_bfloat16)), "eval malloc d_taps");
    check_cuda(cudaMalloc(&d_toks, (size_t)max_seq * sizeof(int32_t)), "eval malloc d_toks");

    dspark16_set_engram_enabled(model, false, stream);
    dspark16_set_hc4_enabled(model, false);

    uint64_t total_rounds_15 = 0ull, total_toks_15 = 0ull;
    uint64_t total_rounds_ad = 0ull, total_toks_ad = 0ull;
    std::vector<uint64_t> slot_hits(gamma, 0ull);
    std::vector<uint64_t> slot_cnt(gamma, 0ull);
    std::vector<float>    sample_pred_h;

    for (uint32_t si = 0u; si < ds.num_seqs; ++si) {
        const uint32_t T = ds.descs[si].seq_len;
        const uint64_t t0 = ds.descs[si].tok_start;
        if (T < 64u) continue;
        const uint32_t plen = std::min(64u, T / 3u);

        check_cuda(cudaMemcpyAsync(d_taps, ds.taps.data() + t0 * stride,
                                   (size_t)T * stride * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "eval h2d taps");
        check_cuda(cudaMemcpyAsync(d_toks, ds.tokens.data() + t0,
                                   (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "eval h2d toks");

        /* Pass 1: exact fixed kd=15 greedy rollout */
        dspark16_reset(model, stream);
        if (!dspark16_commit_taps(model, d_taps, nullptr, d_toks, plen, 0, stream)) return false;
        uint32_t pos = plen;
        uint64_t s_rds = 0ull, s_toks = 0ull;
        std::vector<uint64_t> s_hits(gamma, 0ull), s_cnt(gamma, 0ull);
        while (pos + 1u < T) {
            const int32_t anchor = ds.tokens[t0 + pos - 1u];
            if (!dspark16_draft_block(model, anchor, (int64_t)pos, stream)) return false;
            DSpark16DeviceParams p{};
            if (!dspark16_read_params(model, &p, stream)) return false;
            if (si == 0u && s_rds == 0u && (out_sample_pred_h != nullptr || ref_sample_pred_h != nullptr)) {
                std::vector<__nv_bfloat16> hb((size_t)gamma * E);
                dspark16_copy_pred_h_to_host(model, hb.data(), stream);
                sample_pred_h.resize(hb.size());
                for (size_t i = 0; i < hb.size(); ++i) sample_pred_h[i] = __bfloat162float(hb[i]);
            }
            const uint32_t max_k = std::min(gamma, T - pos - 1u);
            uint32_t n_acc = 0u;
            for (uint32_t k = 0u; k < max_k; ++k) {
                ++s_cnt[k]; ++slot_cnt[k];
                if (p.draft_tokens[k] == ds.tokens[t0 + pos + k]) {
                    ++s_hits[k]; ++slot_hits[k];
                }
            }
            for (uint32_t k = 0u; k < max_k; ++k) {
                if (p.draft_tokens[k] == ds.tokens[t0 + pos + k]) ++n_acc;
                else break;
            }
            const uint32_t step = n_acc + 1u;
            if (!dspark16_commit_taps(model, d_taps + (size_t)pos * stride, nullptr, d_toks + pos, step, (int64_t)pos, stream)) return false;
            pos += step;
            ++s_rds; s_toks += step;
        }
        total_rounds_15 += s_rds;
        total_toks_15   += s_toks;

        /* Pass 2: adaptive recommended_kd rollout */
        dspark16_reset(model, stream);
        if (!dspark16_commit_taps(model, d_taps, nullptr, d_toks, plen, 0, stream)) return false;
        pos = plen;
        uint64_t a_rds = 0ull, a_toks = 0ull, a_kd_sum = 0ull;
        while (pos + 1u < T) {
            const int32_t anchor = ds.tokens[t0 + pos - 1u];
            if (!dspark16_draft_block(model, anchor, (int64_t)pos, stream)) return false;
            DSpark16DeviceParams p{};
            if (!dspark16_read_params(model, &p, stream)) return false;
            const uint32_t kd = std::min(std::max(1u, p.recommended_kd), std::min(gamma, T - pos - 1u));
            a_kd_sum += kd;
            uint32_t n_acc = 0u;
            for (uint32_t k = 0u; k < kd; ++k) {
                if (p.draft_tokens[k] == ds.tokens[t0 + pos + k]) ++n_acc;
                else break;
            }
            const uint32_t step = n_acc + 1u;
            if (!dspark16_commit_taps(model, d_taps + (size_t)pos * stride, nullptr, d_toks + pos, step, (int64_t)pos, stream)) return false;
            pos += step;
            ++a_rds; a_toks += step;
        }
        total_rounds_ad += a_rds;
        total_toks_ad   += a_toks;

        printf("[%s TAPS seq%u T=%u] kd15_ar=%.3f (%llu/%llu) adapt_ar=%.3f (avg_kd=%.2f) acc[0..4]=",
               label, si, T,
               (double)s_toks / std::max<uint64_t>(1ull, s_rds),
               (unsigned long long)s_toks, (unsigned long long)s_rds,
               (double)a_toks / std::max<uint64_t>(1ull, a_rds),
               (double)a_kd_sum / std::max<uint64_t>(1ull, a_rds));
        for (uint32_t k = 0u; k < std::min(5u, gamma); ++k) {
            printf("%.2f%s", (double)s_hits[k] / std::max<uint64_t>(1ull, s_cnt[k]), (k + 1u < 5u) ? "," : "\n");
        }
    }

    printf("[%s TAPS ALL] kd15_ar=%.3f adapt_ar=%.3f acc[0..14]=",
           label,
           (double)total_toks_15 / std::max<uint64_t>(1ull, total_rounds_15),
           (double)total_toks_ad / std::max<uint64_t>(1ull, total_rounds_ad));
    for (uint32_t k = 0u; k < gamma; ++k) {
        printf("%.2f%s", (double)slot_hits[k] / std::max<uint64_t>(1ull, slot_cnt[k]), (k + 1u < gamma) ? "," : "\n");
    }

    if (out_sample_pred_h) *out_sample_pred_h = sample_pred_h;
    bool ok = true;
    if (ref_sample_pred_h && !ref_sample_pred_h->empty() && sample_pred_h.size() == ref_sample_pred_h->size()) {
        const float cos_v = cosine_sim(sample_pred_h.data(), ref_sample_pred_h->data(), sample_pred_h.size());
        printf("[%s TAPS vs BF16] live pred_h_cos=%.6f\n", label, cos_v);
        if (cos_v < 0.995f) {
            fprintf(stderr, "[%s] FAIL: live pred_h_cos %.6f < 0.995!\n", label, cos_v);
            ok = false;
        }
    }

    cudaFree(d_taps);
    cudaFree(d_toks);
    return ok;
}

int main(int argc, char** argv) {
    const char* model_dir   = nullptr;
    const char* embed_shard = nullptr;
    const char* golden_path = nullptr;
    const char* taps_path   = nullptr;
    int bench_iters = 200;
    bool skip_bf16  = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (strcmp(argv[i], "--embed-shard") == 0 && i + 1 < argc) {
            embed_shard = argv[++i];
        } else if (strcmp(argv[i], "--golden") == 0 && i + 1 < argc) {
            golden_path = argv[++i];
        } else if (strcmp(argv[i], "--eval-taps") == 0 && i + 1 < argc) {
            taps_path = argv[++i];
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            bench_iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--skip-bf16") == 0) {
            skip_bf16 = true;
        }
    }
    if (!model_dir) {
        fprintf(stderr, "Usage: %s --model-dir <dir> [--embed-shard <safetensors>] [--golden <bin>] [--eval-taps <taps>] [--iters N] [--skip-bf16]\n", argv[0]);
        return 2;
    }

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "create stream");

    /* Prepare target embed_tokens [248320, 2048] BF16 */
    constexpr uint32_t kVocab  = 248320u;
    constexpr uint32_t kHidden = 2048u;
    std::vector<__nv_bfloat16> h_embed;
    if (embed_shard) {
        if (!load_embed_from_safetensors(embed_shard, kVocab, kHidden, h_embed)) {
            fprintf(stderr, "Failed to load embed_tokens from %s\n", embed_shard);
            return 1;
        }
        printf("Loaded real target embed_tokens from %s\n", embed_shard);
    } else {
        h_embed.resize((size_t)kVocab * kHidden);
        for (size_t i = 0; i < h_embed.size(); ++i) {
            const float v = (float)((int)(i * 2654435761u >> 24) - 128) * 0.001f;
            h_embed[i] = __float2bfloat16_rn(v);
        }
        printf("Generated synthetic target embed_tokens (%u x %u)\n", kVocab, kHidden);
    }

    void* d_embed = nullptr;
    const size_t emb_bytes = (size_t)kVocab * kHidden * sizeof(__nv_bfloat16);
    check_cuda(cudaMalloc(&d_embed, emb_bytes), "malloc d_embed");
    check_cuda(cudaMemcpyAsync(d_embed, h_embed.data(), emb_bytes, cudaMemcpyHostToDevice, stream), "h2d embed");
    check_cuda(cudaStreamSynchronize(stream), "sync embed");
    h_embed.clear();
    h_embed.shrink_to_fit();

    WeightTensor target_embed{};
    target_embed.data            = d_embed;
    target_embed.dtype           = Q4GB10_DTYPE_BF16;
    target_embed.rank            = 2u;
    target_embed.logical_dims[0] = kVocab;
    target_embed.logical_dims[1] = kHidden;
    target_embed.stored_dims[0]  = kVocab;
    target_embed.stored_dims[1]  = kHidden;
    target_embed.data_bytes      = emb_bytes;

    GoldenFixture golden{};
    const bool has_golden = (golden_path != nullptr && load_golden(golden_path, golden));
    if (golden_path && !has_golden) {
        fprintf(stderr, "Failed to load golden fixture %s\n", golden_path);
        cudaFree(d_embed);
        return 1;
    }

    LiveTapDataset live_taps{};
    const bool has_live_taps = (taps_path != nullptr && load_live_taps(taps_path, live_taps));
    if (taps_path && !has_live_taps) {
        fprintf(stderr, "Failed to load live taps %s\n", taps_path);
        cudaFree(d_embed);
        return 1;
    }
    std::vector<float> bf16_live_pred_h;

    /* Optional exact BF16 parity & live-tap check */
    if ((has_golden || has_live_taps) && !skip_bf16) {
        uint64_t bf16_bytes = 0;
        auto t0 = std::chrono::steady_clock::now();
        DSpark16Model* m_bf16 = dspark16_load(
            model_dir, DSPARK16_QUANT_BF16, true, 2048u, target_embed, stream, &bf16_bytes, has_golden);
        auto t1 = std::chrono::steady_clock::now();
        if (!m_bf16) {
            fprintf(stderr, "FAIL: dspark16_load (BF16) returned nullptr\n");
            cudaFree(d_embed);
            return 1;
        }
        const double load_s = std::chrono::duration<double>(t1 - t0).count();
        printf("[BF16] load_s=%.3fs vram=%.3f GiB (%llu B)\n",
               load_s, (double)bf16_bytes / (1024.0 * 1024.0 * 1024.0), (unsigned long long)bf16_bytes);
        if (has_golden && !run_parity_check("BF16", m_bf16, golden, golden.bf16, 0.995f, 12u, stream)) {
            dspark16_free(m_bf16);
            cudaFree(d_embed);
            return 1;
        }
        if (has_live_taps && !eval_live_taps("BF16", m_bf16, live_taps, stream, &bf16_live_pred_h, nullptr)) {
            dspark16_free(m_bf16);
            cudaFree(d_embed);
            return 1;
        }
        dspark16_free(m_bf16);
    }

    /* Primary production mode: NVFP4 + FP8 WideEngram-56 */
    uint64_t gpu_bytes = 0;
    auto t0 = std::chrono::steady_clock::now();
    DSpark16Model* model = dspark16_load(
        model_dir, DSPARK16_QUANT_NVFP4_FP8, true, 2048u, target_embed, stream, &gpu_bytes, true);
    auto t1 = std::chrono::steady_clock::now();
    if (!model) {
        fprintf(stderr, "FAIL: dspark16_load (NVFP4_FP8) returned nullptr\n");
        cudaFree(d_embed);
        return 1;
    }
    const double load_s = std::chrono::duration<double>(t1 - t0).count();
    const double vram_gib = (double)gpu_bytes / (1024.0 * 1024.0 * 1024.0);
    const DSpark16Config& cfg = dspark16_config(model);
    printf("[NVFP4_FP8] load_s=%.3fs vram=%.4f GiB (%llu B) block_size=%u gamma=%u draft_vocab=%u engram=%d fc_hc4=%d\n",
           load_s, vram_gib, (unsigned long long)gpu_bytes,
           cfg.block_size, cfg.num_draft(), cfg.draft_vocab_size,
           cfg.has_engram ? 1 : 0, cfg.has_fc_hc4 ? 1 : 0);
    if (vram_gib > 1.55) {
        fprintf(stderr, "FAIL: VRAM %.4f GiB > 1.55 GiB budget!\n", vram_gib);
        dspark16_free(model);
        cudaFree(d_embed);
        return 1;
    }

    if (has_golden) {
        const GoldenPass& q4_ref = golden.has_q4_ref ? golden.q4 : golden.bf16;
        if (!run_parity_check("NVFP4_FP8", model, golden, q4_ref, 0.985f, 12u, stream)) {
            dspark16_free(model);
            cudaFree(d_embed);
            return 1;
        }
    }
    if (has_live_taps) {
        if (!eval_live_taps("NVFP4_FP8", model, live_taps, stream, nullptr,
                            bf16_live_pred_h.empty() ? nullptr : &bf16_live_pred_h)) {
            dspark16_free(model);
            cudaFree(d_embed);
            return 1;
        }
    }

    /* Determinism check: reset & rollback bit-exact identity */
    {
        const uint32_t plen = 16u;
        const uint32_t E = cfg.hidden_size;
        std::vector<__nv_bfloat16> h_taps((size_t)plen * cfg.num_taps() * E);
        std::vector<__nv_bfloat16> h_hc4((size_t)plen * DSPARK16_HC_STREAMS * E);
        std::vector<int32_t> h_toks(plen);
        for (size_t i = 0; i < h_taps.size(); ++i) h_taps[i] = __float2bfloat16_rn(sinf((float)i * 0.013f));
        for (size_t i = 0; i < h_hc4.size(); ++i)  h_hc4[i]  = __float2bfloat16_rn(cosf((float)i * 0.017f) * 4.0f);
        for (uint32_t i = 0; i < plen; ++i)        h_toks[i] = 100 + (int32_t)i * 7;

        __nv_bfloat16 *d_taps = nullptr, *d_hc4 = nullptr;
        int32_t* d_toks = nullptr;
        check_cuda(cudaMalloc(&d_taps, h_taps.size() * sizeof(__nv_bfloat16)), "malloc det taps");
        check_cuda(cudaMalloc(&d_hc4,  h_hc4.size() * sizeof(__nv_bfloat16)),  "malloc det hc4");
        check_cuda(cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t)),       "malloc det toks");
        check_cuda(cudaMemcpyAsync(d_taps, h_taps.data(), h_taps.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d det taps");
        check_cuda(cudaMemcpyAsync(d_hc4,  h_hc4.data(),  h_hc4.size() * sizeof(__nv_bfloat16),  cudaMemcpyHostToDevice, stream), "h2d det hc4");
        check_cuda(cudaMemcpyAsync(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t),       cudaMemcpyHostToDevice, stream), "h2d det toks");

        dspark16_reset(model, stream);
        dspark16_commit_taps(model, d_taps, d_hc4, d_toks, 8u, 0, stream);
        dspark16_draft_block(model, 555, 8, stream);
        DSpark16DeviceParams p1{};
        dspark16_read_params(model, &p1, stream);

        /* Advance by 8 more tokens, draft, then rollback to 8 and draft again */
        dspark16_commit_taps(model, d_taps + (size_t)8u * cfg.num_taps() * E,
                             d_hc4 + (size_t)8u * DSPARK16_HC_STREAMS * E, d_toks + 8u, 8u, 8, stream);
        dspark16_draft_block(model, 777, 16, stream);
        dspark16_rollback(model, 8, stream);
        dspark16_draft_block(model, 555, 8, stream);
        DSpark16DeviceParams p2{};
        dspark16_read_params(model, &p2, stream);

        /* Full reset, re-commit 8, draft again */
        dspark16_reset(model, stream);
        dspark16_commit_taps(model, d_taps, d_hc4, d_toks, 8u, 0, stream);
        dspark16_draft_block(model, 555, 8, stream);
        DSpark16DeviceParams p3{};
        dspark16_read_params(model, &p3, stream);

        bool det_ok = true;
        for (uint32_t s = 0u; s < cfg.num_draft(); ++s) {
            if (p1.draft_tokens[s] != p2.draft_tokens[s] || p1.draft_tokens[s] != p3.draft_tokens[s] ||
                p1.slot_prob[s] != p2.slot_prob[s] || p1.slot_prob[s] != p3.slot_prob[s]) {
                det_ok = false;
                fprintf(stderr, "Determinism mismatch at slot %u: p1=%d p2=%d p3=%d\n",
                        s, p1.draft_tokens[s], p2.draft_tokens[s], p3.draft_tokens[s]);
            }
        }
        printf("[DETERMINISM] reset & rollback bit-exact: %s (gamma=%u, kd=%u, slot0_p=%.4f)\n",
               det_ok ? "PASS" : "FAIL", cfg.num_draft(), p1.recommended_kd, p1.slot0_prob);
        if (!det_ok) {
            cudaFree(d_taps); cudaFree(d_hc4); cudaFree(d_toks);
            dspark16_free(model); cudaFree(d_embed);
            return 1;
        }

        /* Benchmark CUDA-Graphed single-pass block_size=16 (gamma=15) draft latency */
        /* Populate 256 context tokens to simulate realistic KV ring load */
        dspark16_reset(model, stream);
        for (uint32_t p = 0u; p < 256u; p += 16u) {
            dspark16_commit_taps(model, d_taps, d_hc4, d_toks, 16u, (int64_t)p, stream);
        }
        for (int w = 0; w < 10; ++w) {
            dspark16_draft_block(model, 555 + w, 256, stream);
        }
        check_cuda(cudaStreamSynchronize(stream), "warmup sync");

        cudaEvent_t ev0, ev1;
        check_cuda(cudaEventCreate(&ev0), "ev0");
        check_cuda(cudaEventCreate(&ev1), "ev1");
        std::vector<float> times_ms(bench_iters);
        for (int it = 0; it < bench_iters; ++it) {
            check_cuda(cudaEventRecord(ev0, stream), "rec0");
            if (!dspark16_draft_block(model, 555 + (it & 31), 256, stream)) {
                fprintf(stderr, "FAIL: dspark16_draft_block failed at iter %d\n", it);
                return 1;
            }
            check_cuda(cudaEventRecord(ev1, stream), "rec1");
            check_cuda(cudaEventSynchronize(ev1), "sync ev1");
            check_cuda(cudaEventElapsedTime(&times_ms[it], ev0, ev1), "elapsed");
        }
        std::sort(times_ms.begin(), times_ms.end());
        double sum = 0.0;
        for (float v : times_ms) sum += (double)v;
        const float med_ms = times_ms[times_ms.size() / 2];
        const float p90_ms = times_ms[(times_ms.size() * 9) / 10];
        const float mean_ms = (float)(sum / (double)times_ms.size());
        printf("[BENCH %d rounds, ctx=256, block=%u, gamma=%u] median=%.4f ms/round mean=%.4f ms p90=%.4f ms min=%.4f ms\n",
               bench_iters, cfg.block_size, cfg.num_draft(), med_ms, mean_ms, p90_ms, times_ms.front());

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_taps);
        cudaFree(d_hc4);
        cudaFree(d_toks);
    }

    dspark16_free(model);
    cudaFree(d_embed);
    cudaStreamDestroy(stream);
    printf("ALL TESTS PASSED!\n");
    return 0;
}
