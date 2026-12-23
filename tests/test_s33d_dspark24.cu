/*
 * Sprint 33D Clean-Room Unit, Parity, Sink-Pin, Batched B=2..8, Microbench & Sanitizer Test
 * for Q4-DSpark-16 & Q4-DSpark-24 (src/models/qwen4/dspark16.{h,cu}).
 *
 * Zero hardcoded local paths: pass checkpoint/tap paths via CLI flags:
 *   --ds16-dir <dir>         Optional Q4-DSpark-16 checkpoint dir (backward-compat test)
 *   --ds24-dir <dir>         Optional Q4-DSpark-24 checkpoint dir (block=24, 98K vocab, sink_pins=32)
 *   --embed-shard <path>     Optional safetensors shard with embed_tokens.weight (synthetic if omitted)
 *   --eval-taps <label:path> Repeatable live Q4DFTAPS file for real kd=15 / kd=23 / adaptive tau eval
 *   --iters <N>              Benchmark iterations (default 100)
 *   --no-bf16                Skip BF16 reference parity pass
 *   --sanitizer              Compact <2 GiB mode for compute-sanitizer memcheck & racecheck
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
#include <string>
#include <utility>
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
    if (off1 - off0 != expected) { close(fd); return false; }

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

static void fill_synthetic_taps(
    uint32_t rows, uint32_t num_taps, uint32_t E, uint32_t seed,
    std::vector<__nv_bfloat16>& taps, std::vector<int32_t>& toks)
{
    taps.resize((size_t)rows * num_taps * E);
    toks.resize(rows);
    for (size_t i = 0; i < taps.size(); ++i) {
        taps[i] = __float2bfloat16_rn(sinf((float)(i + seed * 131u) * 0.011f) * 0.5f);
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        toks[r] = (int32_t)((1000u + seed * 97u + r * 13u) % 30000u);
    }
}

static bool test_bf16_vs_nvfp4_parity(
    const char* label,
    const char* dir_path,
    const WeightTensor& target_embed,
    const LiveTapDataset* live_ds,
    cudaStream_t stream)
{
    uint64_t b_bf16 = 0, b_q4 = 0;
    DSpark16Model* m_bf16 = dspark16_load(dir_path, DSPARK16_QUANT_BF16, false, 2048u, target_embed, stream, &b_bf16, true);
    if (!m_bf16) { fprintf(stderr, "[%s] FAIL load BF16\n", label); return false; }
    DSpark16Model* m_q4 = dspark16_load(dir_path, DSPARK16_QUANT_NVFP4_FP8, true, 2048u, target_embed, stream, &b_q4, true);
    if (!m_q4) { fprintf(stderr, "[%s] FAIL load NVFP4_FP8\n", label); dspark16_free(m_bf16); return false; }

    const DSpark16Config& cfg = dspark16_config(m_q4);
    const uint32_t E     = cfg.hidden_size;
    const uint32_t gamma = cfg.num_draft();
    uint32_t plen = 24u;
    int32_t anchor = 4242;
    std::vector<__nv_bfloat16> h_taps;
    std::vector<int32_t>       h_toks;
    if (live_ds && !live_ds->descs.empty() && live_ds->descs[0].seq_len >= 40u) {
        plen = std::min<uint32_t>(48u, live_ds->descs[0].seq_len - 1u);
        const uint64_t t0 = live_ds->descs[0].tok_start;
        const size_t stride = (size_t)live_ds->num_taps * live_ds->hidden_size;
        h_taps.assign(live_ds->taps.begin() + (size_t)t0 * stride,
                      live_ds->taps.begin() + (size_t)(t0 + plen) * stride);
        h_toks.assign(live_ds->tokens.begin() + (size_t)t0,
                      live_ds->tokens.begin() + (size_t)(t0 + plen));
        anchor = live_ds->tokens[t0 + plen - 1u];
    } else {
        fill_synthetic_taps(plen, cfg.num_taps(), E, 17u, h_taps, h_toks);
    }

    __nv_bfloat16* d_taps = nullptr;
    int32_t*       d_toks = nullptr;
    check_cuda(cudaMalloc(&d_taps, h_taps.size() * sizeof(__nv_bfloat16)), "parity d_taps");
    check_cuda(cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t)), "parity d_toks");
    check_cuda(cudaMemcpyAsync(d_taps, h_taps.data(), h_taps.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d");
    check_cuda(cudaMemcpyAsync(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d");

    dspark16_reset(m_bf16, stream);
    dspark16_reset(m_q4, stream);
    dspark16_commit_taps(m_bf16, d_taps, nullptr, d_toks, plen, 0, stream);
    dspark16_commit_taps(m_q4,   d_taps, nullptr, d_toks, plen, 0, stream);

    dspark16_set_engram_enabled(m_bf16, false, stream);
    dspark16_set_engram_enabled(m_q4,   false, stream);
    dspark16_draft_block(m_bf16, anchor, plen, stream);
    dspark16_draft_block(m_q4,   anchor, plen, stream);

    std::vector<__nv_bfloat16> ph_bf16((size_t)gamma * E), ph_q4((size_t)gamma * E);
    dspark16_copy_pred_h_to_host(m_bf16, ph_bf16.data(), stream);
    dspark16_copy_pred_h_to_host(m_q4,   ph_q4.data(),   stream);
    std::vector<float> f_bf16(ph_bf16.size()), f_q4(ph_q4.size());
    for (size_t i = 0; i < ph_bf16.size(); ++i) {
        f_bf16[i] = __bfloat162float(ph_bf16[i]);
        f_q4[i]   = __bfloat162float(ph_q4[i]);
    }
    const float pred_cos = cosine_sim(f_bf16.data(), f_q4.data(), f_bf16.size());

    DSpark16DeviceParams p_bf16_no{}, p_q4_no{};
    dspark16_read_params(m_bf16, &p_bf16_no, stream);
    dspark16_read_params(m_q4,   &p_q4_no,   stream);

    /* Also test WideEngram-56 ON parity */
    dspark16_set_engram_enabled(m_bf16, true, stream);
    dspark16_set_engram_enabled(m_q4,   true, stream);
    dspark16_draft_block(m_bf16, anchor, plen, stream);
    dspark16_draft_block(m_q4,   anchor, plen, stream);
    DSpark16DeviceParams p_bf16_en{}, p_q4_en{};
    dspark16_read_params(m_bf16, &p_bf16_en, stream);
    dspark16_read_params(m_q4,   &p_q4_en,   stream);

    uint32_t match_no = 0u, match_en = 0u;
    float max_en_delta = 0.0f;
    for (uint32_t s = 0u; s < gamma; ++s) {
        if (p_bf16_no.draft_tokens[s] == p_q4_no.draft_tokens[s]) ++match_no;
        if (p_bf16_en.draft_tokens[s] == p_q4_en.draft_tokens[s]) ++match_en;
        for (uint32_t c = 0u; c < cfg.selector_top_k; ++c) {
            const float d = fabsf(p_q4_en.topk_scores[s * DSPARK16_MAX_TOPK + c] -
                                  p_q4_no.topk_scores[s * DSPARK16_MAX_TOPK + c]);
            if (d > max_en_delta) max_en_delta = d;
        }
    }
    printf("[%s BF16 vs NVFP4_FP8] pred_h_cos=%.6f top1_no=%u/%u top1_en=%u/%u engram_delta=%.4f vram_bf16=%.3fG vram_q4=%.3fG\n",
           label, pred_cos, match_no, gamma, match_en, gamma, max_en_delta,
           (double)b_bf16 / (1024.0 * 1024.0 * 1024.0), (double)b_q4 / (1024.0 * 1024.0 * 1024.0));

    cudaFree(d_taps);
    cudaFree(d_toks);
    dspark16_free(m_bf16);
    dspark16_free(m_q4);

    if (pred_cos < 0.990f || max_en_delta < 1e-4f) {
        fprintf(stderr, "[%s] PARITY FAILED (cos=%.6f, en_delta=%.6f)\n", label, pred_cos, max_en_delta);
        return false;
    }
    return true;
}

static bool test_sink_pins_and_rollback(const char* label, DSpark16Model* model, cudaStream_t stream) {
    const DSpark16Config& cfg = dspark16_config(model);
    const uint32_t E = cfg.hidden_size;
    const uint32_t chunk = 64u;
    std::vector<__nv_bfloat16> h_taps;
    std::vector<int32_t>       h_toks;
    fill_synthetic_taps(chunk, cfg.num_taps(), E, 33u, h_taps, h_toks);

    __nv_bfloat16* d_taps = nullptr;
    int32_t*       d_toks = nullptr;
    check_cuda(cudaMalloc(&d_taps, h_taps.size() * sizeof(__nv_bfloat16)), "sink d_taps");
    check_cuda(cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t)), "sink d_toks");
    check_cuda(cudaMemcpyAsync(d_taps, h_taps.data(), h_taps.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d");
    check_cuda(cudaMemcpyAsync(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d");

    /* 1. Bit-exact rollback within non-wrapping ring window (ctx=256 -> +16 -> rollback 256) */
    dspark16_reset(model, stream);
    for (uint32_t p = 0u; p < 256u; p += chunk) {
        if (!dspark16_commit_taps(model, d_taps, nullptr, d_toks, chunk, (int64_t)p, stream)) {
            fprintf(stderr, "[%s] FAIL rollback commit at pos=%u\n", label, p);
            cudaFree(d_taps); cudaFree(d_toks);
            return false;
        }
    }
    if (!dspark16_draft_block(model, 1234, 256, stream)) {
        cudaFree(d_taps); cudaFree(d_toks);
        return false;
    }
    DSpark16DeviceParams r1{};
    dspark16_read_params(model, &r1, stream);

    dspark16_commit_taps(model, d_taps, nullptr, d_toks, 16u, 256, stream);
    dspark16_draft_block(model, 5678, 272, stream);
    dspark16_rollback(model, 256, stream);
    dspark16_draft_block(model, 1234, 256, stream);
    DSpark16DeviceParams r2{};
    dspark16_read_params(model, &r2, stream);

    /* 2. Commit past sliding_window (2112 > 2048) to exercise ring wrap + photon_sink_pins=32 */
    const uint32_t total_ctx = cfg.sliding_window + 64u;
    for (uint32_t p = 256u; p < total_ctx; p += chunk) {
        const uint32_t nr = std::min(chunk, total_ctx - p);
        if (!dspark16_commit_taps(model, d_taps, nullptr, d_toks, nr, (int64_t)p, stream)) {
            fprintf(stderr, "[%s] FAIL sink commit at pos=%u\n", label, p);
            cudaFree(d_taps); cudaFree(d_toks);
            return false;
        }
    }
    if (!dspark16_draft_block(model, 1234, (int64_t)total_ctx, stream)) {
        fprintf(stderr, "[%s] FAIL draft past sliding_window\n", label);
        cudaFree(d_taps); cudaFree(d_toks);
        return false;
    }
    DSpark16DeviceParams p1{};
    dspark16_read_params(model, &p1, stream);

    if (!dspark16_draft_block(model, 1234, (int64_t)total_ctx, stream)) {
        cudaFree(d_taps); cudaFree(d_toks);
        return false;
    }
    DSpark16DeviceParams p2{};
    dspark16_read_params(model, &p2, stream);

    bool ok = true;
    for (uint32_t s = 0u; s < cfg.num_draft(); ++s) {
        if (!std::isfinite(r1.slot_prob[s]) || r1.draft_tokens[s] != r2.draft_tokens[s] ||
            r1.slot_prob[s] != r2.slot_prob[s] ||
            !std::isfinite(p1.slot_prob[s]) || p1.draft_tokens[s] != p2.draft_tokens[s] ||
            p1.slot_prob[s] != p2.slot_prob[s]) {
            ok = false;
            fprintf(stderr, "[%s] rollback/sink mismatch slot %u\n", label, s);
        }
    }
    printf("[%s ROLLBACK(256)+SINK_WRAP(%u,pins=%u)] bit-exact: %s (kd=%u, slot0_p=%.4f)\n",
           label, total_ctx, cfg.sink_pins, ok ? "PASS" : "FAIL", p1.recommended_kd, p1.slot0_prob);

    cudaFree(d_taps);
    cudaFree(d_toks);
    return ok;
}

static bool test_batched_parity_and_bench(
    const char* label,
    DSpark16Model* model,
    uint32_t max_sessions,
    int bench_iters,
    bool sanitizer_mode,
    cudaStream_t stream)
{
    const DSpark16Config& cfg = dspark16_config(model);
    const uint32_t E = cfg.hidden_size;

    const uint64_t bytes_before = dspark16_gpu_bytes(model);
    if (!dspark16_enable_batch(model, max_sessions, stream)) {
        fprintf(stderr, "[%s] FAIL dspark16_enable_batch(%u)\n", label, max_sessions);
        return false;
    }
    const uint64_t bytes_after = dspark16_gpu_bytes(model);
    printf("[%s BATCH] enable_batch(max_sessions=%u) delta_vram=%.2f MiB (total=%.4f GiB)\n",
           label, max_sessions, (double)(bytes_after - bytes_before) / (1024.0 * 1024.0),
           (double)bytes_after / (1024.0 * 1024.0 * 1024.0));

    /* Populate distinct histories for sessions 0..max_sessions-1 and collect single-slot ground truth! */
    const uint32_t max_plen = 64u;
    __nv_bfloat16* d_taps = nullptr;
    int32_t*       d_toks = nullptr;
    check_cuda(cudaMalloc(&d_taps, (size_t)max_plen * cfg.num_taps() * E * sizeof(__nv_bfloat16)), "b d_taps");
    check_cuda(cudaMalloc(&d_toks, (size_t)max_plen * sizeof(int32_t)), "b d_toks");

    std::vector<int64_t> plens(max_sessions);
    std::vector<int32_t> anchors(max_sessions);
    std::vector<DSpark16DeviceParams> ref_single(max_sessions);

    dspark16_reset(model, stream);
    for (uint32_t s = 0u; s < max_sessions; ++s) {
        plens[s]   = (int64_t)(12u + s * 7u);
        anchors[s] = (int32_t)(700 + s * 113);
        std::vector<__nv_bfloat16> ht;
        std::vector<int32_t>       hk;
        fill_synthetic_taps((uint32_t)plens[s], cfg.num_taps(), E, 100u + s * 19u, ht, hk);
        check_cuda(cudaMemcpyAsync(d_taps, ht.data(), ht.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d");
        check_cuda(cudaMemcpyAsync(d_toks, hk.data(), hk.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d");

        /* Run single-slot reference on session 0 first to record ground truth for session s */
        dspark16_reset_session(model, 0u, stream);
        if (!dspark16_commit_taps(model, d_taps, nullptr, d_toks, (uint32_t)plens[s], 0, stream)) return false;
        if (!dspark16_draft_block(model, anchors[s], plens[s], stream)) return false;
        if (!dspark16_read_params(model, &ref_single[s], stream)) return false;
    }

    /* Now populate all sessions 0..max_sessions-1 simultaneously with their own distinct histories! */
    dspark16_reset(model, stream);
    for (uint32_t s = 0u; s < max_sessions; ++s) {
        std::vector<__nv_bfloat16> ht;
        std::vector<int32_t>       hk;
        fill_synthetic_taps((uint32_t)plens[s], cfg.num_taps(), E, 100u + s * 19u, ht, hk);
        check_cuda(cudaMemcpyAsync(d_taps, ht.data(), ht.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d");
        check_cuda(cudaMemcpyAsync(d_toks, hk.data(), hk.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d");
        if (!dspark16_commit_taps_session(model, s, d_taps, nullptr, d_toks, (uint32_t)plens[s], 0, stream)) return false;
    }

    /* Test exact causal bit-parity across both weight-shared (T<=24) and tiled (T>24) batch shapes! */
    struct BatchShape { uint32_t B; uint32_t blk; };
    std::vector<BatchShape> shapes;
    shapes.reserve(6);
    if (cfg.block_size >= 24u) {
        shapes.push_back({2u, 12u});
        shapes.push_back({4u, 6u});
        shapes.push_back({2u, 24u});
        shapes.push_back({4u, 8u});
        if (max_sessions >= 8u) shapes.push_back({8u, 3u});
        if (max_sessions >= 8u && !sanitizer_mode) shapes.push_back({8u, 6u});
    } else {
        shapes.push_back({2u, 12u});
        shapes.push_back({4u, 6u});
        shapes.push_back({2u, 16u});
        shapes.push_back({4u, 8u});
        if (max_sessions >= 8u) shapes.push_back({8u, 3u});
    }

    cudaEvent_t ev0, ev1;
    check_cuda(cudaEventCreate(&ev0), "ev0");
    check_cuda(cudaEventCreate(&ev1), "ev1");

    bool all_ok = true;
    for (const auto& sh : shapes) {
        if (sh.B > max_sessions || sh.blk > cfg.block_size) continue;
        std::vector<uint32_t> sids(sh.B);
        std::vector<int32_t>  anc(sh.B);
        std::vector<int64_t>  pl(sh.B);
        /* Also exercise non-identity session permutation (reversed order) to verify session_id routing! */
        for (uint32_t i = 0u; i < sh.B; ++i) {
            const uint32_t sid = sh.B - 1u - i;
            sids[i] = sid;
            anc[i]  = anchors[sid];
            pl[i]   = plens[sid];
        }
        if (!dspark16_draft_batch(model, sh.B, sids.data(), anc.data(), pl.data(), sh.blk, stream)) {
            fprintf(stderr, "[%s] FAIL dspark16_draft_batch(B=%u, blk=%u)\n", label, sh.B, sh.blk);
            all_ok = false;
            break;
        }
        DSpark16BatchParams bp{};
        if (!dspark16_read_batch_params(model, &bp, stream)) { all_ok = false; break; }

        uint32_t exact_toks = 0u, tot_toks = 0u;
        float max_pdiff = 0.0f;
        const uint32_t g_eff = sh.blk - 1u;
        for (uint32_t i = 0u; i < sh.B; ++i) {
            const uint32_t sid = sids[i];
            for (uint32_t k = 0u; k < g_eff; ++k) {
                ++tot_toks;
                const int32_t got  = bp.draft_tokens[i * DSPARK16_MAX_DRAFT + k];
                const int32_t want = ref_single[sid].draft_tokens[k];
                const float   pg   = bp.slot_prob[i * DSPARK16_MAX_DRAFT + k];
                const float   pw   = ref_single[sid].slot_prob[k];
                if (got == want) ++exact_toks;
                max_pdiff = fmaxf(max_pdiff, fabsf(pg - pw));
            }
        }
        if (exact_toks != tot_toks || max_pdiff > 1e-4f) {
            fprintf(stderr, "[%s] BATCH PARITY MISMATCH (B=%u, blk=%u): %u/%u exact, max_pdiff=%.6f\n",
                    label, sh.B, sh.blk, exact_toks, tot_toks, max_pdiff);
            all_ok = false;
        }

        if (!sanitizer_mode && bench_iters > 0) {
            for (int w = 0; w < 5; ++w) {
                dspark16_draft_batch(model, sh.B, sids.data(), anc.data(), pl.data(), sh.blk, stream);
            }
            check_cuda(cudaStreamSynchronize(stream), "batch warmup");
            std::vector<float> ms(bench_iters);
            for (int it = 0; it < bench_iters; ++it) {
                check_cuda(cudaEventRecord(ev0, stream), "b ev0");
                dspark16_draft_batch(model, sh.B, sids.data(), anc.data(), pl.data(), sh.blk, stream);
                check_cuda(cudaEventRecord(ev1, stream), "b ev1");
                check_cuda(cudaEventSynchronize(ev1), "b sync");
                check_cuda(cudaEventElapsedTime(&ms[it], ev0, ev1), "b elapsed");
            }
            std::sort(ms.begin(), ms.end());
            const float med = ms[ms.size() / 2];
            printf("[%s BATCH B=%u blk=%2u (T=%2u, gamma=%2u)] parity=%u/%u (max_pdiff=%.1e) | median=%.4f ms/rd (%.4f ms/sess)\n",
                   label, sh.B, sh.blk, sh.B * sh.blk, g_eff, exact_toks, tot_toks, max_pdiff, med, med / (float)sh.B);
        } else {
            printf("[%s BATCH B=%u blk=%2u (T=%2u, gamma=%2u)] parity=%u/%u (max_pdiff=%.1e)\n",
                   label, sh.B, sh.blk, sh.B * sh.blk, g_eff, exact_toks, tot_toks, max_pdiff);
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_taps);
    cudaFree(d_toks);
    return all_ok;
}

static bool eval_taps_kd_sweep(
    const char* model_label,
    const char* dom_label,
    DSpark16Model* model,
    const LiveTapDataset& ds,
    bool use_engram,
    cudaStream_t stream)
{
    const DSpark16Config& cfg = dspark16_config(model);
    const uint32_t gamma  = cfg.num_draft();
    const uint32_t E      = cfg.hidden_size;
    const uint32_t stride = ds.num_taps * ds.hidden_size;
    if (ds.num_taps != cfg.num_taps() || ds.hidden_size != E) return false;

    uint32_t max_seq = 0u;
    for (const auto& d : ds.descs) max_seq = std::max(max_seq, d.seq_len);
    __nv_bfloat16* d_taps = nullptr;
    int32_t*       d_toks = nullptr;
    check_cuda(cudaMalloc(&d_taps, (size_t)max_seq * stride * sizeof(__nv_bfloat16)), "tap d_taps");
    check_cuda(cudaMalloc(&d_toks, (size_t)max_seq * sizeof(int32_t)), "tap d_toks");

    dspark16_set_engram_enabled(model, use_engram, stream);
    dspark16_set_hc4_enabled(model, false);

    auto run_rollout = [&](uint32_t kd_cap, bool adaptive, double& out_tau, double& out_avg_kd,
                           std::vector<double>* out_slot_acc) {
        uint64_t tot_rds = 0ull, tot_toks = 0ull, tot_kd = 0ull;
        std::vector<uint64_t> sh(gamma, 0ull), sc(gamma, 0ull);
        for (uint32_t si = 0u; si < ds.num_seqs; ++si) {
            const uint32_t T  = ds.descs[si].seq_len;
            const uint64_t t0 = ds.descs[si].tok_start;
            if (T < 64u) continue;
            const uint32_t plen = std::min(64u, T / 3u);
            check_cuda(cudaMemcpyAsync(d_taps, ds.taps.data() + t0 * stride,
                                       (size_t)T * stride * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d");
            check_cuda(cudaMemcpyAsync(d_toks, ds.tokens.data() + t0,
                                       (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d");
            dspark16_reset(model, stream);
            dspark16_commit_taps(model, d_taps, nullptr, d_toks, plen, 0, stream);
            uint32_t pos = plen;
            while (pos + 1u < T) {
                const int32_t anchor = ds.tokens[t0 + pos - 1u];
                dspark16_draft_block(model, anchor, (int64_t)pos, stream);
                DSpark16DeviceParams p{};
                dspark16_read_params(model, &p, stream);
                const uint32_t max_k = std::min(kd_cap, T - pos - 1u);
                const uint32_t kd = adaptive ? std::min(std::max(1u, p.recommended_kd), max_k) : max_k;
                tot_kd += kd;
                if (out_slot_acc) {
                    const uint32_t ck = std::min(gamma, T - pos - 1u);
                    for (uint32_t k = 0u; k < ck; ++k) {
                        ++sc[k];
                        if (p.draft_tokens[k] == ds.tokens[t0 + pos + k]) ++sh[k];
                    }
                }
                uint32_t n_acc = 0u;
                for (uint32_t k = 0u; k < kd; ++k) {
                    if (p.draft_tokens[k] == ds.tokens[t0 + pos + k]) ++n_acc;
                    else break;
                }
                const uint32_t step = n_acc + 1u;
                dspark16_commit_taps(model, d_taps + (size_t)pos * stride, nullptr, d_toks + pos, step, (int64_t)pos, stream);
                pos += step;
                ++tot_rds;
                tot_toks += step;
            }
        }
        out_tau    = (double)tot_toks / std::max<uint64_t>(1ull, tot_rds);
        out_avg_kd = (double)tot_kd   / std::max<uint64_t>(1ull, tot_rds);
        if (out_slot_acc) {
            out_slot_acc->resize(gamma);
            for (uint32_t k = 0u; k < gamma; ++k) {
                (*out_slot_acc)[k] = (double)sh[k] / std::max<uint64_t>(1ull, sc[k]);
            }
        }
    };

    double tau_15 = 0.0, kd_15 = 0.0;
    double tau_full = 0.0, kd_full = 0.0;
    double tau_ad = 0.0, kd_ad = 0.0;
    std::vector<double> slot_acc;
    run_rollout(std::min(15u, gamma), false, tau_15, kd_15, nullptr);
    run_rollout(gamma, false, tau_full, kd_full, &slot_acc);
    run_rollout(gamma, true,  tau_ad,   kd_ad,   nullptr);

    printf("[%s TAPS %s engram=%d] tau(kd15)=%.3f tau(kd%u)=%.3f tau(adapt)=%.3f (avg_kd=%.2f) acc[0..4]=%.2f,%.2f,%.2f,%.2f,%.2f",
           model_label, dom_label, use_engram ? 1 : 0, tau_15, gamma, tau_full, tau_ad, kd_ad,
           slot_acc[0], slot_acc[1], slot_acc[2], slot_acc[3], slot_acc[4]);
    if (gamma >= 23u) {
        printf(" acc[15..22]=%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f",
               slot_acc[15], slot_acc[16], slot_acc[17], slot_acc[18],
               slot_acc[19], slot_acc[20], slot_acc[21], slot_acc[22]);
    }
    printf("\n");

    cudaFree(d_taps);
    cudaFree(d_toks);
    return true;
}

static void bench_single_slot(const char* label, DSpark16Model* model, int bench_iters, cudaStream_t stream) {
    if (bench_iters <= 0) return;
    const DSpark16Config& cfg = dspark16_config(model);
    const uint32_t E = cfg.hidden_size;
    std::vector<__nv_bfloat16> ht;
    std::vector<int32_t>       hk;
    fill_synthetic_taps(16u, cfg.num_taps(), E, 77u, ht, hk);
    __nv_bfloat16* d_taps = nullptr;
    int32_t*       d_toks = nullptr;
    check_cuda(cudaMalloc(&d_taps, ht.size() * sizeof(__nv_bfloat16)), "bench d_taps");
    check_cuda(cudaMalloc(&d_toks, hk.size() * sizeof(int32_t)), "bench d_toks");
    check_cuda(cudaMemcpyAsync(d_taps, ht.data(), ht.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d");
    check_cuda(cudaMemcpyAsync(d_toks, hk.data(), hk.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d");

    dspark16_reset(model, stream);
    for (uint32_t p = 0u; p < 256u; p += 16u) {
        dspark16_commit_taps(model, d_taps, nullptr, d_toks, 16u, (int64_t)p, stream);
    }
    for (int w = 0; w < 10; ++w) dspark16_draft_block(model, 555 + w, 256, stream);
    check_cuda(cudaStreamSynchronize(stream), "warmup");

    cudaEvent_t ev0, ev1;
    check_cuda(cudaEventCreate(&ev0), "ev0");
    check_cuda(cudaEventCreate(&ev1), "ev1");
    std::vector<float> ms(bench_iters);
    for (int it = 0; it < bench_iters; ++it) {
        check_cuda(cudaEventRecord(ev0, stream), "ev0");
        dspark16_draft_block(model, 555 + (it & 31), 256, stream);
        check_cuda(cudaEventRecord(ev1, stream), "ev1");
        check_cuda(cudaEventSynchronize(ev1), "sync");
        check_cuda(cudaEventElapsedTime(&ms[it], ev0, ev1), "elapsed");
    }
    std::sort(ms.begin(), ms.end());
    printf("[%s BENCH B=1 ctx=256 block=%u gamma=%u vocab=%u engram=%d] median=%.4f ms/rd p90=%.4f ms min=%.4f ms\n",
           label, cfg.block_size, cfg.num_draft(), cfg.draft_vocab_size,
           (cfg.has_engram && cfg.engram_enabled) ? 1 : 0,
           ms[ms.size() / 2], ms[(ms.size() * 9) / 10], ms.front());
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_taps);
    cudaFree(d_toks);
}

int main(int argc, char** argv) {
    const char* ds16_dir    = nullptr;
    const char* ds24_dir    = nullptr;
    const char* embed_shard = nullptr;
    std::vector<std::pair<std::string, std::string>> tap_files;
    int  bench_iters    = 100;
    bool no_bf16        = false;
    bool sanitizer_mode = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ds16-dir") == 0 && i + 1 < argc) {
            ds16_dir = argv[++i];
        } else if (strcmp(argv[i], "--ds24-dir") == 0 && i + 1 < argc) {
            ds24_dir = argv[++i];
        } else if (strcmp(argv[i], "--embed-shard") == 0 && i + 1 < argc) {
            embed_shard = argv[++i];
        } else if (strcmp(argv[i], "--eval-taps") == 0 && i + 1 < argc) {
            std::string arg(argv[++i]);
            size_t col = arg.find(':');
            if (col != std::string::npos) {
                tap_files.push_back({arg.substr(0, col), arg.substr(col + 1)});
            } else {
                tap_files.push_back({"taps", arg});
            }
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            bench_iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--no-bf16") == 0) {
            no_bf16 = true;
        } else if (strcmp(argv[i], "--sanitizer") == 0) {
            sanitizer_mode = true;
            no_bf16 = true;
            bench_iters = 0;
        }
    }
    if (!ds16_dir && !ds24_dir) {
        fprintf(stderr, "Usage: %s [--ds16-dir <dir>] [--ds24-dir <dir>] [--embed-shard <path>] [--eval-taps label:path] [--iters N] [--no-bf16] [--sanitizer]\n", argv[0]);
        return 2;
    }

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "create stream");

    constexpr uint32_t kVocab  = 248320u;
    constexpr uint32_t kHidden = 2048u;
    std::vector<__nv_bfloat16> h_embed;
    if (embed_shard && !sanitizer_mode) {
        if (!load_embed_from_safetensors(embed_shard, kVocab, kHidden, h_embed)) {
            fprintf(stderr, "Failed to load embed_tokens from %s\n", embed_shard);
            return 1;
        }
        printf("Loaded real Qwen4 target embed_tokens from %s\n", embed_shard);
    } else {
        h_embed.resize((size_t)kVocab * kHidden);
        for (size_t i = 0; i < h_embed.size(); ++i) {
            h_embed[i] = __float2bfloat16_rn((float)((int)(i * 2654435761u >> 24) - 128) * 0.001f);
        }
        printf("Generated synthetic target embed_tokens (%u x %u, %.2f GiB)\n",
               kVocab, kHidden, (double)(h_embed.size() * 2ull) / (1024.0 * 1024.0 * 1024.0));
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

    LiveTapDataset parity_taps{};
    const LiveTapDataset* parity_taps_ptr = nullptr;
    if (!tap_files.empty() && !sanitizer_mode && load_live_taps(tap_files[0].second.c_str(), parity_taps)) {
        parity_taps_ptr = &parity_taps;
    }

    auto run_suite = [&](const char* label, const char* dir_path, uint32_t expected_blk, uint32_t expected_vocab) -> bool {
        if (!no_bf16) {
            if (!test_bf16_vs_nvfp4_parity(label, dir_path, target_embed, parity_taps_ptr, stream)) return false;
        }

        const bool load_engram = !sanitizer_mode;
        uint64_t vram = 0;
        auto t0 = std::chrono::steady_clock::now();
        DSpark16Model* m = dspark16_load(dir_path, DSPARK16_QUANT_NVFP4_FP8, !sanitizer_mode, 2048u,
                                         target_embed, stream, &vram, load_engram);
        auto t1 = std::chrono::steady_clock::now();
        if (!m) { fprintf(stderr, "[%s] FAIL dspark16_load\n", label); return false; }

        const DSpark16Config& cfg = dspark16_config(m);
        printf("[%s LOAD] time=%.3fs vram=%.4f GiB block=%u gamma=%u vocab=%u sink_pins=%u engram=%d\n",
               label, std::chrono::duration<double>(t1 - t0).count(),
               (double)vram / (1024.0 * 1024.0 * 1024.0),
               cfg.block_size, cfg.num_draft(), cfg.draft_vocab_size, cfg.sink_pins, cfg.has_engram ? 1 : 0);
        if (cfg.block_size != expected_blk || cfg.draft_vocab_size != expected_vocab) {
            fprintf(stderr, "[%s] FAIL config mismatch (block=%u != %u or vocab=%u != %u)\n",
                    label, cfg.block_size, expected_blk, cfg.draft_vocab_size, expected_vocab);
            dspark16_free(m);
            return false;
        }

        if (!test_sink_pins_and_rollback(label, m, stream)) { dspark16_free(m); return false; }

        if (!sanitizer_mode) {
            dspark16_set_engram_enabled(m, false, stream);
            bench_single_slot(label, m, bench_iters, stream);
            if (cfg.has_engram) {
                dspark16_set_engram_enabled(m, true, stream);
                bench_single_slot(label, m, bench_iters, stream);
                dspark16_set_engram_enabled(m, false, stream);
            }
            for (const auto& tf : tap_files) {
                LiveTapDataset ds{};
                if (!load_live_taps(tf.second.c_str(), ds)) {
                    fprintf(stderr, "[%s] FAIL load taps %s\n", label, tf.second.c_str());
                    dspark16_free(m);
                    return false;
                }
                eval_taps_kd_sweep(label, tf.first.c_str(), m, ds, false, stream);
                if (cfg.has_engram) {
                    eval_taps_kd_sweep(label, tf.first.c_str(), m, ds, true, stream);
                }
            }
        }

        const uint32_t max_sess = sanitizer_mode ? 4u : 8u;
        dspark16_set_engram_enabled(m, false, stream);
        if (!test_batched_parity_and_bench(label, m, max_sess, bench_iters, sanitizer_mode, stream)) {
            dspark16_free(m);
            return false;
        }

        dspark16_free(m);
        return true;
    };

    bool ok = true;
    if (ds16_dir) ok = ok && run_suite("DSpark16", ds16_dir, 16u, 32768u);
    if (ds24_dir) ok = ok && run_suite("DSpark24", ds24_dir, 24u, 98304u);

    cudaFree(d_embed);
    cudaStreamDestroy(stream);
    if (!ok) {
        fprintf(stderr, "TESTS FAILED!\n");
        return 1;
    }
    printf("ALL S33D DSPARK24 TESTS PASSED!\n");
    return 0;
}
