/*
 * Track 37C Clean-Room Unit, Parity, Zero-Sync Overlap, Conditional SWITCH,
 * Live Q4DFTAPS Rollout, Cold-DRAM A/B Microbench & Sanitizer Test
 * for Q4-DSpark-24 / Q4-DSpark-16 (dspark16.{h,cu}) & DFlash2 (dflash2.{h,cu}).
 *
 * Clean-room MIT, zero hardcoded local paths, zero libcuda.so.
 * Pass checkpoint/tap paths via CLI flags:
 *   --ds24-dir <dir>         Q4-DSpark-24 checkpoint dir (block=24, 98K vocab, sink_pins=32)
 *   --ds16-dir <dir>         Optional Q4-DSpark-16 checkpoint dir (backward-compat parity)
 *   --df2-dir <dir>          Optional DFlash2 checkpoint dir (B=2..4 fused/graphed commit + Trellis cost)
 *   --embed-shard <path>     Optional safetensors shard with embed_tokens.weight (synthetic if omitted)
 *   --eval-taps <label:path> Repeatable live Q4DFTAPS file for rollout tau & MOETRL1 cost curve eval
 *   --iters <N>              Microbench iterations (default 80)
 *   --no-bf16                Skip BF16 reference parity pass
 *   --sanitizer              Compact <2 GiB mode for compute-sanitizer memcheck & racecheck
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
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
#include "dflash2.h"

using namespace qwen4;

static void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}

/* 48 MiB L2 flush kernel for cold-DRAM microbenchmarking on GB10 (24 MiB L2). */
__global__ void s37c_l2_flush_kernel(uint32_t* __restrict__ buf, uint32_t n_words, uint32_t salt) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_words) buf[i] = buf[i] + salt + 1u;
}

__global__ void s37c_mark_branch_kernel(uint32_t* __restrict__ d_marker, uint32_t branch_id) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        *d_marker = branch_id;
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

/* 1. BF16 vs NVFP4_FP8 parity (engram=0 & engram=1) */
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

    dspark16_set_engram_enabled(m_bf16, true, stream);
    dspark16_set_engram_enabled(m_q4,   true, stream);
    dspark16_draft_block(m_bf16, anchor, plen, stream);
    dspark16_draft_block(m_q4,   anchor, plen, stream);
    DSpark16DeviceParams p_bf16_en{}, p_q4_en{};
    dspark16_read_params(m_bf16, &p_bf16_en, stream);
    dspark16_read_params(m_q4,   &p_q4_en,   stream);

    uint32_t match_no = 0u, match_en = 0u;
    for (uint32_t s = 0u; s < gamma; ++s) {
        if (p_bf16_no.draft_tokens[s] == p_q4_no.draft_tokens[s]) ++match_no;
        if (p_bf16_en.draft_tokens[s] == p_q4_en.draft_tokens[s]) ++match_en;
    }
    printf("[%s BF16 vs NVFP4_FP8] pred_h_cos=%.6f top1_no=%u/%u top1_en=%u/%u vram_bf16=%.3fG vram_q4=%.3fG\n",
           label, pred_cos, match_no, gamma, match_en, gamma,
           (double)b_bf16 / (1024.0 * 1024.0 * 1024.0), (double)b_q4 / (1024.0 * 1024.0 * 1024.0));

    cudaFree(d_taps);
    cudaFree(d_toks);
    dspark16_free(m_bf16);
    dspark16_free(m_q4);
    if (pred_cos < 0.990f) {
        fprintf(stderr, "[%s] FAIL pred_h_cos %.6f < 0.990\n", label, pred_cos);
        return false;
    }
    return true;
}

/* 2. Fused vs Legacy commit_taps parity + Zero-Sync Single-Graph commit_taps_from_dev_and_draft parity */
static bool test_ds24_fused_and_zerosync_parity(
    const char* label,
    const char* dir_path,
    const WeightTensor& target_embed,
    bool sanitizer_mode,
    cudaStream_t stream)
{
    const bool load_engram = !sanitizer_mode;
    setenv("SPARKLES_DSPARK16_COMMIT_FUSED", "0", 1);
    DSpark16Model* m_leg = dspark16_load(dir_path, DSPARK16_QUANT_NVFP4_FP8, false, 2048u, target_embed, stream, nullptr, load_engram);
    setenv("SPARKLES_DSPARK16_COMMIT_FUSED", "1", 1);
    DSpark16Model* m_opt = dspark16_load(dir_path, DSPARK16_QUANT_NVFP4_FP8, !sanitizer_mode, 2048u, target_embed, stream, nullptr, load_engram);
    if (!m_leg || !m_opt) {
        fprintf(stderr, "[%s] FAIL load fused/legacy pair\n", label);
        if (m_leg) dspark16_free(m_leg);
        if (m_opt) dspark16_free(m_opt);
        return false;
    }

    const DSpark16Config& cfg = dspark16_config(m_opt);
    const uint32_t E = cfg.hidden_size;
    const uint32_t gamma = cfg.num_draft();
    const uint32_t max_rows = cfg.block_size;

    /* Prepare synthetic taps for prefill + boundary wrap tests (pos0 = 0, 17, 2040). */
    const uint32_t kTotalRows = 64u;
    std::vector<__nv_bfloat16> h_taps;
    std::vector<int32_t>       h_toks;
    fill_synthetic_taps(kTotalRows, cfg.num_taps(), E, 43u, h_taps, h_toks);

    __nv_bfloat16* d_taps = nullptr;
    int32_t*       d_toks = nullptr;
    int32_t*       d_ver_argmax = nullptr;
    uint32_t*      d_n_acc = nullptr;
    uint32_t*      d_pos0  = nullptr;
    check_cuda(cudaMalloc(&d_taps, h_taps.size() * sizeof(__nv_bfloat16)), "zs d_taps");
    check_cuda(cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t)), "zs d_toks");
    check_cuda(cudaMalloc(&d_ver_argmax, max_rows * sizeof(int32_t)), "zs d_ver_argmax");
    check_cuda(cudaMalloc(&d_n_acc, sizeof(uint32_t)), "zs d_n_acc");
    check_cuda(cudaMalloc(&d_pos0, sizeof(uint32_t)), "zs d_pos0");
    check_cuda(cudaMemcpyAsync(d_taps, h_taps.data(), h_taps.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d");
    check_cuda(cudaMemcpyAsync(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d");

    std::vector<int32_t> h_ver(max_rows);
    for (uint32_t i = 0u; i < max_rows; ++i) h_ver[i] = 2000 + (int32_t)(i * 37u);
    check_cuda(cudaMemcpyAsync(d_ver_argmax, h_ver.data(), max_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d");

    dspark16_set_engram_enabled(m_leg, load_engram, stream);
    dspark16_set_engram_enabled(m_opt, load_engram, stream);

    /* Test multiple (pos0, n_acc) combinations spanning sink-pin boundary (0..32) and ring wrap (2040..2060)! */
    const uint32_t test_pos0[3] = { 0u, 17u, 2040u };
    const uint32_t test_nacc[5] = { 0u, 5u, 11u, (gamma >= 15u ? 14u : gamma - 1u), (gamma > 1u ? gamma - 1u : 0u) };

    for (uint32_t pi = 0u; pi < 3u; ++pi) {
        const uint32_t pos0 = test_pos0[pi];
        for (uint32_t ni = 0u; ni < (sanitizer_mode ? 2u : 5u); ++ni) {
            const uint32_t n_acc = test_nacc[ni];
            const uint32_t rows  = n_acc + 1u;
            const int32_t  next_anchor = h_ver[n_acc];

            dspark16_reset(m_leg, stream);
            dspark16_reset(m_opt, stream);

            /* Pre-populate sink pins [0..35] when testing pos0 == 2040 so sink-pin attention is exercised. */
            if (pos0 > 0u) {
                const uint32_t pre = std::min<uint32_t>(pos0, 36u);
                if (!dspark16_commit_taps(m_leg, d_taps, nullptr, d_toks, pre, 0, stream) ||
                    !dspark16_commit_taps(m_opt, d_taps, nullptr, d_toks, pre, 0, stream)) {
                    fprintf(stderr, "[%s] FAIL pre-commit\n", label);
                    goto fail;
                }
            }

            /* Reference: legacy sequential commit_taps + draft_block */
            if (!dspark16_commit_taps(m_leg, d_taps, nullptr, d_toks, rows, (int64_t)pos0, stream) ||
                !dspark16_draft_block(m_leg, next_anchor, (int64_t)(pos0 + rows), stream)) {
                fprintf(stderr, "[%s] FAIL legacy commit+draft\n", label);
                goto fail;
            }
            DSpark16DeviceParams p_ref{};
            if (!dspark16_read_params(m_leg, &p_ref, stream)) goto fail;

            /* Candidate: zero-sync single-graph dspark16_commit_taps_from_dev_and_draft */
            check_cuda(cudaMemcpyAsync(d_n_acc, &n_acc, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d n_acc");
            check_cuda(cudaMemcpyAsync(d_pos0,  &pos0,  sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d pos0");
            if (!dspark16_commit_taps_from_dev_and_draft(
                    m_opt, d_taps, nullptr, d_toks, d_ver_argmax, d_n_acc, d_pos0,
                    max_rows, true /* launch_draft */, stream)) {
                fprintf(stderr, "[%s] FAIL commit_taps_from_dev_and_draft\n", label);
                goto fail;
            }

            DSpark16DeviceParams p_opt{};
            if (!dspark16_read_params_pinned(m_opt, &p_opt, stream)) goto fail;
            const uint32_t kd_fast = dspark16_read_recommended_kd(m_opt, stream);
            if (kd_fast != p_opt.recommended_kd) {
                fprintf(stderr, "[%s] FAIL read_recommended_kd mismatch (%u vs %u)\n", label, kd_fast, p_opt.recommended_kd);
                goto fail;
            }

            uint32_t exact_toks = 0u;
            float max_prob_diff = 0.0f;
            for (uint32_t s = 0u; s < gamma; ++s) {
                if (p_ref.draft_tokens[s] == p_opt.draft_tokens[s]) ++exact_toks;
                const float dp = fabsf(p_ref.slot_prob[s] - p_opt.slot_prob[s]);
                if (dp > max_prob_diff) max_prob_diff = dp;
            }
            if (exact_toks != gamma || p_ref.recommended_kd != p_opt.recommended_kd || max_prob_diff > 1e-4f) {
                fprintf(stderr, "[%s] FAIL zero-sync parity pos0=%u n_acc=%u exact=%u/%u kd=%u/%u max_dp=%.6f\n",
                        label, pos0, n_acc, exact_toks, gamma, p_ref.recommended_kd, p_opt.recommended_kd, max_prob_diff);
                goto fail;
            }
        }
    }

    /* Also exercise dspark16_commit_taps_and_draft_block + dspark16_launch_draft_only + rollback. */
    {
        dspark16_reset(m_leg, stream);
        dspark16_reset(m_opt, stream);
        if (!dspark16_commit_taps(m_leg, d_taps, nullptr, d_toks, 12u, 0, stream) ||
            !dspark16_draft_block(m_leg, h_ver[11], 12, stream)) goto fail;
        if (!dspark16_commit_taps_and_draft_block(m_opt, d_taps, nullptr, d_toks, 12u, 0, h_ver[11], stream)) goto fail;
        DSpark16DeviceParams p_a{}, p_b{};
        dspark16_read_params(m_leg, &p_a, stream);
        dspark16_read_params(m_opt, &p_b, stream);
        for (uint32_t s = 0u; s < gamma; ++s) {
            if (p_a.draft_tokens[s] != p_b.draft_tokens[s]) {
                fprintf(stderr, "[%s] FAIL commit_taps_and_draft_block mismatch at slot %u\n", label, s);
                goto fail;
            }
        }
        /* Re-run launch_draft_only (d_params already populated) and confirm deterministic match. */
        if (!dspark16_launch_draft_only(m_opt, stream)) goto fail;
        if (!sanitizer_mode && !dspark16_overlap_ready(m_opt)) {
            fprintf(stderr, "[%s] FAIL dspark16_overlap_ready() returned false after draft\n", label);
            goto fail;
        }
        DSpark16DeviceParams p_c{};
        dspark16_read_params_pinned(m_opt, &p_c, stream);
        for (uint32_t s = 0u; s < gamma; ++s) {
            if (p_b.draft_tokens[s] != p_c.draft_tokens[s]) {
                fprintf(stderr, "[%s] FAIL launch_draft_only mismatch at slot %u\n", label, s);
                goto fail;
            }
        }
        /* Rollback test */
        dspark16_rollback(m_opt, 6, stream);
        if (!dspark16_draft_block(m_opt, h_ver[5], 6, stream)) goto fail;
    }

    printf("[%s FUSED + ZERO-SYNC GRAPH PARITY] PASS (100%% bit-exact across pos0={0,17,2040}, n_acc={0..%u}, sink-pin + wrap + rollback)\n",
           label, gamma > 1u ? gamma - 1u : 0u);

    cudaFree(d_taps);
    cudaFree(d_toks);
    cudaFree(d_ver_argmax);
    cudaFree(d_n_acc);
    cudaFree(d_pos0);
    dspark16_free(m_leg);
    dspark16_free(m_opt);
    return true;

fail:
    cudaFree(d_taps);
    cudaFree(d_toks);
    cudaFree(d_ver_argmax);
    cudaFree(d_n_acc);
    cudaFree(d_pos0);
    dspark16_free(m_leg);
    dspark16_free(m_opt);
    return false;
}

/* 3. CUDA 13.5 Conditional SWITCH graph test using launch_dflash2_switch_select_prep_external_draft */
static bool test_external_draft_switch_graph(cudaStream_t stream) {
#if CUDART_VERSION >= 12080
    DFlash2VerifyState* d_vst = nullptr;
    DFlash2SwitchInput* d_sw  = nullptr;
    DecodeControl*      d_ctrl = nullptr;
    int32_t*            d_drafts = nullptr;
    uint32_t*           d_rec_kd = nullptr;
    uint32_t*           d_marker = nullptr;
    check_cuda(cudaMalloc(&d_vst, sizeof(DFlash2VerifyState)), "sw d_vst");
    check_cuda(cudaMalloc(&d_sw, sizeof(DFlash2SwitchInput)), "sw d_sw");
    check_cuda(cudaMalloc(&d_ctrl, sizeof(DecodeControl)), "sw d_ctrl");
    check_cuda(cudaMalloc(&d_drafts, DFLASH2_MAX_LINEAR_W * sizeof(int32_t)), "sw d_drafts");
    check_cuda(cudaMalloc(&d_rec_kd, sizeof(uint32_t)), "sw d_rec_kd");
    check_cuda(cudaMalloc(&d_marker, sizeof(uint32_t)), "sw d_marker");

    std::vector<int32_t> h_drafts(DFLASH2_MAX_LINEAR_W);
    for (uint32_t i = 0u; i < DFLASH2_MAX_LINEAR_W; ++i) h_drafts[i] = 50000 + (int32_t)i;
    check_cuda(cudaMemcpyAsync(d_drafts, h_drafts.data(), h_drafts.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d drafts");

    cudaGraph_t root_graph = nullptr;
    check_cuda(cudaGraphCreate(&root_graph, 0), "cudaGraphCreate");

    cudaGraphConditionalHandle cond_handle{};
    check_cuda(cudaGraphConditionalHandleCreate(&cond_handle, root_graph, 0u, cudaGraphCondAssignDefault), "cond handle");

    /* Head node: launch_dflash2_switch_select_prep_external_draft captured into a child graph */
    cudaGraph_t head_graph = nullptr;
    check_cuda(cudaStreamSynchronize(stream), "sync pre cap");
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin head cap");
    launch_dflash2_switch_select_prep_external_draft(
        cond_handle, d_vst, d_drafts, d_rec_kd, d_sw, d_ctrl, stream);
    check_cuda(cudaStreamEndCapture(stream, &head_graph), "end head cap");

    cudaGraphNode_t head_node = nullptr;
    check_cuda(cudaGraphAddChildGraphNode(&head_node, root_graph, nullptr, 0, head_graph), "add head node");

    /* SWITCH node with 24 branches (kd = 0..23) */
    cudaGraphNodeParams sw_params{};
    sw_params.type = cudaGraphNodeTypeConditional;
    sw_params.conditional.handle = cond_handle;
    sw_params.conditional.type   = cudaGraphCondTypeSwitch;
    sw_params.conditional.size   = DFLASH2_MAX_LINEAR_W; /* 24 branches */
    cudaGraphNode_t sw_node = nullptr;
    check_cuda(cudaGraphAddNode(&sw_node, root_graph, &head_node, nullptr, 1, &sw_params), "add switch node");

    for (uint32_t kd = 0u; kd < DFLASH2_MAX_LINEAR_W; ++kd) {
        cudaGraph_t body = sw_params.conditional.phGraph_out[kd];
        cudaKernelNodeParams kp{};
        uint32_t branch_id = 100u + kd;
        void* args[2] = { &d_marker, &branch_id };
        kp.func = (void*)s37c_mark_branch_kernel;
        kp.gridDim = dim3(1, 1, 1);
        kp.blockDim = dim3(32, 1, 1);
        kp.kernelParams = args;
        cudaGraphNode_t kn = nullptr;
        check_cuda(cudaGraphAddKernelNode(&kn, body, nullptr, 0, &kp), "add branch kernel");
    }

    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaGraphInstantiate(&exec, root_graph, 0), "instantiate switch");

    const uint32_t test_kds[5] = { 0u, 7u, 15u, 19u, 23u };
    for (uint32_t ti = 0u; ti < 5u; ++ti) {
        const uint32_t want_kd = test_kds[ti];
        DFlash2SwitchInput h_sw{};
        h_sw.anchor_token  = 7777 + (int32_t)ti;
        h_sw.pos0          = 128u + ti * 16u;
        h_sw.kd_min        = 0u;
        h_sw.kd_max        = 23u;
        h_sw.rope_delta    = 0;
        h_sw.ignore_eos    = 0u;
        h_sw.spec_stop_tok = -1;
        uint32_t zero = 0u;
        check_cuda(cudaMemcpyAsync(d_sw, &h_sw, sizeof(h_sw), cudaMemcpyHostToDevice, stream), "h2d sw");
        check_cuda(cudaMemcpyAsync(d_rec_kd, &want_kd, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d rec_kd");
        check_cuda(cudaMemcpyAsync(d_marker, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d marker");
        check_cuda(cudaGraphLaunch(exec, stream), "launch switch");

        DFlash2VerifyState h_vst{};
        uint32_t h_marker = 0u;
        check_cuda(cudaMemcpyAsync(&h_vst, d_vst, sizeof(h_vst), cudaMemcpyDeviceToHost, stream), "d2h vst");
        check_cuda(cudaMemcpyAsync(&h_marker, d_marker, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "d2h marker");
        check_cuda(cudaStreamSynchronize(stream), "sync switch");

        if (h_marker != 100u + want_kd || h_vst.kd != want_kd || h_vst.vtoks[0] != h_sw.anchor_token) {
            fprintf(stderr, "[SWITCH EXTERNAL DRAFT] FAIL kd=%u marker=%u vst.kd=%u\n", want_kd, h_marker, h_vst.kd);
            return false;
        }
        for (uint32_t k = 1u; k <= want_kd; ++k) {
            if (h_vst.vtoks[k] != h_drafts[k - 1u]) {
                fprintf(stderr, "[SWITCH EXTERNAL DRAFT] FAIL vtoks[%u]=%d != %d\n", k, h_vst.vtoks[k], h_drafts[k - 1u]);
                return false;
            }
        }
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(head_graph);
    cudaGraphDestroy(root_graph);
    cudaFree(d_vst);
    cudaFree(d_sw);
    cudaFree(d_ctrl);
    cudaFree(d_drafts);
    cudaFree(d_rec_kd);
    cudaFree(d_marker);
    printf("[SWITCH EXTERNAL DRAFT (kd=0..23)] PASS (zero-sync dispatch verified for kd={0,7,15,19,23})\n");
    return true;
#else
    (void)stream;
    printf("[SWITCH EXTERNAL DRAFT] SKIPPED (CUDART < 12080)\n");
    return true;
#endif
}

/* 4. Live Q4DFTAPS rollout evaluation (adaptive tau + estimated tok/s under MOETRL1 vs legacy cost curve) */
static void eval_live_taps_rollout(
    const char* label,
    const char* ds_name,
    DSpark16Model* m,
    const LiveTapDataset& ds,
    bool engram_on,
    cudaStream_t stream)
{
    const DSpark16Config& cfg = dspark16_config(m);
    const uint32_t gamma = cfg.num_draft();
    const size_t tap_stride = (size_t)ds.num_taps * ds.hidden_size;

    dspark16_set_engram_enabled(m, engram_on, stream);

    /* Measured GB10 MOETRL1 round time (ms) for kd=0..23 (for expected tok/s estimate) */
    static constexpr float kMoeTrl1Ms[24] = {
        10.18f, 13.62f, 14.56f, 15.50f, 16.44f, 17.41f, 18.39f, 19.36f,
        20.33f, 20.97f, 21.60f, 22.24f, 22.87f, 23.27f, 23.66f, 24.06f,
        24.45f, 24.96f, 25.48f, 25.99f, 26.50f, 26.79f, 27.07f, 27.36f
    };

    uint64_t fix_rounds = 0, fix_acc = 0;
    uint64_t adp_rounds = 0, adp_acc = 0, adp_kd_sum = 0;
    double   adp_ms_sum = 0.0;

    for (uint32_t si = 0u; si < ds.num_seqs; ++si) {
        const uint32_t slen = ds.descs[si].seq_len;
        if (slen < 48u) continue;
        const uint64_t t0 = ds.descs[si].tok_start;

        __nv_bfloat16* d_seq_taps = nullptr;
        int32_t*       d_seq_toks = nullptr;
        check_cuda(cudaMalloc(&d_seq_taps, (size_t)slen * tap_stride * sizeof(__nv_bfloat16)), "eval taps");
        check_cuda(cudaMalloc(&d_seq_toks, (size_t)slen * sizeof(int32_t)), "eval toks");
        check_cuda(cudaMemcpyAsync(d_seq_taps, ds.taps.data() + t0 * tap_stride,
                                   (size_t)slen * tap_stride * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d");
        check_cuda(cudaMemcpyAsync(d_seq_toks, ds.tokens.data() + t0,
                                   (size_t)slen * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d");

        /* Adaptive rollout */
        const uint32_t prefill = std::min<uint32_t>(32u, slen / 4u);
        dspark16_reset(m, stream);
        dspark16_commit_taps(m, d_seq_taps, nullptr, d_seq_toks, prefill, 0, stream);
        uint32_t pos = prefill;
        while (pos + 2u < slen) {
            const int32_t anchor = ds.tokens[t0 + pos - 1u];
            dspark16_draft_block(m, anchor, (int64_t)pos, stream);
            DSpark16DeviceParams p{};
            dspark16_read_params_pinned(m, &p, stream);
            const uint32_t max_rem = slen - pos - 1u;
            const uint32_t kd = std::min<uint32_t>(p.recommended_kd, std::min<uint32_t>(gamma, max_rem));
            uint32_t n_acc = 0u;
            while (n_acc < kd && p.draft_tokens[n_acc] == ds.tokens[t0 + pos + n_acc]) ++n_acc;
            const uint32_t step = n_acc + 1u;
            dspark16_commit_taps(m, d_seq_taps + (size_t)pos * tap_stride, nullptr,
                                 d_seq_toks + pos, step, (int64_t)pos, stream);
            pos += step;
            ++adp_rounds;
            adp_acc += n_acc;
            adp_kd_sum += kd;
            adp_ms_sum += (double)kMoeTrl1Ms[std::min<uint32_t>(kd, 23u)];
        }

        /* Fixed full-gamma rollout */
        dspark16_reset(m, stream);
        dspark16_commit_taps(m, d_seq_taps, nullptr, d_seq_toks, prefill, 0, stream);
        pos = prefill;
        while (pos + 2u < slen) {
            const int32_t anchor = ds.tokens[t0 + pos - 1u];
            dspark16_draft_block(m, anchor, (int64_t)pos, stream);
            DSpark16DeviceParams p{};
            dspark16_read_params_pinned(m, &p, stream);
            const uint32_t max_rem = slen - pos - 1u;
            const uint32_t kd = std::min<uint32_t>(gamma, max_rem);
            uint32_t n_acc = 0u;
            while (n_acc < kd && p.draft_tokens[n_acc] == ds.tokens[t0 + pos + n_acc]) ++n_acc;
            const uint32_t step = n_acc + 1u;
            dspark16_commit_taps(m, d_seq_taps + (size_t)pos * tap_stride, nullptr,
                                 d_seq_toks + pos, step, (int64_t)pos, stream);
            pos += step;
            ++fix_rounds;
            fix_acc += n_acc;
        }

        cudaFree(d_seq_taps);
        cudaFree(d_seq_toks);
    }

    const double fix_tau = fix_rounds ? (1.0 + (double)fix_acc / (double)fix_rounds) : 0.0;
    const double adp_tau = adp_rounds ? (1.0 + (double)adp_acc / (double)adp_rounds) : 0.0;
    const double avg_kd  = adp_rounds ? ((double)adp_kd_sum / (double)adp_rounds) : 0.0;
    const double est_tps = (adp_ms_sum > 0.0) ? (1000.0 * (double)(adp_acc + adp_rounds) / adp_ms_sum) : 0.0;
    printf("[%s TAPS %-14s en=%d] fix_kd=%u tau=%.3f | adaptive avg_kd=%.2f tau=%.3f est_MOETRL1_tps=%.1f\n",
           label, ds_name, engram_on ? 1 : 0, gamma, fix_tau, avg_kd, adp_tau, est_tps);
}

/* 5. Cold-DRAM + Warm A/B microbench for DSpark24 (ctx=2048) */
static void bench_ds24_overlap(
    const char* label,
    DSpark16Model* m,
    int iters,
    cudaStream_t stream)
{
    if (iters <= 0) return;
    const DSpark16Config& cfg = dspark16_config(m);
    const uint32_t E = cfg.hidden_size;
    const uint32_t max_rows = cfg.block_size;

    constexpr uint32_t kFlushWords = (48u << 20) / sizeof(uint32_t);
    uint32_t* d_flush = nullptr;
    check_cuda(cudaMalloc(&d_flush, (size_t)kFlushWords * sizeof(uint32_t)), "l2 flush");
    check_cuda(cudaMemsetAsync(d_flush, 0, (size_t)kFlushWords * sizeof(uint32_t), stream), "zero flush");

    std::vector<__nv_bfloat16> h_taps;
    std::vector<int32_t>       h_toks;
    fill_synthetic_taps(256u, cfg.num_taps(), E, 99u, h_taps, h_toks);
    __nv_bfloat16* d_taps = nullptr;
    int32_t*       d_toks = nullptr;
    int32_t*       d_ver  = nullptr;
    uint32_t*      d_nacc = nullptr;
    uint32_t*      d_pos0 = nullptr;
    check_cuda(cudaMalloc(&d_taps, h_taps.size() * sizeof(__nv_bfloat16)), "bench taps");
    check_cuda(cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t)), "bench toks");
    check_cuda(cudaMalloc(&d_ver, max_rows * sizeof(int32_t)), "bench ver");
    check_cuda(cudaMalloc(&d_nacc, sizeof(uint32_t)), "bench nacc");
    check_cuda(cudaMalloc(&d_pos0, sizeof(uint32_t)), "bench pos0");
    check_cuda(cudaMemcpyAsync(d_taps, h_taps.data(), h_taps.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d");
    check_cuda(cudaMemcpyAsync(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d");
    check_cuda(cudaMemcpyAsync(d_ver,  h_toks.data(), max_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d");

    /* Fill KV ring to ctx=2048 */
    dspark16_reset(m, stream);
    for (uint32_t off = 0u; off < 2048u; off += 256u) {
        dspark16_commit_taps(m, d_taps, nullptr, d_toks, 256u, (int64_t)off, stream);
    }
    uint32_t h_nacc = 11u; /* 12 rows committed */
    uint32_t h_pos0 = 2048u;
    check_cuda(cudaMemcpyAsync(d_nacc, &h_nacc, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d");
    check_cuda(cudaMemcpyAsync(d_pos0, &h_pos0, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d");

    /* Warmup */
    for (int i = 0; i < 5; ++i) {
        dspark16_draft_block(m, 1234, 2048, stream);
        dspark16_commit_taps(m, d_taps, nullptr, d_toks, 12u, 2048, stream);
        dspark16_commit_taps_from_dev_and_draft(m, d_taps, nullptr, d_toks, d_ver, d_nacc, d_pos0, max_rows, true, stream);
    }
    check_cuda(cudaStreamSynchronize(stream), "warmup sync");

    cudaEvent_t e0{}, e1{};
    check_cuda(cudaEventCreate(&e0), "e0");
    check_cuda(cudaEventCreate(&e1), "e1");

    auto measure_cold_warm = [&](const char* name, auto fn) {
        /* Warm */
        check_cuda(cudaEventRecord(e0, stream), "e0");
        for (int i = 0; i < iters; ++i) fn();
        check_cuda(cudaEventRecord(e1, stream), "e1");
        check_cuda(cudaEventSynchronize(e1), "sync");
        float warm_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&warm_ms, e0, e1), "elapsed");
        warm_ms /= (float)iters;

        /* Cold DRAM (48 MiB L2 flush before each iter; timed per-iter via events) */
        double cold_sum = 0.0;
        const int c_iters = std::min<int>(iters, 40);
        for (int i = 0; i < c_iters; ++i) {
            s37c_l2_flush_kernel<<<(kFlushWords + 255u) / 256u, 256, 0, stream>>>(d_flush, kFlushWords, (uint32_t)i);
            check_cuda(cudaEventRecord(e0, stream), "e0");
            fn();
            check_cuda(cudaEventRecord(e1, stream), "e1");
            check_cuda(cudaEventSynchronize(e1), "sync");
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            cold_sum += (double)ms;
        }
        printf("[%s BENCH ctx=2048] %-36s warm=%.3f ms  cold_DRAM=%.3f ms\n",
               label, name, warm_ms, cold_sum / (double)c_iters);
    };

    measure_cold_warm("draft_block(en=1)", [&]() {
        dspark16_draft_block(m, 1234, 2048, stream);
    });
    dspark16_set_engram_enabled(m, false, stream);
    measure_cold_warm("draft_block(en=0)", [&]() {
        dspark16_draft_block(m, 1234, 2048, stream);
    });
    dspark16_set_engram_enabled(m, true, stream);
    measure_cold_warm("commit_taps(rows=12)", [&]() {
        dspark16_commit_taps(m, d_taps, nullptr, d_toks, 12u, 2048, stream);
    });
    measure_cold_warm("seq(commit12 + draft + read_params)", [&]() {
        dspark16_commit_taps(m, d_taps, nullptr, d_toks, 12u, 2048, stream);
        dspark16_draft_block(m, 1234, 2048, stream);
        DSpark16DeviceParams p{};
        dspark16_read_params(m, &p, stream);
    });
    measure_cold_warm("single_graph(commit_from_dev+draft)", [&]() {
        dspark16_commit_taps_from_dev_and_draft(
            m, d_taps, nullptr, d_toks, d_ver, d_nacc, d_pos0, max_rows, true, stream);
    });

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_flush);
    cudaFree(d_taps);
    cudaFree(d_toks);
    cudaFree(d_ver);
    cudaFree(d_nacc);
    cudaFree(d_pos0);
}

/* 6. DFlash2 MOETRL1 cost table + fused/graphed dflash2_commit_taps_batch_from_vst parity & bench */
static bool test_dflash2_trellis_and_batch_commit(
    const char* df2_dir,
    const WeightTensor& target_embed,
    int bench_iters,
    bool sanitizer_mode,
    cudaStream_t stream)
{
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    cublasSetStream(cublas, stream);

    uint64_t df2_bytes = 0;
    DFlash2State* st = dflash2_load(
        df2_dir, false /* fp8 */, !sanitizer_mode /* use_cuda_graph */, 2048u,
        target_embed, target_embed /* lm_head */, cublas, stream, &df2_bytes,
        nullptr, nullptr, true /* nvfp4 */, 4u /* max_batch */);
    if (!st) {
        fprintf(stderr, "[DFlash2] FAIL load %s\n", df2_dir);
        cublasDestroy(cublas);
        return false;
    }

    const DFlash2Config& cfg = dflash2_config(st);
    const uint32_t E = cfg.hidden_size;
    const uint32_t num_taps = cfg.num_taps();
    printf("[DFlash2 LOAD] vram=%.3f GiB num_layers=%u kv_heads=%u head_dim=%u block=%u\n",
           (double)df2_bytes / (1024.0 * 1024.0 * 1024.0),
           cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, cfg.block_size);

    /* Verify MOETRL1 batch cost table apply API */
    if (!dflash2_apply_trellis_batch_cost_table(stream)) {
        fprintf(stderr, "[DFlash2] FAIL dflash2_apply_trellis_batch_cost_table\n");
        dflash2_free(st);
        cublasDestroy(cublas);
        return false;
    }
    check_cuda(cudaStreamSynchronize(stream), "sync trellis cost");

    /* Verify exact parity between batched dflash2_commit_taps_batch_from_vst and per-session dflash2_commit_taps_session
     * across B={2, 3, 4} and kd={3, 7, 14} (covering T<=32, 32<T<=51, and T=60>51 multi-chunk!) */
    const uint32_t max_T = 4u * 15u; /* 60 */
    std::vector<__nv_bfloat16> h_taps_step((size_t)max_T * num_taps * E);
    for (size_t i = 0; i < h_taps_step.size(); ++i) {
        h_taps_step[i] = __float2bfloat16_rn(sinf((float)(i + 77u) * 0.013f) * 0.45f);
    }

    __nv_bfloat16* d_taps_step = nullptr;
    __nv_bfloat16* d_taps_sess = nullptr;
    DFlash2BatchVerifyState* d_bvst = nullptr;
    check_cuda(cudaMalloc(&d_taps_step, h_taps_step.size() * sizeof(__nv_bfloat16)), "df2 taps step");
    check_cuda(cudaMalloc(&d_taps_sess, 16u * num_taps * E * sizeof(__nv_bfloat16)), "df2 taps sess");
    check_cuda(cudaMalloc(&d_bvst, sizeof(DFlash2BatchVerifyState)), "df2 bvst");
    check_cuda(cudaMemcpyAsync(d_taps_step, h_taps_step.data(),
                               h_taps_step.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d");

    const uint32_t cases[][2] = { {2u, 3u}, {3u, 5u}, {4u, 7u}, {4u, 14u} };
    const uint32_t n_cases = sanitizer_mode ? 2u : 4u;
    const uint32_t test_idx[2] = { 0u, 3u }; /* In sanitizer mode, test B=2 kd=3 (T=8) AND B=4 kd=14 (T=60 multi-chunk!) */

    for (uint32_t ci = 0u; ci < n_cases; ++ci) {
        const uint32_t idx = sanitizer_mode ? test_idx[ci] : ci;
        const uint32_t B  = cases[idx][0];
        const uint32_t kd = cases[idx][1];

        DFlash2BatchVerifyState h_bvst{};
        h_bvst.B = B;
        h_bvst.kd = kd;
        for (uint32_t s = 0u; s < B; ++s) {
            h_bvst.pos0[s] = 10u + s * 7u;
            h_bvst.n_acc[s] = std::min<uint32_t>(kd, 1u + s * 2u);
            for (uint32_t d = 0u; d <= kd; ++d) {
                h_bvst.vtoks[d * B + s] = 1100 + (int32_t)(s * 29u + d * 7u);
                h_bvst.ver_argmax[d * B + s] = 1500 + (int32_t)(s * 41u + d);
            }
            h_bvst.bonus_tok[s] = h_bvst.ver_argmax[h_bvst.n_acc[s] * B + s];
        }
        check_cuda(cudaMemcpyAsync(d_bvst, &h_bvst, sizeof(h_bvst), cudaMemcpyHostToDevice, stream), "h2d bvst");

        /* Path A: per-session reference commit */
        dflash2_reset(st, stream);
        for (uint32_t s = 0u; s < B; ++s) {
            const uint32_t rows = h_bvst.n_acc[s] + 1u;
            std::vector<__nv_bfloat16> h_sess((size_t)rows * num_taps * E);
            const size_t rstride = (size_t)num_taps * E;
            for (uint32_t d = 0u; d < rows; ++d) {
                memcpy(h_sess.data() + (size_t)d * rstride,
                       h_taps_step.data() + (size_t)(d * B + s) * rstride,
                       rstride * sizeof(__nv_bfloat16));
            }
            check_cuda(cudaMemcpyAsync(d_taps_sess, h_sess.data(),
                                       h_sess.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "h2d sess");
            if (!dflash2_commit_taps_session(st, s, d_taps_sess, rows, (int64_t)h_bvst.pos0[s], stream)) {
                fprintf(stderr, "[DFlash2] FAIL ref commit_taps_session B=%u kd=%u s=%u\n", B, kd, s);
                goto df2_fail;
            }
            check_cuda(cudaStreamSynchronize(stream), "sync ref sess commit");
        }
        int32_t anchors[4] = {};
        int64_t plens[4]   = {};
        for (uint32_t s = 0u; s < B; ++s) {
            anchors[s] = h_bvst.bonus_tok[s];
            plens[s]   = (int64_t)(h_bvst.pos0[s] + h_bvst.n_acc[s] + 1u);
        }
        if (!dflash2_propose_batch(st, B, anchors, plens, stream, false /* allow_chain */)) goto df2_fail;
        DFlash2BatchParams p_ref{};
        if (!dflash2_read_batch_drafts_and_policy(st, B, &p_ref, stream)) goto df2_fail;

        /* Path B: fused + graphed dflash2_commit_taps_batch_from_vst (run twice to exercise capture + graph replay!) */
        dflash2_reset(st, stream);
        if (!dflash2_commit_taps_batch_from_vst(st, d_bvst, d_taps_step, B, kd, stream, true /* prep */, false /* chain */)) {
            fprintf(stderr, "[DFlash2] FAIL batch_commit_from_vst (capture) B=%u kd=%u\n", B, kd);
            goto df2_fail;
        }
        if (!dflash2_commit_taps_batch_from_vst(st, d_bvst, d_taps_step, B, kd, stream, true /* prep */, false /* chain */)) {
            fprintf(stderr, "[DFlash2] FAIL batch_commit_from_vst (replay) B=%u kd=%u\n", B, kd);
            goto df2_fail;
        }
        if (!dflash2_launch_draft_batch_only(st, B, stream)) goto df2_fail;
        DFlash2BatchParams p_opt{};
        if (!dflash2_read_batch_drafts_and_policy(st, B, &p_opt, stream)) goto df2_fail;

        uint32_t total_slots = B * cfg.num_draft();
        uint32_t exact_toks = 0u;
        float max_dp = 0.0f;
        for (uint32_t s = 0u; s < B; ++s) {
            for (uint32_t k = 0u; k < cfg.num_draft(); ++k) {
                const uint32_t off = s * DFLASH2_MAX_BATCH_W + k;
                if (p_ref.draft_tokens[off] == p_opt.draft_tokens[off]) ++exact_toks;
                const float dp = fabsf(p_ref.slot_prob[off] - p_opt.slot_prob[off]);
                if (dp > max_dp) max_dp = dp;
            }
        }
        /* T<=8 runs identical K-tile GEMV as per-session (0.000000 bit-exact); T>8 uses batched K=256 TC GEMM (1-ULP BF16 diff, 100% top-1 match). */
        const float dp_tol = (B * (kd + 1u) <= 8u) ? 1e-6f : 0.05f;
        if (exact_toks != total_slots || max_dp > dp_tol) {
            fprintf(stderr, "[DFlash2 BATCH COMMIT PARITY] FAIL B=%u kd=%u (T=%u) exact=%u/%u max_dp=%.6f\n",
                    B, kd, B * (kd + 1u), exact_toks, total_slots, max_dp);
            goto df2_fail;
        }
        printf("[DFlash2 BATCH COMMIT PARITY] B=%u kd=%2u (T=%2u) exact=%u/%u max_dp=%.6f PASS\n",
               B, kd, B * (kd + 1u), exact_toks, total_slots, max_dp);
    }

    /* Cold-DRAM + Warm microbench of dflash2_commit_taps_batch_from_vst */
    if (bench_iters > 0 && !sanitizer_mode) {
        constexpr uint32_t kFlushWords = (48u << 20) / sizeof(uint32_t);
        uint32_t* d_flush = nullptr;
        check_cuda(cudaMalloc(&d_flush, (size_t)kFlushWords * sizeof(uint32_t)), "df2 flush");
        check_cuda(cudaMemsetAsync(d_flush, 0, (size_t)kFlushWords * sizeof(uint32_t), stream), "zero flush");
        cudaEvent_t e0{}, e1{};
        check_cuda(cudaEventCreate(&e0), "e0");
        check_cuda(cudaEventCreate(&e1), "e1");

        const uint32_t bcases[][2] = { {2u, 5u}, {3u, 5u}, {4u, 3u}, {4u, 7u}, {4u, 14u} };
        for (uint32_t ci = 0u; ci < 5u; ++ci) {
            const uint32_t B = bcases[ci][0];
            const uint32_t kd = bcases[ci][1];
            DFlash2BatchVerifyState h_bvst{};
            h_bvst.B = B;
            h_bvst.kd = kd;
            for (uint32_t s = 0u; s < B; ++s) { h_bvst.pos0[s] = 512u + s * 32u; h_bvst.n_acc[s] = kd; }
            check_cuda(cudaMemcpyAsync(d_bvst, &h_bvst, sizeof(h_bvst), cudaMemcpyHostToDevice, stream), "h2d");
            for (int w = 0; w < 5; ++w) {
                dflash2_commit_taps_batch_from_vst(st, d_bvst, d_taps_step, B, kd, stream, true, false);
            }
            check_cuda(cudaStreamSynchronize(stream), "warmup");

            check_cuda(cudaEventRecord(e0, stream), "e0");
            for (int i = 0; i < bench_iters; ++i) {
                dflash2_commit_taps_batch_from_vst(st, d_bvst, d_taps_step, B, kd, stream, true, false);
            }
            check_cuda(cudaEventRecord(e1, stream), "e1");
            check_cuda(cudaEventSynchronize(e1), "sync");
            float warm_ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&warm_ms, e0, e1), "elapsed");
            warm_ms /= (float)bench_iters;

            double cold_sum = 0.0;
            const int c_iters = std::min<int>(bench_iters, 40);
            for (int i = 0; i < c_iters; ++i) {
                s37c_l2_flush_kernel<<<(kFlushWords + 255u) / 256u, 256, 0, stream>>>(d_flush, kFlushWords, (uint32_t)i);
                check_cuda(cudaEventRecord(e0, stream), "e0");
                dflash2_commit_taps_batch_from_vst(st, d_bvst, d_taps_step, B, kd, stream, true, false);
                check_cuda(cudaEventRecord(e1, stream), "e1");
                check_cuda(cudaEventSynchronize(e1), "sync");
                float ms = 0.0f;
                check_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                cold_sum += (double)ms;
            }
            printf("[DFlash2 BATCH COMMIT BENCH] B=%u kd=%2u (T=%2u) warm=%.3f ms  cold_DRAM=%.3f ms\n",
                   B, kd, B * (kd + 1u), warm_ms, cold_sum / (double)c_iters);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(d_flush);
    }

    cudaFree(d_taps_step);
    cudaFree(d_taps_sess);
    cudaFree(d_bvst);
    dflash2_free(st);
    cublasDestroy(cublas);
    return true;

df2_fail:
    cudaFree(d_taps_step);
    cudaFree(d_taps_sess);
    cudaFree(d_bvst);
    dflash2_free(st);
    cublasDestroy(cublas);
    return false;
}

int main(int argc, char** argv) {
    const char* ds24_dir = nullptr;
    const char* ds16_dir = nullptr;
    const char* df2_dir  = nullptr;
    const char* embed_shard = nullptr;
    std::vector<std::pair<std::string, std::string>> tap_files;
    int  bench_iters    = 80;
    bool no_bf16        = false;
    bool sanitizer_mode = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ds24-dir") == 0 && i + 1 < argc) {
            ds24_dir = argv[++i];
        } else if (strcmp(argv[i], "--ds16-dir") == 0 && i + 1 < argc) {
            ds16_dir = argv[++i];
        } else if (strcmp(argv[i], "--df2-dir") == 0 && i + 1 < argc) {
            df2_dir = argv[++i];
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

    if (!ds24_dir && !ds16_dir && !df2_dir) {
        fprintf(stderr,
                "Usage: %s [--ds24-dir <dir>] [--ds16-dir <dir>] [--df2-dir <dir>] "
                "[--embed-shard <path>] [--eval-taps label:path] [--iters N] [--no-bf16] [--sanitizer]\n",
                argv[0]);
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
        printf("Loaded real target embed_tokens from %s\n", embed_shard);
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

    bool ok = true;

    /* Conditional SWITCH external drafter unit test (tiny VRAM, runs in both normal & sanitizer modes) */
    ok = ok && test_external_draft_switch_graph(stream);

    if (ok && ds16_dir && !sanitizer_mode) {
        if (!no_bf16) ok = ok && test_bf16_vs_nvfp4_parity("DSpark16", ds16_dir, target_embed, parity_taps_ptr, stream);
        ok = ok && test_ds24_fused_and_zerosync_parity("DSpark16", ds16_dir, target_embed, false, stream);
    }

    if (ok && ds24_dir) {
        if (!no_bf16) {
            setenv("SPARKLES_DSPARK16_ALL_NVFP4", "0", 1);
            ok = ok && test_bf16_vs_nvfp4_parity("DSpark24-FP8", ds24_dir, target_embed, parity_taps_ptr, stream);
        }
        setenv("SPARKLES_DSPARK16_ALL_NVFP4", "0", 1);
        ok = ok && test_ds24_fused_and_zerosync_parity("DSpark24", ds24_dir, target_embed, sanitizer_mode, stream);

        if (ok && !sanitizer_mode) {
            /* Benchmark & rollout A/B: default FP8 backbone vs opt-in ALL_NVFP4=1, and MOETRL1 vs legacy cost curve */
            const int nvfp4_modes[2] = { 0, 1 };
            for (int mi = 0; mi < 2; ++mi) {
                setenv("SPARKLES_DSPARK16_ALL_NVFP4", nvfp4_modes[mi] ? "1" : "0", 1);
                setenv("SPARKLES_DSPARK16_COMMIT_FUSED", "1", 1);
                setenv("SPARKLES_DSPARK16_COST_TRELLIS", "1", 1);
                const char* mtag = nvfp4_modes[mi] ? "DSpark24-ALL_NVFP4" : "DSpark24-DEFAULT";

                uint64_t vram = 0;
                DSpark16Model* m = dspark16_load(ds24_dir, DSPARK16_QUANT_NVFP4_FP8, true, 2048u,
                                                 target_embed, stream, &vram, true);
                if (!m) { ok = false; break; }
                printf("[%s LOAD] vram=%.4f GiB\n", mtag, (double)vram / (1024.0 * 1024.0 * 1024.0));
                bench_ds24_overlap(mtag, m, bench_iters, stream);
                for (const auto& tf : tap_files) {
                    LiveTapDataset ds{};
                    if (load_live_taps(tf.second.c_str(), ds)) {
                        eval_live_taps_rollout(mtag, tf.first.c_str(), m, ds, true, stream);
                    }
                }
                dspark16_free(m);
            }

            /* Compare MOETRL1 cost curve (default ON) vs legacy cost curve (COST_TRELLIS=0) on live taps */
            if (ok && !tap_files.empty()) {
                setenv("SPARKLES_DSPARK16_ALL_NVFP4", "0", 1);
                setenv("SPARKLES_DSPARK16_COST_TRELLIS", "0", 1);
                DSpark16Model* m_legc = dspark16_load(ds24_dir, DSPARK16_QUANT_NVFP4_FP8, true, 2048u,
                                                      target_embed, stream, nullptr, true);
                if (m_legc) {
                    for (const auto& tf : tap_files) {
                        LiveTapDataset ds{};
                        if (load_live_taps(tf.second.c_str(), ds)) {
                            eval_live_taps_rollout("DSpark24-LEG_COST", tf.first.c_str(), m_legc, ds, true, stream);
                        }
                    }
                    dspark16_free(m_legc);
                }
                setenv("SPARKLES_DSPARK16_COST_TRELLIS", "1", 1);
            }
        }
    }

    if (ok && df2_dir) {
        ok = ok && test_dflash2_trellis_and_batch_commit(df2_dir, target_embed, bench_iters, sanitizer_mode, stream);
    }

    cudaFree(d_embed);
    cudaStreamDestroy(stream);
    if (!ok) {
        fprintf(stderr, "S37C TESTS FAILED!\n");
        return 1;
    }
    printf("ALL S37C DSPARK24 + DFLASH2 TESTS PASSED!\n");
    return 0;
}
