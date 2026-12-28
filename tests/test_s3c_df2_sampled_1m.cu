/*
 * Stage 3C Track 3C-C: Sampled DFlash2 (B=1 & B=1..4) / DSpark-24 (B=1)
 * Zero-Sync Conditional SWITCH + 1-Round-Ahead Async Overlap & 512K..1M Context Safety Harness.
 *
 * Clean-room MIT, zero hardcoded local paths, zero libcuda.so.
 * CLI flags:
 *   --df2-dir <dir>    DFlash2 checkpoint dir (config.json + model.safetensors)
 *   --ds24-dir <dir>   DSpark-24 checkpoint dir (config.json + model.safetensors)
 *   --iters <N>        Microbench iterations (default 40)
 *   --sanitizer        Compact mode for compute-sanitizer memcheck & racecheck
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include "dflash2.h"
#include "dspark16.h"

using namespace qwen4;

static void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}

static void check_true(bool cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "ASSERT FAILED: %s\n", msg);
        exit(1);
    }
}

/* Fill synthetic BF16 tensor deterministically on GPU (zero host allocation overhead). */
__global__ void fill_synthetic_bf16_kernel(__nv_bfloat16* dst, uint64_t n, uint32_t seed, float scale) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint64_t x = idx * 0x9E3779B97F4A7C15ULL ^ (uint64_t)seed * 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    const float v = ((float)(int32_t)(x & 0xFFFFu) / 32768.0f - 1.0f) * scale;
    dst[idx] = __float2bfloat16_rn(v);
}

/* Synthetic FP8 row-quantized lm_head filler (scales = 1/448, E4M3 codes deterministic). */
__global__ void fill_synthetic_fp8_lm_head_kernel(
    uint8_t* data, float* scales, uint32_t vocab, uint32_t hidden)
{
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)vocab * hidden;
    if (idx < total) {
        uint64_t x = idx * 0x517CC1B727220A95ULL + 0x9E3779B97F4A7C15ULL;
        x ^= x >> 33;
        /* Keep E4M3 exponent well away from NaN/Inf (codes in [0x10..0x3F] / sign bit) */
        const uint8_t sign = (uint8_t)((x & 1u) << 7);
        const uint8_t mag  = (uint8_t)(0x18u + ((x >> 1) & 0x1Fu));
        data[idx] = sign | mag;
    }
    if (idx < vocab) {
        scales[idx] = 0.015f;
    }
}

/* Test helper: record which SWITCH branch executed and populate deterministic ver_argmax. */
__global__ void record_switch_branch_and_ver_kernel(
    uint32_t* out_branch,
    DFlash2VerifyState* vst,
    uint32_t branch_kd,
    uint32_t target_n_acc,
    int32_t bonus_tok)
{
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        *out_branch = branch_kd;
        const uint32_t eff_acc = min(target_n_acc, branch_kd);
        for (uint32_t i = 0u; i < eff_acc; ++i) {
            vst->ver_argmax[i] = vst->vtoks[i + 1u];
        }
        vst->ver_argmax[eff_acc] = bonus_tok;
    }
}

__global__ void record_batch_switch_branch_and_ver_kernel(
    uint32_t* out_branch,
    DFlash2BatchVerifyState* bvst,
    uint32_t B,
    uint32_t branch_kd,
    uint32_t acc0, uint32_t acc1, uint32_t acc2, uint32_t acc3,
    int32_t bonus0, int32_t bonus1, int32_t bonus2, int32_t bonus3)
{
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        *out_branch = branch_kd;
        const uint32_t accs[4]  = {acc0, acc1, acc2, acc3};
        const int32_t  bonus[4] = {bonus0, bonus1, bonus2, bonus3};
        for (uint32_t s = 0u; s < B; ++s) {
            const uint32_t eff_acc = min(accs[s], branch_kd);
            for (uint32_t d = 0u; d < eff_acc; ++d) {
                bvst->ver_argmax[d * B + s] = bvst->vtoks[(d + 1u) * B + s];
            }
            bvst->ver_argmax[eff_acc * B + s] = bonus[s];
        }
    }
}

/* Direct GPU FP64 RoPE phase accuracy check at 262K / 524K / 1M positions. */
__global__ void test_fp64_rope_sincos_kernel(
    int64_t pos, const double* freqs, float* out_sin, float* out_cos, uint32_t half)
{
    const uint32_t i = threadIdx.x;
    if (i >= half) return;
    const double angle = (double)pos * freqs[i];
    const double turns = rint(angle * 0.159154943091895335768883763372514362);
    const double rem   = fma(-turns, 6.283185307179586476925286766559005768, angle);
    float sn, cs;
    __sincosf((float)rem, &sn, &cs);
    out_sin[i] = sn;
    out_cos[i] = cs;
}

static void run_rope_1m_accuracy_test(cudaStream_t stream) {
    printf("\n[Test 0] FP64 RoPE Phase Accuracy Audit at pos = 262144, 524288, 1048500...\n");
    constexpr uint32_t kHalf = 64u;
    const double log_theta = log(10000000.0);
    double h_freqs[kHalf];
    for (uint32_t i = 0u; i < kHalf; ++i) {
        h_freqs[i] = exp(-2.0 * log_theta * (double)i / 128.0);
    }
    double* d_freqs = nullptr;
    float* d_sin = nullptr;
    float* d_cos = nullptr;
    check_cuda(cudaMalloc(&d_freqs, sizeof(h_freqs)), "d_freqs");
    check_cuda(cudaMalloc(&d_sin, kHalf * sizeof(float)), "d_sin");
    check_cuda(cudaMalloc(&d_cos, kHalf * sizeof(float)), "d_cos");
    check_cuda(cudaMemcpyAsync(d_freqs, h_freqs, sizeof(h_freqs), cudaMemcpyHostToDevice, stream), "copy freqs");

    const int64_t positions[3] = {262144LL, 524288LL, 1048500LL};
    float h_sin[kHalf], h_cos[kHalf];
    for (int p = 0; p < 3; ++p) {
        test_fp64_rope_sincos_kernel<<<1, kHalf, 0, stream>>>(positions[p], d_freqs, d_sin, d_cos, kHalf);
        check_cuda(cudaMemcpyAsync(h_sin, d_sin, sizeof(h_sin), cudaMemcpyDeviceToHost, stream), "d2h sin");
        check_cuda(cudaMemcpyAsync(h_cos, d_cos, sizeof(h_cos), cudaMemcpyDeviceToHost, stream), "d2h cos");
        check_cuda(cudaStreamSynchronize(stream), "sync rope");

        double max_fp64_err = 0.0;
        double max_old_fp32_err = 0.0;
        for (uint32_t i = 0u; i < kHalf; ++i) {
            const double ref_angle = (double)positions[p] * h_freqs[i];
            const double ref_s = sin(ref_angle);
            const double ref_c = cos(ref_angle);
            const double err = std::max(fabs((double)h_sin[i] - ref_s), fabs((double)h_cos[i] - ref_c));
            if (err > max_fp64_err) max_fp64_err = err;
            /* Compare against old FP32 RoPE for diagnostic receipt */
            const float f_angle = (float)positions[p] * (float)h_freqs[i];
            const float f_turns = rintf(f_angle * 0.15915494309189533577f);
            const float f_rem = fmaf(-f_turns, 3.019915982909033e-7f,
                                fmaf(-f_turns, 6.28318500518798828125f, f_angle));
            const double old_err = std::max(fabs((double)sinf(f_rem) - ref_s), fabs((double)cosf(f_rem) - ref_c));
            if (old_err > max_old_fp32_err) max_old_fp32_err = old_err;
        }
        printf("  pos=%lld: fp64_rope max_err=%.3e (old fp32 max_err=%.3e)\n",
               (long long)positions[p], max_fp64_err, max_old_fp32_err);
        check_true(max_fp64_err < 1e-5, "FP64 RoPE error must be < 1e-5 at 1M");
    }
    cudaFree(d_freqs);
    cudaFree(d_sin);
    cudaFree(d_cos);
}

static void set_presence_bit_host(std::vector<uint32_t>& bits, uint32_t slot, uint32_t words, int32_t tok) {
    if (tok < 0) return;
    const uint32_t u = (uint32_t)tok;
    const uint32_t w = u >> 5;
    if (w < words) bits[(size_t)slot * words + w] |= (1u << (u & 31u));
}

static bool draft_dist_equal(const DFlash2DraftDist& a, const DFlash2DraftDist& b) {
    if (a.k_eff != b.k_eff) return false;
    if (a.k_eff == 0u) return true;
    if (a.chosen_tok != b.chosen_tok) return false;
    if (fabsf(a.chosen_prob - b.chosen_prob) > 1e-6f) return false;
    for (uint32_t i = 0u; i < a.k_eff; ++i) {
        if (a.cand_id[i] != b.cand_id[i]) return false;
        if (fabsf(a.cand_prob[i] - b.cand_prob[i]) > 1e-6f) return false;
    }
    return true;
}

static void run_dflash2_tests(
    const std::string& df2_dir,
    const WeightTensor& embed,
    const WeightTensor& lm_head,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int iters,
    bool sanitizer_mode,
    const std::string& test_filter)
{
    const bool run_t1 = (test_filter == "all" || test_filter == "df2-b1");
    const bool run_t2 = (test_filter == "all" || test_filter == "df2-b4");
    const bool run_t3 = (test_filter == "all" || test_filter == "df2-1m");
    if (!run_t1 && !run_t2 && !run_t3) return;
    printf("\n=== DFlash2 Sampled Zero-Sync Overlap + 512K..1M Audit (%s) ===\n", df2_dir.c_str());
    uint64_t df_bytes = 0ull;
    const uint32_t max_ctx_req = 1048576u; /* 1M context */
    DFlash2State* st = dflash2_load(
        df2_dir.c_str(), /*quant_fp8=*/true, /*use_cuda_graph=*/true,
        max_ctx_req, embed, lm_head, cublas, stream,
        &df_bytes, nullptr, nullptr, /*quant_nvfp4=*/false, /*max_batch=*/4u);
    check_true(st != nullptr, "dflash2_load succeeded at max_ctx=1048576");
    const DFlash2Config& cfg = dflash2_config(st);
    printf("  Loaded DFlash2: layers=%u hidden=%u block=%u sliding=%u ring=%u vram=%.1f MiB\n",
           cfg.num_layers, cfg.hidden_size, cfg.block_size, cfg.sliding_window,
           cfg.ring_slots(max_ctx_req), (double)df_bytes / (1024.0 * 1024.0));

    const uint32_t tap_cols = cfg.num_taps() * cfg.hidden_size;
    const uint32_t max_tap_rows = 128u;
    __nv_bfloat16* d_taps = nullptr;
    __nv_bfloat16* d_taps_step = nullptr;
    check_cuda(cudaMalloc(&d_taps, (size_t)max_tap_rows * tap_cols * sizeof(__nv_bfloat16)), "d_taps");
    check_cuda(cudaMalloc(&d_taps_step, (size_t)max_tap_rows * tap_cols * sizeof(__nv_bfloat16)), "d_taps_step");
    {
        const uint64_t n = (uint64_t)max_tap_rows * tap_cols;
        fill_synthetic_bf16_kernel<<<(uint32_t)((n + 255ull) / 256ull), 256, 0, stream>>>(d_taps, n, 12345u, 0.35f);
        fill_synthetic_bf16_kernel<<<(uint32_t)((n + 255ull) / 256ull), 256, 0, stream>>>(d_taps_step, n, 54321u, 0.35f);
        check_cuda(cudaStreamSynchronize(stream), "fill taps");
    }

    const uint32_t pres_words = (cfg.vocab_size + 31u) / 32u;
    uint32_t* d_pres = nullptr;
    check_cuda(cudaMalloc(&d_pres, (size_t)4u * pres_words * sizeof(uint32_t)), "d_pres");
    check_cuda(cudaMemsetAsync(d_pres, 0, (size_t)4u * pres_words * sizeof(uint32_t), stream), "zero pres");

    /* ------------------------------------------------------------------------
     * Test 1: Sampled B=1 DFlash2 Zero-Sync SWITCH + 1-Round-Ahead Overlap
     * ------------------------------------------------------------------------ */
    if (run_t1) {
    printf("\n[Test 1] Sampled B=1 DFlash2 Zero-Sync SWITCH + 1-Round-Ahead Async Overlap...\n");
    {
        DFlash2VerifyState* d_vst = nullptr;
        DFlash2SampledSwitchInput* d_sw_in = nullptr;
        DecodeControl* d_ctrl = nullptr;
        uint32_t* d_n_acc = nullptr;
        uint32_t* d_branch = nullptr;
        check_cuda(cudaMalloc(&d_vst, sizeof(DFlash2VerifyState)), "d_vst");
        check_cuda(cudaMalloc(&d_sw_in, sizeof(DFlash2SampledSwitchInput)), "d_sw_in");
        check_cuda(cudaMalloc(&d_ctrl, sizeof(DecodeControl)), "d_ctrl");
        check_cuda(cudaMalloc(&d_n_acc, sizeof(uint32_t)), "d_n_acc");
        check_cuda(cudaMalloc(&d_branch, sizeof(uint32_t)), "d_branch");
        check_cuda(cudaMemsetAsync(d_vst, 0, sizeof(DFlash2VerifyState), stream), "zero d_vst");
        check_cuda(cudaMemsetAsync(d_ctrl, 0, sizeof(DecodeControl), stream), "zero d_ctrl");

        /* Capture CUDA 13.5 Conditional SWITCH graph for kd in [0..14] */
        const uint32_t kd_cap = DFLASH2_MAX_BATCH_DRAFT;
        cudaGraph_t sw_graph = nullptr;
        cudaGraphExec_t sw_exec = nullptr;
        cudaGraphConditionalHandle handle{};
        check_cuda(cudaGraphCreate(&sw_graph, 0), "sw_graph create");
        check_cuda(cudaGraphConditionalHandleCreate(&handle, sw_graph, 0, 0), "sw handle");
        cudaGraph_t bodies[DFLASH2_MAX_BATCH_W] = {};

        check_cuda(cudaStreamBeginCaptureToGraph(stream, sw_graph, nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeThreadLocal), "begin sw head");
        launch_dflash2_sampled_switch_select_prep(handle, d_vst, st, d_sw_in, d_ctrl, kd_cap, stream);
        cudaStreamCaptureStatus cap_st{};
        cudaGraph_t cap_g = nullptr;
        const cudaGraphNode_t* deps = nullptr;
        const cudaGraphEdgeData* edges = nullptr;
        size_t dep_cnt = 0;
        check_cuda(cudaStreamGetCaptureInfo(stream, &cap_st, nullptr, &cap_g, &deps, &edges, &dep_cnt), "cap info");
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = handle;
        np.conditional.type = cudaGraphCondTypeSwitch;
        np.conditional.size = kd_cap + 1u;
        cudaGraphNode_t cnode = nullptr;
        check_cuda(cudaGraphAddNode(&cnode, cap_g, deps, edges, dep_cnt, &np), "add sw node");
        for (uint32_t k = 0u; k <= kd_cap; ++k) bodies[k] = np.conditional.phGraph_out[k];
        check_cuda(cudaStreamUpdateCaptureDependencies(stream, &cnode, nullptr, 1, cudaStreamSetCaptureDependencies), "upd deps");
        cudaGraph_t out_g = nullptr;
        check_cuda(cudaStreamEndCapture(stream, &out_g), "end sw head");

        for (uint32_t k = 0u; k <= kd_cap; ++k) {
            check_cuda(cudaStreamBeginCaptureToGraph(stream, bodies[k], nullptr, nullptr, 0,
                                                     cudaStreamCaptureModeThreadLocal), "begin sw body");
            record_switch_branch_and_ver_kernel<<<1, 1, 0, stream>>>(d_branch, d_vst, k, 2u, 4242);
            launch_dflash2_eval_accept(d_vst, d_n_acc, k, stream, -1, -1);
            cudaGraph_t bout = nullptr;
            check_cuda(cudaStreamEndCapture(stream, &bout), "end sw body");
        }
        check_cuda(cudaGraphInstantiate(&sw_exec, sw_graph, 0), "inst sw");

        /* Run cold sampled propose + zero-sync SWITCH (use_draft=1) */
        dflash2_reset(st, stream);
        check_true(dflash2_commit_taps(st, d_taps, 16u, 0LL, stream), "commit init 16");
        SamplingRowParams sp0{};
        sp0.temperature      = 0.7f;
        sp0.top_p            = 0.95f;
        sp0.min_p            = 0.0f;
        sp0.top_k            = 20u;
        sp0.seed             = 0xCAFEBABE12345678ULL;
        sp0.counter          = 100ULL;
        sp0.presence_penalty = 1.25f;
        sp0.presence_slot    = 0u;

        check_true(dflash2_propose_sampled(st, 1001, 16LL, &sp0, d_pres, pres_words, stream, false),
                   "propose_sampled cold");

        /* Force kd_min=14 with chain_triggered==0 -> must safely clamp to 7 (never read stale Step-2!) */
        DFlash2SampledSwitchInput h_sw{};
        h_sw.anchor_token  = 1001;
        h_sw.pos0          = 16u;
        h_sw.kd_min        = 14u;
        h_sw.kd_max        = 14u;
        h_sw.use_draft     = 1u;
        h_sw.rope_delta    = -3;
        h_sw.ignore_eos    = 1u;
        h_sw.spec_stop_tok = -1;
        check_cuda(cudaMemcpyAsync(d_sw_in, &h_sw, sizeof(h_sw), cudaMemcpyHostToDevice, stream), "h2d sw");
        check_cuda(cudaGraphLaunch(sw_exec, stream), "launch sw use_draft=1");

        /* Immediately chain 1-round-ahead async overlap BEFORE syncing verify! */
        DFlash2VerifyState h_vst{};
        uint32_t h_br = 999u;
        DecodeControl h_ctrl{};
        cudaEvent_t ev_done = nullptr;
        check_cuda(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming), "ev_done");
        check_cuda(cudaMemcpyAsync(&h_vst, d_vst, sizeof(h_vst), cudaMemcpyDeviceToHost, stream), "d2h vst");
        check_cuda(cudaMemcpyAsync(&h_br, d_branch, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "d2h br");
        check_cuda(cudaMemcpyAsync(&h_ctrl, d_ctrl, sizeof(DecodeControl), cudaMemcpyDeviceToHost, stream), "d2h ctrl");
        check_cuda(cudaEventRecord(ev_done, stream), "rec ev_done");

        check_true(dflash2_commit_taps_from_vst_and_prep(st, d_vst, d_taps + 16ull * tap_cols, stream),
                   "commit_taps_from_vst_and_prep");
        check_true(dflash2_launch_draft_only(st, stream), "launch_draft_only overlap");

        check_cuda(cudaEventSynchronize(ev_done), "sync ev_done");
        check_true(h_br == DFLASH2_MAX_DRAFT && h_vst.kd == DFLASH2_MAX_DRAFT,
                   "chain_triggered==0 clamped kd to 7");
        check_true(h_vst.n_acc == 2u && h_vst.bonus_tok == 4242, "eval_accept n_acc=2 bonus=4242");
        check_true(h_ctrl.token_id == 1001 && h_ctrl.pos == 16u && h_ctrl.rope_delta == -3, "ctrl populated");

        /* Read overlapped round-2 draft tokens & draft_dists */
        int32_t ov_toks[DFLASH2_MAX_DRAFT]{};
        DFlash2DraftDist ov_dists[DFLASH2_MAX_DRAFT]{};
        check_true(dflash2_copy_drafts_to_host(st, ov_toks, DFLASH2_MAX_DRAFT, stream), "copy ov_toks");
        check_cuda(cudaMemcpyAsync(ov_dists, dflash2_draft_dists_dev(st),
                                   sizeof(ov_dists), cudaMemcpyDeviceToHost, stream), "copy ov_dists");
        check_cuda(cudaStreamSynchronize(stream), "sync ov");

        /* Compare bit-for-bit against cold host-synced round-2 with updated presence + counter!
         * Commit 16 rows (matching commit_cap=16 in commit_taps_from_vst_and_prep; rows >= 19 are
         * outside prefix_len=19 so ignored by attention, keeping GEMM tile T=16 identical for bit-exact parity). */
        std::vector<uint32_t> h_pres((size_t)4u * pres_words, 0u);
        for (uint32_t i = 0u; i <= h_vst.n_acc; ++i) {
            set_presence_bit_host(h_pres, 0u, pres_words, h_vst.ver_argmax[i]);
        }
        check_cuda(cudaMemcpyAsync(d_pres, h_pres.data(), h_pres.size() * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, stream), "h2d pres");
        dflash2_reset(st, stream);
        check_true(dflash2_commit_taps(st, d_taps, 16u, 0LL, stream), "ref commit 0..16");
        const uint32_t ref_commit_w = dflash2_chain_enabled(st) && dflash2_sampled_chain_enabled()
                                      ? DFLASH2_MAX_BATCH_W : cfg.block_size;
        check_true(dflash2_commit_taps(st, d_taps + 16ull * tap_cols, ref_commit_w, 16LL, stream),
                   "ref commit 16..16+commit_cap");
        SamplingRowParams sp1 = sp0;
        sp1.counter += (uint64_t)(h_vst.n_acc + 1u);
        check_true(dflash2_propose_sampled(st, h_vst.bonus_tok, 16LL + (int64_t)(h_vst.n_acc + 1u),
                                           &sp1, d_pres, pres_words, stream, false), "ref propose_sampled");
        int32_t ref_toks[DFLASH2_MAX_DRAFT]{};
        DFlash2DraftDist ref_dists[DFLASH2_MAX_DRAFT]{};
        check_true(dflash2_copy_drafts_to_host(st, ref_toks, DFLASH2_MAX_DRAFT, stream), "copy ref_toks");
        check_cuda(cudaMemcpyAsync(ref_dists, dflash2_draft_dists_dev(st),
                                   sizeof(ref_dists), cudaMemcpyDeviceToHost, stream), "copy ref_dists");
        check_cuda(cudaStreamSynchronize(stream), "sync ref");

        for (uint32_t j = 0u; j < DFLASH2_MAX_DRAFT; ++j) {
            if (ov_toks[j] != ref_toks[j] || !draft_dist_equal(ov_dists[j], ref_dists[j])) {
                fprintf(stderr, "  MISMATCH slot %u: ov_tok=%d ref_tok=%d | ov(k=%u tok=%d p=%.6f) ref(k=%u tok=%d p=%.6f)\n",
                        j, ov_toks[j], ref_toks[j],
                        ov_dists[j].k_eff, ov_dists[j].chosen_tok, ov_dists[j].chosen_prob,
                        ref_dists[j].k_eff, ref_dists[j].chosen_tok, ref_dists[j].chosen_prob);
                for (uint32_t c = 0u; c < std::min(ov_dists[j].k_eff, ref_dists[j].k_eff); ++c) {
                    if (ov_dists[j].cand_id[c] != ref_dists[j].cand_id[c] ||
                        fabsf(ov_dists[j].cand_prob[c] - ref_dists[j].cand_prob[c]) > 1e-6f) {
                        fprintf(stderr, "    cand[%u]: ov=(%d, %.6f) ref=(%d, %.6f)\n",
                                c, ov_dists[j].cand_id[c], ov_dists[j].cand_prob[c],
                                ref_dists[j].cand_id[c], ref_dists[j].cand_prob[c]);
                        break;
                    }
                }
            }
            check_true(ov_toks[j] == ref_toks[j], "B=1 sampled overlap draft_token bit-exact parity");
            check_true(draft_dist_equal(ov_dists[j], ref_dists[j]), "B=1 sampled overlap draft_dist bit-exact parity");
        }

        /* Also verify use_draft=0 suffix passthrough AND kd==0 branch */
        DFlash2VerifyState h_suf{};
        h_suf.pos0 = 25u;
        h_suf.kd = 4u;
        h_suf.vtoks[0] = 777;
        h_suf.vtoks[1] = 801; h_suf.vtoks[2] = 802; h_suf.vtoks[3] = 803; h_suf.vtoks[4] = 804;
        h_suf.rope_delta = 5;
        check_cuda(cudaMemcpyAsync(d_vst, &h_suf, sizeof(h_suf), cudaMemcpyHostToDevice, stream), "h2d suf vst");
        h_sw.use_draft = 0u;
        check_cuda(cudaMemcpyAsync(d_sw_in, &h_sw, sizeof(h_sw), cudaMemcpyHostToDevice, stream), "h2d sw passthrough");
        check_cuda(cudaGraphLaunch(sw_exec, stream), "launch sw passthrough");
        check_cuda(cudaMemcpyAsync(&h_vst, d_vst, sizeof(h_vst), cudaMemcpyDeviceToHost, stream), "d2h suf vst");
        check_cuda(cudaMemcpyAsync(&h_br, d_branch, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "d2h suf br");
        check_cuda(cudaStreamSynchronize(stream), "sync suf");
        check_true(h_br == 4u && h_vst.kd == 4u && h_vst.vtoks[1] == 801 && h_vst.vtoks[4] == 804,
                   "use_draft=0 suffix passthrough exact");

        /* Test kd==0 branch (kd_min=0, kd_max=0) + overlap commit */
        h_sw.use_draft = 1u;
        h_sw.kd_min = 0u;
        h_sw.kd_max = 0u;
        h_sw.pos0 = 19u;
        h_sw.anchor_token = 4242;
        check_cuda(cudaMemcpyAsync(d_sw_in, &h_sw, sizeof(h_sw), cudaMemcpyHostToDevice, stream), "h2d sw kd0");
        check_cuda(cudaGraphLaunch(sw_exec, stream), "launch sw kd0");
        check_true(dflash2_commit_taps_from_vst_and_prep(st, d_vst, d_taps, stream), "commit kd0");
        check_true(dflash2_launch_draft_only(st, stream), "draft kd0");
        check_cuda(cudaMemcpyAsync(&h_vst, d_vst, sizeof(h_vst), cudaMemcpyDeviceToHost, stream), "d2h kd0 vst");
        check_cuda(cudaMemcpyAsync(&h_br, d_branch, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "d2h kd0 br");
        check_cuda(cudaStreamSynchronize(stream), "sync kd0");
        check_true(h_br == 0u && h_vst.kd == 0u && h_vst.n_acc == 0u && h_vst.bonus_tok == 4242, "kd==0 branch exact");

        printf("  PASS: B=1 sampled SWITCH (use_draft=1, passthrough, kd=0) + bit-exact Leviathan async overlap!\n");

        cudaEventDestroy(ev_done);
        cudaGraphExecDestroy(sw_exec);
        cudaGraphDestroy(sw_graph);
        cudaFree(d_vst);
        cudaFree(d_sw_in);
        cudaFree(d_ctrl);
        cudaFree(d_n_acc);
        cudaFree(d_branch);
    }
    }

    /* ------------------------------------------------------------------------
     * Test 2: Sampled B=4 DFlash2 Zero-Sync SWITCH + 1-Round-Ahead Async Overlap
     * ------------------------------------------------------------------------ */
    if (run_t2) {
    printf("\n[Test 2] Sampled B=4 DFlash2 Zero-Sync SWITCH + Mixed Suffix/Greedy/Stochastic Overlap...\n");
    {
        constexpr uint32_t B = 4u;
        constexpr uint32_t kd_cap = DFLASH2_MAX_DRAFT;
        DFlash2BatchVerifyState* d_bvst = nullptr;
        DFlash2BatchSwitchInput* d_bsw = nullptr;
        uint32_t* d_bbranch = nullptr;
        check_cuda(cudaMalloc(&d_bvst, sizeof(DFlash2BatchVerifyState)), "d_bvst");
        check_cuda(cudaMalloc(&d_bsw, sizeof(DFlash2BatchSwitchInput)), "d_bsw");
        check_cuda(cudaMalloc(&d_bbranch, sizeof(uint32_t)), "d_bbranch");
        check_cuda(cudaMemsetAsync(d_bvst, 0, sizeof(DFlash2BatchVerifyState), stream), "zero d_bvst");

        cudaGraph_t bsw_graph = nullptr;
        cudaGraphExec_t bsw_exec = nullptr;
        cudaGraphConditionalHandle bhandle{};
        check_cuda(cudaGraphCreate(&bsw_graph, 0), "bsw_graph");
        check_cuda(cudaGraphConditionalHandleCreate(&bhandle, bsw_graph, 0, 0), "bhandle");
        cudaGraph_t bbodies[DFLASH2_MAX_DRAFT] = {};

        check_cuda(cudaStreamBeginCaptureToGraph(stream, bsw_graph, nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeThreadLocal), "begin bsw head");
        launch_dflash2_batch_switch_select_prep_sampled(bhandle, d_bvst, st, d_bsw, kd_cap, stream);
        cudaStreamCaptureStatus cap_st{};
        cudaGraph_t cap_g = nullptr;
        const cudaGraphNode_t* deps = nullptr;
        const cudaGraphEdgeData* edges = nullptr;
        size_t dep_cnt = 0;
        check_cuda(cudaStreamGetCaptureInfo(stream, &cap_st, nullptr, &cap_g, &deps, &edges, &dep_cnt), "bcap info");
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = bhandle;
        np.conditional.type = cudaGraphCondTypeSwitch;
        np.conditional.size = kd_cap;
        cudaGraphNode_t cnode = nullptr;
        check_cuda(cudaGraphAddNode(&cnode, cap_g, deps, edges, dep_cnt, &np), "add bsw node");
        for (uint32_t b = 0u; b < kd_cap; ++b) bbodies[b] = np.conditional.phGraph_out[b];
        check_cuda(cudaStreamUpdateCaptureDependencies(stream, &cnode, nullptr, 1, cudaStreamSetCaptureDependencies), "bupd deps");
        cudaGraph_t out_g = nullptr;
        check_cuda(cudaStreamEndCapture(stream, &out_g), "end bsw head");

        for (uint32_t b = 0u; b < kd_cap; ++b) {
            const uint32_t kd = b + 1u;
            check_cuda(cudaStreamBeginCaptureToGraph(stream, bbodies[b], nullptr, nullptr, 0,
                                                     cudaStreamCaptureModeThreadLocal), "begin bsw body");
            record_batch_switch_branch_and_ver_kernel<<<1, 1, 0, stream>>>(
                d_bbranch, d_bvst, B, kd, 0u, 2u, 3u, 1u, 5001, 5002, 5003, 5004);
            launch_batch_df_eval_accept(d_bvst, B, kd, stream, -1, -1);
            cudaGraph_t bout = nullptr;
            check_cuda(cudaStreamEndCapture(stream, &bout), "end bsw body");
        }
        check_cuda(cudaGraphInstantiate(&bsw_exec, bsw_graph, 0), "inst bsw");

        dflash2_reset(st, stream);
        check_cuda(cudaMemsetAsync(d_pres, 0, (size_t)4u * pres_words * sizeof(uint32_t), stream), "zero pres b4");
        const int64_t init_pfx[B] = {12LL, 14LL, 16LL, 18LL};
        const int32_t init_anc[B] = {101, 202, 303, 404};
        for (uint32_t s = 0u; s < B; ++s) {
            check_true(dflash2_commit_taps_session(st, s, d_taps, (uint32_t)init_pfx[s], 0LL, stream), "init batch taps");
        }

        /* Heterogeneous batch: s=0 sampled, s=1 greedy, s=2 sampled+presence, s=3 sampled+suffix */
        SamplingRowParams h_sp[B]{};
        h_sp[0].temperature = 0.7f; h_sp[0].top_p = 0.95f; h_sp[0].top_k = 20u; h_sp[0].seed = 111ULL; h_sp[0].counter = 10ULL; h_sp[0].presence_slot = 0u;
        h_sp[1].temperature = 0.0f; h_sp[1].top_p = 1.0f;  h_sp[1].top_k = 1u;  h_sp[1].seed = 222ULL; h_sp[1].counter = 20ULL; h_sp[1].presence_slot = 1u;
        h_sp[2].temperature = 0.8f; h_sp[2].top_p = 0.90f; h_sp[2].top_k = 16u; h_sp[2].seed = 333ULL; h_sp[2].counter = 30ULL; h_sp[2].presence_penalty = 1.1f; h_sp[2].presence_slot = 2u;
        h_sp[3].temperature = 0.7f; h_sp[3].top_p = 0.95f; h_sp[3].top_k = 20u; h_sp[3].seed = 444ULL; h_sp[3].counter = 40ULL; h_sp[3].presence_slot = 3u;

        check_true(dflash2_propose_batch_sampled(st, B, init_anc, init_pfx, h_sp, d_pres, pres_words, stream, false),
                   "propose_batch_sampled cold");
        check_true(dflash2_batch_overlap_ready(st, B), "batch_overlap_ready after cold propose");

        DFlash2BatchSwitchInput h_bsw{};
        h_bsw.B = B;
        h_bsw.active_mask = 0xFu;
        h_bsw.kd_min = 4u;
        h_bsw.kd_max = kd_cap;
        h_bsw.use_dflash2 = 1u;
        h_bsw.gdn_state_bf16 = 1u;
        h_bsw.prob_cal = 1.0f;
        h_bsw.spec_stop_tok = -1;
        for (uint32_t s = 0u; s < B; ++s) {
            h_bsw.pos0[s] = (uint32_t)init_pfx[s];
            h_bsw.anchor_toks[s] = init_anc[s];
        }
        /* Session 3 gets a 3-token suffix override -> k_eff MUST be cleared to 0 on s=3 slots 0..2! */
        h_bsw.has_suffix[3] = 1u;
        h_bsw.suffix_cnt[3] = 3u;
        h_bsw.suffix_toks[3][0] = 9001;
        h_bsw.suffix_toks[3][1] = 9002;
        h_bsw.suffix_toks[3][2] = 9003;

        check_cuda(cudaMemcpyAsync(d_bsw, &h_bsw, sizeof(h_bsw), cudaMemcpyHostToDevice, stream), "h2d bsw");
        check_cuda(cudaGraphLaunch(bsw_exec, stream), "launch bsw");

        /* Check suffix k_eff clearing right after SWITCH verify (before next-round overlap overwrites dists) */
        std::vector<DFlash2DraftDist> h_dd_mid(B * DFLASH2_MAX_DRAFT_DISTS);
        DFlash2BatchVerifyState h_bvst{};
        uint32_t h_bbr = 999u;
        check_cuda(cudaMemcpyAsync(h_dd_mid.data(), dflash2_batch_draft_dists_dev(st),
                                   h_dd_mid.size() * sizeof(DFlash2DraftDist), cudaMemcpyDeviceToHost, stream), "d2h dd_mid");
        check_cuda(cudaMemcpyAsync(&h_bvst, d_bvst, sizeof(h_bvst), cudaMemcpyDeviceToHost, stream), "d2h bvst");
        check_cuda(cudaMemcpyAsync(&h_bbr, d_bbranch, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "d2h bbr");
        check_cuda(cudaStreamSynchronize(stream), "sync bsw mid");

        check_true(h_bbr >= 4u && h_bbr <= kd_cap && h_bvst.kd == h_bbr, "batch SWITCH selected valid kd");
        check_true(h_bvst.vtoks[1u * B + 3u] == 9001 && h_bvst.vtoks[2u * B + 3u] == 9002 && h_bvst.vtoks[3u * B + 3u] == 9003,
                   "session 3 suffix tokens placed in vtoks");
        check_true(h_dd_mid[0u * DFLASH2_MAX_DRAFT_DISTS + 0u].k_eff > 0u, "session 0 stochastic has k_eff > 0");
        check_true(h_dd_mid[1u * DFLASH2_MAX_DRAFT_DISTS + 0u].k_eff == 0u, "session 1 greedy has k_eff == 0");
        check_true(h_dd_mid[2u * DFLASH2_MAX_DRAFT_DISTS + 0u].k_eff > 0u, "session 2 stochastic has k_eff > 0");
        for (uint32_t d = 0u; d < 3u; ++d) {
            check_true(h_dd_mid[3u * DFLASH2_MAX_DRAFT_DISTS + d].k_eff == 0u,
                       "session 3 suffix slots cleared to k_eff == 0 for 0.000000 KL lossless verify");
        }
        check_true(h_dd_mid[3u * DFLASH2_MAX_DRAFT_DISTS + 3u].k_eff > 0u,
                   "session 3 non-suffix slot 3 preserves Leviathan k_eff > 0");

        /* Now launch 1-round-ahead async sampled batch overlap (preserve_lev = true) and verify bit-exact parity! */
        check_true(dflash2_commit_taps_batch_and_draft_async_from_vst(
                       st, d_bvst, d_taps_step, B, kd_cap, stream, /*allow_chain=*/false, /*preserve_lev=*/true),
                   "commit_taps_batch_and_draft_async_from_vst preserve_lev=true");

        DFlash2BatchParams ov_bp{};
        std::vector<DFlash2DraftDist> ov_bdd(B * DFLASH2_MAX_DRAFT_DISTS);
        check_true(dflash2_read_batch_drafts_and_policy(st, B, &ov_bp, stream), "read ov_bp");
        check_cuda(cudaMemcpyAsync(ov_bdd.data(), dflash2_batch_draft_dists_dev(st),
                                   ov_bdd.size() * sizeof(DFlash2DraftDist), cudaMemcpyDeviceToHost, stream), "d2h ov_bdd");
        check_cuda(cudaStreamSynchronize(stream), "sync ov_bdd");

        /* Reconstruct exact reference cold round-2 on fresh state using non-overlap commit_taps_batch_from_vst
         * + cold propose_batch_sampled (identical GEMM tile -> proves 100% bit-exact counter, extra_pres_tok,
         * block_ids, prefix_len, and Leviathan Top-Kd draft_dists!).
         * In --sanitizer mode, skip the duplicate 248K LM-head ref pass (already certified in normal & memcheck). */
        if (!sanitizer_mode) {
        std::vector<uint32_t> h_pres((size_t)4u * pres_words, 0u);
        int64_t next_pfx[B]{};
        int32_t next_anc[B]{};
        SamplingRowParams h_sp_next[B]{};
        dflash2_reset(st, stream);
        for (uint32_t s = 0u; s < B; ++s) {
            check_true(dflash2_commit_taps_session(st, s, d_taps, (uint32_t)init_pfx[s], 0LL, stream), "ref b4 init");
            const uint32_t n_commit = h_bvst.n_acc[s] + 1u;
            for (uint32_t d = 0u; d < n_commit; ++d) {
                set_presence_bit_host(h_pres, s, pres_words, h_bvst.ver_argmax[d * B + s]);
            }
            next_pfx[s] = init_pfx[s] + (int64_t)n_commit;
            next_anc[s] = h_bvst.ver_argmax[h_bvst.n_acc[s] * B + s];
            h_sp_next[s] = h_sp[s];
            h_sp_next[s].counter += (uint64_t)n_commit;
        }
        check_true(dflash2_commit_taps_batch_from_vst(
                       st, d_bvst, d_taps_step, B, kd_cap, stream, /*prep_next_draft=*/false, false, false),
                   "ref b4 commit_taps_batch_from_vst");
        check_cuda(cudaMemcpyAsync(d_pres, h_pres.data(), h_pres.size() * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, stream), "h2d ref pres b4");
        check_true(dflash2_propose_batch_sampled(st, B, next_anc, next_pfx, h_sp_next, d_pres, pres_words, stream, false),
                   "ref propose_batch_sampled");
        DFlash2BatchParams ref_bp{};
        std::vector<DFlash2DraftDist> ref_bdd(B * DFLASH2_MAX_DRAFT_DISTS);
        check_true(dflash2_read_batch_drafts_and_policy(st, B, &ref_bp, stream), "read ref_bp");
        check_cuda(cudaMemcpyAsync(ref_bdd.data(), dflash2_batch_draft_dists_dev(st),
                                   ref_bdd.size() * sizeof(DFlash2DraftDist), cudaMemcpyDeviceToHost, stream), "d2h ref_bdd");
        check_cuda(cudaStreamSynchronize(stream), "sync ref_bdd");

        for (uint32_t s = 0u; s < B; ++s) {
            check_true(ov_bp.prefix_len[s] == ref_bp.prefix_len[s], "B=4 overlap prefix_len exact");
            check_true(ov_bp.block_ids[s * cfg.block_size] == next_anc[s], "B=4 overlap next_anchor exact");
            for (uint32_t j = 0u; j < DFLASH2_MAX_DRAFT; ++j) {
                check_true(ov_bp.draft_tokens[s * DFLASH2_MAX_BATCH_W + j] ==
                           ref_bp.draft_tokens[s * DFLASH2_MAX_BATCH_W + j],
                           "B=4 sampled overlap draft_token bit-exact parity");
                check_true(draft_dist_equal(ov_bdd[s * DFLASH2_MAX_DRAFT_DISTS + j],
                                            ref_bdd[s * DFLASH2_MAX_DRAFT_DISTS + j]),
                           "B=4 sampled overlap draft_dist bit-exact parity");
            }
        }

        /* Also verify preserve_lev=false clears active flag (greedy behavior unchanged) */
        check_true(dflash2_commit_taps_batch_and_draft_async_from_vst(
                       st, d_bvst, d_taps_step, B, kd_cap, stream, false, /*preserve_lev=*/false),
                   "preserve_lev=false greedy overlap");
        check_cuda(cudaMemcpyAsync(ov_bdd.data(), dflash2_batch_draft_dists_dev(st),
                                   ov_bdd.size() * sizeof(DFlash2DraftDist), cudaMemcpyDeviceToHost, stream), "d2h greedy bdd");
        check_cuda(cudaStreamSynchronize(stream), "sync greedy bdd");
        for (uint32_t s = 0u; s < B; ++s) {
            check_true(ov_bdd[s * DFLASH2_MAX_DRAFT_DISTS + 0u].k_eff == 0u, "preserve_lev=false clears k_eff=0");
        }
        }

        printf("  PASS: B=4 sampled SWITCH (suffix k_eff=0 guard) + bit-exact heterogeneous async overlap!\n");

        /* Microbench B=4 zero-sync overlap vs cold synced (skip in sanitizer mode) */
        if (!sanitizer_mode && iters > 0) {
            /* Warm up sampled batch overlap graph */
            check_true(dflash2_propose_batch_sampled(st, B, init_anc, init_pfx, h_sp, d_pres, pres_words, stream, false), "bench warm");
            check_cuda(cudaStreamSynchronize(stream), "bench warm sync");
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                check_cuda(cudaGraphLaunch(bsw_exec, stream), "bench bsw");
                check_true(dflash2_commit_taps_batch_and_draft_async_from_vst(
                               st, d_bvst, d_taps_step, B, kd_cap, stream, false, true), "bench ov");
            }
            check_cuda(cudaStreamSynchronize(stream), "bench ov sync");
            auto t1 = std::chrono::steady_clock::now();
            const double ov_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

            auto t2 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                check_true(dflash2_propose_batch_sampled(st, B, init_anc, init_pfx, h_sp, d_pres, pres_words, stream, false), "bench leg prop");
                DFlash2BatchParams tmp{};
                check_true(dflash2_read_batch_drafts_and_policy(st, B, &tmp, stream), "bench leg read");
                check_true(dflash2_commit_taps_batch_from_vst(st, d_bvst, d_taps_step, B, kd_cap, stream, false, false, false), "bench leg commit");
                check_cuda(cudaStreamSynchronize(stream), "bench leg sync");
            }
            auto t3 = std::chrono::steady_clock::now();
            const double leg_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;
            printf("  Microbench B=4 DFlash2 sampled commit+draft: zero-sync overlap=%.3f ms/rd vs legacy synced=%.3f ms/rd (%.2fx)\n",
                   ov_ms, leg_ms, leg_ms / std::max(ov_ms, 1e-6));
        }

        cudaGraphExecDestroy(bsw_exec);
        cudaGraphDestroy(bsw_graph);
        cudaFree(d_bvst);
        cudaFree(d_bsw);
        cudaFree(d_bbranch);
    }
    }

    /* ------------------------------------------------------------------------
     * Test 3: 512K / 1M (pos0 = 262144, 524288, 1048500) Context Safety Audit (DFlash2 B=1 & B=4)
     * ------------------------------------------------------------------------ */
    if (run_t3) {
    printf("\n[Test 3] DFlash2 512K..1M Context Safety Audit (pos0 = 262144, 524288, 1048500)...\n");
    {
        const uint32_t test_pos[3] = {262144u, 524288u, 1048500u};
        DFlash2VerifyState* d_vst = nullptr;
        DFlash2BatchVerifyState* d_bvst = nullptr;
        check_cuda(cudaMalloc(&d_vst, sizeof(DFlash2VerifyState)), "d_vst_1m");
        check_cuda(cudaMalloc(&d_bvst, sizeof(DFlash2BatchVerifyState)), "d_bvst_1m");

        SamplingRowParams sp_s{};
        sp_s.temperature = 0.7f; sp_s.top_p = 0.95f; sp_s.top_k = 20u;
        sp_s.seed = 0x123456789ABCDEF0ULL; sp_s.counter = 777ULL;

        for (int pi = sanitizer_mode ? 2 : 0; pi < 3; ++pi) {
            const uint32_t p0 = test_pos[pi];
            /* B=1 at pos0 */
            dflash2_reset(st, stream);
            check_true(dflash2_commit_taps(st, d_taps, 64u, (int64_t)(p0 - 64u), stream), "df2 b1 commit 1m");
            check_true(dflash2_propose_sampled(st, 321, (int64_t)p0, &sp_s, d_pres, pres_words, stream, false),
                       "df2 b1 propose_sampled 1m");
            DFlash2PolicyResult pol = dflash2_read_policy(st, stream);
            int32_t dtoks[DFLASH2_MAX_DRAFT]{};
            DFlash2DraftDist dd[DFLASH2_MAX_DRAFT]{};
            check_true(dflash2_copy_drafts_to_host(st, dtoks, DFLASH2_MAX_DRAFT, stream), "df2 b1 copy 1m");
            check_cuda(cudaMemcpyAsync(dd, dflash2_draft_dists_dev(st), sizeof(dd), cudaMemcpyDeviceToHost, stream), "d2h dd 1m");
            check_cuda(cudaStreamSynchronize(stream), "sync df2 b1 1m");
            check_true(isfinite(pol.slot0_prob) && isfinite(pol.best_rate), "df2 b1 finite policy at 1M");
            check_true(pol.recommended_kd <= DFLASH2_MAX_BATCH_DRAFT, "df2 b1 valid recommended_kd at 1M");
            for (uint32_t j = 0u; j < DFLASH2_MAX_DRAFT; ++j) {
                check_true(dtoks[j] >= 0 && (uint32_t)dtoks[j] < cfg.vocab_size, "df2 b1 valid tok at 1M");
                check_true(dd[j].k_eff > 0u && isfinite(dd[j].chosen_prob), "df2 b1 valid dist at 1M");
            }

            /* Overlap commit+draft at pos0 = 1,048,500 */
            DFlash2VerifyState hv{};
            hv.pos0 = p0;
            hv.kd = 7u;
            hv.n_acc = 3u;
            hv.bonus_tok = 654;
            for (uint32_t j = 0u; j <= 3u; ++j) hv.ver_argmax[j] = 650 + (int32_t)j;
            check_cuda(cudaMemcpyAsync(d_vst, &hv, sizeof(hv), cudaMemcpyHostToDevice, stream), "h2d hv 1m");
            check_true(dflash2_commit_taps_from_vst_and_prep(st, d_vst, d_taps, stream), "df2 b1 commit_vst 1m");
            check_true(dflash2_launch_draft_only(st, stream), "df2 b1 overlap draft 1m");
            check_true(dflash2_copy_drafts_to_host(st, dtoks, DFLASH2_MAX_DRAFT, stream), "df2 b1 ov copy 1m");
            for (uint32_t j = 0u; j < DFLASH2_MAX_DRAFT; ++j) {
                check_true(dtoks[j] >= 0 && (uint32_t)dtoks[j] < cfg.vocab_size, "df2 b1 ov valid tok at 1M");
            }

            /* B=4 at pos0 */
            constexpr uint32_t B = 4u;
            dflash2_reset(st, stream);
            int64_t pfx4[B];
            int32_t anc4[B] = {11, 22, 33, 44};
            SamplingRowParams sp4[B]{};
            for (uint32_t s = 0u; s < B; ++s) {
                pfx4[s] = (int64_t)(p0 + s * 3u);
                sp4[s] = sp_s;
                sp4[s].seed += s;
                sp4[s].presence_slot = s;
                check_true(dflash2_commit_taps_session(st, s, d_taps, 64u, pfx4[s] - 64LL, stream), "df2 b4 commit 1m");
            }
            check_true(dflash2_propose_batch_sampled(st, B, anc4, pfx4, sp4, d_pres, pres_words, stream, false),
                       "df2 b4 propose_sampled 1m");
            DFlash2BatchParams bp{};
            check_true(dflash2_read_batch_drafts_and_policy(st, B, &bp, stream), "df2 b4 read 1m");
            for (uint32_t s = 0u; s < B; ++s) {
                check_true(isfinite(bp.slot0_prob[s]) && isfinite(bp.best_rate[s]), "df2 b4 finite policy at 1M");
                for (uint32_t j = 0u; j < DFLASH2_MAX_DRAFT; ++j) {
                    const int32_t tk = bp.draft_tokens[s * DFLASH2_MAX_BATCH_W + j];
                    const float sp = bp.slot_prob[s * DFLASH2_MAX_BATCH_W + j];
                    check_true(tk >= 0 && (uint32_t)tk < cfg.vocab_size && isfinite(sp), "df2 b4 valid draft at 1M");
                }
            }
            DFlash2BatchVerifyState hbv{};
            hbv.B = B;
            hbv.kd = 7u;
            for (uint32_t s = 0u; s < B; ++s) {
                hbv.pos0[s] = (uint32_t)pfx4[s];
                hbv.n_acc[s] = s;
                for (uint32_t d = 0u; d <= s; ++d) hbv.ver_argmax[d * B + s] = 700 + (int32_t)(s * 10u + d);
            }
            check_cuda(cudaMemcpyAsync(d_bvst, &hbv, sizeof(hbv), cudaMemcpyHostToDevice, stream), "h2d hbv 1m");
            check_true(dflash2_commit_taps_batch_and_draft_async_from_vst(
                           st, d_bvst, d_taps_step, B, 7u, stream, false, true), "df2 b4 ov 1m");
            check_true(dflash2_read_batch_drafts_and_policy(st, B, &bp, stream), "df2 b4 ov read 1m");
            for (uint32_t s = 0u; s < B; ++s) {
                check_true(bp.prefix_len[s] == pfx4[s] + (int64_t)(s + 1u), "df2 b4 ov prefix_len at 1M");
                for (uint32_t j = 0u; j < DFLASH2_MAX_DRAFT; ++j) {
                    check_true(isfinite(bp.slot_prob[s * DFLASH2_MAX_BATCH_W + j]), "df2 b4 ov finite prob at 1M");
                }
            }
            printf("  pos0=%u: B=1 (rec_kd=%u, p0=%.3f) & B=4 (pfx0=%lld) PASS (0 NaN/Inf)\n",
                   p0, pol.recommended_kd, pol.slot0_prob, (long long)bp.prefix_len[0]);
        }
        cudaFree(d_vst);
        cudaFree(d_bvst);
    }
    }

    cudaFree(d_pres);
    cudaFree(d_taps);
    cudaFree(d_taps_step);
    dflash2_free(st);
}

static void run_dspark24_tests(
    const std::string& ds24_dir,
    const WeightTensor& embed,
    cudaStream_t stream,
    int iters,
    bool sanitizer_mode)
{
    printf("\n=== DSpark-24 Sampled Zero-Sync SWITCH + Overlap + 512K..1M Audit (%s) ===\n", ds24_dir.c_str());
    uint64_t ds_bytes = 0ull;
    const uint32_t max_ctx_req = 1048576u;
    DSpark16Model* st = dspark16_load(
        ds24_dir.c_str(), DSPARK16_QUANT_NVFP4_FP8, /*use_cuda_graph=*/true,
        max_ctx_req, embed, stream, &ds_bytes, /*enable_engram=*/true);
    check_true(st != nullptr, "dspark16_load succeeded at max_ctx=1048576");
    const DSpark16Config& cfg = dspark16_config(st);
    const uint32_t gamma = cfg.num_draft();
    printf("  Loaded DSpark: block=%u gamma=%u vocab=%u/%u sliding=%u sink_pins=%u engram=%d vram=%.1f MiB\n",
           cfg.block_size, gamma, cfg.draft_vocab_size, cfg.vocab_size,
           cfg.sliding_window, cfg.sink_pins, (int)cfg.has_engram,
           (double)ds_bytes / (1024.0 * 1024.0));

    const uint32_t tap_cols = cfg.num_taps() * cfg.hidden_size;
    /* Allocate 2100 rows (> ring_slots=2048) to test long-prefill WAW race fix + sink pin preservation! */
    const uint32_t long_rows = 2100u;
    __nv_bfloat16* d_taps = nullptr;
    int32_t* d_toks = nullptr;
    check_cuda(cudaMalloc(&d_taps, (size_t)long_rows * tap_cols * sizeof(__nv_bfloat16)), "ds d_taps");
    check_cuda(cudaMalloc(&d_toks, (size_t)long_rows * sizeof(int32_t)), "ds d_toks");
    {
        const uint64_t n = (uint64_t)long_rows * tap_cols;
        fill_synthetic_bf16_kernel<<<(uint32_t)((n + 255ull) / 256ull), 256, 0, stream>>>(d_taps, n, 98765u, 0.30f);
        std::vector<int32_t> h_toks(long_rows);
        for (uint32_t i = 0u; i < long_rows; ++i) h_toks[i] = (int32_t)(100u + (i * 37u) % 30000u);
        check_cuda(cudaMemcpyAsync(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream), "h2d ds_toks");
        check_cuda(cudaStreamSynchronize(stream), "sync ds init");
    }

    /* ------------------------------------------------------------------------
     * Test 4: Sampled B=1 DSpark-24 Zero-Sync SWITCH + dspark16_commit_taps_from_dev_and_draft
     * ------------------------------------------------------------------------ */
    printf("\n[Test 4] Sampled B=1 DSpark-24 Zero-Sync SWITCH + 1-Round-Ahead Async Overlap...\n");
    {
        DFlash2VerifyState* d_vst = nullptr;
        DFlash2SampledSwitchInput* d_sw_in = nullptr;
        DecodeControl* d_ctrl = nullptr;
        uint32_t* d_n_acc = nullptr;
        uint32_t* d_branch = nullptr;
        check_cuda(cudaMalloc(&d_vst, sizeof(DFlash2VerifyState)), "ds d_vst");
        check_cuda(cudaMalloc(&d_sw_in, sizeof(DFlash2SampledSwitchInput)), "ds d_sw_in");
        check_cuda(cudaMalloc(&d_ctrl, sizeof(DecodeControl)), "ds d_ctrl");
        check_cuda(cudaMalloc(&d_n_acc, sizeof(uint32_t)), "ds d_n_acc");
        check_cuda(cudaMalloc(&d_branch, sizeof(uint32_t)), "ds d_branch");
        check_cuda(cudaMemsetAsync(d_vst, 0, sizeof(DFlash2VerifyState), stream), "zero ds d_vst");

        const uint32_t kd_cap = std::min<uint32_t>(gamma, DFLASH2_MAX_LINEAR_W - 1u);
        cudaGraph_t sw_graph = nullptr;
        cudaGraphExec_t sw_exec = nullptr;
        cudaGraphConditionalHandle handle{};
        check_cuda(cudaGraphCreate(&sw_graph, 0), "ds sw_graph");
        check_cuda(cudaGraphConditionalHandleCreate(&handle, sw_graph, 0, 0), "ds sw handle");
        cudaGraph_t bodies[DFLASH2_MAX_LINEAR_W] = {};

        check_cuda(cudaStreamBeginCaptureToGraph(stream, sw_graph, nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeThreadLocal), "ds sw head begin");
        launch_dflash2_sampled_switch_select_prep_external(
            handle, d_vst, dspark16_draft_tokens_dev(st), dspark16_recommended_kd_dev(st),
            d_sw_in, d_ctrl, kd_cap, stream);
        cudaStreamCaptureStatus cap_st{};
        cudaGraph_t cap_g = nullptr;
        const cudaGraphNode_t* deps = nullptr;
        const cudaGraphEdgeData* edges = nullptr;
        size_t dep_cnt = 0;
        check_cuda(cudaStreamGetCaptureInfo(stream, &cap_st, nullptr, &cap_g, &deps, &edges, &dep_cnt), "ds cap info");
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = handle;
        np.conditional.type = cudaGraphCondTypeSwitch;
        np.conditional.size = kd_cap + 1u;
        cudaGraphNode_t cnode = nullptr;
        check_cuda(cudaGraphAddNode(&cnode, cap_g, deps, edges, dep_cnt, &np), "ds add sw node");
        for (uint32_t k = 0u; k <= kd_cap; ++k) bodies[k] = np.conditional.phGraph_out[k];
        check_cuda(cudaStreamUpdateCaptureDependencies(stream, &cnode, nullptr, 1, cudaStreamSetCaptureDependencies), "ds upd deps");
        cudaGraph_t out_g = nullptr;
        check_cuda(cudaStreamEndCapture(stream, &out_g), "ds sw head end");

        for (uint32_t k = 0u; k <= kd_cap; ++k) {
            check_cuda(cudaStreamBeginCaptureToGraph(stream, bodies[k], nullptr, nullptr, 0,
                                                     cudaStreamCaptureModeThreadLocal), "ds sw body begin");
            record_switch_branch_and_ver_kernel<<<1, 1, 0, stream>>>(d_branch, d_vst, k, 5u, 7777);
            launch_dflash2_eval_accept(d_vst, d_n_acc, k, stream, -1, -1);
            cudaGraph_t bout = nullptr;
            check_cuda(cudaStreamEndCapture(stream, &bout), "ds sw body end");
        }
        check_cuda(cudaGraphInstantiate(&sw_exec, sw_graph, 0), "ds inst sw");

        /* Cold draft -> zero-sync SWITCH -> overlapped dspark16_commit_taps_from_dev_and_draft! */
        dspark16_reset(st, stream);
        check_true(dspark16_commit_taps(st, d_taps, nullptr, d_toks, 40u, 0LL, stream), "ds init 40");
        check_true(dspark16_draft_block(st, 2048, 40LL, stream), "ds cold draft");
        check_true(dspark16_overlap_ready(st), "ds overlap_ready");

        DFlash2SampledSwitchInput h_sw{};
        h_sw.anchor_token  = 2048;
        h_sw.pos0          = 40u;
        h_sw.kd_min        = 0u;
        h_sw.kd_max        = kd_cap;
        h_sw.use_draft     = 1u;
        h_sw.rope_delta    = 0;
        h_sw.ignore_eos    = 1u;
        h_sw.spec_stop_tok = -1;
        check_cuda(cudaMemcpyAsync(d_sw_in, &h_sw, sizeof(h_sw), cudaMemcpyHostToDevice, stream), "h2d ds sw");
        check_cuda(cudaGraphLaunch(sw_exec, stream), "launch ds sw");

        DFlash2VerifyState h_vst{};
        uint32_t h_br = 999u;
        cudaEvent_t ev_done = nullptr;
        check_cuda(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming), "ds ev_done");
        check_cuda(cudaMemcpyAsync(&h_vst, d_vst, sizeof(h_vst), cudaMemcpyDeviceToHost, stream), "d2h ds vst");
        check_cuda(cudaMemcpyAsync(&h_br, d_branch, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "d2h ds br");
        check_cuda(cudaEventRecord(ev_done, stream), "rec ds ev_done");

        /* Launch fused commit+draft overlap BEFORE syncing ev_done! */
        check_true(dspark16_commit_taps_from_dev_and_draft(
                       st, d_taps + 40ull * tap_cols, nullptr,
                       d_vst->vtoks, d_vst->ver_argmax, d_n_acc, &d_vst->pos0,
                       kd_cap + 1u, /*launch_draft=*/true, stream),
                   "dspark16_commit_taps_from_dev_and_draft");

        check_cuda(cudaEventSynchronize(ev_done), "sync ds ev_done");
        check_true(h_br == h_vst.kd && h_vst.kd <= kd_cap, "ds SWITCH branch exact");
        check_true(h_vst.bonus_tok == 7777, "ds bonus_tok exact");

        DSpark16DeviceParams ov_p{};
        check_true(dspark16_read_params(st, &ov_p, stream), "read ds ov_p");
        check_true(ov_p.prefix_len == 40LL + (int64_t)(h_vst.n_acc + 1u), "ds ov prefix_len exact");
        check_true(ov_p.block_ids[0] == 7777, "ds ov next_anchor exact");

        /* Compare bit-exact against cold host-synced commit_taps + draft_block */
        dspark16_reset(st, stream);
        check_true(dspark16_commit_taps(st, d_taps, nullptr, d_toks, 40u, 0LL, stream), "ds ref init 40");
        check_true(dspark16_commit_taps(st, d_taps + 40ull * tap_cols, nullptr,
                                        d_vst->vtoks, h_vst.n_acc + 1u, 40LL, stream), "ds ref commit");
        check_true(dspark16_draft_block(st, 7777, 40LL + (int64_t)(h_vst.n_acc + 1u), stream), "ds ref draft");
        DSpark16DeviceParams ref_p{};
        check_true(dspark16_read_params(st, &ref_p, stream), "read ds ref_p");

        check_true(ov_p.recommended_kd == ref_p.recommended_kd, "ds ov recommended_kd bit-exact");
        for (uint32_t j = 0u; j < gamma; ++j) {
            check_true(ov_p.draft_tokens[j] == ref_p.draft_tokens[j], "ds ov draft_token bit-exact");
            check_true(fabsf(ov_p.slot_prob[j] - ref_p.slot_prob[j]) < 1e-6f, "ds ov slot_prob bit-exact");
        }

        /* Also test suffix passthrough (use_draft = 0) */
        DFlash2VerifyState h_suf{};
        h_suf.pos0 = 50u; h_suf.kd = 12u; h_suf.vtoks[0] = 333;
        for (uint32_t j = 1u; j <= 12u; ++j) h_suf.vtoks[j] = 1000 + (int32_t)j;
        check_cuda(cudaMemcpyAsync(d_vst, &h_suf, sizeof(h_suf), cudaMemcpyHostToDevice, stream), "h2d ds suf");
        h_sw.use_draft = 0u;
        check_cuda(cudaMemcpyAsync(d_sw_in, &h_sw, sizeof(h_sw), cudaMemcpyHostToDevice, stream), "h2d ds sw pass");
        check_cuda(cudaGraphLaunch(sw_exec, stream), "launch ds sw pass");
        check_cuda(cudaMemcpyAsync(&h_br, d_branch, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "d2h ds pass br");
        check_cuda(cudaStreamSynchronize(stream), "sync ds pass");
        check_true(h_br == 12u, "ds use_draft=0 suffix passthrough exact");

        printf("  PASS: DSpark-24 sampled SWITCH (kd=%u, passthrough) + bit-exact async overlap!\n", h_vst.kd);

        if (!sanitizer_mode && iters > 0) {
            h_sw.use_draft = 1u;
            check_cuda(cudaMemcpyAsync(d_sw_in, &h_sw, sizeof(h_sw), cudaMemcpyHostToDevice, stream), "h2d bench ds sw");
            check_cuda(cudaStreamSynchronize(stream), "bench ds warm sync");
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                check_cuda(cudaGraphLaunch(sw_exec, stream), "bench ds sw");
                check_true(dspark16_commit_taps_from_dev_and_draft(
                               st, d_taps + 40ull * tap_cols, nullptr,
                               d_vst->vtoks, d_vst->ver_argmax, d_n_acc, &d_vst->pos0,
                               kd_cap + 1u, true, stream), "bench ds ov");
            }
            check_cuda(cudaStreamSynchronize(stream), "bench ds ov sync");
            auto t1 = std::chrono::steady_clock::now();
            const double ov_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

            auto t2 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                check_true(dspark16_draft_block(st, 2048, 40LL, stream), "bench ds leg draft");
                (void)dspark16_read_recommended_kd(st, stream);
                check_true(dspark16_commit_taps(st, d_taps + 40ull * tap_cols, nullptr, d_vst->vtoks, 6u, 40LL, stream),
                           "bench ds leg commit");
                check_cuda(cudaStreamSynchronize(stream), "bench ds leg sync");
            }
            auto t3 = std::chrono::steady_clock::now();
            const double leg_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;
            printf("  Microbench B=1 DSpark-24 sampled commit+draft: zero-sync overlap=%.3f ms/rd vs legacy synced=%.3f ms/rd (%.2fx)\n",
                   ov_ms, leg_ms, leg_ms / std::max(ov_ms, 1e-6));
        }

        cudaEventDestroy(ev_done);
        cudaGraphExecDestroy(sw_exec);
        cudaGraphDestroy(sw_graph);
        cudaFree(d_vst);
        cudaFree(d_sw_in);
        cudaFree(d_ctrl);
        cudaFree(d_n_acc);
        cudaFree(d_branch);
    }

    /* ------------------------------------------------------------------------
     * Test 5: DSpark-24 Long-Prefill Racecheck (>ring_slots) + 512K..1M Context Safety Audit
     * ------------------------------------------------------------------------ */
    printf("\n[Test 5] DSpark-24 Long-Prefill (>ring_slots WAW Fix) & 512K..1M Context Safety Audit...\n");
    {
        /* 5a. Long prefill rows=2100 > ring_slots=2048 at start_pos=0: must preserve sink_pins[0..31] + last 2048 ring slots with 0 WAW races! */
        dspark16_reset(st, stream);
        check_true(dspark16_commit_taps(st, d_taps, nullptr, d_toks, long_rows, 0LL, stream),
                   "ds long_rows=2100 commit");
        check_true(dspark16_draft_block(st, 1234, (int64_t)long_rows, stream), "ds draft after 2100 commit");
        DSpark16DeviceParams lp{};
        check_true(dspark16_read_params(st, &lp, stream), "ds read after 2100 commit");
        for (uint32_t j = 0u; j < gamma; ++j) {
            check_true(lp.draft_tokens[j] >= 0 && (uint32_t)lp.draft_tokens[j] < cfg.vocab_size && isfinite(lp.slot_prob[j]),
                       "ds 2100-row commit valid draft");
        }

        /* 5b. pos0 = 262144, 524288, 1048500 with sink_pins + WideEngram-56 + dev overlap parity */
        const uint32_t test_pos[3] = {262144u, 524288u, 1048500u};
        DFlash2VerifyState* d_vst = nullptr;
        uint32_t* d_n_acc = nullptr;
        check_cuda(cudaMalloc(&d_vst, sizeof(DFlash2VerifyState)), "ds 1m d_vst");
        check_cuda(cudaMalloc(&d_n_acc, sizeof(uint32_t)), "ds 1m d_n_acc");
        std::vector<__nv_bfloat16> h_pred_h((size_t)gamma * cfg.hidden_size);

        for (int pi = sanitizer_mode ? 2 : 0; pi < 3; ++pi) {
            const uint32_t p0 = test_pos[pi];
            dspark16_reset(st, stream);
            /* Populate sink pins [0..31] then context window [p0-64 .. p0-1] */
            check_true(dspark16_commit_taps(st, d_taps, nullptr, d_toks, 32u, 0LL, stream), "ds 1m sink pins");
            check_true(dspark16_commit_taps(st, d_taps + 32ull * tap_cols, nullptr, d_toks + 32u,
                                            64u, (int64_t)(p0 - 64u), stream), "ds 1m ctx tail");
            check_true(dspark16_draft_block(st, 555, (int64_t)p0, stream), "ds 1m draft");
            DSpark16DeviceParams p{};
            check_true(dspark16_read_params(st, &p, stream), "ds 1m read");
            check_true(dspark16_copy_pred_h_to_host(st, h_pred_h.data(), stream), "ds 1m pred_h");
            check_true(p.recommended_kd >= 1u && p.recommended_kd <= gamma && isfinite(p.slot0_prob), "ds 1m valid policy");
            for (uint32_t j = 0u; j < gamma; ++j) {
                check_true(p.draft_tokens[j] >= 0 && (uint32_t)p.draft_tokens[j] < cfg.vocab_size && isfinite(p.slot_prob[j]),
                           "ds 1m valid draft");
            }
            for (size_t k = 0u; k < h_pred_h.size(); ++k) {
                check_true(isfinite(__bfloat162float(h_pred_h[k])), "ds 1m pred_h finite");
            }

            /* Overlap commit_taps_from_dev_and_draft at pos0 = p0 vs cold reference */
            DFlash2VerifyState hv{};
            hv.pos0 = p0;
            hv.kd = gamma;
            hv.n_acc = 4u;
            hv.vtoks[0] = 555;
            for (uint32_t j = 1u; j <= 4u; ++j) hv.vtoks[j] = p.draft_tokens[j - 1u];
            hv.ver_argmax[4] = 8888;
            const uint32_t h_na = 4u;
            check_cuda(cudaMemcpyAsync(d_vst, &hv, sizeof(hv), cudaMemcpyHostToDevice, stream), "h2d ds 1m vst");
            check_cuda(cudaMemcpyAsync(d_n_acc, &h_na, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d ds 1m na");

            check_true(dspark16_commit_taps_from_dev_and_draft(
                           st, d_taps + 96ull * tap_cols, nullptr,
                           d_vst->vtoks, d_vst->ver_argmax, d_n_acc, &d_vst->pos0,
                           gamma + 1u, true, stream), "ds 1m dev overlap");
            DSpark16DeviceParams ov_1m{};
            check_true(dspark16_read_params(st, &ov_1m, stream), "ds 1m read ov");

            /* Cold reference at pos0 = p0 */
            dspark16_reset(st, stream);
            check_true(dspark16_commit_taps(st, d_taps, nullptr, d_toks, 32u, 0LL, stream), "ds 1m ref sink");
            check_true(dspark16_commit_taps(st, d_taps + 32ull * tap_cols, nullptr, d_toks + 32u,
                                            64u, (int64_t)(p0 - 64u), stream), "ds 1m ref tail");
            check_true(dspark16_commit_taps(st, d_taps + 96ull * tap_cols, nullptr,
                                            d_vst->vtoks, 5u, (int64_t)p0, stream), "ds 1m ref step");
            check_true(dspark16_draft_block(st, 8888, (int64_t)(p0 + 5u), stream), "ds 1m ref draft");
            DSpark16DeviceParams ref_1m{};
            check_true(dspark16_read_params(st, &ref_1m, stream), "ds 1m read ref");

            check_true(ov_1m.prefix_len == (int64_t)(p0 + 5u), "ds 1m ov prefix_len exact");
            check_true(ov_1m.recommended_kd == ref_1m.recommended_kd, "ds 1m ov rec_kd exact");
            for (uint32_t j = 0u; j < gamma; ++j) {
                check_true(ov_1m.draft_tokens[j] == ref_1m.draft_tokens[j], "ds 1m ov draft_tok exact");
            }
            printf("  pos0=%u: rec_kd=%u p0=%.3f ov_pfx=%lld PASS (bit-exact overlap, 0 NaN/Inf)\n",
                   p0, p.recommended_kd, p.slot0_prob, (long long)ov_1m.prefix_len);
        }
        cudaFree(d_vst);
        cudaFree(d_n_acc);
    }

    cudaFree(d_taps);
    cudaFree(d_toks);
    dspark16_free(st);
}

int main(int argc, char** argv) {
    std::string df2_dir;
    std::string ds24_dir;
    std::string test_filter = "all";
    int iters = 40;
    bool sanitizer_mode = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--df2-dir") == 0 && i + 1 < argc) {
            df2_dir = argv[++i];
        } else if (strcmp(argv[i], "--ds24-dir") == 0 && i + 1 < argc) {
            ds24_dir = argv[++i];
        } else if (strcmp(argv[i], "--test") == 0 && i + 1 < argc) {
            test_filter = argv[++i];
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--sanitizer") == 0) {
            sanitizer_mode = true;
        }
    }

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    check_cuda(cudaStreamCreate(&stream), "stream create");
    check_true(cublasCreate(&cublas) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
    check_true(cublasSetStream(cublas, stream) == CUBLAS_STATUS_SUCCESS, "cublasSetStream");

    run_rope_1m_accuracy_test(stream);

    /* Allocate shared synthetic Qwen4 target embed [248320, 2048] BF16 + FP8 lm_head [248320, 2048] */
    constexpr uint32_t V = 248320u;
    constexpr uint32_t E = 2048u;
    __nv_bfloat16* d_embed = nullptr;
    uint8_t* d_lm_fp8 = nullptr;
    float* d_lm_sc = nullptr;
    check_cuda(cudaMalloc(&d_embed, (size_t)V * E * sizeof(__nv_bfloat16)), "d_embed");
    {
        const uint64_t n = (uint64_t)V * E;
        fill_synthetic_bf16_kernel<<<(uint32_t)((n + 255ull) / 256ull), 256, 0, stream>>>(d_embed, n, 2026u, 0.25f);
    }
    WeightTensor embed_w{};
    embed_w.data            = d_embed;
    embed_w.rank            = 2u;
    embed_w.logical_dims[0] = V;
    embed_w.logical_dims[1] = E;
    embed_w.stored_dims[0]  = V;
    embed_w.stored_dims[1]  = E;
    embed_w.data_bytes      = (uint64_t)V * E * sizeof(__nv_bfloat16);
    embed_w.dtype           = Q4GB10_DTYPE_BF16;

    WeightTensor lm_head_w{};
    if (!df2_dir.empty()) {
        check_cuda(cudaMalloc(&d_lm_fp8, (size_t)V * E * sizeof(uint8_t)), "d_lm_fp8");
        check_cuda(cudaMalloc(&d_lm_sc, (size_t)V * sizeof(float)), "d_lm_sc");
        const uint64_t n = (uint64_t)V * E;
        fill_synthetic_fp8_lm_head_kernel<<<(uint32_t)((n + 255ull) / 256ull), 256, 0, stream>>>(d_lm_fp8, d_lm_sc, V, E);
        lm_head_w.data            = d_lm_fp8;
        lm_head_w.scales          = d_lm_sc;
        lm_head_w.rank            = 2u;
        lm_head_w.logical_dims[0] = V;
        lm_head_w.logical_dims[1] = E;
        lm_head_w.stored_dims[0]  = V;
        lm_head_w.stored_dims[1]  = E;
        lm_head_w.data_bytes      = (uint64_t)V * E * sizeof(uint8_t);
        lm_head_w.scale_bytes     = (uint64_t)V * sizeof(float);
        lm_head_w.dtype           = Q4GB10_DTYPE_FP8_ROW;
    }
    check_cuda(cudaStreamSynchronize(stream), "sync synth weights");

    if (!df2_dir.empty()) {
        run_dflash2_tests(df2_dir, embed_w, lm_head_w, cublas, stream, iters, sanitizer_mode, test_filter);
        if (d_lm_fp8) { cudaFree(d_lm_fp8); d_lm_fp8 = nullptr; }
        if (d_lm_sc)  { cudaFree(d_lm_sc);  d_lm_sc  = nullptr; }
    }
    if (!ds24_dir.empty() && (test_filter == "all" || test_filter == "ds24")) {
        run_dspark24_tests(ds24_dir, embed_w, stream, iters, sanitizer_mode);
    }

    cudaFree(d_embed);
    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    printf("\nALL STAGE 3C-C TESTS PASSED!\n");
    return 0;
}
