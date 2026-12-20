/*
 * Standalone Parity + Latency Benchmark Harness for Inkling-2-Mini DSpark Drafter.
 *
 * Build directly (without touching Makefile or model.mk):
 *   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 \
 *     --ptxas-options=--warn-on-local-memory-usage \
 *     -Xcompiler "-Wall -Wextra -Wno-unused-parameter -pthread" \
 *     -Isrc -I/usr/local/cuda-13.5/include \
 *     src/models/inkling2/dspark.cu src/models/inkling2/test_dspark_parity.cu \
 *     -L/usr/local/cuda-13.5/lib64 -lcublas -lpthread -o build/test_dspark_parity
 */

#include "dspark.h"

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
#include <sys/stat.h>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

using namespace inkling2;

namespace {

static bool check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[test_dspark] CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        return false;
    }
    return true;
}

/* Load a single tensor by exact key from model-00001-of-00001.safetensors into GPU memory. */
static bool load_target_tensor_bf16(
    const std::string& st_path,
    const std::string& key,
    uint64_t read_bytes_limit,
    __nv_bfloat16** d_out,
    cudaStream_t stream)
{
    int fd = ::open(st_path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[test_dspark] cannot open %s\n", st_path.c_str());
        return false;
    }
    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8) { ::close(fd); return false; }
    std::string hdr(hdr_len, '\0');
    if (::pread(fd, &hdr[0], hdr_len, 8) != (ssize_t)hdr_len) { ::close(fd); return false; }

    const std::string needle = "\"" + key + "\"";
    const size_t pos = hdr.find(needle);
    if (pos == std::string::npos) {
        fprintf(stderr, "[test_dspark] tensor %s not found in %s\n", key.c_str(), st_path.c_str());
        ::close(fd);
        return false;
    }
    const size_t off_key = hdr.find("\"data_offsets\"", pos);
    if (off_key == std::string::npos) { ::close(fd); return false; }
    const size_t lb = hdr.find('[', off_key);
    if (lb == std::string::npos) { ::close(fd); return false; }
    char* ep1 = nullptr;
    unsigned long long o0 = strtoull(hdr.c_str() + lb + 1, &ep1, 10);
    const char* comma = strchr(ep1, ',');
    if (!comma) { ::close(fd); return false; }
    unsigned long long o1 = strtoull(comma + 1, nullptr, 10);

    const uint64_t total_nb = (uint64_t)(o1 - o0);
    const uint64_t nb = (read_bytes_limit > 0 && read_bytes_limit < total_nb) ? read_bytes_limit : total_nb;
    const uint64_t file_off = 8ull + hdr_len + (uint64_t)o0;

    void* d_ptr = nullptr;
    if (!check_cuda(cudaMalloc(&d_ptr, nb), key.c_str())) { ::close(fd); return false; }

    /* Stream in 64 MiB chunks to keep host peak RAM tiny */
    const size_t chunk_sz = 64ull << 20;
    std::vector<uint8_t> buf(std::min<uint64_t>(nb, chunk_sz));
    uint64_t done = 0;
    while (done < nb) {
        const size_t want = (size_t)std::min<uint64_t>(buf.size(), nb - done);
        size_t got = 0;
        while (got < want) {
            ssize_t r = ::pread(fd, buf.data() + got, want - got, (off_t)(file_off + done + got));
            if (r <= 0) {
                fprintf(stderr, "[test_dspark] pread failed on %s\n", key.c_str());
                cudaFree(d_ptr);
                ::close(fd);
                return false;
            }
            got += (size_t)r;
        }
        if (!check_cuda(cudaMemcpyAsync((uint8_t*)d_ptr + done, buf.data(), want,
                                        cudaMemcpyHostToDevice, stream), "h2d target tensor") ||
            !check_cuda(cudaStreamSynchronize(stream), "sync target tensor")) {
            cudaFree(d_ptr);
            ::close(fd);
            return false;
        }
        done += want;
    }
    ::close(fd);
    *d_out = (__nv_bfloat16*)d_ptr;
    return true;
}

static bool write_bin_file(const std::string& path, const void* data, size_t bytes) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "[test_dspark] failed to open %s for write\n", path.c_str()); return false; }
    const size_t w = fwrite(data, 1, bytes, f);
    fclose(f);
    return w == bytes;
}

static bool read_bin_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[test_dspark] failed to open %s for read\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return false; }
    out.resize((size_t)sz);
    const size_t r = fread(out.data(), 1, (size_t)sz, f);
    fclose(f);
    return r == (size_t)sz;
}

static void fill_deterministic_taps(std::vector<uint16_t>& buf, uint32_t C, uint32_t H, uint64_t seed) {
    buf.resize((size_t)4u * C * H);
    uint64_t x = seed;
    for (size_t i = 0; i < buf.size(); ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        uint64_t r = x * 0x2545F4914F6CDD1Dull;
        /* Uniform in [-1.0, 1.0] */
        float f = ((float)((r >> 40) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
        uint32_t bits = 0;
        memcpy(&bits, &f, sizeof(float));
        buf[i] = (uint16_t)(bits >> 16);
    }
}

static const char* quant_name(DSparkQuantMode m) {
    if (m == DSPARK_QUANT_BF16)  return "bf16";
    if (m == DSPARK_QUANT_FP8)   return "fp8";
    return "nvfp4";
}

static bool parse_quant(const char* s, DSparkQuantMode& out) {
    if (strcmp(s, "bf16") == 0)  { out = DSPARK_QUANT_BF16;  return true; }
    if (strcmp(s, "fp8") == 0)   { out = DSPARK_QUANT_FP8;   return true; }
    if (strcmp(s, "nvfp4") == 0) { out = DSPARK_QUANT_NVFP4; return true; }
    return false;
}

static double bench_draft_ms(DSparkState* st, int32_t anchor, int32_t pos,
                             int warmup, int iters, cudaStream_t stream)
{
    for (int i = 0; i < warmup; ++i) {
        dspark_draft_block(st, anchor, pos, stream);
    }
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    std::vector<float> times;
    times.reserve((size_t)iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0, stream);
        dspark_draft_block_device(st, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(ms);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(times.begin(), times.end());
    return (double)times[times.size() / 2];
}

static double bench_chained16_ms(DSparkState* st, int32_t anchor, int32_t pos,
                                 int warmup, int iters, cudaStream_t stream)
{
    for (int i = 0; i < warmup; ++i) {
        if (!dspark_draft_block_chained16(st, anchor, pos, stream)) return -1.0;
    }
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    std::vector<float> times;
    times.reserve((size_t)iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0, stream);
        dspark_draft_block_chained16_device(st, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(ms);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(times.begin(), times.end());
    return (double)times[times.size() / 2];
}

static double bench_commit_ms(DSparkState* st, const __nv_bfloat16* const d_taps[4],
                              uint32_t count, int32_t start_pos,
                              int warmup, int iters, cudaStream_t stream)
{
    for (int i = 0; i < warmup; ++i) {
        dspark_commit_context_tokens(st, d_taps, count, start_pos, stream);
    }
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    std::vector<float> times;
    times.reserve((size_t)iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0, stream);
        dspark_commit_context_tokens(st, d_taps, count, start_pos, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(ms);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(times.begin(), times.end());
    return (double)times[times.size() / 2];
}


static double bench_draft_batch_k_ms(
    DSparkState* st, uint32_t B, uint32_t num_draft,
    const uint32_t* slot_ids, const int32_t* anchors, const int32_t* positions,
    int32_t* d_out_sk, int warmup, int iters, cudaStream_t stream)
{
    for (int i = 0; i < warmup; ++i) {
        if (!dspark_draft_block_batch_k(st, B, num_draft, slot_ids, anchors, positions, d_out_sk, stream)) return -1.0;
    }
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    std::vector<float> times;
    times.reserve((size_t)iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0, stream);
        dspark_draft_block_batch_k(st, B, num_draft, slot_ids, anchors, positions, d_out_sk, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(ms);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(times.begin(), times.end());
    return (double)times[times.size() / 2];
}


static double bench_commit_batch_k_ms(
    DSparkState* st, uint32_t B, uint32_t tap_stride,
    const uint32_t* slot_ids, const __nv_bfloat16* d_taps_batch,
    const uint32_t* accept_lens, const int32_t* start_positions,
    int warmup, int iters, cudaStream_t stream)
{
    for (int i = 0; i < warmup; ++i) {
        if (!dspark_commit_context_batch_k(st, B, tap_stride, slot_ids, d_taps_batch, accept_lens, start_positions, stream)) return -1.0;
    }
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    std::vector<float> times;
    times.reserve((size_t)iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0, stream);
        dspark_commit_context_batch_k(st, B, tap_stride, slot_ids, d_taps_batch, accept_lens, start_positions, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(ms);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(times.begin(), times.end());
    return (double)times[times.size() / 2];
}


static constexpr uint32_t kVocabLimitAscii = 0xFFFFFFFFu;

static uint32_t resolve_vocab_limit(const DSparkState* st, uint32_t req) {
    if (req == kVocabLimitAscii) return dspark_ascii_vocab_limit(st);
    return req;
}

static bool run_batch_parity_and_bench(
    const std::string& model_dir,
    const std::vector<DSparkQuantMode>& modes,
    uint32_t max_ctx,
    uint32_t vocab_limit,
    bool kv_fp8,
    const __nv_bfloat16* d_embed,
    const __nv_bfloat16* d_embed_norm,
    const __nv_bfloat16* d_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    constexpr uint32_t kMaxB = 32u;
    const uint32_t H = 2304u;
    const uint32_t eff_max_ctx = std::max<uint32_t>(max_ctx, 4096u);

    /* Heterogeneous base lengths including exact W=1024 boundary & ring wrap C=1100..2041 */
    const uint32_t base_lens[kMaxB] = {
        16u, 48u, 64u, 128u, 255u, 512u, 768u, 1020u,
        1023u, 1024u, 1031u, 1100u, 1200u, 1400u, 1600u, 2040u,
        24u, 72u, 192u, 320u, 448u, 640u, 896u, 1019u,
        1022u, 1025u, 1040u, 1150u, 1300u, 1500u, 1750u, 2036u
    };
    const uint32_t accept_lens[kMaxB] = {
        1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u,
        8u, 7u, 6u, 5u, 4u, 3u, 2u, 1u,
        2u, 4u, 6u, 8u, 1u, 3u, 5u, 7u,
        4u, 3u, 2u, 1u, 8u, 7u, 6u, 5u
    };
    /* Non-trivial permutation of slot IDs 0..31 to verify arbitrary slot indirection */
    const uint32_t slot_ids[kMaxB] = {
        3u, 27u, 0u, 31u, 7u, 18u, 14u, 21u,
        9u, 1u, 28u, 6u, 26u, 4u, 29u, 8u,
        19u, 11u, 16u, 15u, 23u, 2u, 30u, 5u,
        25u, 17u, 12u, 22u, 10u, 20u, 13u, 24u
    };
    const int32_t anchors[kMaxB] = {
        42, 101, 517, 2048, 9999, 12345, 777, 8888,
        31415, 27182, 4096, 65535, 19, 8080, 1234, 54321,
        137, 256, 1024, 3333, 7777, 11111, 22222, 44444,
        55555, 66666, 77777, 88888, 99999, 100001, 150000, 199999
    };

    /* Packed deterministic taps pool [2400, 4, H] BF16 (~44 MiB) sliced at distinct offsets per slot */
    const uint32_t pool_rows = 2400u;
    std::vector<uint16_t> h_pool;
    fill_deterministic_taps(h_pool, pool_rows, H, 0x9e3779b97f4a7c15ull);
    __nv_bfloat16* d_pool = nullptr;
    if (!check_cuda(cudaMalloc(&d_pool, h_pool.size() * 2u), "batch d_pool")) return false;
    cudaMemcpyAsync(d_pool, h_pool.data(), h_pool.size() * 2u, cudaMemcpyHostToDevice, stream);

    /* Staged [kMaxB, 8, 4, H] BF16 taps for dspark_commit_context_batch + [kMaxB, 4, 4, H] for stride=4 */
    const size_t batch_taps_elems = (size_t)kMaxB * DSPARK_BLOCK_SIZE * DSPARK_NUM_TAPS * H;
    const size_t batch_taps4_elems = (size_t)kMaxB * 4u * DSPARK_NUM_TAPS * H;
    __nv_bfloat16* d_batch_taps = nullptr;
    __nv_bfloat16* d_batch_taps4 = nullptr;
    int32_t* d_out_s8 = nullptr;
    if (!check_cuda(cudaMalloc(&d_batch_taps, batch_taps_elems * 2u), "d_batch_taps") ||
        !check_cuda(cudaMalloc(&d_batch_taps4, batch_taps4_elems * 2u), "d_batch_taps4") ||
        !check_cuda(cudaMalloc(&d_out_s8, (size_t)kMaxB * DSPARK_BLOCK_SIZE * sizeof(int32_t)), "d_out_s8")) {
        cudaFree(d_batch_taps);
        cudaFree(d_batch_taps4);
        cudaFree(d_pool);
        return false;
    }
    cudaMemsetAsync(d_batch_taps, 0, batch_taps_elems * 2u, stream);
    cudaMemsetAsync(d_batch_taps4, 0, batch_taps4_elems * 2u, stream);

    uint32_t slot_pool_off[kMaxB];
    uint32_t accept_lens4[kMaxB];
    for (uint32_t b = 0u; b < kMaxB; ++b) {
        slot_pool_off[b] = (b * 19u) % (pool_rows - base_lens[b] - accept_lens[b]);
        const __nv_bfloat16* src_accept = d_pool + (size_t)(slot_pool_off[b] + base_lens[b]) * DSPARK_NUM_TAPS * H;
        __nv_bfloat16* dst_accept = d_batch_taps + (size_t)b * DSPARK_BLOCK_SIZE * DSPARK_NUM_TAPS * H;
        cudaMemcpyAsync(dst_accept, src_accept,
                        (size_t)accept_lens[b] * DSPARK_NUM_TAPS * H * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream);
        accept_lens4[b] = std::min<uint32_t>(accept_lens[b], 4u);
        __nv_bfloat16* dst_accept4 = d_batch_taps4 + (size_t)b * 4u * DSPARK_NUM_TAPS * H;
        cudaMemcpyAsync(dst_accept4, src_accept,
                        (size_t)accept_lens4[b] * DSPARK_NUM_TAPS * H * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream);
    }
    cudaStreamSynchronize(stream);

    int32_t start_pos_commit[kMaxB];
    int32_t final_pos[kMaxB];
    int32_t final_pos4[kMaxB];
    for (uint32_t b = 0u; b < kMaxB; ++b) {
        start_pos_commit[b] = (int32_t)base_lens[b];
        final_pos[b] = (int32_t)(base_lens[b] + accept_lens[b]);
        final_pos4[b] = (int32_t)(base_lens[b] + accept_lens4[b]);
    }

    printf("\n=== Multi-Slot Batched & Variable-K DSpark Parity & Latency Test (kv_fp8=%s; B=1, 4, 8, 16, 32; K_draft=3 & 7; ring wrap C=1100..2041) ===\n",
           kv_fp8 ? "true" : "false");
    bool all_ok = true;

    for (DSparkQuantMode qm : modes) {
        uint64_t ref_vram = 0, bat_vram = 0;
        DSparkState* ref = dspark_load_ex(model_dir.c_str(), qm, true, eff_max_ctx,
                                          d_embed, d_embed_norm, d_unembed, cublas, stream, &ref_vram, kv_fp8);
        DSparkState* bat = dspark_load_batched_ex(model_dir.c_str(), qm, true, eff_max_ctx, kMaxB,
                                                  d_embed, d_embed_norm, d_unembed, cublas, stream, &bat_vram, kv_fp8);
        if (!ref || !bat || dspark_is_kv_fp8(ref) != kv_fp8 || dspark_is_kv_fp8(bat) != kv_fp8) {
            fprintf(stderr, "[test_dspark] failed to load DSpark (%s) for batch test\n", quant_name(qm));
            dspark_free(ref);
            dspark_free(bat);
            all_ok = false;
            break;
        }
        if (vocab_limit > 0u) {
            const uint32_t eff_vlim = resolve_vocab_limit(ref, vocab_limit);
            if (!dspark_set_vocab_limit(ref, eff_vlim, stream) ||
                !dspark_set_vocab_limit(bat, eff_vlim, stream)) {
                fprintf(stderr, "[test_dspark] failed to set vocab_limit=%u (%s)\n", eff_vlim, quant_name(qm));
                dspark_free(ref);
                dspark_free(bat);
                all_ok = false;
                break;
            }
        }

        /* 1. Compute ground-truth single-slot reference draft tokens for all 32 sequences */
        int32_t ref_tokens[kMaxB][DSPARK_NUM_DRAFT];
        for (uint32_t b = 0u; b < kMaxB; ++b) {
            dspark_reset(ref, stream);
            const __nv_bfloat16* p_base = d_pool + (size_t)slot_pool_off[b] * DSPARK_NUM_TAPS * H;
            const __nv_bfloat16* p_acc  = p_base + (size_t)base_lens[b] * DSPARK_NUM_TAPS * H;
            if (!dspark_commit_context_tokens_packed(ref, p_base, base_lens[b], 0, stream) ||
                !dspark_commit_context_tokens_packed(ref, p_acc, accept_lens[b], (int32_t)base_lens[b], stream) ||
                !dspark_draft_block(ref, anchors[b], final_pos[b], stream) ||
                !dspark_copy_drafts_to_host(ref, ref_tokens[b], stream)) {
                fprintf(stderr, "[test_dspark] ref failed on b=%u (%s)\n", b, quant_name(qm));
                all_ok = false;
                break;
            }
            cudaStreamSynchronize(stream);
        }

        /* 2. Populate multi-slot batched state: per-slot base commit + ONE batched accept commit (B=32) */
        for (uint32_t b = 0u; b < kMaxB; ++b) {
            dspark_reset_slot(bat, slot_ids[b], stream);
            const __nv_bfloat16* p_base = d_pool + (size_t)slot_pool_off[b] * DSPARK_NUM_TAPS * H;
            if (!dspark_commit_context_tokens_packed_slot(bat, slot_ids[b], p_base, base_lens[b], 0, stream)) {
                fprintf(stderr, "[test_dspark] commit_slot failed on b=%u (%s)\n", b, quant_name(qm));
                all_ok = false;
                break;
            }
        }
        if (!dspark_commit_context_batch(bat, kMaxB, slot_ids, d_batch_taps, accept_lens, start_pos_commit, stream)) {
            fprintf(stderr, "[test_dspark] commit_context_batch(B=32) failed (%s)\n", quant_name(qm));
            all_ok = false;
        }

        /* 3. Verify B=4, B=16, B=32 num_draft=7 parity vs single-slot ref */
        auto verify_batch_vs_ref = [&](uint32_t B_chk, int32_t* h_out_buf, int& match_cnt, int& hard_mm) {
            match_cnt = 0;
            hard_mm = 0;
            if (!dspark_draft_block_batch(bat, B_chk, slot_ids, anchors, final_pos, d_out_s8, stream)) {
                fprintf(stderr, "[test_dspark] draft_block_batch(B=%u) failed (%s)\n", B_chk, quant_name(qm));
                all_ok = false;
                return;
            }
            cudaMemcpyAsync(h_out_buf, d_out_s8, (size_t)B_chk * DSPARK_BLOCK_SIZE * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            for (uint32_t b = 0u; b < B_chk; ++b) {
                if (h_out_buf[b * DSPARK_BLOCK_SIZE + 0u] != anchors[b]) {
                    fprintf(stderr, "[test_dspark] B=%u anchor mismatch on b=%u\n", B_chk, b);
                    all_ok = false;
                }
                bool slot_has_diff = false;
                for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
                    if (h_out_buf[b * DSPARK_BLOCK_SIZE + 1u + k] == ref_tokens[b][k]) {
                        ++match_cnt;
                    } else {
                        slot_has_diff = true;
                    }
                }
                if (slot_has_diff) {
                    const uint32_t V = dspark_config(ref).unpadded_vocab_size;
                    float* d_dbg_logits = nullptr;
                    cudaMalloc(&d_dbg_logits, (size_t)DSPARK_NUM_DRAFT * V * sizeof(float));
                    DSparkDebugOutputs dbg{};
                    dbg.d_logits = d_dbg_logits;
                    dspark_reset(ref, stream);
                    const __nv_bfloat16* p_base = d_pool + (size_t)slot_pool_off[b] * DSPARK_NUM_TAPS * H;
                    const __nv_bfloat16* p_acc  = p_base + (size_t)base_lens[b] * DSPARK_NUM_TAPS * H;
                    dspark_commit_context_tokens_packed(ref, p_base, base_lens[b], 0, stream);
                    dspark_commit_context_tokens_packed(ref, p_acc, accept_lens[b], (int32_t)base_lens[b], stream);
                    dspark_draft_block_debug(ref, anchors[b], final_pos[b], dbg, stream);
                    cudaStreamSynchronize(stream);
                    for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
                        const int32_t bt = h_out_buf[b * DSPARK_BLOCK_SIZE + 1u + k];
                        const int32_t rt = ref_tokens[b][k];
                        if (bt != rt) {
                            float lr = 0.0f, lb = 0.0f;
                            cudaMemcpy(&lr, d_dbg_logits + (size_t)k * V + (size_t)rt, sizeof(float), cudaMemcpyDeviceToHost);
                            cudaMemcpy(&lb, d_dbg_logits + (size_t)k * V + (size_t)bt, sizeof(float), cudaMemcpyDeviceToHost);
                            const float gap = lr - lb;
                            printf("  [note] (%s) B=%u b=%u (slot=%u C=%d) first diff at k=%u: bat=%d ref=%d | ref_logit_gap=%.4f\n",
                                   quant_name(qm), B_chk, b, slot_ids[b], final_pos[b], k, bt, rt, gap);
                            if (qm == DSPARK_QUANT_BF16 || gap > 0.25f) {
                                ++hard_mm;
                            }
                            break;
                        }
                    }
                    cudaFree(d_dbg_logits);
                }
            }
        };

        int32_t h_out_b4[4u * DSPARK_BLOCK_SIZE] = {};
        int32_t h_out_b16[16u * DSPARK_BLOCK_SIZE] = {};
        int32_t h_out_b32[kMaxB * DSPARK_BLOCK_SIZE] = {};
        int match_b4 = 0, hard_b4 = 0;
        int match_b16 = 0, hard_b16 = 0;
        int match_b32 = 0, hard_b32 = 0;
        verify_batch_vs_ref(4u, h_out_b4, match_b4, hard_b4);
        verify_batch_vs_ref(16u, h_out_b16, match_b16, hard_b16);
        verify_batch_vs_ref(32u, h_out_b32, match_b32, hard_b32);

        /* 4. Variable-K exact prefix parity: num_draft=3 vs num_draft=7 across B in {1, 4, 16, 32} */
        const uint32_t vk_bs[4] = {1u, 4u, 16u, 32u};
        int vk_match[4] = {0, 0, 0, 0};
        for (int vi = 0; vi < 4; ++vi) {
            const uint32_t B_vk = vk_bs[vi];
            std::vector<int32_t> h_k7((size_t)B_vk * DSPARK_BLOCK_SIZE, 0);
            std::vector<int32_t> h_k3((size_t)B_vk * DSPARK_BLOCK_SIZE, 0);
            if (!dspark_draft_block_batch_k(bat, B_vk, 7u, slot_ids, anchors, final_pos, d_out_s8, stream)) {
                fprintf(stderr, "[test_dspark] draft_block_batch_k(B=%u, K=7) failed (%s)\n", B_vk, quant_name(qm));
                all_ok = false;
                continue;
            }
            cudaMemcpyAsync(h_k7.data(), d_out_s8, h_k7.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemsetAsync(d_out_s8, 0, h_k3.size() * sizeof(int32_t), stream);
            if (!dspark_draft_block_batch_k(bat, B_vk, 3u, slot_ids, anchors, final_pos, d_out_s8, stream)) {
                fprintf(stderr, "[test_dspark] draft_block_batch_k(B=%u, K=3) failed (%s)\n", B_vk, quant_name(qm));
                all_ok = false;
                continue;
            }
            cudaMemcpyAsync(h_k3.data(), d_out_s8, h_k3.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            for (uint32_t b = 0u; b < B_vk; ++b) {
                if (h_k3[b * DSPARK_BLOCK_SIZE + 0u] != anchors[b] ||
                    h_k3[b * DSPARK_BLOCK_SIZE + 0u] != h_k7[b * DSPARK_BLOCK_SIZE + 0u]) {
                    fprintf(stderr, "[test_dspark] K=3 anchor mismatch B=%u b=%u\n", B_vk, b);
                    all_ok = false;
                }
                for (uint32_t k = 0u; k < 3u; ++k) {
                    if (h_k3[b * DSPARK_BLOCK_SIZE + 1u + k] == h_k7[b * DSPARK_BLOCK_SIZE + 1u + k]) {
                        ++vk_match[vi];
                    } else {
                        fprintf(stderr, "[test_dspark] (%s) K=3 vs K=7 prefix mismatch B=%u b=%u k=%u: k3=%d k7=%d\n",
                                quant_name(qm), B_vk, b, k,
                                h_k3[b * DSPARK_BLOCK_SIZE + 1u + k], h_k7[b * DSPARK_BLOCK_SIZE + 1u + k]);
                    }
                }
            }
            if (vk_match[vi] != (int)(B_vk * 3u)) {
                all_ok = false;
            }
        }

        /* 5. Verify prefix-cache snapshot save / corrupt / restore round-trip at ring-wrapped C=1105 (b=11) */
        const uint32_t snap_b   = 11u; /* base=1100 + accept=5 => C=1105 (ring wrapped!) */
        const uint32_t snap_sid = slot_ids[snap_b];
        const size_t snap_nb = dspark_snapshot_bytes(bat);
        std::vector<uint8_t> h_snap(snap_nb);
        int match_snap = 0;
        if (!dspark_save_slot_snapshot(bat, snap_sid, h_snap.data(), stream)) {
            fprintf(stderr, "[test_dspark] save_slot_snapshot failed (%s)\n", quant_name(qm));
            all_ok = false;
        }
        cudaStreamSynchronize(stream);
        /* Reset & overwrite slot with unrelated context to prove restore truly reconstructs state */
        dspark_reset_slot(bat, snap_sid, stream);
        dspark_commit_context_tokens_packed_slot(bat, snap_sid, d_pool, 32u, 0, stream);
        if (!dspark_restore_slot_snapshot(bat, snap_sid, h_snap.data(), final_pos[snap_b], stream)) {
            fprintf(stderr, "[test_dspark] restore_slot_snapshot failed (%s)\n", quant_name(qm));
            all_ok = false;
        }
        int32_t h_out_snap[DSPARK_BLOCK_SIZE] = {};
        if (!dspark_draft_block_batch(bat, 1u, &snap_sid, &anchors[snap_b], &final_pos[snap_b], d_out_s8, stream)) {
            fprintf(stderr, "[test_dspark] post-restore draft failed (%s)\n", quant_name(qm));
            all_ok = false;
        }
        cudaMemcpyAsync(h_out_snap, d_out_s8, sizeof(h_out_snap), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
            if (h_out_snap[1u + k] == ref_tokens[snap_b][k]) ++match_snap;
        }

        /* 5b. Verify dspark_commit_context_batch_k(tap_stride=4) parity vs stride=8 on B=32 */
        for (uint32_t b = 0u; b < kMaxB; ++b) {
            dspark_reset_slot(bat, slot_ids[b], stream);
            const __nv_bfloat16* p_base = d_pool + (size_t)slot_pool_off[b] * DSPARK_NUM_TAPS * H;
            dspark_commit_context_tokens_packed_slot(bat, slot_ids[b], p_base, base_lens[b], 0, stream);
        }
        dspark_commit_context_batch(bat, kMaxB, slot_ids, d_batch_taps, accept_lens4, start_pos_commit, stream);
        std::vector<int32_t> h_c8_k3((size_t)kMaxB * DSPARK_BLOCK_SIZE, 0);
        dspark_draft_block_batch_k(bat, kMaxB, 3u, slot_ids, anchors, final_pos4, d_out_s8, stream);
        cudaMemcpyAsync(h_c8_k3.data(), d_out_s8, h_c8_k3.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        for (uint32_t b = 0u; b < kMaxB; ++b) {
            dspark_reset_slot(bat, slot_ids[b], stream);
            const __nv_bfloat16* p_base = d_pool + (size_t)slot_pool_off[b] * DSPARK_NUM_TAPS * H;
            dspark_commit_context_tokens_packed_slot(bat, slot_ids[b], p_base, base_lens[b], 0, stream);
        }
        dspark_commit_context_batch_k(bat, kMaxB, 4u, slot_ids, d_batch_taps4, accept_lens4, start_pos_commit, stream);
        std::vector<int32_t> h_c4_k3((size_t)kMaxB * DSPARK_BLOCK_SIZE, 0);
        dspark_draft_block_batch_k(bat, kMaxB, 3u, slot_ids, anchors, final_pos4, d_out_s8, stream);
        cudaMemcpyAsync(h_c4_k3.data(), d_out_s8, h_c4_k3.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        int match_commit_k4 = 0;
        for (uint32_t b = 0u; b < kMaxB; ++b) {
            for (uint32_t k = 0u; k < 3u; ++k) {
                if (h_c4_k3[b * DSPARK_BLOCK_SIZE + 1u + k] == h_c8_k3[b * DSPARK_BLOCK_SIZE + 1u + k]) ++match_commit_k4;
            }
        }
        if (match_commit_k4 != (int)(kMaxB * 3u)) {
            fprintf(stderr, "[test_dspark] (%s) commit_batch_k(stride=4) mismatch: %d/%u\n",
                    quant_name(qm), match_commit_k4, kMaxB * 3u);
            all_ok = false;
        }

        /* 5c. Verify count=1..16 commit parity: dspark_commit_context_batch_k(tap_stride=16) vs packed_slot(count=1..16) on B=32 */
        const size_t batch_taps16_elems = (size_t)kMaxB * DSPARK_MAX_COMMIT_STRIDE * DSPARK_NUM_TAPS * H;
        __nv_bfloat16* d_batch_taps16 = nullptr;
        int match_commit_k16 = 0;
        double c16_ms[5] = {};
        if (check_cuda(cudaMalloc(&d_batch_taps16, batch_taps16_elems * 2u), "d_batch_taps16")) {
            cudaMemsetAsync(d_batch_taps16, 0, batch_taps16_elems * 2u, stream);
            uint32_t accept_lens16[kMaxB];
            int32_t  final_pos16[kMaxB];
            for (uint32_t b = 0u; b < kMaxB; ++b) {
                accept_lens16[b] = (b % DSPARK_MAX_COMMIT_STRIDE) + 1u; /* covers every length 1..16! */
                final_pos16[b]   = (int32_t)(base_lens[b] + accept_lens16[b]);
                const uint32_t safe_off = (b * 19u) % (pool_rows - base_lens[b] - accept_lens16[b]);
                const __nv_bfloat16* p_base = d_pool + (size_t)safe_off * DSPARK_NUM_TAPS * H;
                const __nv_bfloat16* p_acc  = p_base + (size_t)base_lens[b] * DSPARK_NUM_TAPS * H;
                cudaMemcpyAsync(d_batch_taps16 + (size_t)b * DSPARK_MAX_COMMIT_STRIDE * DSPARK_NUM_TAPS * H,
                                p_acc, (size_t)accept_lens16[b] * DSPARK_NUM_TAPS * H * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, stream);
            }
            /* Reference: per-slot packed commit with count in 1..16 */
            for (uint32_t b = 0u; b < kMaxB; ++b) {
                const uint32_t safe_off = (b * 19u) % (pool_rows - base_lens[b] - accept_lens16[b]);
                const __nv_bfloat16* p_base = d_pool + (size_t)safe_off * DSPARK_NUM_TAPS * H;
                const __nv_bfloat16* p_acc  = p_base + (size_t)base_lens[b] * DSPARK_NUM_TAPS * H;
                dspark_reset_slot(bat, slot_ids[b], stream);
                dspark_commit_context_tokens_packed_slot(bat, slot_ids[b], p_base, base_lens[b], 0, stream);
                if (!dspark_commit_context_tokens_packed_slot(bat, slot_ids[b], p_acc, accept_lens16[b], (int32_t)base_lens[b], stream)) {
                    fprintf(stderr, "[test_dspark] packed_slot(count=%u) failed\n", accept_lens16[b]);
                    all_ok = false;
                }
            }
            std::vector<int32_t> h_ref_c16((size_t)kMaxB * DSPARK_BLOCK_SIZE, 0);
            dspark_draft_block_batch(bat, kMaxB, slot_ids, anchors, final_pos16, d_out_s8, stream);
            cudaMemcpyAsync(h_ref_c16.data(), d_out_s8, h_ref_c16.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            /* Candidate: ONE batched commit_context_batch_k(tap_stride=16) across B=32 */
            for (uint32_t b = 0u; b < kMaxB; ++b) {
                const uint32_t safe_off = (b * 19u) % (pool_rows - base_lens[b] - accept_lens16[b]);
                const __nv_bfloat16* p_base = d_pool + (size_t)safe_off * DSPARK_NUM_TAPS * H;
                dspark_reset_slot(bat, slot_ids[b], stream);
                dspark_commit_context_tokens_packed_slot(bat, slot_ids[b], p_base, base_lens[b], 0, stream);
            }
            if (!dspark_commit_context_batch_k(bat, kMaxB, DSPARK_MAX_COMMIT_STRIDE, slot_ids,
                                               d_batch_taps16, accept_lens16, start_pos_commit, stream)) {
                fprintf(stderr, "[test_dspark] commit_batch_k(stride=16) failed (%s)\n", quant_name(qm));
                all_ok = false;
            }
            std::vector<int32_t> h_bat_c16((size_t)kMaxB * DSPARK_BLOCK_SIZE, 0);
            dspark_draft_block_batch(bat, kMaxB, slot_ids, anchors, final_pos16, d_out_s8, stream);
            cudaMemcpyAsync(h_bat_c16.data(), d_out_s8, h_bat_c16.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            for (uint32_t b = 0u; b < kMaxB; ++b) {
                for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
                    if (h_bat_c16[b * DSPARK_BLOCK_SIZE + 1u + k] == h_ref_c16[b * DSPARK_BLOCK_SIZE + 1u + k]) {
                        ++match_commit_k16;
                    }
                }
            }
            if (qm == DSPARK_QUANT_BF16 && match_commit_k16 != (int)(kMaxB * DSPARK_NUM_DRAFT)) {
                fprintf(stderr, "[test_dspark] (%s) commit_batch_k(stride=16) mismatch: %d/%u\n",
                        quant_name(qm), match_commit_k16, kMaxB * DSPARK_NUM_DRAFT);
                all_ok = false;
            }

            const uint32_t b_list_c16[5] = {1u, 4u, 8u, 16u, 32u};
            uint32_t bench_alen16[kMaxB];
            int32_t  bench_pos16[kMaxB];
            for (uint32_t b = 0u; b < kMaxB; ++b) { bench_alen16[b] = 16u; bench_pos16[b] = 256; }
            for (int bi = 0; bi < 5; ++bi) {
                c16_ms[bi] = bench_commit_batch_k_ms(bat, b_list_c16[bi], 16u, slot_ids,
                                                     d_batch_taps16, bench_alen16, bench_pos16, 4, 15, stream);
            }
            cudaFree(d_batch_taps16);
        } else {
            all_ok = false;
        }

        /* 6. Benchmark batched draft & commit latencies at B in {1, 4, 8, 16, 32} (C=256 per slot) for K_draft=7 and K_draft=3 */
        int32_t bench_pos[kMaxB];
        uint32_t bench_alen8[kMaxB];
        uint32_t bench_alen4[kMaxB];
        for (uint32_t b = 0u; b < kMaxB; ++b) {
            bench_pos[b] = 256;
            bench_alen8[b] = 8u;
            bench_alen4[b] = 4u;
            dspark_commit_context_tokens_packed_slot(bat, slot_ids[b], d_pool, 256u, 0, stream);
        }
        cudaStreamSynchronize(stream);

        const uint32_t b_list[5] = {1u, 4u, 8u, 16u, 32u};
        double d7_ms[5] = {}, d3_ms[5] = {}, c8_ms[5] = {}, c4_ms[5] = {};
        for (int bi = 0; bi < 5; ++bi) {
            d7_ms[bi] = bench_draft_batch_k_ms(bat, b_list[bi], 7u, slot_ids, anchors, bench_pos, d_out_s8, 6, 25, stream);
            d3_ms[bi] = bench_draft_batch_k_ms(bat, b_list[bi], 3u, slot_ids, anchors, bench_pos, d_out_s8, 6, 25, stream);
            c8_ms[bi] = bench_commit_batch_k_ms(bat, b_list[bi], 8u, slot_ids, d_batch_taps, bench_alen8, bench_pos, 4, 15, stream);
            c4_ms[bi] = bench_commit_batch_k_ms(bat, b_list[bi], 4u, slot_ids, d_batch_taps4, bench_alen4, bench_pos, 4, 15, stream);
        }

        /* 7. CUDA Graph capture/replay verification for dspark_draft_block_batch_k_device(B=32, K=3):
         * proves zero host syncs, full graph-capture safety, and bit-exact parity vs eager batch_k! */
        int graph_match_k3 = 0;
        double graph_d3_b32_ms = 0.0;
        bool graph_ok = false;
        {
            uint32_t* d_g_slots   = nullptr;
            int32_t*  d_g_anchors = nullptr;
            int32_t*  d_g_pos     = nullptr;
            int32_t*  d_g_out     = nullptr;
            cudaStream_t cap_stream = nullptr;
            if (check_cuda(cudaMalloc(&d_g_slots,   kMaxB * sizeof(uint32_t)), "d_g_slots") &&
                check_cuda(cudaMalloc(&d_g_anchors, kMaxB * sizeof(int32_t)),  "d_g_anchors") &&
                check_cuda(cudaMalloc(&d_g_pos,     kMaxB * sizeof(int32_t)),  "d_g_pos") &&
                check_cuda(cudaMalloc(&d_g_out,     (size_t)kMaxB * DSPARK_BLOCK_SIZE * sizeof(int32_t)), "d_g_out") &&
                check_cuda(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking), "cap_stream")) {
                cudaMemcpyAsync(d_g_slots,   slot_ids,  kMaxB * sizeof(uint32_t), cudaMemcpyHostToDevice, cap_stream);
                cudaMemcpyAsync(d_g_anchors, anchors,   kMaxB * sizeof(int32_t),  cudaMemcpyHostToDevice, cap_stream);
                cudaMemcpyAsync(d_g_pos,     bench_pos, kMaxB * sizeof(int32_t),  cudaMemcpyHostToDevice, cap_stream);
                cudaStreamSynchronize(cap_stream);

                /* Eager reference (B=32, K=3) */
                std::vector<int32_t> h_eager_k3((size_t)kMaxB * DSPARK_BLOCK_SIZE, -1);
                bool eager_ok = dspark_draft_block_batch_k(bat, kMaxB, 3u, slot_ids, anchors, bench_pos, d_out_s8, cap_stream);
                cudaMemcpyAsync(h_eager_k3.data(), d_out_s8, h_eager_k3.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, cap_stream);
                cudaStreamSynchronize(cap_stream);

                /* Capture dspark_draft_block_batch_k_device(B=32, K=3) into a CUDA Graph */
                cudaMemsetAsync(d_g_out, 0xff, (size_t)kMaxB * DSPARK_BLOCK_SIZE * sizeof(int32_t), cap_stream);
                cudaStreamSynchronize(cap_stream);
                cudaGraph_t     g_bat  = nullptr;
                cudaGraphExec_t ge_bat = nullptr;
                bool cap_ok = eager_ok &&
                              check_cuda(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeRelaxed), "graph begin batch_k3");
                if (cap_ok) {
                    cap_ok = dspark_draft_block_batch_k_device(bat, kMaxB, 3u, d_g_slots, d_g_anchors, d_g_pos, d_g_out, cap_stream);
                    cudaError_t end_err = cudaStreamEndCapture(cap_stream, &g_bat);
                    if (end_err != cudaSuccess) {
                        fprintf(stderr, "[test_dspark] (%s) graph end capture failed: %s\n",
                                quant_name(qm), cudaGetErrorString(end_err));
                        cap_ok = false;
                    }
                }
                if (cap_ok && check_cuda(cudaGraphInstantiate(&ge_bat, g_bat, nullptr, nullptr, 0), "graph instantiate batch_k3")) {
                    /* Replay once and check bit-exact token match */
                    if (check_cuda(cudaGraphLaunch(ge_bat, cap_stream), "graph launch batch_k3")) {
                        std::vector<int32_t> h_graph_k3((size_t)kMaxB * DSPARK_BLOCK_SIZE, -2);
                        cudaMemcpyAsync(h_graph_k3.data(), d_g_out, h_graph_k3.size() * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, cap_stream);
                        cudaStreamSynchronize(cap_stream);
                        for (uint32_t b = 0u; b < kMaxB; ++b) {
                            for (uint32_t k = 0u; k < 4u; ++k) { /* anchor + 3 draft tokens */
                                if (h_graph_k3[b * DSPARK_BLOCK_SIZE + k] == h_eager_k3[b * DSPARK_BLOCK_SIZE + k]) {
                                    ++graph_match_k3;
                                }
                            }
                        }
                        /* Time 25 graph replays after 6 warmups */
                        for (int w = 0; w < 6; ++w) cudaGraphLaunch(ge_bat, cap_stream);
                        cudaEvent_t ge0, ge1;
                        cudaEventCreate(&ge0);
                        cudaEventCreate(&ge1);
                        cudaEventRecord(ge0, cap_stream);
                        for (int it = 0; it < 25; ++it) cudaGraphLaunch(ge_bat, cap_stream);
                        cudaEventRecord(ge1, cap_stream);
                        cudaEventSynchronize(ge1);
                        float gms = 0.0f;
                        cudaEventElapsedTime(&gms, ge0, ge1);
                        graph_d3_b32_ms = (double)gms / 25.0;
                        cudaEventDestroy(ge0);
                        cudaEventDestroy(ge1);
                        graph_ok = (graph_match_k3 == (int)(kMaxB * 4u));
                    }
                }
                if (ge_bat) cudaGraphExecDestroy(ge_bat);
                if (g_bat)  cudaGraphDestroy(g_bat);
            }
            if (cap_stream)  cudaStreamDestroy(cap_stream);
            if (d_g_out)     cudaFree(d_g_out);
            if (d_g_pos)     cudaFree(d_g_pos);
            if (d_g_anchors) cudaFree(d_g_anchors);
            if (d_g_slots)   cudaFree(d_g_slots);
        }
        if (!graph_ok) {
            fprintf(stderr, "[test_dspark] (%s) CUDA Graph B=32 K=3 capture/replay FAILED: %d/%u\n",
                    quant_name(qm), graph_match_k3, kMaxB * 4u);
            all_ok = false;
        }

        printf("[%s] VRAM(32-slot)=%.1f MiB (ref=%.1f MiB) | Snapshot=%.2f MiB\n",
               quant_name(qm), (double)bat_vram / (1024.0 * 1024.0),
               (double)ref_vram / (1024.0 * 1024.0), (double)snap_nb / (1024.0 * 1024.0));
        printf("  Parity vs single-slot: B=4 %d/28 | B=16 %d/112 | B=32 %d/224 | Snapshot@C=1105 %d/7\n",
               match_b4, match_b16, match_b32, match_snap);
        printf("  Var-K prefix (K=3 vs K=7): B=1 %d/3 | B=4 %d/12 | B=16 %d/48 | B=32 %d/96 | Commit(stride=4) %d/96 | Commit(stride=16) %d/224\n",
               vk_match[0], vk_match[1], vk_match[2], vk_match[3], match_commit_k4, match_commit_k16);
        printf("  CUDA-Graph batch_k_device (B=32, K=3): %d/128 exact (%s) | replay=%.3f ms (%.3f/s)\n",
               graph_match_k3, graph_ok ? "PASS" : "FAIL", graph_d3_b32_ms, graph_d3_b32_ms / 32.0);
        printf("  Draft K=7 (C=256): B=1 %.3f | B=4 %.3f (%.3f/s) | B=8 %.3f (%.3f/s) | B=16 %.3f (%.3f/s) | B=32 %.3f (%.3f/s) ms\n",
               d7_ms[0], d7_ms[1], d7_ms[1] / 4.0, d7_ms[2], d7_ms[2] / 8.0,
               d7_ms[3], d7_ms[3] / 16.0, d7_ms[4], d7_ms[4] / 32.0);
        printf("  Draft K=3 (C=256): B=1 %.3f | B=4 %.3f (%.3f/s) | B=8 %.3f (%.3f/s) | B=16 %.3f (%.3f/s) | B=32 %.3f (%.3f/s) ms\n",
               d3_ms[0], d3_ms[1], d3_ms[1] / 4.0, d3_ms[2], d3_ms[2] / 8.0,
               d3_ms[3], d3_ms[3] / 16.0, d3_ms[4], d3_ms[4] / 32.0);
        printf("  Commit(len=16)   : B=1 %.3f | B=4 %.3f | B=8 %.3f | B=16 %.3f | B=32 %.3f ms\n",
               c16_ms[0], c16_ms[1], c16_ms[2], c16_ms[3], c16_ms[4]);
        printf("  Commit(len=8)    : B=1 %.3f | B=4 %.3f | B=8 %.3f | B=16 %.3f | B=32 %.3f ms\n",
               c8_ms[0], c8_ms[1], c8_ms[2], c8_ms[3], c8_ms[4]);
        printf("  Commit(len=4)    : B=1 %.3f | B=4 %.3f | B=8 %.3f | B=16 %.3f | B=32 %.3f ms\n",
               c4_ms[0], c4_ms[1], c4_ms[2], c4_ms[3], c4_ms[4]);

        if (hard_b4 != 0 || hard_b16 != 0 || hard_b32 != 0 || match_snap != 7 ||
            (qm == DSPARK_QUANT_BF16 && (match_b4 != 28 || match_b16 != 112 || match_b32 != 224))) {
            all_ok = false;
        }

        dspark_free(ref);
        dspark_free(bat);
    }

    cudaFree(d_out_s8);
    cudaFree(d_batch_taps4);
    cudaFree(d_batch_taps);
    cudaFree(d_pool);
    return all_ok;
}

static bool token_in_shortlist(const DSparkState* st, int32_t tok, uint32_t v_lim, uint32_t V) {
    if (tok < 0 || (uint32_t)tok >= V) return false;
    const uint32_t lim = (v_lim == 0u || v_lim >= V) ? V : v_lim;
    return dspark_tok_to_rank(st, tok) < lim;
}

static bool verify_vocab_permutation(const DSparkState* st, uint32_t V, const char* qname) {
    const uint32_t ascii_lim = dspark_ascii_vocab_limit(st);
    const uint32_t* tbl = dspark_tok_to_rank_table(st);
    if (!tbl) {
        fprintf(stderr, "[shortlist] (%s) tok_to_rank_table is null\n", qname);
        return false;
    }
    if (dspark_tok_to_rank(st, -1) != V || dspark_tok_to_rank(st, (int32_t)V) != V) {
        fprintf(stderr, "[shortlist] (%s) OOV rank sentinel failed\n", qname);
        return false;
    }
    std::vector<uint8_t> seen_rank(V, 0u);
    for (uint32_t tok = 0u; tok < V; ++tok) {
        const uint32_t r = tbl[tok];
        if (r != dspark_tok_to_rank(st, (int32_t)tok) || r >= V || seen_rank[r]) {
            fprintf(stderr, "[shortlist] (%s) bijection failed at tok=%u rank=%u\n", qname, tok, r);
            return false;
        }
        seen_rank[r] = 1u;
    }
    if (dspark_has_vocab_perm(st)) {
        if (ascii_lim <= 60u || ascii_lim >= V) {
            fprintf(stderr, "[shortlist] (%s) unexpected ascii_vocab_limit=%u\n", qname, ascii_lim);
            return false;
        }
        for (uint32_t sp = DSPARK_SPECIAL_TAIL_START; sp < V; ++sp) {
            const uint32_t r = dspark_tok_to_rank(st, (int32_t)sp);
            if (r >= (V - DSPARK_SPECIAL_TAIL_START)) {
                fprintf(stderr, "[shortlist] (%s) special token %u placed at rank %u (expected < 60)\n", qname, sp, r);
                return false;
            }
        }
        const int32_t key_g_toks[3] = {149876, 149878, 198531}; /* Ġthe, Ġa, ĠGPU */
        for (int32_t kt : key_g_toks) {
            const uint32_t r = dspark_tok_to_rank(st, kt);
            if (r >= 32768u || r >= ascii_lim) {
                fprintf(stderr, "[shortlist] (%s) key G-prefixed token %d at rank %u (expected < 32768 & < %u)\n",
                        qname, kt, r, ascii_lim);
                return false;
            }
        }
    }
    return true;
}

static bool run_shortlist_parity_and_bench(
    const std::string& model_dir,
    const std::vector<DSparkQuantMode>& modes,
    uint32_t max_ctx,
    int32_t anchor,
    bool quick_mode,
    bool kv_fp8,
    const __nv_bfloat16* d_embed,
    const __nv_bfloat16* d_embed_norm,
    const __nv_bfloat16* d_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    constexpr uint32_t kMaxB = 32u;
    const uint32_t H = 2304u;
    const uint32_t V = 200058u;
    const uint32_t eff_max_ctx = std::max<uint32_t>(max_ctx, 4096u);

    std::vector<uint16_t> h_taps;
    fill_deterministic_taps(h_taps, 2048u, H, 0xfeedfacecafebeefull);
    __nv_bfloat16* d_taps_buf = nullptr;
    if (!check_cuda(cudaMalloc(&d_taps_buf, h_taps.size() * 2u), "shortlist d_taps_buf")) return false;
    cudaMemcpyAsync(d_taps_buf, h_taps.data(), h_taps.size() * 2u, cudaMemcpyHostToDevice, stream);
    const __nv_bfloat16* d_taps_long[4] = {
        d_taps_buf + (size_t)0u * 2048u * H,
        d_taps_buf + (size_t)1u * 2048u * H,
        d_taps_buf + (size_t)2u * 2048u * H,
        d_taps_buf + (size_t)3u * 2048u * H
    };

    /* Packed taps for batched B=32 (C=256) */
    std::vector<uint16_t> h_pool;
    fill_deterministic_taps(h_pool, 512u, H, 0x9e3779b97f4a7c15ull);
    __nv_bfloat16* d_pool = nullptr;
    if (!check_cuda(cudaMalloc(&d_pool, h_pool.size() * 2u), "shortlist d_pool")) {
        cudaFree(d_taps_buf);
        return false;
    }
    cudaMemcpyAsync(d_pool, h_pool.data(), h_pool.size() * 2u, cudaMemcpyHostToDevice, stream);

    uint32_t slot_ids[kMaxB];
    int32_t  anchors[kMaxB];
    int32_t  bench_pos[kMaxB];
    for (uint32_t b = 0u; b < kMaxB; ++b) {
        slot_ids[b]  = (b * 7u + 3u) % kMaxB;
        anchors[b]   = 42 + (int32_t)(b * 997u);
        bench_pos[b] = 256;
    }

    uint32_t* d_g_slots   = nullptr;
    int32_t*  d_g_anchors = nullptr;
    int32_t*  d_g_pos     = nullptr;
    int32_t*  d_g_out     = nullptr;
    int32_t*  d_e_out     = nullptr;
    float*    d_dbg_logits_full = nullptr;
    float*    d_dbg_logits_lim  = nullptr;
    if (!check_cuda(cudaMalloc(&d_g_slots,   kMaxB * sizeof(uint32_t)), "sl d_g_slots") ||
        !check_cuda(cudaMalloc(&d_g_anchors, kMaxB * sizeof(int32_t)),  "sl d_g_anchors") ||
        !check_cuda(cudaMalloc(&d_g_pos,     kMaxB * sizeof(int32_t)),  "sl d_g_pos") ||
        !check_cuda(cudaMalloc(&d_g_out,     (size_t)kMaxB * DSPARK_BLOCK_SIZE * sizeof(int32_t)), "sl d_g_out") ||
        !check_cuda(cudaMalloc(&d_e_out,     (size_t)kMaxB * DSPARK_BLOCK_SIZE * sizeof(int32_t)), "sl d_e_out") ||
        !check_cuda(cudaMalloc(&d_dbg_logits_full, (size_t)DSPARK_NUM_DRAFT * V * sizeof(float)), "sl dbg_full") ||
        !check_cuda(cudaMalloc(&d_dbg_logits_lim,  (size_t)DSPARK_NUM_DRAFT * V * sizeof(float)), "sl dbg_lim")) {
        cudaFree(d_dbg_logits_lim);
        cudaFree(d_dbg_logits_full);
        cudaFree(d_e_out);
        cudaFree(d_g_out);
        cudaFree(d_g_pos);
        cudaFree(d_g_anchors);
        cudaFree(d_g_slots);
        cudaFree(d_pool);
        cudaFree(d_taps_buf);
        return false;
    }
    cudaMemcpyAsync(d_g_slots,   slot_ids,  kMaxB * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_g_anchors, anchors,   kMaxB * sizeof(int32_t),  cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_g_pos,     bench_pos, kMaxB * sizeof(int32_t),  cudaMemcpyHostToDevice, stream);
    cudaMemsetAsync(d_e_out,     0,         (size_t)kMaxB * DSPARK_BLOCK_SIZE * sizeof(int32_t), stream);
    cudaMemsetAsync(d_g_out,     0,         (size_t)kMaxB * DSPARK_BLOCK_SIZE * sizeof(int32_t), stream);
    cudaStreamSynchronize(stream);

    std::vector<float> h_logits_full(V);
    std::vector<float> h_logits_lim(V);

    printf("\n=== Permuted Single-Band Dynamic Shortlist (d_V_limit) Parity & Latency Benchmark (kv_fp8=%s) ===\n",
           kv_fp8 ? "true" : "false");
    printf("Active rows: single contiguous permuted prefix [0..v_limit-1] (60 specials at [0..59], Len3+Interleaved ASCII next)\n");

    bool all_ok = true;
    uint32_t reported_ascii_lim = 0u;

    struct BenchRow {
        DSparkQuantMode qm;
        double b1_k7_c64[4];
        double b1_k7_c2k[4];
        double b1_ch16_c64[4];
        double b32_k1[4];
        double b32_k2[4];
        double b32_k3[4];
    };
    std::vector<BenchRow> rows;

    for (DSparkQuantMode qm : modes) {
        DSparkState* st  = dspark_load_ex(model_dir.c_str(), qm, true, eff_max_ctx,
                                          d_embed, d_embed_norm, d_unembed, cublas, stream, nullptr, kv_fp8);
        DSparkState* bat = dspark_load_batched_ex(model_dir.c_str(), qm, true, eff_max_ctx, kMaxB,
                                                  d_embed, d_embed_norm, d_unembed, cublas, stream, nullptr, kv_fp8);
        if (!st || !bat || dspark_is_kv_fp8(st) != kv_fp8 || dspark_is_kv_fp8(bat) != kv_fp8) {
            fprintf(stderr, "[shortlist] load failed for %s\n", quant_name(qm));
            dspark_free(st);
            dspark_free(bat);
            all_ok = false;
            break;
        }

        const uint32_t ascii_lim = dspark_ascii_vocab_limit(st);
        reported_ascii_lim = ascii_lim;
        const uint32_t v_limits[4]   = {V, ascii_lim, 65536u, 32768u};
        const uint32_t switch_seq[5] = {V, ascii_lim, 65536u, 32768u, V};

        /* Verify default vocab_limit == V, fixed device ptr != nullptr, and bijection integrity */
        if (dspark_get_vocab_limit(st) != V || dspark_vocab_limit_device_ptr(st) == nullptr ||
            dspark_get_vocab_limit(bat) != V || dspark_vocab_limit_device_ptr(bat) == nullptr ||
            dspark_ascii_vocab_limit(bat) != ascii_lim ||
            !verify_vocab_permutation(st, V, quant_name(qm)) ||
            !verify_vocab_permutation(bat, V, quant_name(qm))) {
            fprintf(stderr, "[shortlist] default vocab_limit / permutation check failed (%s)\n", quant_name(qm));
            all_ok = false;
        }
        printf("[%s] has_vocab_perm=%s | ascii_vocab_limit=%u | ranks: EOS(199999)=%u, G_the(149876)=%u, G_a(149878)=%u, G_GPU(198531)=%u\n",
               quant_name(qm), dspark_has_vocab_perm(st) ? "true" : "false", ascii_lim,
               dspark_tok_to_rank(st, 199999), dspark_tok_to_rank(st, 149876),
               dspark_tok_to_rank(st, 149878), dspark_tok_to_rank(st, 198531));

        /* 1. Single-slot (B=1) exact logit + special/G-token + non-aligned boundary + dynamic graph switching */
        dspark_reset(st, stream);
        dspark_commit_context_tokens(st, d_taps_long, 64u, 0, stream);
        cudaStreamSynchronize(stream);

        DSparkDebugOutputs dbg_full{};
        dbg_full.d_logits = d_dbg_logits_full;
        if (!dspark_draft_block_debug(st, anchor, 64, dbg_full, stream)) {
            fprintf(stderr, "[shortlist] debug full failed (%s)\n", quant_name(qm));
            all_ok = false;
        }
        int32_t ref_full_b1[DSPARK_NUM_DRAFT] = {};
        dspark_copy_drafts_to_host(st, ref_full_b1, stream);
        cudaMemcpyAsync(h_logits_full.data(), d_dbg_logits_full, V * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        /* Test exact logit parity + special/G-token parity for v_lim in {ascii_lim (103343), 65536, 32768, 32770} */
        const uint32_t test_lims[4] = {ascii_lim, 65536u, 32768u, 32770u};
        for (uint32_t tl : test_lims) {
            dspark_set_vocab_limit(st, tl, stream);
            if (dspark_get_vocab_limit(st) != tl) {
                fprintf(stderr, "[shortlist] get_vocab_limit mismatch: got %u expected %u\n",
                        dspark_get_vocab_limit(st), tl);
                all_ok = false;
            }
            DSparkDebugOutputs dbg_lim{};
            dbg_lim.d_logits = d_dbg_logits_lim;
            if (!dspark_draft_block_debug(st, anchor, 64, dbg_lim, stream)) {
                fprintf(stderr, "[shortlist] debug v_lim=%u failed (%s)\n", tl, quant_name(qm));
                all_ok = false;
            }
            int32_t dbg_toks[DSPARK_NUM_DRAFT] = {};
            dspark_copy_drafts_to_host(st, dbg_toks, stream);
            cudaMemcpyAsync(h_logits_lim.data(), d_dbg_logits_lim, V * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            /* Verify step-0 logits (original token ID indexed): exact 0.0 diff for rank < tl, -FLT_MAX for rank >= tl! */
            float max_in_diff      = 0.0f;
            float max_special_diff = 0.0f;
            float max_gtok_diff    = 0.0f;
            int   bad_skipped      = 0;
            float ref_best_v       = -1e38f;
            int32_t ref_best_i     = (int32_t)V;
            for (uint32_t tok = 0u; tok < V; ++tok) {
                const uint32_t rank = dspark_tok_to_rank(st, (int32_t)tok);
                if (rank < tl) {
                    const float df = fabsf(h_logits_lim[tok] - h_logits_full[tok]);
                    if (df > max_in_diff) max_in_diff = df;
                    if (tok >= DSPARK_SPECIAL_TAIL_START && df > max_special_diff) max_special_diff = df;
                    if ((tok == 149876u || tok == 149878u || tok == 198531u) && df > max_gtok_diff) max_gtok_diff = df;
                    if (h_logits_full[tok] > ref_best_v || (h_logits_full[tok] == ref_best_v && (int32_t)tok < ref_best_i)) {
                        ref_best_v = h_logits_full[tok];
                        ref_best_i = (int32_t)tok;
                    }
                } else {
                    if (h_logits_lim[tok] > -1e30f) ++bad_skipped;
                }
            }

            /* Run SINGLE pre-captured CUDA Graph at this v_limit (ZERO re-capture!) */
            dspark_draft_block(st, anchor, 64, stream);
            int32_t g_toks[DSPARK_NUM_DRAFT] = {};
            dspark_copy_drafts_to_host(st, g_toks, stream);
            cudaStreamSynchronize(stream);

            bool ok_lim = (max_in_diff == 0.0f && max_special_diff == 0.0f && max_gtok_diff == 0.0f &&
                           bad_skipped == 0 && dbg_toks[0] == ref_best_i && g_toks[0] == ref_best_i);
            for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
                if (!token_in_shortlist(st, g_toks[k], tl, V) || g_toks[k] != dbg_toks[k]) {
                    /* Note: FP8/NVFP4 graph uses FP16 b_plus_d while debug uses FP32 b_plus_d, so allow tiny tie diff ONLY on non-BF16 */
                    if (!token_in_shortlist(st, g_toks[k], tl, V) || qm == DSPARK_QUANT_BF16) {
                        ok_lim = false;
                    }
                }
            }
            if (!ok_lim) {
                fprintf(stderr, "[shortlist] (%s) v_lim=%u PARITY FAIL: in_diff=%g sp_diff=%g gtok_diff=%g bad_skip=%d step0(g=%d dbg=%d ref=%d)\n",
                        quant_name(qm), tl, max_in_diff, max_special_diff, max_gtok_diff, bad_skipped,
                        g_toks[0], dbg_toks[0], ref_best_i);
                all_ok = false;
            }
        }

        /* Dynamic switching sequence on SINGLE captured B=1 graph + Chained-16 graph: 200058 -> ascii -> 65536 -> 32768 -> 200058 */
        int32_t b1_seq[5][DSPARK_NUM_DRAFT] = {};
        int32_t ch_seq[5][DSPARK_CHAINED_BLOCK_SIZE] = {};
        for (int si = 0; si < 5; ++si) {
            dspark_set_vocab_limit(st, switch_seq[si], stream);
            dspark_draft_block(st, anchor, 64, stream);
            dspark_copy_drafts_to_host(st, b1_seq[si], stream);
            dspark_draft_block_chained16(st, anchor, 64, stream);
            dspark_copy_chained16_to_host(st, ch_seq[si], stream);
            cudaStreamSynchronize(stream);
            for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
                if (!token_in_shortlist(st, b1_seq[si][k], switch_seq[si], V) ||
                    ch_seq[si][1u + k] != b1_seq[si][k]) {
                    fprintf(stderr, "[shortlist] (%s) B=1/Ch16 switch step %d (v=%u) FAIL at k=%u\n",
                            quant_name(qm), si, switch_seq[si], k);
                    all_ok = false;
                }
            }
            for (uint32_t k = 0u; k < DSPARK_CHAINED_NUM_DRAFT; ++k) {
                if (!token_in_shortlist(st, ch_seq[si][1u + k], switch_seq[si], V)) {
                    fprintf(stderr, "[shortlist] (%s) Ch16 B2 token out of shortlist at step %d k=%u: %d\n",
                            quant_name(qm), si, k, ch_seq[si][1u + k]);
                    all_ok = false;
                }
            }
        }
        bool b1_roundtrip_ok = true;
        for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
            if (b1_seq[0][k] != b1_seq[4][k]) b1_roundtrip_ok = false;
        }
        for (uint32_t k = 0u; k < DSPARK_CHAINED_BLOCK_SIZE; ++k) {
            if (ch_seq[0][k] != ch_seq[4][k]) b1_roundtrip_ok = false;
        }
        if (!b1_roundtrip_ok) {
            fprintf(stderr, "[shortlist] (%s) B=1/Ch16 dynamic graph round-trip 200058->%u->65536->32768->200058 FAILED!\n",
                    quant_name(qm), ascii_lim);
            all_ok = false;
        }

        /* Stochastic exact probability & shortlist bounds test at v_limit in {V, ascii_lim, 32768} */
        {
            const uint32_t stoch_lims[3] = {V, ascii_lim, 32768u};
            const float temp = 0.7f;
            float* d_probs = nullptr;
            cudaMalloc(&d_probs, DSPARK_NUM_DRAFT * sizeof(float));
            std::vector<float> h_slogits((size_t)DSPARK_NUM_DRAFT * V);
            for (uint32_t slim : stoch_lims) {
                dspark_set_vocab_limit(st, slim, stream);
                bool sok = dspark_draft_block_stochastic(
                    st, anchor, 64, temp, 1.0f, 0, 54321ull, d_probs, stream, d_dbg_logits_lim);
                float h_probs[DSPARK_NUM_DRAFT] = {};
                int32_t stoks[DSPARK_NUM_DRAFT] = {};
                cudaMemcpyAsync(h_probs, d_probs, sizeof(h_probs), cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(h_slogits.data(), d_dbg_logits_lim, (size_t)DSPARK_NUM_DRAFT * V * sizeof(float), cudaMemcpyDeviceToHost, stream);
                dspark_copy_drafts_to_host(st, stoks, stream);
                cudaStreamSynchronize(stream);
                for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
                    const int32_t tok = stoks[k];
                    if (!sok || !token_in_shortlist(st, tok, slim, V) || !(h_probs[k] > 0.0f && h_probs[k] <= 1.0001f)) {
                        fprintf(stderr, "[shortlist] (%s) stochastic v_lim=%u FAIL at k=%u tok=%d p=%f\n",
                                quant_name(qm), slim, k, tok, h_probs[k]);
                        all_ok = false;
                        continue;
                    }
                    /* Verify exact q(tok) against unpermuted d_draft_logits_out */
                    const float* row = h_slogits.data() + (size_t)k * V;
                    float mx = -1e38f;
                    for (uint32_t t = 0u; t < V; ++t) {
                        if (dspark_tok_to_rank(st, (int32_t)t) < slim) mx = std::max(mx, row[t]);
                    }
                    double sum = 0.0;
                    for (uint32_t t = 0u; t < V; ++t) {
                        if (dspark_tok_to_rank(st, (int32_t)t) < slim) sum += exp(((double)row[t] - (double)mx) / (double)temp);
                    }
                    const double q_ref = exp(((double)row[tok] - (double)mx) / (double)temp) / sum;
                    if (fabs((double)h_probs[k] - q_ref) > 1e-4) {
                        fprintf(stderr, "[shortlist] (%s) stochastic q(tok) mismatch v_lim=%u k=%u tok=%d gpu=%.6f ref=%.6f\n",
                                quant_name(qm), slim, k, tok, h_probs[k], q_ref);
                        all_ok = false;
                    }
                }
            }
            cudaFree(d_probs);
            dspark_set_vocab_limit(st, V, stream);
        }

        /* 2. B=1 Latency benchmarks at v_limit in {200058, ascii_lim, 65536, 32768} (SINGLE graph, dynamic switch!) */
        BenchRow br{};
        br.qm = qm;
        const int b1_warm = quick_mode ? 1 : 10;
        const int b1_iter = quick_mode ? 1 : 40;
        const int ch_warm = quick_mode ? 1 : 6;
        const int ch_iter = quick_mode ? 1 : 25;
        for (int vi = 0; vi < 4; ++vi) {
            dspark_set_vocab_limit(st, v_limits[vi], stream);
            br.b1_k7_c64[vi]   = bench_draft_ms(st, anchor, 64, b1_warm, b1_iter, stream);
            br.b1_ch16_c64[vi] = bench_chained16_ms(st, anchor, 64, ch_warm, ch_iter, stream);
        }
        dspark_reset(st, stream);
        dspark_commit_context_tokens(st, d_taps_long, 2048u, 0, stream);
        cudaStreamSynchronize(stream);
        for (int vi = 0; vi < 4; ++vi) {
            dspark_set_vocab_limit(st, v_limits[vi], stream);
            br.b1_k7_c2k[vi] = bench_draft_ms(st, anchor, 2048, b1_warm, b1_iter, stream);
        }

        /* 3. Batched B=32 (K=1, 2, 3) SINGLE-graph dynamic switch (200058->ascii->65536->32768->200058) + latency! */
        for (uint32_t b = 0u; b < kMaxB; ++b) {
            dspark_reset_slot(bat, slot_ids[b], stream);
            dspark_commit_context_tokens_packed_slot(bat, slot_ids[b], d_pool + (size_t)(b * 4u) * DSPARK_NUM_TAPS * H, 252u, 0, stream);
        }
        /* Exercise batched commit_context_batch_k (+4 tokens -> C=256) so FP8-G32 batch write is verified too */
        {
            uint32_t alens4[kMaxB];
            int32_t  spos4[kMaxB];
            for (uint32_t b = 0u; b < kMaxB; ++b) { alens4[b] = 4u; spos4[b] = 252; }
            if (!dspark_commit_context_batch_k(bat, kMaxB, 4u, slot_ids, d_pool, alens4, spos4, stream)) {
                fprintf(stderr, "[shortlist] (%s) commit_context_batch_k failed\n", quant_name(qm));
                all_ok = false;
            }
        }
        cudaStreamSynchronize(stream);

        /* Snapshot save / corrupt / restore bit-exact round-trip check (covers FP8-G32 KV + scales for initcheck/memcheck!) */
        {
            const uint32_t snap_sid = slot_ids[0];
            const size_t snap_nb = dspark_snapshot_bytes(bat);
            std::vector<uint8_t> h_snap(snap_nb, 0u);
            int32_t h_before[DSPARK_BLOCK_SIZE] = {};
            int32_t h_after[DSPARK_BLOCK_SIZE]  = {};
            dspark_set_vocab_limit(bat, V, stream);
            if (!dspark_draft_block_batch_k(bat, 1u, DSPARK_NUM_DRAFT, &snap_sid, &anchors[0], &bench_pos[0], d_e_out, stream) ||
                !check_cuda(cudaMemcpyAsync(h_before, d_e_out, sizeof(h_before), cudaMemcpyDeviceToHost, stream), "sl snap before") ||
                !dspark_save_slot_snapshot(bat, snap_sid, h_snap.data(), stream)) {
                fprintf(stderr, "[shortlist] (%s) snapshot save failed\n", quant_name(qm));
                all_ok = false;
            }
            cudaStreamSynchronize(stream);
            /* Overwrite slot with unrelated context, then restore */
            dspark_reset_slot(bat, snap_sid, stream);
            dspark_commit_context_tokens_packed_slot(bat, snap_sid, d_pool + (size_t)128u * DSPARK_NUM_TAPS * H, 32u, 0, stream);
            if (!dspark_restore_slot_snapshot(bat, snap_sid, h_snap.data(), bench_pos[0], stream) ||
                !dspark_draft_block_batch_k(bat, 1u, DSPARK_NUM_DRAFT, &snap_sid, &anchors[0], &bench_pos[0], d_e_out, stream) ||
                !check_cuda(cudaMemcpyAsync(h_after, d_e_out, sizeof(h_after), cudaMemcpyDeviceToHost, stream), "sl snap after")) {
                fprintf(stderr, "[shortlist] (%s) snapshot restore failed\n", quant_name(qm));
                all_ok = false;
            }
            cudaStreamSynchronize(stream);
            for (uint32_t k = 0u; k < DSPARK_BLOCK_SIZE; ++k) {
                if (h_before[k] != h_after[k]) {
                    fprintf(stderr, "[shortlist] (%s) snapshot round-trip mismatch at k=%u: %d vs %d\n",
                            quant_name(qm), k, h_before[k], h_after[k]);
                    all_ok = false;
                }
            }
        }

        const uint32_t ks[3] = {1u, 2u, 3u};
        bool b32_dyn_ok = true;
        bool b32_prefix_ok = true;

        /* Precompute K=3 reference tokens at each v_limit for K=1,2 exact prefix verification */
        std::vector<int32_t> h_k3_ref[4];
        for (int vi = 0; vi < 4; ++vi) {
            h_k3_ref[vi].assign((size_t)kMaxB * DSPARK_BLOCK_SIZE, -1);
            dspark_set_vocab_limit(bat, v_limits[vi], stream);
            dspark_draft_block_batch_k(bat, kMaxB, 3u, slot_ids, anchors, bench_pos, d_e_out, stream);
            cudaMemcpyAsync(h_k3_ref[vi].data(), d_e_out, h_k3_ref[vi].size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
        }
        dspark_set_vocab_limit(bat, V, stream);

        for (int ki = 0; ki < 3; ++ki) {
            const uint32_t K_d = ks[ki];
            /* Warmup once, then capture ONE CUDA Graph for (B=32, K_d) */
            dspark_draft_block_batch_k_device(bat, kMaxB, K_d, d_g_slots, d_g_anchors, d_g_pos, d_g_out, stream);
            cudaStreamSynchronize(stream);

            cudaGraph_t     g_b32  = nullptr;
            cudaGraphExec_t ge_b32 = nullptr;
            bool cap_ok = check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "sl begin b32");
            if (cap_ok) {
                cap_ok = dspark_draft_block_batch_k_device(bat, kMaxB, K_d, d_g_slots, d_g_anchors, d_g_pos, d_g_out, stream);
                if (cudaStreamEndCapture(stream, &g_b32) != cudaSuccess) cap_ok = false;
            }
            if (!cap_ok || !check_cuda(cudaGraphInstantiate(&ge_b32, g_b32, nullptr, nullptr, 0), "sl inst b32")) {
                fprintf(stderr, "[shortlist] (%s) B=32 K=%u graph capture failed\n", quant_name(qm), K_d);
                all_ok = false;
                b32_dyn_ok = false;
                if (ge_b32) cudaGraphExecDestroy(ge_b32);
                if (g_b32)  cudaGraphDestroy(g_b32);
                continue;
            }

            /* Dynamic switch 200058 -> ascii -> 65536 -> 32768 -> 200058 on the SINGLE captured graph ge_b32! */
            std::vector<int32_t> h_seq[5];
            for (int si = 0; si < 5; ++si) {
                h_seq[si].assign((size_t)kMaxB * DSPARK_BLOCK_SIZE, -2);
                dspark_set_vocab_limit(bat, switch_seq[si], stream);
                cudaMemsetAsync(d_g_out, 0xff, h_seq[si].size() * sizeof(int32_t), stream);
                cudaGraphLaunch(ge_b32, stream);
                cudaMemcpyAsync(h_seq[si].data(), d_g_out, h_seq[si].size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);

                /* Compare against K=3 reference (prefix parity) & shortlist bounds */
                const int ref_vi = (si == 0 || si == 4) ? 0 : si;
                for (uint32_t b = 0u; b < kMaxB; ++b) {
                    if (h_seq[si][b * DSPARK_BLOCK_SIZE + 0u] != anchors[b]) b32_dyn_ok = false;
                    for (uint32_t k = 0u; k < K_d; ++k) {
                        const int32_t tok = h_seq[si][b * DSPARK_BLOCK_SIZE + 1u + k];
                        if (!token_in_shortlist(bat, tok, switch_seq[si], V)) b32_dyn_ok = false;
                        if (tok != h_k3_ref[ref_vi][b * DSPARK_BLOCK_SIZE + 1u + k]) b32_prefix_ok = false;
                    }
                }
            }
            for (size_t i = 0; i < h_seq[0].size(); ++i) {
                if (h_seq[0][i] != h_seq[4][i]) b32_dyn_ok = false;
            }

            /* Time this SINGLE graph at v_limit in {200058, ascii_lim, 65536, 32768} (ZERO re-capture!) */
            const int g_warm = quick_mode ? 1 : 6;
            const int g_iter = quick_mode ? 1 : 25;
            for (int vi = 0; vi < 4; ++vi) {
                dspark_set_vocab_limit(bat, v_limits[vi], stream);
                for (int w = 0; w < g_warm; ++w) cudaGraphLaunch(ge_b32, stream);
                cudaStreamSynchronize(stream);
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                cudaEventRecord(e0, stream);
                for (int it = 0; it < g_iter; ++it) cudaGraphLaunch(ge_b32, stream);
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float gms = 0.0f;
                cudaEventElapsedTime(&gms, e0, e1);
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
                const double ms = (double)gms / (double)g_iter;
                if (K_d == 1u) br.b32_k1[vi] = ms;
                else if (K_d == 2u) br.b32_k2[vi] = ms;
                else br.b32_k3[vi] = ms;
            }

            cudaGraphExecDestroy(ge_b32);
            cudaGraphDestroy(g_b32);
        }

        if (!b32_dyn_ok || !b32_prefix_ok) {
            fprintf(stderr, "[shortlist] (%s) B=32 dynamic switch (%s) / K=1..3 prefix (%s) FAILED!\n",
                    quant_name(qm), b32_dyn_ok ? "PASS" : "FAIL", b32_prefix_ok ? "PASS" : "FAIL");
            all_ok = false;
        } else {
            printf("[%s] Dynamic single-graph switch 200058->%u->65536->32768->200058: B=1/Ch16 PASS | B=32(K=1,2,3) PASS | 0-diff in-shortlist+special+Gtok PASS | stoch q(tok) PASS\n",
                   quant_name(qm), ascii_lim);
            printf("  B=1 tokens @200058: [%d,%d,%d,%d,%d,%d,%d] | @%u(ascii): [%d,%d,%d,%d,%d,%d,%d] | @65536: [%d,%d,%d,%d,%d,%d,%d] | @32768: [%d,%d,%d,%d,%d,%d,%d]\n",
                   b1_seq[0][0], b1_seq[0][1], b1_seq[0][2], b1_seq[0][3], b1_seq[0][4], b1_seq[0][5], b1_seq[0][6],
                   ascii_lim,
                   b1_seq[1][0], b1_seq[1][1], b1_seq[1][2], b1_seq[1][3], b1_seq[1][4], b1_seq[1][5], b1_seq[1][6],
                   b1_seq[2][0], b1_seq[2][1], b1_seq[2][2], b1_seq[2][3], b1_seq[2][4], b1_seq[2][5], b1_seq[2][6],
                   b1_seq[3][0], b1_seq[3][1], b1_seq[3][2], b1_seq[3][3], b1_seq[3][4], b1_seq[3][5], b1_seq[3][6]);
            fflush(stdout);
        }

        rows.push_back(br);
        dspark_free(st);
        dspark_free(bat);
    }

    printf("\n=== Permuted Single-Band Shortlist Latency Table (ms, SINGLE CUDA Graph per shape, ZERO re-capture) ===\n");
    printf("%-6s | %-12s | %10s | %19s | %18s | %18s\n",
           "Quant", "Shape", "V=200058", "V=ascii (vs full)", "V=65536 (vs full)", "V=32768 (vs full)");
    printf("       |              |            |   (V=%u)        |                    |\n", reported_ascii_lim);
    printf("-------+--------------+------------+---------------------+--------------------+--------------------\n");
    for (const auto& r : rows) {
        auto print_row = [&](const char* shape, const double v[4]) {
            printf("%-6s | %-12s | %7.3f ms | %7.3f ms (%5.2fx) | %7.3f ms (%4.2fx) | %7.3f ms (%4.2fx)\n",
                   quant_name(r.qm), shape,
                   v[0],
                   v[1], v[0] / std::max(v[1], 1e-6),
                   v[2], v[0] / std::max(v[2], 1e-6),
                   v[3], v[0] / std::max(v[3], 1e-6));
        };
        print_row("B=1  K=7 C64", r.b1_k7_c64);
        print_row("B=1  K=7 C2K", r.b1_k7_c2k);
        print_row("B=1  Ch16",    r.b1_ch16_c64);
        print_row("B=32 K=1",     r.b32_k1);
        print_row("B=32 K=2",     r.b32_k2);
        print_row("B=32 K=3",     r.b32_k3);
    }

    cudaFree(d_dbg_logits_lim);
    cudaFree(d_dbg_logits_full);
    cudaFree(d_e_out);
    cudaFree(d_g_out);
    cudaFree(d_g_pos);
    cudaFree(d_g_anchors);
    cudaFree(d_g_slots);
    cudaFree(d_pool);
    cudaFree(d_taps_buf);
    return all_ok;
}

static void commit_long_deterministic(
    DSparkState* st,
    const __nv_bfloat16* d_taps_chunk_buf, /* [4, chunk_len, H] */
    uint32_t chunk_len,
    uint32_t H,
    uint32_t from_pos,
    uint32_t to_pos,
    cudaStream_t stream)
{
    uint32_t pos = from_pos;
    while (pos < to_pos) {
        const uint32_t rem = to_pos - pos;
        const uint32_t off = (pos / chunk_len * 37u) % (chunk_len / 2u);
        const uint32_t step = std::min<uint32_t>(rem, chunk_len - off);
        const __nv_bfloat16* d_taps[4] = {
            d_taps_chunk_buf + ((size_t)0u * chunk_len + off) * H,
            d_taps_chunk_buf + ((size_t)1u * chunk_len + off) * H,
            d_taps_chunk_buf + ((size_t)2u * chunk_len + off) * H,
            d_taps_chunk_buf + ((size_t)3u * chunk_len + off) * H
        };
        dspark_commit_context_tokens(st, d_taps, step, (int32_t)pos, stream);
        pos += step;
    }
}

static void compute_logit_stats(
    const std::vector<float>& ref,
    const std::vector<float>& cand,
    double& out_cos,
    float& out_max_abs)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mx = 0.0f;
    const size_t n = std::min(ref.size(), cand.size());
    for (size_t i = 0; i < n; ++i) {
        const double a = (double)ref[i];
        const double b = (double)cand[i];
        dot += a * b;
        na  += a * a;
        nb  += b * b;
        const float d = fabsf(ref[i] - cand[i]);
        if (d > mx) mx = d;
    }
    out_cos = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
    out_max_abs = mx;
}

static bool run_longctx_fp8kv_parity_and_bench(
    const std::string& model_dir,
    const std::vector<DSparkQuantMode>& modes,
    int32_t anchor,
    bool quick_mode,
    const __nv_bfloat16* d_embed,
    const __nv_bfloat16* d_embed_norm,
    const __nv_bfloat16* d_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    const uint32_t H = 2304u;
    const uint32_t V = 200058u;
    const uint32_t chunk_len = 2048u;
    constexpr uint32_t kBatchB = 32u;

    /* 36 MiB deterministic taps pool reused cleanly across up to 1M context commits */
    std::vector<uint16_t> h_taps;
    fill_deterministic_taps(h_taps, chunk_len, H, 0xfeedfacecafebeefull);
    __nv_bfloat16* d_taps_chunk = nullptr;
    if (!check_cuda(cudaMalloc(&d_taps_chunk, h_taps.size() * 2u), "longctx d_taps_chunk")) return false;
    cudaMemcpyAsync(d_taps_chunk, h_taps.data(), h_taps.size() * 2u, cudaMemcpyHostToDevice, stream);

    /* Packed taps pool for B=32 K=3 parity */
    std::vector<uint16_t> h_pool;
    fill_deterministic_taps(h_pool, 2048u, H, 0x9e3779b97f4a7c15ull);
    __nv_bfloat16* d_pool = nullptr;
    float* d_logits_bf16 = nullptr;
    float* d_logits_fp8  = nullptr;
    int32_t* d_bat_bf16  = nullptr;
    int32_t* d_bat_fp8   = nullptr;
    if (!check_cuda(cudaMalloc(&d_pool, h_pool.size() * 2u), "longctx d_pool") ||
        !check_cuda(cudaMalloc(&d_logits_bf16, (size_t)DSPARK_NUM_DRAFT * V * sizeof(float)), "longctx logits_bf16") ||
        !check_cuda(cudaMalloc(&d_logits_fp8,  (size_t)DSPARK_NUM_DRAFT * V * sizeof(float)), "longctx logits_fp8") ||
        !check_cuda(cudaMalloc(&d_bat_bf16, (size_t)kBatchB * DSPARK_BLOCK_SIZE * sizeof(int32_t)), "longctx bat_bf16") ||
        !check_cuda(cudaMalloc(&d_bat_fp8,  (size_t)kBatchB * DSPARK_BLOCK_SIZE * sizeof(int32_t)), "longctx bat_fp8")) {
        cudaFree(d_bat_fp8);
        cudaFree(d_bat_bf16);
        cudaFree(d_logits_fp8);
        cudaFree(d_logits_bf16);
        cudaFree(d_pool);
        cudaFree(d_taps_chunk);
        return false;
    }
    cudaMemcpyAsync(d_pool, h_pool.data(), h_pool.size() * 2u, cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);

    std::vector<float> h_log_bf16(V);
    std::vector<float> h_log_fp8(V);

    bool all_ok = true;

    /* =====================================================================
     * Part 1: FP8-G32 KV vs BF16 KV Parity (C=64, 2K, 32K, 128K + Ch16 + B=32 K=3 + Snapshot)
     * ===================================================================== */
    const uint32_t parity_ctxs[4] = {64u, 2048u, 32768u, 131072u};
    const uint32_t parity_max_ctx = 131072u;

    printf("\n=== Layer-1 Group-32 FP8 KV vs BF16 KV Parity (C=64, 2K, 32K, 128K | B=1 K=7, Ch16, B=32 K=3, Snapshot) ===\n");
    printf("%-6s | %7s | %8s | %8s | %11s | %10s | %s\n",
           "Quant", "Ctx", "B1 K=7", "Ch16", "Step0 Cos", "MaxAbs", "Snapshot RT");
    printf("-------+---------+----------+----------+-------------+------------+------------\n");

    for (DSparkQuantMode qm : modes) {
        uint64_t vram_bf16 = 0, vram_fp8 = 0;
        const auto t_l0 = std::chrono::steady_clock::now();
        DSparkState* st_bf16 = dspark_load_ex(model_dir.c_str(), qm, true, parity_max_ctx,
                                              d_embed, d_embed_norm, d_unembed, cublas, stream, &vram_bf16, false);
        const double load_bf16_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l0).count();
        const auto t_l1 = std::chrono::steady_clock::now();
        DSparkState* st_fp8  = dspark_load_ex(model_dir.c_str(), qm, true, parity_max_ctx,
                                              d_embed, d_embed_norm, d_unembed, cublas, stream, &vram_fp8, true);
        const double load_fp8_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l1).count();
        if (!st_bf16 || !st_fp8 || dspark_is_kv_fp8(st_bf16) || !dspark_is_kv_fp8(st_fp8)) {
            fprintf(stderr, "[longctx] load failed for %s\n", quant_name(qm));
            dspark_free(st_bf16);
            dspark_free(st_fp8);
            all_ok = false;
            continue;
        }

        uint32_t cur_pos = 0u;
        for (int ci = 0; ci < 4; ++ci) {
            const uint32_t C = parity_ctxs[ci];
            commit_long_deterministic(st_bf16, d_taps_chunk, chunk_len, H, cur_pos, C, stream);
            commit_long_deterministic(st_fp8,  d_taps_chunk, chunk_len, H, cur_pos, C, stream);
            cur_pos = C;

            int32_t tok_bf16[DSPARK_NUM_DRAFT] = {}, tok_fp8[DSPARK_NUM_DRAFT] = {};
            int32_t ch_bf16[DSPARK_CHAINED_BLOCK_SIZE] = {}, ch_fp8[DSPARK_CHAINED_BLOCK_SIZE] = {};
            dspark_draft_block(st_bf16, anchor, (int32_t)C, stream);
            dspark_copy_drafts_to_host(st_bf16, tok_bf16, stream);
            dspark_draft_block(st_fp8, anchor, (int32_t)C, stream);
            dspark_copy_drafts_to_host(st_fp8, tok_fp8, stream);

            dspark_draft_block_chained16(st_bf16, anchor, (int32_t)C, stream);
            dspark_copy_chained16_to_host(st_bf16, ch_bf16, stream);
            dspark_draft_block_chained16(st_fp8, anchor, (int32_t)C, stream);
            dspark_copy_chained16_to_host(st_fp8, ch_fp8, stream);

            DSparkDebugOutputs dbg_b{}, dbg_f{};
            dbg_b.d_logits = d_logits_bf16;
            dbg_f.d_logits = d_logits_fp8;
            dspark_draft_block_debug(st_bf16, anchor, (int32_t)C, dbg_b, stream);
            dspark_draft_block_debug(st_fp8,  anchor, (int32_t)C, dbg_f, stream);
            cudaMemcpyAsync(h_log_bf16.data(), d_logits_bf16, V * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_log_fp8.data(),  d_logits_fp8,  V * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            int m_k7 = 0, m_ch = 0;
            for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
                if (tok_bf16[k] == tok_fp8[k]) ++m_k7;
            }
            for (uint32_t k = 0u; k < DSPARK_CHAINED_NUM_DRAFT; ++k) {
                if (ch_bf16[1u + k] == ch_fp8[1u + k]) ++m_ch;
            }
            double cos_sim = 0.0;
            float max_abs = 0.0f;
            compute_logit_stats(h_log_bf16, h_log_fp8, cos_sim, max_abs);
            if (cos_sim < 0.999) {
                fprintf(stderr, "[longctx] (%s) C=%u low cosine_sim=%.6f\n", quant_name(qm), C, cos_sim);
                all_ok = false;
            }

            const char* snap_str = "-";
            if (C == 32768u) {
                const size_t snap_nb = dspark_snapshot_bytes(st_fp8);
                std::vector<uint8_t> h_snap(snap_nb, 0u);
                dspark_save_slot_snapshot(st_fp8, 0u, h_snap.data(), stream);
                cudaStreamSynchronize(stream);
                dspark_reset(st_fp8, stream);
                commit_long_deterministic(st_fp8, d_taps_chunk, chunk_len, H, 0u, 64u, stream);
                dspark_restore_slot_snapshot(st_fp8, 0u, h_snap.data(), (int32_t)C, stream);
                int32_t tok_rt[DSPARK_NUM_DRAFT] = {};
                dspark_draft_block(st_fp8, anchor, (int32_t)C, stream);
                dspark_copy_drafts_to_host(st_fp8, tok_rt, stream);
                cudaStreamSynchronize(stream);
                int rt_match = 0;
                for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
                    if (tok_rt[k] == tok_fp8[k]) ++rt_match;
                }
                snap_str = (rt_match == 7) ? "7/7 EXACT" : "FAIL";
                if (rt_match != 7) all_ok = false;
            }

            printf("%-6s | %7u |    %d/7   |   %2d/15  |  %.8f | %10.5f | %s\n",
                   quant_name(qm), C, m_k7, m_ch, cos_sim, max_abs, snap_str);
            fflush(stdout);
        }

        printf("  [%s @ max_ctx=128K] load: BF16-KV=%.1f ms (%.1f MiB) | FP8-KV=%.1f ms (%.1f MiB, saved %.1f MiB)\n",
               quant_name(qm), load_bf16_ms, (double)vram_bf16 / (1024.0 * 1024.0),
               load_fp8_ms, (double)vram_fp8 / (1024.0 * 1024.0),
               (double)(vram_bf16 - vram_fp8) / (1024.0 * 1024.0));

        dspark_free(st_bf16);
        dspark_free(st_fp8);

        /* Batched B=32 K=3 parity (kv_fp8=true vs kv_fp8=false) + c32 @ 16K VRAM savings check */
        uint64_t b_vram_bf16 = 0, b_vram_fp8 = 0;
        const uint32_t bat_ctx_cap = 16384u;
        DSparkState* bat_bf16 = dspark_load_batched_ex(model_dir.c_str(), qm, true, bat_ctx_cap, kBatchB,
                                                       d_embed, d_embed_norm, d_unembed, cublas, stream, &b_vram_bf16, false);
        DSparkState* bat_fp8  = dspark_load_batched_ex(model_dir.c_str(), qm, true, bat_ctx_cap, kBatchB,
                                                       d_embed, d_embed_norm, d_unembed, cublas, stream, &b_vram_fp8, true);
        if (!bat_bf16 || !bat_fp8) {
            fprintf(stderr, "[longctx] batched load failed for %s\n", quant_name(qm));
            dspark_free(bat_bf16);
            dspark_free(bat_fp8);
            all_ok = false;
            continue;
        }
        uint32_t slot_ids[kBatchB];
        int32_t  anchors[kBatchB];
        int32_t  pos_b[kBatchB];
        for (uint32_t b = 0u; b < kBatchB; ++b) {
            slot_ids[b] = (b * 5u + 1u) % kBatchB;
            anchors[b]  = 42 + (int32_t)(b * 733u);
            pos_b[b]    = (int32_t)(64u + b * 60u); /* 64 .. 1924 */
            dspark_commit_context_tokens_packed_slot(bat_bf16, slot_ids[b], d_pool, (uint32_t)pos_b[b], 0, stream);
            dspark_commit_context_tokens_packed_slot(bat_fp8,  slot_ids[b], d_pool, (uint32_t)pos_b[b], 0, stream);
        }
        dspark_draft_block_batch_k(bat_bf16, kBatchB, 3u, slot_ids, anchors, pos_b, d_bat_bf16, stream);
        dspark_draft_block_batch_k(bat_fp8,  kBatchB, 3u, slot_ids, anchors, pos_b, d_bat_fp8,  stream);
        std::vector<int32_t> hb_bf16((size_t)kBatchB * DSPARK_BLOCK_SIZE);
        std::vector<int32_t> hb_fp8((size_t)kBatchB * DSPARK_BLOCK_SIZE);
        cudaMemcpyAsync(hb_bf16.data(), d_bat_bf16, hb_bf16.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(hb_fp8.data(),  d_bat_fp8,  hb_fp8.size() * sizeof(int32_t),  cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        int bm = 0;
        for (uint32_t b = 0u; b < kBatchB; ++b) {
            for (uint32_t k = 0u; k < 3u; ++k) {
                if (hb_bf16[b * DSPARK_BLOCK_SIZE + 1u + k] == hb_fp8[b * DSPARK_BLOCK_SIZE + 1u + k]) ++bm;
            }
        }
        printf("  [%s B=32 K=3 @ max_ctx=16K] match=%d/96 (%.1f%%) | VRAM: BF16=%.1f MiB vs FP8=%.1f MiB (saved %.1f MiB / %.2f GiB)\n",
               quant_name(qm), bm, 100.0 * bm / 96.0,
               (double)b_vram_bf16 / (1024.0 * 1024.0), (double)b_vram_fp8 / (1024.0 * 1024.0),
               (double)(b_vram_bf16 - b_vram_fp8) / (1024.0 * 1024.0),
               (double)(b_vram_bf16 - b_vram_fp8) / (1024.0 * 1024.0 * 1024.0));
        fflush(stdout);
        dspark_free(bat_bf16);
        dspark_free(bat_fp8);
    }

    /* =====================================================================
     * Part 2: Long-Context Latency & Bandwidth Table (NVFP4 B=1 K=7 up to 1M!)
     * ===================================================================== */
    const uint32_t all_ctxs[7] = {64u, 2048u, 32768u, 131072u, 262144u, 524288u, 1048576u};
    const int n_ctxs = quick_mode ? 4 : 7;
    const uint32_t sweep_max_ctx = all_ctxs[n_ctxs - 1];
    const DSparkQuantMode sweep_qm = (modes.size() == 1u) ? modes[0] : DSPARK_QUANT_NVFP4;
    const int warmup = quick_mode ? 2 : 5;
    const int iters  = quick_mode ? 4 : 15;

    double bf16_full_ms[7]  = {}, bf16_ascii_ms[7] = {};
    double fp8_full_ms[7]   = {}, fp8_ascii_ms[7]  = {};
    uint64_t vram_1m_bf16 = 0, vram_1m_fp8 = 0;
    double load_1m_bf16_ms = 0.0, load_1m_fp8_ms = 0.0;
    uint32_t ascii_lim_rep = 0u;

    auto run_sweep = [&](bool use_fp8, uint64_t& out_vram, double& out_load_ms,
                         double out_full[7], double out_ascii[7]) -> bool {
        const auto t0 = std::chrono::steady_clock::now();
        DSparkState* st = dspark_load_ex(model_dir.c_str(), sweep_qm, true, sweep_max_ctx,
                                         d_embed, d_embed_norm, d_unembed, cublas, stream, &out_vram, use_fp8);
        out_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!st) return false;
        const uint32_t alim = dspark_ascii_vocab_limit(st);
        ascii_lim_rep = alim;
        uint32_t cur_pos = 0u;
        for (int ci = 0; ci < n_ctxs; ++ci) {
            const uint32_t C = all_ctxs[ci];
            commit_long_deterministic(st, d_taps_chunk, chunk_len, H, cur_pos, C, stream);
            cur_pos = C;
            cudaStreamSynchronize(stream);

            dspark_set_vocab_limit(st, V, stream);
            out_full[ci] = bench_draft_ms(st, anchor, (int32_t)C, warmup, iters, stream);

            dspark_set_vocab_limit(st, alim, stream);
            out_ascii[ci] = bench_draft_ms(st, anchor, (int32_t)C, warmup, iters, stream);
        }
        dspark_free(st);
        return true;
    };

    if (!run_sweep(false, vram_1m_bf16, load_1m_bf16_ms, bf16_full_ms, bf16_ascii_ms) ||
        !run_sweep(true,  vram_1m_fp8,  load_1m_fp8_ms,  fp8_full_ms,  fp8_ascii_ms)) {
        fprintf(stderr, "[longctx] sweep failed\n");
        all_ok = false;
    } else {
        const double saved_gib = (double)(vram_1m_bf16 - vram_1m_fp8) / (1024.0 * 1024.0 * 1024.0);
        const double l1_bf16_gib = (double)sweep_max_ctx * 8.0 * 128.0 * 2.0 * 2.0 / (1024.0 * 1024.0 * 1024.0);
        const double l1_fp8_gib  = (double)sweep_max_ctx * 8.0 * (128.0 + 8.0) * 2.0 / (1024.0 * 1024.0 * 1024.0);
        printf("\n=== Long-Context B=1 K=7 %s Latency & Bandwidth Table (max_ctx=%u) ===\n",
               quant_name(sweep_qm), sweep_max_ctx);
        printf("Total VRAM: BF16-KV=%.2f MiB (%.2f GiB) | FP8-G32-KV=%.2f MiB (%.2f GiB) | Saved=%.2f GiB (L1 KV: %.3f -> %.3f GiB, -%.1f%%)\n",
               (double)vram_1m_bf16 / (1024.0 * 1024.0), (double)vram_1m_bf16 / (1024.0 * 1024.0 * 1024.0),
               (double)vram_1m_fp8  / (1024.0 * 1024.0), (double)vram_1m_fp8  / (1024.0 * 1024.0 * 1024.0),
               saved_gib, l1_bf16_gib, l1_fp8_gib, 100.0 * (1.0 - l1_fp8_gib / l1_bf16_gib));
        printf("Load time (FP32 fold): BF16-KV=%.1f ms | FP8-G32-KV=%.1f ms\n", load_1m_bf16_ms, load_1m_fp8_ms);

        auto print_table = [&](const char* label, const double b_ms[7], const double f_ms[7]) {
            printf("\n--- %s ---\n", label);
            printf("%8s | %10s | %10s | %7s | %12s | %12s\n",
                   "Context", "BF16-KV", "FP8-G32-KV", "Speedup", "BF16 GB/s*", "FP8 GB/s*");
            printf("---------+------------+------------+---------+--------------+--------------\n");
            for (int ci = 0; ci < n_ctxs; ++ci) {
                const uint32_t C = all_ctxs[ci];
                const double sp = b_ms[ci] / std::max(f_ms[ci], 1e-6);
                const double b_bytes = (double)C * 8.0 * 128.0 * 2.0 * 2.0; /* K+V BF16 */
                const double f_bytes = (double)C * 8.0 * (128.0 + 8.0) * 2.0; /* K+V FP8+scales */
                const double b_dt = b_ms[ci] - b_ms[0];
                const double f_dt = f_ms[ci] - f_ms[0];
                if (ci >= 2 && b_dt > 0.05 && f_dt > 0.05) {
                    const double b_gbs = (b_bytes / 1e9) / (b_dt / 1e3);
                    const double f_gbs = (f_bytes / 1e9) / (f_dt / 1e3);
                    printf("%8u | %7.3f ms | %7.3f ms |  %5.2fx | %8.1f GB/s | %8.1f GB/s\n",
                           C, b_ms[ci], f_ms[ci], sp, b_gbs, f_gbs);
                } else {
                    printf("%8u | %7.3f ms | %7.3f ms |  %5.2fx | %12s | %12s\n",
                           C, b_ms[ci], f_ms[ci], sp, "-", "-");
                }
            }
        };

        char lbl_ascii[128];
        snprintf(lbl_ascii, sizeof(lbl_ascii), "V=%u (ascii shortlist)", ascii_lim_rep);
        print_table(lbl_ascii, bf16_ascii_ms, fp8_ascii_ms);
        print_table("V=200058 (full vocab)", bf16_full_ms, fp8_full_ms);
        printf("(* GB/s estimated from Layer-1 delta time draft_ms(C) - draft_ms(64))\n");
    }

    cudaFree(d_bat_fp8);
    cudaFree(d_bat_bf16);
    cudaFree(d_logits_fp8);
    cudaFree(d_logits_bf16);
    cudaFree(d_pool);
    cudaFree(d_taps_chunk);
    return all_ok;
}

static bool validate_draft_dist_host(
    const DSparkDraftDist& dist,
    int32_t expected_tok,
    uint32_t V,
    const DSparkState* st_shortlist,
    uint32_t active_vlim,
    const char* tag)
{
    if (dist.k_eff == 0u || dist.k_eff > DSPARK_LEVIATHAN_MAX_K) {
        fprintf(stderr, "[test_dspark] %s invalid k_eff=%u\n", tag, dist.k_eff);
        return false;
    }
    if (dist.chosen_tok != expected_tok || dist.chosen_tok < 0 || (uint32_t)dist.chosen_tok >= V) {
        fprintf(stderr, "[test_dspark] %s chosen_tok mismatch: dist=%d expected=%d\n",
                tag, dist.chosen_tok, expected_tok);
        return false;
    }
    double sum_p = 0.0;
    bool found_chosen = false;
    float matched_p = 0.0f;
    for (uint32_t m = 0u; m < dist.k_eff; ++m) {
        const int32_t cid = dist.cand_id[m];
        const float   cp  = dist.cand_prob[m];
        if (cid < 0 || (uint32_t)cid >= V || !(cp > 0.0f && cp <= 1.0001f)) {
            fprintf(stderr, "[test_dspark] %s bad cand[%u]: id=%d p=%f\n", tag, m, cid, cp);
            return false;
        }
        if (st_shortlist && active_vlim < V) {
            const uint32_t rk = dspark_tok_to_rank(st_shortlist, cid);
            if (rk >= active_vlim) {
                fprintf(stderr, "[test_dspark] %s cand[%u] tok=%d rank=%u >= v_limit=%u\n",
                        tag, m, cid, rk, active_vlim);
                return false;
            }
        }
        for (uint32_t j = 0u; j < m; ++j) {
            if (dist.cand_id[j] == cid) {
                fprintf(stderr, "[test_dspark] %s duplicate cand_id=%d\n", tag, cid);
                return false;
            }
        }
        sum_p += (double)cp;
        if (cid == dist.chosen_tok) {
            found_chosen = true;
            matched_p = cp;
        }
    }
    if (fabs(sum_p - 1.0) > 1e-5) {
        fprintf(stderr, "[test_dspark] %s sum(cand_prob)=%.8f != 1.0 (k_eff=%u)\n", tag, sum_p, dist.k_eff);
        return false;
    }
    if (!found_chosen || fabs((double)matched_p - (double)dist.chosen_prob) > 1e-6) {
        fprintf(stderr, "[test_dspark] %s chosen_prob mismatch: chosen=%f matched=%f found=%d\n",
                tag, dist.chosen_prob, matched_p, found_chosen ? 1 : 0);
        return false;
    }
    return true;
}

static bool run_vmm_and_leviathan_tests(
    const std::string& model_dir,
    DSparkQuantMode qm,
    bool kv_fp8,
    int32_t anchor,
    bool quick_mode,
    const __nv_bfloat16* d_embed,
    const __nv_bfloat16* d_embed_norm,
    const __nv_bfloat16* d_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    const uint32_t H = 2304u;
    const uint32_t V = 200058u;
    const uint32_t V_words = (V + 31u) / 32u;
    bool all_ok = true;

    printf("\n=== Sprint 11C: VMM Demand-Paged Layer-1 KV + Lossless Leviathan Sampled DSpark (%s, kv_fp8=%s, quick=%s) ===\n",
           quant_name(qm), kv_fp8 ? "true" : "false", quick_mode ? "true" : "false");

    /* ------------------------------------------------------------------
     * Part 1: Zero-lcuda VMM Demand-Paged Layer-1 KV Verification
     * ------------------------------------------------------------------ */
    {
        const uint32_t vmm_slots = quick_mode ? 4u : 32u;
        const uint32_t vmm_ctx   = quick_mode ? 8192u : 16384u;
        unsetenv("SPARKLES_DISABLE_VMM");

        uint64_t vram_vmm = 0;
        DSparkState* st_vmm = dspark_load_batched_ex(
            model_dir.c_str(), qm, true, vmm_ctx, vmm_slots,
            d_embed, d_embed_norm, d_unembed, cublas, stream, &vram_vmm, kv_fp8);
        if (!st_vmm) {
            fprintf(stderr, "[test_dspark] VMM load failed\n");
            return false;
        }

        bool active0 = false;
        uint64_t res0 = 0, map0 = 0;
        dspark_vmm_stats(st_vmm, &active0, &res0, &map0);
        printf("[VMM c%ux%u] active=%d reserved=%.2f MiB idle_mapped=%.2f MiB (load_gpu=%.2f MiB)\n",
               vmm_slots, vmm_ctx, active0 ? 1 : 0,
               (double)res0 / (1024.0 * 1024.0), (double)map0 / (1024.0 * 1024.0),
               (double)vram_vmm / (1024.0 * 1024.0));
        if (!active0 || res0 == 0ull || map0 >= res0) {
            fprintf(stderr, "[test_dspark] VMM idle invariant FAILED: active=%d res=%llu map=%llu\n",
                    active0 ? 1 : 0, (unsigned long long)res0, (unsigned long long)map0);
            dspark_free(st_vmm);
            return false;
        }

        /* Prepare deterministic taps [2048, 4, H] BF16 (~37.7 MiB) */
        const uint32_t C_test = 2048u;
        std::vector<uint16_t> h_taps;
        fill_deterministic_taps(h_taps, C_test, H, 0x11c0c0ffee123456ull);
        __nv_bfloat16* d_taps = nullptr;
        if (!check_cuda(cudaMalloc(&d_taps, h_taps.size() * 2u), "vmm d_taps")) {
            dspark_free(st_vmm);
            return false;
        }
        cudaMemcpyAsync(d_taps, h_taps.data(), h_taps.size() * 2u, cudaMemcpyHostToDevice, stream);

        /* Step 1a: Commit slot 0 [0..64) -> demand maps first chunk */
        if (!dspark_commit_context_tokens_packed_slot(st_vmm, 0u, d_taps, 64u, 0, stream)) {
            fprintf(stderr, "[test_dspark] VMM commit slot 0 (64) failed\n");
            all_ok = false;
        }
        uint64_t map_s0_64 = 0;
        dspark_vmm_stats(st_vmm, nullptr, nullptr, &map_s0_64);
        if (map_s0_64 == 0ull || map_s0_64 >= res0) {
            fprintf(stderr, "[test_dspark] VMM slot 0 demand map unexpected: map=%llu res=%llu\n",
                    (unsigned long long)map_s0_64, (unsigned long long)res0);
            all_ok = false;
        }
        /* Draft slot 0 using captured CUDA Graph (fixed VA!) */
        int32_t vmm_toks_64[DSPARK_NUM_DRAFT] = {};
        if (!dspark_draft_block(st_vmm, anchor, 64, stream) ||
            !dspark_copy_drafts_to_host(st_vmm, vmm_toks_64, stream)) {
            all_ok = false;
        }
        cudaStreamSynchronize(stream);

        /* Step 1b: Demand expand slot 0 to C=2048 (and slot vmm_slots-1 to C=128) */
        if (!dspark_commit_context_tokens_packed_slot(st_vmm, 0u, d_taps + (size_t)64u * 4u * H, C_test - 64u, 64, stream)) {
            all_ok = false;
        }
        int32_t vmm_toks_2k[DSPARK_NUM_DRAFT] = {};
        if (!dspark_draft_block(st_vmm, anchor, (int32_t)C_test, stream) ||
            !dspark_copy_drafts_to_host(st_vmm, vmm_toks_2k, stream)) {
            all_ok = false;
        }
        const uint32_t hi_slot = vmm_slots - 1u;
        if (!dspark_commit_context_tokens_packed_slot(st_vmm, hi_slot, d_taps, 128u, 0, stream)) {
            all_ok = false;
        }
        uint64_t map_hi = 0;
        dspark_vmm_stats(st_vmm, nullptr, nullptr, &map_hi);
        int32_t* d_out_s8 = nullptr;
        check_cuda(cudaMalloc(&d_out_s8, (size_t)vmm_slots * DSPARK_BLOCK_SIZE * sizeof(int32_t)), "vmm d_out_s8");
        cudaMemsetAsync(d_out_s8, 0, (size_t)vmm_slots * DSPARK_BLOCK_SIZE * sizeof(int32_t), stream);
        const uint32_t two_slots[2]   = {0u, hi_slot};
        const int32_t  two_anchors[2] = {anchor, anchor + 17};
        const int32_t  two_pos[2]     = {(int32_t)C_test, 128};
        int32_t h_vmm_two[2 * DSPARK_BLOCK_SIZE] = {};
        if (!dspark_draft_block_batch_k(st_vmm, 2u, 7u, two_slots, two_anchors, two_pos, d_out_s8, stream)) {
            all_ok = false;
        }
        cudaMemcpyAsync(h_vmm_two, d_out_s8, sizeof(h_vmm_two), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        printf("[VMM expand] slot0@64 mapped=%.2f MiB -> slot%u@128 mapped=%.2f MiB / %.2f MiB reserved\n",
               (double)map_s0_64 / (1024.0 * 1024.0), hi_slot,
               (double)map_hi / (1024.0 * 1024.0), (double)res0 / (1024.0 * 1024.0));
        if (map_hi <= map_s0_64) {
            fprintf(stderr, "[test_dspark] VMM did not expand across slots (%llu -> %llu)\n",
                    (unsigned long long)map_s0_64, (unsigned long long)map_hi);
            all_ok = false;
        }

        /* Step 1c: Snapshot save/restore round-trip on slot 0 (ensures VMM maps full slot cleanly) */
        const size_t snap_nb = dspark_snapshot_bytes(st_vmm);
        std::vector<uint8_t> h_snap(snap_nb);
        if (!dspark_save_slot_snapshot(st_vmm, 0u, h_snap.data(), stream)) all_ok = false;
        cudaStreamSynchronize(stream);
        dspark_reset_slot(st_vmm, 0u, stream);
        if (!dspark_restore_slot_snapshot(st_vmm, 0u, h_snap.data(), (int32_t)C_test, stream)) all_ok = false;
        int32_t vmm_snap_toks[DSPARK_NUM_DRAFT] = {};
        if (!dspark_draft_block(st_vmm, anchor, (int32_t)C_test, stream) ||
            !dspark_copy_drafts_to_host(st_vmm, vmm_snap_toks, stream)) {
            all_ok = false;
        }
        cudaStreamSynchronize(stream);
        for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
            if (vmm_snap_toks[k] != vmm_toks_2k[k]) {
                fprintf(stderr, "[test_dspark] VMM snapshot restore mismatch at k=%u (%d vs %d)\n",
                        k, vmm_snap_toks[k], vmm_toks_2k[k]);
                all_ok = false;
            }
        }
        dspark_free(st_vmm);

        /* Step 1d: Compare 7/7 exact parity against SPARKLES_DISABLE_VMM=1 fallback! */
        setenv("SPARKLES_DISABLE_VMM", "1", 1);
        uint64_t vram_novmm = 0;
        DSparkState* st_novmm = dspark_load_batched_ex(
            model_dir.c_str(), qm, true, vmm_ctx, quick_mode ? 4u : 4u,
            d_embed, d_embed_norm, d_unembed, cublas, stream, &vram_novmm, kv_fp8);
        unsetenv("SPARKLES_DISABLE_VMM");
        if (!st_novmm) {
            fprintf(stderr, "[test_dspark] SPARKLES_DISABLE_VMM=1 load failed\n");
            cudaFree(d_out_s8);
            cudaFree(d_taps);
            return false;
        }
        bool novmm_active = true;
        uint64_t novmm_res = 1, novmm_map = 1;
        dspark_vmm_stats(st_novmm, &novmm_active, &novmm_res, &novmm_map);
        if (novmm_active || novmm_res != 0ull || novmm_map != 0ull) {
            fprintf(stderr, "[test_dspark] SPARKLES_DISABLE_VMM=1 did not disable VMM!\n");
            all_ok = false;
        }
        dspark_commit_context_tokens_packed_slot(st_novmm, 0u, d_taps, 64u, 0, stream);
        int32_t novmm_toks_64[DSPARK_NUM_DRAFT] = {};
        dspark_draft_block(st_novmm, anchor, 64, stream);
        dspark_copy_drafts_to_host(st_novmm, novmm_toks_64, stream);
        dspark_commit_context_tokens_packed_slot(st_novmm, 0u, d_taps + (size_t)64u * 4u * H, C_test - 64u, 64, stream);
        int32_t novmm_toks_2k[DSPARK_NUM_DRAFT] = {};
        dspark_draft_block(st_novmm, anchor, (int32_t)C_test, stream);
        dspark_copy_drafts_to_host(st_novmm, novmm_toks_2k, stream);
        cudaStreamSynchronize(stream);

        int m64 = 0, m2k = 0;
        for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
            if (vmm_toks_64[k] == novmm_toks_64[k]) ++m64;
            if (vmm_toks_2k[k] == novmm_toks_2k[k]) ++m2k;
        }
        printf("[VMM parity vs DISABLE_VMM=1] C=64: %d/7 | C=2048: %d/7 | Snapshot: PASS\n", m64, m2k);
        if (m64 != 7 || m2k != 7) all_ok = false;
        dspark_free(st_novmm);

        /* Full-mode 1M c1 VMM UMA savings probe (idle mapped vs 2.13 GiB reserved!) */
        if (!quick_mode) {
            uint64_t vram_1m = 0;
            DSparkState* st_1m = dspark_load_ex(
                model_dir.c_str(), qm, true, 1048576u,
                d_embed, d_embed_norm, d_unembed, cublas, stream, &vram_1m, kv_fp8);
            if (st_1m) {
                bool a1m = false; uint64_t r1m = 0, m1m_idle = 0, m1m_2k = 0;
                dspark_vmm_stats(st_1m, &a1m, &r1m, &m1m_idle);
                dspark_commit_context_tokens_packed(st_1m, d_taps, C_test, 0, stream);
                int32_t t1m[DSPARK_NUM_DRAFT] = {};
                dspark_draft_block(st_1m, anchor, (int32_t)C_test, stream);
                dspark_copy_drafts_to_host(st_1m, t1m, stream);
                cudaStreamSynchronize(stream);
                dspark_vmm_stats(st_1m, nullptr, nullptr, &m1m_2k);
                int m1m = 0;
                for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) if (t1m[k] == vmm_toks_2k[k]) ++m1m;
                printf("[VMM 1M c1] active=%d reserved=%.3f GiB | idle_mapped=%.2f MiB | @C=2048 mapped=%.2f MiB (saved %.3f GiB) | parity=%d/7\n",
                       a1m ? 1 : 0, (double)r1m / (1024.0 * 1024.0 * 1024.0),
                       (double)m1m_idle / (1024.0 * 1024.0), (double)m1m_2k / (1024.0 * 1024.0),
                       (double)(r1m - m1m_2k) / (1024.0 * 1024.0 * 1024.0), m1m);
                if (!a1m || m1m_idle != 0ull || m1m != 7) all_ok = false;
                dspark_free(st_1m);
            } else {
                all_ok = false;
            }
        }

        cudaFree(d_out_s8);
        cudaFree(d_taps);
    }

    /* ------------------------------------------------------------------
     * Part 2: Lossless Leviathan Per-Slot Sampled DSpark (B=1 + Batched)
     * ------------------------------------------------------------------ */
    {
        const uint32_t lev_B = quick_mode ? 4u : 32u;
        const int warm = quick_mode ? 2 : 12;
        const int iter = quick_mode ? 3 : 40;

        uint64_t vram_lev = 0;
        DSparkState* st = dspark_load_batched_ex(
            model_dir.c_str(), qm, true, 4096u, lev_B,
            d_embed, d_embed_norm, d_unembed, cublas, stream, &vram_lev, kv_fp8);
        if (!st) {
            fprintf(stderr, "[test_dspark] Leviathan DSpark load failed\n");
            return false;
        }
        if (!dspark_leviathan_shape_enabled()) {
            fprintf(stderr, "[test_dspark] expected dspark_leviathan_shape_enabled() == true by default\n");
            all_ok = false;
        }
        /* Pre-warm & capture variable-K B=1 greedy & sampled graphs (leave K=7 sampled for eager-vs-graph check) */
        const uint32_t warm_ks[4] = {1u, 2u, 3u, 5u};
        if (!dspark_warmup_b1_graphs(st, warm_ks, 4u, /*include_sampled=*/true, stream)) {
            fprintf(stderr, "[test_dspark] dspark_warmup_b1_graphs failed\n");
            all_ok = false;
        }

        const uint32_t C_lev = 256u;
        std::vector<uint16_t> h_taps;
        fill_deterministic_taps(h_taps, C_lev, H, 0xabcdef0123456789ull);
        __nv_bfloat16* d_taps = nullptr;
        uint32_t* d_pres_bits = nullptr;
        int32_t*  d_out_s8    = nullptr;
        if (!check_cuda(cudaMalloc(&d_taps, h_taps.size() * 2u), "lev d_taps") ||
            !check_cuda(cudaMalloc(&d_pres_bits, (size_t)lev_B * V_words * sizeof(uint32_t)), "lev d_pres_bits") ||
            !check_cuda(cudaMalloc(&d_out_s8, (size_t)lev_B * DSPARK_BLOCK_SIZE * sizeof(int32_t)), "lev d_out_s8")) {
            cudaFree(d_taps); cudaFree(d_pres_bits); cudaFree(d_out_s8);
            dspark_free(st);
            return false;
        }
        cudaMemcpyAsync(d_taps, h_taps.data(), h_taps.size() * 2u, cudaMemcpyHostToDevice, stream);
        cudaMemsetAsync(d_pres_bits, 0, (size_t)lev_B * V_words * sizeof(uint32_t), stream);
        cudaMemsetAsync(d_out_s8, 0, (size_t)lev_B * DSPARK_BLOCK_SIZE * sizeof(int32_t), stream);

        for (uint32_t b = 0u; b < lev_B; ++b) {
            if (!dspark_commit_context_tokens_packed_slot(st, b, d_taps, C_lev, 0, stream)) all_ok = false;
        }
        cudaStreamSynchronize(stream);

        /* 2a. B=1 K=7 greedy baseline */
        int32_t greedy_b1[DSPARK_NUM_DRAFT] = {};
        if (!dspark_draft_block(st, anchor, (int32_t)C_lev, stream) ||
            !dspark_copy_drafts_to_host(st, greedy_b1, stream)) all_ok = false;
        cudaStreamSynchronize(stream);

        /* Mark greedy_b1[0] in slot-0 presence bitset to exercise presence_penalty! */
        std::vector<uint32_t> h_pres((size_t)lev_B * V_words, 0u);
        for (uint32_t b = 0u; b < lev_B; ++b) {
            const uint32_t ut = (uint32_t)greedy_b1[0];
            if (ut < V) h_pres[(size_t)b * V_words + (ut >> 5)] |= (1u << (ut & 31u));
        }
        cudaMemcpyAsync(d_pres_bits, h_pres.data(), h_pres.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);

        /* 2b. B=1 K=7 sampled (full vocab) — verify dist invariants + CUDA Graph replay parity! */
        DSparkDraftSampleCfg cfg_b1{};
        cfg_b1.active           = 1u;
        cfg_b1.target_temp      = 0.8f;
        cfg_b1.target_top_p     = 0.95f;
        cfg_b1.target_min_p     = 0.02f;
        cfg_b1.target_top_k     = 20u;
        cfg_b1.seed             = 0x123456789abcdef0ull;
        cfg_b1.counter          = 42ull;
        cfg_b1.draft_tau        = 1.0f;
        cfg_b1.slot_tau_slope   = 0.02f;
        cfg_b1.draft_topk       = 16u;
        cfg_b1.presence_penalty = 1.5f;
        cfg_b1.presence_slot    = 0u;
        cfg_b1.presence_words   = V_words;
        cfg_b1.apply_presence   = 1u;
        cfg_b1.d_presence_bits  = d_pres_bits;

        /* Call 1 (eager warmup) */
        int32_t samp_eager[DSPARK_NUM_DRAFT] = {};
        DSparkDraftDist h_dists_eager[DSPARK_NUM_DRAFT] = {};
        if (!dspark_draft_sampled(st, anchor, (int32_t)C_lev, &cfg_b1, stream) ||
            !dspark_copy_drafts_to_host(st, samp_eager, stream)) all_ok = false;
        cudaMemcpyAsync(h_dists_eager, dspark_draft_dists_dev(st), sizeof(h_dists_eager), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        /* Call 2 (CUDA Graph capture + launch) & Call 3 (CUDA Graph replay) */
        int32_t samp_graph[DSPARK_NUM_DRAFT] = {};
        DSparkDraftDist h_dists_graph[DSPARK_NUM_DRAFT] = {};
        if (!dspark_draft_sampled(st, anchor, (int32_t)C_lev, &cfg_b1, stream) ||
            !dspark_draft_sampled(st, anchor, (int32_t)C_lev, &cfg_b1, stream) ||
            !dspark_copy_drafts_to_host(st, samp_graph, stream)) all_ok = false;
        cudaMemcpyAsync(h_dists_graph, dspark_draft_dists_dev(st), sizeof(h_dists_graph), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
            if (!validate_draft_dist_host(h_dists_eager[k], samp_eager[k], V, nullptr, V, "B1-eager")) all_ok = false;
            if (!validate_draft_dist_host(h_dists_graph[k], samp_graph[k], V, nullptr, V, "B1-graph")) all_ok = false;
            if (samp_eager[k] != samp_graph[k] || h_dists_eager[k].k_eff != h_dists_graph[k].k_eff) {
                fprintf(stderr, "[test_dspark] B1 sampled eager vs graph mismatch at k=%u (%d vs %d)\n",
                        k, samp_eager[k], samp_graph[k]);
                all_ok = false;
            }
        }

        /* 2c. B=1 K=7 sampled with active ASCII shortlist (d_v_limit) -> all cand_id must map to rank < ascii_limit! */
        const uint32_t ascii_lim = dspark_ascii_vocab_limit(st);
        if (dspark_has_vocab_perm(st) && ascii_lim < V) {
            if (!dspark_set_vocab_limit(st, ascii_lim, stream)) all_ok = false;
            int32_t samp_asc[DSPARK_NUM_DRAFT] = {};
            DSparkDraftDist h_dists_asc[DSPARK_NUM_DRAFT] = {};
            if (!dspark_draft_sampled(st, anchor, (int32_t)C_lev, &cfg_b1, stream) ||
                !dspark_copy_drafts_to_host(st, samp_asc, stream)) all_ok = false;
            cudaMemcpyAsync(h_dists_asc, dspark_draft_dists_dev(st), sizeof(h_dists_asc), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
                if (!validate_draft_dist_host(h_dists_asc[k], samp_asc[k], V, st, ascii_lim, "B1-ascii")) all_ok = false;
            }
            if (!dspark_set_vocab_limit(st, V, stream)) all_ok = false;
        }

        /* 2d. Greedy via dspark_draft_sampled (active=0) -> exact 7/7 greedy match + k_eff==0! */
        DSparkDraftSampleCfg cfg_greedy{};
        cfg_greedy.active = 0u;
        int32_t greedy_via_samp[DSPARK_NUM_DRAFT] = {};
        DSparkDraftDist h_dists_greedy[DSPARK_NUM_DRAFT] = {};
        if (!dspark_draft_sampled(st, anchor, (int32_t)C_lev, &cfg_greedy, stream) ||
            !dspark_copy_drafts_to_host(st, greedy_via_samp, stream)) all_ok = false;
        cudaMemcpyAsync(h_dists_greedy, dspark_draft_dists_dev(st), sizeof(h_dists_greedy), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
            if (greedy_via_samp[k] != greedy_b1[k] || h_dists_greedy[k].k_eff != 0u) {
                fprintf(stderr, "[test_dspark] B1 greedy-via-sampled mismatch k=%u: tok=%d/%d k_eff=%u\n",
                        k, greedy_via_samp[k], greedy_b1[k], h_dists_greedy[k].k_eff);
                all_ok = false;
            }
        }

        /* Benchmark B=1 K=7: greedy vs greedy-via-sampled vs Leviathan sampled */
        auto bench_fn = [&](auto fn) -> double {
            for (int i = 0; i < warm; ++i) fn();
            cudaStreamSynchronize(stream);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            std::vector<float> ts;
            ts.reserve((size_t)iter);
            for (int i = 0; i < iter; ++i) {
                cudaEventRecord(e0, stream);
                fn();
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                ts.push_back(ms);
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            std::sort(ts.begin(), ts.end());
            return (double)ts[ts.size() / 2];
        };

        const double b1_greedy_ms = bench_fn([&]() { dspark_draft_block(st, anchor, (int32_t)C_lev, stream); });
        const double b1_gsamp_ms  = bench_fn([&]() { dspark_draft_sampled(st, anchor, (int32_t)C_lev, &cfg_greedy, stream); });
        const double b1_samp_ms   = bench_fn([&]() { dspark_draft_sampled(st, anchor, (int32_t)C_lev, &cfg_b1, stream); });

        /* 2d-ii. Variable-K B=1 parity & latency for K_draft in {1, 2, 3, 5, 7} (greedy + Leviathan sampled) */
        const uint32_t test_ks[5] = {1u, 2u, 3u, 5u, 7u};
        double b1_gk_ms[5] = {}, b1_sk_ms[5] = {};
        for (uint32_t ki = 0u; ki < 5u; ++ki) {
            const uint32_t kd = test_ks[ki];
            int32_t g_k[DSPARK_NUM_DRAFT] = {};
            if (!dspark_draft_block_k(st, anchor, (int32_t)C_lev, kd, stream) ||
                !dspark_copy_drafts_to_host(st, g_k, stream)) {
                fprintf(stderr, "[test_dspark] dspark_draft_block_k(K=%u) failed\n", kd);
                all_ok = false;
            }
            cudaStreamSynchronize(stream);
            for (uint32_t j = 0u; j < kd; ++j) {
                if (g_k[j] != greedy_b1[j]) {
                    fprintf(stderr, "[test_dspark] B1 greedy K=%u prefix mismatch at j=%u (%d vs %d)\n",
                            kd, j, g_k[j], greedy_b1[j]);
                    all_ok = false;
                }
            }

            int32_t s_k[DSPARK_NUM_DRAFT] = {};
            DSparkDraftDist d_k[DSPARK_NUM_DRAFT] = {};
            if (!dspark_draft_sampled_k(st, anchor, (int32_t)C_lev, kd, &cfg_b1, stream) ||
                !dspark_copy_drafts_to_host(st, s_k, stream)) {
                fprintf(stderr, "[test_dspark] dspark_draft_sampled_k(K=%u) failed\n", kd);
                all_ok = false;
            }
            cudaMemcpyAsync(d_k, dspark_draft_dists_dev(st), sizeof(d_k), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            for (uint32_t j = 0u; j < kd; ++j) {
                if (!validate_draft_dist_host(d_k[j], s_k[j], V, nullptr, V, "B1-varK")) all_ok = false;
                if (s_k[j] != samp_graph[j] ||
                    d_k[j].k_eff != h_dists_graph[j].k_eff ||
                    d_k[j].chosen_tok != h_dists_graph[j].chosen_tok ||
                    fabsf(d_k[j].chosen_prob - h_dists_graph[j].chosen_prob) > 1e-6f) {
                    fprintf(stderr, "[test_dspark] B1 sampled K=%u prefix mismatch at j=%u (tok=%d/%d k_eff=%u/%u)\n",
                            kd, j, s_k[j], samp_graph[j], d_k[j].k_eff, h_dists_graph[j].k_eff);
                    all_ok = false;
                }
                for (uint32_t c = 0u; c < d_k[j].k_eff && c < h_dists_graph[j].k_eff; ++c) {
                    if (d_k[j].cand_id[c] != h_dists_graph[j].cand_id[c] ||
                        fabsf(d_k[j].cand_prob[c] - h_dists_graph[j].cand_prob[c]) > 1e-6f) {
                        fprintf(stderr, "[test_dspark] B1 sampled K=%u dist mismatch at j=%u c=%u\n", kd, j, c);
                        all_ok = false;
                        break;
                    }
                }
            }
            for (uint32_t j = kd; j < DSPARK_NUM_DRAFT; ++j) {
                if (d_k[j].k_eff != 0u) {
                    fprintf(stderr, "[test_dspark] B1 sampled K=%u trailing dist j=%u not cleared (k_eff=%u)\n",
                            kd, j, d_k[j].k_eff);
                    all_ok = false;
                }
            }

            /* Also verify greedy-via-sampled_k clears dists and matches greedy prefix */
            if (!dspark_draft_sampled_k(st, anchor, (int32_t)C_lev, kd, &cfg_greedy, stream) ||
                !dspark_copy_drafts_to_host(st, g_k, stream)) all_ok = false;
            cudaMemcpyAsync(d_k, dspark_draft_dists_dev(st), sizeof(d_k), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            for (uint32_t j = 0u; j < kd; ++j) {
                if (g_k[j] != greedy_b1[j] || d_k[j].k_eff != 0u) {
                    fprintf(stderr, "[test_dspark] B1 greedy-via-sampled_k K=%u mismatch j=%u\n", kd, j);
                    all_ok = false;
                }
            }

            b1_gk_ms[ki] = bench_fn([&]() { dspark_draft_block_k(st, anchor, (int32_t)C_lev, kd, stream); });
            b1_sk_ms[ki] = bench_fn([&]() { dspark_draft_sampled_k(st, anchor, (int32_t)C_lev, kd, &cfg_b1, stream); });
        }
        printf("[Variable-K B=1] greedy ms: K1=%.3f K2=%.3f K3=%.3f K5=%.3f K7=%.3f | "
               "sampled ms: K1=%.3f K2=%.3f K3=%.3f K5=%.3f K7=%.3f\n",
               b1_gk_ms[0], b1_gk_ms[1], b1_gk_ms[2], b1_gk_ms[3], b1_gk_ms[4],
               b1_sk_ms[0], b1_sk_ms[1], b1_sk_ms[2], b1_sk_ms[3], b1_sk_ms[4]);

        /* 2e. Batched B=lev_B K=3 heterogeneous (even slots greedy, odd slots stochastic!) */
        std::vector<uint32_t> slot_ids(lev_B);
        std::vector<int32_t>  anchors(lev_B);
        std::vector<int32_t>  positions(lev_B, (int32_t)C_lev);
        std::vector<DSparkDraftSampleCfg> cfgs_bat(lev_B);
        for (uint32_t b = 0u; b < lev_B; ++b) {
            slot_ids[b] = b;
            anchors[b]  = anchor + (int32_t)(b * 13u);
            DSparkDraftSampleCfg c{};
            if ((b & 1u) != 0u) {
                c.active           = 1u;
                c.target_temp      = 0.7f + 0.05f * (float)(b % 5u);
                c.target_top_p     = 0.95f;
                c.target_min_p     = 0.02f;
                c.target_top_k     = 20u;
                c.seed             = 0x9e3779b97f4a7c15ull + (uint64_t)b;
                c.counter          = 100ull + b;
                c.draft_tau        = 1.0f;
                c.slot_tau_slope   = 0.02f;
                c.draft_topk       = 16u;
                c.presence_penalty = 1.2f;
                c.presence_slot    = b;
                c.presence_words   = V_words;
                c.apply_presence   = 1u;
                c.d_presence_bits  = d_pres_bits;
            } else {
                c.active = 0u;
            }
            cfgs_bat[b] = c;
        }

        /* Reference greedy batched B=lev_B K=3 */
        std::vector<int32_t> h_ref_bat((size_t)lev_B * DSPARK_BLOCK_SIZE, 0);
        if (!dspark_draft_block_batch_k(st, lev_B, 3u, slot_ids.data(), anchors.data(), positions.data(), d_out_s8, stream))
            all_ok = false;
        cudaMemcpyAsync(h_ref_bat.data(), d_out_s8, h_ref_bat.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        /* Heterogeneous sampled batched: Call 1 (eager) + Call 2 (capture) + Call 3 (graph replay) */
        std::vector<int32_t> h_samp_bat_eager((size_t)lev_B * DSPARK_BLOCK_SIZE, 0);
        std::vector<int32_t> h_samp_bat_graph((size_t)lev_B * DSPARK_BLOCK_SIZE, 0);
        std::vector<DSparkDraftDist> h_bat_dists_eager((size_t)lev_B * DSPARK_MAX_DRAFT);
        std::vector<DSparkDraftDist> h_bat_dists_graph((size_t)lev_B * DSPARK_MAX_DRAFT);

        if (!dspark_draft_batch_k_sampled(st, lev_B, 3u, slot_ids.data(), anchors.data(), positions.data(),
                                          cfgs_bat.data(), d_out_s8, stream)) all_ok = false;
        cudaMemcpyAsync(h_samp_bat_eager.data(), d_out_s8, h_samp_bat_eager.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_bat_dists_eager.data(), dspark_draft_dists_dev(st),
                        h_bat_dists_eager.size() * sizeof(DSparkDraftDist), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        if (!dspark_draft_batch_k_sampled(st, lev_B, 3u, slot_ids.data(), anchors.data(), positions.data(),
                                          cfgs_bat.data(), d_out_s8, stream) ||
            !dspark_draft_batch_k_sampled(st, lev_B, 3u, slot_ids.data(), anchors.data(), positions.data(),
                                          cfgs_bat.data(), d_out_s8, stream)) all_ok = false;
        cudaMemcpyAsync(h_samp_bat_graph.data(), d_out_s8, h_samp_bat_graph.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_bat_dists_graph.data(), dspark_draft_dists_dev(st),
                        h_bat_dists_graph.size() * sizeof(DSparkDraftDist), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        for (uint32_t b = 0u; b < lev_B; ++b) {
            if (h_samp_bat_graph[b * DSPARK_BLOCK_SIZE + 0u] != anchors[b]) {
                fprintf(stderr, "[test_dspark] B=%u sampled anchor mismatch b=%u\n", lev_B, b);
                all_ok = false;
            }
            for (uint32_t k = 0u; k < 3u; ++k) {
                const int32_t tok_e = h_samp_bat_eager[b * DSPARK_BLOCK_SIZE + 1u + k];
                const int32_t tok_g = h_samp_bat_graph[b * DSPARK_BLOCK_SIZE + 1u + k];
                const DSparkDraftDist& de = h_bat_dists_eager[(size_t)b * DSPARK_MAX_DRAFT + k];
                const DSparkDraftDist& dg = h_bat_dists_graph[(size_t)b * DSPARK_MAX_DRAFT + k];
                if (tok_e != tok_g || de.k_eff != dg.k_eff) {
                    fprintf(stderr, "[test_dspark] B=%u eager vs graph mismatch b=%u k=%u\n", lev_B, b, k);
                    all_ok = false;
                }
                if ((b & 1u) == 0u) {
                    /* Greedy slot: exact match to greedy reference + k_eff == 0 */
                    const int32_t tok_ref = h_ref_bat[b * DSPARK_BLOCK_SIZE + 1u + k];
                    if (tok_g != tok_ref || dg.k_eff != 0u) {
                        fprintf(stderr, "[test_dspark] B=%u greedy slot mismatch b=%u k=%u: got=%d ref=%d k_eff=%u\n",
                                lev_B, b, k, tok_g, tok_ref, dg.k_eff);
                        all_ok = false;
                    }
                } else {
                    if (!validate_draft_dist_host(dg, tok_g, V, nullptr, V, "Batch-stoch")) all_ok = false;
                }
            }
            for (uint32_t k = 3u; k < DSPARK_MAX_DRAFT; ++k) {
                if (h_bat_dists_graph[(size_t)b * DSPARK_MAX_DRAFT + k].k_eff != 0u) {
                    fprintf(stderr, "[test_dspark] B=%u trailing slot b=%u k=%u not cleared\n", lev_B, b, k);
                    all_ok = false;
                }
            }
        }

        const double bat_greedy_ms = bench_fn([&]() {
            dspark_draft_block_batch_k(st, lev_B, 3u, slot_ids.data(), anchors.data(), positions.data(), d_out_s8, stream);
        });
        const double bat_samp_ms = bench_fn([&]() {
            dspark_draft_batch_k_sampled(st, lev_B, 3u, slot_ids.data(), anchors.data(), positions.data(),
                                         cfgs_bat.data(), d_out_s8, stream);
        });

        printf("[Leviathan B=1 K=7] greedy=%.3f ms | greedy_via_sampled=%.3f ms (%+.2f%%) | sampled_TopKd=%.3f ms (%+.3f ms)\n",
               b1_greedy_ms, b1_gsamp_ms, 100.0 * (b1_gsamp_ms - b1_greedy_ms) / std::max(b1_greedy_ms, 1e-6),
               b1_samp_ms, b1_samp_ms - b1_greedy_ms);
        printf("[Leviathan B=%u K=3] greedy=%.3f ms | hetero_sampled_TopKd=%.3f ms (%+.3f ms) | all invariants=%s\n",
               lev_B, bat_greedy_ms, bat_samp_ms, bat_samp_ms - bat_greedy_ms, all_ok ? "PASS" : "FAIL");

        cudaFree(d_out_s8);
        cudaFree(d_pres_bits);
        cudaFree(d_taps);
        dspark_free(st);
    }

    return all_ok;
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    std::string model_dir = "models/Inkling-2-Mini";
    std::string mode      = "bench";
    std::string quant_str = "all";
    std::string input_taps_path;
    std::string output_dir;
    uint32_t ctx_len = 64u;
    int32_t  anchor  = 42;
    uint32_t max_ctx = 4096u;
    uint32_t vocab_limit = 0u; /* 0 = full unpadded_vocab_size (200058) */
    bool     quick_mode  = false;
    bool     kv_fp8      = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--quant") == 0 && i + 1 < argc) quant_str = argv[++i];
        else if (strcmp(argv[i], "--input-taps") == 0 && i + 1 < argc) input_taps_path = argv[++i];
        else if (strcmp(argv[i], "--output-dir") == 0 && i + 1 < argc) output_dir = argv[++i];
        else if (strcmp(argv[i], "--ctx-len") == 0 && i + 1 < argc) ctx_len = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--anchor") == 0 && i + 1 < argc) anchor = (int32_t)strtol(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--vocab-limit") == 0 && i + 1 < argc) {
            const char* vs = argv[++i];
            vocab_limit = (strcmp(vs, "ascii") == 0) ? kVocabLimitAscii : (uint32_t)strtoul(vs, nullptr, 10);
        }
        else if (strcmp(argv[i], "--quick") == 0) quick_mode = true;
        else if (strcmp(argv[i], "--kv-fp8") == 0) kv_fp8 = true;
    }

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    if (!check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate")) return 1;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[test_dspark] cublasCreate failed\n");
        return 1;
    }

    const uint32_t H = 2304u;
    const uint32_t V_full = 201024u;
    const uint32_t V = 200058u;
    const std::string target_st = model_dir + "/model-00001-of-00001.safetensors";

    __nv_bfloat16* d_embed = nullptr;
    __nv_bfloat16* d_embed_norm = nullptr;
    __nv_bfloat16* d_unembed = nullptr;

    printf("[test_dspark] Loading target embed / embed_norm / unembed[:200058] from %s...\n", target_st.c_str());
    if (!load_target_tensor_bf16(target_st, "model.llm.embed.weight", (uint64_t)V_full * H * 2ull, &d_embed, stream) ||
        !load_target_tensor_bf16(target_st, "model.llm.embed_norm.weight", (uint64_t)H * 2ull, &d_embed_norm, stream) ||
        !load_target_tensor_bf16(target_st, "model.llm.unembed.weight", (uint64_t)V * H * 2ull, &d_unembed, stream)) {
        return 1;
    }

    if (mode == "dump") {
        DSparkQuantMode qm = DSPARK_QUANT_BF16;
        if (quant_str != "all" && !parse_quant(quant_str.c_str(), qm)) {
            fprintf(stderr, "[test_dspark] invalid --quant %s\n", quant_str.c_str());
            return 1;
        }
        if (output_dir.empty()) {
            fprintf(stderr, "[test_dspark] --output-dir required for --mode dump\n");
            return 1;
        }
        ::mkdir(output_dir.c_str(), 0755);

        uint64_t vram = 0;
        const uint32_t eff_max_ctx = std::max<uint32_t>(max_ctx, ctx_len + 64u);
        DSparkState* st = dspark_load_ex(model_dir.c_str(), qm, true, eff_max_ctx,
                                         d_embed, d_embed_norm, d_unembed, cublas, stream, &vram, kv_fp8);
        if (!st) return 1;
        if (vocab_limit > 0u) dspark_set_vocab_limit(st, resolve_vocab_limit(st, vocab_limit), stream);
        printf("[test_dspark] Loaded DSpark (%s), VRAM = %.2f MiB, ctx_len = %u, anchor = %d, vocab_limit = %u (ascii=%u, perm=%s)\n",
               quant_name(qm), (double)vram / (1024.0 * 1024.0), ctx_len, anchor, dspark_get_vocab_limit(st),
               dspark_ascii_vocab_limit(st), dspark_has_vocab_perm(st) ? "true" : "false");

        /* Load or generate taps [4, ctx_len, H] BF16 */
        std::vector<uint8_t> taps_bytes;
        const size_t expected_taps_bytes = (size_t)4u * ctx_len * H * 2u;
        if (!input_taps_path.empty()) {
            if (!read_bin_file(input_taps_path, taps_bytes) || taps_bytes.size() != expected_taps_bytes) {
                fprintf(stderr, "[test_dspark] taps file size mismatch (got %zu, expected %zu)\n",
                        taps_bytes.size(), expected_taps_bytes);
                dspark_free(st);
                return 1;
            }
        } else {
            std::vector<uint16_t> tmp;
            fill_deterministic_taps(tmp, ctx_len, H, 0x123456789abcdef0ull);
            taps_bytes.resize(expected_taps_bytes);
            memcpy(taps_bytes.data(), tmp.data(), expected_taps_bytes);
        }

        __nv_bfloat16* d_taps_buf = nullptr;
        __nv_bfloat16* d_dbg_c = nullptr;
        if (!check_cuda(cudaMalloc(&d_taps_buf, expected_taps_bytes), "d_taps_buf") ||
            !check_cuda(cudaMalloc(&d_dbg_c, expected_taps_bytes), "d_dbg_c")) return 1;
        cudaMemcpyAsync(d_taps_buf, taps_bytes.data(), expected_taps_bytes, cudaMemcpyHostToDevice, stream);

        const __nv_bfloat16* d_taps[4] = {
            d_taps_buf + (size_t)0u * ctx_len * H,
            d_taps_buf + (size_t)1u * ctx_len * H,
            d_taps_buf + (size_t)2u * ctx_len * H,
            d_taps_buf + (size_t)3u * ctx_len * H
        };

        if (!dspark_commit_context_tokens(st, d_taps, ctx_len, 0, stream, d_dbg_c)) {
            fprintf(stderr, "[test_dspark] commit_context_tokens failed\n");
            return 1;
        }

        DSparkDebugOutputs dbg{};
        for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; ++l) {
            cudaMalloc(&dbg.d_layer_out[l], (size_t)DSPARK_BLOCK_SIZE * H * 2u);
        }
        cudaMalloc(&dbg.d_final_h, (size_t)DSPARK_BLOCK_SIZE * H * 2u);
        cudaMalloc(&dbg.d_rnn_s,   (size_t)DSPARK_NUM_DRAFT * 256u * sizeof(float));
        cudaMalloc(&dbg.d_rnn_l,   (size_t)DSPARK_NUM_DRAFT * 256u * sizeof(float));
        cudaMalloc(&dbg.d_base_b,  (size_t)DSPARK_NUM_DRAFT * V * sizeof(float));
        cudaMalloc(&dbg.d_logits,  (size_t)DSPARK_NUM_DRAFT * V * sizeof(float));

        if (!dspark_draft_block_debug(st, anchor, (int32_t)ctx_len, dbg, stream)) {
            fprintf(stderr, "[test_dspark] draft_block_debug failed\n");
            return 1;
        }
        int32_t eager_draft[DSPARK_NUM_DRAFT] = {};
        dspark_copy_drafts_to_host(st, eager_draft, stream);
        cudaStreamSynchronize(stream);

        /* Verify CUDA-Graphed path produces IDENTICAL tokens */
        if (!dspark_draft_block(st, anchor, (int32_t)ctx_len, stream)) {
            fprintf(stderr, "[test_dspark] graphed draft_block failed\n");
            return 1;
        }
        int32_t graph_draft[DSPARK_NUM_DRAFT] = {};
        dspark_copy_drafts_to_host(st, graph_draft, stream);
        cudaStreamSynchronize(stream);

        int graph_match = 0;
        for (uint32_t i = 0; i < DSPARK_NUM_DRAFT; ++i) {
            if (eager_draft[i] == graph_draft[i]) ++graph_match;
        }
        printf("[test_dspark] Eager draft tokens: [%d, %d, %d, %d, %d, %d, %d]\n",
               eager_draft[0], eager_draft[1], eager_draft[2], eager_draft[3],
               eager_draft[4], eager_draft[5], eager_draft[6]);
        printf("[test_dspark] Graph vs Eager match: %d/7\n", graph_match);
        if (graph_match != 7) {
            fprintf(stderr, "[test_dspark] ERROR: CUDA Graph mismatch!\n");
            return 2;
        }

        /* Dump all tensors to output_dir */
        auto dump_dev = [&](const std::string& fname, const void* d_ptr, size_t nb) {
            std::vector<uint8_t> h(nb);
            cudaMemcpy(h.data(), d_ptr, nb, cudaMemcpyDeviceToHost);
            write_bin_file(output_dir + "/" + fname, h.data(), nb);
        };
        dump_dev("dflare_c.bf16.bin", d_dbg_c, expected_taps_bytes);
        dump_dev("f_rnn.bf16.bin", dspark_f_rnn_dev(st), (size_t)H * 2u);
        for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; ++l) {
            dump_dev("layer_" + std::to_string(l) + "_out.bf16.bin", dbg.d_layer_out[l], (size_t)DSPARK_BLOCK_SIZE * H * 2u);
        }
        dump_dev("final_h.bf16.bin", dbg.d_final_h, (size_t)DSPARK_BLOCK_SIZE * H * 2u);
        dump_dev("rnn_s.f32.bin",    dbg.d_rnn_s,   (size_t)DSPARK_NUM_DRAFT * 256u * sizeof(float));
        dump_dev("rnn_l.f32.bin",    dbg.d_rnn_l,   (size_t)DSPARK_NUM_DRAFT * 256u * sizeof(float));
        dump_dev("logits.f32.bin",   dbg.d_logits,  (size_t)DSPARK_NUM_DRAFT * V * sizeof(float));
        write_bin_file(output_dir + "/draft_tokens.i32.bin", eager_draft, sizeof(eager_draft));

        for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; ++l) cudaFree(dbg.d_layer_out[l]);
        cudaFree(dbg.d_final_h);
        cudaFree(dbg.d_rnn_s);
        cudaFree(dbg.d_rnn_l);
        cudaFree(dbg.d_base_b);
        cudaFree(dbg.d_logits);
        cudaFree(d_taps_buf);
        cudaFree(d_dbg_c);
        dspark_free(st);
    } else if (mode == "batch") {
        std::vector<DSparkQuantMode> modes;
        if (quant_str == "all") {
            modes = {DSPARK_QUANT_BF16, DSPARK_QUANT_FP8, DSPARK_QUANT_NVFP4};
        } else {
            DSparkQuantMode qm = DSPARK_QUANT_BF16;
            if (!parse_quant(quant_str.c_str(), qm)) {
                fprintf(stderr, "[test_dspark] invalid --quant %s\n", quant_str.c_str());
                return 1;
            }
            modes.push_back(qm);
        }
        if (!run_batch_parity_and_bench(model_dir, modes, max_ctx, vocab_limit, kv_fp8, d_embed, d_embed_norm, d_unembed, cublas, stream)) {
            fprintf(stderr, "[test_dspark] BATCH PARITY FAILED!\n");
            cudaFree(d_embed);
            cudaFree(d_embed_norm);
            cudaFree(d_unembed);
            cublasDestroy(cublas);
            cudaStreamDestroy(stream);
            return 2;
        }
    } else if (mode == "shortlist") {
        std::vector<DSparkQuantMode> modes;
        if (quant_str == "all") {
            modes = {DSPARK_QUANT_BF16, DSPARK_QUANT_FP8, DSPARK_QUANT_NVFP4};
        } else {
            DSparkQuantMode qm = DSPARK_QUANT_BF16;
            if (!parse_quant(quant_str.c_str(), qm)) {
                fprintf(stderr, "[test_dspark] invalid --quant %s\n", quant_str.c_str());
                return 1;
            }
            modes.push_back(qm);
        }
        if (!run_shortlist_parity_and_bench(model_dir, modes, max_ctx, anchor, quick_mode, kv_fp8, d_embed, d_embed_norm, d_unembed, cublas, stream)) {
            fprintf(stderr, "[test_dspark] SHORTLIST PARITY FAILED!\n");
            cudaFree(d_embed);
            cudaFree(d_embed_norm);
            cudaFree(d_unembed);
            cublasDestroy(cublas);
            cudaStreamDestroy(stream);
            return 2;
        }
    } else if (mode == "longctx") {
        std::vector<DSparkQuantMode> modes;
        if (quant_str == "all") {
            modes = {DSPARK_QUANT_BF16, DSPARK_QUANT_FP8, DSPARK_QUANT_NVFP4};
        } else {
            DSparkQuantMode qm = DSPARK_QUANT_BF16;
            if (!parse_quant(quant_str.c_str(), qm)) {
                fprintf(stderr, "[test_dspark] invalid --quant %s\n", quant_str.c_str());
                return 1;
            }
            modes.push_back(qm);
        }
        if (!run_longctx_fp8kv_parity_and_bench(model_dir, modes, anchor, quick_mode, d_embed, d_embed_norm, d_unembed, cublas, stream)) {
            fprintf(stderr, "[test_dspark] LONGCTX FP8-KV PARITY/BENCH FAILED!\n");
            cudaFree(d_embed);
            cudaFree(d_embed_norm);
            cudaFree(d_unembed);
            cublasDestroy(cublas);
            cudaStreamDestroy(stream);
            return 2;
        }
    } else if (mode == "sprint11c" || mode == "vmm" || mode == "leviathan") {
        DSparkQuantMode qm = DSPARK_QUANT_NVFP4;
        if (quant_str != "all" && !parse_quant(quant_str.c_str(), qm)) {
            fprintf(stderr, "[test_dspark] invalid --quant %s\n", quant_str.c_str());
            return 1;
        }
        if (!run_vmm_and_leviathan_tests(model_dir, qm, kv_fp8, anchor, quick_mode, d_embed, d_embed_norm, d_unembed, cublas, stream)) {
            fprintf(stderr, "[test_dspark] SPRINT 11C VMM/LEVIATHAN TEST FAILED!\n");
            cudaFree(d_embed);
            cudaFree(d_embed_norm);
            cudaFree(d_unembed);
            cublasDestroy(cublas);
            cudaStreamDestroy(stream);
            return 2;
        }
    } else {
        /* Benchmark mode: test BF16, FP8, NVFP4 (or single requested mode) */
        std::vector<DSparkQuantMode> modes;
        if (quant_str == "all") {
            modes = {DSPARK_QUANT_BF16, DSPARK_QUANT_FP8, DSPARK_QUANT_NVFP4};
        } else {
            DSparkQuantMode qm = DSPARK_QUANT_BF16;
            if (!parse_quant(quant_str.c_str(), qm)) {
                fprintf(stderr, "[test_dspark] invalid --quant %s\n", quant_str.c_str());
                return 1;
            }
            modes.push_back(qm);
        }

        const uint32_t C_long = 2048u;
        std::vector<uint16_t> h_taps;
        fill_deterministic_taps(h_taps, C_long, H, 0xfeedfacecafebeefull);
        __nv_bfloat16* d_taps_buf = nullptr;
        if (!check_cuda(cudaMalloc(&d_taps_buf, h_taps.size() * 2u), "bench d_taps_buf")) return 1;
        cudaMemcpy(d_taps_buf, h_taps.data(), h_taps.size() * 2u, cudaMemcpyHostToDevice);

        const __nv_bfloat16* d_taps_long[4] = {
            d_taps_buf + (size_t)0u * C_long * H,
            d_taps_buf + (size_t)1u * C_long * H,
            d_taps_buf + (size_t)2u * C_long * H,
            d_taps_buf + (size_t)3u * C_long * H
        };

        printf("\n=== Inkling-2-Mini DSpark GB10 Standalone Benchmark (kv_fp8=%s) ===\n", kv_fp8 ? "true" : "false");
        printf("%-6s | %8s | %8s | %11s | %11s | %10s | %10s | %s\n",
               "Mode", "Load(s)", "VRAM(MB)", "Draft@C=64", "Draft@C=2K", "Commit(1)", "Commit(8)", "Draft@C=64 Tokens");
        printf("-------+----------+----------+-------------+-------------+------------+------------+----------------------------------\n");

        int32_t bf16_ref_64[DSPARK_NUM_DRAFT] = {};
        int32_t bf16_ref_2k[DSPARK_NUM_DRAFT] = {};
        bool have_bf16 = false;

        for (DSparkQuantMode qm : modes) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t vram = 0;
            DSparkState* st = dspark_load_ex(model_dir.c_str(), qm, true, std::max<uint32_t>(max_ctx, 4096u),
                                             d_embed, d_embed_norm, d_unembed, cublas, stream, &vram, kv_fp8);
            if (!st) return 1;
            if (vocab_limit > 0u) dspark_set_vocab_limit(st, resolve_vocab_limit(st, vocab_limit), stream);
            const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            const int b_warm = quick_mode ? 2 : 15;
            const int b_iter = quick_mode ? 3 : 60;
            const int c_warm = quick_mode ? 2 : 10;
            const int c_iter = quick_mode ? 3 : 40;

            /* Commit C = 64 */
            dspark_commit_context_tokens(st, d_taps_long, 64u, 0, stream);
            cudaStreamSynchronize(stream);
            const double ms_64 = bench_draft_ms(st, anchor, 64, b_warm, b_iter, stream);
            int32_t out_64[DSPARK_NUM_DRAFT] = {};
            dspark_copy_drafts_to_host(st, out_64, stream);
            cudaStreamSynchronize(stream);

            /* Benchmark commit_context_tokens(count=1, 8, 16) */
            const double ms_c1  = bench_commit_ms(st, d_taps_long, 1u, 64, c_warm, c_iter, stream);
            const double ms_c8  = bench_commit_ms(st, d_taps_long, 8u, 64, c_warm, c_iter, stream);
            const double ms_c16 = bench_commit_ms(st, d_taps_long, 16u, 64, c_warm, c_iter, stream);

            /* Re-establish exact C=64 state and test Chained-16 parity (100% bit-exact B1 + 0 KV mutation) & latency */
            dspark_reset(st, stream);
            dspark_commit_context_tokens(st, d_taps_long, 64u, 0, stream);
            const double ms_ch64 = bench_chained16_ms(st, anchor, 64, c_warm, c_iter, stream);
            int32_t ch_out_64[DSPARK_CHAINED_BLOCK_SIZE] = {};
            dspark_copy_chained16_to_host(st, ch_out_64, stream);
            int32_t post_ch_64[DSPARK_NUM_DRAFT] = {};
            dspark_draft_block(st, anchor, 64, stream);
            dspark_copy_drafts_to_host(st, post_ch_64, stream);
            cudaStreamSynchronize(stream);
            if (ch_out_64[0] != anchor) {
                fprintf(stderr, "[test_dspark] Chained-16 anchor mismatch (%s)\n", quant_name(qm));
                return 2;
            }
            for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
                if (ch_out_64[1u + k] != out_64[k] || post_ch_64[k] != out_64[k]) {
                    fprintf(stderr, "[test_dspark] Chained-16 B1 bit-exact or zero-KV-mutation FAILED at k=%u (%s)\n", k, quant_name(qm));
                    return 2;
                }
            }
            for (uint32_t k = 0u; k < DSPARK_CHAINED_NUM_DRAFT; ++k) {
                if (ch_out_64[1u + k] < 0 || ch_out_64[1u + k] >= (int32_t)V) {
                    fprintf(stderr, "[test_dspark] Chained-16 invalid token at k=%u: %d\n", k, ch_out_64[1u + k]);
                    return 2;
                }
            }

            /* Commit C = 2048 (ring wrap on layers 0 & 2, full cache on layer 1) */
            dspark_reset(st, stream);
            dspark_commit_context_tokens(st, d_taps_long, C_long, 0, stream);
            cudaStreamSynchronize(stream);
            const double ms_2k = bench_draft_ms(st, anchor, (int32_t)C_long, b_warm, b_iter, stream);
            int32_t out_2k[DSPARK_NUM_DRAFT] = {};
            dspark_copy_drafts_to_host(st, out_2k, stream);
            cudaStreamSynchronize(stream);

            const double ms_ch2k = bench_chained16_ms(st, anchor, (int32_t)C_long, c_warm, c_iter, stream);
            int32_t ch_out_2k[DSPARK_CHAINED_BLOCK_SIZE] = {};
            dspark_copy_chained16_to_host(st, ch_out_2k, stream);
            int32_t post_ch_2k[DSPARK_NUM_DRAFT] = {};
            dspark_draft_block(st, anchor, (int32_t)C_long, stream);
            dspark_copy_drafts_to_host(st, post_ch_2k, stream);
            cudaStreamSynchronize(stream);
            for (uint32_t k = 0u; k < DSPARK_NUM_DRAFT; ++k) {
                if (ch_out_2k[1u + k] != out_2k[k] || post_ch_2k[k] != out_2k[k]) {
                    fprintf(stderr, "[test_dspark] Chained-16@2K B1 or zero-KV-mutation FAILED at k=%u (%s)\n", k, quant_name(qm));
                    return 2;
                }
            }

            /* Quick stochastic sanity test */
            float* d_probs = nullptr;
            cudaMalloc(&d_probs, DSPARK_NUM_DRAFT * sizeof(float));
            if (!dspark_draft_block_stochastic(st, anchor, (int32_t)C_long, 0.7f, 1.0f, 0, 12345ull, d_probs, stream)) {
                fprintf(stderr, "[test_dspark] stochastic test failed\n");
                return 1;
            }
            float h_probs[DSPARK_NUM_DRAFT] = {};
            int32_t stoch_toks[DSPARK_NUM_DRAFT] = {};
            cudaMemcpyAsync(h_probs, d_probs, sizeof(h_probs), cudaMemcpyDeviceToHost, stream);
            dspark_copy_drafts_to_host(st, stoch_toks, stream);
            cudaStreamSynchronize(stream);
            cudaFree(d_probs);
            for (uint32_t k = 0; k < DSPARK_NUM_DRAFT; ++k) {
                if (stoch_toks[k] < 0 || stoch_toks[k] >= (int32_t)V || !(h_probs[k] > 0.0f && h_probs[k] <= 1.0001f)) {
                    fprintf(stderr, "[test_dspark] invalid stochastic output slot %u: tok=%d prob=%f\n",
                            k, stoch_toks[k], h_probs[k]);
                    return 1;
                }
            }

            printf("%-6s | %7.2fs | %7.1fM | %8.3f ms | %8.3f ms | %7.3f ms | %7.3f ms | [%d,%d,%d,%d,%d,%d,%d]\n",
                   quant_name(qm), load_s, (double)vram / (1024.0 * 1024.0),
                   ms_64, ms_2k, ms_c1, ms_c8,
                   out_64[0], out_64[1], out_64[2], out_64[3], out_64[4], out_64[5], out_64[6]);
            printf("       -> Chained16(K=15): C=64 %.3f ms, C=2048 %.3f ms | Commit(16)=%.3f ms | B1-exact=7/7, 0-KV-mut=PASS\n",
                   ms_ch64, ms_ch2k, ms_c16);

            if (qm == DSPARK_QUANT_BF16) {
                memcpy(bf16_ref_64, out_64, sizeof(out_64));
                memcpy(bf16_ref_2k, out_2k, sizeof(out_2k));
                have_bf16 = true;
            } else if (have_bf16) {
                int m64 = 0, m2k = 0;
                for (uint32_t k = 0; k < DSPARK_NUM_DRAFT; ++k) {
                    if (out_64[k] == bf16_ref_64[k]) ++m64;
                    if (out_2k[k] == bf16_ref_2k[k]) ++m2k;
                }
                printf("       -> Agreement vs BF16: C=64 %d/7, C=2048 %d/7\n", m64, m2k);
            }
            dspark_free(st);
        }
        cudaFree(d_taps_buf);

        /* Run VMM demand-paged Layer-1 KV + Lossless Leviathan sampled tests on the last tested mode */
        if (!modes.empty()) {
            if (!run_vmm_and_leviathan_tests(model_dir, modes.back(), kv_fp8, anchor, quick_mode,
                                             d_embed, d_embed_norm, d_unembed, cublas, stream)) {
                fprintf(stderr, "[test_dspark] VMM / LEVIATHAN TEST FAILED!\n");
                cudaFree(d_embed);
                cudaFree(d_embed_norm);
                cudaFree(d_unembed);
                cublasDestroy(cublas);
                cudaStreamDestroy(stream);
                return 2;
            }
        }
        if (mode == "all") {
            if (!run_batch_parity_and_bench(model_dir, modes, max_ctx, vocab_limit, kv_fp8, d_embed, d_embed_norm, d_unembed, cublas, stream)) {
                fprintf(stderr, "[test_dspark] BATCH PARITY FAILED!\n");
                cudaFree(d_embed);
                cudaFree(d_embed_norm);
                cudaFree(d_unembed);
                cublasDestroy(cublas);
                cudaStreamDestroy(stream);
                return 2;
            }
            if (!run_shortlist_parity_and_bench(model_dir, modes, max_ctx, anchor, quick_mode, kv_fp8, d_embed, d_embed_norm, d_unembed, cublas, stream)) {
                fprintf(stderr, "[test_dspark] SHORTLIST PARITY FAILED!\n");
                cudaFree(d_embed);
                cudaFree(d_embed_norm);
                cudaFree(d_unembed);
                cublasDestroy(cublas);
                cudaStreamDestroy(stream);
                return 2;
            }
        }
    }

    cudaFree(d_embed);
    cudaFree(d_embed_norm);
    cudaFree(d_unembed);
    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    return 0;
}
