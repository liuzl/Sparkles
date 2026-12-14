/*
 * Standalone Parity, Cache, FP8, and Latency Verification Suite for
 * Native SM121 Inkling-2-Mini Vision Encoder (`inkling2_vision.{h,cu}`).
 *
 * Usage:
 *   ./test_inkling2_vision --model-dir "$INKLING2_MODEL_DIR" \
 *                          --oracle-dir /tmp/ink2_vis_oracle [--bench-iters 10] [--skip-bench]
 */

#include "inkling2_vision.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct ParityMetrics {
    double cosine_sim = 0.0;
    double max_abs    = 0.0;
    double mean_abs   = 0.0;
    double rel_l2     = 0.0;
    size_t count      = 0u;
};

static inline float bf16_u16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static bool read_binary_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    if (sz < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return sz == 0 || static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

static bool read_bf16_file(const std::string& path, std::vector<uint16_t>& out) {
    std::vector<uint8_t> raw;
    if (!read_binary_file(path, raw) || (raw.size() & 1u) != 0u) return false;
    out.resize(raw.size() / 2u);
    if (!raw.empty()) std::memcpy(out.data(), raw.data(), raw.size());
    return true;
}

static ParityMetrics compare_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    ParityMetrics m{};
    const size_t n = std::min(a.size(), b.size());
    m.count = n;
    if (n == 0u) return m;

    double dot = 0.0, na2 = 0.0, nb2 = 0.0, diff2 = 0.0, sum_abs = 0.0, max_abs = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double va = static_cast<double>(bf16_u16_to_f32(a[i]));
        const double vb = static_cast<double>(bf16_u16_to_f32(b[i]));
        const double d  = std::fabs(va - vb);
        dot     += va * vb;
        na2     += va * va;
        nb2     += vb * vb;
        diff2   += d * d;
        sum_abs += d;
        if (d > max_abs) max_abs = d;
    }
    const double denom = std::sqrt(na2) * std::sqrt(nb2);
    m.cosine_sim = (denom > 0.0) ? (dot / denom) : 1.0;
    m.max_abs    = max_abs;
    m.mean_abs   = sum_abs / static_cast<double>(n);
    m.rel_l2     = (nb2 > 0.0) ? std::sqrt(diff2 / nb2) : 0.0;
    return m;
}

static std::vector<uint8_t> make_synthetic_rgb(uint32_t H, uint32_t W, uint32_t seed) {
    std::vector<uint8_t> rgb(static_cast<size_t>(H) * W * 3u);
    uint64_t s = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(seed);
    for (uint32_t y = 0u; y < H; ++y) {
        for (uint32_t x = 0u; x < W; ++x) {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            const uint32_t r = static_cast<uint32_t>(((s * 0x2545F4914F6CDD1Dull) >> 56) & 0xFFu);
            const size_t idx = (static_cast<size_t>(y) * W + x) * 3u;
            rgb[idx + 0u] = static_cast<uint8_t>((y * 7u + x * 3u + r) & 0xFFu);
            rgb[idx + 1u] = static_cast<uint8_t>((y * 5u + x * 11u + (r >> 1)) & 0xFFu);
            rgb[idx + 2u] = static_cast<uint8_t>((y * 13u + x * 2u + (r >> 2)) & 0xFFu);
        }
    }
    return rgb;
}

static bool test_preprocessor_unit() {
    std::printf("[TEST 1] Preprocessor boundary, PPM decode, and padding tests...\n");
    Inkling2PreparedImage prep{};
    std::string err;

    /* 1a. Reject zero dims and oversized dims */
    uint8_t dummy[12] = {0};
    if (inkling2_prepare_image_rgb(dummy, 0u, 10u, prep, err)) {
        std::fprintf(stderr, "FAIL: accepted H=0\n");
        return false;
    }
    if (inkling2_prepare_image_rgb(dummy, 4097u, 10u, prep, err)) {
        std::fprintf(stderr, "FAIL: accepted H=4097 > default max_dim=4096\n");
        return false;
    }
    if (inkling2_prepare_image_rgb(dummy, 80u, 80u, prep, err, 4096u, 3u)) {
        std::fprintf(stderr, "FAIL: accepted 4 vision tokens > max_vision_tokens=3\n");
        return false;
    }
    if (inkling2_prepare_image_bytes(dummy, 4u, prep, err)) {
        std::fprintf(stderr, "FAIL: accepted bogus image bytes\n");
        return false;
    }

    /* 1b. Exact geometry & -1.0f pad BF16 value on 41x81 */
    std::vector<uint8_t> rgb = make_synthetic_rgb(41u, 81u, 7u);
    if (!inkling2_prepare_image_rgb(rgb.data(), 41u, 81u, prep, err)) {
        std::fprintf(stderr, "FAIL: prepare 41x81 failed: %s\n", err.c_str());
        return false;
    }
    if (prep.tile_rows != 2u || prep.tile_cols != 3u ||
        prep.grid_h != 4u || prep.grid_w != 6u ||
        prep.num_tokens != 6u || prep.num_patches != 24u ||
        prep.patches_bf16.size() != 24u * 1200u) {
        std::fprintf(stderr, "FAIL: unexpected 41x81 geometry\n");
        return false;
    }
    /* Bottom-right tile (tr=1, tc=2) -> tile_idx=5, BR patch q=3 -> patch_idx=23 is 100% padded (-1.0f -> 0xBF81) */
    const uint16_t pad_bits = prep.patches_bf16[23u * 1200u + 0u];
    const float pad_val = bf16_u16_to_f32(pad_bits);
    if (pad_bits != 0xBF81u) {
        std::fprintf(stderr, "FAIL: expected pad BF16 0xBF81 (-1.0078125), got 0x%04X (%.6f)\n",
                     pad_bits, pad_val);
        return false;
    }

    /* 1c. Verify inkling2_prepare_image_bytes (P6 PPM) == inkling2_prepare_image_rgb */
    const std::string ppm_hdr = "P6\n81 41\n255\n";
    std::vector<uint8_t> ppm(ppm_hdr.begin(), ppm_hdr.end());
    ppm.insert(ppm.end(), rgb.begin(), rgb.end());
    Inkling2PreparedImage prep_ppm{};
    if (!inkling2_prepare_image_bytes(ppm.data(), ppm.size(), prep_ppm, err)) {
        std::fprintf(stderr, "FAIL: prepare PPM bytes failed: %s\n", err.c_str());
        return false;
    }
    if (prep_ppm.content_hash != prep.content_hash || prep_ppm.patches_bf16 != prep.patches_bf16) {
        std::fprintf(stderr, "FAIL: PPM byte path does not match raw RGB path\n");
        return false;
    }
    std::printf("  PASS: boundaries, 41x81 pad=0x%04X (%.7f), PPM byte parity OK\n", pad_bits, pad_val);
    return true;
}

struct OracleCase {
    const char* name;
    uint32_t    H;
    uint32_t    W;
};

static bool run_encode_and_copy(
    Inkling2VisionEncoder* enc,
    const Inkling2PreparedImage& prep,
    std::vector<uint16_t>& out_bf16,
    Inkling2VisionDebugDump* dbg,
    cudaStream_t stream)
{
    const size_t n_elems = static_cast<size_t>(prep.num_tokens) * INK2_VIS_OUT_H;
    __nv_bfloat16* d_out = nullptr;
    if (cudaMalloc(&d_out, n_elems * sizeof(__nv_bfloat16)) != cudaSuccess) return false;

    std::string err;
    const bool ok = inkling2_vision_encode_debug(enc, prep, d_out, dbg, stream, &err);
    if (!ok) {
        std::fprintf(stderr, "Encode error: %s\n", err.c_str());
        cudaFree(d_out);
        return false;
    }
    out_bf16.resize(n_elems);
    if (cudaMemcpyAsync(out_bf16.data(), d_out, n_elems * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        cudaFree(d_out);
        return false;
    }
    cudaFree(d_out);
    return true;
}

static bool test_lru_cache(Inkling2VisionEncoder* enc, cudaStream_t stream) {
    std::printf("[TEST 3] LRU cache hit, same-geometry collision safety, and eviction...\n");
    inkling2_vision_cache_clear(enc);
    inkling2_vision_cache_configure(enc, 2u, 256ull * 1024ull * 1024ull);

    std::vector<uint8_t> rgb_a = make_synthetic_rgb(41u, 81u, 11u);
    std::vector<uint8_t> rgb_b = rgb_a;
    rgb_b[0] ^= 0x5Au; /* Single-byte difference, IDENTICAL 41x81 geometry! */
    std::vector<uint8_t> rgb_c = make_synthetic_rgb(80u, 80u, 22u);

    Inkling2PreparedImage pa{}, pb{}, pc{};
    std::string err;
    if (!inkling2_prepare_image_rgb(rgb_a.data(), 41u, 81u, pa, err) ||
        !inkling2_prepare_image_rgb(rgb_b.data(), 41u, 81u, pb, err) ||
        !inkling2_prepare_image_rgb(rgb_c.data(), 80u, 80u, pc, err)) {
        std::fprintf(stderr, "FAIL: cache test image prepare failed: %s\n", err.c_str());
        return false;
    }
    if (pa.content_hash == pb.content_hash) {
        std::fprintf(stderr, "FAIL: distinct 41x81 images produced identical content_hash!\n");
        return false;
    }

    const __nv_bfloat16* ptr_a1 = inkling2_vision_encode_cached(enc, pa, stream);
    const __nv_bfloat16* ptr_a2 = inkling2_vision_encode_cached(enc, pa, stream);
    const __nv_bfloat16* ptr_b1 = inkling2_vision_encode_cached(enc, pb, stream);
    if (!ptr_a1 || ptr_a1 != ptr_a2 || !ptr_b1 || ptr_b1 == ptr_a1) {
        std::fprintf(stderr, "FAIL: unexpected cache pointer behavior\n");
        return false;
    }
    cudaStreamSynchronize(stream);

    /* Confirm outputs of A and B differ */
    const size_t n_elems = static_cast<size_t>(pa.num_tokens) * INK2_VIS_OUT_H;
    std::vector<uint16_t> out_a(n_elems), out_b(n_elems);
    cudaMemcpy(out_a.data(), ptr_a1, n_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_b.data(), ptr_b1, n_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    const ParityMetrics diff_ab = compare_bf16(out_a, out_b);
    if (diff_ab.max_abs == 0.0) {
        std::fprintf(stderr, "FAIL: distinct images returned identical embeddings\n");
        return false;
    }

    /* Touch A so B becomes LRU, then insert C -> should evict B */
    const __nv_bfloat16* ptr_a3 = inkling2_vision_encode_cached(enc, pa, stream);
    const __nv_bfloat16* ptr_c1 = inkling2_vision_encode_cached(enc, pc, stream);
    cudaStreamSynchronize(stream);
    if (ptr_a3 != ptr_a1 || !ptr_c1) {
        std::fprintf(stderr, "FAIL: LRU touch/insert failed\n");
        return false;
    }

    uint64_t hits = 0, misses = 0, evictions = 0;
    size_t entries = 0, bytes = 0;
    inkling2_vision_cache_stats(enc, &hits, &misses, &evictions, &entries, &bytes);
    if (hits != 2u || misses != 3u || evictions != 1u || entries != 2u) {
        std::fprintf(stderr, "FAIL: unexpected cache stats hits=%llu misses=%llu evictions=%llu entries=%zu\n",
                     (unsigned long long)hits, (unsigned long long)misses,
                     (unsigned long long)evictions, entries);
        return false;
    }

    /* Restore default cache config and clear */
    inkling2_vision_cache_clear(enc);
    inkling2_vision_cache_configure(enc, 16u, 256ull * 1024ull * 1024ull);
    std::printf("  PASS: hits=%llu misses=%llu evictions=%llu (1-pixel diff max_abs=%.5f)\n",
                (unsigned long long)hits, (unsigned long long)misses,
                (unsigned long long)evictions, diff_ab.max_abs);
    return true;
}

static double bench_encode_ms(
    Inkling2VisionEncoder* enc,
    uint32_t H,
    uint32_t W,
    int warmup,
    int iters,
    cudaStream_t stream)
{
    std::vector<uint8_t> rgb = make_synthetic_rgb(H, W, H * 131u + W);
    Inkling2PreparedImage prep{};
    std::string err;
    if (!inkling2_prepare_image_rgb(rgb.data(), H, W, prep, err)) return -1.0;

    const size_t n_elems = static_cast<size_t>(prep.num_tokens) * INK2_VIS_OUT_H;
    __nv_bfloat16* d_out = nullptr;
    if (cudaMalloc(&d_out, n_elems * sizeof(__nv_bfloat16)) != cudaSuccess) return -1.0;

    for (int i = 0; i < warmup; ++i) {
        if (!inkling2_vision_encode_debug(enc, prep, d_out, nullptr, stream, &err)) {
            cudaFree(d_out);
            return -1.0;
        }
    }
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    std::vector<float> times;
    times.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0, stream);
        if (!inkling2_vision_encode_debug(enc, prep, d_out, nullptr, stream, &err)) {
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaFree(d_out);
            return -1.0;
        }
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(ms);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_out);

    std::sort(times.begin(), times.end());
    return static_cast<double>(times[times.size() / 2u]);
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    const char* env_dir = std::getenv("INKLING2_MODEL_DIR");
    std::string model_dir = (env_dir && env_dir[0] != '\0') ? std::string(env_dir)
                                                            : std::string("models/Inkling-2-Mini");
    std::string oracle_dir = "/tmp/ink2_vis_oracle";
    int bench_iters = 10;
    bool skip_bench = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--oracle-dir") == 0 && i + 1 < argc) {
            oracle_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--bench-iters") == 0 && i + 1 < argc) {
            bench_iters = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--skip-bench") == 0) {
            skip_bench = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (!test_preprocessor_unit()) return 1;

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaStreamCreate failed\n");
        return 1;
    }

    const OracleCase cases[3] = {
        {"case_41x81",    41u,   81u},
        {"case_640x640",  640u,  640u},
        {"case_1024x768", 1024u, 768u},
    };

    /* Load BF16 encoder */
    Inkling2VisionEncoder* enc_bf16 = inkling2_vision_load(model_dir.c_str(), false, stream);
    if (!enc_bf16) {
        std::fprintf(stderr, "FAIL: inkling2_vision_load (BF16) failed for %s\n", model_dir.c_str());
        cudaStreamDestroy(stream);
        return 1;
    }
    const size_t bf16_vram = inkling2_vision_vram_bytes(enc_bf16);
    std::printf("[LOAD] BF16 VisionEncoder loaded: is_fp8=%d weight_vram=%.2f MiB (%zu B)\n",
                inkling2_vision_is_fp8(enc_bf16) ? 1 : 0,
                static_cast<double>(bf16_vram) / (1024.0 * 1024.0), bf16_vram);

    /* TEST 2: HF PyTorch BF16 Oracle Parity */
    std::printf("\n[TEST 2] BF16 ViT vs HF PyTorch Oracle Parity:\n");
    std::vector<uint16_t> bf16_outputs[3];
    bool all_ok = true;

    for (int ci = 0; ci < 3; ++ci) {
        const auto& c = cases[ci];
        std::vector<uint8_t> rgb;
        std::vector<uint16_t> ref_ln, ref_b0, ref_b22, ref_out;
        const std::string pfx = oracle_dir + "/" + c.name;
        if (!read_binary_file(pfx + "_rgb.bin", rgb) ||
            !read_bf16_file(pfx + "_ln_pre_bf16.bin", ref_ln) ||
            !read_bf16_file(pfx + "_block0_bf16.bin", ref_b0) ||
            !read_bf16_file(pfx + "_block22_bf16.bin", ref_b22) ||
            !read_bf16_file(pfx + "_out_bf16.bin", ref_out)) {
            std::fprintf(stderr, "FAIL: could not read oracle files for %s in %s\n",
                         c.name, oracle_dir.c_str());
            all_ok = false;
            break;
        }
        Inkling2PreparedImage prep{};
        std::string err;
        if (!inkling2_prepare_image_rgb(rgb.data(), c.H, c.W, prep, err)) {
            std::fprintf(stderr, "FAIL: prepare %s: %s\n", c.name, err.c_str());
            all_ok = false;
            break;
        }

        Inkling2VisionDebugDump dbg{};
        dbg.capture_ln_pre  = true;
        dbg.capture_block0  = true;
        dbg.capture_block22 = true;

        if (!run_encode_and_copy(enc_bf16, prep, bf16_outputs[ci], &dbg, stream)) {
            all_ok = false;
            break;
        }

        const ParityMetrics m_ln  = compare_bf16(dbg.ln_pre_bf16,  ref_ln);
        const ParityMetrics m_b0  = compare_bf16(dbg.block0_bf16,  ref_b0);
        const ParityMetrics m_b22 = compare_bf16(dbg.block22_bf16, ref_b22);
        const ParityMetrics m_out = compare_bf16(bf16_outputs[ci], ref_out);

        std::printf("  %-13s (%4ux%-4u, N_vis=%3u, S=%4u):\n",
                    c.name, c.H, c.W, prep.num_tokens, prep.num_patches + 1u);
        std::printf("    ln_pre  : cos=%.7f  max_abs=%.6f  mean_abs=%.6f  rel_l2=%.6f\n",
                    m_ln.cosine_sim, m_ln.max_abs, m_ln.mean_abs, m_ln.rel_l2);
        std::printf("    block0  : cos=%.7f  max_abs=%.6f  mean_abs=%.6f  rel_l2=%.6f\n",
                    m_b0.cosine_sim, m_b0.max_abs, m_b0.mean_abs, m_b0.rel_l2);
        std::printf("    block22 : cos=%.7f  max_abs=%.6f  mean_abs=%.6f  rel_l2=%.6f\n",
                    m_b22.cosine_sim, m_b22.max_abs, m_b22.mean_abs, m_b22.rel_l2);
        const bool bf16_pass = (m_ln.cosine_sim >= 0.99999) &&
                               (m_b0.cosine_sim >= 0.99999) &&
                               (m_out.cosine_sim >= 0.9997);
        std::printf("    proj_out: cos=%.7f  max_abs=%.6f  mean_abs=%.6f  rel_l2=%.6f  [%s]\n",
                    m_out.cosine_sim, m_out.max_abs, m_out.mean_abs, m_out.rel_l2,
                    bf16_pass ? "PASS" : "FAIL");
        if (!bf16_pass) all_ok = false;
    }

    /* TEST 3: LRU Cache */
    std::printf("\n");
    if (!test_lru_cache(enc_bf16, stream)) all_ok = false;

    /* TEST 4: Opt-in FP8 Mode Parity & VRAM Savings */
    std::printf("\n[TEST 4] Opt-in FP8 (--vision-fp8) ViT Parity & VRAM Savings:\n");
    Inkling2VisionEncoder* enc_fp8 = inkling2_vision_load(model_dir.c_str(), true, stream);
    if (!enc_fp8) {
        std::fprintf(stderr, "FAIL: inkling2_vision_load (FP8) failed\n");
        inkling2_vision_free(enc_bf16);
        cudaStreamDestroy(stream);
        return 1;
    }
    const size_t fp8_vram = inkling2_vision_vram_bytes(enc_fp8);
    const double saved_mib = static_cast<double>(bf16_vram - fp8_vram) / (1024.0 * 1024.0);
    std::printf("  FP8 VisionEncoder loaded: is_fp8=%d weight_vram=%.2f MiB (saved %.2f MiB vs BF16)\n",
                inkling2_vision_is_fp8(enc_fp8) ? 1 : 0,
                static_cast<double>(fp8_vram) / (1024.0 * 1024.0), saved_mib);

    for (int ci = 0; ci < 3; ++ci) {
        const auto& c = cases[ci];
        std::vector<uint8_t> rgb;
        std::vector<uint16_t> ref_out;
        const std::string pfx = oracle_dir + "/" + c.name;
        if (!read_binary_file(pfx + "_rgb.bin", rgb) ||
            !read_bf16_file(pfx + "_out_bf16.bin", ref_out)) {
            all_ok = false;
            break;
        }
        Inkling2PreparedImage prep{};
        std::string err;
        if (!inkling2_prepare_image_rgb(rgb.data(), c.H, c.W, prep, err)) {
            all_ok = false;
            break;
        }

        /* Exercise cached encode path in FP8 mode too */
        const __nv_bfloat16* d_cached = inkling2_vision_encode_cached(enc_fp8, prep, stream);
        if (!d_cached) {
            std::fprintf(stderr, "FAIL: FP8 cached encode failed for %s\n", c.name);
            all_ok = false;
            break;
        }
        const size_t n_elems = static_cast<size_t>(prep.num_tokens) * INK2_VIS_OUT_H;
        std::vector<uint16_t> fp8_out(n_elems);
        cudaMemcpyAsync(fp8_out.data(), d_cached, n_elems * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        const ParityMetrics m_hf   = compare_bf16(fp8_out, ref_out);
        const ParityMetrics m_bf16 = compare_bf16(fp8_out, bf16_outputs[ci]);
        std::printf("  %-13s vs HF  : cos=%.7f  max_abs=%.6f  mean_abs=%.6f  rel_l2=%.6f  [%s]\n",
                    c.name, m_hf.cosine_sim, m_hf.max_abs, m_hf.mean_abs, m_hf.rel_l2,
                    (m_hf.cosine_sim >= 0.995) ? "PASS" : "FAIL");
        std::printf("  %-13s vs BF16: cos=%.7f  max_abs=%.6f  mean_abs=%.6f  rel_l2=%.6f\n",
                    c.name, m_bf16.cosine_sim, m_bf16.max_abs, m_bf16.mean_abs, m_bf16.rel_l2);
        if (m_hf.cosine_sim < 0.995 || m_bf16.cosine_sim < 0.995) all_ok = false;
    }

    /* TEST 5: GB10 Encode Latency Benchmarks (BF16 vs FP8) */
    if (!skip_bench) {
        std::printf("\n[TEST 5] GB10 Encode Latency Benchmark (median over %d iters):\n", bench_iters);
        const OracleCase bench_cases[4] = {
            {"41x81",     41u,   81u},
            {"640x640",   640u,  640u},
            {"1024x768",  1024u, 768u},
            {"1600x1200", 1600u, 1200u},
        };
        std::printf("  %-10s | %5s | %5s | %10s | %10s | %8s\n",
                    "Geometry", "N_vis", "S", "BF16 (ms)", "FP8 (ms)", "Speedup");
        std::printf("  -----------+-------+-------+------------+------------+---------\n");
        for (const auto& bc : bench_cases) {
            const uint32_t R = (bc.H + 39u) / 40u;
            const uint32_t C = (bc.W + 39u) / 40u;
            const uint32_t n_vis = R * C;
            const uint32_t S = 4u * n_vis + 1u;
            const double t_bf16 = bench_encode_ms(enc_bf16, bc.H, bc.W, 2, bench_iters, stream);
            const double t_fp8  = bench_encode_ms(enc_fp8,  bc.H, bc.W, 2, bench_iters, stream);
            if (t_bf16 <= 0.0 || t_fp8 <= 0.0) {
                std::fprintf(stderr, "FAIL: benchmark failed for %s\n", bc.name);
                all_ok = false;
                break;
            }
            std::printf("  %-10s | %5u | %5u | %10.3f | %10.3f | %7.2fx\n",
                        bc.name, n_vis, S, t_bf16, t_fp8, t_bf16 / t_fp8);
        }
    }

    inkling2_vision_free(enc_fp8);
    inkling2_vision_free(enc_bf16);
    cudaStreamDestroy(stream);

    std::printf("\n[SUMMARY] %s\n", all_ok ? "ALL TESTS PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
