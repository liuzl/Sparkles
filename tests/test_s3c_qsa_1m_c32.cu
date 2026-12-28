/*
 * Stage 3C Track 3C-B Standalone Correctness & Microbench Harness:
 *   AXIS 1: QSA 256K / 512K / 1M (1,048,576 tokens, 65,536 pages, 262,144 blocks)
 *           paged KV correctness (RoPE, NVFP4 KV, FP8 block_key, decode/batch/verify/tiled
 *           indexer, MQ2-P2T v2, decode/batch/verify attention) & latency sweeps.
 *   AXIS 2: Tiny-Ring d_ik_cache (ring=64, mask=63) + shared prefill scratch (ring=16384)
 *           100% bit-exact block_key & block_key_scale parity proof (host & ctrl helpers).
 *   AXIS 3: MOETRL1 C16 / C32 (T = 1, 8, 16, 24, 32, 48, 64, 96, 128) Zipf correctness
 *           and stage-by-stage microbench (including prefill crossover check).
 *
 * Flags:
 *   --quick   Run full correctness (including 1M paged QSA, tiny-ring, T=32/64/128 MOETRL1)
 *             with minimal iterations for fast compute-sanitizer memcheck/racecheck/synccheck.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "kernels_qsa.h"
#include "kernels_moe_trellis.h"

namespace qwen4 {
void qsa_idx_set_v2_override(int mode);
}

using namespace qwen4;

#define CUDA_CHECK(call) do {                                                     \
    cudaError_t err__ = (call);                                                   \
    if (err__ != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error %s at %s:%d\n",                               \
                cudaGetErrorString(err__), __FILE__, __LINE__);                   \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

struct GpuTimer {
    cudaEvent_t a{}, b{};
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
    }
    ~GpuTimer() {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    void start(cudaStream_t s) { CUDA_CHECK(cudaEventRecord(a, s)); }
    float stop_ms(cudaStream_t s) {
        CUDA_CHECK(cudaEventRecord(b, s));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

/* Helper kernels to initialize synthetic 1M paged pools quickly on GPU (no 10s CPU fill!) */
__global__ void init_1m_pool_kernel(
    uint8_t* kc, uint8_t* vc,
    float* k_scale, float* v_scale,
    uint8_t* k_bscale, uint8_t* v_bscale,
    uint8_t* block_key, float* block_key_scale,
    uint32_t n_tokens, uint32_t Hkv, uint32_t n_blocks)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    const uint64_t total_slots = (uint64_t)n_tokens * Hkv;
    for (uint64_t sl = tid; sl < total_slots; sl += stride) {
        uint32_t h = (uint32_t)(sl * 2654435761ull);
        h ^= h >> 16;
        k_scale[sl] = 0.002f + (float)(h & 255u) * (0.004f / 255.0f);
        v_scale[sl] = 0.002f + (float)((h >> 8) & 255u) * (0.004f / 255.0f);
        uint4 bs;
        bs.x = 0x38383838u; /* UE4M3 1.0 */
        bs.y = 0x3C3C3C3Cu;
        bs.z = 0x34343434u;
        bs.w = 0x38383838u;
        reinterpret_cast<uint4*>(k_bscale + sl * 16ull)[0] = bs;
        reinterpret_cast<uint4*>(v_bscale + sl * 16ull)[0] = bs;
        uint4* kp = reinterpret_cast<uint4*>(kc + sl * 128ull);
        uint4* vp = reinterpret_cast<uint4*>(vc + sl * 128ull);
        uint32_t w0 = 0x12345678u ^ h;
        uint32_t w1 = 0x9ABCDEF0u ^ (h * 0x45d9f3bu);
        uint4 kv = make_uint4(w0, w1, w0 ^ 0x11111111u, w1 ^ 0x22222222u);
        uint4 vv = make_uint4(w1, w0, w1 ^ 0x33333333u, w0 ^ 0x44444444u);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            kp[c] = kv;
            vp[c] = vv;
        }
    }

    for (uint32_t b = tid; b < n_blocks; b += stride) {
        uint32_t h = (b + 1u) * 2654435761u;
        h ^= h >> 16;
        /* Make realistic skewed scores: a few hot blocks + sink + recency get larger scales */
        float sc = 0.01f + (float)(h & 1023u) * (0.02f / 1023.0f);
        if ((b & 511u) == 17u) sc *= 4.0f;
        block_key_scale[b] = sc;
        uint4* bp = reinterpret_cast<uint4*>(block_key + (uint64_t)b * 128ull);
        /* Valid non-NaN E4M3 bytes (values in [0x00..0x3F] and [0x80..0xBF], small finite!) */
        uint32_t v0 = ((h & 0x3F3F3F3Fu) | ((h & 0x01010101u) << 7));
        uint32_t v1 = (((h * 1664525u + 1013904223u) & 0x3F3F3F3Fu) | (((h >> 1) & 0x01010101u) << 7));
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t t0 = v0 ^ ((uint32_t)c * 0x04020105u);
            uint32_t t1 = v1 ^ ((uint32_t)c * 0x01030507u);
            t0 &= 0xBFBFBFBFu;
            t1 &= 0xBFBFBFBFu;
            bp[c] = make_uint4(t0, t1, t0 ^ 0x08080808u, t1 ^ 0x04040404u);
        }
    }
}

__global__ void fill_f32_det_kernel(float* dst, uint64_t n, uint32_t seed, float scale) {
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n; i += stride) {
        uint32_t h = (uint32_t)((i + 1ull) * 2654435761ull) ^ seed;
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        float u = (float)(h & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f;
        dst[i] = u * scale;
    }
}

__global__ void fill_f16_det_kernel(__half* dst, uint64_t n, uint32_t seed, float scale) {
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n; i += stride) {
        uint32_t h = (uint32_t)((i + 1ull) * 2654435761ull) ^ seed;
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        float u = (float)(h & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f;
        dst[i] = __float2half_rn(u * scale);
    }
}

__global__ void fill_bf16_det_kernel(__nv_bfloat16* dst, uint64_t n, uint32_t seed, float scale) {
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n; i += stride) {
        uint32_t h = (uint32_t)((i + 1ull) * 2654435761ull) ^ seed;
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        float u = (float)(h & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f;
        dst[i] = __float2bfloat16_rn(u * scale);
    }
}

__global__ void fill_u32_det_kernel(uint32_t* dst, uint64_t n, uint32_t seed) {
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n; i += stride) {
        uint32_t h = (uint32_t)((i + 1ull) * 2654435761ull) ^ seed;
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        dst[i] = h;
    }
}

/* ============================================================================
 * AXIS 2: Tiny-Ring d_ik_cache Bit-Exact Parity Proof
 * ============================================================================ */
static bool test_axis2_tiny_ring_parity(cudaStream_t stream) {
    printf("\n=== AXIS 2: Tiny-Ring d_ik_cache Bit-Exact Parity Proof ===\n");
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u, ratio = 4u;
    constexpr float eps = 1e-6f;
    const RopeArgs rp = make_rope_args(64u, 10000000.0f);

    constexpr uint32_t FULL_RING = 16384u;
    constexpr uint32_t FULL_MASK = FULL_RING - 1u;
    constexpr uint32_t TINY_RING = 64u;
    constexpr uint32_t TINY_MASK = TINY_RING - 1u;
    constexpr uint32_t MAX_TOK   = 4608u;
    constexpr uint32_t MAX_BLK   = MAX_TOK / ratio;
    constexpr uint32_t MAX_PAGES = MAX_TOK / KV_PAGE_TOKENS;

    /* Permuted page table for both ref and staged */
    std::vector<int32_t> h_pt(MAX_PAGES);
    for (uint32_t p = 0; p < MAX_PAGES; ++p) {
        h_pt[p] = (int32_t)((p * 173u + 29u) % MAX_PAGES);
    }
    int32_t* d_pt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pt, MAX_PAGES * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_pt, h_pt.data(), MAX_PAGES * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    /* Inputs */
    float *d_qg = nullptr, *d_kp = nullptr, *d_vp = nullptr, *d_iqk = nullptr;
    float *d_q = nullptr, *d_gate = nullptr, *d_iqn = nullptr;
    float *d_gq = nullptr, *d_gk = nullptr, *d_giq = nullptr, *d_gik = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qg,   (uint64_t)MAX_TOK * H * 2u * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kp,   (uint64_t)MAX_TOK * Hkv * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vp,   (uint64_t)MAX_TOK * Hkv * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iqk,  (uint64_t)MAX_TOK * (Hi + 1u) * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q,    (uint64_t)MAX_TOK * H * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate, (uint64_t)MAX_TOK * H * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iqn,  (uint64_t)MAX_TOK * Hi * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gq,   D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gk,   D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_giq,  Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gik,  Di * sizeof(float)));

    fill_f32_det_kernel<<<256, 256, 0, stream>>>(d_qg,  (uint64_t)MAX_TOK * H * 2u * D, 0x1111u, 0.5f);
    fill_f32_det_kernel<<<256, 256, 0, stream>>>(d_kp,  (uint64_t)MAX_TOK * Hkv * D, 0x2222u, 0.5f);
    fill_f32_det_kernel<<<256, 256, 0, stream>>>(d_vp,  (uint64_t)MAX_TOK * Hkv * D, 0x3333u, 0.5f);
    fill_f32_det_kernel<<<256, 256, 0, stream>>>(d_iqk, (uint64_t)MAX_TOK * (Hi + 1u) * Di, 0x4444u, 0.5f);
    fill_f32_det_kernel<<<16, 256, 0, stream>>>(d_gq, D, 0x5555u, 1.0f);
    fill_f32_det_kernel<<<16, 256, 0, stream>>>(d_gk, D, 0x6666u, 1.0f);
    fill_f32_det_kernel<<<16, 256, 0, stream>>>(d_giq, Di, 0x7777u, 1.0f);
    fill_f32_det_kernel<<<16, 256, 0, stream>>>(d_gik, Di, 0x8888u, 1.0f);

    /* KV + block_key buffers for Ref vs Staged */
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
    float *d_ks = nullptr, *d_vs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kc,  (uint64_t)MAX_TOK * Hkv * 128ull));
    CUDA_CHECK(cudaMalloc(&d_vc,  (uint64_t)MAX_TOK * Hkv * 128ull));
    CUDA_CHECK(cudaMalloc(&d_ks,  (uint64_t)MAX_TOK * Hkv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vs,  (uint64_t)MAX_TOK * Hkv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kbs, (uint64_t)MAX_TOK * Hkv * 16ull));
    CUDA_CHECK(cudaMalloc(&d_vbs, (uint64_t)MAX_TOK * Hkv * 16ull));

    float *d_ik_ref = nullptr, *d_ik_tiny = nullptr, *d_ik_scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ik_ref,     (uint64_t)FULL_RING * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ik_tiny,    (uint64_t)TINY_RING * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ik_scratch, (uint64_t)FULL_RING * Di * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_ik_ref,     0, (uint64_t)FULL_RING * Di * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_ik_tiny,    0, (uint64_t)TINY_RING * Di * sizeof(float), stream));
    /* Poison scratch with NaN pattern to prove zero stale reads! */
    CUDA_CHECK(cudaMemsetAsync(d_ik_scratch, 0x7F, (uint64_t)FULL_RING * Di * sizeof(float), stream));

    uint8_t *d_bk_ref = nullptr, *d_bk_stg = nullptr;
    float *d_bks_ref = nullptr, *d_bks_stg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bk_ref,  (uint64_t)MAX_BLK * Di));
    CUDA_CHECK(cudaMalloc(&d_bk_stg,  (uint64_t)MAX_BLK * Di));
    CUDA_CHECK(cudaMalloc(&d_bks_ref, (uint64_t)MAX_BLK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bks_stg, (uint64_t)MAX_BLK * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_bk_ref,  0, (uint64_t)MAX_BLK * Di, stream));
    CUDA_CHECK(cudaMemsetAsync(d_bk_stg,  0, (uint64_t)MAX_BLK * Di, stream));
    CUDA_CHECK(cudaMemsetAsync(d_bks_ref, 0, (uint64_t)MAX_BLK * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_bks_stg, 0, (uint64_t)MAX_BLK * sizeof(float), stream));

    DecodeControl* d_ctrl = nullptr;
    uint32_t* d_valid_T = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ctrl, sizeof(DecodeControl)));
    CUDA_CHECK(cudaMalloc(&d_valid_T, sizeof(uint32_t)));

    /* Mixed sequence covering:
     * - unaligned prefill chunks (T=5, T=2 staying inside 1 block, T=17, T=4093, T=13)
     * - decode T=1 directly on tiny ring
     * - ctrl-driven verify T=3, T=4 directly on tiny ring
     * - ctrl-driven staged prefill T=61 using _ctrl copy helpers */
    struct Step { uint32_t T; int kind; /* 0=prefill_host, 1=decode_ctrl_tiny, 2=verify_ctrl_tiny, 3=prefill_ctrl_staged */ };
    const Step steps[] = {
        {5u,    0}, /* pos 0 -> 5 (rem_pre=0, rem_post=1) */
        {2u,    0}, /* pos 5 -> 7 (rem_pre=1, rem_post=3, zero blocks completed!) */
        {17u,   0}, /* pos 7 -> 24 (rem_pre=3, rem_post=0) */
        {1u,    1}, /* decode pos 24 -> 25 */
        {1u,    1}, /* decode pos 25 -> 26 */
        {3u,    2}, /* verify ctrl_batch pos 26 -> 29 (completes blk 6, leaves rem=1) */
        {4093u, 0}, /* huge chunked prefill pos 29 -> 4122 (rem_pre=1, rem_post=2, > tiny ring!) */
        {4u,    2}, /* verify ctrl_batch pos 4122 -> 4126 */
        {61u,   3}, /* ctrl-driven staged prefill pos 4126 -> 4187 (tests _ctrl helpers!) */
        {1u,    1}, /* decode pos 4187 -> 4188 (completes blk 1046!) */
        {13u,   0}, /* prefill pos 4188 -> 4201 */
        {3u,    2}, /* verify pos 4201 -> 4204 (completes blk 1050!) */
    };

    uint32_t pos = 0u;
    for (const auto& st : steps) {
        const float* qg_p  = d_qg  + (uint64_t)pos * H * 2u * D;
        const float* kp_p  = d_kp  + (uint64_t)pos * Hkv * D;
        const float* vp_p  = d_vp  + (uint64_t)pos * Hkv * D;
        const float* iqk_p = d_iqk + (uint64_t)pos * (Hi + 1u) * Di;

        DecodeControl hc{};
        hc.pos = pos;
        hc.rope_delta = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_ctrl, &hc, sizeof(hc), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_valid_T, &st.T, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

        /* 1. Reference (monolithic ring=16384) */
        const DecodeControl* c_ptr = (st.kind == 0) ? nullptr : d_ctrl;
        const uint32_t* vt_ptr = (st.kind == 2 || st.kind == 3) ? d_valid_T : nullptr;
        launch_qsa_attn_prep(
            false, d_q, d_gate, d_kc, d_vc, d_ks, d_vs, d_iqn, d_ik_ref,
            qg_p, kp_p, vp_p, iqk_p, d_gq, d_gk, d_giq,
            H, Hkv, D, Hi, Di, pos, st.T, c_ptr, eps, rp, FULL_MASK, vt_ptr, stream, d_pt,
            true, d_kbs, d_vbs);
        launch_qsa_block_key(
            true, d_bk_ref, d_bks_ref, d_ik_ref, d_gik,
            pos, st.T, c_ptr, ratio, Di, eps, rp, FULL_MASK, vt_ptr, stream, d_pt);

        /* 2. Staged Tiny-Ring (ring=64) + Shared Prefill Scratch (ring=16384) */
        if (st.kind == 0) {
            /* Poison scratch every prefill to simulate another session clobbering shared scratch! */
            CUDA_CHECK(cudaMemsetAsync(d_ik_scratch, 0x7F, (uint64_t)FULL_RING * Di * sizeof(float), stream));
            launch_qsa_ik_copy_tail_to_scratch(
                d_ik_scratch, FULL_MASK, d_ik_tiny, TINY_MASK, pos, ratio, Di, stream);
            launch_qsa_attn_prep(
                false, d_q, d_gate, d_kc, d_vc, d_ks, d_vs, d_iqn, d_ik_scratch,
                qg_p, kp_p, vp_p, iqk_p, d_gq, d_gk, d_giq,
                H, Hkv, D, Hi, Di, pos, st.T, nullptr, eps, rp, FULL_MASK, nullptr, stream, d_pt,
                true, d_kbs, d_vbs);
            launch_qsa_block_key(
                true, d_bk_stg, d_bks_stg, d_ik_scratch, d_gik,
                pos, st.T, nullptr, ratio, Di, eps, rp, FULL_MASK, nullptr, stream, d_pt);
            launch_qsa_ik_copy_tail_from_scratch(
                d_ik_tiny, TINY_MASK, d_ik_scratch, FULL_MASK, pos + st.T, ratio, Di, stream);
        } else if (st.kind == 3) {
            CUDA_CHECK(cudaMemsetAsync(d_ik_scratch, 0x7F, (uint64_t)FULL_RING * Di * sizeof(float), stream));
            launch_qsa_ik_copy_tail_to_scratch_ctrl(
                d_ik_scratch, FULL_MASK, d_ik_tiny, TINY_MASK, d_ctrl, ratio, Di, stream);
            launch_qsa_attn_prep(
                false, d_q, d_gate, d_kc, d_vc, d_ks, d_vs, d_iqn, d_ik_scratch,
                qg_p, kp_p, vp_p, iqk_p, d_gq, d_gk, d_giq,
                H, Hkv, D, Hi, Di, pos, st.T, d_ctrl, eps, rp, FULL_MASK, d_valid_T, stream, d_pt,
                true, d_kbs, d_vbs);
            launch_qsa_block_key(
                true, d_bk_stg, d_bks_stg, d_ik_scratch, d_gik,
                pos, st.T, d_ctrl, ratio, Di, eps, rp, FULL_MASK, d_valid_T, stream, d_pt);
            launch_qsa_ik_copy_tail_from_scratch_ctrl(
                d_ik_tiny, TINY_MASK, d_ik_scratch, FULL_MASK, d_ctrl, st.T, d_valid_T, ratio, Di, stream);
        } else {
            /* Decode / verify directly in tiny ring (mask = 63)! */
            launch_qsa_attn_prep(
                false, d_q, d_gate, d_kc, d_vc, d_ks, d_vs, d_iqn, d_ik_tiny,
                qg_p, kp_p, vp_p, iqk_p, d_gq, d_gk, d_giq,
                H, Hkv, D, Hi, Di, pos, st.T, d_ctrl, eps, rp, TINY_MASK, vt_ptr, stream, d_pt,
                true, d_kbs, d_vbs);
            launch_qsa_block_key(
                true, d_bk_stg, d_bks_stg, d_ik_tiny, d_gik,
                pos, st.T, d_ctrl, ratio, Di, eps, rp, TINY_MASK, vt_ptr, stream, d_pt);
        }
        pos += st.T;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> h_bk_ref((uint64_t)MAX_BLK * Di), h_bk_stg((uint64_t)MAX_BLK * Di);
    std::vector<float>   h_bks_ref(MAX_BLK), h_bks_stg(MAX_BLK);
    CUDA_CHECK(cudaMemcpy(h_bk_ref.data(),  d_bk_ref,  h_bk_ref.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bk_stg.data(),  d_bk_stg,  h_bk_stg.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bks_ref.data(), d_bks_ref, MAX_BLK * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bks_stg.data(), d_bks_stg, MAX_BLK * sizeof(float), cudaMemcpyDeviceToHost));

    uint64_t bk_diff = 0, bks_diff = 0;
    for (size_t i = 0; i < h_bk_ref.size(); ++i) if (h_bk_ref[i] != h_bk_stg[i]) ++bk_diff;
    for (size_t i = 0; i < h_bks_ref.size(); ++i) {
        if (memcmp(&h_bks_ref[i], &h_bks_stg[i], sizeof(float)) != 0) ++bks_diff;
    }

    /* Also test high-offset 1M staging: pos0 = 1,048,501 (rem=1), T=73 -> pos_end = 1,048,574 (rem=2) */
    const uint32_t hi_pos0 = 1048501u;
    const uint32_t hi_T = 73u;
    /* Seed the 1 prior tail token at logical pos = 1,048,500 into both rings */
    fill_f32_det_kernel<<<4, 32, 0, stream>>>(d_ik_ref + (uint64_t)(1048500u & FULL_MASK) * Di, Di, 0xCAFEu, 0.5f);
    CUDA_CHECK(cudaMemcpyAsync(
        d_ik_tiny + (uint64_t)(1048500u & TINY_MASK) * Di,
        d_ik_ref  + (uint64_t)(1048500u & FULL_MASK) * Di,
        Di * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(d_ik_scratch, 0x7F, (uint64_t)FULL_RING * Di * sizeof(float), stream));

    /* Use tiny 1M-mapped page table (just for indices 1048500..1048575 -> map to physical pages 0..4!) */
    int32_t* d_pt_1m = nullptr;
    const uint32_t n_pages_1m = 65536u;
    std::vector<int32_t> h_pt_1m(n_pages_1m, 0);
    for (uint32_t p = 65530u; p < 65536u; ++p) h_pt_1m[p] = (int32_t)(p - 65530u);
    CUDA_CHECK(cudaMalloc(&d_pt_1m, n_pages_1m * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_pt_1m, h_pt_1m.data(), n_pages_1m * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(d_bk_ref,  0, 32u * Di, stream));
    CUDA_CHECK(cudaMemsetAsync(d_bk_stg,  0, 32u * Di, stream));
    CUDA_CHECK(cudaMemsetAsync(d_bks_ref, 0, 32u * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_bks_stg, 0, 32u * sizeof(float), stream));

    launch_qsa_attn_prep(
        false, d_q, d_gate, d_kc, d_vc, d_ks, d_vs, d_iqn, d_ik_ref,
        d_qg, d_kp, d_vp, d_iqk, d_gq, d_gk, d_giq,
        H, Hkv, D, Hi, Di, hi_pos0, hi_T, nullptr, eps, rp, FULL_MASK, nullptr, stream, d_pt_1m,
        true, d_kbs, d_vbs);
    launch_qsa_block_key(
        true, d_bk_ref, d_bks_ref, d_ik_ref, d_gik,
        hi_pos0, hi_T, nullptr, ratio, Di, eps, rp, FULL_MASK, nullptr, stream, d_pt_1m);

    launch_qsa_ik_copy_tail_to_scratch(
        d_ik_scratch, FULL_MASK, d_ik_tiny, TINY_MASK, hi_pos0, ratio, Di, stream);
    launch_qsa_attn_prep(
        false, d_q, d_gate, d_kc, d_vc, d_ks, d_vs, d_iqn, d_ik_scratch,
        d_qg, d_kp, d_vp, d_iqk, d_gq, d_gk, d_giq,
        H, Hkv, D, Hi, Di, hi_pos0, hi_T, nullptr, eps, rp, FULL_MASK, nullptr, stream, d_pt_1m,
        true, d_kbs, d_vbs);
    launch_qsa_block_key(
        true, d_bk_stg, d_bks_stg, d_ik_scratch, d_gik,
        hi_pos0, hi_T, nullptr, ratio, Di, eps, rp, FULL_MASK, nullptr, stream, d_pt_1m);
    launch_qsa_ik_copy_tail_from_scratch(
        d_ik_tiny, TINY_MASK, d_ik_scratch, FULL_MASK, hi_pos0 + hi_T, ratio, Di, stream);
    /* Complete final block 262,143 via 2 decode steps in tiny ring! */
    for (uint32_t s = 0; s < 2u; ++s) {
        DecodeControl hc{};
        hc.pos = hi_pos0 + hi_T + s;
        CUDA_CHECK(cudaMemcpyAsync(d_ctrl, &hc, sizeof(hc), cudaMemcpyHostToDevice, stream));
        launch_qsa_attn_prep(
            false, d_q, d_gate, d_kc, d_vc, d_ks, d_vs, d_iqn, d_ik_ref,
            d_qg, d_kp, d_vp, d_iqk, d_gq, d_gk, d_giq,
            H, Hkv, D, Hi, Di, hc.pos, 1u, d_ctrl, eps, rp, FULL_MASK, nullptr, stream, d_pt_1m,
            true, d_kbs, d_vbs);
        launch_qsa_block_key(
            true, d_bk_ref, d_bks_ref, d_ik_ref, d_gik,
            hc.pos, 1u, d_ctrl, ratio, Di, eps, rp, FULL_MASK, nullptr, stream, d_pt_1m);
        launch_qsa_attn_prep(
            false, d_q, d_gate, d_kc, d_vc, d_ks, d_vs, d_iqn, d_ik_tiny,
            d_qg, d_kp, d_vp, d_iqk, d_gq, d_gk, d_giq,
            H, Hkv, D, Hi, Di, hc.pos, 1u, d_ctrl, eps, rp, TINY_MASK, nullptr, stream, d_pt_1m,
            true, d_kbs, d_vbs);
        launch_qsa_block_key(
            true, d_bk_stg, d_bks_stg, d_ik_tiny, d_gik,
            hc.pos, 1u, d_ctrl, ratio, Di, eps, rp, TINY_MASK, nullptr, stream, d_pt_1m);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> h_bk_hi_ref(24u * Di), h_bk_hi_stg(24u * Di);
    std::vector<float>   h_bks_hi_ref(24u), h_bks_hi_stg(24u);
    CUDA_CHECK(cudaMemcpy(h_bk_hi_ref.data(),  d_bk_ref,  24u * Di, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bk_hi_stg.data(),  d_bk_stg,  24u * Di, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bks_hi_ref.data(), d_bks_ref, 24u * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bks_hi_stg.data(), d_bks_stg, 24u * sizeof(float), cudaMemcpyDeviceToHost));
    uint64_t hi_diff = 0;
    for (size_t i = 0; i < h_bk_hi_ref.size(); ++i) if (h_bk_hi_ref[i] != h_bk_hi_stg[i]) ++hi_diff;
    for (size_t i = 0; i < h_bks_hi_ref.size(); ++i) {
        if (memcmp(&h_bks_hi_ref[i], &h_bks_hi_stg[i], sizeof(float)) != 0) ++hi_diff;
    }

    printf("  Mixed sequence (0..%u, 12 steps incl. 4093-tok prefill + decode + verify + _ctrl): bk_diff=%llu bks_diff=%llu\n",
           pos, (unsigned long long)bk_diff, (unsigned long long)bks_diff);
    printf("  1M-offset sequence (1048500..1048575, prefill + 2 decode completions): diff=%llu\n",
           (unsigned long long)hi_diff);

    cudaFree(d_pt_1m); cudaFree(d_pt);
    cudaFree(d_qg); cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_iqk);
    cudaFree(d_q); cudaFree(d_gate); cudaFree(d_iqn);
    cudaFree(d_gq); cudaFree(d_gk); cudaFree(d_giq); cudaFree(d_gik);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_kbs); cudaFree(d_vbs);
    cudaFree(d_ik_ref); cudaFree(d_ik_tiny); cudaFree(d_ik_scratch);
    cudaFree(d_bk_ref); cudaFree(d_bk_stg); cudaFree(d_bks_ref); cudaFree(d_bks_stg);
    cudaFree(d_ctrl); cudaFree(d_valid_T);

    const bool ok = (bk_diff == 0 && bks_diff == 0 && hi_diff == 0);
    printf("  AXIS 2 STATUS: %s\n", ok ? "PASS (100% BIT-EXACT)" : "FAIL");
    return ok;
}

/* ============================================================================
 * AXIS 1: QSA 256K / 512K / 1M (65,536 pages, 262,144 blocks) Audit & Bench
 * ============================================================================ */
static bool test_axis1_qsa_1m(cudaStream_t stream, bool quick) {
    printf("\n=== AXIS 1: QSA 256K / 512K / 1M Full Paged Audit & Microbench ===\n");
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u, ratio = 4u, k_blocks = 512u;
    constexpr uint32_t CTX_1M    = 1048576u;
    constexpr uint32_t PAGES_1M  = CTX_1M / KV_PAGE_TOKENS; /* 65,536 */
    constexpr uint32_t BLKS_1M   = CTX_1M / ratio;          /* 262,144 */
    constexpr uint32_t MAX_B     = 32u;
    constexpr uint32_t T_PREFILL = 4096u;
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const RopeArgs rp = make_rope_args(64u, 10000000.0f);

    /* Allocate 1M single-layer NVFP4 KV + FP8 block_key pool (~625 MiB) */
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr, *d_bk = nullptr;
    float *d_ks = nullptr, *d_vs = nullptr, *d_bks = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kc,  (uint64_t)CTX_1M * Hkv * 128ull));
    CUDA_CHECK(cudaMalloc(&d_vc,  (uint64_t)CTX_1M * Hkv * 128ull));
    CUDA_CHECK(cudaMalloc(&d_ks,  (uint64_t)CTX_1M * Hkv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vs,  (uint64_t)CTX_1M * Hkv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kbs, (uint64_t)CTX_1M * Hkv * 16ull));
    CUDA_CHECK(cudaMalloc(&d_vbs, (uint64_t)CTX_1M * Hkv * 16ull));
    CUDA_CHECK(cudaMalloc(&d_bk,  (uint64_t)BLKS_1M * Di));
    CUDA_CHECK(cudaMalloc(&d_bks, (uint64_t)BLKS_1M * sizeof(float)));

    init_1m_pool_kernel<<<256, 256, 0, stream>>>(
        d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs, d_bk, d_bks, CTX_1M, Hkv, BLKS_1M);

    /* Shuffled 65,536-page table (replicated for 32 sessions sharing the 1M pool for C32 tests) */
    std::vector<int32_t> h_pt(PAGES_1M);
    for (uint32_t p = 0; p < PAGES_1M; ++p) {
        h_pt[p] = (int32_t)((p * 43691u + 1337u) & (PAGES_1M - 1u));
    }
    int32_t* d_pts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pts, (uint64_t)MAX_B * PAGES_1M * sizeof(int32_t)));
    for (uint32_t s = 0; s < MAX_B; ++s) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_pts + (uint64_t)s * PAGES_1M, h_pt.data(),
            PAGES_1M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    const int32_t* d_pt0 = d_pts;

    /* Scratch & IO buffers */
    const uint32_t T_alloc = quick ? 64u : T_PREFILL;
    float *d_iqn = nullptr, *d_q = nullptr, *d_gate = nullptr, *d_attn_o = nullptr, *d_attn_part = nullptr;
    __half *d_q_f16 = nullptr, *d_gate_f16 = nullptr, *d_out_f16 = nullptr;
    float *d_scores = nullptr;
    int32_t *d_sel_tokens = nullptr, *d_sel_blocks = nullptr, *d_sel_blocks_ref = nullptr;
    uint32_t *d_n_sel = nullptr, *d_is_sparse = nullptr, *d_is_sparse_ref = nullptr;
    uint32_t *d_union_packed = nullptr, *d_union_cnt = nullptr;
    void* d_tiled_scratch = nullptr;
    QsaTopkScratch* d_topk_scratch = nullptr;
    DecodeControl* d_ctrl = nullptr;
    BatchDecodeControl* d_bctrl = nullptr;

    const uint32_t sel_stride   = k_blocks * ratio + ratio; /* 2052 */
    const uint32_t union_stride = 4u * k_blocks + 4u;       /* 2052 */
    const uint64_t tiled_scratch_bytes = 32ull * 1024ull * 1024ull; /* 32 MiB */

    CUDA_CHECK(cudaMalloc(&d_iqn,        (uint64_t)std::max(T_alloc, MAX_B * 4u) * Hi * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q,          (uint64_t)std::max(T_alloc, MAX_B * 4u) * H * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate,       (uint64_t)std::max(T_alloc, MAX_B * 4u) * H * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn_o,     (uint64_t)std::max(T_alloc, MAX_B * 4u) * H * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn_part,  (uint64_t)(MAX_B * 4u) * H * 16u * (D + 2u) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_f16,      (uint64_t)T_alloc * H * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gate_f16,   (uint64_t)T_alloc * H * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_f16,    (uint64_t)T_alloc * H * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_scores,     (uint64_t)MAX_B * BLKS_1M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel_tokens, (uint64_t)MAX_B * sel_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sel_blocks, (uint64_t)std::max(T_alloc, MAX_B * 4u) * k_blocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sel_blocks_ref, (uint64_t)32u * k_blocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_sel,      (uint64_t)MAX_B * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_is_sparse,  (uint64_t)std::max(T_alloc, MAX_B * 4u) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_is_sparse_ref, (uint64_t)32u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_union_packed, (uint64_t)MAX_B * union_stride * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_union_cnt,  (uint64_t)MAX_B * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_tiled_scratch, tiled_scratch_bytes));
    CUDA_CHECK(cudaMalloc(&d_topk_scratch, sizeof(QsaTopkScratch)));
    CUDA_CHECK(cudaMemsetAsync(d_topk_scratch, 0, sizeof(QsaTopkScratch), stream));
    CUDA_CHECK(cudaMalloc(&d_ctrl, sizeof(DecodeControl)));
    CUDA_CHECK(cudaMalloc(&d_bctrl, sizeof(BatchDecodeControl)));

    fill_f32_det_kernel<<<256, 256, 0, stream>>>(d_iqn,  (uint64_t)std::max(T_alloc, MAX_B * 4u) * Hi * Di, 0xA111u, 0.25f);
    fill_f32_det_kernel<<<256, 256, 0, stream>>>(d_q,    (uint64_t)std::max(T_alloc, MAX_B * 4u) * H * D,   0xB222u, 0.25f);
    fill_f32_det_kernel<<<256, 256, 0, stream>>>(d_gate, (uint64_t)std::max(T_alloc, MAX_B * 4u) * H * D,   0xC333u, 0.50f);
    fill_f16_det_kernel<<<256, 256, 0, stream>>>(d_q_f16,    (uint64_t)T_alloc * H * D, 0xD444u, 0.05f);
    fill_f16_det_kernel<<<256, 256, 0, stream>>>(d_gate_f16, (uint64_t)T_alloc * H * D, 0xE555u, 0.50f);

    /* 1A. Correctness: Decode T=1 at pos = 1,048,575 (n_blocks = 262,144) vs CPU reference top-512! */
    bool all_ok = true;
    {
        DecodeControl hc{};
        hc.pos = CTX_1M - 1u;
        CUDA_CHECK(cudaMemcpyAsync(d_ctrl, &hc, sizeof(hc), cudaMemcpyHostToDevice, stream));
        launch_qsa_idx_score_ctrl(
            true, d_scores, d_iqn, d_bk, d_bks, d_ctrl,
            192u, BLKS_1M, 1u, Hi, Di, ratio, k_blocks, stream, d_topk_scratch, d_pt0, nullptr);
        launch_qsa_idx_select_expand(
            d_sel_tokens, d_n_sel, d_is_sparse, d_scores, BLKS_1M, k_blocks, ratio,
            0u, d_ctrl, sel_stride, 1u, stream, d_topk_scratch, nullptr);
        bool ok_attn = launch_qsa_attention(
            false, d_attn_o, d_attn_part, d_q, d_gate, d_kc, d_vc, d_ks, d_vs,
            d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, D, 0u, 1u, d_ctrl,
            sel_stride, 16u, attn_scale, stream, d_pt0, true, d_kbs, d_vbs);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* CPU verify top-512 from d_scores[0..262143] */
        std::vector<float> h_sc(BLKS_1M);
        std::vector<int32_t> h_sel(sel_stride);
        std::vector<float> h_out(H * D);
        uint32_t h_nsel = 0u, h_sp = 0u;
        CUDA_CHECK(cudaMemcpy(h_sc.data(), d_scores, BLKS_1M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sel.data(), d_sel_tokens, sel_stride * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_nsel, d_n_sel, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_sp, d_is_sparse, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_attn_o, H * D * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<uint32_t> idx(BLKS_1M);
        std::iota(idx.begin(), idx.end(), 0u);
        std::nth_element(idx.begin(), idx.begin() + k_blocks, idx.end(),
            [&](uint32_t a, uint32_t b) {
                if (h_sc[a] != h_sc[b]) return h_sc[a] > h_sc[b];
                return a < b;
            });
        std::vector<int32_t> ref_blks(k_blocks);
        for (uint32_t i = 0; i < k_blocks; ++i) ref_blks[i] = (int32_t)idx[i];
        std::sort(ref_blks.begin(), ref_blks.end());

        uint32_t topk_mism = 0;
        for (uint32_t i = 0; i < k_blocks; ++i) {
            if (h_sel[i * ratio] != ref_blks[i] * (int32_t)ratio) ++topk_mism;
        }
        uint32_t nan_cnt = 0;
        for (float v : h_out) if (!std::isfinite(v)) ++nan_cnt;
        printf("  [1M Decode T=1 paged pos=1048575] n_sel=%u is_sparse=%u top512_mism=%u attn_ok=%d nan=%u\n",
               h_nsel, h_sp, topk_mism, (int)ok_attn, nan_cnt);
        if (!ok_attn || h_sp != 1u || h_nsel != k_blocks * ratio || topk_mism != 0 || nan_cnt != 0) all_ok = false;
    }

    /* 1B. Correctness: Tiled16_v2 FP8-TC Indexer & MQ2-P2T v2 at pos0 = 1M - 32 (T=32, paged!) */
    {
        const uint32_t t_chk = 32u;
        const uint32_t pos0_chk = CTX_1M - t_chk;
        bool ok_tiled = launch_qsa_idx_score_select_tiled_fp8_tc(
            d_sel_blocks, d_is_sparse, d_iqn, d_bk, d_bks,
            d_tiled_scratch, tiled_scratch_bytes, t_chk, pos0_chk, stream, d_pt0);
        bool ok_mq2 = launch_qsa_attention_prefill_sparse_nvfp4_omma(
            d_out_f16, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
            d_sel_blocks, k_blocks, H, Hkv, D, pos0_chk, 0u, t_chk, true, stream, d_pt0);
        /* Compare tiled16_v2 top-512 against exact FP8-quantized reference for token 0 */
        launch_qsa_idx_score_batch(
            true, d_scores, d_iqn, d_bk, d_bks, BLKS_1M, BLKS_1M, 1u,
            Hi, Di, pos0_chk, ratio, k_blocks, stream, d_pt0);
        launch_qsa_idx_select_blocks(
            d_sel_blocks_ref, d_is_sparse_ref, d_scores, BLKS_1M, k_blocks, ratio, pos0_chk, 1u, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> h_sb(k_blocks), h_sb_ref(k_blocks);
        std::vector<__half> h_mq2((uint64_t)t_chk * H * D);
        CUDA_CHECK(cudaMemcpy(h_sb.data(), d_sel_blocks, k_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sb_ref.data(), d_sel_blocks_ref, k_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_mq2.data(), d_out_f16, h_mq2.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        std::sort(h_sb_ref.begin(), h_sb_ref.end());

        /* Note: tiled_fp8_tc quantizes Q to FP8 E4M3 while score_batch uses FP32 Q, so check overlap & valid range */
        uint32_t oob = 0, unsorted = 0, overlap = 0, nan_mq2 = 0;
        const uint32_t nblk0 = (pos0_chk + 1u) / ratio;
        for (uint32_t i = 0; i < k_blocks; ++i) {
            if (h_sb[i] < 0 || (uint32_t)h_sb[i] >= nblk0) ++oob;
            if (i > 0 && h_sb[i] <= h_sb[i - 1]) ++unsorted;
            if (std::binary_search(h_sb_ref.begin(), h_sb_ref.end(), h_sb[i])) ++overlap;
        }
        for (auto hv : h_mq2) if (!std::isfinite(__half2float(hv))) ++nan_mq2;
        printf("  [1M Prefill T=32 paged pos0=%u] tiled_ok=%d oob=%u unsorted=%u fp8_vs_fp32_overlap=%u/512 mq2_ok=%d mq2_nan=%u\n",
               pos0_chk, (int)ok_tiled, oob, unsorted, overlap, (int)ok_mq2, nan_mq2);
        if (!ok_tiled || !ok_mq2 || oob != 0 || unsorted != 0 || overlap < 490u || nan_mq2 != 0) all_ok = false;
    }

    /* 1C. Correctness: C32 Batch Decode + C32 Batch Verify K1=4 at 1M offset (paged!) */
    for (uint32_t B : {16u, 32u}) {
        BatchDecodeControl hb{};
        for (uint32_t s = 0; s < B; ++s) {
            hb.slot_ids[s] = s;
            hb.pos[s] = CTX_1M - 8u - (s & 3u); /* mixed lengths near 1M */
            hb.rope_delta[s] = 0;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_bctrl, &hb, sizeof(hb), cudaMemcpyHostToDevice, stream));

        /* Batch Decode */
        launch_qsa_idx_score_batch_decode(
            true, d_scores, d_iqn, d_bk, d_bks, d_bctrl,
            64u, B, BLKS_1M, Hi, Di, ratio, k_blocks, 0ull, 0ull, stream, d_pts, PAGES_1M);
        launch_qsa_idx_select_expand_batch_decode(
            d_sel_tokens, d_n_sel, d_is_sparse, d_scores, B, BLKS_1M, k_blocks, ratio,
            d_bctrl, sel_stride, stream);
        bool ok_bd = launch_qsa_attention_batch_decode(
            false, d_attn_o, d_attn_part, d_q, d_gate, d_kc, d_vc, d_ks, d_vs,
            d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, D, B, d_bctrl, sel_stride,
            (B >= 16u) ? 4u : 8u, attn_scale, 0ull, 0ull, stream, d_pts, PAGES_1M,
            true, d_kbs, d_vbs, 0ull);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> h_bd((uint64_t)B * H * D);
        CUDA_CHECK(cudaMemcpy(h_bd.data(), d_attn_o, h_bd.size() * sizeof(float), cudaMemcpyDeviceToHost));
        uint32_t nan_bd = 0;
        for (float v : h_bd) if (!std::isfinite(v)) ++nan_bd;

        /* Batch Verify K1=4 (idx_scores_T = MAX_B -> chunks B=32 into 4 chunks of 8!) */
        launch_qsa_idx_score_select_union_batch_verify_k1(
            true, d_union_packed, d_union_cnt, d_sel_blocks, d_is_sparse,
            d_scores, d_iqn, d_bk, d_bks, d_bctrl,
            B, 4u, MAX_B, BLKS_1M, Hi, Di, ratio, k_blocks, union_stride,
            0ull, 0ull, stream, d_pts, PAGES_1M);
        bool ok_bv = launch_qsa_attention_batch_verify_k1(
            false, d_attn_o, d_attn_part, d_q, d_gate, d_kc, d_vc, d_ks, d_vs,
            d_union_packed, d_union_cnt, H, Hkv, D, B, 4u, d_bctrl, ratio, union_stride,
            (B >= 16u) ? 2u : 4u, attn_scale, 0ull, 0ull, stream, d_pts, PAGES_1M,
            true, d_kbs, d_vbs, 0ull);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> h_bv((uint64_t)B * 4u * H * D);
        CUDA_CHECK(cudaMemcpy(h_bv.data(), d_attn_o, h_bv.size() * sizeof(float), cudaMemcpyDeviceToHost));
        uint32_t nan_bv = 0;
        for (float v : h_bv) if (!std::isfinite(v)) ++nan_bv;

        printf("  [1M Batch B=%2u paged] decode_ok=%d nan=%u | verify_K1=4 ok=%d nan=%u\n",
               B, (int)ok_bd, nan_bd, (int)ok_bv, nan_bv);
        if (!ok_bd || nan_bd != 0 || !ok_bv || nan_bv != 0) all_ok = false;
    }

    if (!quick) {
        printf("\n  --- AXIS 1 Microbenchmarks (Paged NVFP4 KV + FP8 Block Keys, Single QSA Layer) ---\n");
        GpuTimer tm;
        const uint32_t ctxs[] = {262144u, 524288u, 1048576u};
        for (uint32_t ctx : ctxs) {
            const uint32_t nblk = ctx / ratio;
            const uint32_t pos0_pf = ctx - T_PREFILL;
            DecodeControl hc{};
            hc.pos = ctx - 1u;
            CUDA_CHECK(cudaMemcpyAsync(d_ctrl, &hc, sizeof(hc), cudaMemcpyHostToDevice, stream));

            /* 1. Tiled16_v2 (default mode=1) vs Tiled32 (mode=2 W8/768, mode=3 W8/1024) */
            float ms_idx_m1 = 0.0f, ms_idx_m2 = 0.0f, ms_idx_m3 = 0.0f;
            auto bench_idx = [&](int mode) -> float {
                qsa_idx_set_v2_override(mode);
                for (int w = 0; w < 2; ++w)
                    launch_qsa_idx_score_select_tiled_fp8_tc(
                        d_sel_blocks, d_is_sparse, d_iqn, d_bk, d_bks,
                        d_tiled_scratch, tiled_scratch_bytes, T_PREFILL, pos0_pf, stream, d_pt0);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const int reps = 5;
                tm.start(stream);
                for (int r = 0; r < reps; ++r)
                    launch_qsa_idx_score_select_tiled_fp8_tc(
                        d_sel_blocks, d_is_sparse, d_iqn, d_bk, d_bks,
                        d_tiled_scratch, tiled_scratch_bytes, T_PREFILL, pos0_pf, stream, d_pt0);
                return tm.stop_ms(stream) / reps;
            };
            ms_idx_m1 = bench_idx(1);
            ms_idx_m2 = bench_idx(2);
            ms_idx_m3 = bench_idx(3);
            qsa_idx_set_v2_override(-1);

            /* 2. MQ2-P2T v2 sparse prefill attention (T=4096) */
            for (int w = 0; w < 2; ++w)
                launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_out_f16, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
                    d_sel_blocks, k_blocks, H, Hkv, D, pos0_pf, 0u, T_PREFILL, true, stream, d_pt0);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            tm.start(stream);
            for (int r = 0; r < 5; ++r)
                launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_out_f16, d_q_f16, d_gate_f16, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
                    d_sel_blocks, k_blocks, H, Hkv, D, pos0_pf, 0u, T_PREFILL, true, stream, d_pt0);
            const float ms_mq2 = tm.stop_ms(stream) / 5.0f;

            /* 3. Decode T=1 Indexer (score + select_expand) + Decode Attention */
            for (int w = 0; w < 5; ++w) {
                launch_qsa_idx_score_ctrl(
                    true, d_scores, d_iqn, d_bk, d_bks, d_ctrl,
                    192u, nblk, 1u, Hi, Di, ratio, k_blocks, stream, d_topk_scratch, d_pt0, nullptr);
                launch_qsa_idx_select_expand(
                    d_sel_tokens, d_n_sel, d_is_sparse, d_scores, nblk, k_blocks, ratio,
                    0u, d_ctrl, sel_stride, 1u, stream, d_topk_scratch, nullptr);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            tm.start(stream);
            for (int r = 0; r < 20; ++r) {
                launch_qsa_idx_score_ctrl(
                    true, d_scores, d_iqn, d_bk, d_bks, d_ctrl,
                    192u, nblk, 1u, Hi, Di, ratio, k_blocks, stream, d_topk_scratch, d_pt0, nullptr);
                launch_qsa_idx_select_expand(
                    d_sel_tokens, d_n_sel, d_is_sparse, d_scores, nblk, k_blocks, ratio,
                    0u, d_ctrl, sel_stride, 1u, stream, d_topk_scratch, nullptr);
            }
            const float us_dec_idx = (tm.stop_ms(stream) / 20.0f) * 1000.0f;

            for (int w = 0; w < 5; ++w)
                launch_qsa_attention(
                    false, d_attn_o, d_attn_part, d_q, d_gate, d_kc, d_vc, d_ks, d_vs,
                    d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, D, 0u, 1u, d_ctrl,
                    sel_stride, 16u, attn_scale, stream, d_pt0, true, d_kbs, d_vbs);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            tm.start(stream);
            for (int r = 0; r < 20; ++r)
                launch_qsa_attention(
                    false, d_attn_o, d_attn_part, d_q, d_gate, d_kc, d_vc, d_ks, d_vs,
                    d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, D, 0u, 1u, d_ctrl,
                    sel_stride, 16u, attn_scale, stream, d_pt0, true, d_kbs, d_vbs);
            const float us_dec_attn = (tm.stop_ms(stream) / 20.0f) * 1000.0f;

            /* 4. Batch Decode B=16 & B=32 Indexer (score vs select breakdown) */
            auto bench_bdec_idx = [&](uint32_t B, float& us_sc, float& us_sel) {
                BatchDecodeControl hb{};
                for (uint32_t s = 0; s < B; ++s) { hb.slot_ids[s] = s; hb.pos[s] = ctx - 1u; }
                CUDA_CHECK(cudaMemcpyAsync(d_bctrl, &hb, sizeof(hb), cudaMemcpyHostToDevice, stream));
                for (int w = 0; w < 2; ++w) {
                    launch_qsa_idx_score_batch_decode(
                        true, d_scores, d_iqn, d_bk, d_bks, d_bctrl,
                        64u, B, nblk, Hi, Di, ratio, k_blocks, 0ull, 0ull, stream, d_pts, PAGES_1M);
                    launch_qsa_idx_select_expand_batch_decode(
                        d_sel_tokens, d_n_sel, d_is_sparse, d_scores, B, nblk, k_blocks, ratio,
                        d_bctrl, sel_stride, stream);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                tm.start(stream);
                for (int r = 0; r < 10; ++r)
                    launch_qsa_idx_score_batch_decode(
                        true, d_scores, d_iqn, d_bk, d_bks, d_bctrl,
                        64u, B, nblk, Hi, Di, ratio, k_blocks, 0ull, 0ull, stream, d_pts, PAGES_1M);
                us_sc = (tm.stop_ms(stream) / 10.0f) * 1000.0f;
                tm.start(stream);
                for (int r = 0; r < 10; ++r)
                    launch_qsa_idx_select_expand_batch_decode(
                        d_sel_tokens, d_n_sel, d_is_sparse, d_scores, B, nblk, k_blocks, ratio,
                        d_bctrl, sel_stride, stream);
                us_sel = (tm.stop_ms(stream) / 10.0f) * 1000.0f;
            };
            float b16_sc = 0.0f, b16_sel = 0.0f, b32_sc = 0.0f, b32_sel = 0.0f;
            bench_bdec_idx(16u, b16_sc, b16_sel);
            bench_bdec_idx(32u, b32_sc, b32_sel);

            printf("  ctx=%4uK (nblk=%6u): tiled16_v2(m1)=%6.2fms W8_768(m2)=%6.2fms W8_1024(m3)=%6.2fms | MQ2-P2T=%5.2fms | dec_idx=%6.1fus dec_attn=%5.1fus | B16=%6.1f+%5.1fus B32=%6.1f+%5.1fus\n",
                   ctx / 1024u, nblk, ms_idx_m1, ms_idx_m2, ms_idx_m3, ms_mq2,
                   us_dec_idx, us_dec_attn, b16_sc, b16_sel, b32_sc, b32_sel);
        }
    }

    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs);
    cudaFree(d_kbs); cudaFree(d_vbs); cudaFree(d_bk); cudaFree(d_bks);
    cudaFree(d_pts); cudaFree(d_iqn); cudaFree(d_q); cudaFree(d_gate);
    cudaFree(d_attn_o); cudaFree(d_attn_part);
    cudaFree(d_q_f16); cudaFree(d_gate_f16); cudaFree(d_out_f16);
    cudaFree(d_scores); cudaFree(d_sel_tokens); cudaFree(d_sel_blocks); cudaFree(d_sel_blocks_ref);
    cudaFree(d_n_sel); cudaFree(d_is_sparse); cudaFree(d_is_sparse_ref);
    cudaFree(d_union_packed); cudaFree(d_union_cnt);
    cudaFree(d_tiled_scratch); cudaFree(d_topk_scratch);
    cudaFree(d_ctrl); cudaFree(d_bctrl);

    printf("  AXIS 1 STATUS: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

/* ============================================================================
 * AXIS 3: MOETRL1 C16 / C32 (T = 1..128) Zipf Correctness & Scaling Bench
 * ============================================================================ */
static void make_zipf_routing(
    std::vector<int32_t>& sel,
    std::vector<float>& rw,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t seed)
{
    sel.resize((size_t)T * NS);
    rw.resize((size_t)T * NS);
    /* Zipf(alpha=1.0) CDF over NE=256 experts */
    std::vector<double> cdf(NE);
    double sum = 0.0;
    for (uint32_t e = 0; e < NE; ++e) {
        sum += 1.0 / std::pow((double)(e + 1u), 1.0);
        cdf[e] = sum;
    }
    for (uint32_t e = 0; e < NE; ++e) cdf[e] /= sum;

    std::mt19937 rng(seed);
    /* Shuffle expert IDs so Zipf-hot experts land at realistic arbitrary expert IDs (not just e=0..3) */
    std::vector<uint32_t> perm(NE);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (uint32_t t = 0; t < T; ++t) {
        uint8_t used[256] = {};
        float wsum = 0.0f;
        for (uint32_t s = 0; s < NS; ++s) {
            uint32_t r = 0u;
            for (int tries = 0; tries < 64; ++tries) {
                double u = u01(rng);
                r = (uint32_t)(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (r >= NE) r = NE - 1u;
                if (!used[perm[r]]) break;
            }
            uint32_t e = perm[r];
            while (used[e]) e = (e + 1u) % NE;
            used[e] = 1u;
            sel[(size_t)t * NS + s] = (int32_t)e;
            float w = 1.0f / (float)(s + 1u);
            rw[(size_t)t * NS + s] = w;
            wsum += w;
        }
        for (uint32_t s = 0; s < NS; ++s) rw[(size_t)t * NS + s] /= wsum;
    }
}

static bool test_axis3_moetrl1_scaling(cudaStream_t stream, bool quick) {
    printf("\n=== AXIS 3: MOETRL1 C16/C32 (T=1..128) Zipf Correctness & Scaling ===\n");
    constexpr uint32_t NE = 256u, NS = 8u, H = 2048u, I = 512u, K2 = 5u;
    constexpr uint32_t CB = MOE_TRELLIS_CB_PMUL1X_F16;
    constexpr uint32_t MAX_T = 128u;
    constexpr uint32_t SIGN_IN  = MOE_TRELLIS_SIGN_SEED_IN;
    constexpr uint32_t SIGN_OUT = MOE_TRELLIS_SIGN_SEED_OUT;

    /* Allocate single-layer MOETRL1 Gate/Up + Down weights (~160 MiB) */
    const uint64_t tiles_words = (uint64_t)NE * (I / 16u) * (H / 16u) * (4u * K2);
    const uint64_t hblk_elems  = (uint64_t)NE * (H / 128u);
    const uint64_t ich_elems   = (uint64_t)NE * I;

    uint32_t *d_gt = nullptr, *d_ut = nullptr, *d_dt = nullptr;
    __half *d_gsu = nullptr, *d_gsv = nullptr, *d_usu = nullptr, *d_usv = nullptr, *d_dsu = nullptr, *d_dsv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_gt,  tiles_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ut,  tiles_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_dt,  tiles_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_gsu, hblk_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gsv, ich_elems  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_usu, hblk_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_usv, ich_elems  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dsu, ich_elems  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dsv, hblk_elems * sizeof(__half)));

    fill_u32_det_kernel<<<256, 256, 0, stream>>>(d_gt, tiles_words, 0x1010u);
    fill_u32_det_kernel<<<256, 256, 0, stream>>>(d_ut, tiles_words, 0x2020u);
    fill_u32_det_kernel<<<256, 256, 0, stream>>>(d_dt, tiles_words, 0x3030u);
    fill_f16_det_kernel<<<64, 256, 0, stream>>>(d_gsu, hblk_elems, 0x4040u, 0.05f);
    fill_f16_det_kernel<<<64, 256, 0, stream>>>(d_gsv, ich_elems,  0x5050u, 0.05f);
    fill_f16_det_kernel<<<64, 256, 0, stream>>>(d_usu, hblk_elems, 0x6060u, 0.05f);
    fill_f16_det_kernel<<<64, 256, 0, stream>>>(d_usv, ich_elems,  0x7070u, 0.05f);
    fill_f16_det_kernel<<<64, 256, 0, stream>>>(d_dsu, ich_elems,  0x8080u, 0.05f);
    fill_f16_det_kernel<<<64, 256, 0, stream>>>(d_dsv, hblk_elems, 0x9090u, 0.05f);

    MoeTrellisGuLayerPtrs gu_w{d_gt, d_gsu, d_gsv, d_ut, d_usu, d_usv, K2, CB, SIGN_IN, true};
    MoeTrellisDownLayerPtrs dn_w{d_dt, d_dsu, d_dsv, K2, CB, SIGN_OUT, true};

    /* Activations & scratch */
    float *d_x = nullptr, *d_gu_rot = nullptr, *d_part = nullptr, *d_out = nullptr, *d_out_ref = nullptr, *d_y_rot = nullptr;
    __half *d_x_rot = nullptr, *d_mid_rot = nullptr;
    __nv_bfloat16 *d_x_bf16 = nullptr, *d_y_bf16 = nullptr;
    int32_t *d_sel = nullptr, *d_act_exp = nullptr;
    uint32_t *d_act_off = nullptr, *d_act_flats = nullptr, *d_n_act = nullptr;
    float *d_rw = nullptr;
    uint8_t *d_pf_scratch = nullptr;

    const size_t pf_scratch_sz = std::max(
        moe_trellis_prefill_scratch_bytes(MAX_T, NS, NE, H, I, false),
        moe_trellis_prefill_scratch_bytes(MAX_T, NS, NE, H, I, true));

    CUDA_CHECK(cudaMalloc(&d_x,          (uint64_t)MAX_T * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_bf16,     (uint64_t)MAX_T * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y_bf16,     (uint64_t)MAX_T * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x_rot,      (uint64_t)MAX_T * H * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gu_rot,     (uint64_t)MAX_T * NS * 2u * I * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot,    (uint64_t)MAX_T * NS * I * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_part,       (uint64_t)MAX_T * NS * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_rot,      (uint64_t)H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out,        (uint64_t)MAX_T * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_ref,    (uint64_t)MAX_T * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel,        (uint64_t)MAX_T * NS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rw,         (uint64_t)MAX_T * NS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_act_exp,    (uint64_t)NE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_act_off,    (uint64_t)(NE + 1u) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_act_flats,  (uint64_t)MAX_T * NS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_act,      sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_pf_scratch, pf_scratch_sz));

    fill_f32_det_kernel<<<128, 256, 0, stream>>>(d_x, (uint64_t)MAX_T * H, 0xABBAu, 0.5f);
    fill_bf16_det_kernel<<<128, 256, 0, stream>>>(d_x_bf16, (uint64_t)MAX_T * H, 0xABBAu, 0.5f);

    bool all_ok = true;
    const uint32_t check_Ts[] = {16u, 32u, 64u, 128u};
    for (uint32_t T : check_Ts) {
        std::vector<int32_t> h_sel;
        std::vector<float> h_rw;
        make_zipf_routing(h_sel, h_rw, T, NE, NS, 0x3C00u + T);
        uint32_t hist[256] = {};
        uint32_t max_cnt = 0u, n_uniq = 0u;
        for (int32_t e : h_sel) hist[e]++;
        for (uint32_t e = 0; e < NE; ++e) {
            if (hist[e] > 0u) { ++n_uniq; if (hist[e] > max_cnt) max_cnt = hist[e]; }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_rw,  h_rw.data(),  h_rw.size()  * sizeof(float),   cudaMemcpyHostToDevice, stream));

        bool ok = true;
        ok = ok && launch_had128_sign_f32_to_f16(d_x_rot, d_x, T, H, SIGN_IN, stream);
        ok = ok && launch_moe_trellis_pack_active_experts(d_act_exp, d_act_off, d_act_flats, d_n_act, d_sel, T, NE, NS, stream);
        ok = ok && launch_moe_trellis_gate_up_batch(d_gu_rot, d_x_rot, d_act_exp, d_act_off, d_act_flats, d_n_act, gu_w, T, NE, NS, I, H, stream);
        ok = ok && launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel, gu_w.g_svh, gu_w.u_svh, dn_w.d_suh, T * NS, I, stream);
        ok = ok && launch_moe_trellis_down_batch(d_part, d_mid_rot, d_act_exp, d_act_off, d_act_flats, d_n_act, d_rw, dn_w, T, NE, NS, H, I, stream);
        ok = ok && launch_moe_trellis_reduce_had128_hc(d_out, d_part, nullptr, nullptr, nullptr, nullptr, T, NS, H, 0u, SIGN_OUT, stream);

        /* Reference: run T=1 pipeline on first min(T, 8) tokens (including tokens hitting max_cnt expert) */
        const uint32_t n_ref = quick ? 2u : 8u;
        for (uint32_t t = 0; t < n_ref; ++t) {
            ok = ok && launch_moe_trellis_gate_up_t1(d_gu_rot, d_x_rot + (uint64_t)t * H, d_sel + (uint64_t)t * NS, gu_w, NS, I, H, stream);
            ok = ok && launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel + (uint64_t)t * NS, gu_w.g_svh, gu_w.u_svh, dn_w.d_suh, NS, I, stream);
            ok = ok && launch_moe_trellis_down_t1(d_y_rot, d_mid_rot, d_sel + (uint64_t)t * NS, d_rw + (uint64_t)t * NS, dn_w, NS, H, I, stream);
            ok = ok && launch_moe_trellis_reduce_had128_hc(d_out_ref + (uint64_t)t * H, d_y_rot, nullptr, nullptr, nullptr, nullptr, 1u, 1u, H, 0u, SIGN_OUT, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> h_out((uint64_t)n_ref * H), h_ref((uint64_t)n_ref * H);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out,     h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double num = 0.0, den = 0.0;
        uint32_t nan_c = 0;
        for (size_t i = 0; i < h_out.size(); ++i) {
            if (!std::isfinite(h_out[i]) || !std::isfinite(h_ref[i])) ++nan_c;
            double d = (double)h_out[i] - (double)h_ref[i];
            num += d * d;
            den += (double)h_ref[i] * (double)h_ref[i];
        }
        const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : 0.0;
        printf("  [MOETRL1 T=%3u Zipf] uniq=%3u max_cnt=%2u ok=%d rel_l2=%.3e nan=%u\n",
               T, n_uniq, max_cnt, (int)ok, rel_l2, nan_c);
        if (!ok || nan_c != 0 || rel_l2 > 2e-3) all_ok = false;
    }

    if (!quick) {
        printf("\n  --- AXIS 3 Microbench (MOETRL1 K=2.5 bpw PMUL1X_F16, Zipf alpha=1.0, us/layer) ---\n");
        GpuTimer tm;
        const uint32_t bench_Ts[] = {1u, 8u, 16u, 24u, 32u, 48u, 64u, 96u, 128u};
        for (uint32_t T : bench_Ts) {
            std::vector<int32_t> h_sel;
            std::vector<float> h_rw;
            make_zipf_routing(h_sel, h_rw, T, NE, NS, 0x5500u + T);
            uint32_t hist[256] = {};
            uint32_t max_cnt = 0u, n_uniq = 0u;
            for (int32_t e : h_sel) hist[e]++;
            for (uint32_t e = 0; e < NE; ++e) {
                if (hist[e] > 0u) { ++n_uniq; if (hist[e] > max_cnt) max_cnt = hist[e]; }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_rw,  h_rw.data(),  h_rw.size()  * sizeof(float),   cudaMemcpyHostToDevice, stream));

            auto run_dec = [&]() {
                launch_had128_sign_f32_to_f16(d_x_rot, d_x, T, H, SIGN_IN, stream);
                if (T == 1u) {
                    launch_moe_trellis_gate_up_t1(d_gu_rot, d_x_rot, d_sel, gu_w, NS, I, H, stream);
                    launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel, gu_w.g_svh, gu_w.u_svh, dn_w.d_suh, NS, I, stream);
                    launch_moe_trellis_down_t1(d_y_rot, d_mid_rot, d_sel, d_rw, dn_w, NS, H, I, stream);
                    launch_moe_trellis_reduce_had128_hc(d_out, d_y_rot, nullptr, nullptr, nullptr, nullptr, 1u, 1u, H, 0u, SIGN_OUT, stream);
                } else {
                    launch_moe_trellis_pack_active_experts(d_act_exp, d_act_off, d_act_flats, d_n_act, d_sel, T, NE, NS, stream);
                    launch_moe_trellis_gate_up_batch(d_gu_rot, d_x_rot, d_act_exp, d_act_off, d_act_flats, d_n_act, gu_w, T, NE, NS, I, H, stream);
                    launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel, gu_w.g_svh, gu_w.u_svh, dn_w.d_suh, T * NS, I, stream);
                    launch_moe_trellis_down_batch(d_part, d_mid_rot, d_act_exp, d_act_off, d_act_flats, d_n_act, d_rw, dn_w, T, NE, NS, H, I, stream);
                    launch_moe_trellis_reduce_had128_hc(d_out, d_part, nullptr, nullptr, nullptr, nullptr, T, NS, H, 0u, SIGN_OUT, stream);
                }
            };
            for (int w = 0; w < 5; ++w) run_dec();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int reps = 20;
            tm.start(stream);
            for (int r = 0; r < reps; ++r) run_dec();
            const float us_tot = (tm.stop_ms(stream) / reps) * 1000.0f;

            float us_gu = 0.0f, us_dn = 0.0f;
            if (T > 1u) {
                tm.start(stream);
                for (int r = 0; r < reps; ++r)
                    launch_moe_trellis_gate_up_batch(d_gu_rot, d_x_rot, d_act_exp, d_act_off, d_act_flats, d_n_act, gu_w, T, NE, NS, I, H, stream);
                us_gu = (tm.stop_ms(stream) / reps) * 1000.0f;

                tm.start(stream);
                for (int r = 0; r < reps; ++r)
                    launch_moe_trellis_down_batch(d_part, d_mid_rot, d_act_exp, d_act_off, d_act_flats, d_n_act, d_rw, dn_w, T, NE, NS, H, I, stream);
                us_dn = (tm.stop_ms(stream) / reps) * 1000.0f;
            }

            float us_pf_fp8 = 0.0f;
            if (T >= 32u) {
                for (int w = 0; w < 3; ++w)
                    launch_moe_trellis_fp8_prefill_qwen4(
                        d_x_bf16, d_sel, d_rw, gu_w, dn_w, d_y_bf16,
                        d_pf_scratch, pf_scratch_sz, T, NS, NE, H, I, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                tm.start(stream);
                for (int r = 0; r < reps; ++r)
                    launch_moe_trellis_fp8_prefill_qwen4(
                        d_x_bf16, d_sel, d_rw, gu_w, dn_w, d_y_bf16,
                        d_pf_scratch, pf_scratch_sz, T, NS, NE, H, I, stream);
                us_pf_fp8 = (tm.stop_ms(stream) / reps) * 1000.0f;
            }

            printf("  T=%3u (uniq=%3u max_cnt=%2u): dec_tot=%6.1fus (GU=%6.1fus DN=%6.1fus) | pf_fp8=%6.1fus | us/tok=%5.2f\n",
                   T, n_uniq, max_cnt, us_tot, us_gu, us_dn, us_pf_fp8, us_tot / (float)T);
        }
    }

    cudaFree(d_gt); cudaFree(d_ut); cudaFree(d_dt);
    cudaFree(d_gsu); cudaFree(d_gsv); cudaFree(d_usu); cudaFree(d_usv); cudaFree(d_dsu); cudaFree(d_dsv);
    cudaFree(d_x); cudaFree(d_x_bf16); cudaFree(d_y_bf16); cudaFree(d_x_rot);
    cudaFree(d_gu_rot); cudaFree(d_mid_rot); cudaFree(d_part); cudaFree(d_y_rot);
    cudaFree(d_out); cudaFree(d_out_ref); cudaFree(d_sel); cudaFree(d_rw);
    cudaFree(d_act_exp); cudaFree(d_act_off); cudaFree(d_act_flats); cudaFree(d_n_act);
    cudaFree(d_pf_scratch);

    printf("  AXIS 3 STATUS: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--quick") == 0) quick = true;
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    bool ok2 = test_axis2_tiny_ring_parity(stream);
    bool ok1 = test_axis1_qsa_1m(stream, quick);
    bool ok3 = test_axis3_moetrl1_scaling(stream, quick);

    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("\n=== SUMMARY: AXIS1=%s AXIS2=%s AXIS3=%s ===\n",
           ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL", ok3 ? "PASS" : "FAIL");
    return (ok1 && ok2 && ok3) ? 0 : 1;
}
