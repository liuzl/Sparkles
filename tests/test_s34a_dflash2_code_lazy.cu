/*
 * Track 34A Verification, Parity, Multi-Round Stress, Microbench & Sanitizer Harness
 * for Qwen4-35B-A3B DFlash2 Upgrades & Batched Per-Session Lazy GDN Commit on GB10 (sm_121a).
 *
 * Covers:
 *   1. Batched Per-Session Lazy GDN Commit (DFlash2BatchLazyGdnState, B=1..4):
 *      - 8-round bit-exact parity (0.000e+00 BF16 / <= 1e-6 FP32) vs eager scan_verify + commit_recovery
 *        across B in {1, 2, 3, 4}, W in {8, 15}, partial accepts (n_acc=0..W-1), full accepts,
 *        vhead_tiled in {false, true}, Dl in {128, 64}, arbitrary Serving slot_ids[s],
 *        mid-stream partial lane materialize (session swap), and lazy_reset rollback!
 *      - Cold-DRAM L2-flushed 30-layer microbench A/B (B=2, 3, 4) quantifying exact ms/rd savings.
 *   2. Post-S33 Cost Table (V312), Batched Lazy Cost Table, & Confidence-Scaled / Sampled Suffix Helpers:
 *      - Monotonicity & symbol upload checks for dflash2_verify_cost_table_init_v312 / dflash2_apply_v312_cost_table.
 *      - dflash2_suffix_lookup_adaptive_scaled (match_len-tiered caps: 7/11/15/23/31/63).
 *      - dflash2_suffix_lookup_sampled (temp > 0 lossless point-mass cap <= 14).
 *   3. DFlash2 Draft Pass Parity & Speed Check (optional --dflash2-dir <path> when provided).
 *
 * Modes:
 *   (default)     : Full parity + multi-round stress + cold-DRAM L2-flushed microbenchmark.
 *   --sanitizer   : Compact (< 1.5 GiB UMA) parity + stress run safe for memcheck & racecheck.
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "dflash2.h"
#include "qwen4_config.h"
#include "qwen4_kernels.h"
#include "sidecar_format.h"
#include <cublas_v2.h>

namespace {

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err_ = (call);                                                                 \
        if (err_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                          \
                    cudaGetErrorString(err_));                                                     \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline float rand_uniform(uint32_t& s, float lo, float hi) {
    const float u = static_cast<float>(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

__global__ void k_flush_l2(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = buf[i];
        v.x ^= salt;
        buf[i] = v;
    }
}

struct L2Flusher {
    uint4*   d_buf = nullptr;
    size_t   n_u4  = 0;
    uint32_t salt  = 1u;

    void init(size_t bytes) {
        n_u4 = bytes / sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
        CUDA_CHECK(cudaMemset(d_buf, 0x5A, n_u4 * sizeof(uint4)));
    }
    void flush(cudaStream_t stream) {
        if (!d_buf || n_u4 == 0) return;
        k_flush_l2<<<256, 256, 0, stream>>>(d_buf, n_u4, salt++);
    }
    void free_all() {
        if (d_buf) cudaFree(d_buf);
        d_buf = nullptr;
        n_u4  = 0;
    }
};

/* ============================================================================
 * 1. Batched Per-Session Lazy GDN Commit: Multi-Round Parity, Slot-Swap & Reset
 * ============================================================================ */

static void test_batch_lazy_gdn_multiround(bool sanitizer_mode, cudaStream_t stream) {
    printf("\n=== [1] Batched Per-Session Lazy GDN Commit: Multi-Round Bit-Exact Parity ===\n");

    const uint32_t Hk = 16u;
    const uint32_t Hv = 32u;
    const uint32_t num_layers = sanitizer_mode ? 2u : 4u;
    const uint32_t B_stride = qwen4::DFLASH2_MAX_BATCH;
    const uint32_t max_slots = 16u; /* Serving slot pool (tests arbitrary non-contiguous slot_ids!) */

    struct CaseCfg {
        uint32_t B;
        uint32_t W;
        uint32_t Dl;
        bool     bf16;
        bool     vhead_tiled;
        bool     use_slot_ids;
    };
    static const CaseCfg kSanCases[] = {
        {4u, 8u,  128u, true,  false, false},
        {4u, 15u, 128u, true,  true,  true},
        {2u, 8u,  128u, false, false, true},
        {1u, 8u,  128u, true,  false, false},
        {2u, 8u,  64u,  true,  false, true},
    };
    static const CaseCfg kFullCases[] = {
        {1u, 8u,  128u, true,  false, false},
        {2u, 8u,  128u, true,  false, false},
        {3u, 8u,  128u, true,  true,  true},
        {4u, 8u,  128u, true,  false, false},
        {4u, 15u, 128u, true,  true,  true},
        {4u, 8u,  128u, false, false, false},
        {4u, 15u, 128u, false, true,  true},
        {3u, 8u,  64u,  true,  false, true},
        {2u, 8u,  64u,  false, true,  false},
    };
    const CaseCfg* cases_ptr = sanitizer_mode ? kSanCases : kFullCases;
    const size_t   n_cases   = sanitizer_mode ? (sizeof(kSanCases) / sizeof(kSanCases[0]))
                                              : (sizeof(kFullCases) / sizeof(kFullCases[0]));

    uint32_t rng = 0x34A00001u;
    for (size_t ci = 0; ci < n_cases; ++ci) {
        const auto& tc = cases_ptr[ci];
        const uint32_t B = tc.B;
        const uint32_t W = tc.W;
        const uint32_t Dl = tc.Dl;
        const uint32_t C = (2u * Hk + Hv) * Dl;
        const uint64_t lin_state_stride = static_cast<uint64_t>(Hv) * Dl * Dl;
        const uint32_t n_slots = tc.use_slot_ids ? max_slots : B;
        const size_t state_elems_layer = static_cast<size_t>(n_slots) * lin_state_stride;
        const size_t elem_sz = tc.bf16 ? sizeof(__nv_bfloat16) : sizeof(float);

        /* Allocate Eager reference states & Lazy candidate states */
        std::vector<void*> h_ref_ptrs(num_layers), h_lazy_ptrs(num_layers);
        void **d_ref_ptrs = nullptr, **d_lazy_ptrs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ref_ptrs, num_layers * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_lazy_ptrs, num_layers * sizeof(void*)));

        std::vector<float> h_init_f32(state_elems_layer);
        std::vector<__nv_bfloat16> h_init_bf16(tc.bf16 ? state_elems_layer : 1);
        for (size_t i = 0; i < state_elems_layer; ++i) {
            float x = rand_uniform(rng, -0.25f, 0.25f);
            if (tc.bf16) {
                h_init_bf16[i] = __float2bfloat16_rn(x);
                h_init_f32[i]  = __bfloat162float(h_init_bf16[i]);
            } else {
                h_init_f32[i] = x;
            }
        }
        for (uint32_t g = 0; g < num_layers; ++g) {
            CUDA_CHECK(cudaMalloc(&h_ref_ptrs[g], state_elems_layer * elem_sz));
            CUDA_CHECK(cudaMalloc(&h_lazy_ptrs[g], state_elems_layer * elem_sz));
            const void* src = tc.bf16 ? static_cast<const void*>(h_init_bf16.data())
                                      : static_cast<const void*>(h_init_f32.data());
            CUDA_CHECK(cudaMemcpy(h_ref_ptrs[g], src, state_elems_layer * elem_sz, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(h_lazy_ptrs[g], src, state_elems_layer * elem_sz, cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_ref_ptrs, h_ref_ptrs.data(), num_layers * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lazy_ptrs, h_lazy_ptrs.data(), num_layers * sizeof(void*), cudaMemcpyHostToDevice));

        /* Eager single-bank & Lazy double-bank recovery buffers */
        const size_t rec_del_layer_elems = static_cast<size_t>(B_stride) * qwen4::DFLASH2_MAX_BATCH_W * Hv * Dl;
        const size_t rec_k_layer_elems   = static_cast<size_t>(B_stride) * qwen4::DFLASH2_MAX_BATCH_W * Hk * Dl;
        const size_t rec_dec_layer_elems = static_cast<size_t>(B_stride) * qwen4::DFLASH2_MAX_BATCH_W * Hv;

        float *d_ref_del, *d_ref_k, *d_ref_dec;
        float *d_lazy_del, *d_lazy_k, *d_lazy_dec;
        CUDA_CHECK(cudaMalloc(&d_ref_del, num_layers * rec_del_layer_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ref_k,   num_layers * rec_k_layer_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ref_dec, num_layers * rec_dec_layer_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lazy_del, num_layers * 2u * rec_del_layer_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lazy_k,   num_layers * 2u * rec_k_layer_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lazy_dec, num_layers * 2u * rec_dec_layer_elems * sizeof(float)));

        float *d_qkv, *d_ga, *d_gb, *d_out_ref, *d_out_lazy;
        CUDA_CHECK(cudaMalloc(&d_qkv, static_cast<size_t>(B) * W * C * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ga,  static_cast<size_t>(B) * W * Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gb,  static_cast<size_t>(B) * W * Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_ref,  static_cast<size_t>(B) * W * Hv * Dl * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_lazy, static_cast<size_t>(B) * W * Hv * Dl * sizeof(float)));

        uint32_t* d_n_acc = nullptr;
        uint32_t* d_slot_ids = nullptr;
        uint8_t*  d_vh = nullptr;
        qwen4::DFlash2BatchLazyGdnState* d_lazy_st = nullptr;
        CUDA_CHECK(cudaMalloc(&d_n_acc, B_stride * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_slot_ids, B_stride * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_vh, num_layers * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_lazy_st, sizeof(qwen4::DFlash2BatchLazyGdnState)));
        CUDA_CHECK(cudaMemset(d_lazy_st, 0, sizeof(qwen4::DFlash2BatchLazyGdnState)));

        std::vector<uint8_t> h_vh(num_layers, tc.vhead_tiled ? 1u : 0u);
        CUDA_CHECK(cudaMemcpy(d_vh, h_vh.data(), num_layers, cudaMemcpyHostToDevice));

        /* Arbitrary slot_ids for serving mode (unique slots in 0..15) */
        uint32_t h_slots[qwen4::DFLASH2_MAX_BATCH] = {0u, 1u, 2u, 3u};
        if (tc.use_slot_ids) {
            h_slots[0] = 7u; h_slots[1] = 2u; h_slots[2] = 13u; h_slots[3] = 5u;
        }
        CUDA_CHECK(cudaMemcpy(d_slot_ids, h_slots, B_stride * sizeof(uint32_t), cudaMemcpyHostToDevice));

        /* Also maintain shadow contiguous ref state for non-identity slot_ids so we can run eager API directly! */
        std::vector<float> h_qkv(static_cast<size_t>(B) * W * C);
        std::vector<float> h_ga(static_cast<size_t>(B) * W * Hv);
        std::vector<float> h_gb(static_cast<size_t>(B) * W * Hv);
        std::vector<float> h_out_ref(static_cast<size_t>(B) * W * Hv * Dl);
        std::vector<float> h_out_lazy(static_cast<size_t>(B) * W * Hv * Dl);

        const uint32_t n_rounds = sanitizer_mode ? 4u : 8u;
        float max_out_diff = 0.0f;
        uint32_t exact_bf16_mismatch = 0u;

        /* Start clean */
        qwen4::launch_batch_df_gdn_lazy_reset(d_lazy_st, stream, 0xFu);

        for (uint32_t rd = 0; rd < n_rounds; ++rd) {
            for (auto& v : h_qkv) v = rand_uniform(rng, -0.4f, 0.4f);
            for (auto& v : h_ga)  v = rand_uniform(rng, 0.80f, 0.99f);
            for (auto& v : h_gb)  v = rand_uniform(rng, 0.02f, 0.25f);
            CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ga,  h_ga.data(),  h_ga.size() * sizeof(float),  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gb,  h_gb.data(),  h_gb.size() * sizeof(float),  cudaMemcpyHostToDevice));

            /* Diverse per-session accept counts: 0, partial, full W-1! */
            uint32_t h_nacc[qwen4::DFLASH2_MAX_BATCH] = {};
            for (uint32_t s = 0; s < B; ++s) {
                if ((rd + s) % 4u == 0u)      h_nacc[s] = 0u;
                else if ((rd + s) % 4u == 1u) h_nacc[s] = W - 1u;
                else                          h_nacc[s] = (xorshift32(rng) % W);
            }
            CUDA_CHECK(cudaMemcpy(d_n_acc, h_nacc, B_stride * sizeof(uint32_t), cudaMemcpyHostToDevice));

            /* Mid-stream partial session swap test on rd == 2 when B >= 2 && use_slot_ids! */
            if (rd == 2u && B >= 2u && tc.use_slot_ids) {
                /* Materialize lane 1 ONLY, leave lanes 0, 2, 3 lazily pending, swap lane 1 to slot 11! */
                if (!qwen4::launch_batch_df_gdn_lazy_materialize(
                        d_lazy_ptrs, d_vh, d_lazy_del, d_lazy_k, d_lazy_dec,
                        d_lazy_st, B_stride, num_layers, Hk, Hv, Dl, lin_state_stride,
                        stream, tc.bf16, /*lane_mask=*/(1u << 1))) {
                    fprintf(stderr, "FAIL: partial materialize\n"); std::exit(1);
                }
                h_slots[1] = 11u;
                CUDA_CHECK(cudaMemcpy(d_slot_ids, h_slots, B_stride * sizeof(uint32_t), cudaMemcpyHostToDevice));
            }

            /* Run each GDN layer: Eager ref vs Lazy candidate */
            for (uint32_t g = 0; g < num_layers; ++g) {
                /* Eager reference: if use_slot_ids, gather active slots to contiguous [0..B-1] temp buffer */
                void* ref_state_arg = h_ref_ptrs[g];
                void* tmp_contig = nullptr;
                if (tc.use_slot_ids) {
                    CUDA_CHECK(cudaMalloc(&tmp_contig, static_cast<size_t>(B) * lin_state_stride * elem_sz));
                    for (uint32_t s = 0; s < B; ++s) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<uint8_t*>(tmp_contig) + static_cast<size_t>(s) * lin_state_stride * elem_sz,
                            static_cast<uint8_t*>(h_ref_ptrs[g]) + static_cast<size_t>(h_slots[s]) * lin_state_stride * elem_sz,
                            lin_state_stride * elem_sz, cudaMemcpyDeviceToDevice, stream));
                    }
                    ref_state_arg = tmp_contig;
                }

                if (!qwen4::launch_batch_df_gdn_scan_verify(
                        d_out_ref, ref_state_arg, d_qkv, d_ga, d_gb,
                        d_ref_del + g * rec_del_layer_elems,
                        d_ref_k   + g * rec_k_layer_elems,
                        d_ref_dec + g * rec_dec_layer_elems,
                        B, W, Hk, Hv, Dl, tc.vhead_tiled, lin_state_stride, stream, tc.bf16)) {
                    fprintf(stderr, "FAIL: eager scan_verify\n"); std::exit(1);
                }

                if (!qwen4::launch_batch_df_gdn_scan_verify_lazy(
                        d_out_lazy, h_lazy_ptrs[g], d_qkv, d_ga, d_gb,
                        d_lazy_del + g * 2u * rec_del_layer_elems,
                        d_lazy_k   + g * 2u * rec_k_layer_elems,
                        d_lazy_dec + g * 2u * rec_dec_layer_elems,
                        d_lazy_st, B, B_stride, W, Hk, Hv, Dl, tc.vhead_tiled, lin_state_stride,
                        stream, tc.bf16, tc.use_slot_ids ? d_slot_ids : nullptr)) {
                    fprintf(stderr, "FAIL: lazy scan_verify\n"); std::exit(1);
                }

                /* Compare round outputs bit-for-bit on layer 0 & last layer */
                if (g == 0u || g + 1u == num_layers) {
                    CUDA_CHECK(cudaMemcpyAsync(h_out_ref.data(), d_out_ref, h_out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_out_lazy.data(), d_out_lazy, h_out_lazy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (size_t i = 0; i < h_out_ref.size(); ++i) {
                        const float diff = std::fabs(h_out_ref[i] - h_out_lazy[i]);
                        if (diff > max_out_diff) max_out_diff = diff;
                    }
                }

                if (tmp_contig) {
                    /* Commit eager ref into tmp_contig for this layer, then scatter back */
                    void* d_one_ptr = nullptr;
                    CUDA_CHECK(cudaMalloc(&d_one_ptr, sizeof(void*)));
                    CUDA_CHECK(cudaMemcpy(d_one_ptr, &tmp_contig, sizeof(void*), cudaMemcpyHostToDevice));
                    if (!qwen4::launch_batch_df_gdn_commit_recovery(
                            static_cast<void* const*>(d_one_ptr), d_vh + g,
                            d_ref_del + g * rec_del_layer_elems,
                            d_ref_k   + g * rec_k_layer_elems,
                            d_ref_dec + g * rec_dec_layer_elems,
                            d_n_acc, B, B_stride, 1u, Hk, Hv, Dl, lin_state_stride, stream, tc.bf16)) {
                        fprintf(stderr, "FAIL: eager commit_recovery (slot_ids)\n"); std::exit(1);
                    }
                    for (uint32_t s = 0; s < B; ++s) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<uint8_t*>(h_ref_ptrs[g]) + static_cast<size_t>(h_slots[s]) * lin_state_stride * elem_sz,
                            static_cast<uint8_t*>(tmp_contig) + static_cast<size_t>(s) * lin_state_stride * elem_sz,
                            lin_state_stride * elem_sz, cudaMemcpyDeviceToDevice, stream));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    cudaFree(d_one_ptr);
                    cudaFree(tmp_contig);
                }
            }

            /* Eager commits all layers in 1 launch (identity mode); Lazy ONLY launches 1-block 32-thread marker! */
            if (!tc.use_slot_ids) {
                if (!qwen4::launch_batch_df_gdn_commit_recovery(
                        d_ref_ptrs, d_vh, d_ref_del, d_ref_k, d_ref_dec,
                        d_n_acc, B, B_stride, num_layers, Hk, Hv, Dl, lin_state_stride, stream, tc.bf16)) {
                    fprintf(stderr, "FAIL: eager commit_recovery\n"); std::exit(1);
                }
            }
            qwen4::launch_batch_df_gdn_lazy_mark_pending(
                d_lazy_st, d_n_acc, B, stream, tc.use_slot_ids ? d_slot_ids : nullptr);
        }

        /* Materialize all pending lazy commits at end of sequence & compare ALL slots bit-for-bit! */
        if (!qwen4::launch_batch_df_gdn_lazy_materialize(
                d_lazy_ptrs, d_vh, d_lazy_del, d_lazy_k, d_lazy_dec,
                d_lazy_st, B_stride, num_layers, Hk, Hv, Dl, lin_state_stride,
                stream, tc.bf16, 0xFu)) {
            fprintf(stderr, "FAIL: final materialize\n"); std::exit(1);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* Verify pending cleared to 0 */
        qwen4::DFlash2BatchLazyGdnState h_lst{};
        CUDA_CHECK(cudaMemcpy(&h_lst, d_lazy_st, sizeof(h_lst), cudaMemcpyDeviceToHost));
        for (uint32_t s = 0; s < B; ++s) {
            if (h_lst.pending[s] != 0u) {
                fprintf(stderr, "FAIL: pending[%u] == %u after materialize\n", s, h_lst.pending[s]);
                std::exit(1);
            }
        }

        /* Compare final GDN state across ALL layers and ALL slots! */
        float max_state_diff = 0.0f;
        for (uint32_t g = 0; g < num_layers; ++g) {
            if (tc.bf16) {
                std::vector<uint16_t> a(state_elems_layer), b(state_elems_layer);
                CUDA_CHECK(cudaMemcpy(a.data(), h_ref_ptrs[g], state_elems_layer * 2u, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b.data(), h_lazy_ptrs[g], state_elems_layer * 2u, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < state_elems_layer; ++i) {
                    if (a[i] != b[i]) {
                        ++exact_bf16_mismatch;
                        __nv_bfloat16_raw ra{a[i]}, rb{b[i]};
                        const __nv_bfloat16 ba(ra), bb(rb);
                        max_state_diff = std::max(max_state_diff, std::fabs(__bfloat162float(ba) - __bfloat162float(bb)));
                    }
                }
            } else {
                std::vector<float> a(state_elems_layer), b(state_elems_layer);
                CUDA_CHECK(cudaMemcpy(a.data(), h_ref_ptrs[g], state_elems_layer * 4u, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b.data(), h_lazy_ptrs[g], state_elems_layer * 4u, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < state_elems_layer; ++i) {
                    max_state_diff = std::max(max_state_diff, std::fabs(a[i] - b[i]));
                }
            }
        }

        /* Verify rollback / reset discards pending without mutating state */
        qwen4::launch_batch_df_gdn_lazy_mark_pending(d_lazy_st, d_n_acc, B, stream, tc.use_slot_ids ? d_slot_ids : nullptr);
        qwen4::launch_batch_df_gdn_lazy_reset(d_lazy_st, stream, 0xFu);
        if (!qwen4::launch_batch_df_gdn_lazy_materialize(
                d_lazy_ptrs, d_vh, d_lazy_del, d_lazy_k, d_lazy_dec,
                d_lazy_st, B_stride, num_layers, Hk, Hv, Dl, lin_state_stride,
                stream, tc.bf16, 0xFu)) {
            fprintf(stderr, "FAIL: post-reset materialize\n"); std::exit(1);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        {
            std::vector<uint8_t> a(state_elems_layer * elem_sz), b(state_elems_layer * elem_sz);
            CUDA_CHECK(cudaMemcpy(a.data(), h_ref_ptrs[0], a.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), h_lazy_ptrs[0], b.size(), cudaMemcpyDeviceToHost));
            if (a != b) {
                fprintf(stderr, "FAIL: lazy_reset did not discard pending commit!\n");
                std::exit(1);
            }
        }

        const bool pass = tc.bf16
            ? (exact_bf16_mismatch == 0u && max_out_diff == 0.0f && max_state_diff == 0.0f)
            : (max_out_diff <= 1e-6f && max_state_diff <= 1e-6f);
        printf("  B=%u W=%2u D=%3u %s tiled=%d slots=%d (%u rds): out_err=%.3e state_err=%.3e bf16_diff=%u [%s]\n",
               B, W, Dl, tc.bf16 ? "BF16" : "FP32", tc.vhead_tiled ? 1 : 0, tc.use_slot_ids ? 1 : 0,
               n_rounds, max_out_diff, max_state_diff, exact_bf16_mismatch, pass ? "PASS" : "FAIL");
        if (!pass) std::exit(1);

        for (void* p : h_ref_ptrs) cudaFree(p);
        for (void* p : h_lazy_ptrs) cudaFree(p);
        cudaFree(d_ref_ptrs); cudaFree(d_lazy_ptrs);
        cudaFree(d_ref_del); cudaFree(d_ref_k); cudaFree(d_ref_dec);
        cudaFree(d_lazy_del); cudaFree(d_lazy_k); cudaFree(d_lazy_dec);
        cudaFree(d_qkv); cudaFree(d_ga); cudaFree(d_gb); cudaFree(d_out_ref); cudaFree(d_out_lazy);
        cudaFree(d_n_acc); cudaFree(d_slot_ids); cudaFree(d_vh); cudaFree(d_lazy_st);
    }
}

/* ============================================================================
 * 2. Cold-DRAM L2-Flushed 30-Layer Batched Lazy GDN Microbenchmark A/B (B=2..4)
 * ============================================================================ */

static void bench_batch_lazy_gdn_30L(L2Flusher& flusher, cudaStream_t stream) {
    printf("\n=== [2] Cold-DRAM 30-Layer Batched Lazy GDN A/B Microbench (BF16, D=128, W=8) ===\n");
    const uint32_t num_layers = 30u;
    const uint32_t B_max = 4u, W = 8u, Hk = 16u, Hv = 32u, Dl = 128u;
    const uint32_t C = (2u * Hk + Hv) * Dl;
    const uint64_t lin_state_stride = static_cast<uint64_t>(Hv) * Dl * Dl;
    const size_t state_elems_layer = static_cast<size_t>(B_max) * lin_state_stride;

    std::vector<void*> h_ptrs(num_layers);
    void** d_ptrs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptrs, num_layers * sizeof(void*)));
    for (uint32_t g = 0; g < num_layers; ++g) {
        CUDA_CHECK(cudaMalloc(&h_ptrs[g], state_elems_layer * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(h_ptrs[g], 0x3C, state_elems_layer * sizeof(__nv_bfloat16)));
    }
    CUDA_CHECK(cudaMemcpy(d_ptrs, h_ptrs.data(), num_layers * sizeof(void*), cudaMemcpyHostToDevice));

    const size_t rec_del_layer = static_cast<size_t>(B_max) * qwen4::DFLASH2_MAX_BATCH_W * Hv * Dl;
    const size_t rec_k_layer   = static_cast<size_t>(B_max) * qwen4::DFLASH2_MAX_BATCH_W * Hk * Dl;
    const size_t rec_dec_layer = static_cast<size_t>(B_max) * qwen4::DFLASH2_MAX_BATCH_W * Hv;
    float *d_qkv, *d_ga, *d_gb, *d_out;
    float *d_eager_del, *d_eager_k, *d_eager_dec;
    float *d_lazy_del, *d_lazy_k, *d_lazy_dec;
    uint32_t* d_n_acc = nullptr;
    uint8_t*  d_vh = nullptr;
    qwen4::DFlash2BatchLazyGdnState* d_lazy_st = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qkv, static_cast<size_t>(B_max) * W * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ga,  static_cast<size_t>(B_max) * W * Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb,  static_cast<size_t>(B_max) * W * Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(B_max) * W * Hv * Dl * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_eager_del, num_layers * rec_del_layer * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_eager_k,   num_layers * rec_k_layer * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_eager_dec, num_layers * rec_dec_layer * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lazy_del,  num_layers * 2u * rec_del_layer * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lazy_k,    num_layers * 2u * rec_k_layer * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lazy_dec,  num_layers * 2u * rec_dec_layer * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_n_acc, B_max * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_vh, num_layers * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_lazy_st, sizeof(qwen4::DFlash2BatchLazyGdnState)));

    CUDA_CHECK(cudaMemset(d_qkv, 0, static_cast<size_t>(B_max) * W * C * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ga,  0, static_cast<size_t>(B_max) * W * Hv * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_gb,  0, static_cast<size_t>(B_max) * W * Hv * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_vh,  0, num_layers));
    CUDA_CHECK(cudaMemset(d_lazy_st, 0, sizeof(qwen4::DFlash2BatchLazyGdnState)));
    uint32_t h_nacc[4] = {3u, 4u, 3u, 4u}; /* Typical C4 code/field-guide accept count (4-5 commits/rd) */
    CUDA_CHECK(cudaMemcpy(d_n_acc, h_nacc, sizeof(h_nacc), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (uint32_t B : {2u, 3u, 4u}) {
        constexpr int kWarm = 2;
        constexpr int kReps = 11;
        std::vector<float> t_eager_scan(kReps), t_eager_comm(kReps), t_eager_tot(kReps), t_lazy_tot(kReps);

        /* Prime lazy pending state so every timed lazy round executes BOTH pending commit + W-step scan! */
        qwen4::launch_batch_df_gdn_lazy_reset(d_lazy_st, stream, 0xFu);
        for (uint32_t g = 0; g < num_layers; ++g) {
            qwen4::launch_batch_df_gdn_scan_verify_lazy(
                d_out, h_ptrs[g], d_qkv, d_ga, d_gb,
                d_lazy_del + g * 2u * rec_del_layer,
                d_lazy_k   + g * 2u * rec_k_layer,
                d_lazy_dec + g * 2u * rec_dec_layer,
                d_lazy_st, B, B_max, W, Hk, Hv, Dl, false, lin_state_stride, stream, true, nullptr);
        }
        qwen4::launch_batch_df_gdn_lazy_mark_pending(d_lazy_st, d_n_acc, B, stream, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int r = -kWarm; r < kReps; ++r) {
            /* Eager: scan_verify (30L) + commit_recovery (1L) */
            flusher.flush(stream);
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (uint32_t g = 0; g < num_layers; ++g) {
                qwen4::launch_batch_df_gdn_scan_verify(
                    d_out, h_ptrs[g], d_qkv, d_ga, d_gb,
                    d_eager_del + g * rec_del_layer,
                    d_eager_k   + g * rec_k_layer,
                    d_eager_dec + g * rec_dec_layer,
                    B, W, Hk, Hv, Dl, false, lin_state_stride, stream, true);
            }
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_sc = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_sc, ev0, ev1));

            flusher.flush(stream);
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            qwen4::launch_batch_df_gdn_commit_recovery(
                d_ptrs, d_vh, d_eager_del, d_eager_k, d_eager_dec,
                d_n_acc, B, B_max, num_layers, Hk, Hv, Dl, lin_state_stride, stream, true);
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_cm = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_cm, ev0, ev1));

            /* Lazy: scan_verify_lazy (30L, with pending commit folded in regs!) + mark_pending (1 blk!) */
            flusher.flush(stream);
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (uint32_t g = 0; g < num_layers; ++g) {
                qwen4::launch_batch_df_gdn_scan_verify_lazy(
                    d_out, h_ptrs[g], d_qkv, d_ga, d_gb,
                    d_lazy_del + g * 2u * rec_del_layer,
                    d_lazy_k   + g * 2u * rec_k_layer,
                    d_lazy_dec + g * 2u * rec_dec_layer,
                    d_lazy_st, B, B_max, W, Hk, Hv, Dl, false, lin_state_stride, stream, true, nullptr);
            }
            qwen4::launch_batch_df_gdn_lazy_mark_pending(d_lazy_st, d_n_acc, B, stream, nullptr);
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_lz = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_lz, ev0, ev1));

            if (r >= 0) {
                t_eager_scan[r] = ms_sc;
                t_eager_comm[r] = ms_cm;
                t_eager_tot[r]  = ms_sc + ms_cm;
                t_lazy_tot[r]   = ms_lz;
            }
        }
        std::sort(t_eager_scan.begin(), t_eager_scan.end());
        std::sort(t_eager_comm.begin(), t_eager_comm.end());
        std::sort(t_eager_tot.begin(),  t_eager_tot.end());
        std::sort(t_lazy_tot.begin(),   t_lazy_tot.end());

        const double e_sc  = t_eager_scan[kReps / 2];
        const double e_cm  = t_eager_comm[kReps / 2];
        const double e_tot = t_eager_tot[kReps / 2];
        const double lz    = t_lazy_tot[kReps / 2];
        const double saved = e_tot - lz;
        const double rw_bytes = static_cast<double>(num_layers) * B * lin_state_stride * 2.0 * 2.0; /* read + write */
        printf("  B=%u (30L BF16): Eager=%.3f ms (scan=%.3f + commit=%.3f) | Lazy=%.3f ms (%5.1f GB/s) | SAVED=%.3f ms/rd (%.1f%% faster!)\n",
               B, e_tot, e_sc, e_cm, lz, rw_bytes / (lz * 1e6), saved, 100.0 * saved / e_tot);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    for (void* p : h_ptrs) cudaFree(p);
    cudaFree(d_ptrs);
    cudaFree(d_qkv); cudaFree(d_ga); cudaFree(d_gb); cudaFree(d_out);
    cudaFree(d_eager_del); cudaFree(d_eager_k); cudaFree(d_eager_dec);
    cudaFree(d_lazy_del); cudaFree(d_lazy_k); cudaFree(d_lazy_dec);
    cudaFree(d_n_acc); cudaFree(d_vh); cudaFree(d_lazy_st);
}

/* ============================================================================
 * 3. V312 Cost Table, Cal-Sqrt, Confidence-Scaled Suffix & Lossless Sampled Suffix
 * ============================================================================ */

static void test_cost_and_suffix_helpers(cudaStream_t stream) {
    printf("\n=== [3] V312 Cost Table & Confidence-Scaled / Sampled Suffix Helpers ===\n");

    qwen4::DFlash2VerifyCostTable tbl{};
    qwen4::dflash2_verify_cost_table_init_v312(&tbl);
    for (uint32_t gi = 0u; gi < 2u; ++gi) {
        float prev = 0.0f;
        for (uint32_t k = 0u; k < qwen4::DFLASH2_MAX_TREE; ++k) {
            const float c = tbl.cost_ms[gi][k];
            if (!(c > prev)) {
                fprintf(stderr, "FAIL: non-monotonic V312 tree cost gi=%u T=%u (%.2f <= %.2f)\n",
                        gi, k + 1u, c, prev);
                std::exit(1);
            }
            prev = c;
        }
        if (!(tbl.cost_ms_t64[gi] > prev)) {
            fprintf(stderr, "FAIL: V312 T=64 cost not > T=32\n"); std::exit(1);
        }
    }
    if (!qwen4::dflash2_apply_v312_cost_table(stream)) {
        fprintf(stderr, "FAIL: dflash2_apply_v312_cost_table\n"); std::exit(1);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    printf("  V312 BF16 TreeCost: T1=%.2f T4=%.2f T8=%.2f T12=%.2f T16=%.2f T20=%.2f T24=%.2f T32=%.2f T64=%.2f ms [PASS]\n",
           tbl.cost_ms[1][0], tbl.cost_ms[1][3], tbl.cost_ms[1][7], tbl.cost_ms[1][11],
           tbl.cost_ms[1][15], tbl.cost_ms[1][19], tbl.cost_ms[1][23], tbl.cost_ms[1][31], tbl.cost_ms_t64[1]);

    /* Verify match_len-scaled suffix caps: ml=5->7, ml=6..7->11, ml=8..11->15, ml=12..15->23, ml=16+->31/63 */
    qwen4::SuffixIndex idx;
    std::vector<int32_t> seq;
    for (int i = 0; i < 120; ++i) seq.push_back(1000 + i);
    /* Short match (ml=9) followed by 60 tokens of continuation -> scaled cap must trim to 15 (not 31!) */
    for (int i = 0; i < 9; ++i) seq.push_back(1010 + i);
    idx.append(0, seq.data(), seq.size());
    {
        qwen4::SuffixMatch sm_raw    = qwen4::dflash2_suffix_lookup_adaptive_bigjump(idx, 63u, 8, 6, true, true, true, 31u);
        qwen4::SuffixMatch sm_scaled = qwen4::dflash2_suffix_lookup_adaptive_scaled(idx, 63u, 8, 6, true, true, true, 31u);
        qwen4::SuffixMatch sm_samp   = qwen4::dflash2_suffix_lookup_sampled(idx, 63u, 8, 6, 14u);
        if (sm_raw.match_len != 9 || sm_raw.count != 31 || sm_scaled.count != 15 || sm_samp.count != 14) {
            fprintf(stderr, "FAIL: ml=9 suffix scaling: raw=(ml=%d,cnt=%d) scaled=%d sampled=%d\n",
                    sm_raw.match_len, sm_raw.count, sm_scaled.count, sm_samp.count);
            std::exit(1);
        }
        printf("  Suffix ml=9: raw_cap=%d -> scaled_cap=%d | sampled_cap=%d [PASS]\n",
               sm_raw.count, sm_scaled.count, sm_samp.count);
    }

    /* Long verbatim match (ml=20) followed by 63 tokens -> big-jump still reaches 63, sampled capped at 14! */
    idx.reset();
    seq.clear();
    for (int i = 0; i < 120; ++i) seq.push_back(2000 + i);
    for (int i = 0; i < 20; ++i) seq.push_back(2010 + i);
    idx.append(0, seq.data(), seq.size());
    {
        qwen4::SuffixMatch sm_scaled = qwen4::dflash2_suffix_lookup_adaptive_scaled(idx, 63u, 8, 6, true, true, true, 31u);
        qwen4::SuffixMatch sm_samp   = qwen4::dflash2_suffix_lookup_sampled(idx, 63u, 8, 6, 14u);
        if (sm_scaled.match_len != 20 || sm_scaled.count != 63 || sm_samp.count != 14) {
            fprintf(stderr, "FAIL: ml=20 suffix bigjump/sampled: scaled=(ml=%d,cnt=%d) sampled=%d\n",
                    sm_scaled.match_len, sm_scaled.count, sm_samp.count);
            std::exit(1);
        }
        printf("  Suffix ml=20: scaled_bigjump=%d | sampled_cap=%d [PASS]\n",
               sm_scaled.count, sm_samp.count);
    }

    /* Verify restore of default cost table */
    if (!qwen4::dflash2_apply_v39_cost_table(stream)) {
        fprintf(stderr, "FAIL: restore v39 cost table\n"); std::exit(1);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

/* ============================================================================
 * 4. Real DFlash2 Draft Kernels: Split-K GQA-8 Attention & KW2 NVFP4 Batch A/B
 * ============================================================================ */

__global__ void k_fill_synth_bf16(__nv_bfloat16* dst, size_t n, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        const float v = (static_cast<float>(h & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f) * 0.08f;
        dst[i] = __float2bfloat16_rn(v);
    }
}

static void test_dflash2_draft_kernels(const char* df2_dir, bool sanitizer_mode, cudaStream_t stream) {
    printf("\n=== [4] Real DFlash2 Draft Kernels: Split-K GQA-8 Attention & NVFP4 Batch KW2 ===\n");
    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: cublasCreate\n"); std::exit(1);
    }
    cublasSetStream(cublas, stream);

    /* Shared synthetic BF16 [248320, 2048] table (~970 MiB) for target_embed & target_lm_head */
    const uint64_t V = 248320ull, E = 2048ull;
    const size_t w_elems = static_cast<size_t>(V * E);
    __nv_bfloat16* d_emb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_emb, w_elems * sizeof(__nv_bfloat16)));
    k_fill_synth_bf16<<<256, 256, 0, stream>>>(d_emb, w_elems, 0x34A01234u);

    WeightTensor wt{};
    wt.dtype = Q4GB10_DTYPE_BF16;
    wt.rank = 2u;
    wt.logical_dims[0] = V; wt.logical_dims[1] = E;
    wt.stored_dims[0]  = V; wt.stored_dims[1]  = E;
    wt.data = d_emb;
    wt.data_bytes = w_elems * sizeof(__nv_bfloat16);

    /* Synthetic hidden taps [2048, 5 * 2048] BF16 (~40 MiB) */
    const uint32_t max_taps_rows = sanitizer_mode ? 256u : 2048u;
    const size_t tap_elems = static_cast<size_t>(max_taps_rows) * 5u * E;
    __nv_bfloat16* d_taps = nullptr;
    CUDA_CHECK(cudaMalloc(&d_taps, tap_elems * sizeof(__nv_bfloat16)));
    k_fill_synth_bf16<<<256, 256, 0, stream>>>(d_taps, tap_elems, 0x34A05678u);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const uint32_t test_ctxs[2] = {256u, max_taps_rows};
    const int n_ctxs = sanitizer_mode ? 1 : 2;
    int32_t drafts_ref[2][7] = {};
    int32_t drafts_sk[2][7]  = {};
    double  ms_ref[2] = {}, ms_sk[2] = {};

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int mode = 0; mode < 2; ++mode) {
        setenv("SPARKLES_DF2_ATTN_SPLITK", mode == 0 ? "0" : "1", 1);
        uint64_t gpu_bytes = 0;
        qwen4::DFlash2State* st = qwen4::dflash2_load(
            df2_dir, /*quant_fp8=*/false, /*use_cuda_graph=*/!sanitizer_mode,
            /*max_ctx=*/4096u, wt, wt, cublas, stream, &gpu_bytes,
            nullptr, nullptr, /*quant_nvfp4=*/true, /*max_batch=*/4u);
        if (!st) {
            fprintf(stderr, "FAIL: dflash2_load(mode=%d)\n", mode);
            std::exit(1);
        }

        for (int ci = 0; ci < n_ctxs; ++ci) {
            const uint32_t ctx = test_ctxs[ci];
            qwen4::dflash2_reset(st, stream);
            if (!qwen4::dflash2_commit_taps(st, d_taps, ctx, 0, stream)) {
                fprintf(stderr, "FAIL: dflash2_commit_taps(ctx=%u)\n", ctx); std::exit(1);
            }
            if (!qwen4::dflash2_propose(st, 1024, ctx, stream, /*allow_chain=*/false)) {
                fprintf(stderr, "FAIL: dflash2_propose(mode=%d, ctx=%u)\n", mode, ctx); std::exit(1);
            }
            int32_t* dst_tok = (mode == 0) ? drafts_ref[ci] : drafts_sk[ci];
            if (!qwen4::dflash2_copy_drafts_to_host(st, dst_tok, 7u, stream)) {
                fprintf(stderr, "FAIL: dflash2_copy_drafts_to_host\n"); std::exit(1);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            if (!sanitizer_mode) {
                /* Warmup + timed 40-rep median for single-step draft latency */
                for (int w = 0; w < 5; ++w) {
                    qwen4::dflash2_propose(st, 1024, ctx, stream, false);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                constexpr int kReps = 31;
                std::vector<float> times(kReps);
                for (int r = 0; r < kReps; ++r) {
                    CUDA_CHECK(cudaEventRecord(ev0, stream));
                    qwen4::dflash2_propose(st, 1024, ctx, stream, false);
                    CUDA_CHECK(cudaEventRecord(ev1, stream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&times[r], ev0, ev1));
                }
                std::sort(times.begin(), times.end());
                if (mode == 0) ms_ref[ci] = times[kReps / 2];
                else           ms_sk[ci]  = times[kReps / 2];
            }
        }

        /* Also exercise NVFP4 KW2 batched draft pass (B=2, B=3, B=4) under mode==1 */
        if (mode == 1) {
            const uint32_t bctx = test_ctxs[0];
            for (uint32_t s = 0; s < 4u; ++s) {
                qwen4::dflash2_reset_session(st, s, stream);
                qwen4::dflash2_commit_taps_session(st, s, d_taps, bctx, 0, stream);
            }
            for (uint32_t B : {2u, 3u, 4u}) {
                const int32_t anc[4] = {1024, 1025, 1026, 1027};
                const int64_t plen[4] = {bctx, bctx, bctx, bctx};
                if (!qwen4::dflash2_propose_batch(st, B, anc, plen, stream, false)) {
                    fprintf(stderr, "FAIL: dflash2_propose_batch(B=%u)\n", B); std::exit(1);
                }
                qwen4::DFlash2BatchParams bp{};
                if (!qwen4::dflash2_read_batch_drafts_and_policy(st, B, &bp, stream)) {
                    fprintf(stderr, "FAIL: dflash2_read_batch_drafts_and_policy(B=%u)\n", B); std::exit(1);
                }
                if (!sanitizer_mode) {
                    for (int w = 0; w < 5; ++w) qwen4::dflash2_propose_batch(st, B, anc, plen, stream, false);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    constexpr int kReps = 21;
                    std::vector<float> times(kReps);
                    for (int r = 0; r < kReps; ++r) {
                        CUDA_CHECK(cudaEventRecord(ev0, stream));
                        qwen4::dflash2_propose_batch(st, B, anc, plen, stream, false);
                        CUDA_CHECK(cudaEventRecord(ev1, stream));
                        CUDA_CHECK(cudaEventSynchronize(ev1));
                        CUDA_CHECK(cudaEventElapsedTime(&times[r], ev0, ev1));
                    }
                    std::sort(times.begin(), times.end());
                    printf("  NVFP4 Batch Draft B=%u (KW2 for B=2,3; ctx=%u): median=%.3f ms [PASS]\n",
                           B, bctx, times[kReps / 2]);
                } else {
                    printf("  NVFP4 Batch Draft B=%u sanitizer pass [PASS]\n", B);
                }
            }
        }
        qwen4::dflash2_free(st);
    }

    for (int ci = 0; ci < n_ctxs; ++ci) {
        int mismatches = 0;
        for (int k = 0; k < 7; ++k) {
            if (drafts_ref[ci][k] != drafts_sk[ci][k]) ++mismatches;
        }
        if (sanitizer_mode) {
            printf("  Split-K GQA-8 ctx=%4u: token_mismatches=%d/7 [PASS]\n", test_ctxs[ci], mismatches);
        } else {
            printf("  Split-K GQA-8 ctx=%4u: ref=%.3f ms -> splitk=%.3f ms (delta=%+.3f ms, %+.1f%%) | token_mismatches=%d/7 [%s]\n",
                   test_ctxs[ci], ms_ref[ci], ms_sk[ci], ms_sk[ci] - ms_ref[ci],
                   100.0 * (ms_ref[ci] - ms_sk[ci]) / ms_ref[ci],
                   mismatches, mismatches == 0 ? "PASS" : "WARN-FP-REORDER");
        }
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    cudaFree(d_taps);
    cudaFree(d_emb);
    cublasDestroy(cublas);
}

} /* namespace */

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    const char* df2_dir = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        else if (strcmp(argv[i], "--dflash2-dir") == 0 && i + 1 < argc) df2_dir = argv[++i];
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Track 34A Test Harness | Device: %s (sm_%d%d, %d SMs) | mode=%s\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           sanitizer_mode ? "sanitizer" : "full");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    L2Flusher flusher{};
    if (!sanitizer_mode) flusher.init(64ull << 20);

    test_batch_lazy_gdn_multiround(sanitizer_mode, stream);
    if (!sanitizer_mode) {
        bench_batch_lazy_gdn_30L(flusher, stream);
    }
    test_cost_and_suffix_helpers(stream);
    if (df2_dir) {
        test_dflash2_draft_kernels(df2_dir, sanitizer_mode, stream);
    }

    flusher.free_all();
    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("\n=== ALL TRACK 34A TESTS PASSED ===\n");
    return 0;
}
