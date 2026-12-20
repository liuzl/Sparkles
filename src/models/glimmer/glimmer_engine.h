#pragma once
/*
 * Internal SM121 Engine Structures shared between glimmer_loader.cu and glimmer_engine.cu.
 */

#include "core/suffix_draft.h"
#include "core/vmm_slab.h"
#include "glimmer_config.h"
#include "glimmer_dflash2.h"
#include "glimmer_kernels.h"
#include "glimmer_vision.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

struct GlimmerLayerWeights {
    GlimmerLayerType                     layer_type               = GLIMMER_LAYER_SLIDING_ATTN;
    uint32_t                             kind_layer_idx           = 0u; /* Index in full-attn or SWA pool */
    float                                rope_theta               = 0.0f;
    const double*                        d_inv_freq_f64           = nullptr; /* nullptr => NoPE */

    __nv_bfloat16*                       input_layernorm          = nullptr; /* [H] centered (1+w) */
    __nv_bfloat16*                       post_attention_layernorm = nullptr; /* [H] centered (1+w) */
    __nv_bfloat16*                       pre_feedforward_layernorm = nullptr; /* [H] centered (1+w) */
    __nv_bfloat16*                       post_feedforward_layernorm = nullptr; /* [H] centered (1+w) */

    sparkles::glimmer::GlimmerLinearWeight qkvg_proj{};                      /* [2*Q_dim + 2*KV_dim, H] */
    sparkles::glimmer::GlimmerLinearWeight o_proj{};                         /* [H, Q_dim] */
    sparkles::glimmer::GlimmerLinearWeight gate_up_proj{};                   /* [2*I, H] */
    sparkles::glimmer::GlimmerLinearWeight down_proj{};                      /* [H, I] */
};

struct GlimmerStateSnapshot {
    uint32_t       saved_pos      = 0u;
    uint32_t       num_swa_layers = 0u;
    uint32_t       sliding_window = 0u;
    uint32_t       kv_dim         = 0u;
    __nv_bfloat16* d_swa_k        = nullptr; /* [num_swa_layers, sliding_window, kv_dim] */
    __nv_bfloat16* d_swa_v        = nullptr;

    /* Optional DFlash-2 context KV ring snapshot (managed via glimmer_engine_dflash2_*_snapshot_ext) */
    bool                 has_dflash2    = false;
    uint32_t             df2_pos        = 0u;
    size_t               df2_ring_bytes = 0u;
    void*                d_df2_kv_ring  = nullptr;

    /* CPU-only token history prefix snapshot for exact SuffixIndex restore/truncation */
    std::vector<int32_t> suffix_tokens;
};

struct GlimmerDecodeGraphSlot {
    cudaGraph_t     graph  = nullptr;
    cudaGraphExec_t exec   = nullptr;
    bool            failed = false;
};

struct GlimmerDecodeGraphCache {
    static constexpr uint32_t MAX_GRAPH_B = 16u;
    /* mode 0 = full exact lm_head + sampler; mode 1 = 2-stage Q2 greedy lm_head */
    GlimmerDecodeGraphSlot decode[2][MAX_GRAPH_B + 1u]{};
    /* Full-step B=1 greedy Q2 target verify CUDA Graph indexed by W in [2..16] */
    GlimmerDecodeGraphSlot verify_q2[MAX_GRAPH_B + 1u]{};
    cudaStream_t           capture_stream = nullptr;
    bool                   in_warmup      = false;
};

struct GlimmerEngine {
    std::string           model_dir;
    GlimmerModelConfig    cfg{};
    GlimmerRuntimeOptions opts{};

    GlimmerVisionModule*  vision      = nullptr;

    cudaStream_t          stream      = nullptr;
    cublasHandle_t        cublas      = nullptr;
    void*                 d_cublas_ws = nullptr;
    size_t                cublas_ws_bytes = 0u;

    /* Owned GPU allocations freed in glimmer_engine_free() */
    std::vector<void*>    owned_gpu_allocs;
    size_t                gpu_weight_bytes  = 0u;
    size_t                gpu_scratch_bytes = 0u;

    /* Weights */
    GlimmerWeightFormat                embed_format    = GLIMMER_WEIGHT_BF16;
    __nv_bfloat16*                     d_embed_tokens  = nullptr; /* BF16 [V, H] */
    uint8_t*                           d_embed_nvfp4_w = nullptr; /* NVFP4 U8 [V, H/2] */
    uint8_t*                           d_embed_nvfp4_s = nullptr; /* NVFP4 F8_E4M3 [V, H/16] */
    float                              embed_nvfp4_s2  = 1.0f;    /* NVFP4 F32 weight_scale_2 */
    __nv_bfloat16*                     d_final_norm    = nullptr; /* [H] standard (w) */
    sparkles::glimmer::GlimmerLinearWeight lm_head{};             /* [V, H] */
    std::vector<GlimmerLayerWeights>   layers;
    std::unordered_map<uint32_t, double*> rope_inv_freq_tables;  /* key: float bits of theta */

    /* Demand-paged KV cache backed by sparkles::VmmSlab (zero libcuda.so DT_NEEDED) */
    uint32_t              num_full_layers   = 0u;
    uint32_t              num_swa_layers    = 0u;
    uint32_t              max_pages_per_seq = 0u;
    uint32_t              kv_pool_pages     = 0u;
    uint32_t              max_M             = 0u;
    sparkles::VmmSlab     full_k_slab;
    sparkles::VmmSlab     full_v_slab;
    sparkles::VmmSlab     swa_k_slab;
    sparkles::VmmSlab     swa_v_slab;

    /* Session state & page tables */
    std::vector<uint32_t> h_session_pos;
    std::vector<int32_t>  h_page_tables; /* [max_batch * max_pages_per_seq] */
    int32_t*              d_page_tables = nullptr;

    /* Activation & decode scratch buffers */
    int32_t*              d_tok_in        = nullptr; /* [max_M] */
    uint32_t*             d_slot_in       = nullptr; /* [max_batch] */
    uint32_t*             d_pos_in        = nullptr; /* [max_M] */
    __nv_bfloat16*        d_x             = nullptr; /* [max_M, H] */
    __nv_bfloat16*        d_x_norm        = nullptr; /* [max_M, H] */
    __nv_bfloat16*        d_sub_out       = nullptr; /* [max_M, H] */
    __nv_bfloat16*        d_qkvg          = nullptr; /* [max_M, 2*Q_dim + 2*KV_dim] */
    __nv_bfloat16*        d_q             = nullptr; /* [max_M, Q_dim] */
    __nv_bfloat16*        d_k             = nullptr; /* [max_M, KV_dim] */
    __nv_bfloat16*        d_v             = nullptr; /* [max_M, KV_dim] */
    __nv_bfloat16*        d_g             = nullptr; /* [max_M, Q_dim] */
    __nv_bfloat16*        d_attn_out      = nullptr; /* [max_M, Q_dim] */
    __nv_bfloat16*        d_mlp_gate_up   = nullptr; /* [max_M, 2*I] */
    __nv_bfloat16*        d_mlp_act       = nullptr; /* [max_M, I] */

    /* Reusable NVFP4 -> BF16 dequant tile scratch (strictly <= 256 MiB, allocated only for NVFP4 models) */
    __nv_bfloat16*        d_dequant_scratch     = nullptr;
    size_t                dequant_scratch_elems = 0u;

    /* Native SM121 2-Term NVFP4 Early-TMA Dense Prefill scratch (~38 MiB total, zero extra weight VRAM) */
    uint8_t*              d_nvfp4_act_scratch   = nullptr;
    size_t                nvfp4_act_scratch_bytes = 0u;
    uint2*                d_wsf_T_scratch       = nullptr;
    size_t                wsf_T_scratch_elems   = 0u;
    uint32_t*             d_tma_bm_done         = nullptr;
    uint32_t              tma_bm_done_elems     = 0u;
    bool                  tma_prefill_ready     = false;

    /* Exact 2-Stage Q2 Greedy lm_head table & CUDA-Graph-capture-safe workspace */
    static constexpr uint32_t kQ2MaxCandidates  = 2048u;
    bool                  q2_ready              = false;
    uint32_t              q2_max_T              = 0u;
    uint32_t*             d_q2_codes            = nullptr;
    void*                 d_q2_meta             = nullptr;
    void*                 d_q2_ws               = nullptr;
    size_t                q2_ws_bytes           = 0u;
    uint32_t*             d_q2_fallback_flags   = nullptr;
    std::atomic<uint64_t> q2_fallback_count{0ull};

    /* Full-Step Decode CUDA Graphs (pre-captured in warmup_serving_graphs -> lazy_graph_captures == 0) */
    GlimmerDecodeGraphCache decode_graphs{};
    std::atomic<uint64_t>   lazy_graph_captures{0ull};

    /* Pre-allocated host staging vectors for zero-alloc decode graph replay */
    std::vector<uint32_t>              h_decode_pos;
    std::vector<GlimmerSamplingParams> h_decode_sp;
    std::vector<uint32_t>              h_q2_fallback_flags;

    /* Device-parameterized B=1 speculative verify CUDA Graph staging buffers */
    uint32_t*             d_verify_pos0         = nullptr; /* [1] start_pos for verify graph */
    int32_t*              d_verify_toks         = nullptr; /* [16] verify token IDs [cur_tok, draft_0..14] */
    uint32_t*             d_verify_slots        = nullptr; /* [16] zero-initialized slot 0 IDs */
    uint32_t*             d_verify_pos          = nullptr; /* [16] filled in-graph as *d_verify_pos0 + t */

    /* Hybrid per-session CPU SuffixIndex speculative drafter (0 GPU bytes) */
    std::vector<sparkles::SuffixIndex>   suffix_indices;
    std::vector<std::vector<int32_t>>    h_session_tokens;
    std::atomic<uint64_t>                suffix_hits{0ull};
    std::atomic<uint64_t>                suffix_accepted{0ull};

    /* Split-KV decode scratch */
    float*                d_split_o       = nullptr; /* [max_batch, Hq, MAX_SPLITS, D] */
    float*                d_split_m       = nullptr; /* [max_batch, Hq, MAX_SPLITS] */
    float*                d_split_l       = nullptr; /* [max_batch, Hq, MAX_SPLITS] */

    /* Logits, sampling & logprob scratch */
    float*                d_logits        = nullptr; /* [max_batch, V] per-slot last logits */
    float*                d_logits_tmp    = nullptr; /* [max_batch, V] batch decode scratch */
    GlimmerSamplingParams* d_sample_params = nullptr; /* [max_batch] */
    int32_t*              d_sample_out    = nullptr; /* [max_batch] */
    uint32_t*             d_seen_masks    = nullptr; /* [max_batch, mask_words] */
    uint32_t              mask_words      = 0u;
    int32_t*              d_lp_targets    = nullptr; /* [max_batch] */
    float*                d_lp_out        = nullptr; /* [max_batch] */

    /* DFlash-2 speculative drafter & verification scratch */
    static constexpr uint32_t kDf2MaxTargetLayers = 64u;
    static constexpr uint32_t kDf2MaxSnapshots    = 32u;
    std::unique_ptr<sparkles::glimmer::GlimmerDFlash2Model> dflash2;
    uint32_t              df2_draft_len            = 0u;
    uint32_t              df2_batch_cap            = 0u;
    uint32_t              df2_max_tap_rows         = 0u;
    uint32_t              df2_max_verify_rows      = 0u;
    uint32_t              df2_snap_allocs          = 0u;
    int32_t               df2_layer_to_tap[kDf2MaxTargetLayers]{};
    std::vector<uint32_t> dflash2_ctx_pos;           /* [max_batch] */
    std::vector<uint8_t>  dflash2_slot_valid;        /* [max_batch] */

    __nv_bfloat16*        d_df2_taps               = nullptr; /* [df2_max_tap_rows, num_taps * H] */
    float*                d_df2_verify_logits      = nullptr; /* [df2_max_verify_rows, V] */
    __nv_bfloat16*        d_df2_spec_swa_k         = nullptr; /* [num_swa_layers, df2_max_verify_rows, KV_dim] */
    __nv_bfloat16*        d_df2_spec_swa_v         = nullptr; /* [num_swa_layers, df2_max_verify_rows, KV_dim] */
    sparkles::glimmer::GlimmerDFlash2DraftDist* d_df2_packed_dists = nullptr; /* [df2_batch_cap * 8] */

    bool dflash2_loaded() const {
        return dflash2 != nullptr && dflash2->is_loaded();
    }

    /* Helpers */
    size_t full_kv_bytes_per_page() const {
        if (opts.kv_nvfp4) {
            const size_t bytes_per_head = (size_t)(cfg.head_dim >> 1) + (size_t)(cfg.head_dim >> 4);
            return (size_t)num_full_layers * GLIMMER_KV_PAGE_TOKENS * cfg.num_key_value_heads * bytes_per_head;
        }
        return (size_t)num_full_layers * GLIMMER_KV_PAGE_TOKENS * cfg.kv_dim() * sizeof(__nv_bfloat16);
    }

    size_t swa_kv_bytes_per_slot() const {
        return (size_t)num_swa_layers * cfg.sliding_window * cfg.kv_dim() * sizeof(__nv_bfloat16);
    }

    bool ensure_full_pages_mapped(uint32_t num_pages, cudaStream_t st) {
        if (num_full_layers == 0u || num_pages == 0u) return true;
        const size_t need = (size_t)num_pages * full_kv_bytes_per_page();
        return full_k_slab.ensure_mapped(need, st) && full_v_slab.ensure_mapped(need, st);
    }

    bool ensure_swa_slot_mapped(uint32_t sess, cudaStream_t st) {
        if (num_swa_layers == 0u || cfg.sliding_window == 0u) return true;
        const size_t need = (size_t)(sess + 1u) * swa_kv_bytes_per_slot();
        return swa_k_slab.ensure_mapped(need, st) && swa_v_slab.ensure_mapped(need, st);
    }

    bool ensure_session_kv_mapped(uint32_t sess, uint32_t target_pos, cudaStream_t st) {
        if (!ensure_swa_slot_mapped(sess, st)) return false;
        if (num_full_layers == 0u || target_pos == 0u) return true;
        const uint32_t need_logical = (target_pos + GLIMMER_KV_PAGE_TOKENS - 1u) / GLIMMER_KV_PAGE_TOKENS;
        if (need_logical > max_pages_per_seq) return false;
        const int32_t* pt = h_page_tables.data() + (size_t)sess * max_pages_per_seq;
        uint32_t max_pp = 0u;
        for (uint32_t p = 0u; p < need_logical; ++p) {
            if (pt[p] < 0 || (uint32_t)pt[p] >= kv_pool_pages) return false;
            if ((uint32_t)pt[p] > max_pp) max_pp = (uint32_t)pt[p];
        }
        return ensure_full_pages_mapped(max_pp + 1u, st);
    }

    size_t vmm_reserved_bytes() const {
        return full_k_slab.reserved() + full_v_slab.reserved() +
               swa_k_slab.reserved()  + swa_v_slab.reserved();
    }

    size_t vmm_mapped_bytes() const {
        return full_k_slab.mapped() + full_v_slab.mapped() +
               swa_k_slab.mapped()  + swa_v_slab.mapped();
    }

    bool vmm_active() const {
        return full_k_slab.using_vmm() || swa_k_slab.using_vmm();
    }

    double total_gpu_gb() const {
        const size_t df2_bytes = dflash2 ? dflash2->gpu_total_bytes() : 0u;
        const size_t vis_bytes = vision ? glimmer_vision_vram_bytes(vision) : 0u;
        const size_t total = gpu_weight_bytes + gpu_scratch_bytes + cublas_ws_bytes +
                             vmm_mapped_bytes() + df2_bytes + vis_bytes;
        return (double)total / (1024.0 * 1024.0 * 1024.0);
    }
};
