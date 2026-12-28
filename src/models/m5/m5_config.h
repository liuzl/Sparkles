#pragma once
/*
 * Bespoke SM121 Configuration & C Engine API for Mistral 5 Nano (95.2B / 6.7B active)
 * and Mistral 5 Flash (422.2B / 24.2B active) — NemotronShortcut architecture.
 *
 * Pure host header (zero __device__/__global__ code) so both CUDA TUs and plain
 * C++17 serving/tokenizer adapters compile cleanly.
 */

#include "core/sparkles_types.h"
#include "core/steering_svec.h"

#include <stddef.h>
#include <stdint.h>
#include <string>
#include <utility>
#include <vector>

/* ============================================================================
 * Compile-Time Exact Specifications for Mistral 5 Nano & Mistral 5 Flash
 * ============================================================================ */

/* Shared architectural invariants across M5 Nano & M5 Flash */
static constexpr uint32_t M5_WIDE_STREAMS       = 3u;
static constexpr uint32_t M5_ATTN_HKV           = 1u;      /* NoPE MQA */
static constexpr uint32_t M5_ATTN_HEAD_DIM      = 256u;
static constexpr uint32_t M5_SDSA_INDEX_DIM     = 128u;    /* Single-head 128-dim SDSA indexer */
static constexpr uint32_t M5_SDSA_DEFAULT_TOPK  = 2048u;
static constexpr uint32_t M5_GDP_K_DIM          = 128u;
static constexpr uint32_t M5_GDP_V_DIM          = 64u;
static constexpr uint32_t M5_GDP_CONV_K         = 4u;
static constexpr uint32_t M5_GDP_CONV_STATE_LEN = 3u;      /* K - 1 */
static constexpr uint32_t M5_GDP_HOUSEHOLDER    = 3u;      /* 3 Householder updates/token */
static constexpr uint32_t M5_N_EXP              = 512u;
static constexpr uint32_t M5_TOP_K              = 10u;
static constexpr uint32_t M5_VOCAB_SIZE         = 262144u; /* Tekken n4-v6 */
static constexpr uint32_t M5_KV_PAGE_TOKENS     = 16u;
static constexpr uint32_t M5_MTP_MAX_DEPTH       = 7u;      /* Max B==1 MTP speculative draft depth (width <= 8) */
static constexpr uint32_t M5_MTP_BATCH_MAX_DEPTH = 3u;      /* Max B>=2 batched speculative draft depth (width <= 4) */
static constexpr uint32_t M5_SUFFIX_BIGJUMP_MAX_K = 64u;    /* Wave 23C: Max B==1 linear Q2-greedy suffix big-jump verify width (K in {16, 32, 64}) */
static constexpr uint32_t M5_GDP_CKPT_MAX_SLOTS   = 8u;     /* 3 base + 5 demand-paged deep slots (stride 1/2/4/8 for K<=8/16/32/64) */

static constexpr float M5_RMS_EPS               = 1.0e-5f;
static constexpr float M5_GDP_L2_EPS            = 1.0e-6f;
static constexpr float M5_ACT_CLAMP_DEFAULT     = 16.0f;   /* relu2(16 * tanh(x / 16)) */
static constexpr float M5_ROUTED_SCALE_DEFAULT  = 3.16f;
static constexpr float M5_RETENTION_MAX_FORGET  = 0.1f;
static constexpr float M5_ATTN_INV_SQRT_D       = 0.0625f; /* 1 / sqrt(256) */
static constexpr float M5_GDP_INV_SQRT_KD       = 0.08838834764831845f; /* 1 / sqrt(128) */
static constexpr float M5_DEFAULT_MIN_P         = 0.005f;  /* Production recommended min_p */

/* Compile-time specialized traits for Mistral 5 Nano (95.2B / 6.7B active) */
struct M5NanoSpec {
    static constexpr uint32_t H            = 3072u;
    static constexpr uint32_t DENSE_I      = 12288u;
    static constexpr uint32_t HQ           = 16u;
    static constexpr uint32_t GDP_HEADS    = 24u;
    static constexpr uint32_t LATENT_DIM   = 768u;
    static constexpr uint32_t MOE_I        = 4096u;
    static constexpr uint32_t SHARED_I     = 4096u;
    static constexpr uint32_t NUM_LAYERS   = 44u; /* 72 sublayers -> 44 merged HF blocks */
    static constexpr uint32_t NUM_ATTN     = 8u;
    static constexpr uint32_t NUM_GDP      = 32u;
    static constexpr uint32_t NUM_MOE      = 28u;
    static constexpr uint32_t NUM_MLP      = 4u;
    static constexpr uint32_t INDEX_HEADS  = 4u;
    static constexpr bool     RESIDUAL_FP32 = false;
    static constexpr const char* NAME       = "Mistral-5-Nano";
    static constexpr const char* HYBRID_PATTERN =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
};

/* Compile-time specialized traits for Mistral 5 Flash (422.2B / 24.2B active) */
struct M5FlashSpec {
    static constexpr uint32_t H            = 5632u;
    static constexpr uint32_t DENSE_I      = 22528u;
    static constexpr uint32_t HQ           = 32u;
    static constexpr uint32_t GDP_HEADS    = 40u;
    static constexpr uint32_t LATENT_DIM   = 1536u;
    static constexpr uint32_t MOE_I        = 7168u;
    static constexpr uint32_t SHARED_I     = 7168u;
    static constexpr uint32_t NUM_LAYERS   = 56u; /* 92 sublayers -> 56 merged HF blocks */
    static constexpr uint32_t NUM_ATTN     = 12u;
    static constexpr uint32_t NUM_GDP      = 40u;
    static constexpr uint32_t NUM_MOE      = 36u;
    static constexpr uint32_t NUM_MLP      = 4u;
    static constexpr uint32_t INDEX_HEADS  = 8u;
    static constexpr bool     RESIDUAL_FP32 = true;
    static constexpr const char* NAME       = "Mistral-5-Flash";
    static constexpr const char* HYBRID_PATTERN =
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
};

using M5SamplingParams  = sparkles::SamplingParams;
using M5RaggedChunkItem = sparkles::RaggedChunkItem;

enum M5Variant : uint8_t {
    M5_VARIANT_AUTO   = 0u,
    M5_VARIANT_NANO   = 1u,
    M5_VARIANT_FLASH  = 2u,
    M5_VARIANT_CUSTOM = 3u /* Synthetic / scaling-ladder checkpoints */
};

enum M5LayerType : uint8_t {
    M5_LAYER_GDP               = 0u, /* "linear_attention"   (M)  */
    M5_LAYER_MLP               = 1u, /* "mlp"                (-)  */
    M5_LAYER_FULL_ATTN         = 2u, /* "full_attention"     (*)  */
    M5_LAYER_SHORTCUT_MOE_ATTN = 3u, /* "shortcut_moe_attn"  (*E) */
    M5_LAYER_SHORTCUT_MOE_GDP  = 4u  /* "shortcut_moe_gdp"   (ME) */
};

enum M5WeightFormat : uint8_t {
    M5_WEIGHT_BF16         = 0u, /* Unquantized BF16 [out, in] */
    M5_WEIGHT_MXFP8        = 1u, /* E4M3 [out, in] + UE8M0 block-32 scale [out, in/32] */
    M5_WEIGHT_NVFP4        = 2u, /* Packed E2M1 [out, in/2] + E4M3 block-16 scale + FP32 scale_2 */
    M5_WEIGHT_MXFP4        = 3u, /* Packed E2M1 [out, in/2] + UE8M0 block-32 scale [out, in/32] */
    M5_WEIGHT_FP8_TENSOR   = 4u, /* E4M3 [out, in] + per-tensor FP32 scale (ModelOpt / vLLM) */
    M5_WEIGHT_FP8_CHANNEL  = 5u, /* E4M3 [out, in] + per-row FP32 scale [out] */
    M5_WEIGHT_FP8_BLOCK128 = 6u  /* E4M3 [out, in] + 2D 128x128 FP32 scale [ceil(out/128), ceil(in/128)] */
};

enum M5RouterBiasSpace : uint8_t {
    M5_ROUTER_BIAS_SCORE = 0u, /* topk(sigmoid(logits) + bias) */
    M5_ROUTER_BIAS_LOGIT = 1u  /* topk(logits + bias); weights = sigmoid(logits) */
};

enum M5DenseQuantMode : uint8_t {
    M5_DENSE_AUTO  = 0u, /* Auto from params.json (canonical R5 NVFP4 on quantized ckpts like Nano; BF16 on unquantized/synthetic ckpts) */
    M5_DENSE_BF16  = 1u, /* Opt-in fallback: dequantize/keep dense projections in BF16 */
    M5_DENSE_FP8   = 2u, /* Opt-in fallback: native block-32 MXFP8 dense + LM head */
    M5_DENSE_NVFP4 = 3u  /* Canonical R5: per-group MSE-optimal NVFP4 block-16 on GDP/MLP/shared, MXFP8/BF16 protected attn/lm_head/indexer/router */
};

struct M5ModelConfig {
    M5Variant         variant                 = M5_VARIANT_NANO;
    uint32_t          hidden_size             = M5NanoSpec::H;
    uint32_t          intermediate_size       = M5NanoSpec::DENSE_I;
    uint32_t          vocab_size              = M5_VOCAB_SIZE;
    uint32_t          num_hidden_layers       = M5NanoSpec::NUM_LAYERS;
    uint32_t          wide_streams            = M5_WIDE_STREAMS;
    bool              wide_learned_retention  = true;
    float             wide_max_forget         = M5_RETENTION_MAX_FORGET;
    bool              residual_in_fp32        = false;
    bool              tie_word_embeddings     = false;
    float             rms_norm_eps            = M5_RMS_EPS;

    /* Attention & SDSA */
    uint32_t          num_attention_heads     = M5NanoSpec::HQ;
    uint32_t          num_key_value_heads     = M5_ATTN_HKV;
    uint32_t          head_dim                = M5_ATTN_HEAD_DIM;
    uint32_t          index_num_heads         = 1u;   /* 1 = single-head SDSA; 4 (Nano) / 8 (Flash) = multi-head DSA */
    uint32_t          index_head_dim          = M5_SDSA_INDEX_DIM;
    uint32_t          index_topk              = 0u;   /* 0 = dense NoPE MQA, 512 or 2048 = SDSA */
    float             index_norm_eps          = 1.0e-6f;
    std::string       dsa_sharing;                    /* params.json dsa.sharing CSV (or empty) */
    bool              dsa_fp8_indexer         = false;
    bool              dsa_fp8_kv_cache        = false;

    /* Gated DeltaProduct (GDP) */
    uint32_t          gdp_num_heads           = M5NanoSpec::GDP_HEADS;
    uint32_t          gdp_num_groups          = M5NanoSpec::GDP_HEADS;
    uint32_t          gdp_key_head_dim        = M5_GDP_K_DIM;
    uint32_t          gdp_head_dim            = M5_GDP_V_DIM;
    uint32_t          gdp_conv_kernel         = M5_GDP_CONV_K;
    uint32_t          gdp_num_householder     = M5_GDP_HOUSEHOLDER;
    float             gdp_norm_eps            = M5_RMS_EPS;
    bool              gdp_has_g_clamp         = false;
    float             gdp_g_clamp_value       = -20.0f;

    /* Shortcut Latent MoE */
    uint32_t          n_routed_experts        = M5_N_EXP;
    uint32_t          num_experts_per_tok     = M5_TOP_K;
    uint32_t          moe_latent_size         = M5NanoSpec::LATENT_DIM;
    uint32_t          moe_intermediate_size   = M5NanoSpec::MOE_I;
    uint32_t          shared_intermediate_size = M5NanoSpec::SHARED_I;
    uint32_t          moe_num_shared_experts  = 1u;
    std::string       moe_renorm_strategy     = "NORMALIZED_SIGMOID";
    bool              moe_use_norm_before_up  = true;
    bool              moe_shortcut_post_norm  = false;
    float             routed_scaling_factor   = M5_ROUTED_SCALE_DEFAULT;
    float             activation_clamp_value  = M5_ACT_CLAMP_DEFAULT; /* <= 0 disables clamp */
    M5RouterBiasSpace router_bias_space       = M5_ROUTER_BIAS_SCORE;

    /* MTP Speculative Draft Head (Wave 2) */
    uint32_t          num_nextn_predict_layers = 0u;
    bool              mtp_use_repeated_layer   = true;
    bool              moe_shortcut_disable_mtp = false;

    /* Multimodal Pixtral Vision Tower (Wave 3) */
    bool              has_vision_config       = false;
    int32_t           image_token_id          = 10; /* Tekken [IMG] default; overridden from config.json */
    uint32_t          vision_hidden_size      = 1024u;
    uint32_t          vision_intermediate_size = 4096u;
    uint32_t          vision_num_layers       = 24u;
    uint32_t          vision_num_heads        = 16u;
    uint32_t          vision_patch_size       = 16u;
    uint32_t          vision_spatial_merge    = 2u;
    uint32_t          vision_max_image_size   = 1540u; /* vision_encoder.max_image_size (1540 for Nano) */
    float             vision_rope_theta       = 10000.0f;
    float             projector_norm_eps      = 1.0e-5f;
    bool              projector_bias          = false;
    bool              projector_gelu_tanh     = false; /* Mistral-native params.json projector_gelu_tanh_approximate */

    /* Quantization metadata (Mistral-native params.json `quantization` object) */
    bool              has_quantization_config       = false;
    std::string       quant_qscheme_act;
    std::string       quant_qformat_act;
    bool              quant_qdynamic_act            = false;
    std::string       quant_qscheme_weight;
    std::string       quant_qformat_weight;
    bool              quant_use_ue8m0_for_qscales   = false;
    uint32_t          quant_block_size_out          = 1u;
    uint32_t          quant_block_size_in           = 32u;
    bool              quant_quantize_kv_a           = false;
    bool              quant_quantize_attn_proj      = false;
    bool              quant_quantize_indexer_q_proj = false;

    /* Layer layout (length == num_hidden_layers) */
    std::vector<M5LayerType> layer_types;
    /* Megatron/Mistral-native raw sublayer index per merged layer (0,1,2,3,4,5,7,9,...). */
    std::vector<uint32_t>    layer_ckpt_ids;

    /* Derived counts */
    uint32_t num_attn_layers() const {
        uint32_t n = 0u;
        for (M5LayerType t : layer_types) {
            if (t == M5_LAYER_FULL_ATTN || t == M5_LAYER_SHORTCUT_MOE_ATTN) ++n;
        }
        return n;
    }
    uint32_t num_gdp_layers() const {
        uint32_t n = 0u;
        for (M5LayerType t : layer_types) {
            if (t == M5_LAYER_GDP || t == M5_LAYER_SHORTCUT_MOE_GDP) ++n;
        }
        return n;
    }
    uint32_t num_moe_layers() const {
        uint32_t n = 0u;
        for (M5LayerType t : layer_types) {
            if (t == M5_LAYER_SHORTCUT_MOE_ATTN || t == M5_LAYER_SHORTCUT_MOE_GDP) ++n;
        }
        return n;
    }
    uint32_t gdp_value_dim() const { return gdp_num_heads * gdp_head_dim; }
    uint32_t gdp_key_dim()   const { return gdp_num_groups * gdp_key_head_dim; }
    uint32_t gdp_conv_dim()  const {
        return gdp_num_householder * gdp_value_dim() + (gdp_num_householder + 1u) * gdp_key_dim();
    }
    uint32_t gdp_in_proj_dim() const {
        /* [gate (V), V (H*V), K (H*K), Q (K), beta (H*n_heads), a (n_heads)] */
        return gdp_value_dim() + gdp_conv_dim() + (gdp_num_householder + 1u) * gdp_num_heads;
    }
};

struct M5RuntimeOptions {
    uint32_t         max_batch          = 1u;
    uint32_t         max_ctx            = 16384u;
    uint32_t         prefill_chunk      = 1024u;
    bool             paged_kv           = true;
    uint32_t         kv_pool_pages      = 0u;
    bool             use_cuda_graph     = true;
    int8_t           kv_fp8             = -1;    /* -1 = auto from params.json dsa.fp8_kv_cache, 0 = BF16, 1 = FP8 */
    M5DenseQuantMode dense_mode         = M5_DENSE_AUTO;
    bool             quantize_experts_nvfp4 = false; /* On-load BF16/MXFP8 -> NVFP4 block-16 quant */
    bool             disable_sdsa       = false; /* Override index_topk -> 0 (dense MQA) */
    bool             use_mtp            = true;  /* Enable Wave 2 MTP draft head if present in ckpt */
    uint32_t         mtp_depth          = 3u;    /* 1..7 speculative draft depth ceiling (CLI/server default: 7 adaptive for B==1, <=3 for B>=2) */
    bool             mtp_adaptive       = true;
    bool             use_suffix         = true;
    bool             use_lm_head_q2     = true;  /* Enable exact 2-stage Q2 greedy lm_head screening (greedy-only, 0 NLL loss) */
    bool             enable_vision      = true;  /* Enable Wave 3 Pixtral vision if present in ckpt */
    bool             vision_fp8         = false;
    std::vector<std::string> steering_vec_paths;
};

/* Parse config.json (HF NemotronShortcutForConditionalGeneration or ForCausalLM)
 * into M5ModelConfig. Pure host C++17 (no CUDA required). */
bool m5_load_config_json(const std::string& model_dir_or_file,
                         M5ModelConfig& out_cfg,
                         std::string& err);

/* Probe whether a directory or config.json belongs to Mistral 5 (NemotronShortcut). */
bool m5_is_model_dir(const std::string& model_path);

/* Build canonical layer_types vector from a Megatron hybrid_layer_pattern string
 * (e.g. "M-M-M*EMEMEM..."). */
bool m5_parse_hybrid_pattern(const std::string& pattern,
                             std::vector<M5LayerType>& out_types,
                             std::string& err);

const char* m5_variant_name(M5Variant v);
const char* m5_layer_type_name(M5LayerType t);
const char* m5_weight_format_name(M5WeightFormat fmt);
const char* m5_dense_mode_name(M5DenseQuantMode mode);

/* Validate an .svec header against an M5ModelConfig (pure host helper). */
static inline bool m5_validate_svec_for_config(const sparkles::SvecHeader& hdr,
                                               const M5ModelConfig& cfg,
                                               std::string* err = nullptr) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (!sparkles::svec_validate_header(hdr, err)) {
        return false;
    }
    if (hdr.num_layers != cfg.num_hidden_layers) {
        return fail("Steering vector num_layers=" + std::to_string(hdr.num_layers) +
                    " != Mistral 5 num_hidden_layers=" + std::to_string(cfg.num_hidden_layers));
    }
    if (hdr.hidden_size != cfg.hidden_size) {
        return fail("Steering vector hidden_size=" + std::to_string(hdr.hidden_size) +
                    " != Mistral 5 hidden_size=" + std::to_string(cfg.hidden_size));
    }
    if (!sparkles::svec_valid_layer_mask(hdr.ffn_layer_mask, cfg.num_hidden_layers) ||
        !sparkles::svec_valid_layer_mask(hdr.attn_layer_mask, cfg.num_hidden_layers)) {
        return fail("Steering vector layer masks must be confined to [0, " +
                    std::to_string(cfg.num_hidden_layers) + ")");
    }
    return true;
}

struct M5Engine;
struct M5StateSnapshot;

/* ============================================================================
 * C Engine API (implemented in m5_engine.cu)
 * ============================================================================ */

M5Engine* m5_engine_create(const char* model_dir,
                           const M5RuntimeOptions* opts,
                           double* out_load_s);
void      m5_engine_free(M5Engine* eng);

/* Queries & telemetry */
const M5ModelConfig* m5_engine_config(const M5Engine* eng);
double               m5_engine_gpu_allocated_gb(const M5Engine* eng);
uint32_t             m5_engine_max_batch(const M5Engine* eng);
uint32_t             m5_engine_max_ctx(const M5Engine* eng);
uint32_t             m5_engine_prefill_chunk_cap(const M5Engine* eng);
bool                 m5_engine_is_paged_kv(const M5Engine* eng);
uint32_t             m5_engine_kv_pool_pages(const M5Engine* eng);
uint32_t             m5_engine_max_pages_per_seq(const M5Engine* eng);
bool                 m5_engine_is_kv_fp8(const M5Engine* eng);
M5DenseQuantMode     m5_engine_dense_mode(const M5Engine* eng);
bool                 m5_engine_has_sdsa(const M5Engine* eng);
M5WeightFormat       m5_engine_expert_format(const M5Engine* eng);
bool                 m5_engine_has_mtp(const M5Engine* eng);
uint32_t             m5_engine_mtp_depth(const M5Engine* eng);
void                 m5_engine_set_runtime_mtp_depth(M5Engine* eng, uint32_t depth);
bool                 m5_engine_mtp_adaptive(const M5Engine* eng);
uint32_t             m5_engine_mtp_slot_pos(const M5Engine* eng, uint32_t sess);
void                 m5_engine_mtp_depth_hist(const M5Engine* eng, uint64_t out_hist[8]);
bool                 m5_engine_use_suffix(const M5Engine* eng);
void                 m5_engine_set_use_suffix(M5Engine* eng, bool enabled);
bool                 m5_engine_has_vision(const M5Engine* eng);
bool                 m5_engine_vision_is_fp8(const M5Engine* eng);
bool                 m5_engine_warmup_serving_graphs(M5Engine* eng, double* out_warmup_ms);
uint64_t             m5_engine_lazy_graph_captures(const M5Engine* eng);
bool                 m5_engine_has_lm_head_q2(const M5Engine* eng);
uint64_t             m5_engine_q2_calls(const M5Engine* eng);
uint64_t             m5_engine_q2_fallbacks(const M5Engine* eng);
uint64_t             m5_engine_stoch_calls(const M5Engine* eng);
uint64_t             m5_engine_stoch_fallbacks(const M5Engine* eng);
void                 m5_engine_set_q2_screen_params_for_test(M5Engine* eng,
                                                             float margin_lo,
                                                             float margin_hi,
                                                             float ambiguity_guard);

/* Post-create VMM slab adoption (demand-paged GDP + KV slabs with UMA-aware kv_pool_pages
 * cap, bucketed pad slots, and MTP/Q2 initialization) and live KV/GDP VMM trimming. */
bool     m5_engine_finalize_vmm_and_modules(M5Engine* eng,
                                            bool enable_mtp,
                                            bool enable_lm_head_q2,
                                            uint32_t explicit_kv_pool_pages);
size_t   m5_engine_trim_kv_vmm(M5Engine* eng, uint32_t max_live_page_plus_one);
bool     m5_engine_ensure_gdp_slot_mapped(M5Engine* eng, uint32_t sess);
bool     m5_engine_ensure_kv_pages_mapped_list(M5Engine* eng, const int32_t* pages, uint32_t num_pages);

/* Stream & session management */
void     m5_engine_sync_stream(M5Engine* eng);
void     m5_engine_reset_session(M5Engine* eng, uint32_t sess);
uint32_t m5_engine_session_pos(const M5Engine* eng, uint32_t sess);
bool     m5_engine_set_session_pages(M5Engine* eng, uint32_t sess,
                                     const int32_t* pages, uint32_t num_pages);
bool     m5_engine_copy_kv_page(M5Engine* eng, int32_t dst_page, int32_t src_page);

/* Suffix n-gram hooks */
void m5_engine_suffix_reset_slot(M5Engine* eng, uint32_t sess);
void m5_engine_suffix_observe_slot(M5Engine* eng, uint32_t sess,
                                   int start_pos, const int32_t* tokens, uint32_t n);
bool m5_engine_suffix_batch_has_match(const M5Engine* eng, uint32_t B, const uint32_t* slot_ids);

/* Runtime .svec activation steering (zero overhead when unloaded) */
bool     m5_engine_has_steering(const M5Engine* eng);
uint32_t m5_engine_num_steering_vectors(const M5Engine* eng);
const std::vector<sparkles::SteeringVectorInfo>& m5_engine_steering_vectors(const M5Engine* eng);
bool     m5_engine_load_steering_vec(M5Engine* eng, const char* svec_path, std::string* err = nullptr);
void     m5_engine_set_slot_steering(M5Engine* eng,
                                     uint32_t sess,
                                     int32_t vector_id,
                                     float proj_scale,
                                     float add_scale,
                                     bool active,
                                     bool prefill_active = false);

/* Recurrent GDP + MTP state snapshots (for exact prefix-cache restore) */
M5StateSnapshot* m5_engine_alloc_snapshot(M5Engine* eng);
void             m5_engine_free_snapshot(M5StateSnapshot* snap);
size_t           m5_engine_snapshot_bytes(const M5Engine* eng);
bool             m5_engine_save_snapshot(M5Engine* eng, uint32_t sess, M5StateSnapshot* snap);
bool             m5_engine_restore_snapshot(M5Engine* eng, uint32_t sess,
                                            const M5StateSnapshot* snap, uint32_t restored_pos);
bool             m5_snapshot_has_mtp(const M5StateSnapshot* snap);
uint64_t         m5_engine_snapshot_fingerprint(const M5Engine* eng);
bool             m5_engine_serialize_checkpoint(M5Engine* eng,
                                                const M5StateSnapshot* snap,
                                                const int32_t* pages,
                                                uint32_t num_pages,
                                                uint32_t token_len,
                                                std::vector<uint8_t>& out_payload);
bool             m5_engine_deserialize_checkpoint(M5Engine* eng,
                                                  const uint8_t* payload,
                                                  size_t payload_bytes,
                                                  M5StateSnapshot* dst_snap,
                                                  const int32_t* dst_pages,
                                                  uint32_t num_pages,
                                                  uint32_t expected_token_len);

/* Execution */
bool m5_engine_prefill_chunk(M5Engine* eng,
                             uint32_t sess,
                             const int32_t* tokens,
                             uint32_t T,
                             bool compute_next_token,
                             const M5SamplingParams* sampling,
                             int32_t* next_token_out,
                             bool init_spec_slot0 = false);

bool m5_engine_prefill_chunk_multimodal(M5Engine* eng,
                                        uint32_t sess,
                                        const int32_t* tokens,
                                        uint32_t T,
                                        const sparkles::ImageSpanPayload* images,
                                        uint32_t num_images,
                                        uint32_t prompt_tok_offset,
                                        bool compute_next_token,
                                        const M5SamplingParams* sampling,
                                        int32_t* next_token_out,
                                        bool init_spec_slot0 = false);

bool m5_engine_prefill_chunk_logprobs(M5Engine* eng,
                                      uint32_t sess,
                                      const int32_t* tokens,
                                      uint32_t T,
                                      const int32_t* target_next_tokens,
                                      float* out_logprobs,
                                      bool compute_next_token,
                                      const M5SamplingParams* sampling,
                                      int32_t* next_token_out,
                                      float* out_next_token_logprob = nullptr);

bool m5_engine_prefill_ragged(M5Engine* eng,
                              uint32_t n_items,
                              const M5RaggedChunkItem* items,
                              int32_t* next_tokens_out);

bool m5_engine_decode_slots(M5Engine* eng,
                            uint32_t B,
                            const uint32_t* slot_ids,
                            const int32_t* input_tokens,
                            const M5SamplingParams* sampling_params,
                            int32_t* next_tokens_out);

/* Wave 2 / 12A: Transactional Lossless MTP-1..7 (B==1) / MTP-1..3 (B>=2) + Suffix Speculative Decode */
bool m5_engine_spec_step_slot0(M5Engine* eng,
                               int32_t cur_tok,
                               uint32_t max_emit,
                               bool allow_mtp,
                               int32_t* out_tokens,
                               uint32_t* out_count,
                               uint64_t* out_drafted,
                               uint64_t* out_accepted,
                               const M5SamplingParams* sampling);

bool m5_engine_spec_step_slot0_ex(M5Engine* eng,
                                  int32_t cur_tok,
                                  uint32_t max_emit,
                                  bool allow_mtp,
                                  int32_t* out_tokens,
                                  uint32_t* out_count,
                                  uint64_t* out_drafted,
                                  uint64_t* out_accepted,
                                  const M5SamplingParams* sampling,
                                  bool ignore_eos);

bool m5_engine_spec_step_batch(M5Engine* eng,
                               uint32_t B,
                               const uint32_t* slot_ids,
                               const int32_t* input_tokens,
                               const uint32_t* max_emit_per_slot,
                               uint32_t req_kd,
                               int32_t* out_tokens_stride8,
                               uint32_t* out_counts,
                               uint64_t* out_drafted,
                               uint64_t* out_accepted,
                               uint32_t* out_used_kd,
                               const M5SamplingParams* sampling_params);

bool m5_engine_spec_step_batch_ex(M5Engine* eng,
                                  uint32_t B,
                                  const uint32_t* slot_ids,
                                  const int32_t* input_tokens,
                                  const uint32_t* max_emit_per_slot,
                                  uint32_t req_kd,
                                  int32_t* out_tokens_stride8,
                                  uint32_t* out_counts,
                                  uint64_t* out_drafted,
                                  uint64_t* out_accepted,
                                  uint32_t* out_used_kd,
                                  const M5SamplingParams* sampling_params,
                                  const uint8_t* ignore_eos_mask);

/* Diagnostics / parity hooks */
struct M5LogprobStep {
    uint32_t                                step           = 0u;
    int32_t                                 chosen_id      = 0;
    double                                  chosen_logprob = 0.0;
    std::vector<std::pair<int32_t, double>> top_k;
};

bool m5_engine_get_last_logits(M5Engine* eng, uint32_t sess, float* host_out_vocab);
bool m5_engine_get_logits_fp32(M5Engine* eng, uint32_t sess, float* host_out_vocab);
void m5_engine_set_debug_layers(M5Engine* eng, bool enabled);
bool m5_engine_set_slot_vocab_mask(M5Engine* eng, uint32_t sess, const uint32_t* mask_words, uint32_t num_words);

/* Diagnostic / oracle verification: prefill tokens[0..T-1] on slot 0 and dump FP32 logits
 * [num_eval, vocab_size] at eval_positions[0..num_eval-1], optionally emitting per-layer
 * hidden-state L2 / RMS / max-abs stats for layer-probe parity debugging. */
bool m5_engine_eval_logits(M5Engine* eng,
                           const int32_t* tokens,
                           uint32_t T,
                           const uint32_t* eval_positions,
                           uint32_t num_eval,
                           float* out_logits_host,
                           int32_t* out_next_token,
                           bool dump_layer_debug);
