#pragma once
/*
 * Qwen/Qwen4-35B-A3B configuration, weight tensor descriptors, and engine API
 * for NVIDIA GB10 (sm_121a, CUDA 13.0).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <vector>
#include <string>

#include "core/sparkles_types.h"
#include "q4gb10_format.h"

struct Qwen4Config {
    uint32_t vocab_size;
    uint32_t hidden_size;            /* E = 2048 */
    uint32_t num_layers;             /* L = 40 */
    uint32_t full_attn_interval;     /* 4: (il + 1) % 4 == 0 => QSA, else GDN */

    /* Hyper-Connections */
    uint32_t hc_count;               /* 4 */
    uint32_t hc_lowrank;             /* 256 */

    /* QSA (Full / Sparse Attention) */
    uint32_t num_attn_heads;         /* Hq = 16 */
    uint32_t num_kv_heads;           /* Hkv = 2 */
    uint32_t head_dim;               /* D = 256 */
    uint32_t n_rot;                  /* 64 (partial_rotary_factor = 0.25) */
    float    rope_theta;             /* 10000000.0f */
    uint32_t indexer_n_heads;        /* Hi = 4 */
    uint32_t indexer_kv_heads;       /* 1 */
    uint32_t indexer_head_dim;       /* Di = 128 */
    uint32_t indexer_compress_ratio; /* 4 */
    uint32_t indexer_budget;         /* 2048 -> k_blocks = 512 */

    /* GDN (Gated DeltaNet Linear Attention) */
    uint32_t lin_num_k_heads;        /* Hk = 16 */
    uint32_t lin_num_v_heads;        /* Hv = 32 */
    uint32_t lin_head_dim;           /* Dl = 128 */
    uint32_t lin_conv_k;             /* 4 */

    /* MoE */
    uint32_t num_experts;            /* NE = 256 */
    uint32_t num_experts_per_tok;    /* NS = 8 */
    uint32_t moe_ff;                 /* 512 */
    uint32_t shared_ff;              /* 512 */

    /* PLE (Per-Layer N-gram Embedding) */
    int32_t  ple_layer_id;           /* 1 (0-indexed; -1 to disable) */
    uint32_t ple_ngram_size;         /* 3 */
    uint32_t ple_heads_per_ngram;    /* 8 (total heads = (ngram_size - 1) * 8 = 16) */
    uint32_t ple_row_dim;            /* 128 (16 * 128 = 2048) */
    uint32_t ple_conv_k;             /* 4 (dilation = ple_ngram_size = 3, history = 9) */
    int32_t  ple_eos_id;             /* 248044 */
    uint32_t ple_num_shards;         /* 128 */
    uint64_t ple_total_rows;         /* 160003584 */

    /* MTP */
    bool     has_mtp;                /* true */

    /* Norms & EOS */
    float    rms_norm_eps;           /* 1e-6f */
    int32_t  eos_token_id_0;         /* 248046 */
    int32_t  eos_token_id_1;         /* 248044 */

    inline bool is_full_attn(uint32_t il) const {
        return full_attn_interval > 0 && ((il + 1u) % full_attn_interval == 0u);
    }
    inline uint32_t hc_dim() const { return hidden_size * hc_count; }
    inline uint32_t lin_k_dim() const { return lin_num_k_heads * lin_head_dim; }
    inline uint32_t lin_v_dim() const { return lin_num_v_heads * lin_head_dim; }
    inline uint32_t lin_conv_dim() const { return 2u * lin_k_dim() + lin_v_dim(); }
    inline uint32_t q_dim() const { return num_attn_heads * head_dim; }
    inline uint32_t kv_dim() const { return num_kv_heads * head_dim; }
    inline uint32_t iq_dim() const { return indexer_n_heads * indexer_head_dim; }
    inline uint32_t iqk_dim() const { return (indexer_n_heads + indexer_kv_heads) * indexer_head_dim; }
    inline uint32_t k_blocks() const { return indexer_budget / indexer_compress_ratio; }
    inline uint32_t ple_n_heads() const { return (ple_ngram_size > 1 ? (ple_ngram_size - 1u) : 0u) * ple_heads_per_ngram; }
    inline uint32_t ple_hist_frames() const { return (ple_conv_k - 1u) * ple_ngram_size; }
};

static inline Qwen4Config qwen4_default_config() {
    Qwen4Config c{};
    c.vocab_size = 248320;
    c.hidden_size = 2048;
    c.num_layers = 40;
    c.full_attn_interval = 4;
    c.hc_count = 4;
    c.hc_lowrank = 256;
    c.num_attn_heads = 16;
    c.num_kv_heads = 2;
    c.head_dim = 256;
    c.n_rot = 64;
    c.rope_theta = 10000000.0f;
    c.indexer_n_heads = 4;
    c.indexer_kv_heads = 1;
    c.indexer_head_dim = 128;
    c.indexer_compress_ratio = 4;
    c.indexer_budget = 2048;
    c.lin_num_k_heads = 16;
    c.lin_num_v_heads = 32;
    c.lin_head_dim = 128;
    c.lin_conv_k = 4;
    c.num_experts = 256;
    c.num_experts_per_tok = 8;
    c.moe_ff = 512;
    c.shared_ff = 512;
    c.ple_layer_id = 1;
    c.ple_ngram_size = 3;
    c.ple_heads_per_ngram = 8;
    c.ple_row_dim = 128;
    c.ple_conv_k = 4;
    c.ple_eos_id = 248044;
    c.ple_num_shards = 128;
    c.ple_total_rows = 160003584ull;
    c.has_mtp = true;
    c.rms_norm_eps = 1e-6f;
    c.eos_token_id_0 = 248046;
    c.eos_token_id_1 = 248044;
    return c;
}

/*
 * Device-resident weight tensor descriptor (all pointers live in cudaMalloc).
 * Supports BF16, NVFP4 (adjacent-nibble E2M1 + swizzled 128x4 UE4M3 block-16 scales + FP32 global(s)),
 * FP8_ROW (row-major E4M3 + FP32 per-row scale), F32, and I64.
 */
struct WeightTensor {
    uint32_t dtype;
    uint32_t rank;
    uint64_t logical_dims[4];
    uint64_t stored_dims[4];
    uint32_t flags;
    void*    data;
    uint8_t* block_scales;        /* NVFP4 swizzled UE4M3 block scales */
    float*   scales;              /* NVFP4 FP32 global scalar(s) or FP8_ROW FP32 per-row scales */
    float*   diag_scale;          /* Optional input diagonal scale D^-1 */
    uint64_t data_bytes;
    uint64_t block_scale_bytes;
    uint64_t scale_bytes;
};

struct Qwen4HCWeights {
    float*       hc_norm;         /* F32 [hc * E], already (1+w) folded */
    WeightTensor down;            /* [hc_lowrank, hc * E] */
    WeightTensor up;              /* [hc * E, hc_lowrank] */
    WeightTensor inject;          /* [hc, hc * E] (null for final mixer) */
};

struct Qwen4PLEWeights {
    void*        ngram_table;     /* BF16 / FP8 E4M3 / Q4 Lloyd-Max [ple_total_rows, ...] in cudaMalloc (or mapped host) */
    void*        ngram_host_ptr;  /* Non-null only when --ple-host-mapped is used */
    void*        ngram_row_scales;/* __half* [ple_total_rows] (FP8) or block-32 FP8/FP16 scales (Q4-LM) */
    float*       d_q4_lut;        /* Optional device [16] pre-scaled Lloyd-Max codebook (PLE_Q4_LM_*) */
    int          ple_fmt;         /* 0=PLE_BF16, 1=PLE_FP8, 2=PLE_Q4_LM_FP8, 3=PLE_Q4_LM_FP16 */
    uint64_t     ngram_total_rows;
    int64_t*     d_multipliers;   /* I64 [ple_ngram_size] */
    int64_t*     d_head_offsets;  /* I64 [ple_n_heads] */
    int64_t*     d_head_vocabs;   /* I64 [ple_n_heads] */
    WeightTensor key_proj;        /* [hc * E, E] */
    WeightTensor value_proj;      /* [E, E] */
    float*       norm_key;        /* F32 [hc * E], folded */
    float*       norm_query;      /* F32 [hc * E], folded */
    float*       norm_conv;       /* F32 [hc * E], folded */
    float*       conv1d_weight;   /* F32 [hc * E, ple_conv_k] */
};

struct Qwen4GDNWeights {
    WeightTensor in_proj_qkv;     /* [conv_dim, E] */
    WeightTensor in_proj_z;       /* [v_dim, E] */
    WeightTensor in_proj_a;       /* [Hv, E] */
    WeightTensor in_proj_b;       /* [Hv, E] */
    WeightTensor out_proj;        /* [E, v_dim] */
    float*       conv1d_weight;   /* F32 [conv_dim, lin_conv_k] */
    float*       neg_exp_A_log;   /* F32 [Hv], precomputed -exp(A_log) */
    float*       dt_bias;         /* F32 [Hv] */
    float*       norm;            /* F32 [Dl], standard RMSNorm (NOT +1 folded) */
    bool         vhead_tiled;     /* false => HF grouped (j / v_per_k), true => ds4 tiled (j % Hk) */
};

struct Qwen4QSAWeights {
    WeightTensor q_proj;          /* [2 * Hq * D, E] interleaved [Q, gate] */
    WeightTensor k_proj;          /* [Hkv * D, E] */
    WeightTensor v_proj;          /* [Hkv * D, E] */
    WeightTensor o_proj;          /* [E, Hq * D] */
    float*       q_norm;          /* F32 [D], folded */
    float*       k_norm;          /* F32 [D], folded */
    WeightTensor index_qk_proj;   /* [(Hi + 1) * Di, E] */
    float*       idx_q_norm;      /* F32 [Di], folded */
    float*       idx_k_norm;      /* F32 [Di], folded */
};

struct Qwen4MoEWeights {
    WeightTensor router;          /* [NE, E] */
    WeightTensor exp_gate;        /* [NE, FF, E] */
    WeightTensor exp_up;          /* [NE, FF, E] */
    WeightTensor exp_down;        /* [NE, E, FF] */
    WeightTensor shared_gate;     /* [shared_ff, E] */
    WeightTensor shared_up;       /* [shared_ff, E] */
    WeightTensor shared_down;     /* [E, shared_ff] */
    WeightTensor shared_exp_gate; /* [1, E] */
};

struct Qwen4LayerWeights {
    bool            is_full_attn;
    bool            has_ple;
    Qwen4HCWeights  attn_hc;
    Qwen4HCWeights  mlp_hc;
    Qwen4GDNWeights gdn;
    Qwen4QSAWeights qsa;
    Qwen4MoEWeights moe;
};

struct Qwen4MTPWeights {
    bool              present;
    float*            pre_fc_norm_embedding; /* F32 [E], folded */
    float*            pre_fc_norm_hidden;    /* F32 [hc * E], folded */
    WeightTensor      fc_embedding;          /* [E, E] */
    WeightTensor      fc_hidden;             /* [E, E] */
    Qwen4LayerWeights layer;                 /* 1 QSA + MoE + HC layer */
    Qwen4HCWeights    final_hc;              /* MTP final HC mixer */
};

struct Qwen4Engine;
struct Qwen4RuntimeOptions {
    Qwen4Engine* vision_owner = nullptr; // Shared GPU worker only. Owned and freed by generation.
    const Qwen4Engine* ple_owner = nullptr; // Owned by the primary, which must outlive this engine.
    uint32_t max_ctx          = 4096;
    uint32_t max_batch        = 1;     /* Concurrent sessions pool capacity (1..32) */
    uint32_t prefill_chunk    = 1024;
    uint32_t prefill_mode     = 1;     /* 0 = native FP8+NVFP4 W4A4, 1 = native FP8+W4A8 (default, lossless!), 2 = BF16 legacy */
    uint32_t mtp_depth        = 0;     /* 0..3 */
    uint32_t batch_mtp_cap    = 0;     /* 0 = auto (MAX_BATCH_MTP), or explicit cap 2..32 (--batch-mtp-cap) */
    bool     mtp_adaptive     = false; /* Dynamic per-step Batched MTP depth kd in [1..batch_mtp_depth] (--mtp-adaptive) */
    uint32_t draft_vocab      = 0;     /* 0 = full vocab; >0 = top-N vocab rows for MTP draft head */
    bool     draft_vocab_auto = true;  /* Auto-escalate draft_vocab -> V_full per-slot/wave via EWMA (unless --no-draft-vocab-auto) */
    std::string dflash2_dir;           /* Optional DFlash2 block-8 parallel drafter checkpoint dir (--dflash2) */
    bool     dflash2_fp8      = false; /* Quantize DFlash2 dense projections to FP8_ROW on GPU (--dflash2-fp8) */
    bool     dflash2_nvfp4    = false; /* Quantize DFlash2 5-layer qkv/o/mlp projections to NVFP4 on GPU (--dflash2-nvfp4) */
    uint32_t dflash2_max_draft = 0;    /* Max DFlash2 draft tokens verified per cycle (0=full block_size-1=7, or 1..7) */
    bool     dflash2_adaptive = false; /* Confidence-adaptive verify width kd in [0..max_draft] (--dflash2-adaptive) */
    int      dflash2_tree_cap = -1;    /* -1=auto (16 with --dflash2-adaptive), 0=disable tree (linear), 2..16=tree verify cap */
    int      dflash2_mtp_fallback = -1;/* -1=auto (on with --dflash2-adaptive when MTP loaded), 1=force on, 0=off */
    bool     suffix_spec      = false; /* Enable zero-VRAM CPU SuffixIndex drafter / hybrid (--suffix-spec) */
    uint32_t suffix_min_match = 0;     /* 0 = auto (4 standalone, 6 in DFlash2+Suffix hybrid) */
    bool     use_cuda_graph   = true;
    float* hidden_out = nullptr; // Optional device [max_ctx, hidden_size] owned by Clef-2.
    bool     ple_host_mapped  = false;
    bool     ple_fp8          = false;
    std::string ple_fp8_file;          /* Optional pre-baked PLEFP8 or PLEQ4LM1 binary file (--ple-fp8-file / --ple-q4-file) */
    std::string ple_q4_file;           /* Optional explicit PLEQ4LM1 4-bit Lloyd-Max PLE file (--ple-q4-file) */
    std::string moe_int3_file;         /* Optional MOEI3GU1 dual-resident INT3-G128 MoE gate/up sidecar (--moe-int3-file) */
    std::string moe_int3_down_file;    /* Optional MOEI3DN1 dual-resident INT3-G128 MoE down sidecar (--moe-int3-down-file) */
    std::string dense_rht_file;        /* Optional DENSEW4R1 B16-RHT + H2-GPTQ NVFP4 dense sidecar (--dense-rht-file) */
    std::string dspark16_dir;          /* Optional Q4-DSpark-16 block-16 drafter dir (--dspark16-dir) */
    std::string lm_pca32_file;         /* Optional opt-in LMPCA321 greedy lm_head sidecar (--lm-pca32-file) */
    int      think_topk_mode  = -1;    /* -1=env default, 0=off, 1=eq4_12, 2=renorm_12 */
    bool     ple_disk         = false; /* Opt-in demand-paged FP8 PLE from --ple-fp8-file (-20.48 GB UMA) */
    bool     evict_pagecache  = false; /* Force POSIX_FADV_DONTNEED before/during/after load */
    bool     verify_checksum  = false; /* Opt-in full CRC32 verification of every Q4GB10 record on load */
    bool     kv_fp8           = false;
    bool     indexer_fp8      = false;
    bool     gdn_state_bf16   = false; /* Store GDN recurrent state S in BF16 (100% FP32 register math, 2x smaller/faster) */
    bool     paged_kv         = false; /* Enable paged QSA KV + indexer block pool (16 tok/page) */
    uint32_t kv_pool_pages    = 0;     /* Physical pages in pool when paged_kv == true (0 = auto) */
    bool     greedy           = true;
    float    temperature      = 0.0f;
    float    top_p            = 1.0f;
    float    min_p            = 0.0f;
    uint32_t top_k            = 0;     /* 0 = disabled, 1 = greedy */
    uint64_t seed             = 42;
    std::vector<uint32_t> debug_probe_positions;
    bool     kv_nvfp4         = false; /* Store QSA K/V cache in QAT-native NVFP4 (VEC16_UE4M3 + FP32 head scale) */
    /* Runtime Activation Steering (.svec) */
    std::vector<std::string> steering_vec_paths;   /* Up to 8 preloaded .svec files */
    float                    steering_default_proj = 0.0f;
    float                    steering_default_add  = 0.0f;
    bool                     steering_decode_only  = true;
    /* Multimodal Vision Encoder (Q4VIS1 sidecar; lazy-loaded only when non-empty) */
    std::string              vision_weights_path;
    bool                     vision_fp8 = false; /* Optional W8A8 FP8 E4M3 cublasLt ViT (--vision-fp8) */
};

using Qwen4SamplingParams = sparkles::SamplingParams;

struct Qwen4HybridSnapshot;

struct Qwen4BenchStats {
    double load_s             = 0.0;
    double graph_capture_ms   = 0.0;
    uint32_t batch_size       = 1;
    uint32_t prefill_tokens   = 0;
    double prefill_ms         = 0.0;
    uint32_t decode_tokens    = 0;
    double decode_ms          = 0.0;
    uint64_t mtp_drafted      = 0;
    uint64_t mtp_accepted     = 0;
    uint64_t mtp_cycles       = 0;
    uint64_t mtp_k1_cycles    = 0;
    uint64_t mtp_k2_cycles    = 0;
    uint64_t mtp_k3_cycles    = 0;
    uint64_t draft_vocab_escalated_cycles = 0;
    uint64_t draft_vocab_total_cycles     = 0;
    uint64_t dflash2_hits     = 0;
    uint64_t suffix_hits      = 0;
    uint64_t mtp_fallback_hits = 0;
    double   dflash2_draft_ms = 0.0;
    double peak_gpu_gb        = 0.0;
};

struct Qwen4Engine;

/* Load from .q4gb10 file (+ optional --ple-dir or opts.ple_fp8_file for external PLE). */
Qwen4Engine* qwen4_engine_load(const char* model_path,
                               const char* ple_dir,
                               const Qwen4RuntimeOptions& opts,
                               double* out_load_s = nullptr);

/* Convert 128 BF16 PLE safetensors shards in ple_dir ONCE on GPU into a pre-baked PLEFP8 binary file. */
bool qwen4_convert_ple_to_fp8_file(const char* ple_dir,
                                   const char* out_path,
                                   int32_t ple_layer_id = 1,
                                   uint32_t row_dim = 128);

/* Construct an engine from an already-populated config and weight pointers (used by unit tests). */
Qwen4Engine* qwen4_engine_create_custom(const Qwen4Config& cfg,
                                        const Qwen4RuntimeOptions& opts,
                                        WeightTensor embed_tokens,
                                        WeightTensor lm_head,
                                        Qwen4HCWeights final_hc,
                                        Qwen4PLEWeights ple,
                                        const std::vector<Qwen4LayerWeights>& layers,
                                        const Qwen4MTPWeights& mtp);

void qwen4_engine_free(Qwen4Engine* eng);
void qwen4_engine_reset(Qwen4Engine* eng);
void qwen4_engine_reset_session(Qwen4Engine* eng, uint32_t sess);

/* Runtime per-case sampling & speculation overrides for load-once --batch-cases mode. */
struct Qwen4CaseRuntimeState {
    bool     greedy        = true;
    float    temperature   = 0.0f;
    float    top_p         = 1.0f;
    float    min_p         = 0.0f;
    uint32_t top_k         = 0u;
    uint64_t seed          = 42ull;
    uint32_t mtp_depth     = 0u;
    bool     allow_dflash2 = true;
    bool     allow_suffix  = false;
};
Qwen4CaseRuntimeState qwen4_engine_get_case_runtime_state(const Qwen4Engine* eng);
void                  qwen4_engine_set_case_runtime_state(Qwen4Engine* eng, const Qwen4CaseRuntimeState& state);

const Qwen4Config& qwen4_engine_config(const Qwen4Engine* eng);
uint32_t qwen4_engine_pos(const Qwen4Engine* eng);
uint32_t qwen4_engine_session_pos(const Qwen4Engine* eng, uint32_t sess);
double qwen4_engine_gpu_allocated_gb(const Qwen4Engine* eng);

/*
 * Forward T tokens starting at current engine pos.
 * If logits_out != nullptr:
 *   - all_rows == false: writes last token's FP32 logits [vocab_size] to logits_out.
 *   - all_rows == true:  writes all T tokens' FP32 logits [T * vocab_size] to logits_out.
 */
bool qwen4_engine_forward_tokens(Qwen4Engine* eng,
                                 const int32_t* tokens,
                                 uint32_t T,
                                 float* logits_out,
                                 bool all_rows = false);

/*
 * Single-token decode step (uses captured CUDA Graph when opts.use_cuda_graph == true
 * and logits_out == nullptr, or eager/graph+D2H when logits_out != nullptr).
 * Writes argmax/sampled next token to *next_token_out.
 */
bool qwen4_engine_decode_step(Qwen4Engine* eng,
                              int32_t input_token,
                              int32_t* next_token_out,
                              float* logits_out = nullptr);

/*
 * Run full prefill + generation loop (supports --mtp 0..3, --dump-logits, --eval-positions, --bench).
 * If eval_positions != nullptr && !eval_positions->empty() && dump_logits_path != nullptr:
 *   writes exact teacher-forced FP32 logits [eval_positions->size(), vocab_size] in caller order.
 * Otherwise if dump_logits_path != nullptr:
 *   dumps FP32 logits [vocab_size] at last prefill token (and if dump_all_steps is true,
 *   appends each committed decode step's logits, including MTP verified steps).
 */
bool qwen4_engine_generate(Qwen4Engine* eng,
                           const std::vector<int32_t>& prompt_tokens,
                           uint32_t max_new_tokens,
                           std::vector<int32_t>& output_tokens,
                           Qwen4BenchStats* stats = nullptr,
                           const char* dump_logits_path = nullptr,
                           bool dump_all_steps = false,
                           const std::vector<uint32_t>* eval_positions = nullptr);

/*
 * Expose MTP single-step draft and state snapshot/rollback helpers for parity testing.
 */
bool qwen4_engine_mtp_step_debug(Qwen4Engine* eng,
                                 int32_t next_token,
                                 float* logits_out,
                                 int32_t* argmax_out);

/*
 * Multi-session concurrent batched inference APIs (--batch B, B in [1, 32]).
 * Each session s in [0, max_batch) owns isolated GDN state/conv, PLE history/prev,
 * QSA KV + indexer caches, and independent sequence position pos[s].
 */
bool qwen4_engine_prefill_session(Qwen4Engine* eng,
                                  uint32_t sess,
                                  const int32_t* tokens,
                                  uint32_t T,
                                  int32_t* first_next_token_out = nullptr,
                                  float* logits_out = nullptr);

bool qwen4_engine_decode_batch_step(Qwen4Engine* eng,
                                    uint32_t B,
                                    const int32_t* input_tokens,
                                    int32_t* next_tokens_out,
                                    float* logits_out = nullptr);

bool qwen4_engine_generate_batch(Qwen4Engine* eng,
                                 const std::vector<std::vector<int32_t>>& prompts,
                                 uint32_t max_new_tokens,
                                 std::vector<std::vector<int32_t>>& outputs,
                                 Qwen4BenchStats* stats = nullptr);

/* ============================================================================
 * Serving Engine Primitives: Paged KV, Hybrid State Snapshots, Dynamic Slots,
 * Chunked Prefill, On-GPU Radix Sampler, and Single-User Speculation
 * ============================================================================ */

bool     qwen4_engine_is_paged_kv(const Qwen4Engine* eng);
bool     qwen4_engine_is_kv_fp8(const Qwen4Engine* eng);
bool     qwen4_engine_is_kv_nvfp4(const Qwen4Engine* eng);
bool     qwen4_engine_is_ple_disk(const Qwen4Engine* eng);
uint32_t qwen4_engine_kv_pool_pages(const Qwen4Engine* eng);
uint32_t qwen4_engine_max_pages_per_seq(const Qwen4Engine* eng);
uint32_t qwen4_engine_max_batch(const Qwen4Engine* eng);
uint32_t qwen4_engine_max_ctx(const Qwen4Engine* eng);
bool     qwen4_engine_has_speculation(const Qwen4Engine* eng);
bool     qwen4_engine_has_dflash2(const Qwen4Engine* eng);
bool     qwen4_engine_has_dflash2_nvfp4(const Qwen4Engine* eng);
bool     qwen4_engine_has_dspark16(const Qwen4Engine* eng);
bool     qwen4_engine_has_moe_int3(const Qwen4Engine* eng);
bool     qwen4_engine_has_moe_int3_down(const Qwen4Engine* eng);
bool     qwen4_engine_has_dense_rht(const Qwen4Engine* eng);
int      qwen4_engine_ple_fmt(const Qwen4Engine* eng);
bool     qwen4_engine_has_lm_head_pca32(const Qwen4Engine* eng);
int      qwen4_engine_think_topk_mode(const Qwen4Engine* eng);
void     qwen4_engine_set_decode_think_phase(Qwen4Engine* eng, bool in_think, int32_t spec_stop_token_id = -1);
bool     qwen4_engine_rewind_slot_to_pos(Qwen4Engine* eng, uint32_t sess, uint32_t target_pos);
bool     qwen4_engine_has_batch_dflash2(const Qwen4Engine* eng);
uint32_t qwen4_engine_batch_dflash2_cap(const Qwen4Engine* eng);
uint32_t qwen4_engine_max_block_spec_emit(const Qwen4Engine* eng);
bool     qwen4_engine_is_gdn_state_bf16(const Qwen4Engine* eng);
bool     qwen4_engine_has_suffix_spec(const Qwen4Engine* eng);
bool     qwen4_engine_has_mtp(const Qwen4Engine* eng);
bool     qwen4_engine_has_batch_mtp(const Qwen4Engine* eng);
uint32_t qwen4_engine_batch_mtp_cap(const Qwen4Engine* eng);
uint32_t qwen4_engine_batch_mtp_depth(const Qwen4Engine* eng);
bool     qwen4_engine_mtp_adaptive(const Qwen4Engine* eng);
uint32_t qwen4_engine_draft_vocab(const Qwen4Engine* eng);
bool     qwen4_engine_draft_vocab_auto(const Qwen4Engine* eng);
bool     qwen4_engine_slot_oov_escalated(const Qwen4Engine* eng, uint32_t sess);
uint32_t qwen4_engine_wave_draft_vocab_limit(const Qwen4Engine* eng, uint32_t B, const uint32_t* slot_ids);
uint32_t qwen4_engine_mtp_slot_pos(const Qwen4Engine* eng, uint32_t sess);
bool     qwen4_engine_df_slot_valid(const Qwen4Engine* eng, uint32_t sess);

bool qwen4_engine_set_session_pages(Qwen4Engine* eng,
                                    uint32_t sess,
                                    const int32_t* pages,
                                    uint32_t num_pages);

bool qwen4_engine_copy_kv_page(Qwen4Engine* eng,
                               int32_t dst_page,
                               int32_t src_page);

/* Demand-paged KV VMM trim: synchronizes stream and unmaps trailing physical VMM chunks
 * strictly above max_live_page_plus_one (preserving page 0 for CUDA Graph pointer safety).
 * Returns physical bytes freed. */
size_t qwen4_engine_trim_kv_vmm(Qwen4Engine* eng, uint32_t max_live_page_plus_one);

/* GPU-resident snapshot of synchronized hybrid state:
 * 30 GDN recurrent states + 30 GDN conv hists + PLE conv hist/prev + <=3 pending QSA ik_cache frames
 * + optional compact speculative state (1-layer MTP KV/tail_R and/or DFlash2 tap ring). */
Qwen4HybridSnapshot* qwen4_engine_alloc_snapshot(Qwen4Engine* eng);
void                 qwen4_engine_free_snapshot(Qwen4HybridSnapshot* snap);
size_t               qwen4_engine_snapshot_bytes(const Qwen4Engine* eng);
bool                 qwen4_engine_snapshot_has_mtp(const Qwen4HybridSnapshot* snap);
bool                 qwen4_engine_snapshot_has_dflash2(const Qwen4HybridSnapshot* snap);
bool                 qwen4_engine_save_snapshot(Qwen4Engine* eng, uint32_t sess, Qwen4HybridSnapshot* snap);
bool                 qwen4_engine_restore_snapshot(Qwen4Engine* eng, uint32_t sess,
                                                   const Qwen4HybridSnapshot* snap, uint32_t restored_pos);

/* Chunked prefill for one session slot (computes logits + samples ONLY when compute_next_token == true). */
bool qwen4_engine_prefill_chunk(Qwen4Engine* eng,
                                uint32_t sess,
                                const int32_t* tokens,
                                uint32_t T,
                                bool compute_next_token,
                                const Qwen4SamplingParams* sampling,
                                int32_t* next_token_out,
                                bool init_spec_slot0 = false);

/* Chunked teacher-forced prompt logprob prefill (exact FP32 log-softmax via micro-batched d_logits). */
bool qwen4_engine_prefill_chunk_logprobs(Qwen4Engine* eng,
                                         uint32_t sess,
                                         const int32_t* tokens,
                                         uint32_t T,
                                         const int32_t* target_next_tokens,
                                         float* out_logprobs,
                                         bool compute_next_token,
                                         const Qwen4SamplingParams* sampling,
                                         int32_t* next_token_out,
                                         float* out_next_token_logprob = nullptr);

using Qwen4RaggedChunkItem = sparkles::RaggedChunkItem;

/* Ragged multi-request chunked prefill packing multiple active PREFILLING slots up to T_cap
 * into a single enqueue_trunk_forward_ragged super-batch (paged KV + speculative warm support). */
bool qwen4_engine_prefill_ragged_chunks(Qwen4Engine* eng,
                                        uint32_t n_items,
                                        const Qwen4RaggedChunkItem* items,
                                        int32_t* next_tokens_out);
struct Qwen4VisionSpan;
bool qwen4_engine_clef_long(Qwen4Engine* eng, const int32_t* tokens, uint32_t n, uint32_t step,
                             uint32_t start, const Qwen4VisionSpan* images, uint32_t num_images);
uint32_t qwen4_engine_prefill_chunk_cap(const Qwen4Engine* eng);

/* Dynamic-slot batched decode across arbitrary active slot_ids[0..B-1] (B in [1, max_batch]).
 * Uses captured CUDA Graphs + Pruned LM Head (when all greedy) or Full LM Head + GPU Radix Sampler. */
bool qwen4_engine_decode_slots(Qwen4Engine* eng,
                               uint32_t B,
                               const uint32_t* slot_ids,
                               const int32_t* input_tokens,
                               const Qwen4SamplingParams* sampling_params,
                               int32_t* next_tokens_out);

/* Per-slot vocab bitmask for token-level constrained decoding (JSON Schema / grammar).
 * Pass mask_words == nullptr or num_words == 0 to clear the slot's mask (zero overhead when unused). */
bool qwen4_engine_set_slot_vocab_mask(Qwen4Engine* eng,
                                      uint32_t sess,
                                      const uint32_t* mask_words,
                                      uint32_t num_words);

/* Dynamic-slot lossless batched MTP-1 step across arbitrary active slot_ids[0..B-1]
 * (B in [2, qwen4_engine_batch_mtp_cap(eng)]). Supports pure greedy (sampling_params == nullptr or all greedy)
 * AND lossless mixed greedy + stochastic (temperature > 0) waves via exact GPU rejection sampling.
 * Writes 1 or 2 emitted tokens per row into out_tok0[i], out_tok1[i], out_count[i] (1 or 2). */
/* Dynamic-slot lossless batched MTP-K (K = qwen4_engine_batch_mtp_depth(eng) in [1..3]) step
 * across arbitrary active slot_ids[0..B-1] (B in [2, qwen4_engine_batch_mtp_cap(eng)]).
 * Supports pure greedy AND lossless mixed greedy + stochastic (temperature > 0) + presence_penalty waves.
 * Writes out_count[i] in [1..K+1] emitted tokens into out_tokens_stride8[i * 8 + k]. */
bool qwen4_engine_decode_slots_mtp(Qwen4Engine* eng,
                                   uint32_t B,
                                   const uint32_t* slot_ids,
                                   const int32_t* input_tokens,
                                   int32_t* out_tokens_stride8,
                                   uint32_t* out_count,
                                   uint64_t* out_drafted = nullptr,
                                   uint64_t* out_accepted = nullptr,
                                   const Qwen4SamplingParams* sampling_params = nullptr,
                                   uint32_t kd_override = 0u,
                                   uint32_t* out_used_kd = nullptr,
                                   const uint8_t* ignore_eos_mask = nullptr);

bool qwen4_engine_decode_slots_mtp1(Qwen4Engine* eng,
                                    uint32_t B,
                                    const uint32_t* slot_ids,
                                    const int32_t* input_tokens,
                                    int32_t* out_tok0,
                                    int32_t* out_tok1,
                                    uint32_t* out_count,
                                    uint64_t* out_drafted = nullptr,
                                    uint64_t* out_accepted = nullptr,
                                    const Qwen4SamplingParams* sampling_params = nullptr);

/* Dynamic-slot lossless batched DFlash2 (+ per-slot SuffixIndex) step across arbitrary active
 * slot_ids[0..B-1] (B in [1, qwen4_engine_batch_dflash2_cap(eng)]). Supports pure greedy AND
 * lossless mixed greedy + stochastic (temperature > 0) waves via exact GPU rejection sampling.
 * Writes out_count[i] in [1..8] emitted tokens into out_tokens_8x[i * 8 + k]. */
bool qwen4_engine_decode_slots_dflash2(Qwen4Engine* eng,
                                       uint32_t B,
                                       const uint32_t* slot_ids,
                                       const int32_t* input_tokens,
                                       const uint32_t* max_emit_per_slot,
                                       bool allow_dflash2,
                                       int32_t* out_tokens_8x,
                                       uint32_t* out_count,
                                       uint64_t* out_drafted = nullptr,
                                       uint64_t* out_accepted = nullptr,
                                       bool* out_ran_df_verify = nullptr,
                                       const Qwen4SamplingParams* sampling_params = nullptr,
                                       const uint8_t* ignore_eos_mask = nullptr);

/* Single-user lossless speculative step on slot 0 (DFlash2 / SuffixIndex / MTP).
 * Supports both greedy (sampling == nullptr or T <= 0) and exact stochastic rejection sampling (T > 0). */
bool qwen4_engine_spec_step_slot0(Qwen4Engine* eng,
                                  int32_t cur_tok,
                                  uint32_t max_emit,
                                  bool allow_mtp,
                                  bool allow_dflash2,
                                  std::vector<int32_t>& emitted_out,
                                  uint64_t* out_drafted = nullptr,
                                  uint64_t* out_accepted = nullptr,
                                  const Qwen4SamplingParams* sampling = nullptr,
                                  bool ignore_eos = false);

void qwen4_engine_suffix_reset(Qwen4Engine* eng);
void qwen4_engine_suffix_observe(Qwen4Engine* eng, int start_pos, const int32_t* tokens, uint32_t n);
void qwen4_engine_suffix_reset_slot(Qwen4Engine* eng, uint32_t sess);
void qwen4_engine_suffix_observe_slot(Qwen4Engine* eng, uint32_t sess, int start_pos, const int32_t* tokens, uint32_t n);
bool qwen4_engine_suffix_batch_has_match(const Qwen4Engine* eng, uint32_t B, const uint32_t* slot_ids);
bool qwen4_engine_ple_step_ok(Qwen4Engine* eng);
void qwen4_engine_sync_stream(Qwen4Engine* eng);
bool qwen4_engine_warmup_serving_graphs(Qwen4Engine* eng, double* out_warmup_ms = nullptr);
uint64_t qwen4_engine_lazy_graph_captures(const Qwen4Engine* eng);

/* Standalone GPU Radix Sampler test hook (copies h_logits[B, vocab] -> GPU, runs radix sampler, returns tokens). */
bool qwen4_engine_sample_logits_gpu(Qwen4Engine* eng,
                                    const float* h_logits,
                                    uint32_t B,
                                    const Qwen4SamplingParams* params,
                                    int32_t* out_tokens);

/* Standalone GPU Speculative Rejection Sampler test hook (copies h_logits[B, vocab] + h_draft_tokens[B] -> GPU,
 * runs exact lossless rejection sampling u < p(draft) + residual Gumbel-Max, returns sampled tokens). */
bool qwen4_engine_sample_spec_verify_gpu(Qwen4Engine* eng,
                                         const float* h_logits,
                                         const int32_t* h_draft_tokens,
                                         uint32_t B,
                                         const Qwen4SamplingParams* params,
                                         int32_t* out_tokens);

/* Runtime Activation Steering (.svec) APIs */
bool     qwen4_engine_has_steering(const Qwen4Engine* eng);
uint32_t qwen4_engine_num_steering_vectors(const Qwen4Engine* eng);
const std::vector<sparkles::SteeringVectorInfo>& qwen4_engine_steering_vectors(const Qwen4Engine* eng);
bool     qwen4_engine_load_steering_vec(Qwen4Engine* eng, const char* svec_path, std::string* err = nullptr);
void     qwen4_engine_set_slot_steering(Qwen4Engine* eng,
                                        uint32_t sess,
                                        int32_t vector_id,
                                        float proj_scale,
                                        float add_scale,
                                        bool active,
                                        bool prefill_active = false);

/* Multimodal Vision Prefill & 3D Interleaved M-RoPE APIs */
struct Qwen4VisionSpan {
    uint32_t     tok_offset   = 0u;
    uint32_t     tok_len      = 0u;
    uint32_t     grid_t       = 0u;
    uint32_t     grid_h       = 0u;
    uint32_t     grid_w       = 0u;
    uint64_t     content_hash = 0ull;
    const float* patches_f32  = nullptr;
    uint32_t     num_patches  = 0u;
};

struct Qwen4RaggedVisionSlice {
    const Qwen4VisionSpan* images            = nullptr;
    uint32_t               num_images        = 0u;
    uint32_t               prompt_tok_offset = 0u;
};

bool    qwen4_engine_has_vision(const Qwen4Engine* eng);
int32_t qwen4_engine_session_mrope_delta(const Qwen4Engine* eng, uint32_t sess);
bool    qwen4_engine_prefill_multimodal(Qwen4Engine* eng,
                                        uint32_t sess,
                                        const int32_t* tokens,
                                        uint32_t n_tokens,
                                        const Qwen4VisionSpan* images,
                                        uint32_t num_images,
                                        uint32_t prompt_tok_offset,
                                        int32_t* next_token_out,
                                        float* logits_out,
                                        bool compute_logits = true,
                                        const Qwen4SamplingParams* sampling = nullptr,
                                        bool init_spec = true);
bool    qwen4_engine_prefill_ragged_chunks_mm(Qwen4Engine* eng,
                                              uint32_t n_items,
                                              const Qwen4RaggedChunkItem* items,
                                              const Qwen4RaggedVisionSlice* vision_slices,
                                              int32_t* next_tokens_out);

/* Prefill-only DFlash2 BF16 target-tap dumper (skips lm_head; works without --dflash2 loaded). */
bool qwen4_engine_dump_dflash2_taps(
    Qwen4Engine* eng,
    const std::vector<std::vector<int32_t>>& sequences,
    const char* out_path,
    const std::vector<uint32_t>& tap_layers = {19u, 23u, 27u, 31u, 35u});
