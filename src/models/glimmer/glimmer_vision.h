#pragma once
/*
 * Native SM121 (GB10) Vision Encoder & Multimodal Projector API + CPU Preprocessor
 * for Muse-Glimmer-1.5-30B (`meta-models/Muse-Glimmer-1.5-30B`, `--arch glimmer`).
 *
 * Pure host header (ZERO __device__ / __global__ code and ZERO mandatory CUDA header
 * dependencies) so both plain C++17 serving/test TUs (`glimmer_backend.cpp`,
 * `glimmer_vision_cpu.cpp`) and CUDA TUs (`glimmer_vision.cu`, `glimmer_engine.cu`)
 * compile cleanly.
 *
 * Exact Muse-Glimmer-1.5 Vision Architecture:
 *   1. CPU Preprocessing (`glimmer_vision_cpu.cpp`):
 *        - Decode PNG/JPEG/BMP/PPM -> RGB via `core/sparkles_image.h`
 *        - Aspect-preserving `smart_resize` to multiples of `patch_size * merge_size = 28`
 *          under `max_image_tokens = 4096` (Lanczos-3 antialias resampling)
 *        - Normalize `(x / 255.0 - 0.5) / 0.5` -> `[-1.0, 1.0]`
 *        - Temporal duplication (`patch_temporal = 2`) & patchify into `(T=1, H_p, W_p)`
 *          with `(temporal=2, C=3, 14, 14) = 1176` temporal-major BF16 patches
 *        - Precompute `window_index`, `reverse_indices`, `cu_window_seqlens`, `cu_seqlens`,
 *          2D axial RoPE `(w+1, h+1)` coordinates, 32x32 bilinear `position_embedding_table`
 *          interpolation taps (`align_corners=False`, `padding="zeros"`, `use_ij_pos_encoding`),
 *          2x2 `pixel_shuffle` gather index, and 64-bit FNV-1a+splitmix64 `content_hash`
 *   2. GPU ViT-G/14 Encoder + Adapter + Projector (`glimmer_vision.cu`):
 *        - Supports BOTH ModelOpt mixed-precision weights (`Muse-Glimmer-1.5-30B-NVFP4`:
 *          `MXFP8` on `attn.{q,k,v,proj}` & `mlp.fc2`, `W4A16_NVFP4` on `mlp.fc1`, `BF16`
 *          on stem/norms/biases/adapter/projector) AND pure `BF16` checkpoints
 *        - `patch_embedding(1176 -> 1536)` + interpolated 32x32 `position_embedding_table`
 *        - `ln_pre` (LayerNorm, eps=1e-5, with bias) -> reorder by `window_index`
 *        - 2D axial RoPE (`theta=10000`, `head_dim=96`, `spatial_dim=48`, half-split `rotate_half`)
 *        - 50 ViT layers (3:1 `window_attention` / `full_attention` + last layer 49 `full_attention`):
 *            LayerNorm -> QKV(bias) -> 2D RoPE -> non-causal varlen HMMA FlashAttention -> proj(bias) + res
 *            LayerNorm -> fc1(bias, 8960) -> exact GELU -> fc2(bias, 1536) + res
 *        - Un-window via `reverse_indices` -> `ln_post` -> channel-major 2x2 `pixel_shuffle` (-> 6144)
 *        - `vision_adapter`: `fc1(6144 -> 4096) -> GELU -> fc2(4096 -> 4096) -> GELU` (2nd GELU!)
 *        - `vision_projection(4096 -> 6656)` -> weightless `perception_emb_norm` (RMSNorm, eps=1e-5)
 *        - Output: `[num_tokens, 6656]` BF16 ready for `prefill_chunk_multimodal()` scatter
 *          over `image_token_id = 200092` (`<|patch|>`).
 */

#include "glimmer_config.h"
#include "core/sparkles_types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/* Compile-time exact Muse-Glimmer-1.5-30B vision defaults */
static constexpr uint32_t GLIMMER_VIS_DEFAULT_DEPTH             = 50u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_HIDDEN            = 1536u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_INTERMEDIATE      = 8960u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_HEADS             = 16u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_HEAD_DIM          = 96u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_PATCH_SIZE        = 14u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_PATCH_TEMPORAL    = 2u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_MERGE_SIZE        = 2u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_IN_CHANNELS       = 3u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_PATCH_DIM         = 1176u; /* 2 * 3 * 14 * 14 */
static constexpr uint32_t GLIMMER_VIS_DEFAULT_POS_EMB_H         = 32u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_POS_EMB_W         = 32u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_WINDOW_PATCHES    = 32u;   /* pos_emb_height */
static constexpr uint32_t GLIMMER_VIS_DEFAULT_OUT_HIDDEN        = 6144u; /* 4 * 1536 */
static constexpr uint32_t GLIMMER_VIS_DEFAULT_PROJECTOR_HIDDEN  = 4096u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_TEXT_HIDDEN       = 6656u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_MAX_IMAGE_TOKENS  = 4096u;
static constexpr uint32_t GLIMMER_VIS_DEFAULT_MAX_DECODE_DIM    = 16384u;
static constexpr float    GLIMMER_VIS_DEFAULT_LN_EPS            = 1.0e-5f;
static constexpr float    GLIMMER_VIS_DEFAULT_ROPE_THETA        = 10000.0f;

enum GlimmerVisionAttnType : uint8_t {
    GLIMMER_VIS_ATTN_WINDOW = 0u, /* "window_attention" (cu_window_seqlens) */
    GLIMMER_VIS_ATTN_FULL   = 1u  /* "full_attention"   (cu_seqlens)        */
};

struct GlimmerVisionConfig {
    uint32_t hidden_size            = GLIMMER_VIS_DEFAULT_HIDDEN;
    uint32_t intermediate_size      = GLIMMER_VIS_DEFAULT_INTERMEDIATE;
    uint32_t num_hidden_layers      = GLIMMER_VIS_DEFAULT_DEPTH;
    uint32_t num_attention_heads    = GLIMMER_VIS_DEFAULT_HEADS;
    uint32_t patch_size             = GLIMMER_VIS_DEFAULT_PATCH_SIZE;
    uint32_t patch_temporal         = GLIMMER_VIS_DEFAULT_PATCH_TEMPORAL;
    uint32_t merge_size             = GLIMMER_VIS_DEFAULT_MERGE_SIZE;
    uint32_t pos_emb_height         = GLIMMER_VIS_DEFAULT_POS_EMB_H;
    uint32_t pos_emb_width          = GLIMMER_VIS_DEFAULT_POS_EMB_W;
    uint32_t out_hidden_size        = GLIMMER_VIS_DEFAULT_OUT_HIDDEN;
    uint32_t projector_hidden_size  = GLIMMER_VIS_DEFAULT_PROJECTOR_HIDDEN;
    uint32_t text_hidden_size       = GLIMMER_VIS_DEFAULT_TEXT_HIDDEN;
    uint32_t max_image_tokens       = GLIMMER_VIS_DEFAULT_MAX_IMAGE_TOKENS;
    float    layer_norm_eps         = GLIMMER_VIS_DEFAULT_LN_EPS;
    float    perception_norm_eps    = GLIMMER_VIS_DEFAULT_LN_EPS;
    float    rope_theta             = GLIMMER_VIS_DEFAULT_ROPE_THETA;
    bool     use_ij_pos_encoding    = true; /* Muse-Glimmer-1.5 default: true */

    /* Length == num_hidden_layers; default: 3:1 window/full + last layer full. */
    std::vector<GlimmerVisionAttnType> layer_types;

    uint32_t head_dim() const {
        return (num_attention_heads > 0u) ? (hidden_size / num_attention_heads) : 0u;
    }
    uint32_t patch_dim() const {
        return patch_temporal * GLIMMER_VIS_DEFAULT_IN_CHANNELS * patch_size * patch_size;
    }
    uint32_t window_patches() const {
        return (pos_emb_height > 0u) ? pos_emb_height : GLIMMER_VIS_DEFAULT_WINDOW_PATCHES;
    }
    uint32_t pos_emb_size() const {
        return pos_emb_height * pos_emb_width;
    }
    uint32_t resize_factor() const {
        return patch_size * merge_size;
    }
};

/* Preprocessed host-side image tensors & exact Muse-Glimmer-1.5 indexing metadata. */
struct GlimmerPreparedImage {
    uint32_t orig_w              = 0u;
    uint32_t orig_h              = 0u;
    uint32_t resized_w           = 0u;
    uint32_t resized_h           = 0u;
    uint32_t grid_t              = 1u;
    uint32_t grid_h              = 0u; /* resized_h / patch_size */
    uint32_t grid_w              = 0u; /* resized_w / patch_size */
    uint32_t merged_grid_h       = 0u; /* grid_h / merge_size    */
    uint32_t merged_grid_w       = 0u; /* grid_w / merge_size    */
    uint32_t patch_dim           = GLIMMER_VIS_DEFAULT_PATCH_DIM;
    uint32_t num_patches         = 0u; /* grid_t * grid_h * grid_w */
    uint32_t num_tokens          = 0u; /* grid_t * merged_grid_h * merged_grid_w */
    bool     use_ij_pos_encoding = true;
    uint64_t content_hash        = 0ull;

    /* [num_patches, patch_dim] raw IEEE BF16 uint16_t, temporal-major (T_p=2, C=3, ph=14, pw=14). */
    std::vector<uint16_t> patches_bf16;

    /* Bilinear 32x32 position_embedding_table interpolation taps (align_corners=False, padding="zeros"):
     * 4 taps per patch: [num_patches * 4] indices in [0..pos_emb_size-1] & FP32 weights. */
    std::vector<uint16_t> pos_interp_idx;
    std::vector<float>    pos_interp_wt;

    /* Window permutation & exact inverse permutation (argsort(window_index)). */
    std::vector<uint32_t> window_index;    /* [num_patches] */
    std::vector<uint32_t> reverse_indices; /* [num_patches] */

    /* Varlen cumulative sequence lengths for window_attention and full_attention. */
    std::vector<uint32_t> cu_window_seqlens; /* [num_windows + 1] */
    std::vector<uint32_t> cu_seqlens;        /* [grid_t + 1]      */

    /* Window-ordered 2D axial RoPE 1-indexed coordinates:
     * rope_pos_xy[2*i + 0] = col + 1 (x/width, rotates dims 0..23 / 48..71)
     * rope_pos_xy[2*i + 1] = row + 1 (y/height, rotates dims 24..47 / 72..95) */
    std::vector<uint16_t> rope_pos_xy; /* [num_patches * 2] */

    /* 2x2 spatial block gather index: groups each 2x2 block into 4 consecutive rows
     * before channel-major `.view(-1, 4, H).permute(0, 2, 1).reshape(-1, 4*H)`. */
    std::vector<uint32_t> pixel_shuffle_index; /* [num_patches] */
};

/* Optional stage capture for HF PyTorch reference parity debugging. */
struct GlimmerVisionDebugDump {
    bool capture_patch_pos     = false;
    bool capture_ln_pre        = false;
    bool capture_layer0        = false;
    bool capture_layer_last    = false;
    bool capture_ln_post       = false;
    bool capture_pixel_shuffle = false;
    bool capture_adapter       = false;

    std::vector<uint16_t> patch_pos_bf16;     /* [num_patches, 1536] (un-windowed) */
    std::vector<uint16_t> ln_pre_bf16;        /* [num_patches, 1536] (windowed)    */
    std::vector<uint16_t> layer0_bf16;        /* [num_patches, 1536] (windowed)    */
    std::vector<uint16_t> layer_last_bf16;    /* [num_patches, 1536] (windowed)    */
    std::vector<uint16_t> ln_post_bf16;       /* [num_patches, 1536] (un-windowed) */
    std::vector<uint16_t> pixel_shuffle_bf16; /* [num_tokens, 6144]                */
    std::vector<uint16_t> adapter_bf16;       /* [num_tokens, 4096]                */
};

/* ============================================================================
 * Pure C++17 CPU Configuration & Image Preprocessor (glimmer_vision_cpu.cpp)
 * ============================================================================ */

/* Populate default 50-layer 3:1 window/full + final-layer-full vision schedule. */
void glimmer_vision_fill_default_layer_types(GlimmerVisionConfig& cfg);

/* Parse vision_config from config.json + optional processor_config.json into GlimmerVisionConfig. */
bool glimmer_vision_load_config_json(const std::string& model_dir_or_file,
                                     GlimmerVisionConfig& out_cfg,
                                     std::string& err);

/* Exact Muse-Glimmer `smart_resize` (aspect-ratio-preserving snap to multiples of `factor`
 * under `max_tokens` merged token budget). */
void glimmer_vision_smart_resize(uint32_t height,
                                 uint32_t width,
                                 uint32_t factor,
                                 uint32_t max_tokens,
                                 uint32_t& out_h,
                                 uint32_t& out_w);

/* Preprocess raw row-major RGB uint8 [h, w, 3] into GlimmerPreparedImage. */
bool glimmer_vision_preprocess_rgb(const uint8_t* rgb,
                                   uint32_t w,
                                   uint32_t h,
                                   const GlimmerVisionConfig& vcfg,
                                   GlimmerPreparedImage& out,
                                   std::string& err);

/* Decode encoded image bytes (PNG/JPEG/BMP/PPM via core/sparkles_image.h) and preprocess
 * directly into a `sparkles::ImageSpanPayload` ready for GlimmerTokenizer & GlimmerBackend. */
bool glimmer_vision_prepare_image_bytes(const uint8_t* raw_bytes,
                                        size_t nbytes,
                                        const GlimmerVisionConfig& vcfg,
                                        sparkles::ImageSpanPayload& out_payload,
                                        std::string& err);

/* Convenience overload deriving GlimmerVisionConfig from GlimmerModelConfig defaults. */
bool glimmer_vision_prepare_image_bytes(const uint8_t* raw_bytes,
                                        size_t nbytes,
                                        const GlimmerModelConfig& cfg,
                                        sparkles::ImageSpanPayload& out_payload,
                                        std::string& err);

/* ============================================================================
 * Native SM121 CUDA Vision Encoder & Projector API (glimmer_vision.cu)
 * ============================================================================ */

struct GlimmerVisionModule;

/* Load all vision tower + vision adapter + vision projection weights from `model_dir`
 * (supports both ModelOpt mixed NVFP4/MXFP8 checkpoints and pure BF16 checkpoints).
 * Returns nullptr on failure (with optional error description in `*err`). */
GlimmerVisionModule* glimmer_vision_create(const char* model_dir,
                                           const GlimmerModelConfig* text_cfg = nullptr,
                                           std::string* err = nullptr);

void                       glimmer_vision_destroy(GlimmerVisionModule* vis);
bool                       glimmer_vision_is_ready(const GlimmerVisionModule* vis);
const GlimmerVisionConfig* glimmer_vision_config(const GlimmerVisionModule* vis);
const char*                glimmer_vision_quant_mode(const GlimmerVisionModule* vis);
double                     glimmer_vision_gpu_allocated_gb(const GlimmerVisionModule* vis);
size_t                     glimmer_vision_vram_bytes(const GlimmerVisionModule* vis);
double                     glimmer_vision_last_encode_ms(const GlimmerVisionModule* vis);

/* GPU LRU embedding cache keyed by `content_hash` (default: 16 entries, 256 MiB). */
void glimmer_vision_cache_configure(GlimmerVisionModule* vis,
                                    size_t max_entries,
                                    size_t max_bytes = 256ull * 1024ull * 1024ull);
void glimmer_vision_cache_clear(GlimmerVisionModule* vis);
void glimmer_vision_cache_stats(const GlimmerVisionModule* vis,
                                uint64_t* out_hits,
                                uint64_t* out_misses,
                                uint64_t* out_evictions,
                                size_t* out_entries,
                                size_t* out_bytes);

/* Encode a prepared `ImageSpanPayload` into caller-owned device buffer `d_out_bf16`
 * ([num_tokens, text_hidden_size] BF16), using the internal LRU cache keyed by content_hash.
 * `cuda_stream_ptr` is a `cudaStream_t` cast to `void*` (nullptr => default stream). */
bool glimmer_vision_encode_to_gpu(GlimmerVisionModule* vis,
                                  const sparkles::ImageSpanPayload& payload,
                                  void* d_out_bf16,
                                  uint32_t* out_num_tokens,
                                  void* cuda_stream_ptr,
                                  std::string* err = nullptr);

/* Encode a prepared image with LRU caching and return a non-owning device pointer to
 * `[img.num_tokens, text_hidden_size]` BF16 (valid until evicted or destroyed). */
const void* glimmer_vision_encode_cached(GlimmerVisionModule* vis,
                                         const GlimmerPreparedImage& img,
                                         void* cuda_stream_ptr = nullptr,
                                         std::string* err = nullptr);

/* Direct uncached encode into caller-owned device buffer `d_out_bf16`
 * ([img.num_tokens, text_hidden_size] BF16) with optional stage captures for parity checks. */
bool glimmer_vision_encode_uncached(GlimmerVisionModule* vis,
                                    const GlimmerPreparedImage& img,
                                    void* d_out_bf16,
                                    GlimmerVisionDebugDump* debug_dump = nullptr,
                                    void* cuda_stream_ptr = nullptr,
                                    std::string* err = nullptr);
