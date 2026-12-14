#pragma once
/*
 * Native SM121 (GB10) Vision Encoder API & CPU Preprocessor for Inkling-2-Mini.
 *
 * Pure host header (ZERO __device__ / __global__ code) so both CUDA translation
 * units (inkling2_engine.cu, test_inkling2_vision.cu) and plain C++17 serving
 * adapters (inkling2_backend.cpp, inkling2_tokenizer.cpp) can include it cleanly.
 *
 * Exact HF Inkling-2-Mini Vision Architecture:
 *   - Input: RGB uint8 [H, W, 3] (NO smart resize, NO aspect-ratio distortion)
 *   - Padding: bottom-and-right-only to [40*R, 40*C] with -1.0f on 0..255 scale
 *   - Normalization: (p / 255.0f - 0.5f) / 0.5f -> BF16
 *   - Patchification: R*C raster 40x40 tiles, each split into 4x 20x20 patches
 *     in [TL, TR, BL, BR] order, flattened [ph, pw, 3] (1200 dims)
 *   - Backbone: 23-layer ViT, H=1024, 16 heads x D=64, MLP=4096 (exact erf GELU),
 *     learned 32x32 2D bilinear pos-emb (align_corners=False), prepended CLS token,
 *     ln_pre (eps=1e-5), 2D axial adjacent-pair RoPE (width 0..31, height 32..63),
 *     full bidirectional non-causal attention, LayerScale (ls_1, ls_2)
 *   - Projector: strip CLS, 2x2 merge [R*C, 4096] -> proj_in -> erf GELU -> proj_out [R*C, 2304]
 */

#include <stddef.h>
#include <stdint.h>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(__CUDA_RUNTIME_H__) || \
    (defined(__has_include) && __has_include(<cuda_runtime.h>) && __has_include(<cuda_bf16.h>))
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#define INK2_VISION_HAS_CUDA 1
#endif

/* Compile-time exact Inkling-2-Mini vision constants */
static constexpr uint32_t INK2_VIS_DEPTH              = 23u;
static constexpr uint32_t INK2_VIS_H                  = 1024u;
static constexpr uint32_t INK2_VIS_HEADS              = 16u;
static constexpr uint32_t INK2_VIS_HEAD_DIM           = 64u;
static constexpr uint32_t INK2_VIS_MLP                = 4096u;
static constexpr uint32_t INK2_VIS_PATCH_SIZE         = 20u;
static constexpr uint32_t INK2_VIS_MERGE_SIZE         = 2u;
static constexpr uint32_t INK2_VIS_TILE_SIZE          = 40u;   /* 20 * 2 */
static constexpr uint32_t INK2_VIS_IN_CHANNELS        = 3u;
static constexpr uint32_t INK2_VIS_PATCH_DIM          = 1200u; /* 20 * 20 * 3 */
static constexpr uint32_t INK2_VIS_MERGED_DIM         = 4096u; /* 4 * 1024 */
static constexpr uint32_t INK2_VIS_PROJ_HIDDEN        = 4096u;
static constexpr uint32_t INK2_VIS_OUT_H              = 2304u;
static constexpr uint32_t INK2_VIS_POSEMB_GRID        = 32u;
static constexpr uint32_t INK2_VIS_POSEMB_SIZE        = 1024u; /* 32 * 32 */
static constexpr float    INK2_VIS_LN_EPS             = 1.0e-5f;
static constexpr float    INK2_VIS_ATTN_SCALE         = 0.125f; /* 1 / sqrt(64) */
static constexpr double   INK2_VIS_ROPE_THETA         = 10000.0;
static constexpr uint32_t INK2_VIS_DEFAULT_MAX_DIM    = 4096u;
static constexpr uint32_t INK2_VIS_DEFAULT_MAX_TOKENS = 10609u; /* ceil(4096/40)^2 = 103^2 */

/* Preprocessed host-side patch tensor + metadata ready for GPU vision encoding.
 * Follows sparkles::ImageSpanMeta convention: grid_t = 1, grid_h = 2*R, grid_w = 2*C,
 * num_tokens = R*C. */
struct Inkling2PreparedImage {
    uint32_t src_height   = 0u;
    uint32_t src_width    = 0u;
    uint32_t tile_rows    = 0u; /* R = ceil(H / 40) */
    uint32_t tile_cols    = 0u; /* C = ceil(W / 40) */
    uint32_t grid_t       = 1u;
    uint32_t grid_h       = 0u; /* Gh = 2 * R */
    uint32_t grid_w       = 0u; /* Gw = 2 * C */
    uint32_t num_patches  = 0u; /* 4 * R * C */
    uint32_t num_tokens   = 0u; /* N_vis = R * C */
    uint64_t content_hash = 0ull;
    std::vector<uint16_t> patches_bf16; /* [4*R*C, 1200] raw IEEE BF16 uint16_t */
};

/* Optional intermediate stage dump for oracle parity verification. */
struct Inkling2VisionDebugDump {
    bool capture_ln_pre  = false;
    bool capture_block0  = false;
    bool capture_block22 = false;

    std::vector<uint16_t> ln_pre_bf16;  /* [4*R*C + 1, 1024] raw BF16 */
    std::vector<uint16_t> block0_bf16;  /* [4*R*C + 1, 1024] raw BF16 */
    std::vector<uint16_t> block22_bf16; /* [4*R*C + 1, 1024] raw BF16 */
};

/* Decode encoded image bytes (PNG/JPEG/BMP/PPM via sparkles::decode_image_rgb) and
 * patchify into Inkling2PreparedImage. Rejects zero/oversized images with an error message. */
bool inkling2_prepare_image_bytes(
    const uint8_t* raw_bytes,
    size_t len,
    Inkling2PreparedImage& out,
    std::string& err,
    uint32_t max_dim = INK2_VIS_DEFAULT_MAX_DIM,
    uint32_t max_vision_tokens = INK2_VIS_DEFAULT_MAX_TOKENS);

/* Patchify raw row-major RGB uint8 [H, W, 3] directly (for exact pixel-level parity). */
bool inkling2_prepare_image_rgb(
    const uint8_t* rgb,
    uint32_t H,
    uint32_t W,
    Inkling2PreparedImage& out,
    std::string& err,
    uint32_t max_dim = INK2_VIS_DEFAULT_MAX_DIM,
    uint32_t max_vision_tokens = INK2_VIS_DEFAULT_MAX_TOKENS);

/* Opaque GPU vision encoder handle (owns weights, scratch, cuBLASLt handle, and LRU cache). */
struct Inkling2VisionEncoder;

#ifdef INK2_VISION_HAS_CUDA

/* Load all 422 BF16 `model.visual.*` tensors from <model_dir>/model-00001-of-00001.safetensors
 * (or directly from a .safetensors path). When use_fp8 == true, quantizes layers 8..22
 * (qkv, out_proj, c_fc, c_proj) and proj_in per-row to FP8 E4M3 on GPU while keeping
 * patch_embedding, sensitivity-critical early layers 0..7, and proj_out in BF16
 * (~195 MiB VRAM saved, cosine_sim >= 0.995, consistent speedup). Returns nullptr on failure. */
Inkling2VisionEncoder* inkling2_vision_load(
    const char* model_dir,
    bool use_fp8,
    cudaStream_t stream = nullptr);

/* Release all GPU weights, scratch, LRU cache, and cuBLASLt resources. */
void inkling2_vision_free(Inkling2VisionEncoder* enc);

/* Query active precision mode and total resident weight VRAM in bytes. */
bool   inkling2_vision_is_fp8(const Inkling2VisionEncoder* enc);
size_t inkling2_vision_vram_bytes(const Inkling2VisionEncoder* enc);

/* Configure or clear the per-encoder GPU LRU embedding cache (default: 16 entries, 256 MiB). */
void inkling2_vision_cache_configure(
    Inkling2VisionEncoder* enc,
    size_t max_entries,
    size_t max_bytes = 256ull * 1024ull * 1024ull);
void inkling2_vision_cache_clear(Inkling2VisionEncoder* enc);
void inkling2_vision_cache_stats(
    const Inkling2VisionEncoder* enc,
    uint64_t* out_hits,
    uint64_t* out_misses,
    uint64_t* out_evictions,
    size_t* out_entries,
    size_t* out_bytes);

/* Encode a prepared image with LRU caching keyed by img.content_hash.
 * Returns a non-owning device pointer to [img.num_tokens, 2304] BF16 embeddings
 * (valid until evicted from the cache or encoder is freed), or nullptr on error. */
const __nv_bfloat16* inkling2_vision_encode_cached(
    Inkling2VisionEncoder* enc,
    const Inkling2PreparedImage& img,
    cudaStream_t stream = nullptr);

/* Direct uncached encode into caller-owned device buffer d_out_bf16 [img.num_tokens, 2304] BF16,
 * with optional intermediate stage captures for oracle verification. */
bool inkling2_vision_encode_debug(
    Inkling2VisionEncoder* enc,
    const Inkling2PreparedImage& img,
    __nv_bfloat16* d_out_bf16,
    Inkling2VisionDebugDump* debug_dump,
    cudaStream_t stream = nullptr,
    std::string* err = nullptr);

#endif /* INK2_VISION_HAS_CUDA */
