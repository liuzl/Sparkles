#pragma once
/*
 * Wave 3: Native SM121 CUDA Pixtral Vision Encoder + Mistral3 Spatial Merger
 * for Mistral 5 Nano & Mistral 5 Flash (NemotronShortcutForConditionalGeneration).
 *
 * Pure host header: CPU image preprocessing (m5_vision_preprocess_rgb) runs
 * identically on macOS and Linux/GB10; GPU encoding (m5_vision_encode_gpu) runs
 * natively on SM121 CUDA without Python/PyTorch.
 *
 * Architecture (matching vllm/models/nemotron_shortcut/nvidia/vision.py & Pixtral):
 *   1. RGB resize to multiple of (patch_size * spatial_merge_size) = 32,
 *      CLIP normalization (mean=[0.48145466, 0.4578275, 0.40821073],
 *                          std =[0.26862954, 0.26130258, 0.27577711])
 *   2. Patch Conv2d [vision_H, 3, patch_size, patch_size] -> [N_patches, vision_H]
 *   3. ln_pre (RMSNorm)
 *   4. vision_num_layers x Pixtral Transformer blocks:
 *        - attention_norm (RMSNorm)
 *        - Q/K/V projections + 2D Axial RoPE (theta=10000) + full bidirectional FA
 *        - o_proj + residual
 *        - ffn_norm (RMSNorm) + SwiGLU (gate_proj/up_proj/down_proj) + residual
 *   5. Mistral3 Spatial Merger (multi_modal_projector):
 *        - norm (RMSNorm over vision_H)
 *        - 2x2 spatial patch concat [N_merged, 4 * vision_H] -> patch_merger.merging_layer [vision_H, 4*vision_H]
 *        - linear_1 [text_H, vision_H] -> GELU -> linear_2 [text_H, text_H]
 */

#include "m5_config.h"
#include "core/sparkles_tokenizer.h"

#include <stdint.h>
#include <string>
#include <vector>

struct M5VisionModule;

struct M5PreprocessedImage {
    uint32_t           orig_w        = 0u;
    uint32_t           orig_h        = 0u;
    uint32_t           resized_w     = 0u;
    uint32_t           resized_h     = 0u;
    uint32_t           patch_grid_h  = 0u; /* resized_h / patch_size */
    uint32_t           patch_grid_w  = 0u; /* resized_w / patch_size */
    uint32_t           merged_grid_h = 0u; /* patch_grid_h / spatial_merge */
    uint32_t           merged_grid_w = 0u; /* patch_grid_w / spatial_merge */
    uint32_t           num_img_tokens = 0u; /* merged_grid_h * merged_grid_w */
    uint64_t           content_hash  = 0ull;
    /* Normalized CHW float32 patches packed as [patch_grid_h * patch_grid_w, 3 * patch_size * patch_size] */
    std::vector<float> patches_f32;
};

/* Pure C++17 CPU image preprocessor (runs on macOS & GB10):
 * Decodes/resizes RGB pixels into Pixtral normalized patches + merged grid metadata. */
bool m5_vision_preprocess_rgb(const uint8_t* rgb,
                              uint32_t w, uint32_t h,
                              uint32_t patch_size,
                              uint32_t spatial_merge,
                              uint32_t max_image_size,
                              M5PreprocessedImage& out,
                              std::string& err);

/* Pure C++17 high-level prepare_image helper for M5Backend::prepare_image (uses sparkles_image.h). */
bool m5_vision_prepare_image_bytes(const uint8_t* raw_bytes,
                                   size_t nbytes,
                                   const M5ModelConfig& cfg,
                                   sparkles::ImageSpanPayload& out_payload,
                                   std::string& err);

/* CUDA Vision Tower lifecycle & GPU encoding (implemented in m5_vision.cu). */
M5VisionModule* m5_vision_create(const char* model_dir,
                                 const M5ModelConfig& cfg,
                                 bool vision_fp8);
void            m5_vision_destroy(M5VisionModule* vis);
bool            m5_vision_is_ready(const M5VisionModule* vis);
bool            m5_vision_is_fp8(const M5VisionModule* vis);
double          m5_vision_gpu_allocated_gb(const M5VisionModule* vis);
double          m5_vision_last_encode_ms(const M5VisionModule* vis);

/* Encode a prepared ImageSpanPayload on GPU into d_out_embeds [num_img_tokens, text_H] BF16.
 * Uses an internal LRU cache keyed by content_hash so repeated images in multi-turn chats
 * skip the ViT forward pass entirely. */
bool m5_vision_encode_to_gpu(M5VisionModule* vis,
                             const sparkles::ImageSpanPayload& payload,
                             void* d_out_bf16,
                             uint32_t* out_num_tokens,
                             void* cuda_stream_ptr);
