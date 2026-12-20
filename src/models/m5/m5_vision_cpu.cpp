/*
 * Pure C++17 CPU Image Preprocessor for Mistral 5 Pixtral Vision Tower (Wave 3).
 *
 * Runs identically on macOS host tests and Linux/GB10 serving without CUDA.
 *   - Decodes PNG / JPEG / BMP / PPM via core/sparkles_image.h
 *   - Preserves aspect ratio while capping max dimension & rounding height/width
 *     to multiples of (patch_size * spatial_merge) = 32
 *   - Bilinear resize + CLIP channel normalization
 *   - Packs normalized patches as [patch_grid_h * patch_grid_w, 3 * patch_size * patch_size]
 *   - Computes deterministic 64-bit FNV-1a content hash for GPU VisionEmbedCache
 */

#include "m5_vision.h"
#include "core/sparkles_image.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kClipStd[3]  = {0.26862954f, 0.26130258f, 0.27577711f};

uint64_t fnv1a_64(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint32_t round_to_multiple(uint32_t v, uint32_t m) {
    if (m == 0u) return v;
    const uint32_t r = ((v + m / 2u) / m) * m;
    return std::max(r, m);
}

} /* anonymous namespace */

bool m5_vision_preprocess_rgb(const uint8_t* rgb,
                              uint32_t w, uint32_t h,
                              uint32_t patch_size,
                              uint32_t spatial_merge,
                              uint32_t max_image_size,
                              M5PreprocessedImage& out,
                              std::string& err) {
    err.clear();
    if (!rgb || w == 0u || h == 0u || patch_size == 0u || spatial_merge == 0u) {
        err = "invalid image dimensions or patch parameters";
        return false;
    }
    const uint32_t align = patch_size * spatial_merge;
    if (max_image_size < align) max_image_size = align;

    /* Aspect-preserving resize bounded by max_image_size, snapped to multiples of align */
    float scale = 1.0f;
    const uint32_t longest = std::max(w, h);
    if (longest > max_image_size) {
        scale = (float)max_image_size / (float)longest;
    }
    uint32_t rw = round_to_multiple((uint32_t)std::lround((float)w * scale), align);
    uint32_t rh = round_to_multiple((uint32_t)std::lround((float)h * scale), align);
    if (rw > max_image_size) rw = (max_image_size / align) * align;
    if (rh > max_image_size) rh = (max_image_size / align) * align;
    rw = std::max(rw, align);
    rh = std::max(rh, align);

    /* Bilinear resize into normalized CHW float buffer [3, rh, rw] */
    std::vector<float> chw((size_t)3u * rh * rw, 0.0f);
    const float sx = (float)w / (float)rw;
    const float sy = (float)h / (float)rh;

    for (uint32_t y = 0u; y < rh; ++y) {
        const float fy = ((float)y + 0.5f) * sy - 0.5f;
        const int y0 = std::max(0, std::min((int)h - 1, (int)std::floor(fy)));
        const int y1 = std::min((int)h - 1, y0 + 1);
        const float wy = std::max(0.0f, std::min(1.0f, fy - (float)y0));
        const float wy0 = 1.0f - wy;

        for (uint32_t x = 0u; x < rw; ++x) {
            const float fx = ((float)x + 0.5f) * sx - 0.5f;
            const int x0 = std::max(0, std::min((int)w - 1, (int)std::floor(fx)));
            const int x1 = std::min((int)w - 1, x0 + 1);
            const float wx = std::max(0.0f, std::min(1.0f, fx - (float)x0));
            const float wx0 = 1.0f - wx;

            const uint8_t* p00 = rgb + ((size_t)y0 * w + (size_t)x0) * 3u;
            const uint8_t* p01 = rgb + ((size_t)y0 * w + (size_t)x1) * 3u;
            const uint8_t* p10 = rgb + ((size_t)y1 * w + (size_t)x0) * 3u;
            const uint8_t* p11 = rgb + ((size_t)y1 * w + (size_t)x1) * 3u;

            for (uint32_t c = 0u; c < 3u; ++c) {
                const float v0 = wx0 * (float)p00[c] + wx * (float)p01[c];
                const float v1 = wx0 * (float)p10[c] + wx * (float)p11[c];
                const float v  = (wy0 * v0 + wy * v1) * (1.0f / 255.0f);
                const float norm = (v - kClipMean[c]) / kClipStd[c];
                chw[((size_t)c * rh + y) * rw + x] = norm;
            }
        }
    }

    /* Pack patches as [grid_h * grid_w, 3 * patch_size * patch_size] in CHW patch order */
    const uint32_t gh = rh / patch_size;
    const uint32_t gw = rw / patch_size;
    const uint32_t patch_dim = 3u * patch_size * patch_size;

    out.orig_w         = w;
    out.orig_h         = h;
    out.resized_w      = rw;
    out.resized_h      = rh;
    out.patch_grid_h   = gh;
    out.patch_grid_w   = gw;
    out.merged_grid_h  = gh / spatial_merge;
    out.merged_grid_w  = gw / spatial_merge;
    out.num_img_tokens = out.merged_grid_h * out.merged_grid_w;
    out.patches_f32.assign((size_t)gh * gw * patch_dim, 0.0f);

    for (uint32_t py = 0u; py < gh; ++py) {
        for (uint32_t px = 0u; px < gw; ++px) {
            float* dst = out.patches_f32.data() + ((size_t)py * gw + px) * patch_dim;
            size_t k = 0u;
            for (uint32_t c = 0u; c < 3u; ++c) {
                for (uint32_t dy = 0u; dy < patch_size; ++dy) {
                    const uint32_t sy_i = py * patch_size + dy;
                    const float* row = chw.data() + ((size_t)c * rh + sy_i) * rw + (size_t)px * patch_size;
                    std::memcpy(dst + k, row, (size_t)patch_size * sizeof(float));
                    k += patch_size;
                }
            }
        }
    }

    out.content_hash = fnv1a_64(out.patches_f32.data(),
                                out.patches_f32.size() * sizeof(float));
    return true;
}

bool m5_vision_prepare_image_bytes(const uint8_t* raw_bytes,
                                   size_t nbytes,
                                   const M5ModelConfig& cfg,
                                   sparkles::ImageSpanPayload& out_payload,
                                   std::string& err) {
    uint32_t w = 0u, h = 0u;
    std::vector<uint8_t> rgb;
    if (!sparkles::decode_image_rgb(raw_bytes, nbytes, w, h, rgb, err)) {
        return false;
    }

    const uint32_t ps = (cfg.vision_patch_size > 0u) ? cfg.vision_patch_size : 16u;
    const uint32_t sm = (cfg.vision_spatial_merge > 0u) ? cfg.vision_spatial_merge : 2u;
    const uint32_t max_side = (cfg.vision_max_image_size > 0u) ? cfg.vision_max_image_size : 1540u;

    auto prep = std::make_shared<M5PreprocessedImage>();
    if (!m5_vision_preprocess_rgb(rgb.data(), w, h, ps, sm, max_side, *prep, err)) {
        return false;
    }

    out_payload = sparkles::ImageSpanPayload{};
    out_payload.meta.tok_offset   = 0u; /* Set by M5Tokenizer::apply_chat_template */
    out_payload.meta.tok_len      = prep->num_img_tokens;
    out_payload.meta.grid_t       = 1u;
    out_payload.meta.grid_h       = prep->merged_grid_h;
    out_payload.meta.grid_w       = prep->merged_grid_w;
    out_payload.meta.content_hash = prep->content_hash;
    out_payload.backend_data      = std::move(prep);
    return true;
}
