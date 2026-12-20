/*
 * Pure C++17 CPU Configuration Parser & Image Preprocessor for Muse-Glimmer-1.5-30B.
 *
 * Runs identically on any CPU host without CUDA:
 *   - Decodes PNG / JPEG / BMP / PPM via core/sparkles_image.h
 *   - Aspect-preserving `smart_resize` to multiples of `patch_size * merge_size = 28`
 *     under `max_image_tokens = 4096`
 *   - Separable Lanczos-3 antialias resampling + `(x / 255.0 - 0.5) / 0.5` normalization
 *   - Temporal duplication (`patch_temporal = 2`) & temporal-major `(T_p, C, ph, pw)`
 *     patchification into IEEE BF16 `[num_patches, 1176]`
 *   - Exact Muse-Glimmer-1.5 indexing metadata:
 *       * `pos_interp_idx` / `pos_interp_wt` (32x32 bilinear, align_corners=False,
 *         padding="zeros", honoring `use_ij_pos_encoding`)
 *       * `window_index`, `reverse_indices`, `cu_window_seqlens`, `cu_seqlens`
 *       * Window-ordered 2D axial RoPE `(w + 1, h + 1)` coordinates
 *       * 2x2 `pixel_shuffle_index`
 *       * 64-bit FNV-1a + splitmix64 `content_hash` for multimodal prefix caching
 */

#include "glimmer_vision.h"
#include "core/sparkles_image.h"
#include "sparkles_json.h"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

bool file_exists(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool dir_exists(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool read_text_file(const std::string& p, std::string& out) {
    std::ifstream f(p, std::ios::in | std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

std::string parent_dir(const std::string& p) {
    const size_t slash = p.find_last_of('/');
    return (slash != std::string::npos) ? p.substr(0u, slash) : ".";
}

std::string resolve_config_path(const std::string& path) {
    if (dir_exists(path)) {
        return path + "/config.json";
    }
    if (path.size() >= 11u && path.substr(path.size() - 11u) == "config.json") {
        return path;
    }
    const std::string sib = parent_dir(path) + "/config.json";
    if (file_exists(sib)) return sib;
    return path;
}

uint32_t json_u32(const sparkles::JsonValue* obj, const char* key, uint32_t def) {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_number()) return def;
    int64_t iv = 0;
    if (v->try_int64(iv) && iv >= 0) return static_cast<uint32_t>(iv);
    double dv = 0.0;
    if (v->try_double(dv) && dv >= 0.0) return static_cast<uint32_t>(dv);
    return def;
}

float json_f32(const sparkles::JsonValue* obj, const char* key, float def) {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_number()) return def;
    double dv = 0.0;
    if (v->try_double(dv)) return static_cast<float>(dv);
    return def;
}

bool json_bool(const sparkles::JsonValue* obj, const char* key, bool def) {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_bool()) return def;
    return v->bval;
}

static inline uint16_t host_f32_to_bf16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(float));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

uint64_t hash_prepared_image(uint32_t grid_t,
                             uint32_t grid_h,
                             uint32_t grid_w,
                             uint32_t patch_dim,
                             bool use_ij,
                             const uint16_t* patches_bf16,
                             size_t num_bf16) {
    uint64_t h = 14695981039346656037ull;
    auto mix_u32 = [&h](uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            h ^= static_cast<uint64_t>((v >> (i * 8)) & 0xFFu);
            h *= 1099511628211ull;
        }
    };
    mix_u32(grid_t);
    mix_u32(grid_h);
    mix_u32(grid_w);
    mix_u32(patch_dim);
    mix_u32(use_ij ? 1u : 0u);

    const uint8_t* p = reinterpret_cast<const uint8_t*>(patches_bf16);
    const size_t nbytes = num_bf16 * sizeof(uint16_t);
    for (size_t i = 0u; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return splitmix64(h);
}

static inline double sinc_d(double x) {
    if (std::abs(x) < 1e-8) return 1.0;
    const double px = kPi * x;
    return std::sin(px) / px;
}

static inline double lanczos3_kernel(double x) {
    const double ax = std::abs(x);
    if (ax >= 3.0) return 0.0;
    return sinc_d(ax) * sinc_d(ax / 3.0);
}

struct AxisTaps {
    int32_t              kstart = 0;
    int32_t              ksize  = 0;
    std::vector<float>   weights;
};

/* Precompute 1D separable antialias Lanczos-3 resampling filter taps matching Pillow/torchvision. */
void build_lanczos3_taps(uint32_t src_len, uint32_t dst_len, std::vector<AxisTaps>& out_taps) {
    out_taps.resize(dst_len);
    const double scale        = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const double filter_scale = (scale > 1.0) ? scale : 1.0;
    const double support      = 3.0 * filter_scale;
    const double inv_fscale   = 1.0 / filter_scale;

    for (uint32_t dst = 0u; dst < dst_len; ++dst) {
        const double center = (static_cast<double>(dst) + 0.5) * scale;
        int32_t xmin = static_cast<int32_t>(std::floor(center - support + 0.5));
        int32_t xmax = static_cast<int32_t>(std::floor(center + support + 0.5));
        if (xmin < 0) xmin = 0;
        if (xmax > static_cast<int32_t>(src_len)) xmax = static_cast<int32_t>(src_len);
        if (xmax <= xmin) {
            xmin = std::max<int32_t>(0, std::min<int32_t>(static_cast<int32_t>(src_len) - 1,
                                                         static_cast<int32_t>(std::floor(center))));
            xmax = xmin + 1;
        }
        const int32_t ksize = xmax - xmin;
        AxisTaps& t = out_taps[dst];
        t.kstart = xmin;
        t.ksize  = ksize;
        t.weights.resize(static_cast<size_t>(ksize));

        double wsum = 0.0;
        for (int32_t i = 0; i < ksize; ++i) {
            const double d = (static_cast<double>(xmin + i) + 0.5 - center) * inv_fscale;
            const double w = lanczos3_kernel(d);
            t.weights[static_cast<size_t>(i)] = static_cast<float>(w);
            wsum += w;
        }
        if (std::abs(wsum) > 1e-12) {
            const float inv_wsum = static_cast<float>(1.0 / wsum);
            for (int32_t i = 0; i < ksize; ++i) {
                t.weights[static_cast<size_t>(i)] *= inv_wsum;
            }
        } else {
            t.weights.assign(static_cast<size_t>(ksize), 1.0f / static_cast<float>(ksize));
        }
    }
}

/* Separable Lanczos-3 RGB resize into normalized CHW float32 [3, dst_h, dst_w] in [-1.0, 1.0]. */
void resize_and_normalize_rgb_chw(const uint8_t* rgb,
                                  uint32_t src_w,
                                  uint32_t src_h,
                                  uint32_t dst_w,
                                  uint32_t dst_h,
                                  std::vector<float>& out_chw) {
    out_chw.resize(static_cast<size_t>(3u) * dst_h * dst_w);
    constexpr float kScaleToNorm = 2.0f / 255.0f;

    /* Exact fast path when no resize is required */
    if (src_w == dst_w && src_h == dst_h) {
        const size_t plane = static_cast<size_t>(dst_h) * dst_w;
        float* r_dst = out_chw.data();
        float* g_dst = r_dst + plane;
        float* b_dst = g_dst + plane;
        for (size_t i = 0u; i < plane; ++i) {
            r_dst[i] = static_cast<float>(rgb[3u * i + 0u]) * kScaleToNorm - 1.0f;
            g_dst[i] = static_cast<float>(rgb[3u * i + 1u]) * kScaleToNorm - 1.0f;
            b_dst[i] = static_cast<float>(rgb[3u * i + 2u]) * kScaleToNorm - 1.0f;
        }
        return;
    }

    std::vector<AxisTaps> x_taps;
    std::vector<AxisTaps> y_taps;
    build_lanczos3_taps(src_w, dst_w, x_taps);
    build_lanczos3_taps(src_h, dst_h, y_taps);

    /* Horizontal pass: [src_h, dst_w, 3] */
    std::vector<float> tmp(static_cast<size_t>(src_h) * dst_w * 3u, 0.0f);
    for (uint32_t sy = 0u; sy < src_h; ++sy) {
        const uint8_t* src_row = rgb + static_cast<size_t>(sy) * src_w * 3u;
        float*         tmp_row = tmp.data() + static_cast<size_t>(sy) * dst_w * 3u;
        for (uint32_t dx = 0u; dx < dst_w; ++dx) {
            const AxisTaps& xt = x_taps[dx];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            const uint8_t* sp = src_row + static_cast<size_t>(xt.kstart) * 3u;
            for (int32_t i = 0; i < xt.ksize; ++i) {
                const float w = xt.weights[static_cast<size_t>(i)];
                r += w * static_cast<float>(sp[3 * i + 0]);
                g += w * static_cast<float>(sp[3 * i + 1]);
                b += w * static_cast<float>(sp[3 * i + 2]);
            }
            tmp_row[3u * dx + 0u] = r;
            tmp_row[3u * dx + 1u] = g;
            tmp_row[3u * dx + 2u] = b;
        }
    }

    /* Vertical pass -> clamp [0, 255] -> normalize (v / 255 - 0.5) / 0.5 -> CHW */
    const size_t plane = static_cast<size_t>(dst_h) * dst_w;
    float* r_dst = out_chw.data();
    float* g_dst = r_dst + plane;
    float* b_dst = g_dst + plane;

    for (uint32_t dy = 0u; dy < dst_h; ++dy) {
        const AxisTaps& yt = y_taps[dy];
        const size_t row_off = static_cast<size_t>(dy) * dst_w;
        for (uint32_t dx = 0u; dx < dst_w; ++dx) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int32_t i = 0; i < yt.ksize; ++i) {
                const float w = yt.weights[static_cast<size_t>(i)];
                const float* tp = tmp.data() + (static_cast<size_t>(yt.kstart + i) * dst_w + dx) * 3u;
                r += w * tp[0];
                g += w * tp[1];
                b += w * tp[2];
            }
            r = std::max(0.0f, std::min(255.0f, r));
            g = std::max(0.0f, std::min(255.0f, g));
            b = std::max(0.0f, std::min(255.0f, b));
            r_dst[row_off + dx] = r * kScaleToNorm - 1.0f;
            g_dst[row_off + dx] = g * kScaleToNorm - 1.0f;
            b_dst[row_off + dx] = b * kScaleToNorm - 1.0f;
        }
    }
}

} /* anonymous namespace */

void glimmer_vision_fill_default_layer_types(GlimmerVisionConfig& cfg) {
    cfg.layer_types.resize(cfg.num_hidden_layers);
    for (uint32_t i = 0u; i < cfg.num_hidden_layers; ++i) {
        const bool is_full = (((i + 1u) % 4u) == 0u) || ((i + 1u) == cfg.num_hidden_layers);
        cfg.layer_types[i] = is_full ? GLIMMER_VIS_ATTN_FULL : GLIMMER_VIS_ATTN_WINDOW;
    }
}

bool glimmer_vision_load_config_json(const std::string& model_dir_or_file,
                                     GlimmerVisionConfig& out_cfg,
                                     std::string& err) {
    err.clear();
    const std::string cfg_path = resolve_config_path(model_dir_or_file);
    std::string raw;
    if (!read_text_file(cfg_path, raw)) {
        err = "glimmer_vision: cannot read config.json at " + cfg_path;
        return false;
    }
    sparkles::JsonValue root;
    std::string jerr;
    if (!sparkles::JsonParser::parse(raw, root, &jerr) || !root.is_object()) {
        err = "glimmer_vision: invalid config.json (" + cfg_path + "): " + jerr;
        return false;
    }

    GlimmerVisionConfig cfg{};
    cfg.out_hidden_size       = json_u32(&root, "out_hidden_size",       cfg.out_hidden_size);
    cfg.projector_hidden_size = json_u32(&root, "projector_hidden_size", cfg.projector_hidden_size);

    if (const sparkles::JsonValue* tc = root.get("text_config")) {
        if (tc->is_object()) {
            cfg.text_hidden_size    = json_u32(tc, "hidden_size",  cfg.text_hidden_size);
            cfg.perception_norm_eps = json_f32(tc, "rms_norm_eps", cfg.perception_norm_eps);
        }
    } else {
        cfg.text_hidden_size    = json_u32(&root, "hidden_size",  cfg.text_hidden_size);
        cfg.perception_norm_eps = json_f32(&root, "rms_norm_eps", cfg.perception_norm_eps);
    }

    const sparkles::JsonValue* vc = root.get("vision_config");
    if (!vc || !vc->is_object()) {
        err = "glimmer_vision: missing vision_config in " + cfg_path;
        return false;
    }

    cfg.hidden_size           = json_u32(vc, "hidden_size",         cfg.hidden_size);
    cfg.intermediate_size     = json_u32(vc, "intermediate_size",   cfg.intermediate_size);
    cfg.num_hidden_layers     = json_u32(vc, "num_hidden_layers",   cfg.num_hidden_layers);
    cfg.num_attention_heads   = json_u32(vc, "num_attention_heads", cfg.num_attention_heads);
    cfg.patch_size            = json_u32(vc, "patch_size",          cfg.patch_size);
    cfg.patch_temporal        = json_u32(vc, "patch_temporal",      cfg.patch_temporal);
    cfg.merge_size            = json_u32(vc, "merge_size",          json_u32(vc, "spatial_merge_size", cfg.merge_size));
    cfg.pos_emb_height        = json_u32(vc, "pos_emb_height",      cfg.pos_emb_height);
    cfg.pos_emb_width         = json_u32(vc, "pos_emb_width",       cfg.pos_emb_width);
    cfg.layer_norm_eps        = json_f32(vc, "layer_norm_eps",      cfg.layer_norm_eps);
    cfg.use_ij_pos_encoding   = json_bool(vc, "use_ij_pos_encoding", cfg.use_ij_pos_encoding);
    cfg.rope_theta            = json_f32(vc, "rope_theta",          cfg.rope_theta);

    if (const sparkles::JsonValue* rp = vc->get("rope_parameters")) {
        if (rp->is_object()) {
            cfg.rope_theta = json_f32(rp, "rope_theta", cfg.rope_theta);
        }
    }

    glimmer_vision_fill_default_layer_types(cfg);
    if (const sparkles::JsonValue* lt = vc->get("layer_types")) {
        if (lt->is_array()) {
            if (lt->arr.size() != cfg.num_hidden_layers) {
                err = "glimmer_vision: vision_config.layer_types length mismatch";
                return false;
            }
            for (uint32_t i = 0u; i < cfg.num_hidden_layers; ++i) {
                if (!lt->arr[i].is_string()) {
                    err = "glimmer_vision: non-string vision_config.layer_types entry";
                    return false;
                }
                const std::string& s = lt->arr[i].sval;
                if (s == "full_attention" || s == "full") {
                    cfg.layer_types[i] = GLIMMER_VIS_ATTN_FULL;
                } else if (s == "window_attention" || s == "window") {
                    cfg.layer_types[i] = GLIMMER_VIS_ATTN_WINDOW;
                } else {
                    err = "glimmer_vision: unknown vision layer_type '" + s + "'";
                    return false;
                }
            }
        }
    }

    /* Optional sibling processor_config.json (reads max_image_tokens) */
    {
        const std::string proc_path = parent_dir(cfg_path) + "/processor_config.json";
        std::string proc_raw;
        sparkles::JsonValue proc_root;
        if (file_exists(proc_path) && read_text_file(proc_path, proc_raw) &&
            sparkles::JsonParser::parse(proc_raw, proc_root, nullptr) && proc_root.is_object()) {
            if (const sparkles::JsonValue* ip = proc_root.get("image_processor")) {
                if (ip->is_object()) {
                    cfg.max_image_tokens = json_u32(ip, "max_image_tokens", cfg.max_image_tokens);
                }
            }
            cfg.max_image_tokens = json_u32(&proc_root, "max_image_tokens", cfg.max_image_tokens);
        }
    }

    if (cfg.hidden_size == 0u || cfg.intermediate_size == 0u || cfg.num_hidden_layers == 0u ||
        cfg.num_attention_heads == 0u || (cfg.hidden_size % cfg.num_attention_heads) != 0u ||
        cfg.patch_size == 0u || cfg.patch_temporal == 0u || cfg.merge_size == 0u ||
        cfg.pos_emb_height == 0u || cfg.pos_emb_width == 0u || cfg.max_image_tokens == 0u) {
        err = "glimmer_vision: invalid vision_config dimensions in " + cfg_path;
        return false;
    }

    out_cfg = std::move(cfg);
    return true;
}

void glimmer_vision_smart_resize(uint32_t height,
                                 uint32_t width,
                                 uint32_t factor,
                                 uint32_t max_tokens,
                                 uint32_t& out_h,
                                 uint32_t& out_w) {
    if (factor == 0u) factor = 28u;
    if (max_tokens == 0u) max_tokens = GLIMMER_VIS_DEFAULT_MAX_IMAGE_TOKENS;
    if (height == 0u || width == 0u) {
        out_h = factor;
        out_w = factor;
        return;
    }

    double ideal_h = static_cast<double>(height) / static_cast<double>(factor);
    double ideal_w = static_cast<double>(width) / static_cast<double>(factor);
    const double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;

    if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
        ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
        ideal_w = ideal_h * ratio;
    }

    const int64_t h_lo = static_cast<int64_t>(std::floor(ideal_h));
    const int64_t h_hi = static_cast<int64_t>(std::ceil(ideal_h));
    const int64_t w_lo = static_cast<int64_t>(std::floor(ideal_w));
    const int64_t w_hi = static_cast<int64_t>(std::ceil(ideal_w));

    std::vector<std::pair<int64_t, int64_t>> candidates;
    candidates.reserve(4u);
    const int64_t hs[2] = {h_lo, h_hi};
    const int64_t ws[2] = {w_lo, w_hi};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int64_t ph = hs[i];
            const int64_t pw = ws[j];
            if (ph >= 1 && pw >= 1 &&
                static_cast<uint64_t>(ph) * static_cast<uint64_t>(pw) <= static_cast<uint64_t>(max_tokens)) {
                const std::pair<int64_t, int64_t> cand{ph, pw};
                if (std::find(candidates.begin(), candidates.end(), cand) == candidates.end()) {
                    candidates.push_back(cand);
                }
            }
        }
    }

    if (candidates.empty()) {
        int64_t ph = std::max<int64_t>(1, static_cast<int64_t>(std::llround(ideal_h)));
        int64_t pw = std::max<int64_t>(1, static_cast<int64_t>(std::llround(ideal_w)));
        while (static_cast<uint64_t>(ph) * static_cast<uint64_t>(pw) > static_cast<uint64_t>(max_tokens)) {
            if (ph >= pw && ph > 1) --ph;
            else if (pw > 1) --pw;
            else break;
        }
        candidates.push_back({ph, pw});
    }

    const double target_aspect = static_cast<double>(height) / static_cast<double>(width);
    double best_err = std::numeric_limits<double>::infinity();
    std::pair<int64_t, int64_t> best = candidates[0];
    for (const auto& c : candidates) {
        const double cand_aspect = static_cast<double>(c.first) / static_cast<double>(c.second);
        const double diff = std::abs(cand_aspect - target_aspect);
        if (diff < best_err) {
            best_err = diff;
            best     = c;
        }
    }

    out_h = static_cast<uint32_t>(best.first) * factor;
    out_w = static_cast<uint32_t>(best.second) * factor;
}

bool glimmer_vision_preprocess_rgb(const uint8_t* rgb,
                                   uint32_t w,
                                   uint32_t h,
                                   const GlimmerVisionConfig& vcfg,
                                   GlimmerPreparedImage& out,
                                   std::string& err) {
    err.clear();
    if (!rgb || w == 0u || h == 0u) {
        err = "glimmer_vision: invalid RGB image buffer or zero dimensions";
        return false;
    }
    const uint32_t ps     = (vcfg.patch_size > 0u) ? vcfg.patch_size : GLIMMER_VIS_DEFAULT_PATCH_SIZE;
    const uint32_t pt     = (vcfg.patch_temporal > 0u) ? vcfg.patch_temporal : GLIMMER_VIS_DEFAULT_PATCH_TEMPORAL;
    const uint32_t ms     = (vcfg.merge_size > 0u) ? vcfg.merge_size : GLIMMER_VIS_DEFAULT_MERGE_SIZE;
    const uint32_t pos_h  = (vcfg.pos_emb_height > 0u) ? vcfg.pos_emb_height : GLIMMER_VIS_DEFAULT_POS_EMB_H;
    const uint32_t pos_w  = (vcfg.pos_emb_width > 0u) ? vcfg.pos_emb_width : GLIMMER_VIS_DEFAULT_POS_EMB_W;
    const uint32_t win_sz = vcfg.window_patches();
    const uint32_t max_tok = (vcfg.max_image_tokens > 0u) ? vcfg.max_image_tokens : GLIMMER_VIS_DEFAULT_MAX_IMAGE_TOKENS;
    const uint32_t factor = ps * ms;

    uint32_t rh = 0u, rw = 0u;
    glimmer_vision_smart_resize(h, w, factor, max_tok, rh, rw);

    const uint32_t gh          = rh / ps;
    const uint32_t gw          = rw / ps;
    const uint32_t mgh         = gh / ms;
    const uint32_t mgw         = gw / ms;
    const uint32_t num_patches = gh * gw;
    const uint32_t num_tokens  = mgh * mgw;
    const uint32_t frame_pdim  = 3u * ps * ps;
    const uint32_t patch_dim   = pt * frame_pdim;

    if (num_patches == 0u || num_tokens == 0u || num_tokens > max_tok) {
        err = "glimmer_vision: resized patch grid out of token budget";
        return false;
    }

    /* 1. Resize (Lanczos-3 antialias) & normalize to [-1, 1] CHW */
    std::vector<float> chw;
    resize_and_normalize_rgb_chw(rgb, w, h, rw, rh, chw);

    /* 2. Patchify into temporal-major (temporal=pt, channel=3, ph=ps, pw=ps) BF16 */
    out = GlimmerPreparedImage{};
    out.orig_w              = w;
    out.orig_h              = h;
    out.resized_w           = rw;
    out.resized_h           = rh;
    out.grid_t              = 1u;
    out.grid_h              = gh;
    out.grid_w              = gw;
    out.merged_grid_h       = mgh;
    out.merged_grid_w       = mgw;
    out.patch_dim           = patch_dim;
    out.num_patches         = num_patches;
    out.num_tokens          = num_tokens;
    out.use_ij_pos_encoding = vcfg.use_ij_pos_encoding;

    out.patches_bf16.resize(static_cast<size_t>(num_patches) * patch_dim);
    const size_t plane = static_cast<size_t>(rh) * rw;

    for (uint32_t py = 0u; py < gh; ++py) {
        for (uint32_t px = 0u; px < gw; ++px) {
            uint16_t* dst = out.patches_bf16.data() + (static_cast<size_t>(py) * gw + px) * patch_dim;
            size_t k = 0u;
            for (uint32_t c = 0u; c < 3u; ++c) {
                const float* cplane = chw.data() + static_cast<size_t>(c) * plane;
                for (uint32_t dy = 0u; dy < ps; ++dy) {
                    const float* row = cplane + static_cast<size_t>(py * ps + dy) * rw + static_cast<size_t>(px) * ps;
                    for (uint32_t dx = 0u; dx < ps; ++dx) {
                        dst[k++] = host_f32_to_bf16_rne(row[dx]);
                    }
                }
            }
            /* Single image temporal duplication across patch_temporal frames (e.g. pt = 2) */
            for (uint32_t t = 1u; t < pt; ++t) {
                std::memcpy(dst + static_cast<size_t>(t) * frame_pdim,
                            dst,
                            static_cast<size_t>(frame_pdim) * sizeof(uint16_t));
            }
        }
    }

    /* 3. Bilinear 32x32 position_embedding_table interpolation taps
     *    Matching `F.grid_sample(mode="bilinear", align_corners=False, padding_mode="zeros")`.
     *    - use_ij_pos_encoding == true  (Muse-Glimmer-1.5):
     *        y = pos_h[t // gw], x = pos_w[t % gw]
     *    - use_ij_pos_encoding == false (legacy Muse-Glimmer-1.0 transposed xy grid):
     *        y = pos_w[t // gh], x = pos_h[t % gh] */
    out.pos_interp_idx.resize(static_cast<size_t>(num_patches) * 4u);
    out.pos_interp_wt.resize(static_cast<size_t>(num_patches) * 4u);

    for (uint32_t t = 0u; t < num_patches; ++t) {
        double fy = 0.0;
        double fx = 0.0;
        if (vcfg.use_ij_pos_encoding) {
            const uint32_t ih = t / gw;
            const uint32_t iw = t % gw;
            fy = (static_cast<double>(ih) + 0.5) * static_cast<double>(pos_h) / static_cast<double>(gh) - 0.5;
            fx = (static_cast<double>(iw) + 0.5) * static_cast<double>(pos_w) / static_cast<double>(gw) - 0.5;
        } else {
            const uint32_t ih = t % gh;
            const uint32_t iw = t / gh;
            fy = (static_cast<double>(iw) + 0.5) * static_cast<double>(pos_h) / static_cast<double>(gw) - 0.5;
            fx = (static_cast<double>(ih) + 0.5) * static_cast<double>(pos_w) / static_cast<double>(gh) - 0.5;
        }

        const int32_t iy0 = static_cast<int32_t>(std::floor(fy));
        const int32_t ix0 = static_cast<int32_t>(std::floor(fx));
        const int32_t iy1 = iy0 + 1;
        const int32_t ix1 = ix0 + 1;
        const double  wy1 = fy - static_cast<double>(iy0);
        const double  wx1 = fx - static_cast<double>(ix0);
        const double  wy0 = 1.0 - wy1;
        const double  wx0 = 1.0 - wx1;

        const int32_t ys[4] = {iy0, iy0, iy1, iy1};
        const int32_t xs[4] = {ix0, ix1, ix0, ix1};
        const double  ws[4] = {wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1};

        const size_t base = static_cast<size_t>(t) * 4u;
        for (int k = 0; k < 4; ++k) {
            if (ys[k] >= 0 && ys[k] < static_cast<int32_t>(pos_h) &&
                xs[k] >= 0 && xs[k] < static_cast<int32_t>(pos_w)) {
                out.pos_interp_idx[base + k] = static_cast<uint16_t>(ys[k] * static_cast<int32_t>(pos_w) + xs[k]);
                out.pos_interp_wt[base + k]  = static_cast<float>(ws[k]);
            } else {
                /* padding_mode="zeros" */
                out.pos_interp_idx[base + k] = 0u;
                out.pos_interp_wt[base + k]  = 0.0f;
            }
        }
    }

    /* 4. Window permutation (`window_index`), exact inverse (`reverse_indices`),
     *    `cu_window_seqlens`, and `cu_seqlens` (spatial_merge_size = 1, window = 32x32 patches). */
    out.window_index.clear();
    out.window_index.reserve(num_patches);
    out.cu_window_seqlens.clear();
    out.cu_window_seqlens.push_back(0u);
    out.cu_seqlens = {0u, num_patches};

    const uint32_t num_win_h = (gh + win_sz - 1u) / win_sz;
    const uint32_t num_win_w = (gw + win_sz - 1u) / win_sz;
    for (uint32_t wh = 0u; wh < num_win_h; ++wh) {
        const uint32_t h0 = wh * win_sz;
        const uint32_t h1 = std::min(gh, h0 + win_sz);
        for (uint32_t ww = 0u; ww < num_win_w; ++ww) {
            const uint32_t w0 = ww * win_sz;
            const uint32_t w1 = std::min(gw, w0 + win_sz);
            for (uint32_t r = h0; r < h1; ++r) {
                for (uint32_t c = w0; c < w1; ++c) {
                    out.window_index.push_back(r * gw + c);
                }
            }
            const uint32_t wlen = (h1 - h0) * (w1 - w0);
            out.cu_window_seqlens.push_back(out.cu_window_seqlens.back() + wlen);
        }
    }

    out.reverse_indices.assign(num_patches, 0u);
    for (uint32_t i = 0u; i < num_patches; ++i) {
        out.reverse_indices[out.window_index[i]] = i;
    }

    /* 5. Window-ordered 2D axial RoPE 1-indexed coordinates:
     *    HF `position_ids = get_vision_position_ids(grid_thw, spatial_merge_size=1).flip(-1) + 1`
     *    -> col 0 = w + 1 (x/width), col 1 = h + 1 (y/height), then indexed by `window_index`. */
    out.rope_pos_xy.resize(static_cast<size_t>(num_patches) * 2u);
    for (uint32_t i = 0u; i < num_patches; ++i) {
        const uint32_t orig = out.window_index[i];
        const uint32_t r    = orig / gw;
        const uint32_t c    = orig % gw;
        out.rope_pos_xy[static_cast<size_t>(i) * 2u + 0u] = static_cast<uint16_t>(c + 1u);
        out.rope_pos_xy[static_cast<size_t>(i) * 2u + 1u] = static_cast<uint16_t>(r + 1u);
    }

    /* 6. 2x2 pixel_shuffle gather index (matching `get_vision_pixel_shuffle_index`):
     *    Groups each (merge_size x merge_size) block into merge_size^2 consecutive rows. */
    out.pixel_shuffle_index.clear();
    out.pixel_shuffle_index.reserve(num_patches);
    for (uint32_t br = 0u; br < mgh; ++br) {
        for (uint32_t bc = 0u; bc < mgw; ++bc) {
            for (uint32_t dr = 0u; dr < ms; ++dr) {
                for (uint32_t dc = 0u; dc < ms; ++dc) {
                    const uint32_t r = br * ms + dr;
                    const uint32_t c = bc * ms + dc;
                    out.pixel_shuffle_index.push_back(r * gw + c);
                }
            }
        }
    }

    /* 7. Deterministic 64-bit content hash for multimodal prefix & embedding caching */
    out.content_hash = hash_prepared_image(
        out.grid_t, out.grid_h, out.grid_w, out.patch_dim, out.use_ij_pos_encoding,
        out.patches_bf16.data(), out.patches_bf16.size());
    return true;
}

bool glimmer_vision_prepare_image_bytes(const uint8_t* raw_bytes,
                                        size_t nbytes,
                                        const GlimmerVisionConfig& vcfg,
                                        sparkles::ImageSpanPayload& out_payload,
                                        std::string& err) {
    err.clear();
    if (!raw_bytes || nbytes == 0u) {
        err = "glimmer_vision: empty encoded image payload";
        return false;
    }
    uint32_t w = 0u, h = 0u;
    std::vector<uint8_t> rgb;
    constexpr uint64_t kMaxPixels =
        static_cast<uint64_t>(GLIMMER_VIS_DEFAULT_MAX_DECODE_DIM) *
        static_cast<uint64_t>(GLIMMER_VIS_DEFAULT_MAX_DECODE_DIM);
    if (!sparkles::decode_image_rgb(raw_bytes, nbytes, w, h, rgb, err,
                                    GLIMMER_VIS_DEFAULT_MAX_DECODE_DIM, kMaxPixels)) {
        return false;
    }

    auto prep = std::make_shared<GlimmerPreparedImage>();
    if (!glimmer_vision_preprocess_rgb(rgb.data(), w, h, vcfg, *prep, err)) {
        return false;
    }

    out_payload = sparkles::ImageSpanPayload{};
    out_payload.meta.tok_offset   = 0u; /* Set by GlimmerTokenizer::apply_chat_template */
    out_payload.meta.tok_len      = prep->num_tokens;
    out_payload.meta.grid_t       = prep->grid_t;
    out_payload.meta.grid_h       = prep->grid_h;
    out_payload.meta.grid_w       = prep->grid_w;
    out_payload.meta.content_hash = prep->content_hash;
    out_payload.backend_data      = std::move(prep);
    return true;
}

bool glimmer_vision_prepare_image_bytes(const uint8_t* raw_bytes,
                                        size_t nbytes,
                                        const GlimmerModelConfig& cfg,
                                        sparkles::ImageSpanPayload& out_payload,
                                        std::string& err) {
    GlimmerVisionConfig vcfg{};
    if (cfg.vision_hidden_size > 0u)       vcfg.hidden_size           = cfg.vision_hidden_size;
    if (cfg.vision_intermediate_size > 0u) vcfg.intermediate_size     = cfg.vision_intermediate_size;
    if (cfg.vision_num_layers > 0u)        vcfg.num_hidden_layers     = cfg.vision_num_layers;
    if (cfg.vision_num_heads > 0u)         vcfg.num_attention_heads   = cfg.vision_num_heads;
    if (cfg.vision_patch_size > 0u)        vcfg.patch_size            = cfg.vision_patch_size;
    if (cfg.vision_out_hidden_size > 0u)   vcfg.out_hidden_size       = cfg.vision_out_hidden_size;
    if (cfg.projector_hidden_size > 0u)    vcfg.projector_hidden_size = cfg.projector_hidden_size;
    if (cfg.vision_spatial_merge > 0u)     vcfg.merge_size            = cfg.vision_spatial_merge;
    if (cfg.hidden_size > 0u)              vcfg.text_hidden_size      = cfg.hidden_size;
    vcfg.perception_norm_eps = cfg.rms_norm_eps;
    glimmer_vision_fill_default_layer_types(vcfg);
    return glimmer_vision_prepare_image_bytes(raw_bytes, nbytes, vcfg, out_payload, err);
}
