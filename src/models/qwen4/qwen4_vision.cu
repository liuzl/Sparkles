/*
 * Zero-dependency CUDA Qwen4 27-layer ViT + 2x2 Spatial Merger, CPU RGB
 * preprocessor, Q4VIS1 binary sidecar loader, and GPU LRU embedding cache
 * for NVIDIA GB10 (sm_121a).
 */

#include "qwen4_vision.h"
#include "sm121_primitives.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cfloat>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

/* ============================================================================
 * Error Helper & IEEE 802.3 CRC32
 * ============================================================================ */

static inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

uint32_t q4vis_crc32(const void* data, size_t len) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        init = true;
    }
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

static inline size_t align_up_sz(size_t v, size_t align) {
    return (v + align - 1u) & ~(align - 1u);
}

static inline float bf16_u16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t f32_to_bf16_u16(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t u = 0u;
    std::memcpy(&u, &b, sizeof(uint16_t));
    return u;
}

static bool pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    while (done < nbytes) {
        ssize_t r = pread(fd, out + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

/* ============================================================================
 * CPU Image Preprocessor: smart_resize + Antialiased Bicubic + Patchify
 * ============================================================================ */

static inline int64_t round_half_to_even(double x) {
    const double fl = std::floor(x);
    const double diff = x - fl;
    if (diff < 0.5) return static_cast<int64_t>(fl);
    if (diff > 0.5) return static_cast<int64_t>(fl + 1.0);
    const int64_t i = static_cast<int64_t>(fl);
    return (i & 1LL) ? (i + 1LL) : i;
}

bool qwen4_vision_smart_resize(
    uint32_t src_h,
    uint32_t src_w,
    uint32_t factor,
    uint64_t min_pixels,
    uint64_t max_pixels,
    uint32_t* out_h,
    uint32_t* out_w,
    double max_aspect_ratio,
    std::string* err)
{
    if (!out_h || !out_w) {
        set_err(err, "qwen4_vision_smart_resize: null output pointer");
        return false;
    }
    if (src_h == 0u || src_w == 0u || factor == 0u) {
        set_err(err, "qwen4_vision_smart_resize: zero image dimension or factor");
        return false;
    }
    const double hi = static_cast<double>(std::max(src_h, src_w));
    const double lo = static_cast<double>(std::min(src_h, src_w));
    if (hi / lo > max_aspect_ratio) {
        set_err(err, "qwen4_vision_smart_resize: aspect ratio exceeds limit");
        return false;
    }
    if (min_pixels > max_pixels) {
        set_err(err, "qwen4_vision_smart_resize: min_pixels > max_pixels");
        return false;
    }

    const double dfactor = static_cast<double>(factor);
    int64_t h_bar = round_half_to_even(static_cast<double>(src_h) / dfactor) * static_cast<int64_t>(factor);
    int64_t w_bar = round_half_to_even(static_cast<double>(src_w) / dfactor) * static_cast<int64_t>(factor);

    const double src_area = static_cast<double>(src_h) * static_cast<double>(src_w);
    const uint64_t cur_area =
        (h_bar > 0 && w_bar > 0) ? (static_cast<uint64_t>(h_bar) * static_cast<uint64_t>(w_bar)) : 0ull;

    if (cur_area > max_pixels) {
        const double beta = std::sqrt(src_area / static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(
            static_cast<int64_t>(factor),
            static_cast<int64_t>(std::floor(static_cast<double>(src_h) / beta / dfactor)) *
                static_cast<int64_t>(factor));
        w_bar = std::max<int64_t>(
            static_cast<int64_t>(factor),
            static_cast<int64_t>(std::floor(static_cast<double>(src_w) / beta / dfactor)) *
                static_cast<int64_t>(factor));
    } else if (cur_area < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / src_area);
        h_bar = static_cast<int64_t>(std::ceil(static_cast<double>(src_h) * beta / dfactor)) *
                static_cast<int64_t>(factor);
        w_bar = static_cast<int64_t>(std::ceil(static_cast<double>(src_w) * beta / dfactor)) *
                static_cast<int64_t>(factor);
    }

    if (h_bar < static_cast<int64_t>(factor)) h_bar = static_cast<int64_t>(factor);
    if (w_bar < static_cast<int64_t>(factor)) w_bar = static_cast<int64_t>(factor);

    *out_h = static_cast<uint32_t>(h_bar);
    *out_w = static_cast<uint32_t>(w_bar);
    return true;
}

/* Exact PIL / Torchvision antialiased Catmull-Rom bicubic kernel (a = -0.5). */
static inline double catmull_rom_cubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    } else if (x < 2.0) {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    }
    return 0.0;
}

struct ResampleTap1D {
    int32_t  xmin   = 0;
    int32_t  size   = 0;
    uint32_t offset = 0u;
};

static void build_bicubic_aa_taps(
    uint32_t in_size,
    uint32_t out_size,
    std::vector<ResampleTap1D>& taps,
    std::vector<float>& weights)
{
    taps.resize(out_size);
    weights.clear();

    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double filterscale = (scale > 1.0) ? scale : 1.0;
    const double support = 2.0 * filterscale;
    const double invscale = 1.0 / filterscale;
    const int32_t in_i = static_cast<int32_t>(in_size);

    for (uint32_t i = 0u; i < out_size; ++i) {
        const double center = (static_cast<double>(i) + 0.5) * scale;
        int32_t xmin = static_cast<int32_t>(std::floor(center - support + 0.5));
        int32_t xmax = static_cast<int32_t>(std::floor(center + support + 0.5));
        if (xmin < 0) xmin = 0;
        if (xmax > in_i) xmax = in_i;
        if (xmax <= xmin) {
            int32_t nearest = static_cast<int32_t>(std::floor(center));
            if (nearest < 0) nearest = 0;
            if (nearest >= in_i) nearest = in_i - 1;
            xmin = nearest;
            xmax = nearest + 1;
        }

        const uint32_t off = static_cast<uint32_t>(weights.size());
        double total_w = 0.0;
        for (int32_t j = xmin; j < xmax; ++j) {
            const double w = catmull_rom_cubic((static_cast<double>(j) - center + 0.5) * invscale);
            weights.push_back(static_cast<float>(w));
            total_w += w;
        }
        const int32_t count = xmax - xmin;
        if (total_w != 0.0) {
            const float inv_total = static_cast<float>(1.0 / total_w);
            for (int32_t k = 0; k < count; ++k) {
                weights[off + static_cast<uint32_t>(k)] *= inv_total;
            }
        }
        taps[i] = ResampleTap1D{xmin, count, off};
    }
}

static void resize_rgb_bicubic_aa(
    const uint8_t* src_rgb,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t dst_w,
    uint32_t dst_h,
    std::vector<uint8_t>& dst_rgb)
{
    dst_rgb.resize(static_cast<size_t>(dst_h) * dst_w * 3u);
    if (src_w == dst_w && src_h == dst_h) {
        std::memcpy(dst_rgb.data(), src_rgb, dst_rgb.size());
        return;
    }

    std::vector<ResampleTap1D> h_taps, v_taps;
    std::vector<float> h_weights, v_weights;
    build_bicubic_aa_taps(src_w, dst_w, h_taps, h_weights);
    build_bicubic_aa_taps(src_h, dst_h, v_taps, v_weights);

    /* Separable horizontal pass: (src_h, src_w, 3) -> clamped uint8 (src_h, dst_w, 3)
     * Matches PIL ImagingResampleHorizontal (8-bit intermediate clamp prevents bicubic ringing drift). */
    std::vector<uint8_t> tmp(static_cast<size_t>(src_h) * dst_w * 3u);
    auto clamp_u8 = [](float v) -> uint8_t {
        int32_t iv = static_cast<int32_t>(std::lrintf(v));
        if (iv < 0) iv = 0;
        if (iv > 255) iv = 255;
        return static_cast<uint8_t>(iv);
    };
    for (uint32_t y = 0u; y < src_h; ++y) {
        const uint8_t* src_row = src_rgb + static_cast<size_t>(y) * src_w * 3u;
        uint8_t* tmp_row = tmp.data() + static_cast<size_t>(y) * dst_w * 3u;
        for (uint32_t x = 0u; x < dst_w; ++x) {
            const ResampleTap1D& t = h_taps[x];
            const float* wptr = h_weights.data() + t.offset;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int32_t k = 0; k < t.size; ++k) {
                const float w = wptr[k];
                const uint8_t* px = src_row + static_cast<size_t>(t.xmin + k) * 3u;
                r += w * static_cast<float>(px[0]);
                g += w * static_cast<float>(px[1]);
                b += w * static_cast<float>(px[2]);
            }
            tmp_row[x * 3u + 0u] = clamp_u8(r);
            tmp_row[x * 3u + 1u] = clamp_u8(g);
            tmp_row[x * 3u + 2u] = clamp_u8(b);
        }
    }

    /* Separable vertical pass: uint8 (src_h, dst_w, 3) -> uint8 (dst_h, dst_w, 3) */
    const size_t row_stride = static_cast<size_t>(dst_w) * 3u;
    for (uint32_t y = 0u; y < dst_h; ++y) {
        const ResampleTap1D& t = v_taps[y];
        const float* wptr = v_weights.data() + t.offset;
        uint8_t* out_row = dst_rgb.data() + static_cast<size_t>(y) * row_stride;
        for (size_t c = 0u; c < row_stride; ++c) {
            float acc = 0.0f;
            for (int32_t k = 0; k < t.size; ++k) {
                acc += wptr[k] * static_cast<float>(tmp[static_cast<size_t>(t.xmin + k) * row_stride + c]);
            }
            out_row[c] = clamp_u8(acc);
        }
    }
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

uint64_t qwen4_vision_hash_patches(
    uint32_t grid_t,
    uint32_t grid_h,
    uint32_t grid_w,
    const float* patches_f32,
    size_t num_floats)
{
    /* FNV-1a 64-bit over grid_thw + raw float bytes, followed by SplitMix64 avalanche. */
    uint64_t h = 14695981039346656037ull;
    auto mix_u32 = [&h](uint32_t v) {
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<uint64_t>((v >> (b * 8)) & 0xFFu);
            h *= 1099511628211ull;
        }
    };
    mix_u32(grid_t);
    mix_u32(grid_h);
    mix_u32(grid_w);

    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(patches_f32);
    const size_t nbytes = num_floats * sizeof(float);
    for (size_t i = 0u; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ull;
    }
    return splitmix64(h);
}

bool qwen4_vision_preprocess_rgb(
    const uint8_t* rgb,
    uint32_t width,
    uint32_t height,
    Qwen4VisionPreprocessedImage* out,
    const Qwen4VisionPreprocessConfig* cfg_in,
    std::string* err)
{
    if (!rgb || !out) {
        set_err(err, "qwen4_vision_preprocess_rgb: null input or output pointer");
        return false;
    }
    const Qwen4VisionPreprocessConfig cfg = cfg_in ? *cfg_in : Qwen4VisionPreprocessConfig{};
    if (cfg.in_channels != 3u || cfg.patch_size == 0u || cfg.spatial_merge == 0u || cfg.temporal_patch == 0u) {
        set_err(err, "qwen4_vision_preprocess_rgb: invalid preprocess config");
        return false;
    }

    const uint32_t factor = cfg.patch_size * cfg.spatial_merge;
    uint32_t h_bar = 0u, w_bar = 0u;
    if (!qwen4_vision_smart_resize(
            height, width, factor, cfg.min_pixels, cfg.max_pixels,
            &h_bar, &w_bar, cfg.max_aspect_ratio, err)) {
        return false;
    }

    const uint32_t grid_t = 1u;
    const uint32_t grid_h = h_bar / cfg.patch_size;
    const uint32_t grid_w = w_bar / cfg.patch_size;
    const uint64_t num_patches_u64 = static_cast<uint64_t>(grid_t) * grid_h * grid_w;
    if (num_patches_u64 == 0ull || num_patches_u64 > Q4VIS_MAX_PATCHES) {
        set_err(err, "qwen4_vision_preprocess_rgb: patch count exceeds Q4VIS_MAX_PATCHES");
        return false;
    }
    const uint32_t num_patches = static_cast<uint32_t>(num_patches_u64);
    const uint32_t merge_area = cfg.spatial_merge * cfg.spatial_merge;
    const uint32_t patch_dim = cfg.in_channels * cfg.temporal_patch * cfg.patch_size * cfg.patch_size;

    std::vector<uint8_t> resized;
    resize_rgb_bicubic_aa(rgb, width, height, w_bar, h_bar, resized);

    /* Precompute uint8 -> normalized float LUT: (float(x) - 127.5f) / 127.5f */
    float norm_lut[256];
    for (int v = 0; v < 256; ++v) {
        norm_lut[v] = (static_cast<float>(v) - 127.5f) / 127.5f;
    }

    out->src_width      = width;
    out->src_height     = height;
    out->resized_width  = w_bar;
    out->resized_height = h_bar;
    out->grid_t         = grid_t;
    out->grid_h         = grid_h;
    out->grid_w         = grid_w;
    out->num_patches    = num_patches;
    out->num_tokens     = num_patches / merge_area;
    out->patches_f32.resize(static_cast<size_t>(num_patches) * patch_dim);

    const uint32_t sm = cfg.spatial_merge;
    const uint32_t ps = cfg.patch_size;
    const uint32_t tp = cfg.temporal_patch;
    const uint32_t gh_blk = grid_h / sm;
    const uint32_t gw_blk = grid_w / sm;

    /* Merge-block patch order: p = ((br * gw_blk + bc) * sm + ir) * sm + ic
     * Inside patch p: (C=3, T=tp, ph=ps, pw=ps) row-major with t=0..tp-1 identical copies. */
    for (uint32_t br = 0u; br < gh_blk; ++br) {
        for (uint32_t bc = 0u; bc < gw_blk; ++bc) {
            for (uint32_t ir = 0u; ir < sm; ++ir) {
                for (uint32_t ic = 0u; ic < sm; ++ic) {
                    const uint32_t p = ((br * gw_blk + bc) * sm + ir) * sm + ic;
                    const uint32_t row = br * sm + ir;
                    const uint32_t col = bc * sm + ic;
                    float* dst_patch = out->patches_f32.data() + static_cast<size_t>(p) * patch_dim;

                    for (uint32_t c = 0u; c < 3u; ++c) {
                        for (uint32_t ph = 0u; ph < ps; ++ph) {
                            const uint32_t y = row * ps + ph;
                            const uint8_t* img_row = resized.data() + static_cast<size_t>(y) * w_bar * 3u;
                            for (uint32_t pw = 0u; pw < ps; ++pw) {
                                const uint32_t x = col * ps + pw;
                                const float val = norm_lut[img_row[x * 3u + c]];
                                for (uint32_t t = 0u; t < tp; ++t) {
                                    const size_t idx = (((static_cast<size_t>(c) * tp + t) * ps + ph) * ps) + pw;
                                    dst_patch[idx] = val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    out->content_hash = qwen4_vision_hash_patches(
        grid_t, grid_h, grid_w, out->patches_f32.data(), out->patches_f32.size());
    return true;
}

/* ============================================================================
 * GPU LRU Visual Embedding Cache
 * ============================================================================ */

VisionEmbedCache::VisionEmbedCache(size_t max_entries, size_t max_bytes)
    : max_entries_(max_entries), max_bytes_(max_bytes) {}

VisionEmbedCache::~VisionEmbedCache() {
    clear();
}

void VisionEmbedCache::configure(size_t max_entries, size_t max_bytes) {
    max_entries_ = max_entries;
    max_bytes_   = max_bytes;
    while (!entries_.empty() &&
           ((max_entries_ == 0u) || (entries_.size() > max_entries_) ||
            (max_bytes_ > 0u && total_bytes_ > max_bytes_))) {
        evict_one_lru();
    }
}

void VisionEmbedCache::clear() {
    for (auto& e : entries_) {
        if (e.d_embeds) {
            cudaFree(e.d_embeds);
            e.d_embeds = nullptr;
        }
    }
    entries_.clear();
    total_bytes_ = 0u;
}

void VisionEmbedCache::evict_one_lru() {
    if (entries_.empty()) return;
    size_t victim = 0u;
    for (size_t i = 1u; i < entries_.size(); ++i) {
        if (entries_[i].last_use_tick < entries_[victim].last_use_tick) {
            victim = i;
        }
    }
    if (entries_[victim].d_embeds) {
        cudaFree(entries_[victim].d_embeds);
    }
    total_bytes_ -= entries_[victim].bytes;
    entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(victim));
    ++evictions_;
}

bool VisionEmbedCache::lookup(uint64_t content_hash, VisionCachedEmbed* out) {
    for (auto& e : entries_) {
        if (e.content_hash == content_hash) {
            e.last_use_tick = ++tick_;
            ++hits_;
            if (out) {
                out->content_hash    = e.content_hash;
                out->grid_t          = e.grid_t;
                out->grid_h          = e.grid_h;
                out->grid_w          = e.grid_w;
                out->num_tokens      = e.num_tokens;
                out->out_hidden_size = e.out_hidden_size;
                out->d_embeds        = e.d_embeds;
            }
            return true;
        }
    }
    ++misses_;
    return false;
}

bool VisionEmbedCache::insert_copy(
    uint64_t content_hash,
    uint32_t grid_t,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t num_tokens,
    uint32_t out_hidden_size,
    const __nv_bfloat16* d_src,
    cudaStream_t stream,
    VisionCachedEmbed* out_view)
{
    if (!d_src || num_tokens == 0u || out_hidden_size == 0u) return false;
    const size_t bytes = static_cast<size_t>(num_tokens) * out_hidden_size * sizeof(__nv_bfloat16);

    /* If already present, update in place if same size or replace */
    for (size_t i = 0u; i < entries_.size(); ++i) {
        if (entries_[i].content_hash == content_hash) {
            if (entries_[i].bytes != bytes) {
                cudaFree(entries_[i].d_embeds);
                total_bytes_ -= entries_[i].bytes;
                entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
            if (cudaMemcpyAsync(entries_[i].d_embeds, d_src, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
            entries_[i].grid_t          = grid_t;
            entries_[i].grid_h          = grid_h;
            entries_[i].grid_w          = grid_w;
            entries_[i].num_tokens      = num_tokens;
            entries_[i].out_hidden_size = out_hidden_size;
            entries_[i].last_use_tick   = ++tick_;
            if (out_view) {
                out_view->content_hash    = content_hash;
                out_view->grid_t          = grid_t;
                out_view->grid_h          = grid_h;
                out_view->grid_w          = grid_w;
                out_view->num_tokens      = num_tokens;
                out_view->out_hidden_size = out_hidden_size;
                out_view->d_embeds        = entries_[i].d_embeds;
            }
            return true;
        }
    }

    if (max_entries_ == 0u) return false;
    if (max_bytes_ > 0u && bytes > max_bytes_) return false;

    while (!entries_.empty() &&
           (entries_.size() >= max_entries_ || (max_bytes_ > 0u && total_bytes_ + bytes > max_bytes_))) {
        evict_one_lru();
    }

    __nv_bfloat16* d_buf = nullptr;
    if (cudaMalloc(&d_buf, bytes) != cudaSuccess) return false;
    if (cudaMemcpyAsync(d_buf, d_src, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        cudaFree(d_buf);
        return false;
    }

    Entry e{};
    e.content_hash    = content_hash;
    e.grid_t          = grid_t;
    e.grid_h          = grid_h;
    e.grid_w          = grid_w;
    e.num_tokens      = num_tokens;
    e.out_hidden_size = out_hidden_size;
    e.d_embeds        = d_buf;
    e.bytes           = bytes;
    e.last_use_tick   = ++tick_;
    entries_.push_back(e);
    total_bytes_ += bytes;

    if (out_view) {
        out_view->content_hash    = content_hash;
        out_view->grid_t          = grid_t;
        out_view->grid_h          = grid_h;
        out_view->grid_w          = grid_w;
        out_view->num_tokens      = num_tokens;
        out_view->out_hidden_size = out_hidden_size;
        out_view->d_embeds        = d_buf;
    }
    return true;
}

__nv_bfloat16* VisionEmbedCache::alloc_slot(
    uint64_t content_hash,
    uint32_t grid_t,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t num_tokens,
    uint32_t out_hidden_size,
    VisionCachedEmbed* out_view)
{
    if (num_tokens == 0u || out_hidden_size == 0u) return nullptr;
    const size_t bytes = static_cast<size_t>(num_tokens) * out_hidden_size * sizeof(__nv_bfloat16);

    for (size_t i = 0u; i < entries_.size(); ++i) {
        if (entries_[i].content_hash == content_hash) {
            if (entries_[i].bytes != bytes) {
                cudaFree(entries_[i].d_embeds);
                total_bytes_ -= entries_[i].bytes;
                entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
            entries_[i].grid_t          = grid_t;
            entries_[i].grid_h          = grid_h;
            entries_[i].grid_w          = grid_w;
            entries_[i].num_tokens      = num_tokens;
            entries_[i].out_hidden_size = out_hidden_size;
            entries_[i].last_use_tick   = ++tick_;
            if (out_view) {
                out_view->content_hash    = content_hash;
                out_view->grid_t          = grid_t;
                out_view->grid_h          = grid_h;
                out_view->grid_w          = grid_w;
                out_view->num_tokens      = num_tokens;
                out_view->out_hidden_size = out_hidden_size;
                out_view->d_embeds        = entries_[i].d_embeds;
            }
            return entries_[i].d_embeds;
        }
    }

    if (max_entries_ == 0u) return nullptr;
    if (max_bytes_ > 0u && bytes > max_bytes_) return nullptr;

    while (!entries_.empty() &&
           (entries_.size() >= max_entries_ || (max_bytes_ > 0u && total_bytes_ + bytes > max_bytes_))) {
        evict_one_lru();
    }

    // Grow metadata before acquiring a device allocation.
    entries_.reserve(entries_.size() + 1);
    __nv_bfloat16* d_buf = nullptr;
    if (cudaMalloc(&d_buf, bytes) != cudaSuccess) return nullptr;

    Entry e{};
    e.content_hash    = content_hash;
    e.grid_t          = grid_t;
    e.grid_h          = grid_h;
    e.grid_w          = grid_w;
    e.num_tokens      = num_tokens;
    e.out_hidden_size = out_hidden_size;
    e.d_embeds        = d_buf;
    e.bytes           = bytes;
    e.last_use_tick   = ++tick_;
    entries_.push_back(e);
    total_bytes_ += bytes;

    if (out_view) {
        out_view->content_hash    = content_hash;
        out_view->grid_t          = grid_t;
        out_view->grid_h          = grid_h;
        out_view->grid_w          = grid_w;
        out_view->num_tokens      = num_tokens;
        out_view->out_hidden_size = out_hidden_size;
        out_view->d_embeds        = d_buf;
    }
    return d_buf;
}

void VisionEmbedCache::erase(uint64_t content_hash) {
    for (size_t i = 0u; i < entries_.size(); ++i) {
        if (entries_[i].content_hash == content_hash) {
            if (entries_[i].d_embeds) {
                cudaFree(entries_[i].d_embeds);
            }
            total_bytes_ -= entries_[i].bytes;
            entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
            return;
        }
    }
}

/* ============================================================================
 * CUDA Kernels (Zero Local-Memory Spills, Zero External Dependencies)
 * ============================================================================ */

namespace {

__device__ __forceinline__ float vis_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float vis_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float vis_block_sum(float v, float* smem) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    v = vis_warp_sum(v);
    if (lane == 0u) smem[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < nwarps) ? smem[lane] : 0.0f;
        acc = vis_warp_sum(acc);
        if (lane == 0u) smem[0] = acc;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float vis_block_max(float v, float* smem) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nwarps = blockDim.x >> 5;
    v = vis_warp_max(v);
    if (lane == 0u) smem[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < nwarps) ? smem[lane] : 0.0f;
        acc = vis_warp_max(acc);
        if (lane == 0u) smem[0] = acc;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void vis_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void vis_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void vis_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
}

__device__ __forceinline__ void decode_merge_block_rc(
    uint32_t within,
    uint32_t grid_w,
    uint32_t sm,
    uint32_t& row,
    uint32_t& col)
{
    const uint32_t blk_area   = sm * sm;
    const uint32_t grid_w_blk = grid_w / sm;
    const uint32_t blk_idx    = within / blk_area;
    const uint32_t in_blk     = within - blk_idx * blk_area;
    const uint32_t br         = blk_idx / grid_w_blk;
    const uint32_t bc         = blk_idx - br * grid_w_blk;
    const uint32_t ir         = in_blk / sm;
    const uint32_t ic         = in_blk - ir * sm;
    row = br * sm + ir;
    col = bc * sm + ic;
}

/* Vectorized FP32 -> BF16 conversion (4 elements/thread via float4 -> uint2, scalar tail). */
__global__ void q4vis_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    const size_t n4 = n >> 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n4) {
        const float4 v = reinterpret_cast<const float4*>(src)[idx];
        const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
        const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&b0);
        packed.y = *reinterpret_cast<const uint32_t*>(&b1);
        reinterpret_cast<uint2*>(dst)[idx] = packed;
    }
    if (idx == 0u) {
        for (size_t i = n4 << 2; i < n; ++i) {
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    }
}

/* Fallback bias-add kernel if cuBLASLt EPILOGUE_BIAS heuristic is unavailable on an exotic shape. */
__global__ void q4vis_bias_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    uint32_t rows,
    uint32_t cols)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * cols;
    if (idx < total) {
        const uint32_t col = static_cast<uint32_t>(idx % cols);
        x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[col]));
    }
}

/* Vectorized in-place gelu_pytorch_tanh on BF16 (fallback if cuBLASLt GELU_BIAS unavailable). */
__global__ void q4vis_gelu_tanh_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ data,
    size_t total)
{
    auto gelu_t = [](float v) -> float {
        const float inner = 0.7978845608028654f * fmaf(0.044715f * v * v, v, v);
        return 0.5f * v * (1.0f + tanhf(inner));
    };
    const size_t n8 = total >> 3;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n8) {
        uint4 u = reinterpret_cast<const uint4*>(data)[idx];
        uint32_t words[4] = {u.x, u.y, u.z, u.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float lo = gelu_t(sparkles::sm121::bf16x2_lo_f32(words[k]));
            const float hi = gelu_t(sparkles::sm121::bf16x2_hi_f32(words[k]));
            const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
            words[k] = *reinterpret_cast<const uint32_t*>(&b);
        }
        reinterpret_cast<uint4*>(data)[idx] = make_uint4(words[0], words[1], words[2], words[3]);
    }
    if (idx == 0u) {
        for (size_t i = n8 << 3; i < total; ++i) {
            data[i] = __float2bfloat16_rn(gelu_t(__bfloat162float(data[i])));
        }
    }
}

/* Vectorized in-place exact erf GELU on BF16 (Merger FC1 after cublasLt EPILOGUE_BIAS). */
__global__ void q4vis_gelu_erf_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ data,
    size_t total)
{
    auto gelu_e = [](float v) -> float {
        return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    };
    const size_t n8 = total >> 3;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n8) {
        uint4 u = reinterpret_cast<const uint4*>(data)[idx];
        uint32_t words[4] = {u.x, u.y, u.z, u.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float lo = gelu_e(sparkles::sm121::bf16x2_lo_f32(words[k]));
            const float hi = gelu_e(sparkles::sm121::bf16x2_hi_f32(words[k]));
            const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
            words[k] = *reinterpret_cast<const uint32_t*>(&b);
        }
        reinterpret_cast<uint4*>(data)[idx] = make_uint4(words[0], words[1], words[2], words[3]);
    }
    if (idx == 0u) {
        for (size_t i = n8 << 3; i < total; ++i) {
            data[i] = __float2bfloat16_rn(gelu_e(__bfloat162float(data[i])));
        }
    }
}

/* 2D separable bilinear align_corners=True pos_embed interpolation + add into x[N, D]. */
__global__ void q4vis_add_pos_embed_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ pos_embed,
    uint32_t N,
    uint32_t D,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t sm,
    uint32_t pos_side)
{
    const uint32_t p = blockIdx.x;
    if (p >= N) return;

    const uint32_t frame_area = grid_h * grid_w;
    const uint32_t within = p % frame_area;
    uint32_t row = 0u, col = 0u;
    decode_merge_block_rc(within, grid_w, sm, row, col);

    const float side_m1 = static_cast<float>(pos_side - 1u);
    const float src_h = (grid_h > 1u) ? (static_cast<float>(row) * side_m1 / static_cast<float>(grid_h - 1u)) : 0.0f;
    const float src_w = (grid_w > 1u) ? (static_cast<float>(col) * side_m1 / static_cast<float>(grid_w - 1u)) : 0.0f;

    const float fh = floorf(src_h);
    const float fw = floorf(src_w);
    const int max_idx = static_cast<int>(pos_side) - 1;

    int h0 = static_cast<int>(fh);
    if (h0 < 0) h0 = 0;
    if (h0 > max_idx) h0 = max_idx;
    int h1 = h0 + 1;
    if (h1 > max_idx) h1 = max_idx;

    int w0 = static_cast<int>(fw);
    if (w0 < 0) w0 = 0;
    if (w0 > max_idx) w0 = max_idx;
    int w1 = w0 + 1;
    if (w1 > max_idx) w1 = max_idx;

    const float dh = src_h - fh;
    const float dw = src_w - fw;
    const float w00 = (1.0f - dh) * (1.0f - dw);
    const float w01 = (1.0f - dh) * dw;
    const float w10 = dh * (1.0f - dw);
    const float w11 = dh * dw;

    const __nv_bfloat16* p00 = pos_embed + (static_cast<size_t>(h0) * pos_side + static_cast<size_t>(w0)) * D;
    const __nv_bfloat16* p01 = pos_embed + (static_cast<size_t>(h0) * pos_side + static_cast<size_t>(w1)) * D;
    const __nv_bfloat16* p10 = pos_embed + (static_cast<size_t>(h1) * pos_side + static_cast<size_t>(w0)) * D;
    const __nv_bfloat16* p11 = pos_embed + (static_cast<size_t>(h1) * pos_side + static_cast<size_t>(w1)) * D;
    __nv_bfloat16* x_row = x + static_cast<size_t>(p) * D;

    if ((D & 7u) == 0u) {
        const uint32_t nvec = D >> 3;
        const uint4* v00 = reinterpret_cast<const uint4*>(p00);
        const uint4* v01 = reinterpret_cast<const uint4*>(p01);
        const uint4* v10 = reinterpret_cast<const uint4*>(p10);
        const uint4* v11 = reinterpret_cast<const uint4*>(p11);
        uint4* vx = reinterpret_cast<uint4*>(x_row);
        for (uint32_t v = threadIdx.x; v < nvec; v += blockDim.x) {
            const uint4 a00 = v00[v], a01 = v01[v], a10 = v10[v], a11 = v11[v], ax = vx[v];
            const uint32_t u00[4] = {a00.x, a00.y, a00.z, a00.w};
            const uint32_t u01[4] = {a01.x, a01.y, a01.z, a01.w};
            const uint32_t u10[4] = {a10.x, a10.y, a10.z, a10.w};
            const uint32_t u11[4] = {a11.x, a11.y, a11.z, a11.w};
            const uint32_t ux[4]  = {ax.x,  ax.y,  ax.z,  ax.w};
            uint32_t out_w[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float pe_lo = w00 * sparkles::sm121::bf16x2_lo_f32(u00[k]);
                pe_lo = fmaf(w01, sparkles::sm121::bf16x2_lo_f32(u01[k]), pe_lo);
                pe_lo = fmaf(w10, sparkles::sm121::bf16x2_lo_f32(u10[k]), pe_lo);
                pe_lo = fmaf(w11, sparkles::sm121::bf16x2_lo_f32(u11[k]), pe_lo);
                float pe_hi = w00 * sparkles::sm121::bf16x2_hi_f32(u00[k]);
                pe_hi = fmaf(w01, sparkles::sm121::bf16x2_hi_f32(u01[k]), pe_hi);
                pe_hi = fmaf(w10, sparkles::sm121::bf16x2_hi_f32(u10[k]), pe_hi);
                pe_hi = fmaf(w11, sparkles::sm121::bf16x2_hi_f32(u11[k]), pe_hi);
                const __nv_bfloat162 b = __floats2bfloat162_rn(
                    sparkles::sm121::bf16x2_lo_f32(ux[k]) + pe_lo,
                    sparkles::sm121::bf16x2_hi_f32(ux[k]) + pe_hi);
                out_w[k] = *reinterpret_cast<const uint32_t*>(&b);
            }
            vx[v] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
    } else {
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
            float pe = w00 * __bfloat162float(p00[d]);
            pe = fmaf(w01, __bfloat162float(p01[d]), pe);
            pe = fmaf(w10, __bfloat162float(p10[d]), pe);
            pe = fmaf(w11, __bfloat162float(p11[d]), pe);
            x_row[d] = __float2bfloat16_rn(__bfloat162float(x_row[d]) + pe);
        }
    }
}

/* Precompute 2D Vision RoPE tables cos[N, half_hd], sin[N, half_hd] in FP32.
 * Uses Cody-Waite 2*pi reduction + __sincosf so ptxas emits 0 local-memory spills. */
__global__ void q4vis_build_rope_table_kernel(
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    uint32_t N,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t sm,
    uint32_t half_hd)
{
    const uint32_t p = blockIdx.x;
    if (p >= N) return;

    const uint32_t i = threadIdx.x;
    if (i >= half_hd) return;

    const uint32_t frame_area = grid_h * grid_w;
    const uint32_t within = p % frame_area;
    uint32_t row = 0u, col = 0u;
    decode_merge_block_rc(within, grid_w, sm, row, col);

    const uint32_t qtr_hd = half_hd >> 1;
    const uint32_t k = (i < qtr_hd) ? i : (i - qtr_hd);
    const float inv_freq = expf(-9.210340371976184f * static_cast<float>(2u * k) / static_cast<float>(half_hd));
    const float pos = (i < qtr_hd) ? static_cast<float>(row) : static_cast<float>(col);
    const float angle = pos * inv_freq;

    /* Cody-Waite 2*pi reduction -> zero Payne-Hanek local-memory spills */
    const float turns = rintf(angle * 0.15915494309189533577f);
    const float rem = fmaf(-turns, 3.019915982909033e-7f,
                      fmaf(-turns, 6.28318500518798828125f, angle));
    float s = 0.0f, c = 1.0f;
    __sincosf(rem, &s, &c);

    cos_out[static_cast<size_t>(p) * half_hd + i] = c;
    sin_out[static_cast<size_t>(p) * half_hd + i] = s;
}

/* 1-Pass uint4 Vectorized Register-Cached FP32 LayerNorm (128 threads/block for D <= 2048, D % 8 == 0).
 * Reads x ONCE from global memory into registers, computes exact two-step FP32 mean & variance from
 * registers (0 catastrophic cancellation, 0 second global read, 0 smem WAR hazards, 0 spills!). */
__global__ void q4vis_layernorm_vec128_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    uint32_t N,
    uint32_t D,
    float eps)
{
    const uint32_t p = blockIdx.x;
    if (p >= N) return;

    __shared__ float smem_m[4];
    __shared__ float smem_v[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = D >> 3; /* D / 8; 144 for D=1152 */
    const uint4* x_vec = reinterpret_cast<const uint4*>(x + static_cast<size_t>(p) * D);
    uint4* out_vec     = reinterpret_cast<uint4*>(out + static_cast<size_t>(p) * D);

    float v0[8];
    float v1[8];
    const bool has0 = (tid < nvec);
    const bool has1 = ((tid + 128u) < nvec);

    float sum = 0.0f;
    if (has0) {
        const uint4 u = x_vec[tid];
        v0[0] = sparkles::sm121::bf16x2_lo_f32(u.x);
        v0[1] = sparkles::sm121::bf16x2_hi_f32(u.x);
        v0[2] = sparkles::sm121::bf16x2_lo_f32(u.y);
        v0[3] = sparkles::sm121::bf16x2_hi_f32(u.y);
        v0[4] = sparkles::sm121::bf16x2_lo_f32(u.z);
        v0[5] = sparkles::sm121::bf16x2_hi_f32(u.z);
        v0[6] = sparkles::sm121::bf16x2_lo_f32(u.w);
        v0[7] = sparkles::sm121::bf16x2_hi_f32(u.w);
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += v0[k];
    }
    if (has1) {
        const uint4 u = x_vec[tid + 128u];
        v1[0] = sparkles::sm121::bf16x2_lo_f32(u.x);
        v1[1] = sparkles::sm121::bf16x2_hi_f32(u.x);
        v1[2] = sparkles::sm121::bf16x2_lo_f32(u.y);
        v1[3] = sparkles::sm121::bf16x2_hi_f32(u.y);
        v1[4] = sparkles::sm121::bf16x2_lo_f32(u.z);
        v1[5] = sparkles::sm121::bf16x2_hi_f32(u.z);
        v1[6] = sparkles::sm121::bf16x2_lo_f32(u.w);
        v1[7] = sparkles::sm121::bf16x2_hi_f32(u.w);
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += v1[k];
    }

    const float inv_D = 1.0f / static_cast<float>(D);
    const float mean = vis_block_sum(sum, smem_m) * inv_D;

    float var_sum = 0.0f;
    if (has0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float diff = v0[k] - mean;
            var_sum = fmaf(diff, diff, var_sum);
        }
    }
    if (has1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float diff = v1[k] - mean;
            var_sum = fmaf(diff, diff, var_sum);
        }
    }

    const float inv_std = rsqrtf(vis_block_sum(var_sum, smem_v) * inv_D + eps);

    auto store_vec = [&](uint32_t vec_idx, const float (&vals)[8]) {
        const uint32_t d_base = vec_idx << 3;
        const float4 w0 = *reinterpret_cast<const float4*>(w + d_base);
        const float4 w1 = *reinterpret_cast<const float4*>(w + d_base + 4u);
        const float4 b0 = *reinterpret_cast<const float4*>(b + d_base);
        const float4 b1 = *reinterpret_cast<const float4*>(b + d_base + 4u);
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(
            fmaf((vals[0] - mean) * inv_std, w0.x, b0.x),
            fmaf((vals[1] - mean) * inv_std, w0.y, b0.y));
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(
            fmaf((vals[2] - mean) * inv_std, w0.z, b0.z),
            fmaf((vals[3] - mean) * inv_std, w0.w, b0.w));
        const __nv_bfloat162 o2 = __floats2bfloat162_rn(
            fmaf((vals[4] - mean) * inv_std, w1.x, b1.x),
            fmaf((vals[5] - mean) * inv_std, w1.y, b1.y));
        const __nv_bfloat162 o3 = __floats2bfloat162_rn(
            fmaf((vals[6] - mean) * inv_std, w1.z, b1.z),
            fmaf((vals[7] - mean) * inv_std, w1.w, b1.w));
        out_vec[vec_idx] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&o0),
            *reinterpret_cast<const uint32_t*>(&o1),
            *reinterpret_cast<const uint32_t*>(&o2),
            *reinterpret_cast<const uint32_t*>(&o3));
    };

    if (has0) store_vec(tid, v0);
    if (has1) store_vec(tid + 128u, v1);
}

/* Generic LayerNorm fallback for D > 2048 or D % 8 != 0. */
__global__ void q4vis_layernorm_generic_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    uint32_t N,
    uint32_t D,
    float eps)
{
    const uint32_t p = blockIdx.x;
    if (p >= N) return;

    __shared__ float smem_m[8];
    __shared__ float smem_v[8];
    const __nv_bfloat16* x_row = x + static_cast<size_t>(p) * D;
    __nv_bfloat16* out_row = out + static_cast<size_t>(p) * D;

    float sum = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        sum += __bfloat162float(x_row[d]);
    }
    const float mean = vis_block_sum(sum, smem_m) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float diff = __bfloat162float(x_row[d]) - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block_sum(var_sum, smem_v) / static_cast<float>(D) + eps);

    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = (__bfloat162float(x_row[d]) - mean) * inv_std;
        out_row[d] = __float2bfloat16_rn(fmaf(v, w[d], b[d]));
    }
}

/* Packed 288-thread/CTA (8 * 36 active, 0% idle) QKV Split + FP32 2D RoPE for production HD=72.
 * Reads BF16 QKV (bias already fused by cublasLt) -> writes coalesced [NH, N, 72] BF16. */
__global__ void q4vis_qkv_split_rope_hd72_kernel(
    const __nv_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t N,
    uint32_t NH)
{
    constexpr uint32_t HD      = 72u;
    constexpr uint32_t HALF_HD = 36u;
    const uint32_t tid        = threadIdx.x; /* 0 .. 287 */
    const uint32_t pair_local = tid / HALF_HD;
    const uint32_t i          = tid - pair_local * HALF_HD;
    const uint32_t pair_idx   = blockIdx.x * 8u + pair_local;
    const uint32_t total_pairs = N * NH;
    if (pair_idx >= total_pairs) return;

    const uint32_t p = pair_idx / NH;
    const uint32_t h = pair_idx - p * NH;
    const uint32_t D = NH * HD;
    const size_t base = static_cast<size_t>(p) * (3u * D);
    const uint32_t h_off = h * HD;
    const uint32_t d0 = i;
    const uint32_t d1 = i + HALF_HD;

    const float c = cos_tab[static_cast<size_t>(p) * HALF_HD + i];
    const float s = sin_tab[static_cast<size_t>(p) * HALF_HD + i];

    const size_t out_off = (static_cast<size_t>(h) * N + p) * HD;

    /* Q */
    const float q0 = __bfloat162float(qkv_bf16[base + h_off + d0]);
    const float q1 = __bfloat162float(qkv_bf16[base + h_off + d1]);
    q_out[out_off + d0] = __float2bfloat16_rn(fmaf(q0, c, -q1 * s));
    q_out[out_off + d1] = __float2bfloat16_rn(fmaf(q1, c,  q0 * s));

    /* K */
    const uint32_t k_off = D + h_off;
    const float k0 = __bfloat162float(qkv_bf16[base + k_off + d0]);
    const float k1 = __bfloat162float(qkv_bf16[base + k_off + d1]);
    k_out[out_off + d0] = __float2bfloat16_rn(fmaf(k0, c, -k1 * s));
    k_out[out_off + d1] = __float2bfloat16_rn(fmaf(k1, c,  k0 * s));

    /* V (direct BF16 copy, no RoPE) */
    const uint32_t v_off = 2u * D + h_off;
    v_out[out_off + d0] = qkv_bf16[base + v_off + d0];
    v_out[out_off + d1] = qkv_bf16[base + v_off + d1];
}

/* Generic QKV Split + 2D RoPE from BF16 QKV (for synthetic tests with HD != 72). */
__global__ void q4vis_qkv_split_rope_generic_kernel(
    const __nv_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t N,
    uint32_t NH,
    uint32_t HD)
{
    const uint32_t p = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t half_hd = HD >> 1;
    const uint32_t i = threadIdx.x;
    if (p >= N || h >= NH || i >= half_hd) return;

    const uint32_t D = NH * HD;
    const size_t base = static_cast<size_t>(p) * (3u * D);
    const uint32_t h_off = h * HD;
    const uint32_t d0 = i;
    const uint32_t d1 = i + half_hd;

    const float c = cos_tab[static_cast<size_t>(p) * half_hd + i];
    const float s = sin_tab[static_cast<size_t>(p) * half_hd + i];

    const size_t out_off = (static_cast<size_t>(h) * N + p) * HD;

    const float q0 = __bfloat162float(qkv_bf16[base + h_off + d0]);
    const float q1 = __bfloat162float(qkv_bf16[base + h_off + d1]);
    q_out[out_off + d0] = __float2bfloat16_rn(fmaf(q0, c, -q1 * s));
    q_out[out_off + d1] = __float2bfloat16_rn(fmaf(q1, c,  q0 * s));

    const uint32_t k_off = D + h_off;
    const float k0 = __bfloat162float(qkv_bf16[base + k_off + d0]);
    const float k1 = __bfloat162float(qkv_bf16[base + k_off + d1]);
    k_out[out_off + d0] = __float2bfloat16_rn(fmaf(k0, c, -k1 * s));
    k_out[out_off + d1] = __float2bfloat16_rn(fmaf(k1, c,  k0 * s));

    const uint32_t v_off = 2u * D + h_off;
    v_out[out_off + d0] = qkv_bf16[base + v_off + d0];
    v_out[out_off + d1] = qkv_bf16[base + v_off + d1];
}

/* ============================================================================
 * Rank 1: SM121 BF16 Tensor Core MMA FlashAttention for HD=72 (0 Spills!)
 *
 * BR = 64, BC = 64, 4 warps = 128 threads/CTA (1 warp = 16 Q rows).
 * HD = 72 padded to HD_PAD = 80 (5 x k16) in sK (zeroed on [72, 80)),
 * SMEM stride = 88 BF16 (176B = 11*16B -> 0-way bank conflicts for ldmatrix!).
 * Software-pipelined cp.async overlaps sV[t] loads with QK^T and sK[t+1] loads
 * with PV using only 22 KiB SMEM/CTA (4 CTAs/SM).
 * Online FP32 softmax + register-direct P->MMA (zero SMEM round-trip for P).
 * ============================================================================ */

static constexpr uint32_t FA_MMA_BR          = 64u;
static constexpr uint32_t FA_MMA_BC          = 64u;
static constexpr uint32_t FA_MMA_WARPS       = 4u;
static constexpr uint32_t FA_MMA_SMEM_STRIDE = 88u; /* 176B = 44 banks -> 0-way ldmatrix conflicts */

__global__ void __launch_bounds__(128, 2) q4vis_flash_attn_hd72_mma_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    uint32_t N,
    uint32_t S,
    uint32_t NH,
    float scale)
{
    constexpr uint32_t HD         = 72u;
    constexpr uint32_t STRIDE     = FA_MMA_SMEM_STRIDE;
    constexpr uint32_t VEC_PER_ROW = 9u; /* 72 BF16 = 9 * uint4 */

    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* sK = smem;
    __nv_bfloat16* sV = smem + FA_MMA_BC * STRIDE;

    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2;
    const uint32_t tid_in_grp = lane & 3u;

    const uint32_t frame      = blockIdx.y;
    const uint32_t head       = blockIdx.z;
    const uint32_t q_base     = blockIdx.x * FA_MMA_BR + warp_id * 16u;
    const uint32_t frame_base = frame * S;

    const __nv_bfloat16* Q_head = Q + (static_cast<size_t>(head) * N + frame_base) * HD;
    const __nv_bfloat16* K_head = K + (static_cast<size_t>(head) * N + frame_base) * HD;
    const __nv_bfloat16* V_head = V + (static_cast<size_t>(head) * N + frame_base) * HD;

    /* 1. Preload Q [16, 80] (zero-padded on [72, 80)) directly into MMA A registers (20 regs) */
    const uint32_t r0 = q_base + group_id;
    const uint32_t r1 = q_base + group_id + 8u;
    const __nv_bfloat16* qr0 = (r0 < S) ? (Q_head + static_cast<size_t>(r0) * HD) : nullptr;
    const __nv_bfloat16* qr1 = (r1 < S) ? (Q_head + static_cast<size_t>(r1) * HD) : nullptr;

    uint32_t q_a[5][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const uint32_t c0 = static_cast<uint32_t>(ks) * 16u + tid_in_grp * 2u;
        const uint32_t c1 = c0 + 8u;
        q_a[ks][0] = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + c0) : 0u;
        q_a[ks][1] = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + c0) : 0u;
        q_a[ks][2] = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + c1) : 0u;
        q_a[ks][3] = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + c1) : 0u;
    }
    {
        const uint32_t c0 = 64u + tid_in_grp * 2u;
        q_a[4][0] = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + c0) : 0u;
        q_a[4][1] = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + c0) : 0u;
        q_a[4][2] = 0u;
        q_a[4][3] = 0u;
    }

    /* 2. Zero sK padding cols [72, 80) once for all 64 rows */
    if (tid < FA_MMA_BC) {
        *reinterpret_cast<uint4*>(sK + tid * STRIDE + 72u) = make_uint4(0u, 0u, 0u, 0u);
    }

    auto load_kv_tile_async = [&](__nv_bfloat16* dst_s, const __nv_bfloat16* g_head,
                                  uint32_t k_start, uint32_t tile_len) {
        constexpr uint32_t TOTAL_VEC = FA_MMA_BC * VEC_PER_ROW; /* 576 */
        #pragma unroll
        for (uint32_t idx = tid; idx < TOTAL_VEC; idx += (FA_MMA_WARPS * 32u)) {
            const uint32_t r    = idx / VEC_PER_ROW;
            const uint32_t c_u4 = idx - r * VEC_PER_ROW;
            __nv_bfloat16* s_ptr = dst_s + r * STRIDE + c_u4 * 8u;
            if (r < tile_len) {
                const __nv_bfloat16* g_ptr = g_head + static_cast<size_t>(k_start + r) * HD + c_u4 * 8u;
                sparkles::sm121::cp_async_cg_16(s_ptr, g_ptr, 16);
            } else {
                *reinterpret_cast<uint4*>(s_ptr) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        sparkles::sm121::cp_async_commit();
    };

    /* Precompute ldmatrix lane row/col invariants */
    const uint32_t ldm_k_row = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_k_col = ((lane >> 3) & 1u) * 8u;
    const uint32_t ldm_v_row = lane & 15u;
    const uint32_t ldm_v_col = (lane >> 4) * 8u;

    /* 3. Prime pipeline with sK[0] */
    const uint32_t num_tiles = (S + FA_MMA_BC - 1u) / FA_MMA_BC;
    load_kv_tile_async(sK, K_head, 0u, min(FA_MMA_BC, S));
    sparkles::sm121::cp_async_wait_all();
    __syncthreads();

    /* FP32 O accumulators: 9 N-tiles * 8 cols = 72 = HD (36 regs) */
    float o[9][4];
    #pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f,     l1 = 0.0f;
    const float scale_log2e = scale * 1.4426950408889634074f;

    /* 4. Main KV tile loop (pipelined cp.async sV[t] <-> QK^T and sK[t+1] <-> PV) */
    for (uint32_t t = 0u; t < num_tiles; ++t) {
        const uint32_t k_start  = t * FA_MMA_BC;
        const uint32_t tile_len = min(FA_MMA_BC, S - k_start);

        /* Start loading sV[t] asynchronously while computing Q * sK[t]^T */
        load_kv_tile_async(sV, V_head, k_start, tile_len);

        /* 4a. S = Q * K^T ([16, 80] x [80, 64] -> [16, 64] FP32 in s[8][4]) */
        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 5; ++ks) {
            const uint32_t k_col = static_cast<uint32_t>(ks) * 16u + ldm_k_col;
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                const uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    sK + (static_cast<uint32_t>(np) * 16u + ldm_k_row) * STRIDE + k_col));
                vis_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, k_addr);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    s[np * 2][0], s[np * 2][1], s[np * 2][2], s[np * 2][3],
                    q_a[ks][0], q_a[ks][1], q_a[ks][2], q_a[ks][3], b0_0, b1_0);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
                    q_a[ks][0], q_a[ks][1], q_a[ks][2], q_a[ks][3], b0_1, b1_1);
            }
        }

        /* 4b. Scale (log2e space) + mask tail cols + online FP32 softmax + register-pack P */
        float r0_max = -FLT_MAX;
        float r1_max = -FLT_MAX;
        if (tile_len == FA_MMA_BC) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] *= scale_log2e;
                s[nt][1] *= scale_log2e;
                s[nt][2] *= scale_log2e;
                s[nt][3] *= scale_log2e;
                r0_max = fmaxf(r0_max, fmaxf(s[nt][0], s[nt][1]));
                r1_max = fmaxf(r1_max, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t c0 = static_cast<uint32_t>(nt) * 8u + tid_in_grp * 2u;
                const uint32_t c1 = c0 + 1u;
                s[nt][0] = (c0 < tile_len) ? (s[nt][0] * scale_log2e) : -FLT_MAX;
                s[nt][1] = (c1 < tile_len) ? (s[nt][1] * scale_log2e) : -FLT_MAX;
                s[nt][2] = (c0 < tile_len) ? (s[nt][2] * scale_log2e) : -FLT_MAX;
                s[nt][3] = (c1 < tile_len) ? (s[nt][3] * scale_log2e) : -FLT_MAX;
                r0_max = fmaxf(r0_max, fmaxf(s[nt][0], s[nt][1]));
                r1_max = fmaxf(r1_max, fmaxf(s[nt][2], s[nt][3]));
            }
        }

        /* Quad-reduce row maxima across the 4 threads sharing each row */
        r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffffu, r0_max, 1));
        r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffffu, r0_max, 2));
        r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffffu, r1_max, 1));
        r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffffu, r1_max, 2));

        const float new_m0 = fmaxf(m0, r0_max);
        const float new_m1 = fmaxf(m1, r1_max);
        const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : exp2f(m0 - new_m0);
        const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : exp2f(m1 - new_m1);

        #pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            o[dt][0] *= alpha0;
            o[dt][1] *= alpha0;
            o[dt][2] *= alpha1;
            o[dt][3] *= alpha1;
        }

        float p0_sum = 0.0f, p1_sum = 0.0f;
        uint32_t p_a[4][4];
        if (tile_len == FA_MMA_BC) {
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int nt0 = kt * 2;
                const int nt1 = kt * 2 + 1;
                const float p00 = exp2f(s[nt0][0] - new_m0);
                const float p01 = exp2f(s[nt0][1] - new_m0);
                const float p02 = exp2f(s[nt0][2] - new_m1);
                const float p03 = exp2f(s[nt0][3] - new_m1);
                const float p10 = exp2f(s[nt1][0] - new_m0);
                const float p11 = exp2f(s[nt1][1] - new_m0);
                const float p12 = exp2f(s[nt1][2] - new_m1);
                const float p13 = exp2f(s[nt1][3] - new_m1);
                p0_sum += (p00 + p01) + (p10 + p11);
                p1_sum += (p02 + p03) + (p12 + p13);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(p02, p03);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(p10, p11);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(p12, p13);
                p_a[kt][0] = *reinterpret_cast<const uint32_t*>(&b0);
                p_a[kt][1] = *reinterpret_cast<const uint32_t*>(&b1);
                p_a[kt][2] = *reinterpret_cast<const uint32_t*>(&b2);
                p_a[kt][3] = *reinterpret_cast<const uint32_t*>(&b3);
            }
        } else {
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int nt0 = kt * 2;
                const int nt1 = kt * 2 + 1;
                const uint32_t c00 = static_cast<uint32_t>(nt0) * 8u + tid_in_grp * 2u;
                const uint32_t c01 = c00 + 1u;
                const uint32_t c10 = static_cast<uint32_t>(nt1) * 8u + tid_in_grp * 2u;
                const uint32_t c11 = c10 + 1u;
                const float p00 = (c00 < tile_len) ? exp2f(s[nt0][0] - new_m0) : 0.0f;
                const float p01 = (c01 < tile_len) ? exp2f(s[nt0][1] - new_m0) : 0.0f;
                const float p02 = (c00 < tile_len) ? exp2f(s[nt0][2] - new_m1) : 0.0f;
                const float p03 = (c01 < tile_len) ? exp2f(s[nt0][3] - new_m1) : 0.0f;
                const float p10 = (c10 < tile_len) ? exp2f(s[nt1][0] - new_m0) : 0.0f;
                const float p11 = (c11 < tile_len) ? exp2f(s[nt1][1] - new_m0) : 0.0f;
                const float p12 = (c10 < tile_len) ? exp2f(s[nt1][2] - new_m1) : 0.0f;
                const float p13 = (c11 < tile_len) ? exp2f(s[nt1][3] - new_m1) : 0.0f;
                p0_sum += (p00 + p01) + (p10 + p11);
                p1_sum += (p02 + p03) + (p12 + p13);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(p02, p03);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(p10, p11);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(p12, p13);
                p_a[kt][0] = *reinterpret_cast<const uint32_t*>(&b0);
                p_a[kt][1] = *reinterpret_cast<const uint32_t*>(&b1);
                p_a[kt][2] = *reinterpret_cast<const uint32_t*>(&b2);
                p_a[kt][3] = *reinterpret_cast<const uint32_t*>(&b3);
            }
        }

        p0_sum += __shfl_xor_sync(0xffffffffu, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xffffffffu, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xffffffffu, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xffffffffu, p1_sum, 2);
        l0 = l0 * alpha0 + p0_sum;
        l1 = l1 * alpha1 + p1_sum;
        m0 = new_m0;
        m1 = new_m1;

        /* Ensure sV[t] cp.async has landed AND all warps finished reading sK[t] */
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        /* Overlap sK[t+1] async load with O += P * sV[t] */
        if (t + 1u < num_tiles) {
            const uint32_t next_k   = (t + 1u) * FA_MMA_BC;
            const uint32_t next_len = min(FA_MMA_BC, S - next_k);
            load_kv_tile_async(sK, K_head, next_k, next_len);
        }

        /* 4c. O += P * V ([16, 64] x [64, 72] -> [16, 72] FP32 in o[9][4]) */
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t v_row = static_cast<uint32_t>(kt) * 16u + ldm_v_row;
            #pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                const uint32_t v_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    sV + v_row * STRIDE + (static_cast<uint32_t>(dp) * 16u + ldm_v_col)));
                vis_ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    o[dp * 2][0], o[dp * 2][1], o[dp * 2][2], o[dp * 2][3],
                    p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0_0, vb1_0);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    o[dp * 2 + 1][0], o[dp * 2 + 1][1], o[dp * 2 + 1][2], o[dp * 2 + 1][3],
                    p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0_1, vb1_1);
            }
            {
                uint32_t vb0, vb1;
                const uint32_t v_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    sV + v_row * STRIDE + 64u));
                vis_ldmatrix_x2_trans(vb0, vb1, v_addr);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    o[8][0], o[8][1], o[8][2], o[8][3],
                    p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0, vb1);
            }
        }

        if (t + 1u < num_tiles) {
            sparkles::sm121::cp_async_wait_all();
            __syncthreads();
        }
    }

    /* 5. Normalize and store [16, 72] BF16 output */
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (r0 < S) {
        __nv_bfloat16* out_r0 = O + (static_cast<size_t>(frame_base + r0) * NH + head) * HD;
        #pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][0] * inv_l0, o[dt][1] * inv_l0);
            *reinterpret_cast<__nv_bfloat162*>(out_r0 + static_cast<uint32_t>(dt) * 8u + tid_in_grp * 2u) = v;
        }
    }
    if (r1 < S) {
        __nv_bfloat16* out_r1 = O + (static_cast<size_t>(frame_base + r1) * NH + head) * HD;
        #pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][2] * inv_l1, o[dt][3] * inv_l1);
            *reinterpret_cast<__nv_bfloat162*>(out_r1 + static_cast<uint32_t>(dt) * 8u + tid_in_grp * 2u) = v;
        }
    }
}

/* Generic spill-free FlashAttention for any head_dim <= 128 (used by synthetic tests & non-72 configs). */
static constexpr uint32_t FA_WARPS = 4u;
static constexpr uint32_t FA_BC    = 32u;

__global__ void q4vis_flash_attn_generic_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    uint32_t N,
    uint32_t S,
    uint32_t NH,
    uint32_t HD,
    uint32_t hd_stride,
    float scale)
{
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* sK = smem;
    __nv_bfloat16* sV = smem + FA_BC * hd_stride;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t frame   = blockIdx.y;
    const uint32_t head    = blockIdx.z;
    const uint32_t q_row   = blockIdx.x * FA_WARPS + warp_id;
    const uint32_t frame_base = frame * S;

    const __nv_bfloat16* Q_head = Q + (static_cast<size_t>(head) * N + frame_base) * HD;
    const __nv_bfloat16* K_head = K + (static_cast<size_t>(head) * N + frame_base) * HD;
    const __nv_bfloat16* V_head = V + (static_cast<size_t>(head) * N + frame_base) * HD;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (q_row < S) {
        const __nv_bfloat16* qr = Q_head + static_cast<size_t>(q_row) * HD;
        if (lane < HD)        q0 = __bfloat162float(qr[lane]);
        if (lane + 32u < HD)  q1 = __bfloat162float(qr[lane + 32u]);
        if (lane + 64u < HD)  q2 = __bfloat162float(qr[lane + 64u]);
        if (lane + 96u < HD)  q3 = __bfloat162float(qr[lane + 96u]);
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (uint32_t k_start = 0u; k_start < S; k_start += FA_BC) {
        const uint32_t tile_len = min(FA_BC, S - k_start);
        const uint32_t total_elems = tile_len * HD;
        for (uint32_t idx = tid; idx < total_elems; idx += (FA_WARPS * 32u)) {
            const uint32_t r = idx / HD;
            const uint32_t c = idx - r * HD;
            sK[r * hd_stride + c] = K_head[static_cast<size_t>(k_start + r) * HD + c];
            sV[r * hd_stride + c] = V_head[static_cast<size_t>(k_start + r) * HD + c];
        }
        __syncthreads();

        if (q_row < S) {
            float my_score = -FLT_MAX;
            for (uint32_t j = 0u; j < tile_len; ++j) {
                const __nv_bfloat16* kj = sK + j * hd_stride;
                float dot = 0.0f;
                if (lane < HD)        dot = fmaf(q0, __bfloat162float(kj[lane]), dot);
                if (lane + 32u < HD)  dot = fmaf(q1, __bfloat162float(kj[lane + 32u]), dot);
                if (lane + 64u < HD)  dot = fmaf(q2, __bfloat162float(kj[lane + 64u]), dot);
                if (lane + 96u < HD)  dot = fmaf(q3, __bfloat162float(kj[lane + 96u]), dot);
                dot = vis_warp_sum(dot);
                if (lane == j) {
                    my_score = dot * scale;
                }
            }

            const float tile_max = vis_warp_max(my_score);
            const float new_m = fmaxf(m_i, tile_max);
            const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - new_m);
            const float my_p = (lane < tile_len) ? expf(my_score - new_m) : 0.0f;
            const float tile_sum = vis_warp_sum(my_p);

            l_i = l_i * alpha + tile_sum;
            m_i = new_m;
            acc0 *= alpha;
            acc1 *= alpha;
            acc2 *= alpha;
            acc3 *= alpha;

            for (uint32_t j = 0u; j < tile_len; ++j) {
                const float pj = __shfl_sync(0xffffffffu, my_p, static_cast<int>(j));
                const __nv_bfloat16* vj = sV + j * hd_stride;
                if (lane < HD)        acc0 = fmaf(pj, __bfloat162float(vj[lane]), acc0);
                if (lane + 32u < HD)  acc1 = fmaf(pj, __bfloat162float(vj[lane + 32u]), acc1);
                if (lane + 64u < HD)  acc2 = fmaf(pj, __bfloat162float(vj[lane + 64u]), acc2);
                if (lane + 96u < HD)  acc3 = fmaf(pj, __bfloat162float(vj[lane + 96u]), acc3);
            }
        }
        __syncthreads();
    }

    if (q_row < S) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const uint32_t global_p = frame_base + q_row;
        __nv_bfloat16* out_row = O + (static_cast<size_t>(global_p) * NH + head) * HD;
        if (lane < HD)        out_row[lane]       = __float2bfloat16_rn(acc0 * inv_l);
        if (lane + 32u < HD)  out_row[lane + 32u] = __float2bfloat16_rn(acc1 * inv_l);
        if (lane + 64u < HD)  out_row[lane + 64u] = __float2bfloat16_rn(acc2 * inv_l);
        if (lane + 96u < HD)  out_row[lane + 96u] = __float2bfloat16_rn(acc3 * inv_l);
    }
}

/* ============================================================================
 * W8A8 FP8 E4M3 Kernels (0 Spills, 0 Races, 0 Initcheck Errors)
 * ============================================================================ */

/* 1-Pass register-cached BF16 -> per-row/per-token FP8 E4M3 + FP32 scale.
 * Used both on-load for weight quantization (N_pad == N) and at runtime for
 * attn.proj & merger.fc1 activations (zeroes padded rows [N, N_pad)). */
template <uint32_t THREADS>
__global__ void q4vis_bf16_to_fp8_pertoken_vec_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    uint32_t N,
    uint32_t N_pad,
    uint32_t cols)
{
    const uint32_t r = blockIdx.x;
    if (r >= N_pad) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t nvec = cols >> 3;
    uint2* dst_vec = reinterpret_cast<uint2*>(dst_fp8 + static_cast<size_t>(r) * cols);
    const bool has0 = (tid < nvec);
    const bool has1 = ((tid + THREADS) < nvec);

    if (r >= N) {
        if (has0) dst_vec[tid] = make_uint2(0u, 0u);
        if (has1) dst_vec[tid + THREADS] = make_uint2(0u, 0u);
        if (tid == 0u) dst_scale[r] = 0.0f;
        return;
    }

    __shared__ float smem_a[THREADS >> 5];
    const uint4* src_vec = reinterpret_cast<const uint4*>(src + static_cast<size_t>(r) * cols);

    float v0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (has0) {
        const uint4 u = src_vec[tid];
        v0[0] = sparkles::sm121::bf16x2_lo_f32(u.x);
        v0[1] = sparkles::sm121::bf16x2_hi_f32(u.x);
        v0[2] = sparkles::sm121::bf16x2_lo_f32(u.y);
        v0[3] = sparkles::sm121::bf16x2_hi_f32(u.y);
        v0[4] = sparkles::sm121::bf16x2_lo_f32(u.z);
        v0[5] = sparkles::sm121::bf16x2_hi_f32(u.z);
        v0[6] = sparkles::sm121::bf16x2_lo_f32(u.w);
        v0[7] = sparkles::sm121::bf16x2_hi_f32(u.w);
    }
    if (has1) {
        const uint4 u = src_vec[tid + THREADS];
        v1[0] = sparkles::sm121::bf16x2_lo_f32(u.x);
        v1[1] = sparkles::sm121::bf16x2_hi_f32(u.x);
        v1[2] = sparkles::sm121::bf16x2_lo_f32(u.y);
        v1[3] = sparkles::sm121::bf16x2_hi_f32(u.y);
        v1[4] = sparkles::sm121::bf16x2_lo_f32(u.z);
        v1[5] = sparkles::sm121::bf16x2_hi_f32(u.z);
        v1[6] = sparkles::sm121::bf16x2_lo_f32(u.w);
        v1[7] = sparkles::sm121::bf16x2_hi_f32(u.w);
    }

    float local_max = 0.0f;
    if (has0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(v0[k]));
    }
    if (has1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(v1[k]));
    }

    const float row_max   = vis_block_max(local_max, smem_a);
    const float scale     = fmaxf(row_max * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0u) dst_scale[r] = scale;

    if (has0) {
        const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v0[0] * inv_scale, v0[1] * inv_scale, v0[2] * inv_scale, v0[3] * inv_scale));
        const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v0[4] * inv_scale, v0[5] * inv_scale, v0[6] * inv_scale, v0[7] * inv_scale));
        dst_vec[tid] = make_uint2(q0, q1);
    }
    if (has1) {
        const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v1[0] * inv_scale, v1[1] * inv_scale, v1[2] * inv_scale, v1[3] * inv_scale));
        const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v1[4] * inv_scale, v1[5] * inv_scale, v1[6] * inv_scale, v1[7] * inv_scale));
        dst_vec[tid + THREADS] = make_uint2(q0, q1);
    }
}

/* Generic 2-pass BF16 -> FP8 E4M3 fallback for cols > 8192 or cols % 8 != 0. */
__global__ void q4vis_bf16_to_fp8_pertoken_generic_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    uint32_t N,
    uint32_t N_pad,
    uint32_t cols)
{
    const uint32_t r = blockIdx.x;
    if (r >= N_pad) return;

    uint8_t* dst_row = dst_fp8 + static_cast<size_t>(r) * cols;
    if (r >= N) {
        for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) dst_row[c] = 0u;
        if (threadIdx.x == 0u) dst_scale[r] = 0.0f;
        return;
    }

    __shared__ float smem_a[8];
    const __nv_bfloat16* src_row = src + static_cast<size_t>(r) * cols;
    float local_max = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src_row[c])));
    }
    const float row_max   = vis_block_max(local_max, smem_a);
    const float scale     = fmaxf(row_max * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0u) dst_scale[r] = scale;

    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        dst_row[c] = sparkles::sm121::dev_float_to_e4m3_rn(__bfloat162float(src_row[c]) * inv_scale);
    }
}

/* 1-Pass Register-Cached FP32 LayerNorm + Per-Token FP8 E4M3 Quantization. */
__global__ void q4vis_layernorm_vec128_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    uint32_t N,
    uint32_t N_pad,
    uint32_t D,
    float eps)
{
    const uint32_t p = blockIdx.x;
    if (p >= N_pad) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t nvec = D >> 3;
    uint2* out_vec = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(p) * D);
    const bool has0 = (tid < nvec);
    const bool has1 = ((tid + 128u) < nvec);

    if (p >= N) {
        if (has0) out_vec[tid] = make_uint2(0u, 0u);
        if (has1) out_vec[tid + 128u] = make_uint2(0u, 0u);
        if (tid == 0u) out_scale[p] = 0.0f;
        return;
    }

    __shared__ float smem_m[4];
    __shared__ float smem_v[4];
    __shared__ float smem_a[4];

    const uint4* x_vec = reinterpret_cast<const uint4*>(x + static_cast<size_t>(p) * D);

    float v0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum = 0.0f;
    if (has0) {
        const uint4 u = x_vec[tid];
        v0[0] = sparkles::sm121::bf16x2_lo_f32(u.x);
        v0[1] = sparkles::sm121::bf16x2_hi_f32(u.x);
        v0[2] = sparkles::sm121::bf16x2_lo_f32(u.y);
        v0[3] = sparkles::sm121::bf16x2_hi_f32(u.y);
        v0[4] = sparkles::sm121::bf16x2_lo_f32(u.z);
        v0[5] = sparkles::sm121::bf16x2_hi_f32(u.z);
        v0[6] = sparkles::sm121::bf16x2_lo_f32(u.w);
        v0[7] = sparkles::sm121::bf16x2_hi_f32(u.w);
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += v0[k];
    }
    if (has1) {
        const uint4 u = x_vec[tid + 128u];
        v1[0] = sparkles::sm121::bf16x2_lo_f32(u.x);
        v1[1] = sparkles::sm121::bf16x2_hi_f32(u.x);
        v1[2] = sparkles::sm121::bf16x2_lo_f32(u.y);
        v1[3] = sparkles::sm121::bf16x2_hi_f32(u.y);
        v1[4] = sparkles::sm121::bf16x2_lo_f32(u.z);
        v1[5] = sparkles::sm121::bf16x2_hi_f32(u.z);
        v1[6] = sparkles::sm121::bf16x2_lo_f32(u.w);
        v1[7] = sparkles::sm121::bf16x2_hi_f32(u.w);
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += v1[k];
    }

    const float inv_D = 1.0f / static_cast<float>(D);
    const float mean  = vis_block_sum(sum, smem_m) * inv_D;

    float var_sum = 0.0f;
    if (has0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float diff = v0[k] - mean;
            var_sum = fmaf(diff, diff, var_sum);
        }
    }
    if (has1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float diff = v1[k] - mean;
            var_sum = fmaf(diff, diff, var_sum);
        }
    }

    const float inv_std = rsqrtf(vis_block_sum(var_sum, smem_v) * inv_D + eps);

    auto apply_affine = [&](uint32_t vec_idx, float (&vals)[8]) {
        const uint32_t d_base = vec_idx << 3;
        const float4 w0 = *reinterpret_cast<const float4*>(w + d_base);
        const float4 w1 = *reinterpret_cast<const float4*>(w + d_base + 4u);
        const float4 b0 = *reinterpret_cast<const float4*>(b + d_base);
        const float4 b1 = *reinterpret_cast<const float4*>(b + d_base + 4u);
        vals[0] = fmaf((vals[0] - mean) * inv_std, w0.x, b0.x);
        vals[1] = fmaf((vals[1] - mean) * inv_std, w0.y, b0.y);
        vals[2] = fmaf((vals[2] - mean) * inv_std, w0.z, b0.z);
        vals[3] = fmaf((vals[3] - mean) * inv_std, w0.w, b0.w);
        vals[4] = fmaf((vals[4] - mean) * inv_std, w1.x, b1.x);
        vals[5] = fmaf((vals[5] - mean) * inv_std, w1.y, b1.y);
        vals[6] = fmaf((vals[6] - mean) * inv_std, w1.z, b1.z);
        vals[7] = fmaf((vals[7] - mean) * inv_std, w1.w, b1.w);
    };

    if (has0) apply_affine(tid, v0);
    if (has1) apply_affine(tid + 128u, v1);

    float local_max = 0.0f;
    if (has0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(v0[k]));
    }
    if (has1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(v1[k]));
    }

    const float row_max   = vis_block_max(local_max, smem_a);
    const float scale     = fmaxf(row_max * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0u) out_scale[p] = scale;

    if (has0) {
        const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v0[0] * inv_scale, v0[1] * inv_scale, v0[2] * inv_scale, v0[3] * inv_scale));
        const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v0[4] * inv_scale, v0[5] * inv_scale, v0[6] * inv_scale, v0[7] * inv_scale));
        out_vec[tid] = make_uint2(q0, q1);
    }
    if (has1) {
        const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v1[0] * inv_scale, v1[1] * inv_scale, v1[2] * inv_scale, v1[3] * inv_scale));
        const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v1[4] * inv_scale, v1[5] * inv_scale, v1[6] * inv_scale, v1[7] * inv_scale));
        out_vec[tid + 128u] = make_uint2(q0, q1);
    }
}

/* Generic LayerNorm + Per-Token FP8 fallback for D > 2048 or D % 8 != 0. */
__global__ void q4vis_layernorm_generic_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    uint32_t N,
    uint32_t N_pad,
    uint32_t D,
    float eps)
{
    const uint32_t p = blockIdx.x;
    if (p >= N_pad) return;

    uint8_t* out_row = out_fp8 + static_cast<size_t>(p) * D;
    if (p >= N) {
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) out_row[d] = 0u;
        if (threadIdx.x == 0u) out_scale[p] = 0.0f;
        return;
    }

    __shared__ float smem_m[8];
    __shared__ float smem_v[8];
    __shared__ float smem_a[8];
    const __nv_bfloat16* x_row = x + static_cast<size_t>(p) * D;

    float sum = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) sum += __bfloat162float(x_row[d]);
    const float mean = vis_block_sum(sum, smem_m) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float diff = __bfloat162float(x_row[d]) - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block_sum(var_sum, smem_v) / static_cast<float>(D) + eps);

    float local_max = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float y = fmaf((__bfloat162float(x_row[d]) - mean) * inv_std, w[d], b[d]);
        local_max = fmaxf(local_max, fabsf(y));
    }
    const float row_max   = vis_block_max(local_max, smem_a);
    const float scale     = fmaxf(row_max * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0u) out_scale[p] = scale;

    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float y = fmaf((__bfloat162float(x_row[d]) - mean) * inv_std, w[d], b[d]);
        out_row[d] = sparkles::sm121::dev_float_to_e4m3_rn(y * inv_scale);
    }
}

/* Fused FP8 GEMM Scale + Bias + Residual-Add + LayerNorm + Per-Token FP8 Quant!
 * Bit-exact with unfused residual-add + LayerNorm-FP8 (eliminates 53 DRAM passes across 27 blocks). */
template <bool RAW_IS_BF16>
__global__ void q4vis_fp8_res_layernorm_vec128_fp8_kernel(
    const void* __restrict__ raw_out,
    const float* __restrict__ prev_x_scale,
    const float* __restrict__ prev_w_scale,
    const __nv_bfloat16* __restrict__ prev_bias,
    __nv_bfloat16* __restrict__ x_res,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    uint32_t N,
    uint32_t N_pad,
    uint32_t D,
    float eps)
{
    const uint32_t p = blockIdx.x;
    if (p >= N_pad) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t nvec = D >> 3;
    uint2* out_vec = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(p) * D);
    const bool has0 = (tid < nvec);
    const bool has1 = ((tid + 128u) < nvec);

    if (p >= N) {
        if (has0) out_vec[tid] = make_uint2(0u, 0u);
        if (has1) out_vec[tid + 128u] = make_uint2(0u, 0u);
        if (tid == 0u) out_scale[p] = 0.0f;
        return;
    }

    __shared__ float smem_m[4];
    __shared__ float smem_v[4];
    __shared__ float smem_a[4];

    const float xsc = prev_x_scale[p];
    uint4* x_vec    = reinterpret_cast<uint4*>(x_res + static_cast<size_t>(p) * D);

    float v0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sum = 0.0f;

    auto load_res_add = [&](uint32_t vec_idx, float (&vals)[8]) {
        const uint32_t d_base = vec_idx << 3;
        const float4 ws0 = *reinterpret_cast<const float4*>(prev_w_scale + d_base);
        const float4 ws1 = *reinterpret_cast<const float4*>(prev_w_scale + d_base + 4u);
        const uint4  bv  = *reinterpret_cast<const uint4*>(prev_bias + d_base);
        const uint4  rv  = x_vec[vec_idx];

        float r0, r1, r2, r3, r4, r5, r6, r7;
        if constexpr (RAW_IS_BF16) {
            const uint4 raw_u = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(raw_out) + static_cast<size_t>(p) * D)[vec_idx];
            r0 = sparkles::sm121::bf16x2_lo_f32(raw_u.x);
            r1 = sparkles::sm121::bf16x2_hi_f32(raw_u.x);
            r2 = sparkles::sm121::bf16x2_lo_f32(raw_u.y);
            r3 = sparkles::sm121::bf16x2_hi_f32(raw_u.y);
            r4 = sparkles::sm121::bf16x2_lo_f32(raw_u.z);
            r5 = sparkles::sm121::bf16x2_hi_f32(raw_u.z);
            r6 = sparkles::sm121::bf16x2_lo_f32(raw_u.w);
            r7 = sparkles::sm121::bf16x2_hi_f32(raw_u.w);
        } else {
            const float* raw_p = reinterpret_cast<const float*>(raw_out) + static_cast<size_t>(p) * D + d_base;
            const float4 rf0 = *reinterpret_cast<const float4*>(raw_p);
            const float4 rf1 = *reinterpret_cast<const float4*>(raw_p + 4u);
            r0 = rf0.x; r1 = rf0.y; r2 = rf0.z; r3 = rf0.w;
            r4 = rf1.x; r5 = rf1.y; r6 = rf1.z; r7 = rf1.w;
        }

        const __nv_bfloat162 o0 = __floats2bfloat162_rn(
            fmaf(r0, xsc * ws0.x, sparkles::sm121::bf16x2_lo_f32(bv.x)) + sparkles::sm121::bf16x2_lo_f32(rv.x),
            fmaf(r1, xsc * ws0.y, sparkles::sm121::bf16x2_hi_f32(bv.x)) + sparkles::sm121::bf16x2_hi_f32(rv.x));
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(
            fmaf(r2, xsc * ws0.z, sparkles::sm121::bf16x2_lo_f32(bv.y)) + sparkles::sm121::bf16x2_lo_f32(rv.y),
            fmaf(r3, xsc * ws0.w, sparkles::sm121::bf16x2_hi_f32(bv.y)) + sparkles::sm121::bf16x2_hi_f32(rv.y));
        const __nv_bfloat162 o2 = __floats2bfloat162_rn(
            fmaf(r4, xsc * ws1.x, sparkles::sm121::bf16x2_lo_f32(bv.z)) + sparkles::sm121::bf16x2_lo_f32(rv.z),
            fmaf(r5, xsc * ws1.y, sparkles::sm121::bf16x2_hi_f32(bv.z)) + sparkles::sm121::bf16x2_hi_f32(rv.z));
        const __nv_bfloat162 o3 = __floats2bfloat162_rn(
            fmaf(r6, xsc * ws1.z, sparkles::sm121::bf16x2_lo_f32(bv.w)) + sparkles::sm121::bf16x2_lo_f32(rv.w),
            fmaf(r7, xsc * ws1.w, sparkles::sm121::bf16x2_hi_f32(bv.w)) + sparkles::sm121::bf16x2_hi_f32(rv.w));
        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&o0);
        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&o1);
        const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&o2);
        const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&o3);
        x_vec[vec_idx] = make_uint4(u0, u1, u2, u3);

        vals[0] = sparkles::sm121::bf16x2_lo_f32(u0);
        vals[1] = sparkles::sm121::bf16x2_hi_f32(u0);
        vals[2] = sparkles::sm121::bf16x2_lo_f32(u1);
        vals[3] = sparkles::sm121::bf16x2_hi_f32(u1);
        vals[4] = sparkles::sm121::bf16x2_lo_f32(u2);
        vals[5] = sparkles::sm121::bf16x2_hi_f32(u2);
        vals[6] = sparkles::sm121::bf16x2_lo_f32(u3);
        vals[7] = sparkles::sm121::bf16x2_hi_f32(u3);

        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += vals[k];
    };

    if (has0) load_res_add(tid, v0);
    if (has1) load_res_add(tid + 128u, v1);

    const float inv_D = 1.0f / static_cast<float>(D);
    const float mean  = vis_block_sum(sum, smem_m) * inv_D;

    float var_sum = 0.0f;
    if (has0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float diff = v0[k] - mean;
            var_sum = fmaf(diff, diff, var_sum);
        }
    }
    if (has1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float diff = v1[k] - mean;
            var_sum = fmaf(diff, diff, var_sum);
        }
    }

    const float inv_std = rsqrtf(vis_block_sum(var_sum, smem_v) * inv_D + eps);

    auto apply_ln = [&](uint32_t vec_idx, float (&vals)[8]) {
        const uint32_t d_base = vec_idx << 3;
        const float4 w0 = *reinterpret_cast<const float4*>(ln_w + d_base);
        const float4 w1 = *reinterpret_cast<const float4*>(ln_w + d_base + 4u);
        const float4 b0 = *reinterpret_cast<const float4*>(ln_b + d_base);
        const float4 b1 = *reinterpret_cast<const float4*>(ln_b + d_base + 4u);
        vals[0] = fmaf((vals[0] - mean) * inv_std, w0.x, b0.x);
        vals[1] = fmaf((vals[1] - mean) * inv_std, w0.y, b0.y);
        vals[2] = fmaf((vals[2] - mean) * inv_std, w0.z, b0.z);
        vals[3] = fmaf((vals[3] - mean) * inv_std, w0.w, b0.w);
        vals[4] = fmaf((vals[4] - mean) * inv_std, w1.x, b1.x);
        vals[5] = fmaf((vals[5] - mean) * inv_std, w1.y, b1.y);
        vals[6] = fmaf((vals[6] - mean) * inv_std, w1.z, b1.z);
        vals[7] = fmaf((vals[7] - mean) * inv_std, w1.w, b1.w);
    };

    if (has0) apply_ln(tid, v0);
    if (has1) apply_ln(tid + 128u, v1);

    float local_max = 0.0f;
    if (has0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(v0[k]));
    }
    if (has1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(v1[k]));
    }

    const float row_max   = vis_block_max(local_max, smem_a);
    const float scale     = fmaxf(row_max * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0u) out_scale[p] = scale;

    if (has0) {
        const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v0[0] * inv_scale, v0[1] * inv_scale, v0[2] * inv_scale, v0[3] * inv_scale));
        const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v0[4] * inv_scale, v0[5] * inv_scale, v0[6] * inv_scale, v0[7] * inv_scale));
        out_vec[tid] = make_uint2(q0, q1);
    }
    if (has1) {
        const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v1[0] * inv_scale, v1[1] * inv_scale, v1[2] * inv_scale, v1[3] * inv_scale));
        const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v1[4] * inv_scale, v1[5] * inv_scale, v1[6] * inv_scale, v1[7] * inv_scale));
        out_vec[tid + 128u] = make_uint2(q0, q1);
    }
}

/* Fused QKV FP8 Epilogue (scale + bias) + Split + 2D RoPE for production HD=72 (288 threads/CTA). */
template <bool RAW_IS_BF16>
__global__ void q4vis_qkv_scale_bias_split_rope_hd72_kernel(
    const void* __restrict__ qkv_raw,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t N,
    uint32_t NH)
{
    constexpr uint32_t HD      = 72u;
    constexpr uint32_t HALF_HD = 36u;
    const uint32_t tid         = threadIdx.x;
    const uint32_t pair_local  = tid / HALF_HD;
    const uint32_t i           = tid - pair_local * HALF_HD;
    const uint32_t pair_idx    = blockIdx.x * 8u + pair_local;
    const uint32_t total_pairs = N * NH;
    if (pair_idx >= total_pairs) return;

    const uint32_t p     = pair_idx / NH;
    const uint32_t h     = pair_idx - p * NH;
    const uint32_t D     = NH * HD;
    const size_t base    = static_cast<size_t>(p) * (3u * D);
    const uint32_t h_off = h * HD;
    const uint32_t d0    = i;
    const uint32_t d1    = i + HALF_HD;

    const float xsc = x_scale[p];
    const float c   = cos_tab[static_cast<size_t>(p) * HALF_HD + i];
    const float s   = sin_tab[static_cast<size_t>(p) * HALF_HD + i];

    auto load_scaled = [&](uint32_t col) -> float {
        const size_t idx = base + col;
        const float raw = RAW_IS_BF16
            ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(qkv_raw)[idx])
            : reinterpret_cast<const float*>(qkv_raw)[idx];
        return fmaf(raw, xsc * w_scale[col], __bfloat162float(bias[col]));
    };

    const size_t out_off = (static_cast<size_t>(h) * N + p) * HD;

    const float q0 = load_scaled(h_off + d0);
    const float q1 = load_scaled(h_off + d1);
    q_out[out_off + d0] = __float2bfloat16_rn(fmaf(q0, c, -q1 * s));
    q_out[out_off + d1] = __float2bfloat16_rn(fmaf(q1, c,  q0 * s));

    const uint32_t k_off = D + h_off;
    const float k0 = load_scaled(k_off + d0);
    const float k1 = load_scaled(k_off + d1);
    k_out[out_off + d0] = __float2bfloat16_rn(fmaf(k0, c, -k1 * s));
    k_out[out_off + d1] = __float2bfloat16_rn(fmaf(k1, c,  k0 * s));

    const uint32_t v_off = 2u * D + h_off;
    v_out[out_off + d0] = __float2bfloat16_rn(load_scaled(v_off + d0));
    v_out[out_off + d1] = __float2bfloat16_rn(load_scaled(v_off + d1));
}

/* Generic fused QKV FP8 Epilogue + Split + 2D RoPE (for HD != 72). */
template <bool RAW_IS_BF16>
__global__ void q4vis_qkv_scale_bias_split_rope_generic_kernel(
    const void* __restrict__ qkv_raw,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t N,
    uint32_t NH,
    uint32_t HD)
{
    const uint32_t p = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t half_hd = HD >> 1;
    const uint32_t i = threadIdx.x;
    if (p >= N || h >= NH || i >= half_hd) return;

    const uint32_t D     = NH * HD;
    const size_t base    = static_cast<size_t>(p) * (3u * D);
    const uint32_t h_off = h * HD;
    const uint32_t d0    = i;
    const uint32_t d1    = i + half_hd;

    const float xsc = x_scale[p];
    const float c   = cos_tab[static_cast<size_t>(p) * half_hd + i];
    const float s   = sin_tab[static_cast<size_t>(p) * half_hd + i];

    auto load_scaled = [&](uint32_t col) -> float {
        const size_t idx = base + col;
        const float raw = RAW_IS_BF16
            ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(qkv_raw)[idx])
            : reinterpret_cast<const float*>(qkv_raw)[idx];
        return fmaf(raw, xsc * w_scale[col], __bfloat162float(bias[col]));
    };

    const size_t out_off = (static_cast<size_t>(h) * N + p) * HD;

    const float q0 = load_scaled(h_off + d0);
    const float q1 = load_scaled(h_off + d1);
    q_out[out_off + d0] = __float2bfloat16_rn(fmaf(q0, c, -q1 * s));
    q_out[out_off + d1] = __float2bfloat16_rn(fmaf(q1, c,  q0 * s));

    const uint32_t k_off = D + h_off;
    const float k0 = load_scaled(k_off + d0);
    const float k1 = load_scaled(k_off + d1);
    k_out[out_off + d0] = __float2bfloat16_rn(fmaf(k0, c, -k1 * s));
    k_out[out_off + d1] = __float2bfloat16_rn(fmaf(k1, c,  k0 * s));

    const uint32_t v_off = 2u * D + h_off;
    v_out[out_off + d0] = __float2bfloat16_rn(load_scaled(v_off + d0));
    v_out[out_off + d1] = __float2bfloat16_rn(load_scaled(v_off + d1));
}

/* Fused MLP FC1 Epilogue: scale + bias + gelu_pytorch_tanh + per-token FP8 quant!
 * ZERO BF16 bounce of [N, 4304]! */
template <bool RAW_IS_BF16, uint32_t THREADS>
__global__ void q4vis_fp8_epilogue_bias_gelu_tanh_to_fp8_vec_kernel(
    const void* __restrict__ raw_out,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    uint32_t N,
    uint32_t N_pad,
    uint32_t cols)
{
    const uint32_t p = blockIdx.x;
    if (p >= N_pad) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t nvec = cols >> 3;
    uint2* dst_vec = reinterpret_cast<uint2*>(dst_fp8 + static_cast<size_t>(p) * cols);
    const bool has0 = (tid < nvec);
    const bool has1 = ((tid + THREADS) < nvec);

    if (p >= N) {
        if (has0) dst_vec[tid] = make_uint2(0u, 0u);
        if (has1) dst_vec[tid + THREADS] = make_uint2(0u, 0u);
        if (tid == 0u) dst_scale[p] = 0.0f;
        return;
    }

    __shared__ float smem_a[THREADS >> 5];
    const float xsc = x_scale[p];

    auto gelu_t = [](float v) -> float {
        const float inner = 0.7978845608028654f * fmaf(0.044715f * v * v, v, v);
        return 0.5f * v * (1.0f + tanhf(inner));
    };

    float v0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    auto compute_vec = [&](uint32_t vec_idx, float (&vals)[8]) {
        const uint32_t c_base = vec_idx << 3;
        const float4 ws0 = *reinterpret_cast<const float4*>(w_scale + c_base);
        const float4 ws1 = *reinterpret_cast<const float4*>(w_scale + c_base + 4u);
        const uint4  bv  = *reinterpret_cast<const uint4*>(bias + c_base);

        float r0, r1, r2, r3, r4, r5, r6, r7;
        if constexpr (RAW_IS_BF16) {
            const uint4 raw_u = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(raw_out) + static_cast<size_t>(p) * cols)[vec_idx];
            r0 = sparkles::sm121::bf16x2_lo_f32(raw_u.x);
            r1 = sparkles::sm121::bf16x2_hi_f32(raw_u.x);
            r2 = sparkles::sm121::bf16x2_lo_f32(raw_u.y);
            r3 = sparkles::sm121::bf16x2_hi_f32(raw_u.y);
            r4 = sparkles::sm121::bf16x2_lo_f32(raw_u.z);
            r5 = sparkles::sm121::bf16x2_hi_f32(raw_u.z);
            r6 = sparkles::sm121::bf16x2_lo_f32(raw_u.w);
            r7 = sparkles::sm121::bf16x2_hi_f32(raw_u.w);
        } else {
            const float* raw_p = reinterpret_cast<const float*>(raw_out) + static_cast<size_t>(p) * cols + c_base;
            const float4 rf0 = *reinterpret_cast<const float4*>(raw_p);
            const float4 rf1 = *reinterpret_cast<const float4*>(raw_p + 4u);
            r0 = rf0.x; r1 = rf0.y; r2 = rf0.z; r3 = rf0.w;
            r4 = rf1.x; r5 = rf1.y; r6 = rf1.z; r7 = rf1.w;
        }

        vals[0] = gelu_t(fmaf(r0, xsc * ws0.x, sparkles::sm121::bf16x2_lo_f32(bv.x)));
        vals[1] = gelu_t(fmaf(r1, xsc * ws0.y, sparkles::sm121::bf16x2_hi_f32(bv.x)));
        vals[2] = gelu_t(fmaf(r2, xsc * ws0.z, sparkles::sm121::bf16x2_lo_f32(bv.y)));
        vals[3] = gelu_t(fmaf(r3, xsc * ws0.w, sparkles::sm121::bf16x2_hi_f32(bv.y)));
        vals[4] = gelu_t(fmaf(r4, xsc * ws1.x, sparkles::sm121::bf16x2_lo_f32(bv.z)));
        vals[5] = gelu_t(fmaf(r5, xsc * ws1.y, sparkles::sm121::bf16x2_hi_f32(bv.z)));
        vals[6] = gelu_t(fmaf(r6, xsc * ws1.z, sparkles::sm121::bf16x2_lo_f32(bv.w)));
        vals[7] = gelu_t(fmaf(r7, xsc * ws1.w, sparkles::sm121::bf16x2_hi_f32(bv.w)));
    };

    if (has0) compute_vec(tid, v0);
    if (has1) compute_vec(tid + THREADS, v1);

    float local_max = 0.0f;
    if (has0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(v0[k]));
    }
    if (has1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(v1[k]));
    }

    const float row_max   = vis_block_max(local_max, smem_a);
    const float scale     = fmaxf(row_max * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0u) dst_scale[p] = scale;

    if (has0) {
        const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v0[0] * inv_scale, v0[1] * inv_scale, v0[2] * inv_scale, v0[3] * inv_scale));
        const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v0[4] * inv_scale, v0[5] * inv_scale, v0[6] * inv_scale, v0[7] * inv_scale));
        dst_vec[tid] = make_uint2(q0, q1);
    }
    if (has1) {
        const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v1[0] * inv_scale, v1[1] * inv_scale, v1[2] * inv_scale, v1[3] * inv_scale));
        const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
            make_float4(v1[4] * inv_scale, v1[5] * inv_scale, v1[6] * inv_scale, v1[7] * inv_scale));
        dst_vec[tid + THREADS] = make_uint2(q0, q1);
    }
}

/* Generic 2-pass MLP FC1 epilogue fallback for cols > 8192 or cols % 8 != 0. */
template <bool RAW_IS_BF16>
__global__ void q4vis_fp8_epilogue_bias_gelu_tanh_to_fp8_generic_kernel(
    const void* __restrict__ raw_out,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    uint32_t N,
    uint32_t N_pad,
    uint32_t cols)
{
    const uint32_t p = blockIdx.x;
    if (p >= N_pad) return;

    uint8_t* dst_row = dst_fp8 + static_cast<size_t>(p) * cols;
    if (p >= N) {
        for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) dst_row[c] = 0u;
        if (threadIdx.x == 0u) dst_scale[p] = 0.0f;
        return;
    }

    __shared__ float smem_a[8];
    const float xsc = x_scale[p];
    const size_t base = static_cast<size_t>(p) * cols;
    auto eval_gelu = [&](uint32_t c) -> float {
        const float raw = RAW_IS_BF16
            ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(raw_out)[base + c])
            : reinterpret_cast<const float*>(raw_out)[base + c];
        const float v = fmaf(raw, xsc * w_scale[c], __bfloat162float(bias[c]));
        const float inner = 0.7978845608028654f * fmaf(0.044715f * v * v, v, v);
        return 0.5f * v * (1.0f + tanhf(inner));
    };

    float local_max = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(eval_gelu(c)));
    }
    const float row_max   = vis_block_max(local_max, smem_a);
    const float scale     = fmaxf(row_max * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0u) dst_scale[p] = scale;

    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        dst_row[c] = sparkles::sm121::dev_float_to_e4m3_rn(eval_gelu(c) * inv_scale);
    }
}

/* Vectorized FP8 epilogue: x_res[p, c] += raw[p, c] * (x_scale[p] * w_scale[c]) + bias[c]. */
template <bool RAW_IS_BF16>
__global__ void q4vis_fp8_epilogue_bias_res_kernel(
    const void* __restrict__ raw_out,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ x_res,
    uint32_t N,
    uint32_t cols)
{
    if ((cols & 7u) == 0u) {
        const uint32_t nvec = cols >> 3;
        const size_t total_vec = static_cast<size_t>(N) * nvec;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total_vec) return;

        const uint32_t p = static_cast<uint32_t>(idx / nvec);
        const uint32_t v = static_cast<uint32_t>(idx - static_cast<size_t>(p) * nvec);
        const uint32_t c_base = v << 3;
        const float xsc  = x_scale[p];
        const float4 ws0 = *reinterpret_cast<const float4*>(w_scale + c_base);
        const float4 ws1 = *reinterpret_cast<const float4*>(w_scale + c_base + 4u);
        const uint4  bv  = *reinterpret_cast<const uint4*>(bias + c_base);
        uint4* x_ptr     = reinterpret_cast<uint4*>(x_res) + idx;
        const uint4  rv  = *x_ptr;

        float r0, r1, r2, r3, r4, r5, r6, r7;
        if constexpr (RAW_IS_BF16) {
            const uint4 raw_u = reinterpret_cast<const uint4*>(raw_out)[idx];
            r0 = sparkles::sm121::bf16x2_lo_f32(raw_u.x);
            r1 = sparkles::sm121::bf16x2_hi_f32(raw_u.x);
            r2 = sparkles::sm121::bf16x2_lo_f32(raw_u.y);
            r3 = sparkles::sm121::bf16x2_hi_f32(raw_u.y);
            r4 = sparkles::sm121::bf16x2_lo_f32(raw_u.z);
            r5 = sparkles::sm121::bf16x2_hi_f32(raw_u.z);
            r6 = sparkles::sm121::bf16x2_lo_f32(raw_u.w);
            r7 = sparkles::sm121::bf16x2_hi_f32(raw_u.w);
        } else {
            const float* raw_p = reinterpret_cast<const float*>(raw_out) + idx * 8u;
            const float4 rf0 = *reinterpret_cast<const float4*>(raw_p);
            const float4 rf1 = *reinterpret_cast<const float4*>(raw_p + 4u);
            r0 = rf0.x; r1 = rf0.y; r2 = rf0.z; r3 = rf0.w;
            r4 = rf1.x; r5 = rf1.y; r6 = rf1.z; r7 = rf1.w;
        }

        const __nv_bfloat162 o0 = __floats2bfloat162_rn(
            fmaf(r0, xsc * ws0.x, sparkles::sm121::bf16x2_lo_f32(bv.x)) + sparkles::sm121::bf16x2_lo_f32(rv.x),
            fmaf(r1, xsc * ws0.y, sparkles::sm121::bf16x2_hi_f32(bv.x)) + sparkles::sm121::bf16x2_hi_f32(rv.x));
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(
            fmaf(r2, xsc * ws0.z, sparkles::sm121::bf16x2_lo_f32(bv.y)) + sparkles::sm121::bf16x2_lo_f32(rv.y),
            fmaf(r3, xsc * ws0.w, sparkles::sm121::bf16x2_hi_f32(bv.y)) + sparkles::sm121::bf16x2_hi_f32(rv.y));
        const __nv_bfloat162 o2 = __floats2bfloat162_rn(
            fmaf(r4, xsc * ws1.x, sparkles::sm121::bf16x2_lo_f32(bv.z)) + sparkles::sm121::bf16x2_lo_f32(rv.z),
            fmaf(r5, xsc * ws1.y, sparkles::sm121::bf16x2_hi_f32(bv.z)) + sparkles::sm121::bf16x2_hi_f32(rv.z));
        const __nv_bfloat162 o3 = __floats2bfloat162_rn(
            fmaf(r6, xsc * ws1.z, sparkles::sm121::bf16x2_lo_f32(bv.w)) + sparkles::sm121::bf16x2_lo_f32(rv.w),
            fmaf(r7, xsc * ws1.w, sparkles::sm121::bf16x2_hi_f32(bv.w)) + sparkles::sm121::bf16x2_hi_f32(rv.w));
        *x_ptr = make_uint4(
            *reinterpret_cast<const uint32_t*>(&o0),
            *reinterpret_cast<const uint32_t*>(&o1),
            *reinterpret_cast<const uint32_t*>(&o2),
            *reinterpret_cast<const uint32_t*>(&o3));
    } else {
        const size_t total = static_cast<size_t>(N) * cols;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        const uint32_t p = static_cast<uint32_t>(idx / cols);
        const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(p) * cols);
        const float raw = RAW_IS_BF16
            ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(raw_out)[idx])
            : reinterpret_cast<const float*>(raw_out)[idx];
        const float val = fmaf(raw, x_scale[p] * w_scale[c], __bfloat162float(bias[c])) + __bfloat162float(x_res[idx]);
        x_res[idx] = __float2bfloat16_rn(val);
    }
}

/* Vectorized Merger FC1 FP8 epilogue: exact erf GELU(raw * x_scale * w_scale + bias) -> BF16. */
template <bool RAW_IS_BF16>
__global__ void q4vis_fp8_epilogue_bias_gelu_erf_bf16_kernel(
    const float* __restrict__ raw_f32,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t N,
    uint32_t cols)
{
    auto gelu_e = [](float v) -> float {
        return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    };

    if ((cols & 7u) == 0u) {
        const uint32_t nvec = cols >> 3;
        const size_t total_vec = static_cast<size_t>(N) * nvec;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total_vec) return;

        const uint32_t p = static_cast<uint32_t>(idx / nvec);
        const uint32_t v = static_cast<uint32_t>(idx - static_cast<size_t>(p) * nvec);
        const uint32_t c_base = v << 3;
        const float xsc  = x_scale[p];
        const float4 ws0 = *reinterpret_cast<const float4*>(w_scale + c_base);
        const float4 ws1 = *reinterpret_cast<const float4*>(w_scale + c_base + 4u);
        const uint4  bv  = *reinterpret_cast<const uint4*>(bias + c_base);
        uint4* dst_ptr   = reinterpret_cast<uint4*>(out_bf16) + idx;

        float r0, r1, r2, r3, r4, r5, r6, r7;
        if constexpr (RAW_IS_BF16) {
            const uint4 raw_u = *dst_ptr;
            r0 = sparkles::sm121::bf16x2_lo_f32(raw_u.x);
            r1 = sparkles::sm121::bf16x2_hi_f32(raw_u.x);
            r2 = sparkles::sm121::bf16x2_lo_f32(raw_u.y);
            r3 = sparkles::sm121::bf16x2_hi_f32(raw_u.y);
            r4 = sparkles::sm121::bf16x2_lo_f32(raw_u.z);
            r5 = sparkles::sm121::bf16x2_hi_f32(raw_u.z);
            r6 = sparkles::sm121::bf16x2_lo_f32(raw_u.w);
            r7 = sparkles::sm121::bf16x2_hi_f32(raw_u.w);
        } else {
            const float* raw_p = raw_f32 + idx * 8u;
            const float4 rf0 = *reinterpret_cast<const float4*>(raw_p);
            const float4 rf1 = *reinterpret_cast<const float4*>(raw_p + 4u);
            r0 = rf0.x; r1 = rf0.y; r2 = rf0.z; r3 = rf0.w;
            r4 = rf1.x; r5 = rf1.y; r6 = rf1.z; r7 = rf1.w;
        }

        const __nv_bfloat162 o0 = __floats2bfloat162_rn(
            gelu_e(fmaf(r0, xsc * ws0.x, sparkles::sm121::bf16x2_lo_f32(bv.x))),
            gelu_e(fmaf(r1, xsc * ws0.y, sparkles::sm121::bf16x2_hi_f32(bv.x))));
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(
            gelu_e(fmaf(r2, xsc * ws0.z, sparkles::sm121::bf16x2_lo_f32(bv.y))),
            gelu_e(fmaf(r3, xsc * ws0.w, sparkles::sm121::bf16x2_hi_f32(bv.y))));
        const __nv_bfloat162 o2 = __floats2bfloat162_rn(
            gelu_e(fmaf(r4, xsc * ws1.x, sparkles::sm121::bf16x2_lo_f32(bv.z))),
            gelu_e(fmaf(r5, xsc * ws1.y, sparkles::sm121::bf16x2_hi_f32(bv.z))));
        const __nv_bfloat162 o3 = __floats2bfloat162_rn(
            gelu_e(fmaf(r6, xsc * ws1.z, sparkles::sm121::bf16x2_lo_f32(bv.w))),
            gelu_e(fmaf(r7, xsc * ws1.w, sparkles::sm121::bf16x2_hi_f32(bv.w))));
        *dst_ptr = make_uint4(
            *reinterpret_cast<const uint32_t*>(&o0),
            *reinterpret_cast<const uint32_t*>(&o1),
            *reinterpret_cast<const uint32_t*>(&o2),
            *reinterpret_cast<const uint32_t*>(&o3));
    } else {
        const size_t total = static_cast<size_t>(N) * cols;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        const uint32_t p = static_cast<uint32_t>(idx / cols);
        const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(p) * cols);
        const float raw = RAW_IS_BF16 ? __bfloat162float(out_bf16[idx]) : raw_f32[idx];
        out_bf16[idx] = __float2bfloat16_rn(gelu_e(fmaf(raw, x_scale[p] * w_scale[c], __bfloat162float(bias[c]))));
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Host Helpers: cuBLASLt Fused GEMM, Scratch Allocation, CUDA Graph Cache
 * ============================================================================ */

static constexpr uint32_t Q4VIS_LT_OP_BIAS      = 0u; /* EPILOGUE_BIAS, beta=0 */
static constexpr uint32_t Q4VIS_LT_OP_GELU_BIAS = 1u; /* EPILOGUE_GELU_BIAS, beta=0 */
static constexpr uint32_t Q4VIS_LT_OP_BIAS_RES  = 2u; /* EPILOGUE_BIAS, beta=1 (C=D) */
static constexpr uint32_t Q4VIS_LT_OP_FP8_RAW   = 3u; /* FP8 E4M3 TN raw matmul, beta=0 */

static constexpr size_t Q4VIS_LT_WORKSPACE_BYTES = 8u * 1024u * 1024u;

static void qwen4_vision_clear_graphs(Qwen4VisionEncoder* enc) {
    if (!enc) return;
    for (auto& g : enc->graph_cache) {
        if (g.exec) {
            cudaGraphExecDestroy(g.exec);
            g.exec = nullptr;
        }
    }
    enc->graph_cache.clear();
}

static bool query_lt_algo(
    Qwen4VisionEncoder* enc,
    uint32_t op_kind,
    uint32_t M_out,
    uint32_t N_rows,
    uint32_t K_in,
    const __nv_bfloat16* sample_bias,
    Q4VisLtAlgoEntry* out_entry,
    std::string* err)
{
    Q4VisLtAlgoKey key{op_kind, M_out, N_rows, K_in};
    auto it = enc->lt_algo_cache.find(key);
    if (it != enc->lt_algo_cache.end()) {
        *out_entry = it->second;
        return true;
    }

    auto try_epilogue = [&](cublasLtEpilogue_t ep, cublasLtMatmulAlgo_t* out_algo) -> bool {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;

        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        cublasOperation_t opA = CUBLAS_OP_T;
        cublasOperation_t opB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
        if (ep != CUBLASLT_EPILOGUE_DEFAULT) {
            cudaDataType_t bias_dt = CUDA_R_16BF;
            const void* bias_ptr = sample_bias;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt, sizeof(bias_dt));
        }

        cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, K_in,  M_out,  K_in);
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, K_in,  N_rows, K_in);
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, M_out, N_rows, M_out);
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, M_out, N_rows, M_out);

        cublasLtMatmulPreferenceCreate(&pref);
        size_t max_ws = enc->lt_workspace_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        cublasLtMatmulHeuristicResult_t heur[8];
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            enc->cublas_lt, desc, layA, layB, layC, layD, pref, 8, heur, &returned);

        bool found = false;
        if (st == CUBLAS_STATUS_SUCCESS) {
            for (int i = 0; i < returned; ++i) {
                if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= max_ws) {
                    *out_algo = heur[i].algo;
                    found = true;
                    break;
                }
            }
        }

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(layA);
        cublasLtMatrixLayoutDestroy(layB);
        cublasLtMatrixLayoutDestroy(layC);
        cublasLtMatrixLayoutDestroy(layD);
        cublasLtMatmulDescDestroy(desc);
        return found;
    };

    Q4VisLtAlgoEntry entry{};
    if (op_kind == Q4VIS_LT_OP_GELU_BIAS) {
        if (try_epilogue(CUBLASLT_EPILOGUE_GELU_BIAS, &entry.algo)) {
            entry.has_algo   = true;
            entry.gelu_fused = true;
            entry.bias_fused = true;
        } else if (try_epilogue(CUBLASLT_EPILOGUE_BIAS, &entry.algo)) {
            entry.has_algo   = true;
            entry.gelu_fused = false;
            entry.bias_fused = true;
        } else if (try_epilogue(CUBLASLT_EPILOGUE_DEFAULT, &entry.algo)) {
            entry.has_algo   = true;
            entry.gelu_fused = false;
            entry.bias_fused = false;
        }
    } else {
        if (try_epilogue(CUBLASLT_EPILOGUE_BIAS, &entry.algo)) {
            entry.has_algo   = true;
            entry.gelu_fused = false;
            entry.bias_fused = true;
        } else if (try_epilogue(CUBLASLT_EPILOGUE_DEFAULT, &entry.algo)) {
            entry.has_algo   = true;
            entry.gelu_fused = false;
            entry.bias_fused = false;
        }
    }

    if (!entry.has_algo) {
        set_err(err, "qwen4_vision: cublasLtMatmulAlgoGetHeuristic returned no algorithm for (" +
                     std::to_string(M_out) + "," + std::to_string(N_rows) + "," + std::to_string(K_in) + ")");
        return false;
    }

    enc->lt_algo_cache[key] = entry;
    *out_entry = entry;
    return true;
}

static bool ensure_fp8_raw_f32(Qwen4VisionEncoder* enc, std::string* err) {
    const Qwen4VisionConfig& c = enc->cfg;
    const size_t cap_rows      = align_up_sz(enc->scratch_cap_patches, 16u);
    const size_t cap_img       = (enc->scratch_cap_patches + c.merge_area() - 1u) / c.merge_area();
    const size_t cap_img_rows  = align_up_sz(cap_img, 16u);
    const size_t need_elems    = std::max<size_t>(
        cap_rows * std::max<size_t>(c.patch_dim(), std::max<size_t>(3u * c.hidden_size, c.intermediate)),
        cap_img_rows * c.merged_dim());
    const size_t need_bytes    = need_elems * sizeof(float);
    if (enc->d_fp8_raw_f32 && enc->fp8_raw_f32_bytes >= need_bytes) return true;
    if (enc->d_fp8_raw_f32) {
        cudaFree(enc->d_fp8_raw_f32);
        enc->d_fp8_raw_f32 = nullptr;
        enc->fp8_raw_f32_bytes = 0u;
    }
    if (cudaMalloc(&enc->d_fp8_raw_f32, need_bytes) != cudaSuccess) {
        set_err(err, "qwen4_vision: cudaMalloc d_fp8_raw_f32 failed (" + std::to_string(need_bytes) + " bytes)");
        return false;
    }
    enc->fp8_raw_f32_bytes = need_bytes;
    return true;
}

static bool query_lt_fp8_algo(
    Qwen4VisionEncoder* enc,
    uint32_t M_out,
    uint32_t N_pad,
    uint32_t K_in,
    Q4VisLtAlgoEntry* out_entry,
    std::string* err)
{
    Q4VisLtAlgoKey key{Q4VIS_LT_OP_FP8_RAW, M_out, N_pad, K_in};
    auto it = enc->lt_algo_cache.find(key);
    if (it != enc->lt_algo_cache.end()) {
        *out_entry = it->second;
        return true;
    }

    Q4VisLtAlgoEntry entry{};
    const cudaDataType_t try_types[2] = {CUDA_R_16BF, CUDA_R_32F};
    for (int ti = 0; ti < 2 && !entry.has_algo; ++ti) {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;

        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            continue;
        }
        cublasOperation_t opA = CUBLAS_OP_T;
        cublasOperation_t opB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        const void* pScale = enc->d_lt_one_f32;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pScale, sizeof(pScale));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pScale, sizeof(pScale));

        cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, K_in,  M_out, K_in);
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, K_in,  N_pad, K_in);
        cublasLtMatrixLayoutCreate(&layC, try_types[ti],  M_out, N_pad, M_out);
        cublasLtMatrixLayoutCreate(&layD, try_types[ti],  M_out, N_pad, M_out);

        cublasLtMatmulPreferenceCreate(&pref);
        size_t max_ws = enc->lt_workspace_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        cublasLtMatmulHeuristicResult_t heur[8];
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            enc->cublas_lt, desc, layA, layB, layC, layD, pref, 8, heur, &returned);
        if (st == CUBLAS_STATUS_SUCCESS) {
            for (int i = 0; i < returned; ++i) {
                if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= max_ws) {
                    entry.algo        = heur[i].algo;
                    entry.has_algo    = true;
                    entry.gelu_fused  = false;
                    entry.bias_fused  = false;
                    entry.out_is_bf16 = (try_types[ti] == CUDA_R_16BF);
                    break;
                }
            }
        }

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(layA);
        cublasLtMatrixLayoutDestroy(layB);
        cublasLtMatrixLayoutDestroy(layC);
        cublasLtMatrixLayoutDestroy(layD);
        cublasLtMatmulDescDestroy(desc);
    }

    if (!entry.has_algo) {
        set_err(err, "qwen4_vision: cublasLtMatmulAlgoGetHeuristic (FP8) returned no algorithm for (" +
                     std::to_string(M_out) + "," + std::to_string(N_pad) + "," + std::to_string(K_in) + ")");
        return false;
    }

    enc->lt_algo_cache[key] = entry;
    *out_entry = entry;
    return true;
}

static bool warm_lt_algos(Qwen4VisionEncoder* enc, uint32_t N, uint32_t N_img, std::string* err) {
    const Qwen4VisionConfig& c = enc->cfg;
    const uint32_t D          = c.hidden_size;
    const uint32_t M          = c.intermediate;
    const uint32_t P_dim      = c.patch_dim();
    const uint32_t merged_dim = c.merged_dim();
    const uint32_t D_out      = c.out_hidden_size;

    Q4VisLtAlgoEntry tmp{};
    if (!query_lt_algo(enc, Q4VIS_LT_OP_BIAS, D,     N,     P_dim,      enc->d_patch_embed_b, &tmp, err)) return false;
    if (!query_lt_algo(enc, Q4VIS_LT_OP_BIAS, D_out, N_img, merged_dim, enc->d_merger_fc2_b,  &tmp, err)) return false;

    if (enc->use_fp8) {
        const uint32_t N_pad     = static_cast<uint32_t>(align_up_sz(N, 16u));
        const uint32_t N_img_pad = static_cast<uint32_t>(align_up_sz(N_img, 16u));
        bool need_f32_raw = false;
        auto warm_fp8 = [&](uint32_t m_out, uint32_t n_rows, uint32_t k_in) -> bool {
            if (!query_lt_fp8_algo(enc, m_out, n_rows, k_in, &tmp, err)) return false;
            if (!tmp.out_is_bf16) need_f32_raw = true;
            return true;
        };
        if (!warm_fp8(3u * D,     N_pad,     D))          return false;
        if (!warm_fp8(D,          N_pad,     D))          return false;
        if (!warm_fp8(M,          N_pad,     D))          return false;
        if (!warm_fp8(D,          N_pad,     M))          return false;
        if (!warm_fp8(merged_dim, N_img_pad, merged_dim)) return false;
        if (need_f32_raw && !ensure_fp8_raw_f32(enc, err)) return false;
        return true;
    }

    if (!query_lt_algo(enc, Q4VIS_LT_OP_BIAS,      3u * D,     N,     D,          enc->blocks[0].qkv_b,     &tmp, err)) return false;
    if (!query_lt_algo(enc, Q4VIS_LT_OP_BIAS_RES,  D,          N,     D,          enc->blocks[0].proj_b,    &tmp, err)) return false;
    if (!query_lt_algo(enc, Q4VIS_LT_OP_GELU_BIAS, M,          N,     D,          enc->blocks[0].mlp_fc1_b, &tmp, err)) return false;
    if (!query_lt_algo(enc, Q4VIS_LT_OP_BIAS_RES,  D,          N,     M,          enc->blocks[0].mlp_fc2_b, &tmp, err)) return false;
    if (!query_lt_algo(enc, Q4VIS_LT_OP_BIAS,      merged_dim, N_img, merged_dim, enc->d_merger_fc1_b,      &tmp, err)) return false;
    return true;
}

static bool run_fp8_lt_gemm_raw(
    Qwen4VisionEncoder* enc,
    const uint8_t* d_x_fp8,  /* [N_pad, K_in] row-major FP8 E4M3 */
    const uint8_t* d_w_fp8,  /* [M_out, K_in] row-major FP8 E4M3 */
    uint32_t N_pad,
    uint32_t M_out,
    uint32_t K_in,
    void** out_raw_ptr,
    bool* out_is_bf16,
    cudaStream_t stream,
    std::string* err)
{
    Q4VisLtAlgoEntry entry{};
    if (!query_lt_fp8_algo(enc, M_out, N_pad, K_in, &entry, err)) {
        return false;
    }
    if (!entry.out_is_bf16 && !ensure_fp8_raw_f32(enc, err)) {
        return false;
    }

    const cudaDataType_t out_type = entry.out_is_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    void* dst_raw = entry.out_is_bf16 ? static_cast<void*>(enc->d_work_bf16)
                                      : static_cast<void*>(enc->d_fp8_raw_f32);

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        set_err(err, "qwen4_vision: cublasLtMatmulDescCreate (FP8) failed");
        return false;
    }
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    const void* pScale = enc->d_lt_one_f32;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pScale, sizeof(pScale));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pScale, sizeof(pScale));

    cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, K_in,  M_out, K_in);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, K_in,  N_pad, K_in);
    cublasLtMatrixLayoutCreate(&layC, out_type,       M_out, N_pad, M_out);
    cublasLtMatrixLayoutCreate(&layD, out_type,       M_out, N_pad, M_out);

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        enc->cublas_lt,
        desc,
        &alpha,
        d_w_fp8, layA,
        d_x_fp8, layB,
        &beta,
        dst_raw, layC,
        dst_raw, layD,
        &entry.algo,
        enc->d_lt_workspace,
        enc->lt_workspace_bytes,
        stream);

    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatrixLayoutDestroy(layD);
    cublasLtMatmulDescDestroy(desc);

    if (st != CUBLAS_STATUS_SUCCESS) {
        set_err(err, "qwen4_vision: cublasLtMatmul (FP8) failed with status " + std::to_string(static_cast<int>(st)));
        return false;
    }
    *out_raw_ptr = dst_raw;
    *out_is_bf16 = entry.out_is_bf16;
    return true;
}

static bool run_bf16_lt_gemm(
    Qwen4VisionEncoder* enc,
    uint32_t op_kind,
    const __nv_bfloat16* d_x,     /* [N_rows, K_in] row-major */
    const __nv_bfloat16* d_w,     /* [M_out, K_in] row-major */
    const __nv_bfloat16* d_bias,  /* [M_out] BF16 */
    __nv_bfloat16* d_y,           /* [N_rows, M_out] row-major BF16 (also C when beta=1) */
    uint32_t N_rows,
    uint32_t M_out,
    uint32_t K_in,
    cudaStream_t stream,
    std::string* err)
{
    Q4VisLtAlgoEntry entry{};
    if (!query_lt_algo(enc, op_kind, M_out, N_rows, K_in, d_bias, &entry, err)) {
        return false;
    }

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        set_err(err, "qwen4_vision: cublasLtMatmulDescCreate failed");
        return false;
    }

    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_DEFAULT;
    if (entry.gelu_fused) {
        ep = CUBLASLT_EPILOGUE_GELU_BIAS;
    } else if (entry.bias_fused) {
        ep = CUBLASLT_EPILOGUE_BIAS;
    }
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
    if (ep != CUBLASLT_EPILOGUE_DEFAULT) {
        cudaDataType_t bias_dt = CUDA_R_16BF;
        const void* bias_ptr = d_bias;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt, sizeof(bias_dt));
    }

    cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, K_in,  M_out,  K_in);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, K_in,  N_rows, K_in);
    cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, M_out, N_rows, M_out);
    cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, M_out, N_rows, M_out);

    const float alpha = 1.0f;
    const float beta  = (op_kind == Q4VIS_LT_OP_BIAS_RES) ? 1.0f : 0.0f;

    cublasStatus_t st = cublasLtMatmul(
        enc->cublas_lt,
        desc,
        &alpha,
        d_w, layA,
        d_x, layB,
        &beta,
        d_y, layC,
        d_y, layD,
        &entry.algo,
        enc->d_lt_workspace,
        enc->lt_workspace_bytes,
        stream);

    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatrixLayoutDestroy(layD);
    cublasLtMatmulDescDestroy(desc);

    if (st != CUBLAS_STATUS_SUCCESS) {
        set_err(err, "qwen4_vision: cublasLtMatmul failed with status " + std::to_string(static_cast<int>(st)));
        return false;
    }

    /* Fallbacks if heuristic did not fuse bias or GELU */
    if (!entry.bias_fused) {
        const size_t total = static_cast<size_t>(N_rows) * M_out;
        const uint32_t threads = 256u;
        const uint32_t blocks  = static_cast<uint32_t>((total + threads - 1u) / threads);
        q4vis_bias_bf16_inplace_kernel<<<blocks, threads, 0, stream>>>(d_y, d_bias, N_rows, M_out);
    }
    if (op_kind == Q4VIS_LT_OP_GELU_BIAS && !entry.gelu_fused) {
        const size_t total = static_cast<size_t>(N_rows) * M_out;
        const size_t n8    = (total + 7u) >> 3;
        const uint32_t threads = 256u;
        const uint32_t blocks  = static_cast<uint32_t>(std::max<size_t>(1u, (n8 + threads - 1u) / threads));
        q4vis_gelu_tanh_inplace_bf16_kernel<<<blocks, threads, 0, stream>>>(d_y, total);
    }
    return true;
}

static bool ensure_scratch(Qwen4VisionEncoder* enc, uint32_t N, std::string* err) {
    if (N <= enc->scratch_cap_patches) return true;
    if (N > Q4VIS_MAX_PATCHES) {
        set_err(err, "qwen4_vision: N_patches exceeds Q4VIS_MAX_PATCHES (" + std::to_string(Q4VIS_MAX_PATCHES) + ")");
        return false;
    }

    qwen4_vision_release_scratch(enc);

    const Qwen4VisionConfig& c = enc->cfg;
    const uint32_t cap = N;
    const uint32_t cap_img = (cap + c.merge_area() - 1u) / c.merge_area();
    const uint32_t D = c.hidden_size;
    const uint32_t M = c.intermediate;
    const uint32_t P_dim = c.patch_dim();
    const uint32_t merged_dim = c.merged_dim();
    const uint32_t D_out = c.out_hidden_size;
    const uint32_t half_hd = c.head_dim() >> 1;

    /* Zero FP32 GEMM output buffer! d_work_bf16 holds BF16 patches / QKV-out / MLP-FC1 / Merger-FC1. */
    const size_t cap_rows     = enc->use_fp8 ? align_up_sz(cap, 16u) : static_cast<size_t>(cap);
    const size_t cap_img_rows = enc->use_fp8 ? align_up_sz(cap_img, 16u) : static_cast<size_t>(cap_img);
    const size_t work_bf16_elems = std::max<size_t>(
        cap_rows * std::max<size_t>(P_dim, std::max<size_t>(3u * D, M)),
        cap_img_rows * merged_dim);
    /* d_x_bf16 also serves as the fixed graph output buffer for Step 5c [N_img, D_out]. */
    const size_t x_elems = std::max<size_t>(
        static_cast<size_t>(cap) * D,
        static_cast<size_t>(cap_img) * D_out);
    const size_t norm_elems = static_cast<size_t>(cap) * D;
    /* d_qkv_bf16 also stages host FP32 patches prior to Step 1 (free before Step 4c). */
    const size_t qkv_bytes = std::max<size_t>(
        static_cast<size_t>(cap) * 3u * D * sizeof(__nv_bfloat16),
        static_cast<size_t>(cap) * P_dim * sizeof(float));
    const size_t rope_elems = static_cast<size_t>(cap) * half_hd;

    auto alloc = [&](auto** ptr, size_t nbytes) -> bool {
        if (cudaMalloc(ptr, nbytes) != cudaSuccess) {
            qwen4_vision_release_scratch(enc);
            set_err(err, "qwen4_vision: cudaMalloc scratch failed (" + std::to_string(nbytes) + " bytes)");
            return false;
        }
        return true;
    };

    if (!alloc(&enc->d_work_bf16,    work_bf16_elems * sizeof(__nv_bfloat16))) return false;
    if (!alloc(&enc->d_x_bf16,       x_elems * sizeof(__nv_bfloat16))) return false;
    if (!alloc(&enc->d_norm_bf16,    norm_elems * sizeof(__nv_bfloat16))) return false;
    if (!alloc(&enc->d_qkv_bf16,     qkv_bytes)) return false;
    if (!alloc(&enc->d_rope_cos_f32, rope_elems * sizeof(float))) return false;
    if (!alloc(&enc->d_rope_sin_f32, rope_elems * sizeof(float))) return false;
    if (!alloc(&enc->d_lt_workspace, Q4VIS_LT_WORKSPACE_BYTES)) return false;

    if (enc->use_fp8) {
        const size_t act_fp8_bytes = std::max<size_t>(
            cap_rows * std::max<size_t>(D, M),
            cap_img_rows * merged_dim);
        const size_t act_sc_stride = std::max<size_t>(cap_rows, cap_img_rows);
        if (!alloc(&enc->d_act_fp8,    act_fp8_bytes)) return false;
        if (!alloc(&enc->d_act_sc_f32, 2u * act_sc_stride * sizeof(float))) return false;
        enc->act_sc_stride = act_sc_stride;
    }

    enc->lt_workspace_bytes  = Q4VIS_LT_WORKSPACE_BYTES;
    enc->scratch_cap_patches = cap;
    return true;
}

static bool capture_bf16_stage_to_f32(
    const __nv_bfloat16* d_src,
    size_t count,
    cudaStream_t stream,
    std::vector<float>& dst_f32)
{
    std::vector<uint16_t> tmp(count);
    if (cudaMemcpyAsync(tmp.data(), d_src, count * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    dst_f32.resize(count);
    for (size_t i = 0u; i < count; ++i) {
        dst_f32[i] = bf16_u16_to_f32(tmp[i]);
    }
    return true;
}

/* ============================================================================
 * Q4VIS1 Binary Sidecar Loader & Lifecycle
 * ============================================================================ */

void qwen4_vision_release_scratch(Qwen4VisionEncoder* enc) {
    if (!enc) return;
    /* Invalidate cached CUDA graphs BEFORE freeing scratch pointers they captured! */
    qwen4_vision_clear_graphs(enc);
    if (enc->d_work_bf16)    { cudaFree(enc->d_work_bf16);    enc->d_work_bf16    = nullptr; }
    if (enc->d_x_bf16)       { cudaFree(enc->d_x_bf16);       enc->d_x_bf16       = nullptr; }
    if (enc->d_norm_bf16)    { cudaFree(enc->d_norm_bf16);    enc->d_norm_bf16    = nullptr; }
    if (enc->d_qkv_bf16)     { cudaFree(enc->d_qkv_bf16);     enc->d_qkv_bf16     = nullptr; }
    if (enc->d_rope_cos_f32) { cudaFree(enc->d_rope_cos_f32); enc->d_rope_cos_f32 = nullptr; }
    if (enc->d_rope_sin_f32) { cudaFree(enc->d_rope_sin_f32); enc->d_rope_sin_f32 = nullptr; }
    if (enc->d_lt_workspace) { cudaFree(enc->d_lt_workspace); enc->d_lt_workspace = nullptr; }
    if (enc->d_act_fp8)      { cudaFree(enc->d_act_fp8);      enc->d_act_fp8      = nullptr; }
    if (enc->d_act_sc_f32)   { cudaFree(enc->d_act_sc_f32);   enc->d_act_sc_f32   = nullptr; }
    if (enc->d_fp8_raw_f32)  { cudaFree(enc->d_fp8_raw_f32);  enc->d_fp8_raw_f32  = nullptr; }
    enc->act_sc_stride       = 0u;
    enc->fp8_raw_f32_bytes   = 0u;
    enc->lt_workspace_bytes  = 0u;
    enc->scratch_cap_patches = 0u;
}

void qwen4_vision_free(Qwen4VisionEncoder* enc) {
    if (!enc) return;
    enc->cache.clear();
    qwen4_vision_release_scratch(enc);
    if (enc->graph_cap_stream) {
        cudaStreamDestroy(enc->graph_cap_stream);
        enc->graph_cap_stream = nullptr;
    }
    enc->lt_algo_cache.clear();
    if (enc->d_weight_slab) {
        cudaFree(enc->d_weight_slab);
        enc->d_weight_slab = nullptr;
    }
    enc->weight_slab_bytes  = 0u;
    enc->d_patch_embed_w    = nullptr;
    enc->d_patch_embed_b    = nullptr;
    enc->d_pos_embed_w      = nullptr;
    enc->blocks.clear();
    enc->d_merger_norm_w    = nullptr;
    enc->d_merger_norm_b    = nullptr;
    enc->d_merger_fc1_w     = nullptr;
    enc->d_merger_fc1_w_fp8 = nullptr;
    enc->d_merger_fc1_w_sc  = nullptr;
    enc->d_merger_fc1_b     = nullptr;
    enc->d_merger_fc2_w     = nullptr;
    enc->d_merger_fc2_b     = nullptr;
    enc->d_lt_one_f32       = nullptr;

    if (enc->owns_cublas && enc->cublas) {
        cublasDestroy(enc->cublas);
    }
    enc->cublas      = nullptr;
    enc->owns_cublas = false;

    if (enc->owns_cublas_lt && enc->cublas_lt) {
        cublasLtDestroy(enc->cublas_lt);
    }
    enc->cublas_lt      = nullptr;
    enc->owns_cublas_lt = false;
    enc->loaded         = false;
    enc->use_fp8        = false;
}

static void launch_bf16_to_fp8_pertoken(
    const __nv_bfloat16* src,
    uint8_t* dst_fp8,
    float* dst_scale,
    uint32_t N,
    uint32_t N_pad,
    uint32_t cols,
    cudaStream_t stream)
{
    if ((cols & 7u) == 0u && cols <= 2048u) {
        q4vis_bf16_to_fp8_pertoken_vec_kernel<128u><<<N_pad, 128u, 0, stream>>>(
            src, dst_fp8, dst_scale, N, N_pad, cols);
    } else if ((cols & 7u) == 0u && cols <= 8192u) {
        q4vis_bf16_to_fp8_pertoken_vec_kernel<512u><<<N_pad, 512u, 0, stream>>>(
            src, dst_fp8, dst_scale, N, N_pad, cols);
    } else {
        q4vis_bf16_to_fp8_pertoken_generic_kernel<<<N_pad, 256u, 0, stream>>>(
            src, dst_fp8, dst_scale, N, N_pad, cols);
    }
}

bool qwen4_vision_load(
    Qwen4VisionEncoder* enc,
    const char* q4vis_path,
    cublasHandle_t shared_cublas,
    std::string* err,
    cublasLtHandle_t shared_cublas_lt,
    bool use_fp8)
{
    if (!enc || !q4vis_path) {
        set_err(err, "qwen4_vision_load: null encoder or path");
        return false;
    }
    qwen4_vision_free(enc);

    int fd = open(q4vis_path, O_RDONLY);
    if (fd < 0) {
        set_err(err, std::string("qwen4_vision_load: failed to open ") + q4vis_path);
        return false;
    }

    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Q4VisHeader))) {
        close(fd);
        set_err(err, "qwen4_vision_load: invalid or truncated file");
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);

    Q4VisHeader hdr{};
    if (!pread_exact(fd, &hdr, sizeof(hdr), 0u)) {
        close(fd);
        set_err(err, "qwen4_vision_load: failed to read Q4VisHeader");
        return false;
    }
    if (std::memcmp(hdr.magic, Q4VIS_MAGIC, 8u) != 0) {
        close(fd);
        set_err(err, "qwen4_vision_load: bad magic (expected Q4VIS1)");
        return false;
    }
    if (hdr.version != Q4VIS_VERSION) {
        close(fd);
        set_err(err, "qwen4_vision_load: unsupported version " + std::to_string(hdr.version));
        return false;
    }
    if (hdr.total_file_bytes != file_size) {
        close(fd);
        set_err(err, "qwen4_vision_load: total_file_bytes mismatch");
        return false;
    }
    if (hdr.flags != 0u || hdr.reserved0 != 0u || hdr.reserved1 != 0u) {
        close(fd);
        set_err(err, "qwen4_vision_load: unexpected non-zero flags or reserved fields");
        return false;
    }

    if (hdr.depth == 0u || hdr.hidden_size == 0u || hdr.intermediate == 0u ||
        hdr.num_heads == 0u || hdr.patch_size == 0u || hdr.temporal_patch == 0u ||
        hdr.spatial_merge == 0u || hdr.in_channels == 0u || hdr.num_pos_embed == 0u ||
        hdr.out_hidden_size == 0u) {
        close(fd);
        set_err(err, "qwen4_vision_load: invalid zero dimension in header");
        return false;
    }
    if ((hdr.hidden_size % hdr.num_heads) != 0u) {
        close(fd);
        set_err(err, "qwen4_vision_load: hidden_size not divisible by num_heads");
        return false;
    }
    const uint32_t head_dim = hdr.hidden_size / hdr.num_heads;
    if ((head_dim % 4u) != 0u || head_dim > 128u) {
        close(fd);
        set_err(err, "qwen4_vision_load: unsupported head_dim " + std::to_string(head_dim));
        return false;
    }
    const uint32_t pos_side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(hdr.num_pos_embed))));
    if (pos_side == 0u || pos_side * pos_side != hdr.num_pos_embed) {
        close(fd);
        set_err(err, "qwen4_vision_load: num_pos_embed is not a perfect square");
        return false;
    }

    const uint64_t table_bytes = static_cast<uint64_t>(hdr.num_tensors) * sizeof(Q4VisTensorEntry);
    if (sizeof(Q4VisHeader) + table_bytes > file_size) {
        close(fd);
        set_err(err, "qwen4_vision_load: tensor table exceeds file size");
        return false;
    }

    std::vector<Q4VisTensorEntry> entries(hdr.num_tensors);
    if (!pread_exact(fd, entries.data(), static_cast<size_t>(table_bytes), sizeof(Q4VisHeader))) {
        close(fd);
        set_err(err, "qwen4_vision_load: failed to read tensor table");
        return false;
    }

    std::unordered_map<std::string, const Q4VisTensorEntry*> by_name;
    by_name.reserve(hdr.num_tensors * 2u);
    for (uint32_t i = 0u; i < hdr.num_tensors; ++i) {
        const Q4VisTensorEntry& e = entries[i];
        if (e.reserved != 0u) {
            close(fd);
            set_err(err, "qwen4_vision_load: non-zero reserved field in tensor entry");
            return false;
        }
        size_t name_len = 0u;
        while (name_len < sizeof(e.name) && e.name[name_len] != '\0') ++name_len;
        if (name_len == 0u || name_len == sizeof(e.name)) {
            close(fd);
            set_err(err, "qwen4_vision_load: invalid tensor name in entry " + std::to_string(i));
            return false;
        }
        std::string name(e.name, name_len);
        if (by_name.count(name)) {
            close(fd);
            set_err(err, "qwen4_vision_load: duplicate tensor name " + name);
            return false;
        }
        if (e.dtype != Q4VIS_DTYPE_BF16 && e.dtype != Q4VIS_DTYPE_FP32) {
            close(fd);
            set_err(err, "qwen4_vision_load: unsupported dtype for " + name);
            return false;
        }
        const uint64_t bpe = (e.dtype == Q4VIS_DTYPE_BF16) ? 2ull : 4ull;
        if (e.ndim < 1u || e.ndim > 4u) {
            close(fd);
            set_err(err, "qwen4_vision_load: invalid ndim for " + name);
            return false;
        }
        uint64_t nelem = 1ull;
        for (uint32_t d = 0u; d < e.ndim; ++d) nelem *= static_cast<uint64_t>(e.dims[d]);
        if (nelem * bpe != e.data_bytes) {
            close(fd);
            set_err(err, "qwen4_vision_load: data_bytes mismatch for " + name);
            return false;
        }
        if ((e.data_offset % Q4VIS_ALIGN) != 0ull || e.data_offset + e.data_bytes > file_size) {
            close(fd);
            set_err(err, "qwen4_vision_load: misaligned or out-of-bounds offset for " + name);
            return false;
        }
        by_name[name] = &e;
    }

    Qwen4VisionConfig cfg{};
    cfg.depth           = hdr.depth;
    cfg.hidden_size     = hdr.hidden_size;
    cfg.intermediate    = hdr.intermediate;
    cfg.num_heads       = hdr.num_heads;
    cfg.patch_size      = hdr.patch_size;
    cfg.temporal_patch  = hdr.temporal_patch;
    cfg.spatial_merge   = hdr.spatial_merge;
    cfg.in_channels     = hdr.in_channels;
    cfg.num_pos_embed   = hdr.num_pos_embed;
    cfg.out_hidden_size = hdr.out_hidden_size;
    cfg.pos_side        = pos_side;

    const uint32_t D          = cfg.hidden_size;
    const uint32_t M          = cfg.intermediate;
    const uint32_t P_dim      = cfg.patch_dim();
    const uint32_t merged_dim = cfg.merged_dim();
    const uint32_t D_out      = cfg.out_hidden_size;

    if (use_fp8 && ((D % 16u) != 0u || (M % 16u) != 0u || (merged_dim % 16u) != 0u)) {
        close(fd);
        set_err(err, "qwen4_vision_load: --vision-fp8 requires hidden_size, intermediate, and merged_dim divisible by 16");
        return false;
    }

    struct TensorSpec {
        std::string             name;
        uint32_t                exp_ndim;
        uint32_t                exp_d0;
        uint32_t                exp_d1;
        bool                    store_as_f32;   /* true = FP32 1D vector */
        bool                    quant_to_fp8;   /* true = per-row FP8 E4M3 + FP32 row scales */
        const Q4VisTensorEntry* entry;
        size_t                  slab_offset;
        size_t                  gpu_bytes;
        size_t                  scale_slab_offset;
        size_t                  scale_bytes;
    };

    std::vector<TensorSpec> plan;
    plan.reserve(3u + cfg.depth * 12u + 6u);

    auto add_2d = [&](const std::string& name, uint32_t r, uint32_t c, bool fp8_quant = false) {
        if (fp8_quant) {
            plan.push_back(TensorSpec{
                name, 2u, r, c, false, true, nullptr,
                0u, static_cast<size_t>(r) * c * sizeof(uint8_t),
                0u, static_cast<size_t>(r) * sizeof(float)});
        } else {
            plan.push_back(TensorSpec{
                name, 2u, r, c, false, false, nullptr,
                0u, static_cast<size_t>(r) * c * sizeof(__nv_bfloat16),
                0u, 0u});
        }
    };
    auto add_1d_f32 = [&](const std::string& name, uint32_t n) {
        plan.push_back(TensorSpec{name, 1u, n, 0u, true, false, nullptr, 0u, static_cast<size_t>(n) * sizeof(float), 0u, 0u});
    };
    auto add_1d_bf16 = [&](const std::string& name, uint32_t n) {
        plan.push_back(TensorSpec{name, 1u, n, 0u, false, false, nullptr, 0u, static_cast<size_t>(n) * sizeof(__nv_bfloat16), 0u, 0u});
    };

    /* Keep patch_embed, pos_embed, merger.fc2, and all norms/biases in BF16/FP32 for maximum visual fidelity. */
    add_2d("patch_embed.proj.weight", D, P_dim, false);
    add_1d_bf16("patch_embed.proj.bias", D);
    add_2d("pos_embed.weight", cfg.num_pos_embed, D, false);

    for (uint32_t i = 0u; i < cfg.depth; ++i) {
        const std::string pfx = "blocks." + std::to_string(i) + ".";
        add_1d_f32(pfx + "norm1.weight", D);
        add_1d_f32(pfx + "norm1.bias", D);
        add_2d(pfx + "attn.qkv.weight", 3u * D, D, use_fp8);
        add_1d_bf16(pfx + "attn.qkv.bias", 3u * D);
        add_2d(pfx + "attn.proj.weight", D, D, use_fp8);
        add_1d_bf16(pfx + "attn.proj.bias", D);
        add_1d_f32(pfx + "norm2.weight", D);
        add_1d_f32(pfx + "norm2.bias", D);
        add_2d(pfx + "mlp.linear_fc1.weight", M, D, use_fp8);
        add_1d_bf16(pfx + "mlp.linear_fc1.bias", M);
        add_2d(pfx + "mlp.linear_fc2.weight", D, M, use_fp8);
        add_1d_bf16(pfx + "mlp.linear_fc2.bias", D);
    }

    add_1d_f32("merger.norm.weight", D);
    add_1d_f32("merger.norm.bias", D);
    add_2d("merger.linear_fc1.weight", merged_dim, merged_dim, use_fp8);
    add_1d_bf16("merger.linear_fc1.bias", merged_dim);
    add_2d("merger.linear_fc2.weight", D_out, merged_dim, false);
    add_1d_bf16("merger.linear_fc2.bias", D_out);

    size_t slab_bytes = 0u;
    size_t max_fp8_src_bf16_bytes = 0u;
    for (auto& spec : plan) {
        auto it = by_name.find(spec.name);
        if (it == by_name.end()) {
            close(fd);
            set_err(err, "qwen4_vision_load: missing required tensor " + spec.name);
            return false;
        }
        const Q4VisTensorEntry* e = it->second;
        if (e->ndim != spec.exp_ndim || e->dims[0] != spec.exp_d0 ||
            (spec.exp_ndim == 2u && e->dims[1] != spec.exp_d1)) {
            close(fd);
            set_err(err, "qwen4_vision_load: shape mismatch for " + spec.name);
            return false;
        }
        spec.entry = e;
        spec.slab_offset = slab_bytes;
        slab_bytes = align_up_sz(slab_bytes + spec.gpu_bytes, 256u);
        if (spec.quant_to_fp8) {
            spec.scale_slab_offset = slab_bytes;
            slab_bytes = align_up_sz(slab_bytes + spec.scale_bytes, 256u);
            const size_t bf16_bytes = static_cast<size_t>(spec.exp_d0) * spec.exp_d1 * sizeof(__nv_bfloat16);
            if (bf16_bytes > max_fp8_src_bf16_bytes) max_fp8_src_bf16_bytes = bf16_bytes;
        }
    }
    size_t lt_one_slab_offset = 0u;
    if (use_fp8) {
        lt_one_slab_offset = slab_bytes;
        slab_bytes = align_up_sz(slab_bytes + sizeof(float), 256u);
    }

    /* Verify CRC32 of EVERY tensor in the file (even if extra metadata tensors existed). */
    std::vector<uint8_t> raw_buf;
    for (uint32_t i = 0u; i < hdr.num_tensors; ++i) {
        const Q4VisTensorEntry& e = entries[i];
        raw_buf.resize(static_cast<size_t>(e.data_bytes));
        if (!pread_exact(fd, raw_buf.data(), raw_buf.size(), e.data_offset)) {
            close(fd);
            set_err(err, std::string("qwen4_vision_load: read failed for ") + e.name);
            return false;
        }
        const uint32_t actual_crc = q4vis_crc32(raw_buf.data(), raw_buf.size());
        if (actual_crc != e.crc32) {
            close(fd);
            set_err(err, std::string("qwen4_vision_load: CRC32 mismatch for ") + e.name);
            return false;
        }
    }

    /* Allocate single contiguous GPU slab (cudaMalloc, never Managed/mmap). */
    void* d_slab = nullptr;
    if (cudaMalloc(&d_slab, slab_bytes) != cudaSuccess) {
        close(fd);
        set_err(err, "qwen4_vision_load: cudaMalloc weight slab failed (" + std::to_string(slab_bytes) + " bytes)");
        return false;
    }

    /* Reusable temporary BF16 staging buffer for on-GPU FP8 quantization (freed before return). */
    __nv_bfloat16* d_tmp_bf16 = nullptr;
    if (use_fp8 && max_fp8_src_bf16_bytes > 0u) {
        if (cudaMalloc(&d_tmp_bf16, max_fp8_src_bf16_bytes) != cudaSuccess) {
            cudaFree(d_slab);
            close(fd);
            set_err(err, "qwen4_vision_load: cudaMalloc temp BF16 staging failed");
            return false;
        }
    }

    std::vector<uint8_t> stage_buf;
    for (const auto& spec : plan) {
        const Q4VisTensorEntry* e = spec.entry;
        raw_buf.resize(static_cast<size_t>(e->data_bytes));
        if (!pread_exact(fd, raw_buf.data(), raw_buf.size(), e->data_offset)) {
            if (d_tmp_bf16) cudaFree(d_tmp_bf16);
            cudaFree(d_slab);
            close(fd);
            set_err(err, "qwen4_vision_load: read failed during upload for " + spec.name);
            return false;
        }

        const void* upload_ptr = nullptr;
        size_t upload_bytes = spec.gpu_bytes;
        if (spec.store_as_f32) {
            if (e->dtype == Q4VIS_DTYPE_FP32) {
                upload_ptr = raw_buf.data();
            } else {
                const size_t n = raw_buf.size() / sizeof(uint16_t);
                stage_buf.resize(n * sizeof(float));
                const uint16_t* src16 = reinterpret_cast<const uint16_t*>(raw_buf.data());
                float* dst32 = reinterpret_cast<float*>(stage_buf.data());
                for (size_t k = 0u; k < n; ++k) dst32[k] = bf16_u16_to_f32(src16[k]);
                upload_ptr = stage_buf.data();
            }
        } else {
            if (e->dtype == Q4VIS_DTYPE_BF16) {
                upload_ptr = raw_buf.data();
            } else {
                const size_t n = raw_buf.size() / sizeof(float);
                stage_buf.resize(n * sizeof(uint16_t));
                const float* src32 = reinterpret_cast<const float*>(raw_buf.data());
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(stage_buf.data());
                for (size_t k = 0u; k < n; ++k) dst16[k] = f32_to_bf16_u16(src32[k]);
                upload_ptr = stage_buf.data();
            }
            if (spec.quant_to_fp8) {
                upload_bytes = static_cast<size_t>(spec.exp_d0) * spec.exp_d1 * sizeof(__nv_bfloat16);
            }
        }

        if (spec.quant_to_fp8) {
            if (cudaMemcpy(d_tmp_bf16, upload_ptr, upload_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(d_tmp_bf16);
                cudaFree(d_slab);
                close(fd);
                set_err(err, "qwen4_vision_load: cudaMemcpy (temp BF16) failed for " + spec.name);
                return false;
            }
            uint8_t* d_fp8_dst = static_cast<uint8_t*>(d_slab) + spec.slab_offset;
            float*   d_sc_dst  = reinterpret_cast<float*>(static_cast<uint8_t*>(d_slab) + spec.scale_slab_offset);
            launch_bf16_to_fp8_pertoken(d_tmp_bf16, d_fp8_dst, d_sc_dst, spec.exp_d0, spec.exp_d0, spec.exp_d1, nullptr);
        } else {
            uint8_t* d_dst = static_cast<uint8_t*>(d_slab) + spec.slab_offset;
            if (cudaMemcpy(d_dst, upload_ptr, upload_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d_tmp_bf16) cudaFree(d_tmp_bf16);
                cudaFree(d_slab);
                close(fd);
                set_err(err, "qwen4_vision_load: cudaMemcpy failed for " + spec.name);
                return false;
            }
        }
    }
    close(fd);

    if (use_fp8) {
        const float one_val = 1.0f;
        float* d_one_dst = reinterpret_cast<float*>(static_cast<uint8_t*>(d_slab) + lt_one_slab_offset);
        if (cudaMemcpy(d_one_dst, &one_val, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            if (d_tmp_bf16) cudaFree(d_tmp_bf16);
            cudaFree(d_slab);
            set_err(err, "qwen4_vision_load: FP8 weight quantization sync failed");
            return false;
        }
        if (d_tmp_bf16) {
            cudaFree(d_tmp_bf16);
            d_tmp_bf16 = nullptr;
        }
    }

    /* Bind cuBLASLt handle (shared with engine when provided; avoids duplicate handle overhead) */
    enc->cublas      = shared_cublas;
    enc->owns_cublas = false;
    if (shared_cublas_lt) {
        enc->cublas_lt      = shared_cublas_lt;
        enc->owns_cublas_lt = false;
    } else {
        if (cublasLtCreate(&enc->cublas_lt) != CUBLAS_STATUS_SUCCESS) {
            cudaFree(d_slab);
            set_err(err, "qwen4_vision_load: cublasLtCreate failed");
            return false;
        }
        enc->owns_cublas_lt = true;
    }

    /* Wire typed pointers into GPU slab */
    uint8_t* base = static_cast<uint8_t*>(d_slab);
    size_t idx = 0u;
    auto next_bf16 = [&]() -> const __nv_bfloat16* {
        return reinterpret_cast<const __nv_bfloat16*>(base + plan[idx++].slab_offset);
    };
    auto next_f32 = [&]() -> const float* {
        return reinterpret_cast<const float*>(base + plan[idx++].slab_offset);
    };
    auto next_weight_2d = [&](const __nv_bfloat16*& w_bf16, const uint8_t*& w_fp8, const float*& w_sc) {
        const TensorSpec& s = plan[idx++];
        if (s.quant_to_fp8) {
            w_bf16 = nullptr;
            w_fp8  = reinterpret_cast<const uint8_t*>(base + s.slab_offset);
            w_sc   = reinterpret_cast<const float*>(base + s.scale_slab_offset);
        } else {
            w_bf16 = reinterpret_cast<const __nv_bfloat16*>(base + s.slab_offset);
            w_fp8  = nullptr;
            w_sc   = nullptr;
        }
    };

    enc->cfg               = cfg;
    enc->use_fp8           = use_fp8;
    enc->d_weight_slab     = d_slab;
    enc->weight_slab_bytes = slab_bytes;
    enc->d_patch_embed_w   = next_bf16();
    enc->d_patch_embed_b   = next_bf16();
    enc->d_pos_embed_w     = next_bf16();

    enc->blocks.resize(cfg.depth);
    for (uint32_t i = 0u; i < cfg.depth; ++i) {
        Qwen4VisionBlockWeights& bw = enc->blocks[i];
        bw.norm1_w = next_f32();
        bw.norm1_b = next_f32();
        next_weight_2d(bw.qkv_w, bw.qkv_w_fp8, bw.qkv_w_sc);
        bw.qkv_b   = next_bf16();
        next_weight_2d(bw.proj_w, bw.proj_w_fp8, bw.proj_w_sc);
        bw.proj_b  = next_bf16();
        bw.norm2_w = next_f32();
        bw.norm2_b = next_f32();
        next_weight_2d(bw.mlp_fc1_w, bw.mlp_fc1_w_fp8, bw.mlp_fc1_w_sc);
        bw.mlp_fc1_b = next_bf16();
        next_weight_2d(bw.mlp_fc2_w, bw.mlp_fc2_w_fp8, bw.mlp_fc2_w_sc);
        bw.mlp_fc2_b = next_bf16();
    }

    enc->d_merger_norm_w = next_f32();
    enc->d_merger_norm_b = next_f32();
    next_weight_2d(enc->d_merger_fc1_w, enc->d_merger_fc1_w_fp8, enc->d_merger_fc1_w_sc);
    enc->d_merger_fc1_b  = next_bf16();
    enc->d_merger_fc2_w  = next_bf16();
    enc->d_merger_fc2_b  = next_bf16();
    enc->d_lt_one_f32    = use_fp8 ? reinterpret_cast<const float*>(base + lt_one_slab_offset) : nullptr;

    enc->loaded = true;
    return true;
}

/* ============================================================================
 * CUDA ViT Forward Pass + Shape-Keyed CUDA Graph Cache (8-Entry LRU)
 * ============================================================================ */

static void launch_layernorm(
    const __nv_bfloat16* x,
    const float* w,
    const float* b,
    __nv_bfloat16* out,
    uint32_t N,
    uint32_t D,
    cudaStream_t stream)
{
    if ((D & 7u) == 0u && D <= 2048u) {
        q4vis_layernorm_vec128_kernel<<<N, 128u, 0, stream>>>(x, w, b, out, N, D, 1e-6f);
    } else {
        q4vis_layernorm_generic_kernel<<<N, 256u, 0, stream>>>(x, w, b, out, N, D, 1e-6f);
    }
}

static void launch_layernorm_fp8(
    const __nv_bfloat16* x,
    const float* w,
    const float* b,
    uint8_t* out_fp8,
    float* out_scale,
    uint32_t N,
    uint32_t N_pad,
    uint32_t D,
    cudaStream_t stream)
{
    if ((D & 7u) == 0u && D <= 2048u) {
        q4vis_layernorm_vec128_fp8_kernel<<<N_pad, 128u, 0, stream>>>(
            x, w, b, out_fp8, out_scale, N, N_pad, D, 1e-6f);
    } else {
        q4vis_layernorm_generic_fp8_kernel<<<N_pad, 256u, 0, stream>>>(
            x, w, b, out_fp8, out_scale, N, N_pad, D, 1e-6f);
    }
}

static void launch_fp8_res_layernorm_fp8(
    const void* raw_out,
    bool raw_is_bf16,
    const float* prev_x_scale,
    const float* prev_w_scale,
    const __nv_bfloat16* prev_bias,
    __nv_bfloat16* x_res,
    const float* ln_w,
    const float* ln_b,
    uint8_t* out_fp8,
    float* out_scale,
    uint32_t N,
    uint32_t N_pad,
    uint32_t D,
    cudaStream_t stream)
{
    if (raw_is_bf16) {
        q4vis_fp8_res_layernorm_vec128_fp8_kernel<true><<<N_pad, 128u, 0, stream>>>(
            raw_out, prev_x_scale, prev_w_scale, prev_bias, x_res,
            ln_w, ln_b, out_fp8, out_scale, N, N_pad, D, 1e-6f);
    } else {
        q4vis_fp8_res_layernorm_vec128_fp8_kernel<false><<<N_pad, 128u, 0, stream>>>(
            raw_out, prev_x_scale, prev_w_scale, prev_bias, x_res,
            ln_w, ln_b, out_fp8, out_scale, N, N_pad, D, 1e-6f);
    }
}

static void launch_fp8_epilogue_bias_res(
    const void* raw_out,
    bool raw_is_bf16,
    const float* x_scale,
    const float* w_scale,
    const __nv_bfloat16* bias,
    __nv_bfloat16* x_res,
    uint32_t N,
    uint32_t cols,
    cudaStream_t stream)
{
    const size_t work_items = ((cols & 7u) == 0u)
        ? (static_cast<size_t>(N) * (cols >> 3))
        : (static_cast<size_t>(N) * cols);
    const uint32_t threads = 256u;
    const uint32_t blocks  = static_cast<uint32_t>(std::max<size_t>(1u, (work_items + threads - 1u) / threads));
    if (raw_is_bf16) {
        q4vis_fp8_epilogue_bias_res_kernel<true><<<blocks, threads, 0, stream>>>(
            raw_out, x_scale, w_scale, bias, x_res, N, cols);
    } else {
        q4vis_fp8_epilogue_bias_res_kernel<false><<<blocks, threads, 0, stream>>>(
            raw_out, x_scale, w_scale, bias, x_res, N, cols);
    }
}

static void launch_fp8_epilogue_bias_gelu_tanh_to_fp8(
    const void* raw_out,
    bool raw_is_bf16,
    const float* x_scale,
    const float* w_scale,
    const __nv_bfloat16* bias,
    uint8_t* dst_fp8,
    float* dst_scale,
    uint32_t N,
    uint32_t N_pad,
    uint32_t cols,
    cudaStream_t stream)
{
    if ((cols & 7u) == 0u && cols <= 2048u) {
        if (raw_is_bf16) {
            q4vis_fp8_epilogue_bias_gelu_tanh_to_fp8_vec_kernel<true, 128u><<<N_pad, 128u, 0, stream>>>(
                raw_out, x_scale, w_scale, bias, dst_fp8, dst_scale, N, N_pad, cols);
        } else {
            q4vis_fp8_epilogue_bias_gelu_tanh_to_fp8_vec_kernel<false, 128u><<<N_pad, 128u, 0, stream>>>(
                raw_out, x_scale, w_scale, bias, dst_fp8, dst_scale, N, N_pad, cols);
        }
    } else if ((cols & 7u) == 0u && cols <= 8192u) {
        if (raw_is_bf16) {
            q4vis_fp8_epilogue_bias_gelu_tanh_to_fp8_vec_kernel<true, 512u><<<N_pad, 512u, 0, stream>>>(
                raw_out, x_scale, w_scale, bias, dst_fp8, dst_scale, N, N_pad, cols);
        } else {
            q4vis_fp8_epilogue_bias_gelu_tanh_to_fp8_vec_kernel<false, 512u><<<N_pad, 512u, 0, stream>>>(
                raw_out, x_scale, w_scale, bias, dst_fp8, dst_scale, N, N_pad, cols);
        }
    } else {
        if (raw_is_bf16) {
            q4vis_fp8_epilogue_bias_gelu_tanh_to_fp8_generic_kernel<true><<<N_pad, 256u, 0, stream>>>(
                raw_out, x_scale, w_scale, bias, dst_fp8, dst_scale, N, N_pad, cols);
        } else {
            q4vis_fp8_epilogue_bias_gelu_tanh_to_fp8_generic_kernel<false><<<N_pad, 256u, 0, stream>>>(
                raw_out, x_scale, w_scale, bias, dst_fp8, dst_scale, N, N_pad, cols);
        }
    }
}

static void launch_fp8_epilogue_bias_gelu_erf_bf16(
    const void* raw_out,
    bool raw_is_bf16,
    const float* x_scale,
    const float* w_scale,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out_bf16,
    uint32_t N,
    uint32_t cols,
    cudaStream_t stream)
{
    const size_t work_items = ((cols & 7u) == 0u)
        ? (static_cast<size_t>(N) * (cols >> 3))
        : (static_cast<size_t>(N) * cols);
    const uint32_t threads = 256u;
    const uint32_t blocks  = static_cast<uint32_t>(std::max<size_t>(1u, (work_items + threads - 1u) / threads));
    if (raw_is_bf16) {
        q4vis_fp8_epilogue_bias_gelu_erf_bf16_kernel<true><<<blocks, threads, 0, stream>>>(
            nullptr, x_scale, w_scale, bias, out_bf16, N, cols);
    } else {
        q4vis_fp8_epilogue_bias_gelu_erf_bf16_kernel<false><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float*>(raw_out), x_scale, w_scale, bias, out_bf16, N, cols);
    }
}

/* Core ViT + Merger body: reads BF16 patches from enc->d_work_bf16, writes [N_img, D_out] BF16 to d_final_out.
 * 100% CUDA Graph capture-safe when debug_dump == nullptr! */
static bool qwen4_vision_run_body(
    Qwen4VisionEncoder* enc,
    uint32_t grid_t,
    uint32_t grid_h,
    uint32_t grid_w,
    __nv_bfloat16* d_final_out,
    cudaStream_t stream,
    Qwen4VisionDebugDump* debug_dump,
    std::string* err)
{
    const Qwen4VisionConfig& c = enc->cfg;
    const uint32_t N          = grid_t * grid_h * grid_w;
    const uint32_t S          = grid_h * grid_w;
    const uint32_t N_img      = N / c.merge_area();
    const uint32_t D          = c.hidden_size;
    const uint32_t M          = c.intermediate;
    const uint32_t NH         = c.num_heads;
    const uint32_t HD         = c.head_dim();
    const uint32_t half_hd    = HD >> 1;
    const uint32_t P_dim      = c.patch_dim();
    const uint32_t merged_dim = c.merged_dim();
    const uint32_t D_out      = c.out_hidden_size;

    /* Step 1: patch_embed ([N, P_dim] @ [D, P_dim]^T + bias -> d_x_bf16 [N, D]) — always BF16 */
    if (!run_bf16_lt_gemm(enc, Q4VIS_LT_OP_BIAS, enc->d_work_bf16, enc->d_patch_embed_w,
                          enc->d_patch_embed_b, enc->d_x_bf16, N, D, P_dim, stream, err)) {
        return false;
    }

    if (debug_dump && debug_dump->capture_after_patch_embed) {
        if (!capture_bf16_stage_to_f32(enc->d_x_bf16, static_cast<size_t>(N) * D, stream, debug_dump->after_patch_embed)) {
            set_err(err, "qwen4_vision_encode: failed to capture after_patch_embed");
            return false;
        }
    }

    /* Step 2: 2D separable bilinear align_corners=True pos_embed add */
    const uint32_t pos_threads = ((D & 7u) == 0u) ? 128u : 256u;
    q4vis_add_pos_embed_kernel<<<N, pos_threads, 0, stream>>>(
        enc->d_x_bf16, enc->d_pos_embed_w, N, D, grid_h, grid_w, c.spatial_merge, c.pos_side);

    if (debug_dump && debug_dump->capture_after_pos_embed) {
        if (!capture_bf16_stage_to_f32(enc->d_x_bf16, static_cast<size_t>(N) * D, stream, debug_dump->after_pos_embed)) {
            set_err(err, "qwen4_vision_encode: failed to capture after_pos_embed");
            return false;
        }
    }

    /* Step 3: Precompute 2D Vision RoPE tables cos[N, half_hd], sin[N, half_hd] */
    uint32_t rope_threads = 32u;
    while (rope_threads < half_hd && rope_threads < 256u) rope_threads <<= 1;
    q4vis_build_rope_table_kernel<<<N, rope_threads, 0, stream>>>(
        enc->d_rope_cos_f32, enc->d_rope_sin_f32, N, grid_h, grid_w, c.spatial_merge, half_hd);

    __nv_bfloat16* d_q_bf16 = enc->d_qkv_bf16;
    __nv_bfloat16* d_k_bf16 = enc->d_qkv_bf16 + static_cast<size_t>(N) * D;
    __nv_bfloat16* d_v_bf16 = enc->d_qkv_bf16 + static_cast<size_t>(N) * (2u * D);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const dim3 qkv_gen_grid(N, NH);
    const uint32_t qkv_hd72_blocks = (N * NH + 7u) / 8u;
    const dim3 fa_mma_grid((S + FA_MMA_BR - 1u) / FA_MMA_BR, grid_t, NH);
    const size_t fa_mma_smem_bytes = 2u * FA_MMA_BC * FA_MMA_SMEM_STRIDE * sizeof(__nv_bfloat16);
    const dim3 fa_gen_grid((S + FA_WARPS - 1u) / FA_WARPS, grid_t, NH);
    const uint32_t hd_stride = (HD + 7u) & ~7u;
    const size_t fa_gen_smem_bytes = 2u * FA_BC * hd_stride * sizeof(__nv_bfloat16);

    if (enc->use_fp8) {
        const uint32_t N_pad     = static_cast<uint32_t>(align_up_sz(N, 16u));
        const uint32_t N_img_pad = static_cast<uint32_t>(align_up_sz(N_img, 16u));
        const bool can_fuse_res_ln = ((D & 7u) == 0u && D <= 2048u);

        float* cur_sc = enc->d_act_sc_f32;
        float* alt_sc = enc->d_act_sc_f32 + enc->act_sc_stride;
        bool prev_norm1_fused = false;

        /* Step 4 (W8A8 FP8 E4M3): Transformer Blocks 0 .. depth - 1 */
        for (uint32_t l = 0u; l < c.depth; ++l) {
            const Qwen4VisionBlockWeights& bw = enc->blocks[l];
            void* raw_out = nullptr;
            bool out_is_bf16 = true;

            /* 4a. norm1 + per-token FP8 quant */
            if (!prev_norm1_fused) {
                launch_layernorm_fp8(enc->d_x_bf16, bw.norm1_w, bw.norm1_b,
                                     enc->d_act_fp8, cur_sc, N, N_pad, D, stream);
            }

            /* 4b. attn.qkv W8A8 FP8 GEMM -> raw [N_pad, 3*D] */
            if (!run_fp8_lt_gemm_raw(enc, enc->d_act_fp8, bw.qkv_w_fp8, N_pad, 3u * D, D,
                                     &raw_out, &out_is_bf16, stream, err)) {
                return false;
            }

            /* 4c. Fused QKV scale + bias + split + 2D RoPE -> [NH, N, HD] BF16 */
            if (HD == 72u) {
                if (out_is_bf16) {
                    q4vis_qkv_scale_bias_split_rope_hd72_kernel<true><<<qkv_hd72_blocks, 288u, 0, stream>>>(
                        raw_out, cur_sc, bw.qkv_w_sc, bw.qkv_b,
                        enc->d_rope_cos_f32, enc->d_rope_sin_f32,
                        d_q_bf16, d_k_bf16, d_v_bf16, N, NH);
                } else {
                    q4vis_qkv_scale_bias_split_rope_hd72_kernel<false><<<qkv_hd72_blocks, 288u, 0, stream>>>(
                        raw_out, cur_sc, bw.qkv_w_sc, bw.qkv_b,
                        enc->d_rope_cos_f32, enc->d_rope_sin_f32,
                        d_q_bf16, d_k_bf16, d_v_bf16, N, NH);
                }
            } else {
                if (out_is_bf16) {
                    q4vis_qkv_scale_bias_split_rope_generic_kernel<true><<<qkv_gen_grid, rope_threads, 0, stream>>>(
                        raw_out, cur_sc, bw.qkv_w_sc, bw.qkv_b,
                        enc->d_rope_cos_f32, enc->d_rope_sin_f32,
                        d_q_bf16, d_k_bf16, d_v_bf16, N, NH, HD);
                } else {
                    q4vis_qkv_scale_bias_split_rope_generic_kernel<false><<<qkv_gen_grid, rope_threads, 0, stream>>>(
                        raw_out, cur_sc, bw.qkv_w_sc, bw.qkv_b,
                        enc->d_rope_cos_f32, enc->d_rope_sin_f32,
                        d_q_bf16, d_k_bf16, d_v_bf16, N, NH, HD);
                }
            }

            /* 4d. Per-frame full bidirectional FlashAttention -> d_norm_bf16 [N, D] */
            if (HD == 72u) {
                q4vis_flash_attn_hd72_mma_kernel<<<fa_mma_grid, FA_MMA_WARPS * 32u, fa_mma_smem_bytes, stream>>>(
                    d_q_bf16, d_k_bf16, d_v_bf16, enc->d_norm_bf16, N, S, NH, attn_scale);
            } else {
                q4vis_flash_attn_generic_kernel<<<fa_gen_grid, FA_WARPS * 32u, fa_gen_smem_bytes, stream>>>(
                    d_q_bf16, d_k_bf16, d_v_bf16, enc->d_norm_bf16, N, S, NH, HD, hd_stride, attn_scale);
            }

            /* 4d-quant. 1-pass per-token BF16 -> FP8 quant for attn.proj */
            launch_bf16_to_fp8_pertoken(enc->d_norm_bf16, enc->d_act_fp8, cur_sc, N, N_pad, D, stream);

            /* 4e. attn.proj W8A8 FP8 GEMM -> raw [N_pad, D] */
            if (!run_fp8_lt_gemm_raw(enc, enc->d_act_fp8, bw.proj_w_fp8, N_pad, D, D,
                                     &raw_out, &out_is_bf16, stream, err)) {
                return false;
            }

            /* 4e+4f. Fused attn.proj scale+bias+residual add + norm2 + per-token FP8 quant */
            if (can_fuse_res_ln) {
                launch_fp8_res_layernorm_fp8(
                    raw_out, out_is_bf16, cur_sc, bw.proj_w_sc, bw.proj_b, enc->d_x_bf16,
                    bw.norm2_w, bw.norm2_b, enc->d_act_fp8, alt_sc, N, N_pad, D, stream);
                std::swap(cur_sc, alt_sc);
            } else {
                launch_fp8_epilogue_bias_res(
                    raw_out, out_is_bf16, cur_sc, bw.proj_w_sc, bw.proj_b, enc->d_x_bf16, N, D, stream);
                launch_layernorm_fp8(enc->d_x_bf16, bw.norm2_w, bw.norm2_b,
                                     enc->d_act_fp8, cur_sc, N, N_pad, D, stream);
            }

            /* 4g. mlp.linear_fc1 W8A8 FP8 GEMM -> raw [N_pad, M] */
            if (!run_fp8_lt_gemm_raw(enc, enc->d_act_fp8, bw.mlp_fc1_w_fp8, N_pad, M, D,
                                     &raw_out, &out_is_bf16, stream, err)) {
                return false;
            }

            /* 4g-epilogue. Fused scale + bias + gelu_pytorch_tanh + per-token FP8 quant */
            launch_fp8_epilogue_bias_gelu_tanh_to_fp8(
                raw_out, out_is_bf16, cur_sc, bw.mlp_fc1_w_sc, bw.mlp_fc1_b,
                enc->d_act_fp8, alt_sc, N, N_pad, M, stream);
            std::swap(cur_sc, alt_sc);

            /* 4h. mlp.linear_fc2 W8A8 FP8 GEMM -> raw [N_pad, D] */
            if (!run_fp8_lt_gemm_raw(enc, enc->d_act_fp8, bw.mlp_fc2_w_fp8, N_pad, D, M,
                                     &raw_out, &out_is_bf16, stream, err)) {
                return false;
            }

            /* 4h-epilogue. Fuse with next block's norm1 + FP8 quant when debug_dump == nullptr */
            const bool fuse_next_norm1 = (debug_dump == nullptr) && ((l + 1u) < c.depth) && can_fuse_res_ln;
            if (fuse_next_norm1) {
                const Qwen4VisionBlockWeights& next_bw = enc->blocks[l + 1u];
                launch_fp8_res_layernorm_fp8(
                    raw_out, out_is_bf16, cur_sc, bw.mlp_fc2_w_sc, bw.mlp_fc2_b, enc->d_x_bf16,
                    next_bw.norm1_w, next_bw.norm1_b, enc->d_act_fp8, alt_sc, N, N_pad, D, stream);
                std::swap(cur_sc, alt_sc);
                prev_norm1_fused = true;
            } else {
                launch_fp8_epilogue_bias_res(
                    raw_out, out_is_bf16, cur_sc, bw.mlp_fc2_w_sc, bw.mlp_fc2_b, enc->d_x_bf16, N, D, stream);
                prev_norm1_fused = false;
                if (debug_dump && l == 0u && debug_dump->capture_after_block0) {
                    if (!capture_bf16_stage_to_f32(enc->d_x_bf16, static_cast<size_t>(N) * D, stream, debug_dump->after_block0)) {
                        set_err(err, "qwen4_vision_encode: failed to capture after_block0");
                        return false;
                    }
                }
                if (debug_dump && l == (c.depth - 1u) && debug_dump->capture_after_block26) {
                    if (!capture_bf16_stage_to_f32(enc->d_x_bf16, static_cast<size_t>(N) * D, stream, debug_dump->after_block26)) {
                        set_err(err, "qwen4_vision_encode: failed to capture after_block26");
                        return false;
                    }
                }
            }
        }

        /* Step 5 (FP8 merger.fc1 + BF16 merger.fc2): Spatial Merger (use_postshuffle_norm = false) */
        launch_layernorm(enc->d_x_bf16, enc->d_merger_norm_w, enc->d_merger_norm_b, enc->d_norm_bf16, N, D, stream);
        launch_bf16_to_fp8_pertoken(enc->d_norm_bf16, enc->d_act_fp8, cur_sc, N_img, N_img_pad, merged_dim, stream);

        void* raw_m1 = nullptr;
        bool m1_is_bf16 = true;
        if (!run_fp8_lt_gemm_raw(enc, enc->d_act_fp8, enc->d_merger_fc1_w_fp8, N_img_pad, merged_dim, merged_dim,
                                 &raw_m1, &m1_is_bf16, stream, err)) {
            return false;
        }
        launch_fp8_epilogue_bias_gelu_erf_bf16(
            raw_m1, m1_is_bf16, cur_sc, enc->d_merger_fc1_w_sc, enc->d_merger_fc1_b,
            enc->d_work_bf16, N_img, merged_dim, stream);

        /* 5c. merger.linear_fc2 BF16 GEMM + fused bias -> d_final_out [N_img, D_out] */
        if (!run_bf16_lt_gemm(enc, Q4VIS_LT_OP_BIAS, enc->d_work_bf16, enc->d_merger_fc2_w,
                              enc->d_merger_fc2_b, d_final_out, N_img, D_out, merged_dim, stream, err)) {
            return false;
        }
        return true;
    }

    /* Step 4 (BF16 default): Transformer Blocks 0 .. depth - 1 */
    for (uint32_t l = 0u; l < c.depth; ++l) {
        const Qwen4VisionBlockWeights& bw = enc->blocks[l];

        /* 4a. norm1 (1-pass vectorized register-cached FP32 LN) */
        launch_layernorm(enc->d_x_bf16, bw.norm1_w, bw.norm1_b, enc->d_norm_bf16, N, D, stream);

        /* 4b. attn.qkv GEMM + fused BF16 bias -> d_work_bf16 [N, 3*D] */
        if (!run_bf16_lt_gemm(enc, Q4VIS_LT_OP_BIAS, enc->d_norm_bf16, bw.qkv_w,
                              bw.qkv_b, enc->d_work_bf16, N, 3u * D, D, stream, err)) {
            return false;
        }

        /* 4c. Split + 2D RoPE from BF16 QKV -> [NH, N, HD] BF16 */
        if (HD == 72u) {
            q4vis_qkv_split_rope_hd72_kernel<<<qkv_hd72_blocks, 288u, 0, stream>>>(
                enc->d_work_bf16, enc->d_rope_cos_f32, enc->d_rope_sin_f32,
                d_q_bf16, d_k_bf16, d_v_bf16, N, NH);
        } else {
            q4vis_qkv_split_rope_generic_kernel<<<qkv_gen_grid, rope_threads, 0, stream>>>(
                enc->d_work_bf16, enc->d_rope_cos_f32, enc->d_rope_sin_f32,
                d_q_bf16, d_k_bf16, d_v_bf16, N, NH, HD);
        }

        /* 4d. Per-frame full bidirectional FlashAttention -> writes d_norm_bf16 [N, D] */
        if (HD == 72u) {
            q4vis_flash_attn_hd72_mma_kernel<<<fa_mma_grid, FA_MMA_WARPS * 32u, fa_mma_smem_bytes, stream>>>(
                d_q_bf16, d_k_bf16, d_v_bf16, enc->d_norm_bf16, N, S, NH, attn_scale);
        } else {
            q4vis_flash_attn_generic_kernel<<<fa_gen_grid, FA_WARPS * 32u, fa_gen_smem_bytes, stream>>>(
                d_q_bf16, d_k_bf16, d_v_bf16, enc->d_norm_bf16, N, S, NH, HD, hd_stride, attn_scale);
        }

        /* 4e. attn.proj GEMM + fused bias + fused residual add (beta=1, C=D=d_x_bf16) */
        if (!run_bf16_lt_gemm(enc, Q4VIS_LT_OP_BIAS_RES, enc->d_norm_bf16, bw.proj_w,
                              bw.proj_b, enc->d_x_bf16, N, D, D, stream, err)) {
            return false;
        }

        /* 4f. norm2 */
        launch_layernorm(enc->d_x_bf16, bw.norm2_w, bw.norm2_b, enc->d_norm_bf16, N, D, stream);

        /* 4g. mlp.linear_fc1 GEMM + fused GELU + bias -> d_work_bf16 [N, M] */
        if (!run_bf16_lt_gemm(enc, Q4VIS_LT_OP_GELU_BIAS, enc->d_norm_bf16, bw.mlp_fc1_w,
                              bw.mlp_fc1_b, enc->d_work_bf16, N, M, D, stream, err)) {
            return false;
        }

        /* 4h. mlp.linear_fc2 GEMM + fused bias + fused residual add (beta=1, C=D=d_x_bf16) */
        if (!run_bf16_lt_gemm(enc, Q4VIS_LT_OP_BIAS_RES, enc->d_work_bf16, bw.mlp_fc2_w,
                              bw.mlp_fc2_b, enc->d_x_bf16, N, D, M, stream, err)) {
            return false;
        }

        if (debug_dump && l == 0u && debug_dump->capture_after_block0) {
            if (!capture_bf16_stage_to_f32(enc->d_x_bf16, static_cast<size_t>(N) * D, stream, debug_dump->after_block0)) {
                set_err(err, "qwen4_vision_encode: failed to capture after_block0");
                return false;
            }
        }
        if (debug_dump && l == (c.depth - 1u) && debug_dump->capture_after_block26) {
            if (!capture_bf16_stage_to_f32(enc->d_x_bf16, static_cast<size_t>(N) * D, stream, debug_dump->after_block26)) {
                set_err(err, "qwen4_vision_encode: failed to capture after_block26");
                return false;
            }
        }
    }

    /* Step 5: Spatial Merger (use_postshuffle_norm = false)
     * 5a. Pre-concat LayerNorm(D, eps=1e-6) on [N, D] -> contiguous [N_img, merged_dim] in d_norm_bf16 */
    launch_layernorm(enc->d_x_bf16, enc->d_merger_norm_w, enc->d_merger_norm_b, enc->d_norm_bf16, N, D, stream);

    /* 5b. merger.linear_fc1 GEMM + fused bias -> d_work_bf16 [N_img, merged_dim], then exact erf GELU */
    if (!run_bf16_lt_gemm(enc, Q4VIS_LT_OP_BIAS, enc->d_norm_bf16, enc->d_merger_fc1_w,
                          enc->d_merger_fc1_b, enc->d_work_bf16, N_img, merged_dim, merged_dim, stream, err)) {
        return false;
    }
    {
        const size_t total_m1 = static_cast<size_t>(N_img) * merged_dim;
        const size_t n8       = (total_m1 + 7u) >> 3;
        const uint32_t threads = 256u;
        const uint32_t blocks  = static_cast<uint32_t>(std::max<size_t>(1u, (n8 + threads - 1u) / threads));
        q4vis_gelu_erf_inplace_bf16_kernel<<<blocks, threads, 0, stream>>>(enc->d_work_bf16, total_m1);
    }

    /* 5c. merger.linear_fc2 GEMM + fused bias -> d_final_out [N_img, D_out] */
    if (!run_bf16_lt_gemm(enc, Q4VIS_LT_OP_BIAS, enc->d_work_bf16, enc->d_merger_fc2_w,
                          enc->d_merger_fc2_b, d_final_out, N_img, D_out, merged_dim, stream, err)) {
        return false;
    }
    return true;
}

bool qwen4_vision_encode_device_bf16(
    Qwen4VisionEncoder* enc,
    const __nv_bfloat16* d_patches_bf16,
    uint32_t grid_t,
    uint32_t grid_h,
    uint32_t grid_w,
    __nv_bfloat16* d_out_bf16,
    cudaStream_t stream,
    Qwen4VisionDebugDump* debug_dump,
    std::string* err)
{
    if (!enc || !enc->loaded) {
        set_err(err, "qwen4_vision_encode: encoder not loaded");
        return false;
    }
    if (!d_patches_bf16 || !d_out_bf16) {
        set_err(err, "qwen4_vision_encode: null input or output pointer");
        return false;
    }

    const Qwen4VisionConfig& c = enc->cfg;
    if (grid_t == 0u || grid_h == 0u || grid_w == 0u ||
        (grid_h % c.spatial_merge) != 0u || (grid_w % c.spatial_merge) != 0u) {
        set_err(err, "qwen4_vision_encode: invalid grid_thw (must be positive and divisible by spatial_merge)");
        return false;
    }
    const uint64_t N_u64 = static_cast<uint64_t>(grid_t) * grid_h * grid_w;
    if (N_u64 == 0ull || N_u64 > Q4VIS_MAX_PATCHES) {
        set_err(err, "qwen4_vision_encode: N_patches exceeds Q4VIS_MAX_PATCHES");
        return false;
    }
    const uint32_t N     = static_cast<uint32_t>(N_u64);
    const uint32_t N_img = N / c.merge_area();
    const size_t patch_bytes = static_cast<size_t>(N) * c.patch_dim() * sizeof(__nv_bfloat16);
    const size_t out_bytes   = static_cast<size_t>(N_img) * c.out_hidden_size * sizeof(__nv_bfloat16);

    if (!ensure_scratch(enc, N, err)) return false;

    /* Copy input BF16 patches into fixed scratch slot enc->d_work_bf16 if caller passed another buffer */
    if (d_patches_bf16 != enc->d_work_bf16) {
        if (cudaMemcpyAsync(enc->d_work_bf16, d_patches_bf16, patch_bytes,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            set_err(err, "qwen4_vision_encode: D2D patch copy failed");
            return false;
        }
    }

    /* Check whether CUDA Graph cache path is eligible (skip for debug dumps or nested capture) */
    bool use_graph = (debug_dump == nullptr);
    if (use_graph) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            use_graph = false;
        }
    }

    if (use_graph) {
        /* Lookup in 8-entry LRU graph cache */
        for (auto& g : enc->graph_cache) {
            if (g.grid_t == grid_t && g.grid_h == grid_h && g.grid_w == grid_w) {
                g.last_use_tick = ++enc->graph_tick;
                if (cudaGraphLaunch(g.exec, stream) != cudaSuccess) {
                    set_err(err, "qwen4_vision_encode: cudaGraphLaunch failed");
                    return false;
                }
                if (cudaMemcpyAsync(d_out_bf16, enc->d_x_bf16, out_bytes,
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    set_err(err, "qwen4_vision_encode: D2D output copy failed");
                    return false;
                }
                return true;
            }
        }

        /* Cache miss: warm cuBLASLt algo cache BEFORE stream capture */
        if (!warm_lt_algos(enc, N, N_img, err)) return false;

        if (!enc->graph_cap_stream) {
            if (cudaStreamCreateWithFlags(&enc->graph_cap_stream, cudaStreamNonBlocking) != cudaSuccess) {
                enc->graph_cap_stream = nullptr;
            }
        }

        if (enc->graph_cap_stream) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            std::string cap_err;
            bool cap_ok = (cudaStreamBeginCapture(enc->graph_cap_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
            if (cap_ok) {
                cap_ok = qwen4_vision_run_body(
                    enc, grid_t, grid_h, grid_w, enc->d_x_bf16, enc->graph_cap_stream, nullptr, &cap_err);
                if (cudaStreamEndCapture(enc->graph_cap_stream, &graph) != cudaSuccess) {
                    cap_ok = false;
                }
            }
            if (cap_ok && graph) {
                if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
                    cap_ok = false;
                }
            }
            if (graph) cudaGraphDestroy(graph);

            if (cap_ok && exec) {
                if (enc->graph_cache.size() >= Qwen4VisionEncoder::kMaxGraphCache) {
                    size_t victim = 0u;
                    for (size_t i = 1u; i < enc->graph_cache.size(); ++i) {
                        if (enc->graph_cache[i].last_use_tick < enc->graph_cache[victim].last_use_tick) {
                            victim = i;
                        }
                    }
                    if (enc->graph_cache[victim].exec) {
                        cudaGraphExecDestroy(enc->graph_cache[victim].exec);
                    }
                    enc->graph_cache.erase(enc->graph_cache.begin() + static_cast<ptrdiff_t>(victim));
                }
                enc->graph_cache.push_back(Q4VisGraphEntry{grid_t, grid_h, grid_w, exec, ++enc->graph_tick});

                if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
                    set_err(err, "qwen4_vision_encode: cudaGraphLaunch failed after capture");
                    return false;
                }
                if (cudaMemcpyAsync(d_out_bf16, enc->d_x_bf16, out_bytes,
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    set_err(err, "qwen4_vision_encode: D2D output copy failed after capture");
                    return false;
                }
                return true;
            }
            if (exec) cudaGraphExecDestroy(exec);
            cudaGetLastError(); /* Clear any capture error before falling back to eager */
        }
    }

    /* Eager execution path (debug_dump != nullptr or capture fallback) */
    if (!qwen4_vision_run_body(enc, grid_t, grid_h, grid_w, d_out_bf16, stream, debug_dump, err)) {
        return false;
    }

    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        set_err(err, std::string("qwen4_vision_encode: CUDA kernel error: ") + cudaGetErrorString(ce));
        return false;
    }
    return true;
}

bool qwen4_vision_encode(
    Qwen4VisionEncoder* enc,
    const float* h_patches_f32,
    uint32_t grid_t,
    uint32_t grid_h,
    uint32_t grid_w,
    __nv_bfloat16* d_out_bf16,
    cudaStream_t stream,
    Qwen4VisionDebugDump* debug_dump,
    std::string* err)
{
    if (!enc || !enc->loaded) {
        set_err(err, "qwen4_vision_encode: encoder not loaded");
        return false;
    }
    if (!h_patches_f32 || !d_out_bf16) {
        set_err(err, "qwen4_vision_encode: null patches or output pointer");
        return false;
    }
    const uint64_t N_u64 = static_cast<uint64_t>(grid_t) * grid_h * grid_w;
    if (N_u64 == 0ull || N_u64 > Q4VIS_MAX_PATCHES) {
        set_err(err, "qwen4_vision_encode: invalid N_patches");
        return false;
    }
    const uint32_t N = static_cast<uint32_t>(N_u64);
    if (!ensure_scratch(enc, N, err)) return false;

    const size_t total_elems = static_cast<size_t>(N) * enc->cfg.patch_dim();
    /* Stage FP32 patches in d_qkv_bf16 (unused until Step 4c), cast to BF16 in d_work_bf16. */
    if (cudaMemcpyAsync(enc->d_qkv_bf16, h_patches_f32, total_elems * sizeof(float),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        set_err(err, "qwen4_vision_encode: H2D patch copy failed");
        return false;
    }
    const size_t n4 = (total_elems + 3u) >> 2;
    const uint32_t threads = 256u;
    const uint32_t blocks  = static_cast<uint32_t>(std::max<size_t>(1u, (n4 + threads - 1u) / threads));
    q4vis_f32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(enc->d_qkv_bf16), enc->d_work_bf16, total_elems);

    return qwen4_vision_encode_device_bf16(
        enc, enc->d_work_bf16, grid_t, grid_h, grid_w, d_out_bf16, stream, debug_dump, err);
}

bool qwen4_vision_encode_cached(
    Qwen4VisionEncoder* enc,
    const Qwen4VisionPreprocessedImage& img,
    VisionCachedEmbed* out_embed,
    cudaStream_t stream,
    bool* out_cache_hit,
    std::string* err)
{
    if (!enc || !enc->loaded || !out_embed) {
        set_err(err, "qwen4_vision_encode_cached: invalid encoder or output pointer");
        return false;
    }
    if (enc->cache.lookup(img.content_hash, out_embed)) {
        if (out_cache_hit) *out_cache_hit = true;
        return true;
    }
    if (out_cache_hit) *out_cache_hit = false;

    /* Zero-extra-alloc cache write: encode directly into cache slot */
    __nv_bfloat16* d_slot = enc->cache.alloc_slot(
        img.content_hash, img.grid_t, img.grid_h, img.grid_w,
        img.num_tokens, enc->cfg.out_hidden_size, out_embed);
    if (!d_slot) {
        set_err(err, "qwen4_vision_encode_cached: cache alloc_slot failed");
        return false;
    }
    if (!qwen4_vision_encode(
            enc, img.patches_f32.data(), img.grid_t, img.grid_h, img.grid_w,
            d_slot, stream, nullptr, err)) {
        enc->cache.erase(img.content_hash);
        return false;
    }
    return true;
}
