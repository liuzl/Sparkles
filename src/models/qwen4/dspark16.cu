/*
 * Clean-room MIT Q4-DSpark-16 Block-Parallel Speculative Drafter for Qwen4-35B-A3B
 * on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).
 *
 * Design highlights:
 *   - ZERO PDL (100% deterministic across launches on SM121 ptxas 13.5)
 *   - ZERO libcuda.so / ZERO cuBLAS dependencies (pure SM121 BF16-TC mma.m16n8k16)
 *   - Parameterized block_size <= 24 (gamma <= 23), draft_vocab_size <= 98304
 *   - Default NVFP4_FP8 quantization: NVFP4 backbone/fc/fc_hc4/lm_head (~200 MiB) +
 *     FP8 E4M3 per-row WideEngram-56 8 tables (~1.01 GiB) + FP8 pred_cb (~65 MiB) -> ~1.30 GiB VRAM
 *   - Single CUDA Graph capture for zero-host-sync block_size drafting (<= 1.35 ms/round)
 *   - STACK:0 LOCAL:0 and CALL.REL == 0 across all kernels
 */

#include "dspark16.h"
#include "qwen4_common.cuh"

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {
namespace {

static constexpr uint32_t kLmHeadStageCTAs32K = 144u; /* 3.00 exact waves on 48-SM GB10 for 32K vocab */
static constexpr uint32_t kLmHeadStageCTAs98K = 192u; /* 4.00 exact waves x 8.00 exact tiles/CTA for 98K vocab */
static constexpr uint32_t kCtxChunkMax        = 24u;  /* Matches M_TILES=3 (24 rows) */
static constexpr uint32_t kDs16AttnFastMaxS      = 24u;
static constexpr uint32_t kDs16AttnFastSlotsB1   = 96u;  /* Track 41D: 6 groups x 16 splits = 96 CTAs (2 CTAs/SM!) */
static constexpr uint32_t kDs16AttnFastSlotsMax  = 128u; /* Covers B<=8 x 3 octs x 2 kv_heads = 48 groups */

static inline bool ds16_attn_fast_env_enabled() {
    if (const char* ev = getenv("SPARKLES_DSPARK16_ATTN_FAST")) {
        return atoi(ev) != 0;
    }
    return true; /* Track 36B: 8-token shared-KV + adaptive split-K BF16-TC attention (4x less KV traffic!) */
}

static inline bool ds16_all_nvfp4_env_enabled() {
    if (const char* ev = getenv("SPARKLES_DSPARK16_ALL_NVFP4")) {
        return atoi(ev) != 0;
    }
    return false; /* Opt-in NVFP4 qkv/o/down for 3-bit-QAT DSpark24 (-189 us DRAM floor); verify parity first */
}

static inline bool ds16_nvfp4_down_env_enabled() {
    if (const char* ev = getenv("SPARKLES_DSPARK16_NVFP4_DOWN")) {
        return atoi(ev) != 0;
    }
    return false; /* Opt-in Track 40D: NVFP4 down_proj only (-27.5 MB DRAM/round, keeps qkv/o FP8) */
}

static inline uint32_t ds16_lm_ctak_env() {
    if (const char* ev = getenv("SPARKLES_DS16_LM_CTAK")) {
        int v = atoi(ev);
        if (v == 2 || v == 3 || v == 4) return (uint32_t)v;
    }
    return 4u; /* Default 192 * 4 = 768 exact NVFP4 rescore cands; Track 40D A/B tests 3 (576) & 2 (384) */
}

static inline bool ds16_cost_v313_env_enabled() {
    if (const char* ev = getenv("SPARKLES_DSPARK16_COST_V313")) {
        return atoi(ev) != 0;
    }
    return false; /* Opt-in v3.13.0 calibrated GB10 VerBusy(T) cost curve for A/B */
}

static inline bool ds16_cost_trellis_env_enabled() {
    if (const char* ev = getenv("SPARKLES_DSPARK16_COST_TRELLIS")) {
        return atoi(ev) != 0;
    }
    return false; /* Opt-in via SPARKLES_DSPARK16_COST_TRELLIS=1 (Sprint 37E A/B: legacy curve wins live SMB code +6.1 & struct +10..18 tok/s) */
}

static inline bool ds16_fc_nvfp4_env_enabled() {
    if (const char* ev = getenv("SPARKLES_DSPARK16_FC_NVFP4")) {
        return atoi(ev) != 0;
    }
    return false; /* Opt-in NVFP4 fc conditioning (-38 us commit_taps); verify parity first */
}

static inline bool ds16_commit_fused_env_enabled() {
    if (const char* ev = getenv("SPARKLES_DSPARK16_COMMIT_FUSED")) {
        return atoi(ev) != 0;
    }
    return true; /* Track 37C: fused all-5-layer KV proj + K-norm/RoPE/ring store (23 -> 4 launches) */
}

static inline bool ds16_lm_pruned_env_enabled() {
    if (const char* ev = getenv("SPARKLES_DSPARK16_LM_PRUNED")) {
        return atoi(ev) != 0;
    }
    return true; /* Track 36B: 2-stage 1-bit INT8-TC screener + exact NVFP4 rescore for 98K lm_head (4.7x less DRAM!) */
}

static inline bool ds16_fp8_opt_env_enabled() {
    if (const char* ev = getenv("SPARKLES_DSPARK16_FP8_OPT")) {
        return atoi(ev) != 0;
    }
    return false; /* Opt-in 4-N-warp Split-K FP8 GEMM (benchmarked +30 us vs K_WARPS=2 on GB10; keep opt-in) */
}

static constexpr uint32_t kDs16LmPrunedCTAs    = 192u; /* 4.00 exact waves on 48-SM GB10 */
static constexpr uint32_t kDs16LmPrunedCtaK    = 4u;   /* 192 * 4 = 768 exact NVFP4 candidates/slot (0.78% of 98K, 2.5x wider than DF2!) */
static constexpr uint32_t kDs16LmPrunedCands   = kDs16LmPrunedCTAs * kDs16LmPrunedCtaK; /* 768 */
static constexpr uint32_t kDs16LmPrunedStage2S = 8u;   /* 8 chunks x 96 cands/chunk -> 184 CTAs (~4 waves) */
static constexpr uint32_t kDs16Fp8SplitMaxBlk  = 64u;  /* Covers N <= 4096 at 64 rows/CTA */
static constexpr uint32_t kDs16Fp8SplitMaxK    = 3u;   /* Up to Split-K=3 (32*3 = 96 CTAs = 2.00 exact waves!) */

static inline bool ds16_s42a_attn_adapt_enabled() {
    if (const char* ev = getenv("SPARKLES_S42A_DS16_ATTN_ADAPT")) return atoi(ev) != 0;
    return true;
}

static inline bool ds16_s42a_attn_evict_long_enabled() {
    if (const char* ev = getenv("SPARKLES_S42A_DS16_ATTN_EVICT")) return atoi(ev) != 0;
    return false; /* Keep L2 sharing across 3 Q-octs even at ctx=2048; opt-in =1 for A/B */
}

static inline uint32_t ds16_attn_fast_smax(uint32_t kv_heads, uint32_t block_size, uint32_t B, uint32_t slot_cap) {
    const uint32_t n_octs = (block_size + 7u) >> 3;
    const uint32_t groups = kv_heads * n_octs * B;
    if (groups == 0u || groups > slot_cap) return 1u;
    /* Track 41D: target 2 CTAs/SM (96 CTAs on 48-SM GB10) to hide KV ring DRAM latency! */
    uint32_t s = 96u / groups;
    if (s < 1u) s = 1u;
    if (s > kDs16AttnFastMaxS) s = kDs16AttnFastMaxS;
    while (groups * s > slot_cap && s > 1u) --s;
    return s;
}

/* ============================================================================
 * Minimal Self-Contained JSON & Safetensors Parsing Helpers
 * ============================================================================ */

static bool ds16_read_text_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::in | std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static size_t ds16_skip_ws(const std::string& s, size_t p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    return p;
}

static bool ds16_find_json_key(const std::string& s, size_t start, size_t end,
                               const char* key, size_t& val_pos) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = start;
    int depth = 0;
    bool in_str = false;
    while (p < end) {
        const char c = s[p];
        if (in_str) {
            if (c == '\\' && p + 1 < end) { p += 2; continue; }
            if (c == '"') in_str = false;
            ++p;
            continue;
        }
        if (c == '"') {
            if (depth == 1 && p + needle.size() <= end && s.compare(p, needle.size(), needle) == 0) {
                size_t q = ds16_skip_ws(s, p + needle.size());
                if (q < end && s[q] == ':') {
                    val_pos = ds16_skip_ws(s, q + 1);
                    return true;
                }
            }
            in_str = true;
            ++p;
            continue;
        }
        if (c == '{' || c == '[') ++depth;
        else if (c == '}' || c == ']') --depth;
        ++p;
    }
    return false;
}

static bool ds16_find_matching(const std::string& s, size_t open_pos, size_t& close_pos) {
    if (open_pos >= s.size()) return false;
    const char open_c = s[open_pos];
    const char close_c = (open_c == '{') ? '}' : ']';
    int depth = 0;
    bool in_str = false;
    for (size_t p = open_pos; p < s.size(); ++p) {
        const char c = s[p];
        if (in_str) {
            if (c == '\\' && p + 1 < s.size()) { ++p; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == open_c) ++depth;
        else if (c == close_c) {
            --depth;
            if (depth == 0) { close_pos = p; return true; }
        }
    }
    return false;
}

static bool ds16_json_int(const std::string& s, size_t a, size_t b, const char* key, int64_t& out) {
    size_t vp = 0;
    if (!ds16_find_json_key(s, a, b, key, vp)) return false;
    if (vp >= b || s.compare(vp, 4, "null") == 0) return false;
    char* ep = nullptr;
    long long v = strtoll(s.c_str() + vp, &ep, 10);
    if (ep == s.c_str() + vp) return false;
    out = (int64_t)v;
    return true;
}

static bool ds16_json_float(const std::string& s, size_t a, size_t b, const char* key, float& out) {
    size_t vp = 0;
    if (!ds16_find_json_key(s, a, b, key, vp)) return false;
    if (vp >= b || s.compare(vp, 4, "null") == 0) return false;
    char* ep = nullptr;
    float v = strtof(s.c_str() + vp, &ep);
    if (ep == s.c_str() + vp) return false;
    out = v;
    return true;
}

static bool ds16_json_bool(const std::string& s, size_t a, size_t b, const char* key, bool& out) {
    size_t vp = 0;
    if (!ds16_find_json_key(s, a, b, key, vp)) return false;
    if (vp + 4 <= b && s.compare(vp, 4, "true") == 0)  { out = true;  return true; }
    if (vp + 5 <= b && s.compare(vp, 5, "false") == 0) { out = false; return true; }
    return false;
}

static bool ds16_json_u32_array(const std::string& s, size_t a, size_t b, const char* key,
                                std::vector<uint32_t>& out) {
    size_t vp = 0;
    if (!ds16_find_json_key(s, a, b, key, vp)) return false;
    if (vp >= b || s[vp] != '[') return false;
    size_t end_arr = 0;
    if (!ds16_find_matching(s, vp, end_arr)) return false;
    out.clear();
    size_t p = vp + 1;
    while (p < end_arr) {
        p = ds16_skip_ws(s, p);
        if (p >= end_arr) break;
        if (s[p] == ',') { ++p; continue; }
        char* ep = nullptr;
        unsigned long v = strtoul(s.c_str() + p, &ep, 10);
        if (ep == s.c_str() + p) break;
        out.push_back((uint32_t)v);
        p = (size_t)(ep - s.c_str());
    }
    return !out.empty();
}

static bool parse_dspark16_config(const std::string& cfg_path, DSpark16Config& cfg) {
    std::string js;
    if (!ds16_read_text_file(cfg_path, js)) {
        fprintf(stderr, "dspark16: failed to read %s\n", cfg_path.c_str());
        return false;
    }
    const size_t n = js.size();
    int64_t iv = 0;
    float fv = 0.0f;
    bool bv = false;

    if (ds16_json_int(js, 0, n, "hidden_size", iv))         cfg.hidden_size = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "intermediate_size", iv))   cfg.intermediate_size = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "num_hidden_layers", iv))   cfg.num_layers = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "num_attention_heads", iv)) cfg.num_attention_heads = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "num_key_value_heads", iv)) cfg.num_kv_heads = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "head_dim", iv))            cfg.head_dim = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "vocab_size", iv))          cfg.vocab_size = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "draft_vocab_size", iv))    cfg.draft_vocab_size = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "block_size", iv))          cfg.block_size = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "sliding_window", iv))      cfg.sliding_window = (uint32_t)iv;
    if (ds16_json_bool(js, 0, n, "is_causal", bv))          cfg.is_causal = bv;
    if (ds16_json_bool(js, 0, n, "use_conv", bv))           cfg.use_conv = bv;
    if (ds16_json_float(js, 0, n, "rms_norm_eps", fv))      cfg.rms_norm_eps = fv;
    if (ds16_json_float(js, 0, n, "rope_theta", fv))        cfg.rope_theta = fv;
    if (ds16_json_int(js, 0, n, "mask_token_id", iv))       cfg.mask_token_id = (int32_t)iv;
    if (ds16_json_int(js, 0, n, "selector_rank", iv))       cfg.selector_rank = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "selector_top_k", iv))      cfg.selector_top_k = (uint32_t)iv;
    if (ds16_json_bool(js, 0, n, "use_hproj_mod", bv))      cfg.use_hproj_mod = bv;
    if (ds16_json_bool(js, 0, n, "has_fc_hc4", bv))         cfg.has_fc_hc4 = bv;
    if (ds16_json_int(js, 0, n, "engram_slots", iv))        cfg.engram_slots = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "engram_slots_56", iv))     cfg.engram_slots_56 = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "engram_gate_dim", iv))     cfg.engram_gate_dim = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "engram_order", iv))        cfg.engram_order = (uint32_t)iv;
    if (ds16_json_int(js, 0, n, "photon_sink_pins", iv))    cfg.sink_pins = (iv > 0) ? (uint32_t)iv : 0u;
    if (ds16_json_int(js, 0, n, "v20_chain2_stem", iv))     cfg.chain2_stem = (iv > 0) ? (uint32_t)iv : 0u;

    if (ds16_json_u32_array(js, 0, n, "target_capture_layer_ids", cfg.target_capture_layer_ids)) {
        cfg.target_layer_ids.clear();
        for (uint32_t raw : cfg.target_capture_layer_ids) {
            cfg.target_layer_ids.push_back(raw > 0u ? (raw - 1u) : 0u);
        }
    } else if (ds16_json_u32_array(js, 0, n, "target_layer_ids", cfg.target_layer_ids)) {
        cfg.target_capture_layer_ids.clear();
        for (uint32_t lid : cfg.target_layer_ids) {
            cfg.target_capture_layer_ids.push_back(lid + 1u);
        }
    }

    if (cfg.target_layer_ids.empty() || cfg.target_layer_ids.size() > DSPARK16_MAX_TAPS) {
        fprintf(stderr, "dspark16: invalid target_layer_ids count=%zu\n", cfg.target_layer_ids.size());
        return false;
    }
    if (cfg.block_size < 2u || cfg.block_size > DSPARK16_MAX_BLOCK) {
        fprintf(stderr, "dspark16: unsupported block_size=%u (max %u)\n", cfg.block_size, DSPARK16_MAX_BLOCK);
        return false;
    }
    if (cfg.draft_vocab_size == 0u || cfg.draft_vocab_size > DSPARK16_MAX_DRAFT_VOCAB) {
        fprintf(stderr, "dspark16: unsupported draft_vocab_size=%u (max %u)\n",
                cfg.draft_vocab_size, DSPARK16_MAX_DRAFT_VOCAB);
        return false;
    }
    if (cfg.num_layers == 0u || cfg.num_layers > DSPARK16_MAX_LAYERS) {
        fprintf(stderr, "dspark16: unsupported num_layers=%u\n", cfg.num_layers);
        return false;
    }
    if (cfg.head_dim != 128u || cfg.selector_rank > DSPARK16_MAX_SEL_RANK ||
        cfg.selector_top_k == 0u || cfg.selector_top_k > DSPARK16_MAX_TOPK ||
        cfg.sink_pins > DSPARK16_MAX_SINK_PINS) {
        fprintf(stderr, "dspark16: unsupported head_dim=%u / selector_rank=%u / top_k=%u / sink_pins=%u\n",
                cfg.head_dim, cfg.selector_rank, cfg.selector_top_k, cfg.sink_pins);
        return false;
    }
    return true;
}

struct DS16TensorInfo {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

static bool ds16_parse_safetensors(int fd, uint64_t& data_base,
                                   std::unordered_map<std::string, DS16TensorInfo>& out) {
    uint64_t hdr_len = 0;
    if (pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0 || hdr_len > (64ull << 20)) return false;
    std::string hdr(hdr_len, '\0');
    if (pread(fd, &hdr[0], hdr_len, 8) != (ssize_t)hdr_len) return false;
    data_base = 8ull + hdr_len;

    size_t p = ds16_skip_ws(hdr, 0);
    if (p >= hdr.size() || hdr[p] != '{') return false;
    ++p;
    while (p < hdr.size()) {
        p = ds16_skip_ws(hdr, p);
        if (p >= hdr.size() || hdr[p] == '}') break;
        if (hdr[p] == ',') { ++p; continue; }
        if (hdr[p] != '"') return false;
        size_t k0 = p + 1;
        size_t k1 = hdr.find('"', k0);
        if (k1 == std::string::npos) return false;
        std::string key = hdr.substr(k0, k1 - k0);
        p = ds16_skip_ws(hdr, k1 + 1);
        if (p >= hdr.size() || hdr[p] != ':') return false;
        p = ds16_skip_ws(hdr, p + 1);
        if (p >= hdr.size() || hdr[p] != '{') return false;
        size_t obj_end = 0;
        if (!ds16_find_matching(hdr, p, obj_end)) return false;

        if (key != "__metadata__") {
            DS16TensorInfo info{};
            size_t vp = 0;
            if (ds16_find_json_key(hdr, p, obj_end + 1, "dtype", vp) && hdr[vp] == '"') {
                size_t e = hdr.find('"', vp + 1);
                if (e != std::string::npos) info.dtype = hdr.substr(vp + 1, e - vp - 1);
            }
            if (ds16_find_json_key(hdr, p, obj_end + 1, "shape", vp) && hdr[vp] == '[') {
                size_t ea = 0;
                if (ds16_find_matching(hdr, vp, ea)) {
                    size_t q = vp + 1;
                    while (q < ea) {
                        q = ds16_skip_ws(hdr, q);
                        if (q >= ea) break;
                        if (hdr[q] == ',') { ++q; continue; }
                        char* ep = nullptr;
                        unsigned long long v = strtoull(hdr.c_str() + q, &ep, 10);
                        if (ep == hdr.c_str() + q) break;
                        info.shape.push_back((uint64_t)v);
                        q = (size_t)(ep - hdr.c_str());
                    }
                }
            }
            if (ds16_find_json_key(hdr, p, obj_end + 1, "data_offsets", vp) && hdr[vp] == '[') {
                size_t ea = 0;
                if (ds16_find_matching(hdr, vp, ea)) {
                    char* ep = nullptr;
                    info.off0 = strtoull(hdr.c_str() + vp + 1, &ep, 10);
                    while (ep && *ep && (*ep == ' ' || *ep == ',')) ++ep;
                    info.off1 = strtoull(ep, nullptr, 10);
                }
            }
            out[key] = std::move(info);
        }
        p = obj_end + 1;
    }
    return !out.empty();
}

static bool ds16_pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, (off_t)(offset + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}

/* ============================================================================
 * Internal Device Structures
 * ============================================================================ */

enum DS16LinFormat : uint32_t {
    DS16_LIN_BF16  = 0u,
    DS16_LIN_FP8   = 1u,
    DS16_LIN_NVFP4 = 2u
};

struct DS16Linear {
    void*    data    = nullptr; /* BF16 [N, K], FP8 [N, K], or NVFP4 [N, K/2] */
    uint8_t* bscales = nullptr; /* NVFP4 row-major UE4M3 [N, K/16] */
    float*   scales  = nullptr; /* FP32 [N] per-row scale (FP8_ROW or NVFP4 global row scale) */
    uint32_t N       = 0u;
    uint32_t K       = 0u;
    uint32_t fmt     = DS16_LIN_BF16;
};

struct DS16LayerWeights {
    const __nv_bfloat16* input_norm     = nullptr; /* [E] */
    const __nv_bfloat16* post_attn_norm = nullptr; /* [E] */
    const __nv_bfloat16* q_norm         = nullptr; /* [D] */
    const __nv_bfloat16* k_norm         = nullptr; /* [D] */
    DS16Linear qkv_proj{};                         /* [q_dim + 2*kv_dim, E] */
    DS16Linear kv_proj{};                          /* non-owning row slice [2*kv_dim, E] of qkv_proj */
    DS16Linear o_proj{};                           /* [E, q_dim] */
    DS16Linear gate_up_proj{};                     /* [2*inter, E] */
    DS16Linear down_proj{};                        /* [E, inter] */
    DS16Linear attn_conv_proj{};                   /* [conv_proj_out, E] */
    DS16Linear mlp_conv_proj{};                    /* [conv_proj_out, E] */
    const __nv_bfloat16* attn_conv_base = nullptr; /* [2, taps, E] */
    const __nv_bfloat16* mlp_conv_base  = nullptr; /* [2, taps, E] */
    __nv_bfloat16* k_ring               = nullptr; /* [ring_slots, kv_dim] (session 0 alias) */
    __nv_bfloat16* v_ring               = nullptr; /* [ring_slots, kv_dim] (session 0 alias) */
    __nv_bfloat16* k_sink               = nullptr; /* [sink_pins, kv_dim] or nullptr (session 0 alias) */
    __nv_bfloat16* v_sink               = nullptr; /* [sink_pins, kv_dim] or nullptr (session 0 alias) */
    __nv_bfloat16* k_ring_sess[DSPARK16_MAX_BATCH]{};
    __nv_bfloat16* v_ring_sess[DSPARK16_MAX_BATCH]{};
    __nv_bfloat16* k_sink_sess[DSPARK16_MAX_BATCH]{};
    __nv_bfloat16* v_sink_sess[DSPARK16_MAX_BATCH]{};
    __nv_bfloat16** d_k_ring_ptrs       = nullptr; /* [DSPARK16_MAX_BATCH] device pointer table */
    __nv_bfloat16** d_v_ring_ptrs       = nullptr;
    __nv_bfloat16** d_k_sink_ptrs       = nullptr;
    __nv_bfloat16** d_v_sink_ptrs       = nullptr;
};

struct DS16EngramDeviceDesc {
    const void*   tables[DSPARK16_ENGRAM_TABLES];    /* FP8 [slots, 256] or BF16 [slots, 256] */
    const __half* scales[DSPARK16_ENGRAM_TABLES];    /* FP16 [slots] per-row scale when FP8, else nullptr */
    uint32_t      slots[DSPARK16_ENGRAM_TABLES];
    uint64_t      seed[DSPARK16_ENGRAM_TABLES];
    uint64_t      mult[DSPARK16_ENGRAM_TABLES][DSPARK16_ENGRAM_MAX_ORD];
    const __nv_bfloat16* k_proj;                     /* [64, 256] */
    const __nv_bfloat16* k_proj_56;                  /* [64, 256] */
    float         gate_scale;
    float         gate_bias;
    float         gate_scale_56;
    float         gate_bias_56;
    uint32_t      gate_dim;
    uint32_t      is_fp8;
};

struct DS16RopeArgs {
    double freq[64]; /* FP64 inv_freq for <1e-6 RoPE phase accuracy through 512K..1M+ context */
};

static DS16RopeArgs ds16_make_rope_args(uint32_t head_dim, float theta) {
    DS16RopeArgs r{};
    const double log_theta = log((double)theta);
    const uint32_t half = head_dim >> 1;
    for (uint32_t i = 0u; i < half && i < 64u; ++i) {
        r.freq[i] = exp(-2.0 * log_theta * (double)i / (double)head_dim);
    }
    return r;
}

static __device__ __forceinline__ void ds16_rope_sincos(int64_t pos, double freq, float& sn, float& cs) {
    const double angle = (double)pos * freq;
    const double turns = rint(angle * 0.159154943091895335768883763372514362);
    const double rem   = fma(-turns, 6.283185307179586476925286766559005768, angle);
    __sincosf((float)rem, &sn, &cs);
}

static __device__ __forceinline__ float ds16_fast_silu(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

/* ============================================================================
 * On-GPU Quantization Kernels (BF16 -> FP8_ROW / FP8_FP16SCALE / NVFP4)
 * ============================================================================ */

__global__ void __launch_bounds__(256)
ds16_bf16_to_fp8_rows_kernel(
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* x = src_bf16 + (uint64_t)row * K;
    uint8_t* y = dst_fp8 + (uint64_t)row * K;

    float local_max = 0.0f;
    for (uint32_t c = threadIdx.x; c < K; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(x[c])));
    }
    __shared__ float sm[8];
    const float wmax = warp_max(local_max);
    if ((threadIdx.x & 31u) == 0u) sm[threadIdx.x >> 5] = wmax;
    __syncthreads();
    float amax = (threadIdx.x < 8u) ? sm[threadIdx.x] : 0.0f;
    amax = warp_max(amax);
    if (threadIdx.x == 0u) sm[0] = amax;
    __syncthreads();
    amax = sm[0];

    const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = __fdividef(1.0f, scale);
    if (threadIdx.x == 0u) dst_scales[row] = scale;

    for (uint32_t c = threadIdx.x; c < K; c += blockDim.x) {
        const float v = __bfloat162float(x[c]) * inv_scale;
        y[c] = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
}

/* Quantize [N, 256] BF16 WideEngram chunk -> FP8 E4M3 + FP16 per-row scale (1 warp = 1 row, 8 elems/lane) */
__global__ void __launch_bounds__(256)
ds16_engram_bf16_to_fp8_kernel(
    uint8_t* __restrict__ dst_fp8,
    __half* __restrict__ dst_scales_f16,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t N)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    if (row >= N) return;

    const uint4 v = ((const uint4*)(src_bf16 + (uint64_t)row * 256u))[lane];
    const float f0 = bf16x2_lo_f32(v.x), f1 = bf16x2_hi_f32(v.x);
    const float f2 = bf16x2_lo_f32(v.y), f3 = bf16x2_hi_f32(v.y);
    const float f4 = bf16x2_lo_f32(v.z), f5 = bf16x2_hi_f32(v.z);
    const float f6 = bf16x2_lo_f32(v.w), f7 = bf16x2_hi_f32(v.w);

    float lmax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    const float amax = warp_max(lmax);
    const __half sc_h = __float2half_rn(amax * (1.0f / 448.0f));
    const float sc = __half2float(sc_h);
    const float inv = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
    if (lane == 0u) dst_scales_f16[row] = sc_h;

    const uint32_t b0 = (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(f0 * inv, __NV_SATFINITE, __NV_E4M3);
    const uint32_t b1 = (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(f1 * inv, __NV_SATFINITE, __NV_E4M3);
    const uint32_t b2 = (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(f2 * inv, __NV_SATFINITE, __NV_E4M3);
    const uint32_t b3 = (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(f3 * inv, __NV_SATFINITE, __NV_E4M3);
    const uint32_t b4 = (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(f4 * inv, __NV_SATFINITE, __NV_E4M3);
    const uint32_t b5 = (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(f5 * inv, __NV_SATFINITE, __NV_E4M3);
    const uint32_t b6 = (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(f6 * inv, __NV_SATFINITE, __NV_E4M3);
    const uint32_t b7 = (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(f7 * inv, __NV_SATFINITE, __NV_E4M3);

    ((uint2*)(dst_fp8 + (uint64_t)row * 256u))[lane] =
        make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                   b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
}

/* On-GPU BF16 -> NVFP4 (adjacent-nibble E2M1 + row-major UE4M3 block-16 scales + per-row FP32 scale) */
__global__ void __launch_bounds__(256)
ds16_bf16_to_nvfp4_rows_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_bscales,
    float* __restrict__ dst_scales,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* x = src_bf16 + (uint64_t)row * K;

    float local_max = 0.0f;
    for (uint32_t c = threadIdx.x; c < K; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(x[c])));
    }
    __shared__ float sm[8];
    const float wmax = warp_max(local_max);
    if ((threadIdx.x & 31u) == 0u) sm[threadIdx.x >> 5] = wmax;
    __syncthreads();
    float amax = (threadIdx.x < 8u) ? sm[threadIdx.x] : 0.0f;
    amax = warp_max(amax);
    if (threadIdx.x == 0u) sm[0] = amax;
    __syncthreads();
    amax = sm[0];

    const float g_row = fmaxf(amax * (1.0f / (6.0f * 448.0f)), 1e-12f);
    if (threadIdx.x == 0u) dst_scales[row] = g_row;

    const uint32_t J = K >> 4;
    const uint4* x_u4 = (const uint4*)x;
    uint2* q_u2 = (uint2*)(dst_q + (uint64_t)row * (K >> 1));
    uint8_t* bs_row = dst_bscales + (uint64_t)row * J;

    for (uint32_t j = threadIdx.x; j < J; j += blockDim.x) {
        const uint4 xa = x_u4[2u * j + 0u];
        const uint4 xb = x_u4[2u * j + 1u];
        const float v0  = bf16x2_lo_f32(xa.x), v1  = bf16x2_hi_f32(xa.x);
        const float v2  = bf16x2_lo_f32(xa.y), v3  = bf16x2_hi_f32(xa.y);
        const float v4  = bf16x2_lo_f32(xa.z), v5  = bf16x2_hi_f32(xa.z);
        const float v6  = bf16x2_lo_f32(xa.w), v7  = bf16x2_hi_f32(xa.w);
        const float v8  = bf16x2_lo_f32(xb.x), v9  = bf16x2_hi_f32(xb.x);
        const float v10 = bf16x2_lo_f32(xb.y), v11 = bf16x2_hi_f32(xb.y);
        const float v12 = bf16x2_lo_f32(xb.z), v13 = bf16x2_hi_f32(xb.z);
        const float v14 = bf16x2_lo_f32(xb.w), v15 = bf16x2_hi_f32(xb.w);

        float bmax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                           fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                                 fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));

        const uint8_t sc_code = dev_float_to_ue4m3_rn(__fdividef(bmax, 6.0f * g_row));
        bs_row[j] = sc_code;
        const float gs = g_row * e4m3_to_f32(sc_code);
        const float inv = (gs > 0.0f) ? __fdividef(1.0f, gs) : 0.0f;

        const uint32_t b0 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v0  * inv, v1  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v2  * inv, v3  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v4  * inv, v5  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v6  * inv, v7  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v8  * inv, v9  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v10 * inv, v11 * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v12 * inv, v13 * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v14 * inv, v15 * inv), __NV_E2M1, cudaRoundNearest);

        q_u2[j] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                             b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    }
}

/* ============================================================================
 * SM121 BF16 Tensor-Core GEMM Helpers (NVFP4 / FP8_ROW / BF16, M_TILES in 1..3)
 * ============================================================================ */

template <int M_TILES>
__device__ __forceinline__ void ds16_nvfp4_mma_tile256_mt(
    float (&d)[M_TILES][4],
    const uint4& q0a, const uint4& q0b, uint32_t s0_u32,
    const uint4& q1a, const uint4& q1b, uint32_t s1_u32,
    const uint2 (&s_x)[M_TILES * 8][65], uint32_t g, uint32_t t)
{
    uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
    e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
    e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);

    auto step = [&](uint32_t q0w, uint32_t q1w, uint32_t sc0, uint32_t sc1, uint32_t p) {
        uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
        e2m1x8_scaled_to_bf16x2x4_sm121(q0w, sc0, a0_0, a2_0, a0_1, a2_1);
        e2m1x8_scaled_to_bf16x2x4_sm121(q1w, sc1, a1_0, a3_0, a1_1, a3_1);
        const uint32_t c0  = t * 16u + p * 2u;
        const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2);
        const uint32_t c1  = c0 + 1u;
        const uint32_t cs1 = c1 ^ ((c1 & 48u) >> 2);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t row = (uint32_t)mt * 8u + g;
            const uint2 xv0 = s_x[row][cs0];
            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
        }
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t row = (uint32_t)mt * 8u + g;
            const uint2 xv1 = s_x[row][cs1];
            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xv1.x, xv1.y);
        }
    };
    step(q0a.x, q1a.x, s0a, s1a, 0u);
    step(q0a.y, q1a.y, s0a, s1a, 1u);
    step(q0a.z, q1a.z, s0b, s1b, 2u);
    step(q0a.w, q1a.w, s0b, s1b, 3u);
    step(q0b.x, q1b.x, s0c, s1c, 4u);
    step(q0b.y, q1b.y, s0c, s1c, 5u);
    step(q0b.z, q1b.z, s0d, s1d, 6u);
    step(q0b.w, q1b.w, s0d, s1d, 7u);
}

/* NVFP4 SM121 BF16-TC GEMM: N_WARPS in {1 (16 rows/CTA), 2 (32 rows/CTA)}, M_TILES in {1, 2, 3}. */
template <int M_TILES, int N_WARPS>
__global__ void __launch_bounds__(N_WARPS * 32)
ds16_nvfp4_gemm_tc_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, bool add_to_out)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ uint2 s_x[M_MAX][65];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * (uint32_t)(N_WARPS * 16) + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += (uint32_t)(N_WARPS * 32)) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            s_x[tok][cs]      = make_uint2(xv.x, xv.y);
            s_x[tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        if constexpr (N_WARPS > 1) __syncthreads();
        else                       __syncwarp();
        ds16_nvfp4_mma_tile256_mt<M_TILES>(d, q0a, q0b, s0_u32, q1a, q1b, s1_u32, s_x, g, t);
        if constexpr (N_WARPS > 1) __syncthreads();
        else                       __syncwarp();
    }

    const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if (valid_r0) {
            if (tok0 < T) {
                float v = d[mt][0] * sc0;
                if (add_to_out) v += __bfloat162float(out[(uint64_t)tok0 * N + r0]);
                out[(uint64_t)tok0 * N + r0] = __float2bfloat16_rn(v);
            }
            if (tok1 < T) {
                float v = d[mt][1] * sc0;
                if (add_to_out) v += __bfloat162float(out[(uint64_t)tok1 * N + r0]);
                out[(uint64_t)tok1 * N + r0] = __float2bfloat16_rn(v);
            }
        }
        if (valid_r1) {
            if (tok0 < T) {
                float v = d[mt][2] * sc1;
                if (add_to_out) v += __bfloat162float(out[(uint64_t)tok0 * N + r1]);
                out[(uint64_t)tok0 * N + r1] = __float2bfloat16_rn(v);
            }
            if (tok1 < T) {
                float v = d[mt][3] * sc1;
                if (add_to_out) v += __bfloat162float(out[(uint64_t)tok1 * N + r1]);
                out[(uint64_t)tok1 * N + r1] = __float2bfloat16_rn(v);
            }
        }
    }
}

/* K-Split NVFP4 SM121 BF16-TC GEMM: 16 rows/CTA, K_WARPS in {2, 4} splitting K with ZERO barriers in K-loop! */
template <int M_TILES, int K_WARPS>
__global__ void __launch_bounds__(K_WARPS * 32)
ds16_nvfp4_gemm_ksplit_tc_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, bool add_to_out)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[K_WARPS][M_MAX][65];
        float s_red[K_WARPS][16][M_MAX];
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += (uint32_t)(K_WARPS * 256)) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        #pragma unroll
        for (uint32_t idx = lane; idx < (uint32_t)M_MAX * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        ds16_nvfp4_mma_tile256_mt<M_TILES>(d, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x[kw], g, t);
        __syncwarp();
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        sm.s_red[kw][g][tok0]          = d[mt][0];
        sm.s_red[kw][g][tok0 + 1u]     = d[mt][1];
        sm.s_red[kw][g + 8u][tok0]     = d[mt][2];
        sm.s_red[kw][g + 8u][tok0 + 1u]= d[mt][3];
    }
    __syncthreads();

    /* Track 42A: 100% coalesced 32-byte sector stores (lr fastest-varying, zero div/mod!) */
    const uint32_t total_out = T * 16u;
    for (uint32_t idx = tid; idx < total_out; idx += (uint32_t)(K_WARPS * 32)) {
        const uint32_t tok = idx >> 4;
        const uint32_t lr  = idx & 15u;
        const uint32_t r   = blockIdx.x * 16u + lr;
        if (r < N) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < K_WARPS; ++w) acc += sm.s_red[w][lr][tok];
            float v = acc * w_scales[r];
            if (add_to_out) v += __bfloat162float(out[(uint64_t)tok * N + r]);
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(v);
        }
    }
}

/* Fused QKV NVFP4 SM121 BF16-TC + Split: 16 rows/CTA x K_WARPS=2 (160 CTAs, zero K-loop barriers!) */
template <int M_TILES>
__global__ void __launch_bounds__(64)
ds16_nvfp4_qkv_split_tc_kernel(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t q_dim, uint32_t kv_dim, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[2][M_MAX][65];
        float s_red[2][16][M_MAX];
    } sm;

    const uint32_t N    = q_dim + 2u * kv_dim;
    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += 512u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        #pragma unroll
        for (uint32_t idx = lane; idx < (uint32_t)M_MAX * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        ds16_nvfp4_mma_tile256_mt<M_TILES>(d, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x[kw], g, t);
        __syncwarp();
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        sm.s_red[kw][g][tok0]          = d[mt][0];
        sm.s_red[kw][g][tok0 + 1u]     = d[mt][1];
        sm.s_red[kw][g + 8u][tok0]     = d[mt][2];
        sm.s_red[kw][g + 8u][tok0 + 1u]= d[mt][3];
    }
    __syncthreads();

    /* Track 42A: 100% coalesced 32-byte sector stores (lr fastest-varying, zero div/mod!) */
    const uint32_t total_out = T * 16u;
    for (uint32_t idx = tid; idx < total_out; idx += 64u) {
        const uint32_t tok = idx >> 4;
        const uint32_t lr  = idx & 15u;
        const uint32_t r   = blockIdx.x * 16u + lr;
        if (r < N) {
            const __nv_bfloat16 b = __float2bfloat16_rn((sm.s_red[0][lr][tok] + sm.s_red[1][lr][tok]) * w_scales[r]);
            if (r < q_dim) {
                q_out[(uint64_t)tok * q_dim + r] = b;
            } else if (r < q_dim + kv_dim) {
                k_out[(uint64_t)tok * kv_dim + (r - q_dim)] = b;
            } else {
                v_out[(uint64_t)tok * kv_dim + (r - q_dim - kv_dim)] = b;
            }
        }
    }
}

/* Fused MLP Gate+Up NVFP4 SM121 BF16-TC + SwiGLU (64 rows/CTA = 4 warps sharing double-buffered s_x -> 96 CTAs = 2 waves!) */
template <int M_TILES>
__global__ void __launch_bounds__(128)
ds16_nvfp4_gate_up_swiglu_tc_kernel(
    __nv_bfloat16* __restrict__ mlp_mid_out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t inter, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ uint2 s_x[2][M_MAX][65];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 64u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < inter);
    const bool valid_r1 = (r1 < inter);
    const uint32_t u0 = r0 + inter;
    const uint32_t u1 = r1 + inter;

    float dg[M_TILES][4], du[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        dg[mt][0] = dg[mt][1] = dg[mt][2] = dg[mt][3] = 0.0f;
        du[mt][0] = du[mt][1] = du[mt][2] = du[mt][3] = 0.0f;
    }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();
    const uint32_t n_kt = K >> 8;

    auto load_sx = [&](uint32_t buf, uint32_t k0) __attribute__((always_inline)) {
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            s_x[buf][tok][cs]      = make_uint2(xv.x, xv.y);
            s_x[buf][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
    };

    uint4 g0a = make_uint4(0u, 0u, 0u, 0u), g0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 g1a = make_uint4(0u, 0u, 0u, 0u), g1b = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sg0 = 0u, sg1 = 0u;

    if (n_kt > 0u) {
        const uint32_t k_lane = t * 64u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, g0a, g0b);
            sg0 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, g1a, g1b);
            sg1 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        load_sx(0u, 0u);
        __syncthreads();
    }

    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t cur    = kt & 1u;
        const uint32_t nxt    = cur ^ 1u;
        const uint32_t k_lane = (kt << 8) + t * 64u;

        /* Overlap UP weight DRAM loads with GATE TC MMAs! */
        uint4 u0a = make_uint4(0u, 0u, 0u, 0u), u0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1a = make_uint4(0u, 0u, 0u, 0u), u1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t su0 = 0u, su1 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)u0 * rb + (k_lane >> 1), pol, u0a, u0b);
            su0 = ld_nc_u32(w_bscales + (uint64_t)u0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)u1 * rb + (k_lane >> 1), pol, u1a, u1b);
            su1 = ld_nc_u32(w_bscales + (uint64_t)u1 * J + (k_lane >> 4));
        }

        ds16_nvfp4_mma_tile256_mt<M_TILES>(dg, g0a, g0b, sg0, g1a, g1b, sg1, s_x[cur], g, t);

        /* Overlap NEXT GATE weight loads + NEXT s_x with UP TC MMAs! */
        if (kt + 1u < n_kt) {
            const uint32_t k_next = (kt + 1u) << 8;
            const uint32_t k_lnxt = k_next + t * 64u;
            if (valid_r0) {
                ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lnxt >> 1), pol, g0a, g0b);
                sg0 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lnxt >> 4));
            }
            if (valid_r1) {
                ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lnxt >> 1), pol, g1a, g1b);
                sg1 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lnxt >> 4));
            }
            load_sx(nxt, k_next);
        }

        ds16_nvfp4_mma_tile256_mt<M_TILES>(du, u0a, u0b, su0, u1a, u1b, su1, s_x[cur], g, t);
        if (kt + 1u < n_kt) __syncthreads();
    }

    const float scg0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float scg1 = valid_r1 ? w_scales[r1] : 0.0f;
    const float scu0 = valid_r0 ? w_scales[u0] : 0.0f;
    const float scu1 = valid_r1 ? w_scales[u1] : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if (valid_r0) {
            if (tok0 < T) mlp_mid_out[(uint64_t)tok0 * inter + r0] = __float2bfloat16_rn(ds16_fast_silu(dg[mt][0] * scg0) * (du[mt][0] * scu0));
            if (tok1 < T) mlp_mid_out[(uint64_t)tok1 * inter + r0] = __float2bfloat16_rn(ds16_fast_silu(dg[mt][1] * scg0) * (du[mt][1] * scu0));
        }
        if (valid_r1) {
            if (tok0 < T) mlp_mid_out[(uint64_t)tok0 * inter + r1] = __float2bfloat16_rn(ds16_fast_silu(dg[mt][2] * scg1) * (du[mt][2] * scu1));
            if (tok1 < T) mlp_mid_out[(uint64_t)tok1 * inter + r1] = __float2bfloat16_rn(ds16_fast_silu(dg[mt][3] * scg1) * (du[mt][3] * scu1));
        }
    }
}

/* K-Split FP8_ROW/BF16 SM121 BF16-TC GEMM: 16 rows/CTA x K_WARPS=4 (saturates GB10 for N=256/512!) */
template <int M_TILES, bool IS_FP8, int K_WARPS>
__global__ void __launch_bounds__(K_WARPS * 32)
ds16_dense_gemm_ksplit_tc_kernel(
    __nv_bfloat16* __restrict__ out,
    const void* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, bool add_to_out)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[K_WARPS][M_MAX][33];
        float s_red[K_WARPS][16][M_MAX];
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    for (uint32_t k0 = kw * 128u; k0 < K; k0 += (uint32_t)(K_WARPS * 128)) {
        #pragma unroll
        for (uint32_t idx = lane; idx < (uint32_t)M_MAX * 16u; idx += 32u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c   = (idx & 15u) << 1;
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][c]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][c + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();

        if constexpr (IS_FP8) {
            const uint8_t* w8 = (const uint8_t*)w_data;
            #pragma unroll
            for (uint32_t step = 0u; step < 8u; ++step) {
                const uint32_t k_off = k0 + step * 16u + t * 4u;
                uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
                if (valid_r0) {
                    const uint32_t qw0 = *(const uint32_t*)(w8 + (uint64_t)r0 * K + k_off);
                    e4m3x4_to_bf16x2x2_sm121(qw0, a0, a2);
                }
                if (valid_r1) {
                    const uint32_t qw1 = *(const uint32_t*)(w8 + (uint64_t)r1 * K + k_off);
                    e4m3x4_to_bf16x2x2_sm121(qw1, a1, a3);
                }
                const uint32_t xc = step * 4u + t;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint2 xv = sm.s_x[kw][(uint32_t)mt * 8u + g][xc];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                }
            }
        } else {
            const __nv_bfloat16* w16 = (const __nv_bfloat16*)w_data;
            #pragma unroll
            for (uint32_t step = 0u; step < 8u; ++step) {
                const uint32_t k_off = k0 + step * 16u + t * 4u;
                uint2 wv0 = make_uint2(0u, 0u), wv1 = make_uint2(0u, 0u);
                if (valid_r0) wv0 = *(const uint2*)(w16 + (uint64_t)r0 * K + k_off);
                if (valid_r1) wv1 = *(const uint2*)(w16 + (uint64_t)r1 * K + k_off);
                const uint32_t xc = step * 4u + t;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint2 xv = sm.s_x[kw][(uint32_t)mt * 8u + g][xc];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                                          wv0.x, wv1.x, wv0.y, wv1.y, xv.x, xv.y);
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        sm.s_red[kw][g][tok0]          = d[mt][0];
        sm.s_red[kw][g][tok0 + 1u]     = d[mt][1];
        sm.s_red[kw][g + 8u][tok0]     = d[mt][2];
        sm.s_red[kw][g + 8u][tok0 + 1u]= d[mt][3];
    }
    __syncthreads();

    const uint32_t total_out = 16u * T;
    for (uint32_t idx = tid; idx < total_out; idx += (uint32_t)(K_WARPS * 32)) {
        const uint32_t lr  = idx / T;
        const uint32_t tok = idx % T;
        const uint32_t r   = blockIdx.x * 16u + lr;
        if (r < N) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < K_WARPS; ++w) acc += sm.s_red[w][lr][tok];
            float v = IS_FP8 ? (acc * w_scales[r]) : acc;
            if (add_to_out) v += __bfloat162float(out[(uint64_t)tok * N + r]);
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(v);
        }
    }
}

/* FP8_ROW & BF16 SM121 BF16-TC GEMM (for FP8 mode, BF16 parity mode, and sel_hidden_proj) */
template <int M_TILES, bool IS_FP8>
__global__ void __launch_bounds__(64)
ds16_dense_gemm_tc_kernel(
    __nv_bfloat16* __restrict__ out,
    const void* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, bool add_to_out)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ uint2 s_x[M_MAX][33]; /* K_TILE = 128 BF16s = 32 uint2s (+1 bank pad) */

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 32u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        /* Load 128 BF16s per token into s_x[tok][0..31] */
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 16u; idx += 64u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c   = (idx & 15u) << 1;
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            s_x[tok][c]      = make_uint2(xv.x, xv.y);
            s_x[tok][c + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncthreads();

        /* Each lane t in 0..3 handles 32 K-elements (8 K-steps of 4 = 2 mma.m16n8k16 tiles of k=16) */
        if constexpr (IS_FP8) {
            const uint8_t* w8 = (const uint8_t*)w_data;
            /* 128 K-elements -> 8 mma k16 tiles; lane t loads K = k0 + step*16 + t*4 (4 bytes/step) */
            #pragma unroll
            for (uint32_t step = 0u; step < 8u; ++step) {
                const uint32_t k_off = k0 + step * 16u + t * 4u;
                uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
                if (valid_r0) {
                    const uint32_t qw0 = *(const uint32_t*)(w8 + (uint64_t)r0 * K + k_off);
                    e4m3x4_to_bf16x2x2_sm121(qw0, a0, a2);
                }
                if (valid_r1) {
                    const uint32_t qw1 = *(const uint32_t*)(w8 + (uint64_t)r1 * K + k_off);
                    e4m3x4_to_bf16x2x2_sm121(qw1, a1, a3);
                }
                const uint32_t xc = step * 4u + t;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint2 xv = s_x[(uint32_t)mt * 8u + g][xc];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                }
            }
        } else {
            const __nv_bfloat16* w16 = (const __nv_bfloat16*)w_data;
            #pragma unroll
            for (uint32_t step = 0u; step < 8u; ++step) {
                const uint32_t k_off = k0 + step * 16u + t * 4u;
                uint2 wv0 = make_uint2(0u, 0u), wv1 = make_uint2(0u, 0u);
                if (valid_r0) wv0 = *(const uint2*)(w16 + (uint64_t)r0 * K + k_off);
                if (valid_r1) wv1 = *(const uint2*)(w16 + (uint64_t)r1 * K + k_off);
                const uint32_t xc = step * 4u + t;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint2 xv = s_x[(uint32_t)mt * 8u + g][xc];
                    mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                                          wv0.x, wv1.x, wv0.y, wv1.y, xv.x, xv.y);
                }
            }
        }
        __syncthreads();
    }

    const float sc0 = (IS_FP8 && valid_r0) ? w_scales[r0] : 1.0f;
    const float sc1 = (IS_FP8 && valid_r1) ? w_scales[r1] : 1.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if (valid_r0) {
            if (tok0 < T) {
                float v = d[mt][0] * sc0;
                if (add_to_out) v += __bfloat162float(out[(uint64_t)tok0 * N + r0]);
                out[(uint64_t)tok0 * N + r0] = __float2bfloat16_rn(v);
            }
            if (tok1 < T) {
                float v = d[mt][1] * sc0;
                if (add_to_out) v += __bfloat162float(out[(uint64_t)tok1 * N + r0]);
                out[(uint64_t)tok1 * N + r0] = __float2bfloat16_rn(v);
            }
        }
        if (valid_r1) {
            if (tok0 < T) {
                float v = d[mt][2] * sc1;
                if (add_to_out) v += __bfloat162float(out[(uint64_t)tok0 * N + r1]);
                out[(uint64_t)tok0 * N + r1] = __float2bfloat16_rn(v);
            }
            if (tok1 < T) {
                float v = d[mt][3] * sc1;
                if (add_to_out) v += __bfloat162float(out[(uint64_t)tok1 * N + r1]);
                out[(uint64_t)tok1 * N + r1] = __float2bfloat16_rn(v);
            }
        }
    }
}

/* ============================================================================
 * Compact Draft lm_head Fused Stage-1 Top-K Kernels (NVFP4 / FP8 / BF16)
 * Reads lm_head weights ONCE across all gamma <= 23 draft slots!
 * ============================================================================ */

template <int M_TILES>
__global__ void __launch_bounds__(128, 4)
ds16_nvfp4_lm_head_topk_tc_kernel(
    float* __restrict__ stage_vals,    /* [T, gridDim.x, top_k] */
    int32_t* __restrict__ stage_ids,   /* [T, gridDim.x, top_k] */
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t V, uint32_t K, uint32_t top_k)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[M_MAX][65];
        float s_log[M_MAX][64];
    } sm;
    __shared__ float   s_topv[M_MAX][DSPARK16_MAX_TOPK];
    __shared__ int32_t s_topi[M_MAX][DSPARK16_MAX_TOPK];
    __shared__ float   s_minv[M_MAX];
    __shared__ uint32_t s_mini[M_MAX];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5; /* 4 warps = 64 vocab rows/tile sharing 1 s_x! */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    for (uint32_t idx = tid; idx < (uint32_t)M_MAX * top_k; idx += 128u) {
        const uint32_t tok = idx / top_k;
        const uint32_t c   = idx % top_k;
        s_topv[tok][c] = -INFINITY;
        s_topi[tok][c] = -1;
    }
    if (tid < (uint32_t)M_MAX) {
        s_minv[tid] = -INFINITY;
        s_mini[tid] = 0u;
    }
    __syncthreads();

    const uint32_t n_tiles = (V + 63u) >> 6;
    const uint32_t t_start = (blockIdx.x * n_tiles) / gridDim.x;
    const uint32_t t_end   = ((blockIdx.x + 1u) * n_tiles) / gridDim.x;

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t tile = t_start; tile < t_end; ++tile) {
        const uint32_t r_base = tile * 64u;
        const uint32_t r0 = r_base + nw * 16u + g;
        const uint32_t r1 = r0 + 8u;
        const bool valid_r0 = (r0 < V);
        const bool valid_r1 = (r1 < V);

        float d[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

        for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
            const uint32_t k_lane = k0 + t * 64u;
            uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s0_u32 = 0u, s1_u32 = 0u;
            if (valid_r0) {
                ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
                s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
            }
            if (valid_r1) {
                ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
                s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
            }
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 128u) {
                const uint32_t tok = idx >> 5;
                const uint32_t c   = (idx & 31u) << 1;
                const uint32_t cs  = c ^ ((c & 48u) >> 2);
                const uint4 xv = (tok < T)
                    ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                    : make_uint4(0u, 0u, 0u, 0u);
                sm.s_x[tok][cs]      = make_uint2(xv.x, xv.y);
                sm.s_x[tok][cs + 1u] = make_uint2(xv.z, xv.w);
            }
            __syncthreads();
            ds16_nvfp4_mma_tile256_mt<M_TILES>(d, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x, g, t);
            __syncthreads();
        }

        const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
        const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
        const uint32_t lr0 = nw * 16u + g;
        const uint32_t lr1 = lr0 + 8u;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            if (tok0 < T) {
                sm.s_log[tok0][lr0] = valid_r0 ? (d[mt][0] * sc0) : -INFINITY;
                sm.s_log[tok0][lr1] = valid_r1 ? (d[mt][2] * sc1) : -INFINITY;
            }
            if (tok1 < T) {
                sm.s_log[tok1][lr0] = valid_r0 ? (d[mt][1] * sc0) : -INFINITY;
                sm.s_log[tok1][lr1] = valid_r1 ? (d[mt][3] * sc1) : -INFINITY;
            }
        }
        __syncthreads();

        if (tid < T) {
            float cur_min = s_minv[tid];
            uint32_t cur_mi = s_mini[tid];
            for (uint32_t lr = 0u; lr < 64u; ++lr) {
                const float v = sm.s_log[tid][lr];
                if (v > cur_min) {
                    s_topv[tid][cur_mi] = v;
                    s_topi[tid][cur_mi] = (int32_t)(r_base + lr);
                    float nm = s_topv[tid][0];
                    uint32_t ni = 0u;
                    for (uint32_t c = 1u; c < top_k; ++c) {
                        if (s_topv[tid][c] < nm) {
                            nm = s_topv[tid][c];
                            ni = c;
                        }
                    }
                    cur_min = nm;
                    cur_mi  = ni;
                }
            }
            s_minv[tid] = cur_min;
            s_mini[tid] = cur_mi;
        }
        __syncthreads();
    }

    for (uint32_t idx = tid; idx < T * top_k; idx += 128u) {
        const uint32_t tok = idx / top_k;
        const uint32_t c   = idx % top_k;
        const uint64_t out_off = ((uint64_t)tok * gridDim.x + blockIdx.x) * top_k + c;
        stage_vals[out_off] = s_topv[tok][c];
        stage_ids[out_off]  = s_topi[tok][c];
    }
}

template <int M_TILES, bool IS_FP8>
__global__ void __launch_bounds__(64)
ds16_dense_lm_head_topk_tc_kernel(
    float* __restrict__ stage_vals,
    int32_t* __restrict__ stage_ids,
    const void* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t V, uint32_t K, uint32_t top_k)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ uint2   s_x[M_MAX][33];
    __shared__ float   s_log[M_MAX][32];
    __shared__ float   s_topv[M_MAX][DSPARK16_MAX_TOPK];
    __shared__ int32_t s_topi[M_MAX][DSPARK16_MAX_TOPK];
    __shared__ float   s_minv[M_MAX];
    __shared__ uint32_t s_mini[M_MAX];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    for (uint32_t idx = tid; idx < (uint32_t)M_MAX * top_k; idx += 64u) {
        const uint32_t tok = idx / top_k;
        const uint32_t c   = idx % top_k;
        s_topv[tok][c] = -INFINITY;
        s_topi[tok][c] = -1;
    }
    if (tid < (uint32_t)M_MAX) {
        s_minv[tid] = -INFINITY;
        s_mini[tid] = 0u;
    }
    __syncthreads();

    const uint32_t n_tiles = (V + 31u) >> 5;
    const uint32_t t_start = (blockIdx.x * n_tiles) / gridDim.x;
    const uint32_t t_end   = ((blockIdx.x + 1u) * n_tiles) / gridDim.x;

    for (uint32_t tile = t_start; tile < t_end; ++tile) {
        const uint32_t r_base = tile * 32u;
        const uint32_t r0 = r_base + nw * 16u + g;
        const uint32_t r1 = r0 + 8u;
        const bool valid_r0 = (r0 < V);
        const bool valid_r1 = (r1 < V);

        float d[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 16u; idx += 64u) {
                const uint32_t tok = idx >> 4;
                const uint32_t c   = (idx & 15u) << 1;
                const uint4 xv = (tok < T)
                    ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                    : make_uint4(0u, 0u, 0u, 0u);
                s_x[tok][c]      = make_uint2(xv.x, xv.y);
                s_x[tok][c + 1u] = make_uint2(xv.z, xv.w);
            }
            __syncthreads();
            if constexpr (IS_FP8) {
                const uint8_t* w8 = (const uint8_t*)w_data;
                #pragma unroll 2
                for (uint32_t step = 0u; step < 8u; ++step) {
                    const uint32_t k_off = k0 + step * 16u + t * 4u;
                    uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
                    if (valid_r0) e4m3x4_to_bf16x2x2_sm121(*(const uint32_t*)(w8 + (uint64_t)r0 * K + k_off), a0, a2);
                    if (valid_r1) e4m3x4_to_bf16x2x2_sm121(*(const uint32_t*)(w8 + (uint64_t)r1 * K + k_off), a1, a3);
                    const uint32_t xc = step * 4u + t;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint2 xv = s_x[(uint32_t)mt * 8u + g][xc];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
            } else {
                const __nv_bfloat16* w16 = (const __nv_bfloat16*)w_data;
                #pragma unroll 2
                for (uint32_t step = 0u; step < 8u; ++step) {
                    const uint32_t k_off = k0 + step * 16u + t * 4u;
                    uint2 wv0 = make_uint2(0u, 0u), wv1 = make_uint2(0u, 0u);
                    if (valid_r0) wv0 = *(const uint2*)(w16 + (uint64_t)r0 * K + k_off);
                    if (valid_r1) wv1 = *(const uint2*)(w16 + (uint64_t)r1 * K + k_off);
                    const uint32_t xc = step * 4u + t;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint2 xv = s_x[(uint32_t)mt * 8u + g][xc];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                                              wv0.x, wv1.x, wv0.y, wv1.y, xv.x, xv.y);
                    }
                }
            }
            __syncthreads();
        }

        const float sc0 = (IS_FP8 && valid_r0) ? w_scales[r0] : 1.0f;
        const float sc1 = (IS_FP8 && valid_r1) ? w_scales[r1] : 1.0f;
        const uint32_t lr0 = nw * 16u + g;
        const uint32_t lr1 = lr0 + 8u;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            if (tok0 < T) {
                s_log[tok0][lr0] = valid_r0 ? (d[mt][0] * sc0) : -INFINITY;
                s_log[tok0][lr1] = valid_r1 ? (d[mt][2] * sc1) : -INFINITY;
            }
            if (tok1 < T) {
                s_log[tok1][lr0] = valid_r0 ? (d[mt][1] * sc0) : -INFINITY;
                s_log[tok1][lr1] = valid_r1 ? (d[mt][3] * sc1) : -INFINITY;
            }
        }
        __syncthreads();

        if (tid < T) {
            float cur_min = s_minv[tid];
            uint32_t cur_mi = s_mini[tid];
            for (uint32_t lr = 0u; lr < 32u; ++lr) {
                const float v = s_log[tid][lr];
                if (v > cur_min) {
                    s_topv[tid][cur_mi] = v;
                    s_topi[tid][cur_mi] = (int32_t)(r_base + lr);
                    float nm = s_topv[tid][0];
                    uint32_t ni = 0u;
                    for (uint32_t c = 1u; c < top_k; ++c) {
                        if (s_topv[tid][c] < nm) {
                            nm = s_topv[tid][c];
                            ni = c;
                        }
                    }
                    cur_min = nm;
                    cur_mi  = ni;
                }
            }
            s_minv[tid] = cur_min;
            s_mini[tid] = cur_mi;
        }
        __syncthreads();
    }

    for (uint32_t idx = tid; idx < T * top_k; idx += 64u) {
        const uint32_t tok = idx / top_k;
        const uint32_t c   = idx % top_k;
        const uint64_t out_off = ((uint64_t)tok * gridDim.x + blockIdx.x) * top_k + c;
        stage_vals[out_off] = s_topv[tok][c];
        stage_ids[out_off]  = s_topi[tok][c];
    }
}

/* ============================================================================
 * Fast SM121 FP8 E4M3 Tensor Core Kernels (256-bit ld_evict_first, K%128==0)
 * ============================================================================ */

template <int M_TILES>
__device__ __forceinline__ void ds16_fp8_mma_tile128_mt(
    float (&d)[M_TILES][4],
    const uint4& q0a, const uint4& q0b,
    const uint4& q1a, const uint4& q1b,
    const uint2 (&s_x)[M_TILES * 8][33], uint32_t g, uint32_t t)
{
    auto step = [&](uint32_t q0w, uint32_t q1w, uint32_t p) {
        uint32_t a0, a2, a1, a3;
        e4m3x4_to_bf16x2x2_sm121(q0w, a0, a2);
        e4m3x4_to_bf16x2x2_sm121(q1w, a1, a3);
        const uint32_t xc = t * 8u + p;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint2 xv = s_x[(uint32_t)mt * 8u + g][xc];
            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
        }
    };
    step(q0a.x, q1a.x, 0u);
    step(q0a.y, q1a.y, 1u);
    step(q0a.z, q1a.z, 2u);
    step(q0a.w, q1a.w, 3u);
    step(q0b.x, q1b.x, 4u);
    step(q0b.y, q1b.y, 5u);
    step(q0b.z, q1b.z, 6u);
    step(q0b.w, q1b.w, 7u);
}

/* Track 42A: Bank-conflict-free XOR-swizzled FP8 tile128 MMA (cs = xc ^ ((xc & 16u) >> 2)):
 * Eliminates the 2-way LDS.64 bank conflict between t=0/2 and t=1/3 on stride-33 s_x! */
template <int M_TILES>
__device__ __forceinline__ void ds16_fp8_mma_tile128_mt_swz(
    float (&d)[M_TILES][4],
    const uint4& q0a, const uint4& q0b,
    const uint4& q1a, const uint4& q1b,
    const uint2 (&s_x)[M_TILES * 8][33], uint32_t g, uint32_t t)
{
    auto step = [&](uint32_t q0w, uint32_t q1w, uint32_t p) {
        uint32_t a0, a2, a1, a3;
        e4m3x4_to_bf16x2x2_sm121(q0w, a0, a2);
        e4m3x4_to_bf16x2x2_sm121(q1w, a1, a3);
        const uint32_t xc = t * 8u + p;
        const uint32_t cs = xc ^ ((xc & 16u) >> 2);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint2 xv = s_x[(uint32_t)mt * 8u + g][cs];
            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
        }
    };
    step(q0a.x, q1a.x, 0u);
    step(q0a.y, q1a.y, 1u);
    step(q0a.z, q1a.z, 2u);
    step(q0a.w, q1a.w, 3u);
    step(q0b.x, q1b.x, 4u);
    step(q0b.y, q1b.y, 5u);
    step(q0b.z, q1b.z, 6u);
    step(q0b.w, q1b.w, 7u);
}

template <int M_TILES, int K_WARPS>
__global__ void __launch_bounds__(K_WARPS * 32)
ds16_fp8_gemm_ksplit_tc_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, bool add_to_out)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[K_WARPS][M_MAX][33];
        float s_red[K_WARPS][16][M_MAX];
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t pol = l2_evict_first_policy();
    const uint32_t k_stride = (uint32_t)(K_WARPS * 128);

    uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
    uint32_t k0 = kw * 128u;
    if (k0 < K) {
        const uint32_t k_lane = k0 + t * 32u;
        if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_lane, pol, q0a, q0b);
        if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_lane, pol, q1a, q1b);
    }

    for (; k0 < K; k0 += k_stride) {
        #pragma unroll
        for (uint32_t idx = lane; idx < (uint32_t)M_MAX * 16u; idx += 32u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c   = (idx & 15u) << 1;
            const uint32_t cs  = c ^ ((c & 16u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        uint4 n0a = make_uint4(0u, 0u, 0u, 0u), n0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 n1a = make_uint4(0u, 0u, 0u, 0u), n1b = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t kn = k0 + k_stride;
        if (kn < K) {
            const uint32_t k_ln = kn + t * 32u;
            if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_ln, pol, n0a, n0b);
            if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_ln, pol, n1a, n1b);
        }
        ds16_fp8_mma_tile128_mt_swz<M_TILES>(d, q0a, q0b, q1a, q1b, sm.s_x[kw], g, t);
        q0a = n0a; q0b = n0b; q1a = n1a; q1b = n1b;
        __syncwarp();
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        sm.s_red[kw][g][tok0]           = d[mt][0];
        sm.s_red[kw][g][tok0 + 1u]      = d[mt][1];
        sm.s_red[kw][g + 8u][tok0]      = d[mt][2];
        sm.s_red[kw][g + 8u][tok0 + 1u] = d[mt][3];
    }
    __syncthreads();

    /* Track 42A: 100% coalesced 32-byte sector stores (lr fastest-varying, zero div/mod!) */
    const uint32_t total_out = T * 16u;
    for (uint32_t idx = tid; idx < total_out; idx += (uint32_t)(K_WARPS * 32)) {
        const uint32_t tok = idx >> 4;
        const uint32_t lr  = idx & 15u;
        const uint32_t r   = blockIdx.x * 16u + lr;
        if (r < N) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < K_WARPS; ++w) acc += sm.s_red[w][lr][tok];
            float v = acc * w_scales[r];
            if (add_to_out) v += __bfloat162float(out[(uint64_t)tok * N + r]);
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(v);
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(64)
ds16_fp8_qkv_split_tc_kernel(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t q_dim, uint32_t kv_dim, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[2][M_MAX][33];
        float s_red[2][16][M_MAX];
    } sm;

    const uint32_t N    = q_dim + 2u * kv_dim;
    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t pol = l2_evict_first_policy();

    if constexpr (M_TILES == 1) {
        for (uint32_t k0 = kw * 128u; k0 < K; k0 += 256u) {
            const uint32_t k_lane = k0 + t * 32u;
            uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
            if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_lane, pol, q0a, q0b);
            if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_lane, pol, q1a, q1b);
            #pragma unroll
            for (uint32_t idx = lane; idx < (uint32_t)M_MAX * 16u; idx += 32u) {
                const uint32_t tok = idx >> 4;
                const uint32_t c   = (idx & 15u) << 1;
                const uint32_t cs  = c ^ ((c & 16u) >> 2);
                const uint4 xv = (tok < T)
                    ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                    : make_uint4(0u, 0u, 0u, 0u);
                sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
                sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
            }
            __syncwarp();
            ds16_fp8_mma_tile128_mt_swz<M_TILES>(d, q0a, q0b, q1a, q1b, sm.s_x[kw], g, t);
            __syncwarp();
        }
    } else {
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t k0 = kw * 128u;
        if (k0 < K) {
            const uint32_t k_lane = k0 + t * 32u;
            if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_lane, pol, q0a, q0b);
            if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_lane, pol, q1a, q1b);
        }

        for (; k0 < K; k0 += 256u) {
            #pragma unroll
            for (uint32_t idx = lane; idx < (uint32_t)M_MAX * 16u; idx += 32u) {
                const uint32_t tok = idx >> 4;
                const uint32_t c   = (idx & 15u) << 1;
                const uint32_t cs  = c ^ ((c & 16u) >> 2);
                const uint4 xv = (tok < T)
                    ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                    : make_uint4(0u, 0u, 0u, 0u);
                sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
                sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
            }
            __syncwarp();
            uint4 n0a = make_uint4(0u, 0u, 0u, 0u), n0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 n1a = make_uint4(0u, 0u, 0u, 0u), n1b = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t kn = k0 + 256u;
            if (kn < K) {
                const uint32_t k_ln = kn + t * 32u;
                if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_ln, pol, n0a, n0b);
                if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_ln, pol, n1a, n1b);
            }
            ds16_fp8_mma_tile128_mt_swz<M_TILES>(d, q0a, q0b, q1a, q1b, sm.s_x[kw], g, t);
            q0a = n0a; q0b = n0b; q1a = n1a; q1b = n1b;
            __syncwarp();
        }
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        sm.s_red[kw][g][tok0]           = d[mt][0];
        sm.s_red[kw][g][tok0 + 1u]      = d[mt][1];
        sm.s_red[kw][g + 8u][tok0]      = d[mt][2];
        sm.s_red[kw][g + 8u][tok0 + 1u] = d[mt][3];
    }
    __syncthreads();

    /* Track 42A: 100% coalesced 32-byte sector stores (lr fastest-varying, zero div/mod!) */
    const uint32_t total_out = T * 16u;
    for (uint32_t idx = tid; idx < total_out; idx += 64u) {
        const uint32_t tok = idx >> 4;
        const uint32_t lr  = idx & 15u;
        const uint32_t r   = blockIdx.x * 16u + lr;
        if (r < N) {
            const __nv_bfloat16 b = __float2bfloat16_rn((sm.s_red[0][lr][tok] + sm.s_red[1][lr][tok]) * w_scales[r]);
            if (r < q_dim) {
                q_out[(uint64_t)tok * q_dim + r] = b;
            } else if (r < q_dim + kv_dim) {
                k_out[(uint64_t)tok * kv_dim + (r - q_dim)] = b;
            } else {
                v_out[(uint64_t)tok * kv_dim + (r - q_dim - kv_dim)] = b;
            }
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(128, 1)
ds16_fp8_gate_up_swiglu_tc_kernel(
    __nv_bfloat16* __restrict__ mlp_mid_out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t inter, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ uint2 s_x[M_MAX][33];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 64u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < inter);
    const bool valid_r1 = (r1 < inter);
    const uint32_t u0 = r0 + inter;
    const uint32_t u1 = r1 + inter;

    float dg[M_TILES][4], du[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        dg[mt][0] = dg[mt][1] = dg[mt][2] = dg[mt][3] = 0.0f;
        du[mt][0] = du[mt][1] = du[mt][2] = du[mt][3] = 0.0f;
    }

    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 g0a = make_uint4(0u, 0u, 0u, 0u), g0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 g1a = make_uint4(0u, 0u, 0u, 0u), g1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_lane, pol, g0a, g0b);
        if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_lane, pol, g1a, g1b);
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 16u; idx += 128u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c   = (idx & 15u) << 1;
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            s_x[tok][c]      = make_uint2(xv.x, xv.y);
            s_x[tok][c + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncthreads();
        uint4 u0a = make_uint4(0u, 0u, 0u, 0u), u0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1a = make_uint4(0u, 0u, 0u, 0u), u1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)u0 * K + k_lane, pol, u0a, u0b);
        if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)u1 * K + k_lane, pol, u1a, u1b);
        ds16_fp8_mma_tile128_mt<M_TILES>(dg, g0a, g0b, g1a, g1b, s_x, g, t);
        ds16_fp8_mma_tile128_mt<M_TILES>(du, u0a, u0b, u1a, u1b, s_x, g, t);
        __syncthreads();
    }

    const float scg0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float scg1 = valid_r1 ? w_scales[r1] : 0.0f;
    const float scu0 = valid_r0 ? w_scales[u0] : 0.0f;
    const float scu1 = valid_r1 ? w_scales[u1] : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if (valid_r0) {
            if (tok0 < T) mlp_mid_out[(uint64_t)tok0 * inter + r0] = __float2bfloat16_rn(ds16_fast_silu(dg[mt][0] * scg0) * (du[mt][0] * scu0));
            if (tok1 < T) mlp_mid_out[(uint64_t)tok1 * inter + r0] = __float2bfloat16_rn(ds16_fast_silu(dg[mt][1] * scg0) * (du[mt][1] * scu0));
        }
        if (valid_r1) {
            if (tok0 < T) mlp_mid_out[(uint64_t)tok0 * inter + r1] = __float2bfloat16_rn(ds16_fast_silu(dg[mt][2] * scg1) * (du[mt][2] * scu1));
            if (tok1 < T) mlp_mid_out[(uint64_t)tok1 * inter + r1] = __float2bfloat16_rn(ds16_fast_silu(dg[mt][3] * scg1) * (du[mt][3] * scu1));
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(128, 1)
ds16_fp8_lm_head_topk_tc_kernel(
    float* __restrict__ stage_vals,
    int32_t* __restrict__ stage_ids,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t V, uint32_t K, uint32_t top_k)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ uint2   s_x[M_MAX][33];
    __shared__ float   s_log[M_MAX][64];
    __shared__ float   s_topv[M_MAX][DSPARK16_MAX_TOPK];
    __shared__ int32_t s_topi[M_MAX][DSPARK16_MAX_TOPK];
    __shared__ float   s_minv[M_MAX];
    __shared__ uint32_t s_mini[M_MAX];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    for (uint32_t idx = tid; idx < (uint32_t)M_MAX * top_k; idx += 128u) {
        const uint32_t tok = idx / top_k;
        const uint32_t c   = idx % top_k;
        s_topv[tok][c] = -INFINITY;
        s_topi[tok][c] = -1;
    }
    if (tid < (uint32_t)M_MAX) {
        s_minv[tid] = -INFINITY;
        s_mini[tid] = 0u;
    }
    __syncthreads();

    const uint32_t n_tiles = (V + 63u) >> 6;
    const uint32_t t_start = (blockIdx.x * n_tiles) / gridDim.x;
    const uint32_t t_end   = ((blockIdx.x + 1u) * n_tiles) / gridDim.x;
    const uint64_t pol     = l2_evict_first_policy();

    for (uint32_t tile = t_start; tile < t_end; ++tile) {
        const uint32_t r_base = tile * 64u;
        const uint32_t r0 = r_base + nw * 16u + g;
        const uint32_t r1 = r0 + 8u;
        const bool valid_r0 = (r0 < V);
        const bool valid_r1 = (r1 < V);

        float d[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

        for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
            const uint32_t k_lane = k0 + t * 32u;
            uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
            if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_lane, pol, q0a, q0b);
            if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_lane, pol, q1a, q1b);
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 16u; idx += 128u) {
                const uint32_t tok = idx >> 4;
                const uint32_t c   = (idx & 15u) << 1;
                const uint4 xv = (tok < T)
                    ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                    : make_uint4(0u, 0u, 0u, 0u);
                s_x[tok][c]      = make_uint2(xv.x, xv.y);
                s_x[tok][c + 1u] = make_uint2(xv.z, xv.w);
            }
            __syncthreads();
            ds16_fp8_mma_tile128_mt<M_TILES>(d, q0a, q0b, q1a, q1b, s_x, g, t);
            __syncthreads();
        }

        const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
        const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
        const uint32_t lr0 = nw * 16u + g;
        const uint32_t lr1 = lr0 + 8u;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            if (tok0 < T) {
                s_log[tok0][lr0] = valid_r0 ? (d[mt][0] * sc0) : -INFINITY;
                s_log[tok0][lr1] = valid_r1 ? (d[mt][2] * sc1) : -INFINITY;
            }
            if (tok1 < T) {
                s_log[tok1][lr0] = valid_r0 ? (d[mt][1] * sc0) : -INFINITY;
                s_log[tok1][lr1] = valid_r1 ? (d[mt][3] * sc1) : -INFINITY;
            }
        }
        __syncthreads();

        if (tid < T) {
            float cur_min = s_minv[tid];
            uint32_t cur_mi = s_mini[tid];
            for (uint32_t lr = 0u; lr < 64u; ++lr) {
                const float v = s_log[tid][lr];
                if (v > cur_min) {
                    s_topv[tid][cur_mi] = v;
                    s_topi[tid][cur_mi] = (int32_t)(r_base + lr);
                    float nm = s_topv[tid][0];
                    uint32_t ni = 0u;
                    for (uint32_t c = 1u; c < top_k; ++c) {
                        if (s_topv[tid][c] < nm) {
                            nm = s_topv[tid][c];
                            ni = c;
                        }
                    }
                    cur_min = nm;
                    cur_mi  = ni;
                }
            }
            s_minv[tid] = cur_min;
            s_mini[tid] = cur_mi;
        }
        __syncthreads();
    }

    for (uint32_t idx = tid; idx < T * top_k; idx += 128u) {
        const uint32_t tok = idx / top_k;
        const uint32_t c   = idx % top_k;
        const uint64_t out_off = ((uint64_t)tok * gridDim.x + blockIdx.x) * top_k + c;
        stage_vals[out_off] = s_topv[tok][c];
        stage_ids[out_off]  = s_topi[tok][c];
    }
}

/* ============================================================================
 * Track 36B: 2-Stage 1-Bit INT8-TC Pruned NVFP4 lm_head (4.7x Less DRAM on 98K!)
 *   - Load-time extractor builds 1-bit sign plane0 [V, 16] uint4 (24.0 MiB for 98K)
 *     + FP16 mean(|w|) meta0 [V] (0.19 MiB) directly from loaded NVFP4 lm_head.
 *   - Stage 1 (192 CTAs = 4.00 waves): scans 24.0 MiB ONCE across all T<=24 slots
 *     using SM121 INT8 TC m16n8k32, emitting 384 disjoint candidates/slot.
 *   - Stage 2 (T x 4 CTAs = 92 CTAs): exact NVFP4 dot product on 384 candidates/slot
 *     sharing s_x[2048] in SMEM -> exact NVFP4 top-K logits! ZERO PDL!
 * ============================================================================ */

static __device__ __forceinline__ uint32_t ds16_unpack4_bit_to_u8(uint32_t b4) {
    /* Maps 4-bit nibble b3..b0 -> 4 bytes 0x0b3..0x0b0 in 3 ALU ops (bit-exact for all 0..15). */
    return ((b4 & 0xFu) * 0x00204081u) & 0x01010101u;
}

static __device__ __forceinline__ float ds16_bf16x2_dot_f32(uint32_t a, uint32_t b) {
    return fmaf(bf16x2_lo_f32(a), bf16x2_lo_f32(b), bf16x2_hi_f32(a) * bf16x2_hi_f32(b));
}

__global__ void __launch_bounds__(256)
ds16_extract_nvfp4_plane0_kernel(
    uint4* __restrict__ plane0,        /* [V, 16] uint4 (2048 bits/row) */
    __half* __restrict__ meta0,        /* [V] FP16 */
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    uint32_t V)
{
    const uint32_t row = blockIdx.x;
    if (row >= V) return;
    const uint32_t tid = threadIdx.x; /* 0..255 -> 8 elems each = 2048 */

    const uint32_t qw = ((const uint32_t*)(w_data + (uint64_t)row * 1024u))[tid];
    const uint8_t  bs = w_bscales[(uint64_t)row * 128u + (tid >> 1)];
    uint32_t sc_bf, d1, d2, d3;
    e4m3x4_to_bf16x2_quad_sm121((uint32_t)bs, sc_bf, d1, d2, d3);
    uint32_t w0, w1, w2, w3;
    e2m1x8_scaled_to_bf16x2x4_sm121(qw, sc_bf, w0, w1, w2, w3);

    const float f0 = bf16x2_lo_f32(w0), f1 = bf16x2_hi_f32(w0);
    const float f2 = bf16x2_lo_f32(w1), f3 = bf16x2_hi_f32(w1);
    const float f4 = bf16x2_lo_f32(w2), f5 = bf16x2_hi_f32(w2);
    const float f6 = bf16x2_lo_f32(w3), f7 = bf16x2_hi_f32(w3);

    uint32_t b8 =
        ((f0 >= 0.0f) ? 1u   : 0u) | ((f1 >= 0.0f) ? 2u   : 0u) |
        ((f2 >= 0.0f) ? 4u   : 0u) | ((f3 >= 0.0f) ? 8u   : 0u) |
        ((f4 >= 0.0f) ? 16u  : 0u) | ((f5 >= 0.0f) ? 32u  : 0u) |
        ((f6 >= 0.0f) ? 64u  : 0u) | ((f7 >= 0.0f) ? 128u : 0u);

    uint32_t wb = b8 << ((tid & 3u) * 8u);
    wb |= __shfl_xor_sync(0xFFFFFFFFu, wb, 1);
    wb |= __shfl_xor_sync(0xFFFFFFFFu, wb, 2);
    if ((tid & 3u) == 0u) {
        ((uint32_t*)(plane0 + (uint64_t)row * 16u))[tid >> 2] = wb;
    }

    float local_abs = fabsf(f0) + fabsf(f1) + fabsf(f2) + fabsf(f3) +
                      fabsf(f4) + fabsf(f5) + fabsf(f6) + fabsf(f7);
    __shared__ float sm[8];
    const float wsum = warp_sum(local_abs);
    if ((tid & 31u) == 0u) sm[tid >> 5] = wsum;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 8u) ? sm[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0u) {
            meta0[row] = __float2half((tot * (1.0f / 2048.0f)) * w_scales[row]);
        }
    }
}

__global__ void __launch_bounds__(256)
ds16_pruned_prep_s8_kernel(
    uint2* __restrict__ d_x8_packed,   /* [64, 3, 32] of uint2 (100% warp-coalesced m16n8k32 B-operand layout!) */
    float* __restrict__ d_sum,         /* [M_pad] */
    const __nv_bfloat16* __restrict__ x,
    uint32_t T)
{
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x; /* 0..255: k32 = tid >> 2 (0..63), tid4 = tid & 3 (0..3) */
    const uint32_t mt   = m >> 3;
    const uint32_t gid  = m & 7u;
    const uint32_t k32  = tid >> 2;
    const uint32_t tid4 = tid & 3u;
    const uint32_t lane = (gid << 2) | tid4;
    const uint32_t dst_idx = ((k32 * 3u + mt) << 5) | lane;

    if (m >= T) {
        d_x8_packed[dst_idx] = make_uint2(0u, 0u);
        if (tid == 0u) d_sum[m] = 0.0f;
        return;
    }
    const __nv_bfloat16* xr = x + (uint64_t)m * 2048u + k32 * 32u + tid4 * 4u;
    const uint2 xlo = *(const uint2*)xr;
    const uint2 xhi = *(const uint2*)(xr + 16u);
    const float v0 = bf16x2_lo_f32(xlo.x), v1 = bf16x2_hi_f32(xlo.x);
    const float v2 = bf16x2_lo_f32(xlo.y), v3 = bf16x2_hi_f32(xlo.y);
    const float v4 = bf16x2_lo_f32(xhi.x), v5 = bf16x2_hi_f32(xhi.x);
    const float v6 = bf16x2_lo_f32(xhi.y), v7 = bf16x2_hi_f32(xhi.y);

    float lmax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                       fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];
    const float wmax = warp_max(lmax);
    if ((tid & 31u) == 0u) sm_max[tid >> 5] = wmax;
    __syncthreads();
    if (tid < 32u) {
        float am = (tid < 8u) ? sm_max[tid] : 0.0f;
        am = warp_max(am);
        if (tid == 0u) sm_max[0] = am;
    }
    __syncthreads();
    const float inv = __fdividef(127.0f, fmaxf(sm_max[0], 1e-8f));

    auto q8 = [&](float v) -> int32_t {
        int32_t q = __float2int_rn(v * inv);
        return max(-127, min(127, q));
    };
    const int32_t q0 = q8(v0), q1 = q8(v1), q2 = q8(v2), q3 = q8(v3);
    const int32_t q4 = q8(v4), q5 = q8(v5), q6 = q8(v6), q7 = q8(v7);

    const uint32_t p0 = ((uint32_t)(uint8_t)(int8_t)q0)       | (((uint32_t)(uint8_t)(int8_t)q1) << 8) |
                        (((uint32_t)(uint8_t)(int8_t)q2) << 16) | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
    const uint32_t p1 = ((uint32_t)(uint8_t)(int8_t)q4)       | (((uint32_t)(uint8_t)(int8_t)q5) << 8) |
                        (((uint32_t)(uint8_t)(int8_t)q6) << 16) | (((uint32_t)(uint8_t)(int8_t)q7) << 24);
    d_x8_packed[dst_idx] = make_uint2(p0, p1);

    const float lsum = (float)(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7);
    const float wsum = warp_sum(lsum);
    if ((tid & 31u) == 0u) sm_sum[tid >> 5] = wsum;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 8u) ? sm_sum[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0u) d_sum[m] = tot;
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(128, 4)
ds16_lm_head_pruned_pass1_1bit_int8tc_kernel(
    const uint2* __restrict__ d_x8_packed,/* [64, 3, 32] of uint2 (coalesced per-warp!) */
    const float* __restrict__ d_sum,      /* [M_MAX] */
    const uint4* __restrict__ plane0,     /* [V, 16] uint4 */
    const __half* __restrict__ meta0,     /* [V] FP16 */
    uint32_t M, uint32_t V,
    int32_t* __restrict__ cands_out,      /* [M, gridDim.x * cta_k] */
    uint32_t cta_k = kDs16LmPrunedCtaK)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ float s_sum[M_MAX];
    __shared__ union {
        struct {
            uint4 p0[4][16][8];           /* 8,192 B */
            float meta[4][16];            /*   256 B */
        } stg;
        struct {
            float   v[M_MAX][4][8][2];    /* 6,144 B @ M_MAX=24 */
            int32_t i[M_MAX][4][8][2];    /* 6,144 B @ M_MAX=24 */
        } merge;
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    if (tid < (uint32_t)M_MAX) {
        s_sum[tid] = (tid < M) ? d_sum[tid] : 0.0f;
    }
    __syncthreads();

    float   ev0[M_TILES], ev1[M_TILES], ov0[M_TILES], ov1[M_TILES];
    int32_t ei0[M_TILES], ei1[M_TILES], oi0[M_TILES], oi1[M_TILES];
    float   sm_e[M_TILES], sm_o[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        ev0[mt] = ev1[mt] = ov0[mt] = ov1[mt] = -INFINITY;
        ei0[mt] = ei1[mt] = oi0[mt] = oi1[mt] = 0x7FFFFFFF;
        sm_e[mt] = s_sum[(uint32_t)mt * 8u + tid4 * 2u];
        sm_o[mt] = s_sum[(uint32_t)mt * 8u + tid4 * 2u + 1u];
    }

    auto push_top2 = [](float& v0, float& v1, int32_t& i0, int32_t& i1,
                        float val, int32_t id) __attribute__((always_inline)) {
        if (val > v1) {
            if (val > v0) {
                v1 = v0; i1 = i0;
                v0 = val; i0 = id;
            } else {
                v1 = val; i1 = id;
            }
        }
    };

    const uint64_t pol    = l2_evict_first_policy();
    const uint32_t r_step = gridDim.x * 64u;
    const uint32_t sh_lo  = tid4 * 4u;
    const uint32_t sh_hi  = (tid4 + 4u) * 4u;

    const uint32_t idx0 = lane;
    const uint32_t rr0  = idx0 >> 2;
    const uint32_t ll0  = (idx0 & 3u) << 1;
    const uint32_t idx1 = lane + 32u;
    const uint32_t rr1  = idx1 >> 2;
    const uint32_t ll1  = (idx1 & 3u) << 1;

    for (uint32_t r0 = (blockIdx.x * 4u + warp) * 16u; r0 < V; r0 += r_step) {
        if (lane < 16u) {
            const uint32_t gr = r0 + lane;
            sm.stg.meta[warp][lane] = (gr < V) ? __half2float(meta0[gr]) : 0.0f;
        }

        int c0[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) { c0[mt][0] = c0[mt][1] = c0[mt][2] = c0[mt][3] = 0; }

        /* Load j0=0 half into sm.stg.p0 */
        const uint32_t gr_a = r0 + rr0;
        const uint32_t gr_b = r0 + rr1;
        {
            uint4 lo0 = make_uint4(0u, 0u, 0u, 0u), hi0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 lo1 = make_uint4(0u, 0u, 0u, 0u), hi1 = make_uint4(0u, 0u, 0u, 0u);
            if (gr_a < V) ld_evict_first_256b_u8(plane0 + (uint64_t)gr_a * 16u + ll0, pol, lo0, hi0);
            if (gr_b < V) ld_evict_first_256b_u8(plane0 + (uint64_t)gr_b * 16u + ll1, pol, lo1, hi1);
            sm.stg.p0[warp][rr0][ll0]      = lo0;
            sm.stg.p0[warp][rr0][ll0 + 1u] = hi0;
            sm.stg.p0[warp][rr1][ll1]      = lo1;
            sm.stg.p0[warp][rr1][ll1 + 1u] = hi1;
        }
        __syncwarp();

        /* Prefetch j0=8 half into registers BEFORE j0=0 MMAs to overlap DRAM latency with 96 INT8 TC MMAs! */
        uint4 pf_lo0 = make_uint4(0u, 0u, 0u, 0u), pf_hi0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pf_lo1 = make_uint4(0u, 0u, 0u, 0u), pf_hi1 = make_uint4(0u, 0u, 0u, 0u);
        if (gr_a < V) ld_evict_first_256b_u8(plane0 + (uint64_t)gr_a * 16u + 8u + ll0, pol, pf_lo0, pf_hi0);
        if (gr_b < V) ld_evict_first_256b_u8(plane0 + (uint64_t)gr_b * 16u + 8u + ll1, pol, pf_lo1, pf_hi1);

        auto run_half = [&](uint32_t j0) __attribute__((always_inline)) {
            #pragma unroll 4
            for (uint32_t dj = 0u; dj < 8u; ++dj) {
                const uint32_t j  = j0 + dj;
                const uint4    q0 = sm.stg.p0[warp][gid][dj];
                const uint4    q1 = sm.stg.p0[warp][gid + 8u][dj];
                const uint32_t k32_base = j << 2;

                auto mma_word = [&](uint32_t qw0, uint32_t qw1, uint32_t w_idx) __attribute__((always_inline)) {
                    const uint32_t a0 = ds16_unpack4_bit_to_u8(qw0 >> sh_lo);
                    const uint32_t a1 = ds16_unpack4_bit_to_u8(qw1 >> sh_lo);
                    const uint32_t a2 = ds16_unpack4_bit_to_u8(qw0 >> sh_hi);
                    const uint32_t a3 = ds16_unpack4_bit_to_u8(qw1 >> sh_hi);
                    const uint32_t x_base = ((k32_base + w_idx) * 3u) << 5;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint2 bx = __ldg(d_x8_packed + x_base + ((uint32_t)mt << 5) + lane);
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+r"(c0[mt][0]), "+r"(c0[mt][1]), "+r"(c0[mt][2]), "+r"(c0[mt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx.x), "r"(bx.y));
                    }
                };
                mma_word(q0.x, q1.x, 0u);
                mma_word(q0.y, q1.y, 1u);
                mma_word(q0.z, q1.z, 2u);
                mma_word(q0.w, q1.w, 3u);
            }
        };

        run_half(0u);
        __syncwarp();
        sm.stg.p0[warp][rr0][ll0]      = pf_lo0;
        sm.stg.p0[warp][rr0][ll0 + 1u] = pf_hi0;
        sm.stg.p0[warp][rr1][ll1]      = pf_lo1;
        sm.stg.p0[warp][rr1][ll1 + 1u] = pf_hi1;
        __syncwarp();
        run_half(8u);
        __syncwarp();

        const float mm0 = sm.stg.meta[warp][gid];
        const float mm1 = sm.stg.meta[warp][gid + 8u];
        __syncwarp();
        const uint32_t gr0 = r0 + gid;
        const uint32_t gr1 = gr0 + 8u;

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (gr0 < V) {
                push_top2(ev0[mt], ev1[mt], ei0[mt], ei1[mt], mm0 * fmaf(2.0f, (float)c0[mt][0], -sm_e[mt]), (int32_t)gr0);
                push_top2(ov0[mt], ov1[mt], oi0[mt], oi1[mt], mm0 * fmaf(2.0f, (float)c0[mt][1], -sm_o[mt]), (int32_t)gr0);
            }
            if (gr1 < V) {
                push_top2(ev0[mt], ev1[mt], ei0[mt], ei1[mt], mm1 * fmaf(2.0f, (float)c0[mt][2], -sm_e[mt]), (int32_t)gr1);
                push_top2(ov0[mt], ov1[mt], oi0[mt], oi1[mt], mm1 * fmaf(2.0f, (float)c0[mt][3], -sm_o[mt]), (int32_t)gr1);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t me = (uint32_t)mt * 8u + tid4 * 2u;
        const uint32_t mo = me + 1u;
        sm.merge.v[me][warp][gid][0] = ev0[mt]; sm.merge.i[me][warp][gid][0] = ei0[mt];
        sm.merge.v[me][warp][gid][1] = ev1[mt]; sm.merge.i[me][warp][gid][1] = ei1[mt];
        sm.merge.v[mo][warp][gid][0] = ov0[mt]; sm.merge.i[mo][warp][gid][0] = oi0[mt];
        sm.merge.v[mo][warp][gid][1] = ov1[mt]; sm.merge.i[mo][warp][gid][1] = oi1[mt];
    }
    __syncthreads();

    const uint32_t w_src = lane >> 3;
    const uint32_t g_src = lane & 7u;
    for (uint32_t m = warp; m < M; m += 4u) {
        float   v0 = sm.merge.v[m][w_src][g_src][0];
        float   v1 = sm.merge.v[m][w_src][g_src][1];
        int32_t i0 = sm.merge.i[m][w_src][g_src][0];
        int32_t i1 = sm.merge.i[m][w_src][g_src][1];

        const uint64_t base = ((uint64_t)m * gridDim.x + blockIdx.x) * cta_k;
        for (uint32_t k = 0u; k < cta_k; ++k) {
            float    bv = v0;
            int32_t  bi = i0;
            uint32_t bl = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov; bi = oi; bl = ol;
                }
            }
            if (lane == 0u) cands_out[base + k] = bi;
            if (lane == bl) { v0 = v1; i0 = i1; v1 = -INFINITY; i1 = 0x7FFFFFFF; }
        }
    }
}

__global__ void __launch_bounds__(128)
ds16_nvfp4_lm_head_pruned_stage2_kernel(
    float* __restrict__ stage_vals,       /* [T, kDs16LmPrunedStage2S, top_k] */
    int32_t* __restrict__ stage_ids,      /* [T, kDs16LmPrunedStage2S, top_k] */
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,  /* [T, 2048] */
    const int32_t* __restrict__ cands,    /* [T, total_cands] */
    uint32_t T, uint32_t V, uint32_t top_k,
    uint32_t total_cands = kDs16LmPrunedCands)
{
    constexpr uint32_t kMaxChunkCands = kDs16LmPrunedCands / kDs16LmPrunedStage2S; /* 96 */
    const uint32_t chunk_cands = total_cands / kDs16LmPrunedStage2S;
    __shared__ uint4   s_x[256];            /* 4,096 B: 2048 BF16 */
    __shared__ float   s_cv[kMaxChunkCands];   /*   384 B */
    __shared__ int32_t s_ci[kMaxChunkCands];   /*   384 B */

    const uint32_t tok  = blockIdx.x;
    const uint32_t ch   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (tok >= T) return;

    const uint4* xr = (const uint4*)(x + (uint64_t)tok * 2048u);
    s_x[tid]        = xr[tid];
    s_x[tid + 128u] = xr[tid + 128u];
    __syncthreads();

    const int32_t* c_ptr = cands + (uint64_t)tok * total_cands + ch * chunk_cands;
    const uint64_t pol   = l2_evict_first_policy();

    /* Track 40D: Software-prefetched 256-bit NVFP4 gather hides random lm_head row DRAM latency! */
    uint32_t c_cur = warp;
    int32_t  cid_cur = (c_cur < chunk_cands) ? c_ptr[c_cur] : -1;
    uint4    qa_cur{}, qb_cur{};
    uint32_t bs_cur = 0u;
    if (cid_cur >= 0 && (uint32_t)cid_cur < V) {
        ld_evict_first_256b_u8(w_data + (uint64_t)cid_cur * 1024u + (uint64_t)lane * 32u, pol, qa_cur, qb_cur);
        bs_cur = ld_nc_u32(w_bscales + (uint64_t)cid_cur * 128u + (uint64_t)lane * 4u);
    }

    for (; c_cur < chunk_cands; c_cur += 4u) {
        const uint32_t c_nxt = c_cur + 4u;
        const int32_t  cid_nxt = (c_nxt < chunk_cands) ? c_ptr[c_nxt] : -1;
        uint4    qa_nxt{}, qb_nxt{};
        uint32_t bs_nxt = 0u;
        if (cid_nxt >= 0 && (uint32_t)cid_nxt < V) {
            ld_evict_first_256b_u8(w_data + (uint64_t)cid_nxt * 1024u + (uint64_t)lane * 32u, pol, qa_nxt, qb_nxt);
            bs_nxt = ld_nc_u32(w_bscales + (uint64_t)cid_nxt * 128u + (uint64_t)lane * 4u);
        }

        float logit = -INFINITY;
        if (cid_cur >= 0 && (uint32_t)cid_cur < V) {
            uint32_t sa, sb, sc, sd;
            e4m3x4_to_bf16x2_quad_sm121(bs_cur, sa, sb, sc, sd);

            const uint32_t xb = lane * 8u;
            float acc = 0.0f;
            auto dot8 = [&](uint32_t qw, uint32_t sc_bf, uint32_t idx) __attribute__((always_inline)) {
                uint32_t w0, w1, w2, w3;
                e2m1x8_scaled_to_bf16x2x4_sm121(qw, sc_bf, w0, w1, w2, w3);
                const uint4 xv = s_x[xb + idx];
                acc += ds16_bf16x2_dot_f32(w0, xv.x) + ds16_bf16x2_dot_f32(w1, xv.y) +
                       ds16_bf16x2_dot_f32(w2, xv.z) + ds16_bf16x2_dot_f32(w3, xv.w);
            };
            dot8(qa_cur.x, sa, 0u); dot8(qa_cur.y, sa, 1u);
            dot8(qa_cur.z, sb, 2u); dot8(qa_cur.w, sb, 3u);
            dot8(qb_cur.x, sc, 4u); dot8(qb_cur.y, sc, 5u);
            dot8(qb_cur.z, sd, 6u); dot8(qb_cur.w, sd, 7u);

            acc = warp_sum(acc);
            if (lane == 0u) logit = acc * w_scales[cid_cur];
        }
        if (lane == 0u) {
            s_cv[c_cur] = logit;
            s_ci[c_cur] = (logit > -INFINITY) ? cid_cur : -1;
        }
        cid_cur = cid_nxt;
        qa_cur  = qa_nxt;
        qb_cur  = qb_nxt;
        bs_cur  = bs_nxt;
    }
    __syncthreads();

    if (warp == 0u) {
        float   v0 = (lane < chunk_cands) ? s_cv[lane] : -INFINITY;
        float   v1 = (lane + 32u < chunk_cands) ? s_cv[lane + 32u] : -INFINITY;
        float   v2 = (lane + 64u < chunk_cands) ? s_cv[lane + 64u] : -INFINITY;
        int32_t i0 = (lane < chunk_cands) ? s_ci[lane] : -1;
        int32_t i1 = (lane + 32u < chunk_cands) ? s_ci[lane + 32u] : -1;
        int32_t i2 = (lane + 64u < chunk_cands) ? s_ci[lane + 64u] : -1;
        /* Keep lane's 3 items sorted descending (v0 >= v1 >= v2) */
        if (v1 > v0) { float tv = v0; v0 = v1; v1 = tv; int32_t ti = i0; i0 = i1; i1 = ti; }
        if (v2 > v1) { float tv = v1; v1 = v2; v2 = tv; int32_t ti = i1; i1 = i2; i2 = ti; }
        if (v1 > v0) { float tv = v0; v0 = v1; v1 = tv; int32_t ti = i0; i0 = i1; i1 = ti; }

        const uint64_t out_base = ((uint64_t)tok * kDs16LmPrunedStage2S + ch) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float    bv = v0;
            int32_t  bi = i0;
            uint32_t bl = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov; bi = oi; bl = ol;
                }
            }
            if (lane == 0u) {
                stage_vals[out_base + k] = bv;
                stage_ids[out_base + k]  = bi;
            }
            if (lane == bl) { v0 = v1; i0 = i1; v1 = v2; i1 = i2; v2 = -INFINITY; i2 = -1; }
        }
    }
}

/* Track 36B + Track 42A: 4-N-Warp Double-Buffered & Software-Prefetched Split-K FP8 SM121 BF16-TC GEMM
 * (64 rows/CTA, 128t, 12.6 KiB SMEM -> 1 barrier/tile, 4x fewer x loads, exact 2.00 waves at N=2048 K_SPLIT=3, 0 PDL!) */
template <int M_TILES, int K_SPLIT>
__global__ void __launch_bounds__(128)
ds16_fp8_gemm_n64_splitk_tc_kernel(
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_buf,       /* [K_SPLIT, N_blocks, 64, M_MAX] */
    uint32_t* __restrict__ split_cnt,    /* [N_blocks], zero-initialized */
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, bool add_to_out)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ uint2 s_x[2][M_MAX][33];
    __shared__ uint32_t s_is_last;

    const uint32_t tid   = threadIdx.x;
    const uint32_t nw    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;
    const uint32_t nb    = blockIdx.x;
    const uint32_t sp    = blockIdx.y;
    const uint32_t n_blk = gridDim.x;

    const uint32_t r_base   = nb * 64u;
    const uint32_t r0       = r_base + nw * 16u + g;
    const uint32_t r1       = r0 + 8u;
    const bool     valid_r0 = (r0 < N);
    const bool     valid_r1 = (r1 < N);

    const uint32_t k_tiles = K >> 7; /* K / 128 */
    const uint32_t kt_lo   = (sp * k_tiles) / (uint32_t)K_SPLIT;
    const uint32_t kt_hi   = ((sp + 1u) * k_tiles) / (uint32_t)K_SPLIT;

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t pol = l2_evict_first_policy();

    auto load_sx = [&](uint32_t buf, uint32_t k0) __attribute__((always_inline)) {
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 16u; idx += 128u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c   = (idx & 15u) << 1;
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            s_x[buf][tok][c]      = make_uint2(xv.x, xv.y);
            s_x[buf][tok][c + 1u] = make_uint2(xv.z, xv.w);
        }
    };

    uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
    if (kt_lo < kt_hi) {
        const uint32_t k0     = kt_lo << 7;
        const uint32_t k_lane = k0 + t * 32u;
        if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_lane, pol, q0a, q0b);
        if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_lane, pol, q1a, q1b);
        load_sx(0u, k0);
        __syncthreads();
    }

    uint32_t cur = 0u;
    for (uint32_t kt = kt_lo; kt < kt_hi; ++kt) {
        const uint32_t nxt = cur ^ 1u;
        uint4 n0a = make_uint4(0u, 0u, 0u, 0u), n0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 n1a = make_uint4(0u, 0u, 0u, 0u), n1b = make_uint4(0u, 0u, 0u, 0u);
        if (kt + 1u < kt_hi) {
            const uint32_t k_next = (kt + 1u) << 7;
            const uint32_t k_ln   = k_next + t * 32u;
            if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_ln, pol, n0a, n0b);
            if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_ln, pol, n1a, n1b);
            load_sx(nxt, k_next);
        }
        ds16_fp8_mma_tile128_mt<M_TILES>(d, q0a, q0b, q1a, q1b, s_x[cur], g, t);
        q0a = n0a; q0b = n0b; q1a = n1a; q1b = n1b;
        cur = nxt;
        if (kt + 1u < kt_hi) __syncthreads();
    }

    if constexpr (K_SPLIT == 1) {
        const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
        const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            if (valid_r0) {
                if (tok0 < T) {
                    float v = d[mt][0] * sc0;
                    if (add_to_out) v += __bfloat162float(out[(uint64_t)tok0 * N + r0]);
                    out[(uint64_t)tok0 * N + r0] = __float2bfloat16_rn(v);
                }
                if (tok1 < T) {
                    float v = d[mt][1] * sc0;
                    if (add_to_out) v += __bfloat162float(out[(uint64_t)tok1 * N + r0]);
                    out[(uint64_t)tok1 * N + r0] = __float2bfloat16_rn(v);
                }
            }
            if (valid_r1) {
                if (tok0 < T) {
                    float v = d[mt][2] * sc1;
                    if (add_to_out) v += __bfloat162float(out[(uint64_t)tok0 * N + r1]);
                    out[(uint64_t)tok0 * N + r1] = __float2bfloat16_rn(v);
                }
                if (tok1 < T) {
                    float v = d[mt][3] * sc1;
                    if (add_to_out) v += __bfloat162float(out[(uint64_t)tok1 * N + r1]);
                    out[(uint64_t)tok1 * N + r1] = __float2bfloat16_rn(v);
                }
            }
        }
    } else {
        const size_t stride_sp = (size_t)n_blk * 64u * (size_t)M_MAX;
        float* my_buf = split_buf + (size_t)sp * stride_sp + (size_t)nb * (64u * (size_t)M_MAX);
        const uint32_t lr0 = nw * 16u + g;
        const uint32_t lr1 = lr0 + 8u;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
            my_buf[lr0 * (uint32_t)M_MAX + tok0]      = d[mt][0];
            my_buf[lr0 * (uint32_t)M_MAX + tok0 + 1u] = d[mt][1];
            my_buf[lr1 * (uint32_t)M_MAX + tok0]      = d[mt][2];
            my_buf[lr1 * (uint32_t)M_MAX + tok0 + 1u] = d[mt][3];
        }
        __syncthreads();
        __threadfence();
        if (tid == 0u) {
            const uint32_t done = atomicAdd(&split_cnt[nb], 1u) + 1u;
            const uint32_t is_last = (done == (uint32_t)K_SPLIT) ? 1u : 0u;
            if (is_last) split_cnt[nb] = 0u;
            s_is_last = is_last;
        }
        __syncthreads();
        if (!s_is_last) return;

        const uint32_t total_out = 64u * T;
        for (uint32_t idx = tid; idx < total_out; idx += 128u) {
            const uint32_t lr  = idx / T;
            const uint32_t tok = idx % T;
            const uint32_t r   = r_base + lr;
            if (r < N) {
                float acc = 0.0f;
                #pragma unroll
                for (int s = 0; s < K_SPLIT; ++s) {
                    acc += __ldcg(split_buf + (size_t)s * stride_sp + (size_t)nb * (64u * (size_t)M_MAX) + lr * (uint32_t)M_MAX + tok);
                }
                float v = acc * w_scales[r];
                if (add_to_out) v += __bfloat162float(out[(uint64_t)tok * N + r]);
                out[(uint64_t)tok * N + r] = __float2bfloat16_rn(v);
            }
        }
    }
}

/* Ultra-fast 1-warp Stage-2 Top-K merge for total <= 256 (e.g. 8 chunks x 16 = 128 in pruned stage2 -> ~1.5 us, zero __syncthreads()!) */
__global__ void __launch_bounds__(32)
ds16_topk_merge_warp_kernel(
    const float* __restrict__ stage_vals,
    const int32_t* __restrict__ stage_ids,
    uint32_t n_chunks, uint32_t top_k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals)
{
    const uint32_t slot  = blockIdx.x;
    const uint32_t lane  = threadIdx.x;
    const uint32_t total = n_chunks * top_k;
    const uint64_t base  = (uint64_t)slot * total;

    float   v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    int32_t i0 = -1,        i1 = -1,        i2 = -1,        i3 = -1;
    if (lane < total)         { v0 = stage_vals[base + lane];         i0 = stage_ids[base + lane]; }
    if (lane + 32u < total)   { v1 = stage_vals[base + lane + 32u];   i1 = stage_ids[base + lane + 32u]; }
    if (lane + 64u < total)   { v2 = stage_vals[base + lane + 64u];   i2 = stage_ids[base + lane + 64u]; }
    if (lane + 96u < total)   { v3 = stage_vals[base + lane + 96u];   i3 = stage_ids[base + lane + 96u]; }
    auto cmp_swap = [](float& va, int32_t& ia, float& vb, int32_t& ib) __attribute__((always_inline)) {
        if (ib >= 0 && (ia < 0 || vb > va || (vb == va && ib < ia))) {
            float tv = va; va = vb; vb = tv;
            int32_t ti = ia; ia = ib; ib = ti;
        }
    };
    /* 4-element sorting network descending: v0 >= v1 >= v2 >= v3 */
    cmp_swap(v0, i0, v1, i1);
    cmp_swap(v2, i2, v3, i3);
    cmp_swap(v0, i0, v2, i2);
    cmp_swap(v1, i1, v3, i3);
    cmp_swap(v1, i1, v2, i2);

    for (uint32_t k = 0u; k < top_k; ++k) {
        float    bv = v0;
        int32_t  bi = i0;
        uint32_t bl = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float    ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t  oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov; bi = oi; bl = ol;
            }
        }
        if (lane == 0u) {
            out_ids[(uint64_t)slot * top_k + k]  = bi;
            out_vals[(uint64_t)slot * top_k + k] = bv;
        }
        if (lane == bl) {
            v0 = v1; i0 = i1;
            v1 = v2; i1 = i2;
            v2 = v3; i2 = i3;
            v3 = -INFINITY; i3 = -1;
        }
    }
}

/* Stage-2 Top-K merge across kLmHeadStageCTAs chunks (1 CTA/slot, 256 threads, single-pass register-resident!) */
__global__ void __launch_bounds__(256)
ds16_topk_merge_kernel(
    const float* __restrict__ stage_vals,
    const int32_t* __restrict__ stage_ids,
    uint32_t n_chunks, uint32_t top_k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals)
{
    const uint32_t slot  = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t total = n_chunks * top_k;
    const uint64_t base  = (uint64_t)slot * total;

    __shared__ float    s_wval[8];
    __shared__ int32_t  s_wid[8];
    __shared__ uint32_t s_widx[8];
    __shared__ uint32_t s_win_idx;

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (total <= 4096u) {
        float   rv[16];
        int32_t ri[16];
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t idx = tid + j * 256u;
            if (idx < total) {
                rv[j] = stage_vals[base + idx];
                ri[j] = stage_ids[base + idx];
            } else {
                rv[j] = -INFINITY;
                ri[j] = -1;
            }
        }

        for (uint32_t k = 0u; k < top_k; ++k) {
            float    best_v   = -INFINITY;
            int32_t  best_id  = -1;
            uint32_t best_idx = 0xFFFFFFFFu;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const int32_t id = ri[j];
                const float   v  = rv[j];
                if (id >= 0 && (v > best_v || (v == best_v && (best_id < 0 || id < best_id)))) {
                    best_v   = v;
                    best_id  = id;
                    best_idx = tid + j * 256u;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov   = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                const int32_t  oid  = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
                const uint32_t oidx = __shfl_xor_sync(0xFFFFFFFFu, best_idx, off);
                if (ov > best_v || (ov == best_v && oid >= 0 && (best_id < 0 || oid < best_id))) {
                    best_v   = ov;
                    best_id  = oid;
                    best_idx = oidx;
                }
            }
            if (lane == 0u) {
                s_wval[warp] = best_v;
                s_wid[warp]  = best_id;
                s_widx[warp] = best_idx;
            }
            __syncthreads();
            if (tid == 0u) {
                float    gv   = s_wval[0];
                int32_t  gid  = s_wid[0];
                uint32_t gidx = s_widx[0];
                #pragma unroll
                for (uint32_t w = 1u; w < 8u; ++w) {
                    const float    ov   = s_wval[w];
                    const int32_t  oid  = s_wid[w];
                    const uint32_t oidx = s_widx[w];
                    if (ov > gv || (ov == gv && oid >= 0 && (gid < 0 || oid < gid))) {
                        gv   = ov;
                        gid  = oid;
                        gidx = oidx;
                    }
                }
                s_win_idx = gidx;
                out_ids[(uint64_t)slot * top_k + k]  = gid;
                out_vals[(uint64_t)slot * top_k + k] = gv;
            }
            __syncthreads();
            const uint32_t widx = s_win_idx;
            if ((widx & 255u) == tid) {
                const uint32_t wj = widx >> 8;
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    if (j == wj) {
                        rv[j] = -INFINITY;
                        ri[j] = -1;
                    }
                }
            }
        }
        return;
    }

    __shared__ int32_t s_picked[DSPARK16_MAX_TOPK];
    for (uint32_t k = 0u; k < top_k; ++k) {
        float best_v = -INFINITY;
        int32_t best_id = -1;
        for (uint32_t i = tid; i < total; i += 256u) {
            const int32_t id = stage_ids[base + i];
            const float   v  = stage_vals[base + i];
            if (id < 0) continue;
            bool used = false;
            for (uint32_t p = 0u; p < k; ++p) {
                if (s_picked[p] == id) { used = true; break; }
            }
            if (!used && (v > best_v || (v == best_v && (best_id < 0 || id < best_id)))) {
                best_v  = v;
                best_id = id;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
            if (ov > best_v || (ov == best_v && oid >= 0 && (best_id < 0 || oid < best_id))) {
                best_v  = ov;
                best_id = oid;
            }
        }
        if (lane == 0u) {
            s_wval[warp] = best_v;
            s_wid[warp]  = best_id;
        }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_wval[0];
            int32_t gid = s_wid[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                const float ov = s_wval[w];
                const int32_t oid = s_wid[w];
                if (ov > gv || (ov == gv && oid >= 0 && (gid < 0 || oid < gid))) {
                    gv  = ov;
                    gid = oid;
                }
            }
            s_picked[k] = gid;
            out_ids[(uint64_t)slot * top_k + k]  = gid;
            out_vals[(uint64_t)slot * top_k + k] = gv;
        }
        __syncthreads();
    }
}

/* ============================================================================
 * Core Transformer, Conv, Norm, RoPE, Ring & Attention Kernels
 * ============================================================================ */

__global__ void __launch_bounds__(32)
ds16_set_params_kernel(
    DSpark16DeviceParams* __restrict__ params,
    int32_t anchor_token,
    int32_t mask_token_id,
    uint32_t block_size,
    int64_t prefix_len,
    uint32_t engram_active)
{
    const uint32_t tid = threadIdx.x;
    if (tid < block_size) {
        params->block_ids[tid] = (tid == 0u) ? anchor_token : mask_token_id;
    }
    if (tid == 0u) {
        params->prefix_len    = prefix_len;
        params->draft_count   = (int32_t)(block_size - 1u);
        params->engram_active = engram_active;
    }
}

__global__ void __launch_bounds__(32)
ds16_set_engram_flag_kernel(DSpark16DeviceParams* __restrict__ params, uint32_t active) {
    if (threadIdx.x == 0u) params->engram_active = active;
}

__global__ void __launch_bounds__(32)
ds16_set_params_from_dev_kernel(
    DSpark16DeviceParams* __restrict__ params,
    const int32_t* __restrict__ d_ver_argmax,
    const uint32_t* __restrict__ d_n_acc,
    const uint32_t* __restrict__ d_pos0,
    uint32_t max_rows,
    int32_t mask_token_id,
    uint32_t block_size,
    uint32_t engram_active)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t n_acc = min((max_rows > 0u) ? (max_rows - 1u) : 0u, *d_n_acc);
    if (tid < block_size) {
        params->block_ids[tid] = (tid == 0u) ? d_ver_argmax[n_acc] : mask_token_id;
    }
    if (tid == 0u) {
        params->prefix_len    = (int64_t)(*d_pos0) + (int64_t)(n_acc + 1u);
        params->draft_count   = (int32_t)(block_size - 1u);
        params->engram_active = engram_active;
    }
}

__global__ void __launch_bounds__(32)
ds16_store_tok_ring_dev_kernel(
    int32_t* __restrict__ tok_ring,
    const int32_t* __restrict__ d_vtoks,
    const uint32_t* __restrict__ d_n_acc,
    const uint32_t* __restrict__ d_pos0,
    uint32_t max_rows, uint32_t ring_slots)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t rows_eff = min(max_rows, (*d_n_acc) + 1u);
    if (tid < rows_eff) {
        const uint32_t slot = (uint32_t)((int64_t)(*d_pos0) + (int64_t)tid) & (ring_slots - 1u);
        tok_ring[slot] = d_vtoks[tid];
    }
}

__global__ void __launch_bounds__(256)
ds16_rms_norm_dev_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* out,
    const uint32_t* __restrict__ d_n_acc,
    uint32_t max_rows, uint32_t cols, float eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t rows_eff = (d_n_acc != nullptr) ? min(max_rows, (*d_n_acc) + 1u) : max_rows;
    if (row >= rows_eff) return;
    const __nv_bfloat16* xr = x + (uint64_t)row * cols;
    __nv_bfloat16* yr = out + (uint64_t)row * cols;
    __shared__ float sm[8];

    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(__fdividef(block_sum(ss, sm), (float)cols) + eps);
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float wt = (w != nullptr) ? __bfloat162float(w[c]) : 1.0f;
        yr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * wt);
    }
}

struct DS16CommitLayerArgs {
    const void*          kv_data[DSPARK16_MAX_LAYERS];
    const uint8_t*       kv_bscales[DSPARK16_MAX_LAYERS];
    const float*         kv_scales[DSPARK16_MAX_LAYERS];
    const __nv_bfloat16* k_norm[DSPARK16_MAX_LAYERS];
    __nv_bfloat16*       k_ring[DSPARK16_MAX_LAYERS];
    __nv_bfloat16*       v_ring[DSPARK16_MAX_LAYERS];
    __nv_bfloat16*       k_sink[DSPARK16_MAX_LAYERS];
    __nv_bfloat16*       v_sink[DSPARK16_MAX_LAYERS];
};

/* Fused All-5-Layer KV Projection + Direct V-Ring/V-Sink Store (160 CTAs = 3.33 waves, ZERO intermediate V traffic!). */
template <int M_TILES, bool IS_NVFP4, int K_WARPS>
__global__ void __launch_bounds__(K_WARPS * 32)
ds16_commit_kv_all_layers_tc_kernel(
    __nv_bfloat16* __restrict__ k_ctx_all,   /* [num_layers, kCtxChunkMax, kv_dim] */
    DS16CommitLayerArgs args,
    const __nv_bfloat16* __restrict__ x,     /* [T_cap, K] */
    const uint32_t* __restrict__ d_n_acc,
    const uint32_t* __restrict__ d_pos0,
    int64_t host_start_pos,
    uint32_t T_cap, uint32_t kv_dim, uint32_t K,
    uint32_t ring_slots, uint32_t sink_pins)
{
    constexpr int M_MAX = M_TILES * 8;
    constexpr int SX_W  = IS_NVFP4 ? 65 : 33;
    __shared__ union {
        uint2 s_x[K_WARPS][M_MAX][SX_W];
        float s_red[K_WARPS][16][M_MAX];
    } sm;

    const uint32_t tid      = threadIdx.x;
    const uint32_t kw       = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t l        = blockIdx.y;
    const uint32_t N        = 2u * kv_dim;
    const uint32_t rows_eff = (d_n_acc != nullptr) ? min(T_cap, (*d_n_acc) + 1u) : T_cap;
    const int64_t  base_pos = (d_pos0 != nullptr) ? (int64_t)(*d_pos0) : host_start_pos;

    const uint32_t r0       = blockIdx.x * 16u + g;
    const uint32_t r1       = r0 + 8u;
    const bool     valid_r0 = (r0 < N);
    const bool     valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint8_t* w_data    = (const uint8_t*)args.kv_data[l];
    const uint8_t* w_bscales = args.kv_bscales[l];
    const float*   w_scales  = args.kv_scales[l];
    const uint64_t pol       = l2_evict_first_policy();

    if constexpr (IS_NVFP4) {
        const uint64_t rb = (uint64_t)(K >> 1);
        const uint64_t J  = (uint64_t)(K >> 4);
        for (uint32_t k0 = kw * 256u; k0 < K; k0 += (uint32_t)(K_WARPS * 256)) {
            const uint32_t k_lane = k0 + t * 64u;
            uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s0_u32 = 0u, s1_u32 = 0u;
            if (valid_r0) {
                ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
                s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
            }
            if (valid_r1) {
                ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
                s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
            }
            #pragma unroll
            for (uint32_t idx = lane; idx < (uint32_t)M_MAX * 32u; idx += 32u) {
                const uint32_t tok = idx >> 5;
                const uint32_t c   = (idx & 31u) << 1;
                const uint32_t cs  = c ^ ((c & 48u) >> 2);
                const uint4 xv = (tok < rows_eff)
                    ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                    : make_uint4(0u, 0u, 0u, 0u);
                sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
                sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
            }
            __syncwarp();
            ds16_nvfp4_mma_tile256_mt<M_TILES>(d, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x[kw], g, t);
            __syncwarp();
        }
    } else {
        for (uint32_t k0 = kw * 128u; k0 < K; k0 += (uint32_t)(K_WARPS * 128)) {
            const uint32_t k_lane = k0 + t * 32u;
            uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
            if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_lane, pol, q0a, q0b);
            if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_lane, pol, q1a, q1b);
            #pragma unroll
            for (uint32_t idx = lane; idx < (uint32_t)M_MAX * 16u; idx += 32u) {
                const uint32_t tok = idx >> 4;
                const uint32_t c   = (idx & 15u) << 1;
                const uint4 xv = (tok < rows_eff)
                    ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                    : make_uint4(0u, 0u, 0u, 0u);
                sm.s_x[kw][tok][c]      = make_uint2(xv.x, xv.y);
                sm.s_x[kw][tok][c + 1u] = make_uint2(xv.z, xv.w);
            }
            __syncwarp();
            ds16_fp8_mma_tile128_mt<M_TILES>(d, q0a, q0b, q1a, q1b, sm.s_x[kw], g, t);
            __syncwarp();
        }
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        sm.s_red[kw][g][tok0]           = d[mt][0];
        sm.s_red[kw][g][tok0 + 1u]      = d[mt][1];
        sm.s_red[kw][g + 8u][tok0]      = d[mt][2];
        sm.s_red[kw][g + 8u][tok0 + 1u] = d[mt][3];
    }
    __syncthreads();

    __nv_bfloat16* k_dst_layer = k_ctx_all + (uint64_t)l * kCtxChunkMax * kv_dim;
    __nv_bfloat16* v_ring      = args.v_ring[l];
    __nv_bfloat16* v_sink      = args.v_sink[l];
    const uint32_t ring_mask   = ring_slots - 1u;
    const uint32_t total_out   = 16u * rows_eff;
    for (uint32_t idx = tid; idx < total_out; idx += (uint32_t)(K_WARPS * 32)) {
        const uint32_t lr  = idx / rows_eff;
        const uint32_t tok = idx % rows_eff;
        const uint32_t r   = blockIdx.x * 16u + lr;
        if (r < N) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < K_WARPS; ++w) acc += sm.s_red[w][lr][tok];
            const __nv_bfloat16 b = __float2bfloat16_rn(acc * w_scales[r]);
            if (r < kv_dim) {
                k_dst_layer[(uint64_t)tok * kv_dim + r] = b;
            } else {
                const uint32_t vc   = r - kv_dim;
                const int64_t  pos  = base_pos + (int64_t)tok;
                const uint32_t slot = (uint32_t)pos & ring_mask;
                v_ring[(uint64_t)slot * kv_dim + vc] = b;
                if (v_sink != nullptr && pos >= 0 && pos < (int64_t)sink_pins) {
                    v_sink[(uint64_t)pos * kv_dim + vc] = b;
                }
            }
        }
    }
}

/* Fused All-5-Layer K RMSNorm + Cody-Waite NeoX RoPE + Direct K-Ring/K-Sink Store (D=128). */
__global__ void __launch_bounds__(64)
ds16_k_norm_rope_store_all_layers_kernel(
    const __nv_bfloat16* __restrict__ k_ctx_all, /* [num_layers, kCtxChunkMax, kv_dim] */
    DS16CommitLayerArgs args,
    const uint32_t* __restrict__ d_n_acc,
    const uint32_t* __restrict__ d_pos0,
    int64_t host_start_pos,
    uint32_t T_cap, uint32_t kv_heads, float eps,
    uint32_t ring_slots, uint32_t sink_pins,
    DS16RopeArgs rope)
{
    const uint32_t tok      = blockIdx.x;
    const uint32_t kh       = blockIdx.y;
    const uint32_t l        = blockIdx.z;
    const uint32_t rows_eff = (d_n_acc != nullptr) ? min(T_cap, (*d_n_acc) + 1u) : T_cap;
    if (tok >= rows_eff) return;

    const uint32_t i      = threadIdx.x; /* 0..63 */
    const uint32_t warp   = i >> 5;
    const uint32_t lane   = i & 31u;
    const uint32_t kv_dim = kv_heads * 128u;

    const __nv_bfloat16* k_src = k_ctx_all + ((uint64_t)l * kCtxChunkMax + tok) * kv_dim + (uint64_t)kh * 128u;
    const __nv_bfloat16* nw    = args.k_norm[l];

    const int64_t base_pos = (d_pos0 != nullptr) ? (int64_t)(*d_pos0) : host_start_pos;
    const int64_t pos      = base_pos + (int64_t)tok;
    float sn, cs;
    ds16_rope_sincos(pos, rope.freq[i], sn, cs);

    const float v0   = __bfloat162float(k_src[i]);
    const float v1   = __bfloat162float(k_src[i + 64u]);
    const float wsum = warp_sum(fmaf(v0, v0, v1 * v1));
    __shared__ float s_w[2];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float x0 = __bfloat162float(__float2bfloat16_rn(v0 * inv * __bfloat162float(nw[i])));
    const float x1 = __bfloat162float(__float2bfloat16_rn(v1 * inv * __bfloat162float(nw[i + 64u])));

    const __nv_bfloat16 out0 = __float2bfloat16_rn(x0 * cs - x1 * sn);
    const __nv_bfloat16 out1 = __float2bfloat16_rn(x0 * sn + x1 * cs);

    const uint32_t slot = (uint32_t)pos & (ring_slots - 1u);
    __nv_bfloat16* k_dst = args.k_ring[l] + (uint64_t)slot * kv_dim + (uint64_t)kh * 128u;
    k_dst[i]       = out0;
    k_dst[i + 64u] = out1;
    __nv_bfloat16* ks = args.k_sink[l];
    if (ks != nullptr && pos >= 0 && pos < (int64_t)sink_pins) {
        __nv_bfloat16* s_dst = ks + (uint64_t)pos * kv_dim + (uint64_t)kh * 128u;
        s_dst[i]       = out0;
        s_dst[i + 64u] = out1;
    }
}

__global__ void __launch_bounds__(256)
ds16_store_v_ring_dev_kernel(
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ v_ring,
    __nv_bfloat16* __restrict__ v_sink,
    uint32_t sink_pins,
    const uint32_t* __restrict__ d_n_acc,
    const uint32_t* __restrict__ d_pos0,
    uint32_t max_rows, uint32_t ring_slots, uint32_t kv_dim)
{
    const uint32_t row = blockIdx.x;
    const uint32_t rows_eff = min(max_rows, (*d_n_acc) + 1u);
    if (row >= rows_eff) return;
    const uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= kv_dim) return;
    const int64_t  pos  = (int64_t)(*d_pos0) + (int64_t)row;
    const uint32_t slot = (uint32_t)pos & (ring_slots - 1u);
    const __nv_bfloat16 vv = v[(uint64_t)row * kv_dim + col];
    v_ring[(uint64_t)slot * kv_dim + col] = vv;
    if (v_sink != nullptr && pos >= 0 && pos < (int64_t)sink_pins) {
        v_sink[(uint64_t)pos * kv_dim + col] = vv;
    }
}

__global__ void __launch_bounds__(256)
ds16_store_tok_ring_kernel(
    int32_t* __restrict__ tok_ring,
    const int32_t* __restrict__ tokens,
    uint32_t rows, int64_t start_pos, uint32_t ring_slots)
{
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= rows) return;
    const uint32_t slot = (uint32_t)(start_pos + (int64_t)idx) & (ring_slots - 1u);
    tok_ring[slot] = tokens[idx];
}

__global__ void __launch_bounds__(256)
ds16_embed_norm_kernel(
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ norm_out,
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ token_ids,
    uint32_t hidden, uint32_t vocab_size, float eps)
{
    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t n_u4 = hidden >> 3;
    __shared__ float sm[8];

    int32_t tok = token_ids[row];
    if (tok < 0 || (uint32_t)tok >= vocab_size) tok = 0;

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float ss = 0.0f;
    if (tid < n_u4) {
        const uint4 v = ((const uint4*)embed_table)[(uint64_t)tok * n_u4 + tid];
        ((uint4*)residual_out)[(uint64_t)row * n_u4 + tid] = v;
        r0 = bf16x2_lo_f32(v.x); r1 = bf16x2_hi_f32(v.x);
        r2 = bf16x2_lo_f32(v.y); r3 = bf16x2_hi_f32(v.y);
        r4 = bf16x2_lo_f32(v.z); r5 = bf16x2_hi_f32(v.z);
        r6 = bf16x2_lo_f32(v.w); r7 = bf16x2_hi_f32(v.w);
        ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3,
             fmaf(r4, r4, fmaf(r5, r5, fmaf(r6, r6, r7 * r7)))))));
    }
    const float inv = rsqrtf(__fdividef(block_sum(ss, sm), (float)hidden) + eps);
    if (tid < n_u4) {
        const uint4 nw = ((const uint4*)norm_w)[tid];
        auto pack2f = [](float lo, float hi) -> uint32_t {
            return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(lo)) |
                   ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16);
        };
        ((uint4*)norm_out)[(uint64_t)row * n_u4 + tid] = make_uint4(
            pack2f(r0 * inv * bf16x2_lo_f32(nw.x), r1 * inv * bf16x2_hi_f32(nw.x)),
            pack2f(r2 * inv * bf16x2_lo_f32(nw.y), r3 * inv * bf16x2_hi_f32(nw.y)),
            pack2f(r4 * inv * bf16x2_lo_f32(nw.z), r5 * inv * bf16x2_hi_f32(nw.z)),
            pack2f(r6 * inv * bf16x2_lo_f32(nw.w), r7 * inv * bf16x2_hi_f32(nw.w)));
    }
}

__global__ void __launch_bounds__(256)
ds16_rms_norm_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* out,
    uint32_t cols, float eps)
{
    const uint32_t row = blockIdx.x;
    const __nv_bfloat16* xr = x + (uint64_t)row * cols;
    __nv_bfloat16* yr = out + (uint64_t)row * cols;
    __shared__ float sm[8];

    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(__fdividef(block_sum(ss, sm), (float)cols) + eps);
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float wt = (w != nullptr) ? __bfloat162float(w[c]) : 1.0f;
        yr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * wt);
    }
}

__global__ void __launch_bounds__(256)
ds16_grouped_conv_pre_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    uint32_t hidden, uint32_t block_size, uint32_t taps,
    uint32_t group_size, uint32_t num_groups,
    uint32_t delta_row_stride, uint32_t delta_side_offset)
{
    const uint32_t row = blockIdx.x;
    const uint32_t c0  = (blockIdx.y * 256u + threadIdx.x) << 3;
    if (c0 >= hidden) return;

    const uint32_t g = c0 / group_size;
    const uint32_t pos_in_block = row % block_size;
    const uint64_t row_off = (uint64_t)row * hidden;
    const __nv_bfloat16* d_row = delta + (uint64_t)row * delta_row_stride + delta_side_offset + g;
    const uint4 bv = *(const uint4*)(base + c0);
    const float d0 = __bfloat162float(d_row[0]);
    const uint4 xv = *(const uint4*)(x + row_off + c0);

    float a0 = (bf16x2_lo_f32(bv.x) + d0) * bf16x2_lo_f32(xv.x);
    float a1 = (bf16x2_hi_f32(bv.x) + d0) * bf16x2_hi_f32(xv.x);
    float a2 = (bf16x2_lo_f32(bv.y) + d0) * bf16x2_lo_f32(xv.y);
    float a3 = (bf16x2_hi_f32(bv.y) + d0) * bf16x2_hi_f32(xv.y);
    float a4 = (bf16x2_lo_f32(bv.z) + d0) * bf16x2_lo_f32(xv.z);
    float a5 = (bf16x2_hi_f32(bv.z) + d0) * bf16x2_hi_f32(xv.z);
    float a6 = (bf16x2_lo_f32(bv.w) + d0) * bf16x2_lo_f32(xv.w);
    float a7 = (bf16x2_hi_f32(bv.w) + d0) * bf16x2_hi_f32(xv.w);

    for (uint32_t tap = 1u; tap < taps; ++tap) {
        if (pos_in_block >= tap) {
            const float dt = __bfloat162float(d_row[tap * num_groups]);
            const uint4 bt = *(const uint4*)(base + (uint64_t)tap * hidden + c0);
            const uint4 xt = *(const uint4*)(x + (uint64_t)(row - tap) * hidden + c0);
            a0 = fmaf(bf16x2_lo_f32(bt.x) + dt, bf16x2_lo_f32(xt.x), a0);
            a1 = fmaf(bf16x2_hi_f32(bt.x) + dt, bf16x2_hi_f32(xt.x), a1);
            a2 = fmaf(bf16x2_lo_f32(bt.y) + dt, bf16x2_lo_f32(xt.y), a2);
            a3 = fmaf(bf16x2_hi_f32(bt.y) + dt, bf16x2_hi_f32(xt.y), a3);
            a4 = fmaf(bf16x2_lo_f32(bt.z) + dt, bf16x2_lo_f32(xt.z), a4);
            a5 = fmaf(bf16x2_hi_f32(bt.z) + dt, bf16x2_hi_f32(xt.z), a5);
            a6 = fmaf(bf16x2_lo_f32(bt.w) + dt, bf16x2_lo_f32(xt.w), a6);
            a7 = fmaf(bf16x2_hi_f32(bt.w) + dt, bf16x2_hi_f32(xt.w), a7);
        }
    }
    auto pack2f = [](float lo, float hi) -> uint32_t {
        return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(lo)) |
               ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16);
    };
    *(uint4*)(out + row_off + c0) = make_uint4(
        pack2f(a0, a1), pack2f(a2, a3), pack2f(a4, a5), pack2f(a6, a7));
}

__global__ void __launch_bounds__(256)
ds16_grouped_conv_res_norm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ norm_out,
    uint32_t hidden, uint32_t block_size, uint32_t taps,
    uint32_t group_size, uint32_t num_groups,
    uint32_t delta_row_stride, uint32_t delta_side_offset, float eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t pos_in_block = row % block_size;
    const uint64_t row_off = (uint64_t)row * hidden;
    const __nv_bfloat16* d_base = delta + (uint64_t)row * delta_row_stride + delta_side_offset;
    __shared__ float sm[8];

    const uint32_t c0 = tid << 3;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float ss = 0.0f;
    if (c0 < hidden) {
        const uint32_t g = c0 / group_size;
        const __nv_bfloat16* d_row = d_base + g;
        const float d0 = __bfloat162float(d_row[0]);
        const uint4 bv = *(const uint4*)(base + c0);
        const uint4 xv = *(const uint4*)(x + row_off + c0);
        float a0 = (bf16x2_lo_f32(bv.x) + d0) * bf16x2_lo_f32(xv.x);
        float a1 = (bf16x2_hi_f32(bv.x) + d0) * bf16x2_hi_f32(xv.x);
        float a2 = (bf16x2_lo_f32(bv.y) + d0) * bf16x2_lo_f32(xv.y);
        float a3 = (bf16x2_hi_f32(bv.y) + d0) * bf16x2_hi_f32(xv.y);
        float a4 = (bf16x2_lo_f32(bv.z) + d0) * bf16x2_lo_f32(xv.z);
        float a5 = (bf16x2_hi_f32(bv.z) + d0) * bf16x2_hi_f32(xv.z);
        float a6 = (bf16x2_lo_f32(bv.w) + d0) * bf16x2_lo_f32(xv.w);
        float a7 = (bf16x2_hi_f32(bv.w) + d0) * bf16x2_hi_f32(xv.w);

        for (uint32_t tap = 1u; tap < taps; ++tap) {
            if (pos_in_block >= tap) {
                const float dt = __bfloat162float(d_row[tap * num_groups]);
                const uint4 bt = *(const uint4*)(base + (uint64_t)tap * hidden + c0);
                const uint4 xt = *(const uint4*)(x + (uint64_t)(row - tap) * hidden + c0);
                a0 = fmaf(bf16x2_lo_f32(bt.x) + dt, bf16x2_lo_f32(xt.x), a0);
                a1 = fmaf(bf16x2_hi_f32(bt.x) + dt, bf16x2_hi_f32(xt.x), a1);
                a2 = fmaf(bf16x2_lo_f32(bt.y) + dt, bf16x2_lo_f32(xt.y), a2);
                a3 = fmaf(bf16x2_hi_f32(bt.y) + dt, bf16x2_hi_f32(xt.y), a3);
                a4 = fmaf(bf16x2_lo_f32(bt.z) + dt, bf16x2_lo_f32(xt.z), a4);
                a5 = fmaf(bf16x2_hi_f32(bt.z) + dt, bf16x2_hi_f32(xt.z), a5);
                a6 = fmaf(bf16x2_lo_f32(bt.w) + dt, bf16x2_lo_f32(xt.w), a6);
                a7 = fmaf(bf16x2_hi_f32(bt.w) + dt, bf16x2_hi_f32(xt.w), a7);
            }
        }
        const uint4 res_in = *(const uint4*)(residual + row_off + c0);
        auto upd = [](float cur, float acc, float& out_f) -> __nv_bfloat16 {
            const float fin_f = __bfloat162float(__float2bfloat16_rn(acc));
            const __nv_bfloat16 rb = __float2bfloat16_rn(cur + fin_f);
            out_f = __bfloat162float(rb);
            return rb;
        };
        const __nv_bfloat16 b0 = upd(bf16x2_lo_f32(res_in.x), a0, r0);
        const __nv_bfloat16 b1 = upd(bf16x2_hi_f32(res_in.x), a1, r1);
        const __nv_bfloat16 b2 = upd(bf16x2_lo_f32(res_in.y), a2, r2);
        const __nv_bfloat16 b3 = upd(bf16x2_hi_f32(res_in.y), a3, r3);
        const __nv_bfloat16 b4 = upd(bf16x2_lo_f32(res_in.z), a4, r4);
        const __nv_bfloat16 b5 = upd(bf16x2_hi_f32(res_in.z), a5, r5);
        const __nv_bfloat16 b6 = upd(bf16x2_lo_f32(res_in.w), a6, r6);
        const __nv_bfloat16 b7 = upd(bf16x2_hi_f32(res_in.w), a7, r7);
        ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3,
             fmaf(r4, r4, fmaf(r5, r5, fmaf(r6, r6, r7 * r7)))))));
        auto pack2 = [](__nv_bfloat16 lo, __nv_bfloat16 hi) -> uint32_t {
            return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
        };
        *(uint4*)(residual + row_off + c0) = make_uint4(
            pack2(b0, b1), pack2(b2, b3), pack2(b4, b5), pack2(b6, b7));
    }
    const float inv = rsqrtf(__fdividef(block_sum(ss, sm), (float)hidden) + eps);
    if (c0 < hidden) {
        const uint4 nw = *(const uint4*)(norm_w + c0);
        auto pack2f = [](float lo, float hi) -> uint32_t {
            return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(lo)) |
                   ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16);
        };
        *(uint4*)(norm_out + row_off + c0) = make_uint4(
            pack2f(r0 * inv * bf16x2_lo_f32(nw.x), r1 * inv * bf16x2_hi_f32(nw.x)),
            pack2f(r2 * inv * bf16x2_lo_f32(nw.y), r3 * inv * bf16x2_hi_f32(nw.y)),
            pack2f(r4 * inv * bf16x2_lo_f32(nw.z), r5 * inv * bf16x2_hi_f32(nw.z)),
            pack2f(r6 * inv * bf16x2_lo_f32(nw.w), r7 * inv * bf16x2_hi_f32(nw.w)));
    }
}

__global__ void __launch_bounds__(256)
ds16_res_add_norm_kernel(
    const __nv_bfloat16* __restrict__ add_x,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ norm_out,
    uint32_t hidden, float eps)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint64_t row_off = (uint64_t)row * hidden;
    __shared__ float sm[8];
    const uint32_t c0 = tid << 3;

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float ss = 0.0f;
    if (c0 < hidden) {
        const uint4 xv = *(const uint4*)(add_x + row_off + c0);
        const uint4 rv = *(const uint4*)(residual + row_off + c0);
        auto upd = [](float a, float b, float& out_f) -> __nv_bfloat16 {
            const __nv_bfloat16 rb = __float2bfloat16_rn(a + b);
            out_f = __bfloat162float(rb);
            return rb;
        };
        const __nv_bfloat16 b0 = upd(bf16x2_lo_f32(rv.x), bf16x2_lo_f32(xv.x), r0);
        const __nv_bfloat16 b1 = upd(bf16x2_hi_f32(rv.x), bf16x2_hi_f32(xv.x), r1);
        const __nv_bfloat16 b2 = upd(bf16x2_lo_f32(rv.y), bf16x2_lo_f32(xv.y), r2);
        const __nv_bfloat16 b3 = upd(bf16x2_hi_f32(rv.y), bf16x2_hi_f32(xv.y), r3);
        const __nv_bfloat16 b4 = upd(bf16x2_lo_f32(rv.z), bf16x2_lo_f32(xv.z), r4);
        const __nv_bfloat16 b5 = upd(bf16x2_hi_f32(rv.z), bf16x2_hi_f32(xv.z), r5);
        const __nv_bfloat16 b6 = upd(bf16x2_lo_f32(rv.w), bf16x2_lo_f32(xv.w), r6);
        const __nv_bfloat16 b7 = upd(bf16x2_hi_f32(rv.w), bf16x2_hi_f32(xv.w), r7);
        ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3,
             fmaf(r4, r4, fmaf(r5, r5, fmaf(r6, r6, r7 * r7)))))));
        auto pack2 = [](__nv_bfloat16 lo, __nv_bfloat16 hi) -> uint32_t {
            return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
        };
        *(uint4*)(residual + row_off + c0) = make_uint4(
            pack2(b0, b1), pack2(b2, b3), pack2(b4, b5), pack2(b6, b7));
    }
    const float inv = rsqrtf(__fdividef(block_sum(ss, sm), (float)hidden) + eps);
    if (c0 < hidden) {
        const uint4 nw = *(const uint4*)(norm_w + c0);
        auto pack2f = [](float lo, float hi) -> uint32_t {
            return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(lo)) |
                   ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16);
        };
        *(uint4*)(norm_out + row_off + c0) = make_uint4(
            pack2f(r0 * inv * bf16x2_lo_f32(nw.x), r1 * inv * bf16x2_hi_f32(nw.x)),
            pack2f(r2 * inv * bf16x2_lo_f32(nw.y), r3 * inv * bf16x2_hi_f32(nw.y)),
            pack2f(r4 * inv * bf16x2_lo_f32(nw.z), r5 * inv * bf16x2_hi_f32(nw.z)),
            pack2f(r6 * inv * bf16x2_lo_f32(nw.w), r7 * inv * bf16x2_hi_f32(nw.w)));
    }
}

__global__ void __launch_bounds__(256)
ds16_split_qkv_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    uint32_t q_dim, uint32_t kv_dim)
{
    const uint32_t row = blockIdx.x;
    const uint32_t total = q_dim + 2u * kv_dim;
    const uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= total) return;
    const __nv_bfloat16 val = qkv[(uint64_t)row * total + col];
    if (col < q_dim) {
        q[(uint64_t)row * q_dim + col] = val;
    } else if (col < q_dim + kv_dim) {
        k[(uint64_t)row * kv_dim + (col - q_dim)] = val;
    } else {
        v[(uint64_t)row * kv_dim + (col - q_dim - kv_dim)] = val;
    }
}

__global__ void __launch_bounds__(256)
ds16_split_kv_kernel(
    const __nv_bfloat16* __restrict__ kv,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    uint32_t kv_dim)
{
    const uint32_t row = blockIdx.x;
    const uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= 2u * kv_dim) return;
    const __nv_bfloat16 val = kv[(uint64_t)row * (2u * kv_dim) + col];
    if (col < kv_dim) k[(uint64_t)row * kv_dim + col] = val;
    else              v[(uint64_t)row * kv_dim + (col - kv_dim)] = val;
}

__global__ void __launch_bounds__(256)
ds16_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    uint32_t inter)
{
    const uint32_t row = blockIdx.x;
    const uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= inter) return;
    const float g = __bfloat162float(gate_up[(uint64_t)row * (2u * inter) + col]);
    const float u = __bfloat162float(gate_up[(uint64_t)row * (2u * inter) + inter + col]);
    out[(uint64_t)row * inter + col] = __float2bfloat16_rn(ds16_fast_silu(g) * u);
}

/* Fused Q/K RMSNorm + NeoX RoPE (D=128, Cody-Waite 2*pi reduction -> zero spills!) */
__global__ void __launch_bounds__(64)
ds16_qk_norm_rope_d128_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    uint32_t q_heads, uint32_t kv_heads, float eps,
    const int64_t* __restrict__ prefix_len_dev, int64_t pos_offset,
    DS16RopeArgs rope)
{
    const uint32_t tok   = blockIdx.x;
    const uint32_t h_idx = blockIdx.y;
    const uint32_t i     = threadIdx.x; /* 0..63 */
    const uint32_t warp  = i >> 5;
    const uint32_t lane  = i & 31u;

    __nv_bfloat16* ptr = nullptr;
    const __nv_bfloat16* nw = nullptr;
    if (h_idx < q_heads && q != nullptr) {
        ptr = q + ((uint64_t)tok * q_heads + h_idx) * 128u;
        nw  = q_norm_w;
    } else {
        const uint32_t kh = (q != nullptr) ? (h_idx - q_heads) : h_idx;
        if (kh >= kv_heads || k == nullptr) return;
        ptr = k + ((uint64_t)tok * kv_heads + kh) * 128u;
        nw  = k_norm_w;
    }

    const int64_t pos   = (prefix_len_dev ? *prefix_len_dev : pos_offset) + (int64_t)tok;
    float sn, cs;
    ds16_rope_sincos(pos, rope.freq[i], sn, cs);

    const float v0 = __bfloat162float(ptr[i]);
    const float v1 = __bfloat162float(ptr[i + 64u]);
    const float wsum = warp_sum(fmaf(v0, v0, v1 * v1));
    __shared__ float s_w[2];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float x0 = __bfloat162float(__float2bfloat16_rn(v0 * inv * __bfloat162float(nw[i])));
    const float x1 = __bfloat162float(__float2bfloat16_rn(v1 * inv * __bfloat162float(nw[i + 64u])));

    ptr[i]       = __float2bfloat16_rn(x0 * cs - x1 * sn);
    ptr[i + 64u] = __float2bfloat16_rn(x0 * sn + x1 * cs);
}

__global__ void __launch_bounds__(256)
ds16_store_ring_kv_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    __nv_bfloat16* __restrict__ k_sink,
    __nv_bfloat16* __restrict__ v_sink,
    uint32_t sink_pins,
    int64_t start_pos, uint32_t ring_slots, uint32_t kv_dim)
{
    const uint32_t row = blockIdx.x;
    const uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= kv_dim) return;
    const int64_t  pos  = start_pos + (int64_t)row;
    const uint32_t slot = (uint32_t)pos & (ring_slots - 1u);
    const uint64_t src  = (uint64_t)row * kv_dim + col;
    const uint64_t dst  = (uint64_t)slot * kv_dim + col;
    const __nv_bfloat16 kv = k[src];
    const __nv_bfloat16 vv = v[src];
    k_ring[dst] = kv;
    v_ring[dst] = vv;
    if (k_sink != nullptr && pos >= 0 && pos < (int64_t)sink_pins) {
        const uint64_t sdst = (uint64_t)pos * kv_dim + col;
        k_sink[sdst] = kv;
        v_sink[sdst] = vv;
    }
}

/* Batched Q/K RMSNorm + NeoX RoPE (grid = dim3(B * blk, q_heads + kv_heads), block = 64) */
__global__ void __launch_bounds__(64)
ds16_qk_norm_rope_d128_batch_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    uint32_t blk, uint32_t q_heads, uint32_t kv_heads, float eps,
    const DSpark16BatchParams* __restrict__ bparams,
    DS16RopeArgs rope)
{
    const uint32_t row   = blockIdx.x;
    const uint32_t h_idx = blockIdx.y;
    const uint32_t i     = threadIdx.x; /* 0..63 */
    const uint32_t warp  = i >> 5;
    const uint32_t lane  = i & 31u;

    __nv_bfloat16* ptr = nullptr;
    const __nv_bfloat16* nw = nullptr;
    if (h_idx < q_heads) {
        ptr = q + ((uint64_t)row * q_heads + h_idx) * 128u;
        nw  = q_norm_w;
    } else {
        const uint32_t kh = h_idx - q_heads;
        if (kh >= kv_heads) return;
        ptr = k + ((uint64_t)row * kv_heads + kh) * 128u;
        nw  = k_norm_w;
    }

    const uint32_t s     = row / blk;
    const uint32_t tok   = row % blk;
    const int64_t  pos   = bparams->prefix_len[s] + (int64_t)tok;
    float sn, cs;
    ds16_rope_sincos(pos, rope.freq[i], sn, cs);

    const float v0 = __bfloat162float(ptr[i]);
    const float v1 = __bfloat162float(ptr[i + 64u]);
    const float wsum = warp_sum(fmaf(v0, v0, v1 * v1));
    __shared__ float s_w[2];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float x0 = __bfloat162float(__float2bfloat16_rn(v0 * inv * __bfloat162float(nw[i])));
    const float x1 = __bfloat162float(__float2bfloat16_rn(v1 * inv * __bfloat162float(nw[i + 64u])));

    ptr[i]       = __float2bfloat16_rn(x0 * cs - x1 * sn);
    ptr[i + 64u] = __float2bfloat16_rn(x0 * sn + x1 * cs);
}

/* Pack per-session draft rows [1..blk-1] from [B, blk, E] into contiguous [B * (blk - 1), E] */
__global__ void __launch_bounds__(256)
ds16_pack_batch_pred_h_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    uint32_t blk, uint32_t hidden)
{
    const uint32_t s     = blockIdx.y;
    const uint32_t slot  = blockIdx.x; /* 0..blk-2 */
    const uint32_t gamma = blk - 1u;
    const uint32_t n_u4  = hidden >> 3;
    const uint32_t src_row = s * blk + (slot + 1u);
    const uint32_t dst_row = s * gamma + slot;
    for (uint32_t c = threadIdx.x; c < n_u4; c += 256u) {
        ((uint4*)dst)[(uint64_t)dst_row * n_u4 + c] =
            ((const uint4*)src)[(uint64_t)src_row * n_u4 + c];
    }
}

/* SM121 BF16-TC Block FlashAttention (D=128, GQA 8:1, any block_size <= 24, power-of-2 ring) */
static __device__ __forceinline__ void ds16_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

static __device__ __forceinline__ void ds16_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

/* Track 36B: Single-Kernel Adaptive Split-K + 8-Token Shared-KV SM121 BF16-TC Attention for Q4-DSpark-16/24.
 * - Each CTA holds 8 Q-tokens x 8 GQA Q-heads = 64 Q-rows (4 pairs), cutting KV-ring reads 4x!
 * - For block_size=24, kv_heads=2, B=1: 6 groups x 8 splits = 48 CTAs (1.00 exact wave on GB10!).
 * - Supports photon_sink_pins (0..64), sliding_window, causal/non-causal, and batched B<=8.
 * - Deterministic ascending-order last-CTA merge via __threadfence() + atomicAdd + __ldcg (ZERO PDL,
 *   100% CUDA-Graph safe, 0 local/stack spills). */
template <bool IS_BATCH>
__global__ void __launch_bounds__(256, 2)
ds16_block_attention_d128_gqa8_tc_fast_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ring_single,
    const __nv_bfloat16* __restrict__ v_ring_single,
    const __nv_bfloat16* __restrict__ k_sink_single,
    const __nv_bfloat16* __restrict__ v_sink_single,
    __nv_bfloat16* const* __restrict__ k_ring_ptrs,
    __nv_bfloat16* const* __restrict__ v_ring_ptrs,
    __nv_bfloat16* const* __restrict__ k_sink_ptrs,
    __nv_bfloat16* const* __restrict__ v_sink_ptrs,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_o,      /* [slot_cap, 64, 128] */
    float* __restrict__ split_ml,     /* [slot_cap, 64, 2] */
    uint32_t* __restrict__ split_cnt, /* [slot_cap], zero-initialized */
    uint32_t block_size, uint32_t q_heads, uint32_t kv_heads,
    const int64_t* __restrict__ prefix_len_dev,
    const DSpark16BatchParams* __restrict__ bparams,
    uint32_t ring_slots, uint32_t sliding_window, uint32_t sink_pins, bool is_causal,
    bool adapt_splits = true, bool evict_long_kv = false)
{
    constexpr uint32_t kHeadDim = 128u;

    __shared__ union {
        struct {
            uint4 q[4][16][16];    /* 16 KiB: 4 Q-pairs x 16 rows x 128 BF16 (XOR-swizzled) */
            uint4 k[2][16][16];    /*  8 KiB: 2 K-tiles x 16 rows x 128 BF16 (XOR-swizzled) */
            uint4 v[2][16][16];    /*  8 KiB: 2 V-tiles x 16 rows x 128 BF16 (XOR-swizzled) */
        } qkv;
        float out[2][4][16][64];   /* 32 KiB: 2-warp epilogue reduction */
        float merge_ws[64][kDs16AttnFastMaxS]; /* 6 KiB: last-CTA split merge weights */
    } sm;
    __shared__ float s_m[4][16][2];
    __shared__ float s_l[4][16][2];
    __shared__ float s_ws[4][16][2];
    __shared__ float s_inv[64];
    __shared__ uint32_t s_is_last;

    const uint32_t n_octs      = (block_size + 7u) >> 3;
    const uint32_t grp_idx     = blockIdx.x;
    const uint32_t sp          = blockIdx.y;
    const uint32_t S_max       = gridDim.y;
    const uint32_t q_oct       = grp_idx % n_octs;
    const uint32_t tmp_grp     = grp_idx / n_octs;
    const uint32_t kvh         = tmp_grp % kv_heads;
    const uint32_t b_idx       = IS_BATCH ? (tmp_grp / kv_heads) : 0u;
    const uint32_t qi_oct_base = q_oct * 8u;
    const uint32_t qh_base     = kvh * 8u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t pair   = warp >> 1;  /* 0..3: Q-pair inside 8-token oct */
    const uint32_t w_sub  = warp & 1u;  /* 0..1: 2 warps per Q-pair */
    const uint32_t g      = lane >> 2;
    const uint32_t t_lane = lane & 3u;

    const uint32_t q_dim     = q_heads * kHeadDim;
    const uint32_t kv_dim    = kv_heads * kHeadDim;
    const uint32_t ring_mask = ring_slots - 1u;

    const uint32_t sess = IS_BATCH ? bparams->session_ids[b_idx] : 0u;
    const __nv_bfloat16* k_ring = IS_BATCH ? k_ring_ptrs[sess] : k_ring_single;
    const __nv_bfloat16* v_ring = IS_BATCH ? v_ring_ptrs[sess] : v_ring_single;
    const __nv_bfloat16* k_sink = IS_BATCH ? (k_sink_ptrs ? k_sink_ptrs[sess] : nullptr) : k_sink_single;
    const __nv_bfloat16* v_sink = IS_BATCH ? (v_sink_ptrs ? v_sink_ptrs[sess] : nullptr) : v_sink_single;

    const int64_t prefix_len = IS_BATCH ? bparams->prefix_len[b_idx] : *prefix_len_dev;
    const int64_t q_pos_oct  = prefix_len + (int64_t)qi_oct_base;
    int64_t k_min_oct = 0;
    if (sliding_window > 0u) {
        const int64_t w_oct = q_pos_oct - (int64_t)(sliding_window - 1u);
        if (w_oct > k_min_oct) k_min_oct = w_oct;
    }
    const int64_t r_lo = prefix_len - (int64_t)ring_slots;
    if (r_lo > k_min_oct) k_min_oct = r_lo;

    const int64_t sink_cnt    = (k_sink != nullptr && sink_pins > 0u && k_min_oct > 0)
                              ? ((k_min_oct < (int64_t)sink_pins) ? k_min_oct : (int64_t)sink_pins)
                              : 0;
    const int64_t ctx_count   = (prefix_len > k_min_oct) ? (prefix_len - k_min_oct) : 0;
    const uint32_t qi_oct_end = min(block_size, qi_oct_base + 8u);
    const int64_t blk_k_oct   = is_causal ? (int64_t)qi_oct_end : (int64_t)block_size;
    const int64_t total_k_oct = sink_cnt + ctx_count + blk_k_oct;
    const uint32_t n_chunks_u = (total_k_oct > 0) ? (uint32_t)((total_k_oct + 31) >> 5) : 1u;

    uint32_t active_splits = 1u;
    if (S_max > 1u) {
        if (adapt_splits) {
            /* Track 42A: Context-adaptive split-K prevents short-ctx split-merge overhead
             * (structured prompts ctx=100..600): <=512 -> cap 4, <=1280 -> cap 8, >1280 -> S_max (16).
             * Require >= 4 chunks/split so tiny contexts (<=128) run 1-pass with ZERO split_o traffic! */
            const uint32_t s_cap = (ctx_count <= 512) ? min(S_max, 4u)
                                 : ((ctx_count <= 1280) ? min(S_max, 8u) : S_max);
            if (n_chunks_u > 4u) {
                const uint32_t want = (n_chunks_u + 3u) >> 2;
                active_splits = min(s_cap, want);
            }
        } else if (n_chunks_u > 2u) {
            const uint32_t want = (n_chunks_u + 1u) >> 1;
            active_splits = min(S_max, want);
        }
    }
    if (sp >= active_splits) return;

    const int64_t ch_lo = (int64_t)((sp * n_chunks_u) / active_splits);
    const int64_t ch_hi = (int64_t)(((sp + 1u) * n_chunks_u) / active_splits);

    const uint64_t b_row_off = IS_BATCH ? ((uint64_t)b_idx * block_size) : 0ull;
    const __nv_bfloat16* q_s     = q     + b_row_off * q_dim;
    const __nv_bfloat16* k_blk_s = k_blk + b_row_off * kv_dim;
    const __nv_bfloat16* v_blk_s = v_blk + b_row_off * kv_dim;
    __nv_bfloat16*       out_s   = out   + b_row_off * q_dim;

    /* 1) Cooperatively load 4 Q-pairs (64 rows x 128 BF16 = 16 KiB) */
    {
        const uint32_t r  = tid >> 4;
        const uint32_t c  = tid & 15u;
        const uint32_t qh = qh_base + (r & 7u);
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t qi = qi_oct_base + p * 2u + (r >> 3);
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (qi < block_size) {
                qv = *(const uint4*)(q_s + (uint64_t)qi * q_dim + (uint64_t)qh * kHeadDim + c * 8u);
            }
            sm.qkv.q[p][r][c ^ (r & 7u)] = qv;
        }
    }

    const uint32_t qi0 = qi_oct_base + pair * 2u;
    const uint32_t qi1 = qi0 + 1u;
    const bool pair_valid = (qi0 < block_size);
    const bool has_qi1    = (qi1 < block_size);
    int64_t k_min0 = (r_lo > 0) ? r_lo : 0;
    int64_t k_min1 = k_min0;
    if (sliding_window > 0u) {
        const int64_t w0 = prefix_len + (int64_t)qi0 - (int64_t)(sliding_window - 1u);
        const int64_t w1 = prefix_len + (int64_t)qi1 - (int64_t)(sliding_window - 1u);
        if (w0 > k_min0) k_min0 = w0;
        if (w1 > k_min1) k_min1 = w1;
    }
    const int64_t pin_end_kt    = (k_sink != nullptr && sink_pins > 0u) ? (int64_t)sink_pins : 0;
    const int64_t win_start_kt0 = sink_cnt + ((k_min0 > k_min_oct) ? (k_min0 - k_min_oct) : 0);
    const int64_t win_start_kt1 = sink_cnt + ((k_min1 > k_min_oct) ? (k_min1 - k_min_oct) : 0);
    const int64_t k_max0        = sink_cnt + ctx_count + (is_causal ? (int64_t)(qi0 + 1u) : (int64_t)block_size);
    const int64_t k_max1        = sink_cnt + ctx_count + (is_causal ? (int64_t)(qi1 + 1u) : (int64_t)block_size);

    const float inv_s = 0.08838834764831845f; /* exact 1/sqrt(128) */
    const uint64_t kvh_off = (uint64_t)kvh * kHeadDim;

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f; }

    const uint32_t q_ld_r  = lane & 15u;
    const uint32_t q_ld_c1 = (lane >> 4) & 1u;
    const uint32_t k_ld_r  = ((lane >> 1) & 8u) | (lane & 7u);
    const uint32_t k_ld_c1 = (lane >> 3) & 1u;
    const uint32_t ld_r    = tid >> 4;
    const uint32_t ld_c    = tid & 15u;
    const uint32_t ld_c_sw = ld_c ^ (ld_r & 7u);

    /* 2) Main KV chunk loop: 256 threads load 32 K + 32 V rows ONCE, reused by all 4 Q-pairs!
     * Track 42A: Keep k_ring/v_ring L2-hot across all 3 Q-octs & short-ctx rounds (no evict_first
     * on short/medium ctx; opt-in evict_first only on ctx > 1280 when evict_long_kv is enabled). */
    const bool use_evict_kv = evict_long_kv && (ctx_count > 1280);
    const uint64_t kv_pol = l2_evict_first_policy();
    for (int64_t ch = ch_lo; ch < ch_hi; ++ch) {
        const int64_t chunk_base = ch << 5;
        #pragma unroll
        for (uint32_t t = 0u; t < 2u; ++t) {
            const int64_t kt = chunk_base + (int64_t)(t * 16u + ld_r);
            uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
            uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
            if (kt < total_k_oct) {
                if (kt < sink_cnt) {
                    const uint64_t off = (uint64_t)kt * kv_dim + kvh_off + ld_c * 8u;
                    kv_k = *(const uint4*)(k_sink + off);
                    kv_v = *(const uint4*)(v_sink + off);
                } else if (kt < sink_cnt + ctx_count) {
                    const uint64_t off = (uint64_t)((uint32_t)(k_min_oct + (kt - sink_cnt)) & ring_mask) * kv_dim + kvh_off + ld_c * 8u;
                    if (use_evict_kv) {
                        kv_k = ld_evict_first_u4((const uint4*)(k_ring + off), kv_pol);
                        kv_v = ld_evict_first_u4((const uint4*)(v_ring + off), kv_pol);
                    } else {
                        kv_k = *(const uint4*)(k_ring + off);
                        kv_v = *(const uint4*)(v_ring + off);
                    }
                } else {
                    const uint64_t off = (uint64_t)(kt - sink_cnt - ctx_count) * kv_dim + kvh_off + ld_c * 8u;
                    kv_k = *(const uint4*)(k_blk_s + off);
                    kv_v = *(const uint4*)(v_blk_s + off);
                }
            }
            sm.qkv.k[t][ld_r][ld_c_sw] = kv_k;
            sm.qkv.v[t][ld_r][ld_c_sw] = kv_v;
        }
        __syncthreads();

        const int64_t t_base = chunk_base + (int64_t)(w_sub * 16u);
        if (pair_valid && t_base < total_k_oct) {
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t qa0, qa1, qa2, qa3;
                uint32_t kb0_0, kb0_1, kb1_0, kb1_1;
                const uint32_t qc = (ks << 1) | q_ld_c1;
                const uint32_t kc = (ks << 1) | k_ld_c1;
                ds16_ldmatrix_x4(qa0, qa1, qa2, qa3,
                    (uint32_t)__cvta_generic_to_shared(&sm.qkv.q[pair][q_ld_r][qc ^ (q_ld_r & 7u)]));
                ds16_ldmatrix_x4(kb0_0, kb0_1, kb1_0, kb1_1,
                    (uint32_t)__cvta_generic_to_shared(&sm.qkv.k[w_sub][k_ld_r][kc ^ (k_ld_r & 7u)]));
                mma_m16n8k16_bf16_f32(s0_0, s0_1, s0_2, s0_3, qa0, qa1, qa2, qa3, kb0_0, kb0_1);
                mma_m16n8k16_bf16_f32(s1_0, s1_1, s1_2, s1_3, qa0, qa1, qa2, qa3, kb1_0, kb1_1);
            }

            const int64_t kt0 = t_base + (int64_t)(2u * t_lane);
            const int64_t kt1 = kt0 + 1;
            const int64_t kt2 = kt0 + 8;
            const int64_t kt3 = kt0 + 9;

            s0_0 = (kt0 < k_max0 && (kt0 < pin_end_kt || kt0 >= win_start_kt0)) ? (s0_0 * inv_s) : -INFINITY;
            s0_1 = (kt1 < k_max0 && (kt1 < pin_end_kt || kt1 >= win_start_kt0)) ? (s0_1 * inv_s) : -INFINITY;
            s1_0 = (kt2 < k_max0 && (kt2 < pin_end_kt || kt2 >= win_start_kt0)) ? (s1_0 * inv_s) : -INFINITY;
            s1_1 = (kt3 < k_max0 && (kt3 < pin_end_kt || kt3 >= win_start_kt0)) ? (s1_1 * inv_s) : -INFINITY;

            s0_2 = (has_qi1 && kt0 < k_max1 && (kt0 < pin_end_kt || kt0 >= win_start_kt1)) ? (s0_2 * inv_s) : -INFINITY;
            s0_3 = (has_qi1 && kt1 < k_max1 && (kt1 < pin_end_kt || kt1 >= win_start_kt1)) ? (s0_3 * inv_s) : -INFINITY;
            s1_2 = (has_qi1 && kt2 < k_max1 && (kt2 < pin_end_kt || kt2 >= win_start_kt1)) ? (s1_2 * inv_s) : -INFINITY;
            s1_3 = (has_qi1 && kt3 < k_max1 && (kt3 < pin_end_kt || kt3 >= win_start_kt1)) ? (s1_3 * inv_s) : -INFINITY;

            float m_tile0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));

            float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
            if (m_tile0 > -INFINITY) {
                const float m_new0 = fmaxf(m0, m_tile0);
                const float alpha0 = (l0 > 0.0f) ? __expf(m0 - m_new0) : 0.0f;
                p00 = (s0_0 > -INFINITY) ? __expf(s0_0 - m_new0) : 0.0f;
                p01 = (s0_1 > -INFINITY) ? __expf(s0_1 - m_new0) : 0.0f;
                p10 = (s1_0 > -INFINITY) ? __expf(s1_0 - m_new0) : 0.0f;
                p11 = (s1_1 > -INFINITY) ? __expf(s1_1 - m_new0) : 0.0f;
                float lt0 = (p00 + p01) + (p10 + p11);
                lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
                lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
                l0 = fmaf(l0, alpha0, lt0);
                m0 = m_new0;
                #pragma unroll
                for (int d = 0; d < 16; ++d) { o0[d] *= alpha0; o1[d] *= alpha0; }
            }

            float m_tile1 = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

            float p02 = 0.0f, p03 = 0.0f, p12 = 0.0f, p13 = 0.0f;
            if (m_tile1 > -INFINITY) {
                const float m_new1 = fmaxf(m1, m_tile1);
                const float alpha1 = (l1 > 0.0f) ? __expf(m1 - m_new1) : 0.0f;
                p02 = (s0_2 > -INFINITY) ? __expf(s0_2 - m_new1) : 0.0f;
                p03 = (s0_3 > -INFINITY) ? __expf(s0_3 - m_new1) : 0.0f;
                p12 = (s1_2 > -INFINITY) ? __expf(s1_2 - m_new1) : 0.0f;
                p13 = (s1_3 > -INFINITY) ? __expf(s1_3 - m_new1) : 0.0f;
                float lt1 = (p02 + p03) + (p12 + p13);
                lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
                lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
                l1 = fmaf(l1, alpha1, lt1);
                m1 = m_new1;
                #pragma unroll
                for (int d = 0; d < 16; ++d) { o2[d] *= alpha1; o3[d] *= alpha1; }
            }

            auto pack_p = [](float lo, float hi) -> uint32_t {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
                return *(const uint32_t*)&b2;
            };
            const uint32_t pa0 = pack_p(p00, p01);
            const uint32_t pa1 = pack_p(p02, p03);
            const uint32_t pa2 = pack_p(p10, p11);
            const uint32_t pa3 = pack_p(p12, p13);

            #pragma unroll
            for (int ds = 0; ds < 8; ++ds) {
                uint32_t vb0_0, vb0_1, vb1_0, vb1_1;
                const uint32_t vc = ((uint32_t)ds << 1) | q_ld_c1;
                ds16_ldmatrix_x4_trans(vb0_0, vb0_1, vb1_0, vb1_1,
                    (uint32_t)__cvta_generic_to_shared(&sm.qkv.v[w_sub][q_ld_r][vc ^ (q_ld_r & 7u)]));
                mma_m16n8k16_bf16_f32(o0[2 * ds],     o1[2 * ds],     o2[2 * ds],     o3[2 * ds],
                                      pa0, pa1, pa2, pa3, vb0_0, vb0_1);
                mma_m16n8k16_bf16_f32(o0[2 * ds + 1], o1[2 * ds + 1], o2[2 * ds + 1], o3[2 * ds + 1],
                                      pa0, pa1, pa2, pa3, vb1_0, vb1_1);
            }
        }
        __syncthreads();
    }

    /* 3) 2-warp epilogue per Q-pair */
    if (t_lane == 0u) {
        s_m[pair][g][w_sub]      = m0; s_l[pair][g][w_sub]      = l0;
        s_m[pair][g + 8u][w_sub] = m1; s_l[pair][g + 8u][w_sub] = l1;
    }
    __syncthreads();

    const uint64_t base_slot = (uint64_t)grp_idx * S_max;
    const uint64_t my_slot   = base_slot + sp;

    if (tid < 64u) {
        const uint32_t p = tid >> 4;
        const uint32_t r = tid & 15u;
        const float ma = s_m[p][r][0];
        const float la = s_l[p][r][0];
        const float mb = s_m[p][r][1];
        const float lb = s_l[p][r][1];
        const float m_all = fmaxf(ma, mb);
        const float wsa = (la > 0.0f) ? __expf(ma - m_all) : 0.0f;
        const float wsb = (lb > 0.0f) ? __expf(mb - m_all) : 0.0f;
        const float l_all = fmaf(la, wsa, lb * wsb);
        s_ws[p][r][0] = wsa;
        s_ws[p][r][1] = wsb;
        if (active_splits == 1u) {
            s_inv[tid] = (l_all > 0.0f) ? __fdividef(1.0f, l_all) : 0.0f;
        } else {
            split_ml[(my_slot * 64u + tid) * 2u + 0u] = m_all;
            split_ml[(my_slot * 64u + tid) * 2u + 1u] = l_all;
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t d = pass * 8u + j;
            sm.out[w_sub][pair][g][j * 8u + 2u * t_lane]          = o0[d];
            sm.out[w_sub][pair][g][j * 8u + 2u * t_lane + 1u]     = o1[d];
            sm.out[w_sub][pair][g + 8u][j * 8u + 2u * t_lane]     = o2[d];
            sm.out[w_sub][pair][g + 8u][j * 8u + 2u * t_lane + 1u]= o3[d];
        }
        __syncthreads();

        const uint32_t r_sub = tid >> 4;
        const uint32_t c4    = (tid & 15u) << 2;
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t row = (p << 4) | r_sub;
            const float w0 = s_ws[p][r_sub][0];
            const float w1 = s_ws[p][r_sub][1];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (w0 > 0.0f) {
                a0 = sm.out[0][p][r_sub][c4]      * w0;
                a1 = sm.out[0][p][r_sub][c4 + 1u] * w0;
                a2 = sm.out[0][p][r_sub][c4 + 2u] * w0;
                a3 = sm.out[0][p][r_sub][c4 + 3u] * w0;
            }
            if (w1 > 0.0f) {
                a0 = fmaf(sm.out[1][p][r_sub][c4],      w1, a0);
                a1 = fmaf(sm.out[1][p][r_sub][c4 + 1u], w1, a1);
                a2 = fmaf(sm.out[1][p][r_sub][c4 + 2u], w1, a2);
                a3 = fmaf(sm.out[1][p][r_sub][c4 + 3u], w1, a3);
            }
            if (active_splits == 1u) {
                const uint32_t out_qi = qi_oct_base + p * 2u + (r_sub >> 3);
                if (out_qi < block_size) {
                    const uint32_t out_qh = qh_base + (r_sub & 7u);
                    const float inv = s_inv[row];
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0 * inv, a1 * inv);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2 * inv, a3 * inv);
                    *(uint2*)(out_s + (uint64_t)out_qi * q_dim + (uint64_t)out_qh * kHeadDim + pass * 64u + c4) =
                        make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
                }
            } else {
                *(float4*)(split_o + (my_slot * 64u + row) * 128u + pass * 64u + c4) =
                    make_float4(a0, a1, a2, a3);
            }
        }
        if (pass == 0u) __syncthreads();
    }

    if (active_splits == 1u) return;

    /* 4) Deterministic ascending last-arrival merge (L2-hot via __ldcg, zero extra launch!) */
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const uint32_t done = atomicAdd(&split_cnt[grp_idx], 1u) + 1u;
        s_is_last = (done == active_splits) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;
    if (tid == 0u) split_cnt[grp_idx] = 0u;

    if (tid < 64u) {
        float m_all = -INFINITY;
        for (uint32_t s = 0u; s < active_splits; ++s) {
            const float ms = __ldcg(&split_ml[((base_slot + s) * 64u + tid) * 2u + 0u]);
            m_all = fmaxf(m_all, ms);
        }
        float l_all = 0.0f;
        for (uint32_t s = 0u; s < active_splits; ++s) {
            const float ms = __ldcg(&split_ml[((base_slot + s) * 64u + tid) * 2u + 0u]);
            const float ls = __ldcg(&split_ml[((base_slot + s) * 64u + tid) * 2u + 1u]);
            const float ws = (ls > 0.0f) ? __expf(ms - m_all) : 0.0f;
            sm.merge_ws[tid][s] = ws;
            l_all = fmaf(ls, ws, l_all);
        }
        s_inv[tid] = (l_all > 0.0f) ? __fdividef(1.0f, l_all) : 0.0f;
    }
    __syncthreads();

    const uint32_t c4 = lane << 2;
    #pragma unroll
    for (uint32_t rb = 0u; rb < 64u; rb += 8u) {
        const uint32_t row = rb + warp;
        const uint32_t p   = row >> 4;
        const uint32_t r   = row & 15u;
        const uint32_t out_qi = qi_oct_base + p * 2u + (r >> 3);
        if (out_qi < block_size) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t s = 0u; s < active_splits; ++s) {
                const float ws = sm.merge_ws[row][s];
                if (ws > 0.0f) {
                    const float4 v = __ldcg((const float4*)(split_o + ((base_slot + s) * 64u + row) * 128u + c4));
                    a0 = fmaf(v.x, ws, a0);
                    a1 = fmaf(v.y, ws, a1);
                    a2 = fmaf(v.z, ws, a2);
                    a3 = fmaf(v.w, ws, a3);
                }
            }
            const float inv = s_inv[row];
            const uint32_t out_qh = qh_base + (r & 7u);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0 * inv, a1 * inv);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2 * inv, a3 * inv);
            *(uint2*)(out_s + (uint64_t)out_qi * q_dim + (uint64_t)out_qh * kHeadDim + c4) =
                make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
        }
    }
}

/* SM121 BF16-TC Block FlashAttention (D=128, GQA 8:1, any block_size <= 24, power-of-2 ring + sink pins) */
template <bool IS_BATCH>
__global__ void __launch_bounds__(256)
ds16_block_attention_d128_gqa8_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ring_single,
    const __nv_bfloat16* __restrict__ v_ring_single,
    const __nv_bfloat16* __restrict__ k_sink_single,
    const __nv_bfloat16* __restrict__ v_sink_single,
    __nv_bfloat16* const* __restrict__ k_ring_ptrs,
    __nv_bfloat16* const* __restrict__ v_ring_ptrs,
    __nv_bfloat16* const* __restrict__ k_sink_ptrs,
    __nv_bfloat16* const* __restrict__ v_sink_ptrs,
    __nv_bfloat16* __restrict__ out,
    uint32_t block_size, uint32_t q_heads, uint32_t kv_heads,
    const int64_t* __restrict__ prefix_len_dev,
    const DSpark16BatchParams* __restrict__ bparams,
    uint32_t ring_slots, uint32_t sliding_window, uint32_t sink_pins, bool is_causal)
{
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kWarps   = 8u;

    __shared__ uint4 s_q[16][16];
    __shared__ union {
        uint4 kv[kWarps][16][16];
        float out[kWarps][16][64];
    } sm;
    __shared__ float s_m[16][kWarps];
    __shared__ float s_l[16][kWarps];

    const uint32_t kvh     = blockIdx.x;
    const uint32_t qi_base = blockIdx.y * 2u;
    const uint32_t b_idx   = IS_BATCH ? blockIdx.z : 0u;
    const uint32_t qh_base = kvh * 8u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2;
    const uint32_t t_lane  = lane & 3u;

    const uint32_t q_dim  = q_heads * kHeadDim;
    const uint32_t kv_dim = kv_heads * kHeadDim;
    const uint32_t ring_mask = ring_slots - 1u;
    const bool has_qi1 = (qi_base + 1u) < block_size;

    const uint64_t b_row_off = IS_BATCH ? ((uint64_t)b_idx * block_size) : 0ull;
    const __nv_bfloat16* q_s     = q     + b_row_off * q_dim;
    const __nv_bfloat16* k_blk_s = k_blk + b_row_off * kv_dim;
    const __nv_bfloat16* v_blk_s = v_blk + b_row_off * kv_dim;
    __nv_bfloat16*       out_s   = out   + b_row_off * q_dim;

    const uint32_t sess = IS_BATCH ? bparams->session_ids[b_idx] : 0u;
    const __nv_bfloat16* k_ring = IS_BATCH ? k_ring_ptrs[sess] : k_ring_single;
    const __nv_bfloat16* v_ring = IS_BATCH ? v_ring_ptrs[sess] : v_ring_single;
    const __nv_bfloat16* k_sink = IS_BATCH ? (k_sink_ptrs ? k_sink_ptrs[sess] : nullptr) : k_sink_single;
    const __nv_bfloat16* v_sink = IS_BATCH ? (v_sink_ptrs ? v_sink_ptrs[sess] : nullptr) : v_sink_single;

    {
        const uint32_t r  = tid >> 4;
        const uint32_t c  = tid & 15u;
        const uint32_t qi = qi_base + (r >> 3);
        const uint32_t qh = qh_base + (r & 7u);
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (qi < block_size) {
            qv = *(const uint4*)(q_s + (uint64_t)qi * q_dim + (uint64_t)qh * kHeadDim + c * 8u);
        }
        s_q[r][c ^ (r & 7u)] = qv;
    }

    const int64_t prefix_len = IS_BATCH ? bparams->prefix_len[b_idx] : *prefix_len_dev;
    const int64_t q_pos0 = prefix_len + (int64_t)qi_base;
    const int64_t q_pos1 = q_pos0 + 1;
    int64_t k_min0 = 0, k_min1 = 0;
    if (sliding_window > 0u) {
        const int64_t w0 = q_pos0 - (int64_t)(sliding_window - 1u);
        const int64_t w1 = q_pos1 - (int64_t)(sliding_window - 1u);
        if (w0 > k_min0) k_min0 = w0;
        if (w1 > k_min1) k_min1 = w1;
    }
    const int64_t r_lo = prefix_len - (int64_t)ring_slots;
    if (r_lo > k_min0) k_min0 = r_lo;
    if (r_lo > k_min1) k_min1 = r_lo;

    const int64_t sink_cnt  = (k_sink != nullptr && sink_pins > 0u && k_min0 > 0)
                            ? ((k_min0 < (int64_t)sink_pins) ? k_min0 : (int64_t)sink_pins)
                            : 0;
    const int64_t ctx_count = (prefix_len > k_min0) ? (prefix_len - k_min0) : 0;
    const int64_t blk_k0    = is_causal ? (int64_t)(qi_base + 1u) : (int64_t)block_size;
    const int64_t blk_k1    = has_qi1 ? (is_causal ? (int64_t)(qi_base + 2u) : (int64_t)block_size) : blk_k0;
    const int64_t k_max0    = sink_cnt + ctx_count + blk_k0;
    const int64_t total_k   = sink_cnt + ctx_count + blk_k1;
    const int64_t ctx_skip1 = (k_min1 > k_min0 && k_min0 >= (int64_t)sink_pins) ? (k_min1 - k_min0) : 0;

    __syncthreads();

    const float inv_s = 0.08838834764831845f; /* exact 1/sqrt(128) */
    const uint64_t kvh_off = (uint64_t)kvh * kHeadDim;

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = o1[d] = o2[d] = o3[d] = 0.0f; }

    const uint32_t q_ld_r  = lane & 15u;
    const uint32_t q_ld_c1 = (lane >> 4) & 1u;
    const uint32_t k_ld_r  = ((lane >> 1) & 8u) | (lane & 7u);
    const uint32_t k_ld_c1 = (lane >> 3) & 1u;
    const uint32_t st_r0   = lane >> 4;
    const uint32_t st_c    = lane & 15u;

    for (int64_t t_base = (int64_t)warp * 16; t_base < total_k; t_base += (int64_t)(kWarps * 16u)) {
        #pragma unroll
        for (uint32_t rr = 0u; rr < 16u; rr += 2u) {
            const uint32_t r = rr + st_r0;
            const int64_t kt = t_base + (int64_t)r;
            uint4 kv_val = make_uint4(0u, 0u, 0u, 0u);
            if (kt < total_k) {
                const __nv_bfloat16* k_row = (kt < sink_cnt)
                    ? (k_sink + (uint64_t)kt * kv_dim + kvh_off)
                    : ((kt < sink_cnt + ctx_count)
                        ? (k_ring  + (uint64_t)((uint32_t)(k_min0 + (kt - sink_cnt)) & ring_mask) * kv_dim + kvh_off)
                        : (k_blk_s + (uint64_t)(kt - sink_cnt - ctx_count) * kv_dim + kvh_off));
                kv_val = *(const uint4*)(k_row + st_c * 8u);
            }
            sm.kv[warp][r][st_c ^ (r & 7u)] = kv_val;
        }
        __syncwarp();

        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            uint32_t qa0, qa1, qa2, qa3;
            uint32_t kb0_0, kb0_1, kb1_0, kb1_1;
            const uint32_t qc = (ks << 1) | q_ld_c1;
            const uint32_t kc = (ks << 1) | k_ld_c1;
            ds16_ldmatrix_x4(qa0, qa1, qa2, qa3,
                (uint32_t)__cvta_generic_to_shared(&s_q[q_ld_r][qc ^ (q_ld_r & 7u)]));
            ds16_ldmatrix_x4(kb0_0, kb0_1, kb1_0, kb1_1,
                (uint32_t)__cvta_generic_to_shared(&sm.kv[warp][k_ld_r][kc ^ (k_ld_r & 7u)]));
            mma_m16n8k16_bf16_f32(s0_0, s0_1, s0_2, s0_3, qa0, qa1, qa2, qa3, kb0_0, kb0_1);
            mma_m16n8k16_bf16_f32(s1_0, s1_1, s1_2, s1_3, qa0, qa1, qa2, qa3, kb1_0, kb1_1);
        }
        __syncwarp();

        #pragma unroll
        for (uint32_t rr = 0u; rr < 16u; rr += 2u) {
            const uint32_t r = rr + st_r0;
            const int64_t kt = t_base + (int64_t)r;
            uint4 vv_val = make_uint4(0u, 0u, 0u, 0u);
            if (kt < total_k) {
                const __nv_bfloat16* v_row = (kt < sink_cnt)
                    ? (v_sink + (uint64_t)kt * kv_dim + kvh_off)
                    : ((kt < sink_cnt + ctx_count)
                        ? (v_ring  + (uint64_t)((uint32_t)(k_min0 + (kt - sink_cnt)) & ring_mask) * kv_dim + kvh_off)
                        : (v_blk_s + (uint64_t)(kt - sink_cnt - ctx_count) * kv_dim + kvh_off));
                vv_val = *(const uint4*)(v_row + st_c * 8u);
            }
            sm.kv[warp][r][st_c ^ (r & 7u)] = vv_val;
        }

        const int64_t kt0 = t_base + (int64_t)(2u * t_lane);
        const int64_t kt1 = kt0 + 1;
        const int64_t kt2 = kt0 + 8;
        const int64_t kt3 = kt0 + 9;

        s0_0 = (kt0 < k_max0) ? (s0_0 * inv_s) : -INFINITY;
        s0_1 = (kt1 < k_max0) ? (s0_1 * inv_s) : -INFINITY;
        s1_0 = (kt2 < k_max0) ? (s1_0 * inv_s) : -INFINITY;
        s1_1 = (kt3 < k_max0) ? (s1_1 * inv_s) : -INFINITY;

        s0_2 = (has_qi1 && kt0 < total_k && (kt0 < sink_cnt || kt0 >= sink_cnt + ctx_skip1)) ? (s0_2 * inv_s) : -INFINITY;
        s0_3 = (has_qi1 && kt1 < total_k && (kt1 < sink_cnt || kt1 >= sink_cnt + ctx_skip1)) ? (s0_3 * inv_s) : -INFINITY;
        s1_2 = (has_qi1 && kt2 < total_k && (kt2 < sink_cnt || kt2 >= sink_cnt + ctx_skip1)) ? (s1_2 * inv_s) : -INFINITY;
        s1_3 = (has_qi1 && kt3 < total_k && (kt3 < sink_cnt || kt3 >= sink_cnt + ctx_skip1)) ? (s1_3 * inv_s) : -INFINITY;

        float m_tile0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));

        float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
        if (m_tile0 > -INFINITY) {
            const float m_new0 = fmaxf(m0, m_tile0);
            const float alpha0 = (l0 > 0.0f) ? __expf(m0 - m_new0) : 0.0f;
            p00 = (s0_0 > -INFINITY) ? __expf(s0_0 - m_new0) : 0.0f;
            p01 = (s0_1 > -INFINITY) ? __expf(s0_1 - m_new0) : 0.0f;
            p10 = (s1_0 > -INFINITY) ? __expf(s1_0 - m_new0) : 0.0f;
            p11 = (s1_1 > -INFINITY) ? __expf(s1_1 - m_new0) : 0.0f;
            float lt0 = (p00 + p01) + (p10 + p11);
            lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
            lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0);
            m0 = m_new0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) { o0[d] *= alpha0; o1[d] *= alpha0; }
        }

        float m_tile1 = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

        float p02 = 0.0f, p03 = 0.0f, p12 = 0.0f, p13 = 0.0f;
        if (m_tile1 > -INFINITY) {
            const float m_new1 = fmaxf(m1, m_tile1);
            const float alpha1 = (l1 > 0.0f) ? __expf(m1 - m_new1) : 0.0f;
            p02 = (s0_2 > -INFINITY) ? __expf(s0_2 - m_new1) : 0.0f;
            p03 = (s0_3 > -INFINITY) ? __expf(s0_3 - m_new1) : 0.0f;
            p12 = (s1_2 > -INFINITY) ? __expf(s1_2 - m_new1) : 0.0f;
            p13 = (s1_3 > -INFINITY) ? __expf(s1_3 - m_new1) : 0.0f;
            float lt1 = (p02 + p03) + (p12 + p13);
            lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
            lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1);
            m1 = m_new1;
            #pragma unroll
            for (int d = 0; d < 16; ++d) { o2[d] *= alpha1; o3[d] *= alpha1; }
        }

        auto pack_p = [](float lo, float hi) -> uint32_t {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
            return *(const uint32_t*)&b2;
        };
        const uint32_t pa0 = pack_p(p00, p01);
        const uint32_t pa1 = pack_p(p02, p03);
        const uint32_t pa2 = pack_p(p10, p11);
        const uint32_t pa3 = pack_p(p12, p13);
        __syncwarp();

        #pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            uint32_t vb0_0, vb0_1, vb1_0, vb1_1;
            const uint32_t vc = ((uint32_t)ds << 1) | q_ld_c1;
            ds16_ldmatrix_x4_trans(vb0_0, vb0_1, vb1_0, vb1_1,
                (uint32_t)__cvta_generic_to_shared(&sm.kv[warp][q_ld_r][vc ^ (q_ld_r & 7u)]));
            mma_m16n8k16_bf16_f32(o0[2 * ds],     o1[2 * ds],     o2[2 * ds],     o3[2 * ds],
                                  pa0, pa1, pa2, pa3, vb0_0, vb0_1);
            mma_m16n8k16_bf16_f32(o0[2 * ds + 1], o1[2 * ds + 1], o2[2 * ds + 1], o3[2 * ds + 1],
                                  pa0, pa1, pa2, pa3, vb1_0, vb1_1);
        }
        __syncwarp();
    }

    if (t_lane == 0u) {
        s_m[g][warp]      = m0; s_l[g][warp]      = l0;
        s_m[g + 8u][warp] = m1; s_l[g + 8u][warp] = l1;
    }
    __syncthreads();

    /* Epilogue reduction across 8 warps in 2 slices of 64 cols (exact FP32 softmax merge) */
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t d_base = half * 8u;
        #pragma unroll
        for (uint32_t dj = 0u; dj < 8u; ++dj) {
            const uint32_t c0 = dj * 8u + 2u * t_lane;
            sm.out[warp][g][c0]           = o0[d_base + dj];
            sm.out[warp][g][c0 + 1u]      = o1[d_base + dj];
            sm.out[warp][g + 8u][c0]      = o2[d_base + dj];
            sm.out[warp][g + 8u][c0 + 1u] = o3[d_base + dj];
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < 16u * 64u; idx += 256u) {
            const uint32_t r = idx >> 6;
            const uint32_t c = idx & 63u;
            const uint32_t qi = qi_base + (r >> 3);
            if (qi < block_size) {
                float mg = -INFINITY;
                #pragma unroll
                for (uint32_t w = 0u; w < kWarps; ++w) mg = fmaxf(mg, s_m[r][w]);
                float lg = 0.0f, acc = 0.0f;
                if (mg > -INFINITY) {
                    #pragma unroll
                    for (uint32_t w = 0u; w < kWarps; ++w) {
                        const float lw = s_l[r][w];
                        if (lw > 0.0f) {
                            const float sc = __expf(s_m[r][w] - mg);
                            lg  = fmaf(lw, sc, lg);
                            acc = fmaf(sm.out[w][r][c], sc, acc);
                        }
                    }
                }
                const uint32_t qh = qh_base + (r & 7u);
                const float val = (lg > 0.0f) ? __fdividef(acc, lg) : 0.0f;
                out_s[(uint64_t)qi * q_dim + (uint64_t)qh * kHeadDim + half * 64u + c] =
                    __float2bfloat16_rn(val);
            }
        }
        __syncthreads();
    }
}

/* ============================================================================
 * WideEngram-56 Query Projection + Fused Rank-256 Selector Walk
 * ============================================================================ */

/* Computes q34[slot, 64] = pred_h[slot] @ q_proj^T and q56[slot, 64] = pred_h[slot] @ q_proj_56^T */
__global__ void __launch_bounds__(256)
ds16_engram_qproj_kernel(
    float* __restrict__ q34_out,
    float* __restrict__ q56_out,
    const __nv_bfloat16* __restrict__ pred_h,
    const __nv_bfloat16* __restrict__ q_proj,
    const __nv_bfloat16* __restrict__ q_proj_56,
    uint32_t slots, uint32_t gate_dim, uint32_t hidden)
{
    const uint32_t slot = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5; /* 8 warps/CTA */
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d    = blockIdx.y * 8u + warp;
    if (slot >= slots || d >= gate_dim) return;

    const uint4* x_u4  = (const uint4*)(pred_h + (uint64_t)slot * hidden);
    const uint4* w0_u4 = (const uint4*)(q_proj + (uint64_t)d * hidden);
    const uint4* w1_u4 = (const uint4*)(q_proj_56 + (uint64_t)d * hidden);
    const uint32_t n_u4 = hidden >> 3;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t c = lane; c < n_u4; c += 32u) {
        const uint4 xv  = x_u4[c];
        const uint4 w0v = w0_u4[c];
        const uint4 w1v = w1_u4[c];
        const float x0 = bf16x2_lo_f32(xv.x), x1 = bf16x2_hi_f32(xv.x);
        const float x2 = bf16x2_lo_f32(xv.y), x3 = bf16x2_hi_f32(xv.y);
        const float x4 = bf16x2_lo_f32(xv.z), x5 = bf16x2_hi_f32(xv.z);
        const float x6 = bf16x2_lo_f32(xv.w), x7 = bf16x2_hi_f32(xv.w);
        a0 = fmaf(x0, bf16x2_lo_f32(w0v.x), fmaf(x1, bf16x2_hi_f32(w0v.x),
             fmaf(x2, bf16x2_lo_f32(w0v.y), fmaf(x3, bf16x2_hi_f32(w0v.y),
             fmaf(x4, bf16x2_lo_f32(w0v.z), fmaf(x5, bf16x2_hi_f32(w0v.z),
             fmaf(x6, bf16x2_lo_f32(w0v.w), fmaf(x7, bf16x2_hi_f32(w0v.w), a0))))))));
        a1 = fmaf(x0, bf16x2_lo_f32(w1v.x), fmaf(x1, bf16x2_hi_f32(w1v.x),
             fmaf(x2, bf16x2_lo_f32(w1v.y), fmaf(x3, bf16x2_hi_f32(w1v.y),
             fmaf(x4, bf16x2_lo_f32(w1v.z), fmaf(x5, bf16x2_hi_f32(w1v.z),
             fmaf(x6, bf16x2_lo_f32(w1v.w), fmaf(x7, bf16x2_hi_f32(w1v.w), a1))))))));
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0u) {
        q34_out[(uint64_t)slot * gate_dim + d] = a0;
        q56_out[(uint64_t)slot * gate_dim + d] = a1;
    }
}

static __device__ __forceinline__ uint32_t ds16_engram_hash_dev(
    const int32_t* __restrict__ sm_hist,
    uint32_t start_idx, uint32_t order,
    uint64_t seed, const uint64_t* __restrict__ mults, uint32_t mod)
{
    uint64_t h = seed;
    for (uint32_t i = 0u; i < order; ++i) {
        const uint64_t x = (uint64_t)((int64_t)sm_hist[start_idx + i] + 1LL);
        h ^= x * mults[i];
    }
    h ^= (h >> 33);
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= (h >> 33);
    if ((mod & (mod - 1u)) == 0u) {
        return (uint32_t)h & (mod - 1u);
    }
    return ((uint32_t)h) % mod;
}

/* Fused Rank-256 Selector + Parallel 8-Table WideEngram-56 Walk (1 CTA for B=1, B CTAs for batched; STACK:0 LOCAL:0) */
template <bool IS_BATCH>
__global__ void __launch_bounds__(512, 1)
ds16_selector_engram_walk_kernel(
    const int32_t* __restrict__ cand_sub_ids,   /* [B * gamma, top_k] */
    const float* __restrict__ unary_logits,     /* [B * gamma, top_k] */
    const __nv_bfloat16* __restrict__ h_sel,    /* [B * gamma, rank] */
    const void* __restrict__ pred_cb,           /* [vocab_size, rank] BF16 or FP8 */
    const float* __restrict__ pred_cb_scales,   /* [vocab_size] when FP8, else nullptr */
    const void* __restrict__ succ_cb,           /* [draft_vocab_size, rank] BF16 or FP8 */
    const float* __restrict__ succ_cb_scales,   /* [draft_vocab_size] when FP8, else nullptr */
    const int32_t* __restrict__ sub_ids,        /* [draft_vocab_size] -> target vocab ID */
    const int32_t* __restrict__ tok_ring_single,/* [ring_slots] when !IS_BATCH */
    int32_t* const* __restrict__ tok_ring_ptrs, /* [max_sessions] when IS_BATCH */
    uint32_t ring_slots,
    const float* __restrict__ q34,              /* [B * gamma, gate_dim] or nullptr */
    const float* __restrict__ q56,              /* [B * gamma, gate_dim] or nullptr */
    const DS16EngramDeviceDesc* __restrict__ ed_ptr,
    DSpark16DeviceParams* __restrict__ params,
    DSpark16BatchParams* __restrict__ bparams,
    uint32_t slots, uint32_t top_k, uint32_t rank,
    uint32_t vocab_size, bool use_hproj_mod, bool has_engram, uint32_t cost_mode = 2u)
{
    const uint32_t b_idx  = IS_BATCH ? blockIdx.x : 0u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;   /* 16 warps */
    const uint32_t lane   = tid & 31u;
    const uint32_t nwarps = 16u;

    __shared__ int32_t sm_hist[32];
    __shared__ __align__(16) float sm_q[DSPARK16_MAX_SEL_RANK];
    __shared__ __align__(16) float sm_etab[DSPARK16_ENGRAM_TABLES][256]; /* 8 KiB: all 8 tables fetched in parallel! */
    __shared__ __align__(16) float sm_e34[256];
    __shared__ __align__(16) float sm_e56[256];
    __shared__ float   sm_k34[64];
    __shared__ float   sm_k56[64];
    __shared__ float   sm_scores[DSPARK16_MAX_TOPK];
    __shared__ float   sm_slot_p[DSPARK16_MAX_DRAFT];
    __shared__ float   sm_g34;
    __shared__ float   sm_g56;
    __shared__ uint32_t sm_hidx[DSPARK16_ENGRAM_TABLES];
    __shared__ float    sm_esc[DSPARK16_ENGRAM_TABLES];

    const uint32_t sess       = IS_BATCH ? bparams->session_ids[b_idx] : 0u;
    const int32_t* tok_ring   = IS_BATCH ? tok_ring_ptrs[sess] : tok_ring_single;
    const int64_t  prefix_len = IS_BATCH ? bparams->prefix_len[b_idx] : params->prefix_len;
    const uint32_t en_flag    = IS_BATCH ? bparams->engram_active : params->engram_active;
    const bool do_engram = has_engram && (ed_ptr != nullptr) && (en_flag != 0u) && (q34 != nullptr) && (q56 != nullptr);

    const uint32_t slot_base = IS_BATCH ? (b_idx * slots) : 0u;
    const uint32_t blk_w     = IS_BATCH ? bparams->block_size : (slots + 1u);

    /* Seed sm_hist[0..4] from tok_ring[prefix_len-5..prefix_len-1], sm_hist[5] = anchor_token */
    if (tid < 5u) {
        const int64_t p = prefix_len - 5LL + (int64_t)tid;
        sm_hist[tid] = (p >= 0) ? tok_ring[(uint32_t)p & (ring_slots - 1u)] : 0;
    } else if (tid == 5u) {
        sm_hist[5] = IS_BATCH ? bparams->block_ids[b_idx * blk_w] : params->block_ids[0];
    }
    __syncthreads();

    for (uint32_t slot = 0u; slot < slots; ++slot) {
        const uint32_t gslot = slot_base + slot;
        int32_t pred_tok = sm_hist[5u + slot];
        if (pred_tok < 0 || (uint32_t)pred_tok >= vocab_size) pred_tok = 0;

        /* 1. Compute all 8 WideEngram hashes + scales in parallel with vectorized pred_cb * h_sel! */
        const uint64_t p_off = (uint64_t)pred_tok * rank;
        const uint64_t h_off = (uint64_t)gslot * rank;
        if (tid < DSPARK16_ENGRAM_TABLES && do_engram && rank >= 256u) {
            const int64_t avail_len = prefix_len + 1LL + (int64_t)slot;
            const uint32_t ord = 3u + (tid >> 1);
            if (avail_len >= (int64_t)ord) {
                const uint32_t s_idx = 6u + slot - ord;
                const uint32_t hidx  = ds16_engram_hash_dev(sm_hist, s_idx, ord,
                                                            ed_ptr->seed[tid], ed_ptr->mult[tid], ed_ptr->slots[tid]);
                sm_hidx[tid] = hidx;
                sm_esc[tid]  = ed_ptr->is_fp8 ? __half2float(ed_ptr->scales[tid][hidx]) : 1.0f;
            } else {
                sm_hidx[tid] = 0xFFFFFFFFu;
                sm_esc[tid]  = 0.0f;
            }
        }
        const float psc = (pred_cb_scales != nullptr) ? pred_cb_scales[pred_tok] : 1.0f;
        if (pred_cb_scales != nullptr && rank == 256u) {
            /* Vectorized 4-byte FP8 load + sm121 cvt.bf16x2.e4m3x2 (64 threads x 4 cols = 256) */
            if (tid < 64u) {
                const uint32_t col0 = tid << 2;
                const uint32_t q4 = *(const uint32_t*)(((const uint8_t*)pred_cb) + p_off + col0);
                uint32_t b01, b23;
                e4m3x4_to_bf16x2x2_sm121(q4, b01, b23);
                float h0 = 1.0f, h1 = 1.0f, h2 = 1.0f, h3 = 1.0f;
                if (use_hproj_mod) {
                    const uint2 hv = *(const uint2*)(h_sel + h_off + col0);
                    h0 = bf16x2_lo_f32(hv.x); h1 = bf16x2_hi_f32(hv.x);
                    h2 = bf16x2_lo_f32(hv.y); h3 = bf16x2_hi_f32(hv.y);
                }
                *(float4*)(sm_q + col0) = make_float4(
                    bf16x2_lo_f32(b01) * psc * h0,
                    bf16x2_hi_f32(b01) * psc * h1,
                    bf16x2_lo_f32(b23) * psc * h2,
                    bf16x2_hi_f32(b23) * psc * h3);
            }
        } else {
            for (uint32_t r = tid; r < rank; r += 512u) {
                const float pv = (pred_cb_scales != nullptr)
                    ? (e4m3_to_f32(((const uint8_t*)pred_cb)[p_off + r]) * psc)
                    : __bfloat162float(((const __nv_bfloat16*)pred_cb)[p_off + r]);
                const float hv = use_hproj_mod ? __bfloat162float(h_sel[h_off + r]) : 1.0f;
                sm_q[r] = pv * hv;
            }
        }
        __syncthreads();

        /* 2. Parallel 8-table WideEngram-56 fetch (512 threads = 8 tables x 64 threads x 4 contiguous cols!) */
        if (do_engram && rank >= 256u) {
            const uint32_t tbl   = tid >> 6;        /* 0..7 */
            const uint32_t chunk = tid & 63u;       /* 0..63 -> cols [chunk*4 .. chunk*4+3] */
            const uint32_t col0  = chunk << 2;
            const uint32_t hidx  = sm_hidx[tbl];
            if (hidx != 0xFFFFFFFFu) {
                if (ed_ptr->is_fp8) {
                    const uint32_t q4 = *(const uint32_t*)(((const uint8_t*)ed_ptr->tables[tbl]) + (uint64_t)hidx * 256u + col0);
                    uint32_t b01, b23;
                    e4m3x4_to_bf16x2x2_sm121(q4, b01, b23);
                    const float sc = sm_esc[tbl];
                    sm_etab[tbl][col0 + 0u] = bf16x2_lo_f32(b01) * sc;
                    sm_etab[tbl][col0 + 1u] = bf16x2_hi_f32(b01) * sc;
                    sm_etab[tbl][col0 + 2u] = bf16x2_lo_f32(b23) * sc;
                    sm_etab[tbl][col0 + 3u] = bf16x2_hi_f32(b23) * sc;
                } else {
                    const uint2 b4 = *(const uint2*)(((const __nv_bfloat16*)ed_ptr->tables[tbl]) + (uint64_t)hidx * 256u + col0);
                    sm_etab[tbl][col0 + 0u] = bf16x2_lo_f32(b4.x);
                    sm_etab[tbl][col0 + 1u] = bf16x2_hi_f32(b4.x);
                    sm_etab[tbl][col0 + 2u] = bf16x2_lo_f32(b4.y);
                    sm_etab[tbl][col0 + 3u] = bf16x2_hi_f32(b4.y);
                }
            } else {
                sm_etab[tbl][col0 + 0u] = 0.0f;
                sm_etab[tbl][col0 + 1u] = 0.0f;
                sm_etab[tbl][col0 + 2u] = 0.0f;
                sm_etab[tbl][col0 + 3u] = 0.0f;
            }
            __syncthreads();

            if (tid < 256u) {
                sm_e34[tid] = (sm_etab[0][tid] + sm_etab[1][tid]) + (sm_etab[2][tid] + sm_etab[3][tid]);
                sm_e56[tid] = (sm_etab[4][tid] + sm_etab[5][tid]) + (sm_etab[6][tid] + sm_etab[7][tid]);
            }
            __syncthreads();

            /* Vectorized 128-bit k34 = k_proj(e34) then k56 = k_proj_56(e56) (low reg pressure -> STACK:0 LOCAL:0) */
            const uint32_t gdim = ed_ptr->gate_dim; /* 64 */
            {
                const float4 ea = *(const float4*)(sm_e34 + (lane << 3));
                const float4 eb = *(const float4*)(sm_e34 + (lane << 3) + 4u);
                const __nv_bfloat16* kp = ed_ptr->k_proj;
                for (uint32_t d = warp; d < gdim; d += nwarps) {
                    const uint4 kv = *(const uint4*)(kp + (uint64_t)d * 256u + (lane << 3));
                    float s34 = fmaf(ea.x, bf16x2_lo_f32(kv.x), fmaf(ea.y, bf16x2_hi_f32(kv.x),
                                fmaf(ea.z, bf16x2_lo_f32(kv.y), fmaf(ea.w, bf16x2_hi_f32(kv.y),
                                fmaf(eb.x, bf16x2_lo_f32(kv.z), fmaf(eb.y, bf16x2_hi_f32(kv.z),
                                fmaf(eb.z, bf16x2_lo_f32(kv.w), eb.w * bf16x2_hi_f32(kv.w))))))));
                    s34 = warp_sum(s34);
                    if (lane == 0u) sm_k34[d] = s34;
                }
            }
            {
                const float4 ea = *(const float4*)(sm_e56 + (lane << 3));
                const float4 eb = *(const float4*)(sm_e56 + (lane << 3) + 4u);
                const __nv_bfloat16* kp = ed_ptr->k_proj_56;
                for (uint32_t d = warp; d < gdim; d += nwarps) {
                    const uint4 kv = *(const uint4*)(kp + (uint64_t)d * 256u + (lane << 3));
                    float s56 = fmaf(ea.x, bf16x2_lo_f32(kv.x), fmaf(ea.y, bf16x2_hi_f32(kv.x),
                                fmaf(ea.z, bf16x2_lo_f32(kv.y), fmaf(ea.w, bf16x2_hi_f32(kv.y),
                                fmaf(eb.x, bf16x2_lo_f32(kv.z), fmaf(eb.y, bf16x2_hi_f32(kv.z),
                                fmaf(eb.z, bf16x2_lo_f32(kv.w), eb.w * bf16x2_hi_f32(kv.w))))))));
                    s56 = warp_sum(s56);
                    if (lane == 0u) sm_k56[d] = s56;
                }
            }
            __syncthreads();

            if (warp == 0u) {
                const float* qr = q34 + (uint64_t)gslot * gdim;
                float dot = 0.0f, nq = 0.0f, nk = 0.0f;
                for (uint32_t d = lane; d < gdim; d += 32u) {
                    const float qv = qr[d], kv = sm_k34[d];
                    dot = fmaf(qv, kv, dot);
                    nq  = fmaf(qv, qv, nq);
                    nk  = fmaf(kv, kv, nk);
                }
                dot = warp_sum(dot); nq = warp_sum(nq); nk = warp_sum(nk);
                if (lane == 0u) {
                    const float cos_v = (nq > 0.0f && nk > 0.0f) ? (dot * rsqrtf(nq * nk + 1e-16f)) : 0.0f;
                    sm_g34 = __fdividef(1.0f, 1.0f + __expf(-(ed_ptr->gate_scale * cos_v + ed_ptr->gate_bias)));
                }
            } else if (warp == 1u) {
                const float* qr = q56 + (uint64_t)gslot * gdim;
                float dot = 0.0f, nq = 0.0f, nk = 0.0f;
                for (uint32_t d = lane; d < gdim; d += 32u) {
                    const float qv = qr[d], kv = sm_k56[d];
                    dot = fmaf(qv, kv, dot);
                    nq  = fmaf(qv, qv, nq);
                    nk  = fmaf(kv, kv, nk);
                }
                dot = warp_sum(dot); nq = warp_sum(nq); nk = warp_sum(nk);
                if (lane == 0u) {
                    const float cos_v = (nq > 0.0f && nk > 0.0f) ? (dot * rsqrtf(nq * nk + 1e-16f)) : 0.0f;
                    sm_g56 = __fdividef(1.0f, 1.0f + __expf(-(ed_ptr->gate_scale_56 * cos_v + ed_ptr->gate_bias_56)));
                }
            }
            __syncthreads();

            if (tid < 256u) {
                sm_q[tid] = fmaf(sm_g34, sm_e34[tid], fmaf(sm_g56, sm_e56[tid], sm_q[tid]));
            }
            __syncthreads();
        }

        /* 3. Score all top_k candidates in parallel (1 warp per candidate, vectorized 64b FP8 / 128b BF16!) */
        const uint64_t c_base = (uint64_t)gslot * top_k;
        for (uint32_t c = warp; c < top_k; c += nwarps) {
            const int32_t cid = cand_sub_ids[c_base + c];
            float dot = 0.0f;
            if (cid >= 0) {
                const uint64_t s_off = (uint64_t)cid * rank;
                if (succ_cb_scales != nullptr && rank == 256u) {
                    const uint2 sv = *(const uint2*)(((const uint8_t*)succ_cb) + s_off + (lane << 3));
                    uint32_t b01, b23, b45, b67;
                    e4m3x4_to_bf16x2x2_sm121(sv.x, b01, b23);
                    e4m3x4_to_bf16x2x2_sm121(sv.y, b45, b67);
                    const float4 q0 = *(const float4*)(sm_q + (lane << 3));
                    const float4 q1 = *(const float4*)(sm_q + (lane << 3) + 4u);
                    dot = fmaf(q0.x, bf16x2_lo_f32(b01),
                          fmaf(q0.y, bf16x2_hi_f32(b01),
                          fmaf(q0.z, bf16x2_lo_f32(b23),
                          fmaf(q0.w, bf16x2_hi_f32(b23),
                          fmaf(q1.x, bf16x2_lo_f32(b45),
                          fmaf(q1.y, bf16x2_hi_f32(b45),
                          fmaf(q1.z, bf16x2_lo_f32(b67),
                               q1.w * bf16x2_hi_f32(b67))))))));
                    dot = warp_sum(dot) * succ_cb_scales[cid];
                } else if (succ_cb_scales != nullptr) {
                    const uint8_t* sc8 = (const uint8_t*)succ_cb + s_off;
                    const float ssc = succ_cb_scales[cid];
                    for (uint32_t r = lane; r < rank; r += 32u) {
                        dot = fmaf(sm_q[r], e4m3_to_f32(sc8[r]), dot);
                    }
                    dot = warp_sum(dot) * ssc;
                } else if (rank == 256u) {
                    const uint4 sv = *(const uint4*)(((const __nv_bfloat16*)succ_cb) + s_off + (lane << 3));
                    const float4 q0 = *(const float4*)(sm_q + (lane << 3));
                    const float4 q1 = *(const float4*)(sm_q + (lane << 3) + 4u);
                    dot = fmaf(q0.x, bf16x2_lo_f32(sv.x),
                          fmaf(q0.y, bf16x2_hi_f32(sv.x),
                          fmaf(q0.z, bf16x2_lo_f32(sv.y),
                          fmaf(q0.w, bf16x2_hi_f32(sv.y),
                          fmaf(q1.x, bf16x2_lo_f32(sv.z),
                          fmaf(q1.y, bf16x2_hi_f32(sv.z),
                          fmaf(q1.z, bf16x2_lo_f32(sv.w),
                               q1.w * bf16x2_hi_f32(sv.w))))))));
                    dot = warp_sum(dot);
                } else {
                    const __nv_bfloat16* sc16 = (const __nv_bfloat16*)succ_cb + s_off;
                    for (uint32_t r = lane; r < rank; r += 32u) {
                        dot = fmaf(sm_q[r], __bfloat162float(sc16[r]), dot);
                    }
                    dot = warp_sum(dot);
                }
            }
            if (lane == 0u) {
                const float sc = (cid >= 0) ? (unary_logits[c_base + c] + dot) : -INFINITY;
                sm_scores[c] = sc;
                if constexpr (!IS_BATCH) {
                    params->topk_tokens[(uint64_t)slot * DSPARK16_MAX_TOPK + c] = (cid >= 0) ? sub_ids[cid] : -1;
                    params->topk_scores[(uint64_t)slot * DSPARK16_MAX_TOPK + c] = sc;
                }
            }
        }
        __syncthreads();

        /* 4. Warp-0 parallel argmax + softmax prob, advances history (32x faster than thread-0 serial expf!) */
        if (warp == 0u) {
            const float   lv = (lane < top_k) ? sm_scores[lane] : -INFINITY;
            float         bv = lv;
            uint32_t      bc = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, bc, off);
                if (ov > bv || (ov == bv && oc < bc)) {
                    bv = ov;
                    bc = oc;
                }
            }
            const float z = (lane < top_k) ? (lv - bv) : -100.0f;
            const float e = (lane < top_k && z >= -40.0f) ? __expf(z) : 0.0f;
            const float denom = warp_sum(e);
            if (lane == 0u) {
                const float prob = (denom > 0.0f) ? __fdividef(1.0f, denom) : 1.0f;
                const int32_t best_sub = cand_sub_ids[c_base + bc];
                const int32_t best_tgt = (best_sub >= 0) ? sub_ids[best_sub] : 0;
                if constexpr (IS_BATCH) {
                    const uint32_t out_i = b_idx * DSPARK16_MAX_DRAFT + slot;
                    bparams->draft_sub_ids[out_i] = best_sub;
                    bparams->draft_tokens[out_i]  = (best_tgt >= 0) ? best_tgt : 0;
                    bparams->slot_prob[out_i]     = prob;
                } else {
                    params->draft_sub_ids[slot] = best_sub;
                    params->draft_tokens[slot]  = (best_tgt >= 0) ? best_tgt : 0;
                    params->slot_prob[slot]     = prob;
                }
                sm_slot_p[slot]    = prob;
                sm_hist[6u + slot] = (best_tgt >= 0) ? best_tgt : 0;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const float p0 = (slots > 0u) ? sm_slot_p[0] : 0.0f;
        /* Adaptive verify width kd in [1..slots]: stop when cumulative expected gain/ms peaks */
        float cum = 1.0f, exp_acc = 0.0f, best_rate = -1.0f;
        uint32_t best_kd = 1u;
        for (uint32_t k = 1u; k <= slots; ++k) {
            cum *= 0.95f * sm_slot_p[k - 1u];
            exp_acc += cum;
            /* Calibrated GB10 Qwen4-35B-A3B round cost:
             *   cost_mode == 2: MOETRL1 (2.675 bpw) + fast DSpark24 (+0.45 ms/tok slope for kd=16..23!)
             *   cost_mode == 1: v3.13.0 MOEI3 opt-in
             *   cost_mode == 0: legacy 16.55 + 0.92*k */
            float cost;
            if (cost_mode == 2u) {
                if (k <= 8u)       cost = 11.80f + 0.85f * (float)k;
                else if (k <= 15u) cost = 18.60f + 0.58f * (float)(k - 8u);
                else               cost = 22.66f + 0.45f * (float)(k - 15u);
            } else if (cost_mode == 1u) {
                cost = (k <= 15u) ? (12.80f + 0.88f * (float)k)
                                  : (26.00f + 1.25f * (float)(k - 15u));
            } else {
                cost = 16.55f + 0.92f * (float)k;
            }
            const float rate = __fdividef(1.0f + exp_acc, cost);
            if (rate > best_rate) {
                best_rate = rate;
                best_kd   = k;
            }
        }
        if constexpr (IS_BATCH) {
            bparams->slot0_prob[b_idx]     = p0;
            bparams->recommended_kd[b_idx] = best_kd;
        } else {
            params->slot0_prob     = p0;
            params->recommended_kd = best_kd;
        }
    }
}

/* ============================================================================
 * Host State & Allocator Helpers
 * ============================================================================ */

struct DS16AllocTracker {
    std::vector<void*> ptrs;
    uint64_t total_bytes = 0ull;

    void* alloc(size_t bytes) {
        if (bytes == 0u) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        ptrs.push_back(p);
        total_bytes += (uint64_t)bytes;
        return p;
    }

    void free_all() {
        for (void* p : ptrs) {
            if (p) cudaFree(p);
        }
        ptrs.clear();
        total_bytes = 0ull;
    }
};

} /* anonymous namespace */

struct DSpark16Model {
    DSpark16Config    cfg{};
    DSpark16QuantMode quant_mode = DSPARK16_QUANT_NVFP4_FP8;
    bool              use_cuda_graph = true;
    uint32_t          ring_slots = 2048u;
    int64_t           committed_len = 0;

    DS16AllocTracker  alloc{};
    WeightTensor      target_embed{};
    DS16RopeArgs      rope{};

    /* Model weights */
    DS16Linear           fc{};
    DS16Linear           fc_hc4{};
    const __nv_bfloat16* hidden_norm = nullptr;
    const __nv_bfloat16* final_norm  = nullptr;
    DS16LayerWeights     layers[DSPARK16_MAX_LAYERS]{};
    DS16Linear           lm_head{};
    DS16Linear           sel_hidden_proj{};
    void*                sel_pred_cb = nullptr;
    float*               sel_pred_cb_scales = nullptr;
    void*                sel_succ_cb = nullptr;
    float*               sel_succ_cb_scales = nullptr;
    int32_t*             d_sub_ids = nullptr;

    /* WideEngram-56 */
    DS16EngramDeviceDesc  engram_desc{};
    DS16EngramDeviceDesc* d_engram_desc    = nullptr;
    const __nv_bfloat16*  engram_q_proj    = nullptr;
    const __nv_bfloat16*  engram_q_proj_56 = nullptr;

    /* Persistent token history rings + device params */
    int32_t*              d_tok_ring = nullptr; /* session 0 alias */
    int32_t*              d_tok_ring_sess[DSPARK16_MAX_BATCH]{};
    int32_t**             d_tok_ring_ptrs = nullptr;
    int64_t               committed_len_sess[DSPARK16_MAX_BATCH]{};
    DSpark16DeviceParams* d_params   = nullptr;
    uint32_t              lm_head_stage_ctas = kLmHeadStageCTAs32K;

    /* Static scratch activation buffers (for block_size <= 24 and commit chunks <= 24) */
    __nv_bfloat16* d_h_ctx      = nullptr; /* [kCtxChunkMax, E] */
    __nv_bfloat16* d_kv_scratch = nullptr; /* [kCtxChunkMax, 2*kv_dim] */
    __nv_bfloat16* d_k_ctx      = nullptr; /* [kCtxChunkMax, kv_dim] */
    __nv_bfloat16* d_v_ctx      = nullptr; /* [kCtxChunkMax, kv_dim] */
    __nv_bfloat16* d_k_ctx_all  = nullptr; /* [num_layers, kCtxChunkMax, kv_dim] for fused multi-layer commit */
    DSpark16DeviceParams* h_params_pinned = nullptr; /* pinned host mirror for fast D2H readback */

    __nv_bfloat16* d_h          = nullptr; /* [B, E] */
    __nv_bfloat16* d_norm       = nullptr; /* [B, E] */
    __nv_bfloat16* d_conv_delta = nullptr; /* [B, conv_proj_out] */
    __nv_bfloat16* d_conv_out   = nullptr; /* [B, E] */
    __nv_bfloat16* d_qkv_tmp    = nullptr; /* [B, q_dim + 2*kv_dim] (BF16/FP8 modes) */
    __nv_bfloat16* d_q          = nullptr; /* [B, q_dim] */
    __nv_bfloat16* d_k_blk      = nullptr; /* [B, kv_dim] */
    __nv_bfloat16* d_v_blk      = nullptr; /* [B, kv_dim] */
    __nv_bfloat16* d_attn_out   = nullptr; /* [B, q_dim] */
    __nv_bfloat16* d_o_out      = nullptr; /* [B, E] */
    __nv_bfloat16* d_mlp_gu_tmp = nullptr; /* [B, 2*inter] (BF16/FP8 modes) */
    __nv_bfloat16* d_mlp_mid    = nullptr; /* [B, inter] */
    __nv_bfloat16* d_mlp_down   = nullptr; /* [B, E] */
    __nv_bfloat16* d_h_sel      = nullptr; /* [gamma, selector_rank] */
    float*         d_stage_vals = nullptr; /* [gamma, lm_head_stage_ctas, top_k] */
    int32_t*       d_stage_ids  = nullptr; /* [gamma, lm_head_stage_ctas, top_k] */
    int32_t*       d_cand_ids   = nullptr; /* [gamma, top_k] */
    float*         d_unary_log  = nullptr; /* [gamma, top_k] */
    float*         d_engram_q34 = nullptr; /* [gamma, gate_dim] */
    float*         d_engram_q56 = nullptr; /* [gamma, gate_dim] */
    float*         d_attn_split_o   = nullptr; /* [attn_split_slots, 64, 128] */
    float*         d_attn_split_ml  = nullptr; /* [attn_split_slots, 64, 2] */
    uint32_t*      d_attn_split_cnt = nullptr; /* [attn_split_slots], zero-initialized */
    uint32_t       attn_split_slots = 0u;
    bool           attn_fast_enabled = true;
    uint32_t       cost_mode         = 2u;   /* 0=legacy, 1=v313, 2=MOETRL1 trellis */
    bool           commit_fused_enabled = true;
    bool           lm_pruned_enabled = false;
    bool           fp8_opt_enabled   = true;
    uint4*         d_lm_plane0      = nullptr; /* [V, 16] uint4 (24.0 MiB @ 98K) */
    __half*        d_lm_meta0       = nullptr; /* [V] FP16 */
    uint2*         d_lm_x8          = nullptr; /* [64, 3, 32] uint2 (warp-coalesced m16n8k32 B layout) */
    float*         d_lm_x8_sum      = nullptr; /* [24] */
    int32_t*       d_lm_cands       = nullptr; /* [24, kDs16LmPrunedCands] */
    float*         d_fp8_split_buf  = nullptr; /* [kDs16Fp8SplitMaxK, kDs16Fp8SplitMaxBlk, 64, 24] */
    uint32_t*      d_fp8_split_cnt  = nullptr; /* [kDs16Fp8SplitMaxBlk], zero-initialized */

    /* Optional batched B=2..8 scratch buffers (allocated only when dspark16_enable_batch is called) */
    bool                 batch_ready     = false;
    uint32_t             batch_max_rows  = 0u; /* max_sessions * cfg.block_size */
    uint32_t             batch_max_slots = 0u; /* max_sessions * cfg.num_draft() */
    DSpark16BatchParams* d_batch_params  = nullptr;
    __nv_bfloat16*       d_b_h           = nullptr;
    __nv_bfloat16*       d_b_norm        = nullptr;
    __nv_bfloat16*       d_b_conv_delta  = nullptr;
    __nv_bfloat16*       d_b_conv_out    = nullptr;
    __nv_bfloat16*       d_b_qkv_tmp     = nullptr;
    __nv_bfloat16*       d_b_q           = nullptr;
    __nv_bfloat16*       d_b_k_blk       = nullptr;
    __nv_bfloat16*       d_b_v_blk       = nullptr;
    __nv_bfloat16*       d_b_attn_out    = nullptr;
    __nv_bfloat16*       d_b_o_out       = nullptr;
    __nv_bfloat16*       d_b_mlp_gu_tmp  = nullptr;
    __nv_bfloat16*       d_b_mlp_mid     = nullptr;
    __nv_bfloat16*       d_b_mlp_down    = nullptr;
    __nv_bfloat16*       d_b_pred_h      = nullptr;
    __nv_bfloat16*       d_b_h_sel       = nullptr;
    float*               d_b_stage_vals  = nullptr;
    int32_t*             d_b_stage_ids   = nullptr;
    int32_t*             d_b_cand_ids    = nullptr;
    float*               d_b_unary_log   = nullptr;
    float*               d_b_engram_q34  = nullptr;
    float*               d_b_engram_q56  = nullptr;

    /* Captured single-pass draft CUDA Graph + cached batched & fused commit+draft CUDA Graphs */
    cudaGraph_t     draft_graph      = nullptr;
    cudaGraphExec_t draft_graph_exec = nullptr;
    bool            graph_captured   = false;
    cudaGraph_t     batch_graph      = nullptr;
    cudaGraphExec_t batch_graph_exec = nullptr;
    uint32_t        batch_graph_B    = 0u;
    uint32_t        batch_graph_blk  = 0u;

    struct CommitDraftGraphEntry {
        const __nv_bfloat16* d_taps       = nullptr;
        const __nv_bfloat16* d_hc4        = nullptr;
        const int32_t*       d_vtoks      = nullptr;
        const int32_t*       d_ver_argmax = nullptr;
        const uint32_t*      d_n_acc      = nullptr;
        const uint32_t*      d_pos0       = nullptr;
        uint32_t             max_rows     = 0u;
        bool                 launch_draft = false;
        bool                 hc4_active   = false;
        bool                 engram_active = false;
        cudaGraph_t          graph        = nullptr;
        cudaGraphExec_t      exec         = nullptr;
    };
    static constexpr uint32_t kMaxCommitDraftGraphs = 8u;
    CommitDraftGraphEntry commit_draft_cache[kMaxCommitDraftGraphs]{};
    uint32_t              commit_draft_next_evict = 0u;
};

namespace {

static bool ds16_linear_forward_chunk(
    __nv_bfloat16* out,
    const DS16Linear& w,
    const __nv_bfloat16* x,
    uint32_t T,
    cudaStream_t stream,
    bool add_to_out,
    DSpark16Model* st = nullptr)
{
    if (T == 0u || T > 24u) return false;
    if (w.fmt == DS16_LIN_NVFP4) {
        const dim3 grid16((w.N + 15u) >> 4);
        if (w.K >= 4096u && T <= 16u) {
            if (T <= 8u) {
                ds16_nvfp4_gemm_ksplit_tc_kernel<1, 4><<<grid16, 128, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, w.N, w.K, add_to_out);
            } else {
                ds16_nvfp4_gemm_ksplit_tc_kernel<2, 4><<<grid16, 128, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, w.N, w.K, add_to_out);
            }
        } else if (w.K >= 1024u) {
            if (T <= 8u) {
                ds16_nvfp4_gemm_ksplit_tc_kernel<1, 2><<<grid16, 64, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, w.N, w.K, add_to_out);
            } else if (T <= 16u) {
                ds16_nvfp4_gemm_ksplit_tc_kernel<2, 2><<<grid16, 64, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, w.N, w.K, add_to_out);
            } else {
                ds16_nvfp4_gemm_ksplit_tc_kernel<3, 2><<<grid16, 64, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, w.N, w.K, add_to_out);
            }
        } else {
            if (T <= 8u) {
                ds16_nvfp4_gemm_tc_kernel<1, 1><<<grid16, 32, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, w.N, w.K, add_to_out);
            } else if (T <= 16u) {
                ds16_nvfp4_gemm_tc_kernel<2, 1><<<grid16, 32, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, w.N, w.K, add_to_out);
            } else {
                ds16_nvfp4_gemm_tc_kernel<3, 1><<<grid16, 32, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, w.N, w.K, add_to_out);
            }
        }
    } else if (w.fmt == DS16_LIN_FP8) {
        if ((w.K & 127u) == 0u) {
            const dim3 grid16((w.N + 15u) >> 4);
            static const int fp8_kw4_mode = []() -> int {
                const char* e = std::getenv("SPARKLES_S42A_DS16_FP8_KW4");
                return (e && e[0] != '\0') ? std::atoi(e) : 1; /* Track 42A default: K_WARPS=4 for o_proj+down_proj (-38 us/rd!) */
            }();
            const bool use_kw4 = (w.N < 1024u && w.K >= 1024u) ||
                                 (fp8_kw4_mode == 1 && w.N >= 1024u && w.K >= 2048u) ||
                                 (fp8_kw4_mode == 2 && w.N >= 1024u && w.K >= 4096u);
            if (use_kw4) {
                if (T <= 8u) {
                    ds16_fp8_gemm_ksplit_tc_kernel<1, 4><<<grid16, 128, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                } else if (T <= 16u) {
                    ds16_fp8_gemm_ksplit_tc_kernel<2, 4><<<grid16, 128, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                } else {
                    ds16_fp8_gemm_ksplit_tc_kernel<3, 4><<<grid16, 128, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                }
            } else if (st && st->fp8_opt_enabled &&
                       st->d_fp8_split_buf && st->d_fp8_split_cnt &&
                       w.N >= 1024u && ((w.N + 63u) >> 6) <= kDs16Fp8SplitMaxBlk && w.K >= 2048u) {
                const uint32_t nb = (w.N + 63u) >> 6;
                if (w.K >= 2048u && nb == 32u) {
                    /* Exact 96 CTAs = 2.00 waves on 48-SM GB10 for BOTH o_proj (2048x2048) & down_proj (2048x6144)! */
                    const dim3 g3(nb, 3u);
                    if (T <= 8u) {
                        ds16_fp8_gemm_n64_splitk_tc_kernel<1, 3><<<g3, 128, 0, stream>>>(
                            out, st->d_fp8_split_buf, st->d_fp8_split_cnt,
                            (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                    } else if (T <= 16u) {
                        ds16_fp8_gemm_n64_splitk_tc_kernel<2, 3><<<g3, 128, 0, stream>>>(
                            out, st->d_fp8_split_buf, st->d_fp8_split_cnt,
                            (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                    } else {
                        ds16_fp8_gemm_n64_splitk_tc_kernel<3, 3><<<g3, 128, 0, stream>>>(
                            out, st->d_fp8_split_buf, st->d_fp8_split_cnt,
                            (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                    }
                } else if (w.K >= 4096u) {
                    const dim3 g3(nb, 3u);
                    if (T <= 8u) {
                        ds16_fp8_gemm_n64_splitk_tc_kernel<1, 3><<<g3, 128, 0, stream>>>(
                            out, st->d_fp8_split_buf, st->d_fp8_split_cnt,
                            (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                    } else if (T <= 16u) {
                        ds16_fp8_gemm_n64_splitk_tc_kernel<2, 3><<<g3, 128, 0, stream>>>(
                            out, st->d_fp8_split_buf, st->d_fp8_split_cnt,
                            (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                    } else {
                        ds16_fp8_gemm_n64_splitk_tc_kernel<3, 3><<<g3, 128, 0, stream>>>(
                            out, st->d_fp8_split_buf, st->d_fp8_split_cnt,
                            (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                    }
                } else {
                    const dim3 g2(nb, 2u);
                    if (T <= 8u) {
                        ds16_fp8_gemm_n64_splitk_tc_kernel<1, 2><<<g2, 128, 0, stream>>>(
                            out, st->d_fp8_split_buf, st->d_fp8_split_cnt,
                            (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                    } else if (T <= 16u) {
                        ds16_fp8_gemm_n64_splitk_tc_kernel<2, 2><<<g2, 128, 0, stream>>>(
                            out, st->d_fp8_split_buf, st->d_fp8_split_cnt,
                            (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                    } else {
                        ds16_fp8_gemm_n64_splitk_tc_kernel<3, 2><<<g2, 128, 0, stream>>>(
                            out, st->d_fp8_split_buf, st->d_fp8_split_cnt,
                            (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                    }
                }
            } else {
                if (T <= 8u) {
                    ds16_fp8_gemm_ksplit_tc_kernel<1, 2><<<grid16, 64, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                } else if (T <= 16u) {
                    ds16_fp8_gemm_ksplit_tc_kernel<2, 2><<<grid16, 64, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                } else {
                    ds16_fp8_gemm_ksplit_tc_kernel<3, 2><<<grid16, 64, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.scales, x, T, w.N, w.K, add_to_out);
                }
            }
        } else {
            const dim3 grid((w.N + 31u) >> 5);
            if (T <= 8u) {
                ds16_dense_gemm_tc_kernel<1, true><<<grid, 64, 0, stream>>>(
                    out, w.data, w.scales, x, T, w.N, w.K, add_to_out);
            } else if (T <= 16u) {
                ds16_dense_gemm_tc_kernel<2, true><<<grid, 64, 0, stream>>>(
                    out, w.data, w.scales, x, T, w.N, w.K, add_to_out);
            } else {
                ds16_dense_gemm_tc_kernel<3, true><<<grid, 64, 0, stream>>>(
                    out, w.data, w.scales, x, T, w.N, w.K, add_to_out);
            }
        }
    } else {
        const dim3 grid((w.N + 31u) >> 5);
        if (T <= 8u) {
            ds16_dense_gemm_tc_kernel<1, false><<<grid, 64, 0, stream>>>(
                out, w.data, nullptr, x, T, w.N, w.K, add_to_out);
        } else if (T <= 16u) {
            ds16_dense_gemm_tc_kernel<2, false><<<grid, 64, 0, stream>>>(
                out, w.data, nullptr, x, T, w.N, w.K, add_to_out);
        } else {
            ds16_dense_gemm_tc_kernel<3, false><<<grid, 64, 0, stream>>>(
                out, w.data, nullptr, x, T, w.N, w.K, add_to_out);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool ds16_linear_forward(
    __nv_bfloat16* out,
    const DS16Linear& w,
    const __nv_bfloat16* x,
    uint32_t T,
    cudaStream_t stream,
    bool add_to_out = false,
    DSpark16Model* st = nullptr)
{
    if (T == 0u) return false;
    if (T <= 24u) {
        return ds16_linear_forward_chunk(out, w, x, T, stream, add_to_out, st);
    }
    for (uint32_t off = 0u; off < T; off += 24u) {
        const uint32_t nr = std::min(T - off, 24u);
        if (!ds16_linear_forward_chunk(
                out + (uint64_t)off * w.N, w, x + (uint64_t)off * w.K, nr, stream, add_to_out, st)) {
            return false;
        }
    }
    return true;
}

static bool ds16_qkv_split_forward(
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    __nv_bfloat16* qkv_tmp,
    const DS16Linear& qkv_proj,
    const __nv_bfloat16* x,
    uint32_t T, uint32_t q_dim, uint32_t kv_dim, uint32_t E,
    cudaStream_t stream)
{
    for (uint32_t off = 0u; off < T; off += 24u) {
        const uint32_t nr = std::min(T - off, 24u);
        __nv_bfloat16* q_p = q_out + (uint64_t)off * q_dim;
        __nv_bfloat16* k_p = k_out + (uint64_t)off * kv_dim;
        __nv_bfloat16* v_p = v_out + (uint64_t)off * kv_dim;
        const __nv_bfloat16* x_p = x + (uint64_t)off * E;
        if (qkv_proj.fmt == DS16_LIN_NVFP4) {
            const dim3 grid(((q_dim + 2u * kv_dim) + 15u) >> 4);
            if (nr <= 8u) {
                ds16_nvfp4_qkv_split_tc_kernel<1><<<grid, 64, 0, stream>>>(
                    q_p, k_p, v_p, (const uint8_t*)qkv_proj.data, qkv_proj.bscales, qkv_proj.scales,
                    x_p, nr, q_dim, kv_dim, E);
            } else if (nr <= 16u) {
                ds16_nvfp4_qkv_split_tc_kernel<2><<<grid, 64, 0, stream>>>(
                    q_p, k_p, v_p, (const uint8_t*)qkv_proj.data, qkv_proj.bscales, qkv_proj.scales,
                    x_p, nr, q_dim, kv_dim, E);
            } else {
                ds16_nvfp4_qkv_split_tc_kernel<3><<<grid, 64, 0, stream>>>(
                    q_p, k_p, v_p, (const uint8_t*)qkv_proj.data, qkv_proj.bscales, qkv_proj.scales,
                    x_p, nr, q_dim, kv_dim, E);
            }
            if (cudaGetLastError() != cudaSuccess) return false;
        } else if (qkv_proj.fmt == DS16_LIN_FP8 && (E & 127u) == 0u) {
            const dim3 grid(((q_dim + 2u * kv_dim) + 15u) >> 4);
            if (nr <= 8u) {
                ds16_fp8_qkv_split_tc_kernel<1><<<grid, 64, 0, stream>>>(
                    q_p, k_p, v_p, (const uint8_t*)qkv_proj.data, qkv_proj.scales,
                    x_p, nr, q_dim, kv_dim, E);
            } else if (nr <= 16u) {
                ds16_fp8_qkv_split_tc_kernel<2><<<grid, 64, 0, stream>>>(
                    q_p, k_p, v_p, (const uint8_t*)qkv_proj.data, qkv_proj.scales,
                    x_p, nr, q_dim, kv_dim, E);
            } else {
                ds16_fp8_qkv_split_tc_kernel<3><<<grid, 64, 0, stream>>>(
                    q_p, k_p, v_p, (const uint8_t*)qkv_proj.data, qkv_proj.scales,
                    x_p, nr, q_dim, kv_dim, E);
            }
            if (cudaGetLastError() != cudaSuccess) return false;
        } else {
            __nv_bfloat16* tmp_p = qkv_tmp + (uint64_t)off * (q_dim + 2u * kv_dim);
            if (!ds16_linear_forward_chunk(tmp_p, qkv_proj, x_p, nr, stream, false)) return false;
            ds16_split_qkv_kernel<<<dim3(nr, ((q_dim + 2u * kv_dim) + 255u) >> 8), 256, 0, stream>>>(
                tmp_p, q_p, k_p, v_p, q_dim, kv_dim);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }
    return true;
}

static bool ds16_gate_up_swiglu_forward(
    __nv_bfloat16* mlp_mid,
    __nv_bfloat16* mlp_gu_tmp,
    const DS16Linear& gate_up_proj,
    const __nv_bfloat16* x,
    uint32_t T, uint32_t I, uint32_t E,
    cudaStream_t stream)
{
    for (uint32_t off = 0u; off < T; off += 24u) {
        const uint32_t nr = std::min(T - off, 24u);
        __nv_bfloat16* mid_p = mlp_mid + (uint64_t)off * I;
        const __nv_bfloat16* x_p = x + (uint64_t)off * E;
        if (gate_up_proj.fmt == DS16_LIN_NVFP4) {
            const dim3 grid((I + 63u) >> 6);
            if (nr <= 8u) {
                ds16_nvfp4_gate_up_swiglu_tc_kernel<1><<<grid, 128, 0, stream>>>(
                    mid_p, (const uint8_t*)gate_up_proj.data, gate_up_proj.bscales, gate_up_proj.scales, x_p, nr, I, E);
            } else if (nr <= 16u) {
                ds16_nvfp4_gate_up_swiglu_tc_kernel<2><<<grid, 128, 0, stream>>>(
                    mid_p, (const uint8_t*)gate_up_proj.data, gate_up_proj.bscales, gate_up_proj.scales, x_p, nr, I, E);
            } else {
                ds16_nvfp4_gate_up_swiglu_tc_kernel<3><<<grid, 128, 0, stream>>>(
                    mid_p, (const uint8_t*)gate_up_proj.data, gate_up_proj.bscales, gate_up_proj.scales, x_p, nr, I, E);
            }
            if (cudaGetLastError() != cudaSuccess) return false;
        } else if (gate_up_proj.fmt == DS16_LIN_FP8 && (E & 127u) == 0u) {
            const dim3 grid((I + 63u) >> 6);
            if (nr <= 8u) {
                ds16_fp8_gate_up_swiglu_tc_kernel<1><<<grid, 128, 0, stream>>>(
                    mid_p, (const uint8_t*)gate_up_proj.data, gate_up_proj.scales, x_p, nr, I, E);
            } else if (nr <= 16u) {
                ds16_fp8_gate_up_swiglu_tc_kernel<2><<<grid, 128, 0, stream>>>(
                    mid_p, (const uint8_t*)gate_up_proj.data, gate_up_proj.scales, x_p, nr, I, E);
            } else {
                ds16_fp8_gate_up_swiglu_tc_kernel<3><<<grid, 128, 0, stream>>>(
                    mid_p, (const uint8_t*)gate_up_proj.data, gate_up_proj.scales, x_p, nr, I, E);
            }
            if (cudaGetLastError() != cudaSuccess) return false;
        } else {
            __nv_bfloat16* tmp_p = mlp_gu_tmp + (uint64_t)off * (2u * I);
            if (!ds16_linear_forward_chunk(tmp_p, gate_up_proj, x_p, nr, stream, false)) return false;
            ds16_swiglu_kernel<<<dim3(nr, (I + 255u) >> 8), 256, 0, stream>>>(tmp_p, mid_p, I);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }
    return true;
}

static bool ds16_lm_head_topk_forward(
    float* stage_vals,
    int32_t* stage_ids,
    int32_t* cand_ids,
    float* unary_log,
    const DS16Linear& lm_head,
    const __nv_bfloat16* pred_h,
    uint32_t total_slots, uint32_t V, uint32_t E, uint32_t top_k, uint32_t stage_ctas,
    cudaStream_t stream,
    DSpark16Model* st = nullptr)
{
    if (st && st->lm_pruned_enabled && st->d_lm_plane0 && st->d_lm_meta0 &&
        st->d_lm_x8 && st->d_lm_x8_sum && st->d_lm_cands &&
        lm_head.fmt == DS16_LIN_NVFP4 && E == 2048u && V >= 32768u &&
        top_k <= DSPARK16_MAX_TOPK && stage_ctas >= kDs16LmPrunedStage2S) {
        for (uint32_t off = 0u; off < total_slots; off += 24u) {
            const uint32_t nr = std::min(total_slots - off, 24u);
            const uint32_t m_pad = (nr + 7u) & ~7u;
            const __nv_bfloat16* x_p = pred_h + (uint64_t)off * E;
            ds16_pruned_prep_s8_kernel<<<m_pad, 256, 0, stream>>>(
                st->d_lm_x8, st->d_lm_x8_sum, x_p, nr);
            const uint32_t cta_k = ds16_lm_ctak_env();
            const uint32_t total_cands = kDs16LmPrunedCTAs * cta_k;
            if (nr <= 8u) {
                ds16_lm_head_pruned_pass1_1bit_int8tc_kernel<1><<<kDs16LmPrunedCTAs, 128, 0, stream>>>(
                    st->d_lm_x8, st->d_lm_x8_sum, st->d_lm_plane0, st->d_lm_meta0, nr, V, st->d_lm_cands, cta_k);
            } else if (nr <= 16u) {
                ds16_lm_head_pruned_pass1_1bit_int8tc_kernel<2><<<kDs16LmPrunedCTAs, 128, 0, stream>>>(
                    st->d_lm_x8, st->d_lm_x8_sum, st->d_lm_plane0, st->d_lm_meta0, nr, V, st->d_lm_cands, cta_k);
            } else {
                ds16_lm_head_pruned_pass1_1bit_int8tc_kernel<3><<<kDs16LmPrunedCTAs, 128, 0, stream>>>(
                    st->d_lm_x8, st->d_lm_x8_sum, st->d_lm_plane0, st->d_lm_meta0, nr, V, st->d_lm_cands, cta_k);
            }
            ds16_nvfp4_lm_head_pruned_stage2_kernel<<<dim3(nr, kDs16LmPrunedStage2S), 128, 0, stream>>>(
                stage_vals, stage_ids,
                (const uint8_t*)lm_head.data, lm_head.bscales, lm_head.scales,
                x_p, st->d_lm_cands, nr, V, top_k, total_cands);
            if (kDs16LmPrunedStage2S * top_k <= 128u) {
                ds16_topk_merge_warp_kernel<<<nr, 32, 0, stream>>>(
                    stage_vals, stage_ids, kDs16LmPrunedStage2S, top_k,
                    cand_ids + (uint64_t)off * top_k, unary_log + (uint64_t)off * top_k);
            } else {
                ds16_topk_merge_kernel<<<nr, 256, 0, stream>>>(
                    stage_vals, stage_ids, kDs16LmPrunedStage2S, top_k,
                    cand_ids + (uint64_t)off * top_k, unary_log + (uint64_t)off * top_k);
            }
            if (cudaGetLastError() != cudaSuccess) return false;
        }
        return true;
    }
    for (uint32_t off = 0u; off < total_slots; off += 24u) {
        const uint32_t nr = std::min(total_slots - off, 24u);
        float*   sv_p = stage_vals + (uint64_t)off * stage_ctas * top_k;
        int32_t* si_p = stage_ids  + (uint64_t)off * stage_ctas * top_k;
        const __nv_bfloat16* x_p = pred_h + (uint64_t)off * E;
        if (lm_head.fmt == DS16_LIN_NVFP4) {
            if (nr <= 8u) {
                ds16_nvfp4_lm_head_topk_tc_kernel<1><<<stage_ctas, 128, 0, stream>>>(
                    sv_p, si_p, (const uint8_t*)lm_head.data, lm_head.bscales, lm_head.scales, x_p, nr, V, E, top_k);
            } else if (nr <= 16u) {
                ds16_nvfp4_lm_head_topk_tc_kernel<2><<<stage_ctas, 128, 0, stream>>>(
                    sv_p, si_p, (const uint8_t*)lm_head.data, lm_head.bscales, lm_head.scales, x_p, nr, V, E, top_k);
            } else {
                ds16_nvfp4_lm_head_topk_tc_kernel<3><<<stage_ctas, 128, 0, stream>>>(
                    sv_p, si_p, (const uint8_t*)lm_head.data, lm_head.bscales, lm_head.scales, x_p, nr, V, E, top_k);
            }
        } else if (lm_head.fmt == DS16_LIN_FP8 && (E & 127u) == 0u) {
            if (nr <= 8u) {
                ds16_fp8_lm_head_topk_tc_kernel<1><<<stage_ctas, 128, 0, stream>>>(
                    sv_p, si_p, (const uint8_t*)lm_head.data, lm_head.scales, x_p, nr, V, E, top_k);
            } else if (nr <= 16u) {
                ds16_fp8_lm_head_topk_tc_kernel<2><<<stage_ctas, 128, 0, stream>>>(
                    sv_p, si_p, (const uint8_t*)lm_head.data, lm_head.scales, x_p, nr, V, E, top_k);
            } else {
                ds16_fp8_lm_head_topk_tc_kernel<3><<<stage_ctas, 128, 0, stream>>>(
                    sv_p, si_p, (const uint8_t*)lm_head.data, lm_head.scales, x_p, nr, V, E, top_k);
            }
        } else if (lm_head.fmt == DS16_LIN_FP8) {
            if (nr <= 8u) {
                ds16_dense_lm_head_topk_tc_kernel<1, true><<<stage_ctas, 64, 0, stream>>>(
                    sv_p, si_p, lm_head.data, lm_head.scales, x_p, nr, V, E, top_k);
            } else if (nr <= 16u) {
                ds16_dense_lm_head_topk_tc_kernel<2, true><<<stage_ctas, 64, 0, stream>>>(
                    sv_p, si_p, lm_head.data, lm_head.scales, x_p, nr, V, E, top_k);
            } else {
                ds16_dense_lm_head_topk_tc_kernel<3, true><<<stage_ctas, 64, 0, stream>>>(
                    sv_p, si_p, lm_head.data, lm_head.scales, x_p, nr, V, E, top_k);
            }
        } else {
            if (nr <= 8u) {
                ds16_dense_lm_head_topk_tc_kernel<1, false><<<stage_ctas, 64, 0, stream>>>(
                    sv_p, si_p, lm_head.data, nullptr, x_p, nr, V, E, top_k);
            } else if (nr <= 16u) {
                ds16_dense_lm_head_topk_tc_kernel<2, false><<<stage_ctas, 64, 0, stream>>>(
                    sv_p, si_p, lm_head.data, nullptr, x_p, nr, V, E, top_k);
            } else {
                ds16_dense_lm_head_topk_tc_kernel<3, false><<<stage_ctas, 64, 0, stream>>>(
                    sv_p, si_p, lm_head.data, nullptr, x_p, nr, V, E, top_k);
            }
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    ds16_topk_merge_kernel<<<total_slots, 256, 0, stream>>>(
        stage_vals, stage_ids, stage_ctas, top_k, cand_ids, unary_log);
    return cudaGetLastError() == cudaSuccess;
}

/* Stream-load a BF16 tensor from safetensors into GPU (either BF16, FP8_ROW, or NVFP4) using reusable staging. */
static bool ds16_load_linear(
    DSpark16Model* st,
    int fd, uint64_t data_base,
    const std::unordered_map<std::string, DS16TensorInfo>& tmap,
    const std::vector<std::string>& names,
    uint32_t expected_N, uint32_t expected_K,
    DS16LinFormat target_fmt,
    DS16Linear& out_lin,
    void* h_stage, void* d_stage, size_t stage_bytes,
    cudaStream_t stream)
{
    uint32_t total_N = 0u;
    for (const std::string& nm : names) {
        auto it = tmap.find(nm);
        if (it == tmap.end() || it->second.dtype != "BF16" || it->second.shape.size() != 2u ||
            it->second.shape[1] != expected_K) {
            fprintf(stderr, "dspark16: missing/invalid tensor %s (expected K=%u)\n", nm.c_str(), expected_K);
            return false;
        }
        total_N += (uint32_t)it->second.shape[0];
    }
    if (total_N != expected_N) {
        fprintf(stderr, "dspark16: stacked N=%u != expected %u\n", total_N, expected_N);
        return false;
    }

    out_lin.N   = expected_N;
    out_lin.K   = expected_K;
    out_lin.fmt = target_fmt;

    if (target_fmt == DS16_LIN_NVFP4) {
        out_lin.data    = st->alloc.alloc((size_t)expected_N * (expected_K >> 1));
        out_lin.bscales = (uint8_t*)st->alloc.alloc((size_t)expected_N * (expected_K >> 4));
        out_lin.scales  = (float*)st->alloc.alloc((size_t)expected_N * sizeof(float));
        if (!out_lin.data || !out_lin.bscales || !out_lin.scales) return false;
    } else if (target_fmt == DS16_LIN_FP8) {
        out_lin.data   = st->alloc.alloc((size_t)expected_N * expected_K);
        out_lin.scales = (float*)st->alloc.alloc((size_t)expected_N * sizeof(float));
        if (!out_lin.data || !out_lin.scales) return false;
    } else {
        out_lin.data = st->alloc.alloc((size_t)expected_N * expected_K * sizeof(__nv_bfloat16));
        if (!out_lin.data) return false;
    }

    const size_t row_bytes = (size_t)expected_K * sizeof(__nv_bfloat16);
    const uint32_t max_chunk_rows = std::max(1u, (uint32_t)(stage_bytes / row_bytes));

    uint32_t dst_row = 0u;
    for (const std::string& nm : names) {
        const DS16TensorInfo& info = tmap.at(nm);
        const uint32_t rows = (uint32_t)info.shape[0];
        uint32_t r0 = 0u;
        while (r0 < rows) {
            const uint32_t nr = std::min(rows - r0, max_chunk_rows);
            const size_t nbytes = (size_t)nr * row_bytes;
            if (!ds16_pread_exact(fd, h_stage, nbytes, data_base + info.off0 + (uint64_t)r0 * row_bytes)) {
                fprintf(stderr, "dspark16: pread failed for %s\n", nm.c_str());
                return false;
            }
            if (target_fmt == DS16_LIN_BF16) {
                __nv_bfloat16* dst = (__nv_bfloat16*)out_lin.data + (uint64_t)(dst_row + r0) * expected_K;
                if (cudaMemcpyAsync(dst, h_stage, nbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
            } else {
                if (cudaMemcpyAsync(d_stage, h_stage, nbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
                if (target_fmt == DS16_LIN_NVFP4) {
                    ds16_bf16_to_nvfp4_rows_kernel<<<nr, 256, 0, stream>>>(
                        (uint8_t*)out_lin.data + (uint64_t)(dst_row + r0) * (expected_K >> 1),
                        out_lin.bscales + (uint64_t)(dst_row + r0) * (expected_K >> 4),
                        out_lin.scales + (dst_row + r0),
                        (const __nv_bfloat16*)d_stage, nr, expected_K);
                } else {
                    ds16_bf16_to_fp8_rows_kernel<<<nr, 256, 0, stream>>>(
                        (uint8_t*)out_lin.data + (uint64_t)(dst_row + r0) * expected_K,
                        out_lin.scales + (dst_row + r0),
                        (const __nv_bfloat16*)d_stage, nr, expected_K);
                }
                if (cudaGetLastError() != cudaSuccess) return false;
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            r0 += nr;
        }
        dst_row += rows;
    }
    return true;
}

static const __nv_bfloat16* ds16_load_bf16_raw(
    DSpark16Model* st,
    int fd, uint64_t data_base,
    const std::unordered_map<std::string, DS16TensorInfo>& tmap,
    const std::string& name,
    size_t expected_elems,
    cudaStream_t stream)
{
    auto it = tmap.find(name);
    if (it == tmap.end() || it->second.dtype != "BF16") {
        fprintf(stderr, "dspark16: missing BF16 tensor %s\n", name.c_str());
        return nullptr;
    }
    const size_t nbytes = expected_elems * sizeof(__nv_bfloat16);
    if ((it->second.off1 - it->second.off0) != nbytes) {
        fprintf(stderr, "dspark16: size mismatch for %s\n", name.c_str());
        return nullptr;
    }
    std::vector<uint8_t> buf(nbytes);
    if (!ds16_pread_exact(fd, buf.data(), nbytes, data_base + it->second.off0)) return nullptr;
    void* dst = st->alloc.alloc(nbytes);
    if (!dst) return nullptr;
    if (cudaMemcpyAsync(dst, buf.data(), nbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return nullptr;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return nullptr;
    return (const __nv_bfloat16*)dst;
}

static bool ds16_load_f32_scalar(
    int fd, uint64_t data_base,
    const std::unordered_map<std::string, DS16TensorInfo>& tmap,
    const std::string& name, float& out_val)
{
    auto it = tmap.find(name);
    if (it == tmap.end()) return false;
    if (it->second.dtype == "F32") {
        return ds16_pread_exact(fd, &out_val, sizeof(float), data_base + it->second.off0);
    } else if (it->second.dtype == "BF16") {
        uint16_t b = 0;
        if (!ds16_pread_exact(fd, &b, sizeof(uint16_t), data_base + it->second.off0)) return false;
        uint32_t u = ((uint32_t)b) << 16;
        memcpy(&out_val, &u, sizeof(float));
        return true;
    }
    return false;
}

static bool enqueue_dspark16_draft_pass(DSpark16Model* st, cudaStream_t stream) {
    const DSpark16Config& cfg = st->cfg;
    const uint32_t B     = cfg.block_size;
    const uint32_t gamma = cfg.num_draft();
    const uint32_t E     = cfg.hidden_size;
    const uint32_t I     = cfg.intermediate_size;
    const uint32_t q_dim = cfg.q_dim();
    const uint32_t kv_dim= cfg.kv_dim();
    const uint32_t top_k = cfg.selector_top_k;
    const uint32_t ng    = cfg.conv_num_groups();
    const uint32_t cpo   = cfg.conv_proj_out();

    /* 1. Fused embed lookup + Layer-0 input RMSNorm */
    ds16_embed_norm_kernel<<<B, 256, 0, stream>>>(
        st->d_h, st->d_norm,
        (const __nv_bfloat16*)st->target_embed.data,
        st->layers[0].input_norm,
        st->d_params->block_ids,
        E, cfg.vocab_size, cfg.rms_norm_eps);
    if (cudaGetLastError() != cudaSuccess) return false;

    /* 2. 5-layer Qwen3-style block transformer with dynamic grouped attention_conv & mlp_conv */
    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        const DS16LayerWeights& lw = st->layers[l];
        const __nv_bfloat16* attn_in = st->d_norm;

        if (cfg.use_conv) {
            if (!ds16_linear_forward(st->d_conv_delta, lw.attn_conv_proj, st->d_norm, B, stream, false, st)) return false;
            ds16_grouped_conv_pre_u4_kernel<<<dim3(B, ((E >> 3) + 255u) >> 8), 256, 0, stream>>>(
                st->d_norm, st->d_conv_delta, lw.attn_conv_base, st->d_conv_out,
                E, B, cfg.conv_kernel_size, cfg.conv_group_size, ng, cpo, 0u);
            if (cudaGetLastError() != cudaSuccess) return false;
            attn_in = st->d_conv_out;
        }

        /* QKV projection + split */
        if (!ds16_qkv_split_forward(st->d_q, st->d_k_blk, st->d_v_blk, st->d_qkv_tmp,
                                    lw.qkv_proj, attn_in, B, q_dim, kv_dim, E, stream)) {
            return false;
        }

        /* Fused Q/K RMSNorm + NeoX RoPE */
        ds16_qk_norm_rope_d128_kernel<<<dim3(B, cfg.num_attention_heads + cfg.num_kv_heads), 64, 0, stream>>>(
            st->d_q, st->d_k_blk, lw.q_norm, lw.k_norm,
            cfg.num_attention_heads, cfg.num_kv_heads, cfg.rms_norm_eps,
            &st->d_params->prefix_len, 0LL, st->rope);
        if (cudaGetLastError() != cudaSuccess) return false;

        /* SM121 BF16-TC Block FlashAttention (reads persistent k_ring/v_ring + optional sink pins + live block KV) */
        if (st->attn_fast_enabled && st->d_attn_split_o && st->d_attn_split_ml && st->d_attn_split_cnt &&
            cfg.head_dim == 128u && cfg.num_attention_heads == cfg.num_kv_heads * 8u) {
            const uint32_t n_octs = (B + 7u) >> 3;
            const uint32_t s_max  = ds16_attn_fast_smax(cfg.num_kv_heads, B, 1u, st->attn_split_slots);
            ds16_block_attention_d128_gqa8_tc_fast_kernel<false><<<dim3(cfg.num_kv_heads * n_octs, s_max), 256, 0, stream>>>(
                st->d_q, st->d_k_blk, st->d_v_blk,
                lw.k_ring, lw.v_ring, lw.k_sink, lw.v_sink,
                nullptr, nullptr, nullptr, nullptr,
                st->d_attn_out,
                st->d_attn_split_o, st->d_attn_split_ml, st->d_attn_split_cnt,
                B, cfg.num_attention_heads, cfg.num_kv_heads,
                &st->d_params->prefix_len, nullptr,
                st->ring_slots, cfg.sliding_window, cfg.sink_pins, cfg.is_causal,
                ds16_s42a_attn_adapt_enabled(), ds16_s42a_attn_evict_long_enabled());
        } else {
            ds16_block_attention_d128_gqa8_tc_kernel<false><<<dim3(cfg.num_kv_heads, (B + 1u) >> 1), 256, 0, stream>>>(
                st->d_q, st->d_k_blk, st->d_v_blk,
                lw.k_ring, lw.v_ring, lw.k_sink, lw.v_sink,
                nullptr, nullptr, nullptr, nullptr,
                st->d_attn_out,
                B, cfg.num_attention_heads, cfg.num_kv_heads,
                &st->d_params->prefix_len, nullptr,
                st->ring_slots, cfg.sliding_window, cfg.sink_pins, cfg.is_causal);
        }
        if (cudaGetLastError() != cudaSuccess) return false;

        /* O projection + post-conv residual add + post_attention_layernorm */
        if (!ds16_linear_forward(st->d_o_out, lw.o_proj, st->d_attn_out, B, stream, false, st)) return false;
        if (cfg.use_conv) {
            ds16_grouped_conv_res_norm_kernel<<<B, 256, 0, stream>>>(
                st->d_o_out, st->d_conv_delta,
                lw.attn_conv_base + (uint64_t)cfg.conv_kernel_size * E,
                st->d_h, lw.post_attn_norm, st->d_norm,
                E, B, cfg.conv_kernel_size, cfg.conv_group_size, ng, cpo, cpo >> 1, cfg.rms_norm_eps);
        } else {
            ds16_res_add_norm_kernel<<<B, 256, 0, stream>>>(
                st->d_o_out, st->d_h, lw.post_attn_norm, st->d_norm, E, cfg.rms_norm_eps);
        }
        if (cudaGetLastError() != cudaSuccess) return false;

        /* MLP pre-conv */
        const __nv_bfloat16* mlp_in = st->d_norm;
        if (cfg.use_conv) {
            if (!ds16_linear_forward(st->d_conv_delta, lw.mlp_conv_proj, st->d_norm, B, stream, false, st)) return false;
            ds16_grouped_conv_pre_u4_kernel<<<dim3(B, ((E >> 3) + 255u) >> 8), 256, 0, stream>>>(
                st->d_norm, st->d_conv_delta, lw.mlp_conv_base, st->d_conv_out,
                E, B, cfg.conv_kernel_size, cfg.conv_group_size, ng, cpo, 0u);
            if (cudaGetLastError() != cudaSuccess) return false;
            mlp_in = st->d_conv_out;
        }

        /* Fused Gate+Up + SwiGLU (64 rows/CTA = 4 warps sharing s_x -> 96 CTAs = 2 exact waves!) */
        if (!ds16_gate_up_swiglu_forward(st->d_mlp_mid, st->d_mlp_gu_tmp,
                                         lw.gate_up_proj, mlp_in, B, I, E, stream)) {
            return false;
        }

        /* Down projection + post-conv residual add + next layer input_norm (or final_norm!) */
        if (!ds16_linear_forward(st->d_mlp_down, lw.down_proj, st->d_mlp_mid, B, stream, false, st)) return false;
        const __nv_bfloat16* next_nw = (l + 1u < cfg.num_layers) ? st->layers[l + 1u].input_norm : st->final_norm;
        if (cfg.use_conv) {
            ds16_grouped_conv_res_norm_kernel<<<B, 256, 0, stream>>>(
                st->d_mlp_down, st->d_conv_delta,
                lw.mlp_conv_base + (uint64_t)cfg.conv_kernel_size * E,
                st->d_h, next_nw, st->d_norm,
                E, B, cfg.conv_kernel_size, cfg.conv_group_size, ng, cpo, cpo >> 1, cfg.rms_norm_eps);
        } else {
            ds16_res_add_norm_kernel<<<B, 256, 0, stream>>>(
                st->d_mlp_down, st->d_h, next_nw, st->d_norm, E, cfg.rms_norm_eps);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    /* Draft hidden states: rows [1..B-1] of post-final-RMSNorm st->d_norm */
    const __nv_bfloat16* pred_h = st->d_norm + (uint64_t)E;

    /* 3. Compact draft lm_head fused Stage-1 + Stage-2 Top-K (exact wave-balanced CTAs for 32K/98K) */
    if (!ds16_lm_head_topk_forward(st->d_stage_vals, st->d_stage_ids, st->d_cand_ids, st->d_unary_log,
                                   st->lm_head, pred_h, gamma, cfg.draft_vocab_size, E, top_k,
                                   st->lm_head_stage_ctas, stream, st)) {
        return false;
    }

    /* 4. Selector hidden projection + WideEngram-56 query projection */
    if (!ds16_linear_forward(st->d_h_sel, st->sel_hidden_proj, pred_h, gamma, stream, false, st)) return false;

    if (cfg.has_engram && st->engram_q_proj != nullptr && st->engram_q_proj_56 != nullptr) {
        ds16_engram_qproj_kernel<<<dim3(gamma, (cfg.engram_gate_dim + 7u) >> 3), 256, 0, stream>>>(
            st->d_engram_q34, st->d_engram_q56, pred_h,
            st->engram_q_proj, st->engram_q_proj_56,
            gamma, cfg.engram_gate_dim, E);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    /* 5. Fused Rank-256 Selector + WideEngram-56 Sequential Walk */
    ds16_selector_engram_walk_kernel<false><<<1, 512, 0, stream>>>(
        st->d_cand_ids, st->d_unary_log, st->d_h_sel,
        st->sel_pred_cb, st->sel_pred_cb_scales,
        st->sel_succ_cb, st->sel_succ_cb_scales,
        st->d_sub_ids, st->d_tok_ring, nullptr, st->ring_slots,
        st->d_engram_q34, st->d_engram_q56,
        st->d_engram_desc, st->d_params, nullptr,
        gamma, top_k, cfg.selector_rank, cfg.vocab_size,
        cfg.use_hproj_mod, cfg.has_engram, st->cost_mode);
    return cudaGetLastError() == cudaSuccess;
}

static bool enqueue_dspark16_batch_draft_pass(
    DSpark16Model* st, uint32_t B_sess, uint32_t blk, cudaStream_t stream)
{
    const DSpark16Config& cfg = st->cfg;
    const uint32_t T_tot     = B_sess * blk;
    const uint32_t gamma     = blk - 1u;
    const uint32_t tot_slots = B_sess * gamma;
    const uint32_t E         = cfg.hidden_size;
    const uint32_t I         = cfg.intermediate_size;
    const uint32_t q_dim     = cfg.q_dim();
    const uint32_t kv_dim    = cfg.kv_dim();
    const uint32_t top_k     = cfg.selector_top_k;
    const uint32_t ng        = cfg.conv_num_groups();
    const uint32_t cpo       = cfg.conv_proj_out();

    /* 1. Fused embed lookup + Layer-0 input RMSNorm across all B_sess * blk rows */
    ds16_embed_norm_kernel<<<T_tot, 256, 0, stream>>>(
        st->d_b_h, st->d_b_norm,
        (const __nv_bfloat16*)st->target_embed.data,
        st->layers[0].input_norm,
        st->d_batch_params->block_ids,
        E, cfg.vocab_size, cfg.rms_norm_eps);
    if (cudaGetLastError() != cudaSuccess) return false;

    /* 2. Weight-shared 5-layer transformer across B_sess sessions */
    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        const DS16LayerWeights& lw = st->layers[l];
        const __nv_bfloat16* attn_in = st->d_b_norm;

        if (cfg.use_conv) {
            if (!ds16_linear_forward(st->d_b_conv_delta, lw.attn_conv_proj, st->d_b_norm, T_tot, stream)) return false;
            ds16_grouped_conv_pre_u4_kernel<<<dim3(T_tot, ((E >> 3) + 255u) >> 8), 256, 0, stream>>>(
                st->d_b_norm, st->d_b_conv_delta, lw.attn_conv_base, st->d_b_conv_out,
                E, blk, cfg.conv_kernel_size, cfg.conv_group_size, ng, cpo, 0u);
            if (cudaGetLastError() != cudaSuccess) return false;
            attn_in = st->d_b_conv_out;
        }

        if (!ds16_qkv_split_forward(st->d_b_q, st->d_b_k_blk, st->d_b_v_blk, st->d_b_qkv_tmp,
                                    lw.qkv_proj, attn_in, T_tot, q_dim, kv_dim, E, stream)) {
            return false;
        }

        ds16_qk_norm_rope_d128_batch_kernel<<<dim3(T_tot, cfg.num_attention_heads + cfg.num_kv_heads), 64, 0, stream>>>(
            st->d_b_q, st->d_b_k_blk, lw.q_norm, lw.k_norm,
            blk, cfg.num_attention_heads, cfg.num_kv_heads, cfg.rms_norm_eps,
            st->d_batch_params, st->rope);
        if (cudaGetLastError() != cudaSuccess) return false;

        if (st->attn_fast_enabled && st->d_attn_split_o && st->d_attn_split_ml && st->d_attn_split_cnt &&
            cfg.head_dim == 128u && cfg.num_attention_heads == cfg.num_kv_heads * 8u &&
            (cfg.num_kv_heads * ((blk + 7u) >> 3) * B_sess) <= st->attn_split_slots) {
            const uint32_t n_octs = (blk + 7u) >> 3;
            const uint32_t s_max  = ds16_attn_fast_smax(cfg.num_kv_heads, blk, B_sess, st->attn_split_slots);
            ds16_block_attention_d128_gqa8_tc_fast_kernel<true><<<dim3(cfg.num_kv_heads * n_octs * B_sess, s_max), 256, 0, stream>>>(
                st->d_b_q, st->d_b_k_blk, st->d_b_v_blk,
                nullptr, nullptr, nullptr, nullptr,
                lw.d_k_ring_ptrs, lw.d_v_ring_ptrs, lw.d_k_sink_ptrs, lw.d_v_sink_ptrs,
                st->d_b_attn_out,
                st->d_attn_split_o, st->d_attn_split_ml, st->d_attn_split_cnt,
                blk, cfg.num_attention_heads, cfg.num_kv_heads,
                nullptr, st->d_batch_params,
                st->ring_slots, cfg.sliding_window, cfg.sink_pins, cfg.is_causal);
        } else {
            ds16_block_attention_d128_gqa8_tc_kernel<true><<<dim3(cfg.num_kv_heads, (blk + 1u) >> 1, B_sess), 256, 0, stream>>>(
                st->d_b_q, st->d_b_k_blk, st->d_b_v_blk,
                nullptr, nullptr, nullptr, nullptr,
                lw.d_k_ring_ptrs, lw.d_v_ring_ptrs, lw.d_k_sink_ptrs, lw.d_v_sink_ptrs,
                st->d_b_attn_out,
                blk, cfg.num_attention_heads, cfg.num_kv_heads,
                nullptr, st->d_batch_params,
                st->ring_slots, cfg.sliding_window, cfg.sink_pins, cfg.is_causal);
        }
        if (cudaGetLastError() != cudaSuccess) return false;

        if (!ds16_linear_forward(st->d_b_o_out, lw.o_proj, st->d_b_attn_out, T_tot, stream, false, st)) return false;
        if (cfg.use_conv) {
            ds16_grouped_conv_res_norm_kernel<<<T_tot, 256, 0, stream>>>(
                st->d_b_o_out, st->d_b_conv_delta,
                lw.attn_conv_base + (uint64_t)cfg.conv_kernel_size * E,
                st->d_b_h, lw.post_attn_norm, st->d_b_norm,
                E, blk, cfg.conv_kernel_size, cfg.conv_group_size, ng, cpo, cpo >> 1, cfg.rms_norm_eps);
        } else {
            ds16_res_add_norm_kernel<<<T_tot, 256, 0, stream>>>(
                st->d_b_o_out, st->d_b_h, lw.post_attn_norm, st->d_b_norm, E, cfg.rms_norm_eps);
        }
        if (cudaGetLastError() != cudaSuccess) return false;

        const __nv_bfloat16* mlp_in = st->d_b_norm;
        if (cfg.use_conv) {
            if (!ds16_linear_forward(st->d_b_conv_delta, lw.mlp_conv_proj, st->d_b_norm, T_tot, stream)) return false;
            ds16_grouped_conv_pre_u4_kernel<<<dim3(T_tot, ((E >> 3) + 255u) >> 8), 256, 0, stream>>>(
                st->d_b_norm, st->d_b_conv_delta, lw.mlp_conv_base, st->d_b_conv_out,
                E, blk, cfg.conv_kernel_size, cfg.conv_group_size, ng, cpo, 0u);
            if (cudaGetLastError() != cudaSuccess) return false;
            mlp_in = st->d_b_conv_out;
        }

        if (!ds16_gate_up_swiglu_forward(st->d_b_mlp_mid, st->d_b_mlp_gu_tmp,
                                         lw.gate_up_proj, mlp_in, T_tot, I, E, stream)) {
            return false;
        }

        if (!ds16_linear_forward(st->d_b_mlp_down, lw.down_proj, st->d_b_mlp_mid, T_tot, stream, false, st)) return false;
        const __nv_bfloat16* next_nw = (l + 1u < cfg.num_layers) ? st->layers[l + 1u].input_norm : st->final_norm;
        if (cfg.use_conv) {
            ds16_grouped_conv_res_norm_kernel<<<T_tot, 256, 0, stream>>>(
                st->d_b_mlp_down, st->d_b_conv_delta,
                lw.mlp_conv_base + (uint64_t)cfg.conv_kernel_size * E,
                st->d_b_h, next_nw, st->d_b_norm,
                E, blk, cfg.conv_kernel_size, cfg.conv_group_size, ng, cpo, cpo >> 1, cfg.rms_norm_eps);
        } else {
            ds16_res_add_norm_kernel<<<T_tot, 256, 0, stream>>>(
                st->d_b_mlp_down, st->d_b_h, next_nw, st->d_b_norm, E, cfg.rms_norm_eps);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    /* Pack draft rows [1..blk-1] for each session -> contiguous [B_sess * gamma, E] */
    ds16_pack_batch_pred_h_kernel<<<dim3(gamma, B_sess), 256, 0, stream>>>(
        st->d_b_pred_h, st->d_b_norm, blk, E);
    if (cudaGetLastError() != cudaSuccess) return false;

    /* 3. Weight-shared lm_head Stage-1 + Stage-2 Top-K across all B_sess * gamma slots */
    if (!ds16_lm_head_topk_forward(st->d_b_stage_vals, st->d_b_stage_ids, st->d_b_cand_ids, st->d_b_unary_log,
                                   st->lm_head, st->d_b_pred_h, tot_slots, cfg.draft_vocab_size, E, top_k,
                                   st->lm_head_stage_ctas, stream, st)) {
        return false;
    }

    /* 4. Selector hidden projection + optional WideEngram-56 query projection */
    if (!ds16_linear_forward(st->d_b_h_sel, st->sel_hidden_proj, st->d_b_pred_h, tot_slots, stream)) return false;

    if (cfg.has_engram && st->engram_q_proj != nullptr && st->engram_q_proj_56 != nullptr) {
        ds16_engram_qproj_kernel<<<dim3(tot_slots, (cfg.engram_gate_dim + 7u) >> 3), 256, 0, stream>>>(
            st->d_b_engram_q34, st->d_b_engram_q56, st->d_b_pred_h,
            st->engram_q_proj, st->engram_q_proj_56,
            tot_slots, cfg.engram_gate_dim, E);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    /* 5. Parallel B_sess-CTA Rank-256 Selector + WideEngram-56 Walk */
    ds16_selector_engram_walk_kernel<true><<<B_sess, 512, 0, stream>>>(
        st->d_b_cand_ids, st->d_b_unary_log, st->d_b_h_sel,
        st->sel_pred_cb, st->sel_pred_cb_scales,
        st->sel_succ_cb, st->sel_succ_cb_scales,
        st->d_sub_ids, nullptr, st->d_tok_ring_ptrs, st->ring_slots,
        st->d_b_engram_q34, st->d_b_engram_q56,
        st->d_engram_desc, nullptr, st->d_batch_params,
        gamma, top_k, cfg.selector_rank, cfg.vocab_size,
        cfg.use_hproj_mod, cfg.has_engram, st->cost_mode);
    return cudaGetLastError() == cudaSuccess;
}

} /* anonymous namespace */

/* ============================================================================
 * Public C++ API
 * ============================================================================ */

DSpark16Model* dspark16_load(
    const char* dir_path,
    DSpark16QuantMode quant_mode,
    bool use_cuda_graph,
    uint32_t max_ctx,
    const WeightTensor& target_embed,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes,
    bool enable_engram)
{
    if (!dir_path || !target_embed.data || target_embed.dtype != Q4GB10_DTYPE_BF16) {
        fprintf(stderr, "dspark16_load: invalid arguments or non-BF16 target_embed\n");
        return nullptr;
    }

    auto* st = new DSpark16Model();
    st->quant_mode     = quant_mode;
    st->use_cuda_graph = use_cuda_graph;
    st->target_embed   = target_embed;

    const std::string dir(dir_path);
    if (!parse_dspark16_config(dir + "/config.json", st->cfg)) {
        delete st;
        return nullptr;
    }
    st->cfg.engram_enabled = enable_engram;
    st->ring_slots = st->cfg.ring_slots(max_ctx);
    st->rope       = ds16_make_rope_args(st->cfg.head_dim, st->cfg.rope_theta);

    const std::string st_path = dir + "/model.safetensors";
    int fd = open(st_path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "dspark16_load: cannot open %s\n", st_path.c_str());
        delete st;
        return nullptr;
    }

    uint64_t data_base = 0ull;
    std::unordered_map<std::string, DS16TensorInfo> tmap;
    if (!ds16_parse_safetensors(fd, data_base, tmap)) {
        fprintf(stderr, "dspark16_load: failed to parse safetensors header in %s\n", st_path.c_str());
        close(fd);
        delete st;
        return nullptr;
    }

    /* Check presence of optional WideEngram-56 & fc_hc4 tensors.
     * Raw L39 fc_hc4 conditioning is disabled by default (opt-in via SPARKLES_DSPARK16_HC4=1 or
     * dspark16_set_hc4_enabled) because un-normed L39 residual streams degrade live Qwen4 acceptance. */
    st->cfg.has_fc_hc4  = (tmap.find("fc_hc4.weight") != tmap.end());
    {
        const char* hc4_env = getenv("SPARKLES_DSPARK16_HC4");
        st->cfg.hc4_enabled = (hc4_env != nullptr && atoi(hc4_env) > 0);
    }
    const bool has_engram_tensors = (tmap.find("engram.e3_0.weight") != tmap.end());
    st->cfg.has_engram = enable_engram && has_engram_tensors;

    /* Reusable 32 MiB host + GPU staging buffer for low-peak-memory streaming load */
    constexpr size_t kStageBytes = 32ull << 20;
    void* h_stage = nullptr;
    void* d_stage = nullptr;
    if (cudaMallocHost(&h_stage, kStageBytes) != cudaSuccess ||
        cudaMalloc(&d_stage, kStageBytes) != cudaSuccess) {
        if (h_stage) cudaFreeHost(h_stage);
        if (d_stage) cudaFree(d_stage);
        close(fd);
        delete st;
        return nullptr;
    }

    auto cleanup_fail = [&]() -> DSpark16Model* {
        cudaFreeHost(h_stage);
        cudaFree(d_stage);
        close(fd);
        dspark16_free(st);
        return nullptr;
    };

    const DSpark16Config& cfg = st->cfg;
    const uint32_t E      = cfg.hidden_size;
    const uint32_t I      = cfg.intermediate_size;
    const uint32_t q_dim  = cfg.q_dim();
    const uint32_t kv_dim = cfg.kv_dim();
    const uint32_t cpo    = cfg.conv_proj_out();

    /* Precision mapping:
     *   NVFP4_FP8: FP8_ROW attention (qkv/o) + down_proj + small layers + WideEngram-56 (near-BF16
     *              fidelity on 3-bit-QAT weights, live pred_h_cos >= 0.996) + NVFP4 gate_up_proj &
     *              32K lm_head (~1.25-1.30 ms/round, ~1.35 GiB w/ engram, ~0.34 GiB w/o engram).
     *   FP8:       FP8_ROW everywhere.
     *   BF16:      Exact BF16 everywhere. */
    const bool all_nvfp4 = (quant_mode == DSPARK16_QUANT_NVFP4_FP8) && ds16_all_nvfp4_env_enabled();
    const DS16LinFormat backbone_fmt =
        (quant_mode == DSPARK16_QUANT_BF16) ? DS16_LIN_BF16 :
        (all_nvfp4 ? DS16_LIN_NVFP4 : DS16_LIN_FP8);
    const DS16LinFormat down_fmt =
        (quant_mode == DSPARK16_QUANT_NVFP4_FP8 && (all_nvfp4 || ds16_nvfp4_down_env_enabled()))
        ? DS16_LIN_NVFP4 : backbone_fmt;
    const DS16LinFormat lm_head_fmt =
        (quant_mode == DSPARK16_QUANT_NVFP4_FP8) ? DS16_LIN_NVFP4 :
        (quant_mode == DSPARK16_QUANT_FP8)       ? DS16_LIN_FP8   : DS16_LIN_BF16;
    const DS16LinFormat small_fmt =
        (quant_mode == DSPARK16_QUANT_BF16) ? DS16_LIN_BF16 : DS16_LIN_FP8;
    const DS16LinFormat fc_fmt =
        (quant_mode == DSPARK16_QUANT_NVFP4_FP8 && (all_nvfp4 || ds16_fc_nvfp4_env_enabled()))
        ? DS16_LIN_NVFP4 : small_fmt;
    st->attn_fast_enabled    = ds16_attn_fast_env_enabled();
    st->commit_fused_enabled = ds16_commit_fused_env_enabled();
    st->cost_mode = ds16_cost_v313_env_enabled() ? 1u : (ds16_cost_trellis_env_enabled() ? 2u : 0u);

    /* 1. Conditioning fc, optional fc_hc4, hidden_norm, final norm */
    if (!ds16_load_linear(st, fd, data_base, tmap, {"fc.weight"},
                          E, cfg.num_taps() * E, fc_fmt, st->fc, h_stage, d_stage, kStageBytes, stream)) {
        return cleanup_fail();
    }
    if (cfg.has_fc_hc4) {
        if (!ds16_load_linear(st, fd, data_base, tmap, {"fc_hc4.weight"},
                              E, DSPARK16_HC_STREAMS * E, small_fmt, st->fc_hc4, h_stage, d_stage, kStageBytes, stream)) {
            return cleanup_fail();
        }
    }
    st->hidden_norm = ds16_load_bf16_raw(st, fd, data_base, tmap, "hidden_norm.weight", E, stream);
    st->final_norm  = ds16_load_bf16_raw(st, fd, data_base, tmap, "norm.weight", E, stream);
    if (!st->hidden_norm || !st->final_norm) return cleanup_fail();

    /* 2. 5-layer transformer backbone */
    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        DS16LayerWeights& lw = st->layers[l];
        const std::string pfx = "layers." + std::to_string(l) + ".";
        lw.input_norm     = ds16_load_bf16_raw(st, fd, data_base, tmap, pfx + "input_layernorm.weight", E, stream);
        lw.post_attn_norm = ds16_load_bf16_raw(st, fd, data_base, tmap, pfx + "post_attention_layernorm.weight", E, stream);
        lw.q_norm         = ds16_load_bf16_raw(st, fd, data_base, tmap, pfx + "self_attn.q_norm.weight", cfg.head_dim, stream);
        lw.k_norm         = ds16_load_bf16_raw(st, fd, data_base, tmap, pfx + "self_attn.k_norm.weight", cfg.head_dim, stream);
        if (!lw.input_norm || !lw.post_attn_norm || !lw.q_norm || !lw.k_norm) return cleanup_fail();

        if (!ds16_load_linear(st, fd, data_base, tmap,
                              {pfx + "self_attn.q_proj.weight", pfx + "self_attn.k_proj.weight", pfx + "self_attn.v_proj.weight"},
                              q_dim + 2u * kv_dim, E, backbone_fmt, lw.qkv_proj, h_stage, d_stage, kStageBytes, stream)) {
            return cleanup_fail();
        }
        /* Non-owning kv_proj slice at row offset q_dim */
        lw.kv_proj.N   = 2u * kv_dim;
        lw.kv_proj.K   = E;
        lw.kv_proj.fmt = lw.qkv_proj.fmt;
        if (lw.qkv_proj.fmt == DS16_LIN_NVFP4) {
            lw.kv_proj.data    = (uint8_t*)lw.qkv_proj.data + (uint64_t)q_dim * (E >> 1);
            lw.kv_proj.bscales = lw.qkv_proj.bscales + (uint64_t)q_dim * (E >> 4);
            lw.kv_proj.scales  = lw.qkv_proj.scales + q_dim;
        } else if (lw.qkv_proj.fmt == DS16_LIN_FP8) {
            lw.kv_proj.data   = (uint8_t*)lw.qkv_proj.data + (uint64_t)q_dim * E;
            lw.kv_proj.scales = lw.qkv_proj.scales + q_dim;
        } else {
            lw.kv_proj.data = (__nv_bfloat16*)lw.qkv_proj.data + (uint64_t)q_dim * E;
        }

        if (!ds16_load_linear(st, fd, data_base, tmap, {pfx + "self_attn.o_proj.weight"},
                              E, q_dim, backbone_fmt, lw.o_proj, h_stage, d_stage, kStageBytes, stream)) {
            return cleanup_fail();
        }
        if (!ds16_load_linear(st, fd, data_base, tmap,
                              {pfx + "mlp.gate_proj.weight", pfx + "mlp.up_proj.weight"},
                              2u * I, E, lm_head_fmt, lw.gate_up_proj, h_stage, d_stage, kStageBytes, stream)) {
            return cleanup_fail();
        }
        if (!ds16_load_linear(st, fd, data_base, tmap, {pfx + "mlp.down_proj.weight"},
                              E, I, down_fmt, lw.down_proj, h_stage, d_stage, kStageBytes, stream)) {
            return cleanup_fail();
        }
        if (cfg.use_conv) {
            if (!ds16_load_linear(st, fd, data_base, tmap, {pfx + "attention_conv.kernel_projection.weight"},
                                  cpo, E, small_fmt, lw.attn_conv_proj, h_stage, d_stage, kStageBytes, stream) ||
                !ds16_load_linear(st, fd, data_base, tmap, {pfx + "mlp_conv.kernel_projection.weight"},
                                  cpo, E, small_fmt, lw.mlp_conv_proj, h_stage, d_stage, kStageBytes, stream)) {
                return cleanup_fail();
            }
            lw.attn_conv_base = ds16_load_bf16_raw(st, fd, data_base, tmap, pfx + "attention_conv.base_kernel",
                                                   2ull * cfg.conv_kernel_size * E, stream);
            lw.mlp_conv_base  = ds16_load_bf16_raw(st, fd, data_base, tmap, pfx + "mlp_conv.base_kernel",
                                                   2ull * cfg.conv_kernel_size * E, stream);
            if (!lw.attn_conv_base || !lw.mlp_conv_base) return cleanup_fail();
        }

        lw.k_ring = (__nv_bfloat16*)st->alloc.alloc((size_t)st->ring_slots * kv_dim * sizeof(__nv_bfloat16));
        lw.v_ring = (__nv_bfloat16*)st->alloc.alloc((size_t)st->ring_slots * kv_dim * sizeof(__nv_bfloat16));
        if (!lw.k_ring || !lw.v_ring) return cleanup_fail();
        lw.k_ring_sess[0] = lw.k_ring;
        lw.v_ring_sess[0] = lw.v_ring;
        if (cfg.sink_pins > 0u) {
            lw.k_sink = (__nv_bfloat16*)st->alloc.alloc((size_t)cfg.sink_pins * kv_dim * sizeof(__nv_bfloat16));
            lw.v_sink = (__nv_bfloat16*)st->alloc.alloc((size_t)cfg.sink_pins * kv_dim * sizeof(__nv_bfloat16));
            if (!lw.k_sink || !lw.v_sink) return cleanup_fail();
            lw.k_sink_sess[0] = lw.k_sink;
            lw.v_sink_sess[0] = lw.v_sink;
        }
    }

    /* 3. Compact draft lm_head + sub_ids/d2t + Rank-256 selector */
    if (!ds16_load_linear(st, fd, data_base, tmap, {"lm_head.weight"},
                          cfg.draft_vocab_size, E, lm_head_fmt, st->lm_head, h_stage, d_stage, kStageBytes, stream)) {
        return cleanup_fail();
    }
    if (!ds16_load_linear(st, fd, data_base, tmap, {"sel_hidden_proj.weight"},
                          cfg.selector_rank, E, small_fmt, st->sel_hidden_proj, h_stage, d_stage, kStageBytes, stream)) {
        return cleanup_fail();
    }

    /* Load sub_ids (or derive from d2t if sub_ids absent) */
    {
        std::vector<int32_t> h_sub(cfg.draft_vocab_size);
        if (tmap.find("sub_ids") != tmap.end()) {
            const DS16TensorInfo& si = tmap.at("sub_ids");
            if (!ds16_pread_exact(fd, h_sub.data(), (size_t)cfg.draft_vocab_size * sizeof(int32_t), data_base + si.off0)) {
                return cleanup_fail();
            }
        } else if (tmap.find("d2t") != tmap.end()) {
            const DS16TensorInfo& di = tmap.at("d2t");
            std::vector<int64_t> h_d2t(cfg.draft_vocab_size);
            if (!ds16_pread_exact(fd, h_d2t.data(), (size_t)cfg.draft_vocab_size * sizeof(int64_t), data_base + di.off0)) {
                return cleanup_fail();
            }
            for (uint32_t j = 0u; j < cfg.draft_vocab_size; ++j) h_sub[j] = (int32_t)((int64_t)j + h_d2t[j]);
        } else {
            for (uint32_t j = 0u; j < cfg.draft_vocab_size; ++j) h_sub[j] = (int32_t)j;
        }
        st->d_sub_ids = (int32_t*)st->alloc.alloc((size_t)cfg.draft_vocab_size * sizeof(int32_t));
        if (!st->d_sub_ids ||
            cudaMemcpyAsync(st->d_sub_ids, h_sub.data(), (size_t)cfg.draft_vocab_size * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return cleanup_fail();
        }
    }

    /* Load sel_pred_cb [vocab_size, rank] (FP8_ROW in NVFP4_FP8/FP8 mode -> 64.6 MiB; BF16 in BF16 mode) */
    {
        DS16Linear tmp_pred{};
        const DS16LinFormat cb_fmt = (quant_mode == DSPARK16_QUANT_BF16) ? DS16_LIN_BF16 : DS16_LIN_FP8;
        if (!ds16_load_linear(st, fd, data_base, tmap, {"sel_pred_cb.weight"},
                              cfg.vocab_size, cfg.selector_rank, cb_fmt, tmp_pred, h_stage, d_stage, kStageBytes, stream)) {
            return cleanup_fail();
        }
        st->sel_pred_cb        = tmp_pred.data;
        st->sel_pred_cb_scales = tmp_pred.scales;

        /* sel_succ_cb [draft_vocab_size, rank]: BF16 for <=32K (16.8 MiB), FP8_ROW for >32K (25.5 MiB) */
        DS16Linear tmp_succ{};
        const DS16LinFormat succ_fmt =
            (quant_mode == DSPARK16_QUANT_BF16 || cfg.draft_vocab_size <= 32768u) ? DS16_LIN_BF16 : DS16_LIN_FP8;
        if (!ds16_load_linear(st, fd, data_base, tmap, {"sel_succ_cb.weight"},
                              cfg.draft_vocab_size, cfg.selector_rank, succ_fmt, tmp_succ, h_stage, d_stage, kStageBytes, stream)) {
            return cleanup_fail();
        }
        st->sel_succ_cb        = tmp_succ.data;
        st->sel_succ_cb_scales = tmp_succ.scales;
    }

    /* 4. Optional WideEngram-56 (8 tables in FP8 E4M3 + FP16 per-row scale = 1.008 GiB, or BF16 in BF16 mode) */
    if (cfg.has_engram) {
        static const char* kEngramNames[DSPARK16_ENGRAM_TABLES] = {
            "engram.e3_0.weight", "engram.e3_1.weight",
            "engram.e4_0.weight", "engram.e4_1.weight",
            "engram.e5_0.weight", "engram.e5_1.weight",
            "engram.e6_0.weight", "engram.e6_1.weight"
        };
        const bool engram_fp8 = (quant_mode != DSPARK16_QUANT_BF16);
        st->engram_desc.is_fp8   = engram_fp8 ? 1u : 0u;
        st->engram_desc.gate_dim = cfg.engram_gate_dim;
        for (uint32_t t = 0u; t < DSPARK16_ENGRAM_TABLES; ++t) {
            st->engram_desc.seed[t] = cfg.engram_hash_seed[t];
            for (uint32_t j = 0u; j < DSPARK16_ENGRAM_MAX_ORD; ++j) {
                st->engram_desc.mult[t][j] = cfg.engram_hash_mult[t][j];
            }
            auto it = tmap.find(kEngramNames[t]);
            if (it == tmap.end() || it->second.shape.size() != 2u || it->second.shape[1] != 256u) {
                fprintf(stderr, "dspark16: missing/invalid engram table %s\n", kEngramNames[t]);
                return cleanup_fail();
            }
            const uint32_t slots = (uint32_t)it->second.shape[0];
            st->engram_desc.slots[t] = slots;
            const size_t row_bytes = 256u * sizeof(__nv_bfloat16);
            const uint32_t max_chunk = (uint32_t)(kStageBytes / row_bytes);

            if (engram_fp8) {
                uint8_t* dst_q = (uint8_t*)st->alloc.alloc((size_t)slots * 256u);
                __half*  dst_s = (__half*)st->alloc.alloc((size_t)slots * sizeof(__half));
                if (!dst_q || !dst_s) return cleanup_fail();
                st->engram_desc.tables[t] = dst_q;
                st->engram_desc.scales[t] = dst_s;
                for (uint32_t r0 = 0u; r0 < slots; r0 += max_chunk) {
                    const uint32_t nr = std::min(slots - r0, max_chunk);
                    const size_t nb = (size_t)nr * row_bytes;
                    if (!ds16_pread_exact(fd, h_stage, nb, data_base + it->second.off0 + (uint64_t)r0 * row_bytes)) {
                        return cleanup_fail();
                    }
                    if (cudaMemcpyAsync(d_stage, h_stage, nb, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        return cleanup_fail();
                    }
                    ds16_engram_bf16_to_fp8_kernel<<<(nr + 7u) >> 3, 256, 0, stream>>>(
                        dst_q + (uint64_t)r0 * 256u, dst_s + r0, (const __nv_bfloat16*)d_stage, nr);
                    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
                        return cleanup_fail();
                    }
                }
            } else {
                __nv_bfloat16* dst_b = (__nv_bfloat16*)st->alloc.alloc((size_t)slots * row_bytes);
                if (!dst_b) return cleanup_fail();
                st->engram_desc.tables[t] = dst_b;
                st->engram_desc.scales[t] = nullptr;
                for (uint32_t r0 = 0u; r0 < slots; r0 += max_chunk) {
                    const uint32_t nr = std::min(slots - r0, max_chunk);
                    const size_t nb = (size_t)nr * row_bytes;
                    if (!ds16_pread_exact(fd, h_stage, nb, data_base + it->second.off0 + (uint64_t)r0 * row_bytes)) {
                        return cleanup_fail();
                    }
                    if (cudaMemcpyAsync(dst_b + (uint64_t)r0 * 256u, h_stage, nb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                        cudaStreamSynchronize(stream) != cudaSuccess) {
                        return cleanup_fail();
                    }
                }
            }
        }
        st->engram_q_proj        = ds16_load_bf16_raw(st, fd, data_base, tmap, "engram.q_proj.weight", (size_t)cfg.engram_gate_dim * E, stream);
        st->engram_q_proj_56     = ds16_load_bf16_raw(st, fd, data_base, tmap, "engram.q_proj_56.weight", (size_t)cfg.engram_gate_dim * E, stream);
        st->engram_desc.k_proj   = ds16_load_bf16_raw(st, fd, data_base, tmap, "engram.k_proj.weight", (size_t)cfg.engram_gate_dim * 256u, stream);
        st->engram_desc.k_proj_56= ds16_load_bf16_raw(st, fd, data_base, tmap, "engram.k_proj_56.weight", (size_t)cfg.engram_gate_dim * 256u, stream);
        if (!st->engram_q_proj || !st->engram_q_proj_56 || !st->engram_desc.k_proj || !st->engram_desc.k_proj_56 ||
            !ds16_load_f32_scalar(fd, data_base, tmap, "engram.gate_scale", st->engram_desc.gate_scale) ||
            !ds16_load_f32_scalar(fd, data_base, tmap, "engram.gate_bias", st->engram_desc.gate_bias) ||
            !ds16_load_f32_scalar(fd, data_base, tmap, "engram.gate_scale_56", st->engram_desc.gate_scale_56) ||
            !ds16_load_f32_scalar(fd, data_base, tmap, "engram.gate_bias_56", st->engram_desc.gate_bias_56)) {
            return cleanup_fail();
        }
        st->d_engram_desc = (DS16EngramDeviceDesc*)st->alloc.alloc(sizeof(DS16EngramDeviceDesc));
        if (!st->d_engram_desc ||
            cudaMemcpyAsync(st->d_engram_desc, &st->engram_desc, sizeof(DS16EngramDeviceDesc),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return cleanup_fail();
        }
    }

    cudaFreeHost(h_stage);
    cudaFree(d_stage);
    close(fd);

    /* 5. Allocate persistent token ring, params, and static scratch buffers */
    const uint32_t B     = cfg.block_size;
    const uint32_t gamma = cfg.num_draft();
    const uint32_t top_k = cfg.selector_top_k;
    st->lm_head_stage_ctas = (cfg.draft_vocab_size > 49152u) ? kLmHeadStageCTAs98K : kLmHeadStageCTAs32K;

    st->d_tok_ring         = (int32_t*)st->alloc.alloc((size_t)st->ring_slots * sizeof(int32_t));
    st->d_tok_ring_sess[0] = st->d_tok_ring;
    st->d_params     = (DSpark16DeviceParams*)st->alloc.alloc(sizeof(DSpark16DeviceParams));
    if (cudaMallocHost(&st->h_params_pinned, sizeof(DSpark16DeviceParams)) != cudaSuccess) {
        st->h_params_pinned = nullptr;
    }
    st->d_h_ctx      = (__nv_bfloat16*)st->alloc.alloc((size_t)kCtxChunkMax * E * sizeof(__nv_bfloat16));
    st->d_kv_scratch = (__nv_bfloat16*)st->alloc.alloc((size_t)kCtxChunkMax * 2u * kv_dim * sizeof(__nv_bfloat16));
    st->d_k_ctx      = (__nv_bfloat16*)st->alloc.alloc((size_t)kCtxChunkMax * kv_dim * sizeof(__nv_bfloat16));
    st->d_v_ctx      = (__nv_bfloat16*)st->alloc.alloc((size_t)kCtxChunkMax * kv_dim * sizeof(__nv_bfloat16));
    st->d_k_ctx_all  = (__nv_bfloat16*)st->alloc.alloc((size_t)cfg.num_layers * kCtxChunkMax * kv_dim * sizeof(__nv_bfloat16));

    st->d_h          = (__nv_bfloat16*)st->alloc.alloc((size_t)B * E * sizeof(__nv_bfloat16));
    st->d_norm       = (__nv_bfloat16*)st->alloc.alloc((size_t)B * E * sizeof(__nv_bfloat16));
    st->d_conv_delta = (__nv_bfloat16*)st->alloc.alloc((size_t)B * cpo * sizeof(__nv_bfloat16));
    st->d_conv_out   = (__nv_bfloat16*)st->alloc.alloc((size_t)B * E * sizeof(__nv_bfloat16));
    st->d_qkv_tmp    = (__nv_bfloat16*)st->alloc.alloc((size_t)B * (q_dim + 2u * kv_dim) * sizeof(__nv_bfloat16));
    st->d_q          = (__nv_bfloat16*)st->alloc.alloc((size_t)B * q_dim * sizeof(__nv_bfloat16));
    st->d_k_blk      = (__nv_bfloat16*)st->alloc.alloc((size_t)B * kv_dim * sizeof(__nv_bfloat16));
    st->d_v_blk      = (__nv_bfloat16*)st->alloc.alloc((size_t)B * kv_dim * sizeof(__nv_bfloat16));
    st->d_attn_out   = (__nv_bfloat16*)st->alloc.alloc((size_t)B * q_dim * sizeof(__nv_bfloat16));
    st->d_o_out      = (__nv_bfloat16*)st->alloc.alloc((size_t)B * E * sizeof(__nv_bfloat16));
    st->d_mlp_gu_tmp = (__nv_bfloat16*)st->alloc.alloc((size_t)B * 2u * I * sizeof(__nv_bfloat16));
    st->d_mlp_mid    = (__nv_bfloat16*)st->alloc.alloc((size_t)B * I * sizeof(__nv_bfloat16));
    st->d_mlp_down   = (__nv_bfloat16*)st->alloc.alloc((size_t)B * E * sizeof(__nv_bfloat16));
    st->d_h_sel      = (__nv_bfloat16*)st->alloc.alloc((size_t)gamma * cfg.selector_rank * sizeof(__nv_bfloat16));
    st->d_stage_vals = (float*)st->alloc.alloc((size_t)gamma * st->lm_head_stage_ctas * top_k * sizeof(float));
    st->d_stage_ids  = (int32_t*)st->alloc.alloc((size_t)gamma * st->lm_head_stage_ctas * top_k * sizeof(int32_t));
    st->d_cand_ids   = (int32_t*)st->alloc.alloc((size_t)gamma * top_k * sizeof(int32_t));
    st->d_unary_log  = (float*)st->alloc.alloc((size_t)gamma * top_k * sizeof(float));
    if (cfg.has_engram) {
        st->d_engram_q34 = (float*)st->alloc.alloc((size_t)gamma * cfg.engram_gate_dim * sizeof(float));
        st->d_engram_q56 = (float*)st->alloc.alloc((size_t)gamma * cfg.engram_gate_dim * sizeof(float));
    }
    if (cfg.head_dim == 128u && cfg.num_attention_heads == cfg.num_kv_heads * 8u) {
        st->attn_split_slots = kDs16AttnFastSlotsB1;
        st->d_attn_split_o   = (float*)st->alloc.alloc((size_t)st->attn_split_slots * 64u * 128u * sizeof(float));
        st->d_attn_split_ml  = (float*)st->alloc.alloc((size_t)st->attn_split_slots * 64u * 2u * sizeof(float));
        st->d_attn_split_cnt = (uint32_t*)st->alloc.alloc((size_t)st->attn_split_slots * sizeof(uint32_t));
        if (st->d_attn_split_cnt) {
            cudaMemsetAsync(st->d_attn_split_cnt, 0, (size_t)st->attn_split_slots * sizeof(uint32_t), stream);
        }
    }

    st->fp8_opt_enabled = ds16_fp8_opt_env_enabled();
    st->d_fp8_split_buf = (float*)st->alloc.alloc((size_t)kDs16Fp8SplitMaxK * kDs16Fp8SplitMaxBlk * 64u * 24u * sizeof(float));
    st->d_fp8_split_cnt = (uint32_t*)st->alloc.alloc((size_t)kDs16Fp8SplitMaxBlk * sizeof(uint32_t));
    if (st->d_fp8_split_cnt) {
        cudaMemsetAsync(st->d_fp8_split_cnt, 0, (size_t)kDs16Fp8SplitMaxBlk * sizeof(uint32_t), stream);
    }

    st->lm_pruned_enabled = ds16_lm_pruned_env_enabled() &&
                            (st->lm_head.fmt == DS16_LIN_NVFP4) && (E == 2048u) &&
                            (cfg.draft_vocab_size >= 32768u);
    if (st->lm_pruned_enabled) {
        st->d_lm_plane0 = (uint4*)st->alloc.alloc((size_t)cfg.draft_vocab_size * 16u * sizeof(uint4));
        st->d_lm_meta0  = (__half*)st->alloc.alloc((size_t)cfg.draft_vocab_size * sizeof(__half));
        st->d_lm_x8     = (uint2*)st->alloc.alloc(64u * 3u * 32u * sizeof(uint2));
        st->d_lm_x8_sum = (float*)st->alloc.alloc(24u * sizeof(float));
        st->d_lm_cands  = (int32_t*)st->alloc.alloc(24u * kDs16LmPrunedCands * sizeof(int32_t));
        if (st->d_lm_plane0 && st->d_lm_meta0 && st->d_lm_x8 && st->d_lm_x8_sum && st->d_lm_cands) {
            ds16_extract_nvfp4_plane0_kernel<<<cfg.draft_vocab_size, 256, 0, stream>>>(
                st->d_lm_plane0, st->d_lm_meta0,
                (const uint8_t*)st->lm_head.data, st->lm_head.bscales, st->lm_head.scales,
                cfg.draft_vocab_size);
        } else {
            st->lm_pruned_enabled = false;
        }
    }

    if (!st->d_tok_ring || !st->d_params || !st->d_h || !st->d_norm || !st->d_stage_vals || !st->d_unary_log) {
        dspark16_free(st);
        return nullptr;
    }

    /* Prefer max SMEM carveout on SM121 for high-occupancy K-split & shared-s_x TC kernels (M_TILES=2 & 3!) */
    cudaFuncSetAttribute(ds16_nvfp4_gemm_ksplit_tc_kernel<2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_nvfp4_gemm_ksplit_tc_kernel<2, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_nvfp4_gemm_ksplit_tc_kernel<3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_nvfp4_qkv_split_tc_kernel<2>,      cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_nvfp4_qkv_split_tc_kernel<3>,      cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_nvfp4_lm_head_topk_tc_kernel<2>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_nvfp4_lm_head_topk_tc_kernel<3>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_gemm_ksplit_tc_kernel<2, 4>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_gemm_ksplit_tc_kernel<3, 4>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_gemm_ksplit_tc_kernel<2, 2>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_gemm_ksplit_tc_kernel<3, 2>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_qkv_split_tc_kernel<2>,        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_qkv_split_tc_kernel<3>,        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_gate_up_swiglu_tc_kernel<2>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_gate_up_swiglu_tc_kernel<3>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_lm_head_topk_tc_kernel<2>,     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_lm_head_topk_tc_kernel<3>,     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_block_attention_d128_gqa8_tc_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_block_attention_d128_gqa8_tc_kernel<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_block_attention_d128_gqa8_tc_fast_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_block_attention_d128_gqa8_tc_fast_kernel<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_lm_head_pruned_pass1_1bit_int8tc_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_lm_head_pruned_pass1_1bit_int8tc_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_lm_head_pruned_pass1_1bit_int8tc_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_gemm_n64_splitk_tc_kernel<3, 3>,        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_gemm_n64_splitk_tc_kernel<3, 2>,        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_nvfp4_gate_up_swiglu_tc_kernel<2>,          cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_nvfp4_gate_up_swiglu_tc_kernel<3>,          cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_fp8_gemm_n64_splitk_tc_kernel<3, 3>,        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_commit_kv_all_layers_tc_kernel<2, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_commit_kv_all_layers_tc_kernel<3, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_commit_kv_all_layers_tc_kernel<2, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(ds16_commit_kv_all_layers_tc_kernel<3, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);

    dspark16_reset(st, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        dspark16_free(st);
        return nullptr;
    }

    if (out_gpu_bytes) *out_gpu_bytes = st->alloc.total_bytes;
    return st;
}

void dspark16_free(DSpark16Model* st) {
    if (!st) return;
    for (uint32_t i = 0u; i < DSpark16Model::kMaxCommitDraftGraphs; ++i) {
        if (st->commit_draft_cache[i].exec)  cudaGraphExecDestroy(st->commit_draft_cache[i].exec);
        if (st->commit_draft_cache[i].graph) cudaGraphDestroy(st->commit_draft_cache[i].graph);
    }
    if (st->batch_graph_exec) cudaGraphExecDestroy(st->batch_graph_exec);
    if (st->batch_graph)      cudaGraphDestroy(st->batch_graph);
    if (st->draft_graph_exec) cudaGraphExecDestroy(st->draft_graph_exec);
    if (st->draft_graph)      cudaGraphDestroy(st->draft_graph);
    if (st->h_params_pinned)  cudaFreeHost(st->h_params_pinned);
    st->alloc.free_all();
    delete st;
}

void dspark16_reset_session(DSpark16Model* st, uint32_t session_id, cudaStream_t stream) {
    if (!st || session_id >= st->cfg.max_sessions) return;
    const size_t kv_bytes   = (size_t)st->ring_slots * st->cfg.kv_dim() * sizeof(__nv_bfloat16);
    const size_t sink_bytes = (size_t)st->cfg.sink_pins * st->cfg.kv_dim() * sizeof(__nv_bfloat16);
    for (uint32_t l = 0u; l < st->cfg.num_layers; ++l) {
        cudaMemsetAsync(st->layers[l].k_ring_sess[session_id], 0, kv_bytes, stream);
        cudaMemsetAsync(st->layers[l].v_ring_sess[session_id], 0, kv_bytes, stream);
        if (sink_bytes > 0u && st->layers[l].k_sink_sess[session_id]) {
            cudaMemsetAsync(st->layers[l].k_sink_sess[session_id], 0, sink_bytes, stream);
            cudaMemsetAsync(st->layers[l].v_sink_sess[session_id], 0, sink_bytes, stream);
        }
    }
    if (st->d_tok_ring_sess[session_id]) {
        cudaMemsetAsync(st->d_tok_ring_sess[session_id], 0, (size_t)st->ring_slots * sizeof(int32_t), stream);
    }
    st->committed_len_sess[session_id] = 0;
    if (session_id == 0u) {
        cudaMemsetAsync(st->d_params, 0, sizeof(DSpark16DeviceParams), stream);
        if (st->cfg.has_engram && st->cfg.engram_enabled) {
            ds16_set_engram_flag_kernel<<<1, 32, 0, stream>>>(st->d_params, 1u);
        }
        st->committed_len = 0;
    }
}

void dspark16_reset(DSpark16Model* st, cudaStream_t stream) {
    if (!st) return;
    for (uint32_t s = 0u; s < st->cfg.max_sessions; ++s) {
        dspark16_reset_session(st, s, stream);
    }
}

void dspark16_rollback_session(DSpark16Model* st, uint32_t session_id, int64_t new_prefix_len, cudaStream_t stream) {
    if (!st || session_id >= st->cfg.max_sessions) return;
    if (new_prefix_len < 0) new_prefix_len = 0;
    st->committed_len_sess[session_id] = new_prefix_len;
    if (session_id == 0u) {
        st->committed_len = new_prefix_len;
        ds16_set_params_kernel<<<1, 32, 0, stream>>>(
            st->d_params, 0, st->cfg.mask_token_id, st->cfg.block_size, new_prefix_len,
            (st->cfg.has_engram && st->cfg.engram_enabled) ? 1u : 0u);
    }
}

void dspark16_rollback(DSpark16Model* st, int64_t new_prefix_len, cudaStream_t stream) {
    dspark16_rollback_session(st, 0u, new_prefix_len, stream);
}

const DSpark16Config& dspark16_config(const DSpark16Model* st) {
    return st->cfg;
}

uint64_t dspark16_gpu_bytes(const DSpark16Model* st) {
    return st ? st->alloc.total_bytes : 0ull;
}

void dspark16_set_engram_enabled(DSpark16Model* st, bool enabled, cudaStream_t stream) {
    if (!st) return;
    st->cfg.engram_enabled = enabled;
    ds16_set_engram_flag_kernel<<<1, 32, 0, stream>>>(
        st->d_params, (st->cfg.has_engram && enabled) ? 1u : 0u);
}

void dspark16_set_hc4_enabled(DSpark16Model* st, bool enabled) {
    if (!st) return;
    st->cfg.hc4_enabled = enabled;
}

static bool ds16_enqueue_commit_chunk_fused(
    DSpark16Model* st,
    uint32_t session_id,
    const __nv_bfloat16* tap_ptr,
    const __nv_bfloat16* hc4_ptr,
    uint32_t nr,
    int64_t host_start_pos,
    const uint32_t* d_n_acc,
    const uint32_t* d_pos0,
    cudaStream_t stream)
{
    const DSpark16Config& cfg = st->cfg;
    const uint32_t E      = cfg.hidden_size;
    const uint32_t kv_dim = cfg.kv_dim();

    if (!ds16_linear_forward(st->d_h_ctx, st->fc, tap_ptr, nr, stream, false)) return false;

    if (cfg.hc4_enabled && cfg.has_fc_hc4 && hc4_ptr != nullptr && st->fc_hc4.data != nullptr) {
        if (!ds16_linear_forward(st->d_h_ctx, st->fc_hc4, hc4_ptr, nr, stream, true)) return false;
    }

    if (d_n_acc != nullptr) {
        ds16_rms_norm_dev_kernel<<<nr, 256, 0, stream>>>(
            st->d_h_ctx, st->hidden_norm, st->d_h_ctx, d_n_acc, nr, E, cfg.rms_norm_eps);
    } else {
        ds16_rms_norm_kernel<<<nr, 256, 0, stream>>>(
            st->d_h_ctx, st->hidden_norm, st->d_h_ctx, E, cfg.rms_norm_eps);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    const uint32_t kv_fmt = st->layers[0].kv_proj.fmt;
    const bool can_fuse = st->commit_fused_enabled && (st->d_k_ctx_all != nullptr) &&
                          (cfg.head_dim == 128u) && (cfg.num_layers <= DSPARK16_MAX_LAYERS) &&
                          ((kv_fmt == DS16_LIN_FP8 && (E & 127u) == 0u) ||
                           (kv_fmt == DS16_LIN_NVFP4 && (E & 255u) == 0u));
    if (can_fuse) {
        DS16CommitLayerArgs args{};
        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            const DS16LayerWeights& lw = st->layers[l];
            args.kv_data[l]    = lw.kv_proj.data;
            args.kv_bscales[l] = lw.kv_proj.bscales;
            args.kv_scales[l]  = lw.kv_proj.scales;
            args.k_norm[l]     = lw.k_norm;
            args.k_ring[l]     = lw.k_ring_sess[session_id];
            args.v_ring[l]     = lw.v_ring_sess[session_id];
            args.k_sink[l]     = lw.k_sink_sess[session_id];
            args.v_sink[l]     = lw.v_sink_sess[session_id];
        }
        const dim3 kv_grid((2u * kv_dim + 15u) >> 4, cfg.num_layers);
        if (kv_fmt == DS16_LIN_NVFP4) {
            if (nr <= 8u) {
                ds16_commit_kv_all_layers_tc_kernel<1, true, 2><<<kv_grid, 64, 0, stream>>>(
                    st->d_k_ctx_all, args, st->d_h_ctx, d_n_acc, d_pos0, host_start_pos,
                    nr, kv_dim, E, st->ring_slots, cfg.sink_pins);
            } else if (nr <= 16u) {
                ds16_commit_kv_all_layers_tc_kernel<2, true, 2><<<kv_grid, 64, 0, stream>>>(
                    st->d_k_ctx_all, args, st->d_h_ctx, d_n_acc, d_pos0, host_start_pos,
                    nr, kv_dim, E, st->ring_slots, cfg.sink_pins);
            } else {
                ds16_commit_kv_all_layers_tc_kernel<3, true, 2><<<kv_grid, 64, 0, stream>>>(
                    st->d_k_ctx_all, args, st->d_h_ctx, d_n_acc, d_pos0, host_start_pos,
                    nr, kv_dim, E, st->ring_slots, cfg.sink_pins);
            }
        } else {
            if (nr <= 8u) {
                ds16_commit_kv_all_layers_tc_kernel<1, false, 4><<<kv_grid, 128, 0, stream>>>(
                    st->d_k_ctx_all, args, st->d_h_ctx, d_n_acc, d_pos0, host_start_pos,
                    nr, kv_dim, E, st->ring_slots, cfg.sink_pins);
            } else if (nr <= 16u) {
                ds16_commit_kv_all_layers_tc_kernel<2, false, 4><<<kv_grid, 128, 0, stream>>>(
                    st->d_k_ctx_all, args, st->d_h_ctx, d_n_acc, d_pos0, host_start_pos,
                    nr, kv_dim, E, st->ring_slots, cfg.sink_pins);
            } else {
                ds16_commit_kv_all_layers_tc_kernel<3, false, 4><<<kv_grid, 128, 0, stream>>>(
                    st->d_k_ctx_all, args, st->d_h_ctx, d_n_acc, d_pos0, host_start_pos,
                    nr, kv_dim, E, st->ring_slots, cfg.sink_pins);
            }
        }
        if (cudaGetLastError() != cudaSuccess) return false;

        ds16_k_norm_rope_store_all_layers_kernel<<<dim3(nr, cfg.num_kv_heads, cfg.num_layers), 64, 0, stream>>>(
            st->d_k_ctx_all, args, d_n_acc, d_pos0, host_start_pos,
            nr, cfg.num_kv_heads, cfg.rms_norm_eps, st->ring_slots, cfg.sink_pins, st->rope);
        return cudaGetLastError() == cudaSuccess;
    }

    /* Fallback BF16 / non-fused path (host_start_pos only; if d_n_acc != nullptr on BF16, also handle cleanly). */
    if (d_n_acc != nullptr) {
        DS16CommitLayerArgs args{};
        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            const DS16LayerWeights& lw = st->layers[l];
            if (!ds16_linear_forward(st->d_kv_scratch, lw.kv_proj, st->d_h_ctx, nr, stream, false)) return false;
            ds16_split_kv_kernel<<<dim3(nr, ((2u * kv_dim) + 255u) >> 8), 256, 0, stream>>>(
                st->d_kv_scratch, st->d_k_ctx_all + (uint64_t)l * kCtxChunkMax * kv_dim, st->d_v_ctx, kv_dim);
            if (cudaGetLastError() != cudaSuccess) return false;
            ds16_store_v_ring_dev_kernel<<<dim3(nr, (kv_dim + 255u) >> 8), 256, 0, stream>>>(
                st->d_v_ctx, lw.v_ring_sess[session_id], lw.v_sink_sess[session_id],
                cfg.sink_pins, d_n_acc, d_pos0, nr, st->ring_slots, kv_dim);
            if (cudaGetLastError() != cudaSuccess) return false;
            args.k_norm[l] = lw.k_norm;
            args.k_ring[l] = lw.k_ring_sess[session_id];
            args.v_ring[l] = lw.v_ring_sess[session_id];
            args.k_sink[l] = lw.k_sink_sess[session_id];
            args.v_sink[l] = lw.v_sink_sess[session_id];
        }
        ds16_k_norm_rope_store_all_layers_kernel<<<dim3(nr, cfg.num_kv_heads, cfg.num_layers), 64, 0, stream>>>(
            st->d_k_ctx_all, args, d_n_acc, d_pos0, host_start_pos,
            nr, cfg.num_kv_heads, cfg.rms_norm_eps, st->ring_slots, cfg.sink_pins, st->rope);
        return cudaGetLastError() == cudaSuccess;
    }

    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        DS16LayerWeights& lw = st->layers[l];
        if (!ds16_linear_forward(st->d_kv_scratch, lw.kv_proj, st->d_h_ctx, nr, stream, false)) return false;
        ds16_split_kv_kernel<<<dim3(nr, ((2u * kv_dim) + 255u) >> 8), 256, 0, stream>>>(
            st->d_kv_scratch, st->d_k_ctx, st->d_v_ctx, kv_dim);
        if (cudaGetLastError() != cudaSuccess) return false;

        ds16_qk_norm_rope_d128_kernel<<<dim3(nr, cfg.num_kv_heads), 64, 0, stream>>>(
            nullptr, st->d_k_ctx, nullptr, lw.k_norm,
            0u, cfg.num_kv_heads, cfg.rms_norm_eps,
            nullptr, host_start_pos, st->rope);
        if (cudaGetLastError() != cudaSuccess) return false;

        ds16_store_ring_kv_kernel<<<dim3(nr, (kv_dim + 255u) >> 8), 256, 0, stream>>>(
            st->d_k_ctx, st->d_v_ctx,
            lw.k_ring_sess[session_id], lw.v_ring_sess[session_id],
            lw.k_sink_sess[session_id], lw.v_sink_sess[session_id],
            cfg.sink_pins, host_start_pos, st->ring_slots, kv_dim);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

bool dspark16_commit_taps_session(
    DSpark16Model* st,
    uint32_t session_id,
    const __nv_bfloat16* d_taps,
    const __nv_bfloat16* d_hc4,
    const int32_t* d_tokens,
    uint32_t rows,
    int64_t start_pos,
    cudaStream_t stream)
{
    if (!st || !d_taps || session_id >= st->cfg.max_sessions) return false;
    if (rows == 0u) return true;

    const DSpark16Config& cfg = st->cfg;
    const uint32_t E      = cfg.hidden_size;
    const uint32_t tap_k  = cfg.num_taps() * E;
    const uint32_t hc4_k  = DSPARK16_HC_STREAMS * E;

    if (d_tokens != nullptr) {
        /* Avoid WAW data race in ds16_store_tok_ring_kernel when rows > ring_slots (e.g. 512K..1M prefill):
         * only the final min(rows, ring_slots) tokens survive in the power-of-2 ring buffer. */
        const uint32_t tok_skip = (rows > st->ring_slots) ? (rows - st->ring_slots) : 0u;
        const uint32_t tok_n    = rows - tok_skip;
        ds16_store_tok_ring_kernel<<<(tok_n + 255u) >> 8, 256, 0, stream>>>(
            st->d_tok_ring_sess[session_id], d_tokens + tok_skip,
            tok_n, start_pos + (int64_t)tok_skip, st->ring_slots);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    /* For long prefills (rows > ring_slots), preserve sink_pins [0..sink_pins) AND the final ring_slots
     * window while skipping intermediate rows that would be overwritten in k_ring/v_ring. */
    const uint32_t tail_skip = (rows > st->ring_slots) ? (rows - st->ring_slots) : 0u;
    uint32_t sink_rows = 0u;
    if (cfg.sink_pins > 0u && start_pos >= 0 && start_pos < (int64_t)cfg.sink_pins) {
        const int64_t rem_sink = (int64_t)cfg.sink_pins - start_pos;
        sink_rows = (uint32_t)std::min<int64_t>((int64_t)tail_skip, rem_sink);
    }
    auto commit_range = [&](uint32_t r_begin, uint32_t r_end) -> bool {
        for (uint32_t off = r_begin; off < r_end; off += kCtxChunkMax) {
            const uint32_t nr = std::min(r_end - off, kCtxChunkMax);
            const __nv_bfloat16* tap_ptr = d_taps + (uint64_t)off * tap_k;
            const __nv_bfloat16* hc4_ptr = (d_hc4 != nullptr) ? (d_hc4 + (uint64_t)off * hc4_k) : nullptr;
            if (!ds16_enqueue_commit_chunk_fused(
                    st, session_id, tap_ptr, hc4_ptr, nr, start_pos + (int64_t)off, nullptr, nullptr, stream)) {
                return false;
            }
        }
        return true;
    };
    if (sink_rows > 0u) {
        if (!commit_range(0u, sink_rows)) return false;
    }
    if (!commit_range(tail_skip, rows)) return false;

    st->committed_len_sess[session_id] = start_pos + (int64_t)rows;
    if (session_id == 0u) st->committed_len = st->committed_len_sess[0];
    return true;
}

bool dspark16_commit_taps(
    DSpark16Model* st,
    const __nv_bfloat16* d_taps,
    const __nv_bfloat16* d_hc4,
    const int32_t* d_tokens,
    uint32_t rows,
    int64_t start_pos,
    cudaStream_t stream)
{
    return dspark16_commit_taps_session(st, 0u, d_taps, d_hc4, d_tokens, rows, start_pos, stream);
}

bool dspark16_step_graph(DSpark16Model* st, cudaStream_t stream) {
    if (!st) return false;
    if (!st->use_cuda_graph) {
        return enqueue_dspark16_draft_pass(st, stream);
    }
    if (!st->graph_captured) {
        cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) {
            fprintf(stderr, "dspark16_step_graph: BeginCapture failed: %s\n", cudaGetErrorString(err));
            return false;
        }
        const bool ok = enqueue_dspark16_draft_pass(st, stream);
        const cudaError_t end_err = cudaStreamEndCapture(stream, &st->draft_graph);
        if (!ok || end_err != cudaSuccess || !st->draft_graph) {
            fprintf(stderr, "dspark16_step_graph: capture failed ok=%d end_err=%s\n",
                    (int)ok, cudaGetErrorString(end_err));
            if (st->draft_graph) {
                cudaGraphDestroy(st->draft_graph);
                st->draft_graph = nullptr;
            }
            return false;
        }
        err = cudaGraphInstantiate(&st->draft_graph_exec, st->draft_graph, nullptr, nullptr, 0);
        if (err != cudaSuccess) {
            fprintf(stderr, "dspark16_step_graph: GraphInstantiate failed: %s\n", cudaGetErrorString(err));
            cudaGraphDestroy(st->draft_graph);
            st->draft_graph = nullptr;
            return false;
        }
        st->graph_captured = true;
    }
    const cudaError_t lerr = cudaGraphLaunch(st->draft_graph_exec, stream);
    if (lerr != cudaSuccess) {
        fprintf(stderr, "dspark16_step_graph: GraphLaunch failed: %s\n", cudaGetErrorString(lerr));
        return false;
    }
    return true;
}

bool dspark16_draft_block(
    DSpark16Model* st,
    int32_t anchor_token,
    int64_t prefix_len,
    cudaStream_t stream)
{
    if (!st) return false;
    ds16_set_params_kernel<<<1, 32, 0, stream>>>(
        st->d_params, anchor_token, st->cfg.mask_token_id, st->cfg.block_size, prefix_len,
        (st->cfg.has_engram && st->cfg.engram_enabled) ? 1u : 0u);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "dspark16_draft_block: set_params failed: %s\n", cudaGetErrorString(err));
        return false;
    }
    return dspark16_step_graph(st, stream);
}

const int32_t* dspark16_draft_tokens_dev(const DSpark16Model* st) {
    return st ? st->d_params->draft_tokens : nullptr;
}

const DSpark16DeviceParams* dspark16_params_dev(const DSpark16Model* st) {
    return st ? st->d_params : nullptr;
}

const uint32_t* dspark16_recommended_kd_dev(const DSpark16Model* st) {
    return st ? &st->d_params->recommended_kd : nullptr;
}

bool dspark16_copy_drafts_to_host(
    DSpark16Model* st,
    int32_t* h_draft_tokens,
    float* h_slot_probs,
    uint32_t count,
    cudaStream_t stream)
{
    if (!st) return false;
    const uint32_t n = std::min(count, st->cfg.num_draft());
    if (h_draft_tokens && n > 0u) {
        if (cudaMemcpyAsync(h_draft_tokens, st->d_params->draft_tokens,
                            (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
    }
    if (h_slot_probs && n > 0u) {
        if (cudaMemcpyAsync(h_slot_probs, st->d_params->slot_prob,
                            (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool dspark16_read_params_pinned(DSpark16Model* st, DSpark16DeviceParams* h_out, cudaStream_t stream) {
    if (!st || !h_out) return false;
    if (st->h_params_pinned != nullptr) {
        cudaError_t err = cudaMemcpyAsync(st->h_params_pinned, st->d_params, sizeof(DSpark16DeviceParams),
                                          cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "dspark16_read_params_pinned: memcpy failed: %s\n", cudaGetErrorString(err));
            return false;
        }
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "dspark16_read_params_pinned: sync failed: %s\n", cudaGetErrorString(err));
            return false;
        }
        memcpy(h_out, st->h_params_pinned, sizeof(DSpark16DeviceParams));
        return true;
    }
    cudaError_t err = cudaMemcpyAsync(h_out, st->d_params, sizeof(DSpark16DeviceParams),
                                      cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return false;
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool dspark16_read_params(DSpark16Model* st, DSpark16DeviceParams* h_out, cudaStream_t stream) {
    return dspark16_read_params_pinned(st, h_out, stream);
}

uint32_t dspark16_read_recommended_kd(DSpark16Model* st, cudaStream_t stream) {
    if (!st) return 1u;
    uint32_t* dst = st->h_params_pinned ? &st->h_params_pinned->recommended_kd : nullptr;
    uint32_t stack_val = 1u;
    uint32_t* target = dst ? dst : &stack_val;
    if (cudaMemcpyAsync(target, &st->d_params->recommended_kd, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return st->cfg.num_draft();
    }
    return *target;
}

bool dspark16_launch_draft_only(DSpark16Model* st, cudaStream_t stream) {
    return dspark16_step_graph(st, stream);
}

bool dspark16_overlap_ready(const DSpark16Model* st) {
    if (!st) return false;
    return !st->use_cuda_graph || st->graph_captured;
}

bool dspark16_commit_taps_and_draft_block(
    DSpark16Model* st,
    const __nv_bfloat16* d_taps,
    const __nv_bfloat16* d_hc4,
    const int32_t* d_tokens,
    uint32_t rows,
    int64_t start_pos,
    int32_t next_anchor,
    cudaStream_t stream)
{
    if (!st) return false;
    if (rows > 0u) {
        if (!dspark16_commit_taps(st, d_taps, d_hc4, d_tokens, rows, start_pos, stream)) return false;
    }
    return dspark16_draft_block(st, next_anchor, start_pos + (int64_t)rows, stream);
}

bool dspark16_commit_taps_from_dev_and_draft(
    DSpark16Model* st,
    const __nv_bfloat16* d_taps,
    const __nv_bfloat16* d_hc4,
    const int32_t* d_vtoks,
    const int32_t* d_ver_argmax,
    const uint32_t* d_n_acc,
    const uint32_t* d_pos0,
    uint32_t max_rows,
    bool launch_draft,
    cudaStream_t stream)
{
    if (!st || !d_taps || !d_n_acc || !d_pos0 || max_rows == 0u || max_rows > kCtxChunkMax) {
        return false;
    }
    if (launch_draft && !d_ver_argmax) return false;

    const bool hc4_active = st->cfg.hc4_enabled && st->cfg.has_fc_hc4 &&
                            (d_hc4 != nullptr) && (st->fc_hc4.data != nullptr);
    const bool engram_active = st->cfg.has_engram && st->cfg.engram_enabled;
    /* Bucket max_rows to {8, 16, 24} for compact graph cache reuse if caller varies kd slightly,
     * wait: keep exact max_rows so d_taps is NEVER read past caller's verified [max_rows] rows! */
    auto enqueue_body = [&](cudaStream_t s) -> bool {
        if (d_vtoks != nullptr) {
            ds16_store_tok_ring_dev_kernel<<<1, 32, 0, s>>>(
                st->d_tok_ring, d_vtoks, d_n_acc, d_pos0, max_rows, st->ring_slots);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (!ds16_enqueue_commit_chunk_fused(
                st, 0u, d_taps, hc4_active ? d_hc4 : nullptr,
                max_rows, 0LL, d_n_acc, d_pos0, s)) {
            return false;
        }
        if (launch_draft) {
            ds16_set_params_from_dev_kernel<<<1, 32, 0, s>>>(
                st->d_params, d_ver_argmax, d_n_acc, d_pos0,
                max_rows, st->cfg.mask_token_id, st->cfg.block_size,
                engram_active ? 1u : 0u);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (!enqueue_dspark16_draft_pass(st, s)) return false;
        }
        return true;
    };

    if (!st->use_cuda_graph) {
        return enqueue_body(stream);
    }

    /* Look up cached single CUDA Graph combining commit_taps + set_params + draft_block! */
    for (uint32_t i = 0u; i < DSpark16Model::kMaxCommitDraftGraphs; ++i) {
        const auto& e = st->commit_draft_cache[i];
        if (e.exec != nullptr &&
            e.d_taps == d_taps && e.d_hc4 == (hc4_active ? d_hc4 : nullptr) &&
            e.d_vtoks == d_vtoks && e.d_ver_argmax == (launch_draft ? d_ver_argmax : nullptr) &&
            e.d_n_acc == d_n_acc && e.d_pos0 == d_pos0 &&
            e.max_rows == max_rows && e.launch_draft == launch_draft &&
            e.hc4_active == hc4_active && e.engram_active == engram_active) {
            return cudaGraphLaunch(e.exec, stream) == cudaSuccess;
        }
    }

    /* Capture new fused commit(+draft) CUDA Graph into cache slot */
    uint32_t slot = st->commit_draft_next_evict % DSpark16Model::kMaxCommitDraftGraphs;
    for (uint32_t i = 0u; i < DSpark16Model::kMaxCommitDraftGraphs; ++i) {
        if (st->commit_draft_cache[i].exec == nullptr) { slot = i; break; }
    }
    auto& ent = st->commit_draft_cache[slot];
    if (ent.exec)  { cudaGraphExecDestroy(ent.exec);  ent.exec  = nullptr; }
    if (ent.graph) { cudaGraphDestroy(ent.graph);     ent.graph = nullptr; }

    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        return enqueue_body(stream);
    }
    const bool ok = enqueue_body(stream);
    const cudaError_t end_err = cudaStreamEndCapture(stream, &ent.graph);
    if (!ok || end_err != cudaSuccess || !ent.graph) {
        if (ent.graph) { cudaGraphDestroy(ent.graph); ent.graph = nullptr; }
        (void)cudaGetLastError();
        return enqueue_body(stream);
    }
    if (cudaGraphInstantiate(&ent.exec, ent.graph, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGraphDestroy(ent.graph);
        ent.graph = nullptr;
        (void)cudaGetLastError();
        return enqueue_body(stream);
    }
    ent.d_taps       = d_taps;
    ent.d_hc4        = hc4_active ? d_hc4 : nullptr;
    ent.d_vtoks      = d_vtoks;
    ent.d_ver_argmax = launch_draft ? d_ver_argmax : nullptr;
    ent.d_n_acc      = d_n_acc;
    ent.d_pos0       = d_pos0;
    ent.max_rows     = max_rows;
    ent.launch_draft = launch_draft;
    ent.hc4_active   = hc4_active;
    ent.engram_active = engram_active;
    st->commit_draft_next_evict = (slot + 1u) % DSpark16Model::kMaxCommitDraftGraphs;
    return cudaGraphLaunch(ent.exec, stream) == cudaSuccess;
}

bool dspark16_copy_pred_h_to_host(DSpark16Model* st, __nv_bfloat16* h_out, cudaStream_t stream) {
    if (!st || !h_out) return false;
    const size_t bytes = (size_t)st->cfg.num_draft() * st->cfg.hidden_size * sizeof(__nv_bfloat16);
    if (cudaMemcpyAsync(h_out, st->d_norm + (uint64_t)st->cfg.hidden_size, bytes,
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool dspark16_copy_unary_topk_to_host(
    DSpark16Model* st,
    int32_t* h_sub_ids,
    float* h_logits,
    cudaStream_t stream)
{
    if (!st) return false;
    const size_t n = (size_t)st->cfg.num_draft() * st->cfg.selector_top_k;
    if (h_sub_ids) {
        if (cudaMemcpyAsync(h_sub_ids, st->d_cand_ids, n * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    }
    if (h_logits) {
        if (cudaMemcpyAsync(h_logits, st->d_unary_log, n * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool dspark16_enable_batch(DSpark16Model* st, uint32_t max_sessions, cudaStream_t stream) {
    if (!st || max_sessions == 0u || max_sessions > DSPARK16_MAX_BATCH) return false;
    if (st->batch_ready && st->cfg.max_sessions >= max_sessions) return true;

    const DSpark16Config& cfg = st->cfg;
    const uint32_t E      = cfg.hidden_size;
    const uint32_t I      = cfg.intermediate_size;
    const uint32_t q_dim  = cfg.q_dim();
    const uint32_t kv_dim = cfg.kv_dim();
    const uint32_t cpo    = cfg.conv_proj_out();
    const uint32_t top_k  = cfg.selector_top_k;

    /* Allocate additional per-session KV, sink, and token rings (session 0 reuses primary buffers!) */
    for (uint32_t s = st->cfg.max_sessions; s < max_sessions; ++s) {
        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            DS16LayerWeights& lw = st->layers[l];
            lw.k_ring_sess[s] = (__nv_bfloat16*)st->alloc.alloc((size_t)st->ring_slots * kv_dim * sizeof(__nv_bfloat16));
            lw.v_ring_sess[s] = (__nv_bfloat16*)st->alloc.alloc((size_t)st->ring_slots * kv_dim * sizeof(__nv_bfloat16));
            if (!lw.k_ring_sess[s] || !lw.v_ring_sess[s]) return false;
            if (cfg.sink_pins > 0u) {
                lw.k_sink_sess[s] = (__nv_bfloat16*)st->alloc.alloc((size_t)cfg.sink_pins * kv_dim * sizeof(__nv_bfloat16));
                lw.v_sink_sess[s] = (__nv_bfloat16*)st->alloc.alloc((size_t)cfg.sink_pins * kv_dim * sizeof(__nv_bfloat16));
                if (!lw.k_sink_sess[s] || !lw.v_sink_sess[s]) return false;
            }
        }
        st->d_tok_ring_sess[s] = (int32_t*)st->alloc.alloc((size_t)st->ring_slots * sizeof(int32_t));
        if (!st->d_tok_ring_sess[s]) return false;
    }
    st->cfg.max_sessions = std::max(st->cfg.max_sessions, max_sessions);

    /* Upload device pointer tables for per-session KV / sink / token rings */
    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        DS16LayerWeights& lw = st->layers[l];
        if (!lw.d_k_ring_ptrs) lw.d_k_ring_ptrs = (__nv_bfloat16**)st->alloc.alloc(DSPARK16_MAX_BATCH * sizeof(__nv_bfloat16*));
        if (!lw.d_v_ring_ptrs) lw.d_v_ring_ptrs = (__nv_bfloat16**)st->alloc.alloc(DSPARK16_MAX_BATCH * sizeof(__nv_bfloat16*));
        if (!lw.d_k_ring_ptrs || !lw.d_v_ring_ptrs) return false;
        if (cudaMemcpyAsync(lw.d_k_ring_ptrs, lw.k_ring_sess, DSPARK16_MAX_BATCH * sizeof(__nv_bfloat16*),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(lw.d_v_ring_ptrs, lw.v_ring_sess, DSPARK16_MAX_BATCH * sizeof(__nv_bfloat16*),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return false;
        }
        if (cfg.sink_pins > 0u) {
            if (!lw.d_k_sink_ptrs) lw.d_k_sink_ptrs = (__nv_bfloat16**)st->alloc.alloc(DSPARK16_MAX_BATCH * sizeof(__nv_bfloat16*));
            if (!lw.d_v_sink_ptrs) lw.d_v_sink_ptrs = (__nv_bfloat16**)st->alloc.alloc(DSPARK16_MAX_BATCH * sizeof(__nv_bfloat16*));
            if (!lw.d_k_sink_ptrs || !lw.d_v_sink_ptrs) return false;
            if (cudaMemcpyAsync(lw.d_k_sink_ptrs, lw.k_sink_sess, DSPARK16_MAX_BATCH * sizeof(__nv_bfloat16*),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(lw.d_v_sink_ptrs, lw.v_sink_sess, DSPARK16_MAX_BATCH * sizeof(__nv_bfloat16*),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return false;
            }
        }
    }
    if (!st->d_tok_ring_ptrs) {
        st->d_tok_ring_ptrs = (int32_t**)st->alloc.alloc(DSPARK16_MAX_BATCH * sizeof(int32_t*));
        if (!st->d_tok_ring_ptrs) return false;
    }
    if (cudaMemcpyAsync(st->d_tok_ring_ptrs, st->d_tok_ring_sess, DSPARK16_MAX_BATCH * sizeof(int32_t*),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }

    /* Allocate batched activation scratch sized for max_sessions * cfg.block_size */
    const uint32_t max_rows  = st->cfg.max_sessions * cfg.block_size;
    const uint32_t max_slots = st->cfg.max_sessions * cfg.num_draft();
    if (!st->d_batch_params) {
        st->d_batch_params = (DSpark16BatchParams*)st->alloc.alloc(sizeof(DSpark16BatchParams));
        if (!st->d_batch_params) return false;
        cudaMemsetAsync(st->d_batch_params, 0, sizeof(DSpark16BatchParams), stream);
    }
    if (max_rows > st->batch_max_rows) {
        st->d_b_h          = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * E * sizeof(__nv_bfloat16));
        st->d_b_norm       = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * E * sizeof(__nv_bfloat16));
        st->d_b_conv_delta = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * cpo * sizeof(__nv_bfloat16));
        st->d_b_conv_out   = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * E * sizeof(__nv_bfloat16));
        st->d_b_qkv_tmp    = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * (q_dim + 2u * kv_dim) * sizeof(__nv_bfloat16));
        st->d_b_q          = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * q_dim * sizeof(__nv_bfloat16));
        st->d_b_k_blk      = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * kv_dim * sizeof(__nv_bfloat16));
        st->d_b_v_blk      = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * kv_dim * sizeof(__nv_bfloat16));
        st->d_b_attn_out   = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * q_dim * sizeof(__nv_bfloat16));
        st->d_b_o_out      = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * E * sizeof(__nv_bfloat16));
        st->d_b_mlp_gu_tmp = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * 2u * I * sizeof(__nv_bfloat16));
        st->d_b_mlp_mid    = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * I * sizeof(__nv_bfloat16));
        st->d_b_mlp_down   = (__nv_bfloat16*)st->alloc.alloc((size_t)max_rows * E * sizeof(__nv_bfloat16));
        st->d_b_pred_h     = (__nv_bfloat16*)st->alloc.alloc((size_t)max_slots * E * sizeof(__nv_bfloat16));
        st->d_b_h_sel      = (__nv_bfloat16*)st->alloc.alloc((size_t)max_slots * cfg.selector_rank * sizeof(__nv_bfloat16));
        st->d_b_stage_vals = (float*)st->alloc.alloc((size_t)max_slots * st->lm_head_stage_ctas * top_k * sizeof(float));
        st->d_b_stage_ids  = (int32_t*)st->alloc.alloc((size_t)max_slots * st->lm_head_stage_ctas * top_k * sizeof(int32_t));
        st->d_b_cand_ids   = (int32_t*)st->alloc.alloc((size_t)max_slots * top_k * sizeof(int32_t));
        st->d_b_unary_log  = (float*)st->alloc.alloc((size_t)max_slots * top_k * sizeof(float));
        if (cfg.has_engram) {
            st->d_b_engram_q34 = (float*)st->alloc.alloc((size_t)max_slots * cfg.engram_gate_dim * sizeof(float));
            st->d_b_engram_q56 = (float*)st->alloc.alloc((size_t)max_slots * cfg.engram_gate_dim * sizeof(float));
        }
        if (cfg.head_dim == 128u && cfg.num_attention_heads == cfg.num_kv_heads * 8u &&
            st->attn_split_slots < kDs16AttnFastSlotsMax) {
            st->attn_split_slots = kDs16AttnFastSlotsMax;
            st->d_attn_split_o   = (float*)st->alloc.alloc((size_t)st->attn_split_slots * 64u * 128u * sizeof(float));
            st->d_attn_split_ml  = (float*)st->alloc.alloc((size_t)st->attn_split_slots * 64u * 2u * sizeof(float));
            st->d_attn_split_cnt = (uint32_t*)st->alloc.alloc((size_t)st->attn_split_slots * sizeof(uint32_t));
            if (st->d_attn_split_cnt) {
                cudaMemsetAsync(st->d_attn_split_cnt, 0, (size_t)st->attn_split_slots * sizeof(uint32_t), stream);
            }
        }
        if (!st->d_b_h || !st->d_b_norm || !st->d_b_pred_h || !st->d_b_stage_vals || !st->d_b_unary_log) {
            return false;
        }
        st->batch_max_rows  = max_rows;
        st->batch_max_slots = max_slots;
        if (st->batch_graph_exec) { cudaGraphExecDestroy(st->batch_graph_exec); st->batch_graph_exec = nullptr; }
        if (st->batch_graph)      { cudaGraphDestroy(st->batch_graph);          st->batch_graph      = nullptr; }
        st->batch_graph_B   = 0u;
        st->batch_graph_blk = 0u;
    }

    for (uint32_t s = 1u; s < st->cfg.max_sessions; ++s) {
        dspark16_reset_session(st, s, stream);
    }
    st->batch_ready = true;
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool dspark16_draft_batch(
    DSpark16Model* st,
    uint32_t B,
    const uint32_t* h_session_ids,
    const int32_t* h_anchor_tokens,
    const int64_t* h_prefix_lens,
    uint32_t batch_block_size,
    cudaStream_t stream)
{
    if (!st || !st->batch_ready || B == 0u || B > st->cfg.max_sessions || !h_anchor_tokens || !h_prefix_lens) {
        return false;
    }
    const uint32_t blk = (batch_block_size == 0u) ? st->cfg.block_size : batch_block_size;
    if (blk < 2u || blk > st->cfg.block_size) return false;

    DSpark16BatchParams hp{};
    hp.B             = B;
    hp.block_size    = blk;
    hp.engram_active = (st->cfg.has_engram && st->cfg.engram_enabled) ? 1u : 0u;
    for (uint32_t s = 0u; s < B; ++s) {
        const uint32_t sid = h_session_ids ? h_session_ids[s] : s;
        if (sid >= st->cfg.max_sessions) return false;
        hp.session_ids[s] = sid;
        hp.prefix_len[s]  = h_prefix_lens[s];
        hp.block_ids[s * blk + 0u] = h_anchor_tokens[s];
        for (uint32_t j = 1u; j < blk; ++j) {
            hp.block_ids[s * blk + j] = st->cfg.mask_token_id;
        }
    }
    if (cudaMemcpyAsync(st->d_batch_params, &hp, sizeof(DSpark16BatchParams),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }

    if (!st->use_cuda_graph) {
        return enqueue_dspark16_batch_draft_pass(st, B, blk, stream);
    }

    if (st->batch_graph_exec == nullptr || st->batch_graph_B != B || st->batch_graph_blk != blk) {
        if (st->batch_graph_exec) { cudaGraphExecDestroy(st->batch_graph_exec); st->batch_graph_exec = nullptr; }
        if (st->batch_graph)      { cudaGraphDestroy(st->batch_graph);          st->batch_graph      = nullptr; }
        st->batch_graph_B   = 0u;
        st->batch_graph_blk = 0u;

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
        const bool ok = enqueue_dspark16_batch_draft_pass(st, B, blk, stream);
        const cudaError_t end_err = cudaStreamEndCapture(stream, &st->batch_graph);
        if (!ok || end_err != cudaSuccess || !st->batch_graph) {
            if (st->batch_graph) { cudaGraphDestroy(st->batch_graph); st->batch_graph = nullptr; }
            return false;
        }
        if (cudaGraphInstantiate(&st->batch_graph_exec, st->batch_graph, nullptr, nullptr, 0) != cudaSuccess) {
            cudaGraphDestroy(st->batch_graph);
            st->batch_graph = nullptr;
            return false;
        }
        st->batch_graph_B   = B;
        st->batch_graph_blk = blk;
    }
    return cudaGraphLaunch(st->batch_graph_exec, stream) == cudaSuccess;
}

bool dspark16_read_batch_params(DSpark16Model* st, DSpark16BatchParams* h_out, cudaStream_t stream) {
    if (!st || !st->batch_ready || !st->d_batch_params || !h_out) return false;
    if (cudaMemcpyAsync(h_out, st->d_batch_params, sizeof(DSpark16BatchParams),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

const DSpark16BatchParams* dspark16_batch_params_dev(const DSpark16Model* st) {
    return (st && st->batch_ready) ? st->d_batch_params : nullptr;
}

} /* namespace qwen4 */
