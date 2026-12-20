/*
 * DSpark Block-8 RNN Speculative Drafter for thinkingmachines/Inkling-2-Mini
 * on NVIDIA DGX Spark (GB10, sm_121a, CUDA 13.5).
 *
 * Exact verified architecture (`mtp.safetensors` + `config.json`):
 *   - DFlare 4-tap softmax fusion (`fuse_weight [4, 4]`) + plain-w RMSNorm (eps=1e-6)
 *   - 3-layer Block-8 bidirectional draft transformer:
 *       H=2304, I=9216, Hq=24, Hkv=8, D=128, NeoX RoPE (theta=1e6), SwiGLU
 *       Local sliding ring W=1024 on layers {0, 2}; full context KV on layer 1
 *       Bidirectional block attention over context + all 8 block tokens (no causal mask)
 *   - 1-gate Markov RNN head (`markov_rank=256`, `rnn_hidden`) with exact FP32 load-time
 *     folded unembed (`F = U @ hidden_out.weight`, `d = U @ hidden_out.bias`)
 *   - Supports exact BF16, on-load FP8_ROW (SM121 BF16-TC), and on-load NVFP4 (SM121 BF16-TC)
 *   - Full CUDA Graph capture for 7-token greedy `draft_block()` cycles
 */

#include "dspark.h"
#include "core/sm121_primitives.cuh"
#include "core/vmm_slab.h"

#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <algorithm>
#include <atomic>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling2 {
namespace {

using namespace sparkles::sm121;

static constexpr uint32_t kCtxChunkRows      = 256u;
static constexpr uint32_t kFoldChunkRows     = 8192u;
static constexpr uint32_t kArgmaxCtas        = 384u; /* 8 waves on 48-SM GB10 */
static constexpr uint32_t kTopKCtas          = 192u; /* 4 waves on 48-SM GB10 for B=1 Top-20 sampled draft */
static constexpr uint32_t kTopKCtasBatch     = 96u;  /* 2 waves (2 CTAs/SM @ 37 KiB SMEM) for batched B>=2 Top-20 */
static constexpr uint32_t kAttnSplitsLocal   = 8u;   /* Local W=1024 layers: 8 kv_heads x 8 splits = 64 CTAs */
static constexpr uint32_t kAttnSplitsFullB1  = 48u;  /* Full-ctx layer (B=1): 8 kv_heads x 48 splits = 384 CTAs (8 waves of 48 SMs!) */
static constexpr uint32_t kAttnSplitsMax     = 48u;
static constexpr uint32_t kMaxHidden         = 2304u;
static constexpr uint32_t kMaxMarkovRank     = 256u;
static constexpr float    kAttnLog2eInvSqrtD = 0.12751737124034358f; /* log2(e) / sqrt(128) */
static constexpr float    kAttnLn2           = 0.6931471805599453f;  /* ln(2) */

static inline size_t dspark_vmm_chunk_for_bytes(size_t bytes) {
    /* Pick 2 MiB chunk size matching GB10 hardware VMM granularity so sparse
     * per-slot range mapping commits only ~2 MiB per slab for short prompts.
     * Slabs < 4 MiB pass 4 MiB so VmmSlab transparently falls back to cudaMalloc
     * (zero 2 MiB rounding waste on tiny scale slabs at small max_ctx). */
    if (bytes >= (4ULL << 20))   return (2ULL << 20);
    return (4ULL << 20);
}

static const DSparkLeviathanEnvConfig& dspark_leviathan_env_cached() {
    static std::once_flag once;
    static DSparkLeviathanEnvConfig cfg{};
    std::call_once(once, []() {
        if (const char* ev = getenv("SPARKLES_DSPARK_LEVIATHAN_SHAPE")) {
            cfg.enabled = (atoi(ev) != 0);
        }
        if (const char* ev = getenv("SPARKLES_DSPARK_DRAFT_TAU")) {
            const float v = (float)atof(ev);
            if (isfinite(v) && v > 0.0f) {
                cfg.draft_tau = fminf(fmaxf(v, 0.05f), 4.0f);
            }
        }
        if (const char* ev = getenv("SPARKLES_DSPARK_SLOT_TAU_SLOPE")) {
            const float v = (float)atof(ev);
            if (isfinite(v)) {
                cfg.slot_tau_slope = fminf(fmaxf(v, -0.5f), 0.5f);
            }
        }
        if (const char* ev = getenv("SPARKLES_DSPARK_DRAFT_TOPK")) {
            const long v = strtol(ev, nullptr, 10);
            if (v > 0) {
                cfg.draft_topk = (v > (long)DSPARK_LEVIATHAN_MAX_K) ? DSPARK_LEVIATHAN_MAX_K : (uint32_t)v;
            }
        }
        if (const char* ev = getenv("SPARKLES_DSPARK_DRAFT_PRESENCE")) {
            cfg.apply_presence = (atoi(ev) != 0);
        }
    });
    return cfg;
}

static inline bool dspark_cfg_is_stochastic(const DSparkDraftSampleCfg& c) {
    return c.active != 0u && (c.target_temp > 0.0f) && isfinite(c.target_temp) && (c.target_top_k != 1u);
}

static inline DSparkDraftSampleCfg dspark_normalize_sample_cfg(const DSparkDraftSampleCfg& in) {
    const DSparkLeviathanEnvConfig& env = dspark_leviathan_env_cached();
    DSparkDraftSampleCfg out = in;
    if (!env.enabled || !dspark_cfg_is_stochastic(in)) {
        out.active = 0u;
        return out;
    }
    out.active = 1u;
    if (!(out.draft_tau > 0.0f) || !isfinite(out.draft_tau)) {
        out.draft_tau      = env.draft_tau;
        out.slot_tau_slope = env.slot_tau_slope;
        if (out.draft_topk == 0u) out.draft_topk = env.draft_topk;
        out.apply_presence = env.apply_presence ? 1u : 0u;
    } else {
        out.draft_tau = fminf(fmaxf(out.draft_tau, 0.05f), 4.0f);
        out.slot_tau_slope = isfinite(out.slot_tau_slope)
            ? fminf(fmaxf(out.slot_tau_slope, -0.5f), 0.5f) : 0.0f;
        if (out.draft_topk == 0u) out.draft_topk = env.draft_topk;
        if (!env.apply_presence) out.apply_presence = 0u;
    }
    if (out.draft_topk > DSPARK_LEVIATHAN_MAX_K) out.draft_topk = DSPARK_LEVIATHAN_MAX_K;
    return out;
}

static inline uint32_t dspark_full_attn_splits_for_batch(uint32_t B) {
    if (B <= 1u) return kAttnSplitsFullB1; /* 384 CTAs = 8 exact waves on 48-SM GB10 */
    if (B == 2u) return 24u;               /* 384 CTAs */
    if (B <= 4u) return 12u;               /* 288..384 CTAs */
    return kAttnSplitsLocal;               /* B>=5: >= 320 CTAs, B=32: 2048 CTAs */
}

__device__ __forceinline__ uint32_t dspark_eff_attn_splits(uint32_t total_keys, uint32_t max_splits) {
    /* For total_keys <= 4096, cap at 8 splits so B=1 and B=2..32 always use identical split counts
     * (100% bit-exact BF16 parity across B=1..32!). Above 4096, ramp up to max_splits=48
     * (384 CTAs = 8 exact waves on 48-SM GB10) for 208-230 GB/s long-context saturation! */
    const uint32_t want = (total_keys <= 4096u)
        ? min(8u, (total_keys + 63u) >> 6)
        : ((total_keys + 511u) >> 9);
    const uint32_t s = (want < 1u) ? 1u : want;
    return (s < max_splits) ? s : max_splits;
}
/* Pin ~21.4 MiB (NVFP4) / ~20.3 MiB (FP8) / ~20.0 MiB (BF16) contiguous prefix of F_draft in GB10's 24 MiB L2 */
static constexpr uint32_t kFdraftPinRowsNvfp4 = 151552u; /* 151552 * 148 B = 21.39 MiB (mult of 64) */
static constexpr uint32_t kFdraftPinRowsFp8   = 81920u;  /*  81920 * 260 B = 20.31 MiB (mult of 64) */
static constexpr uint32_t kFdraftPinRowsBf16  = 40960u;  /*  40960 * 512 B = 20.00 MiB (mult of 64) */

__device__ __forceinline__ uint32_t dspark_read_v_limit(const uint32_t* d_v_limit, uint32_t V) {
    if (!d_v_limit) return V;
    const uint32_t v = *d_v_limit;
    return (v == 0u || v >= V) ? V : v;
}

/* Deterministic rank comparison with original-token-ID tie-breaking.
 * Zero global memory reads on the common path (raw != best_v). */
__device__ __forceinline__ bool dspark_better_rank(
    float raw, uint32_t r, float best_v, int32_t best_r,
    const int32_t* __restrict__ d_rank_to_tok, uint32_t V)
{
    if (raw > best_v) return true;
    if (raw == best_v) {
        if (best_r >= (int32_t)V) return true;
        return __ldg(d_rank_to_tok + r) < __ldg(d_rank_to_tok + best_r);
    }
    return false;
}

__device__ __forceinline__ uint64_t dspark_l2_evict_last_policy() {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    return (uint64_t)pol;
}

__device__ __forceinline__ uint32_t dspark_ld_u32_hint(const void* ptr, uint64_t pol) {
    uint32_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = ld_nc_u32(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint16_t dspark_ld_u16_hint(const void* ptr, uint64_t pol) {
    uint16_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = ld_nc_u16(ptr);
#endif
    return v;
}

__device__ __forceinline__ float dspark_ld_f32_hint(const float* ptr, uint64_t pol) {
    float v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.f32 %0, [%1], %2;"
                 : "=f"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = __ldg(ptr);
#endif
    return v;
}

__device__ __forceinline__ void dspark_st_f32_cs(float* ptr, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
}

__device__ __forceinline__ void dspark_st_half_cs(__half* ptr, float v) {
    const __half h = __float2half_rn(v);
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(ptr), "h"(u) : "memory");
}

__device__ __forceinline__ void dspark_st_u32_cs(void* ptr, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ float dspark_ld_half_hint(const __half* ptr, uint64_t pol) {
    const uint16_t u = dspark_ld_u16_hint(ptr, pol);
    __half h;
    memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

/* ============================================================================
 * 1. Minimal Self-Contained JSON & Safetensors Parsing Helpers
 * ============================================================================ */

static bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::in | std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static size_t skip_ws(const std::string& s, size_t p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    return p;
}

static bool find_json_key_in_range(const std::string& s, size_t start, size_t end,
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
                size_t q = skip_ws(s, p + needle.size());
                if (q < end && s[q] == ':') {
                    val_pos = skip_ws(s, q + 1);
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

static bool find_matching_delim(const std::string& s, size_t open_pos, size_t& close_pos) {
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

static bool json_get_int(const std::string& s, size_t a, size_t b, const char* key, int64_t& out) {
    size_t vp = 0;
    if (!find_json_key_in_range(s, a, b, key, vp)) return false;
    if (vp >= b || s.compare(vp, 4, "null") == 0) return false;
    char* ep = nullptr;
    long long v = strtoll(s.c_str() + vp, &ep, 10);
    if (ep == s.c_str() + vp) return false;
    out = (int64_t)v;
    return true;
}

static bool json_get_double(const std::string& s, size_t a, size_t b, const char* key, double& out) {
    size_t vp = 0;
    if (!find_json_key_in_range(s, a, b, key, vp)) return false;
    if (vp >= b || s.compare(vp, 4, "null") == 0) return false;
    char* ep = nullptr;
    double v = strtod(s.c_str() + vp, &ep);
    if (ep == s.c_str() + vp) return false;
    out = v;
    return true;
}

static bool json_get_uint_array(const std::string& s, size_t a, size_t b,
                                const char* key, std::vector<uint32_t>& out) {
    size_t vp = 0;
    if (!find_json_key_in_range(s, a, b, key, vp)) return false;
    if (vp >= b || s[vp] != '[') return false;
    size_t close_p = 0;
    if (!find_matching_delim(s, vp, close_p) || close_p > b) return false;
    out.clear();
    size_t p = vp + 1;
    while (p < close_p) {
        p = skip_ws(s, p);
        if (p >= close_p) break;
        if (s[p] == ',') { ++p; continue; }
        char* ep = nullptr;
        unsigned long long v = strtoull(s.c_str() + p, &ep, 10);
        if (ep == s.c_str() + p) break;
        out.push_back((uint32_t)v);
        p = (size_t)(ep - s.c_str());
    }
    return !out.empty();
}

static bool parse_dspark_config(const std::string& config_path, DSparkConfig& cfg) {
    std::string txt;
    if (!read_text_file(config_path, txt)) return false;
    size_t root_open = txt.find('{');
    if (root_open == std::string::npos) return false;
    size_t root_close = 0;
    if (!find_matching_delim(txt, root_open, root_close)) return false;

    size_t mtp_vp = 0;
    if (find_json_key_in_range(txt, root_open, root_close + 1, "mtp_config", mtp_vp) &&
        mtp_vp < txt.size() && txt[mtp_vp] == '{') {
        size_t mc = 0;
        if (find_matching_delim(txt, mtp_vp, mc)) {
            int64_t iv = 0;
            double dv = 0.0;
            if (json_get_int(txt, mtp_vp, mc + 1, "hidden_size", iv)) cfg.hidden_size = (uint32_t)iv;
            if (json_get_int(txt, mtp_vp, mc + 1, "intermediate_size", iv)) cfg.intermediate_size = (uint32_t)iv;
            if (json_get_int(txt, mtp_vp, mc + 1, "num_hidden_layers", iv)) cfg.num_layers = (uint32_t)iv;
            if (json_get_int(txt, mtp_vp, mc + 1, "num_attention_heads", iv)) cfg.num_attention_heads = (uint32_t)iv;
            if (json_get_int(txt, mtp_vp, mc + 1, "num_key_value_heads", iv)) cfg.num_kv_heads = (uint32_t)iv;
            if (json_get_int(txt, mtp_vp, mc + 1, "head_dim", iv)) cfg.head_dim = (uint32_t)iv;
            if (json_get_int(txt, mtp_vp, mc + 1, "sliding_window_size", iv)) cfg.sliding_window_size = (uint32_t)iv;
            if (json_get_int(txt, mtp_vp, mc + 1, "block_size", iv)) cfg.block_size = (uint32_t)iv;
            if (json_get_int(txt, mtp_vp, mc + 1, "markov_rank", iv)) cfg.markov_rank = (uint32_t)iv;
            if (json_get_double(txt, mtp_vp, mc + 1, "rms_norm_eps", dv)) cfg.rms_norm_eps = (float)dv;
            if (json_get_double(txt, mtp_vp, mc + 1, "rope_theta", dv)) cfg.rope_theta = (float)dv;

            std::vector<uint32_t> local_ids;
            if (json_get_uint_array(txt, mtp_vp, mc + 1, "local_layer_ids", local_ids)) {
                for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; ++l) cfg.is_local_layer[l] = 0u;
                for (uint32_t lid : local_ids) {
                    if (lid < DSPARK_NUM_LAYERS) cfg.is_local_layer[lid] = 1u;
                }
            }
            std::vector<uint32_t> tap_ids;
            if (json_get_uint_array(txt, mtp_vp, mc + 1, "target_layer_ids", tap_ids) &&
                tap_ids.size() == DSPARK_NUM_TAPS) {
                for (uint32_t i = 0; i < DSPARK_NUM_TAPS; ++i) cfg.target_layer_ids[i] = tap_ids[i];
            }
        }
    }

    size_t txt_vp = 0;
    if (find_json_key_in_range(txt, root_open, root_close + 1, "text_config", txt_vp) &&
        txt_vp < txt.size() && txt[txt_vp] == '{') {
        size_t tc = 0;
        if (find_matching_delim(txt, txt_vp, tc)) {
            int64_t iv = 0;
            double dv = 0.0;
            if (json_get_int(txt, txt_vp, tc + 1, "vocab_size", iv)) cfg.vocab_size = (uint32_t)iv;
            if (json_get_int(txt, txt_vp, tc + 1, "unpadded_vocab_size", iv)) cfg.unpadded_vocab_size = (uint32_t)iv;
            if (json_get_double(txt, txt_vp, tc + 1, "final_logit_softcapping", dv)) cfg.final_logit_softcap = (float)dv;
        }
    }
    return true;
}

static bool parse_hex4(const std::string& s, size_t p, uint32_t& out) {
    if (p + 4u > s.size()) return false;
    uint32_t v = 0u;
    for (size_t i = 0u; i < 4u; ++i) {
        const char c = s[p + i];
        uint32_t d = 0u;
        if (c >= '0' && c <= '9')      d = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint32_t)(10 + (c - 'a'));
        else if (c >= 'A' && c <= 'F') d = (uint32_t)(10 + (c - 'A'));
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

static void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp < 0x80u) {
        out.push_back((char)cp);
    } else if (cp < 0x800u) {
        out.push_back((char)(0xC0u | (cp >> 6)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back((char)(0xE0u | (cp >> 12)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back((char)(0xF0u | (cp >> 18)));
        out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
}

static bool parse_json_string_token(const std::string& s, size_t& p, std::string& out) {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        const char c = s[p++];
        if (c == '"') return true;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (p >= s.size()) return false;
        const char esc = s[p++];
        switch (esc) {
            case '"':  out.push_back('"');  break;
            case '\\': out.push_back('\\'); break;
            case '/':  out.push_back('/');  break;
            case 'b':  out.push_back('\b'); break;
            case 'f':  out.push_back('\f'); break;
            case 'n':  out.push_back('\n'); break;
            case 'r':  out.push_back('\r'); break;
            case 't':  out.push_back('\t'); break;
            case 'u': {
                uint32_t u1 = 0u;
                if (!parse_hex4(s, p, u1)) return false;
                p += 4u;
                if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                    if (p + 6u <= s.size() && s[p] == '\\' && s[p + 1u] == 'u') {
                        uint32_t u2 = 0u;
                        if (parse_hex4(s, p + 2u, u2) && u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                            p += 6u;
                            const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                            append_utf8_cp(out, cp);
                            break;
                        }
                    }
                    return false;
                }
                append_utf8_cp(out, u1);
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

static void classify_bpe_token_utf8(
    const std::string& tok_utf8,
    bool& is_ascii,
    bool& is_g_dot,
    uint32_t& core_len)
{
    is_ascii = true;
    const size_t n = tok_utf8.size();
    for (size_t i = 0u; i < n; ) {
        const uint8_t b0 = (uint8_t)tok_utf8[i];
        if (b0 < 0x80u) {
            ++i;
        } else if (b0 == 0xC4u && i + 1u < n) {
            const uint8_t b1 = (uint8_t)tok_utf8[i + 1u];
            if (b1 == 0xA0u || b1 == 0x8Au || b1 == 0x89u) {
                /* Byte-level BPE markers: U+0120 'Ġ', U+010A 'Ċ', U+0109 'ĉ' */
                i += 2u;
            } else {
                is_ascii = false;
                break;
            }
        } else {
            is_ascii = false;
            break;
        }
    }
    is_g_dot = (n >= 2u && (uint8_t)tok_utf8[0] == 0xC4u && (uint8_t)tok_utf8[1] == 0xA0u);
    core_len = is_g_dot ? (uint32_t)(n - 2u) : (uint32_t)n;
}

/* Build deterministic load-time vocabulary bijection from <model_dir>/tokenizer.json:
 *   1. [0 .. num_special)              : special tokens [DSPARK_SPECIAL_TAIL_START .. V)
 *   2. [num_special .. ascii_limit)    : ASCII/Ġ/Ċ/ĉ tokens sorted by (core_len <= 3 ? 0 : 1, r_rel, orig_tok_id)
 *   3. [ascii_limit .. V)              : non-ASCII tokens in ascending original ID order
 * Gracefully falls back to identity permutation if tokenizer.json is absent or malformed. */
static void build_dspark_vocab_permutation(
    const std::string& tok_path,
    uint32_t V,
    uint32_t padded_V,
    std::vector<int32_t>& h_rank_to_tok,
    std::vector<uint32_t>& h_tok_to_rank,
    uint32_t& out_ascii_limit,
    bool& out_has_perm)
{
    const uint32_t table_sz = std::max<uint32_t>(V, padded_V);
    auto set_identity = [&]() {
        h_rank_to_tok.resize(V);
        h_tok_to_rank.assign(table_sz, V);
        for (uint32_t r = 0u; r < V; ++r) {
            h_rank_to_tok[r] = (int32_t)r;
            h_tok_to_rank[r] = r;
        }
        out_ascii_limit = V;
        out_has_perm = false;
    };

    if (V == 0u || V <= DSPARK_SPECIAL_TAIL_START) {
        set_identity();
        return;
    }

    std::string txt;
    if (!read_text_file(tok_path, txt)) {
        set_identity();
        return;
    }

    const size_t root_open = txt.find('{');
    if (root_open == std::string::npos) {
        set_identity();
        return;
    }

    size_t model_vp = 0u;
    if (!find_json_key_in_range(txt, root_open, txt.size(), "model", model_vp) ||
        model_vp >= txt.size() || txt[model_vp] != '{') {
        set_identity();
        return;
    }

    size_t vocab_vp = 0u;
    if (!find_json_key_in_range(txt, model_vp, txt.size(), "vocab", vocab_vp) ||
        vocab_vp >= txt.size() || txt[vocab_vp] != '{') {
        set_identity();
        return;
    }

    const uint32_t special_start = DSPARK_SPECIAL_TAIL_START;
    std::vector<uint8_t>  seen(special_start, 0u);
    std::vector<uint8_t>  is_ascii_v(special_start, 0u);
    std::vector<uint8_t>  is_g_dot_v(special_start, 0u);
    std::vector<uint32_t> core_len_v(special_start, 0u);
    uint32_t seen_count = 0u;

    std::string tok_utf8;
    tok_utf8.reserve(64u);
    size_t p = vocab_vp + 1u;
    bool closed_cleanly = false;
    while (p < txt.size()) {
        p = skip_ws(txt, p);
        if (p >= txt.size()) break;
        if (txt[p] == '}') {
            closed_cleanly = true;
            break;
        }
        if (txt[p] == ',') {
            ++p;
            continue;
        }
        if (txt[p] != '"' || !parse_json_string_token(txt, p, tok_utf8)) {
            set_identity();
            return;
        }
        p = skip_ws(txt, p);
        if (p >= txt.size() || txt[p] != ':') {
            set_identity();
            return;
        }
        p = skip_ws(txt, p + 1u);
        if (p >= txt.size()) {
            set_identity();
            return;
        }
        char* ep = nullptr;
        unsigned long long tid_ull = strtoull(txt.c_str() + p, &ep, 10);
        if (ep == txt.c_str() + p) {
            set_identity();
            return;
        }
        p = (size_t)(ep - txt.c_str());

        if (tid_ull < (unsigned long long)special_start) {
            const uint32_t tid = (uint32_t)tid_ull;
            if (!seen[tid]) {
                seen[tid] = 1u;
                ++seen_count;
            }
            bool is_ascii = false;
            bool is_g_dot = false;
            uint32_t clen = 0u;
            classify_bpe_token_utf8(tok_utf8, is_ascii, is_g_dot, clen);
            is_ascii_v[tid] = is_ascii ? 1u : 0u;
            is_g_dot_v[tid] = is_g_dot ? 1u : 0u;
            core_len_v[tid] = clen;
        }
    }

    if (!closed_cleanly || seen_count != special_start) {
        fprintf(stderr, "[dspark] tokenizer.json vocab incomplete (%u/%u), falling back to identity permutation\n",
                seen_count, special_start);
        set_identity();
        return;
    }

    std::vector<uint32_t> non_g_ascii;
    std::vector<uint32_t> g_ascii;
    std::vector<uint32_t> non_ascii;
    non_g_ascii.reserve(special_start / 2u);
    g_ascii.reserve(special_start / 4u);
    non_ascii.reserve(special_start / 2u);

    for (uint32_t tid = 0u; tid < special_start; ++tid) {
        if (is_ascii_v[tid]) {
            if (is_g_dot_v[tid]) g_ascii.push_back(tid);
            else                 non_g_ascii.push_back(tid);
        } else {
            non_ascii.push_back(tid);
        }
    }

    struct AsciiSortItem {
        uint8_t  bucket;
        double   r_rel;
        uint32_t tok_id;
    };
    std::vector<AsciiSortItem> ascii_items;
    ascii_items.reserve(non_g_ascii.size() + g_ascii.size());
    const double inv_non_g = non_g_ascii.empty() ? 0.0 : (1.0 / (double)non_g_ascii.size());
    const double inv_g     = g_ascii.empty()     ? 0.0 : (1.0 / (double)g_ascii.size());
    for (size_t i = 0u; i < non_g_ascii.size(); ++i) {
        const uint32_t tid = non_g_ascii[i];
        ascii_items.push_back({ (uint8_t)(core_len_v[tid] <= 3u ? 0u : 1u), (double)i * inv_non_g, tid });
    }
    for (size_t i = 0u; i < g_ascii.size(); ++i) {
        const uint32_t tid = g_ascii[i];
        ascii_items.push_back({ (uint8_t)(core_len_v[tid] <= 3u ? 0u : 1u), (double)i * inv_g, tid });
    }
    std::sort(ascii_items.begin(), ascii_items.end(),
              [](const AsciiSortItem& a, const AsciiSortItem& b) {
                  if (a.bucket != b.bucket) return a.bucket < b.bucket;
                  if (a.r_rel  != b.r_rel)  return a.r_rel  < b.r_rel;
                  return a.tok_id < b.tok_id;
              });

    h_rank_to_tok.clear();
    h_rank_to_tok.reserve(V);
    for (uint32_t tid = special_start; tid < V; ++tid) {
        h_rank_to_tok.push_back((int32_t)tid);
    }
    for (const AsciiSortItem& it : ascii_items) {
        h_rank_to_tok.push_back((int32_t)it.tok_id);
    }
    const uint32_t ascii_lim = (uint32_t)h_rank_to_tok.size();
    for (uint32_t tid : non_ascii) {
        h_rank_to_tok.push_back((int32_t)tid);
    }

    if (h_rank_to_tok.size() != V) {
        fprintf(stderr, "[dspark] vocab permutation size mismatch (%zu vs %u), falling back to identity\n",
                h_rank_to_tok.size(), V);
        set_identity();
        return;
    }

    h_tok_to_rank.assign(table_sz, V);
    for (uint32_t r = 0u; r < V; ++r) {
        const int32_t t = h_rank_to_tok[r];
        if (t < 0 || (uint32_t)t >= V || h_tok_to_rank[(uint32_t)t] != V) {
            fprintf(stderr, "[dspark] vocab permutation bijection check failed at r=%u t=%d, falling back to identity\n",
                    r, t);
            set_identity();
            return;
        }
        h_tok_to_rank[(uint32_t)t] = r;
    }
    for (uint32_t r = 0u; r < V; ++r) {
        if (h_tok_to_rank[(uint32_t)h_rank_to_tok[r]] != r) {
            fprintf(stderr, "[dspark] vocab permutation inverse check failed at r=%u, falling back to identity\n", r);
            set_identity();
            return;
        }
    }

    out_ascii_limit = ascii_lim;
    out_has_perm = true;
}

struct SafeTensorEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t data_begin = 0;
    uint64_t data_end   = 0;
    uint64_t nbytes() const { return data_end - data_begin; }
};

struct SafeTensorFile {
    int fd = -1;
    uint64_t data_base = 0;
    std::unordered_map<std::string, SafeTensorEntry> entries;

    static bool keep_page_cache_enabled() {
        static const bool keep = []() {
            const char* env = std::getenv("SPARKLES_INKLING2_KEEP_PAGE_CACHE");
            return env && env[0] == '1';
        }();
        return keep;
    }

    void evict_page_cache_range(uint64_t file_offset, uint64_t nbytes) const {
#if defined(POSIX_FADV_DONTNEED)
        if (keep_page_cache_enabled() || fd < 0 || nbytes < 65536ull) return;
        static const uint64_t kPageSize = []() -> uint64_t {
            long ps = ::sysconf(_SC_PAGESIZE);
            return (ps > 0) ? (uint64_t)ps : 4096ull;
        }();
        const uint64_t start = (file_offset + kPageSize - 1ull) & ~(kPageSize - 1ull);
        const uint64_t end   = (file_offset + nbytes) & ~(kPageSize - 1ull);
        if (end > start) {
            (void)::posix_fadvise(fd, (off_t)start, (off_t)(end - start), POSIX_FADV_DONTNEED);
        }
#else
        (void)file_offset;
        (void)nbytes;
#endif
    }

    void evict_page_cache() const {
#if defined(POSIX_FADV_DONTNEED)
        if (!keep_page_cache_enabled() && fd >= 0) {
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
#endif
    }

    void close_file() {
        if (fd >= 0) {
            evict_page_cache();
            ::close(fd);
            fd = -1;
        }
    }

    ~SafeTensorFile() {
        close_file();
    }

    bool open_file(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t hdr_len = 0;
        if (::pread(fd, &hdr_len, 8, 0) != 8) return false;
        if (hdr_len == 0 || hdr_len > (64ull << 20)) return false;
        std::string hdr(hdr_len, '\0');
        if (::pread(fd, &hdr[0], hdr_len, 8) != (ssize_t)hdr_len) return false;
        data_base = 8ull + hdr_len;

        size_t p = hdr.find('{');
        if (p == std::string::npos) return false;
        ++p;
        while (p < hdr.size()) {
            p = skip_ws(hdr, p);
            if (p >= hdr.size() || hdr[p] == '}') break;
            if (hdr[p] == ',') { ++p; continue; }
            if (hdr[p] != '"') break;
            size_t k_end = hdr.find('"', p + 1);
            if (k_end == std::string::npos) break;
            std::string key = hdr.substr(p + 1, k_end - p - 1);
            p = skip_ws(hdr, k_end + 1);
            if (p >= hdr.size() || hdr[p] != ':') break;
            p = skip_ws(hdr, p + 1);
            if (p >= hdr.size() || hdr[p] != '{') break;
            size_t obj_end = 0;
            if (!find_matching_delim(hdr, p, obj_end)) break;
            if (key != "__metadata__") {
                SafeTensorEntry e;
                size_t vp = 0;
                if (find_json_key_in_range(hdr, p, obj_end + 1, "dtype", vp) && hdr[vp] == '"') {
                    size_t qe = hdr.find('"', vp + 1);
                    if (qe != std::string::npos) e.dtype = hdr.substr(vp + 1, qe - vp - 1);
                }
                std::vector<uint32_t> sh;
                if (json_get_uint_array(hdr, p, obj_end + 1, "shape", sh)) {
                    e.shape.assign(sh.begin(), sh.end());
                }
                if (find_json_key_in_range(hdr, p, obj_end + 1, "data_offsets", vp) && hdr[vp] == '[') {
                    size_t ae = 0;
                    if (find_matching_delim(hdr, vp, ae)) {
                        char* ep1 = nullptr;
                        char* ep2 = nullptr;
                        unsigned long long o0 = strtoull(hdr.c_str() + vp + 1, &ep1, 10);
                        const char* comma = strchr(ep1, ',');
                        if (comma && comma < hdr.c_str() + ae) {
                            unsigned long long o1 = strtoull(comma + 1, &ep2, 10);
                            e.data_begin = (uint64_t)o0;
                            e.data_end   = (uint64_t)o1;
                        }
                    }
                }
                entries[key] = std::move(e);
            }
            p = obj_end + 1;
        }
        return !entries.empty();
    }

    bool read_tensor_host(const std::string& name, std::vector<uint8_t>& out) const {
        auto it = entries.find(name);
        if (it == entries.end()) return false;
        const uint64_t nb = it->second.nbytes();
        out.resize(nb);
        uint64_t done = 0;
        const uint64_t off0 = data_base + it->second.data_begin;
        while (done < nb) {
            ssize_t r = ::pread(fd, out.data() + done, nb - done, (off_t)(off0 + done));
            if (r <= 0) return false;
            done += (uint64_t)r;
        }
        evict_page_cache_range(off0, nb);
        return true;
    }
};

/* ============================================================================
 * 2. Internal Data Structures & Constants
 * ============================================================================ */

struct DSparkAlpha {
    float a[4][4];
};

struct DSparkRopeFreqs {
    float freq[64];
};

static DSparkRopeFreqs make_rope_freqs(uint32_t head_dim, float theta) {
    DSparkRopeFreqs r{};
    const double log_theta = log((double)theta);
    const uint32_t half = head_dim >> 1;
    for (uint32_t i = 0; i < half && i < 64u; ++i) {
        r.freq[i] = (float)exp(-2.0 * log_theta * (double)i / (double)head_dim);
    }
    return r;
}

struct DSparkLinear {
    void*    data    = nullptr; /* BF16 [N, K], FP8 [N, K], or NVFP4 [N, K/2] */
    uint8_t* bscales = nullptr; /* NVFP4 UE4M3 block-16 scales [N, K/16] */
    float*   scales  = nullptr; /* FP32 [N] per-row scale (FP8 or NVFP4 global) */
    uint32_t N       = 0;
    uint32_t K       = 0;
    DSparkQuantMode qmode = DSPARK_QUANT_BF16;
    bool     borrowed = false;
};

struct DSparkLayerWeights {
    __nv_bfloat16* dflare_norm    = nullptr; /* [H] */
    __nv_bfloat16* input_norm     = nullptr; /* [H] */
    __nv_bfloat16* post_attn_norm = nullptr; /* [H] */
    __nv_bfloat16* q_norm         = nullptr; /* [D] */
    __nv_bfloat16* k_norm         = nullptr; /* [D] */
    __nv_bfloat16* k_norm_ctx     = nullptr; /* [D] */

    DSparkLinear qkv_proj{};                 /* [q_dim + 2*kv_dim, H] = [5120, 2304] */
    DSparkLinear kv_ctx_proj{};              /* [2*kv_dim, H]         = [2048, 2304] */
    DSparkLinear o_proj{};                   /* [H, q_dim]            = [2304, 3072] */
    DSparkLinear gate_up_proj{};             /* [2*I, H]              = [18432, 2304] */
    DSparkLinear down_proj{};                /* [H, I]                = [2304, 9216] */

    __nv_bfloat16* k_cache        = nullptr; /* BF16 [S, kv_slots, kv_dim] (local layers, or full when !kv_fp8) */
    __nv_bfloat16* v_cache        = nullptr;
    uint8_t*       k_cache_fp8    = nullptr; /* FP8 E4M3 [S, kv_slots, Hkv, 128] (full layer when kv_fp8) */
    uint8_t*       v_cache_fp8    = nullptr;
    __half*        k_scale        = nullptr; /* FP16 [S, kv_slots, Hkv, 4] (Group-32 scales) */
    __half*        v_scale        = nullptr;
    sparkles::VmmSlab k_vmm;                 /* Demand-paged VMM backing for full-context Layer-1 K */
    sparkles::VmmSlab v_vmm;                 /* Demand-paged VMM backing for full-context Layer-1 V */
    sparkles::VmmSlab ks_vmm;                /* Demand-paged VMM backing for Layer-1 FP8 K scales */
    sparkles::VmmSlab vs_vmm;                /* Demand-paged VMM backing for Layer-1 FP8 V scales */
    uint32_t       kv_slots       = 0;
    bool           is_local       = false;
    bool           kv_fp8         = false;
};

static void free_linear(DSparkLinear& lin) {
    if (!lin.borrowed && lin.data) cudaFree(lin.data);
    if (lin.bscales) cudaFree(lin.bscales);
    if (lin.scales)  cudaFree(lin.scales);
    lin = DSparkLinear{};
}

/* ============================================================================
 * 3. Load-Time Exact FP32 Folding & On-GPU FP8/NVFP4 Quantization Kernels
 * ============================================================================ */

__global__ void __launch_bounds__(256)
dspark_bf16_to_f32_kernel(float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, uint64_t n) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __bfloat162float(src[idx]);
}

__global__ void __launch_bounds__(256)
dspark_f32_to_bf16_kernel(__nv_bfloat16* __restrict__ dst, const float* __restrict__ src, uint64_t n) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16_rn(src[idx]);
}

__global__ void __launch_bounds__(256)
dspark_gather_bf16_rows_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t src_row = (uint32_t)d_rank_to_tok[row];
    const __nv_bfloat16* s = src + (uint64_t)src_row * K;
    __nv_bfloat16* d = dst + (uint64_t)row * K;
    if ((K & 7u) == 0u) {
        const uint32_t K4 = K >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(s);
        uint4* d4 = reinterpret_cast<uint4*>(d);
        for (uint32_t c = threadIdx.x; c < K4; c += blockDim.x) {
            d4[c] = s4[c];
        }
    } else {
        for (uint32_t c = threadIdx.x; c < K; c += blockDim.x) {
            d[c] = s[c];
        }
    }
}

__global__ void __launch_bounds__(256)
dspark_gather_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t N)
{
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        dst[row] = src[(uint32_t)d_rank_to_tok[row]];
    }
}

/* Scatter rank-ordered FP32 rows [n_rows, V] back into original token ID order [n_rows, V].
 * Ranks >= v_lim write `oov_fill` (0.0f for base_b, -FLT_MAX for logits). */
__global__ void __launch_bounds__(256)
dspark_unpermute_rows_f32_kernel(
    float* __restrict__ dst_orig,
    const float* __restrict__ src_rank,
    const int32_t* __restrict__ d_rank_to_tok,
    const uint32_t* __restrict__ d_v_limit,
    uint32_t n_rows, uint32_t V, float oov_fill)
{
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (s >= n_rows || r >= V) return;
    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t tok = (uint32_t)d_rank_to_tok[r];
    dst_orig[(uint64_t)s * V + tok] = (r < v_lim) ? src_rank[(uint64_t)s * V + r] : oov_fill;
}

__global__ void __launch_bounds__(256)
dspark_bf16_to_fp8_rows_kernel(
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t N, uint32_t K,
    const int32_t* __restrict__ d_rank_to_tok = nullptr)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t src_row = d_rank_to_tok ? (uint32_t)d_rank_to_tok[row] : row;
    const __nv_bfloat16* x = src_bf16 + (uint64_t)src_row * K;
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

    const float scale = fmaxf(amax / 448.0f, 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0u) dst_scales[row] = scale;

    for (uint32_t c = threadIdx.x; c < K; c += blockDim.x) {
        const float v = __bfloat162float(x[c]) * inv_scale;
        y[c] = dev_float_to_e4m3_rn(v);
    }
}

__global__ void __launch_bounds__(256)
dspark_bf16_to_nvfp4_rows_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_bscales,
    float* __restrict__ dst_scales,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t N, uint32_t K,
    const int32_t* __restrict__ d_rank_to_tok = nullptr)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t src_row = d_rank_to_tok ? (uint32_t)d_rank_to_tok[row] : row;
    const __nv_bfloat16* x = src_bf16 + (uint64_t)src_row * K;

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

    const float g_row = fmaxf(amax / (6.0f * 448.0f), 1e-12f);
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

        const uint8_t sc_code = dev_float_to_ue4m3_rn(bmax / (6.0f * g_row));
        bs_row[j] = sc_code;
        const float gs = g_row * e4m3_to_f32(sc_code);
        const float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;

        const uint32_t b0 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v0  * inv, v1  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v2  * inv, v3  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v4  * inv, v5  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v6  * inv, v7  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v8  * inv, v9  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v10 * inv, v11 * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v12 * inv, v13 * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v14 * inv, v15 * inv), __NV_E2M1, cudaRoundNearest);

        q_u2[j] = make_uint2(
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
            b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    }
}

/* ============================================================================
 * 4. DFlare 4-Tap Fusion & Context KV Commit Kernels
 * ============================================================================ */

struct DSparkTapPtrs4 {
    const __nv_bfloat16* p[4];
};

struct DSparkNormPtrs4 {
    const __nv_bfloat16* w[4];
};

struct DSparkCtxOutPtrs3 {
    __nv_bfloat16* c[3];
};

template <bool PACKED>
__global__ void __launch_bounds__(256)
dspark_dflare_fuse_kernel(
    DSparkCtxOutPtrs3 c_out,
    __nv_bfloat16* __restrict__ d_f_rnn,
    __nv_bfloat16* __restrict__ d_debug_c_out, /* [4, total_count, H] or nullptr */
    DSparkTapPtrs4 taps,
    const __nv_bfloat16* __restrict__ taps_packed,
    DSparkAlpha alpha,
    DSparkNormPtrs4 norms,
    uint32_t chunk_count,
    uint32_t chunk_offset,
    uint32_t total_count,
    uint32_t H,
    float eps)
{
    __shared__ float s_u[kMaxHidden];
    __shared__ float s_red[8];

    const uint32_t p    = blockIdx.x; /* token inside chunk [0..chunk_count-1] */
    const uint32_t dest = blockIdx.y; /* destination [0..3] */
    if (p >= chunk_count || dest >= 4u) return;

    const uint32_t global_p = chunk_offset + p;
    const bool is_last_tok  = (global_p + 1u == total_count);
    /* For dest == 3 (markov_head f_rnn), only compute if last token or debug output requested. */
    if (dest == 3u && !is_last_tok && d_debug_c_out == nullptr) return;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const __nv_bfloat16* w = nullptr;
    __nv_bfloat16* c_dst_base = nullptr;
    switch (dest) {
        case 0u:
            a0 = alpha.a[0][0]; a1 = alpha.a[0][1]; a2 = alpha.a[0][2]; a3 = alpha.a[0][3];
            w = norms.w[0]; c_dst_base = c_out.c[0]; break;
        case 1u:
            a0 = alpha.a[1][0]; a1 = alpha.a[1][1]; a2 = alpha.a[1][2]; a3 = alpha.a[1][3];
            w = norms.w[1]; c_dst_base = c_out.c[1]; break;
        case 2u:
            a0 = alpha.a[2][0]; a1 = alpha.a[2][1]; a2 = alpha.a[2][2]; a3 = alpha.a[2][3];
            w = norms.w[2]; c_dst_base = c_out.c[2]; break;
        default:
            a0 = alpha.a[3][0]; a1 = alpha.a[3][1]; a2 = alpha.a[3][2]; a3 = alpha.a[3][3];
            w = norms.w[3]; c_dst_base = nullptr; break;
    }

    const __nv_bfloat16* t0 = PACKED ? (taps_packed + ((uint64_t)global_p * 4u + 0u) * H) : (taps.p[0] + (uint64_t)global_p * H);
    const __nv_bfloat16* t1 = PACKED ? (taps_packed + ((uint64_t)global_p * 4u + 1u) * H) : (taps.p[1] + (uint64_t)global_p * H);
    const __nv_bfloat16* t2 = PACKED ? (taps_packed + ((uint64_t)global_p * 4u + 2u) * H) : (taps.p[2] + (uint64_t)global_p * H);
    const __nv_bfloat16* t3 = PACKED ? (taps_packed + ((uint64_t)global_p * 4u + 3u) * H) : (taps.p[3] + (uint64_t)global_p * H);

    float sum_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = fmaf(a0, __bfloat162float(t0[d]),
                        fmaf(a1, __bfloat162float(t1[d]),
                        fmaf(a2, __bfloat162float(t2[d]),
                             a3 * __bfloat162float(t3[d]))));
        s_u[d] = v;
        sum_sq += v * v;
    }

    const float total_sq = block_sum(sum_sq, s_red);
    const float inv_rms  = rsqrtf(total_sq / (float)H + eps);

    __nv_bfloat16* dst_main = (c_dst_base != nullptr) ? (c_dst_base + (uint64_t)p * H) : (is_last_tok ? d_f_rnn : nullptr);
    __nv_bfloat16* dst_dbg  = d_debug_c_out ? (d_debug_c_out + ((uint64_t)dest * total_count + global_p) * H) : nullptr;

    for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
        const __nv_bfloat16 out_v = __float2bfloat16_rn(s_u[d] * inv_rms * __bfloat162float(w[d]));
        if (dst_main) dst_main[d] = out_v;
        if (dst_dbg)  dst_dbg[d]  = out_v;
    }
}

__global__ void __launch_bounds__(128)
dspark_ctx_kv_norm_rope_write_kernel(
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ kv_tmp, /* [chunk_count, 2 * kv_dim] */
    const __nv_bfloat16* __restrict__ k_norm_ctx, /* [128] */
    DSparkRopeFreqs rope,
    uint32_t chunk_count,
    int32_t start_pos,
    uint32_t kv_dim,
    uint32_t kv_slots,
    bool is_local,
    float eps)
{
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    const uint32_t p = blockIdx.x;
    const uint32_t h = blockIdx.y; /* [0..7] */
    const uint32_t d = threadIdx.x; /* [0..127] */
    if (p >= chunk_count) return;

    const uint32_t pos  = (uint32_t)(start_pos + (int32_t)p);
    const uint32_t slot = is_local ? (pos & (kv_slots - 1u)) : pos;
    if (slot >= kv_slots) return;

    const __nv_bfloat16* row_kv = kv_tmp + (uint64_t)p * (2u * kv_dim);
    const float kv = __bfloat162float(row_kv[h * 128u + d]);
    const float total_sq = block_sum(kv * kv, s_red);
    const float inv_rms  = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
    s_k[d] = __bfloat162float(__float2bfloat16_rn(kv * inv_rms * __bfloat162float(k_norm_ctx[d])));
    __syncthreads();

    __nv_bfloat16* k_dst = k_cache + (uint64_t)slot * kv_dim + h * 128u;
    __nv_bfloat16* v_dst = v_cache + (uint64_t)slot * kv_dim + h * 128u;

    if (d < 64u) {
        const float lo = s_k[d];
        const float hi = s_k[d + 64u];
        float sv, cv;
        sincosf((float)pos * rope.freq[d], &sv, &cv);
        k_dst[d]       = __float2bfloat16_rn(lo * cv - hi * sv);
        k_dst[d + 64u] = __float2bfloat16_rn(hi * cv + lo * sv);
    }
    /* V has NO norm and NO RoPE */
    v_dst[d] = row_kv[kv_dim + h * 128u + d];
}

/* Group-32 FP8 E4M3 Layer-1 Context Write (single-slot):
 * Applies exact K RMSNorm + NeoX RoPE, quantizes 4 x 32-element groups to E4M3 with FP16 scales,
 * and writes coalesced 128-bit (uint4) FP8 payloads (2 x uint4 per group32) + 64-bit (uint2) scales. */
__global__ void __launch_bounds__(128)
dspark_ctx_kv_norm_rope_write_fp8_g32_kernel(
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    __half* __restrict__ k_scale,
    __half* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ kv_tmp, /* [chunk_count, 2 * kv_dim] */
    const __nv_bfloat16* __restrict__ k_norm_ctx, /* [128] */
    DSparkRopeFreqs rope,
    uint32_t chunk_count,
    int32_t start_pos,
    uint32_t Hkv,
    uint32_t kv_slots,
    float eps)
{
    __shared__ float s_k[128];
    __shared__ float s_k_rot[128];
    __shared__ float s_red[4];
    __shared__ __align__(16) uint8_t s_q[128];
    __shared__ __align__(8)  __half  s_sc[4];

    const uint32_t p = blockIdx.x;
    const uint32_t h = blockIdx.y; /* [0..Hkv-1] */
    const uint32_t d = threadIdx.x; /* [0..127] */
    if (p >= chunk_count) return;

    const uint32_t pos = (uint32_t)(start_pos + (int32_t)p);
    if (pos >= kv_slots) return;

    const uint32_t kv_dim = Hkv * 128u;
    const uint32_t g      = d >> 5;   /* [0..3] group-32 index (1 warp per group-32!) */
    const uint32_t lane   = d & 31u;

    const __nv_bfloat16* row_kv = kv_tmp + (uint64_t)p * (2u * kv_dim);
    const float kv = __bfloat162float(row_kv[h * 128u + d]);
    const float total_sq = block_sum(kv * kv, s_red);
    const float inv_rms  = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
    s_k[d] = __bfloat162float(__float2bfloat16_rn(kv * inv_rms * __bfloat162float(k_norm_ctx[d])));
    __syncthreads();

    if (d < 64u) {
        const float lo = s_k[d];
        const float hi = s_k[d + 64u];
        float sv, cv;
        sincosf((float)pos * rope.freq[d], &sv, &cv);
        s_k_rot[d]       = lo * cv - hi * sv;
        s_k_rot[d + 64u] = hi * cv + lo * sv;
    }
    __syncthreads();

    const uint64_t head_idx = (uint64_t)pos * Hkv + h;

    /* Quantize K (4 warps = 4 groups of 32) -> coalesced 8 x uint4 + 1 x uint2 */
    {
        const float kf     = s_k_rot[d];
        const float amax   = warp_max(fabsf(kf));
        const __half hs    = __float2half_rn(fmaxf(amax * (1.0f / 448.0f), 1.0e-6f));
        const float inv    = 1.0f / __half2float(hs);
        s_q[d] = dev_float_to_e4m3_rn(kf * inv);
        if (lane == 0u) s_sc[g] = hs;
        __syncthreads();
        if (d < 8u) {
            ((uint4*)(k_cache_fp8 + head_idx * 128ull))[d] = ((const uint4*)s_q)[d];
        }
        if (d == 0u) {
            *(uint2*)(k_scale + head_idx * 4ull) = *(const uint2*)s_sc;
        }
        __syncthreads();
    }

    /* Quantize V (NO norm, NO RoPE) -> coalesced 8 x uint4 + 1 x uint2 */
    {
        const float vf     = __bfloat162float(row_kv[kv_dim + h * 128u + d]);
        const float amax   = warp_max(fabsf(vf));
        const __half hs    = __float2half_rn(fmaxf(amax * (1.0f / 448.0f), 1.0e-6f));
        const float inv    = 1.0f / __half2float(hs);
        s_q[d] = dev_float_to_e4m3_rn(vf * inv);
        if (lane == 0u) s_sc[g] = hs;
        __syncthreads();
        if (d < 8u) {
            ((uint4*)(v_cache_fp8 + head_idx * 128ull))[d] = ((const uint4*)s_q)[d];
        }
        if (d == 0u) {
            *(uint2*)(v_scale + head_idx * 4ull) = *(const uint2*)s_sc;
        }
    }
}

/* ============================================================================
 * 4B. Multi-Slot Batch Metadata Staging & Batched Context Commit Kernels
 * ============================================================================ */

struct DSparkBatchMeta32 {
    uint32_t slot_ids[32];
    int32_t  vals_a[32];
    int32_t  start_pos[32];
};

__global__ void __launch_bounds__(32)
dspark_stage_batch_meta_kernel(
    DSparkBatchMeta32 meta,
    uint32_t B,
    uint32_t* __restrict__ d_slot_ids,
    int32_t* __restrict__ d_vals_a,
    int32_t* __restrict__ d_start_pos)
{
    const uint32_t i = threadIdx.x;
    if (i < B) {
        d_slot_ids[i]  = meta.slot_ids[i];
        d_vals_a[i]    = meta.vals_a[i];
        d_start_pos[i] = meta.start_pos[i];
    }
}

/* Batched DFlare 4-tap fusion for B slots, stride 8 tokens per slot (`d_taps_batch [B, 8, 4, H]`):
 *   Grid: (8, 4, B), Block: 256. */
__global__ void __launch_bounds__(256)
dspark_dflare_fuse_batch_kernel(
    DSparkCtxOutPtrs3 c_out,
    __nv_bfloat16* __restrict__ d_f_rnn_pool, /* [max_slots, H] */
    const __nv_bfloat16* __restrict__ taps_batch, /* [B, tap_stride, 4, H] */
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_accept_lens,
    DSparkAlpha alpha,
    DSparkNormPtrs4 norms,
    uint32_t B,
    uint32_t tap_stride,
    uint32_t H,
    float eps)
{
    __shared__ float s_u[kMaxHidden];
    __shared__ float s_red[8];

    const uint32_t p    = blockIdx.x; /* 0..tap_stride-1 */
    const uint32_t dest = blockIdx.y; /* 0..3 */
    const uint32_t b    = blockIdx.z; /* 0..B-1 */
    if (b >= B || dest >= 4u || p >= tap_stride) return;

    const uint32_t alen = d_accept_lens[b];
    if (p >= alen) return;
    const bool is_last_tok = (p + 1u == alen);
    if (dest == 3u && !is_last_tok) return;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const __nv_bfloat16* w = nullptr;
    __nv_bfloat16* c_dst_base = nullptr;
    switch (dest) {
        case 0u:
            a0 = alpha.a[0][0]; a1 = alpha.a[0][1]; a2 = alpha.a[0][2]; a3 = alpha.a[0][3];
            w = norms.w[0]; c_dst_base = c_out.c[0]; break;
        case 1u:
            a0 = alpha.a[1][0]; a1 = alpha.a[1][1]; a2 = alpha.a[1][2]; a3 = alpha.a[1][3];
            w = norms.w[1]; c_dst_base = c_out.c[1]; break;
        case 2u:
            a0 = alpha.a[2][0]; a1 = alpha.a[2][1]; a2 = alpha.a[2][2]; a3 = alpha.a[2][3];
            w = norms.w[2]; c_dst_base = c_out.c[2]; break;
        default:
            a0 = alpha.a[3][0]; a1 = alpha.a[3][1]; a2 = alpha.a[3][2]; a3 = alpha.a[3][3];
            w = norms.w[3]; c_dst_base = nullptr; break;
    }

    const uint64_t row_idx = (uint64_t)b * tap_stride + p;
    const __nv_bfloat16* t0 = taps_batch + (row_idx * 4u + 0u) * H;
    const __nv_bfloat16* t1 = taps_batch + (row_idx * 4u + 1u) * H;
    const __nv_bfloat16* t2 = taps_batch + (row_idx * 4u + 2u) * H;
    const __nv_bfloat16* t3 = taps_batch + (row_idx * 4u + 3u) * H;

    float sum_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = fmaf(a0, __bfloat162float(t0[d]),
                        fmaf(a1, __bfloat162float(t1[d]),
                        fmaf(a2, __bfloat162float(t2[d]),
                             a3 * __bfloat162float(t3[d]))));
        s_u[d] = v;
        sum_sq += v * v;
    }

    const float total_sq = block_sum(sum_sq, s_red);
    const float inv_rms  = rsqrtf(total_sq / (float)H + eps);

    __nv_bfloat16* dst = (c_dst_base != nullptr)
        ? (c_dst_base + row_idx * H)
        : (d_f_rnn_pool + (uint64_t)d_slot_ids[b] * H);

    for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
        dst[d] = __float2bfloat16_rn(s_u[d] * inv_rms * __bfloat162float(w[d]));
    }
}

/* Batched context KV norm + RoPE + scatter write into per-slot KV caches.
 * Grid: (8, Hkv, B), Block: 128. */
__global__ void __launch_bounds__(128)
dspark_ctx_kv_norm_rope_write_batch_kernel(
    __nv_bfloat16* __restrict__ k_cache_pool, /* [max_slots, kv_slots, kv_dim] */
    __nv_bfloat16* __restrict__ v_cache_pool,
    const __nv_bfloat16* __restrict__ kv_tmp, /* [B * tap_stride, 2 * kv_dim] */
    const __nv_bfloat16* __restrict__ k_norm_ctx,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_accept_lens,
    const int32_t* __restrict__ d_start_positions,
    DSparkDeviceParams* __restrict__ d_params_pool,
    DSparkRopeFreqs rope,
    uint32_t B,
    uint32_t tap_stride,
    uint32_t kv_dim,
    uint32_t kv_slots,
    bool is_local,
    bool update_pos,
    float eps)
{
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    const uint32_t p = blockIdx.x; /* 0..tap_stride-1 */
    const uint32_t h = blockIdx.y; /* 0..7 */
    const uint32_t b = blockIdx.z; /* 0..B-1 */
    const uint32_t d = threadIdx.x;
    if (b >= B || p >= tap_stride) return;

    const uint32_t alen = d_accept_lens[b];
    const uint32_t sid  = d_slot_ids[b];
    const int32_t  spos = d_start_positions[b];

    if (update_pos && p == 0u && h == 0u && d == 0u) {
        d_params_pool[sid].pos = spos + (int32_t)alen;
    }
    if (p >= alen) return;

    const uint32_t pos    = (uint32_t)(spos + (int32_t)p);
    const uint32_t kv_idx = is_local ? (pos & (kv_slots - 1u)) : pos;
    if (kv_idx >= kv_slots) return;

    const uint64_t row_idx = (uint64_t)b * tap_stride + p;
    const __nv_bfloat16* row_kv = kv_tmp + row_idx * (2u * kv_dim);
    const float kv = __bfloat162float(row_kv[h * 128u + d]);
    const float total_sq = block_sum(kv * kv, s_red);
    const float inv_rms  = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
    s_k[d] = __bfloat162float(__float2bfloat16_rn(kv * inv_rms * __bfloat162float(k_norm_ctx[d])));
    __syncthreads();

    const uint64_t slot_off = (uint64_t)sid * kv_slots * kv_dim;
    __nv_bfloat16* k_dst = k_cache_pool + slot_off + (uint64_t)kv_idx * kv_dim + h * 128u;
    __nv_bfloat16* v_dst = v_cache_pool + slot_off + (uint64_t)kv_idx * kv_dim + h * 128u;

    if (d < 64u) {
        const float lo = s_k[d];
        const float hi = s_k[d + 64u];
        float sv, cv;
        sincosf((float)pos * rope.freq[d], &sv, &cv);
        k_dst[d]       = __float2bfloat16_rn(lo * cv - hi * sv);
        k_dst[d + 64u] = __float2bfloat16_rn(hi * cv + lo * sv);
    }
    v_dst[d] = row_kv[kv_dim + h * 128u + d];
}

/* Batched Group-32 FP8 E4M3 Layer-1 Context Write into per-slot KV pools.
 * Grid: (tap_stride, Hkv, B), Block: 128. Full 64-bit slot/pos addressing. */
__global__ void __launch_bounds__(128)
dspark_ctx_kv_norm_rope_write_fp8_g32_batch_kernel(
    uint8_t* __restrict__ k_cache_fp8_pool, /* [max_slots, kv_slots, Hkv, 128] */
    uint8_t* __restrict__ v_cache_fp8_pool,
    __half* __restrict__ k_scale_pool,      /* [max_slots, kv_slots, Hkv, 4] */
    __half* __restrict__ v_scale_pool,
    const __nv_bfloat16* __restrict__ kv_tmp, /* [B * tap_stride, 2 * kv_dim] */
    const __nv_bfloat16* __restrict__ k_norm_ctx,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_accept_lens,
    const int32_t* __restrict__ d_start_positions,
    DSparkDeviceParams* __restrict__ d_params_pool,
    DSparkRopeFreqs rope,
    uint32_t B,
    uint32_t tap_stride,
    uint32_t Hkv,
    uint32_t kv_slots,
    bool update_pos,
    float eps)
{
    __shared__ float s_k[128];
    __shared__ float s_k_rot[128];
    __shared__ float s_red[4];
    __shared__ __align__(16) uint8_t s_q[128];
    __shared__ __align__(8)  __half  s_sc[4];

    const uint32_t p = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t b = blockIdx.z;
    const uint32_t d = threadIdx.x;
    if (b >= B || p >= tap_stride) return;

    const uint32_t alen = d_accept_lens[b];
    const uint32_t sid  = d_slot_ids[b];
    const int32_t  spos = d_start_positions[b];

    if (update_pos && p == 0u && h == 0u && d == 0u) {
        d_params_pool[sid].pos = spos + (int32_t)alen;
    }
    if (p >= alen) return;

    const uint32_t pos = (uint32_t)(spos + (int32_t)p);
    if (pos >= kv_slots) return;

    const uint32_t kv_dim = Hkv * 128u;
    const uint32_t g      = d >> 5;
    const uint32_t lane   = d & 31u;

    const uint64_t row_idx = (uint64_t)b * tap_stride + p;
    const __nv_bfloat16* row_kv = kv_tmp + row_idx * (2u * kv_dim);
    const float kv = __bfloat162float(row_kv[h * 128u + d]);
    const float total_sq = block_sum(kv * kv, s_red);
    const float inv_rms  = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
    s_k[d] = __bfloat162float(__float2bfloat16_rn(kv * inv_rms * __bfloat162float(k_norm_ctx[d])));
    __syncthreads();

    if (d < 64u) {
        const float lo = s_k[d];
        const float hi = s_k[d + 64u];
        float sv, cv;
        sincosf((float)pos * rope.freq[d], &sv, &cv);
        s_k_rot[d]       = lo * cv - hi * sv;
        s_k_rot[d + 64u] = hi * cv + lo * sv;
    }
    __syncthreads();

    const uint64_t head_idx = ((uint64_t)sid * kv_slots + pos) * Hkv + h;

    {
        const float kf   = s_k_rot[d];
        const float amax = warp_max(fabsf(kf));
        const __half hs  = __float2half_rn(fmaxf(amax * (1.0f / 448.0f), 1.0e-6f));
        const float inv  = 1.0f / __half2float(hs);
        s_q[d] = dev_float_to_e4m3_rn(kf * inv);
        if (lane == 0u) s_sc[g] = hs;
        __syncthreads();
        if (d < 8u) {
            ((uint4*)(k_cache_fp8_pool + head_idx * 128ull))[d] = ((const uint4*)s_q)[d];
        }
        if (d == 0u) {
            *(uint2*)(k_scale_pool + head_idx * 4ull) = *(const uint2*)s_sc;
        }
        __syncthreads();
    }

    {
        const float vf   = __bfloat162float(row_kv[kv_dim + h * 128u + d]);
        const float amax = warp_max(fabsf(vf));
        const __half hs  = __float2half_rn(fmaxf(amax * (1.0f / 448.0f), 1.0e-6f));
        const float inv  = 1.0f / __half2float(hs);
        s_q[d] = dev_float_to_e4m3_rn(vf * inv);
        if (lane == 0u) s_sc[g] = hs;
        __syncthreads();
        if (d < 8u) {
            ((uint4*)(v_cache_fp8_pool + head_idx * 128ull))[d] = ((const uint4*)s_q)[d];
        }
        if (d == 0u) {
            *(uint2*)(v_scale_pool + head_idx * 4ull) = *(const uint2*)s_sc;
        }
    }
}

__global__ void __launch_bounds__(32)
dspark_set_pos_kernel(DSparkDeviceParams* params, int32_t new_pos) {
    if (threadIdx.x == 0u) params->pos = new_pos;
}

__global__ void __launch_bounds__(32)
dspark_set_anchor_pos_kernel(DSparkDeviceParams* params, int32_t anchor, int32_t pos) {
    if (threadIdx.x == 0u) {
        params->anchor_token = anchor;
        params->pos          = pos;
    }
}

__global__ void __launch_bounds__(32)
dspark_set_vocab_limit_kernel(uint32_t* d_v_limit, uint32_t v_limit) {
    if (threadIdx.x == 0u) *d_v_limit = v_limit;
}

/* ============================================================================
 * 5. Draft Transformer Elementwise & Attention Kernels (100% CUDA-Graph Safe)
 * ============================================================================ */

__global__ void __launch_bounds__(256)
dspark_prep_block_input_kernel(
    __nv_bfloat16* __restrict__ x_out, /* [8, H] */
    const DSparkDeviceParams* __restrict__ params,
    const __nv_bfloat16* __restrict__ target_embed,
    const __nv_bfloat16* __restrict__ target_embed_norm,
    const __nv_bfloat16* __restrict__ mask_embed,
    uint32_t vocab_size,
    uint32_t H,
    float eps)
{
    __shared__ float s_u[kMaxHidden];
    __shared__ float s_red[8];

    const uint32_t tok = blockIdx.x;
    if (tok >= DSPARK_BLOCK_SIZE) return;
    __nv_bfloat16* dst = x_out + (uint64_t)tok * H;

    if (tok == 0u) {
        int32_t aid = params->anchor_token;
        if (aid < 0) aid = 0;
        if ((uint32_t)aid >= vocab_size) aid = (int32_t)(vocab_size - 1u);
        const __nv_bfloat16* emb = target_embed + (uint64_t)(uint32_t)aid * H;
        float sum_sq = 0.0f;
        for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
            const float v = __bfloat162float(emb[d]);
            s_u[d] = v;
            sum_sq += v * v;
        }
        const float total_sq = block_sum(sum_sq, s_red);
        const float inv_rms  = rsqrtf(total_sq / (float)H + eps);
        for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
            dst[d] = __float2bfloat16_rn(s_u[d] * inv_rms * __bfloat162float(target_embed_norm[d]));
        }
    } else {
        const uint4* src4 = (const uint4*)mask_embed;
        uint4* dst4 = (uint4*)dst;
        const uint32_t n4 = H >> 3;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    }
}

__global__ void __launch_bounds__(256)
dspark_rmsnorm_block8_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ in,
    const __nv_bfloat16* __restrict__ weight,
    uint32_t H,
    float eps)
{
    __shared__ float s_red[8];

    const uint32_t tok = blockIdx.x;
    if (tok >= DSPARK_BLOCK_SIZE) return;
    const __nv_bfloat16* x = in  + (uint64_t)tok * H;
    __nv_bfloat16* y       = out + (uint64_t)tok * H;

    if ((H & 7u) == 0u && H <= 4096u) {
        const uint32_t n4 = H >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        const uint4* w4 = reinterpret_cast<const uint4*>(weight);
        uint4*       y4 = reinterpret_cast<uint4*>(y);

        auto sum_sq_u4 = [](uint4 v) -> float {
            float s = 0.0f;
            float a = bf16x2_lo_f32(v.x), b = bf16x2_hi_f32(v.x); s = fmaf(a, a, fmaf(b, b, s));
            a = bf16x2_lo_f32(v.y); b = bf16x2_hi_f32(v.y);       s = fmaf(a, a, fmaf(b, b, s));
            a = bf16x2_lo_f32(v.z); b = bf16x2_hi_f32(v.z);       s = fmaf(a, a, fmaf(b, b, s));
            a = bf16x2_lo_f32(v.w); b = bf16x2_hi_f32(v.w);       s = fmaf(a, a, fmaf(b, b, s));
            return s;
        };
        auto pack_bf16x2 = [](float lo, float hi) -> uint32_t {
            const __nv_bfloat16 b0 = __float2bfloat16_rn(lo);
            const __nv_bfloat16 b1 = __float2bfloat16_rn(hi);
            uint16_t u0, u1;
            memcpy(&u0, &b0, 2);
            memcpy(&u1, &b1, 2);
            return (uint32_t)u0 | ((uint32_t)u1 << 16);
        };
        auto scale_u4 = [&](uint4 xv, uint4 wv, float inv) -> uint4 {
            uint4 r;
            r.x = pack_bf16x2(bf16x2_lo_f32(xv.x) * inv * bf16x2_lo_f32(wv.x),
                              bf16x2_hi_f32(xv.x) * inv * bf16x2_hi_f32(wv.x));
            r.y = pack_bf16x2(bf16x2_lo_f32(xv.y) * inv * bf16x2_lo_f32(wv.y),
                              bf16x2_hi_f32(xv.y) * inv * bf16x2_hi_f32(wv.y));
            r.z = pack_bf16x2(bf16x2_lo_f32(xv.z) * inv * bf16x2_lo_f32(wv.z),
                              bf16x2_hi_f32(xv.z) * inv * bf16x2_hi_f32(wv.z));
            r.w = pack_bf16x2(bf16x2_lo_f32(xv.w) * inv * bf16x2_lo_f32(wv.w),
                              bf16x2_hi_f32(xv.w) * inv * bf16x2_hi_f32(wv.w));
            return r;
        };

        const uint32_t i0 = threadIdx.x;
        const uint32_t i1 = i0 + 256u;
        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), wv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 xv1 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);
        float sum_sq = 0.0f;
        if (i0 < n4) { xv0 = x4[i0]; wv0 = w4[i0]; sum_sq += sum_sq_u4(xv0); }
        if (i1 < n4) { xv1 = x4[i1]; wv1 = w4[i1]; sum_sq += sum_sq_u4(xv1); }
        const float total_sq = block_sum(sum_sq, s_red);
        const float inv_rms  = rsqrtf(total_sq / (float)H + eps);
        if (i0 < n4) y4[i0] = scale_u4(xv0, wv0, inv_rms);
        if (i1 < n4) y4[i1] = scale_u4(xv1, wv1, inv_rms);
        return;
    }

    float sum_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = __bfloat162float(x[d]);
        sum_sq += v * v;
    }
    const float total_sq = block_sum(sum_sq, s_red);
    const float inv_rms  = rsqrtf(total_sq / (float)H + eps);
    for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
        y[d] = __float2bfloat16_rn(__bfloat162float(x[d]) * inv_rms * __bfloat162float(weight[d]));
    }
}

/* Fused residual add + RMSNorm: res_io += delta (rounded to BF16), norm_out = RMSNorm(res_io, w). */
__global__ void __launch_bounds__(256)
dspark_res_add_rmsnorm_block8_kernel(
    __nv_bfloat16* __restrict__ res_io,
    __nv_bfloat16* __restrict__ norm_out,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ weight,
    uint32_t H,
    float eps)
{
    __shared__ float s_u[kMaxHidden];
    __shared__ float s_red[8];

    const uint32_t tok = blockIdx.x;
    if (tok >= DSPARK_BLOCK_SIZE) return;
    __nv_bfloat16* r       = res_io   + (uint64_t)tok * H;
    __nv_bfloat16* y       = norm_out + (uint64_t)tok * H;
    const __nv_bfloat16* d = delta    + (uint64_t)tok * H;

    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        const __nv_bfloat16 u_bf = __float2bfloat16_rn(__bfloat162float(r[i]) + __bfloat162float(d[i]));
        r[i] = u_bf;
        const float v = __bfloat162float(u_bf);
        s_u[i] = v;
        sum_sq += v * v;
    }
    const float total_sq = block_sum(sum_sq, s_red);
    const float inv_rms  = rsqrtf(total_sq / (float)H + eps);
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        y[i] = __float2bfloat16_rn(s_u[i] * inv_rms * __bfloat162float(weight[i]));
    }
}

__global__ void __launch_bounds__(256)
dspark_swiglu_block8_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate_up, /* [8, 2 * I] */
    uint32_t I)
{
    const uint32_t tok = blockIdx.y;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= DSPARK_BLOCK_SIZE || idx >= I) return;
    const __nv_bfloat16* row = gate_up + (uint64_t)tok * (2u * I);
    const float g = __bfloat162float(row[idx]);
    const float u = __bfloat162float(row[I + idx]);
    out[(uint64_t)tok * I + idx] = __float2bfloat16_rn(dev_silu(g) * u);
}

/* Split QKV [8, 5120] -> Q [8, 3072], K [8, 1024], V [8, 1024] with per-head Q/K RMSNorm + NeoX RoPE. */
__global__ void __launch_bounds__(128)
dspark_qkv_split_norm_rope_block8_kernel(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const __nv_bfloat16* __restrict__ qkv_in, /* [8, q_dim + 2*kv_dim] */
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const DSparkDeviceParams* __restrict__ params,
    DSparkRopeFreqs rope,
    uint32_t Hq,
    uint32_t Hkv,
    float eps)
{
    __shared__ float s_x[128];
    __shared__ float s_red[4];

    const uint32_t tok  = blockIdx.x; /* [0..7] */
    const uint32_t head = blockIdx.y; /* [0 .. Hq + 2*Hkv - 1] = [0..39] */
    const uint32_t d    = threadIdx.x;
    const uint32_t q_dim  = Hq * 128u;
    const uint32_t kv_dim = Hkv * 128u;
    const uint32_t stride = q_dim + 2u * kv_dim;
    const __nv_bfloat16* row = qkv_in + (uint64_t)tok * stride;

    if (head >= Hq + Hkv) {
        /* V copy: NO norm, NO RoPE */
        const uint32_t hv = head - (Hq + Hkv);
        v_out[(uint64_t)tok * kv_dim + hv * 128u + d] = row[q_dim + kv_dim + hv * 128u + d];
        return;
    }

    const bool is_q = (head < Hq);
    const uint32_t h_loc = is_q ? head : (head - Hq);
    const __nv_bfloat16* src = is_q ? (row + h_loc * 128u) : (row + q_dim + h_loc * 128u);
    const __nv_bfloat16* nw  = is_q ? q_norm : k_norm;
    __nv_bfloat16* dst       = is_q ? (q_out + (uint64_t)tok * q_dim + h_loc * 128u)
                                    : (k_out + (uint64_t)tok * kv_dim + h_loc * 128u);

    const float val = __bfloat162float(src[d]);
    const float total_sq = block_sum(val * val, s_red);
    const float inv_rms  = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
    s_x[d] = __bfloat162float(__float2bfloat16_rn(val * inv_rms * __bfloat162float(nw[d])));
    __syncthreads();

    if (d < 64u) {
        const float pos = (float)(params->pos + (int32_t)tok);
        const float lo  = s_x[d];
        const float hi  = s_x[d + 64u];
        float sv, cv;
        sincosf(pos * rope.freq[d], &sv, &cv);
        dst[d]       = __float2bfloat16_rn(lo * cv - hi * sv);
        dst[d + 64u] = __float2bfloat16_rn(hi * cv + lo * sv);
    }
}

__device__ __forceinline__ float dspark_fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

/* ============================================================================
 * 5A. SM121 BF16 Tensor-Core Split-KV Attention Helpers (M=24 = 8 tok x 3 GQA,
 *     D=128, N_TILE=16; ZERO warp_sum SHFLs, ZERO local-memory spills!)
 * ============================================================================ */

struct DSparkTcO {
    float c0[4], c1[4], c2[4], c3[4], c4[4], c5[4], c6[4], c7[4];
};

__device__ __forceinline__ void dspark_tc_zero_o(DSparkTcO& o) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o.c0[i] = 0.0f; o.c1[i] = 0.0f; o.c2[i] = 0.0f; o.c3[i] = 0.0f;
        o.c4[i] = 0.0f; o.c5[i] = 0.0f; o.c6[i] = 0.0f; o.c7[i] = 0.0f;
    }
}

__device__ __forceinline__ uint32_t dspark_half_to_bf16x2(uint16_t hbits) {
    const float f = __half2float(__ushort_as_half(hbits));
    const __nv_bfloat162 b2 = __float2bfloat162_rn(f);
    return *(const uint32_t*)&b2;
}

__device__ __forceinline__ void dspark_e4m3x4_scaled_bf16x2(
    uint32_t qw, uint32_t sc_bf16x2, uint32_t& b01, uint32_t& b23)
{
    e4m3x4_to_bf16x2x2_sm121(qw, b01, b23);
    asm("mul.bf16x2 %0, %0, %2;\n\t"
        "mul.bf16x2 %1, %1, %2;"
        : "+r"(b01), "+r"(b23) : "r"(sc_bf16x2));
}

__device__ __forceinline__ void dspark_tc_store_vt_bf16x2(
    uint16_t s_vt[128][18], uint32_t d_off, uint32_t r, uint32_t b01)
{
    s_vt[d_off + 0u][r] = (uint16_t)(b01 & 0xffffu);
    s_vt[d_off + 1u][r] = (uint16_t)(b01 >> 16);
}

/* Cooperative load of Q[24, 128] (8 tokens x 3 GQA heads) into s_q[32][68] (zero-padded rows 24..31). */
__device__ __forceinline__ void dspark_tc_load_q_smem(
    uint32_t s_q[32][68],
    const __nv_bfloat16* q_base,
    uint32_t q_dim,
    uint32_t hq_base,
    uint32_t q_tok_off,
    uint32_t T_q,
    uint32_t tid)
{
    #pragma unroll
    for (uint32_t idx = tid; idx < 384u; idx += 128u) {
        const uint32_t r  = idx >> 4;  /* 0..23 */
        const uint32_t c4 = idx & 15u; /* 0..15 (16 x uint4 = 128 BF16) */
        const uint32_t tok = r / 3u;
        const uint32_t g   = r - tok * 3u;
        const uint32_t qt  = q_tok_off + tok;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (qt < T_q) {
            qv = *(const uint4*)(q_base + (uint64_t)qt * q_dim + (uint64_t)(hq_base + g) * 128u + c4 * 8u);
        }
        ((uint4*)s_q[r])[c4] = qv;
    }
    /* Zero padded rows 24..31 (128 threads x 1 uint4 = 8 rows x 16 uint4) */
    const uint32_t zr  = 24u + (tid >> 4);
    const uint32_t zc4 = tid & 15u;
    ((uint4*)s_q[zr])[zc4] = make_uint4(0u, 0u, 0u, 0u);
}

/* Cooperative load of up to 16 BF16 K & V tokens into s_k[16][68] & transposed s_vt[128][18]. */
__device__ __forceinline__ void dspark_tc_load_kv16_bf16(
    uint32_t s_k[16][68],
    uint16_t s_vt[128][18],
    const __nv_bfloat16* k_ctx,
    const __nv_bfloat16* v_ctx,
    uint32_t kb,
    uint32_t ctx_end,
    uint32_t ctx_start,
    uint32_t mask,
    uint32_t kv_dim,
    uint32_t hkv,
    bool is_local,
    bool evict,
    uint64_t l2_pol,
    uint32_t tid)
{
    const uint32_t r = tid >> 3; /* 0..15 token */
    const uint32_t c = tid & 7u; /* 0..7 (each thread loads 16 BF16 = 2 x uint4) */
    const uint32_t idx = kb + r;
    const uint32_t d0  = c * 16u;
    if (idx < ctx_end) {
        const uint32_t slot = is_local ? ((ctx_start + idx) & mask) : idx;
        const uint64_t off  = (uint64_t)slot * kv_dim + (uint64_t)hkv * 128u + d0;
        uint4 k0, k1, v0, v1;
        if (evict) {
            ld_evict_first_256b_u8(k_ctx + off, l2_pol, k0, k1);
            ld_evict_first_256b_u8(v_ctx + off, l2_pol, v0, v1);
        } else {
            k0 = ld_cs_u4(k_ctx + off);
            k1 = ld_cs_u4(k_ctx + off + 8u);
            v0 = ld_cs_u4(v_ctx + off);
            v1 = ld_cs_u4(v_ctx + off + 8u);
        }
        ((uint4*)s_k[r])[c * 2u + 0u] = k0;
        ((uint4*)s_k[r])[c * 2u + 1u] = k1;
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 0u,  r, v0.x);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 2u,  r, v0.y);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 4u,  r, v0.z);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 6u,  r, v0.w);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 8u,  r, v1.x);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 10u, r, v1.y);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 12u, r, v1.z);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 14u, r, v1.w);
    } else {
        ((uint4*)s_k[r])[c * 2u + 0u] = make_uint4(0u, 0u, 0u, 0u);
        ((uint4*)s_k[r])[c * 2u + 1u] = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) s_vt[d0 + i][r] = 0u;
    }
}

/* Cooperative load + on-the-fly Group-32 FP8 E4M3 -> scaled BF16 unpack of 16 K & V tokens!
 * Each thread loads 1 x uint4 (16 FP8 K) + 1 x uint4 (16 FP8 V) + 1 FP16 scale per K/V. */
__device__ __forceinline__ void dspark_tc_load_kv16_fp8_g32(
    uint32_t s_k[16][68],
    uint16_t s_vt[128][18],
    const uint8_t* k_ctx_fp8,
    const uint8_t* v_ctx_fp8,
    const __half* k_ctx_scale,
    const __half* v_ctx_scale,
    uint64_t slot_head_base,
    uint32_t kb,
    uint32_t ctx_end,
    uint32_t Hkv,
    uint32_t hkv,
    bool evict,
    uint64_t l2_pol,
    uint32_t tid)
{
    const uint32_t r   = tid >> 3; /* 0..15 token */
    const uint32_t c   = tid & 7u; /* 0..7 (16 FP8 elements) */
    const uint32_t g32 = c >> 1;   /* 0..3 exact group-32 index! */
    const uint32_t idx = kb + r;
    const uint32_t d0  = c * 16u;
    if (idx < ctx_end) {
        const uint64_t head_idx = slot_head_base + (uint64_t)idx * Hkv + hkv;
        const uint8_t* k_ptr = k_ctx_fp8 + head_idx * 128ull + d0;
        const uint8_t* v_ptr = v_ctx_fp8 + head_idx * 128ull + d0;
        const uint4 pk = evict ? ld_evict_first_u4(k_ptr, l2_pol) : ld_cs_u4(k_ptr);
        const uint4 pv = evict ? ld_evict_first_u4(v_ptr, l2_pol) : ld_cs_u4(v_ptr);
        const uint16_t kh = ld_nc_u16(k_ctx_scale + head_idx * 4ull + g32);
        const uint16_t vh = ld_nc_u16(v_ctx_scale + head_idx * 4ull + g32);
        const uint32_t ks = dspark_half_to_bf16x2(kh);
        const uint32_t vs = dspark_half_to_bf16x2(vh);

        uint4 k0, k1;
        dspark_e4m3x4_scaled_bf16x2(pk.x, ks, k0.x, k0.y);
        dspark_e4m3x4_scaled_bf16x2(pk.y, ks, k0.z, k0.w);
        dspark_e4m3x4_scaled_bf16x2(pk.z, ks, k1.x, k1.y);
        dspark_e4m3x4_scaled_bf16x2(pk.w, ks, k1.z, k1.w);
        ((uint4*)s_k[r])[c * 2u + 0u] = k0;
        ((uint4*)s_k[r])[c * 2u + 1u] = k1;

        uint32_t b0, b1;
        dspark_e4m3x4_scaled_bf16x2(pv.x, vs, b0, b1);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 0u,  r, b0);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 2u,  r, b1);
        dspark_e4m3x4_scaled_bf16x2(pv.y, vs, b0, b1);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 4u,  r, b0);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 6u,  r, b1);
        dspark_e4m3x4_scaled_bf16x2(pv.z, vs, b0, b1);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 8u,  r, b0);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 10u, r, b1);
        dspark_e4m3x4_scaled_bf16x2(pv.w, vs, b0, b1);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 12u, r, b0);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 14u, r, b1);
    } else {
        ((uint4*)s_k[r])[c * 2u + 0u] = make_uint4(0u, 0u, 0u, 0u);
        ((uint4*)s_k[r])[c * 2u + 1u] = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) s_vt[d0 + i][r] = 0u;
    }
}

/* Cooperative load of BF16 tail tokens (k_blk / v_blk, plus optional k_uncomm / v_uncomm) into s_k & s_vt. */
__device__ __forceinline__ void dspark_tc_load_tail16_bf16(
    uint32_t s_k[16][68],
    uint16_t s_vt[128][18],
    const __nv_bfloat16* k_uncomm,
    const __nv_bfloat16* v_uncomm,
    const __nv_bfloat16* k_blk,
    const __nv_bfloat16* v_blk,
    uint32_t kb,
    uint32_t k_end,
    uint32_t ctx_count,
    uint32_t uncomm_count,
    uint32_t kv_dim,
    uint32_t hkv,
    uint32_t tid)
{
    const uint32_t r = tid >> 3;
    const uint32_t c = tid & 7u;
    const uint32_t idx = kb + r;
    const uint32_t d0  = c * 16u;
    if (idx < k_end) {
        const __nv_bfloat16* kp;
        const __nv_bfloat16* vp;
        if (idx < ctx_count + uncomm_count) {
            const uint32_t u = idx - ctx_count;
            const uint64_t off = (uint64_t)u * kv_dim + (uint64_t)hkv * 128u + d0;
            kp = k_uncomm + off;
            vp = v_uncomm + off;
        } else {
            const uint32_t b = idx - ctx_count - uncomm_count;
            const uint64_t off = (uint64_t)b * kv_dim + (uint64_t)hkv * 128u + d0;
            kp = k_blk + off;
            vp = v_blk + off;
        }
        const uint4 k0 = *(const uint4*)(kp);
        const uint4 k1 = *(const uint4*)(kp + 8u);
        const uint4 v0 = *(const uint4*)(vp);
        const uint4 v1 = *(const uint4*)(vp + 8u);
        ((uint4*)s_k[r])[c * 2u + 0u] = k0;
        ((uint4*)s_k[r])[c * 2u + 1u] = k1;
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 0u,  r, v0.x);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 2u,  r, v0.y);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 4u,  r, v0.z);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 6u,  r, v0.w);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 8u,  r, v1.x);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 10u, r, v1.y);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 12u, r, v1.z);
        dspark_tc_store_vt_bf16x2(s_vt, d0 + 14u, r, v1.w);
    } else {
        ((uint4*)s_k[r])[c * 2u + 0u] = make_uint4(0u, 0u, 0u, 0u);
        ((uint4*)s_k[r])[c * 2u + 1u] = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) s_vt[d0 + i][r] = 0u;
    }
}

/* SM121 BF16 Tensor-Core 16-key step: Q[16,128]@K[16,128]^T -> Online Softmax -> P[16,16]@V[16,64]. */
__device__ __forceinline__ void dspark_tc_attn_step16(
    const uint32_t s_q[32][68],
    const uint32_t s_k[16][68],
    const uint16_t s_vt[128][18],
    uint32_t nu,
    uint32_t mw,
    uint32_t dw,
    uint32_t gid,
    uint32_t tid4,
    float& m_lo, float& l_lo,
    float& m_hi, float& l_hi,
    DSparkTcO& o)
{
    const uint32_t r_lo = mw * 16u + gid;
    const uint32_t r_hi = r_lo + 8u;

    /* 1. S[16, 16] = Q[16, 128] @ K[16, 128]^T via 16x mma.sync.aligned.m16n8k16 */
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;

    #pragma unroll
    for (uint32_t kb = 0u; kb < 8u; ++kb) {
        const uint32_t col0 = kb * 8u + tid4;
        const uint32_t col1 = col0 + 4u;
        const uint32_t a0 = s_q[r_lo][col0];
        const uint32_t a1 = s_q[r_hi][col0];
        const uint32_t a2 = s_q[r_lo][col1];
        const uint32_t a3 = s_q[r_hi][col1];

        const uint32_t b0_0 = s_k[gid][col0];
        const uint32_t b0_1 = s_k[gid][col1];
        mma_m16n8k16_bf16_f32(s00, s01, s02, s03, a0, a1, a2, a3, b0_0, b0_1);

        const uint32_t b1_0 = s_k[gid + 8u][col0];
        const uint32_t b1_1 = s_k[gid + 8u][col1];
        mma_m16n8k16_bf16_f32(s10, s11, s12, s13, a0, a1, a2, a3, b1_0, b1_1);
    }

    /* 2. Scale by log2(e)/sqrt(128) & mask out-of-range keys (>= nu) */
    const uint32_t k0 = tid4 * 2u;
    const uint32_t k1 = k0 + 1u;
    const uint32_t k2 = k0 + 8u;
    const uint32_t k3 = k2 + 1u;

    s00 = (k0 < nu) ? (s00 * kAttnLog2eInvSqrtD) : -1e30f;
    s01 = (k1 < nu) ? (s01 * kAttnLog2eInvSqrtD) : -1e30f;
    s02 = (k0 < nu) ? (s02 * kAttnLog2eInvSqrtD) : -1e30f;
    s03 = (k1 < nu) ? (s03 * kAttnLog2eInvSqrtD) : -1e30f;
    s10 = (k2 < nu) ? (s10 * kAttnLog2eInvSqrtD) : -1e30f;
    s11 = (k3 < nu) ? (s11 * kAttnLog2eInvSqrtD) : -1e30f;
    s12 = (k2 < nu) ? (s12 * kAttnLog2eInvSqrtD) : -1e30f;
    s13 = (k3 < nu) ? (s13 * kAttnLog2eInvSqrtD) : -1e30f;

    /* 3. Online softmax over 16 keys (ONLY 2 shfl_xor per row!) */
    float rmax_lo = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));

    float rmax_hi = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));

    const float mn_lo = fmaxf(m_lo, rmax_lo);
    const float mn_hi = fmaxf(m_hi, rmax_hi);
    const float al_lo = (l_lo > 0.0f) ? dspark_fast_exp2f(m_lo - mn_lo) : 0.0f;
    const float al_hi = (l_hi > 0.0f) ? dspark_fast_exp2f(m_hi - mn_hi) : 0.0f;

    const float p00 = (k0 < nu) ? dspark_fast_exp2f(s00 - mn_lo) : 0.0f;
    const float p01 = (k1 < nu) ? dspark_fast_exp2f(s01 - mn_lo) : 0.0f;
    const float p10 = (k2 < nu) ? dspark_fast_exp2f(s10 - mn_lo) : 0.0f;
    const float p11 = (k3 < nu) ? dspark_fast_exp2f(s11 - mn_lo) : 0.0f;

    const float p02 = (k0 < nu) ? dspark_fast_exp2f(s02 - mn_hi) : 0.0f;
    const float p03 = (k1 < nu) ? dspark_fast_exp2f(s03 - mn_hi) : 0.0f;
    const float p12 = (k2 < nu) ? dspark_fast_exp2f(s12 - mn_hi) : 0.0f;
    const float p13 = (k3 < nu) ? dspark_fast_exp2f(s13 - mn_hi) : 0.0f;

    float rsum_lo = (p00 + p01) + (p10 + p11);
    rsum_lo += __shfl_xor_sync(0xffffffffu, rsum_lo, 1);
    rsum_lo += __shfl_xor_sync(0xffffffffu, rsum_lo, 2);

    float rsum_hi = (p02 + p03) + (p12 + p13);
    rsum_hi += __shfl_xor_sync(0xffffffffu, rsum_hi, 1);
    rsum_hi += __shfl_xor_sync(0xffffffffu, rsum_hi, 2);

    l_lo = l_lo * al_lo + rsum_lo; m_lo = mn_lo;
    l_hi = l_hi * al_hi + rsum_hi; m_hi = mn_hi;

    /* Rescale O accumulators ONCE per 16 keys! */
    auto rescale = [&](float c[4]) {
        c[0] *= al_lo; c[1] *= al_lo;
        c[2] *= al_hi; c[3] *= al_hi;
    };
    rescale(o.c0); rescale(o.c1); rescale(o.c2); rescale(o.c3);
    rescale(o.c4); rescale(o.c5); rescale(o.c6); rescale(o.c7);

    /* Pack P[16, 16] directly into mma A-fragment registers (ZERO shuffles, ZERO SMEM!) */
    const __nv_bfloat162 pb0 = __float22bfloat162_rn(make_float2(p00, p01));
    const __nv_bfloat162 pb1 = __float22bfloat162_rn(make_float2(p02, p03));
    const __nv_bfloat162 pb2 = __float22bfloat162_rn(make_float2(p10, p11));
    const __nv_bfloat162 pb3 = __float22bfloat162_rn(make_float2(p12, p13));
    const uint32_t pa0 = *(const uint32_t*)&pb0;
    const uint32_t pa1 = *(const uint32_t*)&pb1;
    const uint32_t pa2 = *(const uint32_t*)&pb2;
    const uint32_t pa3 = *(const uint32_t*)&pb3;

    /* 4. O[16, 64] += P[16, 16] @ V[16, 64] via 8x mma.sync.aligned.m16n8k16 (0 bank conflicts!) */
    const uint32_t d_base = dw * 64u + gid;
    auto mma_v = [&](uint32_t d_off, float c[4]) {
        const uint32_t* vrow = reinterpret_cast<const uint32_t*>(&s_vt[d_base + d_off][0]);
        const uint32_t b0 = vrow[tid4];
        const uint32_t b1 = vrow[tid4 + 4u];
        mma_m16n8k16_bf16_f32(c[0], c[1], c[2], c[3], pa0, pa1, pa2, pa3, b0, b1);
    };
    mma_v(0u,  o.c0); mma_v(8u,  o.c1); mma_v(16u, o.c2); mma_v(24u, o.c3);
    mma_v(32u, o.c4); mma_v(40u, o.c5); mma_v(48u, o.c6); mma_v(56u, o.c7);
}

/* Epilogue: store warp's [16, 64] O tile + m/l directly to split buffers. */
__device__ __forceinline__ void dspark_tc_store_split(
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    uint64_t sp_base,
    uint32_t Hq,
    uint32_t hq_base,
    uint32_t q_tok_off,
    uint32_t T_q,
    uint32_t mw,
    uint32_t dw,
    uint32_t gid,
    uint32_t tid4,
    float m_lo, float l_lo,
    float m_hi, float l_hi,
    const DSparkTcO& o)
{
    const uint32_t d_col_off = dw * 64u + tid4 * 2u;
    const uint32_t r_lo = mw * 16u + gid;
    if (r_lo < 24u) {
        const uint32_t tok = r_lo / 3u;
        const uint32_t g   = r_lo - tok * 3u;
        const uint32_t qt  = q_tok_off + tok;
        if (qt < T_q) {
            const uint64_t ml_idx = sp_base + (uint64_t)qt * Hq + (hq_base + g);
            if (dw == 0u && tid4 == 0u) {
                split_m[ml_idx] = (l_lo > 0.0f) ? (m_lo * kAttnLn2) : -FLT_MAX;
                split_l[ml_idx] = l_lo;
            }
            float* od = split_o + ml_idx * 128u + d_col_off;
            *(float2*)(od + 0u)  = make_float2(o.c0[0], o.c0[1]);
            *(float2*)(od + 8u)  = make_float2(o.c1[0], o.c1[1]);
            *(float2*)(od + 16u) = make_float2(o.c2[0], o.c2[1]);
            *(float2*)(od + 24u) = make_float2(o.c3[0], o.c3[1]);
            *(float2*)(od + 32u) = make_float2(o.c4[0], o.c4[1]);
            *(float2*)(od + 40u) = make_float2(o.c5[0], o.c5[1]);
            *(float2*)(od + 48u) = make_float2(o.c6[0], o.c6[1]);
            *(float2*)(od + 56u) = make_float2(o.c7[0], o.c7[1]);
        }
    }
    const uint32_t r_hi = r_lo + 8u;
    if (r_hi < 24u) {
        const uint32_t tok = r_hi / 3u;
        const uint32_t g   = r_hi - tok * 3u;
        const uint32_t qt  = q_tok_off + tok;
        if (qt < T_q) {
            const uint64_t ml_idx = sp_base + (uint64_t)qt * Hq + (hq_base + g);
            if (dw == 0u && tid4 == 0u) {
                split_m[ml_idx] = (l_hi > 0.0f) ? (m_hi * kAttnLn2) : -FLT_MAX;
                split_l[ml_idx] = l_hi;
            }
            float* od = split_o + ml_idx * 128u + d_col_off;
            *(float2*)(od + 0u)  = make_float2(o.c0[2], o.c0[3]);
            *(float2*)(od + 8u)  = make_float2(o.c1[2], o.c1[3]);
            *(float2*)(od + 16u) = make_float2(o.c2[2], o.c2[3]);
            *(float2*)(od + 24u) = make_float2(o.c3[2], o.c3[3]);
            *(float2*)(od + 32u) = make_float2(o.c4[2], o.c4[3]);
            *(float2*)(od + 40u) = make_float2(o.c5[2], o.c5[3]);
            *(float2*)(od + 48u) = make_float2(o.c6[2], o.c6[3]);
            *(float2*)(od + 56u) = make_float2(o.c7[2], o.c7[3]);
        }
    }
}

/* SM121 BF16 Tensor-Core Split-KV Bidirectional Block-8 GQA (24/8, D=128) Attention (BF16 KV).
 * Grid: (Hkv=8, max_splits), Block: 128 (4 warps = 2 M-tiles x 2 D-halves). */
__global__ void __launch_bounds__(128, 4)
dspark_attn_block8_splitkv_kernel(
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const DSparkDeviceParams* __restrict__ params,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t kv_slots,
    uint32_t max_splits,
    bool is_local)
{
    __shared__ __align__(16) uint32_t s_q[32][68];   /* 8.50 KiB */
    __shared__ __align__(16) uint32_t s_k[16][68];   /* 4.25 KiB */
    __shared__ __align__(16) uint16_t s_vt[128][18]; /* 4.50 KiB */

    const uint32_t hkv = blockIdx.x;
    const uint32_t sp  = blockIdx.y;

    const int32_t  C_raw      = params->pos;
    const uint32_t C          = (C_raw > 0) ? (uint32_t)C_raw : 0u;
    const uint32_t ctx_count  = (C > kv_slots) ? kv_slots : C;
    const uint32_t ctx_start  = (is_local && C > kv_slots) ? (C - kv_slots) : 0u;
    const uint32_t total_keys = ctx_count + DSPARK_BLOCK_SIZE;
    const uint32_t eff_splits = dspark_eff_attn_splits(total_keys, max_splits);
    if (sp >= eff_splits) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t mw      = warp_id >> 1;
    const uint32_t dw      = warp_id & 1u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const uint32_t q_dim   = Hq * 128u;
    const uint32_t kv_dim  = Hkv * 128u;
    const uint32_t hq_base = hkv * 3u;

    dspark_tc_load_q_smem(s_q, q, q_dim, hq_base, 0u, DSPARK_BLOCK_SIZE, tid);

    const uint32_t mask    = kv_slots - 1u;
    const uint32_t chunk   = (total_keys + eff_splits - 1u) / eff_splits;
    const uint32_t k_beg   = sp * chunk;
    const uint32_t k_end   = min(total_keys, k_beg + chunk);
    const uint32_t ctx_end = min(k_end, ctx_count);

    const bool evict = (!is_local && ctx_count > 4096u);
    const uint64_t l2_pol = evict ? l2_evict_first_policy() : 0ull;

    float m_lo = -FLT_MAX, l_lo = 0.0f, m_hi = -FLT_MAX, l_hi = 0.0f;
    DSparkTcO o;
    dspark_tc_zero_o(o);

    for (uint32_t kb = k_beg; kb < ctx_end; kb += 16u) {
        dspark_tc_load_kv16_bf16(s_k, s_vt, k_ctx, v_ctx, kb, ctx_end, ctx_start, mask,
                                 kv_dim, hkv, is_local, evict, l2_pol, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, min(16u, ctx_end - kb), mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
        __syncthreads();
    }

    const uint32_t tail_beg = max(k_beg, ctx_count);
    if (tail_beg < k_end) {
        dspark_tc_load_tail16_bf16(s_k, s_vt, nullptr, nullptr, k_blk, v_blk,
                                   tail_beg, k_end, ctx_count, 0u, kv_dim, hkv, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, k_end - tail_beg, mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
    }

    dspark_tc_store_split(split_m, split_l, split_o, (uint64_t)sp * DSPARK_BLOCK_SIZE * Hq,
                          Hq, hq_base, 0u, DSPARK_BLOCK_SIZE, mw, dw, gid, tid4,
                          m_lo, l_lo, m_hi, l_hi, o);
}

/* SM121 BF16 Tensor-Core Split-KV Attention (Layer-1 Group-32 FP8 E4M3 KV).
 * Dequantizes each FP8 K/V vector ONCE into SMEM across all 24 query rows (8 tok x 3 GQA)! */
__global__ void __launch_bounds__(128, 4)
dspark_attn_block8_splitkv_fp8_g32_kernel(
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_ctx_fp8,
    const uint8_t* __restrict__ v_ctx_fp8,
    const __half* __restrict__ k_ctx_scale,
    const __half* __restrict__ v_ctx_scale,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const DSparkDeviceParams* __restrict__ params,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t kv_slots,
    uint32_t max_splits)
{
    __shared__ __align__(16) uint32_t s_q[32][68];
    __shared__ __align__(16) uint32_t s_k[16][68];
    __shared__ __align__(16) uint16_t s_vt[128][18];

    const uint32_t hkv = blockIdx.x;
    const uint32_t sp  = blockIdx.y;

    const int32_t  C_raw      = params->pos;
    const uint32_t C          = (C_raw > 0) ? (uint32_t)C_raw : 0u;
    const uint32_t ctx_count  = (C > kv_slots) ? kv_slots : C;
    const uint32_t total_keys = ctx_count + DSPARK_BLOCK_SIZE;
    const uint32_t eff_splits = dspark_eff_attn_splits(total_keys, max_splits);
    if (sp >= eff_splits) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t mw      = warp_id >> 1;
    const uint32_t dw      = warp_id & 1u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const uint32_t q_dim   = Hq * 128u;
    const uint32_t kv_dim  = Hkv * 128u;
    const uint32_t hq_base = hkv * 3u;

    dspark_tc_load_q_smem(s_q, q, q_dim, hq_base, 0u, DSPARK_BLOCK_SIZE, tid);

    const uint32_t chunk   = (total_keys + eff_splits - 1u) / eff_splits;
    const uint32_t k_beg   = sp * chunk;
    const uint32_t k_end   = min(total_keys, k_beg + chunk);
    const uint32_t ctx_end = min(k_end, ctx_count);

    const bool evict = (ctx_count > 4096u);
    const uint64_t l2_pol = evict ? l2_evict_first_policy() : 0ull;

    float m_lo = -FLT_MAX, l_lo = 0.0f, m_hi = -FLT_MAX, l_hi = 0.0f;
    DSparkTcO o;
    dspark_tc_zero_o(o);

    for (uint32_t kb = k_beg; kb < ctx_end; kb += 16u) {
        dspark_tc_load_kv16_fp8_g32(s_k, s_vt, k_ctx_fp8, v_ctx_fp8, k_ctx_scale, v_ctx_scale,
                                    0ull, kb, ctx_end, Hkv, hkv, evict, l2_pol, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, min(16u, ctx_end - kb), mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
        __syncthreads();
    }

    const uint32_t tail_beg = max(k_beg, ctx_count);
    if (tail_beg < k_end) {
        dspark_tc_load_tail16_bf16(s_k, s_vt, nullptr, nullptr, k_blk, v_blk,
                                   tail_beg, k_end, ctx_count, 0u, kv_dim, hkv, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, k_end - tail_beg, mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
    }

    dspark_tc_store_split(split_m, split_l, split_o, (uint64_t)sp * DSPARK_BLOCK_SIZE * Hq,
                          Hq, hq_base, 0u, DSPARK_BLOCK_SIZE, mw, dw, gid, tid4,
                          m_lo, l_lo, m_hi, l_hi, o);
}

__global__ void __launch_bounds__(128)
dspark_attn_block8_merge_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    const DSparkDeviceParams* __restrict__ params,
    uint32_t Hq,
    uint32_t kv_slots,
    uint32_t max_splits)
{
    const uint32_t hq  = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t d   = threadIdx.x;

    const int32_t  C_raw      = params->pos;
    const uint32_t C          = (C_raw > 0) ? (uint32_t)C_raw : 0u;
    const uint32_t ctx_count  = (C > kv_slots) ? kv_slots : C;
    const uint32_t eff_splits = dspark_eff_attn_splits(ctx_count + DSPARK_BLOCK_SIZE, max_splits);

    float m_all = -FLT_MAX;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        const uint64_t idx = ((uint64_t)s * DSPARK_BLOCK_SIZE + tok) * Hq + hq;
        if (split_l[idx] > 0.0f) m_all = fmaxf(m_all, split_m[idx]);
    }

    float l_all = 0.0f;
    float o_acc = 0.0f;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        const uint64_t idx = ((uint64_t)s * DSPARK_BLOCK_SIZE + tok) * Hq + hq;
        const float ls = split_l[idx];
        if (ls > 0.0f) {
            const float w = expf(split_m[idx] - m_all);
            l_all += ls * w;
            o_acc = fmaf(w, split_o[idx * 128u + d], o_acc);
        }
    }
    out[(uint64_t)tok * (Hq * 128u) + hq * 128u + d] = __float2bfloat16_rn(o_acc / l_all);
}

/* ============================================================================
 * 5C. Chained 2-Step Block-2 Kernels (T_blk in {9, 16}, ZERO Committed KV Mutation)
 * ============================================================================ */

__global__ void __launch_bounds__(256)
dspark_prep_chain2_input_kernel(
    __nv_bfloat16* __restrict__ x_out, /* [T_blk, H] */
    const DSparkDeviceParams* __restrict__ params,
    const __nv_bfloat16* __restrict__ target_embed,
    const __nv_bfloat16* __restrict__ target_embed_norm,
    const __nv_bfloat16* __restrict__ mask_embed,
    bool joint16,
    uint32_t T_blk,
    uint32_t vocab_size,
    uint32_t H,
    float eps)
{
    __shared__ float s_u[kMaxHidden];
    __shared__ float s_red[8];

    const uint32_t tok = blockIdx.x;
    if (tok >= T_blk) return;
    __nv_bfloat16* dst = x_out + (uint64_t)tok * H;

    const bool is_tok = joint16 ? (tok < DSPARK_BLOCK_SIZE) : (tok == 0u);
    if (is_tok) {
        int32_t tid_val = joint16
            ? ((tok == 0u) ? params->anchor_token : params->draft_out[tok - 1u])
            : params->draft_out[DSPARK_NUM_DRAFT - 1u];
        if (tid_val < 0) tid_val = 0;
        if ((uint32_t)tid_val >= vocab_size) tid_val = (int32_t)(vocab_size - 1u);
        const __nv_bfloat16* emb = target_embed + (uint64_t)(uint32_t)tid_val * H;
        float sum_sq = 0.0f;
        for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
            const float v = __bfloat162float(emb[d]);
            s_u[d] = v;
            sum_sq += v * v;
        }
        const float total_sq = block_sum(sum_sq, s_red);
        const float inv_rms  = rsqrtf(total_sq / (float)H + eps);
        for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
            dst[d] = __float2bfloat16_rn(s_u[d] * inv_rms * __bfloat162float(target_embed_norm[d]));
        }
    } else {
        const uint4* src4 = (const uint4*)mask_embed;
        uint4* dst4 = (uint4*)dst;
        const uint32_t n4 = H >> 3;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    }
}

__global__ void __launch_bounds__(128)
dspark_qkv_split_norm_rope_chain_kernel(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const DSparkDeviceParams* __restrict__ params,
    DSparkRopeFreqs rope,
    uint32_t T_blk,
    int32_t pos_offset,
    uint32_t Hq,
    uint32_t Hkv,
    float eps)
{
    __shared__ float s_x[128];
    __shared__ float s_red[4];

    const uint32_t tok  = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t d    = threadIdx.x;
    if (tok >= T_blk) return;

    const uint32_t q_dim  = Hq * 128u;
    const uint32_t kv_dim = Hkv * 128u;
    const uint32_t stride = q_dim + 2u * kv_dim;
    const __nv_bfloat16* row = qkv_in + (uint64_t)tok * stride;

    if (head >= Hq + Hkv) {
        const uint32_t hv = head - (Hq + Hkv);
        v_out[(uint64_t)tok * kv_dim + hv * 128u + d] = row[q_dim + kv_dim + hv * 128u + d];
        return;
    }

    const bool is_q = (head < Hq);
    const uint32_t h_loc = is_q ? head : (head - Hq);
    const __nv_bfloat16* src = is_q ? (row + h_loc * 128u) : (row + q_dim + h_loc * 128u);
    const __nv_bfloat16* nw  = is_q ? q_norm : k_norm;
    __nv_bfloat16* dst       = is_q ? (q_out + (uint64_t)tok * q_dim + h_loc * 128u)
                                    : (k_out + (uint64_t)tok * kv_dim + h_loc * 128u);

    const float val = __bfloat162float(src[d]);
    const float total_sq = block_sum(val * val, s_red);
    const float inv_rms  = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
    s_x[d] = __bfloat162float(__float2bfloat16_rn(val * inv_rms * __bfloat162float(nw[d])));
    __syncthreads();

    if (d < 64u) {
        const float pos = (float)(params->pos + pos_offset + (int32_t)tok);
        const float lo  = s_x[d];
        const float hi  = s_x[d + 64u];
        float sv, cv;
        sincosf(pos * rope.freq[d], &sv, &cv);
        dst[d]       = __float2bfloat16_rn(lo * cv - hi * sv);
        dst[d + 64u] = __float2bfloat16_rn(hi * cv + lo * sv);
    }
}

__global__ void __launch_bounds__(128, 4)
dspark_attn_block_splitkv_chain_kernel(
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_uncomm,
    const __nv_bfloat16* __restrict__ v_uncomm,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const DSparkDeviceParams* __restrict__ params,
    uint32_t T_q,
    uint32_t uncomm_count,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t kv_slots,
    uint32_t max_splits,
    bool is_local)
{
    __shared__ __align__(16) uint32_t s_q[32][68];
    __shared__ __align__(16) uint32_t s_k[16][68];
    __shared__ __align__(16) uint16_t s_vt[128][18];

    const uint32_t hkv = blockIdx.x;
    const uint32_t sp  = blockIdx.y;
    const uint32_t qb  = blockIdx.z;

    const int32_t  C_raw      = params->pos;
    const uint32_t C          = (C_raw > 0) ? (uint32_t)C_raw : 0u;
    const uint32_t ctx_cap    = (is_local && kv_slots > uncomm_count) ? (kv_slots - uncomm_count) : kv_slots;
    const uint32_t ctx_count  = (C > ctx_cap) ? ctx_cap : C;
    const uint32_t ctx_start  = (is_local && C > ctx_cap) ? (C - ctx_cap) : 0u;
    const uint32_t total_keys = ctx_count + uncomm_count + T_q;
    const uint32_t eff_splits = dspark_eff_attn_splits(total_keys, max_splits);
    if (sp >= eff_splits) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t mw      = warp_id >> 1;
    const uint32_t dw      = warp_id & 1u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const uint32_t q_dim   = Hq * 128u;
    const uint32_t kv_dim  = Hkv * 128u;
    const uint32_t hq_base = hkv * 3u;

    dspark_tc_load_q_smem(s_q, q, q_dim, hq_base, qb * 8u, T_q, tid);

    const uint32_t mask    = kv_slots - 1u;
    const uint32_t chunk   = (total_keys + eff_splits - 1u) / eff_splits;
    const uint32_t k_beg   = sp * chunk;
    const uint32_t k_end   = min(total_keys, k_beg + chunk);
    const uint32_t ctx_end = min(k_end, ctx_count);

    const bool evict = (!is_local && ctx_count > 4096u);
    const uint64_t l2_pol = evict ? l2_evict_first_policy() : 0ull;

    float m_lo = -FLT_MAX, l_lo = 0.0f, m_hi = -FLT_MAX, l_hi = 0.0f;
    DSparkTcO o;
    dspark_tc_zero_o(o);

    for (uint32_t kb = k_beg; kb < ctx_end; kb += 16u) {
        dspark_tc_load_kv16_bf16(s_k, s_vt, k_ctx, v_ctx, kb, ctx_end, ctx_start, mask,
                                 kv_dim, hkv, is_local, evict, l2_pol, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, min(16u, ctx_end - kb), mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
        __syncthreads();
    }

    const uint32_t tail_beg = max(k_beg, ctx_count);
    for (uint32_t kb = tail_beg; kb < k_end; kb += 16u) {
        dspark_tc_load_tail16_bf16(s_k, s_vt, k_uncomm, v_uncomm, k_blk, v_blk,
                                   kb, k_end, ctx_count, uncomm_count, kv_dim, hkv, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, min(16u, k_end - kb), mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
        __syncthreads();
    }

    dspark_tc_store_split(split_m, split_l, split_o, (uint64_t)sp * T_q * Hq,
                          Hq, hq_base, qb * 8u, T_q, mw, dw, gid, tid4,
                          m_lo, l_lo, m_hi, l_hi, o);
}

/* Chained-16 Layer-1 Group-32 FP8 E4M3 SM121 BF16 Tensor-Core Split-KV Attention. */
__global__ void __launch_bounds__(128, 4)
dspark_attn_block_splitkv_chain_fp8_g32_kernel(
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_ctx_fp8,
    const uint8_t* __restrict__ v_ctx_fp8,
    const __half* __restrict__ k_ctx_scale,
    const __half* __restrict__ v_ctx_scale,
    const __nv_bfloat16* __restrict__ k_uncomm,
    const __nv_bfloat16* __restrict__ v_uncomm,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const DSparkDeviceParams* __restrict__ params,
    uint32_t T_q,
    uint32_t uncomm_count,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t kv_slots,
    uint32_t max_splits)
{
    __shared__ __align__(16) uint32_t s_q[32][68];
    __shared__ __align__(16) uint32_t s_k[16][68];
    __shared__ __align__(16) uint16_t s_vt[128][18];

    const uint32_t hkv = blockIdx.x;
    const uint32_t sp  = blockIdx.y;
    const uint32_t qb  = blockIdx.z;

    const int32_t  C_raw      = params->pos;
    const uint32_t C          = (C_raw > 0) ? (uint32_t)C_raw : 0u;
    const uint32_t ctx_count  = (C > kv_slots) ? kv_slots : C;
    const uint32_t total_keys = ctx_count + uncomm_count + T_q;
    const uint32_t eff_splits = dspark_eff_attn_splits(total_keys, max_splits);
    if (sp >= eff_splits) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t mw      = warp_id >> 1;
    const uint32_t dw      = warp_id & 1u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const uint32_t q_dim   = Hq * 128u;
    const uint32_t kv_dim  = Hkv * 128u;
    const uint32_t hq_base = hkv * 3u;

    dspark_tc_load_q_smem(s_q, q, q_dim, hq_base, qb * 8u, T_q, tid);

    const uint32_t chunk   = (total_keys + eff_splits - 1u) / eff_splits;
    const uint32_t k_beg   = sp * chunk;
    const uint32_t k_end   = min(total_keys, k_beg + chunk);
    const uint32_t ctx_end = min(k_end, ctx_count);

    const bool evict = (ctx_count > 4096u);
    const uint64_t l2_pol = evict ? l2_evict_first_policy() : 0ull;

    float m_lo = -FLT_MAX, l_lo = 0.0f, m_hi = -FLT_MAX, l_hi = 0.0f;
    DSparkTcO o;
    dspark_tc_zero_o(o);

    for (uint32_t kb = k_beg; kb < ctx_end; kb += 16u) {
        dspark_tc_load_kv16_fp8_g32(s_k, s_vt, k_ctx_fp8, v_ctx_fp8, k_ctx_scale, v_ctx_scale,
                                    0ull, kb, ctx_end, Hkv, hkv, evict, l2_pol, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, min(16u, ctx_end - kb), mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
        __syncthreads();
    }

    const uint32_t tail_beg = max(k_beg, ctx_count);
    for (uint32_t kb = tail_beg; kb < k_end; kb += 16u) {
        dspark_tc_load_tail16_bf16(s_k, s_vt, k_uncomm, v_uncomm, k_blk, v_blk,
                                   kb, k_end, ctx_count, uncomm_count, kv_dim, hkv, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, min(16u, k_end - kb), mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
        __syncthreads();
    }

    dspark_tc_store_split(split_m, split_l, split_o, (uint64_t)sp * T_q * Hq,
                          Hq, hq_base, qb * 8u, T_q, mw, dw, gid, tid4,
                          m_lo, l_lo, m_hi, l_hi, o);
}

__global__ void __launch_bounds__(128)
dspark_attn_block_merge_chain_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    const DSparkDeviceParams* __restrict__ params,
    uint32_t T_q,
    uint32_t uncomm_count,
    uint32_t Hq,
    uint32_t kv_slots,
    uint32_t max_splits,
    bool is_local)
{
    const uint32_t hq  = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t d   = threadIdx.x;
    if (tok >= T_q) return;

    const int32_t  C_raw      = params->pos;
    const uint32_t C          = (C_raw > 0) ? (uint32_t)C_raw : 0u;
    const uint32_t ctx_cap    = (is_local && kv_slots > uncomm_count) ? (kv_slots - uncomm_count) : kv_slots;
    const uint32_t ctx_count  = (C > ctx_cap) ? ctx_cap : C;
    const uint32_t eff_splits = dspark_eff_attn_splits(ctx_count + uncomm_count + T_q, max_splits);

    float m_all = -FLT_MAX;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        const uint64_t idx = ((uint64_t)s * T_q + tok) * Hq + hq;
        if (split_l[idx] > 0.0f) m_all = fmaxf(m_all, split_m[idx]);
    }

    float l_all = 0.0f;
    float o_acc = 0.0f;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        const uint64_t idx = ((uint64_t)s * T_q + tok) * Hq + hq;
        const float ls = split_l[idx];
        if (ls > 0.0f) {
            const float w = expf(split_m[idx] - m_all);
            l_all += ls * w;
            o_acc = fmaf(w, split_o[idx * 128u + d], o_acc);
        }
    }
    out[(uint64_t)tok * (Hq * 128u) + hq * 128u + d] = __float2bfloat16_rn(o_acc / l_all);
}

/* ============================================================================
 * 5B. Batched Multi-Slot Draft Transformer & Attention Kernels (B >= 1)
 * ============================================================================ */

__global__ void __launch_bounds__(256)
dspark_prep_block_input_batch_kernel(
    __nv_bfloat16* __restrict__ x_out, /* [B * 8, H] */
    const int32_t* __restrict__ d_anchor_tokens, /* [B] */
    const __nv_bfloat16* __restrict__ target_embed,
    const __nv_bfloat16* __restrict__ target_embed_norm,
    const __nv_bfloat16* __restrict__ mask_embed,
    uint32_t B,
    uint32_t vocab_size,
    uint32_t H,
    float eps)
{
    __shared__ float s_u[kMaxHidden];
    __shared__ float s_red[8];

    const uint32_t tok = blockIdx.x; /* 0..7 */
    const uint32_t b   = blockIdx.y; /* 0..B-1 */
    if (tok >= DSPARK_BLOCK_SIZE || b >= B) return;
    __nv_bfloat16* dst = x_out + ((uint64_t)b * DSPARK_BLOCK_SIZE + tok) * H;

    if (tok == 0u) {
        int32_t aid = d_anchor_tokens[b];
        if (aid < 0) aid = 0;
        if ((uint32_t)aid >= vocab_size) aid = (int32_t)(vocab_size - 1u);
        const __nv_bfloat16* emb = target_embed + (uint64_t)(uint32_t)aid * H;
        float sum_sq = 0.0f;
        for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
            const float v = __bfloat162float(emb[d]);
            s_u[d] = v;
            sum_sq += v * v;
        }
        const float total_sq = block_sum(sum_sq, s_red);
        const float inv_rms  = rsqrtf(total_sq / (float)H + eps);
        for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
            dst[d] = __float2bfloat16_rn(s_u[d] * inv_rms * __bfloat162float(target_embed_norm[d]));
        }
    } else {
        const uint4* src4 = (const uint4*)mask_embed;
        uint4* dst4 = (uint4*)dst;
        const uint32_t n4 = H >> 3;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    }
}

__global__ void __launch_bounds__(256)
dspark_rmsnorm_rows_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ in,
    const __nv_bfloat16* __restrict__ weight,
    uint32_t T,
    uint32_t H,
    float eps)
{
    __shared__ float s_red[8];

    const uint32_t tok = blockIdx.x;
    if (tok >= T) return;
    const __nv_bfloat16* x = in  + (uint64_t)tok * H;
    __nv_bfloat16* y       = out + (uint64_t)tok * H;

    if ((H & 7u) == 0u && H <= 4096u) {
        const uint32_t n4 = H >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        const uint4* w4 = reinterpret_cast<const uint4*>(weight);
        uint4*       y4 = reinterpret_cast<uint4*>(y);

        auto sum_sq_u4 = [](uint4 v) -> float {
            float s = 0.0f;
            float a = bf16x2_lo_f32(v.x), b = bf16x2_hi_f32(v.x); s = fmaf(a, a, fmaf(b, b, s));
            a = bf16x2_lo_f32(v.y); b = bf16x2_hi_f32(v.y);       s = fmaf(a, a, fmaf(b, b, s));
            a = bf16x2_lo_f32(v.z); b = bf16x2_hi_f32(v.z);       s = fmaf(a, a, fmaf(b, b, s));
            a = bf16x2_lo_f32(v.w); b = bf16x2_hi_f32(v.w);       s = fmaf(a, a, fmaf(b, b, s));
            return s;
        };
        auto pack_bf16x2 = [](float lo, float hi) -> uint32_t {
            const __nv_bfloat16 b0 = __float2bfloat16_rn(lo);
            const __nv_bfloat16 b1 = __float2bfloat16_rn(hi);
            uint16_t u0, u1;
            memcpy(&u0, &b0, 2);
            memcpy(&u1, &b1, 2);
            return (uint32_t)u0 | ((uint32_t)u1 << 16);
        };
        auto scale_u4 = [&](uint4 xv, uint4 wv, float inv) -> uint4 {
            uint4 r;
            r.x = pack_bf16x2(bf16x2_lo_f32(xv.x) * inv * bf16x2_lo_f32(wv.x),
                              bf16x2_hi_f32(xv.x) * inv * bf16x2_hi_f32(wv.x));
            r.y = pack_bf16x2(bf16x2_lo_f32(xv.y) * inv * bf16x2_lo_f32(wv.y),
                              bf16x2_hi_f32(xv.y) * inv * bf16x2_hi_f32(wv.y));
            r.z = pack_bf16x2(bf16x2_lo_f32(xv.z) * inv * bf16x2_lo_f32(wv.z),
                              bf16x2_hi_f32(xv.z) * inv * bf16x2_hi_f32(wv.z));
            r.w = pack_bf16x2(bf16x2_lo_f32(xv.w) * inv * bf16x2_lo_f32(wv.w),
                              bf16x2_hi_f32(xv.w) * inv * bf16x2_hi_f32(wv.w));
            return r;
        };

        const uint32_t i0 = threadIdx.x;
        const uint32_t i1 = i0 + 256u;
        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), wv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 xv1 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);
        float sum_sq = 0.0f;
        if (i0 < n4) { xv0 = x4[i0]; wv0 = w4[i0]; sum_sq += sum_sq_u4(xv0); }
        if (i1 < n4) { xv1 = x4[i1]; wv1 = w4[i1]; sum_sq += sum_sq_u4(xv1); }
        const float total_sq = block_sum(sum_sq, s_red);
        const float inv_rms  = rsqrtf(total_sq / (float)H + eps);
        if (i0 < n4) y4[i0] = scale_u4(xv0, wv0, inv_rms);
        if (i1 < n4) y4[i1] = scale_u4(xv1, wv1, inv_rms);
        return;
    }

    float sum_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = __bfloat162float(x[d]);
        sum_sq += v * v;
    }
    const float total_sq = block_sum(sum_sq, s_red);
    const float inv_rms  = rsqrtf(total_sq / (float)H + eps);
    for (uint32_t d = threadIdx.x; d < H; d += blockDim.x) {
        y[d] = __float2bfloat16_rn(__bfloat162float(x[d]) * inv_rms * __bfloat162float(weight[d]));
    }
}

__global__ void __launch_bounds__(256)
dspark_res_add_rmsnorm_rows_kernel(
    __nv_bfloat16* __restrict__ res_io,
    __nv_bfloat16* __restrict__ norm_out,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ weight,
    uint32_t T,
    uint32_t H,
    float eps)
{
    __shared__ float s_u[kMaxHidden];
    __shared__ float s_red[8];

    const uint32_t tok = blockIdx.x;
    if (tok >= T) return;
    __nv_bfloat16* r       = res_io   + (uint64_t)tok * H;
    __nv_bfloat16* y       = norm_out + (uint64_t)tok * H;
    const __nv_bfloat16* d = delta    + (uint64_t)tok * H;

    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        const __nv_bfloat16 u_bf = __float2bfloat16_rn(__bfloat162float(r[i]) + __bfloat162float(d[i]));
        r[i] = u_bf;
        const float v = __bfloat162float(u_bf);
        s_u[i] = v;
        sum_sq += v * v;
    }
    const float total_sq = block_sum(sum_sq, s_red);
    const float inv_rms  = rsqrtf(total_sq / (float)H + eps);
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        y[i] = __float2bfloat16_rn(s_u[i] * inv_rms * __bfloat162float(weight[i]));
    }
}

__global__ void __launch_bounds__(256)
dspark_swiglu_rows_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate_up, /* [T, 2 * I] */
    uint32_t T,
    uint32_t I)
{
    const uint32_t tok = blockIdx.y;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= T || idx >= I) return;
    const __nv_bfloat16* row = gate_up + (uint64_t)tok * (2u * I);
    const float g = __bfloat162float(row[idx]);
    const float u = __bfloat162float(row[I + idx]);
    out[(uint64_t)tok * I + idx] = __float2bfloat16_rn(dev_silu(g) * u);
}

__global__ void __launch_bounds__(128)
dspark_qkv_split_norm_rope_batch_kernel(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const __nv_bfloat16* __restrict__ qkv_in, /* [B * 8, q_dim + 2*kv_dim] */
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const int32_t* __restrict__ d_start_positions, /* [B] */
    DSparkRopeFreqs rope,
    uint32_t B,
    uint32_t Hq,
    uint32_t Hkv,
    float eps)
{
    __shared__ float s_x[128];
    __shared__ float s_red[4];

    const uint32_t tok  = blockIdx.x; /* 0..7 */
    const uint32_t head = blockIdx.y; /* 0..Hq+2*Hkv-1 */
    const uint32_t b    = blockIdx.z; /* 0..B-1 */
    const uint32_t d    = threadIdx.x;
    if (b >= B) return;

    const uint32_t q_dim   = Hq * 128u;
    const uint32_t kv_dim  = Hkv * 128u;
    const uint32_t stride  = q_dim + 2u * kv_dim;
    const uint64_t row_idx = (uint64_t)b * DSPARK_BLOCK_SIZE + tok;
    const __nv_bfloat16* row = qkv_in + row_idx * stride;

    if (head >= Hq + Hkv) {
        const uint32_t hv = head - (Hq + Hkv);
        v_out[row_idx * kv_dim + hv * 128u + d] = row[q_dim + kv_dim + hv * 128u + d];
        return;
    }

    const bool is_q = (head < Hq);
    const uint32_t h_loc = is_q ? head : (head - Hq);
    const __nv_bfloat16* src = is_q ? (row + h_loc * 128u) : (row + q_dim + h_loc * 128u);
    const __nv_bfloat16* nw  = is_q ? q_norm : k_norm;
    __nv_bfloat16* dst       = is_q ? (q_out + row_idx * q_dim + h_loc * 128u)
                                    : (k_out + row_idx * kv_dim + h_loc * 128u);

    const float val = __bfloat162float(src[d]);
    const float total_sq = block_sum(val * val, s_red);
    const float inv_rms  = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
    s_x[d] = __bfloat162float(__float2bfloat16_rn(val * inv_rms * __bfloat162float(nw[d])));
    __syncthreads();

    if (d < 64u) {
        const float pos = (float)(d_start_positions[b] + (int32_t)tok);
        const float lo  = s_x[d];
        const float hi  = s_x[d + 64u];
        float sv, cv;
        sincosf(pos * rope.freq[d], &sv, &cv);
        dst[d]       = __float2bfloat16_rn(lo * cv - hi * sv);
        dst[d + 64u] = __float2bfloat16_rn(hi * cv + lo * sv);
    }
}

/* Batched SM121 BF16 Tensor-Core Split-KV Attention across B independent slots (BF16 KV). */
__global__ void __launch_bounds__(128, 4)
dspark_attn_block8_splitkv_batch_kernel(
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    const __nv_bfloat16* __restrict__ q_batch,
    const __nv_bfloat16* __restrict__ k_ctx_pool,
    const __nv_bfloat16* __restrict__ v_ctx_pool,
    const __nv_bfloat16* __restrict__ k_blk_batch,
    const __nv_bfloat16* __restrict__ v_blk_batch,
    const uint32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_start_positions,
    uint32_t B,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t kv_slots,
    uint32_t max_splits,
    bool is_local)
{
    __shared__ __align__(16) uint32_t s_q[32][68];
    __shared__ __align__(16) uint32_t s_k[16][68];
    __shared__ __align__(16) uint16_t s_vt[128][18];

    const uint32_t hkv = blockIdx.x;
    const uint32_t sp  = blockIdx.y;
    const uint32_t b   = blockIdx.z;
    if (b >= B) return;

    const int32_t  C_raw      = d_start_positions[b];
    const uint32_t C          = (C_raw > 0) ? (uint32_t)C_raw : 0u;
    const uint32_t ctx_count  = (C > kv_slots) ? kv_slots : C;
    const uint32_t ctx_start  = (is_local && C > kv_slots) ? (C - kv_slots) : 0u;
    const uint32_t total_keys = ctx_count + DSPARK_BLOCK_SIZE;
    const uint32_t eff_splits = dspark_eff_attn_splits(total_keys, max_splits);
    if (sp >= eff_splits) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t mw      = warp_id >> 1;
    const uint32_t dw      = warp_id & 1u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const uint32_t q_dim   = Hq * 128u;
    const uint32_t kv_dim  = Hkv * 128u;
    const uint32_t hq_base = hkv * 3u;

    const uint32_t sid = d_slot_ids[b];
    const __nv_bfloat16* q     = q_batch     + (uint64_t)b * DSPARK_BLOCK_SIZE * q_dim;
    const __nv_bfloat16* k_blk = k_blk_batch + (uint64_t)b * DSPARK_BLOCK_SIZE * kv_dim;
    const __nv_bfloat16* v_blk = v_blk_batch + (uint64_t)b * DSPARK_BLOCK_SIZE * kv_dim;
    const __nv_bfloat16* k_ctx = k_ctx_pool  + (uint64_t)sid * kv_slots * kv_dim;
    const __nv_bfloat16* v_ctx = v_ctx_pool  + (uint64_t)sid * kv_slots * kv_dim;

    dspark_tc_load_q_smem(s_q, q, q_dim, hq_base, 0u, DSPARK_BLOCK_SIZE, tid);

    const uint32_t mask    = kv_slots - 1u;
    const uint32_t chunk   = (total_keys + eff_splits - 1u) / eff_splits;
    const uint32_t k_beg   = sp * chunk;
    const uint32_t k_end   = min(total_keys, k_beg + chunk);
    const uint32_t ctx_end = min(k_end, ctx_count);

    const bool evict = (!is_local && ctx_count > 4096u);
    const uint64_t l2_pol = evict ? l2_evict_first_policy() : 0ull;

    float m_lo = -FLT_MAX, l_lo = 0.0f, m_hi = -FLT_MAX, l_hi = 0.0f;
    DSparkTcO o;
    dspark_tc_zero_o(o);

    for (uint32_t kb = k_beg; kb < ctx_end; kb += 16u) {
        dspark_tc_load_kv16_bf16(s_k, s_vt, k_ctx, v_ctx, kb, ctx_end, ctx_start, mask,
                                 kv_dim, hkv, is_local, evict, l2_pol, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, min(16u, ctx_end - kb), mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
        __syncthreads();
    }

    const uint32_t tail_beg = max(k_beg, ctx_count);
    if (tail_beg < k_end) {
        dspark_tc_load_tail16_bf16(s_k, s_vt, nullptr, nullptr, k_blk, v_blk,
                                   tail_beg, k_end, ctx_count, 0u, kv_dim, hkv, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, k_end - tail_beg, mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
    }

    const uint64_t b_stride = (uint64_t)max_splits * DSPARK_BLOCK_SIZE * Hq;
    const uint64_t sp_base  = (uint64_t)b * b_stride + (uint64_t)sp * DSPARK_BLOCK_SIZE * Hq;
    dspark_tc_store_split(split_m, split_l, split_o, sp_base,
                          Hq, hq_base, 0u, DSPARK_BLOCK_SIZE, mw, dw, gid, tid4,
                          m_lo, l_lo, m_hi, l_hi, o);
}

/* Batched Layer-1 Group-32 FP8 E4M3 SM121 BF16 Tensor-Core Split-KV Attention across B slots. */
__global__ void __launch_bounds__(128, 4)
dspark_attn_block8_splitkv_batch_fp8_g32_kernel(
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    const __nv_bfloat16* __restrict__ q_batch,
    const uint8_t* __restrict__ k_ctx_fp8_pool,
    const uint8_t* __restrict__ v_ctx_fp8_pool,
    const __half* __restrict__ k_ctx_scale_pool,
    const __half* __restrict__ v_ctx_scale_pool,
    const __nv_bfloat16* __restrict__ k_blk_batch,
    const __nv_bfloat16* __restrict__ v_blk_batch,
    const uint32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_start_positions,
    uint32_t B,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t kv_slots,
    uint32_t max_splits)
{
    __shared__ __align__(16) uint32_t s_q[32][68];
    __shared__ __align__(16) uint32_t s_k[16][68];
    __shared__ __align__(16) uint16_t s_vt[128][18];

    const uint32_t hkv = blockIdx.x;
    const uint32_t sp  = blockIdx.y;
    const uint32_t b   = blockIdx.z;
    if (b >= B) return;

    const int32_t  C_raw      = d_start_positions[b];
    const uint32_t C          = (C_raw > 0) ? (uint32_t)C_raw : 0u;
    const uint32_t ctx_count  = (C > kv_slots) ? kv_slots : C;
    const uint32_t total_keys = ctx_count + DSPARK_BLOCK_SIZE;
    const uint32_t eff_splits = dspark_eff_attn_splits(total_keys, max_splits);
    if (sp >= eff_splits) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t mw      = warp_id >> 1;
    const uint32_t dw      = warp_id & 1u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const uint32_t q_dim   = Hq * 128u;
    const uint32_t kv_dim  = Hkv * 128u;
    const uint32_t hq_base = hkv * 3u;

    const uint32_t sid = d_slot_ids[b];
    const uint64_t slot_head_base = (uint64_t)sid * kv_slots * Hkv;
    const __nv_bfloat16* q     = q_batch     + (uint64_t)b * DSPARK_BLOCK_SIZE * q_dim;
    const __nv_bfloat16* k_blk = k_blk_batch + (uint64_t)b * DSPARK_BLOCK_SIZE * kv_dim;
    const __nv_bfloat16* v_blk = v_blk_batch + (uint64_t)b * DSPARK_BLOCK_SIZE * kv_dim;

    dspark_tc_load_q_smem(s_q, q, q_dim, hq_base, 0u, DSPARK_BLOCK_SIZE, tid);

    const uint32_t chunk   = (total_keys + eff_splits - 1u) / eff_splits;
    const uint32_t k_beg   = sp * chunk;
    const uint32_t k_end   = min(total_keys, k_beg + chunk);
    const uint32_t ctx_end = min(k_end, ctx_count);

    const bool evict = (ctx_count > 4096u);
    const uint64_t l2_pol = evict ? l2_evict_first_policy() : 0ull;

    float m_lo = -FLT_MAX, l_lo = 0.0f, m_hi = -FLT_MAX, l_hi = 0.0f;
    DSparkTcO o;
    dspark_tc_zero_o(o);

    for (uint32_t kb = k_beg; kb < ctx_end; kb += 16u) {
        dspark_tc_load_kv16_fp8_g32(s_k, s_vt, k_ctx_fp8_pool, v_ctx_fp8_pool,
                                    k_ctx_scale_pool, v_ctx_scale_pool,
                                    slot_head_base, kb, ctx_end, Hkv, hkv, evict, l2_pol, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, min(16u, ctx_end - kb), mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
        __syncthreads();
    }

    const uint32_t tail_beg = max(k_beg, ctx_count);
    if (tail_beg < k_end) {
        dspark_tc_load_tail16_bf16(s_k, s_vt, nullptr, nullptr, k_blk, v_blk,
                                   tail_beg, k_end, ctx_count, 0u, kv_dim, hkv, tid);
        __syncthreads();
        dspark_tc_attn_step16(s_q, s_k, s_vt, k_end - tail_beg, mw, dw, gid, tid4,
                              m_lo, l_lo, m_hi, l_hi, o);
    }

    const uint64_t b_stride = (uint64_t)max_splits * DSPARK_BLOCK_SIZE * Hq;
    const uint64_t sp_base  = (uint64_t)b * b_stride + (uint64_t)sp * DSPARK_BLOCK_SIZE * Hq;
    dspark_tc_store_split(split_m, split_l, split_o, sp_base,
                          Hq, hq_base, 0u, DSPARK_BLOCK_SIZE, mw, dw, gid, tid4,
                          m_lo, l_lo, m_hi, l_hi, o);
}

__global__ void __launch_bounds__(128)
dspark_attn_block8_merge_batch_kernel(
    __nv_bfloat16* __restrict__ out_batch,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    const int32_t* __restrict__ d_start_positions,
    uint32_t B,
    uint32_t Hq,
    uint32_t kv_slots,
    uint32_t max_splits)
{
    const uint32_t hq  = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t b   = blockIdx.z;
    const uint32_t d   = threadIdx.x;
    if (b >= B) return;

    const int32_t  C_raw      = d_start_positions[b];
    const uint32_t C          = (C_raw > 0) ? (uint32_t)C_raw : 0u;
    const uint32_t ctx_count  = (C > kv_slots) ? kv_slots : C;
    const uint32_t eff_splits = dspark_eff_attn_splits(ctx_count + DSPARK_BLOCK_SIZE, max_splits);

    const uint64_t b_stride = (uint64_t)max_splits * DSPARK_BLOCK_SIZE * Hq;
    const uint64_t b_off    = (uint64_t)b * b_stride;

    float m_all = -FLT_MAX;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        const uint64_t idx = b_off + ((uint64_t)s * DSPARK_BLOCK_SIZE + tok) * Hq + hq;
        if (split_l[idx] > 0.0f) m_all = fmaxf(m_all, split_m[idx]);
    }

    float l_all = 0.0f;
    float o_acc = 0.0f;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        const uint64_t idx = b_off + ((uint64_t)s * DSPARK_BLOCK_SIZE + tok) * Hq + hq;
        const float ls = split_l[idx];
        if (ls > 0.0f) {
            const float w = expf(split_m[idx] - m_all);
            l_all += ls * w;
            o_acc = fmaf(w, split_o[idx * 128u + d], o_acc);
        }
    }
    const uint64_t row_idx = (uint64_t)b * DSPARK_BLOCK_SIZE + tok;
    out_batch[row_idx * (Hq * 128u) + hq * 128u + d] = __float2bfloat16_rn(o_acc / l_all);
}

/* ============================================================================
 * 6. SM121 Native BF16-TC FP8_ROW & NVFP4 GEMV Kernels (Zero Spills!)
 *    All Inkling-2-Mini DSpark K dims (2304, 3072, 9216) are exact multiples of
 *    768 (= 3 * 256), so K_WARPS = 3 gives 100% balanced warps + ZERO syncs in K!
 * ============================================================================ */

__device__ __forceinline__ void dspark_fp8_mma_step4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t w0, uint32_t w1,
    const uint2 (&s_x)[8][33], uint32_t g, uint32_t t, uint32_t p)
{
    uint32_t a0, a2, a1, a3;
    e4m3x4_to_bf16x2x2_sm121(w0, a0, a2);
    e4m3x4_to_bf16x2x2_sm121(w1, a1, a3);
    const uint2 xv = s_x[g][t * 8u + p];
    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
}

template <bool ADD_RESIDUAL>
__global__ void __launch_bounds__(96)
dspark_fp8_gemv_tc_kw3_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ residual,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ uint2 s_x[3][8][33];   /* 6.34 KiB */
    __shared__ float s_red[3][16][8]; /* 1.54 KiB */

    const uint32_t t0 = blockIdx.y * 8u;
    if (t0 >= T) return;
    const uint32_t nt = min(8u, T - t0);
    x   += (uint64_t)t0 * K;
    out += (uint64_t)t0 * N;
    if (ADD_RESIDUAL) residual += (uint64_t)t0 * N;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5; /* 0..2 */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 128u; k0 < K; k0 += 384u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) {
            const uint8_t* p0 = w_data + (uint64_t)r0 * K + k_lane;
            if (evict) ld_evict_first_256b_u8(p0, pol, w0a, w0b);
            else       ld_stream_256b_u8(p0, w0a, w0b);
        }
        if (valid_r1) {
            const uint8_t* p1 = w_data + (uint64_t)r1 * K + k_lane;
            if (evict) ld_evict_first_256b_u8(p1, pol, w1a, w1b);
            else       ld_stream_256b_u8(p1, w1a, w1b);
        }
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            s_x[kw][tok][c] = (tok < nt)
                ? *(const uint2*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint2(0u, 0u);
        }
        __syncwarp();
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0a.x, w1a.x, s_x[kw], g, t, 0u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0a.y, w1a.y, s_x[kw], g, t, 1u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0a.z, w1a.z, s_x[kw], g, t, 2u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0a.w, w1a.w, s_x[kw], g, t, 3u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0b.x, w1b.x, s_x[kw], g, t, 4u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0b.y, w1b.y, s_x[kw], g, t, 5u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0b.z, w1b.z, s_x[kw], g, t, 6u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0b.w, w1b.w, s_x[kw], g, t, 7u);
        __syncwarp();
    }

    s_red[kw][g][2u * t]           = d0;
    s_red[kw][g][2u * t + 1u]      = d1;
    s_red[kw][g + 8u][2u * t]      = d2;
    s_red[kw][g + 8u][2u * t + 1u] = d3;
    __syncthreads();

    for (uint32_t idx = tid; idx < 128u; idx += 96u) {
        const uint32_t r_loc = idx >> 3;
        const uint32_t tok   = idx & 7u;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < nt) {
            const float sc = evict ? dspark_ld_f32_hint(w_scales + r, pol) : w_scales[r];
            float val = (s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok]) * sc;
            if (ADD_RESIDUAL) val += __bfloat162float(residual[(uint64_t)tok * N + r]);
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(val);
        }
    }
}

__global__ void __launch_bounds__(96)
dspark_fp8_gate_up_swiglu_tc_kw3_kernel(
    __nv_bfloat16* __restrict__ mlp_mid_out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t inter, uint32_t K)
{
    __shared__ uint2 s_x[3][8][33];   /* 6.34 KiB */
    __shared__ float s_rg[3][16][8];  /* 1.54 KiB */
    __shared__ float s_ru[3][16][8];  /* 1.54 KiB */

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < inter);
    const bool valid_r1 = (r1 < inter);
    const uint32_t u0 = r0 + inter;
    const uint32_t u1 = r1 + inter;

    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 128u; k0 < K; k0 += 384u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 g0a = make_uint4(0u, 0u, 0u, 0u), g0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 g1a = make_uint4(0u, 0u, 0u, 0u), g1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_lane, pol, g0a, g0b);
        if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_lane, pol, g1a, g1b);

        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            s_x[kw][tok][c] = (tok < T)
                ? *(const uint2*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint2(0u, 0u);
        }
        __syncwarp();
        dspark_fp8_mma_step4(dg0, dg1, dg2, dg3, g0a.x, g1a.x, s_x[kw], g, t, 0u);
        dspark_fp8_mma_step4(dg0, dg1, dg2, dg3, g0a.y, g1a.y, s_x[kw], g, t, 1u);
        dspark_fp8_mma_step4(dg0, dg1, dg2, dg3, g0a.z, g1a.z, s_x[kw], g, t, 2u);
        dspark_fp8_mma_step4(dg0, dg1, dg2, dg3, g0a.w, g1a.w, s_x[kw], g, t, 3u);
        dspark_fp8_mma_step4(dg0, dg1, dg2, dg3, g0b.x, g1b.x, s_x[kw], g, t, 4u);
        dspark_fp8_mma_step4(dg0, dg1, dg2, dg3, g0b.y, g1b.y, s_x[kw], g, t, 5u);
        dspark_fp8_mma_step4(dg0, dg1, dg2, dg3, g0b.z, g1b.z, s_x[kw], g, t, 6u);
        dspark_fp8_mma_step4(dg0, dg1, dg2, dg3, g0b.w, g1b.w, s_x[kw], g, t, 7u);

        uint4 u0a = make_uint4(0u, 0u, 0u, 0u), u0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1a = make_uint4(0u, 0u, 0u, 0u), u1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)u0 * K + k_lane, pol, u0a, u0b);
        if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)u1 * K + k_lane, pol, u1a, u1b);

        dspark_fp8_mma_step4(du0, du1, du2, du3, u0a.x, u1a.x, s_x[kw], g, t, 0u);
        dspark_fp8_mma_step4(du0, du1, du2, du3, u0a.y, u1a.y, s_x[kw], g, t, 1u);
        dspark_fp8_mma_step4(du0, du1, du2, du3, u0a.z, u1a.z, s_x[kw], g, t, 2u);
        dspark_fp8_mma_step4(du0, du1, du2, du3, u0a.w, u1a.w, s_x[kw], g, t, 3u);
        dspark_fp8_mma_step4(du0, du1, du2, du3, u0b.x, u1b.x, s_x[kw], g, t, 4u);
        dspark_fp8_mma_step4(du0, du1, du2, du3, u0b.y, u1b.y, s_x[kw], g, t, 5u);
        dspark_fp8_mma_step4(du0, du1, du2, du3, u0b.z, u1b.z, s_x[kw], g, t, 6u);
        dspark_fp8_mma_step4(du0, du1, du2, du3, u0b.w, u1b.w, s_x[kw], g, t, 7u);
        __syncwarp();
    }

    s_rg[kw][g][2u * t]           = dg0; s_rg[kw][g][2u * t + 1u]      = dg1;
    s_rg[kw][g + 8u][2u * t]      = dg2; s_rg[kw][g + 8u][2u * t + 1u] = dg3;
    s_ru[kw][g][2u * t]           = du0; s_ru[kw][g][2u * t + 1u]      = du1;
    s_ru[kw][g + 8u][2u * t]      = du2; s_ru[kw][g + 8u][2u * t + 1u] = du3;
    __syncthreads();

    for (uint32_t idx = tid; idx < 128u; idx += 96u) {
        const uint32_t r_loc = idx >> 3;
        const uint32_t tok   = idx & 7u;
        const uint32_t r     = r_base + r_loc;
        if (r < inter && tok < T) {
            const float vg = (s_rg[0][r_loc][tok] + s_rg[1][r_loc][tok] + s_rg[2][r_loc][tok]) * w_scales[r];
            const float vu = (s_ru[0][r_loc][tok] + s_ru[1][r_loc][tok] + s_ru[2][r_loc][tok]) * w_scales[r + inter];
            mlp_mid_out[(uint64_t)tok * inter + r] = __float2bfloat16_rn(dev_silu(vg) * vu);
        }
    }
}

/* 7/8-row BF16 unembed B_plus_d[n_rows, V] = U_bf16 @ h_masks + d (N_WARPS=4 -> 64 rows/CTA, 0 SMEM, dynamic d_v_limit!) */
__global__ void __launch_bounds__(128)
dspark_bf16_unembed_7row_tc_kernel(
    float* __restrict__ b_plus_d, /* [n_rows, V] FP32 */
    const __nv_bfloat16* __restrict__ u_data,
    const float* __restrict__ d_bias, /* [V] FP32 */
    const __nv_bfloat16* __restrict__ h_masks, /* [n_rows, K] BF16 */
    const uint32_t* __restrict__ d_v_limit,
    uint32_t V, uint32_t K, uint32_t n_rows = DSPARK_NUM_DRAFT)
{
    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t cta_r = blockIdx.x * 64u;
    if (cta_r >= v_lim) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5; /* 0..3 */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = cta_r + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < v_lim);
    const bool valid_r1 = (r1 < v_lim);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t pol = l2_evict_first_policy();
    const uint4* hx_base = (g < n_rows) ? reinterpret_cast<const uint4*>(h_masks + (uint64_t)g * K + t * 16u) : nullptr;

    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        const uint32_t k_lane = k0 + t * 16u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(u_data + (uint64_t)r0 * K + k_lane, pol, w0a, w0b);
        if (valid_r1) ld_evict_first_256b_u8(u_data + (uint64_t)r1 * K + k_lane, pol, w1a, w1b);

        const uint4* hx = hx_base ? (hx_base + (k0 >> 3)) : nullptr;
        {
            const uint4 xa = hx ? __ldg(hx + 0u) : make_uint4(0u, 0u, 0u, 0u);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0a.x, w1a.x, w0a.y, w1a.y, xa.x, xa.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0a.z, w1a.z, w0a.w, w1a.w, xa.z, xa.w);
        }
        {
            const uint4 xb = hx ? __ldg(hx + 1u) : make_uint4(0u, 0u, 0u, 0u);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0b.x, w1b.x, w0b.y, w1b.y, xb.x, xb.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0b.z, w1b.z, w0b.w, w1b.w, xb.z, xb.w);
        }
    }

    const uint32_t s0 = 2u * t;
    const uint32_t s1 = s0 + 1u;
    if (valid_r0) {
        const float db0 = dspark_ld_f32_hint(d_bias + r0, pol);
        if (s0 < n_rows) dspark_st_f32_cs(b_plus_d + (uint64_t)s0 * V + r0, d0 + db0);
        if (s1 < n_rows) dspark_st_f32_cs(b_plus_d + (uint64_t)s1 * V + r0, d1 + db0);
    }
    if (valid_r1) {
        const float db1 = dspark_ld_f32_hint(d_bias + r1, pol);
        if (s0 < n_rows) dspark_st_f32_cs(b_plus_d + (uint64_t)s0 * V + r1, d2 + db1);
        if (s1 < n_rows) dspark_st_f32_cs(b_plus_d + (uint64_t)s1 * V + r1, d3 + db1);
    }
}

/* 7/8-row FP8 unembed B_plus_d[n_rows, V] = U_fp8 @ h_masks + d (N_WARPS=4 -> 64 rows/CTA, 2.1 KiB SMEM!) */
template <bool B_FP16 = false>
__global__ void __launch_bounds__(128)
dspark_fp8_unembed_7row_tc_kernel(
    void* __restrict__ b_plus_d_raw, /* [n_rows, V] FP32 or FP16 */
    const uint8_t* __restrict__ u_data,
    const float* __restrict__ u_scales,
    const float* __restrict__ d_bias, /* [V] FP32 */
    const __nv_bfloat16* __restrict__ h_masks, /* [n_rows, K] BF16 */
    const uint32_t* __restrict__ d_v_limit,
    uint32_t V, uint32_t K, uint32_t n_rows = DSPARK_NUM_DRAFT)
{
    __shared__ uint2 s_x[8][33]; /* 2.11 KiB */

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t cta_r = blockIdx.x * 64u;
    if (cta_r >= v_lim) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5; /* 0..3 */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = cta_r + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < v_lim);
    const bool valid_r1 = (r1 < v_lim);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(u_data + (uint64_t)r0 * K + k_lane, pol, w0a, w0b);
        if (valid_r1) ld_evict_first_256b_u8(u_data + (uint64_t)r1 * K + k_lane, pol, w1a, w1b);

        /* 128 threads load 8 * 16 = 128 uint4s (1 per thread) overlapped with weight LDG.256 */
        {
            const uint32_t tok = tid >> 4;
            const uint32_t c0  = (tid & 15u) << 1;
            const uint4 xv = (tok < n_rows)
                ? *(const uint4*)(h_masks + (uint64_t)tok * K + k0 + c0 * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            s_x[tok][c0]      = make_uint2(xv.x, xv.y);
            s_x[tok][c0 + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncthreads();

        dspark_fp8_mma_step4(d0, d1, d2, d3, w0a.x, w1a.x, s_x, g, t, 0u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0a.y, w1a.y, s_x, g, t, 1u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0a.z, w1a.z, s_x, g, t, 2u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0a.w, w1a.w, s_x, g, t, 3u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0b.x, w1b.x, s_x, g, t, 4u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0b.y, w1b.y, s_x, g, t, 5u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0b.z, w1b.z, s_x, g, t, 6u);
        dspark_fp8_mma_step4(d0, d1, d2, d3, w0b.w, w1b.w, s_x, g, t, 7u);
        __syncthreads();
    }

    const uint32_t s0 = 2u * t;
    const uint32_t s1 = s0 + 1u;
    auto store_b = [&](uint64_t idx, float v) {
        if constexpr (B_FP16) {
            dspark_st_half_cs(reinterpret_cast<__half*>(b_plus_d_raw) + idx, v);
        } else {
            dspark_st_f32_cs(reinterpret_cast<float*>(b_plus_d_raw) + idx, v);
        }
    };
    if (valid_r0) {
        const float sc0 = dspark_ld_f32_hint(u_scales + r0, pol);
        const float db0 = dspark_ld_f32_hint(d_bias + r0, pol);
        if (s0 < n_rows) store_b((uint64_t)s0 * V + r0, fmaf(d0, sc0, db0));
        if (s1 < n_rows) store_b((uint64_t)s1 * V + r0, fmaf(d1, sc0, db0));
    }
    if (valid_r1) {
        const float sc1 = dspark_ld_f32_hint(u_scales + r1, pol);
        const float db1 = dspark_ld_f32_hint(d_bias + r1, pol);
        if (s0 < n_rows) store_b((uint64_t)s0 * V + r1, fmaf(d2, sc1, db1));
        if (s1 < n_rows) store_b((uint64_t)s1 * V + r1, fmaf(d3, sc1, db1));
    }
}

/* ---- NVFP4 SM121 BF16-TC Kernels ---- */

__device__ __forceinline__ void dspark_nvfp4_mma_step8_ldg(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t q0, uint32_t q1, uint32_t sc0, uint32_t sc1,
    const uint4* hx, uint32_t p)
{
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    e2m1x8_scaled_to_bf16x2x4_sm121(q0, sc0, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_scaled_to_bf16x2x4_sm121(q1, sc1, a1_0, a3_0, a1_1, a3_1);
    const uint4 xv = hx ? __ldg(hx + p) : make_uint4(0u, 0u, 0u, 0u);
    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
}

__device__ __forceinline__ void dspark_nvfp4_mma_tile256_ldg(
    float& d0, float& d1, float& d2, float& d3,
    const uint4& q0a, const uint4& q0b, uint32_t s0_u32,
    const uint4& q1a, const uint4& q1b, uint32_t s1_u32,
    const uint4* hx)
{
    uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
    e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
    e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);
    dspark_nvfp4_mma_step8_ldg(d0, d1, d2, d3, q0a.x, q1a.x, s0a, s1a, hx, 0u);
    dspark_nvfp4_mma_step8_ldg(d0, d1, d2, d3, q0a.y, q1a.y, s0a, s1a, hx, 1u);
    dspark_nvfp4_mma_step8_ldg(d0, d1, d2, d3, q0a.z, q1a.z, s0b, s1b, hx, 2u);
    dspark_nvfp4_mma_step8_ldg(d0, d1, d2, d3, q0a.w, q1a.w, s0b, s1b, hx, 3u);
    dspark_nvfp4_mma_step8_ldg(d0, d1, d2, d3, q0b.x, q1b.x, s0c, s1c, hx, 4u);
    dspark_nvfp4_mma_step8_ldg(d0, d1, d2, d3, q0b.y, q1b.y, s0c, s1c, hx, 5u);
    dspark_nvfp4_mma_step8_ldg(d0, d1, d2, d3, q0b.z, q1b.z, s0d, s1d, hx, 6u);
    dspark_nvfp4_mma_step8_ldg(d0, d1, d2, d3, q0b.w, q1b.w, s0d, s1d, hx, 7u);
}

template <bool ADD_RESIDUAL, uint32_t KW = 3u>
__global__ void __launch_bounds__(KW * 32u)
dspark_nvfp4_gemv_tc_kw3_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ residual,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ float s_red[KW][16][8]; /* 1.54-2.05 KiB ONLY (zero s_x SMEM!) */

    const uint32_t t0 = blockIdx.y * 8u;
    if (t0 >= T) return;
    const uint32_t nt = min(8u, T - t0);
    x   += (uint64_t)t0 * K;
    out += (uint64_t)t0 * N;
    if (ADD_RESIDUAL) residual += (uint64_t)t0 * N;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5; /* 0..KW-1 */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t rb = (uint64_t)(K >> 1);
    const uint64_t J  = (uint64_t)(K >> 4);
    const bool evict  = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint4* hx_base = (g < nt) ? reinterpret_cast<const uint4*>(x + (uint64_t)g * K + t * 64u) : nullptr;

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += KW * 256u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            const uint8_t* p0 = w_data + (uint64_t)r0 * rb + (k_lane >> 1);
            const uint8_t* ps0 = w_bscales + (uint64_t)r0 * J + (k_lane >> 4);
            if (evict) {
                ld_evict_first_256b_u8(p0, pol, q0a, q0b);
                s0_u32 = dspark_ld_u32_hint(ps0, pol);
            } else {
                ld_stream_256b_u8(p0, q0a, q0b);
                s0_u32 = ld_nc_u32(ps0);
            }
        }
        if (valid_r1) {
            const uint8_t* p1 = w_data + (uint64_t)r1 * rb + (k_lane >> 1);
            const uint8_t* ps1 = w_bscales + (uint64_t)r1 * J + (k_lane >> 4);
            if (evict) {
                ld_evict_first_256b_u8(p1, pol, q1a, q1b);
                s1_u32 = dspark_ld_u32_hint(ps1, pol);
            } else {
                ld_stream_256b_u8(p1, q1a, q1b);
                s1_u32 = ld_nc_u32(ps1);
            }
        }
        const uint4* hx = hx_base ? (hx_base + (k0 >> 3)) : nullptr;
        dspark_nvfp4_mma_tile256_ldg(d0, d1, d2, d3, q0a, q0b, s0_u32, q1a, q1b, s1_u32, hx);
    }

    s_red[kw][g][2u * t]           = d0;
    s_red[kw][g][2u * t + 1u]      = d1;
    s_red[kw][g + 8u][2u * t]      = d2;
    s_red[kw][g + 8u][2u * t + 1u] = d3;
    __syncthreads();

    for (uint32_t idx = tid; idx < 128u; idx += KW * 32u) {
        const uint32_t r_loc = idx >> 3;
        const uint32_t tok   = idx & 7u;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < nt) {
            const float sc = evict ? dspark_ld_f32_hint(w_scales + r, pol) : w_scales[r];
            float sum = s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok];
            if constexpr (KW == 4u) sum += s_red[3][r_loc][tok];
            float val = sum * sc;
            if (ADD_RESIDUAL) val += __bfloat162float(residual[(uint64_t)tok * N + r]);
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(val);
        }
    }
}

__global__ void __launch_bounds__(96)
dspark_nvfp4_gate_up_swiglu_tc_kw3_kernel(
    __nv_bfloat16* __restrict__ mlp_mid_out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t inter, uint32_t K)
{
    __shared__ float s_rg[3][16][8];  /*  1.54 KiB (zero s_x SMEM!) */
    __shared__ float s_ru[3][16][8];  /*  1.54 KiB */

    const uint32_t t0 = blockIdx.y * 8u;
    if (t0 >= T) return;
    const uint32_t nt = min(8u, T - t0);
    x           += (uint64_t)t0 * K;
    mlp_mid_out += (uint64_t)t0 * inter;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < inter);
    const bool valid_r1 = (r1 < inter);
    const uint32_t u0 = r0 + inter;
    const uint32_t u1 = r1 + inter;

    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    const uint64_t rb = (uint64_t)(K >> 1);
    const uint64_t J  = (uint64_t)(K >> 4);
    const bool evict  = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint4* hx_base = (g < nt) ? reinterpret_cast<const uint4*>(x + (uint64_t)g * K + t * 64u) : nullptr;

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += 768u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 g0a = make_uint4(0u, 0u, 0u, 0u), g0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 g1a = make_uint4(0u, 0u, 0u, 0u), g1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sg0 = 0u, sg1 = 0u;
        if (valid_r0) {
            const uint8_t* p0  = w_data + (uint64_t)r0 * rb + (k_lane >> 1);
            const uint8_t* ps0 = w_bscales + (uint64_t)r0 * J + (k_lane >> 4);
            if (evict) {
                ld_evict_first_256b_u8(p0, pol, g0a, g0b);
                sg0 = dspark_ld_u32_hint(ps0, pol);
            } else {
                ld_stream_256b_u8(p0, g0a, g0b);
                sg0 = ld_nc_u32(ps0);
            }
        }
        if (valid_r1) {
            const uint8_t* p1  = w_data + (uint64_t)r1 * rb + (k_lane >> 1);
            const uint8_t* ps1 = w_bscales + (uint64_t)r1 * J + (k_lane >> 4);
            if (evict) {
                ld_evict_first_256b_u8(p1, pol, g1a, g1b);
                sg1 = dspark_ld_u32_hint(ps1, pol);
            } else {
                ld_stream_256b_u8(p1, g1a, g1b);
                sg1 = ld_nc_u32(ps1);
            }
        }
        uint4 u0a = make_uint4(0u, 0u, 0u, 0u), u0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1a = make_uint4(0u, 0u, 0u, 0u), u1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t su0 = 0u, su1 = 0u;
        if (valid_r0) {
            const uint8_t* p0  = w_data + (uint64_t)u0 * rb + (k_lane >> 1);
            const uint8_t* ps0 = w_bscales + (uint64_t)u0 * J + (k_lane >> 4);
            if (evict) {
                ld_evict_first_256b_u8(p0, pol, u0a, u0b);
                su0 = dspark_ld_u32_hint(ps0, pol);
            } else {
                ld_stream_256b_u8(p0, u0a, u0b);
                su0 = ld_nc_u32(ps0);
            }
        }
        if (valid_r1) {
            const uint8_t* p1  = w_data + (uint64_t)u1 * rb + (k_lane >> 1);
            const uint8_t* ps1 = w_bscales + (uint64_t)u1 * J + (k_lane >> 4);
            if (evict) {
                ld_evict_first_256b_u8(p1, pol, u1a, u1b);
                su1 = dspark_ld_u32_hint(ps1, pol);
            } else {
                ld_stream_256b_u8(p1, u1a, u1b);
                su1 = ld_nc_u32(ps1);
            }
        }
        const uint4* hx = hx_base ? (hx_base + (k0 >> 3)) : nullptr;
        dspark_nvfp4_mma_tile256_ldg(dg0, dg1, dg2, dg3, g0a, g0b, sg0, g1a, g1b, sg1, hx);
        dspark_nvfp4_mma_tile256_ldg(du0, du1, du2, du3, u0a, u0b, su0, u1a, u1b, su1, hx);
    }

    s_rg[kw][g][2u * t]           = dg0; s_rg[kw][g][2u * t + 1u]      = dg1;
    s_rg[kw][g + 8u][2u * t]      = dg2; s_rg[kw][g + 8u][2u * t + 1u] = dg3;
    s_ru[kw][g][2u * t]           = du0; s_ru[kw][g][2u * t + 1u]      = du1;
    s_ru[kw][g + 8u][2u * t]      = du2; s_ru[kw][g + 8u][2u * t + 1u] = du3;
    __syncthreads();

    for (uint32_t idx = tid; idx < 128u; idx += 96u) {
        const uint32_t r_loc = idx >> 3;
        const uint32_t tok   = idx & 7u;
        const uint32_t r     = r_base + r_loc;
        if (r < inter && tok < nt) {
            const float scg = evict ? dspark_ld_f32_hint(w_scales + r, pol) : w_scales[r];
            const float scu = evict ? dspark_ld_f32_hint(w_scales + r + inter, pol) : w_scales[r + inter];
            const float vg = (s_rg[0][r_loc][tok] + s_rg[1][r_loc][tok] + s_rg[2][r_loc][tok]) * scg;
            const float vu = (s_ru[0][r_loc][tok] + s_ru[1][r_loc][tok] + s_ru[2][r_loc][tok]) * scu;
            mlp_mid_out[(uint64_t)tok * inter + r] = __float2bfloat16_rn(dev_silu(vg) * vu);
        }
    }
}

/* 7/8-row NVFP4 unembed B_plus_d[n_rows, V] = U_nvfp4 @ h_masks + d
 * N_WARPS=8 (256 threads) -> 128 rows/CTA, ZERO s_x SMEM & ZERO __syncthreads() in K-loop
 * (reads 32 KiB h_masks straight from L1 via __ldg!), plus 128B-coalesced streaming FP16 stores! */
template <bool B_FP16 = false>
__global__ void __launch_bounds__(256)
dspark_nvfp4_unembed_7row_tc_kernel(
    void* __restrict__ b_plus_d_raw, /* [n_rows, V] FP32 or FP16 */
    const uint8_t* __restrict__ u_data,
    const uint8_t* __restrict__ u_bscales,
    const float* __restrict__ u_scales,
    const float* __restrict__ d_bias,
    const __nv_bfloat16* __restrict__ h_masks, /* [n_rows, K] BF16 */
    const uint32_t* __restrict__ d_v_limit,
    uint32_t V, uint32_t K, uint32_t n_rows = DSPARK_NUM_DRAFT)
{
    __shared__ __half s_out[8][128]; /* 2.05 KiB coalesced FP16 writeback buffer */

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t cta_r = blockIdx.x * 128u;
    if (cta_r >= v_lim) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;   /* 0..7 */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = cta_r + r0_loc;
    const uint32_t r1     = cta_r + r1_loc;
    const bool valid_r0 = (r0 < v_lim);
    const bool valid_r1 = (r1 < v_lim);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();
    const uint32_t src_h0 = (g << 2) | (t >> 1);
    const uint32_t src_h1 = (g << 2) | 2u | (t >> 1);
    const bool     use_hi = ((t & 1u) != 0u);
    const uint4* hx_base = (g < n_rows) ? reinterpret_cast<const uint4*>(h_masks + (uint64_t)g * K + t * 64u) : nullptr;

    /* Zero barriers inside the K-loop: every warp streams u_data & u_bscales independently! */
    uint32_t k0 = 0u;
    for (; k0 + 512u <= K; k0 += 512u) {
        uint2 sc0_pair = make_uint2(0u, 0u), sc1_pair = make_uint2(0u, 0u);
        if (valid_r0) sc0_pair = ld_evict_first_u2(u_bscales + (uint64_t)r0 * J + (k0 >> 4) + t * 8u, pol);
        if (valid_r1) sc1_pair = ld_evict_first_u2(u_bscales + (uint64_t)r1 * J + (k0 >> 4) + t * 8u, pol);

        /* Half 0 (k0 .. k0+255) */
        {
            const uint32_t k_lane = k0 + t * 64u;
            uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
            if (valid_r0) ld_evict_first_256b_u8(u_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            if (valid_r1) ld_evict_first_256b_u8(u_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);

            const uint32_t s0_h0_x = __shfl_sync(0xffffffffu, sc0_pair.x, src_h0);
            const uint32_t s0_h0_y = __shfl_sync(0xffffffffu, sc0_pair.y, src_h0);
            const uint32_t s1_h0_x = __shfl_sync(0xffffffffu, sc1_pair.x, src_h0);
            const uint32_t s1_h0_y = __shfl_sync(0xffffffffu, sc1_pair.y, src_h0);
            const uint32_t s0_h0   = use_hi ? s0_h0_y : s0_h0_x;
            const uint32_t s1_h0   = use_hi ? s1_h0_y : s1_h0_x;
            const uint4* hx0 = hx_base ? (hx_base + (k0 >> 3)) : nullptr;
            dspark_nvfp4_mma_tile256_ldg(d0, d1, d2, d3, q0a, q0b, s0_h0, q1a, q1b, s1_h0, hx0);
        }

        /* Half 1 (k0+256 .. k0+511) */
        {
            const uint32_t kh     = k0 + 256u;
            const uint32_t k_lane = kh + t * 64u;
            uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
            if (valid_r0) ld_evict_first_256b_u8(u_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            if (valid_r1) ld_evict_first_256b_u8(u_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);

            const uint32_t s0_h1_x = __shfl_sync(0xffffffffu, sc0_pair.x, src_h1);
            const uint32_t s0_h1_y = __shfl_sync(0xffffffffu, sc0_pair.y, src_h1);
            const uint32_t s1_h1_x = __shfl_sync(0xffffffffu, sc1_pair.x, src_h1);
            const uint32_t s1_h1_y = __shfl_sync(0xffffffffu, sc1_pair.y, src_h1);
            const uint32_t s0_h1   = use_hi ? s0_h1_y : s0_h1_x;
            const uint32_t s1_h1   = use_hi ? s1_h1_y : s1_h1_x;
            const uint4* hx1 = hx_base ? (hx_base + (kh >> 3)) : nullptr;
            dspark_nvfp4_mma_tile256_ldg(d0, d1, d2, d3, q0a, q0b, s0_h1, q1a, q1b, s1_h1, hx1);
        }
    }
    if (k0 < K) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(u_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = dspark_ld_u32_hint(u_bscales + (uint64_t)r0 * J + (k_lane >> 4), pol);
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(u_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
            s1_u32 = dspark_ld_u32_hint(u_bscales + (uint64_t)r1 * J + (k_lane >> 4), pol);
        }
        const uint4* hx = hx_base ? (hx_base + (k0 >> 3)) : nullptr;
        dspark_nvfp4_mma_tile256_ldg(d0, d1, d2, d3, q0a, q0b, s0_u32, q1a, q1b, s1_u32, hx);
    }

    const uint32_t s0 = 2u * t;
    const uint32_t s1 = s0 + 1u;
    if constexpr (B_FP16) {
        const float sc0 = valid_r0 ? dspark_ld_f32_hint(u_scales + r0, pol) : 0.0f;
        const float db0 = valid_r0 ? dspark_ld_f32_hint(d_bias + r0, pol)   : 0.0f;
        const float sc1 = valid_r1 ? dspark_ld_f32_hint(u_scales + r1, pol) : 0.0f;
        const float db1 = valid_r1 ? dspark_ld_f32_hint(d_bias + r1, pol)   : 0.0f;
        if (s0 < n_rows) {
            s_out[s0][r0_loc] = __float2half_rn(fmaf(d0, sc0, db0));
            s_out[s0][r1_loc] = __float2half_rn(fmaf(d2, sc1, db1));
        }
        if (s1 < n_rows) {
            s_out[s1][r0_loc] = __float2half_rn(fmaf(d1, sc0, db0));
            s_out[s1][r1_loc] = __float2half_rn(fmaf(d3, sc1, db1));
        }
        __syncthreads();
        __half* b_out = reinterpret_cast<__half*>(b_plus_d_raw);
        if (cta_r + 128u <= v_lim && (V & 1u) == 0u) {
            /* 64 threads/row x 4 B = 256 B = 2 full coalesced 128B streaming cache lines/row! */
            const uint32_t col2 = (tid & 63u) << 1;
            for (uint32_t row_s = (tid >> 6); row_s < n_rows; row_s += 4u) {
                const uint32_t v = *(const uint32_t*)(&s_out[row_s][col2]);
                dspark_st_u32_cs(b_out + (uint64_t)row_s * V + cta_r + col2, v);
            }
        } else {
            const uint32_t col = tid & 127u;
            const uint32_t r_g = cta_r + col;
            if (r_g < v_lim) {
                for (uint32_t row_s = (tid >> 7); row_s < n_rows; row_s += 2u) {
                    dspark_st_half_cs(b_out + (uint64_t)row_s * V + r_g, __half2float(s_out[row_s][col]));
                }
            }
        }
    } else {
        float* b_out = reinterpret_cast<float*>(b_plus_d_raw);
        if (valid_r0) {
            const float sc0 = dspark_ld_f32_hint(u_scales + r0, pol);
            const float db0 = dspark_ld_f32_hint(d_bias + r0, pol);
            if (s0 < n_rows) dspark_st_f32_cs(b_out + (uint64_t)s0 * V + r0, fmaf(d0, sc0, db0));
            if (s1 < n_rows) dspark_st_f32_cs(b_out + (uint64_t)s1 * V + r0, fmaf(d1, sc0, db0));
        }
        if (valid_r1) {
            const float sc1 = dspark_ld_f32_hint(u_scales + r1, pol);
            const float db1 = dspark_ld_f32_hint(d_bias + r1, pol);
            if (s0 < n_rows) dspark_st_f32_cs(b_out + (uint64_t)s0 * V + r1, fmaf(d2, sc1, db1));
            if (s1 < n_rows) dspark_st_f32_cs(b_out + (uint64_t)s1 * V + r1, fmaf(d3, sc1, db1));
        }
    }
}

/* ============================================================================
 * 6B. Weight-Reusing Batched FP8 & NVFP4 Tensor-Core GEMM & Unembed Kernels
 * ============================================================================ */

template <uint32_t NS, uint32_t BM>
__device__ __forceinline__ void dspark_fp8_mma_step4_batch(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t w0, uint32_t w1,
    const uint2 (&s_x)[BM][33], uint32_t g, uint32_t t, uint32_t p,
    uint32_t m_off = 0u)
{
    uint32_t a0, a2, a1, a3;
    e4m3x4_to_bf16x2x2_sm121(w0, a0, a2);
    e4m3x4_to_bf16x2x2_sm121(w1, a1, a3);
    const uint32_t c  = t * 8u + p;
    const uint32_t cs = c ^ ((c & 24u) >> 1);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint2 xv = s_x[m_off + ns * 8u + g][cs];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, xv.x, xv.y);
    }
}

template <uint32_t NS, uint32_t BM>
__device__ __forceinline__ void dspark_nvfp4_mma_step8_batch_k256(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t q0, uint32_t q1, uint32_t sc0, uint32_t sc1,
    const uint2 (&s_x)[BM][65], uint32_t g, uint32_t t, uint32_t p,
    uint32_t m_off = 0u)
{
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    e2m1x8_scaled_to_bf16x2x4_sm121(q0, sc0, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_scaled_to_bf16x2x4_sm121(q1, sc1, a1_0, a3_0, a1_1, a3_1);
    const uint32_t c0  = t * 16u + p * 2u;
    const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2);
    const uint32_t c1  = c0 + 1u;
    const uint32_t cs1 = c1 ^ ((c1 & 48u) >> 2);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint2 xv0 = s_x[m_off + ns * 8u + g][cs0];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
        const uint2 xv1 = s_x[m_off + ns * 8u + g][cs1];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_1, a1_1, a2_1, a3_1, xv1.x, xv1.y);
    }
}

template <uint32_t NS, uint32_t BM>
__device__ __forceinline__ void dspark_nvfp4_mma_step8_batch_k128(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t q0, uint32_t q1, uint32_t sc0, uint32_t sc1,
    const uint2 (&s_x)[BM][33], uint32_t g, uint32_t t, uint32_t p,
    uint32_t m_off = 0u)
{
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    e2m1x8_scaled_to_bf16x2x4_sm121(q0, sc0, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_scaled_to_bf16x2x4_sm121(q1, sc1, a1_0, a3_0, a1_1, a3_1);
    const uint32_t c0  = t * 8u + p * 2u;
    const uint32_t cs0 = c0 ^ ((c0 & 24u) >> 1);
    const uint32_t c1  = c0 + 1u;
    const uint32_t cs1 = c1 ^ ((c1 & 24u) >> 1);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint2 xv0 = s_x[m_off + ns * 8u + g][cs0];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
        const uint2 xv1 = s_x[m_off + ns * 8u + g][cs1];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_1, a1_1, a2_1, a3_1, xv1.x, xv1.y);
    }
}

template <bool ADD_RESIDUAL, uint32_t BM>
__global__ void __launch_bounds__(128)
dspark_fp8_gemm_batch_tc_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ residual,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    constexpr uint32_t NS = BM / 8u;
    __shared__ uint2 s_x[BM][33];

    const uint32_t t0 = blockIdx.y * BM;
    if (t0 >= T) return;
    const uint32_t nt = min(BM, T - t0);

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 64u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) {
            const uint8_t* p0 = w_data + (uint64_t)r0 * K + k_lane;
            if (evict) ld_evict_first_256b_u8(p0, pol, w0a, w0b);
            else       ld_stream_256b_u8(p0, w0a, w0b);
        }
        if (valid_r1) {
            const uint8_t* p1 = w_data + (uint64_t)r1 * K + k_lane;
            if (evict) ld_evict_first_256b_u8(p1, pol, w1a, w1b);
            else       ld_stream_256b_u8(p1, w1a, w1b);
        }

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 32u; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            const uint32_t cs  = c ^ ((c & 24u) >> 1);
            s_x[tok][cs] = (tok < nt)
                ? *(const uint2*)(x + (uint64_t)(t0 + tok) * K + k0 + c * 4u)
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.x, w1a.x, s_x, g, t, 0u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.y, w1a.y, s_x, g, t, 1u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.z, w1a.z, s_x, g, t, 2u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.w, w1a.w, s_x, g, t, 3u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.x, w1b.x, s_x, g, t, 4u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.y, w1b.y, s_x, g, t, 5u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.z, w1b.z, s_x, g, t, 6u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.w, w1b.w, s_x, g, t, 7u);
        __syncthreads();
    }

    const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nt) {
            const uint64_t row_off = (uint64_t)(t0 + ta) * N;
            if (valid_r0) {
                float v = d0[ns] * sc0;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r0]);
                out[row_off + r0] = __float2bfloat16_rn(v);
            }
            if (valid_r1) {
                float v = d2[ns] * sc1;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r1]);
                out[row_off + r1] = __float2bfloat16_rn(v);
            }
        }
        if (tb < nt) {
            const uint64_t row_off = (uint64_t)(t0 + tb) * N;
            if (valid_r0) {
                float v = d1[ns] * sc0;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r0]);
                out[row_off + r0] = __float2bfloat16_rn(v);
            }
            if (valid_r1) {
                float v = d3[ns] * sc1;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r1]);
                out[row_off + r1] = __float2bfloat16_rn(v);
            }
        }
    }
}

template <bool ADD_RESIDUAL, uint32_t BM>
__global__ void __launch_bounds__(128)
dspark_nvfp4_gemm_batch_tc_k256_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ residual,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    constexpr uint32_t NS = BM / 8u;
    __shared__ uint2 s_x[BM][65];

    const uint32_t t0 = blockIdx.y * BM;
    if (t0 >= T) return;
    const uint32_t nt = min(BM, T - t0);

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 64u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const bool evict   = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            const uint8_t* p0 = w_data + (uint64_t)r0 * rb + (k_lane >> 1);
            const uint8_t* ps0 = w_bscales + (uint64_t)r0 * J + (k_lane >> 4);
            if (evict) {
                ld_evict_first_256b_u8(p0, pol, q0a, q0b);
                s0_u32 = dspark_ld_u32_hint(ps0, pol);
            } else {
                ld_stream_256b_u8(p0, q0a, q0b);
                s0_u32 = ld_nc_u32(ps0);
            }
        }
        if (valid_r1) {
            const uint8_t* p1 = w_data + (uint64_t)r1 * rb + (k_lane >> 1);
            const uint8_t* ps1 = w_bscales + (uint64_t)r1 * J + (k_lane >> 4);
            if (evict) {
                ld_evict_first_256b_u8(p1, pol, q1a, q1b);
                s1_u32 = dspark_ld_u32_hint(ps1, pol);
            } else {
                ld_stream_256b_u8(p1, q1a, q1b);
                s1_u32 = ld_nc_u32(ps1);
            }
        }

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 64u; idx += 128u) {
            const uint32_t tok = idx >> 6;
            const uint32_t c   = idx & 63u;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            s_x[tok][cs] = (tok < nt)
                ? *(const uint2*)(x + (uint64_t)(t0 + tok) * K + k0 + c * 4u)
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
        e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
        e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);

        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.x, q1a.x, s0a, s1a, s_x, g, t, 0u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.y, q1a.y, s0a, s1a, s_x, g, t, 1u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.z, q1a.z, s0b, s1b, s_x, g, t, 2u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.w, q1a.w, s0b, s1b, s_x, g, t, 3u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.x, q1b.x, s0c, s1c, s_x, g, t, 4u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.y, q1b.y, s0c, s1c, s_x, g, t, 5u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.z, q1b.z, s0d, s1d, s_x, g, t, 6u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.w, q1b.w, s0d, s1d, s_x, g, t, 7u);
        __syncthreads();
    }

    const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nt) {
            const uint64_t row_off = (uint64_t)(t0 + ta) * N;
            if (valid_r0) {
                float v = d0[ns] * sc0;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r0]);
                out[row_off + r0] = __float2bfloat16_rn(v);
            }
            if (valid_r1) {
                float v = d2[ns] * sc1;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r1]);
                out[row_off + r1] = __float2bfloat16_rn(v);
            }
        }
        if (tb < nt) {
            const uint64_t row_off = (uint64_t)(t0 + tb) * N;
            if (valid_r0) {
                float v = d1[ns] * sc0;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r0]);
                out[row_off + r0] = __float2bfloat16_rn(v);
            }
            if (valid_r1) {
                float v = d3[ns] * sc1;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r1]);
                out[row_off + r1] = __float2bfloat16_rn(v);
            }
        }
    }
}

template <bool ADD_RESIDUAL, uint32_t BM>
__global__ void __launch_bounds__(128)
dspark_nvfp4_gemm_batch_tc_k128_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ residual,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    constexpr uint32_t NS = BM / 8u;
    __shared__ uint2 s_x[BM][33];

    const uint32_t t0 = blockIdx.y * BM;
    if (t0 >= T) return;
    const uint32_t nt = min(BM, T - t0);

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 64u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const bool evict   = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
        uint16_t s0_u16 = 0u, s1_u16 = 0u;
        if (valid_r0) {
            const uint8_t* p0 = w_data + (uint64_t)r0 * rb + (k_lane >> 1);
            q0 = evict ? ld_evict_first_u4(p0, pol) : ld_cs_u4(p0);
            s0_u16 = ld_nc_u16(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            const uint8_t* p1 = w_data + (uint64_t)r1 * rb + (k_lane >> 1);
            q1 = evict ? ld_evict_first_u4(p1, pol) : ld_cs_u4(p1);
            s1_u16 = ld_nc_u16(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 32u; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            const uint32_t cs  = c ^ ((c & 24u) >> 1);
            s_x[tok][cs] = (tok < nt)
                ? *(const uint2*)(x + (uint64_t)(t0 + tok) * K + k0 + c * 4u)
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        uint32_t s0a, s0b, s1a, s1b;
        e4m3x2_to_bf16x2_pair_sm121(s0_u16, s0a, s0b);
        e4m3x2_to_bf16x2_pair_sm121(s1_u16, s1a, s1b);

        dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, q0.x, q1.x, s0a, s1a, s_x, g, t, 0u);
        dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, q0.y, q1.y, s0a, s1a, s_x, g, t, 1u);
        dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, q0.z, q1.z, s0b, s1b, s_x, g, t, 2u);
        dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, q0.w, q1.w, s0b, s1b, s_x, g, t, 3u);
        __syncthreads();
    }

    const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nt) {
            const uint64_t row_off = (uint64_t)(t0 + ta) * N;
            if (valid_r0) {
                float v = d0[ns] * sc0;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r0]);
                out[row_off + r0] = __float2bfloat16_rn(v);
            }
            if (valid_r1) {
                float v = d2[ns] * sc1;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r1]);
                out[row_off + r1] = __float2bfloat16_rn(v);
            }
        }
        if (tb < nt) {
            const uint64_t row_off = (uint64_t)(t0 + tb) * N;
            if (valid_r0) {
                float v = d1[ns] * sc0;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r0]);
                out[row_off + r0] = __float2bfloat16_rn(v);
            }
            if (valid_r1) {
                float v = d3[ns] * sc1;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r1]);
                out[row_off + r1] = __float2bfloat16_rn(v);
            }
        }
    }
}

/* 2D Warp-Tiled Batched FP8 TC GEMM (BN=64, BM=128, NW=4, MW=2, 256 th -> 2x fewer weight reads at T=256!) */
template <bool ADD_RESIDUAL, uint32_t BM>
__global__ void __launch_bounds__(256)
dspark_fp8_gemm_batch_tc2d_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ residual,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    constexpr uint32_t BM_W = BM / 2u;
    constexpr uint32_t NS   = BM_W / 8u;
    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_w[64][33];

    const uint32_t t0 = blockIdx.y * BM;
    if (t0 >= T) return;
    const uint32_t nt  = min(BM, T - t0);
    const uint32_t bn0 = blockIdx.x * 64u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t nw     = warp & 3u;
    const uint32_t mw     = warp >> 2;
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;
    const uint32_t m_off  = mw * BM_W;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = bn0 + r0_loc;
    const uint32_t r1     = bn0 + r1_loc;
    const bool valid_r0   = (r0 < N);
    const bool valid_r1   = (r1 < N);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict      = (gridDim.y == 1u);
    const uint64_t pol    = l2_evict_first_policy();
    const uint32_t w_row  = tid >> 2;
    const uint32_t w_t    = tid & 3u;
    const uint32_t g_wrow = bn0 + w_row;

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        uint4 wa = make_uint4(0u, 0u, 0u, 0u), wb = make_uint4(0u, 0u, 0u, 0u);
        if (g_wrow < N) {
            const uint8_t* ptr = w_data + (uint64_t)g_wrow * K + k0 + w_t * 32u;
            if (evict) ld_evict_first_256b_u8(ptr, pol, wa, wb);
            else       ld_stream_256b_u8(ptr, wa, wb);
        }
        const uint32_t wcol = w_t * 8u;
        s_w[w_row][wcol + 0u] = wa.x; s_w[w_row][wcol + 1u] = wa.y;
        s_w[w_row][wcol + 2u] = wa.z; s_w[w_row][wcol + 3u] = wa.w;
        s_w[w_row][wcol + 4u] = wb.x; s_w[w_row][wcol + 5u] = wb.y;
        s_w[w_row][wcol + 6u] = wb.z; s_w[w_row][wcol + 7u] = wb.w;

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 16u; idx += 256u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c0  = (idx & 15u) << 1;
            const uint32_t cs0 = c0 ^ ((c0 & 24u) >> 1);
            if (tok < nt) {
                const uint4 xv = *(const uint4*)(x + (uint64_t)(t0 + tok) * K + k0 + c0 * 4u);
                s_x[tok][cs0]      = make_uint2(xv.x, xv.y);
                s_x[tok][cs0 + 1u] = make_uint2(xv.z, xv.w);
            } else {
                s_x[tok][cs0]      = make_uint2(0u, 0u);
                s_x[tok][cs0 + 1u] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t kcol = t * 8u;
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t w0 = s_w[r0_loc][kcol + p];
            const uint32_t w1 = s_w[r1_loc][kcol + p];
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0, w1, s_x, g, t, p, m_off);
        }
        __syncthreads();
    }

    const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = m_off + ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nt) {
            const uint64_t row_off = (uint64_t)(t0 + ta) * N;
            if (valid_r0) {
                float v = d0[ns] * sc0;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r0]);
                out[row_off + r0] = __float2bfloat16_rn(v);
            }
            if (valid_r1) {
                float v = d2[ns] * sc1;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r1]);
                out[row_off + r1] = __float2bfloat16_rn(v);
            }
        }
        if (tb < nt) {
            const uint64_t row_off = (uint64_t)(t0 + tb) * N;
            if (valid_r0) {
                float v = d1[ns] * sc0;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r0]);
                out[row_off + r0] = __float2bfloat16_rn(v);
            }
            if (valid_r1) {
                float v = d3[ns] * sc1;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r1]);
                out[row_off + r1] = __float2bfloat16_rn(v);
            }
        }
    }
}

/* 2D Warp-Tiled Batched NVFP4 TC GEMM (BN=64, BM=128, NW=4, MW=2, 256 th -> 2x fewer weight reads at T=256!) */
template <bool ADD_RESIDUAL, uint32_t BM>
__global__ void __launch_bounds__(256)
dspark_nvfp4_gemm_batch_tc2d_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ residual,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    constexpr uint32_t BM_W = BM / 2u;
    constexpr uint32_t NS   = BM_W / 8u;
    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_q[64][17];
    __shared__ uint16_t s_bs[64][4];

    const uint32_t t0 = blockIdx.y * BM;
    if (t0 >= T) return;
    const uint32_t nt  = min(BM, T - t0);
    const uint32_t bn0 = blockIdx.x * 64u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t nw     = warp & 3u;
    const uint32_t mw     = warp >> 2;
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;
    const uint32_t m_off  = mw * BM_W;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = bn0 + r0_loc;
    const uint32_t r1     = bn0 + r1_loc;
    const bool valid_r0   = (r0 < N);
    const bool valid_r1   = (r1 < N);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t rb     = (uint64_t)(K >> 1);
    const uint64_t J      = (uint64_t)(K >> 4);
    const bool evict      = (gridDim.y == 1u);
    const uint64_t pol    = l2_evict_first_policy();
    const uint32_t w_row  = tid >> 2;
    const uint32_t w_t    = tid & 3u;
    const uint32_t g_wrow = bn0 + w_row;

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        const uint32_t k_lane = k0 + w_t * 32u;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        uint16_t bsv = 0u;
        if (g_wrow < N) {
            const uint8_t* ptr = w_data + (uint64_t)g_wrow * rb + (k_lane >> 1);
            qv  = evict ? ld_evict_first_u4(ptr, pol) : ld_cs_u4(ptr);
            bsv = ld_nc_u16(w_bscales + (uint64_t)g_wrow * J + (k_lane >> 4));
        }
        const uint32_t qcol = w_t * 4u;
        s_q[w_row][qcol + 0u] = qv.x;
        s_q[w_row][qcol + 1u] = qv.y;
        s_q[w_row][qcol + 2u] = qv.z;
        s_q[w_row][qcol + 3u] = qv.w;
        s_bs[w_row][w_t]      = bsv;

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 16u; idx += 256u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c0  = (idx & 15u) << 1;
            const uint32_t cs0 = c0 ^ ((c0 & 24u) >> 1);
            if (tok < nt) {
                const uint4 xv = *(const uint4*)(x + (uint64_t)(t0 + tok) * K + k0 + c0 * 4u);
                s_x[tok][cs0]      = make_uint2(xv.x, xv.y);
                s_x[tok][cs0 + 1u] = make_uint2(xv.z, xv.w);
            } else {
                s_x[tok][cs0]      = make_uint2(0u, 0u);
                s_x[tok][cs0 + 1u] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        uint32_t s0a, s0b, s1a, s1b;
        e4m3x2_to_bf16x2_pair_sm121(s_bs[r0_loc][t], s0a, s0b);
        e4m3x2_to_bf16x2_pair_sm121(s_bs[r1_loc][t], s1a, s1b);
        const uint32_t qc = t * 4u;
        dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 0u], s_q[r1_loc][qc + 0u], s0a, s1a, s_x, g, t, 0u, m_off);
        dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 1u], s_q[r1_loc][qc + 1u], s0a, s1a, s_x, g, t, 1u, m_off);
        dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 2u], s_q[r1_loc][qc + 2u], s0b, s1b, s_x, g, t, 2u, m_off);
        dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 3u], s_q[r1_loc][qc + 3u], s0b, s1b, s_x, g, t, 3u, m_off);
        __syncthreads();
    }

    const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = m_off + ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nt) {
            const uint64_t row_off = (uint64_t)(t0 + ta) * N;
            if (valid_r0) {
                float v = d0[ns] * sc0;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r0]);
                out[row_off + r0] = __float2bfloat16_rn(v);
            }
            if (valid_r1) {
                float v = d2[ns] * sc1;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r1]);
                out[row_off + r1] = __float2bfloat16_rn(v);
            }
        }
        if (tb < nt) {
            const uint64_t row_off = (uint64_t)(t0 + tb) * N;
            if (valid_r0) {
                float v = d1[ns] * sc0;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r0]);
                out[row_off + r0] = __float2bfloat16_rn(v);
            }
            if (valid_r1) {
                float v = d3[ns] * sc1;
                if constexpr (ADD_RESIDUAL) v += __bfloat162float(residual[row_off + r1]);
                out[row_off + r1] = __float2bfloat16_rn(v);
            }
        }
    }
}

/* Fused Batched NVFP4 gate_up_proj + SwiGLU (BN=32, BM=128, NW=2, MW=4, 256 th -> 32 accum regs, 0 spills, kills d_mlp_gu!) */
template <uint32_t BM>
__global__ void __launch_bounds__(256)
dspark_nvfp4_gate_up_swiglu_batch_tc2d_kernel(
    __nv_bfloat16* __restrict__ mlp_mid_out, /* [T, inter] */
    const uint8_t* __restrict__ w_data,      /* [2*inter, K/2] */
    const uint8_t* __restrict__ w_bscales,   /* [2*inter, K/16] */
    const float* __restrict__ w_scales,      /* [2*inter] */
    const __nv_bfloat16* __restrict__ x,     /* [T, K] */
    uint32_t T, uint32_t inter, uint32_t K)
{
    constexpr uint32_t BM_W = BM / 4u;
    constexpr uint32_t NS   = BM_W / 8u;
    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_qg[32][17];
    __shared__ uint16_t s_bg[32][4];
    __shared__ uint32_t s_qu[32][17];
    __shared__ uint16_t s_bu[32][4];

    const uint32_t t0 = blockIdx.y * BM;
    if (t0 >= T) return;
    const uint32_t nt  = min(BM, T - t0);
    const uint32_t bn0 = blockIdx.x * 32u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t nw     = warp & 1u; /* 0..1 -> 2*16 = 32 output cols */
    const uint32_t mw     = warp >> 1; /* 0..3 -> 4*BM_W = BM rows */
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;
    const uint32_t m_off  = mw * BM_W;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = bn0 + r0_loc;
    const uint32_t r1     = bn0 + r1_loc;
    const bool valid_r0   = (r0 < inter);
    const bool valid_r1   = (r1 < inter);

    float dg0[NS], dg1[NS], dg2[NS], dg3[NS];
    float du0[NS], du1[NS], du2[NS], du3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        dg0[ns] = 0.0f; dg1[ns] = 0.0f; dg2[ns] = 0.0f; dg3[ns] = 0.0f;
        du0[ns] = 0.0f; du1[ns] = 0.0f; du2[ns] = 0.0f; du3[ns] = 0.0f;
    }

    const uint64_t rb   = (uint64_t)(K >> 1);
    const uint64_t J    = (uint64_t)(K >> 4);
    const bool evict    = (gridDim.y == 1u);
    const uint64_t pol  = l2_evict_first_policy();
    /* 256 threads load BOTH gate (tid 0..127 -> 32 rows * 4 chunks) AND up (tid 128..255 -> 32 rows * 4 chunks) in parallel! */
    const bool     is_up_ld = (tid >= 128u);
    const uint32_t ld_id    = tid & 127u;
    const uint32_t w_row    = ld_id >> 2; /* 0..31 */
    const uint32_t w_t      = ld_id & 3u; /* 0..3 */
    const uint32_t g_wrow   = bn0 + w_row + (is_up_ld ? inter : 0u);
    const bool     w_valid  = (bn0 + w_row < inter);

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        const uint32_t k_lane = k0 + w_t * 32u;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        uint16_t bsv = 0u;
        if (w_valid) {
            const uint8_t* ptr = w_data + (uint64_t)g_wrow * rb + (k_lane >> 1);
            qv  = evict ? ld_evict_first_u4(ptr, pol) : ld_cs_u4(ptr);
            bsv = ld_nc_u16(w_bscales + (uint64_t)g_wrow * J + (k_lane >> 4));
        }
        const uint32_t qcol = w_t * 4u;
        if (!is_up_ld) {
            s_qg[w_row][qcol + 0u] = qv.x; s_qg[w_row][qcol + 1u] = qv.y;
            s_qg[w_row][qcol + 2u] = qv.z; s_qg[w_row][qcol + 3u] = qv.w;
            s_bg[w_row][w_t]       = bsv;
        } else {
            s_qu[w_row][qcol + 0u] = qv.x; s_qu[w_row][qcol + 1u] = qv.y;
            s_qu[w_row][qcol + 2u] = qv.z; s_qu[w_row][qcol + 3u] = qv.w;
            s_bu[w_row][w_t]       = bsv;
        }

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 16u; idx += 256u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c0  = (idx & 15u) << 1;
            const uint32_t cs0 = c0 ^ ((c0 & 24u) >> 1);
            if (tok < nt) {
                const uint4 xv = *(const uint4*)(x + (uint64_t)(t0 + tok) * K + k0 + c0 * 4u);
                s_x[tok][cs0]      = make_uint2(xv.x, xv.y);
                s_x[tok][cs0 + 1u] = make_uint2(xv.z, xv.w);
            } else {
                s_x[tok][cs0]      = make_uint2(0u, 0u);
                s_x[tok][cs0 + 1u] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t qc = t * 4u;
        {
            uint32_t s0a, s0b, s1a, s1b;
            e4m3x2_to_bf16x2_pair_sm121(s_bg[r0_loc][t], s0a, s0b);
            e4m3x2_to_bf16x2_pair_sm121(s_bg[r1_loc][t], s1a, s1b);
            dspark_nvfp4_mma_step8_batch_k128(dg0, dg1, dg2, dg3, s_qg[r0_loc][qc + 0u], s_qg[r1_loc][qc + 0u], s0a, s1a, s_x, g, t, 0u, m_off);
            dspark_nvfp4_mma_step8_batch_k128(dg0, dg1, dg2, dg3, s_qg[r0_loc][qc + 1u], s_qg[r1_loc][qc + 1u], s0a, s1a, s_x, g, t, 1u, m_off);
            dspark_nvfp4_mma_step8_batch_k128(dg0, dg1, dg2, dg3, s_qg[r0_loc][qc + 2u], s_qg[r1_loc][qc + 2u], s0b, s1b, s_x, g, t, 2u, m_off);
            dspark_nvfp4_mma_step8_batch_k128(dg0, dg1, dg2, dg3, s_qg[r0_loc][qc + 3u], s_qg[r1_loc][qc + 3u], s0b, s1b, s_x, g, t, 3u, m_off);
        }
        {
            uint32_t s0a, s0b, s1a, s1b;
            e4m3x2_to_bf16x2_pair_sm121(s_bu[r0_loc][t], s0a, s0b);
            e4m3x2_to_bf16x2_pair_sm121(s_bu[r1_loc][t], s1a, s1b);
            dspark_nvfp4_mma_step8_batch_k128(du0, du1, du2, du3, s_qu[r0_loc][qc + 0u], s_qu[r1_loc][qc + 0u], s0a, s1a, s_x, g, t, 0u, m_off);
            dspark_nvfp4_mma_step8_batch_k128(du0, du1, du2, du3, s_qu[r0_loc][qc + 1u], s_qu[r1_loc][qc + 1u], s0a, s1a, s_x, g, t, 1u, m_off);
            dspark_nvfp4_mma_step8_batch_k128(du0, du1, du2, du3, s_qu[r0_loc][qc + 2u], s_qu[r1_loc][qc + 2u], s0b, s1b, s_x, g, t, 2u, m_off);
            dspark_nvfp4_mma_step8_batch_k128(du0, du1, du2, du3, s_qu[r0_loc][qc + 3u], s_qu[r1_loc][qc + 3u], s0b, s1b, s_x, g, t, 3u, m_off);
        }
        __syncthreads();
    }

    const float scg0 = valid_r0 ? w_scales[r0]         : 0.0f;
    const float scu0 = valid_r0 ? w_scales[r0 + inter] : 0.0f;
    const float scg1 = valid_r1 ? w_scales[r1]         : 0.0f;
    const float scu1 = valid_r1 ? w_scales[r1 + inter] : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = m_off + ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nt) {
            const uint64_t row_off = (uint64_t)(t0 + ta) * inter;
            if (valid_r0) mlp_mid_out[row_off + r0] = __float2bfloat16_rn(dev_silu(dg0[ns] * scg0) * (du0[ns] * scu0));
            if (valid_r1) mlp_mid_out[row_off + r1] = __float2bfloat16_rn(dev_silu(dg2[ns] * scg1) * (du2[ns] * scu1));
        }
        if (tb < nt) {
            const uint64_t row_off = (uint64_t)(t0 + tb) * inter;
            if (valid_r0) mlp_mid_out[row_off + r0] = __float2bfloat16_rn(dev_silu(dg1[ns] * scg0) * (du1[ns] * scu0));
            if (valid_r1) mlp_mid_out[row_off + r1] = __float2bfloat16_rn(dev_silu(dg3[ns] * scg1) * (du3[ns] * scu1));
        }
    }
}

/* Variable-K Batched FP8 unembed (BM in {8, 16, 32}, 128 th, LDG.256, 1x read up to 32 mask rows!) */
template <uint32_t BM, bool B_FP16 = false>
__global__ void __launch_bounds__(128)
dspark_fp8_unembed_batch_k_nw4_kernel(
    void* __restrict__ b_plus_d_raw,          /* [B, num_draft, V] FP32 or FP16 */
    const uint8_t* __restrict__ u_data,
    const float* __restrict__ u_scales,
    const float* __restrict__ d_bias,
    const __nv_bfloat16* __restrict__ h_final,/* [B, 8, H] BF16 (masks at 1..num_draft) */
    const uint32_t* __restrict__ d_v_limit,
    uint32_t B, uint32_t num_draft, uint32_t V, uint32_t K)
{
    constexpr uint32_t NS = BM / 8u;
    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_hrow[BM];

    const uint32_t total_rows = B * num_draft;
    const uint32_t rm0 = blockIdx.y * BM;
    if (rm0 >= total_rows) return;
    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t bn0   = blockIdx.x * 64u;
    if (bn0 >= v_lim) return;
    const uint32_t n_rows = min(BM, total_rows - rm0);

    const uint32_t tid  = threadIdx.x;
    if (tid < BM) {
        if (tid < n_rows) {
            const uint32_t g_rm  = rm0 + tid;
            const uint32_t b_loc = g_rm / num_draft;
            const uint32_t s_loc = g_rm - b_loc * num_draft;
            s_hrow[tid] = b_loc * DSPARK_BLOCK_SIZE + 1u + s_loc;
        } else {
            s_hrow[tid] = 0u;
        }
    }
    __syncthreads();

    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = bn0 + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < v_lim);
    const bool valid_r1 = (r1 < v_lim);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) {
            if (evict) ld_evict_first_256b_u8(u_data + (uint64_t)r0 * K + k_lane, pol, w0a, w0b);
            else       ld_stream_256b_u8(u_data + (uint64_t)r0 * K + k_lane, w0a, w0b);
        }
        if (valid_r1) {
            if (evict) ld_evict_first_256b_u8(u_data + (uint64_t)r1 * K + k_lane, pol, w1a, w1b);
            else       ld_stream_256b_u8(u_data + (uint64_t)r1 * K + k_lane, w1a, w1b);
        }

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 16u; idx += 128u) {
            const uint32_t rm = idx >> 4;
            const uint32_t c0 = (idx & 15u) << 1;
            const uint32_t cs0 = c0 ^ ((c0 & 24u) >> 1);
            if (rm < n_rows) {
                const uint4 xv = *(const uint4*)(h_final + (uint64_t)s_hrow[rm] * K + k0 + c0 * 4u);
                s_x[rm][cs0]      = make_uint2(xv.x, xv.y);
                s_x[rm][cs0 + 1u] = make_uint2(xv.z, xv.w);
            } else {
                s_x[rm][cs0]      = make_uint2(0u, 0u);
                s_x[rm][cs0 + 1u] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.x, w1a.x, s_x, g, t, 0u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.y, w1a.y, s_x, g, t, 1u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.z, w1a.z, s_x, g, t, 2u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.w, w1a.w, s_x, g, t, 3u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.x, w1b.x, s_x, g, t, 4u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.y, w1b.y, s_x, g, t, 5u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.z, w1b.z, s_x, g, t, 6u);
        dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.w, w1b.w, s_x, g, t, 7u);
        __syncthreads();
    }

    const float sc0 = valid_r0 ? dspark_ld_f32_hint(u_scales + r0, pol) : 0.0f;
    const float db0 = valid_r0 ? dspark_ld_f32_hint(d_bias + r0, pol)   : 0.0f;
    const float sc1 = valid_r1 ? dspark_ld_f32_hint(u_scales + r1, pol) : 0.0f;
    const float db1 = valid_r1 ? dspark_ld_f32_hint(d_bias + r1, pol)   : 0.0f;

    auto store_b = [&](uint64_t idx, float v) {
        if constexpr (B_FP16) {
            dspark_st_half_cs(reinterpret_cast<__half*>(b_plus_d_raw) + idx, v);
        } else {
            dspark_st_f32_cs(reinterpret_cast<float*>(b_plus_d_raw) + idx, v);
        }
    };
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ra  = ns * 8u + t * 2u;
        const uint32_t rb_ = ra + 1u;
        if (ra < n_rows) {
            if (valid_r0) store_b((uint64_t)(rm0 + ra) * V + r0, fmaf(d0[ns], sc0, db0));
            if (valid_r1) store_b((uint64_t)(rm0 + ra) * V + r1, fmaf(d2[ns], sc1, db1));
        }
        if (rb_ < n_rows) {
            if (valid_r0) store_b((uint64_t)(rm0 + rb_) * V + r0, fmaf(d1[ns], sc0, db0));
            if (valid_r1) store_b((uint64_t)(rm0 + rb_) * V + r1, fmaf(d3[ns], sc1, db1));
        }
    }
}

/* 2D Warp-Tiled Variable-K Batched FP8 unembed (BN=64, BM in {64, 128}, NW=4, MW=2, 256 th, 1x U read up to 128 rows!) */
template <uint32_t BM, bool B_FP16 = false>
__global__ void __launch_bounds__(256)
dspark_fp8_unembed_batch_k_tc2d_kernel(
    void* __restrict__ b_plus_d_raw,          /* [B, num_draft, V] FP32 or FP16 */
    const uint8_t* __restrict__ u_data,
    const float* __restrict__ u_scales,
    const float* __restrict__ d_bias,
    const __nv_bfloat16* __restrict__ h_final,/* [B, 8, H] BF16 */
    const uint32_t* __restrict__ d_v_limit,
    uint32_t B, uint32_t num_draft, uint32_t V, uint32_t K)
{
    constexpr uint32_t BM_W = BM / 2u;
    constexpr uint32_t NS   = BM_W / 8u;
    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_w[64][33];
    __shared__ uint32_t s_hrow[BM];

    const uint32_t total_rows = B * num_draft;
    const uint32_t rm0 = blockIdx.y * BM;
    if (rm0 >= total_rows) return;
    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t bn0   = blockIdx.x * 64u;
    if (bn0 >= v_lim) return;
    const uint32_t n_rows = min(BM, total_rows - rm0);

    const uint32_t tid    = threadIdx.x;
    if (tid < BM) {
        if (tid < n_rows) {
            const uint32_t g_rm  = rm0 + tid;
            const uint32_t b_loc = g_rm / num_draft;
            const uint32_t s_loc = g_rm - b_loc * num_draft;
            s_hrow[tid] = b_loc * DSPARK_BLOCK_SIZE + 1u + s_loc;
        } else {
            s_hrow[tid] = 0u;
        }
    }
    __syncthreads();

    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t nw     = warp & 3u;
    const uint32_t mw     = warp >> 2;
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;
    const uint32_t m_off  = mw * BM_W;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = bn0 + r0_loc;
    const uint32_t r1     = bn0 + r1_loc;
    const bool valid_r0   = (r0 < v_lim);
    const bool valid_r1   = (r1 < v_lim);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint32_t w_row = tid >> 2;
    const uint32_t w_t   = tid & 3u;
    const uint32_t g_wrow = bn0 + w_row;
    const bool g_wrow_valid = (g_wrow < v_lim);

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        uint4 wa = make_uint4(0u, 0u, 0u, 0u), wb = make_uint4(0u, 0u, 0u, 0u);
        if (g_wrow_valid) {
            const uint8_t* ptr = u_data + (uint64_t)g_wrow * K + k0 + w_t * 32u;
            if (evict) ld_evict_first_256b_u8(ptr, pol, wa, wb);
            else       ld_stream_256b_u8(ptr, wa, wb);
        }
        const uint32_t wcol = w_t * 8u;
        s_w[w_row][wcol + 0u] = wa.x; s_w[w_row][wcol + 1u] = wa.y;
        s_w[w_row][wcol + 2u] = wa.z; s_w[w_row][wcol + 3u] = wa.w;
        s_w[w_row][wcol + 4u] = wb.x; s_w[w_row][wcol + 5u] = wb.y;
        s_w[w_row][wcol + 6u] = wb.z; s_w[w_row][wcol + 7u] = wb.w;

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 16u; idx += 256u) {
            const uint32_t rm = idx >> 4;
            const uint32_t c0 = (idx & 15u) << 1;
            const uint32_t cs0 = c0 ^ ((c0 & 24u) >> 1);
            if (rm < n_rows) {
                const uint4 xv = *(const uint4*)(h_final + (uint64_t)s_hrow[rm] * K + k0 + c0 * 4u);
                s_x[rm][cs0]      = make_uint2(xv.x, xv.y);
                s_x[rm][cs0 + 1u] = make_uint2(xv.z, xv.w);
            } else {
                s_x[rm][cs0]      = make_uint2(0u, 0u);
                s_x[rm][cs0 + 1u] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t kcol = t * 8u;
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t w0 = s_w[r0_loc][kcol + p];
            const uint32_t w1 = s_w[r1_loc][kcol + p];
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0, w1, s_x, g, t, p, m_off);
        }
        __syncthreads();
    }

    const float sc0 = valid_r0 ? dspark_ld_f32_hint(u_scales + r0, pol) : 0.0f;
    const float db0 = valid_r0 ? dspark_ld_f32_hint(d_bias + r0, pol)   : 0.0f;
    const float sc1 = valid_r1 ? dspark_ld_f32_hint(u_scales + r1, pol) : 0.0f;
    const float db1 = valid_r1 ? dspark_ld_f32_hint(d_bias + r1, pol)   : 0.0f;

    auto store_b = [&](uint64_t idx, float v) {
        if constexpr (B_FP16) {
            dspark_st_half_cs(reinterpret_cast<__half*>(b_plus_d_raw) + idx, v);
        } else {
            dspark_st_f32_cs(reinterpret_cast<float*>(b_plus_d_raw) + idx, v);
        }
    };
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ra  = m_off + ns * 8u + t * 2u;
        const uint32_t rb_ = ra + 1u;
        if (ra < n_rows) {
            if (valid_r0) store_b((uint64_t)(rm0 + ra) * V + r0, fmaf(d0[ns], sc0, db0));
            if (valid_r1) store_b((uint64_t)(rm0 + ra) * V + r1, fmaf(d2[ns], sc1, db1));
        }
        if (rb_ < n_rows) {
            if (valid_r0) store_b((uint64_t)(rm0 + rb_) * V + r0, fmaf(d1[ns], sc0, db0));
            if (valid_r1) store_b((uint64_t)(rm0 + rb_) * V + r1, fmaf(d3[ns], sc1, db1));
        }
    }
}

/* Variable-K Batched NVFP4 unembed (BM in {8, 16, 32}, 128 th, K_TILE=256 LDG.256) */
template <uint32_t BM, bool B_FP16 = false>
__global__ void __launch_bounds__(128)
dspark_nvfp4_unembed_batch_k_k256_kernel(
    void* __restrict__ b_plus_d_raw,
    const uint8_t* __restrict__ u_data,
    const uint8_t* __restrict__ u_bscales,
    const float* __restrict__ u_scales,
    const float* __restrict__ d_bias,
    const __nv_bfloat16* __restrict__ h_final,
    const uint32_t* __restrict__ d_v_limit,
    uint32_t B, uint32_t num_draft, uint32_t V, uint32_t K)
{
    constexpr uint32_t NS = BM / 8u;
    __shared__ uint2    s_x[BM][65];
    __shared__ uint32_t s_hrow[BM];

    const uint32_t total_rows = B * num_draft;
    const uint32_t rm0 = blockIdx.y * BM;
    if (rm0 >= total_rows) return;
    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t bn0   = blockIdx.x * 64u;
    if (bn0 >= v_lim) return;
    const uint32_t n_rows = min(BM, total_rows - rm0);

    const uint32_t tid  = threadIdx.x;
    if (tid < BM) {
        if (tid < n_rows) {
            const uint32_t g_rm  = rm0 + tid;
            const uint32_t b_loc = g_rm / num_draft;
            const uint32_t s_loc = g_rm - b_loc * num_draft;
            s_hrow[tid] = b_loc * DSPARK_BLOCK_SIZE + 1u + s_loc;
        } else {
            s_hrow[tid] = 0u;
        }
    }
    __syncthreads();

    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = bn0 + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < v_lim);
    const bool valid_r1 = (r1 < v_lim);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const bool evict   = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            const uint8_t* p0 = u_data + (uint64_t)r0 * rb + (k_lane >> 1);
            if (evict) ld_evict_first_256b_u8(p0, pol, q0a, q0b);
            else       ld_stream_256b_u8(p0, q0a, q0b);
            s0_u32 = dspark_ld_u32_hint(u_bscales + (uint64_t)r0 * J + (k_lane >> 4), pol);
        }
        if (valid_r1) {
            const uint8_t* p1 = u_data + (uint64_t)r1 * rb + (k_lane >> 1);
            if (evict) ld_evict_first_256b_u8(p1, pol, q1a, q1b);
            else       ld_stream_256b_u8(p1, q1a, q1b);
            s1_u32 = dspark_ld_u32_hint(u_bscales + (uint64_t)r1 * J + (k_lane >> 4), pol);
        }

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 32u; idx += 128u) {
            const uint32_t rm = idx >> 5;
            const uint32_t c0 = (idx & 31u) << 1;
            const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2);
            if (rm < n_rows) {
                const uint4 xv = *(const uint4*)(h_final + (uint64_t)s_hrow[rm] * K + k0 + c0 * 4u);
                s_x[rm][cs0]      = make_uint2(xv.x, xv.y);
                s_x[rm][cs0 + 1u] = make_uint2(xv.z, xv.w);
            } else {
                s_x[rm][cs0]      = make_uint2(0u, 0u);
                s_x[rm][cs0 + 1u] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
        e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
        e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);

        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.x, q1a.x, s0a, s1a, s_x, g, t, 0u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.y, q1a.y, s0a, s1a, s_x, g, t, 1u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.z, q1a.z, s0b, s1b, s_x, g, t, 2u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.w, q1a.w, s0b, s1b, s_x, g, t, 3u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.x, q1b.x, s0c, s1c, s_x, g, t, 4u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.y, q1b.y, s0c, s1c, s_x, g, t, 5u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.z, q1b.z, s0d, s1d, s_x, g, t, 6u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.w, q1b.w, s0d, s1d, s_x, g, t, 7u);
        __syncthreads();
    }

    const float sc0 = valid_r0 ? dspark_ld_f32_hint(u_scales + r0, pol) : 0.0f;
    const float db0 = valid_r0 ? dspark_ld_f32_hint(d_bias + r0, pol)   : 0.0f;
    const float sc1 = valid_r1 ? dspark_ld_f32_hint(u_scales + r1, pol) : 0.0f;
    const float db1 = valid_r1 ? dspark_ld_f32_hint(d_bias + r1, pol)   : 0.0f;

    auto store_b = [&](uint64_t idx, float v) {
        if constexpr (B_FP16) {
            dspark_st_half_cs(reinterpret_cast<__half*>(b_plus_d_raw) + idx, v);
        } else {
            dspark_st_f32_cs(reinterpret_cast<float*>(b_plus_d_raw) + idx, v);
        }
    };
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ra  = ns * 8u + t * 2u;
        const uint32_t rb_ = ra + 1u;
        if (ra < n_rows) {
            if (valid_r0) store_b((uint64_t)(rm0 + ra) * V + r0, fmaf(d0[ns], sc0, db0));
            if (valid_r1) store_b((uint64_t)(rm0 + ra) * V + r1, fmaf(d2[ns], sc1, db1));
        }
        if (rb_ < n_rows) {
            if (valid_r0) store_b((uint64_t)(rm0 + rb_) * V + r0, fmaf(d1[ns], sc0, db0));
            if (valid_r1) store_b((uint64_t)(rm0 + rb_) * V + r1, fmaf(d3[ns], sc1, db1));
        }
    }
}

/* 2D Warp-Tiled Variable-K Batched NVFP4 unembed (BN=64, BM in {64, 128}, NW=4, MW=2, 256 th, 1x U read up to 128 rows!) */
template <uint32_t BM, bool B_FP16 = false>
__global__ void __launch_bounds__(256)
dspark_nvfp4_unembed_batch_k_tc2d_kernel(
    void* __restrict__ b_plus_d_raw,
    const uint8_t* __restrict__ u_data,
    const uint8_t* __restrict__ u_bscales,
    const float* __restrict__ u_scales,
    const float* __restrict__ d_bias,
    const __nv_bfloat16* __restrict__ h_final,
    const uint32_t* __restrict__ d_v_limit,
    uint32_t B, uint32_t num_draft, uint32_t V, uint32_t K)
{
    constexpr uint32_t BM_W = BM / 2u;
    constexpr uint32_t NS   = BM_W / 8u;
    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_q[64][17];
    __shared__ uint16_t s_bs[64][4];
    __shared__ uint32_t s_hrow[BM];

    const uint32_t total_rows = B * num_draft;
    const uint32_t rm0 = blockIdx.y * BM;
    if (rm0 >= total_rows) return;
    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t bn0   = blockIdx.x * 64u;
    if (bn0 >= v_lim) return;
    const uint32_t n_rows = min(BM, total_rows - rm0);

    const uint32_t tid    = threadIdx.x;
    if (tid < BM) {
        if (tid < n_rows) {
            const uint32_t g_rm  = rm0 + tid;
            const uint32_t b_loc = g_rm / num_draft;
            const uint32_t s_loc = g_rm - b_loc * num_draft;
            s_hrow[tid] = b_loc * DSPARK_BLOCK_SIZE + 1u + s_loc;
        } else {
            s_hrow[tid] = 0u;
        }
    }
    __syncthreads();

    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t nw     = warp & 3u;
    const uint32_t mw     = warp >> 2;
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;
    const uint32_t m_off  = mw * BM_W;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = bn0 + r0_loc;
    const uint32_t r1     = bn0 + r1_loc;
    const bool valid_r0   = (r0 < v_lim);
    const bool valid_r1   = (r1 < v_lim);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t rb    = (uint64_t)(K >> 1);
    const uint64_t J     = (uint64_t)(K >> 4);
    const bool evict     = (gridDim.y == 1u);
    const uint64_t pol   = l2_evict_first_policy();
    const uint32_t w_row = tid >> 2;
    const uint32_t w_t   = tid & 3u;
    const uint32_t g_wrow = bn0 + w_row;
    const bool g_wrow_valid = (g_wrow < v_lim);

    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        const uint32_t k_lane = k0 + w_t * 32u;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        uint16_t bsv = 0u;
        if (g_wrow_valid) {
            const uint8_t* ptr = u_data + (uint64_t)g_wrow * rb + (k_lane >> 1);
            qv  = evict ? ld_evict_first_u4(ptr, pol) : ld_cs_u4(ptr);
            bsv = dspark_ld_u16_hint(u_bscales + (uint64_t)g_wrow * J + (k_lane >> 4), pol);
        }
        const uint32_t qcol = w_t * 4u;
        s_q[w_row][qcol + 0u] = qv.x;
        s_q[w_row][qcol + 1u] = qv.y;
        s_q[w_row][qcol + 2u] = qv.z;
        s_q[w_row][qcol + 3u] = qv.w;
        s_bs[w_row][w_t]      = bsv;

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 16u; idx += 256u) {
            const uint32_t rm = idx >> 4;
            if (rm < n_rows) {
                const uint32_t c0  = (idx & 15u) << 1;
                const uint32_t cs0 = c0 ^ ((c0 & 24u) >> 1);
                const uint4 xv = *(const uint4*)(h_final + (uint64_t)s_hrow[rm] * K + k0 + c0 * 4u);
                s_x[rm][cs0]      = make_uint2(xv.x, xv.y);
                s_x[rm][cs0 + 1u] = make_uint2(xv.z, xv.w);
            }
        }
        __syncthreads();

        uint32_t s0a, s0b, s1a, s1b;
        e4m3x2_to_bf16x2_pair_sm121(s_bs[r0_loc][t], s0a, s0b);
        e4m3x2_to_bf16x2_pair_sm121(s_bs[r1_loc][t], s1a, s1b);
        const uint32_t qc = t * 4u;
        if constexpr (BM == 128u) {
            /* Fast-path when n_rows <= 96 (e.g. B=32, K=3 -> 96 rows): mw=1 only needs NS=4! */
            if (m_off + 32u >= n_rows) {
                auto step4 = [&](uint32_t q0, uint32_t q1, uint32_t sc0, uint32_t sc1, uint32_t p) {
                    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                    e2m1x8_scaled_to_bf16x2x4_sm121(q0, sc0, a0_0, a2_0, a0_1, a2_1);
                    e2m1x8_scaled_to_bf16x2x4_sm121(q1, sc1, a1_0, a3_0, a1_1, a3_1);
                    const uint32_t c0  = t * 8u + p * 2u;
                    const uint32_t cs0 = c0 ^ ((c0 & 24u) >> 1);
                    const uint32_t c1  = c0 + 1u;
                    const uint32_t cs1 = c1 ^ ((c1 & 24u) >> 1);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        const uint2 xv0 = s_x[m_off + ns * 8u + g][cs0];
                        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
                        const uint2 xv1 = s_x[m_off + ns * 8u + g][cs1];
                        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_1, a1_1, a2_1, a3_1, xv1.x, xv1.y);
                    }
                };
                step4(s_q[r0_loc][qc + 0u], s_q[r1_loc][qc + 0u], s0a, s1a, 0u);
                step4(s_q[r0_loc][qc + 1u], s_q[r1_loc][qc + 1u], s0a, s1a, 1u);
                step4(s_q[r0_loc][qc + 2u], s_q[r1_loc][qc + 2u], s0b, s1b, 2u);
                step4(s_q[r0_loc][qc + 3u], s_q[r1_loc][qc + 3u], s0b, s1b, 3u);
            } else {
                dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 0u], s_q[r1_loc][qc + 0u], s0a, s1a, s_x, g, t, 0u, m_off);
                dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 1u], s_q[r1_loc][qc + 1u], s0a, s1a, s_x, g, t, 1u, m_off);
                dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 2u], s_q[r1_loc][qc + 2u], s0b, s1b, s_x, g, t, 2u, m_off);
                dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 3u], s_q[r1_loc][qc + 3u], s0b, s1b, s_x, g, t, 3u, m_off);
            }
        } else {
            dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 0u], s_q[r1_loc][qc + 0u], s0a, s1a, s_x, g, t, 0u, m_off);
            dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 1u], s_q[r1_loc][qc + 1u], s0a, s1a, s_x, g, t, 1u, m_off);
            dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 2u], s_q[r1_loc][qc + 2u], s0b, s1b, s_x, g, t, 2u, m_off);
            dspark_nvfp4_mma_step8_batch_k128(d0, d1, d2, d3, s_q[r0_loc][qc + 3u], s_q[r1_loc][qc + 3u], s0b, s1b, s_x, g, t, 3u, m_off);
        }
        __syncthreads();
    }

    const float sc0 = valid_r0 ? dspark_ld_f32_hint(u_scales + r0, pol) : 0.0f;
    const float db0 = valid_r0 ? dspark_ld_f32_hint(d_bias + r0, pol)   : 0.0f;
    const float sc1 = valid_r1 ? dspark_ld_f32_hint(u_scales + r1, pol) : 0.0f;
    const float db1 = valid_r1 ? dspark_ld_f32_hint(d_bias + r1, pol)   : 0.0f;

    auto store_b = [&](uint64_t idx, float v) {
        if constexpr (B_FP16) {
            dspark_st_half_cs(reinterpret_cast<__half*>(b_plus_d_raw) + idx, v);
        } else {
            dspark_st_f32_cs(reinterpret_cast<float*>(b_plus_d_raw) + idx, v);
        }
    };
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ra  = m_off + ns * 8u + t * 2u;
        const uint32_t rb_ = ra + 1u;
        if (ra < n_rows) {
            if (valid_r0) store_b((uint64_t)(rm0 + ra) * V + r0, fmaf(d0[ns], sc0, db0));
            if (valid_r1) store_b((uint64_t)(rm0 + ra) * V + r1, fmaf(d2[ns], sc1, db1));
        }
        if (rb_ < n_rows) {
            if (valid_r0) store_b((uint64_t)(rm0 + rb_) * V + r0, fmaf(d1[ns], sc0, db0));
            if (valid_r1) store_b((uint64_t)(rm0 + rb_) * V + r1, fmaf(d3[ns], sc1, db1));
        }
    }
}

/* Variable-K Batched BF16 SM121 TC unembed (BN=64, BM in {8, 16, 32}, 128 th, K_TILE=64 LDG.256, dynamic d_v_limit!) */
template <uint32_t NS, uint32_t BM>
__device__ __forceinline__ void dspark_bf16_mma_step4_batch(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t w0_lo, uint32_t w0_hi, uint32_t w1_lo, uint32_t w1_hi,
    const uint2 (&s_x)[BM][17], uint32_t g, uint32_t t, uint32_t p,
    uint32_t m_off = 0u)
{
    const uint32_t c = t * 4u + p;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint2 xv = s_x[m_off + ns * 8u + g][c];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], w0_lo, w1_lo, w0_hi, w1_hi, xv.x, xv.y);
    }
}

template <uint32_t BM>
__global__ void __launch_bounds__(128)
dspark_bf16_unembed_batch_k_nw4_kernel(
    float* __restrict__ b_plus_d,             /* [B, num_draft, V] FP32 */
    const __nv_bfloat16* __restrict__ u_data, /* [V, K] BF16 */
    const float* __restrict__ d_bias,         /* [V] FP32 */
    const __nv_bfloat16* __restrict__ h_final,/* [B, 8, K] BF16 */
    const uint32_t* __restrict__ d_v_limit,
    uint32_t B, uint32_t num_draft, uint32_t V, uint32_t K)
{
    constexpr uint32_t NS = BM / 8u;
    __shared__ uint2    s_x[BM][17];
    __shared__ uint32_t s_hrow[BM];

    const uint32_t total_rows = B * num_draft;
    const uint32_t rm0 = blockIdx.y * BM;
    if (rm0 >= total_rows) return;
    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t bn0   = blockIdx.x * 64u;
    if (bn0 >= v_lim) return;
    const uint32_t n_rows = min(BM, total_rows - rm0);

    const uint32_t tid = threadIdx.x;
    if (tid < BM) {
        if (tid < n_rows) {
            const uint32_t g_rm  = rm0 + tid;
            const uint32_t b_loc = g_rm / num_draft;
            const uint32_t s_loc = g_rm - b_loc * num_draft;
            s_hrow[tid] = b_loc * DSPARK_BLOCK_SIZE + 1u + s_loc;
        } else {
            s_hrow[tid] = 0u;
        }
    }
    __syncthreads();

    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = bn0 + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < v_lim);
    const bool valid_r1 = (r1 < v_lim);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        const uint32_t k_lane = k0 + t * 16u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) {
            if (evict) ld_evict_first_256b_u8(u_data + (uint64_t)r0 * K + k_lane, pol, w0a, w0b);
            else       ld_stream_256b_u8(u_data + (uint64_t)r0 * K + k_lane, w0a, w0b);
        }
        if (valid_r1) {
            if (evict) ld_evict_first_256b_u8(u_data + (uint64_t)r1 * K + k_lane, pol, w1a, w1b);
            else       ld_stream_256b_u8(u_data + (uint64_t)r1 * K + k_lane, w1a, w1b);
        }

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 8u; idx += 128u) {
            const uint32_t rm = idx >> 3;
            const uint32_t c0 = (idx & 7u) << 1;
            if (rm < n_rows) {
                const uint4 xv = *(const uint4*)(h_final + (uint64_t)s_hrow[rm] * K + k0 + c0 * 4u);
                s_x[rm][c0]      = make_uint2(xv.x, xv.y);
                s_x[rm][c0 + 1u] = make_uint2(xv.z, xv.w);
            } else {
                s_x[rm][c0]      = make_uint2(0u, 0u);
                s_x[rm][c0 + 1u] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        dspark_bf16_mma_step4_batch(d0, d1, d2, d3, w0a.x, w0a.y, w1a.x, w1a.y, s_x, g, t, 0u);
        dspark_bf16_mma_step4_batch(d0, d1, d2, d3, w0a.z, w0a.w, w1a.z, w1a.w, s_x, g, t, 1u);
        dspark_bf16_mma_step4_batch(d0, d1, d2, d3, w0b.x, w0b.y, w1b.x, w1b.y, s_x, g, t, 2u);
        dspark_bf16_mma_step4_batch(d0, d1, d2, d3, w0b.z, w0b.w, w1b.z, w1b.w, s_x, g, t, 3u);
        __syncthreads();
    }

    const float db0 = valid_r0 ? dspark_ld_f32_hint(d_bias + r0, pol) : 0.0f;
    const float db1 = valid_r1 ? dspark_ld_f32_hint(d_bias + r1, pol) : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ra  = ns * 8u + t * 2u;
        const uint32_t rb_ = ra + 1u;
        if (ra < n_rows) {
            if (valid_r0) dspark_st_f32_cs(b_plus_d + (uint64_t)(rm0 + ra) * V + r0, d0[ns] + db0);
            if (valid_r1) dspark_st_f32_cs(b_plus_d + (uint64_t)(rm0 + ra) * V + r1, d2[ns] + db1);
        }
        if (rb_ < n_rows) {
            if (valid_r0) dspark_st_f32_cs(b_plus_d + (uint64_t)(rm0 + rb_) * V + r0, d1[ns] + db0);
            if (valid_r1) dspark_st_f32_cs(b_plus_d + (uint64_t)(rm0 + rb_) * V + r1, d3[ns] + db1);
        }
    }
}

/* 2D Warp-Tiled Variable-K Batched BF16 unembed (BN=64, BM in {64, 128}, NW=4, MW=2, 256 th, 1x U read up to 128 rows!) */
template <uint32_t BM>
__global__ void __launch_bounds__(256)
dspark_bf16_unembed_batch_k_tc2d_kernel(
    float* __restrict__ b_plus_d,             /* [B, num_draft, V] FP32 */
    const __nv_bfloat16* __restrict__ u_data, /* [V, K] BF16 */
    const float* __restrict__ d_bias,         /* [V] FP32 */
    const __nv_bfloat16* __restrict__ h_final,/* [B, 8, K] BF16 */
    const uint32_t* __restrict__ d_v_limit,
    uint32_t B, uint32_t num_draft, uint32_t V, uint32_t K)
{
    constexpr uint32_t BM_W = BM / 2u;
    constexpr uint32_t NS   = BM_W / 8u;
    __shared__ uint2    s_x[BM][17];
    __shared__ uint32_t s_w[64][33];
    __shared__ uint32_t s_hrow[BM];

    const uint32_t total_rows = B * num_draft;
    const uint32_t rm0 = blockIdx.y * BM;
    if (rm0 >= total_rows) return;
    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t bn0   = blockIdx.x * 64u;
    if (bn0 >= v_lim) return;
    const uint32_t n_rows = min(BM, total_rows - rm0);

    const uint32_t tid = threadIdx.x;
    if (tid < BM) {
        if (tid < n_rows) {
            const uint32_t g_rm  = rm0 + tid;
            const uint32_t b_loc = g_rm / num_draft;
            const uint32_t s_loc = g_rm - b_loc * num_draft;
            s_hrow[tid] = b_loc * DSPARK_BLOCK_SIZE + 1u + s_loc;
        } else {
            s_hrow[tid] = 0u;
        }
    }
    __syncthreads();

    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t nw     = warp & 3u;
    const uint32_t mw     = warp >> 2;
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;
    const uint32_t m_off  = mw * BM_W;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = bn0 + r0_loc;
    const uint32_t r1     = bn0 + r1_loc;
    const bool valid_r0   = (r0 < v_lim);
    const bool valid_r1   = (r1 < v_lim);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict        = (gridDim.y == 1u);
    const uint64_t pol      = l2_evict_first_policy();
    const uint32_t w_row    = tid >> 2;
    const uint32_t w_t      = tid & 3u;
    const uint32_t g_wrow   = bn0 + w_row;
    const bool g_wrow_valid = (g_wrow < v_lim);

    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        uint4 wa = make_uint4(0u, 0u, 0u, 0u), wb = make_uint4(0u, 0u, 0u, 0u);
        if (g_wrow_valid) {
            const __nv_bfloat16* ptr = u_data + (uint64_t)g_wrow * K + k0 + w_t * 16u;
            if (evict) ld_evict_first_256b_u8(ptr, pol, wa, wb);
            else       ld_stream_256b_u8(ptr, wa, wb);
        }
        const uint32_t wcol = w_t * 8u;
        s_w[w_row][wcol + 0u] = wa.x; s_w[w_row][wcol + 1u] = wa.y;
        s_w[w_row][wcol + 2u] = wa.z; s_w[w_row][wcol + 3u] = wa.w;
        s_w[w_row][wcol + 4u] = wb.x; s_w[w_row][wcol + 5u] = wb.y;
        s_w[w_row][wcol + 6u] = wb.z; s_w[w_row][wcol + 7u] = wb.w;

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 8u; idx += 256u) {
            const uint32_t rm = idx >> 3;
            const uint32_t c0 = (idx & 7u) << 1;
            if (rm < n_rows) {
                const uint4 xv = *(const uint4*)(h_final + (uint64_t)s_hrow[rm] * K + k0 + c0 * 4u);
                s_x[rm][c0]      = make_uint2(xv.x, xv.y);
                s_x[rm][c0 + 1u] = make_uint2(xv.z, xv.w);
            } else {
                s_x[rm][c0]      = make_uint2(0u, 0u);
                s_x[rm][c0 + 1u] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t kcol = t * 8u;
        if constexpr (BM == 128u) {
            if (m_off + 32u >= n_rows) {
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t w0_lo = s_w[r0_loc][kcol + p * 2u];
                    const uint32_t w0_hi = s_w[r0_loc][kcol + p * 2u + 1u];
                    const uint32_t w1_lo = s_w[r1_loc][kcol + p * 2u];
                    const uint32_t w1_hi = s_w[r1_loc][kcol + p * 2u + 1u];
                    const uint32_t c     = t * 4u + p;
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 4u; ++ns) {
                        const uint2 xv = s_x[m_off + ns * 8u + g][c];
                        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], w0_lo, w1_lo, w0_hi, w1_hi, xv.x, xv.y);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    dspark_bf16_mma_step4_batch(
                        d0, d1, d2, d3,
                        s_w[r0_loc][kcol + p * 2u], s_w[r0_loc][kcol + p * 2u + 1u],
                        s_w[r1_loc][kcol + p * 2u], s_w[r1_loc][kcol + p * 2u + 1u],
                        s_x, g, t, p, m_off);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                dspark_bf16_mma_step4_batch(
                    d0, d1, d2, d3,
                    s_w[r0_loc][kcol + p * 2u], s_w[r0_loc][kcol + p * 2u + 1u],
                    s_w[r1_loc][kcol + p * 2u], s_w[r1_loc][kcol + p * 2u + 1u],
                    s_x, g, t, p, m_off);
            }
        }
        __syncthreads();
    }

    const float db0 = valid_r0 ? dspark_ld_f32_hint(d_bias + r0, pol) : 0.0f;
    const float db1 = valid_r1 ? dspark_ld_f32_hint(d_bias + r1, pol) : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ra  = m_off + ns * 8u + t * 2u;
        const uint32_t rb_ = ra + 1u;
        if (ra < n_rows) {
            if (valid_r0) dspark_st_f32_cs(b_plus_d + (uint64_t)(rm0 + ra) * V + r0, d0[ns] + db0);
            if (valid_r1) dspark_st_f32_cs(b_plus_d + (uint64_t)(rm0 + ra) * V + r1, d2[ns] + db1);
        }
        if (rb_ < n_rows) {
            if (valid_r0) dspark_st_f32_cs(b_plus_d + (uint64_t)(rm0 + rb_) * V + r0, d1[ns] + db0);
            if (valid_r1) dspark_st_f32_cs(b_plus_d + (uint64_t)(rm0 + rb_) * V + r1, d3[ns] + db1);
        }
    }
}

/* ============================================================================
 * 7. Markov Head RNN + Fused Folded-Unembed Logits + Argmax Kernels
 * ============================================================================ */

/* Fused static RNN projection:
 *   static_in[m, r] = dot(W_h[r], h[m + 1]) + dot(W_f[r], f_rnn) + b_rnn[r]
 * for m in 0..6, r in 0..767.
 * Grid: 192 CTAs (4 rows/CTA, 1 warp/row), Block: 128 threads, SMEM: 8.2 KiB, zero spills. */
__global__ void __launch_bounds__(128)
dspark_rnn_static_proj_kernel(
    float* __restrict__ static_in,            /* [7, 768] FP32 */
    const __nv_bfloat16* __restrict__ w_h,    /* [768, 2304] BF16 */
    const __nv_bfloat16* __restrict__ w_f,    /* [768, 2304] BF16 */
    const __nv_bfloat16* __restrict__ b_rnn,  /* [768] BF16 */
    const __nv_bfloat16* __restrict__ h_masks,/* [7, 2304] BF16 (h[1..7]) */
    const __nv_bfloat16* __restrict__ f_rnn,  /* [2304] BF16 */
    uint32_t out_dim, uint32_t H)
{
    __shared__ float s_hf[8][256]; /* rows 0..6 = h[1..7], row 7 = f_rnn (8 KiB) */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r    = blockIdx.x * 4u + warp;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, accf = 0.0f;

    const __nv_bfloat16* wh_row = (r < out_dim) ? (w_h + (uint64_t)r * H) : nullptr;
    const __nv_bfloat16* wf_row = (r < out_dim) ? (w_f + (uint64_t)r * H) : nullptr;
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < H; k0 += 256u) {
        /* 128 threads load 8 * 256 = 2048 elements = 512 uint2s (4 uint2s/thread) */
        #pragma unroll
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t slot = idx >> 6;        /* 0..7 */
            const uint32_t c    = (idx & 63u) * 4u;/* 0..252 */
            const __nv_bfloat16* src = (slot < DSPARK_NUM_DRAFT)
                ? (h_masks + (uint64_t)slot * H + k0 + c)
                : (f_rnn + k0 + c);
            const uint2 v = *(const uint2*)src;
            s_hf[slot][c + 0u] = bf16x2_lo_f32(v.x);
            s_hf[slot][c + 1u] = bf16x2_hi_f32(v.x);
            s_hf[slot][c + 2u] = bf16x2_lo_f32(v.y);
            s_hf[slot][c + 3u] = bf16x2_hi_f32(v.y);
        }
        __syncthreads();

        if (r < out_dim) {
            const uint32_t lc = lane * 8u;
            const uint4 wh = ld_evict_first_u4(wh_row + k0 + lc, pol);
            const uint4 wf = ld_evict_first_u4(wf_row + k0 + lc, pol);

            acc0 += bf16_oct_dot(wh, *(const float4*)(&s_hf[0][lc]), *(const float4*)(&s_hf[0][lc + 4u]));
            acc1 += bf16_oct_dot(wh, *(const float4*)(&s_hf[1][lc]), *(const float4*)(&s_hf[1][lc + 4u]));
            acc2 += bf16_oct_dot(wh, *(const float4*)(&s_hf[2][lc]), *(const float4*)(&s_hf[2][lc + 4u]));
            acc3 += bf16_oct_dot(wh, *(const float4*)(&s_hf[3][lc]), *(const float4*)(&s_hf[3][lc + 4u]));
            acc4 += bf16_oct_dot(wh, *(const float4*)(&s_hf[4][lc]), *(const float4*)(&s_hf[4][lc + 4u]));
            acc5 += bf16_oct_dot(wh, *(const float4*)(&s_hf[5][lc]), *(const float4*)(&s_hf[5][lc + 4u]));
            acc6 += bf16_oct_dot(wh, *(const float4*)(&s_hf[6][lc]), *(const float4*)(&s_hf[6][lc + 4u]));
            accf += bf16_oct_dot(wf, *(const float4*)(&s_hf[7][lc]), *(const float4*)(&s_hf[7][lc + 4u]));
        }
        __syncthreads();
    }

    if (r < out_dim) {
        acc0 = warp_sum(acc0); acc1 = warp_sum(acc1); acc2 = warp_sum(acc2); acc3 = warp_sum(acc3);
        acc4 = warp_sum(acc4); acc5 = warp_sum(acc5); acc6 = warp_sum(acc6); accf = warp_sum(accf);
        if (lane == 0u) {
            const float base = accf + __bfloat162float(b_rnn[r]);
            static_in[0u * out_dim + r] = acc0 + base;
            static_in[1u * out_dim + r] = acc1 + base;
            static_in[2u * out_dim + r] = acc2 + base;
            static_in[3u * out_dim + r] = acc3 + base;
            static_in[4u * out_dim + r] = acc4 + base;
            static_in[5u * out_dim + r] = acc5 + base;
            static_in[6u * out_dim + r] = acc6 + base;
        }
    }
}

/* Single serial RNN recurrence step (step in 0..6, corresponding to i = 1..7):
 *   [g_i, a_i, o_i] = W_dyn @ [s_{i-1}; markov_w1[y_{i-1}]] + static_in[step]
 *   z_i = sigmoid(g_i)
 *   s_i = z_i * s_{i-1} + (1 - z_i) * tanh(a_i)
 *   l_i = tanh(o_i)
 * Grid: 64 CTAs (4 rank indices/CTA, 1 warp/index), Block: 128 threads, SMEM: 2 KiB. */
__global__ void __launch_bounds__(128)
dspark_rnn_step_kernel(
    const float* __restrict__ d_s_in,          /* [256] FP32 in (read-only: zero cross-CTA race!) */
    float* __restrict__ d_s_out,               /* [256] FP32 out (disjoint ping-pong buffer!) */
    float* __restrict__ d_l_out,               /* [256] FP32 out */
    float* __restrict__ d_debug_s,             /* [7, 256] or nullptr */
    float* __restrict__ d_debug_l,             /* [7, 256] or nullptr */
    const __nv_bfloat16* __restrict__ w_dyn,   /* [768, 512] BF16 */
    const __nv_bfloat16* __restrict__ markov_w1,/* [vocab_size, 256] BF16 */
    const float* __restrict__ static_in,       /* [7, 768] FP32 */
    const DSparkDeviceParams* __restrict__ params,
    uint32_t step,
    uint32_t R,
    uint32_t vocab_size)
{
    __shared__ float s_in[2u * kMaxMarkovRank]; /* 512 floats = 2 KiB */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    int32_t prev_tok = (step == 0u) ? params->anchor_token : params->draft_out[step - 1u];
    if (prev_tok < 0) prev_tok = 0;
    if ((uint32_t)prev_tok >= vocab_size) prev_tok = (int32_t)(vocab_size - 1u);
    const __nv_bfloat16* emb = markov_w1 + (uint64_t)(uint32_t)prev_tok * R;

    /* Load [s_{i-1}; markov_w1[y_{i-1}]] into shared memory (round s_prev to BF16-exact? Keep FP32!). */
    for (uint32_t i = tid; i < R; i += blockDim.x) {
        s_in[i]     = (step == 0u) ? 0.0f : d_s_in[i];
        s_in[R + i] = __bfloat162float(emb[i]);
    }
    __syncthreads();

    const uint32_t j = blockIdx.x * 4u + warp;
    if (j >= R) return;

    const uint32_t K = 2u * R; /* 512 */
    const uint32_t k_off = lane * 16u; /* 32 lanes * 16 = 512 */
    const float4 x0 = *(const float4*)(&s_in[k_off + 0u]);
    const float4 x1 = *(const float4*)(&s_in[k_off + 4u]);
    const float4 x2 = *(const float4*)(&s_in[k_off + 8u]);
    const float4 x3 = *(const float4*)(&s_in[k_off + 12u]);

    const uint32_t rg = j;
    const uint32_t ra = j + R;
    const uint32_t ro = j + 2u * R;

    const uint4* wg = (const uint4*)(w_dyn + (uint64_t)rg * K + k_off);
    const uint4* wa = (const uint4*)(w_dyn + (uint64_t)ra * K + k_off);
    const uint4* wo = (const uint4*)(w_dyn + (uint64_t)ro * K + k_off);

    float dg = bf16_oct_dot(wg[0], x0, x1) + bf16_oct_dot(wg[1], x2, x3);
    float da = bf16_oct_dot(wa[0], x0, x1) + bf16_oct_dot(wa[1], x2, x3);
    float do_ = bf16_oct_dot(wo[0], x0, x1) + bf16_oct_dot(wo[1], x2, x3);

    dg  = warp_sum(dg);
    da  = warp_sum(da);
    do_ = warp_sum(do_);

    if (lane == 0u) {
        const float* st_row = static_in + (uint64_t)step * (3u * R);
        const float g_val = dg  + st_row[rg];
        const float a_val = da  + st_row[ra];
        const float o_val = do_ + st_row[ro];

        const float z_val = dev_sigmoid(g_val);
        const float s_prev = s_in[j];
        const float s_new = fmaf(z_val, s_prev, (1.0f - z_val) * tanhf(a_val));
        const float l_new = tanhf(o_val);

        d_s_out[j] = s_new;
        d_l_out[j] = l_new;
        if (d_debug_s) d_debug_s[(uint64_t)step * R + j] = s_new;
        if (d_debug_l) d_debug_l[(uint64_t)step * R + j] = l_new;
    }
}

/* Shared helper: block-level argmax reduction across 128 threads -> 1 winner per CTA. */
__device__ __forceinline__ void dspark_cta_argmax_128(
    float val, int32_t idx, float* __restrict__ out_vals, int32_t* __restrict__ out_idxs)
{
    __shared__ float   sm_v[4];
    __shared__ int32_t sm_i[4];

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, val, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
    const uint32_t tid = threadIdx.x;
    if ((tid & 31u) == 0u) {
        sm_v[tid >> 5] = val;
        sm_i[tid >> 5] = idx;
    }
    __syncthreads();

    if (tid == 0u) {
        float   bv = sm_v[0];
        int32_t bi = sm_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        out_vals[blockIdx.x] = bv;
        out_idxs[blockIdx.x] = bi;
    }
}

/* Self-resetting last-CTA fused stage-2 argmax (eliminates separate 1-CTA stage-2 launch & barrier drain!).
 * CUDA-Graph safe: last CTA resets *done_counter = 0 before exit. */
__device__ __forceinline__ void dspark_cta_argmax_128_fused(
    float val, int32_t idx,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_idxs,
    uint32_t* __restrict__ done_counter,
    int32_t* __restrict__ tok_out,
    const DSparkDeviceParams* __restrict__ chain_params,
    int32_t* __restrict__ chain_out,
    bool is_chain2_step0)
{
    dspark_cta_argmax_128(val, idx, out_vals, out_idxs);
    if (!done_counter) return;

    __threadfence();
    __shared__ uint32_t s_is_last;
    if (threadIdx.x == 0u) {
        s_is_last = (atomicAdd(done_counter, 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (threadIdx.x == 0u) *done_counter = 0u;

    if (threadIdx.x < 32u) {
        float   bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (uint32_t i = threadIdx.x; i < gridDim.x; i += 32u) {
            float v;
            int32_t id;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(out_vals + i) : "memory");
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(id) : "l"(out_idxs + i) : "memory");
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (threadIdx.x == 0u) {
            *tok_out = bi;
            if (is_chain2_step0 && chain_params && chain_out) {
                chain_out[0] = chain_params->anchor_token;
                #pragma unroll
                for (uint32_t j = 0u; j < DSPARK_NUM_DRAFT; ++j) {
                    chain_out[1u + j] = chain_params->draft_out[j];
                }
            }
        }
    }
}

/* Fused F @ l_i + B_plus_d[step] + Argmax (BF16: 16 threads/row, 256-bit loads -> 8 rows/CTA/iter). */
__global__ void __launch_bounds__(128)
dspark_markov_logits_argmax_bf16_kernel(
    float* __restrict__ argmax_vals,
    int32_t* __restrict__ argmax_idxs,
    float* __restrict__ logits_out, /* [V] rank-ordered or nullptr */
    const __nv_bfloat16* __restrict__ f_data, /* [V, 256] */
    const float* __restrict__ b_plus_d,       /* [7, V] */
    const float* __restrict__ d_l,            /* [256] */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t step, uint32_t V, float softcap,
    uint32_t* __restrict__ done_counter = nullptr,
    int32_t* __restrict__ tok_out = nullptr,
    const DSparkDeviceParams* __restrict__ chain_params = nullptr,
    int32_t* __restrict__ chain_out = nullptr,
    bool is_chain2_step0 = false)
{
    __shared__ alignas(16) float s_l[256];
    const uint32_t tid = threadIdx.x;
    s_l[tid]        = d_l[tid];
    s_l[tid + 128u] = d_l[tid + 128u];
    __syncthreads();

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t sub   = tid & 15u; /* 0..15 (16 BF16 = 32 B per thread -> 256 BF16/row) */
    const uint32_t row_w = tid >> 4;  /* 0..7 (8 rows per CTA per iter) */
    const uint32_t k0    = sub * 16u;

    const float4 x0 = *(const float4*)(&s_l[k0 + 0u]);
    const float4 x1 = *(const float4*)(&s_l[k0 + 4u]);
    const float4 x2 = *(const float4*)(&s_l[k0 + 8u]);
    const float4 x3 = *(const float4*)(&s_l[k0 + 12u]);

    const float* b_row = b_plus_d + (uint64_t)step * V;
    float* l_row = logits_out;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const uint64_t pol_evict = l2_evict_first_policy();
    const uint64_t pol_keep  = dspark_l2_evict_last_policy();

    float   best_v = -FLT_MAX;
    int32_t best_i = (int32_t)V;

    const uint32_t stride_rows = gridDim.x * 8u;
    for (uint32_t r_base = blockIdx.x * 8u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r = r_base + row_w;
        float p = 0.0f;
        if (r < v_lim) {
            const uint64_t pol = (r < f_pin_rows) ? pol_keep : pol_evict;
            uint4 w0, w1;
            ld_evict_first_256b_u8(f_data + (uint64_t)r * 256u + k0, pol, w0, w1);
            p = bf16_oct_dot(w0, x0, x1) + bf16_oct_dot(w1, x2, x3);
        }
        p += __shfl_xor_sync(0xffffffffu, p, 1);
        p += __shfl_xor_sync(0xffffffffu, p, 2);
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        if (sub == 0u && r < v_lim) {
            const float raw = b_row[r] + p;
            if (l_row) l_row[r] = (softcap > 0.0f) ? (softcap * tanhf(raw * inv_cap)) : raw;
            if (dspark_better_rank(raw, r, best_v, best_i, d_rank_to_tok, V)) {
                best_v = raw;
                best_i = (int32_t)r;
            }
        }
    }
    if (sub == 0u && best_i < (int32_t)V) {
        best_i = d_rank_to_tok[best_i];
    }
    if (l_row && v_lim < V) {
        for (uint32_t r = v_lim + blockIdx.x * blockDim.x + tid; r < V; r += gridDim.x * blockDim.x) {
            l_row[r] = -FLT_MAX;
        }
    }
    dspark_cta_argmax_128_fused(best_v, best_i, argmax_vals, argmax_idxs,
                                done_counter, tok_out, chain_params, chain_out, is_chain2_step0);
}

/* Fused F @ l_i + B_plus_d[step] + Argmax (FP8_ROW: 8 threads/row, 256-bit loads -> 16 rows/CTA/iter). */
template <bool B_FP16 = false>
__global__ void __launch_bounds__(128)
dspark_markov_logits_argmax_fp8_kernel(
    float* __restrict__ argmax_vals,
    int32_t* __restrict__ argmax_idxs,
    float* __restrict__ logits_out,
    const uint8_t* __restrict__ f_data, /* [V, 256] */
    const float* __restrict__ f_scales, /* [V] */
    const void* __restrict__ b_plus_d_raw, /* [7, V] FP32 or FP16 */
    const float* __restrict__ d_l,      /* [256] */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t step, uint32_t V, float softcap,
    uint32_t* __restrict__ done_counter = nullptr,
    int32_t* __restrict__ tok_out = nullptr,
    const DSparkDeviceParams* __restrict__ chain_params = nullptr,
    int32_t* __restrict__ chain_out = nullptr,
    bool is_chain2_step0 = false)
{
    __shared__ alignas(16) float s_l[8][36]; /* stride 36 floats = 4 banks apart -> ZERO 8-way LDS.128 conflicts! */
    const uint32_t tid = threadIdx.x;
    {
        const uint32_t i0 = tid;
        const uint32_t i1 = tid + 128u;
        s_l[i0 >> 5][i0 & 31u] = d_l[i0];
        s_l[i1 >> 5][i1 & 31u] = d_l[i1];
    }
    __syncthreads();

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t sub   = tid & 7u; /* 0..7 (32 FP8 = 32 B per thread -> 256 FP8/row) */
    const uint32_t row_w = tid >> 3; /* 0..15 (16 rows per CTA per iter) */
    const uint32_t k0    = sub * 32u;

    const float*  b_row_f32 = reinterpret_cast<const float*>(b_plus_d_raw)  + (uint64_t)step * V;
    const __half* b_row_f16 = reinterpret_cast<const __half*>(b_plus_d_raw) + (uint64_t)step * V;
    float* l_row = logits_out;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const uint64_t pol_evict = l2_evict_first_policy();
    const uint64_t pol_keep  = dspark_l2_evict_last_policy();

    float   best_v = -FLT_MAX;
    int32_t best_i = (int32_t)V;

    const uint32_t stride_rows = gridDim.x * 16u;
    for (uint32_t r_base = blockIdx.x * 16u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r = r_base + row_w;
        float p = 0.0f;
        float bv_pre = 0.0f;
        float fsc_pre = 0.0f;
        const uint64_t pol = (r < f_pin_rows) ? pol_keep : pol_evict;
        if (r < v_lim) {
            uint4 w0, w1;
            ld_evict_first_256b_u8(f_data + (uint64_t)r * 256u + k0, pol, w0, w1);
            if (sub == 0u) {
                bv_pre  = B_FP16 ? dspark_ld_half_hint(b_row_f16 + r, pol_evict)
                                 : dspark_ld_f32_hint(b_row_f32 + r, pol_evict);
                fsc_pre = dspark_ld_f32_hint(f_scales + r, pol);
            }
            const float* lf = s_l[sub];
            p = fp8_quad_dot(w0.x, *(const float4*)(lf +  0u))
              + fp8_quad_dot(w0.y, *(const float4*)(lf +  4u))
              + fp8_quad_dot(w0.z, *(const float4*)(lf +  8u))
              + fp8_quad_dot(w0.w, *(const float4*)(lf + 12u))
              + fp8_quad_dot(w1.x, *(const float4*)(lf + 16u))
              + fp8_quad_dot(w1.y, *(const float4*)(lf + 20u))
              + fp8_quad_dot(w1.z, *(const float4*)(lf + 24u))
              + fp8_quad_dot(w1.w, *(const float4*)(lf + 28u));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 1);
        p += __shfl_xor_sync(0xffffffffu, p, 2);
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        if (sub == 0u && r < v_lim) {
            const float raw = fmaf(p, fsc_pre, bv_pre);
            if (l_row) l_row[r] = (softcap > 0.0f) ? (softcap * tanhf(raw * inv_cap)) : raw;
            if (dspark_better_rank(raw, r, best_v, best_i, d_rank_to_tok, V)) {
                best_v = raw;
                best_i = (int32_t)r;
            }
        }
    }
    if (sub == 0u && best_i < (int32_t)V) {
        best_i = d_rank_to_tok[best_i];
    }
    if (l_row && v_lim < V) {
        for (uint32_t r = v_lim + blockIdx.x * blockDim.x + tid; r < V; r += gridDim.x * blockDim.x) {
            l_row[r] = -FLT_MAX;
        }
    }
    dspark_cta_argmax_128_fused(best_v, best_i, argmax_vals, argmax_idxs,
                                done_counter, tok_out, chain_params, chain_out, is_chain2_step0);
}

/* Fused F @ l_i + B_plus_d[step] + Argmax (NVFP4: 4 threads/row, 256-bit loads -> 32 rows/CTA/iter). */
template <bool B_FP16 = false>
__global__ void __launch_bounds__(128)
dspark_markov_logits_argmax_nvfp4_kernel(
    float* __restrict__ argmax_vals,
    int32_t* __restrict__ argmax_idxs,
    float* __restrict__ logits_out,
    const uint8_t* __restrict__ f_data,    /* [V, 128] */
    const uint8_t* __restrict__ f_bscales, /* [V, 16] */
    const float* __restrict__ f_scales,    /* [V] */
    const void* __restrict__ b_plus_d_raw, /* [7, V] FP32 or FP16 */
    const float* __restrict__ d_l,         /* [256] */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t step, uint32_t V, float softcap,
    uint32_t* __restrict__ done_counter = nullptr,
    int32_t* __restrict__ tok_out = nullptr,
    const DSparkDeviceParams* __restrict__ chain_params = nullptr,
    int32_t* __restrict__ chain_out = nullptr,
    bool is_chain2_step0 = false)
{
    __shared__ union {
        alignas(16) float    f32[4][68];  /* bank-conflict-free FP32 (for debug/FP32) */
        alignas(16) uint32_t bf16[4][36]; /* bank-conflict-free BF16x2 (for B_FP16 HFMA2) */
    } s_l;
    const uint32_t tid = threadIdx.x;
    if constexpr (!B_FP16) {
        const uint32_t i0 = tid;
        const uint32_t i1 = tid + 128u;
        s_l.f32[i0 >> 6][i0 & 63u] = d_l[i0];
        s_l.f32[i1 >> 6][i1 & 63u] = d_l[i1];
    } else {
        /* 128 threads pack 256 floats -> 128 BF16x2 uint32s */
        const uint32_t pair_idx = tid; /* 0..127 */
        const uint32_t s_grp    = pair_idx >> 5;   /* 0..3 */
        const uint32_t s_off2   = pair_idx & 31u;  /* 0..31 */
        const __nv_bfloat16 ba = __float2bfloat16_rn(d_l[pair_idx * 2u]);
        const __nv_bfloat16 bb = __float2bfloat16_rn(d_l[pair_idx * 2u + 1u]);
        uint16_t ua, ub;
        memcpy(&ua, &ba, 2);
        memcpy(&ub, &bb, 2);
        s_l.bf16[s_grp][s_off2] = (uint32_t)ua | ((uint32_t)ub << 16);
    }
    __syncthreads();

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t sub   = tid & 3u; /* 0..3 (64 FP4 = 32 B per thread -> 128 B contiguous/row) */
    const uint32_t row_w = tid >> 2; /* 0..31 (32 rows per CTA per iter) */
    const uint32_t b_off = sub * 32u;
    const uint32_t s_off = sub * 4u;

    const float*  b_row_f32 = reinterpret_cast<const float*>(b_plus_d_raw)  + (uint64_t)step * V;
    const __half* b_row_f16 = reinterpret_cast<const __half*>(b_plus_d_raw) + (uint64_t)step * V;
    float* l_row = logits_out;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const uint64_t pol_evict = l2_evict_first_policy();
    const uint64_t pol_keep  = dspark_l2_evict_last_policy();

    float   best_v = -FLT_MAX;
    int32_t best_i = (int32_t)V;

    /* Preload ALL 64 sub-lane BF16 values into registers (8 x uint4 = 32 regs, ZERO LDS in loop!). */
    uint4 lb_r0 = make_uint4(0u, 0u, 0u, 0u), lb_r1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lb_r2 = make_uint4(0u, 0u, 0u, 0u), lb_r3 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lb_r4 = make_uint4(0u, 0u, 0u, 0u), lb_r5 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lb_r6 = make_uint4(0u, 0u, 0u, 0u), lb_r7 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (B_FP16) {
        const uint4* lb4 = reinterpret_cast<const uint4*>(s_l.bf16[sub]);
        lb_r0 = lb4[0]; lb_r1 = lb4[1]; lb_r2 = lb4[2]; lb_r3 = lb4[3];
        lb_r4 = lb4[4]; lb_r5 = lb4[5]; lb_r6 = lb4[6]; lb_r7 = lb4[7];
    }

    /* Strided per-CTA row slicing balances L2-pinned hits vs DRAM streaming uniformly across all 48 SMs! */
    const uint32_t stride_rows = gridDim.x * 32u;
    for (uint32_t r_base = blockIdx.x * 32u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r = r_base + row_w;
        float p = 0.0f;
        float bv_pre = 0.0f;
        float fsc_pre = 0.0f;
        const uint64_t pol_f = (r < f_pin_rows) ? pol_keep : pol_evict;
        if (r < v_lim) {
            uint4 q0, q1;
            ld_evict_first_256b_u8(f_data + (uint64_t)r * 128u + b_off, pol_f, q0, q1);
            const uint32_t sc4 = dspark_ld_u32_hint(f_bscales + (uint64_t)r * 16u + s_off, pol_f);
            if (sub == 0u) {
                bv_pre  = B_FP16 ? dspark_ld_half_hint(b_row_f16 + r, pol_evict)
                                 : dspark_ld_f32_hint(b_row_f32 + r, pol_evict);
                fsc_pre = dspark_ld_f32_hint(f_scales + r, pol_f);
            }

            const float4 sc = e4m3x4_to_f32x4(sc4);

            if constexpr (B_FP16) {
                p = sc.x * fp4_block16_dot_bf16_reg(q0.x, q0.y,
                        make_uint2(lb_r0.x, lb_r0.y), make_uint2(lb_r0.z, lb_r0.w),
                        make_uint2(lb_r1.x, lb_r1.y), make_uint2(lb_r1.z, lb_r1.w))
                  + sc.y * fp4_block16_dot_bf16_reg(q0.z, q0.w,
                        make_uint2(lb_r2.x, lb_r2.y), make_uint2(lb_r2.z, lb_r2.w),
                        make_uint2(lb_r3.x, lb_r3.y), make_uint2(lb_r3.z, lb_r3.w))
                  + sc.z * fp4_block16_dot_bf16_reg(q1.x, q1.y,
                        make_uint2(lb_r4.x, lb_r4.y), make_uint2(lb_r4.z, lb_r4.w),
                        make_uint2(lb_r5.x, lb_r5.y), make_uint2(lb_r5.z, lb_r5.w))
                  + sc.w * fp4_block16_dot_bf16_reg(q1.z, q1.w,
                        make_uint2(lb_r6.x, lb_r6.y), make_uint2(lb_r6.z, lb_r6.w),
                        make_uint2(lb_r7.x, lb_r7.y), make_uint2(lb_r7.z, lb_r7.w));
            } else {
                const float* lf = s_l.f32[sub];
                p = sc.x * fp4_block16_dot(q0.x, q0.y, lf +  0u)
                  + sc.y * fp4_block16_dot(q0.z, q0.w, lf + 16u)
                  + sc.z * fp4_block16_dot(q1.x, q1.y, lf + 32u)
                  + sc.w * fp4_block16_dot(q1.z, q1.w, lf + 48u);
            }
        }
        p += __shfl_xor_sync(0xffffffffu, p, 1);
        p += __shfl_xor_sync(0xffffffffu, p, 2);
        if (sub == 0u && r < v_lim) {
            const float raw = fmaf(p, fsc_pre, bv_pre);
            if (l_row) l_row[r] = (softcap > 0.0f) ? (softcap * tanhf(raw * inv_cap)) : raw;
            if (dspark_better_rank(raw, r, best_v, best_i, d_rank_to_tok, V)) {
                best_v = raw;
                best_i = (int32_t)r;
            }
        }
    }
    if (sub == 0u && best_i < (int32_t)V) {
        best_i = d_rank_to_tok[best_i];
    }
    if (l_row && v_lim < V) {
        for (uint32_t r = v_lim + blockIdx.x * blockDim.x + tid; r < V; r += gridDim.x * blockDim.x) {
            l_row[r] = -FLT_MAX;
        }
    }
    dspark_cta_argmax_128_fused(best_v, best_i, argmax_vals, argmax_idxs,
                                done_counter, tok_out, chain_params, chain_out, is_chain2_step0);
}

/* (Single-slot stage-2 argmax is now fused directly into dspark_cta_argmax_128_fused.) */

/* 8-slot static RNN projection for Chained Block 2 (h_masks[0..7] + f_rnn). */
__global__ void __launch_bounds__(128)
dspark_rnn_static_proj_8_kernel(
    float* __restrict__ static_in,            /* [8, 768] FP32 */
    const __nv_bfloat16* __restrict__ w_h,    /* [768, 2304] BF16 */
    const __nv_bfloat16* __restrict__ w_f,    /* [768, 2304] BF16 */
    const __nv_bfloat16* __restrict__ b_rnn,  /* [768] BF16 */
    const __nv_bfloat16* __restrict__ h_masks,/* [8, 2304] BF16 */
    const __nv_bfloat16* __restrict__ f_rnn,  /* [2304] BF16 */
    uint32_t out_dim, uint32_t H)
{
    __shared__ float s_hf[9][256]; /* rows 0..7 = h_masks[0..7], row 8 = f_rnn (9 KiB) */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r    = blockIdx.x * 4u + warp;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f, accf = 0.0f;

    const __nv_bfloat16* wh_row = (r < out_dim) ? (w_h + (uint64_t)r * H) : nullptr;
    const __nv_bfloat16* wf_row = (r < out_dim) ? (w_f + (uint64_t)r * H) : nullptr;
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < H; k0 += 256u) {
        /* 128 threads load 9 * 64 = 576 uint2s */
        for (uint32_t idx = tid; idx < 576u; idx += 128u) {
            const uint32_t slot = idx >> 6;        /* 0..8 */
            const uint32_t c    = (idx & 63u) * 4u;/* 0..252 */
            const __nv_bfloat16* src = (slot < 8u)
                ? (h_masks + (uint64_t)slot * H + k0 + c)
                : (f_rnn + k0 + c);
            const uint2 v = *(const uint2*)src;
            s_hf[slot][c + 0u] = bf16x2_lo_f32(v.x);
            s_hf[slot][c + 1u] = bf16x2_hi_f32(v.x);
            s_hf[slot][c + 2u] = bf16x2_lo_f32(v.y);
            s_hf[slot][c + 3u] = bf16x2_hi_f32(v.y);
        }
        __syncthreads();

        if (r < out_dim) {
            const uint32_t lc = lane * 8u;
            const uint4 wh = ld_evict_first_u4(wh_row + k0 + lc, pol);
            const uint4 wf = ld_evict_first_u4(wf_row + k0 + lc, pol);

            acc0 += bf16_oct_dot(wh, *(const float4*)(&s_hf[0][lc]), *(const float4*)(&s_hf[0][lc + 4u]));
            acc1 += bf16_oct_dot(wh, *(const float4*)(&s_hf[1][lc]), *(const float4*)(&s_hf[1][lc + 4u]));
            acc2 += bf16_oct_dot(wh, *(const float4*)(&s_hf[2][lc]), *(const float4*)(&s_hf[2][lc + 4u]));
            acc3 += bf16_oct_dot(wh, *(const float4*)(&s_hf[3][lc]), *(const float4*)(&s_hf[3][lc + 4u]));
            acc4 += bf16_oct_dot(wh, *(const float4*)(&s_hf[4][lc]), *(const float4*)(&s_hf[4][lc + 4u]));
            acc5 += bf16_oct_dot(wh, *(const float4*)(&s_hf[5][lc]), *(const float4*)(&s_hf[5][lc + 4u]));
            acc6 += bf16_oct_dot(wh, *(const float4*)(&s_hf[6][lc]), *(const float4*)(&s_hf[6][lc + 4u]));
            acc7 += bf16_oct_dot(wh, *(const float4*)(&s_hf[7][lc]), *(const float4*)(&s_hf[7][lc + 4u]));
            accf += bf16_oct_dot(wf, *(const float4*)(&s_hf[8][lc]), *(const float4*)(&s_hf[8][lc + 4u]));
        }
        __syncthreads();
    }

    if (r < out_dim) {
        acc0 = warp_sum(acc0); acc1 = warp_sum(acc1); acc2 = warp_sum(acc2); acc3 = warp_sum(acc3);
        acc4 = warp_sum(acc4); acc5 = warp_sum(acc5); acc6 = warp_sum(acc6); acc7 = warp_sum(acc7);
        accf = warp_sum(accf);
        if (lane == 0u) {
            const float base = accf + __bfloat162float(b_rnn[r]);
            static_in[0u * out_dim + r] = acc0 + base;
            static_in[1u * out_dim + r] = acc1 + base;
            static_in[2u * out_dim + r] = acc2 + base;
            static_in[3u * out_dim + r] = acc3 + base;
            static_in[4u * out_dim + r] = acc4 + base;
            static_in[5u * out_dim + r] = acc5 + base;
            static_in[6u * out_dim + r] = acc6 + base;
            static_in[7u * out_dim + r] = acc7 + base;
        }
    }
}

__global__ void __launch_bounds__(128)
dspark_rnn_step_chain2_kernel(
    const float* __restrict__ d_s_in,
    float* __restrict__ d_s_out,
    float* __restrict__ d_l_out,
    const __nv_bfloat16* __restrict__ w_dyn,
    const __nv_bfloat16* __restrict__ markov_w1,
    const float* __restrict__ static_in,
    const DSparkDeviceParams* __restrict__ params,
    const int32_t* __restrict__ chained16_out,
    uint32_t step,
    bool carry_s,
    uint32_t R,
    uint32_t vocab_size)
{
    __shared__ float s_in[2u * kMaxMarkovRank];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    int32_t prev_tok = (step == 0u)
        ? params->draft_out[DSPARK_NUM_DRAFT - 1u]
        : chained16_out[DSPARK_BLOCK_SIZE + step - 1u];
    if (prev_tok < 0) prev_tok = 0;
    if ((uint32_t)prev_tok >= vocab_size) prev_tok = (int32_t)(vocab_size - 1u);
    const __nv_bfloat16* emb = markov_w1 + (uint64_t)(uint32_t)prev_tok * R;

    for (uint32_t i = tid; i < R; i += blockDim.x) {
        s_in[i]     = (step == 0u && !carry_s) ? 0.0f : d_s_in[i];
        s_in[R + i] = __bfloat162float(emb[i]);
    }
    __syncthreads();

    const uint32_t j = blockIdx.x * 4u + warp;
    if (j >= R) return;

    const uint32_t K = 2u * R;
    const uint32_t k_off = lane * 16u;
    const float4 x0 = *(const float4*)(&s_in[k_off + 0u]);
    const float4 x1 = *(const float4*)(&s_in[k_off + 4u]);
    const float4 x2 = *(const float4*)(&s_in[k_off + 8u]);
    const float4 x3 = *(const float4*)(&s_in[k_off + 12u]);

    const uint32_t rg = j;
    const uint32_t ra = j + R;
    const uint32_t ro = j + 2u * R;

    const uint4* wg = (const uint4*)(w_dyn + (uint64_t)rg * K + k_off);
    const uint4* wa = (const uint4*)(w_dyn + (uint64_t)ra * K + k_off);
    const uint4* wo = (const uint4*)(w_dyn + (uint64_t)ro * K + k_off);

    float dg  = warp_sum(bf16_oct_dot(wg[0], x0, x1) + bf16_oct_dot(wg[1], x2, x3));
    float da  = warp_sum(bf16_oct_dot(wa[0], x0, x1) + bf16_oct_dot(wa[1], x2, x3));
    float do_ = warp_sum(bf16_oct_dot(wo[0], x0, x1) + bf16_oct_dot(wo[1], x2, x3));

    if (lane == 0u) {
        const float* st_row = static_in + (uint64_t)step * (3u * R);
        const float g_val = dg  + st_row[rg];
        const float a_val = da  + st_row[ra];
        const float o_val = do_ + st_row[ro];

        const float z_val  = dev_sigmoid(g_val);
        const float s_prev = s_in[j];
        d_s_out[j] = fmaf(z_val, s_prev, (1.0f - z_val) * tanhf(a_val));
        d_l_out[j] = tanhf(o_val);
    }
}

/* (Chained-16 Block-2 stage-2 argmax is now fused directly into dspark_cta_argmax_128_fused.) */

/* ============================================================================
 * 7B. Batched Markov RNN + Weight-Reusing F @ l_i + Argmax Kernels (B slots)
 * ============================================================================ */

template <uint32_t K_SLOTS = DSPARK_NUM_DRAFT>
__global__ void __launch_bounds__(128)
dspark_rnn_static_proj_batch_kernel(
    float* __restrict__ static_in,            /* [B, 7, 768] FP32 */
    const __nv_bfloat16* __restrict__ w_h,    /* [768, 2304] BF16 */
    const __nv_bfloat16* __restrict__ w_f,    /* [768, 2304] BF16 */
    const __nv_bfloat16* __restrict__ b_rnn,  /* [768] BF16 */
    const __nv_bfloat16* __restrict__ h_final,/* [B, 8, 2304] BF16 */
    const __nv_bfloat16* __restrict__ f_rnn_pool, /* [max_slots, 2304] BF16 */
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t B, uint32_t out_dim, uint32_t H)
{
    __shared__ float s_hf[K_SLOTS + 1u][256];

    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r    = blockIdx.x * 4u + warp;

    const __nv_bfloat16* h_masks = h_final + ((uint64_t)b * DSPARK_BLOCK_SIZE + 1u) * H;
    const __nv_bfloat16* f_rnn   = f_rnn_pool + (uint64_t)d_slot_ids[b] * H;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, accf = 0.0f;

    const __nv_bfloat16* wh_row = (r < out_dim) ? (w_h + (uint64_t)r * H) : nullptr;
    const __nv_bfloat16* wf_row = (r < out_dim) ? (w_f + (uint64_t)r * H) : nullptr;

    constexpr uint32_t kLoadU2 = (K_SLOTS + 1u) * 64u;
    for (uint32_t k0 = 0u; k0 < H; k0 += 256u) {
        #pragma unroll
        for (uint32_t idx = tid; idx < kLoadU2; idx += 128u) {
            const uint32_t slot = idx >> 6;
            const uint32_t c    = (idx & 63u) * 4u;
            const __nv_bfloat16* src = (slot < K_SLOTS)
                ? (h_masks + (uint64_t)slot * H + k0 + c)
                : (f_rnn + k0 + c);
            const uint2 v = *(const uint2*)src;
            s_hf[slot][c + 0u] = bf16x2_lo_f32(v.x);
            s_hf[slot][c + 1u] = bf16x2_hi_f32(v.x);
            s_hf[slot][c + 2u] = bf16x2_lo_f32(v.y);
            s_hf[slot][c + 3u] = bf16x2_hi_f32(v.y);
        }
        __syncthreads();

        if (r < out_dim) {
            const uint32_t lc = lane * 8u;
            const uint4 wh = *(const uint4*)(wh_row + k0 + lc);
            const uint4 wf = *(const uint4*)(wf_row + k0 + lc);

            if constexpr (K_SLOTS >= 1u) acc0 += bf16_oct_dot(wh, *(const float4*)(&s_hf[0][lc]), *(const float4*)(&s_hf[0][lc + 4u]));
            if constexpr (K_SLOTS >= 2u) acc1 += bf16_oct_dot(wh, *(const float4*)(&s_hf[1][lc]), *(const float4*)(&s_hf[1][lc + 4u]));
            if constexpr (K_SLOTS >= 3u) acc2 += bf16_oct_dot(wh, *(const float4*)(&s_hf[2][lc]), *(const float4*)(&s_hf[2][lc + 4u]));
            if constexpr (K_SLOTS >= 4u) acc3 += bf16_oct_dot(wh, *(const float4*)(&s_hf[3][lc]), *(const float4*)(&s_hf[3][lc + 4u]));
            if constexpr (K_SLOTS >= 5u) acc4 += bf16_oct_dot(wh, *(const float4*)(&s_hf[4][lc]), *(const float4*)(&s_hf[4][lc + 4u]));
            if constexpr (K_SLOTS >= 6u) acc5 += bf16_oct_dot(wh, *(const float4*)(&s_hf[5][lc]), *(const float4*)(&s_hf[5][lc + 4u]));
            if constexpr (K_SLOTS >= 7u) acc6 += bf16_oct_dot(wh, *(const float4*)(&s_hf[6][lc]), *(const float4*)(&s_hf[6][lc + 4u]));
            accf += bf16_oct_dot(wf, *(const float4*)(&s_hf[K_SLOTS][lc]), *(const float4*)(&s_hf[K_SLOTS][lc + 4u]));
        }
        __syncthreads();
    }

    if (r < out_dim) {
        if constexpr (K_SLOTS >= 1u) acc0 = warp_sum(acc0);
        if constexpr (K_SLOTS >= 2u) acc1 = warp_sum(acc1);
        if constexpr (K_SLOTS >= 3u) acc2 = warp_sum(acc2);
        if constexpr (K_SLOTS >= 4u) acc3 = warp_sum(acc3);
        if constexpr (K_SLOTS >= 5u) acc4 = warp_sum(acc4);
        if constexpr (K_SLOTS >= 6u) acc5 = warp_sum(acc5);
        if constexpr (K_SLOTS >= 7u) acc6 = warp_sum(acc6);
        accf = warp_sum(accf);
        if (lane == 0u) {
            const float base = accf + __bfloat162float(b_rnn[r]);
            float* dst = static_in + (uint64_t)b * DSPARK_NUM_DRAFT * out_dim;
            if constexpr (K_SLOTS >= 1u) dst[0u * out_dim + r] = acc0 + base;
            if constexpr (K_SLOTS >= 2u) dst[1u * out_dim + r] = acc1 + base;
            if constexpr (K_SLOTS >= 3u) dst[2u * out_dim + r] = acc2 + base;
            if constexpr (K_SLOTS >= 4u) dst[3u * out_dim + r] = acc3 + base;
            if constexpr (K_SLOTS >= 5u) dst[4u * out_dim + r] = acc4 + base;
            if constexpr (K_SLOTS >= 6u) dst[5u * out_dim + r] = acc5 + base;
            if constexpr (K_SLOTS >= 7u) dst[6u * out_dim + r] = acc6 + base;
        }
    }
}

__global__ void __launch_bounds__(128)
dspark_rnn_step_batch_kernel(
    const float* __restrict__ d_s_in,          /* [B, 256] FP32 in (read-only: zero cross-CTA race!) */
    float* __restrict__ d_s_out,               /* [B, 256] FP32 out (disjoint ping-pong buffer!) */
    float* __restrict__ d_l_out,               /* [B, 256] FP32 out */
    const __nv_bfloat16* __restrict__ w_dyn,   /* [768, 512] BF16 */
    const __nv_bfloat16* __restrict__ markov_w1,
    const float* __restrict__ static_in,       /* [B, 7, 768] FP32 */
    const int32_t* __restrict__ d_anchor_tokens, /* [B] */
    const int32_t* __restrict__ d_out_stride8, /* [B, 8] */
    uint32_t B, uint32_t step, uint32_t R, uint32_t vocab_size)
{
    __shared__ float s_in[2u * kMaxMarkovRank];

    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    int32_t prev_tok = (step == 0u) ? d_anchor_tokens[b] : d_out_stride8[b * DSPARK_BLOCK_SIZE + step];
    if (prev_tok < 0) prev_tok = 0;
    if ((uint32_t)prev_tok >= vocab_size) prev_tok = (int32_t)(vocab_size - 1u);
    const __nv_bfloat16* emb = markov_w1 + (uint64_t)(uint32_t)prev_tok * R;

    const float* s_in_row = d_s_in + (uint64_t)b * R;
    float* s_out_row = d_s_out + (uint64_t)b * R;
    float* l_row = d_l_out + (uint64_t)b * R;
    for (uint32_t i = tid; i < R; i += blockDim.x) {
        s_in[i]     = (step == 0u) ? 0.0f : s_in_row[i];
        s_in[R + i] = __bfloat162float(emb[i]);
    }
    __syncthreads();

    const uint32_t j = blockIdx.x * 4u + warp;
    if (j >= R) return;

    const uint32_t K = 2u * R;
    const uint32_t k_off = lane * 16u;
    const float4 x0 = *(const float4*)(&s_in[k_off + 0u]);
    const float4 x1 = *(const float4*)(&s_in[k_off + 4u]);
    const float4 x2 = *(const float4*)(&s_in[k_off + 8u]);
    const float4 x3 = *(const float4*)(&s_in[k_off + 12u]);

    const uint32_t rg = j;
    const uint32_t ra = j + R;
    const uint32_t ro = j + 2u * R;

    const uint4* wg = (const uint4*)(w_dyn + (uint64_t)rg * K + k_off);
    const uint4* wa = (const uint4*)(w_dyn + (uint64_t)ra * K + k_off);
    const uint4* wo = (const uint4*)(w_dyn + (uint64_t)ro * K + k_off);

    float dg  = warp_sum(bf16_oct_dot(wg[0], x0, x1) + bf16_oct_dot(wg[1], x2, x3));
    float da  = warp_sum(bf16_oct_dot(wa[0], x0, x1) + bf16_oct_dot(wa[1], x2, x3));
    float do_ = warp_sum(bf16_oct_dot(wo[0], x0, x1) + bf16_oct_dot(wo[1], x2, x3));

    if (lane == 0u) {
        const float* st_row = static_in + ((uint64_t)b * DSPARK_NUM_DRAFT + step) * (3u * R);
        const float g_val  = dg  + st_row[rg];
        const float a_val  = da  + st_row[ra];
        const float o_val  = do_ + st_row[ro];
        const float z_val  = dev_sigmoid(g_val);
        const float s_prev = s_in[j];
        s_out_row[j] = fmaf(z_val, s_prev, (1.0f - z_val) * tanhf(a_val));
        l_row[j] = tanhf(o_val);
    }
}

/* Weight-reusing batched F @ l_i + B_plus_d + Argmax across B_CHUNK slots (reads F ONCE!):
 *   - BF16:  16 th/row -> 8 row_w/CTA
 *   - FP8:    8 th/row -> 16 row_w/CTA
 *   - NVFP4:  4 th/row -> 32 row_w/CTA
 *   Uses SMEM s_best_v/s_best_i (only written by sub==0) so ZERO register spills! */
template <uint32_t B_CHUNK>
__global__ void __launch_bounds__(128)
dspark_markov_logits_argmax_bf16_batch_kernel(
    float* __restrict__ argmax_vals,          /* [B, kArgmaxCtas] */
    int32_t* __restrict__ argmax_idxs,        /* [B, kArgmaxCtas] */
    const __nv_bfloat16* __restrict__ f_data, /* [V, 256] */
    const float* __restrict__ b_plus_d,       /* [B, num_draft, V] */
    const float* __restrict__ d_l_batch,      /* [B, 256] */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t b0, uint32_t bc, uint32_t step, uint32_t num_draft, uint32_t V)
{
    __shared__ float   s_l[B_CHUNK][256];
    __shared__ float   s_bv[8][B_CHUNK];
    __shared__ int32_t s_bi[8][B_CHUNK];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sub   = tid & 15u; /* 0..15 */
    const uint32_t row_w = tid >> 4;  /* 0..7 */
    const uint32_t k0    = sub * 16u;

    for (uint32_t b = 0u; b < B_CHUNK; ++b) {
        if (b < bc) {
            s_l[b][tid]        = d_l_batch[(uint64_t)(b0 + b) * 256u + tid];
            s_l[b][tid + 128u] = d_l_batch[(uint64_t)(b0 + b) * 256u + tid + 128u];
        } else {
            s_l[b][tid]        = 0.0f;
            s_l[b][tid + 128u] = 0.0f;
        }
    }
    if (sub == 0u) {
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            s_bv[row_w][b] = -FLT_MAX;
            s_bi[row_w][b] = (int32_t)V;
        }
    }
    __syncthreads();

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint64_t pol_evict = l2_evict_first_policy();
    const uint64_t pol_keep  = dspark_l2_evict_last_policy();
    const uint32_t stride_rows = gridDim.x * 8u;
    for (uint32_t r_base = blockIdx.x * 8u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r = r_base + row_w;
        float p[B_CHUNK];
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) p[b] = 0.0f;

        if (r < v_lim) {
            const uint64_t pol = (r < f_pin_rows) ? pol_keep : pol_evict;
            uint4 w0, w1;
            ld_evict_first_256b_u8(f_data + (uint64_t)r * 256u + k0, pol, w0, w1);
            const float f0 = bf16x2_lo_f32(w0.x), f1 = bf16x2_hi_f32(w0.x);
            const float f2 = bf16x2_lo_f32(w0.y), f3 = bf16x2_hi_f32(w0.y);
            const float f4 = bf16x2_lo_f32(w0.z), f5 = bf16x2_hi_f32(w0.z);
            const float f6 = bf16x2_lo_f32(w0.w), f7 = bf16x2_hi_f32(w0.w);
            #pragma unroll
            for (uint32_t b = 0u; b < B_CHUNK; ++b) {
                const float4 x0 = *(const float4*)(&s_l[b][k0 + 0u]);
                const float4 x1 = *(const float4*)(&s_l[b][k0 + 4u]);
                p[b] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w,
                       fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, f7 * x1.w)))))));
            }
            const float f8  = bf16x2_lo_f32(w1.x), f9  = bf16x2_hi_f32(w1.x);
            const float f10 = bf16x2_lo_f32(w1.y), f11 = bf16x2_hi_f32(w1.y);
            const float f12 = bf16x2_lo_f32(w1.z), f13 = bf16x2_hi_f32(w1.z);
            const float f14 = bf16x2_lo_f32(w1.w), f15 = bf16x2_hi_f32(w1.w);
            #pragma unroll
            for (uint32_t b = 0u; b < B_CHUNK; ++b) {
                const float4 x2 = *(const float4*)(&s_l[b][k0 + 8u]);
                const float4 x3 = *(const float4*)(&s_l[b][k0 + 12u]);
                p[b] = fmaf(f8, x2.x, fmaf(f9, x2.y, fmaf(f10, x2.z, fmaf(f11, x2.w,
                       fmaf(f12, x3.x, fmaf(f13, x3.y, fmaf(f14, x3.z, fmaf(f15, x3.w, p[b]))))))));
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 1);
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 2);
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 4);
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 8);
            if (sub == 0u && r < v_lim && b < bc) {
                const float raw = b_plus_d[((uint64_t)(b0 + b) * num_draft + step) * V + r] + p[b];
                const float bv  = s_bv[row_w][b];
                const int32_t bi = s_bi[row_w][b];
                if (dspark_better_rank(raw, r, bv, bi, d_rank_to_tok, V)) {
                    s_bv[row_w][b] = raw;
                    s_bi[row_w][b] = (int32_t)r;
                }
            }
        }
    }
    if (sub == 0u) {
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            if (b < bc) {
                const int32_t bi = s_bi[row_w][b];
                if (bi < (int32_t)V) s_bi[row_w][b] = d_rank_to_tok[bi];
            }
        }
    }
    __syncthreads();

    if (tid < bc) {
        const uint32_t b = tid;
        float   bv = s_bv[0][b];
        int32_t bi = s_bi[0][b];
        #pragma unroll
        for (uint32_t rw = 1u; rw < 8u; ++rw) {
            const float   v = s_bv[rw][b];
            const int32_t i = s_bi[rw][b];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        argmax_vals[(uint64_t)(b0 + b) * gridDim.x + blockIdx.x] = bv;
        argmax_idxs[(uint64_t)(b0 + b) * gridDim.x + blockIdx.x] = bi;
    }
}

template <uint32_t B_CHUNK, bool B_FP16 = false>
__global__ void __launch_bounds__(128)
dspark_markov_logits_argmax_fp8_batch_kernel(
    float* __restrict__ argmax_vals,
    int32_t* __restrict__ argmax_idxs,
    const uint8_t* __restrict__ f_data, /* [V, 256] */
    const float* __restrict__ f_scales, /* [V] */
    const void* __restrict__ b_plus_d_raw, /* [B, num_draft, V] */
    const float* __restrict__ d_l_batch,/* [B, 256] */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t b0, uint32_t bc, uint32_t step, uint32_t num_draft, uint32_t V)
{
    __shared__ float   s_l[B_CHUNK][256];
    __shared__ float   s_bv[16][B_CHUNK];
    __shared__ int32_t s_bi[16][B_CHUNK];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sub   = tid & 7u; /* 0..7 */
    const uint32_t row_w = tid >> 3; /* 0..15 */
    const uint32_t k0    = sub * 32u;

    for (uint32_t b = 0u; b < B_CHUNK; ++b) {
        if (b < bc) {
            s_l[b][tid]        = d_l_batch[(uint64_t)(b0 + b) * 256u + tid];
            s_l[b][tid + 128u] = d_l_batch[(uint64_t)(b0 + b) * 256u + tid + 128u];
        } else {
            s_l[b][tid]        = 0.0f;
            s_l[b][tid + 128u] = 0.0f;
        }
    }
    if (sub == 0u) {
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            s_bv[row_w][b] = -FLT_MAX;
            s_bi[row_w][b] = (int32_t)V;
        }
    }
    __syncthreads();

    auto accum_fp8x4 = [&](uint32_t qw, uint32_t koff, float (&p)[B_CHUNK]) {
        const float2 f0 = fp8x2_to_f32x2((uint16_t)(qw & 0xffffu));
        const float2 f1 = fp8x2_to_f32x2((uint16_t)(qw >> 16));
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            const float4 xv = *(const float4*)(&s_l[b][koff]);
            p[b] = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, p[b]))));
        }
    };

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint64_t pol = l2_evict_first_policy();
    const uint64_t pol_keep = dspark_l2_evict_last_policy();
    const uint32_t stride_rows = gridDim.x * 16u;
    for (uint32_t r_base = blockIdx.x * 16u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r = r_base + row_w;
        float p[B_CHUNK];
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) p[b] = 0.0f;

        const uint64_t pol_f = (r < f_pin_rows) ? pol_keep : pol;
        if (r < v_lim) {
            uint4 w0, w1;
            ld_evict_first_256b_u8(f_data + (uint64_t)r * 256u + k0, pol_f, w0, w1);
            accum_fp8x4(w0.x, k0 +  0u, p);
            accum_fp8x4(w0.y, k0 +  4u, p);
            accum_fp8x4(w0.z, k0 +  8u, p);
            accum_fp8x4(w0.w, k0 + 12u, p);
            accum_fp8x4(w1.x, k0 + 16u, p);
            accum_fp8x4(w1.y, k0 + 20u, p);
            accum_fp8x4(w1.z, k0 + 24u, p);
            accum_fp8x4(w1.w, k0 + 28u, p);
        }
        const float fsc = (sub == 0u && r < v_lim) ? dspark_ld_f32_hint(f_scales + r, pol_f) : 0.0f;
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 1);
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 2);
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 4);
            if (sub == 0u && r < v_lim && b < bc) {
                const uint64_t b_idx = ((uint64_t)(b0 + b) * num_draft + step) * V + r;
                const float base_v = B_FP16
                    ? dspark_ld_half_hint(reinterpret_cast<const __half*>(b_plus_d_raw) + b_idx, pol)
                    : dspark_ld_f32_hint(reinterpret_cast<const float*>(b_plus_d_raw) + b_idx, pol);
                const float raw = fmaf(p[b], fsc, base_v);
                const float bv  = s_bv[row_w][b];
                const int32_t bi = s_bi[row_w][b];
                if (dspark_better_rank(raw, r, bv, bi, d_rank_to_tok, V)) {
                    s_bv[row_w][b] = raw;
                    s_bi[row_w][b] = (int32_t)r;
                }
            }
        }
    }
    if (sub == 0u) {
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            if (b < bc) {
                const int32_t bi = s_bi[row_w][b];
                if (bi < (int32_t)V) s_bi[row_w][b] = d_rank_to_tok[bi];
            }
        }
    }
    __syncthreads();

    if (tid < bc) {
        const uint32_t b = tid;
        float   bv = s_bv[0][b];
        int32_t bi = s_bi[0][b];
        #pragma unroll
        for (uint32_t rw = 1u; rw < 16u; ++rw) {
            const float   v = s_bv[rw][b];
            const int32_t i = s_bi[rw][b];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        argmax_vals[(uint64_t)(b0 + b) * gridDim.x + blockIdx.x] = bv;
        argmax_idxs[(uint64_t)(b0 + b) * gridDim.x + blockIdx.x] = bi;
    }
}

template <uint32_t B_CHUNK, bool B_FP16 = false>
__global__ void __launch_bounds__(128)
dspark_markov_logits_argmax_nvfp4_batch_kernel(
    float* __restrict__ argmax_vals,
    int32_t* __restrict__ argmax_idxs,
    const uint8_t* __restrict__ f_data,    /* [V, 128] */
    const uint8_t* __restrict__ f_bscales, /* [V, 16] */
    const float* __restrict__ f_scales,    /* [V] */
    const void* __restrict__ b_plus_d_raw, /* [B, num_draft, V] */
    const float* __restrict__ d_l_batch,   /* [B, 256] */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t b0, uint32_t bc, uint32_t step, uint32_t num_draft, uint32_t V)
{
    __shared__ float   s_l[B_CHUNK][256];
    __shared__ float   s_bv[32][B_CHUNK];
    __shared__ int32_t s_bi[32][B_CHUNK];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sub   = tid & 3u; /* 0..3 */
    const uint32_t row_w = tid >> 2; /* 0..31 */
    const uint32_t k0    = sub * 64u;
    const uint32_t b_off = sub * 32u;
    const uint32_t s_off = sub * 4u;

    for (uint32_t b = 0u; b < B_CHUNK; ++b) {
        if (b < bc) {
            s_l[b][tid]        = d_l_batch[(uint64_t)(b0 + b) * 256u + tid];
            s_l[b][tid + 128u] = d_l_batch[(uint64_t)(b0 + b) * 256u + tid + 128u];
        } else {
            s_l[b][tid]        = 0.0f;
            s_l[b][tid + 128u] = 0.0f;
        }
    }
    if (sub == 0u) {
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            s_bv[row_w][b] = -FLT_MAX;
            s_bi[row_w][b] = (int32_t)V;
        }
    }
    __syncthreads();

    auto accum_fp4_word = [&](uint32_t qw, float sc, uint32_t koff, float (&p)[B_CHUNK]) {
        const float2 w0 = fp4x2_to_f32x2((uint8_t)(qw));
        const float2 w1 = fp4x2_to_f32x2((uint8_t)(qw >> 8));
        const float s0 = w0.x * sc, s1 = w0.y * sc, s2 = w1.x * sc, s3 = w1.y * sc;
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            const float4 x0 = *(const float4*)(&s_l[b][koff + 0u]);
            p[b] = fmaf(s0, x0.x, fmaf(s1, x0.y, fmaf(s2, x0.z, fmaf(s3, x0.w, p[b]))));
        }
        const float2 w2 = fp4x2_to_f32x2((uint8_t)(qw >> 16));
        const float2 w3 = fp4x2_to_f32x2((uint8_t)(qw >> 24));
        const float s4 = w2.x * sc, s5 = w2.y * sc, s6 = w3.x * sc, s7 = w3.y * sc;
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            const float4 x1 = *(const float4*)(&s_l[b][koff + 4u]);
            p[b] = fmaf(s4, x1.x, fmaf(s5, x1.y, fmaf(s6, x1.z, fmaf(s7, x1.w, p[b]))));
        }
    };
    auto accum_fp4_blk16 = [&](uint32_t qa, uint32_t qb, float sc, uint32_t koff, float (&p)[B_CHUNK]) {
        accum_fp4_word(qa, sc, koff + 0u, p);
        accum_fp4_word(qb, sc, koff + 8u, p);
    };

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint64_t pol = l2_evict_first_policy();
    const uint64_t pol_keep = dspark_l2_evict_last_policy();
    const uint32_t stride_rows = gridDim.x * 32u;
    for (uint32_t r_base = blockIdx.x * 32u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r = r_base + row_w;
        float p[B_CHUNK];
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) p[b] = 0.0f;

        const uint64_t pol_f = (r < f_pin_rows) ? pol_keep : pol;
        if (r < v_lim) {
            const uint8_t* f_row = f_data + (uint64_t)r * 128u + b_off;
            const uint32_t sc4 = dspark_ld_u32_hint(f_bscales + (uint64_t)r * 16u + s_off, pol_f);
            {
                const uint4 q0 = ld_evict_first_u4(f_row, pol_f);
                const float2 sc01 = fp8x2_to_f32x2((uint16_t)(sc4 & 0xffffu));
                accum_fp4_blk16(q0.x, q0.y, sc01.x, k0 +  0u, p);
                accum_fp4_blk16(q0.z, q0.w, sc01.y, k0 + 16u, p);
            }
            {
                const uint4 q1 = ld_evict_first_u4(f_row + 16u, pol_f);
                const float2 sc23 = fp8x2_to_f32x2((uint16_t)(sc4 >> 16));
                accum_fp4_blk16(q1.x, q1.y, sc23.x, k0 + 32u, p);
                accum_fp4_blk16(q1.z, q1.w, sc23.y, k0 + 48u, p);
            }
        }
        const float fsc = (sub == 0u && r < v_lim) ? dspark_ld_f32_hint(f_scales + r, pol_f) : 0.0f;
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 1);
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 2);
            if (sub == 0u && r < v_lim && b < bc) {
                const uint64_t b_idx = ((uint64_t)(b0 + b) * num_draft + step) * V + r;
                const float base_v = B_FP16
                    ? dspark_ld_half_hint(reinterpret_cast<const __half*>(b_plus_d_raw) + b_idx, pol)
                    : dspark_ld_f32_hint(reinterpret_cast<const float*>(b_plus_d_raw) + b_idx, pol);
                const float raw = fmaf(p[b], fsc, base_v);
                const float bv  = s_bv[row_w][b];
                const int32_t bi = s_bi[row_w][b];
                if (dspark_better_rank(raw, r, bv, bi, d_rank_to_tok, V)) {
                    s_bv[row_w][b] = raw;
                    s_bi[row_w][b] = (int32_t)r;
                }
            }
        }
    }
    if (sub == 0u) {
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            if (b < bc) {
                const int32_t bi = s_bi[row_w][b];
                if (bi < (int32_t)V) s_bi[row_w][b] = d_rank_to_tok[bi];
            }
        }
    }
    __syncthreads();

    if (tid < bc) {
        const uint32_t b = tid;
        float   bv = s_bv[0][b];
        int32_t bi = s_bi[0][b];
        #pragma unroll
        for (uint32_t rw = 1u; rw < 32u; ++rw) {
            const float   v = s_bv[rw][b];
            const int32_t i = s_bi[rw][b];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        argmax_vals[(uint64_t)(b0 + b) * gridDim.x + blockIdx.x] = bv;
        argmax_idxs[(uint64_t)(b0 + b) * gridDim.x + blockIdx.x] = bi;
    }
}

/* SM121 BF16-TC Batched F_draft @ L + B_plus_d + Argmax (NVFP4, BM in {8, 16, 32}, 128 th, 64 rows/CTA):
 *   - Reads F_draft [V, 256] ONCE for up to B=32 slots via LDG.256 + single-pass K=256 BF16-TC MMA!
 *   - ZERO __syncthreads() inside the entire vocab loop; register-resident per-slot argmax! */
template <uint32_t BM, bool B_FP16 = true>
__global__ void __launch_bounds__(128)
dspark_markov_logits_argmax_nvfp4_batch_tc_kernel(
    float* __restrict__ argmax_vals,
    int32_t* __restrict__ argmax_idxs,
    const uint8_t* __restrict__ f_data,    /* [V, 128] */
    const uint8_t* __restrict__ f_bscales, /* [V, 16] */
    const float* __restrict__ f_scales,    /* [V] */
    const void* __restrict__ b_plus_d_raw, /* [B, num_draft, V] FP32 or FP16 */
    const float* __restrict__ d_l_batch,   /* [B, 256] FP32 */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t b0, uint32_t bc, uint32_t step, uint32_t num_draft, uint32_t V)
{
    constexpr uint32_t NS = BM / 8u;
    __shared__ uint2   s_l[BM][65]; /* BM=32 -> 16.25 KiB */
    __shared__ float   s_bv[4][BM];
    __shared__ int32_t s_bi[4][BM];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5; /* 0..3 */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2; /* 0..7 */
    const uint32_t t    = lane & 3u; /* 0..3 */

    /* Load & convert L[b0..b0+bc-1, 0..255] FP32 -> BF16 ONCE before the entire vocab loop! */
    #pragma unroll
    for (uint32_t idx = tid; idx < BM * 64u; idx += 128u) {
        const uint32_t b  = idx >> 6;
        const uint32_t c  = idx & 63u;
        const uint32_t cs = c ^ ((c & 48u) >> 2);
        if (b < bc) {
            const float4 lv = *(const float4*)(d_l_batch + (uint64_t)(b0 + b) * 256u + c * 4u);
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(lv.x, lv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(lv.z, lv.w);
            uint32_t u0, u1;
            memcpy(&u0, &p0, 4);
            memcpy(&u1, &p1, 4);
            s_l[b][cs] = make_uint2(u0, u1);
        } else {
            s_l[b][cs] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float   bv_a[NS], bv_b[NS];
    int32_t bi_a[NS], bi_b[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        bv_a[ns] = -FLT_MAX; bi_a[ns] = (int32_t)V;
        bv_b[ns] = -FLT_MAX; bi_b[ns] = (int32_t)V;
    }

    const uint32_t v_lim         = dspark_read_v_limit(d_v_limit, V);
    const uint64_t pol_evict     = l2_evict_first_policy();
    const uint64_t pol_keep      = dspark_l2_evict_last_policy();
    const uint32_t stride_rows   = gridDim.x * 64u;
    const uint64_t b_slot_stride = (uint64_t)num_draft * V;
    const uint64_t b_step_base   = ((uint64_t)b0 * num_draft + step) * V;

    for (uint32_t r_base = blockIdx.x * 64u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r0 = r_base + nw * 16u + g;
        const uint32_t r1 = r0 + 8u;
        const bool valid_r0 = (r0 < v_lim);
        const bool valid_r1 = (r1 < v_lim);

        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        const uint64_t pol_f = (r_base < f_pin_rows) ? pol_keep : pol_evict;
        if (valid_r0) {
            ld_evict_first_256b_u8(f_data + (uint64_t)r0 * 128u + t * 32u, pol_f, q0a, q0b);
            s0_u32 = dspark_ld_u32_hint(f_bscales + (uint64_t)r0 * 16u + t * 4u, pol_f);
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(f_data + (uint64_t)r1 * 128u + t * 32u, pol_f, q1a, q1b);
            s1_u32 = dspark_ld_u32_hint(f_bscales + (uint64_t)r1 * 16u + t * 4u, pol_f);
        }

        float d0[NS], d1[NS], d2[NS], d3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
        }

        uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
        e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
        e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);

        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.x, q1a.x, s0a, s1a, s_l, g, t, 0u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.y, q1a.y, s0a, s1a, s_l, g, t, 1u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.z, q1a.z, s0b, s1b, s_l, g, t, 2u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.w, q1a.w, s0b, s1b, s_l, g, t, 3u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.x, q1b.x, s0c, s1c, s_l, g, t, 4u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.y, q1b.y, s0c, s1c, s_l, g, t, 5u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.z, q1b.z, s0d, s1d, s_l, g, t, 6u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.w, q1b.w, s0d, s1d, s_l, g, t, 7u);

        const float sc0 = valid_r0 ? dspark_ld_f32_hint(f_scales + r0, pol_f) : 0.0f;
        const float sc1 = valid_r1 ? dspark_ld_f32_hint(f_scales + r1, pol_f) : 0.0f;

        auto load_b = [&](uint32_t b_slot, uint32_t r) -> float {
            const uint64_t idx = b_step_base + (uint64_t)b_slot * b_slot_stride + r;
            if constexpr (B_FP16) {
                return dspark_ld_half_hint(reinterpret_cast<const __half*>(b_plus_d_raw) + idx, pol_evict);
            } else {
                return dspark_ld_f32_hint(reinterpret_cast<const float*>(b_plus_d_raw) + idx, pol_evict);
            }
        };

        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            const uint32_t ra  = ns * 8u + t * 2u;
            const uint32_t rb_ = ra + 1u;
            if (ra < bc) {
                if (valid_r0) {
                    const float raw = fmaf(d0[ns], sc0, load_b(ra, r0));
                    if (dspark_better_rank(raw, r0, bv_a[ns], bi_a[ns], d_rank_to_tok, V)) { bv_a[ns] = raw; bi_a[ns] = (int32_t)r0; }
                }
                if (valid_r1) {
                    const float raw = fmaf(d2[ns], sc1, load_b(ra, r1));
                    if (dspark_better_rank(raw, r1, bv_a[ns], bi_a[ns], d_rank_to_tok, V)) { bv_a[ns] = raw; bi_a[ns] = (int32_t)r1; }
                }
            }
            if (rb_ < bc) {
                if (valid_r0) {
                    const float raw = fmaf(d1[ns], sc0, load_b(rb_, r0));
                    if (dspark_better_rank(raw, r0, bv_b[ns], bi_b[ns], d_rank_to_tok, V)) { bv_b[ns] = raw; bi_b[ns] = (int32_t)r0; }
                }
                if (valid_r1) {
                    const float raw = fmaf(d3[ns], sc1, load_b(rb_, r1));
                    if (dspark_better_rank(raw, r1, bv_b[ns], bi_b[ns], d_rank_to_tok, V)) { bv_b[ns] = raw; bi_b[ns] = (int32_t)r1; }
                }
            }
        }
    }

    /* Map winning rank -> original token ID ONCE per thread before warp/CTA reduction */
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (bi_a[ns] < (int32_t)V) bi_a[ns] = d_rank_to_tok[bi_a[ns]];
        if (bi_b[ns] < (int32_t)V) bi_b[ns] = d_rank_to_tok[bi_b[ns]];
    }

    /* Reduce across the 8 g-lanes (stride 4 in warp) -> g == 0 holds each warp's winner per slot */
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float   ova = __shfl_xor_sync(0xffffffffu, bv_a[ns], off);
            const int32_t oia = __shfl_xor_sync(0xffffffffu, bi_a[ns], off);
            if (ova > bv_a[ns] || (ova == bv_a[ns] && oia < bi_a[ns])) { bv_a[ns] = ova; bi_a[ns] = oia; }
            const float   ovb = __shfl_xor_sync(0xffffffffu, bv_b[ns], off);
            const int32_t oib = __shfl_xor_sync(0xffffffffu, bi_b[ns], off);
            if (ovb > bv_b[ns] || (ovb == bv_b[ns] && oib < bi_b[ns])) { bv_b[ns] = ovb; bi_b[ns] = oib; }
        }
        if (g == 0u) {
            const uint32_t ra = ns * 8u + t * 2u;
            s_bv[nw][ra]      = bv_a[ns];
            s_bi[nw][ra]      = bi_a[ns];
            s_bv[nw][ra + 1u] = bv_b[ns];
            s_bi[nw][ra + 1u] = bi_b[ns];
        }
    }
    __syncthreads();

    if (tid < bc) {
        const uint32_t b = tid;
        float   bv = s_bv[0][b];
        int32_t bi = s_bi[0][b];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            const float   v = s_bv[w][b];
            const int32_t i = s_bi[w][b];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        argmax_vals[(uint64_t)(b0 + b) * gridDim.x + blockIdx.x] = bv;
        argmax_idxs[(uint64_t)(b0 + b) * gridDim.x + blockIdx.x] = bi;
    }
}

/* SM121 BF16-TC Batched F_draft @ L + B_plus_d + Argmax (FP8_ROW, BM in {8, 16, 32}, 128 th, 64 rows/CTA) */
template <uint32_t BM, bool B_FP16 = true>
__global__ void __launch_bounds__(128)
dspark_markov_logits_argmax_fp8_batch_tc_kernel(
    float* __restrict__ argmax_vals,
    int32_t* __restrict__ argmax_idxs,
    const uint8_t* __restrict__ f_data,    /* [V, 256] */
    const float* __restrict__ f_scales,    /* [V] */
    const void* __restrict__ b_plus_d_raw, /* [B, num_draft, V] FP32 or FP16 */
    const float* __restrict__ d_l_batch,   /* [B, 256] FP32 */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t b0, uint32_t bc, uint32_t step, uint32_t num_draft, uint32_t V)
{
    constexpr uint32_t NS = BM / 8u;
    __shared__ uint2   s_l[2][BM][33]; /* BM=32 -> 16.9 KiB (two 128-elem halves) */
    __shared__ float   s_bv[4][BM];
    __shared__ int32_t s_bi[4][BM];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    #pragma unroll
    for (uint32_t idx = tid; idx < BM * 64u; idx += 128u) {
        const uint32_t b  = idx >> 6;
        const uint32_t c  = idx & 63u;
        const uint32_t h  = c >> 5; /* 0 or 1 */
        const uint32_t cl = c & 31u;
        const uint32_t cs = cl ^ ((cl & 24u) >> 1);
        if (b < bc) {
            const float4 lv = *(const float4*)(d_l_batch + (uint64_t)(b0 + b) * 256u + c * 4u);
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(lv.x, lv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(lv.z, lv.w);
            uint32_t u0, u1;
            memcpy(&u0, &p0, 4);
            memcpy(&u1, &p1, 4);
            s_l[h][b][cs] = make_uint2(u0, u1);
        } else {
            s_l[h][b][cs] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float   bv_a[NS], bv_b[NS];
    int32_t bi_a[NS], bi_b[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        bv_a[ns] = -FLT_MAX; bi_a[ns] = (int32_t)V;
        bv_b[ns] = -FLT_MAX; bi_b[ns] = (int32_t)V;
    }

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint64_t pol_evict = l2_evict_first_policy();
    const uint64_t pol_keep  = dspark_l2_evict_last_policy();
    const uint32_t stride_rows = gridDim.x * 64u;

    for (uint32_t r_base = blockIdx.x * 64u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r0 = r_base + nw * 16u + g;
        const uint32_t r1 = r0 + 8u;
        const bool valid_r0 = (r0 < v_lim);
        const bool valid_r1 = (r1 < v_lim);

        float d0[NS], d1[NS], d2[NS], d3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
        }

        const uint64_t pol_f = (r_base < f_pin_rows) ? pol_keep : pol_evict;

        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t k_lane = h * 128u + t * 32u;
            uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
            if (valid_r0) ld_evict_first_256b_u8(f_data + (uint64_t)r0 * 256u + k_lane, pol_f, w0a, w0b);
            if (valid_r1) ld_evict_first_256b_u8(f_data + (uint64_t)r1 * 256u + k_lane, pol_f, w1a, w1b);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.x, w1a.x, s_l[h], g, t, 0u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.y, w1a.y, s_l[h], g, t, 1u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.z, w1a.z, s_l[h], g, t, 2u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.w, w1a.w, s_l[h], g, t, 3u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.x, w1b.x, s_l[h], g, t, 4u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.y, w1b.y, s_l[h], g, t, 5u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.z, w1b.z, s_l[h], g, t, 6u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.w, w1b.w, s_l[h], g, t, 7u);
        }

        const float sc0 = valid_r0 ? dspark_ld_f32_hint(f_scales + r0, pol_f) : 0.0f;
        const float sc1 = valid_r1 ? dspark_ld_f32_hint(f_scales + r1, pol_f) : 0.0f;

        auto load_b = [&](uint32_t b_slot, uint32_t r) -> float {
            const uint64_t idx = ((uint64_t)(b0 + b_slot) * num_draft + step) * V + r;
            if constexpr (B_FP16) {
                return dspark_ld_half_hint(reinterpret_cast<const __half*>(b_plus_d_raw) + idx, pol_evict);
            } else {
                return dspark_ld_f32_hint(reinterpret_cast<const float*>(b_plus_d_raw) + idx, pol_evict);
            }
        };

        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            const uint32_t ra  = ns * 8u + t * 2u;
            const uint32_t rb_ = ra + 1u;
            if (ra < bc) {
                if (valid_r0) {
                    const float raw = fmaf(d0[ns], sc0, load_b(ra, r0));
                    if (dspark_better_rank(raw, r0, bv_a[ns], bi_a[ns], d_rank_to_tok, V)) { bv_a[ns] = raw; bi_a[ns] = (int32_t)r0; }
                }
                if (valid_r1) {
                    const float raw = fmaf(d2[ns], sc1, load_b(ra, r1));
                    if (dspark_better_rank(raw, r1, bv_a[ns], bi_a[ns], d_rank_to_tok, V)) { bv_a[ns] = raw; bi_a[ns] = (int32_t)r1; }
                }
            }
            if (rb_ < bc) {
                if (valid_r0) {
                    const float raw = fmaf(d1[ns], sc0, load_b(rb_, r0));
                    if (dspark_better_rank(raw, r0, bv_b[ns], bi_b[ns], d_rank_to_tok, V)) { bv_b[ns] = raw; bi_b[ns] = (int32_t)r0; }
                }
                if (valid_r1) {
                    const float raw = fmaf(d3[ns], sc1, load_b(rb_, r1));
                    if (dspark_better_rank(raw, r1, bv_b[ns], bi_b[ns], d_rank_to_tok, V)) { bv_b[ns] = raw; bi_b[ns] = (int32_t)r1; }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (bi_a[ns] < (int32_t)V) bi_a[ns] = d_rank_to_tok[bi_a[ns]];
        if (bi_b[ns] < (int32_t)V) bi_b[ns] = d_rank_to_tok[bi_b[ns]];
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float   ova = __shfl_xor_sync(0xffffffffu, bv_a[ns], off);
            const int32_t oia = __shfl_xor_sync(0xffffffffu, bi_a[ns], off);
            if (ova > bv_a[ns] || (ova == bv_a[ns] && oia < bi_a[ns])) { bv_a[ns] = ova; bi_a[ns] = oia; }
            const float   ovb = __shfl_xor_sync(0xffffffffu, bv_b[ns], off);
            const int32_t oib = __shfl_xor_sync(0xffffffffu, bi_b[ns], off);
            if (ovb > bv_b[ns] || (ovb == bv_b[ns] && oib < bi_b[ns])) { bv_b[ns] = ovb; bi_b[ns] = oib; }
        }
        if (g == 0u) {
            const uint32_t ra = ns * 8u + t * 2u;
            s_bv[nw][ra]      = bv_a[ns];
            s_bi[nw][ra]      = bi_a[ns];
            s_bv[nw][ra + 1u] = bv_b[ns];
            s_bi[nw][ra + 1u] = bi_b[ns];
        }
    }
    __syncthreads();

    if (tid < bc) {
        const uint32_t b = tid;
        float   bv = s_bv[0][b];
        int32_t bi = s_bi[0][b];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            const float   v = s_bv[w][b];
            const int32_t i = s_bi[w][b];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        argmax_vals[(uint64_t)(b0 + b) * gridDim.x + blockIdx.x] = bv;
        argmax_idxs[(uint64_t)(b0 + b) * gridDim.x + blockIdx.x] = bi;
    }
}

__global__ void __launch_bounds__(256)
dspark_argmax_stage2_batch_kernel(
    int32_t* __restrict__ d_out_stride8,      /* [B, 8] */
    DSparkDeviceParams* __restrict__ d_params_pool,
    const uint32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_anchor_tokens,
    const int32_t* __restrict__ d_start_positions,
    const float* __restrict__ argmax_vals,    /* [B, n_ctas] */
    const int32_t* __restrict__ argmax_idxs,  /* [B, n_ctas] */
    uint32_t B, uint32_t n_ctas, uint32_t step)
{
    __shared__ float   sm_v[8];
    __shared__ int32_t sm_i[8];

    const uint32_t b = blockIdx.x;
    if (b >= B) return;

    const float*   vr = argmax_vals + (uint64_t)b * n_ctas;
    const int32_t* ir = argmax_idxs + (uint64_t)b * n_ctas;

    float   bv = -FLT_MAX;
    int32_t bi = 0x7fffffff;
    for (uint32_t i = threadIdx.x; i < n_ctas; i += blockDim.x) {
        const float   v  = vr[i];
        const int32_t id = ir[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31u) == 0u) {
        sm_v[threadIdx.x >> 5] = bv;
        sm_i[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float   fv = sm_v[0];
        int32_t fi = sm_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        const uint32_t sid = d_slot_ids[b];
        if (step == 0u) {
            const int32_t anc = d_anchor_tokens[b];
            d_out_stride8[b * DSPARK_BLOCK_SIZE + 0u] = anc;
            d_params_pool[sid].anchor_token = anc;
            d_params_pool[sid].pos          = d_start_positions[b];
        }
        d_out_stride8[b * DSPARK_BLOCK_SIZE + 1u + step] = fi;
        d_params_pool[sid].draft_out[step] = fi;
    }
}

/* ============================================================================
 * 7C. Lossless Leviathan Per-Slot Top-Kd (Kd <= 20) Sampled DSpark Kernels
 *     (Warp-Parallel Stage-1 + Warp-Parallel Stage-2 Merge & Shaping, STACK:0 LOCAL:0)
 * ============================================================================ */

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

/* Domain-separated 53-bit Uniform[0, 1) for stochastic draft proposal sampling. */
__device__ __forceinline__ double dspark_uniform_draft_f64(uint64_t seed, uint64_t counter, uint32_t slot) {
    const uint64_t k0 = splitmix64(seed ^ 0x5A5A5A5AA5A5A5A5ULL ^ (counter * 0xBF58476D1CE4E5B9ULL));
    const uint64_t k  = splitmix64(k0 ^ ((uint64_t)slot * 0x9E3779B97F4A7C15ULL) ^ 0xD1B54A32D192ED03ULL);
    return (double)(k >> 11) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ bool dspark_top_better_rank(
    float v, int32_t r, float bv, int32_t br,
    const int32_t* __restrict__ d_rank_to_tok, uint32_t V)
{
    if (v != v) return false; /* reject NaN */
    if (v > bv) return true;
    if (v < bv) return false;
    if (r < 0 || r >= (int32_t)V) return false;
    if (br < 0 || br >= (int32_t)V) return true;
    return d_rank_to_tok[r] < d_rank_to_tok[br];
}

__device__ __forceinline__ bool dspark_top_better_tok(
    float v, int32_t id, float bv, int32_t bid)
{
    if (v != v) return false; /* reject NaN */
    if (v > bv) return true;
    if (v < bv) return false;
    if (id < 0) return false;
    if (bid < 0) return true;
    return id < bid;
}

__device__ __forceinline__ float dspark_smem_top20_insert_rank(
    float* __restrict__ sv,
    int32_t* __restrict__ sr,
    float v,
    int32_t r,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t V)
{
    constexpr int K = (int)DSPARK_LEVIATHAN_MAX_K;
    if (!dspark_top_better_rank(v, r, sv[K - 1], sr[K - 1], d_rank_to_tok, V)) {
        return sv[K - 1];
    }
    int pos = K - 1;
    while (pos > 0 && dspark_top_better_rank(v, r, sv[pos - 1], sr[pos - 1], d_rank_to_tok, V)) {
        sv[pos] = sv[pos - 1];
        sr[pos] = sr[pos - 1];
        --pos;
    }
    sv[pos] = v;
    sr[pos] = r;
    return sv[K - 1];
}

__device__ __forceinline__ float dspark_smem_top20_insert_tok(
    float* __restrict__ sv,
    int32_t* __restrict__ si,
    float v,
    int32_t id)
{
    constexpr int K = (int)DSPARK_LEVIATHAN_MAX_K;
    if (!dspark_top_better_tok(v, id, sv[K - 1], si[K - 1])) {
        return sv[K - 1];
    }
    int pos = K - 1;
    while (pos > 0 && dspark_top_better_tok(v, id, sv[pos - 1], si[pos - 1])) {
        sv[pos] = sv[pos - 1];
        si[pos] = si[pos - 1];
        --pos;
    }
    sv[pos] = v;
    si[pos] = id;
    return sv[K - 1];
}

/* Merge 4 descending-sorted Top-20 SMEM lists into 1 Top-20 output (scalar register pointers, STACK:0 LOCAL:0). */
__device__ __forceinline__ void dspark_merge4_top20_write(
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    const float* __restrict__ v0, const int32_t* __restrict__ i0,
    const float* __restrict__ v1, const int32_t* __restrict__ i1,
    const float* __restrict__ v2, const int32_t* __restrict__ i2,
    const float* __restrict__ v3, const int32_t* __restrict__ i3)
{
    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
    #pragma unroll
    for (uint32_t out = 0u; out < DSPARK_LEVIATHAN_MAX_K; ++out) {
        float   bv = -FLT_MAX;
        int32_t bi = -1;
        uint32_t bw = 4u;
        if (p0 < DSPARK_LEVIATHAN_MAX_K && i0[p0] >= 0 && dspark_top_better_tok(v0[p0], i0[p0], bv, bi)) {
            bv = v0[p0]; bi = i0[p0]; bw = 0u;
        }
        if (p1 < DSPARK_LEVIATHAN_MAX_K && i1[p1] >= 0 && dspark_top_better_tok(v1[p1], i1[p1], bv, bi)) {
            bv = v1[p1]; bi = i1[p1]; bw = 1u;
        }
        if (p2 < DSPARK_LEVIATHAN_MAX_K && i2[p2] >= 0 && dspark_top_better_tok(v2[p2], i2[p2], bv, bi)) {
            bv = v2[p2]; bi = i2[p2]; bw = 2u;
        }
        if (p3 < DSPARK_LEVIATHAN_MAX_K && i3[p3] >= 0 && dspark_top_better_tok(v3[p3], i3[p3], bv, bi)) {
            bv = v3[p3]; bi = i3[p3]; bw = 3u;
        }
        out_vals[out] = bv;
        out_ids[out]  = bi;
        if (bw == 0u) ++p0;
        else if (bw == 1u) ++p1;
        else if (bw == 2u) ++p2;
        else if (bw == 3u) ++p3;
    }
}

/* Pass-by-value staging structs for zero-sync async config upload (<= 2560 B < 4096 B CUDA param limit). */
struct DSparkSampleCfgMeta32 {
    DSparkDraftSampleCfg cfgs[32];
};

__global__ void __launch_bounds__(32)
dspark_stage_sample_cfg1_kernel(
    DSparkDraftSampleCfg cfg,
    DSparkDraftSampleCfg* __restrict__ dst)
{
    if (threadIdx.x == 0u) {
        dst[0] = cfg;
    }
}

__global__ void __launch_bounds__(32)
dspark_stage_sample_cfgs32_kernel(
    DSparkSampleCfgMeta32 meta,
    uint32_t B,
    DSparkDraftSampleCfg* __restrict__ dst)
{
    const uint32_t tid = threadIdx.x;
    if (tid < B) {
        dst[tid] = meta.cfgs[tid];
    }
}

__global__ void __launch_bounds__(256)
dspark_clear_draft_dists_kernel(
    DSparkDraftDist* __restrict__ dists,
    uint32_t total_entries)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_entries) {
        dists[idx].k_eff = 0u;
    }
}

__global__ void __launch_bounds__(32)
dspark_extract_draft_probs_kernel(
    float* __restrict__ dst_probs,
    const DSparkDraftDist* __restrict__ dists,
    uint32_t n)
{
    const uint32_t tid = threadIdx.x;
    if (tid < n) {
        dst_probs[tid] = (dists[tid].k_eff > 0u) ? dists[tid].chosen_prob : 1.0f;
    }
}

/* Single-slot (B=1) Stage-1 Top-20 Markov Logits (BF16: 16 threads/row -> 8 rows/CTA/iter). */
__global__ void __launch_bounds__(128)
dspark_markov_logits_top20_bf16_kernel(
    float* __restrict__ top_vals,             /* [kTopKCtas * 20] */
    int32_t* __restrict__ top_ids,            /* [kTopKCtas * 20] */
    const __nv_bfloat16* __restrict__ f_data, /* [V, 256] */
    const float* __restrict__ b_plus_d,       /* [num_draft, V] */
    const float* __restrict__ d_l,            /* [256] */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t step, uint32_t V)
{
    __shared__ alignas(16) float s_l[256];
    __shared__ float   s_top_v[4][DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_top_r[4][DSPARK_LEVIATHAN_MAX_K];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    s_l[tid]        = d_l[tid];
    s_l[tid + 128u] = d_l[tid + 128u];
    if (lane < DSPARK_LEVIATHAN_MAX_K) {
        s_top_v[nw][lane] = -FLT_MAX;
        s_top_r[nw][lane] = -1;
    }
    __syncthreads();

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t sub   = tid & 15u;
    const uint32_t row_w = tid >> 4;
    const uint32_t k0    = sub * 16u;

    const float4 x0 = *(const float4*)(&s_l[k0 + 0u]);
    const float4 x1 = *(const float4*)(&s_l[k0 + 4u]);
    const float4 x2 = *(const float4*)(&s_l[k0 + 8u]);
    const float4 x3 = *(const float4*)(&s_l[k0 + 12u]);

    const float* b_row = b_plus_d + (uint64_t)step * V;
    const uint64_t pol_evict = l2_evict_first_policy();
    const uint64_t pol_keep  = dspark_l2_evict_last_policy();

    float thresh = -FLT_MAX;
    const uint32_t stride_rows = gridDim.x * 8u;
    for (uint32_t r_base = blockIdx.x * 8u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r = r_base + row_w;
        float p = 0.0f;
        if (r < v_lim) {
            const uint64_t pol = (r < f_pin_rows) ? pol_keep : pol_evict;
            uint4 w0, w1;
            ld_evict_first_256b_u8(f_data + (uint64_t)r * 256u + k0, pol, w0, w1);
            p = bf16_oct_dot(w0, x0, x1) + bf16_oct_dot(w1, x2, x3);
        }
        p += __shfl_xor_sync(0xffffffffu, p, 1);
        p += __shfl_xor_sync(0xffffffffu, p, 2);
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        float raw = -FLT_MAX;
        if (sub == 0u && r < v_lim) {
            raw = b_row[r] + p;
        }
        const bool hit = (sub == 0u && r < v_lim && raw >= thresh);
        uint32_t mask = __ballot_sync(0xffffffffu, hit);
        while (mask != 0u) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float   sv = __shfl_sync(0xffffffffu, raw, src);
            const int32_t sr = __shfl_sync(0xffffffffu, (int32_t)r, src);
            if (lane == 0u) {
                thresh = dspark_smem_top20_insert_rank(s_top_v[nw], s_top_r[nw], sv, sr, d_rank_to_tok, V);
            }
            thresh = __shfl_sync(0xffffffffu, thresh, 0);
        }
    }

    if (lane < DSPARK_LEVIATHAN_MAX_K) {
        const int32_t rk = s_top_r[nw][lane];
        s_top_r[nw][lane] = (rk >= 0 && rk < (int32_t)V) ? d_rank_to_tok[rk] : -1;
    }
    __syncthreads();
    if (tid == 0u) {
        const uint64_t out_base = (uint64_t)blockIdx.x * DSPARK_LEVIATHAN_MAX_K;
        dspark_merge4_top20_write(
            top_vals + out_base, top_ids + out_base,
            s_top_v[0], s_top_r[0], s_top_v[1], s_top_r[1],
            s_top_v[2], s_top_r[2], s_top_v[3], s_top_r[3]);
    }
}

/* Single-slot (B=1) Stage-1 Top-20 Markov Logits (FP8_ROW: 8 threads/row -> 16 rows/CTA/iter). */
template <bool B_FP16 = true>
__global__ void __launch_bounds__(128)
dspark_markov_logits_top20_fp8_kernel(
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const uint8_t* __restrict__ f_data,
    const float* __restrict__ f_scales,
    const void* __restrict__ b_plus_d_raw,
    const float* __restrict__ d_l,
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t step, uint32_t V)
{
    __shared__ alignas(16) float s_l[8][36];
    __shared__ float   s_top_v[4][DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_top_r[4][DSPARK_LEVIATHAN_MAX_K];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    {
        const uint32_t i0 = tid;
        const uint32_t i1 = tid + 128u;
        s_l[i0 >> 5][i0 & 31u] = d_l[i0];
        s_l[i1 >> 5][i1 & 31u] = d_l[i1];
    }
    if (lane < DSPARK_LEVIATHAN_MAX_K) {
        s_top_v[nw][lane] = -FLT_MAX;
        s_top_r[nw][lane] = -1;
    }
    __syncthreads();

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t sub   = tid & 7u;
    const uint32_t row_w = tid >> 3;
    const uint32_t k0    = sub * 32u;

    const float*  b_row_f32 = reinterpret_cast<const float*>(b_plus_d_raw)  + (uint64_t)step * V;
    const __half* b_row_f16 = reinterpret_cast<const __half*>(b_plus_d_raw) + (uint64_t)step * V;
    const uint64_t pol_evict = l2_evict_first_policy();
    const uint64_t pol_keep  = dspark_l2_evict_last_policy();

    float thresh = -FLT_MAX;
    const uint32_t stride_rows = gridDim.x * 16u;
    for (uint32_t r_base = blockIdx.x * 16u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r = r_base + row_w;
        float p = 0.0f;
        float bv_pre = 0.0f;
        float fsc_pre = 0.0f;
        const uint64_t pol = (r < f_pin_rows) ? pol_keep : pol_evict;
        if (r < v_lim) {
            uint4 w0, w1;
            ld_evict_first_256b_u8(f_data + (uint64_t)r * 256u + k0, pol, w0, w1);
            if (sub == 0u) {
                bv_pre  = B_FP16 ? dspark_ld_half_hint(b_row_f16 + r, pol_evict)
                                 : dspark_ld_f32_hint(b_row_f32 + r, pol_evict);
                fsc_pre = dspark_ld_f32_hint(f_scales + r, pol);
            }
            const float* lf = s_l[sub];
            p = fp8_quad_dot(w0.x, *(const float4*)(lf +  0u))
              + fp8_quad_dot(w0.y, *(const float4*)(lf +  4u))
              + fp8_quad_dot(w0.z, *(const float4*)(lf +  8u))
              + fp8_quad_dot(w0.w, *(const float4*)(lf + 12u))
              + fp8_quad_dot(w1.x, *(const float4*)(lf + 16u))
              + fp8_quad_dot(w1.y, *(const float4*)(lf + 20u))
              + fp8_quad_dot(w1.z, *(const float4*)(lf + 24u))
              + fp8_quad_dot(w1.w, *(const float4*)(lf + 28u));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 1);
        p += __shfl_xor_sync(0xffffffffu, p, 2);
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        float raw = -FLT_MAX;
        if (sub == 0u && r < v_lim) {
            raw = fmaf(p, fsc_pre, bv_pre);
        }
        const bool hit = (sub == 0u && r < v_lim && raw >= thresh);
        uint32_t mask = __ballot_sync(0xffffffffu, hit);
        while (mask != 0u) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float   sv = __shfl_sync(0xffffffffu, raw, src);
            const int32_t sr = __shfl_sync(0xffffffffu, (int32_t)r, src);
            if (lane == 0u) {
                thresh = dspark_smem_top20_insert_rank(s_top_v[nw], s_top_r[nw], sv, sr, d_rank_to_tok, V);
            }
            thresh = __shfl_sync(0xffffffffu, thresh, 0);
        }
    }

    if (lane < DSPARK_LEVIATHAN_MAX_K) {
        const int32_t rk = s_top_r[nw][lane];
        s_top_r[nw][lane] = (rk >= 0 && rk < (int32_t)V) ? d_rank_to_tok[rk] : -1;
    }
    __syncthreads();
    if (tid == 0u) {
        const uint64_t out_base = (uint64_t)blockIdx.x * DSPARK_LEVIATHAN_MAX_K;
        dspark_merge4_top20_write(
            top_vals + out_base, top_ids + out_base,
            s_top_v[0], s_top_r[0], s_top_v[1], s_top_r[1],
            s_top_v[2], s_top_r[2], s_top_v[3], s_top_r[3]);
    }
}

/* Single-slot (B=1) Stage-1 Top-20 Markov Logits (NVFP4: 4 threads/row -> 32 rows/CTA/iter). */
template <bool B_FP16 = true>
__global__ void __launch_bounds__(128)
dspark_markov_logits_top20_nvfp4_kernel(
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const uint8_t* __restrict__ f_data,
    const uint8_t* __restrict__ f_bscales,
    const float* __restrict__ f_scales,
    const void* __restrict__ b_plus_d_raw,
    const float* __restrict__ d_l,
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t step, uint32_t V)
{
    __shared__ union {
        alignas(16) float    f32[4][68];
        alignas(16) uint32_t bf16[4][36];
    } s_l;
    __shared__ float   s_top_v[4][DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_top_r[4][DSPARK_LEVIATHAN_MAX_K];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    if constexpr (!B_FP16) {
        const uint32_t i0 = tid;
        const uint32_t i1 = tid + 128u;
        s_l.f32[i0 >> 6][i0 & 63u] = d_l[i0];
        s_l.f32[i1 >> 6][i1 & 63u] = d_l[i1];
    } else {
        const uint32_t pair_idx = tid;
        const uint32_t s_grp    = pair_idx >> 5;
        const uint32_t s_off2   = pair_idx & 31u;
        const __nv_bfloat16 ba = __float2bfloat16_rn(d_l[pair_idx * 2u]);
        const __nv_bfloat16 bb = __float2bfloat16_rn(d_l[pair_idx * 2u + 1u]);
        uint16_t ua, ub;
        memcpy(&ua, &ba, 2);
        memcpy(&ub, &bb, 2);
        s_l.bf16[s_grp][s_off2] = (uint32_t)ua | ((uint32_t)ub << 16);
    }
    if (lane < DSPARK_LEVIATHAN_MAX_K) {
        s_top_v[nw][lane] = -FLT_MAX;
        s_top_r[nw][lane] = -1;
    }
    __syncthreads();

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint32_t sub   = tid & 3u;
    const uint32_t row_w = tid >> 2;
    const uint32_t b_off = sub * 32u;
    const uint32_t s_off = sub * 4u;

    const float*  b_row_f32 = reinterpret_cast<const float*>(b_plus_d_raw)  + (uint64_t)step * V;
    const __half* b_row_f16 = reinterpret_cast<const __half*>(b_plus_d_raw) + (uint64_t)step * V;
    const uint64_t pol_evict = l2_evict_first_policy();
    const uint64_t pol_keep  = dspark_l2_evict_last_policy();

    uint4 lb_r0 = make_uint4(0u, 0u, 0u, 0u), lb_r1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lb_r2 = make_uint4(0u, 0u, 0u, 0u), lb_r3 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lb_r4 = make_uint4(0u, 0u, 0u, 0u), lb_r5 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lb_r6 = make_uint4(0u, 0u, 0u, 0u), lb_r7 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (B_FP16) {
        const uint4* lb4 = reinterpret_cast<const uint4*>(s_l.bf16[sub]);
        lb_r0 = lb4[0]; lb_r1 = lb4[1]; lb_r2 = lb4[2]; lb_r3 = lb4[3];
        lb_r4 = lb4[4]; lb_r5 = lb4[5]; lb_r6 = lb4[6]; lb_r7 = lb4[7];
    }

    float thresh = -FLT_MAX;
    const uint32_t stride_rows = gridDim.x * 32u;
    for (uint32_t r_base = blockIdx.x * 32u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r = r_base + row_w;
        float p = 0.0f;
        float bv_pre = 0.0f;
        float fsc_pre = 0.0f;
        const uint64_t pol_f = (r < f_pin_rows) ? pol_keep : pol_evict;
        if (r < v_lim) {
            uint4 q0, q1;
            ld_evict_first_256b_u8(f_data + (uint64_t)r * 128u + b_off, pol_f, q0, q1);
            const uint32_t sc4 = dspark_ld_u32_hint(f_bscales + (uint64_t)r * 16u + s_off, pol_f);
            if (sub == 0u) {
                bv_pre  = B_FP16 ? dspark_ld_half_hint(b_row_f16 + r, pol_evict)
                                 : dspark_ld_f32_hint(b_row_f32 + r, pol_evict);
                fsc_pre = dspark_ld_f32_hint(f_scales + r, pol_f);
            }
            const float4 sc = e4m3x4_to_f32x4(sc4);
            if constexpr (B_FP16) {
                p = sc.x * fp4_block16_dot_bf16_reg(q0.x, q0.y,
                        make_uint2(lb_r0.x, lb_r0.y), make_uint2(lb_r0.z, lb_r0.w),
                        make_uint2(lb_r1.x, lb_r1.y), make_uint2(lb_r1.z, lb_r1.w))
                  + sc.y * fp4_block16_dot_bf16_reg(q0.z, q0.w,
                        make_uint2(lb_r2.x, lb_r2.y), make_uint2(lb_r2.z, lb_r2.w),
                        make_uint2(lb_r3.x, lb_r3.y), make_uint2(lb_r3.z, lb_r3.w))
                  + sc.z * fp4_block16_dot_bf16_reg(q1.x, q1.y,
                        make_uint2(lb_r4.x, lb_r4.y), make_uint2(lb_r4.z, lb_r4.w),
                        make_uint2(lb_r5.x, lb_r5.y), make_uint2(lb_r5.z, lb_r5.w))
                  + sc.w * fp4_block16_dot_bf16_reg(q1.z, q1.w,
                        make_uint2(lb_r6.x, lb_r6.y), make_uint2(lb_r6.z, lb_r6.w),
                        make_uint2(lb_r7.x, lb_r7.y), make_uint2(lb_r7.z, lb_r7.w));
            } else {
                const float* lf = s_l.f32[sub];
                p = sc.x * fp4_block16_dot(q0.x, q0.y, lf +  0u)
                  + sc.y * fp4_block16_dot(q0.z, q0.w, lf + 16u)
                  + sc.z * fp4_block16_dot(q1.x, q1.y, lf + 32u)
                  + sc.w * fp4_block16_dot(q1.z, q1.w, lf + 48u);
            }
        }
        p += __shfl_xor_sync(0xffffffffu, p, 1);
        p += __shfl_xor_sync(0xffffffffu, p, 2);
        float raw = -FLT_MAX;
        if (sub == 0u && r < v_lim) {
            raw = fmaf(p, fsc_pre, bv_pre);
        }
        const bool hit = (sub == 0u && r < v_lim && raw >= thresh);
        uint32_t mask = __ballot_sync(0xffffffffu, hit);
        while (mask != 0u) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float   sv = __shfl_sync(0xffffffffu, raw, src);
            const int32_t sr = __shfl_sync(0xffffffffu, (int32_t)r, src);
            if (lane == 0u) {
                thresh = dspark_smem_top20_insert_rank(s_top_v[nw], s_top_r[nw], sv, sr, d_rank_to_tok, V);
            }
            thresh = __shfl_sync(0xffffffffu, thresh, 0);
        }
    }

    if (lane < DSPARK_LEVIATHAN_MAX_K) {
        const int32_t rk = s_top_r[nw][lane];
        s_top_r[nw][lane] = (rk >= 0 && rk < (int32_t)V) ? d_rank_to_tok[rk] : -1;
    }
    __syncthreads();
    if (tid == 0u) {
        const uint64_t out_base = (uint64_t)blockIdx.x * DSPARK_LEVIATHAN_MAX_K;
        dspark_merge4_top20_write(
            top_vals + out_base, top_ids + out_base,
            s_top_v[0], s_top_r[0], s_top_v[1], s_top_r[1],
            s_top_v[2], s_top_r[2], s_top_v[3], s_top_r[3]);
    }
}

/* Batched BF16 Stage-1 Top-20 Markov Logits (B_CHUNK in {1, 4, 8}, 128 th, 8 rows/CTA/iter). */
template <uint32_t B_CHUNK>
__global__ void __launch_bounds__(128)
dspark_markov_logits_top20_bf16_batch_kernel(
    float* __restrict__ top_vals,             /* [B, gridDim.x, 20] */
    int32_t* __restrict__ top_ids,            /* [B, gridDim.x, 20] */
    const __nv_bfloat16* __restrict__ f_data, /* [V, 256] */
    const float* __restrict__ b_plus_d,       /* [B, num_draft, V] */
    const float* __restrict__ d_l_batch,      /* [B, 256] */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t b0, uint32_t bc, uint32_t step, uint32_t num_draft, uint32_t V)
{
    __shared__ float   s_l[B_CHUNK][256];
    __shared__ float   s_top_v[4][B_CHUNK][DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_top_r[4][B_CHUNK][DSPARK_LEVIATHAN_MAX_K];

    const uint32_t tid   = threadIdx.x;
    const uint32_t nw    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t sub   = tid & 15u;
    const uint32_t row_w = tid >> 4;
    const uint32_t k0    = sub * 16u;

    for (uint32_t b = 0u; b < B_CHUNK; ++b) {
        if (b < bc) {
            s_l[b][tid]        = d_l_batch[(uint64_t)(b0 + b) * 256u + tid];
            s_l[b][tid + 128u] = d_l_batch[(uint64_t)(b0 + b) * 256u + tid + 128u];
        } else {
            s_l[b][tid]        = 0.0f;
            s_l[b][tid + 128u] = 0.0f;
        }
    }
    for (uint32_t idx = tid; idx < 4u * B_CHUNK * DSPARK_LEVIATHAN_MAX_K; idx += 128u) {
        const uint32_t w   = idx / (B_CHUNK * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t rem = idx - w * (B_CHUNK * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t b   = rem / DSPARK_LEVIATHAN_MAX_K;
        const uint32_t k   = rem - b * DSPARK_LEVIATHAN_MAX_K;
        s_top_v[w][b][k] = -FLT_MAX;
        s_top_r[w][b][k] = -1;
    }
    __syncthreads();

    float thresh[B_CHUNK];
    #pragma unroll
    for (uint32_t b = 0u; b < B_CHUNK; ++b) thresh[b] = -FLT_MAX;

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint64_t pol_evict = l2_evict_first_policy();
    const uint64_t pol_keep  = dspark_l2_evict_last_policy();
    const uint32_t stride_rows = gridDim.x * 8u;

    for (uint32_t r_base = blockIdx.x * 8u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r = r_base + row_w;
        float p[B_CHUNK];
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) p[b] = 0.0f;

        if (r < v_lim) {
            const uint64_t pol = (r < f_pin_rows) ? pol_keep : pol_evict;
            uint4 w0, w1;
            ld_evict_first_256b_u8(f_data + (uint64_t)r * 256u + k0, pol, w0, w1);
            const float f0 = bf16x2_lo_f32(w0.x), f1 = bf16x2_hi_f32(w0.x);
            const float f2 = bf16x2_lo_f32(w0.y), f3 = bf16x2_hi_f32(w0.y);
            const float f4 = bf16x2_lo_f32(w0.z), f5 = bf16x2_hi_f32(w0.z);
            const float f6 = bf16x2_lo_f32(w0.w), f7 = bf16x2_hi_f32(w0.w);
            #pragma unroll
            for (uint32_t b = 0u; b < B_CHUNK; ++b) {
                const float4 x0 = *(const float4*)(&s_l[b][k0 + 0u]);
                const float4 x1 = *(const float4*)(&s_l[b][k0 + 4u]);
                p[b] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w,
                       fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, f7 * x1.w)))))));
            }
            const float f8  = bf16x2_lo_f32(w1.x), f9  = bf16x2_hi_f32(w1.x);
            const float f10 = bf16x2_lo_f32(w1.y), f11 = bf16x2_hi_f32(w1.y);
            const float f12 = bf16x2_lo_f32(w1.z), f13 = bf16x2_hi_f32(w1.z);
            const float f14 = bf16x2_lo_f32(w1.w), f15 = bf16x2_hi_f32(w1.w);
            #pragma unroll
            for (uint32_t b = 0u; b < B_CHUNK; ++b) {
                const float4 x2 = *(const float4*)(&s_l[b][k0 + 8u]);
                const float4 x3 = *(const float4*)(&s_l[b][k0 + 12u]);
                p[b] = fmaf(f8, x2.x, fmaf(f9, x2.y, fmaf(f10, x2.z, fmaf(f11, x2.w,
                       fmaf(f12, x3.x, fmaf(f13, x3.y, fmaf(f14, x3.z, fmaf(f15, x3.w, p[b]))))))));
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < B_CHUNK; ++b) {
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 1);
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 2);
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 4);
            p[b] += __shfl_xor_sync(0xffffffffu, p[b], 8);
            float raw = -FLT_MAX;
            if (sub == 0u && r < v_lim && b < bc) {
                raw = b_plus_d[((uint64_t)(b0 + b) * num_draft + step) * V + r] + p[b];
            }
            const bool hit = (sub == 0u && r < v_lim && b < bc && raw >= thresh[b]);
            uint32_t mask = __ballot_sync(0xffffffffu, hit);
            while (mask != 0u) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                const float   sv = __shfl_sync(0xffffffffu, raw, src);
                const int32_t sr = __shfl_sync(0xffffffffu, (int32_t)r, src);
                if (lane == 0u) {
                    thresh[b] = dspark_smem_top20_insert_rank(s_top_v[nw][b], s_top_r[nw][b], sv, sr, d_rank_to_tok, V);
                }
                thresh[b] = __shfl_sync(0xffffffffu, thresh[b], 0);
            }
        }
    }

    __syncthreads();
    for (uint32_t idx = tid; idx < 4u * bc * DSPARK_LEVIATHAN_MAX_K; idx += 128u) {
        const uint32_t w   = idx / (bc * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t rem = idx - w * (bc * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t b   = rem / DSPARK_LEVIATHAN_MAX_K;
        const uint32_t k   = rem - b * DSPARK_LEVIATHAN_MAX_K;
        const int32_t rk   = s_top_r[w][b][k];
        s_top_r[w][b][k]   = (rk >= 0 && rk < (int32_t)V) ? d_rank_to_tok[rk] : -1;
    }
    __syncthreads();
    if (tid < bc) {
        const uint32_t b = tid;
        const uint64_t out_base = ((uint64_t)(b0 + b) * gridDim.x + blockIdx.x) * DSPARK_LEVIATHAN_MAX_K;
        dspark_merge4_top20_write(
            top_vals + out_base, top_ids + out_base,
            s_top_v[0][b], s_top_r[0][b], s_top_v[1][b], s_top_r[1][b],
            s_top_v[2][b], s_top_r[2][b], s_top_v[3][b], s_top_r[3][b]);
    }
}

/* SM121 BF16-TC Batched F_draft @ L + B_plus_d + Top-20 (NVFP4, BM in {8, 16, 32}, 128 th, 64 rows/CTA).
 * Total SMEM for BM=32: 16.25 + 10.0 + 10.0 = 36.25 KiB (< 48 KiB), ZERO __syncthreads() in vocab loop! */
template <uint32_t BM, bool B_FP16 = true>
__global__ void __launch_bounds__(128)
dspark_markov_logits_top20_nvfp4_batch_tc_kernel(
    float* __restrict__ top_vals,          /* [B, gridDim.x, 20] */
    int32_t* __restrict__ top_ids,         /* [B, gridDim.x, 20] */
    const uint8_t* __restrict__ f_data,    /* [V, 128] */
    const uint8_t* __restrict__ f_bscales, /* [V, 16] */
    const float* __restrict__ f_scales,    /* [V] */
    const void* __restrict__ b_plus_d_raw, /* [B, num_draft, V] FP32 or FP16 */
    const float* __restrict__ d_l_batch,   /* [B, 256] FP32 */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t b0, uint32_t bc, uint32_t step, uint32_t num_draft, uint32_t V)
{
    constexpr uint32_t NS = BM / 8u;
    __shared__ uint2   s_l[BM][65];
    __shared__ float   s_top_v[4][BM][DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_top_r[4][BM][DSPARK_LEVIATHAN_MAX_K];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    #pragma unroll
    for (uint32_t idx = tid; idx < BM * 64u; idx += 128u) {
        const uint32_t b  = idx >> 6;
        const uint32_t c  = idx & 63u;
        const uint32_t cs = c ^ ((c & 48u) >> 2);
        if (b < bc) {
            const float4 lv = *(const float4*)(d_l_batch + (uint64_t)(b0 + b) * 256u + c * 4u);
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(lv.x, lv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(lv.z, lv.w);
            uint32_t u0, u1;
            memcpy(&u0, &p0, 4);
            memcpy(&u1, &p1, 4);
            s_l[b][cs] = make_uint2(u0, u1);
        } else {
            s_l[b][cs] = make_uint2(0u, 0u);
        }
    }
    for (uint32_t idx = tid; idx < 4u * BM * DSPARK_LEVIATHAN_MAX_K; idx += 128u) {
        const uint32_t w   = idx / (BM * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t rem = idx - w * (BM * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t b   = rem / DSPARK_LEVIATHAN_MAX_K;
        const uint32_t k   = rem - b * DSPARK_LEVIATHAN_MAX_K;
        s_top_v[w][b][k] = -FLT_MAX;
        s_top_r[w][b][k] = -1;
    }
    __syncthreads();

    float thresh_a[NS], thresh_b[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        thresh_a[ns] = -FLT_MAX;
        thresh_b[ns] = -FLT_MAX;
    }

    const uint32_t v_lim         = dspark_read_v_limit(d_v_limit, V);
    const uint64_t pol_evict     = l2_evict_first_policy();
    const uint64_t pol_keep      = dspark_l2_evict_last_policy();
    const uint32_t stride_rows   = gridDim.x * 64u;
    const uint64_t b_slot_stride = (uint64_t)num_draft * V;
    const uint64_t b_step_base   = ((uint64_t)b0 * num_draft + step) * V;

    for (uint32_t r_base = blockIdx.x * 64u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r0 = r_base + nw * 16u + g;
        const uint32_t r1 = r0 + 8u;
        const bool valid_r0 = (r0 < v_lim);
        const bool valid_r1 = (r1 < v_lim);

        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        const uint64_t pol_f = (r_base < f_pin_rows) ? pol_keep : pol_evict;
        if (valid_r0) {
            ld_evict_first_256b_u8(f_data + (uint64_t)r0 * 128u + t * 32u, pol_f, q0a, q0b);
            s0_u32 = dspark_ld_u32_hint(f_bscales + (uint64_t)r0 * 16u + t * 4u, pol_f);
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(f_data + (uint64_t)r1 * 128u + t * 32u, pol_f, q1a, q1b);
            s1_u32 = dspark_ld_u32_hint(f_bscales + (uint64_t)r1 * 16u + t * 4u, pol_f);
        }

        float d0[NS], d1[NS], d2[NS], d3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
        }

        uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
        e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
        e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);

        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.x, q1a.x, s0a, s1a, s_l, g, t, 0u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.y, q1a.y, s0a, s1a, s_l, g, t, 1u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.z, q1a.z, s0b, s1b, s_l, g, t, 2u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0a.w, q1a.w, s0b, s1b, s_l, g, t, 3u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.x, q1b.x, s0c, s1c, s_l, g, t, 4u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.y, q1b.y, s0c, s1c, s_l, g, t, 5u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.z, q1b.z, s0d, s1d, s_l, g, t, 6u);
        dspark_nvfp4_mma_step8_batch_k256(d0, d1, d2, d3, q0b.w, q1b.w, s0d, s1d, s_l, g, t, 7u);

        const float sc0 = valid_r0 ? dspark_ld_f32_hint(f_scales + r0, pol_f) : 0.0f;
        const float sc1 = valid_r1 ? dspark_ld_f32_hint(f_scales + r1, pol_f) : 0.0f;

        auto load_b = [&](uint32_t b_slot, uint32_t r) -> float {
            const uint64_t idx = b_step_base + (uint64_t)b_slot * b_slot_stride + r;
            if constexpr (B_FP16) {
                return dspark_ld_half_hint(reinterpret_cast<const __half*>(b_plus_d_raw) + idx, pol_evict);
            } else {
                return dspark_ld_f32_hint(reinterpret_cast<const float*>(b_plus_d_raw) + idx, pol_evict);
            }
        };

        const int32_t ir0 = valid_r0 ? (int32_t)r0 : -1;
        const int32_t ir1 = valid_r1 ? (int32_t)r1 : -1;

        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            const uint32_t ra  = ns * 8u + t * 2u;
            const uint32_t rb_ = ra + 1u;
            float raw_a0 = -FLT_MAX, raw_a1 = -FLT_MAX;
            float raw_b0 = -FLT_MAX, raw_b1 = -FLT_MAX;
            if (ra < bc) {
                if (valid_r0) raw_a0 = fmaf(d0[ns], sc0, load_b(ra, r0));
                if (valid_r1) raw_a1 = fmaf(d2[ns], sc1, load_b(ra, r1));
            }
            if (rb_ < bc) {
                if (valid_r0) raw_b0 = fmaf(d1[ns], sc0, load_b(rb_, r0));
                if (valid_r1) raw_b1 = fmaf(d3[ns], sc1, load_b(rb_, r1));
            }
            const bool hit_a = (ra < bc) && ((valid_r0 && raw_a0 >= thresh_a[ns]) || (valid_r1 && raw_a1 >= thresh_a[ns]));
            uint32_t mask_a = __ballot_sync(0xffffffffu, hit_a);
            if (mask_a != 0u) {
                while (mask_a != 0u) {
                    const uint32_t gg = (uint32_t)(__ffs(mask_a) - 1) >> 2;
                    mask_a &= ~(0xFu << (gg * 4u));
                    const int src = (int)(gg * 4u + t);
                    const float   v0 = __shfl_sync(0xffffffffu, raw_a0, src);
                    const int32_t i0 = __shfl_sync(0xffffffffu, ir0, src);
                    const float   v1 = __shfl_sync(0xffffffffu, raw_a1, src);
                    const int32_t i1 = __shfl_sync(0xffffffffu, ir1, src);
                    if (g == 0u && ra < bc) {
                        if (i0 >= 0 && v0 >= thresh_a[ns])
                            thresh_a[ns] = dspark_smem_top20_insert_rank(s_top_v[nw][ra], s_top_r[nw][ra], v0, i0, d_rank_to_tok, V);
                        if (i1 >= 0 && v1 >= thresh_a[ns])
                            thresh_a[ns] = dspark_smem_top20_insert_rank(s_top_v[nw][ra], s_top_r[nw][ra], v1, i1, d_rank_to_tok, V);
                    }
                }
                thresh_a[ns] = __shfl_sync(0xffffffffu, thresh_a[ns], (int)t);
            }
            const bool hit_b = (rb_ < bc) && ((valid_r0 && raw_b0 >= thresh_b[ns]) || (valid_r1 && raw_b1 >= thresh_b[ns]));
            uint32_t mask_b = __ballot_sync(0xffffffffu, hit_b);
            if (mask_b != 0u) {
                while (mask_b != 0u) {
                    const uint32_t gg = (uint32_t)(__ffs(mask_b) - 1) >> 2;
                    mask_b &= ~(0xFu << (gg * 4u));
                    const int src = (int)(gg * 4u + t);
                    const float   v0 = __shfl_sync(0xffffffffu, raw_b0, src);
                    const int32_t i0 = __shfl_sync(0xffffffffu, ir0, src);
                    const float   v1 = __shfl_sync(0xffffffffu, raw_b1, src);
                    const int32_t i1 = __shfl_sync(0xffffffffu, ir1, src);
                    if (g == 0u && rb_ < bc) {
                        if (i0 >= 0 && v0 >= thresh_b[ns])
                            thresh_b[ns] = dspark_smem_top20_insert_rank(s_top_v[nw][rb_], s_top_r[nw][rb_], v0, i0, d_rank_to_tok, V);
                        if (i1 >= 0 && v1 >= thresh_b[ns])
                            thresh_b[ns] = dspark_smem_top20_insert_rank(s_top_v[nw][rb_], s_top_r[nw][rb_], v1, i1, d_rank_to_tok, V);
                    }
                }
                thresh_b[ns] = __shfl_sync(0xffffffffu, thresh_b[ns], (int)t);
            }
        }
    }

    __syncthreads();
    for (uint32_t idx = tid; idx < 4u * bc * DSPARK_LEVIATHAN_MAX_K; idx += 128u) {
        const uint32_t w   = idx / (bc * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t rem = idx - w * (bc * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t b   = rem / DSPARK_LEVIATHAN_MAX_K;
        const uint32_t k   = rem - b * DSPARK_LEVIATHAN_MAX_K;
        const int32_t rk   = s_top_r[w][b][k];
        s_top_r[w][b][k]   = (rk >= 0 && rk < (int32_t)V) ? d_rank_to_tok[rk] : -1;
    }
    __syncthreads();
    if (tid < bc) {
        const uint32_t b = tid;
        const uint64_t out_base = ((uint64_t)(b0 + b) * gridDim.x + blockIdx.x) * DSPARK_LEVIATHAN_MAX_K;
        dspark_merge4_top20_write(
            top_vals + out_base, top_ids + out_base,
            s_top_v[0][b], s_top_r[0][b], s_top_v[1][b], s_top_r[1][b],
            s_top_v[2][b], s_top_r[2][b], s_top_v[3][b], s_top_r[3][b]);
    }
}

/* SM121 BF16-TC Batched F_draft @ L + B_plus_d + Top-20 (FP8_ROW, BM in {8, 16, 32}, 128 th, 64 rows/CTA). */
template <uint32_t BM, bool B_FP16 = true>
__global__ void __launch_bounds__(128)
dspark_markov_logits_top20_fp8_batch_tc_kernel(
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const uint8_t* __restrict__ f_data,
    const float* __restrict__ f_scales,
    const void* __restrict__ b_plus_d_raw,
    const float* __restrict__ d_l_batch,
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t f_pin_rows,
    uint32_t b0, uint32_t bc, uint32_t step, uint32_t num_draft, uint32_t V)
{
    constexpr uint32_t NS = BM / 8u;
    __shared__ uint2   s_l[2][BM][33];
    __shared__ float   s_top_v[4][BM][DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_top_r[4][BM][DSPARK_LEVIATHAN_MAX_K];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    #pragma unroll
    for (uint32_t idx = tid; idx < BM * 64u; idx += 128u) {
        const uint32_t b  = idx >> 6;
        const uint32_t c  = idx & 63u;
        const uint32_t h  = c >> 5;
        const uint32_t cl = c & 31u;
        const uint32_t cs = cl ^ ((cl & 24u) >> 1);
        if (b < bc) {
            const float4 lv = *(const float4*)(d_l_batch + (uint64_t)(b0 + b) * 256u + c * 4u);
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(lv.x, lv.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(lv.z, lv.w);
            uint32_t u0, u1;
            memcpy(&u0, &p0, 4);
            memcpy(&u1, &p1, 4);
            s_l[h][b][cs] = make_uint2(u0, u1);
        } else {
            s_l[h][b][cs] = make_uint2(0u, 0u);
        }
    }
    for (uint32_t idx = tid; idx < 4u * BM * DSPARK_LEVIATHAN_MAX_K; idx += 128u) {
        const uint32_t w   = idx / (BM * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t rem = idx - w * (BM * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t b   = rem / DSPARK_LEVIATHAN_MAX_K;
        const uint32_t k   = rem - b * DSPARK_LEVIATHAN_MAX_K;
        s_top_v[w][b][k] = -FLT_MAX;
        s_top_r[w][b][k] = -1;
    }
    __syncthreads();

    float thresh_a[NS], thresh_b[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        thresh_a[ns] = -FLT_MAX;
        thresh_b[ns] = -FLT_MAX;
    }

    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);
    const uint64_t pol_evict = l2_evict_first_policy();
    const uint64_t pol_keep  = dspark_l2_evict_last_policy();
    const uint32_t stride_rows = gridDim.x * 64u;

    for (uint32_t r_base = blockIdx.x * 64u; r_base < v_lim; r_base += stride_rows) {
        const uint32_t r0 = r_base + nw * 16u + g;
        const uint32_t r1 = r0 + 8u;
        const bool valid_r0 = (r0 < v_lim);
        const bool valid_r1 = (r1 < v_lim);

        float d0[NS], d1[NS], d2[NS], d3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
        }

        const uint64_t pol_f = (r_base < f_pin_rows) ? pol_keep : pol_evict;
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t k_lane = h * 128u + t * 32u;
            uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
            if (valid_r0) ld_evict_first_256b_u8(f_data + (uint64_t)r0 * 256u + k_lane, pol_f, w0a, w0b);
            if (valid_r1) ld_evict_first_256b_u8(f_data + (uint64_t)r1 * 256u + k_lane, pol_f, w1a, w1b);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.x, w1a.x, s_l[h], g, t, 0u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.y, w1a.y, s_l[h], g, t, 1u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.z, w1a.z, s_l[h], g, t, 2u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0a.w, w1a.w, s_l[h], g, t, 3u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.x, w1b.x, s_l[h], g, t, 4u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.y, w1b.y, s_l[h], g, t, 5u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.z, w1b.z, s_l[h], g, t, 6u);
            dspark_fp8_mma_step4_batch(d0, d1, d2, d3, w0b.w, w1b.w, s_l[h], g, t, 7u);
        }

        const float sc0 = valid_r0 ? dspark_ld_f32_hint(f_scales + r0, pol_f) : 0.0f;
        const float sc1 = valid_r1 ? dspark_ld_f32_hint(f_scales + r1, pol_f) : 0.0f;

        auto load_b = [&](uint32_t b_slot, uint32_t r) -> float {
            const uint64_t idx = ((uint64_t)(b0 + b_slot) * num_draft + step) * V + r;
            if constexpr (B_FP16) {
                return dspark_ld_half_hint(reinterpret_cast<const __half*>(b_plus_d_raw) + idx, pol_evict);
            } else {
                return dspark_ld_f32_hint(reinterpret_cast<const float*>(b_plus_d_raw) + idx, pol_evict);
            }
        };

        const int32_t ir0 = valid_r0 ? (int32_t)r0 : -1;
        const int32_t ir1 = valid_r1 ? (int32_t)r1 : -1;

        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            const uint32_t ra  = ns * 8u + t * 2u;
            const uint32_t rb_ = ra + 1u;
            float raw_a0 = -FLT_MAX, raw_a1 = -FLT_MAX;
            float raw_b0 = -FLT_MAX, raw_b1 = -FLT_MAX;
            if (ra < bc) {
                if (valid_r0) raw_a0 = fmaf(d0[ns], sc0, load_b(ra, r0));
                if (valid_r1) raw_a1 = fmaf(d2[ns], sc1, load_b(ra, r1));
            }
            if (rb_ < bc) {
                if (valid_r0) raw_b0 = fmaf(d1[ns], sc0, load_b(rb_, r0));
                if (valid_r1) raw_b1 = fmaf(d3[ns], sc1, load_b(rb_, r1));
            }
            const bool hit_a = (ra < bc) && ((valid_r0 && raw_a0 >= thresh_a[ns]) || (valid_r1 && raw_a1 >= thresh_a[ns]));
            uint32_t mask_a = __ballot_sync(0xffffffffu, hit_a);
            if (mask_a != 0u) {
                while (mask_a != 0u) {
                    const uint32_t gg = (uint32_t)(__ffs(mask_a) - 1) >> 2;
                    mask_a &= ~(0xFu << (gg * 4u));
                    const int src = (int)(gg * 4u + t);
                    const float   v0 = __shfl_sync(0xffffffffu, raw_a0, src);
                    const int32_t i0 = __shfl_sync(0xffffffffu, ir0, src);
                    const float   v1 = __shfl_sync(0xffffffffu, raw_a1, src);
                    const int32_t i1 = __shfl_sync(0xffffffffu, ir1, src);
                    if (g == 0u && ra < bc) {
                        if (i0 >= 0 && v0 >= thresh_a[ns])
                            thresh_a[ns] = dspark_smem_top20_insert_rank(s_top_v[nw][ra], s_top_r[nw][ra], v0, i0, d_rank_to_tok, V);
                        if (i1 >= 0 && v1 >= thresh_a[ns])
                            thresh_a[ns] = dspark_smem_top20_insert_rank(s_top_v[nw][ra], s_top_r[nw][ra], v1, i1, d_rank_to_tok, V);
                    }
                }
                thresh_a[ns] = __shfl_sync(0xffffffffu, thresh_a[ns], (int)t);
            }
            const bool hit_b = (rb_ < bc) && ((valid_r0 && raw_b0 >= thresh_b[ns]) || (valid_r1 && raw_b1 >= thresh_b[ns]));
            uint32_t mask_b = __ballot_sync(0xffffffffu, hit_b);
            if (mask_b != 0u) {
                while (mask_b != 0u) {
                    const uint32_t gg = (uint32_t)(__ffs(mask_b) - 1) >> 2;
                    mask_b &= ~(0xFu << (gg * 4u));
                    const int src = (int)(gg * 4u + t);
                    const float   v0 = __shfl_sync(0xffffffffu, raw_b0, src);
                    const int32_t i0 = __shfl_sync(0xffffffffu, ir0, src);
                    const float   v1 = __shfl_sync(0xffffffffu, raw_b1, src);
                    const int32_t i1 = __shfl_sync(0xffffffffu, ir1, src);
                    if (g == 0u && rb_ < bc) {
                        if (i0 >= 0 && v0 >= thresh_b[ns])
                            thresh_b[ns] = dspark_smem_top20_insert_rank(s_top_v[nw][rb_], s_top_r[nw][rb_], v0, i0, d_rank_to_tok, V);
                        if (i1 >= 0 && v1 >= thresh_b[ns])
                            thresh_b[ns] = dspark_smem_top20_insert_rank(s_top_v[nw][rb_], s_top_r[nw][rb_], v1, i1, d_rank_to_tok, V);
                    }
                }
                thresh_b[ns] = __shfl_sync(0xffffffffu, thresh_b[ns], (int)t);
            }
        }
    }

    __syncthreads();
    for (uint32_t idx = tid; idx < 4u * bc * DSPARK_LEVIATHAN_MAX_K; idx += 128u) {
        const uint32_t w   = idx / (bc * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t rem = idx - w * (bc * DSPARK_LEVIATHAN_MAX_K);
        const uint32_t b   = rem / DSPARK_LEVIATHAN_MAX_K;
        const uint32_t k   = rem - b * DSPARK_LEVIATHAN_MAX_K;
        const int32_t rk   = s_top_r[w][b][k];
        s_top_r[w][b][k]   = (rk >= 0 && rk < (int32_t)V) ? d_rank_to_tok[rk] : -1;
    }
    __syncthreads();
    if (tid < bc) {
        const uint32_t b = tid;
        const uint64_t out_base = ((uint64_t)(b0 + b) * gridDim.x + blockIdx.x) * DSPARK_LEVIATHAN_MAX_K;
        dspark_merge4_top20_write(
            top_vals + out_base, top_ids + out_base,
            s_top_v[0][b], s_top_r[0][b], s_top_v[1][b], s_top_r[1][b],
            s_top_v[2][b], s_top_r[2][b], s_top_v[3][b], s_top_r[3][b]);
    }
}

/* Shared-memory Leviathan Top-Kd shaping & deterministic draw (thread 0, STACK:0 LOCAL:0). */
__device__ __forceinline__ int32_t dspark_leviathan_shape_and_draw_t0(
    const float* __restrict__ s_raw_v,    /* [20] sorted raw (or post-softcap) logits */
    const int32_t* __restrict__ s_raw_id, /* [20] original vocab token IDs */
    bool apply_softcap,
    float softcap,
    uint32_t step,
    const DSparkDraftSampleCfg& cfg,
    const int32_t* __restrict__ prev_drafts,
    float* __restrict__ s_v2,             /* [20] SMEM scratch */
    int32_t* __restrict__ s_id2,          /* [20] SMEM scratch */
    double* __restrict__ s_w,             /* [20] SMEM scratch */
    DSparkDraftDist* __restrict__ out_dist)
{
    const bool is_stoch = (cfg.active != 0u) && (cfg.target_temp > 0.0f) &&
                          isfinite(cfg.target_temp) && (cfg.target_top_k != 1u);
    if (!is_stoch) {
        const int32_t greedy_tok = (s_raw_id[0] >= 0) ? s_raw_id[0] : 0;
        if (out_dist != nullptr) {
            out_dist->k_eff       = 0u;
            out_dist->chosen_tok  = greedy_tok;
            out_dist->chosen_prob = 1.0f;
            out_dist->_pad        = 0u;
            for (uint32_t m = 0u; m < DSPARK_LEVIATHAN_MAX_K; ++m) {
                out_dist->cand_id[m]   = 0;
                out_dist->cand_prob[m] = 0.0f;
            }
        }
        return greedy_tok;
    }

    const float inv_cap = (apply_softcap && softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const bool use_pres = (cfg.apply_presence != 0u) && isfinite(cfg.presence_penalty) &&
                          (cfg.presence_penalty != 0.0f);
    const uint32_t* pbits = (use_pres && cfg.d_presence_bits != nullptr && cfg.presence_words > 0u)
                            ? (cfg.d_presence_bits + (size_t)cfg.presence_slot * cfg.presence_words)
                            : nullptr;

    uint32_t n_valid = 0u;
    for (uint32_t c = 0u; c < DSPARK_LEVIATHAN_MAX_K; ++c) {
        const int32_t id = s_raw_id[c];
        float v = s_raw_v[c];
        if (id < 0 || !isfinite(v)) continue;
        bool dup = false;
        for (uint32_t j = 0u; j < n_valid; ++j) {
            if (s_id2[j] == id) { dup = true; break; }
        }
        if (dup) continue;

        if (apply_softcap && softcap > 0.0f) {
            v = softcap * tanhf(v * inv_cap);
        }
        if (use_pres) {
            bool seen = false;
            const uint32_t uid = (uint32_t)id;
            if (pbits != nullptr && (uid >> 5) < cfg.presence_words) {
                seen = ((pbits[uid >> 5] >> (uid & 31u)) & 1u) != 0u;
            }
            if (!seen && prev_drafts != nullptr) {
                for (uint32_t d = 0u; d < step; ++d) {
                    if (prev_drafts[d] == id) { seen = true; break; }
                }
            }
            if (seen) v -= cfg.presence_penalty;
        }

        int pos = (int)n_valid;
        while (pos > 0 && (v > s_v2[pos - 1] || (v == s_v2[pos - 1] && id < s_id2[pos - 1]))) {
            s_v2[pos]  = s_v2[pos - 1];
            s_id2[pos] = s_id2[pos - 1];
            --pos;
        }
        s_v2[pos]  = v;
        s_id2[pos] = id;
        ++n_valid;
    }

    if (n_valid == 0u) {
        const int32_t fb = 0;
        if (out_dist != nullptr) {
            out_dist->k_eff       = 0u;
            out_dist->chosen_tok  = fb;
            out_dist->chosen_prob = 1.0f;
            out_dist->_pad        = 0u;
        }
        return fb;
    }

    uint32_t kd_cap = cfg.draft_topk;
    if (kd_cap == 0u) {
        kd_cap = (cfg.target_top_k > 0u) ? min(cfg.target_top_k, 16u) : 16u;
    }
    if (kd_cap > DSPARK_LEVIATHAN_MAX_K) kd_cap = DSPARK_LEVIATHAN_MAX_K;
    if (kd_cap > n_valid) kd_cap = n_valid;
    if (kd_cap < 1u) kd_cap = 1u;

    float mult = cfg.draft_tau + (float)step * cfg.slot_tau_slope;
    mult = fminf(fmaxf(mult, 0.05f), 4.0f);
    const float tau_j  = fmaxf(cfg.target_temp * mult, 1e-4f);
    const float best_s = s_v2[0];

    for (uint32_t m = 0u; m < kd_cap; ++m) {
        const float z = (s_v2[m] - best_s) / tau_j;
        s_w[m] = (z >= -40.0f) ? exp((double)z) : 0.0;
    }

    uint32_t k_eff = kd_cap;
    if (isfinite(cfg.target_min_p) && cfg.target_min_p > 0.0f && cfg.target_min_p < 1.0f) {
        const double minp_thr = (double)cfg.target_min_p;
        for (uint32_t m = 1u; m < k_eff; ++m) {
            if (s_w[m] < minp_thr) {
                k_eff = m;
                break;
            }
        }
    }

    double sum_k = 0.0;
    for (uint32_t m = 0u; m < k_eff; ++m) sum_k += s_w[m];
    if (isfinite(cfg.target_top_p) && cfg.target_top_p > 0.0f && cfg.target_top_p < 1.0f && sum_k > 0.0) {
        const double lim = (double)cfg.target_top_p * sum_k;
        double acc = 0.0;
        for (uint32_t m = 0u; m < k_eff; ++m) {
            acc += s_w[m];
            if (acc >= lim) {
                k_eff = m + 1u;
                break;
            }
        }
    }

    double sum_eff = 0.0;
    for (uint32_t m = 0u; m < k_eff; ++m) sum_eff += s_w[m];
    if (!(sum_eff > 0.0)) sum_eff = 1.0;

    uint32_t pos_cnt = 0u;
    double sum_f32 = 0.0;
    for (uint32_t m = 0u; m < k_eff; ++m) {
        const float pm = (float)(s_w[m] / sum_eff);
        if (m == 0u || pm > 0.0f) {
            const float pv = (pm > 0.0f) ? pm : 1.0f;
            if (out_dist != nullptr) {
                out_dist->cand_id[pos_cnt]   = s_id2[m];
                out_dist->cand_prob[pos_cnt] = pv;
            }
            s_v2[pos_cnt]  = pv;
            s_id2[pos_cnt] = s_id2[m];
            sum_f32 += (double)pv;
            ++pos_cnt;
        }
    }
    k_eff = (pos_cnt > 0u) ? pos_cnt : 1u;
    if (!(sum_f32 > 0.0)) sum_f32 = 1.0;

    double q_sum_final = 0.0;
    for (uint32_t m = 0u; m < k_eff; ++m) {
        const float pn = fmaxf((float)((double)s_v2[m] / sum_f32), 1e-30f);
        s_v2[m] = pn;
        if (out_dist != nullptr) out_dist->cand_prob[m] = pn;
        q_sum_final += (double)pn;
    }

    const double u = dspark_uniform_draft_f64(cfg.seed, cfg.counter + (uint64_t)step, step);
    const double target_u = u * q_sum_final;
    double cdf = 0.0;
    uint32_t chosen_idx = k_eff - 1u;
    for (uint32_t m = 0u; m < k_eff; ++m) {
        cdf += (double)s_v2[m];
        if (target_u < cdf) {
            chosen_idx = m;
            break;
        }
    }

    const int32_t chosen = s_id2[chosen_idx];
    if (out_dist != nullptr) {
        for (uint32_t m = k_eff; m < DSPARK_LEVIATHAN_MAX_K; ++m) {
            out_dist->cand_id[m]   = 0;
            out_dist->cand_prob[m] = 0.0f;
        }
        out_dist->k_eff       = k_eff;
        out_dist->chosen_tok  = chosen;
        out_dist->chosen_prob = s_v2[chosen_idx];
        out_dist->_pad        = 0u;
    }
    return chosen;
}

/* Warp-parallel Stage-2 Top-20 merge + per-slot Leviathan shaping kernel (B CTAs x 256 th, STACK:0 LOCAL:0).
 * Handles BOTH B=1 (d_out_stride8 == nullptr, d_slot_ids == nullptr) AND batched B=1..32! */
__global__ void __launch_bounds__(256)
dspark_top20_sample_stage2_kernel(
    int32_t* __restrict__ d_out_stride8,           /* [B, 8] or nullptr (B=1) */
    DSparkDeviceParams* __restrict__ d_params_pool,
    DSparkDraftDist* __restrict__ d_draft_dists,   /* [max_slots, DSPARK_MAX_DRAFT] */
    const DSparkDraftSampleCfg* __restrict__ d_sample_cfgs, /* [B] */
    const uint32_t* __restrict__ d_slot_ids,       /* [B] or nullptr (B=1) */
    const int32_t* __restrict__ d_anchor_tokens,   /* [B] or nullptr (B=1) */
    const int32_t* __restrict__ d_start_positions, /* [B] or nullptr (B=1) */
    const float* __restrict__ top_vals,            /* [B, n_ctas, 20] */
    const int32_t* __restrict__ top_ids,           /* [B, n_ctas, 20] */
    uint32_t B, uint32_t n_ctas, uint32_t step, uint32_t num_draft, float softcap)
{
    __shared__ float   s_wv[8][DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_wi[8][DSPARK_LEVIATHAN_MAX_K];
    __shared__ float   s_v[DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_id[DSPARK_LEVIATHAN_MAX_K];
    __shared__ float   s_v2[DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_id2[DSPARK_LEVIATHAN_MAX_K];
    __shared__ double  s_w[DSPARK_LEVIATHAN_MAX_K];

    const uint32_t b = blockIdx.x;
    if (b >= B) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    /* Clear unused trailing dist slots once on step == 0 (e.g. slots 3..6 when num_draft == 3). */
    if (step == 0u && tid >= num_draft && tid < DSPARK_MAX_DRAFT) {
        d_draft_dists[(size_t)b * DSPARK_MAX_DRAFT + tid].k_eff = 0u;
    }

    if (lane < DSPARK_LEVIATHAN_MAX_K) {
        s_wv[warp][lane] = -FLT_MAX;
        s_wi[warp][lane] = -1;
    }
    __syncwarp();

    const uint32_t n_in = n_ctas * DSPARK_LEVIATHAN_MAX_K;
    const float*   vr   = top_vals + (uint64_t)b * n_in;
    const int32_t* ir   = top_ids  + (uint64_t)b * n_in;

    float thresh = -FLT_MAX;
    const uint32_t warp_beg = warp * 32u;
    for (uint32_t base = warp_beg; base < n_in; base += 256u) {
        const uint32_t idx = base + lane;
        const float   v  = (idx < n_in) ? vr[idx] : -FLT_MAX;
        const int32_t id = (idx < n_in) ? ir[idx] : -1;
        const bool hit   = (id >= 0 && v >= thresh);
        uint32_t mask = __ballot_sync(0xffffffffu, hit);
        while (mask != 0u) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float   sv = __shfl_sync(0xffffffffu, v,  src);
            const int32_t si = __shfl_sync(0xffffffffu, id, src);
            if (lane == 0u) {
                thresh = dspark_smem_top20_insert_tok(s_wv[warp], s_wi[warp], sv, si);
            }
            thresh = __shfl_sync(0xffffffffu, thresh, 0);
        }
    }
    __syncthreads();

    /* Warp-0 8-lane butterfly merge across the 8 sorted warp Top-20 lists -> s_v[0..19], s_id[0..19]. */
    if (warp == 0u) {
        uint32_t pw = 0u;
        #pragma unroll
        for (uint32_t out = 0u; out < DSPARK_LEVIATHAN_MAX_K; ++out) {
            float   v  = (lane < 8u && pw < DSPARK_LEVIATHAN_MAX_K) ? s_wv[lane][pw] : -FLT_MAX;
            int32_t id = (lane < 8u && pw < DSPARK_LEVIATHAN_MAX_K) ? s_wi[lane][pw] : -1;
            uint32_t wsrc = lane;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float    ov = __shfl_xor_sync(0xffffffffu, v,    off);
                const int32_t  oi = __shfl_xor_sync(0xffffffffu, id,   off);
                const uint32_t ow = __shfl_xor_sync(0xffffffffu, wsrc, off);
                if (oi >= 0 && (id < 0 || dspark_top_better_tok(ov, oi, v, id))) {
                    v = ov; id = oi; wsrc = ow;
                }
            }
            if (lane == 0u) {
                s_v[out]  = v;
                s_id[out] = id;
            }
            if (id >= 0 && lane == wsrc) {
                ++pw;
            }
        }
    }

    if (tid == 0u) {
        const uint32_t sid = d_slot_ids ? d_slot_ids[b] : 0u;
        if (step == 0u && d_out_stride8 != nullptr && d_anchor_tokens != nullptr && d_start_positions != nullptr) {
            const int32_t anc = d_anchor_tokens[b];
            d_out_stride8[b * DSPARK_BLOCK_SIZE + 0u] = anc;
            d_params_pool[sid].anchor_token = anc;
            d_params_pool[sid].pos          = d_start_positions[b];
        }
        DSparkDraftDist* out_dist = d_draft_dists + (size_t)b * DSPARK_MAX_DRAFT + step;
        const int32_t chosen = dspark_leviathan_shape_and_draw_t0(
            s_v, s_id, true, softcap, step, d_sample_cfgs[b],
            d_params_pool[sid].draft_out, s_v2, s_id2, s_w, out_dist);
        d_params_pool[sid].draft_out[step] = chosen;
        if (d_out_stride8 != nullptr) {
            d_out_stride8[b * DSPARK_BLOCK_SIZE + 1u + step] = chosen;
        }
    }
}

/* Fast warp-parallel Top-Kd sampler over a materialized post-softcap logits row [0..v_lim).
 * Replaces the old slow serial single-thread 200K expf loop for diagnostic d_draft_logits_out mode. */
__global__ void __launch_bounds__(256)
dspark_sample_step_top20_kernel(
    DSparkDeviceParams* __restrict__ params,
    float* __restrict__ draft_probs_out,
    DSparkDraftDist* __restrict__ draft_dists,
    const float* __restrict__ logits, /* [V] post-softcap, rank-ordered */
    const uint32_t* __restrict__ d_v_limit,
    const int32_t* __restrict__ d_rank_to_tok,
    uint32_t V,
    uint32_t step,
    float temperature,
    float top_p,
    int32_t top_k,
    uint64_t rng_seed)
{
    __shared__ float   s_wv[8][DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_wi[8][DSPARK_LEVIATHAN_MAX_K];
    __shared__ float   s_v[DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_id[DSPARK_LEVIATHAN_MAX_K];
    __shared__ float   s_v2[DSPARK_LEVIATHAN_MAX_K];
    __shared__ int32_t s_id2[DSPARK_LEVIATHAN_MAX_K];
    __shared__ double  s_w[DSPARK_LEVIATHAN_MAX_K];

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t v_lim = dspark_read_v_limit(d_v_limit, V);

    if (lane < DSPARK_LEVIATHAN_MAX_K) {
        s_wv[warp][lane] = -FLT_MAX;
        s_wi[warp][lane] = -1;
    }
    __syncwarp();

    float thresh = -FLT_MAX;
    for (uint32_t base = warp * 32u; base < v_lim; base += 256u) {
        const uint32_t r = base + lane;
        const float v = (r < v_lim) ? logits[r] : -FLT_MAX;
        const bool hit = (r < v_lim && v >= thresh);
        uint32_t mask = __ballot_sync(0xffffffffu, hit);
        while (mask != 0u) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1u;
            const float   sv = __shfl_sync(0xffffffffu, v, src);
            const int32_t sr = __shfl_sync(0xffffffffu, (int32_t)r, src);
            if (lane == 0u) {
                thresh = dspark_smem_top20_insert_rank(s_wv[warp], s_wi[warp], sv, sr, d_rank_to_tok, V);
            }
            thresh = __shfl_sync(0xffffffffu, thresh, 0);
        }
    }
    if (lane < DSPARK_LEVIATHAN_MAX_K) {
        const int32_t rk = s_wi[warp][lane];
        s_wi[warp][lane] = (rk >= 0 && rk < (int32_t)V) ? d_rank_to_tok[rk] : -1;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t pw = 0u;
        #pragma unroll
        for (uint32_t out = 0u; out < DSPARK_LEVIATHAN_MAX_K; ++out) {
            float   v  = (lane < 8u && pw < DSPARK_LEVIATHAN_MAX_K) ? s_wv[lane][pw] : -FLT_MAX;
            int32_t id = (lane < 8u && pw < DSPARK_LEVIATHAN_MAX_K) ? s_wi[lane][pw] : -1;
            uint32_t wsrc = lane;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float    ov = __shfl_xor_sync(0xffffffffu, v,    off);
                const int32_t  oi = __shfl_xor_sync(0xffffffffu, id,   off);
                const uint32_t ow = __shfl_xor_sync(0xffffffffu, wsrc, off);
                if (oi >= 0 && (id < 0 || dspark_top_better_tok(ov, oi, v, id))) {
                    v = ov; id = oi; wsrc = ow;
                }
            }
            if (lane == 0u) {
                s_v[out]  = v;
                s_id[out] = id;
            }
            if (id >= 0 && lane == wsrc) {
                ++pw;
            }
        }
    }

    if (tid == 0u) {
        DSparkDraftSampleCfg cfg{};
        cfg.active         = 1u;
        cfg.target_temp    = temperature;
        cfg.target_top_p   = top_p;
        cfg.target_min_p   = 0.0f;
        cfg.target_top_k   = (top_k > 0) ? (uint32_t)top_k : 0u;
        cfg.seed           = rng_seed;
        cfg.counter        = 0ull;
        cfg.draft_tau      = 1.0f;
        cfg.slot_tau_slope = 0.0f;
        cfg.draft_topk     = (top_k > 0 && (uint32_t)top_k < DSPARK_LEVIATHAN_MAX_K)
                             ? (uint32_t)top_k : DSPARK_LEVIATHAN_MAX_K;
        cfg.apply_presence = 0u;
        DSparkDraftDist* out_dist = draft_dists ? (draft_dists + step) : nullptr;
        const int32_t chosen = dspark_leviathan_shape_and_draw_t0(
            s_v, s_id, false, 0.0f, step, cfg, nullptr, s_v2, s_id2, s_w, out_dist);
        params->draft_out[step] = chosen;
        if (draft_probs_out) {
            draft_probs_out[step] = out_dist ? out_dist->chosen_prob : 1.0f;
        }
    }
}

/* ============================================================================
 * 8. Weight Upload, FP64 Folding, and Quantization Helpers
 * ============================================================================ */

static bool alloc_and_upload_bf16(
    const SafeTensorFile& st, const std::string& name,
    __nv_bfloat16** dst_dev, uint64_t expected_elems,
    uint64_t& gpu_bytes, cudaStream_t stream)
{
    std::vector<uint8_t> raw;
    if (!st.read_tensor_host(name, raw)) {
        fprintf(stderr, "[dspark] missing tensor: %s\n", name.c_str());
        return false;
    }
    if (raw.size() != expected_elems * 2ull) {
        fprintf(stderr, "[dspark] size mismatch on %s: got %zu, expected %llu\n",
                name.c_str(), raw.size(), (unsigned long long)(expected_elems * 2ull));
        return false;
    }
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, raw.size()) != cudaSuccess) return false;
    if (cudaMemcpyAsync(ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cudaFree(ptr);
        return false;
    }
    cudaStreamSynchronize(stream);
    *dst_dev = (__nv_bfloat16*)ptr;
    gpu_bytes += raw.size();
    return true;
}

static bool quantize_bf16_matrix_to_linear(
    const __nv_bfloat16* d_src_bf16,
    uint32_t N, uint32_t K,
    DSparkQuantMode qmode,
    bool borrow_if_bf16,
    DSparkLinear& out,
    uint64_t& gpu_bytes,
    cudaStream_t stream,
    const int32_t* d_rank_to_tok = nullptr)
{
    out = DSparkLinear{};
    out.N = N;
    out.K = K;
    out.qmode = qmode;

    if (qmode == DSPARK_QUANT_BF16) {
        if (borrow_if_bf16 && !d_rank_to_tok) {
            out.data = (void*)d_src_bf16;
            out.borrowed = true;
            return true;
        }
        const size_t bytes = (size_t)N * K * 2u;
        if (cudaMalloc(&out.data, bytes) != cudaSuccess) return false;
        if (d_rank_to_tok) {
            dspark_gather_bf16_rows_kernel<<<N, 256, 0, stream>>>(
                (__nv_bfloat16*)out.data, d_src_bf16, d_rank_to_tok, N, K);
            if (cudaGetLastError() != cudaSuccess) {
                free_linear(out);
                return false;
            }
        } else {
            if (cudaMemcpyAsync(out.data, d_src_bf16, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                free_linear(out);
                return false;
            }
        }
        gpu_bytes += bytes;
        return true;
    }

    if (qmode == DSPARK_QUANT_FP8) {
        const size_t q_bytes = (size_t)N * K;
        const size_t s_bytes = (size_t)N * sizeof(float);
        if (cudaMalloc(&out.data, q_bytes) != cudaSuccess ||
            cudaMalloc(&out.scales, s_bytes) != cudaSuccess) {
            free_linear(out);
            return false;
        }
        dspark_bf16_to_fp8_rows_kernel<<<N, 256, 0, stream>>>(
            (uint8_t*)out.data, out.scales, d_src_bf16, N, K, d_rank_to_tok);
        if (cudaGetLastError() != cudaSuccess) { free_linear(out); return false; }
        gpu_bytes += q_bytes + s_bytes;
        return true;
    }

    /* DSPARK_QUANT_NVFP4 */
    const size_t q_bytes  = (size_t)N * (K >> 1);
    const size_t bs_bytes = (size_t)N * (K >> 4);
    const size_t s_bytes  = (size_t)N * sizeof(float);
    if (cudaMalloc(&out.data, q_bytes) != cudaSuccess ||
        cudaMalloc(&out.bscales, bs_bytes) != cudaSuccess ||
        cudaMalloc(&out.scales, s_bytes) != cudaSuccess) {
        free_linear(out);
        return false;
    }
    dspark_bf16_to_nvfp4_rows_kernel<<<N, 256, 0, stream>>>(
        (uint8_t*)out.data, out.bscales, out.scales, d_src_bf16, N, K, d_rank_to_tok);
    if (cudaGetLastError() != cudaSuccess) { free_linear(out); return false; }
    gpu_bytes += q_bytes + bs_bytes + s_bytes;
    return true;
}

static bool load_concat_linear(
    const SafeTensorFile& st,
    const std::vector<std::string>& names,
    const std::vector<uint32_t>& rows_each,
    uint32_t K,
    DSparkQuantMode qmode,
    DSparkLinear& out,
    uint64_t& gpu_bytes,
    cudaStream_t stream)
{
    uint32_t total_N = 0;
    for (uint32_t r : rows_each) total_N += r;
    const size_t total_bytes = (size_t)total_N * K * 2u;

    __nv_bfloat16* d_tmp = nullptr;
    if (cudaMalloc(&d_tmp, total_bytes) != cudaSuccess) return false;

    uint32_t row_off = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        std::vector<uint8_t> raw;
        if (!st.read_tensor_host(names[i], raw) || raw.size() != (size_t)rows_each[i] * K * 2u) {
            fprintf(stderr, "[dspark] failed to read linear tensor: %s\n", names[i].c_str());
            cudaFree(d_tmp);
            return false;
        }
        if (cudaMemcpyAsync(d_tmp + (size_t)row_off * K, raw.data(), raw.size(),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            cudaFree(d_tmp);
            return false;
        }
        cudaStreamSynchronize(stream);
        row_off += rows_each[i];
    }

    if (qmode == DSPARK_QUANT_BF16) {
        out = DSparkLinear{};
        out.data = d_tmp;
        out.N = total_N;
        out.K = K;
        out.qmode = DSPARK_QUANT_BF16;
        out.borrowed = false;
        gpu_bytes += total_bytes;
        return true;
    }

    const bool ok = quantize_bf16_matrix_to_linear(d_tmp, total_N, K, qmode, false, out, gpu_bytes, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_tmp);
    return ok;
}

/* Compute F = U @ hidden_out.weight ([V, R] BF16 -> quantized) and d = U @ hidden_out.bias ([V] FP32)
 * in exact IEEE-754 FP32 (CUBLAS_COMPUTE_32F_PEDANTIC / CUDA_R_32F, zero TF32 truncation). */
static bool fold_unembed_fp32(
    const __nv_bfloat16* d_U,     /* [V, H] BF16 */
    const __nv_bfloat16* d_W_bf16,/* [H, R] BF16 */
    const __nv_bfloat16* d_b_bf16,/* [H] BF16 */
    uint32_t V, uint32_t H, uint32_t R,
    DSparkQuantMode qmode,
    DSparkLinear& F_out,
    float** d_out,
    uint64_t& gpu_bytes,
    cublasHandle_t cublas,
    cudaStream_t stream,
    const int32_t* d_rank_to_tok = nullptr)
{
    float* d_W_f32 = nullptr;
    float* d_b_f32 = nullptr;
    float* d_U_chk = nullptr;
    float* d_F_chk = nullptr;
    __nv_bfloat16* d_F_bf16 = nullptr;
    float* d_d_f32 = nullptr;

    auto cleanup_tmp = [&]() {
        if (d_W_f32) cudaFree(d_W_f32);
        if (d_b_f32) cudaFree(d_b_f32);
        if (d_U_chk) cudaFree(d_U_chk);
        if (d_F_chk) cudaFree(d_F_chk);
    };

    const uint32_t chk = std::min<uint32_t>(kFoldChunkRows, V);
    if (cudaMalloc(&d_W_f32, (size_t)H * R * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_f32, (size_t)H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_U_chk, (size_t)chk * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_F_chk, (size_t)chk * R * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_F_bf16, (size_t)V * R * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_d_f32, (size_t)V * sizeof(float)) != cudaSuccess) {
        cleanup_tmp();
        if (d_F_bf16) cudaFree(d_F_bf16);
        if (d_d_f32)  cudaFree(d_d_f32);
        return false;
    }

    cublasSetStream(cublas, stream);
    dspark_bf16_to_f32_kernel<<<((uint64_t)H * R + 255u) / 256u, 256, 0, stream>>>(d_W_f32, d_W_bf16, (uint64_t)H * R);
    dspark_bf16_to_f32_kernel<<<(H + 255u) / 256u, 256, 0, stream>>>(d_b_f32, d_b_bf16, H);

    const float one = 1.0f, zero = 0.0f;
    for (uint32_t v0 = 0; v0 < V; v0 += chk) {
        const uint32_t nr = std::min<uint32_t>(chk, V - v0);
        const uint64_t u_elems = (uint64_t)nr * H;
        dspark_bf16_to_f32_kernel<<<(u_elems + 255u) / 256u, 256, 0, stream>>>(
            d_U_chk, d_U + (uint64_t)v0 * H, u_elems);

        /* Row-major F_chunk[nr, R] = U_chunk[nr, H] @ W[H, R]
         * Col-major F_col[R, nr] = W_col[R, H] @ U_col[H, nr]
         * CUBLAS_COMPUTE_32F_PEDANTIC guarantees strict 23-bit IEEE-754 FP32 (zero TF32). */
        if (cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                         (int)R, (int)nr, (int)H,
                         &one,
                         d_W_f32, CUDA_R_32F, (int)R,
                         d_U_chk, CUDA_R_32F, (int)H,
                         &zero,
                         d_F_chk, CUDA_R_32F, (int)R,
                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            cleanup_tmp();
            cudaFree(d_F_bf16);
            cudaFree(d_d_f32);
            return false;
        }
        const uint64_t f_elems = (uint64_t)nr * R;
        dspark_f32_to_bf16_kernel<<<(f_elems + 255u) / 256u, 256, 0, stream>>>(
            d_F_bf16 + (uint64_t)v0 * R, d_F_chk, f_elems);

        /* d_chunk[nr] = U_chunk[nr, H] @ b[H] = U_col^T @ b in exact FP32 */
        if (cublasSgemv(cublas, CUBLAS_OP_T,
                        (int)H, (int)nr,
                        &one, d_U_chk, (int)H,
                        d_b_f32, 1,
                        &zero, d_d_f32 + v0, 1) != CUBLAS_STATUS_SUCCESS) {
            cleanup_tmp();
            cudaFree(d_F_bf16);
            cudaFree(d_d_f32);
            return false;
        }
    }

    cudaStreamSynchronize(stream);
    cleanup_tmp();

    if (d_rank_to_tok) {
        float* d_d_perm = nullptr;
        if (cudaMalloc(&d_d_perm, (size_t)V * sizeof(float)) != cudaSuccess) {
            cudaFree(d_F_bf16);
            cudaFree(d_d_f32);
            return false;
        }
        dspark_gather_f32_kernel<<<(V + 255u) / 256u, 256, 0, stream>>>(
            d_d_perm, d_d_f32, d_rank_to_tok, V);
        cudaStreamSynchronize(stream);
        cudaFree(d_d_f32);
        d_d_f32 = d_d_perm;
    }

    *d_out = d_d_f32;
    gpu_bytes += (size_t)V * sizeof(float);

    if (qmode == DSPARK_QUANT_BF16 && !d_rank_to_tok) {
        F_out = DSparkLinear{};
        F_out.data = d_F_bf16;
        F_out.N = V;
        F_out.K = R;
        F_out.qmode = DSPARK_QUANT_BF16;
        F_out.borrowed = false;
        gpu_bytes += (size_t)V * R * 2u;
        return true;
    }

    const bool ok = quantize_bf16_matrix_to_linear(
        d_F_bf16, V, R, qmode, false, F_out, gpu_bytes, stream, d_rank_to_tok);
    cudaStreamSynchronize(stream);
    cudaFree(d_F_bf16);
    if (!ok) {
        cudaFree(d_d_f32);
        *d_out = nullptr;
    }
    return ok;
}

} /* anonymous namespace */

/* ============================================================================
 * 9. DSparkState Definition & Execution Helpers
 * ============================================================================ */

struct DSparkState {
    DSparkConfig    cfg{};
    DSparkQuantMode qmode = DSPARK_QUANT_BF16;
    bool            use_cuda_graph = true;
    bool            kv_fp8 = false;
    uint32_t        max_ctx = 4096u;
    uint32_t        max_slots = 1u;
    uint32_t        ctx_rows = kCtxChunkRows;
    uint64_t        gpu_bytes = 0u;
    cublasHandle_t  cublas = nullptr;

    /* Borrowed non-owning target pointers */
    const __nv_bfloat16* d_target_embed      = nullptr;
    const __nv_bfloat16* d_target_embed_norm = nullptr;
    const __nv_bfloat16* d_target_unembed    = nullptr;

    /* Precomputed host-side constants */
    DSparkAlpha     alpha{};
    DSparkRopeFreqs rope{};

    /* Draft transformer weights */
    __nv_bfloat16*     d_mask_embed = nullptr; /* [H] */
    __nv_bfloat16*     d_final_norm = nullptr; /* [H] */
    DSparkLayerWeights layers[DSPARK_NUM_LAYERS];

    /* Markov head weights */
    __nv_bfloat16* d_markov_dflare_norm = nullptr; /* [H] */
    __nv_bfloat16* d_markov_w1          = nullptr; /* [vocab_size, R] BF16 */
    __nv_bfloat16* d_rnn_w_dyn          = nullptr; /* [3*R, 2*R] BF16 */
    __nv_bfloat16* d_rnn_w_h            = nullptr; /* [3*R, H] BF16 */
    __nv_bfloat16* d_rnn_w_f            = nullptr; /* [3*R, H] BF16 */
    __nv_bfloat16* d_rnn_bias           = nullptr; /* [3*R] BF16 */
    DSparkLinear   U_draft{};                      /* [V, H] (borrowed in BF16, quantized in FP8/NVFP4) */
    DSparkLinear   F_draft{};                      /* [V, R] */
    float*         d_folded_d           = nullptr; /* [V] FP32 */

    /* Fixed-address device state for zero-sync CUDA Graph (slot 0 at offset 0; [max_slots] pool) */
    DSparkDeviceParams* d_params     = nullptr; /* [max_slots] */
    DSparkDeviceParams* h_params_pin = nullptr;
    __nv_bfloat16*      d_f_rnn      = nullptr; /* [max_slots, H] BF16 */
    uint32_t*           d_v_limit         = nullptr; /* [1] fixed-address dynamic vocab shortlist scalar */
    uint32_t            v_limit_host      = 0u;      /* host mirror of d_v_limit */

    /* Load-time deterministic vocabulary permutation (rank -> orig_tok_id) */
    int32_t*              d_rank_to_tok     = nullptr; /* [V] GPU table */
    std::vector<int32_t>  h_rank_to_tok;               /* [V] host bijection */
    std::vector<uint32_t> h_tok_to_rank;               /* [max(V, vocab_size)] host inverse */
    uint32_t              ascii_vocab_limit = 0u;      /* 60 + num_ascii (103343) or V on fallback */
    uint32_t              f_draft_pin_rows  = 0u;      /* min(ascii_vocab_limit, L2_cap) */
    bool                  has_vocab_perm    = false;

    /* Persistent scratch buffers (scaled by max_slots for batched multi-slot execution) */
    __nv_bfloat16* d_x          = nullptr; /* [max_slots * 8, H] */
    __nv_bfloat16* d_xn         = nullptr; /* [max_slots * 8, H] */
    __nv_bfloat16* d_qkv        = nullptr; /* [max_slots * 8, q_dim + 2*kv_dim] */
    __nv_bfloat16* d_q          = nullptr; /* [max_slots * 8, q_dim] */
    __nv_bfloat16* d_k_blk      = nullptr; /* [max_slots * 8, kv_dim] */
    __nv_bfloat16* d_v_blk      = nullptr; /* [max_slots * 8, kv_dim] */
    __nv_bfloat16* d_attn_out   = nullptr; /* [max_slots * 8, q_dim] */
    __nv_bfloat16* d_proj_tmp   = nullptr; /* [max_slots * 8, H] (BF16 o_proj/down_proj temp) */
    __nv_bfloat16* d_mlp_gu     = nullptr; /* [max_slots * 8, 2*I] (BF16 mode or max_slots > 1) */
    __nv_bfloat16* d_mlp_mid    = nullptr; /* [max_slots * 8, I] */
    __nv_bfloat16* d_h_final    = nullptr; /* [max_slots * 8, H] */
    __nv_bfloat16* d_h_masks_tmp = nullptr;/* [max_slots * 7, H] (BF16 batched unembed gather) */
    __nv_bfloat16* d_ctx_c[3]   = {nullptr, nullptr, nullptr}; /* [ctx_rows, H] each */
    __nv_bfloat16* d_ctx_kv_tmp = nullptr; /* [ctx_rows, 2*kv_dim] */

    float*   d_attn_split_m = nullptr; /* [attn_split_cap, Hq] FP32 */
    float*   d_attn_split_l = nullptr; /* [attn_split_cap, Hq] FP32 */
    float*   d_attn_split_o = nullptr; /* [attn_split_cap, q_dim] FP32 */
    float*   d_static_in   = nullptr; /* [max_slots, 7, 3*R] FP32 */
    float*   d_rnn_s       = nullptr; /* [2, max_slots, R] FP32 ping-pong (zero cross-CTA race!) */
    float*   d_rnn_l       = nullptr; /* [max_slots, R] FP32 */
    float*   d_b_plus_d    = nullptr; /* [max_slots, 7, V] FP32 */
    float*    d_argmax_vals = nullptr; /* [max_slots, kArgmaxCtas] FP32 */
    int32_t*  d_argmax_idxs = nullptr; /* [max_slots, kArgmaxCtas] INT32 */
    uint32_t* d_argmax_done = nullptr; /* [1] self-resetting atomic counter for fused stage-2 argmax */
    float*   d_stoch_logits = nullptr; /* [V] FP32 (lazily allocated for stochastic mode) */

    /* Async batch metadata staging buffers */
    uint32_t* d_batch_slots  = nullptr; /* [max_slots] */
    uint32_t* d_batch_lens   = nullptr; /* [max_slots] */
    int32_t*  d_batch_anchor = nullptr; /* [max_slots] */
    int32_t*  d_batch_pos    = nullptr; /* [max_slots] */

    /* Lossless Leviathan per-slot Top-Kd (Kd <= 20) sampled draft buffers */
    float*                d_top20_vals      = nullptr; /* [max_slots * kTopKCtas * 20] FP32 */
    int32_t*              d_top20_ids       = nullptr; /* [max_slots * kTopKCtas * 20] INT32 */
    DSparkDraftDist*      d_draft_dists     = nullptr; /* [max_slots * DSPARK_MAX_DRAFT] (176 B/slot) */
    DSparkDraftSampleCfg* d_sample_cfgs     = nullptr; /* [max_slots] */
    bool                  draft_dists_dirty = false;

    /* Zero-lcuda VMM Layer-1 full KV tracking (lock-free O(1) per-slot fast path) */
    mutable std::mutex                          vmm_mu;
    std::unique_ptr<std::atomic<uint32_t>[]>    vmm_slot_mapped_pos;
    mutable std::atomic<uint64_t>               gpu_bytes_vmm_delta{0ull};
    bool                                        vmm_active         = false;
    uint64_t                                    vmm_reserved_bytes = 0ull;

    /* Chained 2-Step (K_ver = 16) fixed-address output: [anchor, d0..d14] */
    int32_t* d_chained16_out = nullptr;

    /* Captured CUDA Graphs for single-slot draft_block_k() (K_draft in 1..7),
     * sampled B=1 (K_draft in 1..7), & draft_block_chained16() */
    cudaGraph_t     graph_k[DSPARK_NUM_DRAFT + 1u]                = {};
    cudaGraphExec_t graph_k_exec[DSPARK_NUM_DRAFT + 1u]           = {};
    bool            graph_k_warmed[DSPARK_NUM_DRAFT + 1u]         = {};
    cudaGraph_t     graph_sampled_k[DSPARK_NUM_DRAFT + 1u]        = {};
    cudaGraphExec_t graph_sampled_k_exec[DSPARK_NUM_DRAFT + 1u]   = {};
    bool            graph_sampled_k_warmed[DSPARK_NUM_DRAFT + 1u] = {};
    cudaGraph_t     graph_chained16                               = nullptr;
    cudaGraphExec_t graph_chained16_exec                          = nullptr;

    /* Per-(B, num_draft) CUDA Graph caches for direct batched greedy & sampled calls */
    struct BatchedGraphEntry {
        cudaGraph_t     graph  = nullptr;
        cudaGraphExec_t exec   = nullptr;
        int32_t*        d_out  = nullptr;
        bool            warmed = false;
    };
    std::unordered_map<uint32_t, BatchedGraphEntry> batch_graphs;
    std::unordered_map<uint32_t, BatchedGraphEntry> batch_sampled_graphs;
};

static bool launch_linear_block(
    DSparkState* st,
    const DSparkLinear& w,
    const __nv_bfloat16* d_x,
    __nv_bfloat16* d_out,
    const __nv_bfloat16* d_residual, /* nullptr => no residual add */
    uint32_t T,
    cudaStream_t stream)
{
    if (w.qmode == DSPARK_QUANT_BF16) {
        const float alpha = 1.0f;
        const float beta  = d_residual ? 1.0f : 0.0f;
        if (d_residual && d_out != d_residual) {
            cudaMemcpyAsync(d_out, d_residual, (size_t)T * w.N * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream);
        }
        cublasSetStream(st->cublas, stream);
        /* Row-major out[T, N] = x[T, K] @ W[N, K]^T -> Col-major out[N, T] = W_col[K, N]^T @ x_col[K, T] */
        const cublasStatus_t cs = cublasGemmEx(
            st->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)w.N, (int)T, (int)w.K,
            &alpha,
            w.data, CUDA_R_16BF, (int)w.K,
            d_x,    CUDA_R_16BF, (int)w.K,
            &beta,
            d_out,  CUDA_R_16BF, (int)w.N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return cs == CUBLAS_STATUS_SUCCESS;
    }

    if (T <= 8u || (T <= 16u && w.N <= 2048u)) {
        const dim3 grid((w.N + 15u) / 16u, (T + 7u) / 8u);
        if (w.qmode == DSPARK_QUANT_FP8) {
            if (d_residual) {
                dspark_fp8_gemv_tc_kw3_kernel<true><<<grid, 96, 0, stream>>>(
                    d_out, d_residual, (const uint8_t*)w.data, w.scales, d_x, T, w.N, w.K);
            } else {
                dspark_fp8_gemv_tc_kw3_kernel<false><<<grid, 96, 0, stream>>>(
                    d_out, nullptr, (const uint8_t*)w.data, w.scales, d_x, T, w.N, w.K);
            }
            return cudaGetLastError() == cudaSuccess;
        }

        if ((w.K & 1023u) == 0u) {
            if (d_residual) {
                dspark_nvfp4_gemv_tc_kw3_kernel<true, 4u><<<grid, 128, 0, stream>>>(
                    d_out, d_residual, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
            } else {
                dspark_nvfp4_gemv_tc_kw3_kernel<false, 4u><<<grid, 128, 0, stream>>>(
                    d_out, nullptr, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
            }
        } else {
            if (d_residual) {
                dspark_nvfp4_gemv_tc_kw3_kernel<true, 3u><<<grid, 96, 0, stream>>>(
                    d_out, d_residual, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
            } else {
                dspark_nvfp4_gemv_tc_kw3_kernel<false, 3u><<<grid, 96, 0, stream>>>(
                    d_out, nullptr, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    /* Multi-slot / batched path (T > 8): reads weights ONCE per BM=16/32/64 tokens via SM121 BF16 TC */
    if (w.qmode == DSPARK_QUANT_FP8) {
        if (T <= 16u) {
            const dim3 grid((w.N + 63u) / 64u, 1u);
            if (d_residual) {
                dspark_fp8_gemm_batch_tc_kernel<true, 16u><<<grid, 128, 0, stream>>>(
                    d_out, d_residual, (const uint8_t*)w.data, w.scales, d_x, T, w.N, w.K);
            } else {
                dspark_fp8_gemm_batch_tc_kernel<false, 16u><<<grid, 128, 0, stream>>>(
                    d_out, nullptr, (const uint8_t*)w.data, w.scales, d_x, T, w.N, w.K);
            }
        } else if (T <= 32u) {
            const dim3 grid((w.N + 63u) / 64u, (T + 31u) / 32u);
            if (d_residual) {
                dspark_fp8_gemm_batch_tc_kernel<true, 32u><<<grid, 128, 0, stream>>>(
                    d_out, d_residual, (const uint8_t*)w.data, w.scales, d_x, T, w.N, w.K);
            } else {
                dspark_fp8_gemm_batch_tc_kernel<false, 32u><<<grid, 128, 0, stream>>>(
                    d_out, nullptr, (const uint8_t*)w.data, w.scales, d_x, T, w.N, w.K);
            }
        } else if (T <= 64u) {
            const dim3 grid((w.N + 63u) / 64u, 1u);
            if (d_residual) {
                dspark_fp8_gemm_batch_tc_kernel<true, 64u><<<grid, 128, 0, stream>>>(
                    d_out, d_residual, (const uint8_t*)w.data, w.scales, d_x, T, w.N, w.K);
            } else {
                dspark_fp8_gemm_batch_tc_kernel<false, 64u><<<grid, 128, 0, stream>>>(
                    d_out, nullptr, (const uint8_t*)w.data, w.scales, d_x, T, w.N, w.K);
            }
        } else {
            const dim3 grid((w.N + 63u) / 64u, (T + 127u) / 128u);
            if (d_residual) {
                dspark_fp8_gemm_batch_tc2d_kernel<true, 128u><<<grid, 256, 0, stream>>>(
                    d_out, d_residual, (const uint8_t*)w.data, w.scales, d_x, T, w.N, w.K);
            } else {
                dspark_fp8_gemm_batch_tc2d_kernel<false, 128u><<<grid, 256, 0, stream>>>(
                    d_out, nullptr, (const uint8_t*)w.data, w.scales, d_x, T, w.N, w.K);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    /* NVFP4 batched TC GEMM */
    if (T <= 16u && (w.K & 255u) == 0u) {
        const dim3 grid((w.N + 63u) / 64u, 1u);
        if (d_residual) {
            dspark_nvfp4_gemm_batch_tc_k256_kernel<true, 16u><<<grid, 128, 0, stream>>>(
                d_out, d_residual, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
        } else {
            dspark_nvfp4_gemm_batch_tc_k256_kernel<false, 16u><<<grid, 128, 0, stream>>>(
                d_out, nullptr, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
        }
    } else if (T <= 32u) {
        const dim3 grid((w.N + 63u) / 64u, (T + 31u) / 32u);
        if ((w.K & 255u) == 0u) {
            if (d_residual) {
                dspark_nvfp4_gemm_batch_tc_k256_kernel<true, 32u><<<grid, 128, 0, stream>>>(
                    d_out, d_residual, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
            } else {
                dspark_nvfp4_gemm_batch_tc_k256_kernel<false, 32u><<<grid, 128, 0, stream>>>(
                    d_out, nullptr, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
            }
        } else {
            if (d_residual) {
                dspark_nvfp4_gemm_batch_tc_k128_kernel<true, 32u><<<grid, 128, 0, stream>>>(
                    d_out, d_residual, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
            } else {
                dspark_nvfp4_gemm_batch_tc_k128_kernel<false, 32u><<<grid, 128, 0, stream>>>(
                    d_out, nullptr, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
            }
        }
    } else if (T <= 64u) {
        const dim3 grid((w.N + 63u) / 64u, 1u);
        if (d_residual) {
            dspark_nvfp4_gemm_batch_tc_k128_kernel<true, 64u><<<grid, 128, 0, stream>>>(
                d_out, d_residual, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
        } else {
            dspark_nvfp4_gemm_batch_tc_k128_kernel<false, 64u><<<grid, 128, 0, stream>>>(
                d_out, nullptr, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
        }
    } else {
        const dim3 grid((w.N + 63u) / 64u, (T + 127u) / 128u);
        if (d_residual) {
            dspark_nvfp4_gemm_batch_tc2d_kernel<true, 128u><<<grid, 256, 0, stream>>>(
                d_out, d_residual, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
        } else {
            dspark_nvfp4_gemm_batch_tc2d_kernel<false, 128u><<<grid, 256, 0, stream>>>(
                d_out, nullptr, (const uint8_t*)w.data, w.bscales, w.scales, d_x, T, w.N, w.K);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}


static bool enqueue_draft_pipeline(
    DSparkState* st,
    const DSparkDebugOutputs* dbg,
    bool stochastic,
    float temperature,
    uint64_t rng_seed,
    float* d_draft_probs_out,
    cudaStream_t stream,
    float* d_draft_logits_out = nullptr,
    float top_p = 1.0f,
    int32_t top_k = 0,
    uint32_t num_draft = DSPARK_NUM_DRAFT)
{
    if (!st || num_draft == 0u || num_draft > DSPARK_NUM_DRAFT) return false;
    const DSparkConfig& c = st->cfg;
    const uint32_t H   = c.hidden_size;
    const uint32_t I   = c.intermediate_size;
    const uint32_t Hq  = c.num_attention_heads;
    const uint32_t Hkv = c.num_kv_heads;
    const uint32_t V   = c.unpadded_vocab_size;
    const uint32_t R   = c.markov_rank;

    /* 1. Prepare block input x[0..7]: x[0]=embed_norm(embed[anchor]), x[1..7]=mask_embed */
    dspark_prep_block_input_kernel<<<DSPARK_BLOCK_SIZE, 256, 0, stream>>>(
        st->d_x, st->d_params, st->d_target_embed, st->d_target_embed_norm,
        st->d_mask_embed, c.vocab_size, H, c.rms_norm_eps);

    /* 2. 3-Layer Draft Transformer */
    for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; ++l) {
        const DSparkLayerWeights& lw = st->layers[l];

        /* 2a. Input RMSNorm */
        dspark_rmsnorm_block8_kernel<<<DSPARK_BLOCK_SIZE, 256, 0, stream>>>(
            st->d_xn, st->d_x, lw.input_norm, H, c.rms_norm_eps);

        /* 2b. QKV projection */
        if (!launch_linear_block(st, lw.qkv_proj, st->d_xn, st->d_qkv, nullptr, DSPARK_BLOCK_SIZE, stream))
            return false;

        /* 2c. Split Q/K/V + per-head Q/K RMSNorm + NeoX RoPE (positions C + 0..7) */
        const dim3 qkv_grid(DSPARK_BLOCK_SIZE, Hq + 2u * Hkv);
        dspark_qkv_split_norm_rope_block8_kernel<<<qkv_grid, 128, 0, stream>>>(
            st->d_q, st->d_k_blk, st->d_v_blk, st->d_qkv,
            lw.q_norm, lw.k_norm, st->d_params, st->rope, Hq, Hkv, c.rms_norm_eps);

        /* 2d. Shared-KV Split-KV Bidirectional Block-8 Context + Block GQA Attention (SM121 BF16-TC) */
        const uint32_t max_splits = lw.is_local ? kAttnSplitsLocal : kAttnSplitsFullB1;
        if (lw.kv_fp8) {
            dspark_attn_block8_splitkv_fp8_g32_kernel<<<dim3(Hkv, max_splits), 128, 0, stream>>>(
                st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
                st->d_q, lw.k_cache_fp8, lw.v_cache_fp8, lw.k_scale, lw.v_scale,
                st->d_k_blk, st->d_v_blk, st->d_params, Hq, Hkv, lw.kv_slots, max_splits);
        } else {
            dspark_attn_block8_splitkv_kernel<<<dim3(Hkv, max_splits), 128, 0, stream>>>(
                st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
                st->d_q, lw.k_cache, lw.v_cache, st->d_k_blk, st->d_v_blk,
                st->d_params, Hq, Hkv, lw.kv_slots, max_splits, lw.is_local);
        }
        dspark_attn_block8_merge_kernel<<<dim3(Hq, DSPARK_BLOCK_SIZE), 128, 0, stream>>>(
            st->d_attn_out, st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
            st->d_params, Hq, lw.kv_slots, max_splits);

        /* 2e. o_proj + residual add + post_attention_layernorm */
        if (st->qmode == DSPARK_QUANT_BF16) {
            if (!launch_linear_block(st, lw.o_proj, st->d_attn_out, st->d_proj_tmp, nullptr, DSPARK_BLOCK_SIZE, stream))
                return false;
            dspark_res_add_rmsnorm_block8_kernel<<<DSPARK_BLOCK_SIZE, 256, 0, stream>>>(
                st->d_x, st->d_xn, st->d_proj_tmp, lw.post_attn_norm, H, c.rms_norm_eps);
        } else {
            if (!launch_linear_block(st, lw.o_proj, st->d_attn_out, st->d_x, st->d_x, DSPARK_BLOCK_SIZE, stream))
                return false;
            dspark_rmsnorm_block8_kernel<<<DSPARK_BLOCK_SIZE, 256, 0, stream>>>(
                st->d_xn, st->d_x, lw.post_attn_norm, H, c.rms_norm_eps);
        }

        /* 2f. SwiGLU MLP: gate_proj + up_proj + SiLU*up -> down_proj + residual */
        if (st->qmode == DSPARK_QUANT_BF16) {
            if (!launch_linear_block(st, lw.gate_up_proj, st->d_xn, st->d_mlp_gu, nullptr, DSPARK_BLOCK_SIZE, stream))
                return false;
            dspark_swiglu_block8_kernel<<<dim3((I + 255u) / 256u, DSPARK_BLOCK_SIZE), 256, 0, stream>>>(
                st->d_mlp_mid, st->d_mlp_gu, I);
        } else if (st->qmode == DSPARK_QUANT_FP8) {
            dspark_fp8_gate_up_swiglu_tc_kw3_kernel<<<(I + 15u) / 16u, 96, 0, stream>>>(
                st->d_mlp_mid, (const uint8_t*)lw.gate_up_proj.data, lw.gate_up_proj.scales,
                st->d_xn, DSPARK_BLOCK_SIZE, I, H);
        } else {
            dspark_nvfp4_gate_up_swiglu_tc_kw3_kernel<<<(I + 15u) / 16u, 96, 0, stream>>>(
                st->d_mlp_mid, (const uint8_t*)lw.gate_up_proj.data, lw.gate_up_proj.bscales,
                lw.gate_up_proj.scales, st->d_xn, DSPARK_BLOCK_SIZE, I, H);
        }

        if (!launch_linear_block(st, lw.down_proj, st->d_mlp_mid, st->d_x, st->d_x, DSPARK_BLOCK_SIZE, stream))
            return false;

        if (dbg && dbg->d_layer_out[l]) {
            cudaMemcpyAsync(dbg->d_layer_out[l], st->d_x, (size_t)DSPARK_BLOCK_SIZE * H * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream);
        }
    }

    /* 3. Final RMSNorm: h[0..7] = RMSNorm(x, norm.weight) */
    dspark_rmsnorm_block8_kernel<<<DSPARK_BLOCK_SIZE, 256, 0, stream>>>(
        st->d_h_final, st->d_x, st->d_final_norm, H, c.rms_norm_eps);
    if (dbg && dbg->d_final_h) {
        cudaMemcpyAsync(dbg->d_final_h, st->d_h_final, (size_t)DSPARK_BLOCK_SIZE * H * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream);
    }

    const __nv_bfloat16* d_h_masks = st->d_h_final + H; /* h[1..7] */

    /* 4. Batch static RNN input projection for all 7 mask slots */
    dspark_rnn_static_proj_kernel<<<(3u * R + 3u) / 4u, 128, 0, stream>>>(
        st->d_static_in, st->d_rnn_w_h, st->d_rnn_w_f, st->d_rnn_bias,
        d_h_masks, st->d_f_rnn, 3u * R, H);

    /* 5. Batch base logits B_plus_d[num_draft, V] = U @ h[1..num_draft] + d ONCE (dynamic d_v_limit shortlist) */
    if (dbg && dbg->d_base_b) {
        cudaMemsetAsync(st->d_b_plus_d, 0, (size_t)num_draft * V * sizeof(float), stream);
    }
    const bool use_b_fp16 = (!dbg && !stochastic && st->U_draft.qmode != DSPARK_QUANT_BF16 &&
                             st->F_draft.qmode != DSPARK_QUANT_BF16);
    if (st->U_draft.qmode == DSPARK_QUANT_BF16) {
        dspark_bf16_unembed_7row_tc_kernel<<<(V + 63u) / 64u, 128, 0, stream>>>(
            st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
            st->d_folded_d, d_h_masks, st->d_v_limit, V, H, num_draft);
    } else if (st->U_draft.qmode == DSPARK_QUANT_FP8) {
        if (use_b_fp16) {
            dspark_fp8_unembed_7row_tc_kernel<true><<<(V + 63u) / 64u, 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, d_h_masks, st->d_v_limit, V, H, num_draft);
        } else {
            dspark_fp8_unembed_7row_tc_kernel<false><<<(V + 63u) / 64u, 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, d_h_masks, st->d_v_limit, V, H, num_draft);
        }
    } else {
        if (use_b_fp16) {
            dspark_nvfp4_unembed_7row_tc_kernel<true><<<(V + 127u) / 128u, 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, d_h_masks, st->d_v_limit, V, H, num_draft);
        } else {
            dspark_nvfp4_unembed_7row_tc_kernel<false><<<(V + 127u) / 128u, 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, d_h_masks, st->d_v_limit, V, H, num_draft);
        }
    }

    if (dbg && dbg->d_base_b) {
        dspark_unpermute_rows_f32_kernel<<<dim3((V + 255u) / 256u, num_draft), 256, 0, stream>>>(
            dbg->d_base_b, st->d_b_plus_d, st->d_rank_to_tok, st->d_v_limit, num_draft, V, 0.0f);
    }

    /* 6. Serial num_draft-step Markov RNN recurrence + folded F @ l_i + argmax/sample */
    float* dbg_s = dbg ? dbg->d_rnn_s : nullptr;
    float* dbg_l = dbg ? dbg->d_rnn_l : nullptr;
    float* dbg_logits = dbg ? dbg->d_logits : nullptr;
    const bool need_rank_logits = (dbg_logits != nullptr) || (d_draft_logits_out != nullptr) || stochastic;

    for (uint32_t step = 0u; step < num_draft; ++step) {
        const size_t s_stride = (size_t)st->max_slots * R;
        const float* d_s_in   = st->d_rnn_s + ((step & 1u) ? s_stride : 0u);
        float*       d_s_out  = st->d_rnn_s + ((step & 1u) ? 0u : s_stride);
        dspark_rnn_step_kernel<<<(R + 3u) / 4u, 128, 0, stream>>>(
            d_s_in, d_s_out, st->d_rnn_l, dbg_s, dbg_l,
            st->d_rnn_w_dyn, st->d_markov_w1, st->d_static_in,
            st->d_params, step, R, c.vocab_size);

        float* step_logits_row = need_rank_logits ? st->d_stoch_logits : nullptr;

        uint32_t* done_ptr = (!stochastic) ? st->d_argmax_done : nullptr;
        int32_t*  out_ptr  = (!stochastic) ? (&st->d_params->draft_out[step]) : nullptr;

        if (st->F_draft.qmode == DSPARK_QUANT_BF16) {
            dspark_markov_logits_argmax_bf16_kernel<<<kArgmaxCtas, 128, 0, stream>>>(
                st->d_argmax_vals, st->d_argmax_idxs, step_logits_row,
                (const __nv_bfloat16*)st->F_draft.data, st->d_b_plus_d, st->d_rnn_l,
                st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows,
                step, V, c.final_logit_softcap, done_ptr, out_ptr);
        } else if (st->F_draft.qmode == DSPARK_QUANT_FP8) {
            if (use_b_fp16) {
                dspark_markov_logits_argmax_fp8_kernel<true><<<kArgmaxCtas, 128, 0, stream>>>(
                    st->d_argmax_vals, st->d_argmax_idxs, step_logits_row,
                    (const uint8_t*)st->F_draft.data, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows,
                    step, V, c.final_logit_softcap, done_ptr, out_ptr);
            } else {
                dspark_markov_logits_argmax_fp8_kernel<false><<<kArgmaxCtas, 128, 0, stream>>>(
                    st->d_argmax_vals, st->d_argmax_idxs, step_logits_row,
                    (const uint8_t*)st->F_draft.data, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows,
                    step, V, c.final_logit_softcap, done_ptr, out_ptr);
            }
        } else {
            if (use_b_fp16) {
                dspark_markov_logits_argmax_nvfp4_kernel<true><<<kArgmaxCtas, 128, 0, stream>>>(
                    st->d_argmax_vals, st->d_argmax_idxs, step_logits_row,
                    (const uint8_t*)st->F_draft.data, st->F_draft.bscales, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows,
                    step, V, c.final_logit_softcap, done_ptr, out_ptr);
            } else {
                dspark_markov_logits_argmax_nvfp4_kernel<false><<<kArgmaxCtas, 128, 0, stream>>>(
                    st->d_argmax_vals, st->d_argmax_idxs, step_logits_row,
                    (const uint8_t*)st->F_draft.data, st->F_draft.bscales, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows,
                    step, V, c.final_logit_softcap, done_ptr, out_ptr);
            }
        }

        if (stochastic) {
            dspark_sample_step_top20_kernel<<<1, 256, 0, stream>>>(
                st->d_params, d_draft_probs_out, st->d_draft_dists, step_logits_row,
                st->d_v_limit, st->d_rank_to_tok, V, step, temperature, top_p, top_k, rng_seed);
        }
        if (dbg_logits) {
            dspark_unpermute_rows_f32_kernel<<<dim3((V + 255u) / 256u, 1u), 256, 0, stream>>>(
                dbg_logits + (uint64_t)step * V, step_logits_row,
                st->d_rank_to_tok, st->d_v_limit, 1u, V, -FLT_MAX);
        }
        if (d_draft_logits_out) {
            dspark_unpermute_rows_f32_kernel<<<dim3((V + 255u) / 256u, 1u), 256, 0, stream>>>(
                d_draft_logits_out + (uint64_t)step * V, step_logits_row,
                st->d_rank_to_tok, st->d_v_limit, 1u, V, -FLT_MAX);
        }
    }

    return cudaGetLastError() == cudaSuccess;
}

/* Chained 2-Step DSpark pipeline (K_ver = 16: [anchor, d0..d14], ZERO mutation to committed KV).
 *   - Block 1 runs standard 7-token draft (100% bit-exact identical to dspark_draft_block).
 *   - Block 2 runs Joint Re-Embedded 16-token pass ([embed(anchor, d0..d6), mask x 8] at pos..pos+15)
 *     attending over [K_ctx(0..pos-1), K_2(pos..pos+15)] with fresh Markov RNN s_0=0, producing d7..d14. */
static bool enqueue_draft_pipeline_chained16(
    DSparkState* st,
    cudaStream_t stream)
{
    const DSparkConfig& c = st->cfg;
    const uint32_t H      = c.hidden_size;
    const uint32_t I      = c.intermediate_size;
    const uint32_t Hq     = c.num_attention_heads;
    const uint32_t Hkv    = c.num_kv_heads;
    const uint32_t V      = c.unpadded_vocab_size;
    const uint32_t R      = c.markov_rank;

    /* Step 1: 100% bit-exact Block 1 -> d_params->draft_out[0..6] = d0..d6 */
    if (!enqueue_draft_pipeline(st, nullptr, false, 0.0f, 0ull, nullptr, stream)) {
        return false;
    }

    /* Step 2: Joint Re-Embedded Block-2 Draft Transformer (T2 = 16: [anchor, d0..d6, mask x 8]) */
    const uint32_t T2           = DSPARK_CHAINED_BLOCK_SIZE; /* 16 */
    const uint32_t num_b2_draft = 8u; /* d7..d14 */

    dspark_prep_chain2_input_kernel<<<T2, 256, 0, stream>>>(
        st->d_x, st->d_params, st->d_target_embed, st->d_target_embed_norm,
        st->d_mask_embed, true, T2, c.vocab_size, H, c.rms_norm_eps);

    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; ++l) {
        const DSparkLayerWeights& lw = st->layers[l];

        dspark_rmsnorm_rows_kernel<<<T2, 256, 0, stream>>>(
            st->d_xn, st->d_x, lw.input_norm, T2, H, c.rms_norm_eps);

        if (!launch_linear_block(st, lw.qkv_proj, st->d_xn, st->d_qkv, nullptr, T2, stream))
            return false;

        dspark_qkv_split_norm_rope_chain_kernel<<<dim3(T2, Hq + 2u * Hkv), 128, 0, stream>>>(
            st->d_q, st->d_k_blk, st->d_v_blk, st->d_qkv,
            lw.q_norm, lw.k_norm, st->d_params, st->rope, T2, 0, Hq, Hkv, c.rms_norm_eps);

        const uint32_t max_splits = lw.is_local ? kAttnSplitsLocal : kAttnSplitsFullB1;
        if (lw.kv_fp8) {
            dspark_attn_block_splitkv_chain_fp8_g32_kernel<<<dim3(Hkv, max_splits, 2u), 128, 0, stream>>>(
                st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
                st->d_q, lw.k_cache_fp8, lw.v_cache_fp8, lw.k_scale, lw.v_scale,
                nullptr, nullptr, st->d_k_blk, st->d_v_blk,
                st->d_params, T2, 0u, Hq, Hkv, lw.kv_slots, max_splits);
        } else {
            dspark_attn_block_splitkv_chain_kernel<<<dim3(Hkv, max_splits, 2u), 128, 0, stream>>>(
                st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
                st->d_q, lw.k_cache, lw.v_cache, nullptr, nullptr,
                st->d_k_blk, st->d_v_blk,
                st->d_params, T2, 0u, Hq, Hkv, lw.kv_slots, max_splits, lw.is_local);
        }

        dspark_attn_block_merge_chain_kernel<<<dim3(Hq, T2), 128, 0, stream>>>(
            st->d_attn_out, st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
            st->d_params, T2, 0u, Hq, lw.kv_slots, max_splits, lw.is_local);

        if (st->qmode == DSPARK_QUANT_BF16) {
            if (!launch_linear_block(st, lw.o_proj, st->d_attn_out, st->d_proj_tmp, nullptr, T2, stream))
                return false;
            dspark_res_add_rmsnorm_rows_kernel<<<T2, 256, 0, stream>>>(
                st->d_x, st->d_xn, st->d_proj_tmp, lw.post_attn_norm, T2, H, c.rms_norm_eps);
        } else {
            if (!launch_linear_block(st, lw.o_proj, st->d_attn_out, st->d_x, st->d_x, T2, stream))
                return false;
            dspark_rmsnorm_rows_kernel<<<T2, 256, 0, stream>>>(
                st->d_xn, st->d_x, lw.post_attn_norm, T2, H, c.rms_norm_eps);
        }

        if (!launch_linear_block(st, lw.gate_up_proj, st->d_xn, st->d_mlp_gu, nullptr, T2, stream))
            return false;
        dspark_swiglu_rows_kernel<<<dim3((I + 255u) / 256u, T2), 256, 0, stream>>>(
            st->d_mlp_mid, st->d_mlp_gu, T2, I);

        if (!launch_linear_block(st, lw.down_proj, st->d_mlp_mid, st->d_x, st->d_x, T2, stream))
            return false;
    }

    /* Final RMSNorm on the 8 mask slots (rows 8..15) */
    dspark_rmsnorm_rows_kernel<<<num_b2_draft, 256, 0, stream>>>(
        st->d_h_final, st->d_x + (size_t)DSPARK_BLOCK_SIZE * H, st->d_final_norm, num_b2_draft, H, c.rms_norm_eps);

    const __nv_bfloat16* d_h_masks2 = st->d_h_final;

    /* Static RNN input projection for 8 Block-2 mask slots */
    dspark_rnn_static_proj_8_kernel<<<(3u * R + 3u) / 4u, 128, 0, stream>>>(
        st->d_static_in, st->d_rnn_w_h, st->d_rnn_w_f, st->d_rnn_bias,
        d_h_masks2, st->d_f_rnn, 3u * R, H);

    /* Base logits B_plus_d[8, V] = U @ h_masks2[0..7] + d ONCE (dynamic d_v_limit shortlist) */
    if (st->U_draft.qmode == DSPARK_QUANT_BF16) {
        dspark_bf16_unembed_7row_tc_kernel<<<(V + 63u) / 64u, 128, 0, stream>>>(
            st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
            st->d_folded_d, d_h_masks2, st->d_v_limit, V, H, num_b2_draft);
    } else if (st->U_draft.qmode == DSPARK_QUANT_FP8) {
        dspark_fp8_unembed_7row_tc_kernel<true><<<(V + 63u) / 64u, 128, 0, stream>>>(
            st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
            st->d_folded_d, d_h_masks2, st->d_v_limit, V, H, num_b2_draft);
    } else {
        dspark_nvfp4_unembed_7row_tc_kernel<true><<<(V + 127u) / 128u, 256, 0, stream>>>(
            st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
            st->U_draft.scales, st->d_folded_d, d_h_masks2, st->d_v_limit, V, H, num_b2_draft);
    }

    /* Serial 8-step Markov RNN recurrence (fresh s_0=0) producing d7..d14 */
    const size_t s_stride = (size_t)st->max_slots * R;
    for (uint32_t step = 0u; step < num_b2_draft; ++step) {
        const float* d_s_in  = st->d_rnn_s + ((step & 1u) ? 0u : s_stride);
        float*       d_s_out = st->d_rnn_s + ((step & 1u) ? s_stride : 0u);
        dspark_rnn_step_chain2_kernel<<<(R + 3u) / 4u, 128, 0, stream>>>(
            d_s_in, d_s_out, st->d_rnn_l,
            st->d_rnn_w_dyn, st->d_markov_w1, st->d_static_in,
            st->d_params, st->d_chained16_out, step, false, R, c.vocab_size);

        int32_t* chain_tok_out = st->d_chained16_out + DSPARK_BLOCK_SIZE + step;
        const bool is_step0 = (step == 0u);

        if (st->F_draft.qmode == DSPARK_QUANT_BF16) {
            dspark_markov_logits_argmax_bf16_kernel<<<kArgmaxCtas, 128, 0, stream>>>(
                st->d_argmax_vals, st->d_argmax_idxs, nullptr,
                (const __nv_bfloat16*)st->F_draft.data, st->d_b_plus_d, st->d_rnn_l,
                st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows, step, V, c.final_logit_softcap,
                st->d_argmax_done, chain_tok_out, st->d_params, st->d_chained16_out, is_step0);
        } else if (st->F_draft.qmode == DSPARK_QUANT_FP8) {
            dspark_markov_logits_argmax_fp8_kernel<true><<<kArgmaxCtas, 128, 0, stream>>>(
                st->d_argmax_vals, st->d_argmax_idxs, nullptr,
                (const uint8_t*)st->F_draft.data, st->F_draft.scales,
                st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows, step, V, c.final_logit_softcap,
                st->d_argmax_done, chain_tok_out, st->d_params, st->d_chained16_out, is_step0);
        } else {
            dspark_markov_logits_argmax_nvfp4_kernel<true><<<kArgmaxCtas, 128, 0, stream>>>(
                st->d_argmax_vals, st->d_argmax_idxs, nullptr,
                (const uint8_t*)st->F_draft.data, st->F_draft.bscales, st->F_draft.scales,
                st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows, step, V, c.final_logit_softcap,
                st->d_argmax_done, chain_tok_out, st->d_params, st->d_chained16_out, is_step0);
        }
    }

    return cudaGetLastError() == cudaSuccess;
}

static bool enqueue_draft_pipeline_batch_k(
    DSparkState* st,
    uint32_t B,
    uint32_t num_draft,
    const uint32_t* d_slot_ids,
    const int32_t* d_anchor_tokens,
    const int32_t* d_start_positions,
    int32_t* d_out_stride8,
    cudaStream_t stream)
{
    if (!st || B == 0u || B > st->max_slots || num_draft == 0u || num_draft > DSPARK_NUM_DRAFT ||
        !d_slot_ids || !d_anchor_tokens || !d_start_positions || !d_out_stride8) {
        return false;
    }

    const DSparkConfig& c = st->cfg;
    const uint32_t H   = c.hidden_size;
    const uint32_t I   = c.intermediate_size;
    const uint32_t Hq  = c.num_attention_heads;
    const uint32_t Hkv = c.num_kv_heads;
    const uint32_t V   = c.unpadded_vocab_size;
    const uint32_t R   = c.markov_rank;
    const uint32_t T   = B * DSPARK_BLOCK_SIZE;

    /* 1. Prepare block input x[b, 0..7] for all B slots */
    dspark_prep_block_input_batch_kernel<<<dim3(DSPARK_BLOCK_SIZE, B), 256, 0, stream>>>(
        st->d_x, d_anchor_tokens, st->d_target_embed, st->d_target_embed_norm,
        st->d_mask_embed, B, c.vocab_size, H, c.rms_norm_eps);

    /* 2. 3-Layer Batched Block-8 Draft Transformer (exact prefix parity with num_draft=7!) */
    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; ++l) {
        const DSparkLayerWeights& lw = st->layers[l];

        /* 2a. Input RMSNorm across T = B * 8 rows */
        dspark_rmsnorm_rows_kernel<<<T, 256, 0, stream>>>(
            st->d_xn, st->d_x, lw.input_norm, T, H, c.rms_norm_eps);

        /* 2b. QKV projection (reads weights ONCE per BM=32/64 rows) */
        if (!launch_linear_block(st, lw.qkv_proj, st->d_xn, st->d_qkv, nullptr, T, stream))
            return false;

        /* 2c. Split Q/K/V + per-head Q/K RMSNorm + NeoX RoPE (positions start_pos[b] + 0..7) */
        dspark_qkv_split_norm_rope_batch_kernel<<<dim3(DSPARK_BLOCK_SIZE, Hq + 2u * Hkv, B), 128, 0, stream>>>(
            st->d_q, st->d_k_blk, st->d_v_blk, st->d_qkv,
            lw.q_norm, lw.k_norm, d_start_positions, st->rope, B, Hq, Hkv, c.rms_norm_eps);

        /* 2d. Batched Split-KV Bidirectional Block-8 GQA Attention (SM121 BF16-TC) */
        const uint32_t max_splits = lw.is_local ? kAttnSplitsLocal : dspark_full_attn_splits_for_batch(B);
        if (lw.kv_fp8) {
            dspark_attn_block8_splitkv_batch_fp8_g32_kernel<<<dim3(Hkv, max_splits, B), 128, 0, stream>>>(
                st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
                st->d_q, lw.k_cache_fp8, lw.v_cache_fp8, lw.k_scale, lw.v_scale,
                st->d_k_blk, st->d_v_blk,
                d_slot_ids, d_start_positions, B, Hq, Hkv, lw.kv_slots, max_splits);
        } else {
            dspark_attn_block8_splitkv_batch_kernel<<<dim3(Hkv, max_splits, B), 128, 0, stream>>>(
                st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
                st->d_q, lw.k_cache, lw.v_cache, st->d_k_blk, st->d_v_blk,
                d_slot_ids, d_start_positions, B, Hq, Hkv, lw.kv_slots, max_splits, lw.is_local);
        }
        dspark_attn_block8_merge_batch_kernel<<<dim3(Hq, DSPARK_BLOCK_SIZE, B), 128, 0, stream>>>(
            st->d_attn_out, st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
            d_start_positions, B, Hq, lw.kv_slots, max_splits);

        /* 2e. o_proj + residual add + post_attention_layernorm */
        if (st->qmode == DSPARK_QUANT_BF16) {
            if (!launch_linear_block(st, lw.o_proj, st->d_attn_out, st->d_proj_tmp, nullptr, T, stream))
                return false;
            dspark_res_add_rmsnorm_rows_kernel<<<T, 256, 0, stream>>>(
                st->d_x, st->d_xn, st->d_proj_tmp, lw.post_attn_norm, T, H, c.rms_norm_eps);
        } else {
            if (!launch_linear_block(st, lw.o_proj, st->d_attn_out, st->d_x, st->d_x, T, stream))
                return false;
            dspark_rmsnorm_rows_kernel<<<T, 256, 0, stream>>>(
                st->d_xn, st->d_x, lw.post_attn_norm, T, H, c.rms_norm_eps);
        }

        /* 2f. SwiGLU MLP: gate_up_proj + SiLU*up -> down_proj + residual */
        if (B == 1u && st->qmode == DSPARK_QUANT_FP8) {
            dspark_fp8_gate_up_swiglu_tc_kw3_kernel<<<(I + 15u) / 16u, 96, 0, stream>>>(
                st->d_mlp_mid, (const uint8_t*)lw.gate_up_proj.data, lw.gate_up_proj.scales,
                st->d_xn, DSPARK_BLOCK_SIZE, I, H);
        } else if (B == 1u && st->qmode == DSPARK_QUANT_NVFP4) {
            dspark_nvfp4_gate_up_swiglu_tc_kw3_kernel<<<(I + 15u) / 16u, 96, 0, stream>>>(
                st->d_mlp_mid, (const uint8_t*)lw.gate_up_proj.data, lw.gate_up_proj.bscales,
                lw.gate_up_proj.scales, st->d_xn, DSPARK_BLOCK_SIZE, I, H);
        } else if (st->qmode == DSPARK_QUANT_NVFP4 && T > 64u) {
            dspark_nvfp4_gate_up_swiglu_batch_tc2d_kernel<128u><<<dim3((I + 31u) / 32u, (T + 127u) / 128u), 256, 0, stream>>>(
                st->d_mlp_mid, (const uint8_t*)lw.gate_up_proj.data, lw.gate_up_proj.bscales,
                lw.gate_up_proj.scales, st->d_xn, T, I, H);
        } else {
            if (!launch_linear_block(st, lw.gate_up_proj, st->d_xn, st->d_mlp_gu, nullptr, T, stream))
                return false;
            dspark_swiglu_rows_kernel<<<dim3((I + 255u) / 256u, T), 256, 0, stream>>>(
                st->d_mlp_mid, st->d_mlp_gu, T, I);
        }

        if (!launch_linear_block(st, lw.down_proj, st->d_mlp_mid, st->d_x, st->d_x, T, stream))
            return false;
    }

    /* 3. Final RMSNorm: h[b, 0..7] = RMSNorm(x, norm.weight) */
    dspark_rmsnorm_rows_kernel<<<T, 256, 0, stream>>>(
        st->d_h_final, st->d_x, st->d_final_norm, T, H, c.rms_norm_eps);

    /* 4. Batched static RNN input projection across B slots (specialized for K in {1, 2, 3, 7}) */
    const dim3 rnn_stat_grid((3u * R + 3u) / 4u, B);
    if (num_draft == 1u) {
        dspark_rnn_static_proj_batch_kernel<1u><<<rnn_stat_grid, 128, 0, stream>>>(
            st->d_static_in, st->d_rnn_w_h, st->d_rnn_w_f, st->d_rnn_bias,
            st->d_h_final, st->d_f_rnn, d_slot_ids, B, 3u * R, H);
    } else if (num_draft == 2u) {
        dspark_rnn_static_proj_batch_kernel<2u><<<rnn_stat_grid, 128, 0, stream>>>(
            st->d_static_in, st->d_rnn_w_h, st->d_rnn_w_f, st->d_rnn_bias,
            st->d_h_final, st->d_f_rnn, d_slot_ids, B, 3u * R, H);
    } else if (num_draft == 3u) {
        dspark_rnn_static_proj_batch_kernel<3u><<<rnn_stat_grid, 128, 0, stream>>>(
            st->d_static_in, st->d_rnn_w_h, st->d_rnn_w_f, st->d_rnn_bias,
            st->d_h_final, st->d_f_rnn, d_slot_ids, B, 3u * R, H);
    } else {
        dspark_rnn_static_proj_batch_kernel<DSPARK_NUM_DRAFT><<<rnn_stat_grid, 128, 0, stream>>>(
            st->d_static_in, st->d_rnn_w_h, st->d_rnn_w_f, st->d_rnn_bias,
            st->d_h_final, st->d_f_rnn, d_slot_ids, B, 3u * R, H);
    }

    /* 5. Variable-K batched base logits B_plus_d[B, num_draft, V] = U @ h_masks + d (1x U read up to 128 rows, dynamic d_v_limit!) */
    const uint32_t total_mask_rows = B * num_draft;
    if (st->U_draft.qmode == DSPARK_QUANT_BF16) {
        if (total_mask_rows <= 8u) {
            dspark_bf16_unembed_batch_k_nw4_kernel<8u><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 16u) {
            dspark_bf16_unembed_batch_k_nw4_kernel<16u><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 32u) {
            dspark_bf16_unembed_batch_k_nw4_kernel<32u><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 64u) {
            dspark_bf16_unembed_batch_k_tc2d_kernel<64u><<<dim3((V + 63u) / 64u, 1u), 256, 0, stream>>>(
                st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else {
            dspark_bf16_unembed_batch_k_tc2d_kernel<128u><<<dim3((V + 63u) / 64u, (total_mask_rows + 127u) / 128u), 256, 0, stream>>>(
                st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        }
    } else if (st->U_draft.qmode == DSPARK_QUANT_FP8) {
        if (total_mask_rows <= 8u) {
            dspark_fp8_unembed_batch_k_nw4_kernel<8u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 16u) {
            dspark_fp8_unembed_batch_k_nw4_kernel<16u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 32u) {
            dspark_fp8_unembed_batch_k_nw4_kernel<32u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 64u) {
            dspark_fp8_unembed_batch_k_tc2d_kernel<64u, true><<<dim3((V + 63u) / 64u, 1u), 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else {
            dspark_fp8_unembed_batch_k_tc2d_kernel<128u, true><<<dim3((V + 63u) / 64u, (total_mask_rows + 127u) / 128u), 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        }
    } else {
        if (total_mask_rows <= 8u) {
            dspark_nvfp4_unembed_batch_k_k256_kernel<8u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 16u) {
            dspark_nvfp4_unembed_batch_k_k256_kernel<16u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 32u) {
            dspark_nvfp4_unembed_batch_k_k256_kernel<32u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 64u) {
            dspark_nvfp4_unembed_batch_k_tc2d_kernel<64u, true><<<dim3((V + 63u) / 64u, 1u), 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else {
            dspark_nvfp4_unembed_batch_k_tc2d_kernel<128u, true><<<dim3((V + 63u) / 64u, (total_mask_rows + 127u) / 128u), 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        }
    }

    /* 6. Serial num_draft-step batched Markov RNN recurrence + SM121 BF16-TC F @ l + argmax (1x F read up to B=32!) */
    auto launch_markov_bf16_chunk = [&](auto chunk_tag, uint32_t b0, uint32_t bc, uint32_t step) {
        constexpr uint32_t BC = decltype(chunk_tag)::value;
        dspark_markov_logits_argmax_bf16_batch_kernel<BC><<<kArgmaxCtas, 128, 0, stream>>>(
            st->d_argmax_vals, st->d_argmax_idxs,
            (const __nv_bfloat16*)st->F_draft.data, st->d_b_plus_d, st->d_rnn_l,
            st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows, b0, bc, step, num_draft, V);
    };

    auto launch_markov_quant_tc = [&](auto bm_tag, uint32_t b0, uint32_t bc, uint32_t step) {
        constexpr uint32_t BM = decltype(bm_tag)::value;
        if (st->F_draft.qmode == DSPARK_QUANT_FP8) {
            dspark_markov_logits_argmax_fp8_batch_tc_kernel<BM, true><<<kArgmaxCtas, 128, 0, stream>>>(
                st->d_argmax_vals, st->d_argmax_idxs,
                (const uint8_t*)st->F_draft.data, st->F_draft.scales,
                st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows, b0, bc, step, num_draft, V);
        } else {
            dspark_markov_logits_argmax_nvfp4_batch_tc_kernel<BM, true><<<kArgmaxCtas, 128, 0, stream>>>(
                st->d_argmax_vals, st->d_argmax_idxs,
                (const uint8_t*)st->F_draft.data, st->F_draft.bscales, st->F_draft.scales,
                st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows, b0, bc, step, num_draft, V);
        }
    };

    for (uint32_t step = 0u; step < num_draft; ++step) {
        const size_t s_stride = (size_t)st->max_slots * R;
        const float* d_s_in   = st->d_rnn_s + ((step & 1u) ? s_stride : 0u);
        float*       d_s_out  = st->d_rnn_s + ((step & 1u) ? 0u : s_stride);
        dspark_rnn_step_batch_kernel<<<dim3((R + 3u) / 4u, B), 128, 0, stream>>>(
            d_s_in, d_s_out, st->d_rnn_l, st->d_rnn_w_dyn, st->d_markov_w1,
            st->d_static_in, d_anchor_tokens, d_out_stride8, B, step, R, c.vocab_size);

        if (st->F_draft.qmode == DSPARK_QUANT_BF16) {
            if (B == 1u) {
                launch_markov_bf16_chunk(std::integral_constant<uint32_t, 1u>{}, 0u, 1u, step);
            } else if (B <= 4u) {
                launch_markov_bf16_chunk(std::integral_constant<uint32_t, 4u>{}, 0u, B, step);
            } else if (B <= 8u) {
                launch_markov_bf16_chunk(std::integral_constant<uint32_t, 8u>{}, 0u, B, step);
            } else if (B <= 16u) {
                launch_markov_bf16_chunk(std::integral_constant<uint32_t, 16u>{}, 0u, B, step);
            } else {
                for (uint32_t b0 = 0u; b0 < B; b0 += 16u) {
                    const uint32_t bc = std::min<uint32_t>(16u, B - b0);
                    launch_markov_bf16_chunk(std::integral_constant<uint32_t, 16u>{}, b0, bc, step);
                }
            }
        } else if (B == 1u) {
            if (st->F_draft.qmode == DSPARK_QUANT_FP8) {
                dspark_markov_logits_argmax_fp8_batch_kernel<1u, true><<<kArgmaxCtas, 128, 0, stream>>>(
                    st->d_argmax_vals, st->d_argmax_idxs,
                    (const uint8_t*)st->F_draft.data, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows, 0u, 1u, step, num_draft, V);
            } else {
                dspark_markov_logits_argmax_nvfp4_batch_kernel<1u, true><<<kArgmaxCtas, 128, 0, stream>>>(
                    st->d_argmax_vals, st->d_argmax_idxs,
                    (const uint8_t*)st->F_draft.data, st->F_draft.bscales, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows, 0u, 1u, step, num_draft, V);
            }
        } else if (B <= 8u) {
            launch_markov_quant_tc(std::integral_constant<uint32_t, 8u>{}, 0u, B, step);
        } else if (B <= 16u) {
            launch_markov_quant_tc(std::integral_constant<uint32_t, 16u>{}, 0u, B, step);
        } else if (B <= 32u) {
            launch_markov_quant_tc(std::integral_constant<uint32_t, 32u>{}, 0u, B, step);
        } else {
            for (uint32_t b0 = 0u; b0 < B; b0 += 32u) {
                const uint32_t bc = std::min<uint32_t>(32u, B - b0);
                launch_markov_quant_tc(std::integral_constant<uint32_t, 32u>{}, b0, bc, step);
            }
        }

        dspark_argmax_stage2_batch_kernel<<<B, 256, 0, stream>>>(
            d_out_stride8, st->d_params, d_slot_ids, d_anchor_tokens, d_start_positions,
            st->d_argmax_vals, st->d_argmax_idxs, B, kArgmaxCtas, step);
    }

    return cudaGetLastError() == cudaSuccess;
}

/* CUDA-Graph-friendly B=1 (K_draft in 1..7) Lossless Leviathan sampled draft pipeline.
 * Uses B_FP16 = true (FP8/NVFP4), fused Stage-1 Top-20 + warp-parallel Stage-2 Leviathan shaping,
 * writes DSparkDraftDist[0..num_draft-1] (clearing trailing k_eff=0) and feeds chosen_tok into next RNN step. */
static bool enqueue_draft_pipeline_sampled_b1(
    DSparkState* st,
    uint32_t num_draft,
    cudaStream_t stream)
{
    if (!st || num_draft == 0u || num_draft > DSPARK_NUM_DRAFT) return false;
    const DSparkConfig& c = st->cfg;
    const uint32_t H   = c.hidden_size;
    const uint32_t I   = c.intermediate_size;
    const uint32_t Hq  = c.num_attention_heads;
    const uint32_t Hkv = c.num_kv_heads;
    const uint32_t V   = c.unpadded_vocab_size;
    const uint32_t R   = c.markov_rank;

    /* 1. Prepare block input x[0..7] */
    dspark_prep_block_input_kernel<<<DSPARK_BLOCK_SIZE, 256, 0, stream>>>(
        st->d_x, st->d_params, st->d_target_embed, st->d_target_embed_norm,
        st->d_mask_embed, c.vocab_size, H, c.rms_norm_eps);

    /* 2. 3-Layer Draft Transformer (identical to greedy B=1) */
    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; ++l) {
        const DSparkLayerWeights& lw = st->layers[l];

        dspark_rmsnorm_block8_kernel<<<DSPARK_BLOCK_SIZE, 256, 0, stream>>>(
            st->d_xn, st->d_x, lw.input_norm, H, c.rms_norm_eps);

        if (!launch_linear_block(st, lw.qkv_proj, st->d_xn, st->d_qkv, nullptr, DSPARK_BLOCK_SIZE, stream))
            return false;

        const dim3 qkv_grid(DSPARK_BLOCK_SIZE, Hq + 2u * Hkv);
        dspark_qkv_split_norm_rope_block8_kernel<<<qkv_grid, 128, 0, stream>>>(
            st->d_q, st->d_k_blk, st->d_v_blk, st->d_qkv,
            lw.q_norm, lw.k_norm, st->d_params, st->rope, Hq, Hkv, c.rms_norm_eps);

        const uint32_t max_splits = lw.is_local ? kAttnSplitsLocal : kAttnSplitsFullB1;
        if (lw.kv_fp8) {
            dspark_attn_block8_splitkv_fp8_g32_kernel<<<dim3(Hkv, max_splits), 128, 0, stream>>>(
                st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
                st->d_q, lw.k_cache_fp8, lw.v_cache_fp8, lw.k_scale, lw.v_scale,
                st->d_k_blk, st->d_v_blk, st->d_params, Hq, Hkv, lw.kv_slots, max_splits);
        } else {
            dspark_attn_block8_splitkv_kernel<<<dim3(Hkv, max_splits), 128, 0, stream>>>(
                st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
                st->d_q, lw.k_cache, lw.v_cache, st->d_k_blk, st->d_v_blk,
                st->d_params, Hq, Hkv, lw.kv_slots, max_splits, lw.is_local);
        }
        dspark_attn_block8_merge_kernel<<<dim3(Hq, DSPARK_BLOCK_SIZE), 128, 0, stream>>>(
            st->d_attn_out, st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
            st->d_params, Hq, lw.kv_slots, max_splits);

        if (st->qmode == DSPARK_QUANT_BF16) {
            if (!launch_linear_block(st, lw.o_proj, st->d_attn_out, st->d_proj_tmp, nullptr, DSPARK_BLOCK_SIZE, stream))
                return false;
            dspark_res_add_rmsnorm_block8_kernel<<<DSPARK_BLOCK_SIZE, 256, 0, stream>>>(
                st->d_x, st->d_xn, st->d_proj_tmp, lw.post_attn_norm, H, c.rms_norm_eps);
        } else {
            if (!launch_linear_block(st, lw.o_proj, st->d_attn_out, st->d_x, st->d_x, DSPARK_BLOCK_SIZE, stream))
                return false;
            dspark_rmsnorm_block8_kernel<<<DSPARK_BLOCK_SIZE, 256, 0, stream>>>(
                st->d_xn, st->d_x, lw.post_attn_norm, H, c.rms_norm_eps);
        }

        if (st->qmode == DSPARK_QUANT_BF16) {
            if (!launch_linear_block(st, lw.gate_up_proj, st->d_xn, st->d_mlp_gu, nullptr, DSPARK_BLOCK_SIZE, stream))
                return false;
            dspark_swiglu_block8_kernel<<<dim3((I + 255u) / 256u, DSPARK_BLOCK_SIZE), 256, 0, stream>>>(
                st->d_mlp_mid, st->d_mlp_gu, I);
        } else if (st->qmode == DSPARK_QUANT_FP8) {
            dspark_fp8_gate_up_swiglu_tc_kw3_kernel<<<(I + 15u) / 16u, 96, 0, stream>>>(
                st->d_mlp_mid, (const uint8_t*)lw.gate_up_proj.data, lw.gate_up_proj.scales,
                st->d_xn, DSPARK_BLOCK_SIZE, I, H);
        } else {
            dspark_nvfp4_gate_up_swiglu_tc_kw3_kernel<<<(I + 15u) / 16u, 96, 0, stream>>>(
                st->d_mlp_mid, (const uint8_t*)lw.gate_up_proj.data, lw.gate_up_proj.bscales,
                lw.gate_up_proj.scales, st->d_xn, DSPARK_BLOCK_SIZE, I, H);
        }

        if (!launch_linear_block(st, lw.down_proj, st->d_mlp_mid, st->d_x, st->d_x, DSPARK_BLOCK_SIZE, stream))
            return false;
    }

    /* 3. Final RMSNorm */
    dspark_rmsnorm_block8_kernel<<<DSPARK_BLOCK_SIZE, 256, 0, stream>>>(
        st->d_h_final, st->d_x, st->d_final_norm, H, c.rms_norm_eps);
    const __nv_bfloat16* d_h_masks = st->d_h_final + H;

    /* 4. Static RNN input projection for 7 mask slots */
    dspark_rnn_static_proj_kernel<<<(3u * R + 3u) / 4u, 128, 0, stream>>>(
        st->d_static_in, st->d_rnn_w_h, st->d_rnn_w_f, st->d_rnn_bias,
        d_h_masks, st->d_f_rnn, 3u * R, H);

    /* 5. Batch base logits B_plus_d[num_draft, V] = U @ h[1..num_draft] + d ONCE */
    const bool use_b_fp16 = (st->U_draft.qmode != DSPARK_QUANT_BF16 && st->F_draft.qmode != DSPARK_QUANT_BF16);
    if (st->U_draft.qmode == DSPARK_QUANT_BF16) {
        dspark_bf16_unembed_7row_tc_kernel<<<(V + 63u) / 64u, 128, 0, stream>>>(
            st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
            st->d_folded_d, d_h_masks, st->d_v_limit, V, H, num_draft);
    } else if (st->U_draft.qmode == DSPARK_QUANT_FP8) {
        if (use_b_fp16) {
            dspark_fp8_unembed_7row_tc_kernel<true><<<(V + 63u) / 64u, 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, d_h_masks, st->d_v_limit, V, H, num_draft);
        } else {
            dspark_fp8_unembed_7row_tc_kernel<false><<<(V + 63u) / 64u, 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, d_h_masks, st->d_v_limit, V, H, num_draft);
        }
    } else {
        if (use_b_fp16) {
            dspark_nvfp4_unembed_7row_tc_kernel<true><<<(V + 127u) / 128u, 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, d_h_masks, st->d_v_limit, V, H, num_draft);
        } else {
            dspark_nvfp4_unembed_7row_tc_kernel<false><<<(V + 127u) / 128u, 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, d_h_masks, st->d_v_limit, V, H, num_draft);
        }
    }

    /* 6. Serial num_draft-step Markov RNN + Fused Stage-1 Top-20 + Warp-Parallel Stage-2 Leviathan Shaping */
    for (uint32_t step = 0u; step < num_draft; ++step) {
        const size_t s_stride = (size_t)st->max_slots * R;
        const float* d_s_in   = st->d_rnn_s + ((step & 1u) ? s_stride : 0u);
        float*       d_s_out  = st->d_rnn_s + ((step & 1u) ? 0u : s_stride);
        dspark_rnn_step_kernel<<<(R + 3u) / 4u, 128, 0, stream>>>(
            d_s_in, d_s_out, st->d_rnn_l, nullptr, nullptr,
            st->d_rnn_w_dyn, st->d_markov_w1, st->d_static_in,
            st->d_params, step, R, c.vocab_size);

        if (st->F_draft.qmode == DSPARK_QUANT_BF16) {
            dspark_markov_logits_top20_bf16_kernel<<<kTopKCtas, 128, 0, stream>>>(
                st->d_top20_vals, st->d_top20_ids,
                (const __nv_bfloat16*)st->F_draft.data, st->d_b_plus_d, st->d_rnn_l,
                st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows, step, V);
        } else if (st->F_draft.qmode == DSPARK_QUANT_FP8) {
            if (use_b_fp16) {
                dspark_markov_logits_top20_fp8_kernel<true><<<kTopKCtas, 128, 0, stream>>>(
                    st->d_top20_vals, st->d_top20_ids,
                    (const uint8_t*)st->F_draft.data, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok,
                    st->f_draft_pin_rows, step, V);
            } else {
                dspark_markov_logits_top20_fp8_kernel<false><<<kTopKCtas, 128, 0, stream>>>(
                    st->d_top20_vals, st->d_top20_ids,
                    (const uint8_t*)st->F_draft.data, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok,
                    st->f_draft_pin_rows, step, V);
            }
        } else {
            if (use_b_fp16) {
                dspark_markov_logits_top20_nvfp4_kernel<true><<<kTopKCtas, 128, 0, stream>>>(
                    st->d_top20_vals, st->d_top20_ids,
                    (const uint8_t*)st->F_draft.data, st->F_draft.bscales, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok,
                    st->f_draft_pin_rows, step, V);
            } else {
                dspark_markov_logits_top20_nvfp4_kernel<false><<<kTopKCtas, 128, 0, stream>>>(
                    st->d_top20_vals, st->d_top20_ids,
                    (const uint8_t*)st->F_draft.data, st->F_draft.bscales, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok,
                    st->f_draft_pin_rows, step, V);
            }
        }

        dspark_top20_sample_stage2_kernel<<<1, 256, 0, stream>>>(
            nullptr, st->d_params, st->d_draft_dists, st->d_sample_cfgs,
            nullptr, nullptr, nullptr,
            st->d_top20_vals, st->d_top20_ids,
            1u, kTopKCtas, step, num_draft, c.final_logit_softcap);
    }

    return cudaGetLastError() == cudaSuccess;
}

/* CUDA-Graph-friendly Batched (B=1..max_slots, K=1..7) Lossless Leviathan sampled draft pipeline.
 * Heterogeneous per-slot: greedy slots stay exact argmax (k_eff=0); stochastic slots get calibrated Top-Kd q_j. */
static bool enqueue_draft_pipeline_batch_k_sampled(
    DSparkState* st,
    uint32_t B,
    uint32_t num_draft,
    const uint32_t* d_slot_ids,
    const int32_t* d_anchor_tokens,
    const int32_t* d_start_positions,
    const DSparkDraftSampleCfg* d_sample_cfgs,
    int32_t* d_out_stride8,
    cudaStream_t stream)
{
    if (!st || B == 0u || B > st->max_slots || num_draft == 0u || num_draft > DSPARK_NUM_DRAFT ||
        !d_slot_ids || !d_anchor_tokens || !d_start_positions || !d_sample_cfgs || !d_out_stride8) {
        return false;
    }

    const DSparkConfig& c = st->cfg;
    const uint32_t H   = c.hidden_size;
    const uint32_t I   = c.intermediate_size;
    const uint32_t Hq  = c.num_attention_heads;
    const uint32_t Hkv = c.num_kv_heads;
    const uint32_t V   = c.unpadded_vocab_size;
    const uint32_t R   = c.markov_rank;
    const uint32_t T   = B * DSPARK_BLOCK_SIZE;

    /* 1. Prepare block input x[b, 0..7] */
    dspark_prep_block_input_batch_kernel<<<dim3(DSPARK_BLOCK_SIZE, B), 256, 0, stream>>>(
        st->d_x, d_anchor_tokens, st->d_target_embed, st->d_target_embed_norm,
        st->d_mask_embed, B, c.vocab_size, H, c.rms_norm_eps);

    /* 2. 3-Layer Batched Block-8 Draft Transformer (identical to greedy batched) */
    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; ++l) {
        const DSparkLayerWeights& lw = st->layers[l];

        dspark_rmsnorm_rows_kernel<<<T, 256, 0, stream>>>(
            st->d_xn, st->d_x, lw.input_norm, T, H, c.rms_norm_eps);

        if (!launch_linear_block(st, lw.qkv_proj, st->d_xn, st->d_qkv, nullptr, T, stream))
            return false;

        dspark_qkv_split_norm_rope_batch_kernel<<<dim3(DSPARK_BLOCK_SIZE, Hq + 2u * Hkv, B), 128, 0, stream>>>(
            st->d_q, st->d_k_blk, st->d_v_blk, st->d_qkv,
            lw.q_norm, lw.k_norm, d_start_positions, st->rope, B, Hq, Hkv, c.rms_norm_eps);

        const uint32_t max_splits = lw.is_local ? kAttnSplitsLocal : dspark_full_attn_splits_for_batch(B);
        if (lw.kv_fp8) {
            dspark_attn_block8_splitkv_batch_fp8_g32_kernel<<<dim3(Hkv, max_splits, B), 128, 0, stream>>>(
                st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
                st->d_q, lw.k_cache_fp8, lw.v_cache_fp8, lw.k_scale, lw.v_scale,
                st->d_k_blk, st->d_v_blk,
                d_slot_ids, d_start_positions, B, Hq, Hkv, lw.kv_slots, max_splits);
        } else {
            dspark_attn_block8_splitkv_batch_kernel<<<dim3(Hkv, max_splits, B), 128, 0, stream>>>(
                st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
                st->d_q, lw.k_cache, lw.v_cache, st->d_k_blk, st->d_v_blk,
                d_slot_ids, d_start_positions, B, Hq, Hkv, lw.kv_slots, max_splits, lw.is_local);
        }
        dspark_attn_block8_merge_batch_kernel<<<dim3(Hq, DSPARK_BLOCK_SIZE, B), 128, 0, stream>>>(
            st->d_attn_out, st->d_attn_split_m, st->d_attn_split_l, st->d_attn_split_o,
            d_start_positions, B, Hq, lw.kv_slots, max_splits);

        if (st->qmode == DSPARK_QUANT_BF16) {
            if (!launch_linear_block(st, lw.o_proj, st->d_attn_out, st->d_proj_tmp, nullptr, T, stream))
                return false;
            dspark_res_add_rmsnorm_rows_kernel<<<T, 256, 0, stream>>>(
                st->d_x, st->d_xn, st->d_proj_tmp, lw.post_attn_norm, T, H, c.rms_norm_eps);
        } else {
            if (!launch_linear_block(st, lw.o_proj, st->d_attn_out, st->d_x, st->d_x, T, stream))
                return false;
            dspark_rmsnorm_rows_kernel<<<T, 256, 0, stream>>>(
                st->d_xn, st->d_x, lw.post_attn_norm, T, H, c.rms_norm_eps);
        }

        if (B == 1u && st->qmode == DSPARK_QUANT_FP8) {
            dspark_fp8_gate_up_swiglu_tc_kw3_kernel<<<(I + 15u) / 16u, 96, 0, stream>>>(
                st->d_mlp_mid, (const uint8_t*)lw.gate_up_proj.data, lw.gate_up_proj.scales,
                st->d_xn, DSPARK_BLOCK_SIZE, I, H);
        } else if (B == 1u && st->qmode == DSPARK_QUANT_NVFP4) {
            dspark_nvfp4_gate_up_swiglu_tc_kw3_kernel<<<(I + 15u) / 16u, 96, 0, stream>>>(
                st->d_mlp_mid, (const uint8_t*)lw.gate_up_proj.data, lw.gate_up_proj.bscales,
                lw.gate_up_proj.scales, st->d_xn, DSPARK_BLOCK_SIZE, I, H);
        } else if (st->qmode == DSPARK_QUANT_NVFP4 && T > 64u) {
            dspark_nvfp4_gate_up_swiglu_batch_tc2d_kernel<128u><<<dim3((I + 31u) / 32u, (T + 127u) / 128u), 256, 0, stream>>>(
                st->d_mlp_mid, (const uint8_t*)lw.gate_up_proj.data, lw.gate_up_proj.bscales,
                lw.gate_up_proj.scales, st->d_xn, T, I, H);
        } else {
            if (!launch_linear_block(st, lw.gate_up_proj, st->d_xn, st->d_mlp_gu, nullptr, T, stream))
                return false;
            dspark_swiglu_rows_kernel<<<dim3((I + 255u) / 256u, T), 256, 0, stream>>>(
                st->d_mlp_mid, st->d_mlp_gu, T, I);
        }

        if (!launch_linear_block(st, lw.down_proj, st->d_mlp_mid, st->d_x, st->d_x, T, stream))
            return false;
    }

    /* 3. Final RMSNorm */
    dspark_rmsnorm_rows_kernel<<<T, 256, 0, stream>>>(
        st->d_h_final, st->d_x, st->d_final_norm, T, H, c.rms_norm_eps);

    /* 4. Batched static RNN input projection */
    const dim3 rnn_stat_grid((3u * R + 3u) / 4u, B);
    if (num_draft == 1u) {
        dspark_rnn_static_proj_batch_kernel<1u><<<rnn_stat_grid, 128, 0, stream>>>(
            st->d_static_in, st->d_rnn_w_h, st->d_rnn_w_f, st->d_rnn_bias,
            st->d_h_final, st->d_f_rnn, d_slot_ids, B, 3u * R, H);
    } else if (num_draft == 2u) {
        dspark_rnn_static_proj_batch_kernel<2u><<<rnn_stat_grid, 128, 0, stream>>>(
            st->d_static_in, st->d_rnn_w_h, st->d_rnn_w_f, st->d_rnn_bias,
            st->d_h_final, st->d_f_rnn, d_slot_ids, B, 3u * R, H);
    } else if (num_draft == 3u) {
        dspark_rnn_static_proj_batch_kernel<3u><<<rnn_stat_grid, 128, 0, stream>>>(
            st->d_static_in, st->d_rnn_w_h, st->d_rnn_w_f, st->d_rnn_bias,
            st->d_h_final, st->d_f_rnn, d_slot_ids, B, 3u * R, H);
    } else {
        dspark_rnn_static_proj_batch_kernel<DSPARK_NUM_DRAFT><<<rnn_stat_grid, 128, 0, stream>>>(
            st->d_static_in, st->d_rnn_w_h, st->d_rnn_w_f, st->d_rnn_bias,
            st->d_h_final, st->d_f_rnn, d_slot_ids, B, 3u * R, H);
    }

    /* 5. Variable-K batched base logits B_plus_d[B, num_draft, V] = U @ h_masks + d */
    const uint32_t total_mask_rows = B * num_draft;
    if (st->U_draft.qmode == DSPARK_QUANT_BF16) {
        if (total_mask_rows <= 8u) {
            dspark_bf16_unembed_batch_k_nw4_kernel<8u><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 16u) {
            dspark_bf16_unembed_batch_k_nw4_kernel<16u><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 32u) {
            dspark_bf16_unembed_batch_k_nw4_kernel<32u><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 64u) {
            dspark_bf16_unembed_batch_k_tc2d_kernel<64u><<<dim3((V + 63u) / 64u, 1u), 256, 0, stream>>>(
                st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else {
            dspark_bf16_unembed_batch_k_tc2d_kernel<128u><<<dim3((V + 63u) / 64u, (total_mask_rows + 127u) / 128u), 256, 0, stream>>>(
                st->d_b_plus_d, (const __nv_bfloat16*)st->U_draft.data,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        }
    } else if (st->U_draft.qmode == DSPARK_QUANT_FP8) {
        if (total_mask_rows <= 8u) {
            dspark_fp8_unembed_batch_k_nw4_kernel<8u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 16u) {
            dspark_fp8_unembed_batch_k_nw4_kernel<16u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 32u) {
            dspark_fp8_unembed_batch_k_nw4_kernel<32u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 64u) {
            dspark_fp8_unembed_batch_k_tc2d_kernel<64u, true><<<dim3((V + 63u) / 64u, 1u), 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else {
            dspark_fp8_unembed_batch_k_tc2d_kernel<128u, true><<<dim3((V + 63u) / 64u, (total_mask_rows + 127u) / 128u), 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.scales,
                st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        }
    } else {
        if (total_mask_rows <= 8u) {
            dspark_nvfp4_unembed_batch_k_k256_kernel<8u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 16u) {
            dspark_nvfp4_unembed_batch_k_k256_kernel<16u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 32u) {
            dspark_nvfp4_unembed_batch_k_k256_kernel<32u, true><<<dim3((V + 63u) / 64u, 1u), 128, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else if (total_mask_rows <= 64u) {
            dspark_nvfp4_unembed_batch_k_tc2d_kernel<64u, true><<<dim3((V + 63u) / 64u, 1u), 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        } else {
            dspark_nvfp4_unembed_batch_k_tc2d_kernel<128u, true><<<dim3((V + 63u) / 64u, (total_mask_rows + 127u) / 128u), 256, 0, stream>>>(
                st->d_b_plus_d, (const uint8_t*)st->U_draft.data, st->U_draft.bscales,
                st->U_draft.scales, st->d_folded_d, st->d_h_final, st->d_v_limit, B, num_draft, V, H);
        }
    }

    /* 6. Serial num_draft-step batched Markov RNN + Fused Top-20 Stage-1 + Warp-Parallel Leviathan Stage-2 */
    const uint32_t n_ctas_top = (B == 1u) ? kTopKCtas : kTopKCtasBatch;
    auto launch_top20_bf16_chunk = [&](auto chunk_tag, uint32_t b0, uint32_t bc, uint32_t step) {
        constexpr uint32_t BC = decltype(chunk_tag)::value;
        dspark_markov_logits_top20_bf16_batch_kernel<BC><<<n_ctas_top, 128, 0, stream>>>(
            st->d_top20_vals, st->d_top20_ids,
            (const __nv_bfloat16*)st->F_draft.data, st->d_b_plus_d, st->d_rnn_l,
            st->d_v_limit, st->d_rank_to_tok, st->f_draft_pin_rows, b0, bc, step, num_draft, V);
    };

    auto launch_top20_quant_tc = [&](auto bm_tag, uint32_t b0, uint32_t bc, uint32_t step) {
        constexpr uint32_t BM = decltype(bm_tag)::value;
        if (st->F_draft.qmode == DSPARK_QUANT_FP8) {
            dspark_markov_logits_top20_fp8_batch_tc_kernel<BM, true><<<n_ctas_top, 128, 0, stream>>>(
                st->d_top20_vals, st->d_top20_ids,
                (const uint8_t*)st->F_draft.data, st->F_draft.scales,
                st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok,
                st->f_draft_pin_rows, b0, bc, step, num_draft, V);
        } else {
            dspark_markov_logits_top20_nvfp4_batch_tc_kernel<BM, true><<<n_ctas_top, 128, 0, stream>>>(
                st->d_top20_vals, st->d_top20_ids,
                (const uint8_t*)st->F_draft.data, st->F_draft.bscales, st->F_draft.scales,
                st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok,
                st->f_draft_pin_rows, b0, bc, step, num_draft, V);
        }
    };

    for (uint32_t step = 0u; step < num_draft; ++step) {
        const size_t s_stride = (size_t)st->max_slots * R;
        const float* d_s_in   = st->d_rnn_s + ((step & 1u) ? s_stride : 0u);
        float*       d_s_out  = st->d_rnn_s + ((step & 1u) ? 0u : s_stride);
        dspark_rnn_step_batch_kernel<<<dim3((R + 3u) / 4u, B), 128, 0, stream>>>(
            d_s_in, d_s_out, st->d_rnn_l, st->d_rnn_w_dyn, st->d_markov_w1,
            st->d_static_in, d_anchor_tokens, d_out_stride8, B, step, R, c.vocab_size);

        if (st->F_draft.qmode == DSPARK_QUANT_BF16) {
            if (B == 1u) {
                launch_top20_bf16_chunk(std::integral_constant<uint32_t, 1u>{}, 0u, 1u, step);
            } else if (B <= 4u) {
                launch_top20_bf16_chunk(std::integral_constant<uint32_t, 4u>{}, 0u, B, step);
            } else if (B <= 8u) {
                launch_top20_bf16_chunk(std::integral_constant<uint32_t, 8u>{}, 0u, B, step);
            } else {
                for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
                    const uint32_t bc = std::min<uint32_t>(8u, B - b0);
                    launch_top20_bf16_chunk(std::integral_constant<uint32_t, 8u>{}, b0, bc, step);
                }
            }
        } else if (B == 1u) {
            if (st->F_draft.qmode == DSPARK_QUANT_FP8) {
                dspark_markov_logits_top20_fp8_kernel<true><<<n_ctas_top, 128, 0, stream>>>(
                    st->d_top20_vals, st->d_top20_ids,
                    (const uint8_t*)st->F_draft.data, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok,
                    st->f_draft_pin_rows, step, V);
            } else {
                dspark_markov_logits_top20_nvfp4_kernel<true><<<n_ctas_top, 128, 0, stream>>>(
                    st->d_top20_vals, st->d_top20_ids,
                    (const uint8_t*)st->F_draft.data, st->F_draft.bscales, st->F_draft.scales,
                    st->d_b_plus_d, st->d_rnn_l, st->d_v_limit, st->d_rank_to_tok,
                    st->f_draft_pin_rows, step, V);
            }
        } else if (B <= 8u) {
            launch_top20_quant_tc(std::integral_constant<uint32_t, 8u>{}, 0u, B, step);
        } else if (B <= 16u) {
            launch_top20_quant_tc(std::integral_constant<uint32_t, 16u>{}, 0u, B, step);
        } else if (B <= 32u) {
            launch_top20_quant_tc(std::integral_constant<uint32_t, 32u>{}, 0u, B, step);
        } else {
            for (uint32_t b0 = 0u; b0 < B; b0 += 32u) {
                const uint32_t bc = std::min<uint32_t>(32u, B - b0);
                launch_top20_quant_tc(std::integral_constant<uint32_t, 32u>{}, b0, bc, step);
            }
        }

        dspark_top20_sample_stage2_kernel<<<B, 256, 0, stream>>>(
            d_out_stride8, st->d_params, st->d_draft_dists, d_sample_cfgs,
            d_slot_ids, d_anchor_tokens, d_start_positions,
            st->d_top20_vals, st->d_top20_ids,
            B, n_ctas_top, step, num_draft, c.final_logit_softcap);
    }

    return cudaGetLastError() == cudaSuccess;
}

DSparkState* dspark_load(
    const char* model_dir,
    DSparkQuantMode quant_mode,
    bool use_cuda_graph,
    uint32_t max_ctx,
    const __nv_bfloat16* d_target_embed,
    const __nv_bfloat16* d_target_embed_norm,
    const __nv_bfloat16* d_target_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes)
{
    return dspark_load_batched_ex(
        model_dir, quant_mode, use_cuda_graph, max_ctx, 1u,
        d_target_embed, d_target_embed_norm, d_target_unembed,
        cublas, stream, out_gpu_bytes, false);
}

DSparkState* dspark_load_ex(
    const char* model_dir,
    DSparkQuantMode quant_mode,
    bool use_cuda_graph,
    uint32_t max_ctx,
    const __nv_bfloat16* d_target_embed,
    const __nv_bfloat16* d_target_embed_norm,
    const __nv_bfloat16* d_target_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes,
    bool kv_fp8)
{
    return dspark_load_batched_ex(
        model_dir, quant_mode, use_cuda_graph, max_ctx, 1u,
        d_target_embed, d_target_embed_norm, d_target_unembed,
        cublas, stream, out_gpu_bytes, kv_fp8);
}

DSparkState* dspark_load_batched(
    const char* model_dir,
    DSparkQuantMode quant_mode,
    bool use_cuda_graph,
    uint32_t max_ctx,
    uint32_t max_slots,
    const __nv_bfloat16* d_target_embed,
    const __nv_bfloat16* d_target_embed_norm,
    const __nv_bfloat16* d_target_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes)
{
    return dspark_load_batched_ex(
        model_dir, quant_mode, use_cuda_graph, max_ctx, max_slots,
        d_target_embed, d_target_embed_norm, d_target_unembed,
        cublas, stream, out_gpu_bytes, false);
}

DSparkState* dspark_load_batched_ex(
    const char* model_dir,
    DSparkQuantMode quant_mode,
    bool use_cuda_graph,
    uint32_t max_ctx,
    uint32_t max_slots,
    const __nv_bfloat16* d_target_embed,
    const __nv_bfloat16* d_target_embed_norm,
    const __nv_bfloat16* d_target_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes,
    bool kv_fp8)
{
    if (!model_dir || !d_target_embed || !d_target_embed_norm || !d_target_unembed || !cublas) {
        fprintf(stderr, "[dspark] invalid null arguments to dspark_load_batched_ex\n");
        return nullptr;
    }

    DSparkState* st = new DSparkState();
    st->qmode = quant_mode;
    st->use_cuda_graph = use_cuda_graph;
    st->kv_fp8 = kv_fp8;
    st->max_ctx = std::max<uint32_t>(max_ctx, 1024u);
    st->max_slots = std::max<uint32_t>(max_slots, 1u);
    st->vmm_slot_mapped_pos = std::make_unique<std::atomic<uint32_t>[]>(st->max_slots);
    for (uint32_t s = 0u; s < st->max_slots; ++s) {
        st->vmm_slot_mapped_pos[s].store(0u, std::memory_order_relaxed);
    }
    st->cublas = cublas;
    st->d_target_embed = d_target_embed;
    st->d_target_embed_norm = d_target_embed_norm;
    st->d_target_unembed = d_target_unembed;

    const std::string dir(model_dir);
    if (!parse_dspark_config(dir + "/config.json", st->cfg)) {
        fprintf(stderr, "[dspark] failed to parse %s/config.json\n", model_dir);
        dspark_free(st);
        return nullptr;
    }

    const DSparkConfig& c = st->cfg;
    if (c.hidden_size != 2304u || c.num_layers != DSPARK_NUM_LAYERS ||
        c.block_size != DSPARK_BLOCK_SIZE || c.markov_rank != 256u || c.head_dim != 128u) {
        fprintf(stderr, "[dspark] unsupported DSpark shape: H=%u L=%u B=%u R=%u D=%u\n",
                c.hidden_size, c.num_layers, c.block_size, c.markov_rank, c.head_dim);
        dspark_free(st);
        return nullptr;
    }

    SafeTensorFile sf;
    if (!sf.open_file(dir + "/mtp.safetensors")) {
        fprintf(stderr, "[dspark] failed to open %s/mtp.safetensors\n", model_dir);
        dspark_free(st);
        return nullptr;
    }

    /* 1. Compute DFlare softmax alpha [4, 4] from fuse_weight */
    {
        std::vector<uint8_t> raw;
        if (!sf.read_tensor_host("fuse_weight", raw) || raw.size() != 16u * 2u) {
            fprintf(stderr, "[dspark] missing/invalid fuse_weight\n");
            dspark_free(st);
            return nullptr;
        }
        const uint16_t* u16 = (const uint16_t*)raw.data();
        for (uint32_t i = 0; i < 4u; ++i) {
            float row[4];
            float mx = -FLT_MAX;
            for (uint32_t j = 0; j < 4u; ++j) {
                uint32_t bits = ((uint32_t)u16[i * 4u + j]) << 16;
                float v = 0.0f;
                memcpy(&v, &bits, sizeof(float));
                row[j] = v;
                mx = std::max(mx, v);
            }
            float sum = 0.0f;
            for (uint32_t j = 0; j < 4u; ++j) {
                row[j] = expf(row[j] - mx);
                sum += row[j];
            }
            for (uint32_t j = 0; j < 4u; ++j) st->alpha.a[i][j] = row[j] / sum;
        }
    }
    st->rope = make_rope_freqs(c.head_dim, c.rope_theta);

    const uint32_t H      = c.hidden_size;
    const uint32_t I      = c.intermediate_size;
    const uint32_t q_dim  = c.q_dim();
    const uint32_t kv_dim = c.kv_dim();
    const uint32_t V      = c.unpadded_vocab_size;
    const uint32_t R      = c.markov_rank;
    const uint32_t S      = st->max_slots;
    const uint32_t ctx_rows = std::max<uint32_t>(kCtxChunkRows, S * DSPARK_MAX_COMMIT_STRIDE);
    st->ctx_rows = ctx_rows;

    /* 2. Global draft norms & mask_embed */
    if (!alloc_and_upload_bf16(sf, "mask_embed",  &st->d_mask_embed, H, st->gpu_bytes, stream) ||
        !alloc_and_upload_bf16(sf, "norm.weight", &st->d_final_norm, H, st->gpu_bytes, stream)) {
        dspark_free(st);
        return nullptr;
    }

    /* 3. Load 3 draft transformer layers + allocate per-slot context KV caches */
    for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; ++l) {
        DSparkLayerWeights& lw = st->layers[l];
        const std::string pfx = "layers." + std::to_string(l) + ".";
        if (!alloc_and_upload_bf16(sf, pfx + "dflare_norm.weight",           &lw.dflare_norm,    H,          st->gpu_bytes, stream) ||
            !alloc_and_upload_bf16(sf, pfx + "input_layernorm.weight",       &lw.input_norm,     H,          st->gpu_bytes, stream) ||
            !alloc_and_upload_bf16(sf, pfx + "post_attention_layernorm.weight", &lw.post_attn_norm, H,       st->gpu_bytes, stream) ||
            !alloc_and_upload_bf16(sf, pfx + "self_attn.q_norm.weight",      &lw.q_norm,         c.head_dim, st->gpu_bytes, stream) ||
            !alloc_and_upload_bf16(sf, pfx + "self_attn.k_norm.weight",      &lw.k_norm,         c.head_dim, st->gpu_bytes, stream) ||
            !alloc_and_upload_bf16(sf, pfx + "self_attn.k_norm_ctx.weight",  &lw.k_norm_ctx,     c.head_dim, st->gpu_bytes, stream)) {
            dspark_free(st);
            return nullptr;
        }

        if (!load_concat_linear(sf, {pfx + "self_attn.q_proj.weight", pfx + "self_attn.k_proj.weight", pfx + "self_attn.v_proj.weight"},
                                {q_dim, kv_dim, kv_dim}, H, quant_mode, lw.qkv_proj, st->gpu_bytes, stream) ||
            !load_concat_linear(sf, {pfx + "self_attn.k_proj_ctx.weight", pfx + "self_attn.v_proj_ctx.weight"},
                                {kv_dim, kv_dim}, H, quant_mode, lw.kv_ctx_proj, st->gpu_bytes, stream) ||
            !load_concat_linear(sf, {pfx + "self_attn.o_proj.weight"},
                                {H}, q_dim, quant_mode, lw.o_proj, st->gpu_bytes, stream) ||
            !load_concat_linear(sf, {pfx + "mlp.gate_proj.weight", pfx + "mlp.up_proj.weight"},
                                {I, I}, H, quant_mode, lw.gate_up_proj, st->gpu_bytes, stream) ||
            !load_concat_linear(sf, {pfx + "mlp.down_proj.weight"},
                                {H}, I, quant_mode, lw.down_proj, st->gpu_bytes, stream)) {
            dspark_free(st);
            return nullptr;
        }

        lw.is_local = (c.is_local_layer[l] != 0u);
        lw.kv_fp8   = (!lw.is_local && kv_fp8);
        lw.kv_slots = lw.is_local ? c.sliding_window_size : st->max_ctx;
        if (!lw.is_local) {
            /* Full-context Layer-1 KV: back with zero-lcuda CUDA VMM demand-paged slabs
             * (fixed virtual address for CUDA Graphs; physical 2/4 MiB chunks mapped on demand). */
            int dev = 0;
            (void)cudaGetDevice(&dev);
            auto reserve_l1_slab = [&](sparkles::VmmSlab& slab, size_t bytes) -> bool {
                if (bytes == 0u) return true;
                const size_t chunk_b = dspark_vmm_chunk_for_bytes(bytes);
                if (!slab.reserve(bytes, chunk_b, 0u, dev)) {
                    fprintf(stderr, "[dspark] VmmSlab::reserve(%zu bytes) failed\n", bytes);
                    return false;
                }
                st->gpu_bytes += (uint64_t)slab.mapped();
                if (slab.using_vmm()) {
                    st->vmm_active = true;
                    st->vmm_reserved_bytes += (uint64_t)slab.reserved();
                }
                return true;
            };
            if (lw.kv_fp8) {
                const size_t kv_fp8_bytes   = (size_t)S * (size_t)lw.kv_slots * (size_t)kv_dim;
                const size_t kv_scale_bytes = (size_t)S * (size_t)lw.kv_slots * (size_t)c.num_kv_heads * 4u * sizeof(__half);
                if (!reserve_l1_slab(lw.k_vmm,  kv_fp8_bytes)   ||
                    !reserve_l1_slab(lw.v_vmm,  kv_fp8_bytes)   ||
                    !reserve_l1_slab(lw.ks_vmm, kv_scale_bytes) ||
                    !reserve_l1_slab(lw.vs_vmm, kv_scale_bytes)) {
                    dspark_free(st);
                    return nullptr;
                }
                lw.k_cache_fp8 = reinterpret_cast<uint8_t*>(lw.k_vmm.data());
                lw.v_cache_fp8 = reinterpret_cast<uint8_t*>(lw.v_vmm.data());
                lw.k_scale     = reinterpret_cast<__half*>(lw.ks_vmm.data());
                lw.v_scale     = reinterpret_cast<__half*>(lw.vs_vmm.data());
            } else {
                const size_t kv_bytes = (size_t)S * (size_t)lw.kv_slots * (size_t)kv_dim * sizeof(__nv_bfloat16);
                if (!reserve_l1_slab(lw.k_vmm, kv_bytes) ||
                    !reserve_l1_slab(lw.v_vmm, kv_bytes)) {
                    dspark_free(st);
                    return nullptr;
                }
                lw.k_cache = reinterpret_cast<__nv_bfloat16*>(lw.k_vmm.data());
                lw.v_cache = reinterpret_cast<__nv_bfloat16*>(lw.v_vmm.data());
            }
        } else {
            const size_t kv_bytes = (size_t)S * (size_t)lw.kv_slots * (size_t)kv_dim * sizeof(__nv_bfloat16);
            if (cudaMalloc(&lw.k_cache, kv_bytes) != cudaSuccess ||
                cudaMalloc(&lw.v_cache, kv_bytes) != cudaSuccess) {
                dspark_free(st);
                return nullptr;
            }
            cudaMemsetAsync(lw.k_cache, 0, kv_bytes, stream);
            cudaMemsetAsync(lw.v_cache, 0, kv_bytes, stream);
            st->gpu_bytes += 2ull * (uint64_t)kv_bytes;
        }
    }

    /* 4. Load Markov Head weights & split rnn_proj [768, 5120] -> W_dyn[768, 512], W_h[768, 2304], W_f[768, 2304] */
    if (!alloc_and_upload_bf16(sf, "markov_head.dflare_norm.weight", &st->d_markov_dflare_norm, H, st->gpu_bytes, stream) ||
        !alloc_and_upload_bf16(sf, "markov_head.markov_w1.weight",   &st->d_markov_w1, (uint64_t)c.vocab_size * R, st->gpu_bytes, stream) ||
        !alloc_and_upload_bf16(sf, "markov_head.rnn_proj.bias",      &st->d_rnn_bias, 3u * R, st->gpu_bytes, stream)) {
        dspark_free(st);
        return nullptr;
    }

    {
        std::vector<uint8_t> raw;
        const uint32_t rnn_rows = 3u * R;
        const uint32_t rnn_cols = 2u * R + 2u * H; /* 5120 */
        if (!sf.read_tensor_host("markov_head.rnn_proj.weight", raw) ||
            raw.size() != (size_t)rnn_rows * rnn_cols * 2u) {
            fprintf(stderr, "[dspark] missing/invalid markov_head.rnn_proj.weight\n");
            dspark_free(st);
            return nullptr;
        }
        const uint16_t* src = (const uint16_t*)raw.data();
        std::vector<uint16_t> h_dyn((size_t)rnn_rows * (2u * R));
        std::vector<uint16_t> h_wh((size_t)rnn_rows * H);
        std::vector<uint16_t> h_wf((size_t)rnn_rows * H);
        for (uint32_t r = 0; r < rnn_rows; ++r) {
            const uint16_t* row = src + (size_t)r * rnn_cols;
            memcpy(h_dyn.data() + (size_t)r * (2u * R), row,              (size_t)(2u * R) * 2u);
            memcpy(h_wh.data()  + (size_t)r * H,        row + 2u * R,     (size_t)H * 2u);
            memcpy(h_wf.data()  + (size_t)r * H,        row + 2u * R + H, (size_t)H * 2u);
        }
        const size_t b_dyn = h_dyn.size() * 2u;
        const size_t b_wh  = h_wh.size() * 2u;
        const size_t b_wf  = h_wf.size() * 2u;
        if (cudaMalloc(&st->d_rnn_w_dyn, b_dyn) != cudaSuccess ||
            cudaMalloc(&st->d_rnn_w_h,   b_wh)  != cudaSuccess ||
            cudaMalloc(&st->d_rnn_w_f,   b_wf)  != cudaSuccess) {
            dspark_free(st);
            return nullptr;
        }
        cudaMemcpyAsync(st->d_rnn_w_dyn, h_dyn.data(), b_dyn, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(st->d_rnn_w_h,   h_wh.data(),  b_wh,  cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(st->d_rnn_w_f,   h_wf.data(),  b_wf,  cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        st->gpu_bytes += b_dyn + b_wh + b_wf;
    }

    /* 4b. Build deterministic load-time vocabulary permutation from <model_dir>/tokenizer.json
     *     (gracefully falls back to identity if tokenizer.json is absent or malformed). */
    build_dspark_vocab_permutation(
        dir + "/tokenizer.json", V, c.vocab_size,
        st->h_rank_to_tok, st->h_tok_to_rank,
        st->ascii_vocab_limit, st->has_vocab_perm);
    {
        const size_t perm_bytes = (size_t)V * sizeof(int32_t);
        if (cudaMalloc(&st->d_rank_to_tok, perm_bytes) != cudaSuccess ||
            cudaMemcpyAsync(st->d_rank_to_tok, st->h_rank_to_tok.data(), perm_bytes,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            fprintf(stderr, "[dspark] failed to upload d_rank_to_tok\n");
            dspark_free(st);
            return nullptr;
        }
        cudaStreamSynchronize(stream);
        st->gpu_bytes += perm_bytes;

        const uint32_t l2_cap = (quant_mode == DSPARK_QUANT_NVFP4) ? kFdraftPinRowsNvfp4
                              : (quant_mode == DSPARK_QUANT_FP8)   ? kFdraftPinRowsFp8
                                                                   : kFdraftPinRowsBf16;
        st->f_draft_pin_rows = std::min<uint32_t>(st->ascii_vocab_limit, l2_cap);
    }
    const int32_t* perm_ptr = st->has_vocab_perm ? st->d_rank_to_tok : nullptr;

    /* 5. Load-time exact FP32 folding: F = U @ hidden_out.weight, d = U @ hidden_out.bias (permuted to rank order) */
    {
        __nv_bfloat16* d_ho_w = nullptr;
        __nv_bfloat16* d_ho_b = nullptr;
        uint64_t tmp_bytes = 0;
        if (!alloc_and_upload_bf16(sf, "markov_head.hidden_out.weight", &d_ho_w, (uint64_t)H * R, tmp_bytes, stream) ||
            !alloc_and_upload_bf16(sf, "markov_head.hidden_out.bias",   &d_ho_b, H, tmp_bytes, stream)) {
            if (d_ho_w) cudaFree(d_ho_w);
            if (d_ho_b) cudaFree(d_ho_b);
            dspark_free(st);
            return nullptr;
        }
        const bool ok_fold = fold_unembed_fp32(
            d_target_unembed, d_ho_w, d_ho_b, V, H, R, quant_mode,
            st->F_draft, &st->d_folded_d, st->gpu_bytes, cublas, stream, perm_ptr);
        cudaFree(d_ho_w);
        cudaFree(d_ho_b);
        if (!ok_fold) {
            fprintf(stderr, "[dspark] FP32 unembed folding failed\n");
            dspark_free(st);
            return nullptr;
        }
    }
    /* Evict mtp.safetensors from Linux page cache immediately after all weights are uploaded. */
    sf.close_file();

    /* 6. Prepare U_draft in rank order (borrow target_unembed only on identity fallback in BF16;
     *    permute/quantize on load otherwise) */
    if (!quantize_bf16_matrix_to_linear(d_target_unembed, V, H, quant_mode, true,
                                        st->U_draft, st->gpu_bytes, stream, perm_ptr)) {
        fprintf(stderr, "[dspark] failed to prepare U_draft\n");
        dspark_free(st);
        return nullptr;
    }

    /* 7. Allocate fixed-address params & scratch buffers (scaled by max_slots) */
    auto alloc_dev = [&](auto** ptr, size_t bytes) -> bool {
        if (cudaMalloc((void**)ptr, bytes) != cudaSuccess) return false;
        st->gpu_bytes += bytes;
        return true;
    };

    const size_t max_blk_rows   = std::max<size_t>((size_t)DSPARK_CHAINED_BLOCK_SIZE, (size_t)S * DSPARK_BLOCK_SIZE);
    const size_t attn_split_cap = std::max<size_t>(
        (size_t)kAttnSplitsMax * DSPARK_CHAINED_BLOCK_SIZE,
        (size_t)S * kAttnSplitsLocal * DSPARK_BLOCK_SIZE);
    const size_t mask_rows_cap  = std::max<size_t>(8u, (size_t)S * DSPARK_NUM_DRAFT);
    if (!alloc_dev(&st->d_params,       (size_t)S * sizeof(DSparkDeviceParams)) ||
        cudaMallocHost((void**)&st->h_params_pin, sizeof(DSparkDeviceParams)) != cudaSuccess ||
        !alloc_dev(&st->d_f_rnn,        (size_t)S * H * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_v_limit,      sizeof(uint32_t)) ||
        !alloc_dev(&st->d_chained16_out,(size_t)DSPARK_CHAINED_BLOCK_SIZE * sizeof(int32_t)) ||
        !alloc_dev(&st->d_x,            max_blk_rows * H * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_xn,           max_blk_rows * H * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_qkv,          max_blk_rows * (q_dim + 2u * kv_dim) * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_q,            max_blk_rows * q_dim * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_k_blk,        max_blk_rows * kv_dim * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_v_blk,        max_blk_rows * kv_dim * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_attn_out,     max_blk_rows * q_dim * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_proj_tmp,     max_blk_rows * H * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_mlp_gu,       max_blk_rows * 2u * I * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_mlp_mid,      max_blk_rows * I * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_h_final,      max_blk_rows * H * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_ctx_c[0],     (size_t)ctx_rows * H * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_ctx_c[1],     (size_t)ctx_rows * H * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_ctx_c[2],     (size_t)ctx_rows * H * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_ctx_kv_tmp,   (size_t)ctx_rows * 2u * kv_dim * sizeof(__nv_bfloat16)) ||
        !alloc_dev(&st->d_attn_split_m, attn_split_cap * c.num_attention_heads * sizeof(float)) ||
        !alloc_dev(&st->d_attn_split_l, attn_split_cap * c.num_attention_heads * sizeof(float)) ||
        !alloc_dev(&st->d_attn_split_o, attn_split_cap * q_dim * sizeof(float)) ||
        !alloc_dev(&st->d_static_in,    mask_rows_cap * 3u * R * sizeof(float)) ||
        !alloc_dev(&st->d_rnn_s,        (size_t)2u * S * R * sizeof(float)) ||
        !alloc_dev(&st->d_rnn_l,        (size_t)S * R * sizeof(float)) ||
        !alloc_dev(&st->d_b_plus_d,     mask_rows_cap * V * sizeof(float)) ||
        !alloc_dev(&st->d_argmax_vals,  (size_t)S * kArgmaxCtas * sizeof(float)) ||
        !alloc_dev(&st->d_argmax_idxs,  (size_t)S * kArgmaxCtas * sizeof(int32_t)) ||
        !alloc_dev(&st->d_argmax_done,  sizeof(uint32_t)) ||
        !alloc_dev(&st->d_batch_slots,  (size_t)S * sizeof(uint32_t)) ||
        !alloc_dev(&st->d_batch_lens,   (size_t)S * sizeof(uint32_t)) ||
        !alloc_dev(&st->d_batch_anchor, (size_t)S * sizeof(int32_t)) ||
        !alloc_dev(&st->d_batch_pos,    (size_t)S * sizeof(int32_t)) ||
        !alloc_dev(&st->d_top20_vals,   (size_t)S * kTopKCtas * DSPARK_LEVIATHAN_MAX_K * sizeof(float)) ||
        !alloc_dev(&st->d_top20_ids,    (size_t)S * kTopKCtas * DSPARK_LEVIATHAN_MAX_K * sizeof(int32_t)) ||
        !alloc_dev(&st->d_draft_dists,  (size_t)S * DSPARK_MAX_DRAFT * sizeof(DSparkDraftDist)) ||
        !alloc_dev(&st->d_sample_cfgs,  (size_t)S * sizeof(DSparkDraftSampleCfg))) {
        dspark_free(st);
        return nullptr;
    }

    if (st->U_draft.qmode == DSPARK_QUANT_BF16 && S > 1u) {
        if (!alloc_dev(&st->d_h_masks_tmp, (size_t)S * DSPARK_NUM_DRAFT * H * sizeof(__nv_bfloat16))) {
            dspark_free(st);
            return nullptr;
        }
    }

    st->v_limit_host = V;
    memset(st->h_params_pin, 0, sizeof(DSparkDeviceParams));
    cudaMemsetAsync(st->d_params,   0, (size_t)S * sizeof(DSparkDeviceParams), stream);
    dspark_set_vocab_limit_kernel<<<1, 32, 0, stream>>>(st->d_v_limit, V);
    cudaMemsetAsync(st->d_argmax_done, 0, sizeof(uint32_t), stream);
    cudaMemsetAsync(st->d_f_rnn,    0, (size_t)S * H * sizeof(__nv_bfloat16), stream);
    cudaMemsetAsync(st->d_draft_dists, 0, (size_t)S * DSPARK_MAX_DRAFT * sizeof(DSparkDraftDist), stream);
    cudaMemsetAsync(st->d_sample_cfgs, 0, (size_t)S * sizeof(DSparkDraftSampleCfg), stream);
    cudaMemsetAsync(st->d_ctx_c[0], 0, (size_t)ctx_rows * H * sizeof(__nv_bfloat16), stream);
    cudaMemsetAsync(st->d_ctx_c[1], 0, (size_t)ctx_rows * H * sizeof(__nv_bfloat16), stream);
    cudaMemsetAsync(st->d_ctx_c[2], 0, (size_t)ctx_rows * H * sizeof(__nv_bfloat16), stream);
    cudaStreamSynchronize(stream);

    /* 8. Warm up & capture full 7-token single-slot draft_block() CUDA Graph (slot 0) */
    if (use_cuda_graph) {
        if (!enqueue_draft_pipeline(st, nullptr, false, 0.0f, 0ull, nullptr, stream,
                                    nullptr, 1.0f, 0, DSPARK_NUM_DRAFT)) {
            fprintf(stderr, "[dspark] warmup before CUDA graph capture failed\n");
            dspark_free(st);
            return nullptr;
        }
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (sync_err != cudaSuccess) {
            fprintf(stderr, "[dspark] warmup sync failed: %s\n", cudaGetErrorString(sync_err));
            dspark_free(st);
            return nullptr;
        }
        st->graph_k_warmed[DSPARK_NUM_DRAFT] = true;

        cudaError_t cap_beg = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
        if (cap_beg != cudaSuccess) {
            fprintf(stderr, "[dspark] cudaStreamBeginCapture failed: %s\n", cudaGetErrorString(cap_beg));
            dspark_free(st);
            return nullptr;
        }
        const bool ok_cap = enqueue_draft_pipeline(st, nullptr, false, 0.0f, 0ull, nullptr, stream,
                                                   nullptr, 1.0f, 0, DSPARK_NUM_DRAFT);
        const cudaError_t end_err = cudaStreamEndCapture(stream, &st->graph_k[DSPARK_NUM_DRAFT]);
        if (!ok_cap || end_err != cudaSuccess || !st->graph_k[DSPARK_NUM_DRAFT]) {
            fprintf(stderr, "[dspark] CUDA graph capture failed: %s\n", cudaGetErrorString(end_err));
            dspark_free(st);
            return nullptr;
        }
        if (cudaGraphInstantiate(&st->graph_k_exec[DSPARK_NUM_DRAFT], st->graph_k[DSPARK_NUM_DRAFT], nullptr, nullptr, 0) != cudaSuccess) {
            fprintf(stderr, "[dspark] cudaGraphInstantiate failed\n");
            dspark_free(st);
            return nullptr;
        }

        /* Capture Chained 2-Step (K_ver=16, JOINT16+s_reset) CUDA Graph (slot 0) */
        if (!enqueue_draft_pipeline_chained16(st, stream)) {
            fprintf(stderr, "[dspark] warmup before Chained-16 CUDA graph capture failed\n");
            dspark_free(st);
            return nullptr;
        }
        cudaStreamSynchronize(stream);
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            fprintf(stderr, "[dspark] cudaStreamBeginCapture(chained16) failed\n");
            dspark_free(st);
            return nullptr;
        }
        const bool ok_cap16 = enqueue_draft_pipeline_chained16(st, stream);
        const cudaError_t end_err16 = cudaStreamEndCapture(stream, &st->graph_chained16);
        if (!ok_cap16 || end_err16 != cudaSuccess || !st->graph_chained16) {
            fprintf(stderr, "[dspark] Chained-16 CUDA graph capture failed: %s\n", cudaGetErrorString(end_err16));
            dspark_free(st);
            return nullptr;
        }
        if (cudaGraphInstantiate(&st->graph_chained16_exec, st->graph_chained16, nullptr, nullptr, 0) != cudaSuccess) {
            fprintf(stderr, "[dspark] cudaGraphInstantiate(chained16) failed\n");
            dspark_free(st);
            return nullptr;
        }
    }

    if (out_gpu_bytes) *out_gpu_bytes = st->gpu_bytes;
    return st;
}

void dspark_free(DSparkState* st) {
    if (!st) return;
    for (auto& kv : st->batch_graphs) {
        if (kv.second.exec)  cudaGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    st->batch_graphs.clear();
    for (auto& kv : st->batch_sampled_graphs) {
        if (kv.second.exec)  cudaGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    st->batch_sampled_graphs.clear();
    if (st->graph_chained16_exec) cudaGraphExecDestroy(st->graph_chained16_exec);
    if (st->graph_chained16)      cudaGraphDestroy(st->graph_chained16);
    for (uint32_t k = 0u; k <= DSPARK_NUM_DRAFT; ++k) {
        if (st->graph_sampled_k_exec[k]) cudaGraphExecDestroy(st->graph_sampled_k_exec[k]);
        if (st->graph_sampled_k[k])      cudaGraphDestroy(st->graph_sampled_k[k]);
        if (st->graph_k_exec[k])         cudaGraphExecDestroy(st->graph_k_exec[k]);
        if (st->graph_k[k])              cudaGraphDestroy(st->graph_k[k]);
    }

    if (st->d_mask_embed) cudaFree(st->d_mask_embed);
    if (st->d_final_norm) cudaFree(st->d_final_norm);
    for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; ++l) {
        DSparkLayerWeights& lw = st->layers[l];
        if (lw.dflare_norm)    cudaFree(lw.dflare_norm);
        if (lw.input_norm)     cudaFree(lw.input_norm);
        if (lw.post_attn_norm) cudaFree(lw.post_attn_norm);
        if (lw.q_norm)         cudaFree(lw.q_norm);
        if (lw.k_norm)         cudaFree(lw.k_norm);
        if (lw.k_norm_ctx)     cudaFree(lw.k_norm_ctx);
        free_linear(lw.qkv_proj);
        free_linear(lw.kv_ctx_proj);
        free_linear(lw.o_proj);
        free_linear(lw.gate_up_proj);
        free_linear(lw.down_proj);
        if (!lw.is_local) {
            lw.k_vmm.release();
            lw.v_vmm.release();
            lw.ks_vmm.release();
            lw.vs_vmm.release();
            lw.k_cache     = nullptr;
            lw.v_cache     = nullptr;
            lw.k_cache_fp8 = nullptr;
            lw.v_cache_fp8 = nullptr;
            lw.k_scale     = nullptr;
            lw.v_scale     = nullptr;
        } else {
            if (lw.k_cache)     cudaFree(lw.k_cache);
            if (lw.v_cache)     cudaFree(lw.v_cache);
            if (lw.k_cache_fp8) cudaFree(lw.k_cache_fp8);
            if (lw.v_cache_fp8) cudaFree(lw.v_cache_fp8);
            if (lw.k_scale)     cudaFree(lw.k_scale);
            if (lw.v_scale)     cudaFree(lw.v_scale);
        }
    }

    if (st->d_markov_dflare_norm) cudaFree(st->d_markov_dflare_norm);
    if (st->d_markov_w1)          cudaFree(st->d_markov_w1);
    if (st->d_rnn_w_dyn)          cudaFree(st->d_rnn_w_dyn);
    if (st->d_rnn_w_h)            cudaFree(st->d_rnn_w_h);
    if (st->d_rnn_w_f)            cudaFree(st->d_rnn_w_f);
    if (st->d_rnn_bias)           cudaFree(st->d_rnn_bias);
    free_linear(st->U_draft);
    free_linear(st->F_draft);
    if (st->d_folded_d) cudaFree(st->d_folded_d);

    if (st->d_params)      cudaFree(st->d_params);
    if (st->h_params_pin)  cudaFreeHost(st->h_params_pin);
    if (st->d_f_rnn)       cudaFree(st->d_f_rnn);
    if (st->d_v_limit)     cudaFree(st->d_v_limit);
    if (st->d_rank_to_tok) cudaFree(st->d_rank_to_tok);
    if (st->d_x)           cudaFree(st->d_x);
    if (st->d_xn)          cudaFree(st->d_xn);
    if (st->d_qkv)         cudaFree(st->d_qkv);
    if (st->d_q)           cudaFree(st->d_q);
    if (st->d_k_blk)       cudaFree(st->d_k_blk);
    if (st->d_v_blk)       cudaFree(st->d_v_blk);
    if (st->d_attn_out)    cudaFree(st->d_attn_out);
    if (st->d_proj_tmp)    cudaFree(st->d_proj_tmp);
    if (st->d_mlp_gu)      cudaFree(st->d_mlp_gu);
    if (st->d_mlp_mid)     cudaFree(st->d_mlp_mid);
    if (st->d_h_final)     cudaFree(st->d_h_final);
    if (st->d_h_masks_tmp) cudaFree(st->d_h_masks_tmp);
    for (uint32_t i = 0; i < 3u; ++i) {
        if (st->d_ctx_c[i]) cudaFree(st->d_ctx_c[i]);
    }
    if (st->d_ctx_kv_tmp)   cudaFree(st->d_ctx_kv_tmp);
    if (st->d_attn_split_m) cudaFree(st->d_attn_split_m);
    if (st->d_attn_split_l) cudaFree(st->d_attn_split_l);
    if (st->d_attn_split_o) cudaFree(st->d_attn_split_o);
    if (st->d_static_in)    cudaFree(st->d_static_in);
    if (st->d_rnn_s)        cudaFree(st->d_rnn_s);
    if (st->d_rnn_l)        cudaFree(st->d_rnn_l);
    if (st->d_b_plus_d)     cudaFree(st->d_b_plus_d);
    if (st->d_argmax_vals)  cudaFree(st->d_argmax_vals);
    if (st->d_argmax_idxs)  cudaFree(st->d_argmax_idxs);
    if (st->d_argmax_done)  cudaFree(st->d_argmax_done);
    if (st->d_stoch_logits) cudaFree(st->d_stoch_logits);
    if (st->d_batch_slots)  cudaFree(st->d_batch_slots);
    if (st->d_batch_lens)   cudaFree(st->d_batch_lens);
    if (st->d_batch_anchor)  cudaFree(st->d_batch_anchor);
    if (st->d_batch_pos)     cudaFree(st->d_batch_pos);
    if (st->d_top20_vals)    cudaFree(st->d_top20_vals);
    if (st->d_top20_ids)     cudaFree(st->d_top20_ids);
    if (st->d_draft_dists)   cudaFree(st->d_draft_dists);
    if (st->d_sample_cfgs)   cudaFree(st->d_sample_cfgs);
    if (st->d_chained16_out) cudaFree(st->d_chained16_out);
    delete st;
}

uint32_t dspark_max_slots(const DSparkState* st) { return st ? st->max_slots : 0u; }

void dspark_reset_slot(DSparkState* st, uint32_t slot, cudaStream_t stream) {
    if (!st || slot >= st->max_slots) return;
    const uint32_t H = st->cfg.hidden_size;
    cudaMemsetAsync(st->d_params + slot, 0, sizeof(DSparkDeviceParams), stream);
    cudaMemsetAsync(st->d_f_rnn + (size_t)slot * H, 0, (size_t)H * sizeof(__nv_bfloat16), stream);
    if (st->d_draft_dists) {
        cudaMemsetAsync(st->d_draft_dists + (size_t)slot * DSPARK_MAX_DRAFT, 0,
                        DSPARK_MAX_DRAFT * sizeof(DSparkDraftDist), stream);
    }
}

void dspark_reset(DSparkState* st, cudaStream_t stream) {
    dspark_reset_slot(st, 0u, stream);
}

const DSparkConfig& dspark_config(const DSparkState* st) { return st->cfg; }
DSparkQuantMode     dspark_quant_mode(const DSparkState* st) { return st->qmode; }
uint64_t            dspark_gpu_bytes(const DSparkState* st) {
    if (!st) return 0ull;
    return st->gpu_bytes + st->gpu_bytes_vmm_delta.load(std::memory_order_acquire);
}
bool                dspark_is_kv_fp8(const DSparkState* st) { return st ? st->kv_fp8 : false; }

bool dspark_leviathan_shape_enabled() {
    return dspark_leviathan_env_cached().enabled;
}

DSparkLeviathanEnvConfig dspark_get_leviathan_env_config() {
    return dspark_leviathan_env_cached();
}

static bool dspark_ensure_slab_range_mapped(
    const DSparkState* st,
    sparkles::VmmSlab& slab,
    size_t offset_bytes,
    size_t len_bytes,
    cudaStream_t stream)
{
    if (!slab.using_vmm() || len_bytes == 0u) return true;
    const size_t res = slab.reserved();
    if (offset_bytes >= res) return false;
    const size_t clamped_len = std::min(len_bytes, res - offset_bytes);
    const size_t before = slab.mapped();
    if (!slab.ensure_range_mapped(offset_bytes, clamped_len, stream)) {
        fprintf(stderr, "[dspark] VMM sparse demand map failed (off=%zu, len=%zu, reserved=%zu)\n",
                offset_bytes, clamped_len, res);
        return false;
    }
    const size_t after = slab.mapped();
    if (after > before) {
        st->gpu_bytes_vmm_delta.fetch_add((uint64_t)(after - before), std::memory_order_release);
    }
    return true;
}

bool dspark_ensure_kv_mapped(
    DSparkState* st,
    uint32_t slot,
    uint32_t pos_end,
    cudaStream_t stream)
{
    if (!st) return false;
    if (!st->vmm_active) return true;
    if (slot >= st->max_slots || !st->vmm_slot_mapped_pos) return false;
    const uint32_t kv_slots = st->max_ctx;
    const uint32_t eff_pos  = std::min<uint32_t>(pos_end, kv_slots);
    if (eff_pos == 0u) return true;

    /* Lock-free O(1) per-slot fast path: single atomic acquire load + compare in steady state. */
    if (eff_pos <= st->vmm_slot_mapped_pos[slot].load(std::memory_order_acquire)) {
        return true;
    }

    std::lock_guard<std::mutex> lk(st->vmm_mu);
    const uint32_t cur_pos = st->vmm_slot_mapped_pos[slot].load(std::memory_order_relaxed);
    if (eff_pos <= cur_pos) {
        return true;
    }
    if (stream != nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st != cudaStreamCaptureStatusNone) {
            fprintf(stderr, "[dspark] ERROR: dspark_ensure_kv_mapped slow path called during CUDA Graph capture\n");
            return false;
        }
    }

    const DSparkConfig& c = st->cfg;
    const uint64_t kv_dim      = c.kv_dim();
    const uint64_t Hkv         = c.num_kv_heads;
    const uint64_t tok_off     = (uint64_t)slot * (uint64_t)kv_slots + (uint64_t)cur_pos;
    const uint64_t tok_len     = (uint64_t)(eff_pos - cur_pos);
    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; ++l) {
        DSparkLayerWeights& lw = st->layers[l];
        if (lw.is_local) continue;
        if (lw.kv_fp8) {
            const size_t fp8_off   = (size_t)(tok_off * kv_dim);
            const size_t fp8_len   = (size_t)(tok_len * kv_dim);
            const size_t scale_off = (size_t)(tok_off * Hkv * 4ull * sizeof(__half));
            const size_t scale_len = (size_t)(tok_len * Hkv * 4ull * sizeof(__half));
            if (!dspark_ensure_slab_range_mapped(st, lw.k_vmm,  fp8_off,   fp8_len,   stream) ||
                !dspark_ensure_slab_range_mapped(st, lw.v_vmm,  fp8_off,   fp8_len,   stream) ||
                !dspark_ensure_slab_range_mapped(st, lw.ks_vmm, scale_off, scale_len, stream) ||
                !dspark_ensure_slab_range_mapped(st, lw.vs_vmm, scale_off, scale_len, stream)) {
                return false;
            }
        } else {
            const size_t bf16_off = (size_t)(tok_off * kv_dim * sizeof(__nv_bfloat16));
            const size_t bf16_len = (size_t)(tok_len * kv_dim * sizeof(__nv_bfloat16));
            if (!dspark_ensure_slab_range_mapped(st, lw.k_vmm, bf16_off, bf16_len, stream) ||
                !dspark_ensure_slab_range_mapped(st, lw.v_vmm, bf16_off, bf16_len, stream)) {
                return false;
            }
        }
    }
    st->vmm_slot_mapped_pos[slot].store(eff_pos, std::memory_order_release);
    return true;
}

void dspark_vmm_stats(
    const DSparkState* st,
    bool* out_active,
    uint64_t* out_reserved_bytes,
    uint64_t* out_mapped_bytes)
{
    if (!st) {
        if (out_active)         *out_active = false;
        if (out_reserved_bytes) *out_reserved_bytes = 0ull;
        if (out_mapped_bytes)   *out_mapped_bytes = 0ull;
        return;
    }
    uint64_t mapped = 0ull;
    if (st->vmm_active) {
        for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; ++l) {
            const DSparkLayerWeights& lw = st->layers[l];
            if (lw.is_local) continue;
            if (lw.k_vmm.using_vmm())  mapped += (uint64_t)lw.k_vmm.mapped();
            if (lw.v_vmm.using_vmm())  mapped += (uint64_t)lw.v_vmm.mapped();
            if (lw.ks_vmm.using_vmm()) mapped += (uint64_t)lw.ks_vmm.mapped();
            if (lw.vs_vmm.using_vmm()) mapped += (uint64_t)lw.vs_vmm.mapped();
        }
    }
    if (out_active)         *out_active = st->vmm_active;
    if (out_reserved_bytes) *out_reserved_bytes = st->vmm_active ? st->vmm_reserved_bytes : 0ull;
    if (out_mapped_bytes)   *out_mapped_bytes = mapped;
}

uint32_t* dspark_vocab_limit_device_ptr(DSparkState* st) {
    return st ? st->d_v_limit : nullptr;
}

bool dspark_set_vocab_limit(DSparkState* st, uint32_t v_limit, cudaStream_t stream) {
    if (!st || !st->d_v_limit) return false;
    const uint32_t V     = st->cfg.unpadded_vocab_size;
    const uint32_t min_v = std::min<uint32_t>(1024u, V);
    const uint32_t clamped = std::max<uint32_t>(min_v, std::min<uint32_t>(v_limit, V));
    st->v_limit_host = clamped;
    dspark_set_vocab_limit_kernel<<<1, 32, 0, stream>>>(st->d_v_limit, clamped);
    return cudaGetLastError() == cudaSuccess;
}

uint32_t dspark_get_vocab_limit(const DSparkState* st) {
    return st ? st->v_limit_host : 0u;
}

uint32_t dspark_ascii_vocab_limit(const DSparkState* st) {
    return st ? st->ascii_vocab_limit : 0u;
}

uint32_t dspark_tok_to_rank(const DSparkState* st, int32_t tok_id) {
    if (!st) return 0u;
    const uint32_t V = st->cfg.unpadded_vocab_size;
    if (tok_id < 0 || (uint32_t)tok_id >= V || (uint32_t)tok_id >= st->h_tok_to_rank.size()) {
        return V;
    }
    return st->h_tok_to_rank[(uint32_t)tok_id];
}

const uint32_t* dspark_tok_to_rank_table(const DSparkState* st) {
    return (st && !st->h_tok_to_rank.empty()) ? st->h_tok_to_rank.data() : nullptr;
}

bool dspark_has_vocab_perm(const DSparkState* st) {
    return st ? st->has_vocab_perm : false;
}

static bool commit_context_impl(
    DSparkState* st,
    uint32_t slot,
    bool packed,
    const __nv_bfloat16* const d_taps[DSPARK_NUM_TAPS],
    const __nv_bfloat16* d_taps_packed,
    uint32_t count,
    int32_t start_pos,
    cudaStream_t stream,
    __nv_bfloat16* d_debug_c_out)
{
    if (!st || slot >= st->max_slots) return false;
    if (count == 0u) return true;
    const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)start_pos + (int64_t)count);
    if (!dspark_ensure_kv_mapped(st, slot, end_pos, stream)) return false;
    const DSparkConfig& c = st->cfg;
    const uint32_t H      = c.hidden_size;
    const uint32_t kv_dim = c.kv_dim();

    DSparkTapPtrs4 taps{};
    if (!packed) {
        for (uint32_t i = 0; i < DSPARK_NUM_TAPS; ++i) taps.p[i] = d_taps[i];
    }
    DSparkNormPtrs4 norms{};
    norms.w[0] = st->layers[0].dflare_norm;
    norms.w[1] = st->layers[1].dflare_norm;
    norms.w[2] = st->layers[2].dflare_norm;
    norms.w[3] = st->d_markov_dflare_norm;

    DSparkCtxOutPtrs3 c_out{};
    c_out.c[0] = st->d_ctx_c[0];
    c_out.c[1] = st->d_ctx_c[1];
    c_out.c[2] = st->d_ctx_c[2];

    __nv_bfloat16* d_f_rnn_slot = st->d_f_rnn + (size_t)slot * H;

    for (uint32_t off = 0; off < count; off += kCtxChunkRows) {
        const uint32_t nr = std::min<uint32_t>(kCtxChunkRows, count - off);
        const dim3 fuse_grid(nr, 4u);
        if (packed) {
            dspark_dflare_fuse_kernel<true><<<fuse_grid, 256, 0, stream>>>(
                c_out, d_f_rnn_slot, d_debug_c_out, taps, d_taps_packed,
                st->alpha, norms, nr, off, count, H, c.rms_norm_eps);
        } else {
            dspark_dflare_fuse_kernel<false><<<fuse_grid, 256, 0, stream>>>(
                c_out, d_f_rnn_slot, d_debug_c_out, taps, nullptr,
                st->alpha, norms, nr, off, count, H, c.rms_norm_eps);
        }

        for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; ++l) {
            const DSparkLayerWeights& lw = st->layers[l];
            if (!launch_linear_block(st, lw.kv_ctx_proj, st->d_ctx_c[l], st->d_ctx_kv_tmp,
                                     nullptr, nr, stream)) {
                return false;
            }
            const dim3 kv_grid(nr, c.num_kv_heads);
            if (lw.kv_fp8) {
                const size_t slot_fp8_off   = (size_t)slot * (size_t)lw.kv_slots * (size_t)kv_dim;
                const size_t slot_scale_off = (size_t)slot * (size_t)lw.kv_slots * (size_t)c.num_kv_heads * 4u;
                dspark_ctx_kv_norm_rope_write_fp8_g32_kernel<<<kv_grid, 128, 0, stream>>>(
                    lw.k_cache_fp8 + slot_fp8_off, lw.v_cache_fp8 + slot_fp8_off,
                    lw.k_scale + slot_scale_off, lw.v_scale + slot_scale_off,
                    st->d_ctx_kv_tmp, lw.k_norm_ctx, st->rope,
                    nr, start_pos + (int32_t)off, c.num_kv_heads, lw.kv_slots, c.rms_norm_eps);
            } else {
                const size_t slot_kv_off = (size_t)slot * (size_t)lw.kv_slots * (size_t)kv_dim;
                dspark_ctx_kv_norm_rope_write_kernel<<<kv_grid, 128, 0, stream>>>(
                    lw.k_cache + slot_kv_off, lw.v_cache + slot_kv_off,
                    st->d_ctx_kv_tmp, lw.k_norm_ctx, st->rope,
                    nr, start_pos + (int32_t)off, kv_dim, lw.kv_slots, lw.is_local, c.rms_norm_eps);
            }
        }
    }

    dspark_set_pos_kernel<<<1, 32, 0, stream>>>(st->d_params + slot, start_pos + (int32_t)count);
    return cudaGetLastError() == cudaSuccess;
}


bool dspark_commit_context_tokens(
    DSparkState* st,
    const __nv_bfloat16* const d_taps[DSPARK_NUM_TAPS],
    uint32_t count,
    int32_t start_pos,
    cudaStream_t stream,
    __nv_bfloat16* d_debug_c_out)
{
    return commit_context_impl(st, 0u, false, d_taps, nullptr, count, start_pos, stream, d_debug_c_out);
}

bool dspark_commit_context_tokens_packed(
    DSparkState* st,
    const __nv_bfloat16* d_taps_packed,
    uint32_t count,
    int32_t start_pos,
    cudaStream_t stream,
    __nv_bfloat16* d_debug_c_out)
{
    return commit_context_impl(st, 0u, true, nullptr, d_taps_packed, count, start_pos, stream, d_debug_c_out);
}

bool dspark_commit_context_tokens_slot(
    DSparkState* st,
    uint32_t slot,
    const __nv_bfloat16* const d_taps[DSPARK_NUM_TAPS],
    uint32_t count,
    int32_t start_pos,
    cudaStream_t stream,
    __nv_bfloat16* d_debug_c_out)
{
    return commit_context_impl(st, slot, false, d_taps, nullptr, count, start_pos, stream, d_debug_c_out);
}

bool dspark_commit_context_tokens_packed_slot(
    DSparkState* st,
    uint32_t slot,
    const __nv_bfloat16* d_taps_packed,
    uint32_t count,
    int32_t start_pos,
    cudaStream_t stream,
    __nv_bfloat16* d_debug_c_out)
{
    return commit_context_impl(st, slot, true, nullptr, d_taps_packed, count, start_pos, stream, d_debug_c_out);
}

bool dspark_commit_context_batch_k_device(
    DSparkState* st,
    uint32_t B,
    uint32_t tap_stride,
    const uint32_t* d_slot_ids,
    const __nv_bfloat16* d_packed_taps_batch,
    const uint32_t* d_accept_lens,
    const int32_t* d_start_positions,
    cudaStream_t stream)
{
    if (!st || B == 0u) return true;
    if (B > st->max_slots || tap_stride == 0u || tap_stride > DSPARK_MAX_COMMIT_STRIDE ||
        (uint64_t)B * tap_stride > (uint64_t)st->ctx_rows ||
        !d_slot_ids || !d_packed_taps_batch || !d_accept_lens || !d_start_positions) {
        return false;
    }

    const DSparkConfig& c = st->cfg;
    const uint32_t H      = c.hidden_size;
    const uint32_t kv_dim = c.kv_dim();

    DSparkNormPtrs4 norms{};
    norms.w[0] = st->layers[0].dflare_norm;
    norms.w[1] = st->layers[1].dflare_norm;
    norms.w[2] = st->layers[2].dflare_norm;
    norms.w[3] = st->d_markov_dflare_norm;

    DSparkCtxOutPtrs3 c_out{};
    c_out.c[0] = st->d_ctx_c[0];
    c_out.c[1] = st->d_ctx_c[1];
    c_out.c[2] = st->d_ctx_c[2];

    dspark_dflare_fuse_batch_kernel<<<dim3(tap_stride, 4u, B), 256, 0, stream>>>(
        c_out, st->d_f_rnn, d_packed_taps_batch, d_slot_ids, d_accept_lens,
        st->alpha, norms, B, tap_stride, H, c.rms_norm_eps);

    const uint32_t T = B * tap_stride;
    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; ++l) {
        const DSparkLayerWeights& lw = st->layers[l];
        if (!launch_linear_block(st, lw.kv_ctx_proj, st->d_ctx_c[l], st->d_ctx_kv_tmp, nullptr, T, stream)) {
            return false;
        }
        if (lw.kv_fp8) {
            dspark_ctx_kv_norm_rope_write_fp8_g32_batch_kernel<<<dim3(tap_stride, c.num_kv_heads, B), 128, 0, stream>>>(
                lw.k_cache_fp8, lw.v_cache_fp8, lw.k_scale, lw.v_scale,
                st->d_ctx_kv_tmp, lw.k_norm_ctx,
                d_slot_ids, d_accept_lens, d_start_positions, st->d_params,
                st->rope, B, tap_stride, c.num_kv_heads, lw.kv_slots,
                (l + 1u == DSPARK_NUM_LAYERS), c.rms_norm_eps);
        } else {
            dspark_ctx_kv_norm_rope_write_batch_kernel<<<dim3(tap_stride, c.num_kv_heads, B), 128, 0, stream>>>(
                lw.k_cache, lw.v_cache, st->d_ctx_kv_tmp, lw.k_norm_ctx,
                d_slot_ids, d_accept_lens, d_start_positions, st->d_params,
                st->rope, B, tap_stride, kv_dim, lw.kv_slots, lw.is_local,
                (l + 1u == DSPARK_NUM_LAYERS), c.rms_norm_eps);
        }
    }

    return cudaGetLastError() == cudaSuccess;
}


bool dspark_commit_context_batch_k(
    DSparkState* st,
    uint32_t B,
    uint32_t tap_stride,
    const uint32_t* slot_ids,
    const __nv_bfloat16* d_packed_taps_batch,
    const uint32_t* accept_lens,
    const int32_t* start_positions,
    cudaStream_t stream)
{
    if (!st || B == 0u) return true;
    if (B > st->max_slots || tap_stride == 0u || tap_stride > DSPARK_MAX_COMMIT_STRIDE ||
        (uint64_t)B * tap_stride > (uint64_t)st->ctx_rows ||
        !slot_ids || !d_packed_taps_batch || !accept_lens || !start_positions) {
        return false;
    }

    if (B <= 32u) {
        DSparkBatchMeta32 meta{};
        for (uint32_t i = 0u; i < B; ++i) {
            if (slot_ids[i] >= st->max_slots || accept_lens[i] > tap_stride) return false;
            const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)start_positions[i] + (int64_t)accept_lens[i]);
            if (!dspark_ensure_kv_mapped(st, slot_ids[i], end_pos, stream)) return false;
            meta.slot_ids[i]  = slot_ids[i];
            meta.vals_a[i]    = (int32_t)accept_lens[i];
            meta.start_pos[i] = start_positions[i];
        }
        dspark_stage_batch_meta_kernel<<<1, 32, 0, stream>>>(
            meta, B, st->d_batch_slots, (int32_t*)st->d_batch_lens, st->d_batch_pos);
    } else {
        for (uint32_t i = 0u; i < B; ++i) {
            if (slot_ids[i] >= st->max_slots || accept_lens[i] > tap_stride) return false;
            const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)start_positions[i] + (int64_t)accept_lens[i]);
            if (!dspark_ensure_kv_mapped(st, slot_ids[i], end_pos, stream)) return false;
        }
        cudaMemcpyAsync(st->d_batch_slots, slot_ids,        (size_t)B * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(st->d_batch_lens,  accept_lens,     (size_t)B * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(st->d_batch_pos,   start_positions, (size_t)B * sizeof(int32_t),  cudaMemcpyHostToDevice, stream);
    }

    return dspark_commit_context_batch_k_device(
        st, B, tap_stride, st->d_batch_slots, d_packed_taps_batch, st->d_batch_lens, st->d_batch_pos, stream);
}

bool dspark_commit_context_batch_device(
    DSparkState* st,
    uint32_t B,
    const uint32_t* d_slot_ids,
    const __nv_bfloat16* d_packed_taps_batch,
    const uint32_t* d_accept_lens,
    const int32_t* d_start_positions,
    cudaStream_t stream)
{
    return dspark_commit_context_batch_k_device(
        st, B, DSPARK_BLOCK_SIZE, d_slot_ids, d_packed_taps_batch, d_accept_lens, d_start_positions, stream);
}

bool dspark_commit_context_batch(
    DSparkState* st,
    uint32_t B,
    const uint32_t* slot_ids,
    const __nv_bfloat16* d_packed_taps_batch,
    const uint32_t* accept_lens,
    const int32_t* start_positions,
    cudaStream_t stream)
{
    return dspark_commit_context_batch_k(
        st, B, DSPARK_BLOCK_SIZE, slot_ids, d_packed_taps_batch, accept_lens, start_positions, stream);
}

bool dspark_draft_block_batch_k_device(
    DSparkState* st,
    uint32_t B,
    uint32_t num_draft,
    const uint32_t* d_slot_ids,
    const int32_t* d_anchor_tokens,
    const int32_t* d_start_positions,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream)
{
    return enqueue_draft_pipeline_batch_k(
        st, B, num_draft, d_slot_ids, d_anchor_tokens, d_start_positions, d_out_draft_tokens_stride8, stream);
}

bool dspark_draft_block_batch_k(
    DSparkState* st,
    uint32_t B,
    uint32_t num_draft,
    const uint32_t* slot_ids,
    const int32_t* anchor_tokens,
    const int32_t* start_positions,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream)
{
    if (!st || B == 0u || B > st->max_slots || num_draft == 0u || num_draft > DSPARK_NUM_DRAFT ||
        !slot_ids || !anchor_tokens || !start_positions || !d_out_draft_tokens_stride8) {
        return false;
    }

    if (B <= 32u) {
        DSparkBatchMeta32 meta{};
        for (uint32_t i = 0u; i < B; ++i) {
            if (slot_ids[i] >= st->max_slots) return false;
            const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)start_positions[i] + (int64_t)DSPARK_MAX_COMMIT_STRIDE);
            if (!dspark_ensure_kv_mapped(st, slot_ids[i], end_pos, stream)) return false;
            meta.slot_ids[i]  = slot_ids[i];
            meta.vals_a[i]    = anchor_tokens[i];
            meta.start_pos[i] = start_positions[i];
        }
        dspark_stage_batch_meta_kernel<<<1, 32, 0, stream>>>(
            meta, B, st->d_batch_slots, st->d_batch_anchor, st->d_batch_pos);
    } else {
        for (uint32_t i = 0u; i < B; ++i) {
            if (slot_ids[i] >= st->max_slots) return false;
            const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)start_positions[i] + (int64_t)DSPARK_MAX_COMMIT_STRIDE);
            if (!dspark_ensure_kv_mapped(st, slot_ids[i], end_pos, stream)) return false;
        }
        cudaMemcpyAsync(st->d_batch_slots,  slot_ids,        (size_t)B * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(st->d_batch_anchor, anchor_tokens,   (size_t)B * sizeof(int32_t),  cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(st->d_batch_pos,    start_positions, (size_t)B * sizeof(int32_t),  cudaMemcpyHostToDevice, stream);
    }

    if (st->use_cuda_graph && stream != nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st == cudaStreamCaptureStatusNone) {
            const uint32_t key = (B << 8) | num_draft;
            auto& entry = st->batch_graphs[key];
            if (entry.exec && entry.d_out == d_out_draft_tokens_stride8) {
                return cudaGraphLaunch(entry.exec, stream) == cudaSuccess;
            }
            if (!entry.warmed) {
                const bool ok_warm = enqueue_draft_pipeline_batch_k(
                    st, B, num_draft, st->d_batch_slots, st->d_batch_anchor, st->d_batch_pos,
                    d_out_draft_tokens_stride8, stream);
                if (ok_warm) entry.warmed = true;
                return ok_warm;
            }
            if (entry.exec)  { cudaGraphExecDestroy(entry.exec); entry.exec = nullptr; }
            if (entry.graph) { cudaGraphDestroy(entry.graph);    entry.graph = nullptr; }
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                const bool ok_cap = enqueue_draft_pipeline_batch_k(
                    st, B, num_draft, st->d_batch_slots, st->d_batch_anchor, st->d_batch_pos,
                    d_out_draft_tokens_stride8, stream);
                const cudaError_t end_err = cudaStreamEndCapture(stream, &entry.graph);
                if (ok_cap && end_err == cudaSuccess && entry.graph &&
                    cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0) == cudaSuccess) {
                    entry.d_out = d_out_draft_tokens_stride8;
                    return cudaGraphLaunch(entry.exec, stream) == cudaSuccess;
                }
                if (entry.exec)  { cudaGraphExecDestroy(entry.exec); entry.exec = nullptr; }
                if (entry.graph) { cudaGraphDestroy(entry.graph);    entry.graph = nullptr; }
            }
        }
    }

    return enqueue_draft_pipeline_batch_k(
        st, B, num_draft, st->d_batch_slots, st->d_batch_anchor, st->d_batch_pos, d_out_draft_tokens_stride8, stream);
}

bool dspark_draft_block_batch_device(
    DSparkState* st,
    uint32_t B,
    const uint32_t* d_slot_ids,
    const int32_t* d_anchor_tokens,
    const int32_t* d_start_positions,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream)
{
    return dspark_draft_block_batch_k_device(
        st, B, DSPARK_NUM_DRAFT, d_slot_ids, d_anchor_tokens, d_start_positions, d_out_draft_tokens_stride8, stream);
}

bool dspark_draft_block_batch(
    DSparkState* st,
    uint32_t B,
    const uint32_t* slot_ids,
    const int32_t* anchor_tokens,
    const int32_t* start_positions,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream)
{
    return dspark_draft_block_batch_k(
        st, B, DSPARK_NUM_DRAFT, slot_ids, anchor_tokens, start_positions, d_out_draft_tokens_stride8, stream);
}

size_t dspark_snapshot_bytes_for_pos(const DSparkState* st, uint32_t pos) {
    if (!st) return 0u;
    const uint32_t H      = st->cfg.hidden_size;
    const uint32_t kv_dim = st->cfg.kv_dim();
    const uint32_t Hkv    = st->cfg.num_kv_heads;
    size_t total = 0u;
    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; ++l) {
        const DSparkLayerWeights& lw = st->layers[l];
        const size_t valid_rows = (size_t)std::min<uint32_t>(pos, lw.kv_slots);
        if (lw.kv_fp8) {
            total += 2u * valid_rows * (size_t)kv_dim;
            total += 2u * valid_rows * (size_t)Hkv * 4u * sizeof(__half);
        } else {
            total += 2u * valid_rows * (size_t)kv_dim * sizeof(__nv_bfloat16);
        }
    }
    total += (size_t)H * sizeof(__nv_bfloat16);
    total += sizeof(DSparkDeviceParams);
    return total;
}

bool dspark_save_slot_snapshot_pos(
    const DSparkState* st,
    uint32_t slot,
    uint32_t pos,
    void* dst_buf,
    cudaStream_t stream)
{
    if (!st || slot >= st->max_slots || !dst_buf) return false;
    const uint32_t full_rows = std::min<uint32_t>(pos, st->max_ctx);
    if (full_rows > 0u &&
        !dspark_ensure_kv_mapped(const_cast<DSparkState*>(st), slot, full_rows, stream)) {
        return false;
    }
    const uint32_t H      = st->cfg.hidden_size;
    const uint32_t kv_dim = st->cfg.kv_dim();
    const uint32_t Hkv    = st->cfg.num_kv_heads;
    uint8_t* dst = (uint8_t*)dst_buf;

    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; ++l) {
        const DSparkLayerWeights& lw = st->layers[l];
        const size_t valid_rows = (size_t)std::min<uint32_t>(pos, lw.kv_slots);
        if (valid_rows == 0u) continue;
        if (lw.kv_fp8) {
            const size_t slot_fp8_bytes   = (size_t)lw.kv_slots * (size_t)kv_dim;
            const size_t copy_fp8_bytes   = valid_rows * (size_t)kv_dim;
            const size_t slot_scale_elems = (size_t)lw.kv_slots * (size_t)Hkv * 4u;
            const size_t copy_scale_bytes = valid_rows * (size_t)Hkv * 4u * sizeof(__half);
            if (cudaMemcpyAsync(dst, lw.k_cache_fp8 + (size_t)slot * slot_fp8_bytes, copy_fp8_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            dst += copy_fp8_bytes;
            if (cudaMemcpyAsync(dst, lw.v_cache_fp8 + (size_t)slot * slot_fp8_bytes, copy_fp8_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            dst += copy_fp8_bytes;
            if (cudaMemcpyAsync(dst, lw.k_scale + (size_t)slot * slot_scale_elems, copy_scale_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            dst += copy_scale_bytes;
            if (cudaMemcpyAsync(dst, lw.v_scale + (size_t)slot * slot_scale_elems, copy_scale_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            dst += copy_scale_bytes;
        } else {
            const size_t slot_elems = (size_t)lw.kv_slots * (size_t)kv_dim;
            const size_t copy_bytes = valid_rows * (size_t)kv_dim * sizeof(__nv_bfloat16);
            if (cudaMemcpyAsync(dst, lw.k_cache + (size_t)slot * slot_elems, copy_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            dst += copy_bytes;
            if (cudaMemcpyAsync(dst, lw.v_cache + (size_t)slot * slot_elems, copy_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            dst += copy_bytes;
        }
    }

    const size_t frnn_bytes = (size_t)H * sizeof(__nv_bfloat16);
    if (cudaMemcpyAsync(dst, st->d_f_rnn + (size_t)slot * H, frnn_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
        return false;
    dst += frnn_bytes;

    if (cudaMemcpyAsync(dst, st->d_params + slot, sizeof(DSparkDeviceParams), cudaMemcpyDefault, stream) != cudaSuccess)
        return false;
    return true;
}

bool dspark_restore_slot_snapshot_pos(
    DSparkState* st,
    uint32_t slot,
    uint32_t saved_pos,
    const void* src_buf,
    int32_t restored_pos,
    cudaStream_t stream)
{
    if (!st || slot >= st->max_slots || !src_buf) return false;
    if (restored_pos > 0 && (uint32_t)restored_pos > saved_pos && saved_pos < st->max_ctx) {
        return false;
    }
    const uint32_t full_rows = std::min<uint32_t>(saved_pos, st->max_ctx);
    if (full_rows > 0u && !dspark_ensure_kv_mapped(st, slot, full_rows, stream)) {
        return false;
    }
    const uint32_t H      = st->cfg.hidden_size;
    const uint32_t kv_dim = st->cfg.kv_dim();
    const uint32_t Hkv    = st->cfg.num_kv_heads;
    const uint8_t* src = (const uint8_t*)src_buf;

    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; ++l) {
        const DSparkLayerWeights& lw = st->layers[l];
        const size_t valid_rows = (size_t)std::min<uint32_t>(saved_pos, lw.kv_slots);
        if (valid_rows == 0u) continue;
        if (lw.kv_fp8) {
            const size_t slot_fp8_bytes   = (size_t)lw.kv_slots * (size_t)kv_dim;
            const size_t copy_fp8_bytes   = valid_rows * (size_t)kv_dim;
            const size_t slot_scale_elems = (size_t)lw.kv_slots * (size_t)Hkv * 4u;
            const size_t copy_scale_bytes = valid_rows * (size_t)Hkv * 4u * sizeof(__half);
            if (cudaMemcpyAsync(lw.k_cache_fp8 + (size_t)slot * slot_fp8_bytes, src, copy_fp8_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            src += copy_fp8_bytes;
            if (cudaMemcpyAsync(lw.v_cache_fp8 + (size_t)slot * slot_fp8_bytes, src, copy_fp8_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            src += copy_fp8_bytes;
            if (cudaMemcpyAsync(lw.k_scale + (size_t)slot * slot_scale_elems, src, copy_scale_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            src += copy_scale_bytes;
            if (cudaMemcpyAsync(lw.v_scale + (size_t)slot * slot_scale_elems, src, copy_scale_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            src += copy_scale_bytes;
        } else {
            const size_t slot_elems = (size_t)lw.kv_slots * (size_t)kv_dim;
            const size_t copy_bytes = valid_rows * (size_t)kv_dim * sizeof(__nv_bfloat16);
            if (cudaMemcpyAsync(lw.k_cache + (size_t)slot * slot_elems, src, copy_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            src += copy_bytes;
            if (cudaMemcpyAsync(lw.v_cache + (size_t)slot * slot_elems, src, copy_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
                return false;
            src += copy_bytes;
        }
    }

    const size_t frnn_bytes = (size_t)H * sizeof(__nv_bfloat16);
    if (cudaMemcpyAsync(st->d_f_rnn + (size_t)slot * H, src, frnn_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
        return false;
    src += frnn_bytes;

    if (cudaMemcpyAsync(st->d_params + slot, src, sizeof(DSparkDeviceParams), cudaMemcpyDefault, stream) != cudaSuccess)
        return false;

    if (restored_pos >= 0) {
        dspark_set_pos_kernel<<<1, 32, 0, stream>>>(st->d_params + slot, restored_pos);
    }
    return cudaGetLastError() == cudaSuccess;
}

size_t dspark_snapshot_bytes(const DSparkState* st) {
    return st ? dspark_snapshot_bytes_for_pos(st, st->max_ctx) : 0u;
}

bool dspark_save_slot_snapshot(
    const DSparkState* st,
    uint32_t slot,
    void* dst_buf,
    cudaStream_t stream)
{
    if (!st) return false;
    return dspark_save_slot_snapshot_pos(st, slot, st->max_ctx, dst_buf, stream);
}

bool dspark_restore_slot_snapshot(
    DSparkState* st,
    uint32_t slot,
    const void* src_buf,
    int32_t restored_pos,
    cudaStream_t stream)
{
    if (!st) return false;
    return dspark_restore_slot_snapshot_pos(st, slot, st->max_ctx, src_buf, restored_pos, stream);
}


DSparkDeviceParams* dspark_slot_params_dev(DSparkState* st, uint32_t slot) {
    return (st && slot < st->max_slots) ? (st->d_params + slot) : nullptr;
}

__nv_bfloat16* dspark_slot_f_rnn_dev(DSparkState* st, uint32_t slot) {
    return (st && slot < st->max_slots) ? (st->d_f_rnn + (size_t)slot * st->cfg.hidden_size) : nullptr;
}

bool dspark_draft_block_k(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    uint32_t num_draft,
    cudaStream_t stream)
{
    if (!st || num_draft == 0u || num_draft > DSPARK_NUM_DRAFT) return false;
    const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)pos + (int64_t)DSPARK_MAX_COMMIT_STRIDE);
    if (!dspark_ensure_kv_mapped(st, 0u, end_pos, stream)) return false;
    dspark_set_anchor_pos_kernel<<<1, 32, 0, stream>>>(st->d_params, anchor_token, pos);
    return dspark_draft_block_k_device(st, num_draft, stream);
}

bool dspark_draft_block(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    cudaStream_t stream)
{
    return dspark_draft_block_k(st, anchor_token, pos, DSPARK_NUM_DRAFT, stream);
}

bool dspark_draft_block_k_device(
    DSparkState* st,
    uint32_t num_draft,
    cudaStream_t stream)
{
    if (!st || num_draft == 0u || num_draft > DSPARK_NUM_DRAFT) return false;
    if (st->use_cuda_graph) {
        if (st->graph_k_exec[num_draft]) {
            return cudaGraphLaunch(st->graph_k_exec[num_draft], stream) == cudaSuccess;
        }
        if (stream != nullptr) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                cap_st == cudaStreamCaptureStatusNone) {
                if (!st->graph_k_warmed[num_draft]) {
                    const bool ok_warm = enqueue_draft_pipeline(
                        st, nullptr, false, 0.0f, 0ull, nullptr, stream, nullptr, 1.0f, 0, num_draft);
                    if (ok_warm) st->graph_k_warmed[num_draft] = true;
                    return ok_warm;
                }
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                    const bool ok_cap = enqueue_draft_pipeline(
                        st, nullptr, false, 0.0f, 0ull, nullptr, stream, nullptr, 1.0f, 0, num_draft);
                    const cudaError_t end_err = cudaStreamEndCapture(stream, &st->graph_k[num_draft]);
                    if (ok_cap && end_err == cudaSuccess && st->graph_k[num_draft] &&
                        cudaGraphInstantiate(&st->graph_k_exec[num_draft], st->graph_k[num_draft], nullptr, nullptr, 0) == cudaSuccess) {
                        return cudaGraphLaunch(st->graph_k_exec[num_draft], stream) == cudaSuccess;
                    }
                    if (st->graph_k_exec[num_draft]) { cudaGraphExecDestroy(st->graph_k_exec[num_draft]); st->graph_k_exec[num_draft] = nullptr; }
                    if (st->graph_k[num_draft])      { cudaGraphDestroy(st->graph_k[num_draft]);          st->graph_k[num_draft]      = nullptr; }
                }
            }
        }
    }
    return enqueue_draft_pipeline(
        st, nullptr, false, 0.0f, 0ull, nullptr, stream, nullptr, 1.0f, 0, num_draft);
}

bool dspark_draft_block_device(
    DSparkState* st,
    cudaStream_t stream)
{
    return dspark_draft_block_k_device(st, DSPARK_NUM_DRAFT, stream);
}

bool dspark_warmup_b1_graphs(
    DSparkState* st,
    const uint32_t* k_draft_list,
    uint32_t num_k,
    bool include_sampled,
    cudaStream_t stream)
{
    if (!st || !stream) return false;
    if (!st->use_cuda_graph || !k_draft_list || num_k == 0u) return true;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
        cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }

    if (!dspark_ensure_kv_mapped(st, 0u, DSPARK_MAX_COMMIT_STRIDE, stream)) return false;
    dspark_set_anchor_pos_kernel<<<1, 32, 0, stream>>>(st->d_params, 0, 0);

    bool staged_sample_cfg = false;
    for (uint32_t i = 0u; i < num_k; ++i) {
        const uint32_t k = k_draft_list[i];
        if (k == 0u || k > DSPARK_NUM_DRAFT) continue;

        if (!st->graph_k_exec[k]) {
            if (!st->graph_k_warmed[k]) {
                if (!enqueue_draft_pipeline(st, nullptr, false, 0.0f, 0ull, nullptr, stream,
                                            nullptr, 1.0f, 0, k)) {
                    return false;
                }
                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                st->graph_k_warmed[k] = true;
            }
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) return false;
            const bool ok_cap = enqueue_draft_pipeline(st, nullptr, false, 0.0f, 0ull, nullptr, stream,
                                                       nullptr, 1.0f, 0, k);
            const cudaError_t end_err = cudaStreamEndCapture(stream, &st->graph_k[k]);
            if (!ok_cap || end_err != cudaSuccess || !st->graph_k[k] ||
                cudaGraphInstantiate(&st->graph_k_exec[k], st->graph_k[k], nullptr, nullptr, 0) != cudaSuccess) {
                if (st->graph_k_exec[k]) { cudaGraphExecDestroy(st->graph_k_exec[k]); st->graph_k_exec[k] = nullptr; }
                if (st->graph_k[k])      { cudaGraphDestroy(st->graph_k[k]);          st->graph_k[k]      = nullptr; }
                return false;
            }
        }

        if (include_sampled && !st->graph_sampled_k_exec[k]) {
            if (!staged_sample_cfg) {
                DSparkDraftSampleCfg wcfg{};
                wcfg.active         = 1u;
                wcfg.target_temp    = 0.7f;
                wcfg.target_top_p   = 0.95f;
                wcfg.target_min_p   = 0.0f;
                wcfg.target_top_k   = 20u;
                wcfg.seed           = 42ull;
                wcfg.counter        = 0ull;
                wcfg.draft_tau      = 1.0f;
                wcfg.slot_tau_slope = 0.02f;
                wcfg.draft_topk     = 16u;
                wcfg.apply_presence = 0u;
                dspark_stage_sample_cfg1_kernel<<<1, 32, 0, stream>>>(dspark_normalize_sample_cfg(wcfg), st->d_sample_cfgs);
                staged_sample_cfg = true;
            }
            if (!st->graph_sampled_k_warmed[k]) {
                if (!enqueue_draft_pipeline_sampled_b1(st, k, stream)) return false;
                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                st->graph_sampled_k_warmed[k] = true;
            }
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) return false;
            const bool ok_cap = enqueue_draft_pipeline_sampled_b1(st, k, stream);
            const cudaError_t end_err = cudaStreamEndCapture(stream, &st->graph_sampled_k[k]);
            if (!ok_cap || end_err != cudaSuccess || !st->graph_sampled_k[k] ||
                cudaGraphInstantiate(&st->graph_sampled_k_exec[k], st->graph_sampled_k[k], nullptr, nullptr, 0) != cudaSuccess) {
                if (st->graph_sampled_k_exec[k]) { cudaGraphExecDestroy(st->graph_sampled_k_exec[k]); st->graph_sampled_k_exec[k] = nullptr; }
                if (st->graph_sampled_k[k])      { cudaGraphDestroy(st->graph_sampled_k[k]);          st->graph_sampled_k[k]      = nullptr; }
                return false;
            }
        }
    }

    dspark_reset_slot(st, 0u, stream);
    cudaMemsetAsync(st->d_sample_cfgs, 0, sizeof(DSparkDraftSampleCfg), stream);
    st->draft_dists_dirty = false;
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool dspark_draft_block_debug(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    const DSparkDebugOutputs& dbg,
    cudaStream_t stream)
{
    if (!st) return false;
    const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)pos);
    if (!dspark_ensure_kv_mapped(st, 0u, end_pos, stream)) return false;
    if (dbg.d_logits && !st->d_stoch_logits) {
        const size_t bytes = (size_t)st->cfg.unpadded_vocab_size * sizeof(float);
        if (cudaMalloc(&st->d_stoch_logits, bytes) != cudaSuccess) return false;
        st->gpu_bytes += bytes;
    }
    dspark_set_anchor_pos_kernel<<<1, 32, 0, stream>>>(st->d_params, anchor_token, pos);
    return enqueue_draft_pipeline(st, &dbg, false, 0.0f, 0ull, nullptr, stream);
}

bool dspark_draft_block_stochastic(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    float temperature,
    float top_p,
    int32_t top_k,
    uint64_t rng_seed,
    float* d_draft_probs_out,
    cudaStream_t stream,
    float* d_draft_logits_out)
{
    if (!st) return false;
    if (temperature <= 0.0f || !isfinite(temperature)) {
        return dspark_draft_block(st, anchor_token, pos, stream);
    }
    /* Fast path (no full logits dump requested): route through CUDA-Graphed Top-Kd Leviathan drafter! */
    if (!d_draft_logits_out) {
        DSparkDraftSampleCfg cfg{};
        cfg.active           = 1u;
        cfg.target_temp      = temperature;
        cfg.target_top_p     = top_p;
        cfg.target_min_p     = 0.0f;
        cfg.target_top_k     = (top_k > 0) ? (uint32_t)top_k : 0u;
        cfg.seed             = rng_seed;
        cfg.counter          = 0ull;
        cfg.draft_tau        = 1.0f;
        cfg.slot_tau_slope   = 0.0f;
        cfg.draft_topk       = (top_k > 0 && (uint32_t)top_k < DSPARK_LEVIATHAN_MAX_K)
                               ? (uint32_t)top_k : DSPARK_LEVIATHAN_MAX_K;
        cfg.presence_penalty = 0.0f;
        cfg.apply_presence   = 0u;
        if (!dspark_draft_sampled(st, anchor_token, pos, &cfg, stream)) return false;
        if (d_draft_probs_out && st->d_draft_dists) {
            dspark_extract_draft_probs_kernel<<<1, 32, 0, stream>>>(
                d_draft_probs_out, st->d_draft_dists, DSPARK_NUM_DRAFT);
            return cudaGetLastError() == cudaSuccess;
        }
        return true;
    }

    const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)pos + (int64_t)DSPARK_MAX_COMMIT_STRIDE);
    if (!dspark_ensure_kv_mapped(st, 0u, end_pos, stream)) return false;
    if (!st->d_stoch_logits) {
        const size_t bytes = (size_t)st->cfg.unpadded_vocab_size * sizeof(float);
        if (cudaMalloc(&st->d_stoch_logits, bytes) != cudaSuccess) return false;
        st->gpu_bytes += bytes;
    }
    st->draft_dists_dirty = true;
    dspark_set_anchor_pos_kernel<<<1, 32, 0, stream>>>(st->d_params, anchor_token, pos);
    return enqueue_draft_pipeline(
        st, nullptr, true, temperature, rng_seed, d_draft_probs_out, stream,
        d_draft_logits_out, top_p, top_k);
}

const DSparkDraftDist* dspark_draft_dists_dev(const DSparkState* st) {
    return st ? st->d_draft_dists : nullptr;
}

bool dspark_draft_sampled_k(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    uint32_t num_draft,
    const DSparkDraftSampleCfg* cfg,
    cudaStream_t stream)
{
    if (!st || num_draft == 0u || num_draft > DSPARK_NUM_DRAFT) return false;
    const bool env_on = dspark_leviathan_env_cached().enabled;
    const bool is_stoch = env_on && (cfg != nullptr) && dspark_cfg_is_stochastic(*cfg);
    if (!is_stoch) {
        if (st->draft_dists_dirty && st->d_draft_dists) {
            dspark_clear_draft_dists_kernel<<<1, 256, 0, stream>>>(st->d_draft_dists, DSPARK_MAX_DRAFT);
            st->draft_dists_dirty = false;
        }
        return dspark_draft_block_k(st, anchor_token, pos, num_draft, stream);
    }

    const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)pos + (int64_t)DSPARK_MAX_COMMIT_STRIDE);
    if (!dspark_ensure_kv_mapped(st, 0u, end_pos, stream)) return false;

    const DSparkDraftSampleCfg norm_cfg = dspark_normalize_sample_cfg(*cfg);
    dspark_stage_sample_cfg1_kernel<<<1, 32, 0, stream>>>(norm_cfg, st->d_sample_cfgs);
    dspark_set_anchor_pos_kernel<<<1, 32, 0, stream>>>(st->d_params, anchor_token, pos);
    st->draft_dists_dirty = true;

    if (st->use_cuda_graph && stream != nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st == cudaStreamCaptureStatusNone) {
            if (st->graph_sampled_k_exec[num_draft]) {
                return cudaGraphLaunch(st->graph_sampled_k_exec[num_draft], stream) == cudaSuccess;
            }
            if (!st->graph_sampled_k_warmed[num_draft]) {
                const bool ok_warm = enqueue_draft_pipeline_sampled_b1(st, num_draft, stream);
                if (ok_warm) st->graph_sampled_k_warmed[num_draft] = true;
                return ok_warm;
            }
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                const bool ok_cap = enqueue_draft_pipeline_sampled_b1(st, num_draft, stream);
                const cudaError_t end_err = cudaStreamEndCapture(stream, &st->graph_sampled_k[num_draft]);
                if (ok_cap && end_err == cudaSuccess && st->graph_sampled_k[num_draft] &&
                    cudaGraphInstantiate(&st->graph_sampled_k_exec[num_draft], st->graph_sampled_k[num_draft], nullptr, nullptr, 0) == cudaSuccess) {
                    return cudaGraphLaunch(st->graph_sampled_k_exec[num_draft], stream) == cudaSuccess;
                }
                if (st->graph_sampled_k_exec[num_draft]) { cudaGraphExecDestroy(st->graph_sampled_k_exec[num_draft]); st->graph_sampled_k_exec[num_draft] = nullptr; }
                if (st->graph_sampled_k[num_draft])      { cudaGraphDestroy(st->graph_sampled_k[num_draft]);          st->graph_sampled_k[num_draft]      = nullptr; }
            }
        }
    }

    return enqueue_draft_pipeline_sampled_b1(st, num_draft, stream);
}

bool dspark_draft_sampled(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    const DSparkDraftSampleCfg* cfg,
    cudaStream_t stream)
{
    return dspark_draft_sampled_k(st, anchor_token, pos, DSPARK_NUM_DRAFT, cfg, stream);
}

bool dspark_draft_batch_k_sampled_device(
    DSparkState* st,
    uint32_t B,
    uint32_t num_draft,
    const uint32_t* d_slot_ids,
    const int32_t* d_anchor_tokens,
    const int32_t* d_start_positions,
    const DSparkDraftSampleCfg* d_sample_cfgs,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream)
{
    if (!st) return false;
    st->draft_dists_dirty = true;
    return enqueue_draft_pipeline_batch_k_sampled(
        st, B, num_draft, d_slot_ids, d_anchor_tokens, d_start_positions,
        d_sample_cfgs, d_out_draft_tokens_stride8, stream);
}

bool dspark_draft_batch_k_sampled(
    DSparkState* st,
    uint32_t B,
    uint32_t num_draft,
    const uint32_t* slot_ids,
    const int32_t* anchor_tokens,
    const int32_t* start_positions,
    const DSparkDraftSampleCfg* sample_cfgs,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream)
{
    if (!st || B == 0u || B > st->max_slots || num_draft == 0u || num_draft > DSPARK_NUM_DRAFT ||
        !slot_ids || !anchor_tokens || !start_positions || !d_out_draft_tokens_stride8) {
        return false;
    }

    const bool env_on = dspark_leviathan_env_cached().enabled;
    bool any_stoch = false;
    if (env_on && sample_cfgs != nullptr) {
        for (uint32_t i = 0u; i < B; ++i) {
            if (dspark_cfg_is_stochastic(sample_cfgs[i])) {
                any_stoch = true;
                break;
            }
        }
    }

    if (!any_stoch) {
        if (st->draft_dists_dirty && st->d_draft_dists) {
            const uint32_t total = B * DSPARK_MAX_DRAFT;
            dspark_clear_draft_dists_kernel<<<(total + 255u) / 256u, 256, 0, stream>>>(st->d_draft_dists, total);
            st->draft_dists_dirty = false;
        }
        return dspark_draft_block_batch_k(
            st, B, num_draft, slot_ids, anchor_tokens, start_positions,
            d_out_draft_tokens_stride8, stream);
    }

    if (B <= 32u) {
        DSparkBatchMeta32 meta{};
        DSparkSampleCfgMeta32 smeta{};
        for (uint32_t i = 0u; i < B; ++i) {
            if (slot_ids[i] >= st->max_slots) return false;
            const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)start_positions[i] + (int64_t)DSPARK_MAX_COMMIT_STRIDE);
            if (!dspark_ensure_kv_mapped(st, slot_ids[i], end_pos, stream)) return false;
            meta.slot_ids[i]  = slot_ids[i];
            meta.vals_a[i]    = anchor_tokens[i];
            meta.start_pos[i] = start_positions[i];
            smeta.cfgs[i]     = dspark_normalize_sample_cfg(sample_cfgs[i]);
        }
        dspark_stage_batch_meta_kernel<<<1, 32, 0, stream>>>(
            meta, B, st->d_batch_slots, st->d_batch_anchor, st->d_batch_pos);
        dspark_stage_sample_cfgs32_kernel<<<1, 32, 0, stream>>>(smeta, B, st->d_sample_cfgs);
    } else {
        std::vector<DSparkDraftSampleCfg> norm_cfgs(B);
        for (uint32_t i = 0u; i < B; ++i) {
            if (slot_ids[i] >= st->max_slots) return false;
            const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)start_positions[i] + (int64_t)DSPARK_MAX_COMMIT_STRIDE);
            if (!dspark_ensure_kv_mapped(st, slot_ids[i], end_pos, stream)) return false;
            norm_cfgs[i] = dspark_normalize_sample_cfg(sample_cfgs[i]);
        }
        cudaMemcpyAsync(st->d_batch_slots,  slot_ids,         (size_t)B * sizeof(uint32_t),            cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(st->d_batch_anchor, anchor_tokens,    (size_t)B * sizeof(int32_t),             cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(st->d_batch_pos,    start_positions,  (size_t)B * sizeof(int32_t),             cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(st->d_sample_cfgs,  norm_cfgs.data(), (size_t)B * sizeof(DSparkDraftSampleCfg),cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
    }

    st->draft_dists_dirty = true;

    if (st->use_cuda_graph && stream != nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st == cudaStreamCaptureStatusNone) {
            const uint32_t key = (B << 8) | num_draft;
            auto& entry = st->batch_sampled_graphs[key];
            if (entry.exec && entry.d_out == d_out_draft_tokens_stride8) {
                return cudaGraphLaunch(entry.exec, stream) == cudaSuccess;
            }
            if (!entry.warmed) {
                const bool ok_warm = enqueue_draft_pipeline_batch_k_sampled(
                    st, B, num_draft, st->d_batch_slots, st->d_batch_anchor, st->d_batch_pos,
                    st->d_sample_cfgs, d_out_draft_tokens_stride8, stream);
                if (ok_warm) entry.warmed = true;
                return ok_warm;
            }
            if (entry.exec)  { cudaGraphExecDestroy(entry.exec); entry.exec = nullptr; }
            if (entry.graph) { cudaGraphDestroy(entry.graph);    entry.graph = nullptr; }
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                const bool ok_cap = enqueue_draft_pipeline_batch_k_sampled(
                    st, B, num_draft, st->d_batch_slots, st->d_batch_anchor, st->d_batch_pos,
                    st->d_sample_cfgs, d_out_draft_tokens_stride8, stream);
                const cudaError_t end_err = cudaStreamEndCapture(stream, &entry.graph);
                if (ok_cap && end_err == cudaSuccess && entry.graph &&
                    cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0) == cudaSuccess) {
                    entry.d_out = d_out_draft_tokens_stride8;
                    return cudaGraphLaunch(entry.exec, stream) == cudaSuccess;
                }
                if (entry.exec)  { cudaGraphExecDestroy(entry.exec); entry.exec = nullptr; }
                if (entry.graph) { cudaGraphDestroy(entry.graph);    entry.graph = nullptr; }
            }
        }
    }

    return enqueue_draft_pipeline_batch_k_sampled(
        st, B, num_draft, st->d_batch_slots, st->d_batch_anchor, st->d_batch_pos,
        st->d_sample_cfgs, d_out_draft_tokens_stride8, stream);
}

DSparkDeviceParams* dspark_params_dev(DSparkState* st)         { return st ? st->d_params : nullptr; }
int32_t*            dspark_anchor_dev(DSparkState* st)         { return st ? &st->d_params->anchor_token : nullptr; }
int32_t*            dspark_pos_dev(DSparkState* st)            { return st ? &st->d_params->pos : nullptr; }
__nv_bfloat16*      dspark_f_rnn_dev(DSparkState* st)          { return st ? st->d_f_rnn : nullptr; }
const int32_t*      dspark_draft_out_dev(const DSparkState* st){ return st ? st->d_params->draft_out : nullptr; }

bool dspark_copy_drafts_to_host(
    DSparkState* st,
    int32_t host_out[DSPARK_NUM_DRAFT],
    cudaStream_t stream)
{
    if (!st || !host_out) return false;
    return cudaMemcpyAsync(host_out, st->d_params->draft_out,
                           DSPARK_NUM_DRAFT * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, stream) == cudaSuccess;
}

bool dspark_draft_block_chained16(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    cudaStream_t stream)
{
    if (!st) return false;
    const uint32_t end_pos = (uint32_t)std::max<int64_t>(0, (int64_t)pos + (int64_t)DSPARK_CHAINED_BLOCK_SIZE);
    if (!dspark_ensure_kv_mapped(st, 0u, end_pos, stream)) return false;
    dspark_set_anchor_pos_kernel<<<1, 32, 0, stream>>>(st->d_params, anchor_token, pos);
    return dspark_draft_block_chained16_device(st, stream);
}

bool dspark_draft_block_chained16_device(
    DSparkState* st,
    cudaStream_t stream)
{
    if (!st) return false;
    if (st->use_cuda_graph && st->graph_chained16_exec) {
        return cudaGraphLaunch(st->graph_chained16_exec, stream) == cudaSuccess;
    }
    return enqueue_draft_pipeline_chained16(st, stream);
}

const int32_t* dspark_chained16_out_dev(const DSparkState* st) {
    return st ? st->d_chained16_out : nullptr;
}

bool dspark_copy_chained16_to_host(
    DSparkState* st,
    int32_t host_out[DSPARK_CHAINED_BLOCK_SIZE],
    cudaStream_t stream)
{
    if (!st || !host_out) return false;
    return cudaMemcpyAsync(host_out, st->d_chained16_out,
                           DSPARK_CHAINED_BLOCK_SIZE * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, stream) == cudaSuccess;
}

} /* namespace inkling2 */
