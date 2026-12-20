/*
 * Bespoke SM121 CUDA Inference Engine for thinkingmachines/Inkling-2-Mini.
 *
 * Key architectural invariants:
 *   - 100% compile-time-specialized for Inkling-2-Mini (24 phys -> 48 logical layers,
 *     3x looped middle core L6..17 with MessageAttentionResidual & MessageGate,
 *     BlockAttentionResidual with normalized values, 40 sliding W=1024 + 8 full layers,
 *     static & dynamic k=4 short convolutions, zero RoPE + relative position bias + sinks,
 *     native NVFP4 L0..19 & MXFP8 L20..23 routed MoE 8/128, unpadded 200058 LM head).
 *   - 100% of hot weights, KV cache, and sconv states allocated via cudaMalloc (255 GB/s GB10).
 *   - Direct streaming load from model-00001-of-00001.safetensors (zero offline conversion).
 */

#include "core/steering_svec.h"
#include "core/suffix_draft.h"
#include "core/vmm_slab.h"
#include "dspark.h"
#include "inkling2_config.h"
#include "inkling2_dense_quant.h"
#include "inkling2_kernels.h"
#include "inkling2_lm_head_q2.h"
#include "inkling2_vision.h"
#include "sparkles_json.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace sparkles::ink2;

/* Compile-time ABI contract between Track 11C DSparkDraftDist and Track 11B Ink2DraftDist */
static_assert(inkling2::DSPARK_LEVIATHAN_MAX_K == sparkles::ink2::INK2_LEVIATHAN_MAX_K,
              "DSparkDraftDist / Ink2DraftDist max K mismatch");
static_assert(sizeof(inkling2::DSparkDraftDist) == sizeof(sparkles::ink2::Ink2DraftDist),
              "DSparkDraftDist / Ink2DraftDist size mismatch");
static_assert(alignof(inkling2::DSparkDraftDist) == alignof(sparkles::ink2::Ink2DraftDist),
              "DSparkDraftDist / Ink2DraftDist alignment mismatch");
static_assert(offsetof(inkling2::DSparkDraftDist, cand_id) == offsetof(sparkles::ink2::Ink2DraftDist, cand_id),
              "DSparkDraftDist / Ink2DraftDist cand_id offset mismatch");
static_assert(offsetof(inkling2::DSparkDraftDist, cand_prob) == offsetof(sparkles::ink2::Ink2DraftDist, cand_prob),
              "DSparkDraftDist / Ink2DraftDist cand_prob offset mismatch");
static_assert(offsetof(inkling2::DSparkDraftDist, k_eff) == offsetof(sparkles::ink2::Ink2DraftDist, k_eff),
              "DSparkDraftDist / Ink2DraftDist k_eff offset mismatch");
static_assert(offsetof(inkling2::DSparkDraftDist, chosen_tok) == offsetof(sparkles::ink2::Ink2DraftDist, chosen_tok),
              "DSparkDraftDist / Ink2DraftDist chosen_tok offset mismatch");
static_assert(offsetof(inkling2::DSparkDraftDist, chosen_prob) == offsetof(sparkles::ink2::Ink2DraftDist, chosen_prob),
              "DSparkDraftDist / Ink2DraftDist chosen_prob offset mismatch");

namespace {

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "Inkling2 CUDA error %s:%d: %s\n",                    \
                         __FILE__, __LINE__, cudaGetErrorString(err__));               \
            return false;                                                              \
        }                                                                              \
    } while (0)

struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0ull;
    uint64_t off_end   = 0ull;
};

struct SafetensorsReader {
    int fd = -1;
    uint64_t data_base = 0ull;
    std::unordered_map<std::string, TensorMeta> index;

    static bool keep_page_cache_enabled() {
        static const bool keep = []() {
            const char* env = std::getenv("SPARKLES_INKLING2_KEEP_PAGE_CACHE");
            return env && env[0] == '1';
        }();
        return keep;
    }

    void evict_page_cache_range(uint64_t file_offset, size_t nbytes) const {
#if defined(POSIX_FADV_DONTNEED)
        if (keep_page_cache_enabled() || fd < 0 || nbytes < 65536u) return;
        static const uint64_t kPageSize = []() -> uint64_t {
            long ps = ::sysconf(_SC_PAGESIZE);
            return (ps > 0) ? static_cast<uint64_t>(ps) : 4096ull;
        }();
        const uint64_t start = (file_offset + kPageSize - 1ull) & ~(kPageSize - 1ull);
        const uint64_t end   = (file_offset + (uint64_t)nbytes) & ~(kPageSize - 1ull);
        if (end > start) {
            (void)::posix_fadvise(fd, static_cast<off_t>(start),
                                  static_cast<off_t>(end - start), POSIX_FADV_DONTNEED);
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

    ~SafetensorsReader() {
        close_file();
    }

    bool open_file(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr, "Inkling2: cannot open %s\n", path.c_str());
            return false;
        }
        uint64_t hdr_len = 0ull;
        if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0ull || hdr_len > (128ull << 20)) {
            std::fprintf(stderr, "Inkling2: invalid safetensors header length\n");
            return false;
        }
        std::string hdr_json(hdr_len, '\0');
        size_t got = 0u;
        while (got < hdr_len) {
            ssize_t r = ::pread(fd, hdr_json.data() + got, hdr_len - got, (off_t)(8ull + got));
            if (r <= 0) return false;
            got += (size_t)r;
        }
        data_base = 8ull + hdr_len;

        sparkles::JsonValue root;
        std::string err;
        if (!sparkles::JsonParser::parse(hdr_json, root, &err) || !root.is_object()) {
            std::fprintf(stderr, "Inkling2: failed parsing safetensors JSON header: %s\n", err.c_str());
            return false;
        }
        for (const auto& kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            if (!kv.second.is_object()) continue;
            TensorMeta m;
            const auto* dt = kv.second.get("dtype");
            const auto* sh = kv.second.get("shape");
            const auto* of = kv.second.get("data_offsets");
            if (!dt || dt->type != sparkles::JsonValue::STRING || !of || of->type != sparkles::JsonValue::ARRAY || of->arr.size() != 2u) {
                continue;
            }
            m.dtype = dt->sval;
            if (sh && sh->type == sparkles::JsonValue::ARRAY) {
                for (const auto& sv : sh->arr) m.shape.push_back(sv.has_int64 ? sv.ival : (int64_t)sv.nval);
            }
            m.off_begin = of->arr[0].has_uint64 ? of->arr[0].uval : (uint64_t)of->arr[0].ival;
            m.off_end   = of->arr[1].has_uint64 ? of->arr[1].uval : (uint64_t)of->arr[1].ival;
            index.emplace(kv.first, std::move(m));
        }
        return true;
    }

    bool read_exact(uint64_t offset, void* dst, size_t nbytes) const {
        uint8_t* p = (uint8_t*)dst;
        size_t done = 0u;
        while (done < nbytes) {
            ssize_t r = ::pread(fd, p + done, nbytes - done, (off_t)(data_base + offset + done));
            if (r <= 0) return false;
            done += (size_t)r;
        }
        evict_page_cache_range(data_base + offset, nbytes);
        return true;
    }

    bool read_tensor_host(const std::string& name, std::vector<uint8_t>& buf, size_t max_bytes = 0u) const {
        auto it = index.find(name);
        if (it == index.end()) {
            std::fprintf(stderr, "Inkling2: missing tensor '%s'\n", name.c_str());
            return false;
        }
        size_t sz = (size_t)(it->second.off_end - it->second.off_begin);
        if (max_bytes > 0u && max_bytes < sz) sz = max_bytes;
        buf.resize(sz);
        return read_exact(it->second.off_begin, buf.data(), sz);
    }
};

struct CtrlWeights {
    __nv_bfloat16* down   = nullptr; /* [64, 4608] */
    __nv_bfloat16* forget = nullptr; /* [2304, 64] */
    __nv_bfloat16* gain   = nullptr; /* [2304, 64] */
};

struct PhysLayerWeights {
    bool is_full   = false;
    bool is_loop   = false;
    bool is_mxfp8  = false;
    Inkling2DenseMode dense_mode = INK2_DENSE_BF16;

    /* Attention projections (BF16 when dense_mode == INK2_DENSE_BF16) */
    __nv_bfloat16* wq_du          = nullptr; /* [3072, 2304] */
    __nv_bfloat16* wk_dv          = nullptr; /* [1024, 2304] */
    __nv_bfloat16* wv_dv          = nullptr; /* [1024, 2304] */
    __nv_bfloat16* wr_du          = nullptr; /* [384, 2304] */
    __nv_bfloat16* gate_attn      = nullptr; /* [3072, 2304] */
    __nv_bfloat16* wo_ud          = nullptr; /* [2304, 3072] */

    /* On-load quantized attention projections (FP8, NVFP4, or symmetric blk-128 INT8) */
    DenseFp8Weight   wq_fp8{}, wk_fp8{}, wv_fp8{}, wr_fp8{}, wgate_fp8{}, wo_fp8{};
    DenseNvfp4Weight wq_nvfp4{}, wk_nvfp4{}, wv_nvfp4{}, wr_nvfp4{}, wgate_nvfp4{}, wo_nvfp4{};
    DenseInt8Weight  wq_int8{}, wk_int8{}, wv_int8{}, wr_int8{}, wgate_int8{}, wo_int8{};

    __nv_bfloat16* attn_sink_proj = nullptr; /* [24, 2304] */
    __nv_bfloat16* rel_proj       = nullptr; /* [16, 1024] */
    __nv_bfloat16* q_clip_scale   = nullptr; /* [24, 128] */
    __nv_bfloat16* rel_clip_scale = nullptr; /* [24, 16] */

    /* Input & MLP norms (BF16) */
    __nv_bfloat16* attn_norm    = nullptr; /* sliding only */
    __nv_bfloat16* q_input_norm = nullptr; /* full only */
    __nv_bfloat16* k_input_norm = nullptr; /* full only */
    __nv_bfloat16* v_input_norm = nullptr; /* full only */
    __nv_bfloat16* mlp_norm     = nullptr; /* [2304] */

    /* Short convolutions */
    float*         attn_sconv   = nullptr; /* [2304, 4] FP32 */
    float*         mlp_sconv    = nullptr; /* [2304, 4] FP32 */
    float*         k_sconv_stat = nullptr; /* sliding: [1024, 4] FP32 */
    float*         v_sconv_stat = nullptr; /* sliding: [1024, 4] FP32 */
    __nv_bfloat16* k_sconv_sw   = nullptr; /* full: [4, 1024] BF16 */
    __nv_bfloat16* k_sconv_wp   = nullptr; /* full: [32, 2304] BF16 */
    __nv_bfloat16* v_sconv_sw   = nullptr; /* full: [4, 1024] BF16 */
    __nv_bfloat16* v_sconv_wp   = nullptr; /* full: [32, 2304] BF16 */

    /* AttnRes queries (FP32) */
    float* attn_res_q = nullptr; /* L>0: [2304] sliding or [3, 2304] full */
    float* mlp_res_q  = nullptr; /* [2304] */

    /* Loop controllers (L6..17 only): 0=q(attn), 1=k, 2=v, 3=mlp */
    CtrlWeights ctrl[4];

    /* MoE Router */
    __nv_bfloat16* router_w    = nullptr; /* [128, 2304] */
    float*         router_bias = nullptr; /* [128] FP32 */

    /* MoE Experts (NVFP4 if !is_mxfp8, MXFP8 if is_mxfp8) */
    uint8_t* w13        = nullptr;
    uint8_t* w13_scale  = nullptr;
    float*   w13_factor = nullptr; /* NVFP4 only: [128] */
    uint8_t* w2         = nullptr;
    uint8_t* w2_scale   = nullptr;
    float*   w2_factor  = nullptr; /* NVFP4 only: [128] */
};

struct LogicalLayerMap {
    uint32_t phys_idx = 0u;
    bool     is_full  = false;
    uint32_t sub_idx  = 0u; /* 0..7 if full, 0..39 if sliding */
};

/* Per-logical-layer sconv state offsets (in floats):
 *   k: 3*1024 = 3072, v: 3*1024 = 3072, attn: 3*2304 = 6912, mlp: 3*2304 = 6912 -> total 19968 floats */
static constexpr uint32_t SCONV_K_OFF      = 0u;
static constexpr uint32_t SCONV_V_OFF      = 3072u;
static constexpr uint32_t SCONV_ATTN_OFF   = 6144u;
static constexpr uint32_t SCONV_MLP_OFF    = 13056u;
static constexpr uint32_t SCONV_LAYER_FLOATS = 19968u;
static constexpr uint32_t SCONV_SLOT_FLOATS  = INK2_N_LOGICAL * SCONV_LAYER_FLOATS;

/* Per-logical-layer verify_in layout (BF16) for transactional batched sconv rollback:
 *   K[max_rows, 1024] @ 0, V[max_rows, 1024] @ 1024*max_rows,
 *   ATTN[max_rows, 2304] @ 2048*max_rows, MLP[max_rows, 2304] @ 4352*max_rows -> 6656*max_rows elems */
static constexpr uint32_t SCONV_VIN_ROW_ELEMS   = 6656u;

/* Per-logical-layer verify_in layout (BF16) for K_ver <= 16 slot-0 transactional sconv rollback:
 *   K[16,1024] @ 0, V[16,1024] @ 16384, ATTN[16,2304] @ 32768, MLP[16,2304] @ 69632 -> 106496 elems */
static constexpr uint32_t SCONV_K16_CAP         = 16u;
static constexpr uint32_t SCONV_K16_K_OFF       = 0u;
static constexpr uint32_t SCONV_K16_V_OFF       = 16u * 1024u;
static constexpr uint32_t SCONV_K16_ATTN_OFF    = 16u * 2048u;
static constexpr uint32_t SCONV_K16_MLP_OFF     = 16u * 4352u;
static constexpr uint32_t SCONV_K16_LAYER_ELEMS = 16u * 6656u;

/* Contiguous device/pinned output blocks for single-D2H zero-sync GPU greedy acceptance */
struct VerifyGreedyOut {
    int32_t  out_tokens[32u * 8u];
    uint32_t accept_lens[32u];
    uint32_t total_da[2u];
};

struct Slot0GreedyOut {
    int32_t  out_tokens[16u];
    uint32_t accept_len[1u];
    uint32_t total_da[2u];
};

/* Binary disk checkpoint header for --kv-disk-dir (INK2SKV1, 32 bytes little-endian) */
struct Ink2DiskPayloadHeader {
    char     magic[8];     /* "INK2SKV1" */
    uint32_t version;      /* 2 (dynamic pos-sized DSpark snapshot) */
    uint32_t token_len;
    uint64_t fingerprint;
    uint32_t num_pages;
    uint8_t  has_dspark;   /* 0 or 1 */
    uint8_t  kv_fp8;       /* 0 or 1 */
    uint16_t reserved;     /* 0 */
};
static_assert(sizeof(Ink2DiskPayloadHeader) == 32u, "Ink2DiskPayloadHeader must be 32 bytes");

static inline uint64_t fnv1a_mix_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

static inline uint64_t fnv1a_mix_bytes(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool hash_file_identity(const std::string& path, uint64_t& h) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    h = fnv1a_mix_u64(h, (uint64_t)st.st_size);
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    constexpr size_t CHUNK = 65536u;
    std::vector<uint8_t> buf(CHUNK);
    ssize_t r = ::pread(fd, buf.data(), CHUNK, 0);
    ::close(fd);
    if (r <= 0) return false;
    h = fnv1a_mix_bytes(h, buf.data(), (size_t)r);
    return true;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

} /* anonymous namespace */

struct Inkling2StateSnapshot {
    bool           kv_fp8                = false;
    bool           has_dspark            = false;
    bool           has_draft_vocab_state = false;
    bool           draft_vocab_latched   = false;
    uint32_t       saved_pos             = 0u;
    float*         d_sconv_state  = nullptr; /* [SCONV_SLOT_FLOATS] FP32 */
    __nv_bfloat16* d_swa_k        = nullptr; /* [40 * 1024 * 8 * 128] BF16 (when !kv_fp8) */
    __nv_bfloat16* d_swa_v        = nullptr; /* [40 * 1024 * 8 * 128] BF16 (when !kv_fp8) */
    __nv_fp8_e4m3* d_swa_k_fp8    = nullptr; /* [40 * 1024 * 8 * 128] FP8  (when kv_fp8) */
    __nv_fp8_e4m3* d_swa_v_fp8    = nullptr; /* [40 * 1024 * 8 * 128] FP8  (when kv_fp8) */
    __half*              d_swa_k_scale  = nullptr; /* [40 * 1024 * 8 * 4] FP16 g32 (when kv_fp8) */
    __half*              d_swa_v_scale  = nullptr; /* [40 * 1024 * 8 * 4] FP16 g32 (when kv_fp8) */
    std::vector<uint8_t> h_dspark_state;           /* dynamic actual-pos DSpark slot snapshot (host RAM) */
    uint32_t             dspark_kv_len  = 0u;      /* pos encoded inside h_dspark_state */
};

struct Inkling2Engine {
    static constexpr uint32_t MAX_DECODE_GRAPH_B = 32u;
    static constexpr uint32_t MAX_VERIFY_SLOTS   = 32u;
    static constexpr uint32_t MAX_VERIFY_ROWS    = 128u;
    static constexpr uint32_t PRESENCE_WORDS     = (INK2_VOCAB_UNPADDED + 31u) / 32u;
    static constexpr size_t   CUBLAS_WS_BYTES    = 32u * 1024u * 1024u;

    Inkling2RuntimeOptions opts{};
    uint64_t               weight_identity_hash = 0ull;
    cudaStream_t           stream = nullptr;
    cublasHandle_t         cublas = nullptr;
    void*                  d_cublas_ws = nullptr;
    std::atomic<size_t>    gpu_alloc_bytes{0u};
    std::vector<void*>     gpu_allocs;

    /* Zero-lcuda VMM demand-paged backing slabs for Full Paged KV & SWA Ring KV */
    std::vector<std::unique_ptr<sparkles::VmmSlab>> kv_vmm_slabs;
    std::vector<sparkles::VmmSlab*>                 full_kv_data_slabs;
    std::vector<sparkles::VmmSlab*>                 full_kv_scale_slabs;
    std::vector<sparkles::VmmSlab*>                 swa_kv_data_slabs;
    std::vector<sparkles::VmmSlab*>                 swa_kv_scale_slabs;
    bool                  kv_vmm_active         = false;
    uint32_t              full_kv_mapped_pages  = 0u;
    uint32_t              swa_kv_mapped_slots   = 0u;
    uint64_t              kv_vmm_reserved_bytes = 0ull;
    std::atomic<uint64_t> kv_vmm_mapped_bytes{0ull};

    /* Mutually-exclusive prefill/decode phase workspace arena (256B-aligned overlay) */
    uint8_t*              d_phase_arena         = nullptr;
    size_t                phase_arena_bytes     = 0u;

    LogicalLayerMap log_map[INK2_N_LOGICAL];

    /* Global weights (cudaMalloc) */
    __nv_bfloat16* d_embed       = nullptr; /* [201024, 2304] */
    __nv_bfloat16* d_embed_norm  = nullptr; /* [2304] */
    __nv_bfloat16* d_final_norm  = nullptr; /* [2304] */
    __nv_bfloat16*  d_unembed      = nullptr; /* [200058, 2304] BF16 (when BF16 unembed or DSpark BF16 borrow) */
    DenseFp8Weight  d_unembed_fp8{};          /* [200058, 2304] FP8  (when unembed_is_fp8) */
    DenseInt8Weight d_unembed_int8{};         /* [200058, 2304] INT8 (when unembed_is_int8) */
    Ink2Q2LmHead    q2_lm_head{};             /* Exact 2-stage Q2 greedy target lm_head (100% exact + GPU fallback) */
    bool            unembed_is_fp8  = false;
    bool            unembed_is_int8 = false;
    __nv_bfloat16*  d_deq_scratch   = nullptr; /* [3072 * 2304] L2-hot BF16 dequant scratch (when dense_mode != BF16) */
    float*         d_output_res_q = nullptr; /* [2304] FP32 */
    float*         d_msg_queries  = nullptr; /* [12, 4, 2304] FP32 */
    PhysLayerWeights layers[INK2_N_PHYS];

    /* KV Cache (BF16 when !opts.kv_fp8, Group-32 FP8 E4M3 + 4x FP16 scales when opts.kv_fp8) & sconv States */
    uint32_t kv_pool_pages     = 0u;
    uint32_t max_pages_per_seq = 0u;
    __nv_bfloat16* d_full_k       = nullptr; /* [kv_pool_pages, 8, 16, 8, 128] BF16 */
    __nv_bfloat16* d_full_v       = nullptr;
    __nv_bfloat16* d_swa_k        = nullptr; /* [max_batch, 40, 1024, 8, 128] BF16 */
    __nv_bfloat16* d_swa_v        = nullptr;
    __nv_fp8_e4m3* d_full_k_fp8   = nullptr; /* [kv_pool_pages, 8, 16, 8, 128] FP8 */
    __nv_fp8_e4m3* d_full_v_fp8   = nullptr;
    __half*        d_full_k_scale = nullptr; /* [kv_pool_pages, 8, 16, 8, 4] FP16 g32 */
    __half*        d_full_v_scale = nullptr;
    __nv_fp8_e4m3* d_swa_k_fp8    = nullptr; /* [max_batch, 40, 1024, 8, 128] FP8 */
    __nv_fp8_e4m3* d_swa_v_fp8    = nullptr;
    __half*        d_swa_k_scale  = nullptr; /* [max_batch, 40, 1024, 8, 4] FP16 g32 */
    __half*        d_swa_v_scale  = nullptr;
    float*         d_sconv        = nullptr; /* [max_batch, SCONV_SLOT_FLOATS] */

    int32_t* d_page_tables = nullptr; /* [max_batch, max_pages_per_seq] */
    std::vector<uint32_t> h_session_pos;
    std::vector<int32_t>  h_page_tables;

    /* Scratch buffers sized for max_M = max(prefill_chunk, max_batch) */
    uint32_t max_M = 1u;
    int32_t*       d_tok_in        = nullptr; /* [max_M] */
    uint32_t*      d_pos_in        = nullptr; /* [max_M] */
    uint32_t*      d_slot_in       = nullptr; /* [max_M] */
    int32_t*       d_tok_out       = nullptr; /* [max_M] */
    uint32_t*      d_seg_slot      = nullptr; /* [max_batch] ragged prefill metadata */
    uint32_t*      d_seg_start_m   = nullptr; /* [max_batch] */
    uint32_t*      d_seg_len       = nullptr; /* [max_batch] */
    uint32_t*      d_seg_start_pos = nullptr; /* [max_batch] */
    uint32_t*      d_tok_seg       = nullptr; /* [max_M] */
    uint32_t*      d_tok_local_idx = nullptr; /* [max_M] */
    __nv_bfloat16* d_ragged_out_h  = nullptr; /* [max_batch, H] compact gather for ragged unembed */

    /* Block residual state slots [max_M, H] BF16:
     *   b0 (pre-L0), b1 (pre-L6), b2 (pre-L12), b3 (pre-L18), plus prev_b2 & prev_h18 & pre_loop_h */
    __nv_bfloat16* d_h_cur      = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_h_next     = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_b0         = nullptr;
    __nv_bfloat16* d_b1         = nullptr;
    __nv_bfloat16* d_b2         = nullptr;
    __nv_bfloat16* d_b3         = nullptr;
    __nv_bfloat16* d_pre_loop_h = nullptr;
    __nv_bfloat16* d_prev_b2    = nullptr;
    __nv_bfloat16* d_prev_h18   = nullptr;

    float*         d_res_f32    = nullptr; /* [max_M, H] */
    float*         d_attn_in    = nullptr; /* [3, max_M, H] FP32 */
    float*         d_mlp_in     = nullptr; /* [max_M, H] FP32 */
    float*         d_msgs       = nullptr; /* [4, max_M, H] FP32 */
    float*         d_gate_out   = nullptr; /* [max_M, H] FP32 */
    __nv_bfloat16* d_cat_normed = nullptr; /* [max_M, 2*H] BF16 */
    float*         d_gate_z     = nullptr; /* [max_M, 64] FP32 */

    __nv_bfloat16* d_q_normed   = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_k_normed   = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_v_normed   = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_q_proj     = nullptr; /* [max_M, 3072] */
    __nv_bfloat16* d_q_ready    = nullptr; /* [max_M, 3072] */
    __nv_bfloat16* d_k_proj     = nullptr; /* [max_M, 1024] */
    __nv_bfloat16* d_k_conv     = nullptr; /* [max_M, 1024] */
    __nv_bfloat16* d_v_proj     = nullptr; /* [max_M, 1024] */
    __nv_bfloat16* d_v_conv     = nullptr; /* [max_M, 1024] */
    float*         d_dyn_w      = nullptr; /* [max_M, 32] */
    __nv_bfloat16* d_r_proj     = nullptr; /* [max_M, 384] */
    __nv_bfloat16* d_r_ready    = nullptr; /* [max_M, 384] */
    __nv_bfloat16* d_rel_logits = nullptr; /* [max_M, 24, 1024] */
    float*         d_sinks      = nullptr; /* [max_M, 24] */
    __nv_bfloat16* d_attn_gate  = nullptr; /* [max_M, 3072] */
    __nv_bfloat16* d_attn_out   = nullptr; /* [max_M, 3072] */
    __nv_bfloat16* d_wo_out     = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_attn_conv  = nullptr; /* [max_M, H] */
    uint8_t*       d_nvfp4_act_scratch = nullptr; /* [dense_act_2term_bytes(max_M, 3072)] in d_phase_arena */
    uint32_t*      d_nvfp4_bn_done     = nullptr; /* [ceil(max_M/128)] in d_phase_arena */
    uint8_t*       d_mxfp8_act_scratch = nullptr; /* [mxfp8_dense_act_bytes(max_M, 3072)] in d_phase_arena */
    uint32_t*      d_mxfp8_bn_done     = nullptr; /* [ceil(max_M/128)] in d_phase_arena */

    __nv_bfloat16* d_mlp_normed = nullptr; /* [max_M, H] */
    float*         d_r_scores   = nullptr; /* [max_M, 128] */
    float*         d_r_biased   = nullptr; /* [max_M, 128] */
    int32_t*       d_top_idx    = nullptr; /* [max_M, 8] */
    float*         d_top_w      = nullptr; /* [max_M, 8] */
    __nv_bfloat16* d_moe_act    = nullptr; /* [max_M, 8, 1152] */
    __nv_bfloat16* d_moe_out    = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_mlp_conv   = nullptr; /* [max_M, H] */

    float*         d_logits     = nullptr; /* [max_batch_logits, 200058] */
    float*         d_argmax_v   = nullptr; /* [max_batch_logits, 64] */
    int32_t*       d_argmax_i   = nullptr; /* [max_batch_logits, 64] */
    uint32_t       max_logits_M = 0u;

    /* Captured CUDA Graph caches for decode (B=1..32), tap-maintaining K=1 decode (B=1..32),
     * and single-wave verify keyed by (B, k_idx: 0=>K=4, 1=>K=8, is_greedy) */
    cudaGraph_t     decode_greedy_graph[MAX_DECODE_GRAPH_B + 1u]      = {};
    cudaGraphExec_t decode_greedy_exec[MAX_DECODE_GRAPH_B + 1u]       = {};
    bool            decode_greedy_failed[MAX_DECODE_GRAPH_B + 1u]     = {};
    cudaGraph_t     decode_logits_graph[MAX_DECODE_GRAPH_B + 1u]      = {};
    cudaGraphExec_t decode_logits_exec[MAX_DECODE_GRAPH_B + 1u]       = {};
    bool            decode_logits_failed[MAX_DECODE_GRAPH_B + 1u]     = {};
    cudaGraph_t     decode_taps_greedy_graph[MAX_DECODE_GRAPH_B + 1u] = {};
    cudaGraphExec_t decode_taps_greedy_exec[MAX_DECODE_GRAPH_B + 1u]  = {};
    bool            decode_taps_greedy_failed[MAX_DECODE_GRAPH_B + 1u]= {};
    cudaGraph_t     decode_taps_logits_graph[MAX_DECODE_GRAPH_B + 1u] = {};
    cudaGraphExec_t decode_taps_logits_exec[MAX_DECODE_GRAPH_B + 1u]  = {};
    bool            decode_taps_logits_failed[MAX_DECODE_GRAPH_B + 1u]= {};

    /* Separate steered decode CUDA Graph caches (zero guard overhead on unsteered batches!) */
    cudaGraph_t     decode_steer_greedy_graph[MAX_DECODE_GRAPH_B + 1u]      = {};
    cudaGraphExec_t decode_steer_greedy_exec[MAX_DECODE_GRAPH_B + 1u]       = {};
    bool            decode_steer_greedy_failed[MAX_DECODE_GRAPH_B + 1u]     = {};
    cudaGraph_t     decode_steer_logits_graph[MAX_DECODE_GRAPH_B + 1u]      = {};
    cudaGraphExec_t decode_steer_logits_exec[MAX_DECODE_GRAPH_B + 1u]       = {};
    bool            decode_steer_logits_failed[MAX_DECODE_GRAPH_B + 1u]     = {};
    cudaGraph_t     decode_steer_taps_greedy_graph[MAX_DECODE_GRAPH_B + 1u] = {};
    cudaGraphExec_t decode_steer_taps_greedy_exec[MAX_DECODE_GRAPH_B + 1u]  = {};
    bool            decode_steer_taps_greedy_failed[MAX_DECODE_GRAPH_B + 1u]= {};
    cudaGraph_t     decode_steer_taps_logits_graph[MAX_DECODE_GRAPH_B + 1u] = {};
    cudaGraphExec_t decode_steer_taps_logits_exec[MAX_DECODE_GRAPH_B + 1u]  = {};
    bool            decode_steer_taps_logits_failed[MAX_DECODE_GRAPH_B + 1u]= {};

    cudaGraph_t     verify_greedy_graph[MAX_VERIFY_SLOTS + 1u][2]  = {};
    cudaGraphExec_t verify_greedy_exec[MAX_VERIFY_SLOTS + 1u][2]   = {};
    bool            verify_greedy_failed[MAX_VERIFY_SLOTS + 1u][2] = {};
    cudaGraph_t     verify_logits_graph[MAX_VERIFY_SLOTS + 1u][2]  = {};
    cudaGraphExec_t verify_logits_exec[MAX_VERIFY_SLOTS + 1u][2]   = {};
    bool            verify_logits_failed[MAX_VERIFY_SLOTS + 1u][2] = {};

    /* Dedicated B=1 variable-depth verify CUDA Graphs (K_ver in {2, 3, 4, 6, 8}) */
    static constexpr uint32_t MAX_SLOT0_ADAPT_K = 8u;
    cudaGraph_t     verify_slot0_k_greedy_graph[MAX_SLOT0_ADAPT_K + 1u]  = {};
    cudaGraphExec_t verify_slot0_k_greedy_exec[MAX_SLOT0_ADAPT_K + 1u]   = {};
    bool            verify_slot0_k_greedy_failed[MAX_SLOT0_ADAPT_K + 1u] = {};
    cudaGraph_t     verify_slot0_k_logits_graph[MAX_SLOT0_ADAPT_K + 1u]  = {};
    cudaGraphExec_t verify_slot0_k_logits_exec[MAX_SLOT0_ADAPT_K + 1u]   = {};
    bool            verify_slot0_k_logits_failed[MAX_SLOT0_ADAPT_K + 1u] = {};

    /* Dedicated CUDA-Graphed K_ver=16 slot-0 greedy verify (SuffixIndex + Chained-16 DSpark) */
    cudaGraph_t           verify_slot0_k16_graph  = nullptr;
    cudaGraphExec_t       verify_slot0_k16_exec   = nullptr;
    bool                  verify_slot0_k16_failed = false;
    bool                  in_warmup_capture       = false;
    std::atomic<uint64_t> lazy_graph_captures{0ull};

    /* Per-physical-slot Zero-VRAM SuffixIndex + observation cursors & slot-0 adaptive DSpark state */
    std::vector<sparkles::SuffixIndex> slot_suffix_idx;
    std::vector<uint32_t>              slot_suffix_next_pos;
    std::vector<int32_t>               slot_suffix_last_tok;
    uint32_t                           slot0_consec_full7      = 0u;
    uint32_t                           slot0_consec_full_adapt = 0u;
    uint32_t                           slot0_adapt_rounds      = 0u;
    uint32_t                           slot0_cur_k_ver         = 8u;
    uint32_t                           slot0_low_probe_ctr     = 0u;
    float                              slot0_alpha_ema         = 0.72f;
    uint64_t                           slot0_suffix_cycles     = 0ull;
    uint64_t                           slot0_chained16_cycles  = 0ull;

    /* Zero-D2H GPU presence_penalty bitset & reusable sampling param staging */
    uint32_t*              d_presence_bits       = nullptr; /* [max_batch * INK2_PRESENCE_WORDS] */
    uint32_t*              d_all_slot_ids        = nullptr; /* [max_batch] constant [0..max_batch-1] */
    uint32_t*              d_presence_slot_ids   = nullptr; /* [max_batch] reusable slot staging */
    uint8_t*               d_presence_reset_flags= nullptr; /* [max_batch] reusable reset flags */
    uint32_t*              h_presence_slot_pin   = nullptr; /* pinned [max_batch] */
    uint8_t*               h_presence_flag_pin   = nullptr; /* pinned [max_batch] */
    Ink2GpuSamplingParam*  d_sample_params       = nullptr; /* [max_batch] */
    Ink2GpuSamplingParam*  h_sample_params_pin   = nullptr; /* pinned [max_batch] */

    /* Runtime .svec activation steering (num_layers=48, H=2304) */
    Ink2SteerBank                             h_steer_bank{};
    Ink2SteerBank*                            d_steer_bank          = nullptr;
    Ink2SlotSteeringDev*                      d_slot_steering       = nullptr; /* [max_batch] */
    Ink2SlotSteeringDev*                      h_slot_steer_pin      = nullptr; /* pinned [max_batch] */
    Ink2SlotSteeringDev                       h_slot_steer_decode[MAX_DECODE_GRAPH_B]  = {};
    Ink2SlotSteeringDev                       h_slot_steer_prefill[MAX_DECODE_GRAPH_B] = {};
    std::vector<sparkles::SteeringVectorInfo> steer_vec_infos;
    bool                                      steer_bank_ready      = false;
    bool                                      slot_steer_dirty      = false;
    bool                                      slot_steer_is_prefill = false;

    /* Slot-0 K_ver=16 transactional scratch buffers (~12.5 MiB total) */
    __nv_bfloat16*        d_k16_sconv_in         = nullptr; /* [48, 16 * 6656] BF16 */
    __nv_bfloat16*        d_k16_swa_k            = nullptr; /* [40, 16, 1024] BF16 */
    __nv_bfloat16*        d_k16_swa_v            = nullptr; /* [40, 16, 1024] BF16 */
    __nv_bfloat16*        d_k16_taps_packed      = nullptr; /* [16, 4, H] BF16 */
    int32_t*              d_k16_draft_toks       = nullptr; /* [16] INT32 */
    uint32_t*             d_k16_base_pos         = nullptr; /* [1] UINT32 */
    uint32_t*             d_k16_accept_len       = nullptr; /* [1] UINT32 */
    uint32_t*             d_k16_max_emit         = nullptr; /* [1] UINT32 */
    Slot0GreedyOut*       d_slot0_greedy_out     = nullptr; /* device single-D2H greedy accept out */
    Slot0GreedyOut*       h_slot0_greedy_out_pin = nullptr; /* pinned host mirror */

    static inline bool has_presence_penalty(const Inkling2SamplingParams* sp) {
        return sp != nullptr && std::isfinite(sp->presence_penalty) && sp->presence_penalty != 0.0f;
    }

    /* Strict Q2 greedy eligibility gate: honors sparkles::sm121::lm_head_q2::can_use_q2_greedy_screen
     * so Q2 NEVER runs on T > 0, logprobs, echo=true, logit_bias, or presence_penalty != 0. */
    static inline bool is_strict_fast_greedy(const Inkling2SamplingParams* sp) {
        if (!sp) {
            return ink2_q2_can_use_greedy_screen(0.0f, false, false, false, false);
        }
        return ink2_q2_can_use_greedy_screen(
            sp->temperature,
            /*need_logprobs=*/false,
            /*echo=*/false,
            /*has_logit_bias=*/false,
            has_presence_penalty(sp));
    }

    void clear_presence_slot_gpu(uint32_t sess) {
        if (!d_presence_bits || !d_all_slot_ids || sess >= opts.max_batch) return;
        launch_presence_clear_slots(d_presence_bits, INK2_PRESENCE_WORDS,
                                    d_all_slot_ids + sess, nullptr, 1u, stream);
    }

    void clear_presence_batch_resets_gpu(uint32_t B, const uint32_t* slot_ids,
                                         const Inkling2SamplingParams* sp) {
        if (!d_presence_bits || !sp || B == 0u) return;
        bool any_reset = false;
        for (uint32_t b = 0u; b < B; ++b) {
            if (sp[b].presence_reset) { any_reset = true; break; }
        }
        if (!any_reset) return;
        for (uint32_t b = 0u; b < B; ++b) {
            h_presence_slot_pin[b] = slot_ids[b];
            h_presence_flag_pin[b] = sp[b].presence_reset ? 1u : 0u;
        }
        cudaMemcpyAsync(d_presence_slot_ids, h_presence_slot_pin, B * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_presence_reset_flags, h_presence_flag_pin, B * sizeof(uint8_t),
                        cudaMemcpyHostToDevice, stream);
        launch_presence_clear_slots(d_presence_bits, INK2_PRESENCE_WORDS,
                                    d_presence_slot_ids, d_presence_reset_flags, B, stream);
    }

    Ink2GpuSamplingParam make_gpu_sampling_param(uint32_t slot_id,
                                                 const Inkling2SamplingParams* sp,
                                                 uint64_t counter_stride = 1ull) {
        Ink2GpuSamplingParam gp{};
        gp.temperature      = sp ? sp->temperature : 0.0f;
        gp.top_p            = sp ? sp->top_p : 1.0f;
        gp.min_p            = sp ? sp->min_p : 0.0f;
        gp.presence_penalty = (sp && std::isfinite(sp->presence_penalty)) ? sp->presence_penalty : 0.0f;
        gp.top_k            = sp ? sp->top_k : 0u;
        gp.slot_id          = slot_id;
        const uint64_t base_ctr = sp ? (sp->counter * counter_stride) : 0ull;
        if (sp && sp->seed != 0ull) {
            gp.seed    = sp->seed;
            gp.counter = base_ctr;
        } else {
            gp.seed    = splitmix64(0x9e3779b97f4a7c15ull ^
                                    ((uint64_t)(slot_id + 1u) * 0x94d049bb133111ebull) ^
                                    (++dspark_rng_counter * 0xd1b54a32d192ed03ull));
            gp.counter = base_ctr;
        }
        gp.presence_reset = (sp && sp->presence_reset) ? 1u : 0u;
        return gp;
    }

    inkling2::DSparkDraftSampleCfg make_dspark_sample_cfg(uint32_t slot_id,
                                                          const Inkling2SamplingParams* sp,
                                                          const Ink2GpuSamplingParam& gp) const {
        const inkling2::DSparkLeviathanEnvConfig env = inkling2::dspark_get_leviathan_env_config();
        inkling2::DSparkDraftSampleCfg cfg{};
        const bool slot_stoch = (sp != nullptr && sp->temperature > 0.0f &&
                                 std::isfinite(sp->temperature) && sp->top_k != 1u);
        cfg.active           = (env.enabled && slot_stoch) ? 1u : 0u;
        cfg.target_temp      = gp.temperature;
        cfg.target_top_p     = gp.top_p;
        cfg.target_min_p     = gp.min_p;
        cfg.target_top_k     = gp.top_k;
        cfg.seed             = gp.seed;
        cfg.counter          = gp.counter;
        cfg.draft_tau        = env.draft_tau;
        cfg.slot_tau_slope   = env.slot_tau_slope;
        cfg.draft_topk       = env.draft_topk;
        cfg.presence_penalty = gp.presence_penalty;
        cfg.presence_slot    = slot_id;
        cfg.presence_words   = INK2_PRESENCE_WORDS;
        cfg.apply_presence   = env.apply_presence ? 1u : 0u;
        /* When presence_reset is set for this wave, step 0 sees an empty prior bitset while
         * steps 1..K-1 still apply within-wave progressive presence via prev_drafts. */
        cfg.d_presence_bits  = (sp && sp->presence_reset) ? nullptr : d_presence_bits;
        return cfg;
    }

    bool is_slot_steered(uint32_t sess, bool for_prefill) const {
        if (!steer_bank_ready || sess >= opts.max_batch || sess >= MAX_DECODE_GRAPH_B) return false;
        const Ink2SlotSteeringDev& c = for_prefill ? h_slot_steer_prefill[sess] : h_slot_steer_decode[sess];
        return c.active != 0u && c.vector_id >= 0 && (c.proj_scale != 0.0f || c.add_scale != 0.0f);
    }

    bool sync_slot_steering_async(uint32_t n_slots, const uint32_t* slots, bool for_prefill) {
        if (!steer_bank_ready || !d_slot_steering || !h_slot_steer_pin || n_slots == 0u) return false;
        bool any_active = false;
        for (uint32_t i = 0u; i < n_slots; ++i) {
            const uint32_t s = slots ? slots[i] : 0u;
            if (is_slot_steered(s, for_prefill)) {
                any_active = true;
                break;
            }
        }
        if (!any_active) return false;
        if (slot_steer_dirty || (slot_steer_is_prefill != for_prefill)) {
            const uint32_t n = std::min(opts.max_batch, MAX_DECODE_GRAPH_B);
            const Ink2SlotSteeringDev* src = for_prefill ? h_slot_steer_prefill : h_slot_steer_decode;
            std::memcpy(h_slot_steer_pin, src, (size_t)n * sizeof(Ink2SlotSteeringDev));
            cudaMemcpyAsync(d_slot_steering, h_slot_steer_pin,
                            (size_t)n * sizeof(Ink2SlotSteeringDev), cudaMemcpyHostToDevice, stream);
            slot_steer_dirty      = false;
            slot_steer_is_prefill = for_prefill;
        }
        return true;
    }

    void reset_slot_suffix_state(uint32_t sess) {
        if (sess < slot_suffix_idx.size()) {
            slot_suffix_idx[sess].reset();
            slot_suffix_next_pos[sess] = 0u;
            slot_suffix_last_tok[sess] = -1;
        }
        if (sess == 0u) slot0_consec_full7 = 0u;
    }

    void observe_slot_suffix_cur(uint32_t sess, uint32_t base_pos, int32_t cur_tok) {
        if (!opts.use_suffix || sess >= slot_suffix_idx.size()) return;
        if (slot_suffix_next_pos[sess] != base_pos + 1u || slot_suffix_last_tok[sess] != cur_tok) {
            slot_suffix_idx[sess].append_one((int)base_pos, cur_tok);
            slot_suffix_next_pos[sess] = base_pos + 1u;
            slot_suffix_last_tok[sess] = cur_tok;
        }
    }

    void observe_slot_suffix_emitted(uint32_t sess, uint32_t base_pos, const int32_t* emitted, uint32_t emit_cnt) {
        if (!opts.use_suffix || sess >= slot_suffix_idx.size() || emit_cnt == 0u || !emitted) return;
        slot_suffix_idx[sess].append((int)(base_pos + 1u), emitted, emit_cnt);
        slot_suffix_next_pos[sess] = base_pos + 1u + emit_cnt;
        slot_suffix_last_tok[sess] = emitted[emit_cnt - 1u];
    }

    /* Reversible adaptive batched speculation (B >= 8): rolling EMA of emitted tok/slot + probe counter */
    float           batch_spec_ema_emit  = 3.5f;
    uint32_t        batch_spec_probe_ctr = 0u;

    /* Per-slot dynamic draft vocab shortlist safety gating (ZERO extra CUDA graphs!) */
    struct SlotDraftVocabState {
        bool  prompt_latched = false;
        bool  escalated      = false;
        float oov_ewma       = 0.0f;
    };
    std::vector<SlotDraftVocabState> slot_draft_vocab;
    uint32_t                         draft_vocab_base_limit  = INK2_VOCAB_UNPADDED;
    bool                             draft_vocab_gating_on   = false;
    uint32_t                         last_dspark_v_limit     = INK2_VOCAB_UNPADDED;
    uint64_t                         draft_vocab_escalations = 0ull;
    const uint32_t*                  dspark_tok_to_rank_tbl  = nullptr;
    bool                             dspark_has_perm         = false;

    inline bool is_draft_vocab_oov(int32_t tok) const {
        if (!draft_vocab_gating_on || tok < 0) return false;
        const uint32_t ut = (uint32_t)tok;
        if (ut >= INK2_VOCAB_UNPADDED) return false;
        if (dspark_has_perm && dspark_tok_to_rank_tbl) {
            return dspark_tok_to_rank_tbl[ut] >= draft_vocab_base_limit;
        }
        return (ut >= draft_vocab_base_limit) && (ut < inkling2::DSPARK_SPECIAL_TAIL_START);
    }

    void reset_slot_draft_vocab(uint32_t sess) {
        if (sess < slot_draft_vocab.size()) {
            slot_draft_vocab[sess] = SlotDraftVocabState{};
        }
    }

    void latch_slot_draft_vocab_prompt(uint32_t sess) {
        if (!draft_vocab_gating_on || sess >= slot_draft_vocab.size()) return;
        SlotDraftVocabState& st = slot_draft_vocab[sess];
        if (!st.escalated) ++draft_vocab_escalations;
        st.prompt_latched = true;
        st.escalated      = true;
    }

    void observe_slot_draft_vocab_prompt(uint32_t sess, const int32_t* tokens, uint32_t count) {
        if (!draft_vocab_gating_on || !tokens || count == 0u || sess >= slot_draft_vocab.size()) return;
        if (slot_draft_vocab[sess].prompt_latched) return;
        for (uint32_t i = 0u; i < count; ++i) {
            if (is_draft_vocab_oov(tokens[i])) {
                latch_slot_draft_vocab_prompt(sess);
                break;
            }
        }
    }

    void observe_slot_draft_vocab_output(uint32_t sess, const int32_t* tokens, uint32_t count) {
        if (!draft_vocab_gating_on || !tokens || count == 0u || sess >= slot_draft_vocab.size()) return;
        SlotDraftVocabState& st = slot_draft_vocab[sess];
        for (uint32_t i = 0u; i < count; ++i) {
            const int32_t tok = tokens[i];
            if (tok < 0 || (uint32_t)tok >= inkling2::DSPARK_SPECIAL_TAIL_START) continue;
            const float oov = is_draft_vocab_oov(tok) ? 1.0f : 0.0f;
            if (!st.escalated) {
                st.oov_ewma = 0.80f * st.oov_ewma + 0.20f * oov;
                if (st.oov_ewma > 0.38f) {
                    st.escalated = true;
                    st.oov_ewma  = std::max(st.oov_ewma, 0.45f);
                    ++draft_vocab_escalations;
                }
            } else {
                st.oov_ewma = 0.975f * st.oov_ewma + 0.025f * oov;
                if (!st.prompt_latched && st.oov_ewma < 0.03f) {
                    st.escalated = false;
                }
            }
        }
    }

    bool sync_dspark_vocab_limit(uint32_t B, const uint32_t* slot_ids) {
        if (!dspark) return true;
        uint32_t wave_limit = draft_vocab_gating_on ? draft_vocab_base_limit : INK2_VOCAB_UNPADDED;
        if (draft_vocab_gating_on) {
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t s = slot_ids ? slot_ids[b] : 0u;
                if (s < slot_draft_vocab.size() && slot_draft_vocab[s].escalated) {
                    wave_limit = INK2_VOCAB_UNPADDED;
                    break;
                }
            }
        }
        if (wave_limit != last_dspark_v_limit) {
            if (!inkling2::dspark_set_vocab_limit(dspark, wave_limit, stream)) {
                return false;
            }
            last_dspark_v_limit = wave_limit;
        }
        return true;
    }

    /* Native SM121 Inkling-2-Mini Vision Encoder (opt-in BF16 / FP8) */
    Inkling2VisionEncoder* vision = nullptr;

    /* Multi-Slot Batched DSpark Block-8 RNN speculative drafter & transactional rollback buffers */
    inkling2::DSparkState* dspark = nullptr;
    uint64_t               dspark_base_gpu_bytes = 0ull;
    uint32_t               max_verify_slots = 1u; /* min(max_batch, 32) */
    uint32_t               max_verify_rows  = 8u; /* min(max_batch * 8, 128): 16*8 == 32*4 == 128 */
    std::vector<bool>      dspark_slot_valid;
    std::vector<uint32_t>  dspark_slot_pos;
    __nv_bfloat16*         d_dspark_taps[4]        = {nullptr, nullptr, nullptr, nullptr}; /* [4, max_M, H] (prefill) */
    __nv_bfloat16*         d_verify_taps_packed    = nullptr; /* [max(max_verify_rows, max_batch), 4, H] BF16 */
    __nv_bfloat16*         d_sconv_verify_in       = nullptr; /* [48, max_verify_rows * 6656] BF16 */
    __nv_bfloat16*         d_swa_verify_k          = nullptr; /* [40, max_verify_rows, 1024] BF16 */
    __nv_bfloat16*         d_swa_verify_v          = nullptr; /* [40, max_verify_rows, 1024] BF16 */
    int32_t*               d_verify_anchor         = nullptr; /* [max_verify_slots] */
    uint32_t*              d_verify_base_pos       = nullptr; /* [max_verify_slots] */
    uint32_t*              d_verify_slots          = nullptr; /* [max_verify_slots] */
    uint32_t*              d_verify_max_emit       = nullptr; /* [max_verify_slots] */
    uint32_t*              d_verify_accept_lens    = nullptr; /* [max_verify_slots] (alias or standalone) */
    int32_t*               d_verify_draft_stride8  = nullptr; /* [max_verify_slots * 8] */
    VerifyGreedyOut*       d_verify_greedy_out     = nullptr; /* device single-D2H greedy accept out */
    VerifyGreedyOut*       h_verify_greedy_out_pin = nullptr; /* pinned host mirror */
    cudaEvent_t            ev_spec_t0              = nullptr;
    cudaEvent_t            ev_spec_t1              = nullptr;
    cudaEvent_t            ev_spec_t2              = nullptr;
    uint64_t               dspark_rng_counter      = 0ull;

    void* alloc_gpu(size_t bytes) {
        if (bytes == 0u) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            std::fprintf(stderr, "Inkling2: cudaMalloc(%zu B) failed\n", bytes);
            return nullptr;
        }
        gpu_alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
        gpu_allocs.push_back(p);
        return p;
    }

    static inline size_t full_kv_vmm_chunk_for_bytes(size_t bytes) {
        /* 2 MiB-aligned VMM chunk sizing for Full Paged KV slabs:
         * - >= 256 MiB slabs: 4 MiB chunks (16 BF16 pages / 32 FP8 pages)
         * - 4..256 MiB slabs: 2 MiB chunks (matches GB10 hardware granularity)
         * - < 4 MiB slabs: pass 4 MiB so VmmSlab falls back cleanly to cudaMalloc */
        if (bytes >= (256ULL << 20)) return (4ULL << 20);
        if (bytes >= (4ULL << 20))   return (2ULL << 20);
        return (4ULL << 20);
    }

    template <typename T>
    bool alloc_kv_vmm(T** out, size_t count, size_t chunk_bytes,
                      std::vector<sparkles::VmmSlab*>& category_vec) {
        if (count == 0u) { *out = nullptr; return true; }
        const size_t bytes = count * sizeof(T);
        auto slab = std::make_unique<sparkles::VmmSlab>();
        int dev = 0;
        (void)cudaGetDevice(&dev);
        if (!slab->reserve(bytes, chunk_bytes, /*initial_map_bytes=*/0u, dev)) {
            std::fprintf(stderr, "Inkling2: VmmSlab::reserve(%zu B) failed\n", bytes);
            return false;
        }
        const size_t mapped_b = slab->mapped();
        gpu_alloc_bytes.fetch_add(mapped_b, std::memory_order_relaxed);
        if (slab->using_vmm()) {
            kv_vmm_active = true;
            kv_vmm_reserved_bytes += (uint64_t)slab->reserved();
            kv_vmm_mapped_bytes.fetch_add((uint64_t)mapped_b, std::memory_order_relaxed);
            category_vec.push_back(slab.get());
        }
        *out = reinterpret_cast<T*>(slab->data());
        kv_vmm_slabs.push_back(std::move(slab));
        return true;
    }

    bool ensure_slab_list_mapped(const std::vector<sparkles::VmmSlab*>& slabs,
                                 size_t required_bytes,
                                 cudaStream_t zero_stream) {
        if (required_bytes == 0u || slabs.empty()) return true;
        for (sparkles::VmmSlab* slab : slabs) {
            if (!slab) continue;
            const size_t before = slab->mapped();
            if (required_bytes <= before) continue;
            if (!slab->ensure_mapped(required_bytes, zero_stream)) {
                std::fprintf(stderr, "Inkling2: VmmSlab::ensure_mapped(%zu B) failed\n", required_bytes);
                return false;
            }
            const size_t after = slab->mapped();
            if (after > before) {
                const uint64_t delta = (uint64_t)(after - before);
                gpu_alloc_bytes.fetch_add((size_t)delta, std::memory_order_relaxed);
                kv_vmm_mapped_bytes.fetch_add(delta, std::memory_order_relaxed);
            }
        }
        return true;
    }

    bool ensure_full_kv_pages_mapped(uint32_t min_pages, cudaStream_t zero_stream) {
        if (!kv_vmm_active || min_pages == 0u) return true;
        if (min_pages <= full_kv_mapped_pages) return true;
        if (min_pages > kv_pool_pages) return false;
        const size_t pg_heads  = (size_t)INK2_N_FULL_LOGICAL * INK2_KV_PAGE_TOKENS * INK2_HKV;
        const size_t pg_elems  = pg_heads * INK2_D;
        const size_t pg_scales = pg_heads * 4u;
        const size_t data_b    = (size_t)min_pages * pg_elems * (opts.kv_fp8 ? sizeof(__nv_fp8_e4m3) : sizeof(__nv_bfloat16));
        const size_t scale_b   = opts.kv_fp8 ? ((size_t)min_pages * pg_scales * sizeof(__half)) : 0u;
        if (!ensure_slab_list_mapped(full_kv_data_slabs, data_b, zero_stream)) return false;
        if (opts.kv_fp8 && !ensure_slab_list_mapped(full_kv_scale_slabs, scale_b, zero_stream)) return false;
        full_kv_mapped_pages = min_pages;
        return true;
    }

    bool ensure_swa_slot_mapped(uint32_t sess, cudaStream_t zero_stream) {
        if (!kv_vmm_active) return true;
        if (sess >= opts.max_batch) return false;
        const uint32_t min_slots = sess + 1u;
        if (min_slots <= swa_kv_mapped_slots) return true;
        const size_t slot_heads  = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV;
        const size_t slot_elems  = slot_heads * INK2_D;
        const size_t slot_scales = slot_heads * 4u;
        const size_t data_b      = (size_t)min_slots * slot_elems * (opts.kv_fp8 ? sizeof(__nv_fp8_e4m3) : sizeof(__nv_bfloat16));
        const size_t scale_b     = opts.kv_fp8 ? ((size_t)min_slots * slot_scales * sizeof(__half)) : 0u;
        if (!ensure_slab_list_mapped(swa_kv_data_slabs, data_b, zero_stream)) return false;
        if (opts.kv_fp8 && !ensure_slab_list_mapped(swa_kv_scale_slabs, scale_b, zero_stream)) return false;
        swa_kv_mapped_slots = min_slots;
        return true;
    }

    bool ensure_session_kv_mapped(uint32_t sess, uint32_t end_pos, cudaStream_t zero_stream) {
        if (!kv_vmm_active) return true;
        if (!ensure_swa_slot_mapped(sess, zero_stream)) return false;
        if (end_pos > 0u) {
            const uint32_t clamped = std::min(end_pos, opts.max_ctx);
            const uint32_t need_pages = (clamped + INK2_KV_PAGE_TOKENS - 1u) / INK2_KV_PAGE_TOKENS;
            if (!opts.paged_kv) {
                /* Identity page table in standalone / non-paged mode: slot s owns [s*max_pages_per_seq ..) */
                const uint32_t max_phys = std::min(kv_pool_pages, sess * max_pages_per_seq + need_pages);
                if (!ensure_full_kv_pages_mapped(max_phys, zero_stream)) return false;
            } else {
                const int32_t* pt = h_page_tables.data() + (size_t)sess * max_pages_per_seq;
                const uint32_t limit = std::min(need_pages, max_pages_per_seq);
                uint32_t max_phys_p1 = full_kv_mapped_pages;
                for (uint32_t p = 0u; p < limit; ++p) {
                    const int32_t phys = pt[p];
                    if (phys >= 0 && (uint32_t)phys < kv_pool_pages && (uint32_t)phys + 1u > max_phys_p1) {
                        max_phys_p1 = (uint32_t)phys + 1u;
                    }
                }
                if (max_phys_p1 > full_kv_mapped_pages) {
                    if (!ensure_full_kv_pages_mapped(max_phys_p1, zero_stream)) return false;
                }
            }
        }
        return true;
    }

    template <typename T>
    T* upload_tensor(const SafetensorsReader& st, const std::string& name,
                     std::vector<uint8_t>& host_buf, size_t max_bytes = 0u) {
        if (!st.read_tensor_host(name, host_buf, max_bytes)) return nullptr;
        T* dp = (T*)alloc_gpu(host_buf.size());
        if (!dp) return nullptr;
        if (cudaMemcpy(dp, host_buf.data(), host_buf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            return nullptr;
        }
        return dp;
    }

    float* upload_bf16_as_f32(const SafetensorsReader& st, const std::string& name,
                              std::vector<uint8_t>& host_buf) {
        if (!st.read_tensor_host(name, host_buf)) return nullptr;
        size_t n = host_buf.size() / 2u;
        std::vector<float> f32(n);
        const uint16_t* src = (const uint16_t*)host_buf.data();
        for (size_t i = 0u; i < n; ++i) f32[i] = bf16_bits_to_f32(src[i]);
        float* dp = (float*)alloc_gpu(n * sizeof(float));
        if (!dp) return nullptr;
        if (cudaMemcpy(dp, f32.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            return nullptr;
        }
        return dp;
    }

    bool upload_dense_fp8(const SafetensorsReader& st, const std::string& name,
                          uint32_t N, uint32_t K,
                          std::vector<uint8_t>& host_buf,
                          __nv_bfloat16* d_stage, size_t stage_bytes,
                          DenseFp8Weight& out) {
        auto it = st.index.find(name);
        if (it == st.index.end()) {
            std::fprintf(stderr, "Inkling2: missing tensor '%s'\n", name.c_str());
            return false;
        }
        const size_t row_bytes = (size_t)K * sizeof(__nv_bfloat16);
        const size_t total_need = (size_t)N * row_bytes;
        const size_t avail = (size_t)(it->second.off_end - it->second.off_begin);
        if (avail < total_need) {
            std::fprintf(stderr, "Inkling2: tensor '%s' too small (%zu < %zu)\n", name.c_str(), avail, total_need);
            return false;
        }
        out.data  = (uint8_t*)alloc_gpu((size_t)N * K);
        out.scale = (float*)alloc_gpu((size_t)N * sizeof(float));
        out.N = N;
        out.K = K;
        if (!out.data || !out.scale) return false;

        const uint32_t max_rows = std::max(1u, (uint32_t)(stage_bytes / row_bytes));
        for (uint32_t r0 = 0u; r0 < N; r0 += max_rows) {
            const uint32_t rc = std::min(max_rows, N - r0);
            const size_t cbytes = (size_t)rc * row_bytes;
            host_buf.resize(cbytes);
            if (!st.read_exact(it->second.off_begin + (uint64_t)r0 * row_bytes, host_buf.data(), cbytes)) {
                return false;
            }
            if (cudaMemcpyAsync(d_stage, host_buf.data(), cbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return false;
            }
            launch_quantize_bf16_to_fp8(d_stage, out.data + (size_t)r0 * K, out.scale + r0, rc, K, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        }
        return true;
    }

    bool upload_dense_nvfp4(const SafetensorsReader& st, const std::string& name,
                            uint32_t N, uint32_t K,
                            std::vector<uint8_t>& host_buf,
                            __nv_bfloat16* d_stage, size_t stage_bytes,
                            DenseNvfp4Weight& out) {
        auto it = st.index.find(name);
        if (it == st.index.end()) {
            std::fprintf(stderr, "Inkling2: missing tensor '%s'\n", name.c_str());
            return false;
        }
        const size_t row_bytes = (size_t)K * sizeof(__nv_bfloat16);
        const size_t total_need = (size_t)N * row_bytes;
        const size_t avail = (size_t)(it->second.off_end - it->second.off_begin);
        if (avail < total_need) {
            std::fprintf(stderr, "Inkling2: tensor '%s' too small (%zu < %zu)\n", name.c_str(), avail, total_need);
            return false;
        }
        out.data        = (uint8_t*)alloc_gpu((size_t)N * (K / 2u));
        out.scale       = (uint8_t*)alloc_gpu((size_t)N * (K / 16u));
        out.scale_T     = ((K & 127u) == 0u) ? (uint2*)alloc_gpu((size_t)(K / 128u) * N * sizeof(uint2)) : nullptr;
        out.outer_scale = (float*)alloc_gpu((size_t)N * sizeof(float));
        out.N = N;
        out.K = K;
        if (!out.data || !out.scale || !out.outer_scale || (((K & 127u) == 0u) && !out.scale_T)) return false;

        const uint32_t max_rows = std::max(1u, (uint32_t)(stage_bytes / row_bytes));
        for (uint32_t r0 = 0u; r0 < N; r0 += max_rows) {
            const uint32_t rc = std::min(max_rows, N - r0);
            const size_t cbytes = (size_t)rc * row_bytes;
            host_buf.resize(cbytes);
            if (!st.read_exact(it->second.off_begin + (uint64_t)r0 * row_bytes, host_buf.data(), cbytes)) {
                return false;
            }
            if (cudaMemcpyAsync(d_stage, host_buf.data(), cbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return false;
            }
            launch_quantize_bf16_to_nvfp4(d_stage,
                                          out.data + (size_t)r0 * (K / 2u),
                                          out.scale + (size_t)r0 * (K / 16u),
                                          out.outer_scale + r0,
                                          rc, K, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        }
        if (out.scale_T != nullptr) {
            launch_transpose_nvfp4_wsf(out.scale, out.scale_T, N, K, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        }
        return true;
    }

    bool upload_dense_int8(const SafetensorsReader& st, const std::string& name,
                           uint32_t N, uint32_t K,
                           std::vector<uint8_t>& host_buf,
                           __nv_bfloat16* d_stage, size_t stage_bytes,
                           DenseInt8Weight& out) {
        auto it = st.index.find(name);
        if (it == st.index.end()) {
            std::fprintf(stderr, "Inkling2: missing tensor '%s'\n", name.c_str());
            return false;
        }
        const size_t row_bytes = (size_t)K * sizeof(__nv_bfloat16);
        const size_t total_need = (size_t)N * row_bytes;
        const size_t avail = (size_t)(it->second.off_end - it->second.off_begin);
        if (avail < total_need) {
            std::fprintf(stderr, "Inkling2: tensor '%s' too small (%zu < %zu)\n", name.c_str(), avail, total_need);
            return false;
        }
        const uint32_t nblks = K / 128u;
        out.data  = (int8_t*)alloc_gpu((size_t)N * K);
        out.scale = (float*)alloc_gpu((size_t)N * nblks * sizeof(float));
        out.N = N;
        out.K = K;
        if (!out.data || !out.scale) return false;

        const uint32_t max_rows = std::max(1u, (uint32_t)(stage_bytes / row_bytes));
        for (uint32_t r0 = 0u; r0 < N; r0 += max_rows) {
            const uint32_t rc = std::min(max_rows, N - r0);
            const size_t cbytes = (size_t)rc * row_bytes;
            host_buf.resize(cbytes);
            if (!st.read_exact(it->second.off_begin + (uint64_t)r0 * row_bytes, host_buf.data(), cbytes)) {
                return false;
            }
            if (cudaMemcpyAsync(d_stage, host_buf.data(), cbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return false;
            }
            launch_quantize_bf16_to_int8(d_stage,
                                         out.data + (size_t)r0 * K,
                                         out.scale + (size_t)r0 * nblks,
                                         rc, K, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        }
        return true;
    }

    bool gemm_bf16_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
                        uint32_t M, uint32_t N, uint32_t K) {
        if (M == 1u) {
            launch_bf16_gemv_bf16(x, w, y, 1u, N, K, stream);
            return true;
        }
        if (M <= 8u && (K == 2304u || K == 3072u || K == 4608u)) {
            launch_bf16_gemm_small_bf16(x, w, y, M, N, K, stream);
            return true;
        }
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)N, (int)M, (int)K,
            &alpha,
            w, CUDA_R_16BF, (int)K,
            x, CUDA_R_16BF, (int)K,
            &beta,
            y, CUDA_R_16BF, (int)N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool gemm_bf16_f32(const __nv_bfloat16* x, const __nv_bfloat16* w, float* y,
                       uint32_t M, uint32_t N, uint32_t K) {
        if (M == 1u) {
            launch_bf16_gemv_f32(x, w, y, 1u, N, K, stream);
            return true;
        }
        if (M <= 8u && (K == 2304u || K == 3072u || K == 4608u)) {
            launch_bf16_gemm_small_f32(x, w, y, M, N, K, stream);
            return true;
        }
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)N, (int)M, (int)K,
            &alpha,
            w, CUDA_R_16BF, (int)K,
            x, CUDA_R_16BF, (int)K,
            &beta,
            y, CUDA_R_32F, (int)N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool gemm_fp8_bf16(const __nv_bfloat16* x, const DenseFp8Weight& w, __nv_bfloat16* y, uint32_t M) {
        if (M == 1u) {
            launch_fp8_gemv_bf16(x, w.data, w.scale, y, 1u, w.N, w.K, stream);
            return true;
        }
        if (ink2_dense_prefill_want_mxfp8() &&
            ink2_prefer_mxfp8_dense_prefill(M, w.N, w.K) &&
            d_mxfp8_act_scratch != nullptr && d_deq_scratch != nullptr) {
            const size_t y_bytes = (size_t)M * w.N * sizeof(__nv_bfloat16);
            const bool stream_y_cs = (w.K != INK2_Q_DIM) && (y_bytes >= (16ull << 20));
            if (launch_fp8_dense_prefill_mxfp8(x, d_mxfp8_act_scratch, d_deq_scratch, w, y,
                                               d_mxfp8_bn_done, M, /*discard_x_l2=*/true, stream_y_cs, stream)) {
                return true;
            }
        }
        if (ink2_prefer_direct_fp8_tc(M, w.N) && (w.K == 2304u || w.K == 3072u)) {
            launch_fp8_gemm_small_bf16(x, w.data, w.scale, y, M, w.N, w.K, stream);
            return true;
        }
        launch_dequant_fp8_to_bf16(w.data, w.scale, d_deq_scratch, w.N, w.K, stream);
        return gemm_bf16_bf16(x, d_deq_scratch, y, M, w.N, w.K);
    }

    bool gemm_nvfp4_bf16(const __nv_bfloat16* x, const DenseNvfp4Weight& w, __nv_bfloat16* y, uint32_t M) {
        if (M == 1u) {
            launch_nvfp4_gemv_bf16(x, w.data, w.scale, w.outer_scale, y, 1u, w.N, w.K, stream);
            return true;
        }
        if (M < INK2_DENSE_NVFP4_2TERM_MIN_M && (w.K == 2304u || w.K == 3072u)) {
            launch_nvfp4_gemm_small_bf16(x, w.data, w.scale, w.outer_scale, y, M, w.N, w.K, stream);
            return true;
        }
        if (ink2_prefer_nvfp4_2term_prefill(M, w.N, w.K) &&
            w.scale_T != nullptr && d_nvfp4_act_scratch != nullptr) {
            if (launch_nvfp4_dense_prefill_2term(x, d_nvfp4_act_scratch, w, y, d_nvfp4_bn_done, M, true, stream)) {
                return true;
            }
        }
        launch_dequant_nvfp4_to_bf16(w.data, w.scale, w.outer_scale, d_deq_scratch, w.N, w.K, stream);
        return gemm_bf16_bf16(x, d_deq_scratch, y, M, w.N, w.K);
    }

    bool gemm_int8_bf16(const __nv_bfloat16* x, const DenseInt8Weight& w, __nv_bfloat16* y, uint32_t M) {
        if (M == 1u) {
            launch_int8_gemv_bf16(x, w.data, w.scale, y, 1u, w.N, w.K, stream);
            return true;
        }
        if (ink2_dense_prefill_want_mxfp8() &&
            ink2_prefer_mxfp8_dense_prefill(M, w.N, w.K) &&
            d_mxfp8_act_scratch != nullptr && d_deq_scratch != nullptr) {
            const size_t y_bytes = (size_t)M * w.N * sizeof(__nv_bfloat16);
            const bool stream_y_cs = (w.K != INK2_Q_DIM) && (y_bytes >= (16ull << 20));
            if (launch_int8_dense_prefill_mxfp8(x, d_mxfp8_act_scratch, d_deq_scratch, w, y,
                                                d_mxfp8_bn_done, M, /*discard_x_l2=*/true, stream_y_cs, stream)) {
                return true;
            }
        }
        const bool prefer_direct = (w.K == 3072u)
            ? ink2_prefer_direct_int8_tc(M, w.N)
            : (w.K == 2304u && ink2_prefer_direct_int8_tc(M, w.N) && M <= INK2_DENSE_INT8_ATTN_DIRECT_TC_MAX_M);
        if (prefer_direct) {
            launch_int8_gemm_small_bf16(x, w.data, w.scale, y, M, w.N, w.K, stream);
            return true;
        }
        launch_dequant_int8_to_bf16(w.data, w.scale, d_deq_scratch, w.N, w.K, stream);
        return gemm_bf16_bf16(x, d_deq_scratch, y, M, w.N, w.K);
    }

    bool gemm_unembed_f32(const __nv_bfloat16* x, float* y, uint32_t M) {
        if (!unembed_is_fp8 && !unembed_is_int8) {
            return gemm_bf16_f32(x, d_unembed, y, M, INK2_VOCAB_UNPADDED, INK2_H);
        }
        if (unembed_is_int8) {
            if (M == 1u) {
                launch_int8_gemv_f32(x, d_unembed_int8.data, d_unembed_int8.scale,
                                     y, 1u, INK2_VOCAB_UNPADDED, INK2_H, stream);
                return true;
            }
            if (M <= 128u) {
                launch_int8_gemm_small_f32(x, d_unembed_int8.data, d_unembed_int8.scale,
                                           y, M, INK2_VOCAB_UNPADDED, INK2_H, stream);
                return true;
            }
            const float alpha = 1.0f, beta = 0.0f;
            constexpr uint32_t N_TILE = 3072u;
            constexpr uint32_t NBLKS  = INK2_H / 128u;
            for (uint32_t n0 = 0u; n0 < INK2_VOCAB_UNPADDED; n0 += N_TILE) {
                const uint32_t nc = std::min(N_TILE, INK2_VOCAB_UNPADDED - n0);
                launch_dequant_int8_to_bf16(d_unembed_int8.data + (size_t)n0 * INK2_H,
                                            d_unembed_int8.scale + (size_t)n0 * NBLKS,
                                            d_deq_scratch, nc, INK2_H, stream);
                cublasStatus_t st = cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    (int)nc, (int)M, (int)INK2_H,
                    &alpha,
                    d_deq_scratch, CUDA_R_16BF, (int)INK2_H,
                    x, CUDA_R_16BF, (int)INK2_H,
                    &beta,
                    y + n0, CUDA_R_32F, (int)INK2_VOCAB_UNPADDED,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) return false;
            }
            return true;
        }
        if (M == 1u) {
            launch_fp8_gemv_f32(x, d_unembed_fp8.data, d_unembed_fp8.scale,
                                y, 1u, INK2_VOCAB_UNPADDED, INK2_H, stream);
            return true;
        }
        if (M <= 128u) {
            launch_fp8_gemm_small_f32(x, d_unembed_fp8.data, d_unembed_fp8.scale,
                                      y, M, INK2_VOCAB_UNPADDED, INK2_H, stream);
            return true;
        }
        /* Tiled L2-hot dequant (3072 rows = 14.16 MB) + cuBLAS Tensor Core GEMM for batched M > 1 */
        const float alpha = 1.0f, beta = 0.0f;
        constexpr uint32_t N_TILE = 3072u;
        for (uint32_t n0 = 0u; n0 < INK2_VOCAB_UNPADDED; n0 += N_TILE) {
            const uint32_t nc = std::min(N_TILE, INK2_VOCAB_UNPADDED - n0);
            launch_dequant_fp8_to_bf16(d_unembed_fp8.data + (size_t)n0 * INK2_H,
                                       d_unembed_fp8.scale + n0,
                                       d_deq_scratch, nc, INK2_H, stream);
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int)nc, (int)M, (int)INK2_H,
                &alpha,
                d_deq_scratch, CUDA_R_16BF, (int)INK2_H,
                x, CUDA_R_16BF, (int)INK2_H,
                &beta,
                y + n0, CUDA_R_32F, (int)INK2_VOCAB_UNPADDED,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) return false;
        }
        return true;
    }

    bool unembed_argmax_tok_exact(const __nv_bfloat16* x, int32_t* tok_out, uint32_t M) {
        static_assert(INK2_UNEMBED_ARGMAX_PARTS <= 64u, "d_argmax_v/i must hold >= 48 parts per row");
        if (M == 0u || M > max_logits_M) return false;
        if (unembed_is_int8) {
            launch_int8_unembed_argmax(x, d_unembed_int8.data, d_unembed_int8.scale,
                                       d_argmax_v, d_argmax_i, tok_out,
                                       M, INK2_VOCAB_UNPADDED, INK2_H, stream);
            return true;
        }
        if (unembed_is_fp8) {
            launch_fp8_unembed_argmax(x, d_unembed_fp8.data, d_unembed_fp8.scale,
                                      d_argmax_v, d_argmax_i, tok_out,
                                      M, INK2_VOCAB_UNPADDED, INK2_H, stream);
            return true;
        }
        launch_bf16_unembed_argmax(x, d_unembed,
                                   d_argmax_v, d_argmax_i, tok_out,
                                   M, INK2_VOCAB_UNPADDED, INK2_H, stream);
        return true;
    }

    bool unembed_argmax_tok(const __nv_bfloat16* x, int32_t* tok_out, uint32_t M) {
        static_assert(INK2_UNEMBED_ARGMAX_PARTS <= 64u, "d_argmax_v/i must hold >= 48 parts per row");
        if (M == 0u || M > max_logits_M) return false;
        if (q2_lm_head.enabled && M <= q2_lm_head.max_T) {
            return ink2_q2_lm_head_argmax(&q2_lm_head, x, tok_out, M, stream);
        }
        return unembed_argmax_tok_exact(x, tok_out, M);
    }

    bool run_message_gate_rmsnorm(const CtrlWeights& c, const float* h, const float* m_vec,
                                  const __nv_bfloat16* rms_w, __nv_bfloat16* out_bf16, uint32_t M) {
        /* Fused 1-CTA/16-tok prefill MessageGate+RMSNorm saturates SM121 at M >= 256
         * (16..256 CTAs across 48 SMs, eliminating d_cat_normed & d_gate_out DRAM traffic).
         * For M in (16..255), k_message_gate_apply_tc launches 36..288 CTAs (faster & bit-exact). */
        if (M >= 256u) {
            launch_message_gate_prep_down_prefill(h, m_vec, c.down, d_gate_z, M, stream);
            launch_message_gate_apply_rmsnorm(h, m_vec, d_gate_z, c.forget, c.gain, rms_w, out_bf16, M, stream);
            return true;
        }
        if (M <= 16u) {
            launch_message_gate_fused(h, m_vec, c.down, d_gate_z, M, stream);
        } else {
            launch_message_gate_prep(h, m_vec, d_cat_normed, M, stream);
            if (!gemm_bf16_f32(d_cat_normed, c.down, d_gate_z, M, INK2_GATE_RANK, 2u * INK2_H)) return false;
        }
        launch_message_gate_apply(h, m_vec, d_gate_z, c.forget, c.gain, d_gate_out, M, stream);
        launch_rmsnorm_f32_to_bf16(d_gate_out, rms_w, out_bf16, M, stream);
        return true;
    }

    bool run_single_logical_layer(uint32_t log_idx,
                                  uint32_t M,
                                  bool is_prefill,
                                  uint32_t prefill_sess,
                                  uint32_t prefill_start_pos,
                                  const uint32_t* d_slot_ids,
                                  const uint32_t* d_pos,
                                  const __nv_bfloat16** block_ptrs,
                                  uint32_t& num_blocks,
                                  bool has_messages,
                                  uint32_t verify_B = 0u,
                                  uint32_t ragged_n_seg = 0u,
                                  uint32_t ragged_max_seg_len = 0u,
                                  uint32_t verify_slot0_k = 0u,
                                  uint32_t verify_K = 0u,
                                  bool steered_active = false) {
        const LogicalLayerMap& lm = log_map[log_idx];
        const uint32_t L = lm.phys_idx;
        const PhysLayerWeights& lw = layers[L];
        const bool is_boundary = (L % 6u == 0u);
        const bool is_verify   = (verify_B > 0u);
        const uint32_t vK      = (verify_K > 0u) ? verify_K : 8u;
        const bool is_verify_k = (verify_slot0_k > 0u);
        const bool is_ragged   = (ragged_n_seg > 0u);
        const uint32_t sconv_base = log_idx * SCONV_LAYER_FLOATS;
        const size_t n_h = (size_t)M * INK2_H;
        __nv_bfloat16* vin_k    = nullptr;
        __nv_bfloat16* vin_v    = nullptr;
        __nv_bfloat16* vin_attn = nullptr;
        __nv_bfloat16* vin_mlp  = nullptr;
        if (is_verify_k) {
            __nv_bfloat16* vin_base = d_k16_sconv_in + (size_t)log_idx * SCONV_K16_LAYER_ELEMS;
            vin_k    = vin_base + SCONV_K16_K_OFF;
            vin_v    = vin_base + SCONV_K16_V_OFF;
            vin_attn = vin_base + SCONV_K16_ATTN_OFF;
            vin_mlp  = vin_base + SCONV_K16_MLP_OFF;
        } else if (is_verify) {
            __nv_bfloat16* vin_base = d_sconv_verify_in + (size_t)log_idx * (size_t)max_verify_rows * SCONV_VIN_ROW_ELEMS;
            vin_k    = vin_base + (size_t)max_verify_rows * 0u;
            vin_v    = vin_base + (size_t)max_verify_rows * 1024u;
            vin_attn = vin_base + (size_t)max_verify_rows * 2048u;
            vin_mlp  = vin_base + (size_t)max_verify_rows * 4352u;
        }

        auto run_static_sconv = [&](const __nv_bfloat16* dx, const float* dw, uint32_t off,
                                    __nv_bfloat16* dout, __nv_bfloat16* save_in, uint32_t C) {
            if (is_verify_k) {
                launch_sconv_verify_slot0_k(dx, dw, nullptr, nullptr,
                                            d_sconv, sconv_base + off,
                                            dout, save_in, verify_slot0_k, C, stream);
            } else if (is_verify) {
                launch_sconv_verify_batch_k(dx, dw, nullptr, nullptr,
                                            d_sconv, SCONV_SLOT_FLOATS, sconv_base + off,
                                            d_verify_slots, dout, save_in, verify_B, vK, C, stream);
            } else if (is_ragged) {
                launch_sconv_ragged(dx, dw, nullptr, nullptr,
                                    d_sconv, SCONV_SLOT_FLOATS, sconv_base + off,
                                    d_seg_slot, d_seg_start_m, d_seg_len, dout, ragged_n_seg, C, stream);
            } else if (is_prefill) {
                float* st = d_sconv + (size_t)prefill_sess * SCONV_SLOT_FLOATS + sconv_base + off;
                launch_static_sconv_prefill(dx, dw, st, dout, M, C, stream, true, nullptr);
            } else {
                launch_static_sconv_decode(dx, dw, d_sconv, SCONV_SLOT_FLOATS, sconv_base + off,
                                           d_slot_ids, dout, M, C, stream);
            }
        };

        auto run_dynamic_sconv = [&](const __nv_bfloat16* dx, const __nv_bfloat16* dsw, uint32_t off,
                                     __nv_bfloat16* dout, __nv_bfloat16* save_in) {
            if (is_verify_k) {
                launch_sconv_verify_slot0_k(dx, nullptr, d_dyn_w, dsw,
                                            d_sconv, sconv_base + off,
                                            dout, save_in, verify_slot0_k, INK2_KV_DIM, stream);
            } else if (is_verify) {
                launch_sconv_verify_batch_k(dx, nullptr, d_dyn_w, dsw,
                                            d_sconv, SCONV_SLOT_FLOATS, sconv_base + off,
                                            d_verify_slots, dout, save_in, verify_B, vK, INK2_KV_DIM, stream);
            } else if (is_ragged) {
                launch_sconv_ragged(dx, nullptr, d_dyn_w, dsw,
                                    d_sconv, SCONV_SLOT_FLOATS, sconv_base + off,
                                    d_seg_slot, d_seg_start_m, d_seg_len, dout, ragged_n_seg, INK2_KV_DIM, stream);
            } else if (is_prefill) {
                float* st = d_sconv + (size_t)prefill_sess * SCONV_SLOT_FLOATS + sconv_base + off;
                launch_dynamic_sconv_prefill(dx, d_dyn_w, dsw, st, dout, M, stream, true, nullptr);
            } else {
                launch_dynamic_sconv_decode(dx, d_dyn_w, dsw,
                                            d_sconv, SCONV_SLOT_FLOATS, sconv_base + off,
                                            d_slot_ids, dout, M, stream);
            }
        };

        /* 1. BlockAttentionResidual (+ MessageGate if pass 1/2) + RMSNorm */
        if (L == 0u) {
            launch_rmsnorm_bf16_to_bf16(d_h_cur, lw.attn_norm, d_q_normed, M, stream);
        } else if (!has_messages) {
            if (lw.is_full) {
                launch_block_attn_res_3q_rmsnorm(block_ptrs, num_blocks, d_h_cur, lw.attn_res_q,
                                                 lw.q_input_norm, lw.k_input_norm, lw.v_input_norm,
                                                 d_q_normed, d_k_normed, d_v_normed, M, stream);
            } else {
                launch_block_attn_res_rmsnorm(block_ptrs, num_blocks, nullptr, d_h_cur,
                                              lw.attn_res_q, lw.attn_norm, d_q_normed, M, stream);
            }
        } else {
            const uint32_t nq = lw.is_full ? 3u : 1u;
            launch_block_attn_res(block_ptrs, num_blocks, nullptr, d_h_cur,
                                  lw.attn_res_q, nq, d_attn_in, M, stream);
            const float* q_msg = d_msgs + 0u * n_h;
            const float* k_msg = d_msgs + 1u * n_h;
            const float* v_msg = d_msgs + 2u * n_h;
            const float* q_h = d_attn_in + 0u * n_h;
            const float* k_h = lw.is_full ? (d_attn_in + 1u * n_h) : q_h;
            const float* v_h = lw.is_full ? (d_attn_in + 2u * n_h) : q_h;

            if (!run_message_gate_rmsnorm(lw.ctrl[0], q_h, q_msg,
                                          lw.is_full ? lw.q_input_norm : lw.attn_norm,
                                          d_q_normed, M)) return false;

            if (!run_message_gate_rmsnorm(lw.ctrl[1], k_h, k_msg,
                                          lw.is_full ? lw.k_input_norm : lw.attn_norm,
                                          d_k_normed, M)) return false;

            if (!run_message_gate_rmsnorm(lw.ctrl[2], v_h, v_msg,
                                          lw.is_full ? lw.v_input_norm : lw.attn_norm,
                                          d_v_normed, M)) return false;
        }

        const __nv_bfloat16* k_in_ptr = (lw.is_full || has_messages) ? d_k_normed : d_q_normed;
        const __nv_bfloat16* v_in_ptr = (lw.is_full || has_messages) ? d_v_normed : d_q_normed;

        /* 2. Q / K / V / Rel / Sink / Gate projections + K & V short convolutions */
        if (M == 1u && !is_prefill) {
            if (!lw.is_full && !has_messages) {
                /* 6-way fused GEMV on shared d_q_normed -> 1 launch instead of 6! */
                if (lw.dense_mode == INK2_DENSE_BF16) {
                    launch_bf16_gemv_attn_fused(d_q_normed, lw.wq_du, lw.wr_du, lw.gate_attn, lw.attn_sink_proj,
                                                lw.wk_dv, lw.wv_dv,
                                                d_q_proj, d_r_proj, d_attn_gate, d_sinks, d_k_proj, d_v_proj, stream);
                } else if (lw.dense_mode == INK2_DENSE_FP8) {
                    launch_fp8_gemv_attn_fused(d_q_normed, lw.wq_fp8, lw.wr_fp8, lw.wgate_fp8, lw.attn_sink_proj,
                                               &lw.wk_fp8, &lw.wv_fp8,
                                               d_q_proj, d_r_proj, d_attn_gate, d_sinks, d_k_proj, d_v_proj, stream);
                } else if (lw.dense_mode == INK2_DENSE_INT8) {
                    launch_int8_gemv_attn_fused(d_q_normed, lw.wq_int8, lw.wr_int8, lw.wgate_int8, lw.attn_sink_proj,
                                                &lw.wk_int8, &lw.wv_int8,
                                                d_q_proj, d_r_proj, d_attn_gate, d_sinks, d_k_proj, d_v_proj, stream);
                } else {
                    launch_nvfp4_gemv_attn_fused(d_q_normed, lw.wq_nvfp4,
                                                 lw.wr_nvfp4.data ? &lw.wr_nvfp4 : nullptr,
                                                 lw.wr_fp8.data   ? &lw.wr_fp8   : nullptr,
                                                 lw.wgate_nvfp4, lw.attn_sink_proj,
                                                 &lw.wk_nvfp4, &lw.wv_nvfp4,
                                                 d_q_proj, d_r_proj, d_attn_gate, d_sinks, d_k_proj, d_v_proj, stream);
                }
                launch_static_sconv_decode(d_k_proj, lw.k_sconv_stat,
                                           d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_K_OFF,
                                           d_slot_ids, d_k_conv, 1u, INK2_KV_DIM, stream);
                launch_static_sconv_decode(d_v_proj, lw.v_sconv_stat,
                                           d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_V_OFF,
                                           d_slot_ids, d_v_conv, 1u, INK2_KV_DIM, stream);
            } else {
                /* 4-way fused Q+R+Gate+Sink on d_q_normed */
                if (lw.dense_mode == INK2_DENSE_BF16) {
                    launch_bf16_gemv_attn_fused(d_q_normed, lw.wq_du, lw.wr_du, lw.gate_attn, lw.attn_sink_proj,
                                                nullptr, nullptr,
                                                d_q_proj, d_r_proj, d_attn_gate, d_sinks, nullptr, nullptr, stream);
                } else if (lw.dense_mode == INK2_DENSE_FP8) {
                    launch_fp8_gemv_attn_fused(d_q_normed, lw.wq_fp8, lw.wr_fp8, lw.wgate_fp8, lw.attn_sink_proj,
                                               nullptr, nullptr,
                                               d_q_proj, d_r_proj, d_attn_gate, d_sinks, nullptr, nullptr, stream);
                } else if (lw.dense_mode == INK2_DENSE_INT8) {
                    launch_int8_gemv_attn_fused(d_q_normed, lw.wq_int8, lw.wr_int8, lw.wgate_int8, lw.attn_sink_proj,
                                                nullptr, nullptr,
                                                d_q_proj, d_r_proj, d_attn_gate, d_sinks, nullptr, nullptr, stream);
                } else {
                    launch_nvfp4_gemv_attn_fused(d_q_normed, lw.wq_nvfp4,
                                                 lw.wr_nvfp4.data ? &lw.wr_nvfp4 : nullptr,
                                                 lw.wr_fp8.data   ? &lw.wr_fp8   : nullptr,
                                                 lw.wgate_nvfp4, lw.attn_sink_proj,
                                                 nullptr, nullptr,
                                                 d_q_proj, d_r_proj, d_attn_gate, d_sinks, nullptr, nullptr, stream);
                }
                if (lw.is_full) {
                    if (lw.dense_mode == INK2_DENSE_BF16) {
                        launch_bf16_gemv_kv_dynw_fused(k_in_ptr, lw.wk_dv, lw.k_sconv_wp, d_k_proj, d_dyn_w, stream);
                    } else if (lw.dense_mode == INK2_DENSE_FP8) {
                        launch_fp8_gemv_kv_dynw_fused(k_in_ptr, lw.wk_fp8, lw.k_sconv_wp, d_k_proj, d_dyn_w, stream);
                    } else if (lw.dense_mode == INK2_DENSE_INT8) {
                        launch_int8_gemv_kv_dynw_fused(k_in_ptr, lw.wk_int8, lw.k_sconv_wp, d_k_proj, d_dyn_w, stream);
                    } else {
                        launch_nvfp4_gemv_kv_dynw_fused(k_in_ptr, lw.wk_nvfp4, lw.k_sconv_wp, d_k_proj, d_dyn_w, stream);
                    }
                    launch_dynamic_sconv_decode(d_k_proj, d_dyn_w, lw.k_sconv_sw,
                                                d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_K_OFF,
                                                d_slot_ids, d_k_conv, 1u, stream);
                    if (lw.dense_mode == INK2_DENSE_BF16) {
                        launch_bf16_gemv_kv_dynw_fused(v_in_ptr, lw.wv_dv, lw.v_sconv_wp, d_v_proj, d_dyn_w, stream);
                    } else if (lw.dense_mode == INK2_DENSE_FP8) {
                        launch_fp8_gemv_kv_dynw_fused(v_in_ptr, lw.wv_fp8, lw.v_sconv_wp, d_v_proj, d_dyn_w, stream);
                    } else if (lw.dense_mode == INK2_DENSE_INT8) {
                        launch_int8_gemv_kv_dynw_fused(v_in_ptr, lw.wv_int8, lw.v_sconv_wp, d_v_proj, d_dyn_w, stream);
                    } else {
                        launch_nvfp4_gemv_kv_dynw_fused(v_in_ptr, lw.wv_nvfp4, lw.v_sconv_wp, d_v_proj, d_dyn_w, stream);
                    }
                    launch_dynamic_sconv_decode(d_v_proj, d_dyn_w, lw.v_sconv_sw,
                                                d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_V_OFF,
                                                d_slot_ids, d_v_conv, 1u, stream);
                } else {
                    if (lw.dense_mode == INK2_DENSE_BF16) {
                        if (!gemm_bf16_bf16(k_in_ptr, lw.wk_dv, d_k_proj, 1u, INK2_KV_DIM, INK2_H)) return false;
                        if (!gemm_bf16_bf16(v_in_ptr, lw.wv_dv, d_v_proj, 1u, INK2_KV_DIM, INK2_H)) return false;
                    } else if (lw.dense_mode == INK2_DENSE_FP8) {
                        if (!gemm_fp8_bf16(k_in_ptr, lw.wk_fp8, d_k_proj, 1u)) return false;
                        if (!gemm_fp8_bf16(v_in_ptr, lw.wv_fp8, d_v_proj, 1u)) return false;
                    } else if (lw.dense_mode == INK2_DENSE_INT8) {
                        if (!gemm_int8_bf16(k_in_ptr, lw.wk_int8, d_k_proj, 1u)) return false;
                        if (!gemm_int8_bf16(v_in_ptr, lw.wv_int8, d_v_proj, 1u)) return false;
                    } else {
                        if (!gemm_nvfp4_bf16(k_in_ptr, lw.wk_nvfp4, d_k_proj, 1u)) return false;
                        if (!gemm_nvfp4_bf16(v_in_ptr, lw.wv_nvfp4, d_v_proj, 1u)) return false;
                    }
                    launch_static_sconv_decode(d_k_proj, lw.k_sconv_stat,
                                               d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_K_OFF,
                                               d_slot_ids, d_k_conv, 1u, INK2_KV_DIM, stream);
                    launch_static_sconv_decode(d_v_proj, lw.v_sconv_stat,
                                               d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_V_OFF,
                                               d_slot_ids, d_v_conv, 1u, INK2_KV_DIM, stream);
                }
            }
        } else if ((lw.dense_mode == INK2_DENSE_INT8 || lw.dense_mode == INK2_DENSE_FP8) &&
                   ink2_dense_prefill_want_mxfp8() &&
                   M >= INK2_DENSE_MXFP8_ATTN_MIN_M &&
                   d_mxfp8_act_scratch != nullptr && d_deq_scratch != nullptr) {
            /* Native SM121 Early-TMA MXFP8 Dense Prefill: quant-once on d_q_normed! */
            if (!launch_mxfp8_quant_act(d_q_normed, d_mxfp8_act_scratch, d_mxfp8_bn_done, M, INK2_H, stream)) return false;
            const bool cs_qg = ((size_t)M * INK2_Q_DIM * sizeof(__nv_bfloat16)) >= (16ull << 20);
            if (!lw.is_full && !has_messages) {
                /* SWA without messages: share quantized d_q_normed across Q, Gate, R, K, V (5 GEMMs, 1 quant!) */
                if (lw.dense_mode == INK2_DENSE_INT8) {
                    if (!launch_int8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wq_int8,    d_q_proj,    d_mxfp8_bn_done, M, false, cs_qg, stream)) return false;
                    if (!launch_int8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wgate_int8, d_attn_gate, d_mxfp8_bn_done, M, false, cs_qg, stream)) return false;
                    if (!launch_int8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wr_int8,    d_r_proj,    d_mxfp8_bn_done, M, false, false, stream)) return false;
                    if (!launch_int8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wk_int8,    d_k_proj,    d_mxfp8_bn_done, M, false, false, stream)) return false;
                    if (!launch_int8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wv_int8,    d_v_proj,    d_mxfp8_bn_done, M, true,  false, stream)) return false;
                } else {
                    if (!launch_fp8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wq_fp8,    d_q_proj,    d_mxfp8_bn_done, M, false, cs_qg, stream)) return false;
                    if (!launch_fp8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wgate_fp8, d_attn_gate, d_mxfp8_bn_done, M, false, cs_qg, stream)) return false;
                    if (!launch_fp8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wr_fp8,    d_r_proj,    d_mxfp8_bn_done, M, false, false, stream)) return false;
                    if (!launch_fp8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wk_fp8,    d_k_proj,    d_mxfp8_bn_done, M, false, false, stream)) return false;
                    if (!launch_fp8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wv_fp8,    d_v_proj,    d_mxfp8_bn_done, M, true,  false, stream)) return false;
                }
                if (!gemm_bf16_f32(d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                run_static_sconv(d_k_proj, lw.k_sconv_stat, SCONV_K_OFF, d_k_conv, vin_k, INK2_KV_DIM);
                run_static_sconv(d_v_proj, lw.v_sconv_stat, SCONV_V_OFF, d_v_conv, vin_v, INK2_KV_DIM);
            } else {
                /* Full attention or SWA with messages: share quantized d_q_normed across Q, Gate, R (3 GEMMs, 1 quant!) */
                if (lw.dense_mode == INK2_DENSE_INT8) {
                    if (!launch_int8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wq_int8,    d_q_proj,    d_mxfp8_bn_done, M, false, cs_qg, stream)) return false;
                    if (!launch_int8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wgate_int8, d_attn_gate, d_mxfp8_bn_done, M, false, cs_qg, stream)) return false;
                    if (!launch_int8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wr_int8,    d_r_proj,    d_mxfp8_bn_done, M, true,  false, stream)) return false;
                } else {
                    if (!launch_fp8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wq_fp8,    d_q_proj,    d_mxfp8_bn_done, M, false, cs_qg, stream)) return false;
                    if (!launch_fp8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wgate_fp8, d_attn_gate, d_mxfp8_bn_done, M, false, cs_qg, stream)) return false;
                    if (!launch_fp8_dense_prefill_mxfp8_prequant(d_mxfp8_act_scratch, d_deq_scratch, lw.wr_fp8,    d_r_proj,    d_mxfp8_bn_done, M, true,  false, stream)) return false;
                }
                if (!gemm_bf16_f32(d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                if (lw.is_full) {
                    if (lw.dense_mode == INK2_DENSE_INT8) {
                        if (!gemm_int8_bf16(k_in_ptr, lw.wk_int8, d_k_proj, M)) return false;
                    } else {
                        if (!gemm_fp8_bf16(k_in_ptr, lw.wk_fp8, d_k_proj, M)) return false;
                    }
                    if (!gemm_bf16_f32(k_in_ptr, lw.k_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                    run_dynamic_sconv(d_k_proj, lw.k_sconv_sw, SCONV_K_OFF, d_k_conv, vin_k);
                    if (lw.dense_mode == INK2_DENSE_INT8) {
                        if (!gemm_int8_bf16(v_in_ptr, lw.wv_int8, d_v_proj, M)) return false;
                    } else {
                        if (!gemm_fp8_bf16(v_in_ptr, lw.wv_fp8, d_v_proj, M)) return false;
                    }
                    if (!gemm_bf16_f32(v_in_ptr, lw.v_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                    run_dynamic_sconv(d_v_proj, lw.v_sconv_sw, SCONV_V_OFF, d_v_conv, vin_v);
                } else {
                    if (lw.dense_mode == INK2_DENSE_INT8) {
                        if (!gemm_int8_bf16(k_in_ptr, lw.wk_int8, d_k_proj, M)) return false;
                        if (!gemm_int8_bf16(v_in_ptr, lw.wv_int8, d_v_proj, M)) return false;
                    } else {
                        if (!gemm_fp8_bf16(k_in_ptr, lw.wk_fp8, d_k_proj, M)) return false;
                        if (!gemm_fp8_bf16(v_in_ptr, lw.wv_fp8, d_v_proj, M)) return false;
                    }
                    run_static_sconv(d_k_proj, lw.k_sconv_stat, SCONV_K_OFF, d_k_conv, vin_k, INK2_KV_DIM);
                    run_static_sconv(d_v_proj, lw.v_sconv_stat, SCONV_V_OFF, d_v_conv, vin_v, INK2_KV_DIM);
                }
            }
        } else if ((lw.dense_mode == INK2_DENSE_FP8  && ink2_prefer_direct_fp8_attn_tc(M)) ||
                   (lw.dense_mode == INK2_DENSE_INT8 && ink2_prefer_direct_int8_attn_tc(M))) {
            /* Track B: Fused small/medium/prefill-batch SM121 BF16-TC attention & KV+dynW projections */
            if (!lw.is_full && !has_messages) {
                if (lw.dense_mode == INK2_DENSE_FP8) {
                    launch_fp8_gemm_small_attn_fused(
                        d_q_normed, lw.wq_fp8, lw.wr_fp8, lw.wgate_fp8, lw.attn_sink_proj,
                        &lw.wk_fp8, &lw.wv_fp8,
                        d_q_proj, d_r_proj, d_attn_gate, d_sinks, d_k_proj, d_v_proj, M, stream);
                } else {
                    launch_int8_gemm_small_attn_fused(
                        d_q_normed, lw.wq_int8, lw.wr_int8, lw.wgate_int8, lw.attn_sink_proj,
                        &lw.wk_int8, &lw.wv_int8,
                        d_q_proj, d_r_proj, d_attn_gate, d_sinks, d_k_proj, d_v_proj, M, stream);
                }
                run_static_sconv(d_k_proj, lw.k_sconv_stat, SCONV_K_OFF, d_k_conv, vin_k, INK2_KV_DIM);
                run_static_sconv(d_v_proj, lw.v_sconv_stat, SCONV_V_OFF, d_v_conv, vin_v, INK2_KV_DIM);
            } else {
                if (lw.dense_mode == INK2_DENSE_FP8) {
                    launch_fp8_gemm_small_attn_fused(
                        d_q_normed, lw.wq_fp8, lw.wr_fp8, lw.wgate_fp8, lw.attn_sink_proj,
                        nullptr, nullptr,
                        d_q_proj, d_r_proj, d_attn_gate, d_sinks, nullptr, nullptr, M, stream);
                } else {
                    launch_int8_gemm_small_attn_fused(
                        d_q_normed, lw.wq_int8, lw.wr_int8, lw.wgate_int8, lw.attn_sink_proj,
                        nullptr, nullptr,
                        d_q_proj, d_r_proj, d_attn_gate, d_sinks, nullptr, nullptr, M, stream);
                }
                if (lw.is_full) {
                    if (M <= INK2_DENSE_KV_DIRECT_TC_MAX_M) {
                        if (lw.dense_mode == INK2_DENSE_FP8) {
                            launch_fp8_gemm_small_kv_dynw_fused(
                                k_in_ptr, lw.wk_fp8, lw.k_sconv_wp, d_k_proj, d_dyn_w, M, stream);
                        } else {
                            launch_int8_gemm_small_kv_dynw_fused(
                                k_in_ptr, lw.wk_int8, lw.k_sconv_wp, d_k_proj, d_dyn_w, M, stream);
                        }
                        run_dynamic_sconv(d_k_proj, lw.k_sconv_sw, SCONV_K_OFF, d_k_conv, vin_k);
                        if (lw.dense_mode == INK2_DENSE_FP8) {
                            launch_fp8_gemm_small_kv_dynw_fused(
                                v_in_ptr, lw.wv_fp8, lw.v_sconv_wp, d_v_proj, d_dyn_w, M, stream);
                        } else {
                            launch_int8_gemm_small_kv_dynw_fused(
                                v_in_ptr, lw.wv_int8, lw.v_sconv_wp, d_v_proj, d_dyn_w, M, stream);
                        }
                        run_dynamic_sconv(d_v_proj, lw.v_sconv_sw, SCONV_V_OFF, d_v_conv, vin_v);
                    } else {
                        if (lw.dense_mode == INK2_DENSE_FP8) {
                            if (!gemm_fp8_bf16(k_in_ptr, lw.wk_fp8, d_k_proj, M)) return false;
                            if (!gemm_bf16_f32(k_in_ptr, lw.k_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                            run_dynamic_sconv(d_k_proj, lw.k_sconv_sw, SCONV_K_OFF, d_k_conv, vin_k);
                            if (!gemm_fp8_bf16(v_in_ptr, lw.wv_fp8, d_v_proj, M)) return false;
                            if (!gemm_bf16_f32(v_in_ptr, lw.v_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                            run_dynamic_sconv(d_v_proj, lw.v_sconv_sw, SCONV_V_OFF, d_v_conv, vin_v);
                        } else {
                            if (!gemm_int8_bf16(k_in_ptr, lw.wk_int8, d_k_proj, M)) return false;
                            if (!gemm_bf16_f32(k_in_ptr, lw.k_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                            run_dynamic_sconv(d_k_proj, lw.k_sconv_sw, SCONV_K_OFF, d_k_conv, vin_k);
                            if (!gemm_int8_bf16(v_in_ptr, lw.wv_int8, d_v_proj, M)) return false;
                            if (!gemm_bf16_f32(v_in_ptr, lw.v_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                            run_dynamic_sconv(d_v_proj, lw.v_sconv_sw, SCONV_V_OFF, d_v_conv, vin_v);
                        }
                    }
                } else {
                    if (lw.dense_mode == INK2_DENSE_FP8) {
                        if (!gemm_fp8_bf16(k_in_ptr, lw.wk_fp8, d_k_proj, M)) return false;
                        if (!gemm_fp8_bf16(v_in_ptr, lw.wv_fp8, d_v_proj, M)) return false;
                    } else {
                        if (!gemm_int8_bf16(k_in_ptr, lw.wk_int8, d_k_proj, M)) return false;
                        if (!gemm_int8_bf16(v_in_ptr, lw.wv_int8, d_v_proj, M)) return false;
                    }
                    run_static_sconv(d_k_proj, lw.k_sconv_stat, SCONV_K_OFF, d_k_conv, vin_k, INK2_KV_DIM);
                    run_static_sconv(d_v_proj, lw.v_sconv_stat, SCONV_V_OFF, d_v_conv, vin_v, INK2_KV_DIM);
                }
            }
        } else if (lw.dense_mode == INK2_DENSE_NVFP4_ATTN && M >= 2u && M < INK2_DENSE_NVFP4_2TERM_MIN_M) {
            /* Direct small-M (M=2..63) fused NVFP4 BF16-TC attention & KV+dynW (zero dequant/cuBLAS!) */
            if (!lw.is_full && !has_messages) {
                launch_nvfp4_gemm_small_attn_fused(
                    d_q_normed, lw.wq_nvfp4,
                    lw.wr_nvfp4.data ? &lw.wr_nvfp4 : nullptr,
                    lw.wr_fp8.data   ? &lw.wr_fp8   : nullptr,
                    lw.wgate_nvfp4, lw.attn_sink_proj,
                    &lw.wk_nvfp4, &lw.wv_nvfp4,
                    d_q_proj, d_r_proj, d_attn_gate, d_sinks, d_k_proj, d_v_proj, M, stream);
                run_static_sconv(d_k_proj, lw.k_sconv_stat, SCONV_K_OFF, d_k_conv, vin_k, INK2_KV_DIM);
                run_static_sconv(d_v_proj, lw.v_sconv_stat, SCONV_V_OFF, d_v_conv, vin_v, INK2_KV_DIM);
            } else {
                launch_nvfp4_gemm_small_attn_fused(
                    d_q_normed, lw.wq_nvfp4,
                    lw.wr_nvfp4.data ? &lw.wr_nvfp4 : nullptr,
                    lw.wr_fp8.data   ? &lw.wr_fp8   : nullptr,
                    lw.wgate_nvfp4, lw.attn_sink_proj,
                    nullptr, nullptr,
                    d_q_proj, d_r_proj, d_attn_gate, d_sinks, nullptr, nullptr, M, stream);
                if (lw.is_full) {
                    launch_nvfp4_gemm_small_kv_dynw_fused(
                        k_in_ptr, lw.wk_nvfp4, lw.k_sconv_wp, d_k_proj, d_dyn_w, M, stream);
                    run_dynamic_sconv(d_k_proj, lw.k_sconv_sw, SCONV_K_OFF, d_k_conv, vin_k);
                    launch_nvfp4_gemm_small_kv_dynw_fused(
                        v_in_ptr, lw.wv_nvfp4, lw.v_sconv_wp, d_v_proj, d_dyn_w, M, stream);
                    run_dynamic_sconv(d_v_proj, lw.v_sconv_sw, SCONV_V_OFF, d_v_conv, vin_v);
                } else {
                    if (!gemm_nvfp4_bf16(k_in_ptr, lw.wk_nvfp4, d_k_proj, M)) return false;
                    if (!gemm_nvfp4_bf16(v_in_ptr, lw.wv_nvfp4, d_v_proj, M)) return false;
                    run_static_sconv(d_k_proj, lw.k_sconv_stat, SCONV_K_OFF, d_k_conv, vin_k, INK2_KV_DIM);
                    run_static_sconv(d_v_proj, lw.v_sconv_stat, SCONV_V_OFF, d_v_conv, vin_v, INK2_KV_DIM);
                }
            }
        } else if (lw.dense_mode == INK2_DENSE_NVFP4_ATTN &&
                   M >= INK2_DENSE_NVFP4_2TERM_MIN_M &&
                   d_nvfp4_act_scratch != nullptr &&
                   lw.wq_nvfp4.scale_T != nullptr) {
            /* Native SM121 Early-TMA 2-Term NVFP4 Dense Prefill: quant-once on d_q_normed! */
            if (!launch_nvfp4_quant_act_2term(d_q_normed, d_nvfp4_act_scratch, M, INK2_H, stream)) return false;
            if (!lw.is_full && !has_messages) {
                /* SWA without messages: share quantized d_q_normed across Q, Gate, R, K, V (5 GEMMs, 1 quant!) */
                if (!launch_nvfp4_dense_prefill_2term_prequant(d_nvfp4_act_scratch, lw.wq_nvfp4, d_q_proj, d_nvfp4_bn_done, M, false, stream)) return false;
                if (!launch_nvfp4_dense_prefill_2term_prequant(d_nvfp4_act_scratch, lw.wgate_nvfp4, d_attn_gate, d_nvfp4_bn_done, M, false, stream)) return false;
                if (lw.wr_fp8.data) {
                    if (!gemm_fp8_bf16(d_q_normed, lw.wr_fp8, d_r_proj, M)) return false;
                } else {
                    if (!launch_nvfp4_dense_prefill_2term_prequant(d_nvfp4_act_scratch, lw.wr_nvfp4, d_r_proj, d_nvfp4_bn_done, M, false, stream)) return false;
                }
                if (!launch_nvfp4_dense_prefill_2term_prequant(d_nvfp4_act_scratch, lw.wk_nvfp4, d_k_proj, d_nvfp4_bn_done, M, false, stream)) return false;
                if (!launch_nvfp4_dense_prefill_2term_prequant(d_nvfp4_act_scratch, lw.wv_nvfp4, d_v_proj, d_nvfp4_bn_done, M, true, stream)) return false;
                if (!gemm_bf16_f32(d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                run_static_sconv(d_k_proj, lw.k_sconv_stat, SCONV_K_OFF, d_k_conv, vin_k, INK2_KV_DIM);
                run_static_sconv(d_v_proj, lw.v_sconv_stat, SCONV_V_OFF, d_v_conv, vin_v, INK2_KV_DIM);
            } else {
                const bool wr_is_nvfp4 = (lw.wr_fp8.data == nullptr);
                if (!launch_nvfp4_dense_prefill_2term_prequant(d_nvfp4_act_scratch, lw.wq_nvfp4, d_q_proj, d_nvfp4_bn_done, M, false, stream)) return false;
                if (!launch_nvfp4_dense_prefill_2term_prequant(d_nvfp4_act_scratch, lw.wgate_nvfp4, d_attn_gate, d_nvfp4_bn_done, M, !wr_is_nvfp4, stream)) return false;
                if (wr_is_nvfp4) {
                    if (!launch_nvfp4_dense_prefill_2term_prequant(d_nvfp4_act_scratch, lw.wr_nvfp4, d_r_proj, d_nvfp4_bn_done, M, true, stream)) return false;
                } else {
                    if (!gemm_fp8_bf16(d_q_normed, lw.wr_fp8, d_r_proj, M)) return false;
                }
                if (!gemm_bf16_f32(d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                if (!gemm_nvfp4_bf16(k_in_ptr, lw.wk_nvfp4, d_k_proj, M)) return false;
                if (!gemm_nvfp4_bf16(v_in_ptr, lw.wv_nvfp4, d_v_proj, M)) return false;
                if (lw.is_full) {
                    if (!gemm_bf16_f32(k_in_ptr, lw.k_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                    run_dynamic_sconv(d_k_proj, lw.k_sconv_sw, SCONV_K_OFF, d_k_conv, vin_k);
                    if (!gemm_bf16_f32(v_in_ptr, lw.v_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                    run_dynamic_sconv(d_v_proj, lw.v_sconv_sw, SCONV_V_OFF, d_v_conv, vin_v);
                } else {
                    run_static_sconv(d_k_proj, lw.k_sconv_stat, SCONV_K_OFF, d_k_conv, vin_k, INK2_KV_DIM);
                    run_static_sconv(d_v_proj, lw.v_sconv_stat, SCONV_V_OFF, d_v_conv, vin_v, INK2_KV_DIM);
                }
            }
        } else {
            if (lw.dense_mode == INK2_DENSE_BF16) {
                if (!gemm_bf16_bf16(d_q_normed, lw.wq_du, d_q_proj, M, INK2_Q_DIM, INK2_H)) return false;
                if (!gemm_bf16_bf16(k_in_ptr,   lw.wk_dv, d_k_proj, M, INK2_KV_DIM, INK2_H)) return false;
                if (!gemm_bf16_bf16(v_in_ptr,   lw.wv_dv, d_v_proj, M, INK2_KV_DIM, INK2_H)) return false;
                if (!gemm_bf16_bf16(d_q_normed, lw.wr_du, d_r_proj, M, INK2_REL_DIM, INK2_H)) return false;
                if (!gemm_bf16_f32 (d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                if (!gemm_bf16_bf16(d_q_normed, lw.gate_attn, d_attn_gate, M, INK2_Q_DIM, INK2_H)) return false;
            } else if (lw.dense_mode == INK2_DENSE_FP8) {
                if (!gemm_fp8_bf16(d_q_normed, lw.wq_fp8, d_q_proj, M)) return false;
                if (!gemm_fp8_bf16(k_in_ptr,   lw.wk_fp8, d_k_proj, M)) return false;
                if (!gemm_fp8_bf16(v_in_ptr,   lw.wv_fp8, d_v_proj, M)) return false;
                if (!gemm_fp8_bf16(d_q_normed, lw.wr_fp8, d_r_proj, M)) return false;
                if (!gemm_bf16_f32(d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                if (!gemm_fp8_bf16(d_q_normed, lw.wgate_fp8, d_attn_gate, M)) return false;
            } else if (lw.dense_mode == INK2_DENSE_INT8) {
                if (!gemm_int8_bf16(d_q_normed, lw.wq_int8, d_q_proj, M)) return false;
                if (!gemm_int8_bf16(k_in_ptr,   lw.wk_int8, d_k_proj, M)) return false;
                if (!gemm_int8_bf16(v_in_ptr,   lw.wv_int8, d_v_proj, M)) return false;
                if (!gemm_int8_bf16(d_q_normed, lw.wr_int8, d_r_proj, M)) return false;
                if (!gemm_bf16_f32 (d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                if (!gemm_int8_bf16(d_q_normed, lw.wgate_int8, d_attn_gate, M)) return false;
            } else {
                if (!gemm_nvfp4_bf16(d_q_normed, lw.wq_nvfp4, d_q_proj, M)) return false;
                if (!gemm_nvfp4_bf16(k_in_ptr,   lw.wk_nvfp4, d_k_proj, M)) return false;
                if (!gemm_nvfp4_bf16(v_in_ptr,   lw.wv_nvfp4, d_v_proj, M)) return false;
                if (lw.wr_fp8.data) {
                    if (!gemm_fp8_bf16(d_q_normed, lw.wr_fp8, d_r_proj, M)) return false;
                } else {
                    if (!gemm_nvfp4_bf16(d_q_normed, lw.wr_nvfp4, d_r_proj, M)) return false;
                }
                if (!gemm_bf16_f32(d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                if (!gemm_nvfp4_bf16(d_q_normed, lw.wgate_nvfp4, d_attn_gate, M)) return false;
            }

            if (lw.is_full) {
                if (!gemm_bf16_f32(k_in_ptr, lw.k_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                run_dynamic_sconv(d_k_proj, lw.k_sconv_sw, SCONV_K_OFF, d_k_conv, vin_k);
                if (!gemm_bf16_f32(v_in_ptr, lw.v_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                run_dynamic_sconv(d_v_proj, lw.v_sconv_sw, SCONV_V_OFF, d_v_conv, vin_v);
            } else {
                run_static_sconv(d_k_proj, lw.k_sconv_stat, SCONV_K_OFF, d_k_conv, vin_k, INK2_KV_DIM);
                run_static_sconv(d_v_proj, lw.v_sconv_stat, SCONV_V_OFF, d_v_conv, vin_v, INK2_KV_DIM);
            }
        }

        /* 4. Q/Rel L2Clip + LogScale, RelLogits (or on-the-fly fused rel in prefill), K/V Norm + KV Cache Store & Attention (BF16 or FP8) */
        const bool use_fused_rel = is_prefill && !is_ragged && !is_verify && !is_verify_k && (M >= 16u);
        launch_q_rel_norm(d_q_proj, lw.q_clip_scale, d_q_ready,
                          d_r_proj, lw.rel_clip_scale, d_r_ready,
                          d_pos, lw.is_full, M, stream);
        if (!use_fused_rel) {
            launch_rel_logits(d_r_ready, lw.rel_proj, d_rel_logits, M, stream);
        }

        if (lw.is_full) {
            if (opts.kv_fp8) {
                launch_kv_norm_store_full_fp8_g32(d_k_conv, d_v_conv,
                                                  d_full_k_fp8, d_full_v_fp8, d_full_k_scale, d_full_v_scale,
                                                  lm.sub_idx, d_page_tables, max_pages_per_seq, d_slot_ids, d_pos, M, stream);
                if (is_verify_k) {
                    launch_attn_full_verify_slot0_k_fp8_g32(d_q_ready,
                                                            d_full_k_fp8, d_full_v_fp8, d_full_k_scale, d_full_v_scale,
                                                            lm.sub_idx, d_page_tables, max_pages_per_seq,
                                                            d_rel_logits, d_sinks, d_attn_gate,
                                                            d_k16_base_pos, d_attn_out, verify_slot0_k, stream);
                } else if (is_verify) {
                    launch_attn_full_verify_batch_k_fp8_g32(d_q_ready,
                                                            d_full_k_fp8, d_full_v_fp8, d_full_k_scale, d_full_v_scale,
                                                            lm.sub_idx, d_page_tables, max_pages_per_seq,
                                                            d_rel_logits, d_sinks, d_attn_gate,
                                                            d_verify_slots, d_verify_base_pos, d_attn_out, verify_B, vK, stream);
                } else if (is_ragged) {
                    launch_attn_full_ragged_fp8_g32(d_q_ready,
                                                    d_full_k_fp8, d_full_v_fp8, d_full_k_scale, d_full_v_scale,
                                                    lm.sub_idx, d_page_tables, max_pages_per_seq,
                                                    d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
                                                    d_rel_logits, d_sinks, d_attn_gate, d_attn_out,
                                                    ragged_n_seg, ragged_max_seg_len, stream);
                } else if (use_fused_rel) {
                    launch_attn_full_prefill_fp8_g32_fused_rel(d_q_ready,
                                                               d_full_k_fp8, d_full_v_fp8, d_full_k_scale, d_full_v_scale,
                                                               lm.sub_idx, d_page_tables, max_pages_per_seq,
                                                               d_r_ready, lw.rel_proj, d_sinks, d_attn_gate,
                                                               d_slot_ids, d_pos, d_attn_out, M, stream);
                } else {
                    launch_attn_full_fp8_g32(d_q_ready,
                                             d_full_k_fp8, d_full_v_fp8, d_full_k_scale, d_full_v_scale,
                                             lm.sub_idx, d_page_tables, max_pages_per_seq,
                                             d_rel_logits, d_sinks, d_attn_gate, d_slot_ids, d_pos,
                                             d_attn_out, M, is_prefill, stream);
                }
            } else {
                launch_kv_norm_store_full(d_k_conv, d_v_conv, d_full_k, d_full_v, lm.sub_idx,
                                          d_page_tables, max_pages_per_seq, d_slot_ids, d_pos, M, stream);
                if (is_verify_k) {
                    launch_attn_full_verify_slot0_k(d_q_ready, d_full_k, d_full_v, lm.sub_idx,
                                                    d_page_tables, max_pages_per_seq,
                                                    d_rel_logits, d_sinks, d_attn_gate,
                                                    d_k16_base_pos, d_attn_out, verify_slot0_k, stream);
                } else if (is_verify) {
                    launch_attn_full_verify_batch_k(d_q_ready, d_full_k, d_full_v, lm.sub_idx,
                                                    d_page_tables, max_pages_per_seq,
                                                    d_rel_logits, d_sinks, d_attn_gate,
                                                    d_verify_slots, d_verify_base_pos, d_attn_out, verify_B, vK, stream);
                } else if (is_ragged) {
                    launch_attn_full_ragged(d_q_ready, d_full_k, d_full_v, lm.sub_idx,
                                            d_page_tables, max_pages_per_seq,
                                            d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
                                            d_rel_logits, d_sinks, d_attn_gate, d_attn_out,
                                            ragged_n_seg, ragged_max_seg_len, stream);
                } else if (use_fused_rel) {
                    launch_attn_full_prefill_fused_rel(d_q_ready, d_full_k, d_full_v, lm.sub_idx,
                                                       d_page_tables, max_pages_per_seq,
                                                       d_r_ready, lw.rel_proj, d_sinks, d_attn_gate,
                                                       d_slot_ids, d_pos, d_attn_out, M, stream);
                } else {
                    launch_attn_full(d_q_ready, d_full_k, d_full_v, lm.sub_idx,
                                     d_page_tables, max_pages_per_seq,
                                     d_rel_logits, d_sinks, d_attn_gate, d_slot_ids, d_pos, d_attn_out, M, stream);
                }
            }
        } else if (is_verify_k) {
            /* Transactional K_ver <= 16 slot-0 verify: normalize into d_k16_swa_k/v[sub_idx] without
             * mutating the ring; accepted prefixes are committed in 1 launch after verify! */
            __nv_bfloat16* vk = d_k16_swa_k + (size_t)lm.sub_idx * SCONV_K16_CAP * INK2_KV_DIM;
            __nv_bfloat16* vv = d_k16_swa_v + (size_t)lm.sub_idx * SCONV_K16_CAP * INK2_KV_DIM;
            launch_kv_norm_only(d_k_conv, d_v_conv, vk, vv, M, stream);
            if (opts.kv_fp8) {
                launch_attn_sliding_verify_slot0_k_fp8_g32(d_q_ready,
                                                           d_swa_k_fp8, d_swa_v_fp8, d_swa_k_scale, d_swa_v_scale,
                                                           vk, vv, lm.sub_idx, d_k16_base_pos,
                                                           d_rel_logits, d_sinks, d_attn_gate,
                                                           d_attn_out, verify_slot0_k, stream);
            } else {
                launch_attn_sliding_verify_slot0_k(d_q_ready, d_swa_k, d_swa_v, vk, vv,
                                                   lm.sub_idx, d_k16_base_pos,
                                                   d_rel_logits, d_sinks, d_attn_gate,
                                                   d_attn_out, verify_slot0_k, stream);
            }
        } else if (is_verify) {
            /* Transactional B x K_ver verify: normalize into d_swa_verify_k/v[sub_idx] without
             * mutating the ring; accepted prefixes are committed in 1 launch after verify! */
            __nv_bfloat16* vk = d_swa_verify_k + (size_t)lm.sub_idx * (size_t)max_verify_rows * INK2_KV_DIM;
            __nv_bfloat16* vv = d_swa_verify_v + (size_t)lm.sub_idx * (size_t)max_verify_rows * INK2_KV_DIM;
            launch_kv_norm_only(d_k_conv, d_v_conv, vk, vv, M, stream);
            if (opts.kv_fp8) {
                launch_attn_sliding_verify_batch_k_fp8_g32(d_q_ready,
                                                           d_swa_k_fp8, d_swa_v_fp8, d_swa_k_scale, d_swa_v_scale,
                                                           vk, vv, lm.sub_idx, d_verify_slots, d_verify_base_pos,
                                                           d_rel_logits, d_sinks, d_attn_gate, d_attn_out, verify_B, vK, stream);
            } else {
                launch_attn_sliding_verify_batch_k(d_q_ready, d_swa_k, d_swa_v, vk, vv,
                                                   lm.sub_idx, d_verify_slots, d_verify_base_pos,
                                                   d_rel_logits, d_sinks, d_attn_gate, d_attn_out, verify_B, vK, stream);
            }
        } else if (is_ragged) {
            /* Race-free fused ragged multi-session SWA prefill: normalize into scratch, attend, then commit ring! */
            launch_kv_norm_only(d_k_conv, d_v_conv, d_k_proj, d_v_proj, M, stream);
            if (opts.kv_fp8) {
                launch_attn_sliding_ragged_fp8_g32(d_q_ready,
                                                   d_swa_k_fp8, d_swa_v_fp8, d_swa_k_scale, d_swa_v_scale,
                                                   d_k_proj, d_v_proj, lm.sub_idx,
                                                   d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
                                                   d_rel_logits, d_sinks, d_attn_gate, d_attn_out,
                                                   ragged_n_seg, ragged_max_seg_len, stream);
                launch_kv_ring_commit_sliding_ragged_fp8_g32(d_k_proj, d_v_proj,
                                                             d_swa_k_fp8, d_swa_v_fp8, d_swa_k_scale, d_swa_v_scale,
                                                             lm.sub_idx, d_slot_ids, d_pos,
                                                             d_tok_seg, d_tok_local_idx, d_seg_len, M, stream);
            } else {
                launch_attn_sliding_ragged(d_q_ready, d_swa_k, d_swa_v, d_k_proj, d_v_proj, lm.sub_idx,
                                           d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos,
                                           d_rel_logits, d_sinks, d_attn_gate, d_attn_out,
                                           ragged_n_seg, ragged_max_seg_len, stream);
                launch_kv_ring_commit_sliding_ragged(d_k_proj, d_v_proj, d_swa_k, d_swa_v, lm.sub_idx,
                                                     d_slot_ids, d_pos,
                                                     d_tok_seg, d_tok_local_idx, d_seg_len, M, stream);
            }
        } else if (is_prefill) {
            /* Race-free chunked SWA prefill: normalize into scratch d_k_proj/d_v_proj,
             * attend over [ring (kp < start_pos) + chunk (kp >= start_pos)], then commit ring! */
            launch_kv_norm_only(d_k_conv, d_v_conv, d_k_proj, d_v_proj, M, stream);
            if (opts.kv_fp8) {
                if (use_fused_rel) {
                    launch_attn_sliding_prefill_fp8_g32_fused_rel(d_q_ready,
                                                                  d_swa_k_fp8, d_swa_v_fp8, d_swa_k_scale, d_swa_v_scale,
                                                                  d_k_proj, d_v_proj, lm.sub_idx, prefill_sess, prefill_start_pos,
                                                                  d_r_ready, lw.rel_proj, d_sinks, d_attn_gate, d_attn_out, M, stream);
                } else {
                    launch_attn_sliding_prefill_fp8_g32(d_q_ready,
                                                        d_swa_k_fp8, d_swa_v_fp8, d_swa_k_scale, d_swa_v_scale,
                                                        d_k_proj, d_v_proj, lm.sub_idx, prefill_sess, prefill_start_pos,
                                                        d_rel_logits, d_sinks, d_attn_gate, d_attn_out, M, stream);
                }
                launch_kv_ring_commit_sliding_fp8_g32(d_k_proj, d_v_proj,
                                                      d_swa_k_fp8, d_swa_v_fp8, d_swa_k_scale, d_swa_v_scale,
                                                      lm.sub_idx, prefill_sess, prefill_start_pos, M, stream);
            } else {
                if (use_fused_rel) {
                    launch_attn_sliding_prefill_fused_rel(d_q_ready, d_swa_k, d_swa_v, d_k_proj, d_v_proj,
                                                         lm.sub_idx, prefill_sess, prefill_start_pos,
                                                         d_r_ready, lw.rel_proj, d_sinks, d_attn_gate, d_attn_out, M, stream);
                } else {
                    launch_attn_sliding_prefill(d_q_ready, d_swa_k, d_swa_v, d_k_proj, d_v_proj,
                                                lm.sub_idx, prefill_sess, prefill_start_pos,
                                                d_rel_logits, d_sinks, d_attn_gate, d_attn_out, M, stream);
                }
                launch_kv_ring_commit_sliding(d_k_proj, d_v_proj, d_swa_k, d_swa_v,
                                              lm.sub_idx, prefill_sess, prefill_start_pos, M, stream);
            }
        } else {
            if (opts.kv_fp8) {
                launch_kv_norm_store_sliding_fp8_g32(d_k_conv, d_v_conv,
                                                     d_swa_k_fp8, d_swa_v_fp8, d_swa_k_scale, d_swa_v_scale,
                                                     lm.sub_idx, d_slot_ids, d_pos, M, stream);
                launch_attn_sliding_fp8_g32(d_q_ready,
                                            d_swa_k_fp8, d_swa_v_fp8, d_swa_k_scale, d_swa_v_scale,
                                            lm.sub_idx, d_rel_logits, d_sinks, d_attn_gate,
                                            d_slot_ids, d_pos, d_attn_out, M, stream);
            } else {
                launch_kv_norm_store_sliding(d_k_conv, d_v_conv, d_swa_k, d_swa_v, lm.sub_idx,
                                             d_slot_ids, d_pos, M, stream);
                launch_attn_sliding(d_q_ready, d_swa_k, d_swa_v, lm.sub_idx,
                                    d_rel_logits, d_sinks, d_attn_gate, d_slot_ids, d_pos, d_attn_out, M, stream);
            }
        }

        /* 5. Output projection + post-attention sconv */
        if (lw.dense_mode == INK2_DENSE_BF16) {
            if (!gemm_bf16_bf16(d_attn_out, lw.wo_ud, d_wo_out, M, INK2_H, INK2_Q_DIM)) return false;
        } else if (lw.dense_mode == INK2_DENSE_FP8) {
            if (!gemm_fp8_bf16(d_attn_out, lw.wo_fp8, d_wo_out, M)) return false;
        } else if (lw.dense_mode == INK2_DENSE_INT8) {
            if (!gemm_int8_bf16(d_attn_out, lw.wo_int8, d_wo_out, M)) return false;
        } else {
            if (!gemm_nvfp4_bf16(d_attn_out, lw.wo_nvfp4, d_wo_out, M)) return false;
        }
        run_static_sconv(d_wo_out, lw.attn_sconv, SCONV_ATTN_OFF, d_attn_conv, vin_attn, INK2_H);

        /* 6. Block boundary update & residual */
        if (is_boundary) {
            __nv_bfloat16* dst_b = (num_blocks == 0u) ? d_b0 :
                                   (num_blocks == 1u) ? d_b1 :
                                   (num_blocks == 2u) ? d_b2 : d_b3;
            CUDA_CHECK(cudaMemcpyAsync(dst_b, d_h_cur, n_h * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
            block_ptrs[num_blocks++] = dst_b;
            launch_bf16_to_f32(d_attn_conv, d_res_f32, (uint32_t)n_h, stream);
        } else {
            launch_residual_add_bf16_to_f32(d_h_cur, d_attn_conv, d_res_f32, (uint32_t)n_h, stream);
        }
        if (steered_active && ((h_steer_bank.union_attn_mask >> log_idx) & 1ULL)) {
            launch_svec_steer_f32(d_res_f32, d_slot_ids, d_slot_steering, d_steer_bank,
                                  log_idx, /*is_attn=*/true, M, stream);
        }

        /* 7. MLP BlockAttentionResidual (+ MessageGate if pass 1/2) + RMSNorm */
        if (has_messages) {
            launch_block_attn_res(block_ptrs, num_blocks, d_res_f32, nullptr,
                                  lw.mlp_res_q, 1u, d_mlp_in, M, stream);
            const float* mlp_msg = d_msgs + 3u * n_h;
            if (!run_message_gate_rmsnorm(lw.ctrl[3], d_mlp_in, mlp_msg, lw.mlp_norm, d_mlp_normed, M)) return false;
        } else {
            launch_block_attn_res_rmsnorm(block_ptrs, num_blocks, d_res_f32, nullptr,
                                          lw.mlp_res_q, lw.mlp_norm, d_mlp_normed, M, stream);
        }

        /* 8. MoE Router + Native NVFP4 / MXFP8 Experts */
        launch_moe_router(d_mlp_normed, lw.router_w, lw.router_bias,
                          d_r_scores, d_r_biased, d_top_idx, d_top_w, M, stream);
        if (!lw.is_mxfp8) {
            launch_moe_nvfp4(d_mlp_normed, d_top_idx, d_top_w,
                             lw.w13, lw.w13_scale, lw.w13_factor,
                             lw.w2, lw.w2_scale, lw.w2_factor,
                             d_moe_act, d_moe_out, M, stream);
        } else {
            launch_moe_mxfp8(d_mlp_normed, d_top_idx, d_top_w,
                             lw.w13, lw.w13_scale,
                             lw.w2, lw.w2_scale,
                             d_moe_act, d_moe_out, M, stream);
        }

        /* 9. Post-MLP sconv + final layer residual -> d_h_cur */
        run_static_sconv(d_moe_out, lw.mlp_sconv, SCONV_MLP_OFF, d_mlp_conv, vin_mlp, INK2_H);
        launch_residual_add_f32_bf16_to_bf16(d_res_f32, d_mlp_conv, d_h_cur, (uint32_t)n_h, stream);
        if (steered_active && ((h_steer_bank.union_ffn_mask >> log_idx) & 1ULL)) {
            launch_svec_steer_bf16(d_h_cur, d_slot_ids, d_slot_steering, d_steer_bank,
                                   log_idx, /*is_attn=*/false, M, stream);
        }
        return true;
    }

    void debug_print_hidden(int visit, const char* tag, const __nv_bfloat16* d_h, uint32_t M) {
        std::vector<uint16_t> row(INK2_H);
        cudaStreamSynchronize(stream);
        cudaMemcpy(row.data(), d_h + (size_t)(M - 1u) * INK2_H, INK2_H * 2u, cudaMemcpyDeviceToHost);
        double sq = 0.0;
        for (uint32_t i = 0u; i < INK2_H; ++i) {
            double v = bf16_bits_to_f32(row[i]);
            sq += v * v;
        }
        std::fprintf(stderr, "[DBG visit=%2d %-12s] l2=%.4f rms=%.5f head4=[%.4f, %.4f, %.4f, %.4f]\n",
                     visit, tag, std::sqrt(sq), std::sqrt(sq / INK2_H),
                     bf16_bits_to_f32(row[0]), bf16_bits_to_f32(row[1]),
                     bf16_bits_to_f32(row[2]), bf16_bits_to_f32(row[3]));
    }

    bool save_dspark_tap(uint32_t tap_idx, const __nv_bfloat16* d_src, uint32_t M,
                         bool pack_taps, bool use_k16_buf = false) {
        if (pack_taps) {
            __nv_bfloat16* dst_base = use_k16_buf ? d_k16_taps_packed : d_verify_taps_packed;
            const size_t row_bytes = (size_t)INK2_H * sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMemcpy2DAsync(
                dst_base + (size_t)tap_idx * INK2_H,
                4u * row_bytes,
                d_src,
                row_bytes,
                row_bytes,
                (size_t)M,
                cudaMemcpyDeviceToDevice,
                stream));
        } else {
            const size_t h_bytes = (size_t)M * INK2_H * sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMemcpyAsync(
                d_dspark_taps[tap_idx], d_src, h_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        return true;
    }

    bool forward_trunk(uint32_t M,
                       bool is_prefill,
                       uint32_t prefill_sess,
                       uint32_t prefill_start_pos,
                       const uint32_t* d_slot_ids,
                       const uint32_t* d_pos,
                       bool dump_debug = false,
                       uint32_t verify_B = 0u,
                       bool record_taps = false,
                       bool pack_taps = false,
                       uint32_t ragged_n_seg = 0u,
                       uint32_t ragged_max_seg_len = 0u,
                       uint32_t verify_slot0_k = 0u,
                       uint32_t verify_K = 0u,
                       bool steered_active = false,
                       const sparkles::ImageSpanPayload* vis_images = nullptr,
                       uint32_t vis_num_images = 0u,
                       uint32_t vis_sub_begin = 0u) {
        const size_t n_h = (size_t)M * INK2_H;
        const size_t h_bytes = n_h * sizeof(__nv_bfloat16);
        const bool use_k16_taps = (verify_slot0_k > 0u);

        launch_embed_norm(d_tok_in, d_embed, d_embed_norm, d_h_cur, M, stream);
        /* CRITICAL MATH INVARIANT: Inject encoded [N_vis, 2304] BF16 vision embeddings into d_h_cur
         * IMMEDIATELY AFTER launch_embed_norm() and BEFORE logical layer 0 (never re-normalize vision rows!). */
        if (vis_images && vis_num_images > 0u) {
            if (!vision) {
                std::fprintf(stderr, "Inkling2: multimodal prefill requested but vision encoder is not loaded\n");
                return false;
            }
            const uint32_t sub_end = vis_sub_begin + M;
            for (uint32_t ji = 0u; ji < vis_num_images; ++ji) {
                const sparkles::ImageSpanPayload& img = vis_images[ji];
                const uint32_t span_begin = img.meta.tok_offset;
                const uint32_t span_end   = span_begin + img.meta.tok_len;
                const uint32_t ov_begin   = std::max(vis_sub_begin, span_begin);
                const uint32_t ov_end     = std::min(sub_end, span_end);
                if (ov_begin >= ov_end) continue;
                const auto* prep = static_cast<const Inkling2PreparedImage*>(img.backend_data.get());
                if (!prep || prep->num_tokens != img.meta.tok_len) {
                    std::fprintf(stderr, "Inkling2: invalid Inkling2PreparedImage payload in multimodal prefill\n");
                    return false;
                }
                const __nv_bfloat16* d_vis = inkling2_vision_encode_cached(vision, *prep, stream);
                if (!d_vis) {
                    std::fprintf(stderr, "Inkling2: inkling2_vision_encode_cached failed\n");
                    return false;
                }
                const uint32_t ov_len  = ov_end - ov_begin;
                const uint32_t src_row = ov_begin - span_begin;
                const uint32_t dst_row = ov_begin - vis_sub_begin;
                CUDA_CHECK(cudaMemcpyAsync(
                    d_h_cur + (size_t)dst_row * INK2_H,
                    d_vis   + (size_t)src_row * INK2_H,
                    (size_t)ov_len * INK2_H * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
        if (dump_debug) debug_print_hidden(0, "embed", d_h_cur, M);

        const __nv_bfloat16* block_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        uint32_t num_blocks = 0u;
        uint32_t log_idx = 0u;

        /* Pre-loop: L = 0..5 */
        for (uint32_t L = 0u; L < INK2_LOOP_START; ++L, ++log_idx) {
            if (record_taps && log_idx == 5u) {
                if (!save_dspark_tap(0u, d_h_cur, M, pack_taps, use_k16_taps)) return false;
            }
            if (!run_single_logical_layer(log_idx, M, is_prefill, prefill_sess, prefill_start_pos, d_slot_ids, d_pos,
                                          block_ptrs, num_blocks, false, verify_B, ragged_n_seg, ragged_max_seg_len, verify_slot0_k, verify_K, steered_active)) return false;
            if (dump_debug) {
                char tag[32]; std::snprintf(tag, sizeof(tag), "L%u", L);
                debug_print_hidden((int)log_idx + 1, tag, d_h_cur, M);
            }
        }

        /* Save pre_loop_hidden_states (pre_loop_block_states is [b0], num_blocks == 1) */
        CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_h, d_h_cur, h_bytes, cudaMemcpyDeviceToDevice, stream));

        /* Loop Pass 0: L = 6..17 (no messages) */
        for (uint32_t i = 0u; i < INK2_LOOP_LEN; ++i, ++log_idx) {
            if (!run_single_logical_layer(log_idx, M, is_prefill, prefill_sess, prefill_start_pos, d_slot_ids, d_pos,
                                          block_ptrs, num_blocks, false, verify_B, ragged_n_seg, ragged_max_seg_len, verify_slot0_k, verify_K, steered_active)) return false;
            if (dump_debug) {
                char tag[32]; std::snprintf(tag, sizeof(tag), "P0_L%u", INK2_LOOP_START + i);
                debug_print_hidden((int)log_idx + 1, tag, d_h_cur, M);
            }
        }

        /* Loop Passes 1 and 2: reset to pre_loop, pass messages from [prev_b2, prev_h18] */
        for (uint32_t pass = 1u; pass < INK2_LOOP_PASSES; ++pass) {
            CUDA_CHECK(cudaMemcpyAsync(d_prev_b2,  d_b2,    h_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_prev_h18, d_h_cur, h_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_h_cur, d_pre_loop_h, h_bytes, cudaMemcpyDeviceToDevice, stream));
            num_blocks = 1u; /* back to [b0] */
            block_ptrs[0] = d_b0;

            const __nv_bfloat16* prev_b_list[1] = {d_prev_b2};
            for (uint32_t i = 0u; i < INK2_LOOP_LEN; ++i, ++log_idx) {
                if (record_taps && log_idx == 23u) {
                    if (!save_dspark_tap(1u, d_h_cur, M, pack_taps, use_k16_taps)) return false;
                } else if (record_taps && log_idx == 41u) {
                    if (!save_dspark_tap(2u, d_h_cur, M, pack_taps, use_k16_taps)) return false;
                }
                const float* mq = d_msg_queries + (size_t)i * 4u * INK2_H;
                launch_block_attn_res(prev_b_list, 1u, nullptr, d_prev_h18, mq, 4u, d_msgs, M, stream);
                if (!run_single_logical_layer(log_idx, M, is_prefill, prefill_sess, prefill_start_pos, d_slot_ids, d_pos,
                                              block_ptrs, num_blocks, true, verify_B, ragged_n_seg, ragged_max_seg_len, verify_slot0_k, verify_K, steered_active)) return false;
                if (dump_debug) {
                    char tag[32]; std::snprintf(tag, sizeof(tag), "P%u_L%u", pass, INK2_LOOP_START + i);
                    debug_print_hidden((int)log_idx + 1, tag, d_h_cur, M);
                }
            }
        }

        /* Post-loop: L = 18..23 */
        for (uint32_t L = INK2_LOOP_END; L < INK2_N_PHYS; ++L, ++log_idx) {
            if (!run_single_logical_layer(log_idx, M, is_prefill, prefill_sess, prefill_start_pos, d_slot_ids, d_pos,
                                          block_ptrs, num_blocks, false, verify_B, ragged_n_seg, ragged_max_seg_len, verify_slot0_k, verify_K, steered_active)) return false;
            if (dump_debug) {
                char tag[32]; std::snprintf(tag, sizeof(tag), "L%u", L);
                debug_print_hidden((int)log_idx + 1, tag, d_h_cur, M);
            }
        }

        /* Final BlockAttentionResidual + final RMSNorm -> d_h_next (fused!) */
        launch_block_attn_res_rmsnorm(block_ptrs, num_blocks, nullptr, d_h_cur,
                                      d_output_res_q, d_final_norm, d_h_next, M, stream);
        if (record_taps) {
            if (!save_dspark_tap(3u, d_h_next, M, pack_taps, use_k16_taps)) return false;
        }
        if (dump_debug) debug_print_hidden(49, "final_norm", d_h_next, M);
        return true;
    }

    void warm_lazy_kernels_for_capture() {
        /* Eagerly initialize MoE grouped workspace (cap_M >= max(max_M, 2048)), router_done flag,
         * and cuBLAS heuristics on scratch buffers BEFORE any CUDA Graph capture can occur, so
         * g_moe_scratch NEVER reallocates/frees pointers baked into captured CUDA Graphs! */
        const uint32_t warm_M = std::max(2u, max_M);
        cudaMemsetAsync(d_mlp_normed, 0, (size_t)warm_M * INK2_H * sizeof(__nv_bfloat16), stream);
        cudaMemsetAsync(d_top_idx, 0, (size_t)warm_M * INK2_TOP_K * sizeof(int32_t), stream);
        cudaMemsetAsync(d_top_w, 0, (size_t)warm_M * INK2_TOP_K * sizeof(float), stream);
        launch_moe_router(d_mlp_normed, layers[0].router_w, layers[0].router_bias,
                          d_r_scores, d_r_biased, d_top_idx, d_top_w, 1u, stream);
        launch_moe_nvfp4(d_mlp_normed, d_top_idx, d_top_w,
                         layers[0].w13, layers[0].w13_scale, layers[0].w13_factor,
                         layers[0].w2, layers[0].w2_scale, layers[0].w2_factor,
                         d_moe_act, d_moe_out, warm_M, stream);
        launch_moe_mxfp8(d_mlp_normed, d_top_idx, d_top_w,
                         layers[INK2_MXFP8_START].w13, layers[INK2_MXFP8_START].w13_scale,
                         layers[INK2_MXFP8_START].w2, layers[INK2_MXFP8_START].w2_scale,
                         d_moe_act, d_moe_out, warm_M, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     64, 32, (int)INK2_H,
                     &alpha,
                     d_embed, CUDA_R_16BF, (int)INK2_H,
                     d_h_cur, CUDA_R_16BF, (int)INK2_H,
                     &beta,
                     d_gate_z, CUDA_R_32F, 64,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cudaStreamSynchronize(stream);
    }

    bool ensure_decode_graph(uint32_t B, bool all_greedy, bool steered_active = false) {
        if (!opts.use_cuda_graph || B == 0u || B > MAX_DECODE_GRAPH_B) return false;
        if (steered_active && !steer_bank_ready) steered_active = false;
        cudaGraph_t&     g      = steered_active ? (all_greedy ? decode_steer_greedy_graph[B]  : decode_steer_logits_graph[B])
                                                 : (all_greedy ? decode_greedy_graph[B]        : decode_logits_graph[B]);
        cudaGraphExec_t& exec   = steered_active ? (all_greedy ? decode_steer_greedy_exec[B]   : decode_steer_logits_exec[B])
                                                 : (all_greedy ? decode_greedy_exec[B]         : decode_logits_exec[B]);
        bool&            failed = steered_active ? (all_greedy ? decode_steer_greedy_failed[B] : decode_steer_logits_failed[B])
                                                 : (all_greedy ? decode_greedy_failed[B]       : decode_logits_failed[B]);
        if (exec) return true;
        if (failed) return false;

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            cudaGetLastError();
            failed = true;
            return false;
        }
        bool ok = forward_trunk(B, /*is_prefill=*/false, 0u, 0u, d_slot_in, d_pos_in,
                                false, 0u, false, false, 0u, 0u, 0u, 0u, steered_active);
        if (ok) {
            /* Pure-greedy path uses zero-DRAM tiled online-argmax lm_head (softcap is monotonic);
             * non-greedy / penalized paths materialize FP32 d_logits for launch_sample_logits_gpu! */
            ok = all_greedy ? unembed_argmax_tok(d_h_next, d_tok_out, B)
                            : gemm_unembed_f32(d_h_next, d_logits, B);
        }
        cudaError_t ce = cudaStreamEndCapture(stream, &g);
        if (!ok || ce != cudaSuccess || !g) {
            if (g) { cudaGraphDestroy(g); g = nullptr; }
            cudaGetLastError();
            failed = true;
            std::fprintf(stderr, "[Inkling2Engine] Decode CUDA Graph capture failed for B=%u (%s%s); using eager fallback\n",
                         B, all_greedy ? "greedy" : "logits", steered_active ? ",steered" : "");
            return false;
        }
        if (cudaGraphInstantiate(&exec, g, 0) != cudaSuccess) {
            cudaGraphDestroy(g);
            g = nullptr;
            exec = nullptr;
            cudaGetLastError();
            failed = true;
            return false;
        }
        if (!in_warmup_capture) lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
        return true;
    }

    bool run_decode_batch_exec(uint32_t B, bool all_greedy, bool steered_active = false) {
        if (steered_active && !steer_bank_ready) steered_active = false;
        if (ensure_decode_graph(B, all_greedy, steered_active)) {
            cudaGraphExec_t exec = steered_active ? (all_greedy ? decode_steer_greedy_exec[B] : decode_steer_logits_exec[B])
                                                  : (all_greedy ? decode_greedy_exec[B]       : decode_logits_exec[B]);
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            return true;
        }
        if (!forward_trunk(B, /*is_prefill=*/false, 0u, 0u, d_slot_in, d_pos_in,
                           false, 0u, false, false, 0u, 0u, 0u, 0u, steered_active)) return false;
        if (all_greedy) {
            return unembed_argmax_tok(d_h_next, d_tok_out, B);
        }
        return gemm_unembed_f32(d_h_next, d_logits, B);
    }

    bool ensure_decode_taps_graph(uint32_t B, bool all_greedy, bool steered_active = false) {
        if (!opts.use_cuda_graph || !dspark || B == 0u || B > MAX_DECODE_GRAPH_B) return false;
        if (steered_active && !steer_bank_ready) steered_active = false;
        cudaGraph_t&     g      = steered_active ? (all_greedy ? decode_steer_taps_greedy_graph[B]  : decode_steer_taps_logits_graph[B])
                                                 : (all_greedy ? decode_taps_greedy_graph[B]        : decode_taps_logits_graph[B]);
        cudaGraphExec_t& exec   = steered_active ? (all_greedy ? decode_steer_taps_greedy_exec[B]   : decode_steer_taps_logits_exec[B])
                                                 : (all_greedy ? decode_taps_greedy_exec[B]         : decode_taps_logits_exec[B]);
        bool&            failed = steered_active ? (all_greedy ? decode_steer_taps_greedy_failed[B] : decode_steer_taps_logits_failed[B])
                                                 : (all_greedy ? decode_taps_greedy_failed[B]       : decode_taps_logits_failed[B]);
        if (exec) return true;
        if (failed) return false;

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            cudaGetLastError();
            failed = true;
            return false;
        }
        bool ok = forward_trunk(B, /*is_prefill=*/false, 0u, 0u, d_slot_in, d_pos_in,
                                /*dump_debug=*/false, /*verify_B=*/0u,
                                /*record_taps=*/true, /*pack_taps=*/true,
                                0u, 0u, 0u, 0u, steered_active);
        if (ok) {
            ok = all_greedy ? unembed_argmax_tok(d_h_next, d_tok_out, B)
                            : gemm_unembed_f32(d_h_next, d_logits, B);
        }
        cudaError_t ce = cudaStreamEndCapture(stream, &g);
        if (!ok || ce != cudaSuccess || !g) {
            if (g) { cudaGraphDestroy(g); g = nullptr; }
            cudaGetLastError();
            failed = true;
            std::fprintf(stderr, "[Inkling2Engine] Decode+Taps CUDA Graph capture failed for B=%u (%s%s); using eager fallback\n",
                         B, all_greedy ? "greedy" : "logits", steered_active ? ",steered" : "");
            return false;
        }
        if (cudaGraphInstantiate(&exec, g, 0) != cudaSuccess) {
            cudaGraphDestroy(g);
            g = nullptr;
            exec = nullptr;
            cudaGetLastError();
            failed = true;
            return false;
        }
        if (!in_warmup_capture) lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
        return true;
    }

    bool run_decode_taps_batch_exec(uint32_t B, bool all_greedy, bool steered_active = false) {
        if (steered_active && !steer_bank_ready) steered_active = false;
        if (ensure_decode_taps_graph(B, all_greedy, steered_active)) {
            cudaGraphExec_t exec = steered_active ? (all_greedy ? decode_steer_taps_greedy_exec[B] : decode_steer_taps_logits_exec[B])
                                                  : (all_greedy ? decode_taps_greedy_exec[B]       : decode_taps_logits_exec[B]);
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            return true;
        }
        if (!forward_trunk(B, /*is_prefill=*/false, 0u, 0u, d_slot_in, d_pos_in,
                           /*dump_debug=*/false, /*verify_B=*/0u,
                           /*record_taps=*/true, /*pack_taps=*/true,
                           0u, 0u, 0u, 0u, steered_active)) {
            return false;
        }
        if (all_greedy) {
            return unembed_argmax_tok(d_h_next, d_tok_out, B);
        }
        return gemm_unembed_f32(d_h_next, d_logits, B);
    }

    static inline bool is_valid_slot0_k_ver(uint32_t K_ver) {
        return K_ver == 2u || K_ver == 3u || K_ver == 4u || K_ver == 6u || K_ver == 8u;
    }

    static inline bool slot0_adaptive_k_env_enabled() {
        static int cached = -1;
        if (cached < 0) {
            const char* v = std::getenv("SPARKLES_INK2_ADAPTIVE_K");
            if (v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0)) {
                cached = 0;
            } else {
                cached = 1;
            }
        }
        return cached != 0;
    }

    static inline uint32_t slot0_force_k_env() {
        static int cached = -1;
        if (cached < 0) {
            const char* v = std::getenv("SPARKLES_INK2_FORCE_K");
            int val = 0;
            if (v && v[0] != '\0') {
                val = std::atoi(v);
                if (!is_valid_slot0_k_ver((uint32_t)val)) val = 0;
            }
            cached = val;
        }
        return (uint32_t)cached;
    }

    void reset_slot0_adaptive_state() {
        slot0_consec_full7      = 0u;
        slot0_consec_full_adapt = 0u;
        slot0_adapt_rounds      = 0u;
        slot0_cur_k_ver         = 8u;
        slot0_low_probe_ctr     = 0u;
        slot0_alpha_ema         = 0.72f;
    }

    uint32_t slot0_choose_k_ver(bool fast_greedy, uint32_t max_emit, uint32_t rem_ctx) {
        const uint32_t cap = std::min(8u, std::min(max_emit, rem_ctx));
        if (cap < 2u) return 1u;

        auto clamp_ladder = [](uint32_t k, uint32_t limit) -> uint32_t {
            if (k > limit) k = limit;
            if (k >= 8u) return 8u;
            if (k >= 6u) return 6u;
            if (k >= 4u) return 4u;
            if (k >= 3u) return 3u;
            return 2u;
        };

        const uint32_t forced = slot0_force_k_env();
        if (forced != 0u) {
            return clamp_ladder(forced, cap);
        }
        if (!slot0_adaptive_k_env_enabled()) {
            return clamp_ladder(8u, cap);
        }

        /* Empirically calibrated GB10 round cost curve T_round(K) = T_draft(K-1) + T_verify(K) in ms
         * (measured on Inkling-2-Mini with Q2 lm_head ON and 128-expert Top-8 MoE unique-expert scaling). */
        static constexpr uint32_t kLadder[5]            = {2u, 3u, 4u, 6u, 8u};
        static constexpr float    kCostGreedyInt8[5]    = {25.14f, 29.08f, 31.77f, 37.24f, 41.81f};
        static constexpr float    kCostGreedyNvfp4[5]   = {23.55f, 27.18f, 30.39f, 34.92f, 39.21f};
        static constexpr float    kCostSampledInt8[5]   = {27.10f, 31.20f, 34.00f, 39.80f, 44.60f};
        static constexpr float    kCostSampledNvfp4[5]  = {25.50f, 29.30f, 32.60f, 37.50f, 42.00f};
        const bool is_nvfp4_dense = (opts.dense_mode == INK2_DENSE_NVFP4_ATTN);
        const float* costs = fast_greedy
            ? (is_nvfp4_dense ? kCostGreedyNvfp4  : kCostGreedyInt8)
            : (is_nvfp4_dense ? kCostSampledNvfp4 : kCostSampledInt8);

        const float a = std::max(0.05f, std::min(0.985f, slot0_alpha_ema));
        float best_tps = -1.0f;
        uint32_t best_idx = 4u;
        for (uint32_t i = 0u; i < 5u; ++i) {
            const uint32_t K = kLadder[i];
            if (K > cap) break;
            float e_emit = 1.0f;
            float ap = a;
            for (uint32_t j = 1u; j < K; ++j) {
                e_emit += ap;
                ap *= a;
            }
            /* Account for K=8's option value of unlocking Chained-16 bursts on structured/high-accept streams. */
            const float eff_cost = (fast_greedy && K == 8u && a >= 0.76f) ? (costs[i] * 0.93f) : costs[i];
            const float tps = e_emit / eff_cost;
            if (tps > best_tps) {
                best_tps = tps;
                best_idx = i;
            }
        }
        uint32_t chosen = kLadder[best_idx];

        /* Periodic upward probe so prose -> code/JSON transitions recover K=8 / Chained-16 immediately. */
        if (chosen < 8u && slot0_adapt_rounds >= 4u) {
            slot0_low_probe_ctr += 1u;
            if (slot0_low_probe_ctr >= 12u && best_idx + 1u < 5u && kLadder[best_idx + 1u] <= cap) {
                slot0_low_probe_ctr = 0u;
                chosen = kLadder[best_idx + 1u];
            }
        } else {
            slot0_low_probe_ctr = 0u;
        }

        slot0_cur_k_ver = chosen;
        return chosen;
    }

    void slot0_observe_accept(uint32_t K_ver, uint64_t n_accepted_drafts, bool fast_greedy) {
        const uint32_t K_draft = (K_ver > 1u) ? (K_ver - 1u) : 0u;
        if (K_draft == 0u) return;
        const bool full_hit = (n_accepted_drafts >= (uint64_t)K_draft);
        const float obs_alpha = full_hit
            ? ((float)(K_draft + 1u) / (float)(K_draft + 1.5f))
            : ((float)n_accepted_drafts / (float)(n_accepted_drafts + 1u));
        slot0_alpha_ema = 0.70f * slot0_alpha_ema + 0.30f * obs_alpha;
        slot0_adapt_rounds += 1u;
        if (full_hit) {
            slot0_consec_full_adapt += 1u;
            if (K_ver < 8u && slot0_consec_full_adapt >= 2u) {
                slot0_alpha_ema = std::max(slot0_alpha_ema, 0.86f);
            }
        } else {
            slot0_consec_full_adapt = 0u;
        }
        slot0_consec_full7 = (fast_greedy && K_ver == 8u && n_accepted_drafts == 7ull)
                             ? (slot0_consec_full7 + 1u) : 0u;
    }

    bool ensure_verify_graph(uint32_t wB, uint32_t K_ver, bool all_greedy) {
        if (!opts.use_cuda_graph || wB == 0u || wB > max_verify_slots || wB > MAX_VERIFY_SLOTS) return false;
        const bool slot0_var_k = (wB == 1u && is_valid_slot0_k_ver(K_ver));
        if (!slot0_var_k && K_ver != 4u && K_ver != 8u) return false;
        const uint32_t M = wB * K_ver;
        if (M > max_verify_rows) return false;
        const uint32_t ki = (K_ver == 4u) ? 0u : 1u;
        cudaGraph_t&     g      = slot0_var_k
                                  ? (all_greedy ? verify_slot0_k_greedy_graph[K_ver]  : verify_slot0_k_logits_graph[K_ver])
                                  : (all_greedy ? verify_greedy_graph[wB][ki]         : verify_logits_graph[wB][ki]);
        cudaGraphExec_t& exec   = slot0_var_k
                                  ? (all_greedy ? verify_slot0_k_greedy_exec[K_ver]   : verify_slot0_k_logits_exec[K_ver])
                                  : (all_greedy ? verify_greedy_exec[wB][ki]          : verify_logits_exec[wB][ki]);
        bool&            failed = slot0_var_k
                                  ? (all_greedy ? verify_slot0_k_greedy_failed[K_ver] : verify_slot0_k_logits_failed[K_ver])
                                  : (all_greedy ? verify_greedy_failed[wB][ki]        : verify_logits_failed[wB][ki]);
        if (exec) return true;
        if (failed) return false;

        const bool rec_taps = (dspark != nullptr);
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            cudaGetLastError();
            failed = true;
            return false;
        }
        bool ok = forward_trunk(M, /*is_prefill=*/false, 0u, 0u, d_slot_in, d_pos_in,
                                /*dump_debug=*/false, /*verify_B=*/wB, /*record_taps=*/rec_taps, /*pack_taps=*/true,
                                /*ragged_n_seg=*/0u, /*ragged_max_seg_len=*/0u,
                                /*verify_slot0_k=*/0u, /*verify_K=*/K_ver);
        if (ok) {
            /* Greedy verify uses exact 2-stage Q2 / zero-DRAM online-argmax lm_head;
             * non-greedy / penalized verify keeps FP32 d_logits for launch_spec_accept_mixed_gpu! */
            ok = all_greedy ? unembed_argmax_tok(d_h_next, d_tok_out, M)
                            : gemm_unembed_f32(d_h_next, d_logits, M);
        }
        cudaError_t ce = cudaStreamEndCapture(stream, &g);
        if (!ok || ce != cudaSuccess || !g) {
            if (g) { cudaGraphDestroy(g); g = nullptr; }
            cudaGetLastError();
            failed = true;
            std::fprintf(stderr, "[Inkling2Engine] Verify CUDA Graph capture failed for B=%u K=%u (%s); using eager fallback\n",
                         wB, K_ver, all_greedy ? "greedy" : "logits");
            return false;
        }
        if (cudaGraphInstantiate(&exec, g, 0) != cudaSuccess) {
            cudaGraphDestroy(g);
            g = nullptr;
            exec = nullptr;
            cudaGetLastError();
            failed = true;
            return false;
        }
        if (!in_warmup_capture) lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
        return true;
    }

    bool run_verify_wave(uint32_t wB, uint32_t K_ver, bool all_greedy) {
        if (ensure_verify_graph(wB, K_ver, all_greedy)) {
            const bool slot0_var_k = (wB == 1u && is_valid_slot0_k_ver(K_ver));
            const uint32_t ki = (K_ver == 4u) ? 0u : 1u;
            cudaGraphExec_t exec = slot0_var_k
                                   ? (all_greedy ? verify_slot0_k_greedy_exec[K_ver] : verify_slot0_k_logits_exec[K_ver])
                                   : (all_greedy ? verify_greedy_exec[wB][ki]        : verify_logits_exec[wB][ki]);
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            return true;
        }
        const uint32_t M = wB * K_ver;
        const bool rec_taps = (dspark != nullptr);
        if (!forward_trunk(M, /*is_prefill=*/false, 0u, 0u, d_slot_in, d_pos_in,
                           /*dump_debug=*/false, /*verify_B=*/wB, /*record_taps=*/rec_taps, /*pack_taps=*/true,
                           /*ragged_n_seg=*/0u, /*ragged_max_seg_len=*/0u,
                           /*verify_slot0_k=*/0u, /*verify_K=*/K_ver)) {
            return false;
        }
        if (all_greedy) {
            return unembed_argmax_tok(d_h_next, d_tok_out, M);
        }
        return gemm_unembed_f32(d_h_next, d_logits, M);
    }

    bool ensure_verify_slot0_k16_graph() {
        if (!opts.use_cuda_graph) return false;
        if (verify_slot0_k16_exec) return true;
        if (verify_slot0_k16_failed) return false;

        constexpr uint32_t K = SCONV_K16_CAP;
        const bool rec_taps = (dspark != nullptr);
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            cudaGetLastError();
            verify_slot0_k16_failed = true;
            return false;
        }
        bool ok = forward_trunk(K, /*is_prefill=*/false, 0u, 0u, d_slot_in, d_pos_in,
                                /*dump_debug=*/false, /*verify_B=*/0u,
                                /*record_taps=*/rec_taps, /*pack_taps=*/true,
                                /*ragged_n_seg=*/0u, /*ragged_max_seg_len=*/0u,
                                /*verify_slot0_k=*/K) &&
                  unembed_argmax_tok(d_h_next, d_tok_out, K);
        cudaError_t ce = cudaStreamEndCapture(stream, &verify_slot0_k16_graph);
        if (!ok || ce != cudaSuccess || !verify_slot0_k16_graph) {
            if (verify_slot0_k16_graph) { cudaGraphDestroy(verify_slot0_k16_graph); verify_slot0_k16_graph = nullptr; }
            cudaGetLastError();
            verify_slot0_k16_failed = true;
            std::fprintf(stderr, "[Inkling2Engine] Slot-0 K=16 verify CUDA Graph capture failed; using eager fallback\n");
            return false;
        }
        if (cudaGraphInstantiate(&verify_slot0_k16_exec, verify_slot0_k16_graph, 0) != cudaSuccess) {
            cudaGraphDestroy(verify_slot0_k16_graph);
            verify_slot0_k16_graph = nullptr;
            verify_slot0_k16_exec  = nullptr;
            cudaGetLastError();
            verify_slot0_k16_failed = true;
            return false;
        }
        if (!in_warmup_capture) lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
        return true;
    }

    bool run_verify_slot0_k16() {
        if (ensure_verify_slot0_k16_graph()) {
            CUDA_CHECK(cudaGraphLaunch(verify_slot0_k16_exec, stream));
            return true;
        }
        constexpr uint32_t K = SCONV_K16_CAP;
        const bool rec_taps = (dspark != nullptr);
        if (!forward_trunk(K, /*is_prefill=*/false, 0u, 0u, d_slot_in, d_pos_in,
                           /*dump_debug=*/false, /*verify_B=*/0u,
                           /*record_taps=*/rec_taps, /*pack_taps=*/true,
                           /*ragged_n_seg=*/0u, /*ragged_max_seg_len=*/0u,
                           /*verify_slot0_k=*/K)) {
            return false;
        }
        return unembed_argmax_tok(d_h_next, d_tok_out, K);
    }
};

static std::atomic<int> g_inkling2_live_engines{0};

Inkling2Engine* inkling2_engine_create(const char* model_dir,
                                       const Inkling2RuntimeOptions* opts_in,
                                       double* out_load_s) {
    auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<Inkling2Engine> eng(new Inkling2Engine());
    g_inkling2_live_engines.fetch_add(1, std::memory_order_acq_rel);
    if (opts_in) eng->opts = *opts_in;
    if (eng->opts.max_batch == 0u) eng->opts.max_batch = 1u;
    if (eng->opts.max_batch > 32u) eng->opts.max_batch = 32u;
    if (eng->opts.max_ctx < 1024u) eng->opts.max_ctx = 1024u;
    if (eng->opts.prefill_chunk == 0u) eng->opts.prefill_chunk = 1024u;
    if (eng->opts.prefill_chunk > 4096u) eng->opts.prefill_chunk = 4096u;

    if (cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) != cudaSuccess) return nullptr;
    if (cublasCreate(&eng->cublas) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasSetStream(eng->cublas, eng->stream);
    eng->d_cublas_ws = eng->alloc_gpu(Inkling2Engine::CUBLAS_WS_BYTES);
    if (!eng->d_cublas_ws ||
        cublasSetWorkspace(eng->cublas, eng->d_cublas_ws, Inkling2Engine::CUBLAS_WS_BYTES) != CUBLAS_STATUS_SUCCESS) {
        inkling2_engine_free(eng.release());
        return nullptr;
    }

    /* Build logical -> physical layer map (48 logical layers) */
    uint32_t full_cnt = 0u, swa_cnt = 0u;
    uint32_t log_i = 0u;
    auto push_log = [&](uint32_t phys) {
        bool is_full = ((phys + 1u) % 6u == 0u);
        eng->log_map[log_i++] = LogicalLayerMap{phys, is_full, is_full ? full_cnt++ : swa_cnt++};
    };
    for (uint32_t L = 0u; L < INK2_LOOP_START; ++L) push_log(L);
    for (uint32_t p = 0u; p < INK2_LOOP_PASSES; ++p)
        for (uint32_t L = INK2_LOOP_START; L < INK2_LOOP_END; ++L) push_log(L);
    for (uint32_t L = INK2_LOOP_END; L < INK2_N_PHYS; ++L) push_log(L);

    /* Open safetensors checkpoint & compute weight artifact identity hash */
    std::string st_path = std::string(model_dir) + "/model-00001-of-00001.safetensors";
    SafetensorsReader st;
    if (!st.open_file(st_path)) return nullptr;
    {
        uint64_t wh = 14695981039346656037ULL;
        (void)hash_file_identity(st_path, wh);
        if (eng->opts.use_dspark) {
            (void)hash_file_identity(std::string(model_dir) + "/mtp.safetensors", wh);
        }
        eng->weight_identity_hash = wh;
    }

    /* Temporary GPU staging buffer for on-load dense quantization (freed right after load!) */
    __nv_bfloat16* d_quant_stage = nullptr;
    constexpr size_t QUANT_STAGE_BYTES = (size_t)8192u * INK2_H * sizeof(__nv_bfloat16); /* 37.75 MB */
    auto free_quant_stage = [&]() {
        if (d_quant_stage) {
            cudaFree(d_quant_stage);
            d_quant_stage = nullptr;
        }
    };
    if (eng->opts.dense_mode != INK2_DENSE_BF16) {
        if (cudaMalloc(&d_quant_stage, QUANT_STAGE_BYTES) != cudaSuccess) {
            std::fprintf(stderr, "Inkling2: failed allocating %zu B quant staging buffer\n", QUANT_STAGE_BYTES);
            inkling2_engine_free(eng.release());
            return nullptr;
        }
    }

    std::vector<uint8_t> hbuf;
    /* Global tensors */
    eng->unembed_is_int8 = (eng->opts.dense_mode == INK2_DENSE_INT8);
    eng->unembed_is_fp8  = (eng->opts.dense_mode == INK2_DENSE_FP8 ||
                            eng->opts.dense_mode == INK2_DENSE_NVFP4_ATTN);

    eng->d_embed = eng->upload_tensor<__nv_bfloat16>(st, "model.llm.embed.weight", hbuf);
    eng->d_embed_norm = eng->upload_tensor<__nv_bfloat16>(st, "model.llm.embed_norm.weight", hbuf);
    eng->d_final_norm = eng->upload_tensor<__nv_bfloat16>(st, "model.llm.norm.weight", hbuf);
    bool unembed_ok = false;
    __nv_bfloat16* d_unembed_bf16_for_dspark = nullptr;
    bool d_unembed_bf16_is_tmp = false;
    const size_t unembed_bf16_bytes = (size_t)INK2_VOCAB_UNPADDED * INK2_H * sizeof(__nv_bfloat16);

    if (!eng->unembed_is_fp8 && !eng->unembed_is_int8) {
        eng->d_unembed = eng->upload_tensor<__nv_bfloat16>(
            st, "model.llm.unembed.weight", hbuf, unembed_bf16_bytes);
        unembed_ok = (eng->d_unembed != nullptr);
        d_unembed_bf16_for_dspark = eng->d_unembed;
    } else if (eng->opts.use_dspark) {
        /* Upload BF16 unembed once so both target quantization and DSpark FP64 folding use exact BF16 U! */
        if (st.read_tensor_host("model.llm.unembed.weight", hbuf, unembed_bf16_bytes) &&
            hbuf.size() == unembed_bf16_bytes &&
            cudaMalloc(&d_unembed_bf16_for_dspark, unembed_bf16_bytes) == cudaSuccess &&
            cudaMemcpy(d_unembed_bf16_for_dspark, hbuf.data(), unembed_bf16_bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
            d_unembed_bf16_is_tmp = true;
            if (eng->unembed_is_int8) {
                constexpr uint32_t NBLKS = INK2_H / 128u;
                eng->d_unembed_int8.data  = (int8_t*)eng->alloc_gpu((size_t)INK2_VOCAB_UNPADDED * INK2_H);
                eng->d_unembed_int8.scale = (float*)eng->alloc_gpu((size_t)INK2_VOCAB_UNPADDED * NBLKS * sizeof(float));
                eng->d_unembed_int8.N = INK2_VOCAB_UNPADDED;
                eng->d_unembed_int8.K = INK2_H;
                if (eng->d_unembed_int8.data && eng->d_unembed_int8.scale) {
                    launch_quantize_bf16_to_int8(d_unembed_bf16_for_dspark,
                                                 eng->d_unembed_int8.data, eng->d_unembed_int8.scale,
                                                 INK2_VOCAB_UNPADDED, INK2_H, eng->stream);
                    unembed_ok = (cudaStreamSynchronize(eng->stream) == cudaSuccess);
                }
            } else {
                eng->d_unembed_fp8.data  = (uint8_t*)eng->alloc_gpu((size_t)INK2_VOCAB_UNPADDED * INK2_H);
                eng->d_unembed_fp8.scale = (float*)eng->alloc_gpu((size_t)INK2_VOCAB_UNPADDED * sizeof(float));
                eng->d_unembed_fp8.N = INK2_VOCAB_UNPADDED;
                eng->d_unembed_fp8.K = INK2_H;
                if (eng->d_unembed_fp8.data && eng->d_unembed_fp8.scale) {
                    launch_quantize_bf16_to_fp8(d_unembed_bf16_for_dspark,
                                                eng->d_unembed_fp8.data, eng->d_unembed_fp8.scale,
                                                INK2_VOCAB_UNPADDED, INK2_H, eng->stream);
                    unembed_ok = (cudaStreamSynchronize(eng->stream) == cudaSuccess);
                }
            }
        }
    } else if (eng->unembed_is_int8) {
        unembed_ok = eng->upload_dense_int8(
            st, "model.llm.unembed.weight", INK2_VOCAB_UNPADDED, INK2_H,
            hbuf, d_quant_stage, QUANT_STAGE_BYTES, eng->d_unembed_int8);
    } else {
        unembed_ok = eng->upload_dense_fp8(
            st, "model.llm.unembed.weight", INK2_VOCAB_UNPADDED, INK2_H,
            hbuf, d_quant_stage, QUANT_STAGE_BYTES, eng->d_unembed_fp8);
    }
    eng->d_output_res_q = eng->upload_tensor<float>(st, "model.llm.attn_res.output_query", hbuf);
    if (!eng->d_embed || !eng->d_embed_norm || !eng->d_final_norm || !unembed_ok || !eng->d_output_res_q) {
        if (d_unembed_bf16_is_tmp && d_unembed_bf16_for_dspark) cudaFree(d_unembed_bf16_for_dspark);
        free_quant_stage();
        inkling2_engine_free(eng.release());
        return nullptr;
    }

    /* Load Multi-Slot Batched DSpark speculative drafter BEFORE freeing temporary BF16 unembed! */
    if (eng->opts.use_dspark) {
        const inkling2::DSparkQuantMode dq =
            (eng->opts.dspark_quant == INK2_DSPARK_BF16)  ? inkling2::DSPARK_QUANT_BF16 :
            (eng->opts.dspark_quant == INK2_DSPARK_NVFP4) ? inkling2::DSPARK_QUANT_NVFP4 :
                                                            inkling2::DSPARK_QUANT_FP8;
        uint64_t dspark_bytes = 0ull;
        eng->dspark = inkling2::dspark_load_batched_ex(
            model_dir, dq, eng->opts.use_cuda_graph, eng->opts.max_ctx, eng->opts.max_batch,
            eng->d_embed, eng->d_embed_norm, d_unembed_bf16_for_dspark,
            eng->cublas, eng->stream, &dspark_bytes, eng->opts.kv_fp8);
        if (!eng->dspark) {
            std::fprintf(stderr, "Inkling2: dspark_load_batched_ex failed for %s\n", model_dir);
            if (d_unembed_bf16_is_tmp && d_unembed_bf16_for_dspark) cudaFree(d_unembed_bf16_for_dspark);
            free_quant_stage();
            inkling2_engine_free(eng.release());
            return nullptr;
        }
        eng->dspark_base_gpu_bytes = dspark_bytes;
        eng->gpu_alloc_bytes.fetch_add((size_t)dspark_bytes, std::memory_order_relaxed);
        if (d_unembed_bf16_is_tmp && d_unembed_bf16_for_dspark) {
            if (dq == inkling2::DSPARK_QUANT_BF16) {
                /* DSpark BF16 borrows U_draft directly; keep alive until engine_free */
                eng->d_unembed = d_unembed_bf16_for_dspark;
                eng->gpu_allocs.push_back(d_unembed_bf16_for_dspark);
                eng->gpu_alloc_bytes.fetch_add(unembed_bf16_bytes, std::memory_order_relaxed);
            } else {
                cudaFree(d_unembed_bf16_for_dspark);
            }
            d_unembed_bf16_for_dspark = nullptr;
            d_unembed_bf16_is_tmp = false;
        }
    }

    /* Merge middle_cycle_cross_pass_queries & middle_cycle_cross_pass_kv_queries -> [12, 4, 2304] */
    {
        std::vector<uint8_t> b_q, b_kv;
        if (!st.read_tensor_host("model.llm.middle_cycle_cross_pass_queries", b_q) ||
            !st.read_tensor_host("model.llm.middle_cycle_cross_pass_kv_queries", b_kv)) {
            free_quant_stage();
            inkling2_engine_free(eng.release());
            return nullptr;
        }
        const float* fq = (const float*)b_q.data();
        const float* fkv = (const float*)b_kv.data();
        std::vector<float> merged((size_t)INK2_LOOP_LEN * 4u * INK2_H);
        for (uint32_t i = 0u; i < INK2_LOOP_LEN; ++i) {
            std::memcpy(&merged[(i * 4u + 0u) * INK2_H], &fq [(i * 2u + 0u) * INK2_H], INK2_H * sizeof(float));
            std::memcpy(&merged[(i * 4u + 1u) * INK2_H], &fkv[(i * 2u + 0u) * INK2_H], INK2_H * sizeof(float));
            std::memcpy(&merged[(i * 4u + 2u) * INK2_H], &fkv[(i * 2u + 1u) * INK2_H], INK2_H * sizeof(float));
            std::memcpy(&merged[(i * 4u + 3u) * INK2_H], &fq [(i * 2u + 1u) * INK2_H], INK2_H * sizeof(float));
        }
        eng->d_msg_queries = (float*)eng->alloc_gpu(merged.size() * sizeof(float));
        if (!eng->d_msg_queries ||
            cudaMemcpy(eng->d_msg_queries, merged.data(), merged.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            free_quant_stage();
            inkling2_engine_free(eng.release());
            return nullptr;
        }
    }

    /* Per-physical-layer weights (L = 0..23) */
    for (uint32_t L = 0u; L < INK2_N_PHYS; ++L) {
        PhysLayerWeights& lw = eng->layers[L];
        lw.is_full  = ((L + 1u) % 6u == 0u);
        lw.is_loop  = (L >= INK2_LOOP_START && L < INK2_LOOP_END);
        lw.is_mxfp8 = (L >= INK2_MXFP8_START);
        const std::string p = "model.llm.layers." + std::to_string(L) + ".";

        lw.dense_mode = eng->opts.dense_mode;

        bool dense_ok = false;
        if (lw.dense_mode == INK2_DENSE_BF16) {
            lw.wq_du     = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.wq_du.weight", hbuf);
            lw.wk_dv     = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.wk_dv.weight", hbuf);
            lw.wv_dv     = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.wv_dv.weight", hbuf);
            lw.wr_du     = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.wr_du.weight", hbuf);
            lw.gate_attn = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.gate_attn.weight", hbuf);
            lw.wo_ud     = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.wo_ud.weight", hbuf);
            dense_ok = (lw.wq_du && lw.wk_dv && lw.wv_dv && lw.wr_du && lw.gate_attn && lw.wo_ud);
        } else if (lw.dense_mode == INK2_DENSE_FP8) {
            dense_ok =
                eng->upload_dense_fp8(st, p + "attn.wq_du.weight",     INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wq_fp8) &&
                eng->upload_dense_fp8(st, p + "attn.wk_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wk_fp8) &&
                eng->upload_dense_fp8(st, p + "attn.wv_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wv_fp8) &&
                eng->upload_dense_fp8(st, p + "attn.wr_du.weight",     INK2_REL_DIM, INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wr_fp8) &&
                eng->upload_dense_fp8(st, p + "attn.gate_attn.weight", INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wgate_fp8) &&
                eng->upload_dense_fp8(st, p + "attn.wo_ud.weight",     INK2_H,       INK2_Q_DIM, hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wo_fp8);
        } else if (lw.dense_mode == INK2_DENSE_INT8) {
            dense_ok =
                eng->upload_dense_int8(st, p + "attn.wq_du.weight",     INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wq_int8) &&
                eng->upload_dense_int8(st, p + "attn.wk_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wk_int8) &&
                eng->upload_dense_int8(st, p + "attn.wv_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wv_int8) &&
                eng->upload_dense_int8(st, p + "attn.wr_du.weight",     INK2_REL_DIM, INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wr_int8) &&
                eng->upload_dense_int8(st, p + "attn.gate_attn.weight", INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wgate_int8) &&
                eng->upload_dense_int8(st, p + "attn.wo_ud.weight",     INK2_H,       INK2_Q_DIM, hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wo_int8);
        } else {
            dense_ok =
                eng->upload_dense_nvfp4(st, p + "attn.wq_du.weight",     INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wq_nvfp4) &&
                eng->upload_dense_nvfp4(st, p + "attn.wk_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wk_nvfp4) &&
                eng->upload_dense_nvfp4(st, p + "attn.wv_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wv_nvfp4) &&
                eng->upload_dense_nvfp4(st, p + "attn.wr_du.weight",     INK2_REL_DIM, INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wr_nvfp4) &&
                eng->upload_dense_nvfp4(st, p + "attn.gate_attn.weight", INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wgate_nvfp4) &&
                eng->upload_dense_nvfp4(st, p + "attn.wo_ud.weight",     INK2_H,       INK2_Q_DIM, hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wo_nvfp4);
        }
        lw.attn_sink_proj = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.attn_sink_proj.weight", hbuf);
        lw.rel_proj       = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.rel_logits_proj.proj", hbuf);
        lw.q_clip_scale   = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.q_l2_clip.scale", hbuf);
        lw.rel_clip_scale = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.rel_l2_clip.scale", hbuf);

        if (lw.is_full) {
            lw.q_input_norm = eng->upload_tensor<__nv_bfloat16>(st, p + "q_input_norm.weight", hbuf);
            lw.k_input_norm = eng->upload_tensor<__nv_bfloat16>(st, p + "k_input_norm.weight", hbuf);
            lw.v_input_norm = eng->upload_tensor<__nv_bfloat16>(st, p + "v_input_norm.weight", hbuf);
            lw.k_sconv_sw   = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.k_sconv.static_w", hbuf);
            lw.k_sconv_wp   = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.k_sconv.weight_proj", hbuf);
            lw.v_sconv_sw   = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.v_sconv.static_w", hbuf);
            lw.v_sconv_wp   = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.v_sconv.weight_proj", hbuf);
        } else {
            lw.attn_norm    = eng->upload_tensor<__nv_bfloat16>(st, p + "attn_norm.weight", hbuf);
            lw.k_sconv_stat = eng->upload_bf16_as_f32(st, p + "attn.k_sconv.weight", hbuf);
            lw.v_sconv_stat = eng->upload_bf16_as_f32(st, p + "attn.v_sconv.weight", hbuf);
        }
        lw.mlp_norm   = eng->upload_tensor<__nv_bfloat16>(st, p + "mlp_norm.weight", hbuf);
        lw.attn_sconv = eng->upload_bf16_as_f32(st, p + "attn_sconv.weight", hbuf);
        lw.mlp_sconv  = eng->upload_bf16_as_f32(st, p + "mlp_sconv.weight", hbuf);

        if (L > 0u) {
            lw.attn_res_q = eng->upload_tensor<float>(st, "model.llm.attn_res.attn_queries." + std::to_string(L - 1u), hbuf);
        }
        lw.mlp_res_q = eng->upload_tensor<float>(st, "model.llm.attn_res.mlp_queries." + std::to_string(L), hbuf);

        if (lw.is_loop) {
            const char* cnames[4] = {"attn", "k", "v", "mlp"};
            for (int ci = 0; ci < 4; ++ci) {
                std::string cp = p + "controllers." + cnames[ci] + ".";
                lw.ctrl[ci].down   = eng->upload_tensor<__nv_bfloat16>(st, cp + "down_weight", hbuf);
                lw.ctrl[ci].forget = eng->upload_tensor<__nv_bfloat16>(st, cp + "forget_weight", hbuf);
                lw.ctrl[ci].gain   = eng->upload_tensor<__nv_bfloat16>(st, cp + "gain_weight", hbuf);
            }
        }

        lw.router_w    = eng->upload_tensor<__nv_bfloat16>(st, p + "mlp.gate.weight", hbuf);
        lw.router_bias = eng->upload_tensor<float>(st, p + "mlp.gate.bias", hbuf);

        lw.w13       = eng->upload_tensor<uint8_t>(st, p + "mlp.experts.w13_weight", hbuf);
        lw.w13_scale = eng->upload_tensor<uint8_t>(st, p + "mlp.experts.w13_weight_scale", hbuf);
        lw.w2        = eng->upload_tensor<uint8_t>(st, p + "mlp.experts.w2_weight", hbuf);
        lw.w2_scale  = eng->upload_tensor<uint8_t>(st, p + "mlp.experts.w2_weight_scale", hbuf);

        if (!lw.is_mxfp8) {
            auto upload_factor = [&](const std::string& amax_k, const std::string& den_k) -> float* {
                std::vector<uint8_t> ba, bd;
                if (!st.read_tensor_host(amax_k, ba) || !st.read_tensor_host(den_k, bd)) return nullptr;
                float denom = 1.0f;
                std::memcpy(&denom, bd.data(), 4);
                std::vector<float> fac(INK2_N_EXP);
                const float* am = (const float*)ba.data();
                for (uint32_t e = 0u; e < INK2_N_EXP; ++e) fac[e] = am[e] / denom;
                float* dp = (float*)eng->alloc_gpu(INK2_N_EXP * sizeof(float));
                if (!dp || cudaMemcpy(dp, fac.data(), INK2_N_EXP * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                    return nullptr;
                }
                return dp;
            };
            lw.w13_factor = upload_factor(p + "mlp.experts.w13_weight_amax", p + "mlp.experts.w13_weight_outer_scale_denominator");
            lw.w2_factor  = upload_factor(p + "mlp.experts.w2_weight_amax",  p + "mlp.experts.w2_weight_outer_scale_denominator");
            if (!lw.w13_factor || !lw.w2_factor) { free_quant_stage(); inkling2_engine_free(eng.release()); return nullptr; }
        }
        if (!dense_ok || !lw.w13 || !lw.w2 || !lw.router_w) {
            free_quant_stage();
            inkling2_engine_free(eng.release());
            return nullptr;
        }
    }
    free_quant_stage();
    st.evict_page_cache();

    /* KV Cache Pool (8 full layers paged) & Sliding-Window Rings (40 sliding layers) */
    eng->max_pages_per_seq = (eng->opts.max_ctx + INK2_KV_PAGE_TOKENS - 1u) / INK2_KV_PAGE_TOKENS;
    if (eng->opts.kv_pool_pages > 0u) {
        eng->kv_pool_pages = eng->opts.kv_pool_pages;
    } else {
        eng->kv_pool_pages = eng->opts.max_batch * eng->max_pages_per_seq;
    }

    const size_t full_kv_heads  = (size_t)eng->kv_pool_pages * INK2_N_FULL_LOGICAL * INK2_KV_PAGE_TOKENS * INK2_HKV;
    const size_t swa_kv_heads   = (size_t)eng->opts.max_batch * INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV;
    const size_t full_kv_scales = full_kv_heads * 4u;
    const size_t swa_kv_scales  = swa_kv_heads * 4u;
    const size_t full_kv_elems  = full_kv_heads * INK2_D;
    const size_t swa_kv_elems   = swa_kv_heads * INK2_D;
    const size_t sconv_elems    = (size_t)eng->opts.max_batch * SCONV_SLOT_FLOATS;

    const size_t swa_slot_elems = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV * INK2_D;
    bool kv_alloc_ok = false;
    if (eng->opts.kv_fp8) {
        const size_t full_data_chunk  = Inkling2Engine::full_kv_vmm_chunk_for_bytes(full_kv_elems * sizeof(__nv_fp8_e4m3));
        const size_t full_scale_chunk = Inkling2Engine::full_kv_vmm_chunk_for_bytes(full_kv_scales * sizeof(__half));
        const size_t swa_data_chunk   = swa_slot_elems * sizeof(__nv_fp8_e4m3); /* 40 MiB = exact 1 slot */
        const size_t swa_scale_chunk  = (2ULL << 20);                          /* 2 MiB GB10 VMM granularity */
        kv_alloc_ok =
            eng->alloc_kv_vmm(&eng->d_full_k_fp8,   full_kv_elems,  full_data_chunk,  eng->full_kv_data_slabs) &&
            eng->alloc_kv_vmm(&eng->d_full_v_fp8,   full_kv_elems,  full_data_chunk,  eng->full_kv_data_slabs) &&
            eng->alloc_kv_vmm(&eng->d_full_k_scale, full_kv_scales, full_scale_chunk, eng->full_kv_scale_slabs) &&
            eng->alloc_kv_vmm(&eng->d_full_v_scale, full_kv_scales, full_scale_chunk, eng->full_kv_scale_slabs) &&
            eng->alloc_kv_vmm(&eng->d_swa_k_fp8,    swa_kv_elems,   swa_data_chunk,   eng->swa_kv_data_slabs) &&
            eng->alloc_kv_vmm(&eng->d_swa_v_fp8,    swa_kv_elems,   swa_data_chunk,   eng->swa_kv_data_slabs) &&
            eng->alloc_kv_vmm(&eng->d_swa_k_scale,  swa_kv_scales,  swa_scale_chunk,  eng->swa_kv_scale_slabs) &&
            eng->alloc_kv_vmm(&eng->d_swa_v_scale,  swa_kv_scales,  swa_scale_chunk,  eng->swa_kv_scale_slabs);
    } else {
        const size_t full_data_chunk = Inkling2Engine::full_kv_vmm_chunk_for_bytes(full_kv_elems * sizeof(__nv_bfloat16));
        const size_t swa_data_chunk  = swa_slot_elems * sizeof(__nv_bfloat16); /* 80 MiB = exact 1 slot */
        kv_alloc_ok =
            eng->alloc_kv_vmm(&eng->d_full_k, full_kv_elems, full_data_chunk, eng->full_kv_data_slabs) &&
            eng->alloc_kv_vmm(&eng->d_full_v, full_kv_elems, full_data_chunk, eng->full_kv_data_slabs) &&
            eng->alloc_kv_vmm(&eng->d_swa_k,  swa_kv_elems,  swa_data_chunk,  eng->swa_kv_data_slabs) &&
            eng->alloc_kv_vmm(&eng->d_swa_v,  swa_kv_elems,  swa_data_chunk,  eng->swa_kv_data_slabs);
    }
    eng->d_sconv       = (float*)eng->alloc_gpu(sconv_elems * sizeof(float));
    eng->d_page_tables = (int32_t*)eng->alloc_gpu((size_t)eng->opts.max_batch * eng->max_pages_per_seq * sizeof(int32_t));
    if (!kv_alloc_ok || !eng->d_sconv || !eng->d_page_tables) {
        inkling2_engine_free(eng.release());
        return nullptr;
    }
    /* Note: VmmSlab zeroes newly mapped chunks on demand (and fallback_cuda_malloc zeroes upfront). */
    cudaMemsetAsync(eng->d_sconv, 0, sconv_elems * sizeof(float), eng->stream);

    eng->h_session_pos.assign(eng->opts.max_batch, 0u);
    eng->h_page_tables.assign((size_t)eng->opts.max_batch * eng->max_pages_per_seq, 0);
    /* Default 1:1 identity page table for standalone / non-paged mode */
    for (uint32_t s = 0u; s < eng->opts.max_batch; ++s) {
        for (uint32_t p = 0u; p < eng->max_pages_per_seq; ++p) {
            uint32_t pp = s * eng->max_pages_per_seq + p;
            eng->h_page_tables[(size_t)s * eng->max_pages_per_seq + p] = (int32_t)(pp < eng->kv_pool_pages ? pp : 0u);
        }
    }
    cudaMemcpyAsync(eng->d_page_tables, eng->h_page_tables.data(),
                    eng->h_page_tables.size() * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream);

    /* Per-physical-slot SuffixIndex, GPU presence_penalty bitset, sampling params & steering init */
    eng->slot_suffix_idx.resize(eng->opts.max_batch);
    eng->slot_suffix_next_pos.assign(eng->opts.max_batch, 0u);
    eng->slot_suffix_last_tok.assign(eng->opts.max_batch, -1);
    for (uint32_t s = 0u; s < Inkling2Engine::MAX_DECODE_GRAPH_B; ++s) {
        eng->h_slot_steer_decode[s]  = Ink2SlotSteeringDev{-1, 0.0f, 0.0f, 0u, {0u, 0u, 0u}};
        eng->h_slot_steer_prefill[s] = Ink2SlotSteeringDev{-1, 0.0f, 0.0f, 0u, {0u, 0u, 0u}};
    }

    const size_t presence_bytes = (size_t)eng->opts.max_batch * INK2_PRESENCE_WORDS * sizeof(uint32_t);
    eng->d_presence_bits        = (uint32_t*)eng->alloc_gpu(presence_bytes);
    eng->d_all_slot_ids         = (uint32_t*)eng->alloc_gpu((size_t)eng->opts.max_batch * sizeof(uint32_t));
    eng->d_presence_slot_ids    = (uint32_t*)eng->alloc_gpu((size_t)eng->opts.max_batch * sizeof(uint32_t));
    eng->d_presence_reset_flags = (uint8_t*)eng->alloc_gpu((size_t)eng->opts.max_batch * sizeof(uint8_t));
    eng->d_sample_params        = (Ink2GpuSamplingParam*)eng->alloc_gpu((size_t)eng->opts.max_batch * sizeof(Ink2GpuSamplingParam));
    if (!eng->d_presence_bits || !eng->d_all_slot_ids || !eng->d_presence_slot_ids ||
        !eng->d_presence_reset_flags || !eng->d_sample_params ||
        cudaMallocHost((void**)&eng->h_presence_slot_pin, (size_t)eng->opts.max_batch * sizeof(uint32_t)) != cudaSuccess ||
        cudaMallocHost((void**)&eng->h_presence_flag_pin, (size_t)eng->opts.max_batch * sizeof(uint8_t)) != cudaSuccess ||
        cudaMallocHost((void**)&eng->h_sample_params_pin, (size_t)eng->opts.max_batch * sizeof(Ink2GpuSamplingParam)) != cudaSuccess) {
        inkling2_engine_free(eng.release());
        return nullptr;
    }
    cudaMemsetAsync(eng->d_presence_bits, 0, presence_bytes, eng->stream);
    {
        std::vector<uint32_t> h_all_slots(eng->opts.max_batch);
        for (uint32_t s = 0u; s < eng->opts.max_batch; ++s) h_all_slots[s] = s;
        cudaMemcpyAsync(eng->d_all_slot_ids, h_all_slots.data(),
                        (size_t)eng->opts.max_batch * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream);
    }
    std::memset(eng->h_presence_slot_pin, 0, (size_t)eng->opts.max_batch * sizeof(uint32_t));
    std::memset(eng->h_presence_flag_pin, 0, (size_t)eng->opts.max_batch * sizeof(uint8_t));
    std::memset(eng->h_sample_params_pin, 0, (size_t)eng->opts.max_batch * sizeof(Ink2GpuSamplingParam));

    /* Scratch allocations sized for prefill_chunk, max_batch, K_ver=16, and single-wave verify (max_verify_rows <= 128) */
    eng->max_verify_slots = std::min(eng->opts.max_batch, Inkling2Engine::MAX_VERIFY_SLOTS);
    eng->max_verify_rows  = std::min(eng->opts.max_batch * 8u, Inkling2Engine::MAX_VERIFY_ROWS);
    const bool need_batch_verify = (eng->dspark != nullptr || eng->opts.use_suffix);
    const uint32_t M_verify_max = std::max((uint32_t)SCONV_K16_CAP, need_batch_verify ? eng->max_verify_rows : 0u);
    const uint32_t M = std::max(eng->opts.prefill_chunk, std::max(eng->opts.max_batch, M_verify_max));
    eng->max_M = M;
    eng->max_logits_M = std::max(M_verify_max, std::max(eng->opts.max_batch, 32u));

    eng->d_tok_in        = (int32_t*)eng->alloc_gpu(M * sizeof(int32_t));
    eng->d_pos_in        = (uint32_t*)eng->alloc_gpu(M * sizeof(uint32_t));
    eng->d_slot_in       = (uint32_t*)eng->alloc_gpu(M * sizeof(uint32_t));
    eng->d_tok_out       = (int32_t*)eng->alloc_gpu(M * sizeof(int32_t));
    eng->d_seg_slot      = (uint32_t*)eng->alloc_gpu((size_t)eng->opts.max_batch * sizeof(uint32_t));
    eng->d_seg_start_m   = (uint32_t*)eng->alloc_gpu((size_t)eng->opts.max_batch * sizeof(uint32_t));
    eng->d_seg_len       = (uint32_t*)eng->alloc_gpu((size_t)eng->opts.max_batch * sizeof(uint32_t));
    eng->d_seg_start_pos = (uint32_t*)eng->alloc_gpu((size_t)eng->opts.max_batch * sizeof(uint32_t));
    eng->d_tok_seg       = (uint32_t*)eng->alloc_gpu(M * sizeof(uint32_t));
    eng->d_tok_local_idx = (uint32_t*)eng->alloc_gpu(M * sizeof(uint32_t));
    eng->d_ragged_out_h  = (__nv_bfloat16*)eng->alloc_gpu((size_t)eng->opts.max_batch * INK2_H * sizeof(__nv_bfloat16));
    eng->d_h_cur      = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_h_next     = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_b0         = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_b1         = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_b2         = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_b3         = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_pre_loop_h = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_prev_b2    = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_prev_h18   = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_res_f32    = (float*)eng->alloc_gpu((size_t)M * INK2_H * 4u);
    eng->d_attn_in    = (float*)eng->alloc_gpu(3u * (size_t)M * INK2_H * 4u);
    eng->d_mlp_in     = (float*)eng->alloc_gpu((size_t)M * INK2_H * 4u);
    eng->d_msgs       = (float*)eng->alloc_gpu(4u * (size_t)M * INK2_H * 4u);
    eng->d_gate_out   = (float*)eng->alloc_gpu((size_t)M * INK2_H * 4u);

    /* Mutually-exclusive 256B-aligned prefill/decode phase workspace arena (d_phase_arena).
     * Exact live-range partition (100% bit-exact, zero aliasing across all 48 logical layers,
     * looped core, CUDA Graphs, ragged prefill, K=16/batch verify, eval_logits, and Vision):
     *   - Phase A (Attention):
     *       [0 .. a_attn_out_end): d_attn_out (live Step 4 -> Step 5)
     *       [a_attn_out_end .. a_after_bridge):
     *           Branch bridge (Step 2..4): d_q_proj, d_k_proj, d_k_conv, d_v_proj, d_v_conv, d_r_proj, d_sinks, d_attn_gate
     *           Branch step5  (Step 5):    d_wo_out, d_attn_conv
     *       [a_after_bridge ..):
     *           Branch step1_2 (Step 1..2): d_q_normed, d_k_normed, d_v_normed
     *             -> Sub-branch gate  (Step 1 & Step 7): d_cat_normed, d_gate_z
     *             -> Sub-branch step2 (Step 2, Step 5, Unembed): d_dyn_w, d_deq_scratch (when dense != BF16)
     *           Branch step4 (Step 4): d_q_ready, d_r_ready, d_rel_logits
     *   - Phase B (MoE/MLP, Step 8..9, starts at 0):
     *       d_mlp_normed, d_r_scores, d_r_biased, d_top_idx, d_top_w, d_moe_act, d_moe_out, d_mlp_conv */
    {
        auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~(size_t)255u; };
        auto phase_next = [&](size_t& cur, size_t bytes) -> size_t {
            cur = align256(cur);
            const size_t off = cur;
            cur = align256(cur + bytes);
            return off;
        };

        size_t a_base = 0u;
        const size_t off_attn_out = phase_next(a_base, (size_t)M * INK2_Q_DIM * sizeof(__nv_bfloat16));

        size_t a_bridge = a_base;
        const size_t off_q_proj    = phase_next(a_bridge, (size_t)M * INK2_Q_DIM * sizeof(__nv_bfloat16));
        const size_t off_k_proj    = phase_next(a_bridge, (size_t)M * INK2_KV_DIM * sizeof(__nv_bfloat16));
        const size_t off_k_conv    = phase_next(a_bridge, (size_t)M * INK2_KV_DIM * sizeof(__nv_bfloat16));
        const size_t off_v_proj    = phase_next(a_bridge, (size_t)M * INK2_KV_DIM * sizeof(__nv_bfloat16));
        const size_t off_v_conv    = phase_next(a_bridge, (size_t)M * INK2_KV_DIM * sizeof(__nv_bfloat16));
        const size_t off_r_proj    = phase_next(a_bridge, (size_t)M * INK2_REL_DIM * sizeof(__nv_bfloat16));
        const size_t off_sinks     = phase_next(a_bridge, (size_t)M * INK2_HQ * sizeof(float));
        const size_t off_attn_gate = phase_next(a_bridge, (size_t)M * INK2_Q_DIM * sizeof(__nv_bfloat16));

        size_t a_step5 = a_base;
        const size_t off_wo_out    = phase_next(a_step5, (size_t)M * INK2_H * sizeof(__nv_bfloat16));
        const size_t off_attn_conv = phase_next(a_step5, (size_t)M * INK2_H * sizeof(__nv_bfloat16));

        const size_t a_after_bridge = align256(std::max(a_bridge, a_step5));

        size_t a_norm = a_after_bridge;
        const size_t off_q_normed = phase_next(a_norm, (size_t)M * INK2_H * sizeof(__nv_bfloat16));
        const size_t off_k_normed = phase_next(a_norm, (size_t)M * INK2_H * sizeof(__nv_bfloat16));
        const size_t off_v_normed = phase_next(a_norm, (size_t)M * INK2_H * sizeof(__nv_bfloat16));

        size_t a_gate = a_norm;
        const size_t off_cat_normed = phase_next(a_gate, (size_t)M * 2u * INK2_H * sizeof(__nv_bfloat16));
        const size_t off_gate_z     = phase_next(a_gate, (size_t)M * INK2_GATE_RANK * sizeof(float));

        size_t a_step2 = a_norm;
        const size_t off_dyn_w       = phase_next(a_step2, (size_t)M * INK2_HKV * INK2_CONV_K * sizeof(float));
        size_t off_deq_scratch       = 0u;
        size_t off_nvfp4_act_scratch = 0u;
        size_t off_nvfp4_bn_done     = 0u;
        size_t off_mxfp8_act_scratch = 0u;
        size_t off_mxfp8_bn_done     = 0u;
        if (eng->opts.dense_mode != INK2_DENSE_BF16) {
            off_deq_scratch = phase_next(a_step2, (size_t)INK2_Q_DIM * INK2_H * sizeof(__nv_bfloat16));
        }
        if (eng->opts.dense_mode == INK2_DENSE_NVFP4_ATTN) {
            off_nvfp4_act_scratch = phase_next(a_step2, ink2_nvfp4_dense_act_2term_bytes(M, INK2_Q_DIM));
            off_nvfp4_bn_done     = phase_next(a_step2, (size_t)((M + 127u) / 128u) * sizeof(uint32_t));
        } else if (eng->opts.dense_mode == INK2_DENSE_INT8 || eng->opts.dense_mode == INK2_DENSE_FP8) {
            off_mxfp8_act_scratch = phase_next(a_step2, ink2_mxfp8_dense_act_bytes(M, INK2_Q_DIM));
            off_mxfp8_bn_done     = phase_next(a_step2, (size_t)((M + 127u) / 128u) * sizeof(uint32_t));
        }

        size_t a_step4 = a_after_bridge;
        const size_t off_q_ready    = phase_next(a_step4, (size_t)M * INK2_Q_DIM * sizeof(__nv_bfloat16));
        const size_t off_r_ready    = phase_next(a_step4, (size_t)M * INK2_REL_DIM * sizeof(__nv_bfloat16));
        const size_t off_rel_logits = phase_next(a_step4, (size_t)M * INK2_HQ * INK2_REL_EXTENT * sizeof(__nv_bfloat16));

        size_t b_moe = 0u;
        const size_t off_mlp_normed = phase_next(b_moe, (size_t)M * INK2_H * sizeof(__nv_bfloat16));
        const size_t off_r_scores   = phase_next(b_moe, (size_t)M * INK2_N_EXP * sizeof(float));
        const size_t off_r_biased   = phase_next(b_moe, (size_t)M * INK2_N_EXP * sizeof(float));
        const size_t off_top_idx    = phase_next(b_moe, (size_t)M * INK2_TOP_K * sizeof(int32_t));
        const size_t off_top_w      = phase_next(b_moe, (size_t)M * INK2_TOP_K * sizeof(float));
        const size_t off_moe_act    = phase_next(b_moe, (size_t)M * INK2_TOP_K * INK2_I * sizeof(__nv_bfloat16));
        const size_t off_moe_out    = phase_next(b_moe, (size_t)M * INK2_H * sizeof(__nv_bfloat16));
        const size_t off_mlp_conv   = phase_next(b_moe, (size_t)M * INK2_H * sizeof(__nv_bfloat16));

        eng->phase_arena_bytes = align256(std::max({a_gate, a_step2, a_step4, b_moe}));
        eng->d_phase_arena = (uint8_t*)eng->alloc_gpu(eng->phase_arena_bytes);
        if (!eng->d_phase_arena) {
            inkling2_engine_free(eng.release());
            return nullptr;
        }
        cudaMemsetAsync(eng->d_phase_arena, 0, eng->phase_arena_bytes, eng->stream);
        uint8_t* pa = eng->d_phase_arena;

        eng->d_attn_out    = (__nv_bfloat16*)(pa + off_attn_out);
        eng->d_q_proj      = (__nv_bfloat16*)(pa + off_q_proj);
        eng->d_k_proj      = (__nv_bfloat16*)(pa + off_k_proj);
        eng->d_k_conv      = (__nv_bfloat16*)(pa + off_k_conv);
        eng->d_v_proj      = (__nv_bfloat16*)(pa + off_v_proj);
        eng->d_v_conv      = (__nv_bfloat16*)(pa + off_v_conv);
        eng->d_r_proj      = (__nv_bfloat16*)(pa + off_r_proj);
        eng->d_sinks       = (float*)(pa + off_sinks);
        eng->d_attn_gate   = (__nv_bfloat16*)(pa + off_attn_gate);
        eng->d_wo_out      = (__nv_bfloat16*)(pa + off_wo_out);
        eng->d_attn_conv   = (__nv_bfloat16*)(pa + off_attn_conv);
        eng->d_q_normed    = (__nv_bfloat16*)(pa + off_q_normed);
        eng->d_k_normed    = (__nv_bfloat16*)(pa + off_k_normed);
        eng->d_v_normed    = (__nv_bfloat16*)(pa + off_v_normed);
        eng->d_cat_normed  = (__nv_bfloat16*)(pa + off_cat_normed);
        eng->d_gate_z      = (float*)(pa + off_gate_z);
        eng->d_dyn_w       = (float*)(pa + off_dyn_w);
        eng->d_deq_scratch       = (eng->opts.dense_mode != INK2_DENSE_BF16)
                                   ? (__nv_bfloat16*)(pa + off_deq_scratch) : nullptr;
        eng->d_nvfp4_act_scratch = (eng->opts.dense_mode == INK2_DENSE_NVFP4_ATTN)
                                   ? (uint8_t*)(pa + off_nvfp4_act_scratch) : nullptr;
        eng->d_nvfp4_bn_done     = (eng->opts.dense_mode == INK2_DENSE_NVFP4_ATTN)
                                   ? (uint32_t*)(pa + off_nvfp4_bn_done) : nullptr;
        eng->d_mxfp8_act_scratch = (eng->opts.dense_mode == INK2_DENSE_INT8 || eng->opts.dense_mode == INK2_DENSE_FP8)
                                   ? (uint8_t*)(pa + off_mxfp8_act_scratch) : nullptr;
        eng->d_mxfp8_bn_done     = (eng->opts.dense_mode == INK2_DENSE_INT8 || eng->opts.dense_mode == INK2_DENSE_FP8)
                                   ? (uint32_t*)(pa + off_mxfp8_bn_done) : nullptr;
        eng->d_q_ready     = (__nv_bfloat16*)(pa + off_q_ready);
        eng->d_r_ready     = (__nv_bfloat16*)(pa + off_r_ready);
        eng->d_rel_logits  = (__nv_bfloat16*)(pa + off_rel_logits);

        eng->d_mlp_normed  = (__nv_bfloat16*)(pa + off_mlp_normed);
        eng->d_r_scores    = (float*)(pa + off_r_scores);
        eng->d_r_biased    = (float*)(pa + off_r_biased);
        eng->d_top_idx     = (int32_t*)(pa + off_top_idx);
        eng->d_top_w       = (float*)(pa + off_top_w);
        eng->d_moe_act     = (__nv_bfloat16*)(pa + off_moe_act);
        eng->d_moe_out     = (__nv_bfloat16*)(pa + off_moe_out);
        eng->d_mlp_conv    = (__nv_bfloat16*)(pa + off_mlp_conv);
    }

    eng->d_logits     = (float*)eng->alloc_gpu((size_t)eng->max_logits_M * INK2_VOCAB_UNPADDED * 4u);
    eng->d_argmax_v   = (float*)eng->alloc_gpu((size_t)eng->max_logits_M * 64u * 4u);
    eng->d_argmax_i   = (int32_t*)eng->alloc_gpu((size_t)eng->max_logits_M * 64u * 4u);

    /* Slot-0 K_ver=16 transactional scratch buffers (~12.5 MiB) for SuffixIndex + Chained-16 DSpark */
    eng->d_k16_sconv_in     = (__nv_bfloat16*)eng->alloc_gpu((size_t)INK2_N_LOGICAL * SCONV_K16_LAYER_ELEMS * sizeof(__nv_bfloat16));
    eng->d_k16_swa_k        = (__nv_bfloat16*)eng->alloc_gpu((size_t)INK2_N_SWA_LOGICAL * SCONV_K16_CAP * INK2_KV_DIM * sizeof(__nv_bfloat16));
    eng->d_k16_swa_v        = (__nv_bfloat16*)eng->alloc_gpu((size_t)INK2_N_SWA_LOGICAL * SCONV_K16_CAP * INK2_KV_DIM * sizeof(__nv_bfloat16));
    eng->d_k16_taps_packed  = (__nv_bfloat16*)eng->alloc_gpu((size_t)SCONV_K16_CAP * 4u * INK2_H * sizeof(__nv_bfloat16));
    eng->d_k16_draft_toks   = (int32_t*)eng->alloc_gpu((size_t)SCONV_K16_CAP * sizeof(int32_t));
    eng->d_k16_base_pos     = (uint32_t*)eng->alloc_gpu(sizeof(uint32_t));
    eng->d_k16_accept_len   = (uint32_t*)eng->alloc_gpu(sizeof(uint32_t));
    eng->d_k16_max_emit     = (uint32_t*)eng->alloc_gpu(sizeof(uint32_t));
    eng->d_slot0_greedy_out = (Slot0GreedyOut*)eng->alloc_gpu(sizeof(Slot0GreedyOut));
    if (!eng->d_k16_sconv_in || !eng->d_k16_swa_k || !eng->d_k16_swa_v || !eng->d_k16_taps_packed ||
        !eng->d_k16_draft_toks || !eng->d_k16_base_pos || !eng->d_k16_accept_len || !eng->d_k16_max_emit ||
        !eng->d_slot0_greedy_out ||
        cudaMallocHost((void**)&eng->h_slot0_greedy_out_pin, sizeof(Slot0GreedyOut)) != cudaSuccess ||
        cudaEventCreate(&eng->ev_spec_t0) != cudaSuccess ||
        cudaEventCreate(&eng->ev_spec_t1) != cudaSuccess ||
        cudaEventCreate(&eng->ev_spec_t2) != cudaSuccess) {
        inkling2_engine_free(eng.release());
        return nullptr;
    }
    std::memset(eng->h_slot0_greedy_out_pin, 0, sizeof(Slot0GreedyOut));
    cudaMemsetAsync(eng->d_k16_draft_toks,   0, (size_t)SCONV_K16_CAP * sizeof(int32_t), eng->stream);
    cudaMemsetAsync(eng->d_k16_base_pos,     0, sizeof(uint32_t), eng->stream);
    cudaMemsetAsync(eng->d_k16_accept_len,   0, sizeof(uint32_t), eng->stream);
    cudaMemsetAsync(eng->d_k16_max_emit,     0, sizeof(uint32_t), eng->stream);
    cudaMemsetAsync(eng->d_slot0_greedy_out, 0, sizeof(Slot0GreedyOut), eng->stream);

    eng->dspark_slot_valid.assign(eng->opts.max_batch, false);
    eng->dspark_slot_pos.assign(eng->opts.max_batch, 0u);
    eng->slot_draft_vocab.assign(eng->opts.max_batch, Inkling2Engine::SlotDraftVocabState{});
    {
        eng->dspark_has_perm        = eng->dspark ? inkling2::dspark_has_vocab_perm(eng->dspark) : false;
        eng->dspark_tok_to_rank_tbl = eng->dspark ? inkling2::dspark_tok_to_rank_table(eng->dspark) : nullptr;
        const uint32_t ascii_lim    = (eng->dspark && eng->dspark_has_perm && inkling2::dspark_ascii_vocab_limit(eng->dspark) > 0u)
                                      ? inkling2::dspark_ascii_vocab_limit(eng->dspark)
                                      : 65536u;
        uint32_t base_lim = INK2_VOCAB_UNPADDED;
        bool gating_on = false;
        if (eng->opts.draft_vocab_mode == INK2_DRAFT_VOCAB_FULL || !eng->opts.draft_vocab_auto) {
            base_lim  = INK2_VOCAB_UNPADDED;
            gating_on = false;
        } else if (eng->opts.draft_vocab_mode == INK2_DRAFT_VOCAB_32768) {
            base_lim  = 32768u;
            gating_on = true;
        } else if (eng->opts.draft_vocab_mode == INK2_DRAFT_VOCAB_65536) {
            base_lim  = 65536u;
            gating_on = true;
        } else { /* INK2_DRAFT_VOCAB_AUTO or INK2_DRAFT_VOCAB_ASCII */
            base_lim  = (eng->opts.draft_vocab_limit > 0u && eng->opts.draft_vocab_limit < INK2_VOCAB_UNPADDED)
                        ? eng->opts.draft_vocab_limit : ascii_lim;
            gating_on = (base_lim < INK2_VOCAB_UNPADDED);
        }
        eng->draft_vocab_base_limit = base_lim;
        eng->draft_vocab_gating_on  = gating_on;
        eng->last_dspark_v_limit    = INK2_VOCAB_UNPADDED;
    }
    if (need_batch_verify) {
        const size_t vslots = (size_t)eng->max_verify_slots;
        const size_t vrows  = (size_t)eng->max_verify_rows;
        eng->d_sconv_verify_in      = (__nv_bfloat16*)eng->alloc_gpu((size_t)INK2_N_LOGICAL * vrows * SCONV_VIN_ROW_ELEMS * sizeof(__nv_bfloat16));
        eng->d_swa_verify_k         = (__nv_bfloat16*)eng->alloc_gpu((size_t)INK2_N_SWA_LOGICAL * vrows * INK2_KV_DIM * sizeof(__nv_bfloat16));
        eng->d_swa_verify_v         = (__nv_bfloat16*)eng->alloc_gpu((size_t)INK2_N_SWA_LOGICAL * vrows * INK2_KV_DIM * sizeof(__nv_bfloat16));
        eng->d_verify_anchor        = (int32_t*)eng->alloc_gpu(vslots * sizeof(int32_t));
        eng->d_verify_base_pos      = (uint32_t*)eng->alloc_gpu(vslots * sizeof(uint32_t));
        eng->d_verify_slots         = (uint32_t*)eng->alloc_gpu(vslots * sizeof(uint32_t));
        eng->d_verify_max_emit      = (uint32_t*)eng->alloc_gpu(vslots * sizeof(uint32_t));
        eng->d_verify_accept_lens   = (uint32_t*)eng->alloc_gpu(vslots * sizeof(uint32_t));
        eng->d_verify_draft_stride8 = (int32_t*)eng->alloc_gpu(vslots * 8u * sizeof(int32_t));
        eng->d_verify_greedy_out    = (VerifyGreedyOut*)eng->alloc_gpu(sizeof(VerifyGreedyOut));
        if (!eng->d_sconv_verify_in || !eng->d_swa_verify_k || !eng->d_swa_verify_v ||
            !eng->d_verify_anchor || !eng->d_verify_base_pos || !eng->d_verify_slots ||
            !eng->d_verify_max_emit || !eng->d_verify_accept_lens || !eng->d_verify_draft_stride8 ||
            !eng->d_verify_greedy_out ||
            cudaMallocHost((void**)&eng->h_verify_greedy_out_pin, sizeof(VerifyGreedyOut)) != cudaSuccess) {
            inkling2_engine_free(eng.release());
            return nullptr;
        }
        std::memset(eng->h_verify_greedy_out_pin, 0, sizeof(VerifyGreedyOut));
        cudaMemsetAsync(eng->d_verify_anchor,        0, vslots * sizeof(int32_t),      eng->stream);
        cudaMemsetAsync(eng->d_verify_base_pos,      0, vslots * sizeof(uint32_t),     eng->stream);
        cudaMemsetAsync(eng->d_verify_slots,         0, vslots * sizeof(uint32_t),     eng->stream);
        cudaMemsetAsync(eng->d_verify_max_emit,      0, vslots * sizeof(uint32_t),     eng->stream);
        cudaMemsetAsync(eng->d_verify_accept_lens,   0, vslots * sizeof(uint32_t),     eng->stream);
        cudaMemsetAsync(eng->d_verify_draft_stride8, 0, vslots * 8u * sizeof(int32_t), eng->stream);
        cudaMemsetAsync(eng->d_verify_greedy_out,    0, sizeof(VerifyGreedyOut),       eng->stream);
    }
    if (eng->dspark) {
        for (int ti = 0; ti < 4; ++ti) {
            eng->d_dspark_taps[ti] = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * sizeof(__nv_bfloat16));
        }
        const size_t packed_taps_toks = std::max((size_t)eng->max_verify_rows, (size_t)eng->opts.max_batch);
        eng->d_verify_taps_packed = (__nv_bfloat16*)eng->alloc_gpu(packed_taps_toks * 4u * INK2_H * sizeof(__nv_bfloat16));
        if (!eng->d_dspark_taps[0] || !eng->d_dspark_taps[1] || !eng->d_dspark_taps[2] || !eng->d_dspark_taps[3] ||
            !eng->d_verify_taps_packed) {
            inkling2_engine_free(eng.release());
            return nullptr;
        }
        for (uint32_t s = 0u; s < eng->opts.max_batch; ++s) {
            inkling2::dspark_reset_slot(eng->dspark, s, eng->stream);
            eng->dspark_slot_valid[s] = true;
            eng->dspark_slot_pos[s]   = 0u;
        }
        const uint32_t init_vlim = eng->draft_vocab_gating_on ? eng->draft_vocab_base_limit : INK2_VOCAB_UNPADDED;
        if (!inkling2::dspark_set_vocab_limit(eng->dspark, init_vlim, eng->stream)) {
            inkling2_engine_free(eng.release());
            return nullptr;
        }
        eng->last_dspark_v_limit = init_vlim;
    }

    if (!eng->d_logits || !eng->d_rel_logits || !eng->d_moe_act ||
        !eng->d_seg_slot || !eng->d_seg_start_m || !eng->d_seg_len || !eng->d_seg_start_pos ||
        !eng->d_tok_seg || !eng->d_tok_local_idx || !eng->d_ragged_out_h ||
        (eng->opts.dense_mode != INK2_DENSE_BF16 && !eng->d_deq_scratch)) {
        inkling2_engine_free(eng.release());
        return nullptr;
    }

    if (!eng->opts.steering_vec_paths.empty()) {
        for (const std::string& sp : eng->opts.steering_vec_paths) {
            std::string serr;
            if (!inkling2_engine_load_steering_vec(eng.get(), sp.c_str(), &serr)) {
                std::fprintf(stderr, "[Inkling2Engine] Failed to load steering vector '%s': %s\n",
                             sp.c_str(), serr.c_str());
                inkling2_engine_free(eng.release());
                return nullptr;
            }
        }
    }

    if (eng->opts.enable_vision) {
        eng->vision = inkling2_vision_load(model_dir, eng->opts.vision_fp8, eng->stream);
        if (!eng->vision) {
            std::fprintf(stderr, "Inkling2: inkling2_vision_load failed for %s\n", model_dir);
            inkling2_engine_free(eng.release());
            return nullptr;
        }
        eng->gpu_alloc_bytes.fetch_add(inkling2_vision_vram_bytes(eng->vision), std::memory_order_relaxed);
    }
    /* Evict model-00001-of-00001.safetensors (LLM + vision pages) from Linux page cache. */
    st.close_file();

    /* Build exact 2-stage Q2 greedy target lm_head table & CUDA-Graph workspace on GPU
     * (BF16 / FP8 / INT8 blk-128, ~177.5 MiB for c1 / ~190.2 MiB for batched max_T=32). */
    if (ink2_q2_lm_head_env_enabled()) {
        const uint32_t target_q2_max_T = (eng->opts.max_batch <= 1u) ? 16u : INK2_Q2_DEFAULT_MAX_T;
        const uint32_t q2_max_T = std::min(target_q2_max_T, std::max(1u, eng->max_logits_M));
        bool q2_ok = false;
        if (eng->unembed_is_int8) {
            q2_ok = ink2_q2_lm_head_init_int8(
                &eng->q2_lm_head, eng->d_unembed_int8.data, eng->d_unembed_int8.scale,
                INK2_VOCAB_UNPADDED, INK2_H, q2_max_T, INK2_Q2_DEFAULT_MAX_CANDIDATES, eng->stream);
        } else if (eng->unembed_is_fp8) {
            q2_ok = ink2_q2_lm_head_init_fp8(
                &eng->q2_lm_head, eng->d_unembed_fp8.data, eng->d_unembed_fp8.scale,
                INK2_VOCAB_UNPADDED, INK2_H, q2_max_T, INK2_Q2_DEFAULT_MAX_CANDIDATES, eng->stream);
        } else if (eng->d_unembed) {
            q2_ok = ink2_q2_lm_head_init_bf16(
                &eng->q2_lm_head, eng->d_unembed,
                INK2_VOCAB_UNPADDED, INK2_H, q2_max_T, INK2_Q2_DEFAULT_MAX_CANDIDATES, eng->stream);
        }
        if (q2_ok) {
            eng->gpu_alloc_bytes.fetch_add(eng->q2_lm_head.vram_bytes, std::memory_order_relaxed);
        } else {
            std::fprintf(stderr, "[Inkling2Engine] Warning: Q2 lm_head init failed; falling back to exact online-argmax\n");
            ink2_q2_lm_head_free(&eng->q2_lm_head);
        }
    }

    eng->warm_lazy_kernels_for_capture();
    cudaStreamSynchronize(eng->stream);
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_load_s) *out_load_s = load_s;
    std::fprintf(stderr, "[Inkling2Engine] Loaded %s weights (%s KV)%s%s%s%s%s%s q2_lm_head=%s vision=%s in %.2fs (GPU=%.2f GB, max_batch=%u, max_ctx=%u, pages=%u)\n",
                 inkling2_dense_mode_name(eng->opts.dense_mode),
                 eng->opts.kv_fp8 ? "FP8-g32" : "BF16",
                 eng->dspark ? " + DSpark-" : "",
                 eng->dspark ? inkling2_dspark_quant_name(eng->opts.dspark_quant) : "",
                 eng->dspark ? " dspark_kv=" : "",
                 eng->dspark ? (inkling2::dspark_is_kv_fp8(eng->dspark) ? "fp8_g32" : "bf16") : "",
                 eng->dspark ? " draft_vocab=" : "",
                 eng->dspark ? inkling2_draft_vocab_mode_name(eng->opts.draft_vocab_mode) : "",
                 eng->q2_lm_head.enabled ? "on" : "off",
                 !eng->vision ? "off" : (inkling2_vision_is_fp8(eng->vision) ? "fp8" : "bf16"),
                 load_s, (double)eng->gpu_alloc_bytes.load(std::memory_order_relaxed) / 1e9,
                 eng->opts.max_batch, eng->opts.max_ctx, eng->kv_pool_pages);
    if (eng->kv_vmm_active) {
        const double res_mib = (double)eng->kv_vmm_reserved_bytes / (1024.0 * 1024.0);
        const double map_mib = (double)eng->kv_vmm_mapped_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0);
        std::fprintf(stderr, "[Inkling2Engine] VMM KV enabled: reserved=%.1f MiB, mapped=%.1f MiB, phase_arena=%.1f MiB\n",
                     res_mib, map_mib, (double)eng->phase_arena_bytes / (1024.0 * 1024.0));
    }
    return eng.release();
}

void inkling2_engine_free(Inkling2Engine* eng) {
    if (!eng) return;
    if (eng->stream) cudaStreamSynchronize(eng->stream);
    if (eng->ev_spec_t0) cudaEventDestroy(eng->ev_spec_t0);
    if (eng->ev_spec_t1) cudaEventDestroy(eng->ev_spec_t1);
    if (eng->ev_spec_t2) cudaEventDestroy(eng->ev_spec_t2);
    if (eng->vision) {
        inkling2_vision_free(eng->vision);
        eng->vision = nullptr;
    }
    if (eng->dspark) {
        inkling2::dspark_free(eng->dspark);
        eng->dspark = nullptr;
    }
    for (uint32_t b = 0u; b <= Inkling2Engine::MAX_DECODE_GRAPH_B; ++b) {
        if (eng->decode_greedy_exec[b])       cudaGraphExecDestroy(eng->decode_greedy_exec[b]);
        if (eng->decode_greedy_graph[b])      cudaGraphDestroy(eng->decode_greedy_graph[b]);
        if (eng->decode_logits_exec[b])       cudaGraphExecDestroy(eng->decode_logits_exec[b]);
        if (eng->decode_logits_graph[b])      cudaGraphDestroy(eng->decode_logits_graph[b]);
        if (eng->decode_taps_greedy_exec[b])  cudaGraphExecDestroy(eng->decode_taps_greedy_exec[b]);
        if (eng->decode_taps_greedy_graph[b]) cudaGraphDestroy(eng->decode_taps_greedy_graph[b]);
        if (eng->decode_taps_logits_exec[b])  cudaGraphExecDestroy(eng->decode_taps_logits_exec[b]);
        if (eng->decode_taps_logits_graph[b]) cudaGraphDestroy(eng->decode_taps_logits_graph[b]);
        if (eng->decode_steer_greedy_exec[b])       cudaGraphExecDestroy(eng->decode_steer_greedy_exec[b]);
        if (eng->decode_steer_greedy_graph[b])      cudaGraphDestroy(eng->decode_steer_greedy_graph[b]);
        if (eng->decode_steer_logits_exec[b])       cudaGraphExecDestroy(eng->decode_steer_logits_exec[b]);
        if (eng->decode_steer_logits_graph[b])      cudaGraphDestroy(eng->decode_steer_logits_graph[b]);
        if (eng->decode_steer_taps_greedy_exec[b])  cudaGraphExecDestroy(eng->decode_steer_taps_greedy_exec[b]);
        if (eng->decode_steer_taps_greedy_graph[b]) cudaGraphDestroy(eng->decode_steer_taps_greedy_graph[b]);
        if (eng->decode_steer_taps_logits_exec[b])  cudaGraphExecDestroy(eng->decode_steer_taps_logits_exec[b]);
        if (eng->decode_steer_taps_logits_graph[b]) cudaGraphDestroy(eng->decode_steer_taps_logits_graph[b]);
    }
    for (uint32_t b = 0u; b <= Inkling2Engine::MAX_VERIFY_SLOTS; ++b) {
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            if (eng->verify_greedy_exec[b][ki])  cudaGraphExecDestroy(eng->verify_greedy_exec[b][ki]);
            if (eng->verify_greedy_graph[b][ki]) cudaGraphDestroy(eng->verify_greedy_graph[b][ki]);
            if (eng->verify_logits_exec[b][ki])  cudaGraphExecDestroy(eng->verify_logits_exec[b][ki]);
            if (eng->verify_logits_graph[b][ki]) cudaGraphDestroy(eng->verify_logits_graph[b][ki]);
        }
    }
    for (uint32_t k = 0u; k <= Inkling2Engine::MAX_SLOT0_ADAPT_K; ++k) {
        if (eng->verify_slot0_k_greedy_exec[k])  cudaGraphExecDestroy(eng->verify_slot0_k_greedy_exec[k]);
        if (eng->verify_slot0_k_greedy_graph[k]) cudaGraphDestroy(eng->verify_slot0_k_greedy_graph[k]);
        if (eng->verify_slot0_k_logits_exec[k])  cudaGraphExecDestroy(eng->verify_slot0_k_logits_exec[k]);
        if (eng->verify_slot0_k_logits_graph[k]) cudaGraphDestroy(eng->verify_slot0_k_logits_graph[k]);
    }
    if (eng->verify_slot0_k16_exec)  cudaGraphExecDestroy(eng->verify_slot0_k16_exec);
    if (eng->verify_slot0_k16_graph) cudaGraphDestroy(eng->verify_slot0_k16_graph);
    if (eng->h_slot0_greedy_out_pin)  cudaFreeHost(eng->h_slot0_greedy_out_pin);
    if (eng->h_verify_greedy_out_pin) cudaFreeHost(eng->h_verify_greedy_out_pin);
    if (eng->h_presence_slot_pin)     cudaFreeHost(eng->h_presence_slot_pin);
    if (eng->h_presence_flag_pin)     cudaFreeHost(eng->h_presence_flag_pin);
    if (eng->h_sample_params_pin)     cudaFreeHost(eng->h_sample_params_pin);
    if (eng->h_slot_steer_pin)        cudaFreeHost(eng->h_slot_steer_pin);
    for (auto& slab : eng->kv_vmm_slabs) {
        if (slab) slab->release();
    }
    eng->kv_vmm_slabs.clear();
    eng->full_kv_data_slabs.clear();
    eng->full_kv_scale_slabs.clear();
    eng->swa_kv_data_slabs.clear();
    eng->swa_kv_scale_slabs.clear();
    ink2_q2_lm_head_free(&eng->q2_lm_head);
    for (void* p : eng->gpu_allocs) cudaFree(p);
    if (eng->cublas) cublasDestroy(eng->cublas);
    if (eng->stream) cudaStreamDestroy(eng->stream);
    delete eng;
    if (g_inkling2_live_engines.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        release_moe_scratch();
    }
}

double inkling2_engine_gpu_allocated_gb(const Inkling2Engine* eng) {
    if (!eng) return 0.0;
    uint64_t total = (uint64_t)eng->gpu_alloc_bytes.load(std::memory_order_acquire);
    if (eng->dspark) {
        const uint64_t ds_now = inkling2::dspark_gpu_bytes(eng->dspark);
        if (ds_now > eng->dspark_base_gpu_bytes) {
            total += (ds_now - eng->dspark_base_gpu_bytes);
        }
    }
    return (double)total / 1e9;
}
void inkling2_engine_vmm_stats(const Inkling2Engine* eng,
                               bool* out_active,
                               uint64_t* out_reserved_bytes,
                               uint64_t* out_mapped_bytes) {
    if (!eng) {
        if (out_active)         *out_active         = false;
        if (out_reserved_bytes) *out_reserved_bytes = 0ull;
        if (out_mapped_bytes)   *out_mapped_bytes   = 0ull;
        return;
    }
    bool     active = eng->kv_vmm_active;
    uint64_t res    = eng->kv_vmm_reserved_bytes;
    uint64_t mapped = eng->kv_vmm_mapped_bytes.load(std::memory_order_acquire);
    if (eng->dspark) {
        bool     ds_active = false;
        uint64_t ds_res    = 0ull;
        uint64_t ds_mapped = 0ull;
        inkling2::dspark_vmm_stats(eng->dspark, &ds_active, &ds_res, &ds_mapped);
        active  = active || ds_active;
        res    += ds_res;
        mapped += ds_mapped;
    }
    if (out_active)         *out_active         = active;
    if (out_reserved_bytes) *out_reserved_bytes = res;
    if (out_mapped_bytes)   *out_mapped_bytes   = mapped;
}
bool inkling2_engine_vmm_active(const Inkling2Engine* eng) {
    bool active = false;
    inkling2_engine_vmm_stats(eng, &active, nullptr, nullptr);
    return active;
}
uint64_t inkling2_engine_vmm_reserved_bytes(const Inkling2Engine* eng) {
    uint64_t res = 0ull;
    inkling2_engine_vmm_stats(eng, nullptr, &res, nullptr);
    return res;
}
uint64_t inkling2_engine_vmm_mapped_bytes(const Inkling2Engine* eng) {
    uint64_t mapped = 0ull;
    inkling2_engine_vmm_stats(eng, nullptr, nullptr, &mapped);
    return mapped;
}
bool inkling2_engine_leviathan_dspark_enabled(const Inkling2Engine* eng) {
    return eng && eng->dspark != nullptr && inkling2::dspark_leviathan_shape_enabled();
}
uint32_t inkling2_engine_max_batch(const Inkling2Engine* eng)        { return eng ? eng->opts.max_batch : 0u; }
uint32_t inkling2_engine_max_ctx(const Inkling2Engine* eng)          { return eng ? eng->opts.max_ctx : 0u; }
uint32_t inkling2_engine_prefill_chunk_cap(const Inkling2Engine* eng){ return eng ? eng->opts.prefill_chunk : 0u; }
bool     inkling2_engine_is_paged_kv(const Inkling2Engine* eng)      { return eng ? eng->opts.paged_kv : false; }
uint32_t inkling2_engine_kv_pool_pages(const Inkling2Engine* eng)    { return eng ? eng->kv_pool_pages : 0u; }
uint32_t inkling2_engine_max_pages_per_seq(const Inkling2Engine* eng){ return eng ? eng->max_pages_per_seq : 0u; }
bool     inkling2_engine_is_kv_fp8(const Inkling2Engine* eng)        { return eng ? eng->opts.kv_fp8 : false; }
Inkling2DenseMode inkling2_engine_dense_mode(const Inkling2Engine* eng) {
    return eng ? eng->opts.dense_mode : INK2_DENSE_BF16;
}
const char* inkling2_dense_mode_name(Inkling2DenseMode mode) {
    switch (mode) {
        case INK2_DENSE_FP8:        return "fp8";
        case INK2_DENSE_NVFP4_ATTN: return "nvfp4_attn";
        case INK2_DENSE_INT8:       return "int8";
        case INK2_DENSE_BF16:
        default:                    return "bf16";
    }
}
bool inkling2_engine_q2_lm_head_enabled(const Inkling2Engine* eng) {
    return eng && eng->q2_lm_head.enabled;
}
uint64_t inkling2_engine_q2_lm_head_fallbacks(const Inkling2Engine* eng) {
    return eng ? ink2_q2_lm_head_fallback_count(&eng->q2_lm_head) : 0ull;
}
bool inkling2_engine_has_dspark(const Inkling2Engine* eng) {
    return eng && eng->dspark != nullptr;
}
bool inkling2_engine_use_suffix(const Inkling2Engine* eng) {
    return eng && eng->opts.use_suffix;
}

void inkling2_engine_set_use_suffix(Inkling2Engine* eng, bool enabled) {
    if (!eng) return;
    eng->opts.use_suffix = enabled && !eng->slot_suffix_idx.empty();
}
Inkling2DSparkQuant inkling2_engine_dspark_quant(const Inkling2Engine* eng) {
    return eng ? eng->opts.dspark_quant : INK2_DSPARK_FP8;
}
bool inkling2_engine_dspark_kv_fp8(const Inkling2Engine* eng) {
    return eng && eng->dspark && inkling2::dspark_is_kv_fp8(eng->dspark);
}
const char* inkling2_dspark_quant_name(Inkling2DSparkQuant q) {
    switch (q) {
        case INK2_DSPARK_BF16:  return "bf16";
        case INK2_DSPARK_NVFP4: return "nvfp4";
        case INK2_DSPARK_FP8:
        default:                return "fp8";
    }
}
Inkling2DraftVocabMode inkling2_engine_draft_vocab_mode(const Inkling2Engine* eng) {
    return eng ? eng->opts.draft_vocab_mode : INK2_DRAFT_VOCAB_AUTO;
}
const char* inkling2_draft_vocab_mode_name(Inkling2DraftVocabMode mode) {
    switch (mode) {
        case INK2_DRAFT_VOCAB_ASCII: return "ascii";
        case INK2_DRAFT_VOCAB_65536: return "65536";
        case INK2_DRAFT_VOCAB_32768: return "32768";
        case INK2_DRAFT_VOCAB_FULL:  return "full";
        case INK2_DRAFT_VOCAB_AUTO:
        default:                     return "auto";
    }
}
uint32_t inkling2_engine_draft_vocab_base_limit(const Inkling2Engine* eng) {
    if (!eng) return INK2_VOCAB_UNPADDED;
    return eng->dspark ? eng->draft_vocab_base_limit : INK2_VOCAB_UNPADDED;
}
uint32_t inkling2_engine_draft_vocab_active_limit(const Inkling2Engine* eng) {
    if (!eng) return INK2_VOCAB_UNPADDED;
    return eng->dspark ? eng->last_dspark_v_limit : INK2_VOCAB_UNPADDED;
}
uint64_t inkling2_engine_draft_vocab_escalations(const Inkling2Engine* eng) {
    return eng ? eng->draft_vocab_escalations : 0ull;
}
bool inkling2_engine_has_vision(const Inkling2Engine* eng) {
    return eng && eng->vision != nullptr;
}
bool inkling2_engine_vision_is_fp8(const Inkling2Engine* eng) {
    return eng && eng->vision != nullptr && inkling2_vision_is_fp8(eng->vision);
}
size_t inkling2_engine_vision_vram_bytes(const Inkling2Engine* eng) {
    return (eng && eng->vision != nullptr) ? inkling2_vision_vram_bytes(eng->vision) : 0u;
}
bool inkling2_engine_dspark_slot_valid(const Inkling2Engine* eng, uint32_t sess) {
    return eng && eng->dspark != nullptr && sess < eng->opts.max_batch &&
           eng->dspark_slot_valid[sess] &&
           eng->dspark_slot_pos[sess] == eng->h_session_pos[sess];
}
bool inkling2_engine_dspark_slot0_valid(const Inkling2Engine* eng) {
    return inkling2_engine_dspark_slot_valid(eng, 0u);
}
uint64_t inkling2_engine_lazy_graph_captures(const Inkling2Engine* eng) {
    return eng ? eng->lazy_graph_captures.load(std::memory_order_relaxed) : 0ull;
}
void inkling2_engine_suffix_reset_slot(Inkling2Engine* eng, uint32_t sess) {
    if (!eng || sess >= eng->slot_suffix_idx.size()) return;
    eng->reset_slot_suffix_state(sess);
}
void inkling2_engine_suffix_observe_slot(Inkling2Engine* eng, uint32_t sess,
                                         int start_pos, const int32_t* tokens, uint32_t n) {
    if (!eng || sess >= eng->slot_suffix_idx.size() || !eng->opts.use_suffix || !tokens || n == 0u || start_pos < 0) return;
    const uint32_t sp     = (uint32_t)start_pos;
    const uint32_t next_p = eng->slot_suffix_next_pos[sess];
    if (sp + n <= next_p) {
        /* Already observed up to next_p; suppress duplicate append/rebuild! */
        return;
    }
    if (sp < next_p) {
        const uint32_t skip = next_p - sp;
        tokens    += skip;
        n         -= skip;
        start_pos  = (int)next_p;
    }
    eng->slot_suffix_idx[sess].append(start_pos, tokens, n);
    eng->slot_suffix_next_pos[sess] = (uint32_t)start_pos + n;
    eng->slot_suffix_last_tok[sess] = tokens[n - 1u];
}
bool inkling2_engine_suffix_batch_has_match(const Inkling2Engine* eng,
                                            uint32_t B, const uint32_t* slot_ids) {
    if (!eng || !eng->opts.use_suffix || B == 0u || !slot_ids) return false;
    const uint32_t K_ver   = (B <= 16u) ? 8u : 4u;
    const int      min_cnt = (int)(K_ver - 1u);
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s < eng->slot_suffix_idx.size()) {
            const sparkles::SuffixMatch sm = eng->slot_suffix_idx[s].lookup(min_cnt);
            if (sm.match_len >= 16 && sm.count >= min_cnt) {
                return true;
            }
        }
    }
    return false;
}
uint64_t inkling2_engine_slot0_suffix_cycles(const Inkling2Engine* eng) {
    return eng ? eng->slot0_suffix_cycles : 0ull;
}
uint64_t inkling2_engine_slot0_chained16_cycles(const Inkling2Engine* eng) {
    return eng ? eng->slot0_chained16_cycles : 0ull;
}

bool inkling2_engine_warmup_serving_graphs(Inkling2Engine* eng, double* out_warmup_ms) {
    if (!eng) return false;
    auto t0 = std::chrono::steady_clock::now();
    eng->warm_lazy_kernels_for_capture();

    if (eng->opts.use_cuda_graph) {
        eng->in_warmup_capture = true;
        /* Pre-populate safe zeroed device metadata before capturing graphs */
        cudaMemsetAsync(eng->d_tok_in,         0, eng->max_M * sizeof(int32_t),  eng->stream);
        cudaMemsetAsync(eng->d_pos_in,         0, eng->max_M * sizeof(uint32_t), eng->stream);
        cudaMemsetAsync(eng->d_slot_in,        0, eng->max_M * sizeof(uint32_t), eng->stream);
        cudaMemsetAsync(eng->d_k16_draft_toks,   0, (size_t)SCONV_K16_CAP * sizeof(int32_t), eng->stream);
        cudaMemsetAsync(eng->d_k16_base_pos,     0, sizeof(uint32_t), eng->stream);
        cudaMemsetAsync(eng->d_k16_accept_len,   0, sizeof(uint32_t), eng->stream);
        cudaMemsetAsync(eng->d_k16_max_emit,     0, sizeof(uint32_t), eng->stream);
        cudaMemsetAsync(eng->d_slot0_greedy_out, 0, sizeof(Slot0GreedyOut), eng->stream);
        const bool has_batch_verify = (eng->d_sconv_verify_in != nullptr);
        if (has_batch_verify) {
            cudaMemsetAsync(eng->d_verify_slots,         0, eng->max_verify_slots * sizeof(uint32_t),     eng->stream);
            cudaMemsetAsync(eng->d_verify_base_pos,      0, eng->max_verify_slots * sizeof(uint32_t),     eng->stream);
            cudaMemsetAsync(eng->d_verify_max_emit,      0, eng->max_verify_slots * sizeof(uint32_t),     eng->stream);
            cudaMemsetAsync(eng->d_verify_draft_stride8, 0, eng->max_verify_slots * 8u * sizeof(int32_t), eng->stream);
            cudaMemsetAsync(eng->d_verify_greedy_out,    0, sizeof(VerifyGreedyOut),                      eng->stream);
        }
        cudaStreamSynchronize(eng->stream);

        const uint32_t max_dec_b = std::min(eng->opts.max_batch, Inkling2Engine::MAX_DECODE_GRAPH_B);
        for (uint32_t b = 1u; b <= max_dec_b; ++b) {
            (void)eng->ensure_decode_graph(b, true, false);
            (void)eng->ensure_decode_graph(b, false, false);
            if (eng->steer_bank_ready) {
                (void)eng->ensure_decode_graph(b, true, true);
                (void)eng->ensure_decode_graph(b, false, true);
            }
        }
        (void)eng->ensure_verify_slot0_k16_graph();
        if (has_batch_verify) {
            static constexpr uint32_t kSlot0Ladder[5] = {2u, 3u, 4u, 6u, 8u};
            for (uint32_t kv : kSlot0Ladder) {
                (void)eng->ensure_verify_graph(1u, kv, true);
                (void)eng->ensure_verify_graph(1u, kv, false);
            }
            const uint32_t max_ver_k8 = std::min(eng->max_verify_slots, 16u);
            for (uint32_t b = 2u; b <= max_ver_k8; ++b) {
                (void)eng->ensure_verify_graph(b, 8u, true);
                (void)eng->ensure_verify_graph(b, 8u, false);
            }
            for (uint32_t b = 17u; b <= eng->max_verify_slots; ++b) {
                (void)eng->ensure_verify_graph(b, 4u, true);
                (void)eng->ensure_verify_graph(b, 4u, false);
            }
        }
        if (eng->dspark) {
            static constexpr uint32_t kDraftLadder[5] = {1u, 2u, 3u, 5u, 7u};
            (void)inkling2::dspark_warmup_b1_graphs(
                eng->dspark, kDraftLadder, 5u, /*include_sampled=*/true, eng->stream);
            for (uint32_t b = 1u; b <= max_dec_b; ++b) {
                (void)eng->ensure_decode_taps_graph(b, true, false);
                (void)eng->ensure_decode_taps_graph(b, false, false);
                if (eng->steer_bank_ready) {
                    (void)eng->ensure_decode_taps_graph(b, true, true);
                    (void)eng->ensure_decode_taps_graph(b, false, true);
                }
            }
        }
        eng->in_warmup_capture = false;
    }

    eng->lazy_graph_captures.store(0ull, std::memory_order_relaxed);
    eng->batch_spec_ema_emit     = 3.5f;
    eng->batch_spec_probe_ctr    = 0u;
    eng->draft_vocab_escalations = 0ull;
    if (eng->dspark) {
        const uint32_t init_vlim = eng->draft_vocab_gating_on ? eng->draft_vocab_base_limit : INK2_VOCAB_UNPADDED;
        (void)inkling2::dspark_set_vocab_limit(eng->dspark, init_vlim, eng->stream);
        eng->last_dspark_v_limit = init_vlim;
    }
    for (uint32_t s = 0u; s < eng->opts.max_batch; ++s) {
        inkling2_engine_reset_session(eng, s);
    }
    cudaStreamSynchronize(eng->stream);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_warmup_ms) *out_warmup_ms = ms;
    return true;
}

void inkling2_engine_sync_stream(Inkling2Engine* eng) {
    if (eng && eng->stream) cudaStreamSynchronize(eng->stream);
}

void inkling2_engine_reset_session(Inkling2Engine* eng, uint32_t sess) {
    if (!eng || sess >= eng->opts.max_batch) return;
    eng->h_session_pos[sess] = 0u;
    if (sess == 0u) eng->reset_slot0_adaptive_state();
    eng->reset_slot_suffix_state(sess);
    eng->reset_slot_draft_vocab(sess);
    eng->clear_presence_slot_gpu(sess);
    cudaMemsetAsync(eng->d_sconv + (size_t)sess * SCONV_SLOT_FLOATS, 0,
                    SCONV_SLOT_FLOATS * sizeof(float), eng->stream);
    if (eng->dspark) {
        inkling2::dspark_reset_slot(eng->dspark, sess, eng->stream);
        eng->dspark_slot_pos[sess]   = 0u;
        eng->dspark_slot_valid[sess] = true;
        if (eng->opts.max_batch == 1u) {
            const uint32_t init_vlim = eng->draft_vocab_gating_on ? eng->draft_vocab_base_limit : INK2_VOCAB_UNPADDED;
            if (eng->last_dspark_v_limit != init_vlim) {
                (void)inkling2::dspark_set_vocab_limit(eng->dspark, init_vlim, eng->stream);
                eng->last_dspark_v_limit = init_vlim;
            }
        }
    }
    if (sess == 0u && eng->opts.max_batch == 1u) {
        eng->batch_spec_ema_emit  = 3.5f;
        eng->batch_spec_probe_ctr = 0u;
    }
}

uint32_t inkling2_engine_session_pos(const Inkling2Engine* eng, uint32_t sess) {
    if (!eng || sess >= eng->opts.max_batch) return 0u;
    return eng->h_session_pos[sess];
}

bool inkling2_engine_set_session_pages(Inkling2Engine* eng, uint32_t sess,
                                       const int32_t* pages, uint32_t num_pages) {
    if (!eng || sess >= eng->opts.max_batch || num_pages > eng->max_pages_per_seq) return false;
    if (num_pages > 0u && !pages) return false;
    if (num_pages > 0u) {
        uint32_t max_page = 0u;
        for (uint32_t i = 0u; i < num_pages; ++i) {
            if (pages[i] < 0 || (uint32_t)pages[i] >= eng->kv_pool_pages) return false;
            if ((uint32_t)pages[i] > max_page) max_page = (uint32_t)pages[i];
        }
        if (!eng->ensure_full_kv_pages_mapped(max_page + 1u, eng->stream)) return false;
    }
    int32_t* dst_h = eng->h_page_tables.data() + (size_t)sess * eng->max_pages_per_seq;
    if (num_pages > 0u) std::memcpy(dst_h, pages, num_pages * sizeof(int32_t));
    int32_t* dst_d = eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq;
    if (num_pages > 0u) {
        CUDA_CHECK(cudaMemcpyAsync(dst_d, pages, num_pages * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    }
    return true;
}

bool inkling2_engine_copy_kv_page(Inkling2Engine* eng, int32_t dst_page, int32_t src_page) {
    if (!eng || dst_page < 0 || src_page < 0 ||
        (uint32_t)dst_page >= eng->kv_pool_pages || (uint32_t)src_page >= eng->kv_pool_pages) return false;
    const uint32_t need_pages = (uint32_t)std::max(dst_page, src_page) + 1u;
    if (!eng->ensure_full_kv_pages_mapped(need_pages, eng->stream)) return false;
    if (eng->opts.kv_fp8) {
        launch_copy_kv_page_fp8_g32(eng->d_full_k_fp8, eng->d_full_v_fp8,
                                    eng->d_full_k_scale, eng->d_full_v_scale,
                                    dst_page, src_page, eng->stream);
    } else {
        launch_copy_kv_page(eng->d_full_k, eng->d_full_v, dst_page, src_page, eng->stream);
    }
    return true;
}

size_t inkling2_engine_snapshot_bytes(const Inkling2Engine* eng) {
    const size_t swa_heads  = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV;
    const size_t swa_scales = swa_heads * 4u;
    const size_t swa_elems  = swa_heads * INK2_D;
    const bool   kv_fp8     = eng && eng->opts.kv_fp8;
    size_t total = SCONV_SLOT_FLOATS * sizeof(float);
    if (kv_fp8) {
        total += 2u * swa_elems * sizeof(__nv_fp8_e4m3) + 2u * swa_scales * sizeof(__half);
    } else {
        total += 2u * swa_elems * sizeof(__nv_bfloat16);
    }
    if (eng && eng->dspark) {
        /* DSpark Layer-1 KV is stored dynamically by actual saved_pos in host RAM;
         * only report the tiny fixed metadata overhead here (0 GPU bytes preallocated). */
        total += inkling2::dspark_snapshot_bytes_for_pos(eng->dspark, 0u);
    }
    return total;
}

Inkling2StateSnapshot* inkling2_engine_alloc_snapshot(Inkling2Engine* eng) {
    const size_t swa_heads  = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV;
    const size_t swa_scales = swa_heads * 4u;
    const size_t swa_elems  = swa_heads * INK2_D;
    auto* snap = new Inkling2StateSnapshot();
    snap->kv_fp8 = (eng && eng->opts.kv_fp8);
    snap->has_dspark = false;

    if (cudaMalloc(&snap->d_sconv_state, SCONV_SLOT_FLOATS * sizeof(float)) != cudaSuccess) {
        inkling2_engine_free_snapshot(snap);
        return nullptr;
    }
    if (snap->kv_fp8) {
        if (cudaMalloc(&snap->d_swa_k_fp8,   swa_elems * sizeof(__nv_fp8_e4m3)) != cudaSuccess ||
            cudaMalloc(&snap->d_swa_v_fp8,   swa_elems * sizeof(__nv_fp8_e4m3)) != cudaSuccess ||
            cudaMalloc(&snap->d_swa_k_scale, swa_scales * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&snap->d_swa_v_scale, swa_scales * sizeof(__half)) != cudaSuccess) {
            inkling2_engine_free_snapshot(snap);
            return nullptr;
        }
    } else {
        if (cudaMalloc(&snap->d_swa_k, swa_elems * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&snap->d_swa_v, swa_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
            inkling2_engine_free_snapshot(snap);
            return nullptr;
        }
    }
    return snap;
}

void inkling2_engine_free_snapshot(Inkling2StateSnapshot* snap) {
    if (!snap) return;
    if (snap->d_sconv_state)  cudaFree(snap->d_sconv_state);
    if (snap->d_swa_k)        cudaFree(snap->d_swa_k);
    if (snap->d_swa_v)        cudaFree(snap->d_swa_v);
    if (snap->d_swa_k_fp8)    cudaFree(snap->d_swa_k_fp8);
    if (snap->d_swa_v_fp8)    cudaFree(snap->d_swa_v_fp8);
    if (snap->d_swa_k_scale)  cudaFree(snap->d_swa_k_scale);
    if (snap->d_swa_v_scale)  cudaFree(snap->d_swa_v_scale);
    delete snap;
}

bool inkling2_snapshot_has_dspark(const Inkling2StateSnapshot* snap) {
    return snap && snap->has_dspark;
}

bool inkling2_engine_save_snapshot(Inkling2Engine* eng, uint32_t sess, Inkling2StateSnapshot* snap) {
    if (!eng || !snap || sess >= eng->opts.max_batch || snap->kv_fp8 != eng->opts.kv_fp8) return false;
    const uint32_t pos        = eng->h_session_pos[sess];
    const uint32_t valid_rows = std::min(pos, INK2_SWA_WINDOW);
    const size_t swa_heads    = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV;
    const size_t swa_scales   = swa_heads * 4u;
    const size_t swa_elems    = swa_heads * INK2_D;
    snap->saved_pos             = pos;
    snap->has_draft_vocab_state = true;
    snap->draft_vocab_latched   = (sess < eng->slot_draft_vocab.size())
                                  ? eng->slot_draft_vocab[sess].prompt_latched : true;

    CUDA_CHECK(cudaMemcpyAsync(snap->d_sconv_state, eng->d_sconv + (size_t)sess * SCONV_SLOT_FLOATS,
                               SCONV_SLOT_FLOATS * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream));
    if (valid_rows > 0u) {
        if (!eng->ensure_swa_slot_mapped(sess, eng->stream)) return false;
        if (valid_rows == INK2_SWA_WINDOW) {
            if (eng->opts.kv_fp8) {
                CUDA_CHECK(cudaMemcpyAsync(snap->d_swa_k_fp8, eng->d_swa_k_fp8 + (size_t)sess * swa_elems,
                                           swa_elems * sizeof(__nv_fp8_e4m3), cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(snap->d_swa_v_fp8, eng->d_swa_v_fp8 + (size_t)sess * swa_elems,
                                           swa_elems * sizeof(__nv_fp8_e4m3), cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(snap->d_swa_k_scale, eng->d_swa_k_scale + (size_t)sess * swa_scales,
                                           swa_scales * sizeof(__half), cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(snap->d_swa_v_scale, eng->d_swa_v_scale + (size_t)sess * swa_scales,
                                           swa_scales * sizeof(__half), cudaMemcpyDeviceToDevice, eng->stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(snap->d_swa_k, eng->d_swa_k + (size_t)sess * swa_elems,
                                           swa_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(snap->d_swa_v, eng->d_swa_v + (size_t)sess * swa_elems,
                                           swa_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, eng->stream));
            }
        } else {
            /* Short-SWA initcheck hygiene: copy ONLY initialized ring rows [0, valid_rows) per layer! */
            if (eng->opts.kv_fp8) {
                const size_t kv_pitch = (size_t)INK2_SWA_WINDOW * INK2_KV_DIM * sizeof(__nv_fp8_e4m3);
                const size_t kv_width = (size_t)valid_rows      * INK2_KV_DIM * sizeof(__nv_fp8_e4m3);
                const size_t sc_pitch = (size_t)INK2_SWA_WINDOW * INK2_HKV * 4u * sizeof(__half);
                const size_t sc_width = (size_t)valid_rows      * INK2_HKV * 4u * sizeof(__half);
                CUDA_CHECK(cudaMemcpy2DAsync(snap->d_swa_k_fp8, kv_pitch,
                                             eng->d_swa_k_fp8 + (size_t)sess * swa_elems, kv_pitch,
                                             kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpy2DAsync(snap->d_swa_v_fp8, kv_pitch,
                                             eng->d_swa_v_fp8 + (size_t)sess * swa_elems, kv_pitch,
                                             kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpy2DAsync(snap->d_swa_k_scale, sc_pitch,
                                             eng->d_swa_k_scale + (size_t)sess * swa_scales, sc_pitch,
                                             sc_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpy2DAsync(snap->d_swa_v_scale, sc_pitch,
                                             eng->d_swa_v_scale + (size_t)sess * swa_scales, sc_pitch,
                                             sc_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
            } else {
                const size_t kv_pitch = (size_t)INK2_SWA_WINDOW * INK2_KV_DIM * sizeof(__nv_bfloat16);
                const size_t kv_width = (size_t)valid_rows      * INK2_KV_DIM * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMemcpy2DAsync(snap->d_swa_k, kv_pitch,
                                             eng->d_swa_k + (size_t)sess * swa_elems, kv_pitch,
                                             kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpy2DAsync(snap->d_swa_v, kv_pitch,
                                             eng->d_swa_v + (size_t)sess * swa_elems, kv_pitch,
                                             kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
            }
        }
    }
    const bool dspark_ok = (eng->dspark != nullptr &&
                            eng->dspark_slot_valid[sess] &&
                            eng->dspark_slot_pos[sess] == pos);
    snap->has_dspark    = false;
    snap->dspark_kv_len = 0u;
    if (dspark_ok) {
        const size_t need_bytes = inkling2::dspark_snapshot_bytes_for_pos(eng->dspark, pos);
        constexpr size_t kShrinkThresh = (16ULL << 20);
        try {
            if (snap->h_dspark_state.capacity() > kShrinkThresh &&
                need_bytes < (snap->h_dspark_state.capacity() / 2u)) {
                std::vector<uint8_t>().swap(snap->h_dspark_state);
            }
            snap->h_dspark_state.resize(need_bytes);
        } catch (...) {
            snap->h_dspark_state.clear();
            return false;
        }
        if (!inkling2::dspark_save_slot_snapshot_pos(
                eng->dspark, sess, pos, snap->h_dspark_state.data(), eng->stream)) {
            snap->h_dspark_state.clear();
            return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        snap->dspark_kv_len = pos;
        snap->has_dspark    = true;
    } else if (!snap->h_dspark_state.empty()) {
        std::vector<uint8_t>().swap(snap->h_dspark_state);
    }
    return true;
}

bool inkling2_engine_restore_snapshot(Inkling2Engine* eng, uint32_t sess,
                                      const Inkling2StateSnapshot* snap, uint32_t restored_pos) {
    if (!eng || sess >= eng->opts.max_batch) return false;
    eng->h_session_pos[sess] = restored_pos;
    if (sess == 0u) eng->reset_slot0_adaptive_state();
    eng->reset_slot_suffix_state(sess);
    eng->reset_slot_draft_vocab(sess);
    if (restored_pos > 0u) {
        /* Preserve exact prompt-latch state from in-RAM snapshots; conservatively latch
         * when restoring from disk checkpoints or unknown snapshots whose prefix wasn't observed. */
        if (!snap || !snap->has_draft_vocab_state || snap->draft_vocab_latched) {
            eng->latch_slot_draft_vocab_prompt(sess);
        }
    }
    eng->clear_presence_slot_gpu(sess);
    if (!snap) {
        if (eng->dspark) {
            if (restored_pos == 0u) {
                inkling2::dspark_reset_slot(eng->dspark, sess, eng->stream);
                eng->dspark_slot_pos[sess]   = 0u;
                eng->dspark_slot_valid[sess] = true;
            } else {
                eng->dspark_slot_valid[sess] = false;
            }
        }
        return true;
    }
    if (snap->kv_fp8 != eng->opts.kv_fp8) return false;
    const uint32_t valid_rows = std::min(restored_pos, INK2_SWA_WINDOW);
    const size_t swa_heads    = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV;
    const size_t swa_scales   = swa_heads * 4u;
    const size_t swa_elems    = swa_heads * INK2_D;
    CUDA_CHECK(cudaMemcpyAsync(eng->d_sconv + (size_t)sess * SCONV_SLOT_FLOATS, snap->d_sconv_state,
                               SCONV_SLOT_FLOATS * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream));
    if (valid_rows > 0u) {
        if (!eng->ensure_swa_slot_mapped(sess, eng->stream)) return false;
        if (valid_rows == INK2_SWA_WINDOW) {
            if (eng->opts.kv_fp8) {
                CUDA_CHECK(cudaMemcpyAsync(eng->d_swa_k_fp8 + (size_t)sess * swa_elems, snap->d_swa_k_fp8,
                                           swa_elems * sizeof(__nv_fp8_e4m3), cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(eng->d_swa_v_fp8 + (size_t)sess * swa_elems, snap->d_swa_v_fp8,
                                           swa_elems * sizeof(__nv_fp8_e4m3), cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(eng->d_swa_k_scale + (size_t)sess * swa_scales, snap->d_swa_k_scale,
                                           swa_scales * sizeof(__half), cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(eng->d_swa_v_scale + (size_t)sess * swa_scales, snap->d_swa_v_scale,
                                           swa_scales * sizeof(__half), cudaMemcpyDeviceToDevice, eng->stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(eng->d_swa_k + (size_t)sess * swa_elems, snap->d_swa_k,
                                           swa_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(eng->d_swa_v + (size_t)sess * swa_elems, snap->d_swa_v,
                                           swa_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, eng->stream));
            }
        } else {
            if (eng->opts.kv_fp8) {
                const size_t kv_pitch = (size_t)INK2_SWA_WINDOW * INK2_KV_DIM * sizeof(__nv_fp8_e4m3);
                const size_t kv_width = (size_t)valid_rows      * INK2_KV_DIM * sizeof(__nv_fp8_e4m3);
                const size_t sc_pitch = (size_t)INK2_SWA_WINDOW * INK2_HKV * 4u * sizeof(__half);
                const size_t sc_width = (size_t)valid_rows      * INK2_HKV * 4u * sizeof(__half);
                CUDA_CHECK(cudaMemcpy2DAsync(eng->d_swa_k_fp8 + (size_t)sess * swa_elems, kv_pitch,
                                             snap->d_swa_k_fp8, kv_pitch,
                                             kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpy2DAsync(eng->d_swa_v_fp8 + (size_t)sess * swa_elems, kv_pitch,
                                             snap->d_swa_v_fp8, kv_pitch,
                                             kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpy2DAsync(eng->d_swa_k_scale + (size_t)sess * swa_scales, sc_pitch,
                                             snap->d_swa_k_scale, sc_pitch,
                                             sc_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpy2DAsync(eng->d_swa_v_scale + (size_t)sess * swa_scales, sc_pitch,
                                             snap->d_swa_v_scale, sc_pitch,
                                             sc_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
            } else {
                const size_t kv_pitch = (size_t)INK2_SWA_WINDOW * INK2_KV_DIM * sizeof(__nv_bfloat16);
                const size_t kv_width = (size_t)valid_rows      * INK2_KV_DIM * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMemcpy2DAsync(eng->d_swa_k + (size_t)sess * swa_elems, kv_pitch,
                                             snap->d_swa_k, kv_pitch,
                                             kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpy2DAsync(eng->d_swa_v + (size_t)sess * swa_elems, kv_pitch,
                                             snap->d_swa_v, kv_pitch,
                                             kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToDevice, eng->stream));
            }
        }
    }
    if (eng->dspark) {
        if (snap->has_dspark && !snap->h_dspark_state.empty() &&
            snap->dspark_kv_len == restored_pos &&
            snap->h_dspark_state.size() == inkling2::dspark_snapshot_bytes_for_pos(eng->dspark, snap->dspark_kv_len)) {
            if (!inkling2::dspark_restore_slot_snapshot_pos(
                    eng->dspark, sess, snap->dspark_kv_len,
                    snap->h_dspark_state.data(), (int32_t)restored_pos, eng->stream)) {
                eng->dspark_slot_valid[sess] = false;
                return false;
            }
            eng->dspark_slot_valid[sess] = true;
            eng->dspark_slot_pos[sess]   = restored_pos;
        } else if (restored_pos == 0u) {
            inkling2::dspark_reset_slot(eng->dspark, sess, eng->stream);
            eng->dspark_slot_valid[sess] = true;
            eng->dspark_slot_pos[sess]   = 0u;
        } else {
            eng->dspark_slot_valid[sess] = false;
        }
    }
    return true;
}

uint64_t inkling2_engine_snapshot_fingerprint(const Inkling2Engine* eng) {
    if (!eng || !eng->opts.paged_kv) return 0ull;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_mix_bytes(h, "INK2SKV1", 8u);
    h = fnv1a_mix_u64(h, 2ull); /* version = 2 (dynamic pos-sized DSpark snapshot) */
    h = fnv1a_mix_u64(h, eng->weight_identity_hash);
    h = fnv1a_mix_u64(h, (uint64_t)eng->opts.dense_mode);
    h = fnv1a_mix_u64(h, eng->opts.kv_fp8 ? 32ull : 0ull); /* FP8 group-32 vs BF16 */
    const bool has_ds = (eng->dspark != nullptr);
    h = fnv1a_mix_u64(h, has_ds ? 1ull : 0ull);
    h = fnv1a_mix_u64(h, has_ds ? (uint64_t)eng->opts.dspark_quant : 0ull);
    h = fnv1a_mix_u64(h, (has_ds && inkling2::dspark_is_kv_fp8(eng->dspark)) ? 32ull : 0ull);
    h = fnv1a_mix_u64(h, (uint64_t)INK2_SWA_WINDOW);
    h = fnv1a_mix_u64(h, (uint64_t)INK2_KV_PAGE_TOKENS);
    h = fnv1a_mix_u64(h, (uint64_t)INK2_N_FULL_LOGICAL);
    h = fnv1a_mix_u64(h, (uint64_t)INK2_N_SWA_LOGICAL);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return (h == 0ull) ? 1ull : h;
}

static bool validate_unique_pages(const int32_t* pages, uint32_t num_pages, uint32_t kv_pool_pages) {
    if (!pages || num_pages == 0u) return false;
    std::vector<int32_t> sorted(pages, pages + num_pages);
    for (int32_t p : sorted) {
        if (p < 0 || (uint32_t)p >= kv_pool_pages) return false;
    }
    std::sort(sorted.begin(), sorted.end());
    return std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
}

bool inkling2_engine_serialize_checkpoint(Inkling2Engine* eng,
                                          const Inkling2StateSnapshot* snap,
                                          const int32_t* pages,
                                          uint32_t num_pages,
                                          uint32_t token_len,
                                          std::vector<uint8_t>& out_payload) {
    out_payload.clear();
    if (!eng || !eng->opts.paged_kv || !snap || snap->kv_fp8 != eng->opts.kv_fp8) return false;
    if (token_len == 0u || token_len >= eng->opts.max_ctx || snap->saved_pos != token_len) return false;
    const uint32_t expected_pages = (token_len + INK2_KV_PAGE_TOKENS - 1u) / INK2_KV_PAGE_TOKENS;
    if (num_pages != expected_pages) return false;
    if (!validate_unique_pages(pages, num_pages, eng->kv_pool_pages)) return false;

    const bool kv_fp8 = eng->opts.kv_fp8;
    const size_t expected_dspark_b = eng->dspark
        ? inkling2::dspark_snapshot_bytes_for_pos(eng->dspark, token_len) : 0u;
    const bool has_dspark = (snap->has_dspark && eng->dspark != nullptr &&
                             snap->dspark_kv_len == token_len &&
                             snap->h_dspark_state.size() == expected_dspark_b &&
                             expected_dspark_b > 0u);

    const size_t sconv_bytes  = (size_t)SCONV_SLOT_FLOATS * sizeof(float);
    const size_t swa_heads    = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV;
    const size_t swa_scales   = swa_heads * 4u;
    const size_t swa_elems    = swa_heads * INK2_D;
    const size_t swa_kv_b     = kv_fp8 ? (swa_elems * sizeof(__nv_fp8_e4m3)) : (swa_elems * sizeof(__nv_bfloat16));
    const size_t swa_sc_b     = kv_fp8 ? (swa_scales * sizeof(__half)) : 0u;
    const size_t swa_total_b  = 2u * swa_kv_b + 2u * swa_sc_b;
    const size_t dspark_b     = has_dspark ? snap->h_dspark_state.size() : 0u;

    const size_t pg_heads     = (size_t)INK2_N_FULL_LOGICAL * INK2_KV_PAGE_TOKENS * INK2_HKV;
    const size_t pg_scales    = pg_heads * 4u;
    const size_t pg_elems     = pg_heads * INK2_D;
    const size_t pg_kv_b      = kv_fp8 ? (pg_elems * sizeof(__nv_fp8_e4m3)) : (pg_elems * sizeof(__nv_bfloat16));
    const size_t pg_sc_b      = kv_fp8 ? (pg_scales * sizeof(__half)) : 0u;
    const size_t one_page_b   = 2u * pg_kv_b + 2u * pg_sc_b;
    const size_t pages_total  = (size_t)num_pages * one_page_b;

    const size_t total_bytes  = sizeof(Ink2DiskPayloadHeader) + sconv_bytes + swa_total_b + dspark_b + pages_total;
    try {
        /* Zero-fill entire payload first for deterministic CRC32 and initcheck cleanliness! */
        out_payload.assign(total_bytes, 0u);
    } catch (...) {
        return false;
    }

    Ink2DiskPayloadHeader hdr{};
    std::memcpy(hdr.magic, "INK2SKV1", 8u);
    hdr.version     = 2u;
    hdr.token_len   = token_len;
    hdr.fingerprint = inkling2_engine_snapshot_fingerprint(eng);
    hdr.num_pages   = num_pages;
    hdr.has_dspark  = has_dspark ? 1u : 0u;
    hdr.kv_fp8      = kv_fp8 ? 1u : 0u;
    hdr.reserved    = 0u;

    uint8_t* dst = out_payload.data();
    size_t off = 0u;
    std::memcpy(dst + off, &hdr, sizeof(hdr));
    off += sizeof(hdr);

    /* 1. ShortConvolution recurrent state (3,833,856 B) */
    CUDA_CHECK(cudaMemcpyAsync(dst + off, snap->d_sconv_state, sconv_bytes, cudaMemcpyDeviceToHost, eng->stream));
    off += sconv_bytes;

    /* 2. Sliding-Window KV (40 layers; copy ONLY initialized [0, min(token_len, 1024)) rows per layer!) */
    const uint32_t valid_swa = std::min(token_len, INK2_SWA_WINDOW);
    if (valid_swa == INK2_SWA_WINDOW) {
        if (kv_fp8) {
            CUDA_CHECK(cudaMemcpyAsync(dst + off, snap->d_swa_k_fp8, swa_kv_b, cudaMemcpyDeviceToHost, eng->stream)); off += swa_kv_b;
            CUDA_CHECK(cudaMemcpyAsync(dst + off, snap->d_swa_v_fp8, swa_kv_b, cudaMemcpyDeviceToHost, eng->stream)); off += swa_kv_b;
            CUDA_CHECK(cudaMemcpyAsync(dst + off, snap->d_swa_k_scale, swa_sc_b, cudaMemcpyDeviceToHost, eng->stream)); off += swa_sc_b;
            CUDA_CHECK(cudaMemcpyAsync(dst + off, snap->d_swa_v_scale, swa_sc_b, cudaMemcpyDeviceToHost, eng->stream)); off += swa_sc_b;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(dst + off, snap->d_swa_k, swa_kv_b, cudaMemcpyDeviceToHost, eng->stream)); off += swa_kv_b;
            CUDA_CHECK(cudaMemcpyAsync(dst + off, snap->d_swa_v, swa_kv_b, cudaMemcpyDeviceToHost, eng->stream)); off += swa_kv_b;
        }
    } else {
        if (kv_fp8) {
            const size_t kv_pitch = (size_t)INK2_SWA_WINDOW * INK2_KV_DIM * sizeof(__nv_fp8_e4m3);
            const size_t kv_width = (size_t)valid_swa       * INK2_KV_DIM * sizeof(__nv_fp8_e4m3);
            const size_t sc_pitch = (size_t)INK2_SWA_WINDOW * INK2_HKV * 4u * sizeof(__half);
            const size_t sc_width = (size_t)valid_swa       * INK2_HKV * 4u * sizeof(__half);
            CUDA_CHECK(cudaMemcpy2DAsync(dst + off, kv_pitch, snap->d_swa_k_fp8, kv_pitch, kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += swa_kv_b;
            CUDA_CHECK(cudaMemcpy2DAsync(dst + off, kv_pitch, snap->d_swa_v_fp8, kv_pitch, kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += swa_kv_b;
            CUDA_CHECK(cudaMemcpy2DAsync(dst + off, sc_pitch, snap->d_swa_k_scale, sc_pitch, sc_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += swa_sc_b;
            CUDA_CHECK(cudaMemcpy2DAsync(dst + off, sc_pitch, snap->d_swa_v_scale, sc_pitch, sc_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += swa_sc_b;
        } else {
            const size_t kv_pitch = (size_t)INK2_SWA_WINDOW * INK2_KV_DIM * sizeof(__nv_bfloat16);
            const size_t kv_width = (size_t)valid_swa       * INK2_KV_DIM * sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMemcpy2DAsync(dst + off, kv_pitch, snap->d_swa_k, kv_pitch, kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += swa_kv_b;
            CUDA_CHECK(cudaMemcpy2DAsync(dst + off, kv_pitch, snap->d_swa_v, kv_pitch, kv_width, INK2_N_SWA_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += swa_kv_b;
        }
    }

    /* 3. Optional dynamic pos-sized DSpark slot snapshot (host RAM -> payload) */
    if (has_dspark) {
        std::memcpy(dst + off, snap->h_dspark_state.data(), dspark_b);
        off += dspark_b;
    }

    /* 4. Paged Full-Attention KV (8 full layers; copy ONLY valid_toks rows per layer on partial tail page!) */
    {
        uint32_t max_page = 0u;
        for (uint32_t p = 0u; p < num_pages; ++p) {
            if ((uint32_t)pages[p] > max_page) max_page = (uint32_t)pages[p];
        }
        if (num_pages > 0u && !eng->ensure_full_kv_pages_mapped(max_page + 1u, eng->stream)) return false;
    }
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const size_t phys = (size_t)pages[p];
        const uint32_t valid_toks = std::min(INK2_KV_PAGE_TOKENS, token_len - p * INK2_KV_PAGE_TOKENS);
        if (valid_toks == INK2_KV_PAGE_TOKENS) {
            if (kv_fp8) {
                CUDA_CHECK(cudaMemcpyAsync(dst + off, eng->d_full_k_fp8 + phys * pg_elems, pg_kv_b, cudaMemcpyDeviceToHost, eng->stream)); off += pg_kv_b;
                CUDA_CHECK(cudaMemcpyAsync(dst + off, eng->d_full_v_fp8 + phys * pg_elems, pg_kv_b, cudaMemcpyDeviceToHost, eng->stream)); off += pg_kv_b;
                CUDA_CHECK(cudaMemcpyAsync(dst + off, eng->d_full_k_scale + phys * pg_scales, pg_sc_b, cudaMemcpyDeviceToHost, eng->stream)); off += pg_sc_b;
                CUDA_CHECK(cudaMemcpyAsync(dst + off, eng->d_full_v_scale + phys * pg_scales, pg_sc_b, cudaMemcpyDeviceToHost, eng->stream)); off += pg_sc_b;
            } else {
                CUDA_CHECK(cudaMemcpyAsync(dst + off, eng->d_full_k + phys * pg_elems, pg_kv_b, cudaMemcpyDeviceToHost, eng->stream)); off += pg_kv_b;
                CUDA_CHECK(cudaMemcpyAsync(dst + off, eng->d_full_v + phys * pg_elems, pg_kv_b, cudaMemcpyDeviceToHost, eng->stream)); off += pg_kv_b;
            }
        } else {
            if (kv_fp8) {
                const size_t kv_pitch = (size_t)INK2_KV_PAGE_TOKENS * INK2_KV_DIM * sizeof(__nv_fp8_e4m3);
                const size_t kv_width = (size_t)valid_toks          * INK2_KV_DIM * sizeof(__nv_fp8_e4m3);
                const size_t sc_pitch = (size_t)INK2_KV_PAGE_TOKENS * INK2_HKV * 4u * sizeof(__half);
                const size_t sc_width = (size_t)valid_toks          * INK2_HKV * 4u * sizeof(__half);
                CUDA_CHECK(cudaMemcpy2DAsync(dst + off, kv_pitch, eng->d_full_k_fp8 + phys * pg_elems, kv_pitch, kv_width, INK2_N_FULL_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += pg_kv_b;
                CUDA_CHECK(cudaMemcpy2DAsync(dst + off, kv_pitch, eng->d_full_v_fp8 + phys * pg_elems, kv_pitch, kv_width, INK2_N_FULL_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += pg_kv_b;
                CUDA_CHECK(cudaMemcpy2DAsync(dst + off, sc_pitch, eng->d_full_k_scale + phys * pg_scales, sc_pitch, sc_width, INK2_N_FULL_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += pg_sc_b;
                CUDA_CHECK(cudaMemcpy2DAsync(dst + off, sc_pitch, eng->d_full_v_scale + phys * pg_scales, sc_pitch, sc_width, INK2_N_FULL_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += pg_sc_b;
            } else {
                const size_t kv_pitch = (size_t)INK2_KV_PAGE_TOKENS * INK2_KV_DIM * sizeof(__nv_bfloat16);
                const size_t kv_width = (size_t)valid_toks          * INK2_KV_DIM * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMemcpy2DAsync(dst + off, kv_pitch, eng->d_full_k + phys * pg_elems, kv_pitch, kv_width, INK2_N_FULL_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += pg_kv_b;
                CUDA_CHECK(cudaMemcpy2DAsync(dst + off, kv_pitch, eng->d_full_v + phys * pg_elems, kv_pitch, kv_width, INK2_N_FULL_LOGICAL, cudaMemcpyDeviceToHost, eng->stream)); off += pg_kv_b;
            }
        }
    }

    if (off != total_bytes) return false;
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    return true;
}

bool inkling2_engine_deserialize_checkpoint(Inkling2Engine* eng,
                                            const uint8_t* payload,
                                            size_t payload_bytes,
                                            Inkling2StateSnapshot* dst_snap,
                                            const int32_t* dst_pages,
                                            uint32_t num_pages,
                                            uint32_t expected_token_len) {
    if (!eng || !eng->opts.paged_kv || !payload || !dst_snap || !dst_pages) return false;
    if (expected_token_len == 0u || expected_token_len >= eng->opts.max_ctx) return false;
    if (payload_bytes < sizeof(Ink2DiskPayloadHeader)) return false;

    Ink2DiskPayloadHeader hdr{};
    std::memcpy(&hdr, payload, sizeof(hdr));
    if (std::memcmp(hdr.magic, "INK2SKV1", 8u) != 0) return false;
    if (hdr.version != 2u || hdr.reserved != 0u) return false;
    if (hdr.fingerprint != inkling2_engine_snapshot_fingerprint(eng)) return false;
    if (hdr.kv_fp8 != (eng->opts.kv_fp8 ? 1u : 0u) || dst_snap->kv_fp8 != eng->opts.kv_fp8) return false;
    if (hdr.has_dspark > 1u) return false;
    if (hdr.has_dspark == 1u && !eng->dspark) {
        return false;
    }
    if (hdr.token_len == 0u || hdr.token_len >= eng->opts.max_ctx || hdr.token_len != expected_token_len) {
        return false;
    }
    const uint32_t exp_pages = (expected_token_len + INK2_KV_PAGE_TOKENS - 1u) / INK2_KV_PAGE_TOKENS;
    if (hdr.num_pages != exp_pages || num_pages != exp_pages) return false;
    if (!validate_unique_pages(dst_pages, num_pages, eng->kv_pool_pages)) return false;

    const bool kv_fp8 = eng->opts.kv_fp8;
    const size_t sconv_bytes  = (size_t)SCONV_SLOT_FLOATS * sizeof(float);
    const size_t swa_heads    = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV;
    const size_t swa_scales   = swa_heads * 4u;
    const size_t swa_elems    = swa_heads * INK2_D;
    const size_t swa_kv_b     = kv_fp8 ? (swa_elems * sizeof(__nv_fp8_e4m3)) : (swa_elems * sizeof(__nv_bfloat16));
    const size_t swa_sc_b     = kv_fp8 ? (swa_scales * sizeof(__half)) : 0u;
    const size_t swa_total_b  = 2u * swa_kv_b + 2u * swa_sc_b;
    const size_t dspark_b     = (hdr.has_dspark == 1u)
        ? inkling2::dspark_snapshot_bytes_for_pos(eng->dspark, hdr.token_len) : 0u;

    const size_t pg_heads     = (size_t)INK2_N_FULL_LOGICAL * INK2_KV_PAGE_TOKENS * INK2_HKV;
    const size_t pg_scales    = pg_heads * 4u;
    const size_t pg_elems     = pg_heads * INK2_D;
    const size_t pg_kv_b      = kv_fp8 ? (pg_elems * sizeof(__nv_fp8_e4m3)) : (pg_elems * sizeof(__nv_bfloat16));
    const size_t pg_sc_b      = kv_fp8 ? (pg_scales * sizeof(__half)) : 0u;
    const size_t one_page_b   = 2u * pg_kv_b + 2u * pg_sc_b;
    const uint64_t expected_total = (uint64_t)sizeof(Ink2DiskPayloadHeader) + (uint64_t)sconv_bytes +
                                    (uint64_t)swa_total_b + (uint64_t)dspark_b +
                                    (uint64_t)num_pages * (uint64_t)one_page_b;
    if ((uint64_t)payload_bytes != expected_total) return false;

    /* All validations passed — upload host payload (zero-padded on unwritten spans) to device */
    const uint8_t* src = payload + sizeof(Ink2DiskPayloadHeader);

    CUDA_CHECK(cudaMemcpyAsync(dst_snap->d_sconv_state, src, sconv_bytes, cudaMemcpyHostToDevice, eng->stream));
    src += sconv_bytes;

    if (kv_fp8) {
        CUDA_CHECK(cudaMemcpyAsync(dst_snap->d_swa_k_fp8, src, swa_kv_b, cudaMemcpyHostToDevice, eng->stream)); src += swa_kv_b;
        CUDA_CHECK(cudaMemcpyAsync(dst_snap->d_swa_v_fp8, src, swa_kv_b, cudaMemcpyHostToDevice, eng->stream)); src += swa_kv_b;
        CUDA_CHECK(cudaMemcpyAsync(dst_snap->d_swa_k_scale, src, swa_sc_b, cudaMemcpyHostToDevice, eng->stream)); src += swa_sc_b;
        CUDA_CHECK(cudaMemcpyAsync(dst_snap->d_swa_v_scale, src, swa_sc_b, cudaMemcpyHostToDevice, eng->stream)); src += swa_sc_b;
    } else {
        CUDA_CHECK(cudaMemcpyAsync(dst_snap->d_swa_k, src, swa_kv_b, cudaMemcpyHostToDevice, eng->stream)); src += swa_kv_b;
        CUDA_CHECK(cudaMemcpyAsync(dst_snap->d_swa_v, src, swa_kv_b, cudaMemcpyHostToDevice, eng->stream)); src += swa_kv_b;
    }

    if (hdr.has_dspark == 1u) {
        constexpr size_t kShrinkThresh = (16ULL << 20);
        try {
            if (dst_snap->h_dspark_state.capacity() > kShrinkThresh &&
                dspark_b < (dst_snap->h_dspark_state.capacity() / 2u)) {
                std::vector<uint8_t>().swap(dst_snap->h_dspark_state);
            }
            dst_snap->h_dspark_state.resize(dspark_b);
        } catch (...) {
            dst_snap->h_dspark_state.clear();
            dst_snap->dspark_kv_len = 0u;
            dst_snap->has_dspark = false;
            return false;
        }
        std::memcpy(dst_snap->h_dspark_state.data(), src, dspark_b);
        src += dspark_b;
        dst_snap->dspark_kv_len = hdr.token_len;
        dst_snap->has_dspark = true;
    } else {
        std::vector<uint8_t>().swap(dst_snap->h_dspark_state);
        dst_snap->dspark_kv_len = 0u;
        dst_snap->has_dspark = false;
    }

    /* Upload full zero-padded pages H2D so COW copy_kv_page never sees uninitialized tail slots! */
    {
        uint32_t max_page = 0u;
        for (uint32_t p = 0u; p < num_pages; ++p) {
            if ((uint32_t)dst_pages[p] > max_page) max_page = (uint32_t)dst_pages[p];
        }
        if (num_pages > 0u && !eng->ensure_full_kv_pages_mapped(max_page + 1u, eng->stream)) return false;
    }
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const size_t phys = (size_t)dst_pages[p];
        if (kv_fp8) {
            CUDA_CHECK(cudaMemcpyAsync(eng->d_full_k_fp8 + phys * pg_elems, src, pg_kv_b, cudaMemcpyHostToDevice, eng->stream)); src += pg_kv_b;
            CUDA_CHECK(cudaMemcpyAsync(eng->d_full_v_fp8 + phys * pg_elems, src, pg_kv_b, cudaMemcpyHostToDevice, eng->stream)); src += pg_kv_b;
            CUDA_CHECK(cudaMemcpyAsync(eng->d_full_k_scale + phys * pg_scales, src, pg_sc_b, cudaMemcpyHostToDevice, eng->stream)); src += pg_sc_b;
            CUDA_CHECK(cudaMemcpyAsync(eng->d_full_v_scale + phys * pg_scales, src, pg_sc_b, cudaMemcpyHostToDevice, eng->stream)); src += pg_sc_b;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(eng->d_full_k + phys * pg_elems, src, pg_kv_b, cudaMemcpyHostToDevice, eng->stream)); src += pg_kv_b;
            CUDA_CHECK(cudaMemcpyAsync(eng->d_full_v + phys * pg_elems, src, pg_kv_b, cudaMemcpyHostToDevice, eng->stream)); src += pg_kv_b;
        }
    }

    dst_snap->saved_pos             = expected_token_len;
    dst_snap->has_draft_vocab_state = false;
    dst_snap->draft_vocab_latched   = true;
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    return true;
}

bool inkling2_engine_prefill_chunk(Inkling2Engine* eng,
                                   uint32_t sess,
                                   const int32_t* tokens,
                                   uint32_t T,
                                   bool compute_next_token,
                                   const Inkling2SamplingParams* sampling,
                                   int32_t* next_token_out) {
    return inkling2_engine_prefill_chunk_ex(
        eng, sess, tokens, T, compute_next_token, sampling, next_token_out, true);
}

bool inkling2_engine_prefill_chunk_ex(Inkling2Engine* eng,
                                      uint32_t sess,
                                      const int32_t* tokens,
                                      uint32_t T,
                                      bool compute_next_token,
                                      const Inkling2SamplingParams* sampling,
                                      int32_t* next_token_out,
                                      bool init_spec) {
    return inkling2_engine_prefill_chunk_multimodal(
        eng, sess, tokens, T, nullptr, 0u, 0u, compute_next_token, sampling, next_token_out, init_spec);
}

bool inkling2_engine_prefill_chunk_multimodal(Inkling2Engine* eng,
                                              uint32_t sess,
                                              const int32_t* tokens,
                                              uint32_t T,
                                              const sparkles::ImageSpanPayload* images,
                                              uint32_t num_images,
                                              uint32_t prompt_tok_offset,
                                              bool compute_next_token,
                                              const Inkling2SamplingParams* sampling,
                                              int32_t* next_token_out,
                                              bool init_spec) {
    if (!eng || sess >= eng->opts.max_batch || T == 0u || !tokens) return false;
    eng->observe_slot_draft_vocab_prompt(sess, tokens, T);
    uint32_t offset = 0u;
    const uint32_t chunk_cap = std::min(eng->opts.prefill_chunk, eng->max_M);
    while (offset < T) {
        const uint32_t chunk = std::min(T - offset, chunk_cap);
        const uint32_t start_pos = eng->h_session_pos[sess];
        if (start_pos + chunk > eng->opts.max_ctx) return false;
        if (!eng->ensure_session_kv_mapped(sess, start_pos + chunk, eng->stream)) return false;

        std::vector<uint32_t> h_pos(chunk);
        std::vector<uint32_t> h_slots(chunk, sess);
        for (uint32_t i = 0u; i < chunk; ++i) h_pos[i] = start_pos + i;

        CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_in, tokens + offset, chunk * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_in, h_pos.data(), chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_in, h_slots.data(), chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

        const bool do_taps = (eng->dspark != nullptr && init_spec &&
                              eng->dspark_slot_valid[sess] && start_pos == eng->dspark_slot_pos[sess]);
        const bool steer_prefill = eng->sync_slot_steering_async(1u, &sess, /*for_prefill=*/true);
        if (!eng->forward_trunk(chunk, /*is_prefill=*/true, sess, start_pos, eng->d_slot_in, eng->d_pos_in,
                                false, /*verify_B=*/0u, /*record_taps=*/do_taps, /*pack_taps=*/false,
                                0u, 0u, 0u, 0u, steer_prefill,
                                images, num_images, prompt_tok_offset + offset)) {
            return false;
        }
        eng->h_session_pos[sess] = start_pos + chunk;
        if (do_taps) {
            const __nv_bfloat16* taps4[4] = {
                eng->d_dspark_taps[0], eng->d_dspark_taps[1],
                eng->d_dspark_taps[2], eng->d_dspark_taps[3]
            };
            if (!inkling2::dspark_commit_context_tokens_slot(
                    eng->dspark, sess, taps4, chunk, (int32_t)start_pos, eng->stream)) {
                return false;
            }
            eng->dspark_slot_pos[sess] = start_pos + chunk;
        } else if (eng->dspark) {
            eng->dspark_slot_valid[sess] = false;
        }
        offset += chunk;

        if (offset == T && compute_next_token && next_token_out) {
            const bool fast_greedy = Inkling2Engine::is_strict_fast_greedy(sampling);
            const __nv_bfloat16* last_h = eng->d_h_next + (size_t)(chunk - 1u) * INK2_H;
            if (fast_greedy) {
                if (sampling && sampling->presence_reset) {
                    eng->clear_presence_slot_gpu(sess);
                }
                if (!eng->unembed_argmax_tok(last_h, eng->d_tok_out, 1u)) return false;
                launch_presence_mark_tokens(eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                            eng->d_all_slot_ids + sess, eng->d_tok_out, nullptr,
                                            1u, 1u, INK2_VOCAB_UNPADDED, eng->stream);
            } else {
                if (!eng->gemm_unembed_f32(last_h, eng->d_logits, 1u)) return false;
                eng->h_sample_params_pin[0] = eng->make_gpu_sampling_param(sess, sampling, 1ull);
                CUDA_CHECK(cudaMemcpyAsync(eng->d_sample_params, eng->h_sample_params_pin,
                                           sizeof(Ink2GpuSamplingParam), cudaMemcpyHostToDevice, eng->stream));
                launch_sample_logits_gpu(eng->d_logits, eng->d_sample_params,
                                         eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                         eng->d_tok_out, 1u, INK2_VOCAB_UNPADDED,
                                         /*apply_softcap=*/true, /*mark_presence=*/true, eng->stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(next_token_out, eng->d_tok_out, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            eng->observe_slot_draft_vocab_output(sess, next_token_out, 1u);
        } else if (offset < T && chunk >= 1024u) {
            /* Break multi-second unbroken GPU-queue bursts between large prefill chunks (<0.1 ms/chunk). */
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        }
    }
    return true;
}

/* Exact FP32 target-token log-softmax kernel (1 block/row, 256 threads, zero local/stack spill).
 * Handles unaligned odd rows safely since INK2_VOCAB_UNPADDED = 200058 is not a multiple of 4. */
__global__ void __launch_bounds__(256) k_ink2_rows_target_logprob_fp32(
    const float* __restrict__ logits,
    const int32_t* __restrict__ targets,
    float* __restrict__ out_lp,
    uint32_t rows,
    uint32_t vocab)
{
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const int32_t tgt = targets[r];
    if (tgt < 0 || (uint32_t)tgt >= vocab) {
        if (threadIdx.x == 0u) out_lp[r] = __int_as_float(0x7fc00000);
        return;
    }

    const float* row = logits + (size_t)r * (size_t)vocab;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    float local_max = -INFINITY;
    const uint32_t v4 = vocab >> 2;
    const bool aligned4 = (((uintptr_t)row & 15u) == 0u);
    if (aligned4) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (uint32_t i = tid; i < v4; i += 256u) {
            const float4 v = row4[i];
            local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
        for (uint32_t i = (v4 << 2) + tid; i < vocab; i += 256u) {
            local_max = fmaxf(local_max, row[i]);
        }
    } else {
        for (uint32_t i = tid; i < vocab; i += 256u) {
            local_max = fmaxf(local_max, row[i]);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }

    __shared__ float smem_max[8];
    __shared__ float smem_sum[8];
    if (lane == 0u) smem_max[warp] = local_max;
    __syncthreads();

    if (warp == 0u) {
        float wmax = (lane < 8u) ? smem_max[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
        }
        if (lane == 0u) smem_max[0] = wmax;
    }
    __syncthreads();
    const float row_max = smem_max[0];

    float local_sum = 0.0f;
    if (aligned4) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (uint32_t i = tid; i < v4; i += 256u) {
            const float4 v = row4[i];
            local_sum += expf(v.x - row_max) + expf(v.y - row_max) +
                         expf(v.z - row_max) + expf(v.w - row_max);
        }
        for (uint32_t i = (v4 << 2) + tid; i < vocab; i += 256u) {
            local_sum += expf(row[i] - row_max);
        }
    } else {
        for (uint32_t i = tid; i < vocab; i += 256u) {
            local_sum += expf(row[i] - row_max);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }

    if (lane == 0u) smem_sum[warp] = local_sum;
    __syncthreads();

    if (warp == 0u) {
        float wsum = (lane < 8u) ? smem_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
        }
        if (lane == 0u) {
            const float tgt_logit = row[(uint32_t)tgt];
            out_lp[r] = (tgt_logit - row_max) - logf(wsum);
        }
    }
}

bool inkling2_engine_prefill_chunk_logprobs(Inkling2Engine* eng,
                                            uint32_t sess,
                                            const int32_t* tokens,
                                            uint32_t T,
                                            const int32_t* target_next_tokens,
                                            float* out_logprobs,
                                            bool compute_next_token,
                                            const Inkling2SamplingParams* sampling,
                                            int32_t* next_token_out,
                                            float* out_next_token_logprob) {
    if (!eng || sess >= eng->opts.max_batch || T == 0u || !tokens) return false;
    eng->observe_slot_draft_vocab_prompt(sess, tokens, T);
    uint32_t offset = 0u;
    const uint32_t chunk_cap  = std::min(eng->opts.prefill_chunk, eng->max_M);
    const uint32_t logits_cap = std::max(1u, eng->max_logits_M);
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    while (offset < T) {
        const uint32_t chunk = std::min(T - offset, chunk_cap);
        const bool is_last_chunk = (offset + chunk == T);
        const uint32_t start_pos = eng->h_session_pos[sess];
        if (start_pos + chunk > eng->opts.max_ctx) return false;
        if (!eng->ensure_session_kv_mapped(sess, start_pos + chunk, eng->stream)) return false;

        std::vector<uint32_t> h_pos(chunk);
        std::vector<uint32_t> h_slots(chunk, sess);
        for (uint32_t i = 0u; i < chunk; ++i) h_pos[i] = start_pos + i;

        CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_in, tokens + offset, chunk * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_in, h_pos.data(), chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_in, h_slots.data(), chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

        const bool steer_prefill = eng->sync_slot_steering_async(1u, &sess, /*for_prefill=*/true);
        if (!eng->forward_trunk(chunk, /*is_prefill=*/true, sess, start_pos, eng->d_slot_in, eng->d_pos_in,
                                false, /*verify_B=*/0u, /*record_taps=*/false, /*pack_taps=*/false,
                                0u, 0u, 0u, 0u, steer_prefill, nullptr, 0u, 0u)) {
            return false;
        }
        eng->h_session_pos[sess] = start_pos + chunk;
        if (eng->dspark) eng->dspark_slot_valid[sess] = false;

        for (uint32_t r0 = 0u; r0 < chunk; r0 += logits_cap) {
            const uint32_t mb = std::min(logits_cap, chunk - r0);
            const bool is_last_tile = is_last_chunk && (r0 + mb == chunk);
            bool any_target = false;
            if (target_next_tokens && out_logprobs) {
                for (uint32_t j = 0u; j < mb; ++j) {
                    if (target_next_tokens[offset + r0 + j] >= 0) {
                        any_target = true;
                        break;
                    }
                }
            }

            if (!any_target) {
                if (out_logprobs) {
                    for (uint32_t j = 0u; j < mb; ++j) out_logprobs[offset + r0 + j] = qnan;
                }
                if (is_last_tile && compute_next_token) {
                    const __nv_bfloat16* last_h = eng->d_h_next + (size_t)(chunk - 1u) * INK2_H;
                    if (!eng->gemm_unembed_f32(last_h, eng->d_logits, 1u)) return false;
                    launch_logit_softcap(eng->d_logits, 1u, INK2_VOCAB_UNPADDED, eng->stream);
                    eng->h_sample_params_pin[0] = eng->make_gpu_sampling_param(sess, sampling, 1ull);
                    CUDA_CHECK(cudaMemcpyAsync(eng->d_sample_params, eng->h_sample_params_pin,
                                               sizeof(Ink2GpuSamplingParam), cudaMemcpyHostToDevice, eng->stream));
                    launch_sample_logits_gpu(eng->d_logits, eng->d_sample_params,
                                             eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                             eng->d_tok_out, 1u, INK2_VOCAB_UNPADDED,
                                             /*apply_softcap=*/false, /*mark_presence=*/true, eng->stream);
                    int32_t tok = 0;
                    float next_lp = qnan;
                    if (out_next_token_logprob) {
                        k_ink2_rows_target_logprob_fp32<<<1u, 256u, 0, eng->stream>>>(
                            eng->d_logits, eng->d_tok_out, eng->d_argmax_v, 1u, INK2_VOCAB_UNPADDED);
                        CUDA_CHECK(cudaMemcpyAsync(&next_lp, eng->d_argmax_v, sizeof(float),
                                                   cudaMemcpyDeviceToHost, eng->stream));
                    }
                    CUDA_CHECK(cudaMemcpyAsync(&tok, eng->d_tok_out, sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, eng->stream));
                    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
                    if (next_token_out) *next_token_out = tok;
                    if (out_next_token_logprob) *out_next_token_logprob = next_lp;
                    eng->observe_slot_draft_vocab_output(sess, &tok, 1u);
                }
                continue;
            }

            if (!eng->gemm_unembed_f32(eng->d_h_next + (size_t)r0 * INK2_H, eng->d_logits, mb)) return false;
            launch_logit_softcap(eng->d_logits, mb, INK2_VOCAB_UNPADDED, eng->stream);
            CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_in, target_next_tokens + offset + r0,
                                       (size_t)mb * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
            k_ink2_rows_target_logprob_fp32<<<mb, 256u, 0, eng->stream>>>(
                eng->d_logits, eng->d_tok_in, eng->d_argmax_v, mb, INK2_VOCAB_UNPADDED);
            CUDA_CHECK(cudaMemcpyAsync(out_logprobs + offset + r0, eng->d_argmax_v,
                                       (size_t)mb * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));

            if (is_last_tile && compute_next_token) {
                const float* d_last_row = eng->d_logits + (size_t)(mb - 1u) * INK2_VOCAB_UNPADDED;
                eng->h_sample_params_pin[0] = eng->make_gpu_sampling_param(sess, sampling, 1ull);
                CUDA_CHECK(cudaMemcpyAsync(eng->d_sample_params, eng->h_sample_params_pin,
                                           sizeof(Ink2GpuSamplingParam), cudaMemcpyHostToDevice, eng->stream));
                launch_sample_logits_gpu(d_last_row, eng->d_sample_params,
                                         eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                         eng->d_tok_out, 1u, INK2_VOCAB_UNPADDED,
                                         /*apply_softcap=*/false, /*mark_presence=*/true, eng->stream);
                int32_t tok = 0;
                float next_lp = qnan;
                if (out_next_token_logprob) {
                    k_ink2_rows_target_logprob_fp32<<<1u, 256u, 0, eng->stream>>>(
                        d_last_row, eng->d_tok_out, eng->d_argmax_v, 1u, INK2_VOCAB_UNPADDED);
                    CUDA_CHECK(cudaMemcpyAsync(&next_lp, eng->d_argmax_v, sizeof(float),
                                               cudaMemcpyDeviceToHost, eng->stream));
                }
                CUDA_CHECK(cudaMemcpyAsync(&tok, eng->d_tok_out, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, eng->stream));
                CUDA_CHECK(cudaStreamSynchronize(eng->stream));
                if (next_token_out) *next_token_out = tok;
                if (out_next_token_logprob) *out_next_token_logprob = next_lp;
                eng->observe_slot_draft_vocab_output(sess, &tok, 1u);
            }
        }
        offset += chunk;
    }
    return true;
}

bool inkling2_engine_prefill_ragged(Inkling2Engine* eng,
                                    uint32_t n_items,
                                    const Inkling2RaggedChunkItem* items,
                                    int32_t* next_tokens_out) {
    if (!eng) return false;
    if (n_items == 0u) return true;
    if (!items) return false;

    if (n_items == 1u) {
        int32_t tok = 0;
        if (!inkling2_engine_prefill_chunk_ex(
                eng, items[0].sess, items[0].tokens, items[0].tok_len,
                items[0].compute_next_token, &items[0].sampling,
                items[0].compute_next_token ? &tok : nullptr,
                items[0].init_spec)) {
            return false;
        }
        if (next_tokens_out) next_tokens_out[0] = tok;
        return true;
    }

    /* Validate all items and check fused-wave preconditions */
    uint64_t seen_mask = 0ull;
    uint32_t total_M = 0u;
    bool can_fuse = (n_items <= eng->opts.max_batch);
    for (uint32_t i = 0u; i < n_items; ++i) {
        const uint32_t s = items[i].sess;
        if (s >= eng->opts.max_batch || !items[i].tokens || items[i].tok_len == 0u) return false;
        if (eng->h_session_pos[s] + items[i].tok_len > eng->opts.max_ctx) return false;
        if (can_fuse) {
            const uint64_t bit = 1ull << s;
            if (seen_mask & bit) {
                can_fuse = false;
            } else {
                seen_mask |= bit;
                if (items[i].tok_len > eng->max_M - total_M) {
                    can_fuse = false;
                } else {
                    total_M += items[i].tok_len;
                }
            }
        }
    }

    if (!can_fuse) {
        for (uint32_t i = 0u; i < n_items; ++i) {
            int32_t tok = 0;
            if (!inkling2_engine_prefill_chunk_ex(
                    eng, items[i].sess, items[i].tokens, items[i].tok_len,
                    items[i].compute_next_token, &items[i].sampling,
                    items[i].compute_next_token ? &tok : nullptr,
                    items[i].init_spec)) {
                return false;
            }
            if (next_tokens_out) next_tokens_out[i] = tok;
        }
        return true;
    }

    std::vector<uint32_t> h_seg_slot(n_items);
    std::vector<uint32_t> h_seg_start_m(n_items);
    std::vector<uint32_t> h_seg_len(n_items);
    std::vector<uint32_t> h_seg_start_pos(n_items);
    std::vector<uint8_t>  do_taps(n_items, 0u);
    std::vector<int32_t>  h_tok(total_M);
    std::vector<uint32_t> h_slot(total_M);
    std::vector<uint32_t> h_pos(total_M);
    std::vector<uint32_t> h_tok_seg(total_M);
    std::vector<uint32_t> h_tok_local(total_M);

    uint32_t cur_m = 0u;
    uint32_t max_seg_len = 0u;
    bool any_do_taps = false;
    for (uint32_t i = 0u; i < n_items; ++i) {
        const uint32_t s   = items[i].sess;
        const uint32_t len = items[i].tok_len;
        const uint32_t sp0 = eng->h_session_pos[s];
        if (!eng->ensure_session_kv_mapped(s, sp0 + len, eng->stream)) return false;
        eng->observe_slot_draft_vocab_prompt(s, items[i].tokens, len);
        h_seg_slot[i]      = s;
        h_seg_start_m[i]   = cur_m;
        h_seg_len[i]       = len;
        h_seg_start_pos[i] = sp0;
        if (len > max_seg_len) max_seg_len = len;
        if (eng->dspark != nullptr && items[i].init_spec &&
            eng->dspark_slot_valid[s] && sp0 == eng->dspark_slot_pos[s]) {
            do_taps[i]  = 1u;
            any_do_taps = true;
        }
        for (uint32_t k = 0u; k < len; ++k) {
            const uint32_t m = cur_m + k;
            h_tok[m]       = items[i].tokens[k];
            h_slot[m]      = s;
            h_pos[m]       = sp0 + k;
            h_tok_seg[m]   = i;
            h_tok_local[m] = k;
        }
        cur_m += len;
    }

    CUDA_CHECK(cudaMemcpyAsync(eng->d_seg_slot,      h_seg_slot.data(),      n_items * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_seg_start_m,   h_seg_start_m.data(),   n_items * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_seg_len,       h_seg_len.data(),       n_items * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_seg_start_pos, h_seg_start_pos.data(), n_items * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_in,        h_tok.data(),           total_M * sizeof(int32_t),  cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_in,       h_slot.data(),          total_M * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_in,        h_pos.data(),           total_M * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_seg,       h_tok_seg.data(),       total_M * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_local_idx, h_tok_local.data(),     total_M * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

    const bool steer_prefill = eng->sync_slot_steering_async(n_items, h_seg_slot.data(), /*for_prefill=*/true);
    if (!eng->forward_trunk(total_M, /*is_prefill=*/true, 0u, 0u, eng->d_slot_in, eng->d_pos_in,
                            /*dump_debug=*/false, /*verify_B=*/0u,
                            /*record_taps=*/any_do_taps, /*pack_taps=*/false,
                            /*ragged_n_seg=*/n_items, /*ragged_max_seg_len=*/max_seg_len,
                            0u, 0u, steer_prefill)) {
        return false;
    }

    /* Per-segment DSpark tap commit */
    for (uint32_t i = 0u; i < n_items; ++i) {
        const uint32_t s = h_seg_slot[i];
        if (do_taps[i]) {
            const size_t tok_off = (size_t)h_seg_start_m[i] * INK2_H;
            const __nv_bfloat16* taps4[4] = {
                eng->d_dspark_taps[0] + tok_off,
                eng->d_dspark_taps[1] + tok_off,
                eng->d_dspark_taps[2] + tok_off,
                eng->d_dspark_taps[3] + tok_off
            };
            if (!inkling2::dspark_commit_context_tokens_slot(
                    eng->dspark, s, taps4, h_seg_len[i], (int32_t)h_seg_start_pos[i], eng->stream)) {
                return false;
            }
            eng->dspark_slot_pos[s] = h_seg_start_pos[i] + h_seg_len[i];
        } else if (eng->dspark) {
            eng->dspark_slot_valid[s] = false;
        }
    }

    /* Single compact unembed + zero-D2H GPU sampling for all segments requesting compute_next_token */
    std::vector<uint32_t> out_indices;
    out_indices.reserve(n_items);
    bool all_fast_greedy = true;
    for (uint32_t i = 0u; i < n_items; ++i) {
        if (next_tokens_out) next_tokens_out[i] = 0;
        if (items[i].compute_next_token && next_tokens_out) {
            out_indices.push_back(i);
            if (!Inkling2Engine::is_strict_fast_greedy(&items[i].sampling)) {
                all_fast_greedy = false;
            }
        }
    }

    const uint32_t n_out = (uint32_t)out_indices.size();
    if (n_out > 0u) {
        for (uint32_t k = 0u; k < n_out; ++k) {
            const uint32_t idx = out_indices[k];
            const uint32_t last_m = h_seg_start_m[idx] + h_seg_len[idx] - 1u;
            CUDA_CHECK(cudaMemcpyAsync(
                eng->d_ragged_out_h + (size_t)k * INK2_H,
                eng->d_h_next + (size_t)last_m * INK2_H,
                INK2_H * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, eng->stream));
        }
        if (all_fast_greedy) {
            bool any_reset = false;
            for (uint32_t k = 0u; k < n_out; ++k) {
                const uint32_t idx = out_indices[k];
                eng->h_presence_slot_pin[k] = items[idx].sess;
                eng->h_presence_flag_pin[k] = items[idx].sampling.presence_reset ? 1u : 0u;
                if (items[idx].sampling.presence_reset) any_reset = true;
            }
            CUDA_CHECK(cudaMemcpyAsync(eng->d_presence_slot_ids, eng->h_presence_slot_pin,
                                       n_out * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
            if (any_reset) {
                CUDA_CHECK(cudaMemcpyAsync(eng->d_presence_reset_flags, eng->h_presence_flag_pin,
                                           n_out * sizeof(uint8_t), cudaMemcpyHostToDevice, eng->stream));
                launch_presence_clear_slots(eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                            eng->d_presence_slot_ids, eng->d_presence_reset_flags,
                                            n_out, eng->stream);
            }
            if (!eng->unembed_argmax_tok(eng->d_ragged_out_h, eng->d_tok_out, n_out)) return false;
            launch_presence_mark_tokens(eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                        eng->d_presence_slot_ids, eng->d_tok_out, nullptr,
                                        1u, n_out, INK2_VOCAB_UNPADDED, eng->stream);
        } else {
            if (!eng->gemm_unembed_f32(eng->d_ragged_out_h, eng->d_logits, n_out)) return false;
            for (uint32_t k = 0u; k < n_out; ++k) {
                const uint32_t idx = out_indices[k];
                eng->h_sample_params_pin[k] = eng->make_gpu_sampling_param(items[idx].sess, &items[idx].sampling, 1ull);
            }
            CUDA_CHECK(cudaMemcpyAsync(eng->d_sample_params, eng->h_sample_params_pin,
                                       n_out * sizeof(Ink2GpuSamplingParam), cudaMemcpyHostToDevice, eng->stream));
            launch_sample_logits_gpu(eng->d_logits, eng->d_sample_params,
                                     eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                     eng->d_tok_out, n_out, INK2_VOCAB_UNPADDED,
                                     /*apply_softcap=*/true, /*mark_presence=*/true, eng->stream);
        }
        std::vector<int32_t> h_out_toks(n_out, 0);
        CUDA_CHECK(cudaMemcpyAsync(h_out_toks.data(), eng->d_tok_out,
                                   n_out * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        for (uint32_t k = 0u; k < n_out; ++k) {
            const uint32_t idx = out_indices[k];
            next_tokens_out[idx] = h_out_toks[k];
            eng->observe_slot_draft_vocab_output(items[idx].sess, &h_out_toks[k], 1u);
        }
    }

    for (uint32_t i = 0u; i < n_items; ++i) {
        eng->h_session_pos[h_seg_slot[i]] = h_seg_start_pos[i] + h_seg_len[i];
    }
    if (n_out == 0u && total_M >= 1024u) {
        /* Drain each large intermediate prefill chunk cleanly so multi-chunk prefills never stack
         * multi-second unbroken GPU-queue bursts (<0.1 ms/chunk). */
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    }
    return true;
}

bool inkling2_engine_decode_slots(Inkling2Engine* eng,
                                  uint32_t B,
                                  const uint32_t* slot_ids,
                                  const int32_t* input_tokens,
                                  const Inkling2SamplingParams* sampling_params,
                                  int32_t* next_tokens_out) {
    if (!eng || B == 0u || B > eng->opts.max_batch || !slot_ids || !input_tokens || !next_tokens_out) return false;
    std::vector<uint32_t> h_pos(B);
    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch) return false;
        h_pos[b] = eng->h_session_pos[s];
        if (h_pos[b] >= eng->opts.max_ctx) return false;
        if (!eng->ensure_session_kv_mapped(s, h_pos[b] + 1u, eng->stream)) return false;
    }

    CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_in,  input_tokens, B * sizeof(int32_t),  cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_in, slot_ids,     B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_in,  h_pos.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

    bool all_fast_greedy = true;
    if (sampling_params) {
        for (uint32_t b = 0u; b < B; ++b) {
            if (!Inkling2Engine::is_strict_fast_greedy(&sampling_params[b])) {
                all_fast_greedy = false;
            }
        }
    }

    const bool steered_active = eng->sync_slot_steering_async(B, slot_ids, /*for_prefill=*/false);
    if (!eng->run_decode_batch_exec(B, all_fast_greedy, steered_active)) return false;

    if (all_fast_greedy) {
        eng->clear_presence_batch_resets_gpu(B, slot_ids, sampling_params);
        launch_presence_mark_tokens(eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                    eng->d_slot_in, eng->d_tok_out, nullptr,
                                    1u, B, INK2_VOCAB_UNPADDED, eng->stream);
    } else {
        for (uint32_t b = 0u; b < B; ++b) {
            const Inkling2SamplingParams* sp = sampling_params ? &sampling_params[b] : nullptr;
            eng->h_sample_params_pin[b] = eng->make_gpu_sampling_param(slot_ids[b], sp, 1ull);
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_sample_params, eng->h_sample_params_pin,
                                   B * sizeof(Ink2GpuSamplingParam), cudaMemcpyHostToDevice, eng->stream));
        launch_sample_logits_gpu(eng->d_logits, eng->d_sample_params,
                                 eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                 eng->d_tok_out, B, INK2_VOCAB_UNPADDED,
                                 /*apply_softcap=*/true, /*mark_presence=*/true, eng->stream);
    }
    CUDA_CHECK(cudaMemcpyAsync(next_tokens_out, eng->d_tok_out, B * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    /* Advance session positions, record SuffixIndex, and invalidate DSpark state ONLY after decode completes cleanly */
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        eng->h_session_pos[s] = h_pos[b] + 1u;
        if (eng->dspark) eng->dspark_slot_valid[s] = false;
        eng->observe_slot_suffix_cur(s, h_pos[b], input_tokens[b]);
        eng->observe_slot_suffix_emitted(s, h_pos[b], &next_tokens_out[b], 1u);
        eng->observe_slot_draft_vocab_output(s, &next_tokens_out[b], 1u);
        if (s == 0u) eng->slot0_consec_full7 = 0u;
    }
    return true;
}

bool inkling2_engine_eval_logits(Inkling2Engine* eng,
                                 const int32_t* tokens,
                                 uint32_t T,
                                 const uint32_t* eval_positions,
                                 uint32_t num_eval,
                                 float* out_logits_host,
                                 int32_t* out_next_token,
                                 bool dump_layer_debug) {
    if (!eng || T == 0u || !tokens) return false;
    inkling2_engine_reset_session(eng, 0u);

    uint32_t offset = 0u;
    const uint32_t chunk_cap = std::min(eng->opts.prefill_chunk, eng->max_M);
    while (offset < T) {
        const uint32_t chunk = std::min(T - offset, chunk_cap);
        if (!eng->ensure_session_kv_mapped(0u, offset + chunk, eng->stream)) return false;
        std::vector<uint32_t> h_pos(chunk);
        std::vector<uint32_t> h_slots(chunk, 0u);
        for (uint32_t i = 0u; i < chunk; ++i) h_pos[i] = offset + i;

        CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_in, tokens + offset, chunk * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_in, h_pos.data(), chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_in, h_slots.data(), chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

        const bool do_taps = (eng->dspark != nullptr && eng->dspark_slot_valid[0] && offset == eng->dspark_slot_pos[0]);
        if (!eng->forward_trunk(chunk, /*is_prefill=*/true, 0u, offset, eng->d_slot_in, eng->d_pos_in,
                                dump_layer_debug && (offset + chunk == T), /*verify_B=*/0u,
                                /*record_taps=*/do_taps, /*pack_taps=*/false)) {
            return false;
        }
        eng->h_session_pos[0] = offset + chunk;
        if (do_taps) {
            const __nv_bfloat16* taps4[4] = {
                eng->d_dspark_taps[0], eng->d_dspark_taps[1],
                eng->d_dspark_taps[2], eng->d_dspark_taps[3]
            };
            if (!inkling2::dspark_commit_context_tokens_slot(eng->dspark, 0u, taps4, chunk, (int32_t)offset, eng->stream)) {
                return false;
            }
            eng->dspark_slot_pos[0] = offset + chunk;
        }

        /* Compute logits for any eval_positions falling inside [offset, offset + chunk) */
        for (uint32_t ei = 0u; ei < num_eval; ++ei) {
            uint32_t ep = eval_positions[ei];
            if (ep >= offset && ep < offset + chunk) {
                const __nv_bfloat16* hp = eng->d_h_next + (size_t)(ep - offset) * INK2_H;
                if (!eng->gemm_unembed_f32(hp, eng->d_logits, 1u)) return false;
                launch_logit_softcap(eng->d_logits, 1u, INK2_VOCAB_UNPADDED, eng->stream);
                CUDA_CHECK(cudaMemcpyAsync(out_logits_host + (size_t)ei * INK2_VOCAB_UNPADDED,
                                           eng->d_logits, INK2_VOCAB_UNPADDED * sizeof(float),
                                           cudaMemcpyDeviceToHost, eng->stream));
                CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            }
        }

        if (offset + chunk == T && out_next_token) {
            const __nv_bfloat16* hp = eng->d_h_next + (size_t)(chunk - 1u) * INK2_H;
            if (!eng->gemm_unembed_f32(hp, eng->d_logits, 1u)) return false;
            launch_logit_softcap(eng->d_logits, 1u, INK2_VOCAB_UNPADDED, eng->stream);
            launch_argmax_f32(eng->d_logits, eng->d_argmax_v, eng->d_argmax_i,
                              eng->d_tok_out, 1u, INK2_VOCAB_UNPADDED, eng->stream);
            CUDA_CHECK(cudaMemcpyAsync(out_next_token, eng->d_tok_out, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        }

        offset += chunk;
    }
    return true;
}

bool inkling2_engine_spec_step_slot0(Inkling2Engine* eng,
                                     int32_t cur_tok,
                                     uint32_t max_emit,
                                     int32_t* out_tokens_16,
                                     uint32_t* out_count,
                                     uint64_t* out_drafted,
                                     uint64_t* out_accepted,
                                     const Inkling2SamplingParams* sampling,
                                     double* out_draft_ms,
                                     double* out_verify_ms,
                                     bool allow_block_spec,
                                     bool ignore_eos) {
    if (!eng || !out_tokens_16 || !out_count || max_emit == 0u) return false;
    if (out_drafted)   *out_drafted   = 0ull;
    if (out_accepted)  *out_accepted  = 0ull;
    if (out_draft_ms)  *out_draft_ms  = 0.0;
    if (out_verify_ms) *out_verify_ms = 0.0;

    const uint32_t pos0 = eng->h_session_pos[0];
    if (pos0 >= eng->opts.max_ctx) return false;
    if (!eng->ensure_session_kv_mapped(0u, std::min(eng->opts.max_ctx, pos0 + (uint32_t)SCONV_K16_CAP), eng->stream)) {
        return false;
    }

    /* Ensure slot-0 SuffixIndex contains cur_tok at pos0 before lookup */
    eng->observe_slot_suffix_cur(0u, pos0, cur_tok);

    const uint32_t slot0              = 0u;
    const uint32_t slot0_ignore_mask  = ignore_eos ? 1u : 0u;
    const int32_t  pos0_i32           = (int32_t)pos0;
    const bool is_greedy        = (!sampling || sampling->temperature <= 0.0f || sampling->top_k == 1u);
    const bool fast_greedy      = Inkling2Engine::is_strict_fast_greedy(sampling);
    const bool want_timing      = (out_draft_ms != nullptr || out_verify_ms != nullptr);
    const bool slot0_steered    = eng->sync_slot_steering_async(1u, &slot0, /*for_prefill=*/false);
    const bool dspark_sync_active = (eng->dspark != nullptr &&
                                     eng->dspark_slot_valid[0] &&
                                     eng->dspark_slot_pos[0] == pos0);
    const bool dspark_ok        = (dspark_sync_active && allow_block_spec);

    /* Priority 1 — Zero-VRAM SuffixIndex (K_ver = 16 or K_ver = 8 when cand_count <= 7),
     * chained with zero-sync on-device greedy acceptance + commit! */
    if (!slot0_steered && eng->opts.use_suffix && fast_greedy && max_emit >= 8u && pos0 + 16u <= eng->opts.max_ctx) {
        const sparkles::SuffixMatch sm = eng->slot_suffix_idx[0].lookup(15);
        const int min_suf_ml  = dspark_ok ? 5 : 3;
        const int min_suf_cnt = dspark_ok ? 8 : 4;
        if (sm.count >= min_suf_cnt && sm.match_len >= min_suf_ml) {
            const uint32_t max_cand = std::min(15u, std::min(max_emit - 1u, eng->opts.max_ctx - pos0 - 1u));
            const uint32_t cand_count = std::min((uint32_t)sm.count, max_cand);
            if (cand_count >= (uint32_t)min_suf_cnt) {
                const uint32_t limit = std::min(cand_count + 1u, std::min(max_emit, eng->opts.max_ctx - pos0));
                if (sampling && sampling->presence_reset) {
                    eng->clear_presence_slot_gpu(0u);
                }
                if (cand_count <= 7u && eng->d_sconv_verify_in != nullptr) {
                    int32_t h_stage8[8];
                    h_stage8[0] = cur_tok;
                    for (uint32_t i = 0u; i < cand_count; ++i) h_stage8[i + 1u] = sm.tokens[i];
                    for (uint32_t i = cand_count + 1u; i < 8u; ++i) h_stage8[i] = cur_tok;

                    CUDA_CHECK(cudaMemcpyAsync(eng->d_k16_draft_toks,  h_stage8, 8u * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
                    CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_base_pos, &pos0,    sizeof(uint32_t),     cudaMemcpyHostToDevice, eng->stream));
                    CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_slots,    &slot0,   sizeof(uint32_t),     cudaMemcpyHostToDevice, eng->stream));
                    CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_max_emit, &limit,   sizeof(uint32_t),     cudaMemcpyHostToDevice, eng->stream));

                    if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t1, eng->stream));
                    launch_prep_verify_slot0_k(eng->d_k16_draft_toks, eng->d_verify_base_pos,
                                               eng->d_tok_in, eng->d_pos_in, eng->d_slot_in, 8u, eng->stream);
                    if (!eng->run_verify_wave(1u, 8u, /*all_greedy=*/true)) return false;
                    if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t2, eng->stream));

                    /* Zero-sync GPU greedy accept -> presence mark -> sconv commit -> SWA commit -> DSpark commit! */
                    launch_spec_accept_greedy_k(eng->d_k16_draft_toks, 8u, eng->d_tok_out, eng->d_verify_max_emit,
                                                eng->d_slot0_greedy_out->out_tokens, 16u,
                                                eng->d_slot0_greedy_out->accept_len, eng->d_slot0_greedy_out->total_da,
                                                1u, 8u, eng->stream, INK2_EOS_ID, slot0_ignore_mask);
                    launch_presence_mark_tokens(eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                                eng->d_all_slot_ids, eng->d_slot0_greedy_out->out_tokens,
                                                eng->d_slot0_greedy_out->accept_len, 16u, 1u, INK2_VOCAB_UNPADDED, eng->stream);
                    launch_sconv_commit_prefix_batch_k(eng->d_sconv, SCONV_SLOT_FLOATS, eng->d_sconv_verify_in,
                                                       eng->max_verify_rows, eng->d_verify_slots,
                                                       eng->d_slot0_greedy_out->accept_len, 1u, 8u, eng->stream);
                    if (eng->opts.kv_fp8) {
                        launch_swa_verify_commit_batch_k_fp8_g32(eng->d_swa_verify_k, eng->d_swa_verify_v,
                                                                 eng->max_verify_rows, eng->d_swa_k_fp8, eng->d_swa_v_fp8,
                                                                 eng->d_swa_k_scale, eng->d_swa_v_scale,
                                                                 eng->d_verify_slots, eng->d_verify_base_pos,
                                                                 eng->d_slot0_greedy_out->accept_len, 1u, 8u, eng->stream);
                    } else {
                        launch_swa_verify_commit_batch_k(eng->d_swa_verify_k, eng->d_swa_verify_v, eng->max_verify_rows,
                                                         eng->d_swa_k, eng->d_swa_v,
                                                         eng->d_verify_slots, eng->d_verify_base_pos,
                                                         eng->d_slot0_greedy_out->accept_len, 1u, 8u, eng->stream);
                    }
                    if (dspark_sync_active) {
                        if (!inkling2::dspark_commit_context_batch_k_device(
                                eng->dspark, 1u, 8u, eng->d_verify_slots, eng->d_verify_taps_packed,
                                eng->d_slot0_greedy_out->accept_len, (const int32_t*)eng->d_verify_base_pos, eng->stream)) {
                            return false;
                        }
                    }

                    CUDA_CHECK(cudaMemcpyAsync(eng->h_slot0_greedy_out_pin, eng->d_slot0_greedy_out,
                                               sizeof(Slot0GreedyOut), cudaMemcpyDeviceToHost, eng->stream));
                    CUDA_CHECK(cudaStreamSynchronize(eng->stream));

                    const uint32_t acc = eng->h_slot0_greedy_out_pin->accept_len[0];
                    const uint64_t n_checked_drafts  = (uint64_t)eng->h_slot0_greedy_out_pin->total_da[0];
                    const uint64_t n_accepted_drafts = (uint64_t)eng->h_slot0_greedy_out_pin->total_da[1];
                    for (uint32_t i = 0u; i < acc; ++i) out_tokens_16[i] = eng->h_slot0_greedy_out_pin->out_tokens[i];
                    if (want_timing) {
                        float v_ms = 0.0f;
                        cudaEventElapsedTime(&v_ms, eng->ev_spec_t1, eng->ev_spec_t2);
                        if (out_draft_ms)  *out_draft_ms  = 0.0;
                        if (out_verify_ms) *out_verify_ms = (double)v_ms;
                    }
                    if (dspark_sync_active) eng->dspark_slot_pos[0] = pos0 + acc;
                    eng->h_session_pos[0] = pos0 + acc;
                    eng->slot0_consec_full7 = (n_accepted_drafts >= 7ull) ? (eng->slot0_consec_full7 + 1u) : 0u;
                    eng->observe_slot_suffix_emitted(0u, pos0, out_tokens_16, acc);
                    eng->observe_slot_draft_vocab_output(0u, out_tokens_16, acc);
                    eng->slot0_suffix_cycles += 1ull;
                    *out_count = acc;
                    if (out_drafted)  *out_drafted  = n_checked_drafts;
                    if (out_accepted) *out_accepted = n_accepted_drafts;
                    return true;
                } else {
                    int32_t h_stage16[16];
                    h_stage16[0] = cur_tok;
                    for (uint32_t i = 0u; i < cand_count; ++i) h_stage16[i + 1u] = sm.tokens[i];
                    for (uint32_t i = cand_count + 1u; i < 16u; ++i) h_stage16[i] = cur_tok;

                    CUDA_CHECK(cudaMemcpyAsync(eng->d_k16_draft_toks, h_stage16, 16u * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
                    CUDA_CHECK(cudaMemcpyAsync(eng->d_k16_base_pos,   &pos0,     sizeof(uint32_t),      cudaMemcpyHostToDevice, eng->stream));
                    CUDA_CHECK(cudaMemcpyAsync(eng->d_k16_max_emit,   &limit,    sizeof(uint32_t),      cudaMemcpyHostToDevice, eng->stream));
                    if (dspark_sync_active) {
                        CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_slots, &slot0, sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
                    }

                    if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t1, eng->stream));
                    launch_prep_verify_slot0_k(eng->d_k16_draft_toks, eng->d_k16_base_pos,
                                               eng->d_tok_in, eng->d_pos_in, eng->d_slot_in, 16u, eng->stream);
                    if (!eng->run_verify_slot0_k16()) return false;
                    if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t2, eng->stream));

                    launch_spec_accept_greedy_k(eng->d_k16_draft_toks, 16u, eng->d_tok_out, eng->d_k16_max_emit,
                                                eng->d_slot0_greedy_out->out_tokens, 16u,
                                                eng->d_slot0_greedy_out->accept_len, eng->d_slot0_greedy_out->total_da,
                                                1u, 16u, eng->stream, INK2_EOS_ID, slot0_ignore_mask);
                    launch_presence_mark_tokens(eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                                eng->d_all_slot_ids, eng->d_slot0_greedy_out->out_tokens,
                                                eng->d_slot0_greedy_out->accept_len, 16u, 1u, INK2_VOCAB_UNPADDED, eng->stream);
                    launch_sconv_commit_prefix_slot0_k(eng->d_sconv, eng->d_k16_sconv_in, SCONV_K16_CAP,
                                                       eng->d_slot0_greedy_out->accept_len, eng->stream);
                    if (eng->opts.kv_fp8) {
                        launch_swa_verify_commit_slot0_k_fp8_g32(eng->d_k16_swa_k, eng->d_k16_swa_v, SCONV_K16_CAP,
                                                                 eng->d_swa_k_fp8, eng->d_swa_v_fp8,
                                                                 eng->d_swa_k_scale, eng->d_swa_v_scale,
                                                                 eng->d_k16_base_pos, eng->d_slot0_greedy_out->accept_len, eng->stream);
                    } else {
                        launch_swa_verify_commit_slot0_k(eng->d_k16_swa_k, eng->d_k16_swa_v, SCONV_K16_CAP,
                                                         eng->d_swa_k, eng->d_swa_v,
                                                         eng->d_k16_base_pos, eng->d_slot0_greedy_out->accept_len, eng->stream);
                    }
                    if (dspark_sync_active) {
                        if (!inkling2::dspark_commit_context_batch_k_device(
                                eng->dspark, 1u, 16u, eng->d_verify_slots, eng->d_k16_taps_packed,
                                eng->d_slot0_greedy_out->accept_len, (const int32_t*)eng->d_k16_base_pos, eng->stream)) {
                            return false;
                        }
                    }

                    CUDA_CHECK(cudaMemcpyAsync(eng->h_slot0_greedy_out_pin, eng->d_slot0_greedy_out,
                                               sizeof(Slot0GreedyOut), cudaMemcpyDeviceToHost, eng->stream));
                    CUDA_CHECK(cudaStreamSynchronize(eng->stream));

                    const uint32_t acc = eng->h_slot0_greedy_out_pin->accept_len[0];
                    const uint64_t n_checked_drafts  = (uint64_t)eng->h_slot0_greedy_out_pin->total_da[0];
                    const uint64_t n_accepted_drafts = (uint64_t)eng->h_slot0_greedy_out_pin->total_da[1];
                    for (uint32_t i = 0u; i < acc; ++i) out_tokens_16[i] = eng->h_slot0_greedy_out_pin->out_tokens[i];
                    if (want_timing) {
                        float v_ms = 0.0f;
                        cudaEventElapsedTime(&v_ms, eng->ev_spec_t1, eng->ev_spec_t2);
                        if (out_draft_ms)  *out_draft_ms  = 0.0;
                        if (out_verify_ms) *out_verify_ms = (double)v_ms;
                    }
                    if (dspark_sync_active) eng->dspark_slot_pos[0] = pos0 + acc;
                    eng->h_session_pos[0] = pos0 + acc;
                    eng->slot0_consec_full7 = (n_accepted_drafts >= 7ull) ? (eng->slot0_consec_full7 + 1u) : 0u;
                    eng->observe_slot_suffix_emitted(0u, pos0, out_tokens_16, acc);
                    eng->observe_slot_draft_vocab_output(0u, out_tokens_16, acc);
                    eng->slot0_suffix_cycles += 1ull;
                    *out_count = acc;
                    if (out_drafted)  *out_drafted  = n_checked_drafts;
                    if (out_accepted) *out_accepted = n_accepted_drafts;
                    return true;
                }
            }
        }
    }

    /* Priority 2 — Adaptive Chained-16 DSpark (K_ver = 16) on sustained full-7 bursts */
    if (!slot0_steered && fast_greedy && dspark_ok && pos0 + 16u <= eng->opts.max_ctx &&
        max_emit >= 16u && eng->slot0_consec_full7 >= 2u) {
        const uint32_t limit = std::min(16u, std::min(max_emit, eng->opts.max_ctx - pos0));
        if (sampling && sampling->presence_reset) {
            eng->clear_presence_slot_gpu(0u);
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_k16_base_pos, &pos0,  sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_k16_max_emit, &limit, sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_slots, &slot0, sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

        if (!eng->sync_dspark_vocab_limit(1u, &slot0)) return false;
        if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t0, eng->stream));
        if (!inkling2::dspark_draft_block_chained16(eng->dspark, cur_tok, pos0_i32, eng->stream)) {
            return false;
        }
        if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t1, eng->stream));

        const int32_t* d_chained16 = inkling2::dspark_chained16_out_dev(eng->dspark);
        launch_prep_verify_slot0_k(d_chained16, eng->d_k16_base_pos,
                                   eng->d_tok_in, eng->d_pos_in, eng->d_slot_in, 16u, eng->stream);
        if (!eng->run_verify_slot0_k16()) return false;
        if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t2, eng->stream));

        /* Zero-sync GPU greedy accept -> presence mark -> sconv commit -> SWA commit -> DSpark commit! */
        launch_spec_accept_greedy_k(d_chained16, 16u, eng->d_tok_out, eng->d_k16_max_emit,
                                    eng->d_slot0_greedy_out->out_tokens, 16u,
                                    eng->d_slot0_greedy_out->accept_len, eng->d_slot0_greedy_out->total_da,
                                    1u, 16u, eng->stream, INK2_EOS_ID, slot0_ignore_mask);
        launch_presence_mark_tokens(eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                    eng->d_all_slot_ids, eng->d_slot0_greedy_out->out_tokens,
                                    eng->d_slot0_greedy_out->accept_len, 16u, 1u, INK2_VOCAB_UNPADDED, eng->stream);
        launch_sconv_commit_prefix_slot0_k(eng->d_sconv, eng->d_k16_sconv_in, SCONV_K16_CAP,
                                           eng->d_slot0_greedy_out->accept_len, eng->stream);
        if (eng->opts.kv_fp8) {
            launch_swa_verify_commit_slot0_k_fp8_g32(eng->d_k16_swa_k, eng->d_k16_swa_v, SCONV_K16_CAP,
                                                     eng->d_swa_k_fp8, eng->d_swa_v_fp8,
                                                     eng->d_swa_k_scale, eng->d_swa_v_scale,
                                                     eng->d_k16_base_pos, eng->d_slot0_greedy_out->accept_len, eng->stream);
        } else {
            launch_swa_verify_commit_slot0_k(eng->d_k16_swa_k, eng->d_k16_swa_v, SCONV_K16_CAP,
                                             eng->d_swa_k, eng->d_swa_v,
                                             eng->d_k16_base_pos, eng->d_slot0_greedy_out->accept_len, eng->stream);
        }
        if (!inkling2::dspark_commit_context_batch_k_device(
                eng->dspark, 1u, 16u, eng->d_verify_slots, eng->d_k16_taps_packed,
                eng->d_slot0_greedy_out->accept_len, (const int32_t*)eng->d_k16_base_pos, eng->stream)) {
            return false;
        }

        CUDA_CHECK(cudaMemcpyAsync(eng->h_slot0_greedy_out_pin, eng->d_slot0_greedy_out,
                                   sizeof(Slot0GreedyOut), cudaMemcpyDeviceToHost, eng->stream));
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));

        const uint32_t acc = eng->h_slot0_greedy_out_pin->accept_len[0];
        const uint64_t n_checked_drafts  = (uint64_t)eng->h_slot0_greedy_out_pin->total_da[0];
        const uint64_t n_accepted_drafts = (uint64_t)eng->h_slot0_greedy_out_pin->total_da[1];
        for (uint32_t i = 0u; i < acc; ++i) out_tokens_16[i] = eng->h_slot0_greedy_out_pin->out_tokens[i];
        if (want_timing) {
            float d_ms = 0.0f, v_ms = 0.0f;
            cudaEventElapsedTime(&d_ms, eng->ev_spec_t0, eng->ev_spec_t1);
            cudaEventElapsedTime(&v_ms, eng->ev_spec_t1, eng->ev_spec_t2);
            if (out_draft_ms)  *out_draft_ms  = (double)d_ms;
            if (out_verify_ms) *out_verify_ms = (double)v_ms;
        }
        eng->h_session_pos[0]   = pos0 + acc;
        eng->dspark_slot_pos[0] = pos0 + acc;
        eng->slot0_consec_full7 = (n_accepted_drafts >= 7ull) ? (eng->slot0_consec_full7 + 1u) : 0u;
        eng->observe_slot_suffix_emitted(0u, pos0, out_tokens_16, acc);
        eng->observe_slot_draft_vocab_output(0u, out_tokens_16, acc);
        eng->slot0_chained16_cycles += 1ull;
        *out_count = acc;
        if (out_drafted)  *out_drafted  = n_checked_drafts;
        if (out_accepted) *out_accepted = n_accepted_drafts;
        return true;
    }

    /* Priority 4 — Safe tap-maintaining single-token fallback (also guarantees steered requests
     * NEVER cross tool_safe / think_safe pause delimiters inside a multi-token wave!) */
    const uint32_t rem_ctx_slot0 = (pos0 < eng->opts.max_ctx) ? (eng->opts.max_ctx - pos0) : 0u;
    const uint32_t K_ver_adapt   = (!slot0_steered && dspark_ok && rem_ctx_slot0 >= 2u && max_emit > 1u)
                                   ? eng->slot0_choose_k_ver(fast_greedy, max_emit, rem_ctx_slot0)
                                   : 1u;
    if (slot0_steered || !dspark_ok || K_ver_adapt < 2u || pos0 + K_ver_adapt > eng->opts.max_ctx || max_emit == 1u) {
        if (dspark_sync_active) {
            CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_in,  &cur_tok, sizeof(int32_t),  cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_in, &slot0,   sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_in,  &pos0,    sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
            if (!eng->run_decode_taps_batch_exec(1u, fast_greedy, slot0_steered)) return false;
            if (!inkling2::dspark_commit_context_tokens_packed_slot(
                    eng->dspark, 0u, eng->d_verify_taps_packed, 1u, pos0_i32, eng->stream)) {
                return false;
            }
            if (fast_greedy) {
                if (sampling && sampling->presence_reset) {
                    eng->clear_presence_slot_gpu(0u);
                }
                launch_presence_mark_tokens(eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                            eng->d_all_slot_ids, eng->d_tok_out, nullptr,
                                            1u, 1u, INK2_VOCAB_UNPADDED, eng->stream);
            } else {
                eng->h_sample_params_pin[0] = eng->make_gpu_sampling_param(0u, sampling, 1ull);
                CUDA_CHECK(cudaMemcpyAsync(eng->d_sample_params, eng->h_sample_params_pin,
                                           sizeof(Ink2GpuSamplingParam), cudaMemcpyHostToDevice, eng->stream));
                launch_sample_logits_gpu(eng->d_logits, eng->d_sample_params,
                                         eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                         eng->d_tok_out, 1u, INK2_VOCAB_UNPADDED,
                                         /*apply_softcap=*/true, /*mark_presence=*/true, eng->stream);
            }
            int32_t next_tok = 0;
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, eng->d_tok_out, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            eng->h_session_pos[0]   = pos0 + 1u;
            eng->dspark_slot_pos[0] = pos0 + 1u;
            eng->slot0_consec_full7 = 0u;
            eng->observe_slot_suffix_emitted(0u, pos0, &next_tok, 1u);
            eng->observe_slot_draft_vocab_output(0u, &next_tok, 1u);
            out_tokens_16[0] = next_tok;
            *out_count = 1u;
            return true;
        }
        int32_t next_tok = 0;
        if (!inkling2_engine_decode_slots(eng, 1u, &slot0, &cur_tok, sampling, &next_tok)) {
            return false;
        }
        out_tokens_16[0] = next_tok;
        *out_count = 1u;
        return true;
    }

    /* Priority 3 — Adaptive K_ver in {2, 3, 4, 6, 8} DSpark Verify (100% Zero-D2H GPU for greedy, penalized, AND stochastic!) */
    const uint32_t K_ver   = K_ver_adapt;
    const uint32_t K_draft = K_ver - 1u;
    const uint32_t limit   = std::min(K_ver, std::min(max_emit, eng->opts.max_ctx - pos0));

    /* Stage B=1 device metadata outside the verify CUDA Graph */
    CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_anchor,   &cur_tok, sizeof(int32_t),  cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_base_pos, &pos0,    sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_slots,    &slot0,   sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_max_emit, &limit,   sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

    /* 1. CUDA-Graphed variable-depth DSpark proposal (K_draft = K_ver - 1 in {1, 2, 3, 5, 7}):
     *    - Greedy (T <= 0 or top_k == 1) or env opt-out: exact zero-overhead greedy graph (d_draft_dists = nullptr).
     *    - Stochastic (T > 0) with Leviathan shaping ON: calibrated per-slot Top-Kd sampled draft + exact Leviathan verify. */
    const bool use_leviathan_dspark = (!is_greedy && inkling2::dspark_leviathan_shape_enabled());
    if (!eng->sync_dspark_vocab_limit(1u, &slot0)) return false;
    if (use_leviathan_dspark) {
        eng->h_sample_params_pin[0] = eng->make_gpu_sampling_param(0u, sampling, 32ull);
        const inkling2::DSparkDraftSampleCfg dcfg =
            eng->make_dspark_sample_cfg(0u, sampling, eng->h_sample_params_pin[0]);
        if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t0, eng->stream));
        if (K_draft == 7u) {
            if (!inkling2::dspark_draft_sampled(eng->dspark, cur_tok, (int32_t)pos0, &dcfg, eng->stream)) return false;
        } else {
            if (!inkling2::dspark_draft_sampled_k(eng->dspark, cur_tok, (int32_t)pos0, K_draft, &dcfg, eng->stream)) return false;
        }
        if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t1, eng->stream));
    } else {
        if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t0, eng->stream));
        if (K_draft == 7u) {
            if (!inkling2::dspark_draft_block(eng->dspark, cur_tok, (int32_t)pos0, eng->stream)) return false;
        } else {
            if (!inkling2::dspark_draft_block_k(eng->dspark, cur_tok, (int32_t)pos0, K_draft, eng->stream)) return false;
        }
        if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t1, eng->stream));
    }

    /* 2. Zero-sync GPU input prep & CUDA-Graphed Transactional M=K_ver Target Causal Verify */
    launch_prep_verify_batch_inputs(eng->d_verify_anchor, inkling2::dspark_draft_out_dev(eng->dspark),
                                    eng->d_verify_base_pos, eng->d_verify_slots,
                                    eng->d_tok_in, eng->d_pos_in, eng->d_slot_in, 1u, eng->stream);

    if (!eng->run_verify_wave(1u, K_ver, fast_greedy)) return false;
    if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t2, eng->stream));

    /* 3. Zero-sync GPU accept (greedy OR mixed stochastic+presence) -> sconv/SWA/DSpark commit -> 1 D2H copy! */
    if (fast_greedy) {
        if (sampling && sampling->presence_reset) {
            eng->clear_presence_slot_gpu(0u);
        }
        launch_spec_accept_greedy_k(eng->d_tok_in, K_ver, eng->d_tok_out, eng->d_verify_max_emit,
                                    eng->d_slot0_greedy_out->out_tokens, 16u,
                                    eng->d_slot0_greedy_out->accept_len, eng->d_slot0_greedy_out->total_da,
                                    1u, K_ver, eng->stream, INK2_EOS_ID, slot0_ignore_mask);
        launch_presence_mark_tokens(eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                    eng->d_all_slot_ids, eng->d_slot0_greedy_out->out_tokens,
                                    eng->d_slot0_greedy_out->accept_len, 16u, 1u, INK2_VOCAB_UNPADDED, eng->stream);
    } else {
        if (!use_leviathan_dspark) {
            eng->h_sample_params_pin[0] = eng->make_gpu_sampling_param(0u, sampling, 32ull);
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_sample_params, eng->h_sample_params_pin,
                                   sizeof(Ink2GpuSamplingParam), cudaMemcpyHostToDevice, eng->stream));
        const Ink2DraftDist* d_dists = use_leviathan_dspark
            ? reinterpret_cast<const Ink2DraftDist*>(inkling2::dspark_draft_dists_dev(eng->dspark))
            : nullptr;
        const uint32_t dist_stride = use_leviathan_dspark ? inkling2::DSPARK_MAX_DRAFT : 0u;
        launch_spec_accept_mixed_gpu(eng->d_logits, eng->d_tok_in, K_ver, eng->d_sample_params,
                                     eng->d_verify_max_emit, eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                     eng->d_slot0_greedy_out->out_tokens, 16u,
                                     eng->d_slot0_greedy_out->accept_len, eng->d_slot0_greedy_out->total_da,
                                     1u, K_ver, INK2_VOCAB_UNPADDED, /*apply_softcap=*/true, eng->stream,
                                     d_dists, dist_stride, INK2_EOS_ID, slot0_ignore_mask);
    }
    launch_sconv_commit_prefix_batch_k(eng->d_sconv, SCONV_SLOT_FLOATS, eng->d_sconv_verify_in,
                                       eng->max_verify_rows, eng->d_verify_slots,
                                       eng->d_slot0_greedy_out->accept_len, 1u, K_ver, eng->stream);
    if (eng->opts.kv_fp8) {
        launch_swa_verify_commit_batch_k_fp8_g32(eng->d_swa_verify_k, eng->d_swa_verify_v, eng->max_verify_rows,
                                                 eng->d_swa_k_fp8, eng->d_swa_v_fp8,
                                                 eng->d_swa_k_scale, eng->d_swa_v_scale,
                                                 eng->d_verify_slots, eng->d_verify_base_pos,
                                                 eng->d_slot0_greedy_out->accept_len, 1u, K_ver, eng->stream);
    } else {
        launch_swa_verify_commit_batch_k(eng->d_swa_verify_k, eng->d_swa_verify_v, eng->max_verify_rows,
                                         eng->d_swa_k, eng->d_swa_v,
                                         eng->d_verify_slots, eng->d_verify_base_pos,
                                         eng->d_slot0_greedy_out->accept_len, 1u, K_ver, eng->stream);
    }
    if (!inkling2::dspark_commit_context_batch_k_device(
            eng->dspark, 1u, K_ver, eng->d_verify_slots, eng->d_verify_taps_packed,
            eng->d_slot0_greedy_out->accept_len, (const int32_t*)eng->d_verify_base_pos, eng->stream)) {
        return false;
    }
    CUDA_CHECK(cudaMemcpyAsync(eng->h_slot0_greedy_out_pin, eng->d_slot0_greedy_out,
                               sizeof(Slot0GreedyOut), cudaMemcpyDeviceToHost, eng->stream));
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    const uint32_t acc               = eng->h_slot0_greedy_out_pin->accept_len[0];
    const uint64_t n_checked_drafts  = (uint64_t)eng->h_slot0_greedy_out_pin->total_da[0];
    const uint64_t n_accepted_drafts = (uint64_t)eng->h_slot0_greedy_out_pin->total_da[1];
    for (uint32_t i = 0u; i < acc; ++i) out_tokens_16[i] = eng->h_slot0_greedy_out_pin->out_tokens[i];
    if (want_timing) {
        float d_ms = 0.0f, v_ms = 0.0f;
        cudaEventElapsedTime(&d_ms, eng->ev_spec_t0, eng->ev_spec_t1);
        cudaEventElapsedTime(&v_ms, eng->ev_spec_t1, eng->ev_spec_t2);
        if (out_draft_ms)  *out_draft_ms  = (double)d_ms;
        if (out_verify_ms) *out_verify_ms = (double)v_ms;
    }

    eng->h_session_pos[0]   = pos0 + acc;
    eng->dspark_slot_pos[0] = pos0 + acc;
    eng->slot0_observe_accept(K_ver, n_accepted_drafts, fast_greedy);
    eng->observe_slot_suffix_emitted(0u, pos0, out_tokens_16, acc);
    eng->observe_slot_draft_vocab_output(0u, out_tokens_16, acc);
    *out_count = acc;
    if (out_drafted)  *out_drafted  = n_checked_drafts;
    if (out_accepted) *out_accepted = n_accepted_drafts;
    return true;
}

bool inkling2_engine_spec_step_batch(Inkling2Engine* eng,
                                     uint32_t B,
                                     const uint32_t* slot_ids,
                                     const int32_t* input_tokens,
                                     const uint32_t* max_emit_per_slot,
                                     bool allow_block_spec,
                                     int32_t* out_tokens_stride8,
                                     uint32_t* out_counts,
                                     uint64_t* out_drafted,
                                     uint64_t* out_accepted,
                                     bool* out_ran_block_verify,
                                     const Inkling2SamplingParams* sampling_params,
                                     const uint8_t* ignore_eos_mask) {
    if (!eng || B == 0u || B > eng->opts.max_batch || B > Inkling2Engine::MAX_VERIFY_SLOTS ||
        !slot_ids || !input_tokens || !out_tokens_stride8 || !out_counts) {
        return false;
    }
    if (out_drafted)          *out_drafted          = 0ull;
    if (out_accepted)         *out_accepted         = 0ull;
    if (out_ran_block_verify) *out_ran_block_verify = false;

    const uint32_t K_ver   = (B <= 16u) ? 8u : 4u;
    const uint32_t K_draft = K_ver - 1u;

    /* Validate slots, reject duplicates, observe anchor into per-slot SuffixIndex */
    uint64_t seen_mask = 0ull;
    bool all_pos_ok        = true;
    bool any_dspark_synced = false;
    bool all_dspark_synced = (eng->dspark != nullptr);
    bool all_greedy        = true;
    bool all_strict_greedy = true;
    uint32_t h_base_pos[Inkling2Engine::MAX_VERIFY_SLOTS]     = {};
    int32_t  h_base_pos_i32[Inkling2Engine::MAX_VERIFY_SLOTS] = {};
    uint8_t  synced[Inkling2Engine::MAX_VERIFY_SLOTS]         = {};

    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch) return false;
        const uint64_t bit = 1ull << s;
        if (seen_mask & bit) return false; /* duplicate slot ID */
        seen_mask |= bit;
        const uint32_t pos = eng->h_session_pos[s];
        if (pos >= eng->opts.max_ctx) return false;
        if (!eng->ensure_session_kv_mapped(s, std::min(eng->opts.max_ctx, pos + K_ver), eng->stream)) {
            return false;
        }
        h_base_pos[b]     = pos;
        h_base_pos_i32[b] = (int32_t)pos;
        if (pos + K_ver > eng->opts.max_ctx) all_pos_ok = false;

        if (eng->dspark && eng->dspark_slot_valid[s] && eng->dspark_slot_pos[s] == pos) {
            synced[b]         = 1u;
            any_dspark_synced = true;
        } else {
            all_dspark_synced = false;
        }

        if (sampling_params) {
            if (!Inkling2Engine::is_strict_fast_greedy(&sampling_params[b])) {
                all_strict_greedy = false;
            }
            if (sampling_params[b].temperature > 0.0f && sampling_params[b].top_k != 1u) {
                all_greedy = false;
            }
        }
        eng->observe_slot_suffix_cur(s, pos, input_tokens[b]);
    }

    const bool any_steered     = eng->sync_slot_steering_async(B, slot_ids, /*for_prefill=*/false);
    const bool all_fast_greedy = all_strict_greedy;
    const bool all_dspark_ok   = (all_dspark_synced && allow_block_spec && all_pos_ok);

    /* Probe per-slot SuffixIndex (0..max_batch-1) with tightened Sprint 7C confidence gate:
     * match_len >= 16 && count >= K_ver - 1 (7 for K_ver=8, 3 for K_ver=4).
     * Mixed-hit overlays are disabled when DSpark is ready to eliminate acceptance dilution! */
    sparkles::SuffixMatch suf_match[Inkling2Engine::MAX_VERIFY_SLOTS]{};
    bool suf_hit[Inkling2Engine::MAX_VERIFY_SLOTS] = {};
    bool any_suffix_hit = false;
    bool all_suffix_hit = (!any_steered && eng->opts.use_suffix && all_fast_greedy &&
                           all_pos_ok && eng->d_sconv_verify_in != nullptr);
    if (!any_steered && eng->opts.use_suffix && all_fast_greedy &&
        all_pos_ok && eng->d_sconv_verify_in != nullptr) {
        const int min_suf_ml  = 16;
        const int min_suf_cnt = (int)K_draft;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t s = slot_ids[b];
            suf_match[b] = eng->slot_suffix_idx[s].lookup((int)K_draft);
            if (suf_match[b].match_len >= min_suf_ml && suf_match[b].count >= min_suf_cnt) {
                suf_hit[b]     = true;
                any_suffix_hit = true;
            } else {
                all_suffix_hit = false;
            }
        }
    } else {
        all_suffix_hit = false;
    }

    const bool can_spec = (!any_steered && eng->d_sconv_verify_in != nullptr && all_pos_ok &&
                           (all_dspark_ok || (all_fast_greedy && any_suffix_hit)));

    /* Tap-maintaining K=1 fallback helper (handles steered batches & adaptive probes while keeping DSpark warm!) */
    auto run_tap_maintaining_k1 = [&](bool mark_block_verify, bool steered_active) -> bool {
        if (any_dspark_synced) {
            CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_in,  input_tokens, B * sizeof(int32_t),  cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_in, slot_ids,     B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_in,  h_base_pos,   B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

            if (!eng->run_decode_taps_batch_exec(B, all_fast_greedy, steered_active)) return false;

            if (all_dspark_synced) {
                std::vector<uint32_t> h_ones(B, 1u);
                if (!inkling2::dspark_commit_context_batch_k(
                        eng->dspark, B, /*tap_stride=*/1u, slot_ids,
                        eng->d_verify_taps_packed, h_ones.data(), h_base_pos_i32, eng->stream)) {
                    return false;
                }
            } else {
                for (uint32_t b = 0u; b < B; ++b) {
                    if (!synced[b]) continue;
                    const __nv_bfloat16* tap_b = eng->d_verify_taps_packed + (size_t)b * 4u * INK2_H;
                    if (!inkling2::dspark_commit_context_tokens_packed_slot(
                            eng->dspark, slot_ids[b], tap_b, 1u, h_base_pos_i32[b], eng->stream)) {
                        return false;
                    }
                }
            }

            if (all_fast_greedy) {
                eng->clear_presence_batch_resets_gpu(B, slot_ids, sampling_params);
                launch_presence_mark_tokens(eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                            eng->d_slot_in, eng->d_tok_out, nullptr,
                                            1u, B, INK2_VOCAB_UNPADDED, eng->stream);
            } else {
                for (uint32_t b = 0u; b < B; ++b) {
                    const Inkling2SamplingParams* sp = sampling_params ? &sampling_params[b] : nullptr;
                    eng->h_sample_params_pin[b] = eng->make_gpu_sampling_param(slot_ids[b], sp, 1ull);
                }
                CUDA_CHECK(cudaMemcpyAsync(eng->d_sample_params, eng->h_sample_params_pin,
                                           B * sizeof(Ink2GpuSamplingParam), cudaMemcpyHostToDevice, eng->stream));
                launch_sample_logits_gpu(eng->d_logits, eng->d_sample_params,
                                         eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                         eng->d_tok_out, B, INK2_VOCAB_UNPADDED,
                                         /*apply_softcap=*/true, /*mark_presence=*/true, eng->stream);
            }

            std::vector<int32_t> h_next(B, 0);
            CUDA_CHECK(cudaMemcpyAsync(h_next.data(), eng->d_tok_out, B * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));

            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t s = slot_ids[b];
                const int32_t tok = h_next[b];
                out_tokens_stride8[(size_t)b * 8u] = tok;
                out_counts[b] = 1u;
                eng->h_session_pos[s] = h_base_pos[b] + 1u;
                if (synced[b]) eng->dspark_slot_pos[s] = h_base_pos[b] + 1u;
                eng->observe_slot_suffix_emitted(s, h_base_pos[b], &tok, 1u);
                eng->observe_slot_draft_vocab_output(s, &tok, 1u);
                if (s == 0u) eng->slot0_consec_full7 = 0u;
            }
            if (out_ran_block_verify && mark_block_verify) *out_ran_block_verify = true;
            return true;
        }

        std::vector<int32_t> tmp(B, 0);
        if (!inkling2_engine_decode_slots(eng, B, slot_ids, input_tokens, sampling_params, tmp.data())) {
            return false;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            out_tokens_stride8[(size_t)b * 8u] = tmp[b];
            out_counts[b] = 1u;
        }
        return true;
    };

    if (!can_spec) {
        return run_tap_maintaining_k1(/*mark_block_verify=*/false, any_steered);
    }

    /* Reversible Adaptive Batched Speculation (B >= 8):
     *   - Keep B < 8 ALWAYS on K_ver=8 Batched DSpark.
     *   - Skip adaptive throttle whenever ALL slots have zero-cost SuffixIndex hits.
     *   - Single-wave B >= 17 (K_ver=4) has much lower break-even (~1.65f vs 2.25f for K_ver=8). */
    bool run_k1_taps = false;
    if (B >= 8u && all_dspark_ok && !all_suffix_hit) {
        const float ema_thresh = (B >= 17u) ? 1.65f : 2.25f;
        if (eng->batch_spec_ema_emit < ema_thresh) {
            if (eng->batch_spec_probe_ctr >= 15u) {
                eng->batch_spec_probe_ctr = 0u;
                run_k1_taps = false;
            } else {
                eng->batch_spec_probe_ctr += 1u;
                run_k1_taps = true;
            }
        } else {
            eng->batch_spec_probe_ctr = 0u;
            run_k1_taps = false;
        }
    }

    if (run_k1_taps) {
        return run_tap_maintaining_k1(/*mark_block_verify=*/true, /*steered_active=*/false);
    }

    /* Single-Wave Batched Verify (1 <= B <= 16 x K_ver=8, 17 <= B <= 32 x K_ver=4; M <= 128) */
    uint32_t h_max_emit[Inkling2Engine::MAX_VERIFY_SLOTS] = {};
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t req_max = max_emit_per_slot ? max_emit_per_slot[b] : K_ver;
        uint32_t limit = std::max(1u, std::min(K_ver, std::min(req_max, eng->opts.max_ctx - h_base_pos[b])));
        if (all_fast_greedy && all_suffix_hit) {
            limit = std::min(limit, (uint32_t)suf_match[b].count + 1u);
        } else if (!all_dspark_ok) {
            if (suf_hit[b]) {
                limit = std::min(limit, (uint32_t)suf_match[b].count + 1u);
            } else {
                limit = 1u;
            }
        }
        h_max_emit[b] = limit;
    }

    CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_slots,    slot_ids,   B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_base_pos, h_base_pos, B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_max_emit, h_max_emit, B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

    /* 1. Populate d_verify_draft_stride8 via all-hit SuffixIndex (0 ms!) OR Batched DSpark (K_draft = K_ver - 1) */
    const bool use_leviathan_dspark = (all_dspark_ok && !all_greedy && inkling2::dspark_leviathan_shape_enabled());
    if (all_fast_greedy && all_suffix_hit) {
        /* ALL B slots hit high-confidence SuffixIndex (match_len >= 16, count >= K_draft) -> SKIP DSpark! */
        int32_t h_draft_s8[Inkling2Engine::MAX_VERIFY_SLOTS * 8u] = {};
        for (uint32_t b = 0u; b < B; ++b) {
            h_draft_s8[b * 8u + 0u] = input_tokens[b];
            const uint32_t cnt = std::min((uint32_t)suf_match[b].count, K_draft);
            for (uint32_t k = 0u; k < cnt; ++k) h_draft_s8[b * 8u + 1u + k] = suf_match[b].tokens[k];
            for (uint32_t k = cnt; k < K_draft; ++k) h_draft_s8[b * 8u + 1u + k] = input_tokens[b];
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_draft_stride8, h_draft_s8,
                                   (size_t)B * 8u * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    } else if (all_dspark_ok) {
        /* Mixed-hit suffix overlays are intentionally disabled when DSpark is ready! */
        if (!eng->sync_dspark_vocab_limit(B, slot_ids)) return false;
        if (use_leviathan_dspark) {
            inkling2::DSparkDraftSampleCfg h_dspark_cfgs[Inkling2Engine::MAX_VERIFY_SLOTS];
            for (uint32_t b = 0u; b < B; ++b) {
                const Inkling2SamplingParams* sp = sampling_params ? &sampling_params[b] : nullptr;
                eng->h_sample_params_pin[b] = eng->make_gpu_sampling_param(slot_ids[b], sp, 32ull);
                h_dspark_cfgs[b] = eng->make_dspark_sample_cfg(slot_ids[b], sp, eng->h_sample_params_pin[b]);
            }
            if (!inkling2::dspark_draft_batch_k_sampled(
                    eng->dspark, B, K_draft, slot_ids, input_tokens, h_base_pos_i32,
                    h_dspark_cfgs, eng->d_verify_draft_stride8, eng->stream)) {
                return false;
            }
        } else {
            if (!inkling2::dspark_draft_block_batch_k(
                    eng->dspark, B, K_draft, slot_ids, input_tokens, h_base_pos_i32,
                    eng->d_verify_draft_stride8, eng->stream)) {
                return false;
            }
        }
    } else {
        /* Suffix-only fallback when DSpark is unavailable */
        int32_t h_draft_s8[Inkling2Engine::MAX_VERIFY_SLOTS * 8u] = {};
        for (uint32_t b = 0u; b < B; ++b) {
            h_draft_s8[b * 8u + 0u] = input_tokens[b];
            const uint32_t cnt = suf_hit[b] ? std::min((uint32_t)suf_match[b].count, K_draft) : 0u;
            for (uint32_t k = 0u; k < cnt; ++k) h_draft_s8[b * 8u + 1u + k] = suf_match[b].tokens[k];
            for (uint32_t k = cnt; k < K_draft; ++k) h_draft_s8[b * 8u + 1u + k] = input_tokens[b];
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_verify_draft_stride8, h_draft_s8,
                                   (size_t)B * 8u * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    }

    /* 2. Zero-sync GPU input prep & Single-Wave CUDA-Graphed Target Causal Verify (M = B * K_ver <= 128) */
    launch_prep_verify_batch_inputs_k(nullptr, eng->d_verify_draft_stride8,
                                      eng->d_verify_base_pos, eng->d_verify_slots,
                                      eng->d_tok_in, eng->d_pos_in, eng->d_slot_in,
                                      B, K_ver, eng->stream);
    if (!eng->run_verify_wave(B, K_ver, all_fast_greedy)) return false;

    /* 3. Zero-D2H GPU accept (greedy OR mixed stochastic+presence) -> sconv/SWA/DSpark commit -> 1 D2H copy! */
    uint32_t batch_ignore_eos_mask = 0u;
    if (ignore_eos_mask != nullptr) {
        for (uint32_t b = 0u; b < B && b < 32u; ++b) {
            if (ignore_eos_mask[b] != 0u) batch_ignore_eos_mask |= (1u << b);
        }
    }
    if (all_fast_greedy) {
        eng->clear_presence_batch_resets_gpu(B, slot_ids, sampling_params);
        launch_spec_accept_greedy_k(eng->d_verify_draft_stride8, 8u, eng->d_tok_out, eng->d_verify_max_emit,
                                    eng->d_verify_greedy_out->out_tokens, 8u,
                                    eng->d_verify_greedy_out->accept_lens, eng->d_verify_greedy_out->total_da,
                                    B, K_ver, eng->stream, INK2_EOS_ID, batch_ignore_eos_mask);
        launch_presence_mark_tokens(eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                    eng->d_verify_slots, eng->d_verify_greedy_out->out_tokens,
                                    eng->d_verify_greedy_out->accept_lens, 8u, B, INK2_VOCAB_UNPADDED, eng->stream);
    } else {
        if (!use_leviathan_dspark) {
            for (uint32_t b = 0u; b < B; ++b) {
                const Inkling2SamplingParams* sp = sampling_params ? &sampling_params[b] : nullptr;
                eng->h_sample_params_pin[b] = eng->make_gpu_sampling_param(slot_ids[b], sp, 32ull);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_sample_params, eng->h_sample_params_pin,
                                   B * sizeof(Ink2GpuSamplingParam), cudaMemcpyHostToDevice, eng->stream));
        const Ink2DraftDist* d_dists = use_leviathan_dspark
            ? reinterpret_cast<const Ink2DraftDist*>(inkling2::dspark_draft_dists_dev(eng->dspark))
            : nullptr;
        const uint32_t dist_stride = use_leviathan_dspark ? inkling2::DSPARK_MAX_DRAFT : 0u;
        launch_spec_accept_mixed_gpu(eng->d_logits, eng->d_verify_draft_stride8, 8u,
                                     eng->d_sample_params, eng->d_verify_max_emit,
                                     eng->d_presence_bits, INK2_PRESENCE_WORDS,
                                     eng->d_verify_greedy_out->out_tokens, 8u,
                                     eng->d_verify_greedy_out->accept_lens, eng->d_verify_greedy_out->total_da,
                                     B, K_ver, INK2_VOCAB_UNPADDED, /*apply_softcap=*/true, eng->stream,
                                     d_dists, dist_stride, INK2_EOS_ID, batch_ignore_eos_mask);
    }

    launch_sconv_commit_prefix_batch_k(eng->d_sconv, SCONV_SLOT_FLOATS, eng->d_sconv_verify_in,
                                       eng->max_verify_rows, eng->d_verify_slots,
                                       eng->d_verify_greedy_out->accept_lens, B, K_ver, eng->stream);
    if (eng->opts.kv_fp8) {
        launch_swa_verify_commit_batch_k_fp8_g32(eng->d_swa_verify_k, eng->d_swa_verify_v, eng->max_verify_rows,
                                                 eng->d_swa_k_fp8, eng->d_swa_v_fp8,
                                                 eng->d_swa_k_scale, eng->d_swa_v_scale,
                                                 eng->d_verify_slots, eng->d_verify_base_pos,
                                                 eng->d_verify_greedy_out->accept_lens, B, K_ver, eng->stream);
    } else {
        launch_swa_verify_commit_batch_k(eng->d_swa_verify_k, eng->d_swa_verify_v, eng->max_verify_rows,
                                         eng->d_swa_k, eng->d_swa_v,
                                         eng->d_verify_slots, eng->d_verify_base_pos,
                                         eng->d_verify_greedy_out->accept_lens, B, K_ver, eng->stream);
    }
    if (all_dspark_synced) {
        if (!inkling2::dspark_commit_context_batch_k_device(
                eng->dspark, B, K_ver, eng->d_verify_slots, eng->d_verify_taps_packed,
                eng->d_verify_greedy_out->accept_lens, (const int32_t*)eng->d_verify_base_pos, eng->stream)) {
            return false;
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(eng->h_verify_greedy_out_pin, eng->d_verify_greedy_out,
                               sizeof(VerifyGreedyOut), cudaMemcpyDeviceToHost, eng->stream));
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    const uint64_t total_drafted  = (uint64_t)eng->h_verify_greedy_out_pin->total_da[0];
    const uint64_t total_accepted = (uint64_t)eng->h_verify_greedy_out_pin->total_da[1];
    double   sum_emit_full = 0.0;
    uint32_t n_full_slots  = 0u;

    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s   = slot_ids[b];
        const uint32_t acc = eng->h_verify_greedy_out_pin->accept_lens[b];
        const int32_t* src_row = eng->h_verify_greedy_out_pin->out_tokens + (size_t)b * 8u;
        int32_t*       dst_row = out_tokens_stride8 + (size_t)b * 8u;
        for (uint32_t k = 0u; k < acc; ++k) dst_row[k] = src_row[k];
        out_counts[b] = acc;
        eng->h_session_pos[s] = h_base_pos[b] + acc;
        if (all_dspark_synced) {
            eng->dspark_slot_pos[s] = h_base_pos[b] + acc;
        } else if (synced[b]) {
            const __nv_bfloat16* tap_b = eng->d_verify_taps_packed + (size_t)b * K_ver * 4u * INK2_H;
            if (!inkling2::dspark_commit_context_tokens_packed_slot(
                    eng->dspark, s, tap_b, acc, h_base_pos_i32[b], eng->stream)) {
                return false;
            }
            eng->dspark_slot_pos[s] = h_base_pos[b] + acc;
        }
        eng->observe_slot_suffix_emitted(s, h_base_pos[b], dst_row, acc);
        eng->observe_slot_draft_vocab_output(s, dst_row, acc);
        if (s == 0u) eng->slot0_consec_full7 = 0u;
        if (h_max_emit[b] >= 4u) {
            sum_emit_full += (double)acc;
            ++n_full_slots;
        }
    }

    if (B >= 8u && all_dspark_ok && n_full_slots > 0u) {
        const float step_avg_emit = (float)(sum_emit_full / (double)n_full_slots);
        eng->batch_spec_ema_emit = 0.65f * eng->batch_spec_ema_emit + 0.35f * step_avg_emit;
    }

    if (out_drafted)          *out_drafted          = total_drafted;
    if (out_accepted)         *out_accepted         = total_accepted;
    if (out_ran_block_verify) *out_ran_block_verify = true;
    return true;
}

float inkling2_engine_batch_spec_ema_emit(const Inkling2Engine* eng) {
    return eng ? eng->batch_spec_ema_emit : 0.0f;
}

void inkling2_engine_set_batch_spec_adaptive_state(Inkling2Engine* eng, float ema_emit, uint32_t probe_ctr) {
    if (!eng) return;
    eng->batch_spec_ema_emit  = ema_emit;
    eng->batch_spec_probe_ctr = probe_ctr;
}

const std::vector<sparkles::SteeringVectorInfo>& inkling2_engine_steering_vectors(const Inkling2Engine* eng) {
    static const std::vector<sparkles::SteeringVectorInfo> empty;
    return eng ? eng->steer_vec_infos : empty;
}

bool inkling2_engine_load_steering_vec(Inkling2Engine* eng, const char* svec_path, std::string* err) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (!eng || !svec_path || !svec_path[0]) return fail("Invalid engine or .svec path");
    if (eng->h_steer_bank.num_vecs >= INK2_STEER_MAX_VECS) {
        return fail("Maximum preloaded .svec vectors reached (" + std::to_string(INK2_STEER_MAX_VECS) + ")");
    }

    sparkles::SvecFile sf{};
    std::string lerr;
    if (!sparkles::load_svec_file(svec_path, sf, &lerr)) {
        return fail(lerr);
    }
    if (sf.header.num_layers != INK2_N_LOGICAL) {
        return fail("Steering vector '" + sf.name + "' num_layers=" + std::to_string(sf.header.num_layers) +
                    " != Inkling-2-Mini logical num_layers=" + std::to_string(INK2_N_LOGICAL));
    }
    if (sf.header.hidden_size != INK2_H) {
        return fail("Steering vector '" + sf.name + "' hidden_size=" + std::to_string(sf.header.hidden_size) +
                    " != Inkling-2-Mini hidden_size=" + std::to_string(INK2_H));
    }
    if (sf.header.rank < 1u) {
        return fail("Steering vector '" + sf.name + "' rank must be >= 1");
    }
    if (!sparkles::svec_valid_layer_mask(sf.header.ffn_layer_mask, INK2_N_LOGICAL) ||
        !sparkles::svec_valid_layer_mask(sf.header.attn_layer_mask, INK2_N_LOGICAL)) {
        return fail("Steering vector '" + sf.name + "' masks must be confined to bits 0..47");
    }
    for (const auto& ex : eng->steer_vec_infos) {
        if (ex.name == sf.name) {
            return fail("Duplicate steering vector name '" + sf.name + "'");
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    if (!eng->d_steer_bank) {
        eng->d_steer_bank = (Ink2SteerBank*)eng->alloc_gpu(sizeof(Ink2SteerBank));
        if (!eng->d_steer_bank) return fail("OOM allocating Ink2SteerBank");
    }
    if (!eng->d_slot_steering) {
        eng->d_slot_steering = (Ink2SlotSteeringDev*)eng->alloc_gpu(
            (size_t)Inkling2Engine::MAX_DECODE_GRAPH_B * sizeof(Ink2SlotSteeringDev));
        if (!eng->d_slot_steering) return fail("OOM allocating d_slot_steering");
    }
    if (!eng->h_slot_steer_pin) {
        if (cudaMallocHost((void**)&eng->h_slot_steer_pin,
                           (size_t)Inkling2Engine::MAX_DECODE_GRAPH_B * sizeof(Ink2SlotSteeringDev)) != cudaSuccess) {
            return fail("OOM allocating pinned h_slot_steer_pin");
        }
        std::memcpy(eng->h_slot_steer_pin, eng->h_slot_steer_decode,
                    (size_t)Inkling2Engine::MAX_DECODE_GRAPH_B * sizeof(Ink2SlotSteeringDev));
        CUDA_CHECK(cudaMemcpy(eng->d_slot_steering, eng->h_slot_steer_pin,
                              (size_t)Inkling2Engine::MAX_DECODE_GRAPH_B * sizeof(Ink2SlotSteeringDev),
                              cudaMemcpyHostToDevice));
    }

    __nv_bfloat16* d_ffn  = nullptr;
    __nv_bfloat16* d_attn = nullptr;
    if (!sf.ffn_bf16.empty()) {
        d_ffn = (__nv_bfloat16*)eng->alloc_gpu(sf.ffn_bf16.size() * sizeof(uint16_t));
        if (!d_ffn) return fail("OOM allocating .svec FFN payload");
        CUDA_CHECK(cudaMemcpy(d_ffn, sf.ffn_bf16.data(),
                              sf.ffn_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }
    if (!sf.attn_bf16.empty()) {
        d_attn = (__nv_bfloat16*)eng->alloc_gpu(sf.attn_bf16.size() * sizeof(uint16_t));
        if (!d_attn) return fail("OOM allocating .svec Attn payload");
        CUDA_CHECK(cudaMemcpy(d_attn, sf.attn_bf16.data(),
                              sf.attn_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }

    const uint32_t vid = eng->h_steer_bank.num_vecs;
    Ink2SteerVecDesc& vd = eng->h_steer_bank.vecs[vid];
    vd.ffn_data        = d_ffn;
    vd.attn_data       = d_attn;
    vd.ffn_layer_mask  = sf.header.ffn_layer_mask;
    vd.attn_layer_mask = sf.header.attn_layer_mask;
    vd.rank            = sf.header.rank;
    vd.pad             = 0u;

    eng->h_steer_bank.union_ffn_mask  |= sf.header.ffn_layer_mask;
    eng->h_steer_bank.union_attn_mask |= sf.header.attn_layer_mask;
    eng->h_steer_bank.num_vecs         = vid + 1u;
    CUDA_CHECK(cudaMemcpy(eng->d_steer_bank, &eng->h_steer_bank, sizeof(Ink2SteerBank), cudaMemcpyHostToDevice));

    sparkles::SteeringVectorInfo info{};
    info.id              = (int32_t)vid;
    info.name            = sf.name;
    info.num_layers      = sf.header.num_layers;
    info.hidden_size     = sf.header.hidden_size;
    info.rank            = sf.header.rank;
    info.ffn_layer_mask  = sf.header.ffn_layer_mask;
    info.attn_layer_mask = sf.header.attn_layer_mask;
    info.orthonormalized = (sf.header.flags & sparkles::SVEC_FLAG_ORTHONORMALIZED) != 0u;
    eng->steer_vec_infos.push_back(std::move(info));

    eng->steer_bank_ready = true;
    eng->slot_steer_dirty = true;
    std::fprintf(stderr, "[Inkling2Engine] Loaded .svec '%s' (id=%u, num_layers=%u, hidden_size=%u, rank=%u, ffn_mask=0x%llx, attn_mask=0x%llx)\n",
                 sf.name.c_str(), vid, sf.header.num_layers, sf.header.hidden_size, sf.header.rank,
                 (unsigned long long)sf.header.ffn_layer_mask, (unsigned long long)sf.header.attn_layer_mask);
    return true;
}

void inkling2_engine_set_slot_steering(Inkling2Engine* eng,
                                       uint32_t sess,
                                       int32_t vector_id,
                                       float proj_scale,
                                       float add_scale,
                                       bool active,
                                       bool prefill_active) {
    if (!eng || sess >= Inkling2Engine::MAX_DECODE_GRAPH_B) return;
    const Ink2SlotSteeringDev dec{vector_id, proj_scale, add_scale, (uint8_t)(active ? 1u : 0u), {0u, 0u, 0u}};
    const Ink2SlotSteeringDev pre{vector_id, proj_scale, add_scale, (uint8_t)((active && prefill_active) ? 1u : 0u), {0u, 0u, 0u}};
    const Ink2SlotSteeringDev& od = eng->h_slot_steer_decode[sess];
    const Ink2SlotSteeringDev& op = eng->h_slot_steer_prefill[sess];
    if (od.vector_id != dec.vector_id || od.proj_scale != dec.proj_scale ||
        od.add_scale != dec.add_scale || od.active != dec.active ||
        op.vector_id != pre.vector_id || op.proj_scale != pre.proj_scale ||
        op.add_scale != pre.add_scale || op.active != pre.active) {
        eng->h_slot_steer_decode[sess]  = dec;
        eng->h_slot_steer_prefill[sess] = pre;
        eng->slot_steer_dirty = true;
    }
}
