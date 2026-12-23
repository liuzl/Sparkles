#pragma once
/*
 * Clean-Room MIT Binary Sidecar Contract ("MOETRL1") for 16x16 Pair-State
 * Trellis MoE Weights (Gate/Up & Down) in Qwen4-35B-A3B on NVIDIA DGX Spark GB10.
 *
 * ZERO edits to sidecar_format.h — completely self-contained binary contract,
 * IEEE 802.3 CRC32 helpers, layer layout resolvers, and validation functions.
 *
 * Mathematical representation (double-sided 128-block Sylvester Hadamard):
 *   Gate / Up [I, H]:
 *     W = diag(svh) * H128 * T * H128 * diag(signs_in * su_block)
 *     - signs_in[H] is shared across ALL experts in a layer (rotated ONCE/layer!)
 *     - su_block[E, H/128] (FP16) scales each 128-channel hidden block
 *     - svh[E, I] (FP16) stores per-channel output scale * private sign
 *   Down [H, I]:
 *     W = diag(signs_out * sv_block) * H128 * T * H128 * diag(suh)
 *     - suh[E, I] (FP16) stores per-channel input scale * private sign
 *     - sv_block[E, H/128] (FP16) scales each 128-channel hidden block
 *     - signs_out[H] is shared across ALL experts in a layer (inverse H128 ONCE/token!)
 *
 * Tile layout (for each projection [E, N, K], N/16 x K/16 tiles of 16x16 weights):
 *   Stored row-major over [e][n16][k16][4 * k2 uint32 words]:
 *     - k2 = 2*K in {4, 5, 6} -> tile = 64B (K=2.0), 80B (K=2.5), 96B (K=3.0)
 *     - Each tile is a circular ring of 128*k2 bits (uint32 words read MSB-first)
 *     - Stream elements follow exact SM121 mma.m16n8k16 register fragment order.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace qwen4 {

static constexpr char     MOE_TRELLIS_MAGIC[8]         = {'M','O','E','T','R','L','1','\0'};
static constexpr uint32_t MOE_TRELLIS_VERSION          = 1u;
static constexpr uint32_t MOE_TRELLIS_HEADER_SIZE      = 256u;
static constexpr uint64_t MOE_TRELLIS_DATA_OFFSET      = 4096ull;
static constexpr uint32_t MOE_TRELLIS_HAD_BLOCK        = 128u;
static constexpr uint32_t MOE_TRELLIS_STATE_BITS       = 12u;
static constexpr uint32_t MOE_TRELLIS_SIGN_SEED_IN     = 0x51A7BEEFu;
static constexpr uint32_t MOE_TRELLIS_SIGN_SEED_OUT    = 0x73C9CAFEu;

enum MoeTrellisProjKind : uint32_t {
    MOE_TRELLIS_PROJ_GATE_UP = 0u,
    MOE_TRELLIS_PROJ_DOWN    = 1u,
};

enum MoeTrellisCodebookId : uint32_t {
    MOE_TRELLIS_CB_PMCGX_E4M3  = 0u,
    MOE_TRELLIS_CB_PMCGX_F16   = 1u,
    MOE_TRELLIS_CB_PMUL1X_E4M3 = 2u,
    MOE_TRELLIS_CB_PMUL1X_F16  = 3u,
};

/* Standard IEEE 802.3 / zlib CRC32 (polynomial 0xEDB88320). */
static inline uint32_t trellis_crc32_update(uint32_t crc, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(p[i]);
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u)));
        }
    }
    return ~crc;
}

static inline uint32_t trellis_crc32(const void* buf, size_t len) {
    return trellis_crc32_update(0u, buf, len);
}

/* Deterministic shared hidden-side sign helper (host & device). */
__host__ __device__ static inline uint32_t trellis_layer_sign_seed(uint32_t base_seed, uint32_t layer_idx) {
    return base_seed ^ (layer_idx * 0x9E3779B9u);
}

__host__ __device__ static inline float trellis_rht_sign(uint32_t idx, uint32_t seed) {
    uint32_t h = (idx ^ seed) * 0x27D4EB2Du;
    h ^= (h >> 15);
    return (h & 1u) ? -1.0f : 1.0f;
}

struct __attribute__((packed)) MoeTrellisHeader {
    char     magic[8];      /*   0: "MOETRL1\0" */
    uint32_t version;       /*   8: 1 */
    uint32_t proj_kind;     /*  12: 0=GATE_UP, 1=DOWN */
    uint32_t num_layers;    /*  16: total model layers (40) */
    uint32_t first_layer;   /*  20: first stored layer inclusive (e.g. 2) */
    uint32_t end_layer;     /*  24: last stored layer inclusive (e.g. 38) */
    uint32_t num_experts;   /*  28: 256 */
    uint32_t H;             /*  32: 2048 */
    uint32_t I;             /*  36: 512 */
    uint32_t k2;            /*  40: 2*K in {4, 5, 6} (K = 2.0, 2.5, 3.0) */
    uint32_t state_bits;    /*  44: 12 */
    uint32_t codebook_id;   /*  48: MoeTrellisCodebookId (0..3) */
    uint32_t had_block;     /*  52: 128 */
    uint32_t sign_seed;     /*  56: shared hidden-side sign base seed */
    uint32_t flags;         /*  60: 0 */
    uint64_t data_offset;   /*  64: 4096 */
    uint64_t file_size;     /*  72: total file size in bytes */
    uint32_t sample_crc32;  /*  80: CRC32 over payload[:4096] + payload[-4096:] */
    uint32_t header_crc32;  /*  84: IEEE CRC32 over bytes [0..83] */
    uint8_t  reserved[168]; /*  88..255: zeros */
};

static_assert(sizeof(MoeTrellisHeader) == 256, "MoeTrellisHeader must be 256 bytes");
static_assert(offsetof(MoeTrellisHeader, header_crc32) == 84, "MoeTrellisHeader::header_crc32 must be at offset 84");

struct MoeTrellisLayerLayout {
    uint64_t tile_bytes;
    uint64_t tiles_sz;
    uint64_t hblk_sz;
    uint64_t ich_sz;
    uint64_t off_g_tiles;
    uint64_t off_g_su;
    uint64_t off_g_sv;
    uint64_t off_u_tiles;
    uint64_t off_u_su;
    uint64_t off_u_sv;
    uint64_t off_d_tiles;
    uint64_t off_d_su;
    uint64_t off_d_sv;
    uint64_t layer_bytes;
};

static inline uint64_t trellis_align_up(uint64_t x, uint64_t a) {
    return ((x + a - 1ull) / a) * a;
}

static inline uint32_t moe_trellis_stored_layers(const MoeTrellisHeader& h) {
    if (h.num_layers == 0u || h.first_layer > h.end_layer || h.end_layer >= h.num_layers) return 0u;
    return h.end_layer - h.first_layer + 1u;
}

static inline MoeTrellisLayerLayout moe_trellis_layer_layout(const MoeTrellisHeader& h) {
    MoeTrellisLayerLayout lay{};
    if ((h.H & 127u) != 0u || (h.I & 127u) != 0u || h.k2 < 4u || h.k2 > 6u) return lay;
    lay.tile_bytes = static_cast<uint64_t>(h.k2) * 16ull;
    const uint64_t tiles_per_proj =
        static_cast<uint64_t>(h.num_experts) *
        static_cast<uint64_t>(h.I / 16u) *
        static_cast<uint64_t>(h.H / 16u);
    lay.tiles_sz = tiles_per_proj * lay.tile_bytes;
    lay.hblk_sz  = static_cast<uint64_t>(h.num_experts) * static_cast<uint64_t>(h.H / 128u) * sizeof(uint16_t);
    lay.ich_sz   = static_cast<uint64_t>(h.num_experts) * static_cast<uint64_t>(h.I) * sizeof(uint16_t);

    if (h.proj_kind == MOE_TRELLIS_PROJ_GATE_UP) {
        lay.off_g_tiles = 0ull;
        lay.off_g_su    = trellis_align_up(lay.off_g_tiles + lay.tiles_sz, 256ull);
        lay.off_g_sv    = trellis_align_up(lay.off_g_su    + lay.hblk_sz,  256ull);
        lay.off_u_tiles = trellis_align_up(lay.off_g_sv    + lay.ich_sz,   256ull);
        lay.off_u_su    = trellis_align_up(lay.off_u_tiles + lay.tiles_sz, 256ull);
        lay.off_u_sv    = trellis_align_up(lay.off_u_su    + lay.hblk_sz,  256ull);
        lay.layer_bytes = trellis_align_up(lay.off_u_sv    + lay.ich_sz,   256ull);
    } else if (h.proj_kind == MOE_TRELLIS_PROJ_DOWN) {
        lay.off_d_tiles = 0ull;
        lay.off_d_su    = trellis_align_up(lay.off_d_tiles + lay.tiles_sz, 256ull);
        lay.off_d_sv    = trellis_align_up(lay.off_d_su    + lay.ich_sz,   256ull);
        lay.layer_bytes = trellis_align_up(lay.off_d_sv    + lay.hblk_sz,  256ull);
    }
    return lay;
}

static inline uint64_t moe_trellis_expected_file_size(const MoeTrellisHeader& h) {
    const uint32_t stored = moe_trellis_stored_layers(h);
    const MoeTrellisLayerLayout lay = moe_trellis_layer_layout(h);
    if (stored == 0u || lay.layer_bytes == 0ull) return 0ull;
    return h.data_offset + static_cast<uint64_t>(stored) * lay.layer_bytes;
}

static inline uint32_t moe_trellis_compute_header_crc32(const MoeTrellisHeader& h) {
    return trellis_crc32(&h, offsetof(MoeTrellisHeader, header_crc32));
}

static inline bool validate_moe_trellis_header(
    const MoeTrellisHeader& h,
    uint64_t actual_file_size = 0ull,
    uint32_t expect_proj_kind = 0xFFFFFFFFu,
    uint32_t expect_layers = 0u,
    uint32_t expect_experts = 0u,
    uint32_t expect_H = 0u,
    uint32_t expect_I = 0u)
{
    if (memcmp(h.magic, MOE_TRELLIS_MAGIC, 8) != 0) return false;
    if (h.version != MOE_TRELLIS_VERSION) return false;
    if (h.proj_kind != MOE_TRELLIS_PROJ_GATE_UP && h.proj_kind != MOE_TRELLIS_PROJ_DOWN) return false;
    if (expect_proj_kind != 0xFFFFFFFFu && h.proj_kind != expect_proj_kind) return false;
    if (h.num_layers == 0u || h.first_layer > h.end_layer || h.end_layer >= h.num_layers) return false;
    if (h.num_experts == 0u || h.H == 0u || h.I == 0u) return false;
    if ((h.H & 127u) != 0u || (h.I & 127u) != 0u) return false;
    if (h.k2 < 4u || h.k2 > 6u) return false;
    if (h.state_bits != MOE_TRELLIS_STATE_BITS) return false;
    if (h.codebook_id > MOE_TRELLIS_CB_PMUL1X_F16) return false;
    if (h.had_block != MOE_TRELLIS_HAD_BLOCK) return false;
    if (h.data_offset < MOE_TRELLIS_HEADER_SIZE || (h.data_offset & 255ull) != 0ull) return false;
    if (expect_layers != 0u && h.num_layers != expect_layers) return false;
    if (expect_experts != 0u && h.num_experts != expect_experts) return false;
    if (expect_H != 0u && h.H != expect_H) return false;
    if (expect_I != 0u && h.I != expect_I) return false;
    const uint64_t expected_size = moe_trellis_expected_file_size(h);
    if (expected_size == 0ull || h.file_size != expected_size) return false;
    if (actual_file_size != 0ull && actual_file_size != h.file_size) return false;
    if (h.header_crc32 != moe_trellis_compute_header_crc32(h)) return false;
    return true;
}

/* Per-layer device pointers for 16x16 Trellis Gate & Up projections. */
struct MoeTrellisGuLayerPtrs {
    const uint32_t* g_tiles;     /* [E, I/16, H/16, 4*k2] uint32 */
    const __half*   g_su_block;  /* [E, H/128] FP16 */
    const __half*   g_svh;       /* [E, I] FP16 */
    const uint32_t* u_tiles;     /* [E, I/16, H/16, 4*k2] uint32 */
    const __half*   u_su_block;  /* [E, H/128] FP16 */
    const __half*   u_svh;       /* [E, I] FP16 */
    uint32_t        k2;          /* 4 (K=2.0), 5 (K=2.5), or 6 (K=3.0) */
    uint32_t        codebook_id; /* MoeTrellisCodebookId */
    uint32_t        sign_seed;   /* Layer-specific shared hidden-side sign seed */
    bool            ready;
};

/* Per-layer device pointers for 16x16 Trellis Down projection. */
struct MoeTrellisDownLayerPtrs {
    const uint32_t* d_tiles;     /* [E, H/16, I/16, 4*k2] uint32 */
    const __half*   d_suh;       /* [E, I] FP16 */
    const __half*   d_sv_block;  /* [E, H/128] FP16 */
    uint32_t        k2;          /* 4 (K=2.0), 5 (K=2.5), or 6 (K=3.0) */
    uint32_t        codebook_id; /* MoeTrellisCodebookId */
    uint32_t        sign_seed;   /* Layer-specific shared hidden-side sign seed */
    bool            ready;
};

static inline MoeTrellisGuLayerPtrs moe_trellis_gu_layer_ptrs_for_layer(
    const void* payload_base,
    const MoeTrellisHeader& h,
    uint32_t model_layer)
{
    MoeTrellisGuLayerPtrs ptrs{};
    if (!payload_base || h.proj_kind != MOE_TRELLIS_PROJ_GATE_UP) return ptrs;
    if (model_layer < h.first_layer || model_layer > h.end_layer) return ptrs;
    const MoeTrellisLayerLayout lay = moe_trellis_layer_layout(h);
    if (lay.layer_bytes == 0ull) return ptrs;
    const uint32_t sl = model_layer - h.first_layer;
    const uint8_t* lb = static_cast<const uint8_t*>(payload_base) + static_cast<uint64_t>(sl) * lay.layer_bytes;
    ptrs.g_tiles     = reinterpret_cast<const uint32_t*>(lb + lay.off_g_tiles);
    ptrs.g_su_block  = reinterpret_cast<const __half*>(lb + lay.off_g_su);
    ptrs.g_svh       = reinterpret_cast<const __half*>(lb + lay.off_g_sv);
    ptrs.u_tiles     = reinterpret_cast<const uint32_t*>(lb + lay.off_u_tiles);
    ptrs.u_su_block  = reinterpret_cast<const __half*>(lb + lay.off_u_su);
    ptrs.u_svh       = reinterpret_cast<const __half*>(lb + lay.off_u_sv);
    ptrs.k2          = h.k2;
    ptrs.codebook_id = h.codebook_id;
    ptrs.sign_seed   = trellis_layer_sign_seed(h.sign_seed, model_layer);
    ptrs.ready       = true;
    return ptrs;
}

static inline MoeTrellisDownLayerPtrs moe_trellis_down_layer_ptrs_for_layer(
    const void* payload_base,
    const MoeTrellisHeader& h,
    uint32_t model_layer)
{
    MoeTrellisDownLayerPtrs ptrs{};
    if (!payload_base || h.proj_kind != MOE_TRELLIS_PROJ_DOWN) return ptrs;
    if (model_layer < h.first_layer || model_layer > h.end_layer) return ptrs;
    const MoeTrellisLayerLayout lay = moe_trellis_layer_layout(h);
    if (lay.layer_bytes == 0ull) return ptrs;
    const uint32_t sl = model_layer - h.first_layer;
    const uint8_t* lb = static_cast<const uint8_t*>(payload_base) + static_cast<uint64_t>(sl) * lay.layer_bytes;
    ptrs.d_tiles     = reinterpret_cast<const uint32_t*>(lb + lay.off_d_tiles);
    ptrs.d_suh       = reinterpret_cast<const __half*>(lb + lay.off_d_su);
    ptrs.d_sv_block  = reinterpret_cast<const __half*>(lb + lay.off_d_sv);
    ptrs.k2          = h.k2;
    ptrs.codebook_id = h.codebook_id;
    ptrs.sign_seed   = trellis_layer_sign_seed(h.sign_seed, model_layer);
    ptrs.ready       = true;
    return ptrs;
}

} /* namespace qwen4 */
