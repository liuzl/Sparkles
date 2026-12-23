#pragma once
/*
 * Sprint 28A Sidecar Binary Contracts & CUDA Kernel Launcher Declarations
 * for Qwen4-35B-A3B on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).
 *
 * Clean-room MIT implementation defining:
 *   1. MOEI3GU1: Dual-resident INT3-G128 routed MoE Gate/Up sidecar format
 *                (rht_block=16, rht_seed=0xCAFEBABEu, 4-plane SoA w0/w1/w2/sz).
 *   2. PLEQ4LM1: 4-bit block-32 Gaussian Lloyd-Max PLE sidecar format
 *                (FP8 E4M3 or FP16 block scales + 16-level codebook).
 *   3. Inline device PLE Q4 unpack helpers (for kernels_gdn_ple.cu, dflash2.cu,
 *      and verify gather kernels) and host C++ launcher declarations.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace qwen4 {

/* Forward declarations for POD control structs (defined in qwen4_kernels.h) */
struct DecodeControl;
struct BatchDecodeControl;

/* ============================================================================
 * 1. Standard IEEE 802.3 / zlib CRC32 (polynomial 0xEDB88320)
 * ============================================================================ */

static inline uint32_t sidecar_crc32_update(uint32_t crc, const void* buf, size_t len) {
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

static inline uint32_t sidecar_crc32(const void* buf, size_t len) {
    return sidecar_crc32_update(0u, buf, len);
}

/* ============================================================================
 * 2. MOEI3GU1: Dual-Resident INT3-G128 Routed MoE Gate/Up Sidecar Contract
 * ============================================================================ */

static constexpr char     MOE_INT3_GU_MAGIC[8]    = {'M','O','E','I','3','G','U','1'};
static constexpr uint32_t MOE_INT3_GU_VERSION     = 1u;
static constexpr uint32_t MOE_INT3_GU_HEADER_SIZE = 256u;
static constexpr uint64_t MOE_INT3_GU_DATA_OFFSET = 4096ull;
static constexpr uint32_t MOE_INT3_GU_GROUP_SIZE  = 128u;
static constexpr uint32_t MOE_INT3_GU_RHT_BLOCK   = 16u;
static constexpr uint32_t MOE_INT3_GU_RHT_SEED    = 0xCAFEBABEu;

struct __attribute__((packed)) MoeInt3GuHeader {
    char     magic[8];      /*   0: "MOEI3GU1" */
    uint32_t version;       /*   8: 1 */
    uint32_t num_layers;    /*  12: 40 */
    uint32_t num_experts;   /*  16: 256 */
    uint32_t I;             /*  20: 512 */
    uint32_t H;             /*  24: 2048 */
    uint32_t group_size;    /*  28: 128 */
    uint32_t rht_block;     /*  32: 16 */
    uint32_t rht_seed;      /*  36: 0xCAFEBABEu */
    uint32_t flags;         /*  40: 0 */
    uint32_t reserved0;     /*  44: 0 */
    uint64_t data_offset;   /*  48: 4096 */
    uint64_t file_size;     /*  56: total file size in bytes */
    uint32_t sample_crc32;  /*  64: CRC32 over payload sample */
    uint32_t header_crc32;  /*  68: IEEE CRC32 of bytes [0..67] */
    uint8_t  reserved[184]; /*  72..255 */
};

static_assert(sizeof(MoeInt3GuHeader) == 256, "MoeInt3GuHeader must be 256 bytes");
static_assert(offsetof(MoeInt3GuHeader, header_crc32) == 68, "MoeInt3GuHeader::header_crc32 must be at offset 68");

/* Per-layer device pointers for INT3-G128 routed MoE Gate & Up projections. */
struct MoeInt3GuLayerPtrs {
    const uint4*    g_w0;
    const uint4*    g_w1;
    const uint4*    g_w2;
    const uint32_t* g_sz;
    const uint4*    u_w0;
    const uint4*    u_w1;
    const uint4*    u_w2;
    const uint32_t* u_sz;
    bool            ready;
};

static inline uint64_t moe_int3_gu_groups_per_proj(const MoeInt3GuHeader& h) {
    if (h.group_size == 0u) return 0ull;
    return static_cast<uint64_t>(h.num_experts) *
           static_cast<uint64_t>(h.I) *
           static_cast<uint64_t>(h.H / h.group_size);
}

static inline uint64_t moe_int3_gu_proj_bytes(const MoeInt3GuHeader& h) {
    /* 3 x uint4 (48 B) + 1 x uint32_t (4 B) = 52 B per 128-weight group (3.250 bpw) */
    return moe_int3_gu_groups_per_proj(h) * 52ull;
}

static inline uint64_t moe_int3_gu_layer_bytes(const MoeInt3GuHeader& h) {
    return 2ull * moe_int3_gu_proj_bytes(h);
}

static inline uint64_t moe_int3_gu_expected_file_size(const MoeInt3GuHeader& h) {
    return h.data_offset + static_cast<uint64_t>(h.num_layers) * moe_int3_gu_layer_bytes(h);
}

static inline uint32_t moe_int3_gu_compute_header_crc32(const MoeInt3GuHeader& h) {
    return sidecar_crc32(&h, offsetof(MoeInt3GuHeader, header_crc32));
}

static inline bool validate_moe_int3_gu_header(
    const MoeInt3GuHeader& h,
    uint64_t actual_file_size = 0ull,
    uint32_t expect_layers = 0u,
    uint32_t expect_experts = 0u,
    uint32_t expect_I = 0u,
    uint32_t expect_H = 0u)
{
    if (memcmp(h.magic, MOE_INT3_GU_MAGIC, 8) != 0) return false;
    if (h.version != MOE_INT3_GU_VERSION) return false;
    if (h.num_layers == 0u || h.num_experts == 0u || h.I == 0u || h.H == 0u) return false;
    if (h.group_size != MOE_INT3_GU_GROUP_SIZE) return false;
    if (h.rht_block != MOE_INT3_GU_RHT_BLOCK) return false;
    if ((h.H % h.group_size) != 0u) return false;
    if (h.data_offset < MOE_INT3_GU_HEADER_SIZE || (h.data_offset & 15ull) != 0ull) return false;
    if (expect_layers != 0u && h.num_layers != expect_layers) return false;
    if (expect_experts != 0u && h.num_experts != expect_experts) return false;
    if (expect_I != 0u && h.I != expect_I) return false;
    if (expect_H != 0u && h.H != expect_H) return false;
    const uint64_t expected_size = moe_int3_gu_expected_file_size(h);
    if (h.file_size != expected_size) return false;
    if (actual_file_size != 0ull && actual_file_size != h.file_size) return false;
    if (h.header_crc32 != moe_int3_gu_compute_header_crc32(h)) return false;
    return true;
}

/* Populate per-layer SoA pointers from a device buffer holding the contiguous payload
 * starting at file offset `h.data_offset`. */
static inline MoeInt3GuLayerPtrs moe_int3_gu_layer_ptrs_from_base(
    const void* payload_base,
    const MoeInt3GuHeader& h,
    uint32_t layer)
{
    MoeInt3GuLayerPtrs ptrs{};
    if (!payload_base || layer >= h.num_layers || h.group_size == 0u) return ptrs;
    const uint64_t g_lp       = moe_int3_gu_groups_per_proj(h);
    const uint64_t plane_u4   = g_lp * sizeof(uint4);
    const uint64_t proj_bytes = g_lp * 52ull;
    const uint8_t* lbase      = static_cast<const uint8_t*>(payload_base) +
                                static_cast<uint64_t>(layer) * (2ull * proj_bytes);
    const uint8_t* gbase      = lbase;
    const uint8_t* ubase      = lbase + proj_bytes;

    ptrs.g_w0  = reinterpret_cast<const uint4*>(gbase);
    ptrs.g_w1  = reinterpret_cast<const uint4*>(gbase + plane_u4);
    ptrs.g_w2  = reinterpret_cast<const uint4*>(gbase + 2ull * plane_u4);
    ptrs.g_sz  = reinterpret_cast<const uint32_t*>(gbase + 3ull * plane_u4);
    ptrs.u_w0  = reinterpret_cast<const uint4*>(ubase);
    ptrs.u_w1  = reinterpret_cast<const uint4*>(ubase + plane_u4);
    ptrs.u_w2  = reinterpret_cast<const uint4*>(ubase + 2ull * plane_u4);
    ptrs.u_sz  = reinterpret_cast<const uint32_t*>(ubase + 3ull * plane_u4);
    ptrs.ready = true;
    return ptrs;
}

/* ============================================================================
 * 2b. MOEI3DN1: Dual-Resident INT3-G128 Routed MoE Down Sidecar Contract
 * ============================================================================ */

static constexpr char     MOE_INT3_DN_MAGIC[8]    = {'M','O','E','I','3','D','N','1'};
static constexpr uint32_t MOE_INT3_DN_VERSION     = 1u;
static constexpr uint32_t MOE_INT3_DN_HEADER_SIZE = 256u;
static constexpr uint64_t MOE_INT3_DN_DATA_OFFSET = 4096ull;
static constexpr uint32_t MOE_INT3_DN_GROUP_SIZE  = 128u;
static constexpr uint32_t MOE_INT3_DN_RHT_BLOCK   = 16u;
static constexpr uint32_t MOE_INT3_DN_RHT_SEED    = 0xCAFEBABEu;

struct __attribute__((packed)) MoeInt3DownHeader {
    char     magic[8];      /*   0: "MOEI3DN1" */
    uint32_t version;       /*   8: 1 */
    uint32_t num_layers;    /*  12: 40 */
    uint32_t first_layer;   /*  16: 2 */
    uint32_t end_layer;     /*  20: 38 */
    uint32_t num_experts;   /*  24: 256 */
    uint32_t H;             /*  28: 2048 */
    uint32_t I;             /*  32: 512 */
    uint32_t group_size;    /*  36: 128 */
    uint32_t rht_block;     /*  40: 16 */
    uint32_t rht_seed;      /*  44: 0xCAFEBABEu */
    uint32_t flags;         /*  48: 0 */
    uint32_t reserved0;     /*  52: 0 */
    uint64_t data_offset;   /*  56: 4096 */
    uint64_t file_size;     /*  64: 4096 + (end_layer - first_layer + 1) * G_l * 52 */
    uint32_t sample_crc32;  /*  72: CRC32 over payload sample */
    uint32_t header_crc32;  /*  76: IEEE CRC32 of bytes [0..75] */
    uint8_t  reserved[176]; /*  80..255 */
};

static_assert(sizeof(MoeInt3DownHeader) == 256, "MoeInt3DownHeader must be 256 bytes");
static_assert(offsetof(MoeInt3DownHeader, header_crc32) == 76, "MoeInt3DownHeader::header_crc32 must be at offset 76");

/* Per-layer device pointers for INT3-G128 routed MoE Down projection.
 * Group index layout: g_idx = (e * H + h_row) * (I / 128) + sub_g. */
struct MoeInt3DownLayerPtrs {
    const uint4*    d_w0;
    const uint4*    d_w1;
    const uint4*    d_w2;
    const uint32_t* d_sz;
    bool            ready;
};

static inline uint32_t moe_int3_down_stored_layers(const MoeInt3DownHeader& h) {
    if (h.num_layers == 0u || h.first_layer > h.end_layer || h.end_layer >= h.num_layers) return 0u;
    return h.end_layer - h.first_layer + 1u;
}

static inline uint64_t moe_int3_down_groups_per_layer(const MoeInt3DownHeader& h) {
    if (h.group_size == 0u) return 0ull;
    return static_cast<uint64_t>(h.num_experts) *
           static_cast<uint64_t>(h.H) *
           static_cast<uint64_t>(h.I / h.group_size);
}

static inline uint64_t moe_int3_down_layer_bytes(const MoeInt3DownHeader& h) {
    /* 3 x uint4 (48 B) + 1 x uint32_t (4 B) = 52 B per 128-weight group (3.250 bpw) */
    return moe_int3_down_groups_per_layer(h) * 52ull;
}

static inline uint64_t moe_int3_down_expected_file_size(const MoeInt3DownHeader& h) {
    return h.data_offset +
           static_cast<uint64_t>(moe_int3_down_stored_layers(h)) * moe_int3_down_layer_bytes(h);
}

static inline uint32_t moe_int3_down_compute_header_crc32(const MoeInt3DownHeader& h) {
    return sidecar_crc32(&h, offsetof(MoeInt3DownHeader, header_crc32));
}

static inline bool validate_moe_int3_down_header(
    const MoeInt3DownHeader& h,
    uint64_t actual_file_size = 0ull,
    uint32_t expect_layers = 0u,
    uint32_t expect_experts = 0u,
    uint32_t expect_H = 0u,
    uint32_t expect_I = 0u)
{
    if (memcmp(h.magic, MOE_INT3_DN_MAGIC, 8) != 0) return false;
    if (h.version != MOE_INT3_DN_VERSION) return false;
    if (h.num_layers == 0u || h.num_experts == 0u || h.H == 0u || h.I == 0u) return false;
    if (h.first_layer > h.end_layer || h.end_layer >= h.num_layers) return false;
    if (h.group_size != MOE_INT3_DN_GROUP_SIZE) return false;
    if (h.rht_block != MOE_INT3_DN_RHT_BLOCK) return false;
    if ((h.I % h.group_size) != 0u) return false;
    if (h.data_offset < MOE_INT3_DN_HEADER_SIZE || (h.data_offset & 15ull) != 0ull) return false;
    if (expect_layers != 0u && h.num_layers != expect_layers) return false;
    if (expect_experts != 0u && h.num_experts != expect_experts) return false;
    if (expect_H != 0u && h.H != expect_H) return false;
    if (expect_I != 0u && h.I != expect_I) return false;
    const uint64_t expected_size = moe_int3_down_expected_file_size(h);
    if (h.file_size != expected_size) return false;
    if (actual_file_size != 0ull && actual_file_size != h.file_size) return false;
    if (h.header_crc32 != moe_int3_down_compute_header_crc32(h)) return false;
    return true;
}

/* Populate per-layer SoA pointers from a device buffer holding the contiguous payload
 * starting at file offset `hdr.data_offset`.
 * `stored_layer_idx` is in [0, end_layer - first_layer]. */
static inline MoeInt3DownLayerPtrs moe_int3_down_layer_ptrs_from_base(
    const void* payload_base,
    const MoeInt3DownHeader& hdr,
    uint32_t stored_layer_idx)
{
    MoeInt3DownLayerPtrs ptrs{};
    const uint32_t n_stored = moe_int3_down_stored_layers(hdr);
    if (!payload_base || stored_layer_idx >= n_stored || hdr.group_size == 0u) return ptrs;
    const uint64_t g_l      = moe_int3_down_groups_per_layer(hdr);
    const uint64_t plane_u4 = g_l * sizeof(uint4);
    const uint64_t lbytes   = g_l * 52ull;
    const uint8_t* lbase    = static_cast<const uint8_t*>(payload_base) +
                              static_cast<uint64_t>(stored_layer_idx) * lbytes;
    ptrs.d_w0  = reinterpret_cast<const uint4*>(lbase);
    ptrs.d_w1  = reinterpret_cast<const uint4*>(lbase + plane_u4);
    ptrs.d_w2  = reinterpret_cast<const uint4*>(lbase + 2ull * plane_u4);
    ptrs.d_sz  = reinterpret_cast<const uint32_t*>(lbase + 3ull * plane_u4);
    ptrs.ready = true;
    return ptrs;
}

/* Convenience resolver taking the global model layer index in [first_layer, end_layer]. */
static inline MoeInt3DownLayerPtrs moe_int3_down_layer_ptrs_for_layer(
    const void* payload_base,
    const MoeInt3DownHeader& hdr,
    uint32_t model_layer)
{
    if (model_layer < hdr.first_layer || model_layer > hdr.end_layer) {
        return MoeInt3DownLayerPtrs{};
    }
    return moe_int3_down_layer_ptrs_from_base(payload_base, hdr, model_layer - hdr.first_layer);
}

/* ============================================================================
 * 3. PLEQ4LM1: 4-Bit Block-32 Gaussian Lloyd-Max PLE Sidecar Contract
 * ============================================================================ */

static constexpr char     PLE_Q4_LM_MAGIC[8]       = {'P','L','E','Q','4','L','M','1'};
static constexpr uint32_t PLE_Q4_LM_VERSION        = 1u;
static constexpr uint32_t PLE_Q4_LM_HEADER_SIZE    = 256u;
static constexpr uint64_t PLE_Q4_LM_CODES_OFFSET   = 4096ull;
static constexpr uint32_t PLE_Q4_LM_BLOCK_SIZE     = 32u;
static constexpr uint32_t PLE_Q4_LM_SCALE_FP8_E4M3 = 1u;
static constexpr uint32_t PLE_Q4_LM_SCALE_FP16     = 2u;

enum PleFormat : int {
    PLE_BF16       = 0,
    PLE_FP8        = 1,
    PLE_Q4_LM_FP8  = 2,
    PLE_Q4_LM_FP16 = 3,
};

struct __attribute__((packed)) PleQ4LmHeader {
    char     magic[8];      /*   0: "PLEQ4LM1" */
    uint32_t version;       /*   8: 1 */
    uint32_t row_dim;       /*  12: 128 */
    uint32_t block_size;    /*  16: 32 */
    uint32_t scale_dtype;   /*  20: 1 = FP8_E4M3, 2 = FP16 */
    uint32_t flags;         /*  24: 0 */
    float    global_scale;  /*  28: global scale multiplier */
    uint64_t total_rows;    /*  32: total PLE table rows */
    float    codebook[16];  /*  40: ascending 16-level unit-Gaussian Lloyd-Max levels */
    uint64_t codes_offset;  /* 104: 4096 */
    uint64_t scales_offset; /* 112: byte offset to block scales */
    uint64_t file_size;     /* 120: exact file size in bytes */
    uint32_t sample_crc32;  /* 128: CRC32 over payload sample */
    uint32_t header_crc32;  /* 132: IEEE CRC32 of bytes [0..131] */
    uint8_t  reserved[120]; /* 136..255 */
};

static_assert(sizeof(PleQ4LmHeader) == 256, "PleQ4LmHeader must be 256 bytes");
static_assert(offsetof(PleQ4LmHeader, header_crc32) == 132, "PleQ4LmHeader::header_crc32 must be at offset 132");

static inline uint64_t ple_q4_lm_codes_bytes(const PleQ4LmHeader& h) {
    return h.total_rows * static_cast<uint64_t>(h.row_dim >> 1);
}

static inline uint64_t ple_q4_lm_scales_bytes(const PleQ4LmHeader& h) {
    if (h.block_size == 0u) return 0ull;
    const uint64_t elem_bytes = (h.scale_dtype == PLE_Q4_LM_SCALE_FP16) ? 2ull : 1ull;
    return h.total_rows * static_cast<uint64_t>(h.row_dim / h.block_size) * elem_bytes;
}

static inline uint32_t ple_q4_lm_compute_header_crc32(const PleQ4LmHeader& h) {
    return sidecar_crc32(&h, offsetof(PleQ4LmHeader, header_crc32));
}

static inline int ple_q4_lm_format(const PleQ4LmHeader& h) {
    if (h.scale_dtype == PLE_Q4_LM_SCALE_FP8_E4M3) return PLE_Q4_LM_FP8;
    if (h.scale_dtype == PLE_Q4_LM_SCALE_FP16)     return PLE_Q4_LM_FP16;
    return -1;
}

static inline bool validate_ple_q4_lm_header(
    const PleQ4LmHeader& h,
    uint64_t actual_file_size = 0ull,
    uint32_t expect_row_dim = 0u)
{
    if (memcmp(h.magic, PLE_Q4_LM_MAGIC, 8) != 0) return false;
    if (h.version != PLE_Q4_LM_VERSION) return false;
    if (h.row_dim == 0u || (h.row_dim & 1u) != 0u) return false;
    if (h.block_size != PLE_Q4_LM_BLOCK_SIZE || (h.row_dim % h.block_size) != 0u) return false;
    if (h.scale_dtype != PLE_Q4_LM_SCALE_FP8_E4M3 && h.scale_dtype != PLE_Q4_LM_SCALE_FP16) return false;
    if (h.total_rows == 0ull) return false;
    if (expect_row_dim != 0u && h.row_dim != expect_row_dim) return false;
    if (h.codes_offset < PLE_Q4_LM_HEADER_SIZE) return false;
    const uint64_t codes_end = h.codes_offset + ple_q4_lm_codes_bytes(h);
    if (h.scales_offset < codes_end) return false;
    const uint64_t scales_end = h.scales_offset + ple_q4_lm_scales_bytes(h);
    if (h.file_size < scales_end) return false;
    if (actual_file_size != 0ull && actual_file_size != h.file_size) return false;
    for (int i = 1; i < 16; ++i) {
        if (!(h.codebook[i] > h.codebook[i - 1])) return false;
    }
    if (h.header_crc32 != ple_q4_lm_compute_header_crc32(h)) return false;
    return true;
}

/* ============================================================================
 * 4. Shared Deterministic B16-RHT Sign & INT3-G128 Packing Helpers
 * ============================================================================ */

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
static inline
#endif
float moe_int3_rht_sign(uint32_t idx, uint32_t seed = MOE_INT3_GU_RHT_SEED) {
    uint32_t h = (idx ^ seed) * 0x27D4EB2Du;
    h ^= (h >> 15);
    return (h & 1u) ? -1.0f : 1.0f;
}

/* Pack 10 3-bit unsigned codes q[0..9] in [0..7] + 2 1-bit sideband bits into one uint32_t.
 * Matches bench/hw/int3_lop3_bench.cu unpack10_int3_h2 / host_unpack10 bit-for-bit. */
static inline uint32_t moe_int3_pack_u32_10(const uint8_t q[10], uint8_t sb_lo, uint8_t sb_hi) {
    uint32_t w = 0u;
    w |= (static_cast<uint32_t>(q[0] & 7u) <<  0);
    w |= (static_cast<uint32_t>(q[1] & 7u) << 16);
    w |= (static_cast<uint32_t>(q[2] & 7u) <<  3);
    w |= (static_cast<uint32_t>(q[3] & 7u) << 19);
    w |= (static_cast<uint32_t>(q[4] & 7u) <<  6);
    w |= (static_cast<uint32_t>(q[5] & 7u) << 22);
    w |= (static_cast<uint32_t>(q[6] & 7u) <<  9);
    w |= (static_cast<uint32_t>(q[7] & 7u) << 25);
    w |= (static_cast<uint32_t>(q[8] & 7u) << 12);
    w |= (static_cast<uint32_t>(q[9] & 7u) << 28);
    w |= (static_cast<uint32_t>(sb_lo & 1u) << 15);
    w |= (static_cast<uint32_t>(sb_hi & 1u) << 31);
    return w;
}

/* Pack 32 3-bit unsigned codes q32[0..31] into 3 uint32_t words (a, b, d). */
static inline void moe_int3_pack_chunk32(const uint8_t q32[32], uint32_t& a, uint32_t& b, uint32_t& d) {
    const uint8_t q30 = q32[30] & 7u;
    const uint8_t q31 = q32[31] & 7u;
    a = moe_int3_pack_u32_10(q32 +  0, static_cast<uint8_t>((q30 >> 0) & 1u), static_cast<uint8_t>((q31 >> 0) & 1u));
    b = moe_int3_pack_u32_10(q32 + 10, static_cast<uint8_t>((q30 >> 1) & 1u), static_cast<uint8_t>((q31 >> 1) & 1u));
    d = moe_int3_pack_u32_10(q32 + 20, static_cast<uint8_t>((q30 >> 2) & 1u), static_cast<uint8_t>((q31 >> 2) & 1u));
}

/* Pack 128 3-bit unsigned codes q128[0..127] into early-start SoA (w0, w1, w2).
 *   Chunk 0 (0..31):   (w0.x, w0.y, w0.z)
 *   Chunk 1 (32..63):  (w0.w, w1.x, w1.y)
 *   Chunk 2 (64..95):  (w1.z, w1.w, w2.x)
 *   Chunk 3 (96..127): (w2.y, w2.z, w2.w) */
static inline void moe_int3_pack_g128(const uint8_t q128[128], uint4& w0, uint4& w1, uint4& w2) {
    moe_int3_pack_chunk32(q128 +  0, w0.x, w0.y, w0.z);
    moe_int3_pack_chunk32(q128 + 32, w0.w, w1.x, w1.y);
    moe_int3_pack_chunk32(q128 + 64, w1.z, w1.w, w2.x);
    moe_int3_pack_chunk32(q128 + 96, w2.y, w2.z, w2.w);
}

/* ============================================================================
 * 5. Device-Side PLEQ4LM1 Unpack Helpers (for kernels_gdn_ple.cu & Track 28D)
 * ============================================================================ */

#ifdef __CUDACC__
__device__ __forceinline__ float ple_q4_e4m3_to_f32(uint8_t b) {
    const uint16_t pair = static_cast<uint16_t>(b);
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return __uint_as_float(out << 16);
}

template <bool SCALE_IS_FP16>
__device__ __forceinline__ float ple_q4_lm_load_scale(
    const void* __restrict__ scales,
    uint64_t row,
    uint32_t col,
    uint32_t row_dim)
{
    const uint64_t blk_idx = row * static_cast<uint64_t>(row_dim >> 5) + static_cast<uint64_t>(col >> 5);
    if constexpr (SCALE_IS_FP16) {
        return __half2float(static_cast<const __half*>(scales)[blk_idx]);
    } else {
        return ple_q4_e4m3_to_f32(static_cast<const uint8_t*>(scales)[blk_idx]);
    }
}

__device__ __forceinline__ uint32_t ple_q4_lm_extract_nibble(
    const uint8_t* __restrict__ codes,
    uint64_t row,
    uint32_t col,
    uint32_t row_dim)
{
    const uint64_t byte_idx = row * static_cast<uint64_t>(row_dim >> 1) + static_cast<uint64_t>(col >> 1);
    const uint8_t  packed   = codes[byte_idx];
    return (col & 1u) ? (static_cast<uint32_t>(packed) >> 4)
                      : (static_cast<uint32_t>(packed) & 0xFu);
}

/* Unpack one FP32 element (row, col) from PLEQ4LM1 codes + block-32 scales.
 * `lut16` holds pre-scaled codebook[i] * global_scale (e.g. __constant__ c_ple_q4_lut). */
template <bool SCALE_IS_FP16>
__device__ __forceinline__ float ple_q4_lm_dequant_elem(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scales,
    const float* __restrict__ lut16,
    uint64_t row,
    uint32_t col,
    uint32_t row_dim)
{
    const uint32_t nib = ple_q4_lm_extract_nibble(codes, row, col, row_dim);
    const float    sc  = ple_q4_lm_load_scale<SCALE_IS_FP16>(scales, row, col, row_dim);
    return lut16[nib] * sc;
}

/* Unpack two adjacent elements (2*pair_idx, 2*pair_idx+1) from a single code byte. */
template <bool SCALE_IS_FP16>
__device__ __forceinline__ float2 ple_q4_lm_dequant_pair(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scales,
    const float* __restrict__ lut16,
    uint64_t row,
    uint32_t pair_idx,
    uint32_t row_dim)
{
    const uint64_t byte_idx = row * static_cast<uint64_t>(row_dim >> 1) + static_cast<uint64_t>(pair_idx);
    const uint8_t  packed   = codes[byte_idx];
    const float    sc       = ple_q4_lm_load_scale<SCALE_IS_FP16>(scales, row, pair_idx << 1, row_dim);
    return make_float2(lut16[packed & 0xFu] * sc, lut16[packed >> 4] * sc);
}
#endif

/* ============================================================================
 * 6. C++ Kernel Launcher Declarations (kernels_moe_int3.cu & kernels_gdn_ple.cu)
 * ============================================================================ */

/* kernels_moe_int3.cu */
bool launch_rht16_sign_f32_to_f16_gsum128(
    __half* d_x_rot_f16,
    float* d_x_gsum128,
    const float* d_x_f32,
    uint32_t T,
    uint32_t H,
    uint32_t rht_seed,
    cudaStream_t stream);

bool launch_moe_int3_pack_active_experts(
    int32_t* d_active_exp,
    uint32_t* d_active_off,
    uint32_t* d_active_flats,
    uint32_t* d_n_active,
    const int32_t* d_selected,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    cudaStream_t stream);

bool launch_moe_int3_g128_gate_up_t1(
    float* d_mid,
    const __half* d_x_rot_f16,
    const float* d_x_gsum128,
    const int32_t* d_selected,
    const MoeInt3GuLayerPtrs& weights,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream);

bool launch_moe_int3_g128_gate_up_batch(
    float* d_mid,
    const __half* d_x_rot_f16,
    const float* d_x_gsum128,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const MoeInt3GuLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream);

bool launch_rht16_sign_f32_to_f16_gsum128_rows(
    __half* d_out_rot_f16,
    float* d_out_gsum128,
    const float* d_in_f32,
    uint32_t rows,
    uint32_t K,
    uint32_t rht_seed,
    cudaStream_t stream);

bool launch_moe_int3_g128_down_reduce_hc_t1(
    float* d_out,
    const __half* d_mid_rot_f16,
    const float* d_mid_gsum128,
    const int32_t* d_selected,
    const float* d_weights,
    const float* d_sh_out,
    const float* d_sh_gate_logit,
    const float* d_inj,
    const MoeInt3DownLayerPtrs& weights,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    uint32_t hc,
    cudaStream_t stream);

bool launch_moe_int3_g128_down_batch(
    float* d_part,
    const __half* d_mid_rot_f16,
    const float* d_mid_gsum128,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const float* d_weights,
    const MoeInt3DownLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    cudaStream_t stream);

bool launch_moe_int3_reduce_hc_batch(
    float* d_out,
    const float* d_part,
    const float* d_weights,
    const float* d_sh_out,
    const float* d_sh_gate_logit,
    const float* d_inj,
    uint32_t T,
    uint32_t NS,
    uint32_t H,
    uint32_t hc,
    cudaStream_t stream);

bool launch_moe_int3_g128_down_reduce_hc_batch(
    float* d_out,
    const __half* d_mid_rot_f16,
    const float* d_mid_gsum128,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const float* d_weights,
    const float* d_sh_out,
    const float* d_sh_gate_logit,
    const float* d_inj,
    const MoeInt3DownLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    uint32_t hc,
    cudaStream_t stream);

/* kernels_gdn_ple.cu (PLE Q4 Lloyd-Max LUT setter + format-generalized _v2 launchers) */
cudaError_t qwen4_ple_q4_upload_lut(const float codebook[16], float global_scale);

void launch_ple_hash_gather_decode_v2(
    int ple_fmt, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const void* ple_scales, const DecodeControl* ctrl,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t row_dim, int32_t ple_eos_id,
    cudaStream_t stream);

void launch_ple_hash_gather_batch_v2(
    int ple_fmt, uint64_t* d_row_ids, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const void* ple_scales, const int32_t* d_tokens,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t n_heads,
    uint32_t row_dim, int32_t ple_eos_id,
    int32_t* s0, int32_t* s1, int32_t* s2, cudaStream_t stream);

void launch_ple_hash_gather_batch_decode_v2(
    int ple_fmt, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const void* ple_scales, const BatchDecodeControl* bctrl,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t B, uint32_t prev_stride, uint32_t ngram_size, uint32_t heads_per_ngram,
    uint32_t row_dim, int32_t ple_eos_id, cudaStream_t stream);

/* ============================================================================
 * 7. DENSEW4R1: B16-RHT + H2-GPTQ NVFP4 Dense Projection Sidecar Contract
 * ============================================================================ */

static constexpr char     DENSE_RHT_NVFP4_MAGIC[8]     = {'D','E','N','S','E','W','4','R'};
static constexpr uint32_t DENSE_RHT_NVFP4_VERSION      = 1u;
static constexpr uint32_t DENSE_RHT_NVFP4_HEADER_SIZE  = 256u;
static constexpr uint64_t DENSE_RHT_NVFP4_DIR_OFFSET   = 256ull;
static constexpr uint64_t DENSE_RHT_NVFP4_DATA_ALIGN   = 4096ull;
static constexpr uint32_t DENSE_RHT_NVFP4_RHT_BLOCK    = 16u;
static constexpr uint32_t DENSE_RHT_NVFP4_RHT_SEED     = 0xCAFEBABEu;
static constexpr uint32_t DENSE_RHT_EFLAG_ROTATED      = (1u << 0);

enum DenseRhtProjKind : uint32_t {
    DENSE_RHT_GDN_QKV      = 1u,
    DENSE_RHT_GDN_Z        = 2u,
    DENSE_RHT_GDN_OUT      = 3u,
    DENSE_RHT_QSA_Q        = 4u,
    DENSE_RHT_QSA_O        = 5u,
    DENSE_RHT_SH_GATE      = 6u,
    DENSE_RHT_SH_UP        = 7u,
    DENSE_RHT_SH_DOWN      = 8u,
    DENSE_RHT_HC_ATTN_DOWN = 9u,
    DENSE_RHT_HC_ATTN_UP   = 10u,
    DENSE_RHT_HC_MLP_DOWN  = 11u,
    DENSE_RHT_HC_MLP_UP    = 12u,
};

struct __attribute__((packed)) DenseRhtNvfp4Header {
    char     magic[8];      /*   0: "DENSEW4R" */
    uint32_t version;       /*   8: 1 */
    uint32_t num_layers;    /*  12: 40 */
    uint32_t num_entries;   /*  16: number of DenseRhtEntry records */
    uint32_t rht_block;     /*  20: 16 */
    uint32_t rht_seed;      /*  24: 0xCAFEBABEu */
    uint32_t flags;         /*  28: 0 */
    uint64_t dir_offset;    /*  32: 256 */
    uint64_t data_offset;   /*  40: align_up(256 + num_entries * 64, 4096) */
    uint64_t file_size;     /*  48: exact total file size in bytes */
    uint32_t sample_crc32;  /*  56: CRC32 over payload sample */
    uint32_t header_crc32;  /*  60: IEEE CRC32 of header bytes [0..59] + directory [dir_offset..+num_entries*64) */
    uint8_t  reserved[192]; /*  64..255 */
};

static_assert(sizeof(DenseRhtNvfp4Header) == 256, "DenseRhtNvfp4Header must be 256 bytes");
static_assert(offsetof(DenseRhtNvfp4Header, header_crc32) == 60, "DenseRhtNvfp4Header::header_crc32 must be at offset 60");

struct __attribute__((packed)) DenseRhtEntry {
    uint32_t layer_id;         /*  0: model layer index [0, num_layers) */
    uint32_t proj_kind;        /*  4: DenseRhtProjKind (1..12) */
    uint32_t N;                /*  8: output features */
    uint32_t K;                /* 12: input features (multiple of 16) */
    uint32_t flags;            /* 16: bit 0 = rht_rotated */
    float    global_scale;     /* 20: FP32 global scalar multiplier */
    uint64_t data_rel_offset;  /* 24: byte offset relative to hdr.data_offset ([N, K/2] packed E2M1) */
    uint64_t scale_rel_offset; /* 32: byte offset relative to hdr.data_offset ([N, K/16] row-major UE4M3) */
    uint64_t data_bytes;       /* 40: N * (K / 2) */
    uint64_t scale_bytes;      /* 48: N * (K / 16) */
    uint64_t reserved;         /* 56: 0 */
};

static_assert(sizeof(DenseRhtEntry) == 64, "DenseRhtEntry must be 64 bytes");
static_assert(offsetof(DenseRhtEntry, data_rel_offset) == 24, "DenseRhtEntry::data_rel_offset must be at offset 24");

/* Per-projection device pointers resolved from a DENSEW4R1 payload buffer. */
struct DenseRhtWeightPtrs {
    const uint8_t* w_data;       /* [N, K/2] row-major packed adjacent-nibble E2M1 */
    const uint8_t* w_scale;      /* [N, K/16] row-major linear UE4M3 block-16 scales */
    const uint2*   w_sf_T;       /* Optional pre-transposed [K/128, N] uint2 for 1-term OMMA.SF prefill */
    float          global_scale; /* FP32 global multiplier */
    uint32_t       N;
    uint32_t       K;
    uint32_t       flags;        /* bit 0 = rht_rotated */
    bool           ready;
};

static inline uint64_t dense_rht_nvfp4_align_up(uint64_t x, uint64_t align) {
    return (x + align - 1ull) & ~(align - 1ull);
}

static inline uint64_t dense_rht_nvfp4_expected_data_offset(uint32_t num_entries) {
    return dense_rht_nvfp4_align_up(
        DENSE_RHT_NVFP4_DIR_OFFSET + static_cast<uint64_t>(num_entries) * sizeof(DenseRhtEntry),
        DENSE_RHT_NVFP4_DATA_ALIGN);
}

static inline uint32_t dense_rht_nvfp4_compute_header_crc32(
    const DenseRhtNvfp4Header& h,
    const DenseRhtEntry* entries)
{
    uint32_t crc = sidecar_crc32(&h, offsetof(DenseRhtNvfp4Header, header_crc32));
    if (entries != nullptr && h.num_entries > 0u) {
        crc = sidecar_crc32_update(crc, entries, static_cast<size_t>(h.num_entries) * sizeof(DenseRhtEntry));
    }
    return crc;
}

static inline bool validate_dense_rht_nvfp4_header(
    const DenseRhtNvfp4Header& h,
    const DenseRhtEntry* entries,
    uint64_t actual_file_size = 0ull,
    uint32_t expect_layers = 0u)
{
    if (memcmp(h.magic, DENSE_RHT_NVFP4_MAGIC, 8) != 0) return false;
    if (h.version != DENSE_RHT_NVFP4_VERSION) return false;
    if (h.num_layers == 0u || h.num_entries == 0u) return false;
    if (h.rht_block != DENSE_RHT_NVFP4_RHT_BLOCK) return false;
    if (h.dir_offset != DENSE_RHT_NVFP4_DIR_OFFSET) return false;
    if (expect_layers != 0u && h.num_layers != expect_layers) return false;
    const uint64_t min_data_off = dense_rht_nvfp4_expected_data_offset(h.num_entries);
    if (h.data_offset < min_data_off || (h.data_offset & (DENSE_RHT_NVFP4_DATA_ALIGN - 1ull)) != 0ull) return false;
    if (h.file_size < h.data_offset) return false;
    if (actual_file_size != 0ull && actual_file_size != h.file_size) return false;
    if (entries == nullptr) return false;
    if (h.header_crc32 != dense_rht_nvfp4_compute_header_crc32(h, entries)) return false;

    const uint64_t payload_bytes = h.file_size - h.data_offset;
    for (uint32_t i = 0u; i < h.num_entries; ++i) {
        const DenseRhtEntry& e = entries[i];
        if (e.layer_id >= h.num_layers) return false;
        if (e.proj_kind < static_cast<uint32_t>(DENSE_RHT_GDN_QKV) ||
            e.proj_kind > static_cast<uint32_t>(DENSE_RHT_HC_MLP_UP)) return false;
        if (e.N == 0u || e.K == 0u || (e.K & 15u) != 0u) return false;
        const uint64_t exp_dbytes = static_cast<uint64_t>(e.N) * static_cast<uint64_t>(e.K >> 1);
        const uint64_t exp_sbytes = static_cast<uint64_t>(e.N) * static_cast<uint64_t>(e.K >> 4);
        if (e.data_bytes != exp_dbytes || e.scale_bytes != exp_sbytes) return false;
        if ((e.data_rel_offset & 15ull) != 0ull) return false;
        if (e.data_rel_offset > payload_bytes || e.data_bytes > payload_bytes - e.data_rel_offset) return false;
        if (e.scale_rel_offset > payload_bytes || e.scale_bytes > payload_bytes - e.scale_rel_offset) return false;
    }
    return true;
}

static inline const DenseRhtEntry* dense_rht_find_entry(
    const DenseRhtEntry* entries,
    uint32_t num_entries,
    uint32_t layer_id,
    uint32_t proj_kind)
{
    if (entries == nullptr) return nullptr;
    for (uint32_t i = 0u; i < num_entries; ++i) {
        if (entries[i].layer_id == layer_id && entries[i].proj_kind == proj_kind) {
            return &entries[i];
        }
    }
    return nullptr;
}

static inline DenseRhtWeightPtrs dense_rht_weight_ptrs_from_entry(
    const void* payload_base,
    const DenseRhtEntry& e)
{
    DenseRhtWeightPtrs ptrs{};
    if (payload_base == nullptr || e.N == 0u || e.K == 0u || (e.K & 15u) != 0u) return ptrs;
    const uint8_t* base = static_cast<const uint8_t*>(payload_base);
    ptrs.w_data       = base + e.data_rel_offset;
    ptrs.w_scale      = base + e.scale_rel_offset;
    ptrs.w_sf_T       = nullptr;
    ptrs.global_scale = e.global_scale;
    ptrs.N            = e.N;
    ptrs.K            = e.K;
    ptrs.flags        = e.flags;
    ptrs.ready        = true;
    return ptrs;
}

} /* namespace qwen4 */
