#pragma once
/*
 * Header-Only Image Decoder & Base64 / Data-URI Parser
 * for Sparkles Serving Engine.
 *
 * Supported formats (auto-detected by magic bytes, decoded to 8-bit RGB):
 *   - PNG  (RFC 2083 + RFC 1950 zlib + RFC 1951 deflate: stored/fixed/dynamic,
 *           filters 0..4, color types 0/2/3/4/6, bit depths 1/2/4/8/16,
 *           non-interlaced + Adam7 interlaced)
 *   - JPEG (ITU-T T.81: SOF0 Baseline, SOF1 Extended, SOF2 Progressive,
 *           1-comp Grayscale & 3-comp YCbCr/RGB, 4:4:4/4:2:2/4:2:0/4:4:0/4:1:1
 *           with fancy triangle chroma upsampling, DRI/RSTn restart markers)
 *   - Static WebP (optional system libwebp.so.7 on Linux)
 *   - BMP  (24-bit and 32-bit uncompressed BI_RGB, bottom-up & top-down)
 *   - PPM  (P6 binary 8-bit / 16-bit RGB)
 *
 * All dimension and pixel limits are validated BEFORE allocating output or
 * working pixel/coefficient buffers to prevent OOM and zip-bomb DoS attacks.
 */

#if defined(__linux__)
#include <dlfcn.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace sparkles {

/* ============================================================================
 * 1. Base64 & Data URI Parsing
 * ============================================================================ */

namespace detail {

inline bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline int8_t b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return static_cast<int8_t>(c - 'A');
    if (c >= 'a' && c <= 'z') return static_cast<int8_t>(c - 'a' + 26);
    if (c >= '0' && c <= '9') return static_cast<int8_t>(c - '0' + 52);
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

inline bool check_image_dims(uint32_t w, uint32_t h,
                             uint32_t max_dim, uint64_t max_pixels,
                             std::string& err) {
    if (w == 0u || h == 0u) {
        err = "image has zero width or height";
        return false;
    }
    if (w > max_dim || h > max_dim) {
        err = "image dimension exceeds max_dim limit";
        return false;
    }
    const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    if (pixels > max_pixels) {
        err = "image pixel count exceeds max_pixels limit";
        return false;
    }
    if (pixels > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / 3u)) {
        err = "image pixel count overflows address space";
        return false;
    }
    return true;
}

inline uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8u) | p[1]);
}

inline uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u)  |
           static_cast<uint32_t>(p[3]);
}

inline uint16_t read_le16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8u));
}

inline uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])         |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u)|
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint8_t clamp_u8(int64_t v) {
    if (v <= 0) return 0u;
    if (v >= 255) return 255u;
    return static_cast<uint8_t>(v);
}

/* ============================================================================
 * 2. RFC 1950 Zlib + RFC 1951 Deflate Decompressor
 * ============================================================================ */

struct ZlibBitReader {
    const uint8_t* data     = nullptr;
    size_t         len      = 0u;
    size_t         pos      = 0u;
    uint64_t       bitbuf   = 0ull;
    int            bitcount = 0;

    void refill() {
        while (bitcount <= 56 && pos < len) {
            bitbuf |= static_cast<uint64_t>(data[pos++]) << bitcount;
            bitcount += 8;
        }
    }

    bool read_bits(int n, uint32_t& out) {
        if (n == 0) {
            out = 0u;
            return true;
        }
        if (bitcount < n) refill();
        if (bitcount < n) return false;
        out = static_cast<uint32_t>(bitbuf & ((1ull << n) - 1ull));
        bitbuf >>= n;
        bitcount -= n;
        return true;
    }

    void align_byte() {
        const int discard = bitcount & 7;
        bitbuf >>= discard;
        bitcount -= discard;
    }

    bool read_aligned_byte(uint8_t& out) {
        if (bitcount >= 8) {
            out = static_cast<uint8_t>(bitbuf & 0xFFu);
            bitbuf >>= 8;
            bitcount -= 8;
            return true;
        }
        if (pos >= len) return false;
        out = data[pos++];
        return true;
    }

    bool read_aligned_bytes(uint8_t* dst, size_t n) {
        size_t i = 0u;
        while (i < n && bitcount >= 8) {
            dst[i++] = static_cast<uint8_t>(bitbuf & 0xFFu);
            bitbuf >>= 8;
            bitcount -= 8;
        }
        const size_t rem = n - i;
        if (rem > 0u) {
            if (rem > len - pos) return false;
            std::memcpy(dst + i, data + pos, rem);
            pos += rem;
        }
        return true;
    }
};

struct DeflateHuff {
    static constexpr int MAX_BITS = 15;
    static constexpr int FAST_BITS = 9;
    static constexpr int FAST_SIZE = 1 << FAST_BITS;
    static constexpr int MAX_SYMS = 288;

    /* fast[bits]: low 12 bits = symbol, high 4 bits = length (0 = slow path / invalid) */
    uint16_t fast[FAST_SIZE]{};
    int      count[MAX_BITS + 1]{};
    int      first_code[MAX_BITS + 1]{};
    int      first_sym[MAX_BITS + 1]{};
    uint16_t syms[MAX_SYMS]{};
    int      max_len = 0;

    static uint32_t bit_reverse(uint32_t v, int bits) {
        uint32_t r = 0u;
        for (int i = 0; i < bits; ++i) {
            r = (r << 1u) | (v & 1u);
            v >>= 1u;
        }
        return r;
    }

    bool build(const uint8_t* lengths, int num_syms, bool allow_empty = false) {
        if (num_syms <= 0 || num_syms > MAX_SYMS) return false;
        std::memset(fast, 0, sizeof(fast));
        std::memset(count, 0, sizeof(count));
        max_len = 0;

        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] > MAX_BITS) return false;
            if (lengths[i] > 0) {
                count[lengths[i]]++;
                if (lengths[i] > max_len) max_len = lengths[i];
            }
        }
        if (max_len == 0) {
            return allow_empty;
        }

        int left = 1;
        int code = 0;
        int offs[MAX_BITS + 1]{};
        int sym_off = 0;
        for (int len = 1; len <= MAX_BITS; ++len) {
            left <<= 1;
            left -= count[len];
            if (left < 0) return false; /* Oversubscribed Huffman tree */
            first_code[len] = code;
            first_sym[len] = sym_off;
            offs[len] = sym_off;
            sym_off += count[len];
            code = (code + count[len]) << 1;
        }

        /* Complete tree check: allow single-symbol degenerate tree (left == 1 at max_len == 1)
         * or any under-subscribed distance tree when allow_empty is true. */
        if (left != 0 && !allow_empty) {
            if (!(sym_off == 1 && max_len == 1)) {
                return false;
            }
        }

        for (int i = 0; i < num_syms; ++i) {
            const int len = lengths[i];
            if (len > 0) {
                syms[offs[len]++] = static_cast<uint16_t>(i);
            }
        }

        /* Populate 9-bit LSB-first fast lookup table */
        for (int len = 1; len <= std::min(max_len, FAST_BITS); ++len) {
            const int cnt = count[len];
            for (int i = 0; i < cnt; ++i) {
                const uint32_t canon = static_cast<uint32_t>(first_code[len] + i);
                const uint32_t rev = bit_reverse(canon, len);
                const uint16_t entry = static_cast<uint16_t>(
                    (static_cast<uint16_t>(len) << 12u) | syms[first_sym[len] + i]);
                const uint32_t step = 1u << len;
                for (uint32_t fill = rev; fill < static_cast<uint32_t>(FAST_SIZE); fill += step) {
                    fast[fill] = entry;
                }
            }
        }
        return true;
    }

    bool decode(ZlibBitReader& br, uint32_t& out_sym) const {
        if (max_len == 0) return false;
        if (br.bitcount < max_len) br.refill();

        const uint16_t f = fast[br.bitbuf & (FAST_SIZE - 1)];
        if (f != 0u) {
            const int len = static_cast<int>(f >> 12u);
            if (br.bitcount < len) return false;
            br.bitbuf >>= len;
            br.bitcount -= len;
            out_sym = static_cast<uint32_t>(f & 0x0FFFu);
            return true;
        }

        /* Slow path for code lengths > FAST_BITS */
        int code = 0;
        for (int len = 1; len <= max_len; ++len) {
            if (br.bitcount < 1) {
                br.refill();
                if (br.bitcount < 1) return false;
            }
            code = (code << 1) | static_cast<int>(br.bitbuf & 1ull);
            br.bitbuf >>= 1;
            br.bitcount -= 1;
            const int diff = code - first_code[len];
            if (diff >= 0 && diff < count[len]) {
                out_sym = syms[first_sym[len] + diff];
                return true;
            }
        }
        return false;
    }
};

inline uint32_t adler32(const uint8_t* data, size_t len) {
    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    size_t i = 0u;
    while (i < len) {
        const size_t chunk = std::min<size_t>(len - i, 5552u);
        for (size_t j = 0u; j < chunk; ++j) {
            s1 += data[i + j];
            s2 += s1;
        }
        s1 %= 65521u;
        s2 %= 65521u;
        i += chunk;
    }
    return (s2 << 16u) | s1;
}

inline bool inflate_zlib(const uint8_t* src, size_t src_len,
                         size_t expected_out_size, size_t max_out_size,
                         std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    if (src_len < 6u) {
        err = "zlib stream truncated";
        return false;
    }
    const uint8_t cmf = src[0];
    const uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u) {
        err = "unsupported zlib compression method";
        return false;
    }
    if ((cmf >> 4u) > 7u) {
        err = "invalid zlib window size";
        return false;
    }
    if (((static_cast<uint32_t>(cmf) << 8u) | flg) % 31u != 0u) {
        err = "invalid zlib header checksum";
        return false;
    }
    if ((flg & 0x20u) != 0u) {
        err = "unsupported zlib preset dictionary";
        return false;
    }

    if (expected_out_size <= max_out_size) {
        out.reserve(expected_out_size);
    }

    ZlibBitReader br{};
    br.data = src + 2u;
    br.len  = src_len - 2u;
    br.pos  = 0u;

    static constexpr uint16_t kLenBase[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static constexpr uint8_t kLenExtra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static constexpr uint16_t kDistBase[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static constexpr uint8_t kDistExtra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static constexpr uint8_t kCodeLenOrder[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    DeflateHuff fixed_lit{}, fixed_dist{};
    bool fixed_built = false;

    uint32_t bfinal = 0u;
    do {
        uint32_t btype = 0u;
        if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) {
            err = "deflate stream truncated in block header";
            return false;
        }
        if (btype == 0u) {
            /* Stored (uncompressed) block */
            br.align_byte();
            uint8_t hdr[4]{};
            if (!br.read_aligned_bytes(hdr, 4u)) {
                err = "deflate stored block header truncated";
                return false;
            }
            const uint16_t blen = read_le16(hdr);
            const uint16_t nlen = read_le16(hdr + 2);
            if (static_cast<uint16_t>(blen ^ 0xFFFFu) != nlen) {
                err = "deflate stored block length complement mismatch";
                return false;
            }
            if (blen > max_out_size - out.size()) {
                err = "deflate output exceeds maximum allowed size";
                return false;
            }
            const size_t old_sz = out.size();
            out.resize(old_sz + blen);
            if (blen > 0u && !br.read_aligned_bytes(out.data() + old_sz, blen)) {
                err = "deflate stored block payload truncated";
                return false;
            }
        } else if (btype == 1u || btype == 2u) {
            DeflateHuff dyn_lit{}, dyn_dist{};
            const DeflateHuff* lit_tbl = nullptr;
            const DeflateHuff* dist_tbl = nullptr;

            if (btype == 1u) {
                if (!fixed_built) {
                    uint8_t ll[288];
                    for (int i = 0; i <= 143; ++i) ll[i] = 8u;
                    for (int i = 144; i <= 255; ++i) ll[i] = 9u;
                    for (int i = 256; i <= 279; ++i) ll[i] = 7u;
                    for (int i = 280; i <= 287; ++i) ll[i] = 8u;
                    uint8_t dl[32];
                    for (int i = 0; i < 32; ++i) dl[i] = 5u;
                    fixed_lit.build(ll, 288, false);
                    fixed_dist.build(dl, 32, false);
                    fixed_built = true;
                }
                lit_tbl = &fixed_lit;
                dist_tbl = &fixed_dist;
            } else {
                uint32_t hlit_r = 0u, hdist_r = 0u, hclen_r = 0u;
                if (!br.read_bits(5, hlit_r) || !br.read_bits(5, hdist_r) || !br.read_bits(4, hclen_r)) {
                    err = "deflate dynamic header truncated";
                    return false;
                }
                const int hlit = static_cast<int>(hlit_r) + 257;
                const int hdist = static_cast<int>(hdist_r) + 1;
                const int hclen = static_cast<int>(hclen_r) + 4;
                if (hlit > 286 || hdist > 30) {
                    err = "deflate dynamic tree counts out of range";
                    return false;
                }
                uint8_t cl_lens[19]{};
                for (int i = 0; i < hclen; ++i) {
                    uint32_t v = 0u;
                    if (!br.read_bits(3, v)) {
                        err = "deflate code-length table truncated";
                        return false;
                    }
                    cl_lens[kCodeLenOrder[i]] = static_cast<uint8_t>(v);
                }
                DeflateHuff cl_huff{};
                if (!cl_huff.build(cl_lens, 19, false)) {
                    err = "invalid deflate code-length Huffman tree";
                    return false;
                }
                uint8_t lengths[286 + 30]{};
                const int total = hlit + hdist;
                int idx = 0;
                while (idx < total) {
                    uint32_t sym = 0u;
                    if (!cl_huff.decode(br, sym)) {
                        err = "deflate code-length decode failed";
                        return false;
                    }
                    if (sym < 16u) {
                        lengths[idx++] = static_cast<uint8_t>(sym);
                    } else if (sym == 16u) {
                        if (idx == 0) {
                            err = "deflate repeat-previous with no previous length";
                            return false;
                        }
                        uint32_t extra = 0u;
                        if (!br.read_bits(2, extra)) {
                            err = "deflate code-length repeat truncated";
                            return false;
                        }
                        const int rep = static_cast<int>(extra) + 3;
                        if (idx + rep > total) {
                            err = "deflate code-length repeat overflows table";
                            return false;
                        }
                        const uint8_t prev = lengths[idx - 1];
                        for (int r = 0; r < rep; ++r) lengths[idx++] = prev;
                    } else if (sym == 17u) {
                        uint32_t extra = 0u;
                        if (!br.read_bits(3, extra)) {
                            err = "deflate zero-repeat truncated";
                            return false;
                        }
                        const int rep = static_cast<int>(extra) + 3;
                        if (idx + rep > total) {
                            err = "deflate zero-repeat overflows table";
                            return false;
                        }
                        for (int r = 0; r < rep; ++r) lengths[idx++] = 0u;
                    } else if (sym == 18u) {
                        uint32_t extra = 0u;
                        if (!br.read_bits(7, extra)) {
                            err = "deflate long zero-repeat truncated";
                            return false;
                        }
                        const int rep = static_cast<int>(extra) + 11;
                        if (idx + rep > total) {
                            err = "deflate long zero-repeat overflows table";
                            return false;
                        }
                        for (int r = 0; r < rep; ++r) lengths[idx++] = 0u;
                    } else {
                        err = "invalid deflate code-length symbol";
                        return false;
                    }
                }
                if (lengths[256] == 0u) {
                    err = "deflate dynamic tree missing end-of-block symbol";
                    return false;
                }
                if (!dyn_lit.build(lengths, hlit, false) ||
                    !dyn_dist.build(lengths + hlit, hdist, true)) {
                    err = "invalid deflate dynamic Huffman tree";
                    return false;
                }
                lit_tbl = &dyn_lit;
                dist_tbl = &dyn_dist;
            }

            /* Decode symbols until EOB (256) */
            for (;;) {
                uint32_t sym = 0u;
                if (!lit_tbl->decode(br, sym)) {
                    err = "deflate literal/length decode error";
                    return false;
                }
                if (sym < 256u) {
                    if (out.size() >= max_out_size) {
                        err = "deflate output exceeds maximum allowed size";
                        return false;
                    }
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256u) {
                    break;
                } else if (sym <= 285u) {
                    const uint32_t li = sym - 257u;
                    uint32_t lextra = 0u;
                    if (kLenExtra[li] > 0u && !br.read_bits(kLenExtra[li], lextra)) {
                        err = "deflate length extra bits truncated";
                        return false;
                    }
                    const size_t match_len = static_cast<size_t>(kLenBase[li]) + lextra;

                    uint32_t dsym = 0u;
                    if (!dist_tbl->decode(br, dsym) || dsym >= 30u) {
                        err = "deflate invalid distance symbol";
                        return false;
                    }
                    uint32_t dextra = 0u;
                    if (kDistExtra[dsym] > 0u && !br.read_bits(kDistExtra[dsym], dextra)) {
                        err = "deflate distance extra bits truncated";
                        return false;
                    }
                    const size_t dist = static_cast<size_t>(kDistBase[dsym]) + dextra;
                    if (dist == 0u || dist > out.size()) {
                        err = "deflate back-reference distance out of bounds";
                        return false;
                    }
                    if (match_len > max_out_size - out.size()) {
                        err = "deflate match exceeds maximum allowed size";
                        return false;
                    }
                    const size_t old_sz = out.size();
                    out.resize(old_sz + match_len);
                    uint8_t* dst_p = out.data() + old_sz;
                    const uint8_t* src_p = dst_p - dist;
                    for (size_t k = 0u; k < match_len; ++k) {
                        dst_p[k] = src_p[k];
                    }
                } else {
                    err = "invalid deflate length symbol";
                    return false;
                }
            }
        } else {
            err = "invalid deflate block type 3";
            return false;
        }
    } while (!bfinal);

    /* Verify 4-byte big-endian Adler-32 trailer */
    br.align_byte();
    uint8_t trailer[4]{};
    if (!br.read_aligned_bytes(trailer, 4u)) {
        err = "zlib Adler-32 trailer truncated";
        return false;
    }
    const uint32_t expected_adler = read_be32(trailer);
    const uint32_t actual_adler = adler32(out.data(), out.size());
    if (actual_adler != expected_adler) {
        err = "zlib Adler-32 checksum mismatch";
        return false;
    }
    return true;
}

/* ============================================================================
 * 3. PNG Decoder (RFC 2083)
 * ============================================================================ */

inline uint8_t paeth_predictor(int a, int b, int c) {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

inline bool decode_png_rgb(const uint8_t* data, size_t len,
                           uint32_t& out_w, uint32_t& out_h,
                           std::vector<uint8_t>& out_rgb,
                           std::string& err,
                           uint32_t max_dim, uint64_t max_pixels) {
    static constexpr uint8_t kSig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    if (len < 8u || std::memcmp(data, kSig, 8u) != 0) {
        err = "invalid PNG signature";
        return false;
    }

    bool     have_ihdr   = false;
    bool     have_plte   = false;
    bool     have_iend   = false;
    uint32_t w           = 0u;
    uint32_t h           = 0u;
    uint8_t  bit_depth   = 0u;
    uint8_t  color_type  = 0u;
    uint8_t  interlace   = 0u;

    std::array<uint8_t, 256 * 3> palette{};
    uint32_t palette_entries = 0u;
    std::vector<uint8_t> idat;

    size_t pos = 8u;
    while (pos < len) {
        if (len - pos < 12u) {
            err = "PNG chunk header truncated";
            return false;
        }
        const uint32_t chunk_len = read_be32(data + pos);
        if (chunk_len > 0x7FFFFFFFu || static_cast<size_t>(chunk_len) > (len - pos - 12u)) {
            err = "PNG chunk length out of bounds";
            return false;
        }
        const uint8_t* ctype = data + pos + 4u;
        const uint8_t* cdata = data + pos + 8u;
        pos += 12u + static_cast<size_t>(chunk_len);

        if (std::memcmp(ctype, "IHDR", 4u) == 0) {
            if (have_ihdr || chunk_len != 13u) {
                err = "invalid or duplicate PNG IHDR chunk";
                return false;
            }
            w          = read_be32(cdata);
            h          = read_be32(cdata + 4u);
            bit_depth  = cdata[8];
            color_type = cdata[9];
            const uint8_t comp   = cdata[10];
            const uint8_t filt   = cdata[11];
            interlace            = cdata[12];

            if (!check_image_dims(w, h, max_dim, max_pixels, err)) return false;
            if (comp != 0u || filt != 0u || interlace > 1u) {
                err = "unsupported PNG compression/filter/interlace mode";
                return false;
            }
            bool valid_fmt = false;
            switch (color_type) {
                case 0u: valid_fmt = (bit_depth == 1u || bit_depth == 2u || bit_depth == 4u || bit_depth == 8u || bit_depth == 16u); break;
                case 2u: valid_fmt = (bit_depth == 8u || bit_depth == 16u); break;
                case 3u: valid_fmt = (bit_depth == 1u || bit_depth == 2u || bit_depth == 4u || bit_depth == 8u); break;
                case 4u: valid_fmt = (bit_depth == 8u || bit_depth == 16u); break;
                case 6u: valid_fmt = (bit_depth == 8u || bit_depth == 16u); break;
                default: valid_fmt = false; break;
            }
            if (!valid_fmt) {
                err = "unsupported PNG color_type / bit_depth combination";
                return false;
            }
            have_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4u) == 0) {
            if (!have_ihdr) {
                err = "PNG PLTE before IHDR";
                return false;
            }
            if (chunk_len == 0u || (chunk_len % 3u) != 0u || chunk_len > 768u) {
                err = "invalid PNG PLTE chunk length";
                return false;
            }
            palette_entries = chunk_len / 3u;
            std::memcpy(palette.data(), cdata, chunk_len);
            have_plte = true;
        } else if (std::memcmp(ctype, "IDAT", 4u) == 0) {
            if (!have_ihdr) {
                err = "PNG IDAT before IHDR";
                return false;
            }
            idat.insert(idat.end(), cdata, cdata + chunk_len);
        } else if (std::memcmp(ctype, "IEND", 4u) == 0) {
            have_iend = true;
            break;
        } else {
            if (!have_ihdr) {
                err = "PNG missing initial IHDR chunk";
                return false;
            }
        }
    }

    if (!have_ihdr || !have_iend || idat.empty()) {
        err = "PNG missing required IHDR/IDAT/IEND chunks";
        return false;
    }
    if (color_type == 3u && !have_plte) {
        err = "indexed PNG missing PLTE chunk";
        return false;
    }

    uint32_t channels = 1u;
    switch (color_type) {
        case 0u: channels = 1u; break;
        case 2u: channels = 3u; break;
        case 3u: channels = 1u; break;
        case 4u: channels = 2u; break;
        case 6u: channels = 4u; break;
        default: break;
    }
    const uint64_t bpp_bits = static_cast<uint64_t>(channels) * bit_depth;
    const size_t filter_bpp = static_cast<size_t>(std::max<uint64_t>(1ull, (bpp_bits + 7ull) / 8ull));

    static constexpr uint32_t kAdam7X0[7] = {0, 4, 0, 2, 0, 1, 0};
    static constexpr uint32_t kAdam7DX[7] = {8, 8, 4, 4, 2, 2, 1};
    static constexpr uint32_t kAdam7Y0[7] = {0, 0, 4, 0, 2, 0, 1};
    static constexpr uint32_t kAdam7DY[7] = {8, 8, 8, 4, 4, 2, 2};

    const int num_passes = (interlace == 1u) ? 7 : 1;
    uint64_t expected_raw_u64 = 0ull;
    for (int p = 0; p < num_passes; ++p) {
        const uint32_t pw = (interlace == 1u)
            ? ((w > kAdam7X0[p]) ? (w - kAdam7X0[p] + kAdam7DX[p] - 1u) / kAdam7DX[p] : 0u)
            : w;
        const uint32_t ph = (interlace == 1u)
            ? ((h > kAdam7Y0[p]) ? (h - kAdam7Y0[p] + kAdam7DY[p] - 1u) / kAdam7DY[p] : 0u)
            : h;
        if (pw == 0u || ph == 0u) continue;
        const uint64_t row_bytes = (static_cast<uint64_t>(pw) * bpp_bits + 7ull) / 8ull;
        expected_raw_u64 += static_cast<uint64_t>(ph) * (1ull + row_bytes);
    }
    const uint64_t raw_limit = max_pixels * 8ull + static_cast<uint64_t>(max_dim) * 8ull + 65536ull;
    if (expected_raw_u64 > raw_limit ||
        expected_raw_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        err = "PNG uncompressed scanline size exceeds safety limit";
        return false;
    }
    const size_t expected_raw = static_cast<size_t>(expected_raw_u64);

    std::vector<uint8_t> raw;
    if (!inflate_zlib(idat.data(), idat.size(), expected_raw, expected_raw, raw, err)) {
        return false;
    }
    if (raw.size() != expected_raw) {
        err = "PNG decompressed data length mismatch";
        return false;
    }

    out_rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    std::vector<uint8_t> prev_row;
    std::vector<uint8_t> cur_row;

    size_t raw_off = 0u;
    for (int p = 0; p < num_passes; ++p) {
        const uint32_t x0 = (interlace == 1u) ? kAdam7X0[p] : 0u;
        const uint32_t dx = (interlace == 1u) ? kAdam7DX[p] : 1u;
        const uint32_t y0 = (interlace == 1u) ? kAdam7Y0[p] : 0u;
        const uint32_t dy = (interlace == 1u) ? kAdam7DY[p] : 1u;

        const uint32_t pw = (w > x0) ? (w - x0 + dx - 1u) / dx : 0u;
        const uint32_t ph = (h > y0) ? (h - y0 + dy - 1u) / dy : 0u;
        if (pw == 0u || ph == 0u) continue;

        const size_t row_bytes = static_cast<size_t>((static_cast<uint64_t>(pw) * bpp_bits + 7ull) / 8ull);
        prev_row.assign(row_bytes, 0u);
        cur_row.resize(row_bytes);

        for (uint32_t py = 0u; py < ph; ++py) {
            const uint8_t filter = raw[raw_off++];
            const uint8_t* src_row = raw.data() + raw_off;
            raw_off += row_bytes;

            switch (filter) {
                case 0u:
                    std::memcpy(cur_row.data(), src_row, row_bytes);
                    break;
                case 1u:
                    for (size_t i = 0u; i < row_bytes; ++i) {
                        const uint8_t a = (i >= filter_bpp) ? cur_row[i - filter_bpp] : 0u;
                        cur_row[i] = static_cast<uint8_t>(src_row[i] + a);
                    }
                    break;
                case 2u:
                    for (size_t i = 0u; i < row_bytes; ++i) {
                        cur_row[i] = static_cast<uint8_t>(src_row[i] + prev_row[i]);
                    }
                    break;
                case 3u:
                    for (size_t i = 0u; i < row_bytes; ++i) {
                        const int a = (i >= filter_bpp) ? cur_row[i - filter_bpp] : 0;
                        const int b = prev_row[i];
                        cur_row[i] = static_cast<uint8_t>(src_row[i] + ((a + b) >> 1));
                    }
                    break;
                case 4u:
                    for (size_t i = 0u; i < row_bytes; ++i) {
                        const int a = (i >= filter_bpp) ? cur_row[i - filter_bpp] : 0;
                        const int b = prev_row[i];
                        const int c = (i >= filter_bpp) ? prev_row[i - filter_bpp] : 0;
                        cur_row[i] = static_cast<uint8_t>(src_row[i] + paeth_predictor(a, b, c));
                    }
                    break;
                default:
                    err = "invalid PNG scanline filter type";
                    return false;
            }

            const uint32_t dy_pos = y0 + py * dy;
            uint8_t* out_line = out_rgb.data() + static_cast<size_t>(dy_pos) * static_cast<size_t>(w) * 3u;

            if (color_type == 2u && bit_depth == 8u && interlace == 0u) {
                std::memcpy(out_line, cur_row.data(), static_cast<size_t>(pw) * 3u);
            } else {
                for (uint32_t px = 0u; px < pw; ++px) {
                    uint8_t* dst = out_line + static_cast<size_t>(x0 + px * dx) * 3u;
                    if (color_type == 0u) {
                        uint8_t g = 0u;
                        if (bit_depth == 8u) {
                            g = cur_row[px];
                        } else if (bit_depth == 16u) {
                            g = cur_row[static_cast<size_t>(px) * 2u]; /* MSB */
                        } else {
                            const uint32_t bit_pos = px * bit_depth;
                            const uint8_t byte = cur_row[bit_pos >> 3u];
                            const uint32_t shift = 8u - bit_depth - (bit_pos & 7u);
                            const uint8_t mask = static_cast<uint8_t>((1u << bit_depth) - 1u);
                            const uint8_t v = static_cast<uint8_t>((byte >> shift) & mask);
                            if (bit_depth == 1u) g = v ? 255u : 0u;
                            else if (bit_depth == 2u) g = static_cast<uint8_t>(v * 85u);
                            else g = static_cast<uint8_t>(v * 17u);
                        }
                        dst[0] = g; dst[1] = g; dst[2] = g;
                    } else if (color_type == 2u) {
                        if (bit_depth == 8u) {
                            const size_t s = static_cast<size_t>(px) * 3u;
                            dst[0] = cur_row[s]; dst[1] = cur_row[s + 1u]; dst[2] = cur_row[s + 2u];
                        } else {
                            const size_t s = static_cast<size_t>(px) * 6u;
                            dst[0] = cur_row[s]; dst[1] = cur_row[s + 2u]; dst[2] = cur_row[s + 4u];
                        }
                    } else if (color_type == 3u) {
                        uint32_t idx = 0u;
                        if (bit_depth == 8u) {
                            idx = cur_row[px];
                        } else {
                            const uint32_t bit_pos = px * bit_depth;
                            const uint8_t byte = cur_row[bit_pos >> 3u];
                            const uint32_t shift = 8u - bit_depth - (bit_pos & 7u);
                            const uint8_t mask = static_cast<uint8_t>((1u << bit_depth) - 1u);
                            idx = (byte >> shift) & mask;
                        }
                        if (idx >= palette_entries) {
                            err = "PNG palette index out of bounds";
                            return false;
                        }
                        dst[0] = palette[idx * 3u];
                        dst[1] = palette[idx * 3u + 1u];
                        dst[2] = palette[idx * 3u + 2u];
                    } else if (color_type == 4u) {
                        /* Grayscale + Alpha -> drop alpha, matching PIL .convert("RGB") */
                        const uint8_t g = (bit_depth == 8u)
                            ? cur_row[static_cast<size_t>(px) * 2u]
                            : cur_row[static_cast<size_t>(px) * 4u];
                        dst[0] = g; dst[1] = g; dst[2] = g;
                    } else if (color_type == 6u) {
                        /* RGBA -> drop alpha, matching PIL .convert("RGB") */
                        if (bit_depth == 8u) {
                            const size_t s = static_cast<size_t>(px) * 4u;
                            dst[0] = cur_row[s]; dst[1] = cur_row[s + 1u]; dst[2] = cur_row[s + 2u];
                        } else {
                            const size_t s = static_cast<size_t>(px) * 8u;
                            dst[0] = cur_row[s]; dst[1] = cur_row[s + 2u]; dst[2] = cur_row[s + 4u];
                        }
                    }
                }
            }
            prev_row.swap(cur_row);
        }
    }

    out_w = w;
    out_h = h;
    return true;
}

/* ============================================================================
 * 4. JPEG Decoder (ITU-T T.81: SOF0 Baseline, SOF1 Extended, SOF2 Progressive)
 * ============================================================================ */

struct JpegHuff {
    static constexpr int FAST_BITS = 10;
    static constexpr int FAST_SIZE = 1 << FAST_BITS;

    bool     valid = false;
    uint16_t fast[FAST_SIZE]{}; /* high 4 bits = len (0 = slow), low 8 bits = sym */
    int      count[17]{};
    int      first_code[17]{};
    int      first_sym[17]{};
    uint8_t  syms[256]{};
    int      max_len = 0;

    bool build(const uint8_t* bits16, const uint8_t* vals, int total_syms) {
        if (total_syms < 0 || total_syms > 256) return false;
        std::memset(fast, 0, sizeof(fast));
        std::memset(count, 0, sizeof(count));
        max_len = 0;

        int code = 0;
        int sym_idx = 0;
        for (int len = 1; len <= 16; ++len) {
            count[len] = bits16[len - 1];
            if (count[len] > 0) max_len = len;
            first_code[len] = code;
            first_sym[len] = sym_idx;
            sym_idx += count[len];
            code = (code + count[len]) << 1;
            if (code > (1 << (len + 1))) return false;
        }
        if (sym_idx != total_syms) return false;
        if (total_syms > 0) {
            std::memcpy(syms, vals, static_cast<size_t>(total_syms));
        }

        for (int len = 1; len <= std::min(max_len, FAST_BITS); ++len) {
            const int cnt = count[len];
            const int shift = FAST_BITS - len;
            for (int i = 0; i < cnt; ++i) {
                const uint32_t c = static_cast<uint32_t>(first_code[len] + i);
                const uint32_t base = c << shift;
                const uint32_t span = 1u << shift;
                const uint16_t entry = static_cast<uint16_t>(
                    (static_cast<uint16_t>(len) << 12u) | syms[first_sym[len] + i]);
                for (uint32_t f = 0u; f < span; ++f) {
                    fast[base + f] = entry;
                }
            }
        }
        valid = true;
        return true;
    }
};

struct JpegBitReader {
    const uint8_t* data     = nullptr;
    size_t         len      = 0u;
    size_t         pos      = 0u;
    uint32_t       bitbuf   = 0u; /* MSB-aligned */
    int            bitcount = 0;
    uint8_t        marker   = 0u; /* Non-zero if a marker was hit */
    bool           eof      = false;

    void reset_bits() {
        bitbuf = 0u;
        bitcount = 0;
    }

    void refill() {
        while (bitcount <= 24) {
            if (marker != 0u || pos >= len) {
                eof = true;
                break;
            }
            uint8_t b = data[pos++];
            if (b == 0xFFu) {
                while (pos < len && data[pos] == 0xFFu) ++pos;
                if (pos >= len) {
                    eof = true;
                    break;
                }
                const uint8_t next = data[pos++];
                if (next == 0x00u) {
                    /* Byte-stuffed 0xFF literal */
                } else {
                    marker = next;
                    break;
                }
            }
            bitbuf |= static_cast<uint32_t>(b) << (24 - bitcount);
            bitcount += 8;
        }
    }

    bool read_bits(int n, int& out) {
        if (n == 0) {
            out = 0;
            return true;
        }
        if (bitcount < n) refill();
        if (bitcount < n) {
            return false;
        }
        out = static_cast<int>(bitbuf >> (32 - n));
        bitbuf <<= n;
        bitcount -= n;
        return true;
    }

    bool decode_huff(const JpegHuff& h, uint8_t& out_sym) {
        if (!h.valid || h.max_len == 0) return false;
        if (bitcount < 16) refill();

        const uint32_t top = bitbuf >> (32 - JpegHuff::FAST_BITS);
        const uint16_t f = h.fast[top];
        if (f != 0u) {
            const int len = static_cast<int>(f >> 12u);
            if (bitcount < len) return false;
            bitbuf <<= len;
            bitcount -= len;
            out_sym = static_cast<uint8_t>(f & 0xFFu);
            return true;
        }

        int code = 0;
        for (int len = 1; len <= h.max_len; ++len) {
            if (bitcount < 1) {
                refill();
                if (bitcount < 1) return false;
            }
            code = (code << 1) | static_cast<int>(bitbuf >> 31u);
            bitbuf <<= 1;
            --bitcount;
            const int diff = code - h.first_code[len];
            if (diff >= 0 && diff < h.count[len]) {
                out_sym = h.syms[h.first_sym[len] + diff];
                return true;
            }
        }
        return false;
    }

    bool consume_restart(uint8_t expected_rst) {
        reset_bits();
        eof = false;
        if (marker != 0u) {
            const uint8_t m = marker;
            marker = 0u;
            return (m >= 0xD0u && m <= 0xD7u) || (m == expected_rst);
        }
        /* Scan forward for 0xFF RSTn */
        while (pos < len) {
            if (data[pos++] == 0xFFu) {
                while (pos < len && data[pos] == 0xFFu) ++pos;
                if (pos >= len) return false;
                const uint8_t m = data[pos++];
                if (m == 0x00u) continue;
                if (m >= 0xD0u && m <= 0xD7u) return true;
                marker = m;
                return false;
            }
        }
        return false;
    }

    void sync_to_next_marker(size_t& out_marker_pos) {
        if (marker != 0u) {
            /* Back up 2 bytes so outer marker loop reads 0xFF <marker> */
            out_marker_pos = (pos >= 2u) ? (pos - 2u) : pos;
            marker = 0u;
            return;
        }
        while (pos < len) {
            if (data[pos] == 0xFFu) {
                size_t q = pos;
                while (q < len && data[q] == 0xFFu) ++q;
                if (q >= len) {
                    out_marker_pos = len;
                    return;
                }
                if (data[q] == 0x00u) {
                    pos = q + 1u;
                    continue;
                }
                out_marker_pos = q - 1u;
                return;
            }
            ++pos;
        }
        out_marker_pos = len;
    }
};

inline int jpeg_extend(int v, int bits) {
    if (bits <= 0) return 0;
    const int vt = 1 << (bits - 1);
    return (v < vt) ? (v - (1 << bits) + 1) : v;
}

inline void jpeg_idct_8x8(const int16_t* zz_coeffs, const uint16_t* qtable,
                          uint8_t* dst, size_t dst_stride) {
    static constexpr uint8_t kUnzigzag[64] = {
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    };

    /* Standard 13-bit fixed-point Loeffler-Ligtenberg-Moschytz 8x8 IDCT
     * (matches libjpeg/libjpeg-turbo jidctislow to <= 1 LSB). */
    constexpr int kConstBits = 13;
    constexpr int kPass1Bits = 2;
    auto descale = [](int64_t x, int n) -> int64_t {
        return (x + (1LL << (n - 1))) >> n;
    };

    int64_t block[64]{};
    for (int k = 0; k < 64; ++k) {
        const int16_t c = zz_coeffs[k];
        if (c != 0) {
            block[kUnzigzag[k]] = static_cast<int64_t>(c) * static_cast<int64_t>(qtable[k]);
        }
    }

    int64_t ws[64]{};
    /* Pass 1: process columns */
    for (int col = 0; col < 8; ++col) {
        const int64_t d0 = block[col + 0];
        const int64_t d1 = block[col + 8];
        const int64_t d2 = block[col + 16];
        const int64_t d3 = block[col + 24];
        const int64_t d4 = block[col + 32];
        const int64_t d5 = block[col + 40];
        const int64_t d6 = block[col + 48];
        const int64_t d7 = block[col + 56];

        if (d1 == 0 && d2 == 0 && d3 == 0 && d4 == 0 && d5 == 0 && d6 == 0 && d7 == 0) {
            const int64_t dcval = d0 * (1LL << kPass1Bits);
            for (int r = 0; r < 8; ++r) ws[r * 8 + col] = dcval;
            continue;
        }

        /* Even part */
        int64_t z1 = (d2 + d6) * 4433LL;
        int64_t tmp2 = z1 + d6 * (-15137LL);
        int64_t tmp3 = z1 + d2 * 6270LL;
        int64_t tmp0 = (d0 + d4) * (1LL << kConstBits);
        int64_t tmp1 = (d0 - d4) * (1LL << kConstBits);

        const int64_t tmp10 = tmp0 + tmp3;
        const int64_t tmp13 = tmp0 - tmp3;
        const int64_t tmp11 = tmp1 + tmp2;
        const int64_t tmp12 = tmp1 - tmp2;

        /* Odd part */
        int64_t o0 = d7;
        int64_t o1 = d5;
        int64_t o2 = d3;
        int64_t o3 = d1;

        z1 = o0 + o3;
        int64_t z2 = o1 + o2;
        int64_t z3 = o0 + o2;
        int64_t z4 = o1 + o3;
        const int64_t z5 = (z3 + z4) * 9633LL;

        o0 *= 2446LL;
        o1 *= 16819LL;
        o2 *= 25172LL;
        o3 *= 12299LL;
        z1 *= (-7373LL);
        z2 *= (-20995LL);
        z3 *= (-16069LL);
        z4 *= (-3196LL);

        z3 += z5;
        z4 += z5;

        o0 += z1 + z3;
        o1 += z2 + z4;
        o2 += z2 + z3;
        o3 += z1 + z4;

        ws[0 * 8 + col] = descale(tmp10 + o3, kConstBits - kPass1Bits);
        ws[7 * 8 + col] = descale(tmp10 - o3, kConstBits - kPass1Bits);
        ws[1 * 8 + col] = descale(tmp11 + o2, kConstBits - kPass1Bits);
        ws[6 * 8 + col] = descale(tmp11 - o2, kConstBits - kPass1Bits);
        ws[2 * 8 + col] = descale(tmp12 + o1, kConstBits - kPass1Bits);
        ws[5 * 8 + col] = descale(tmp12 - o1, kConstBits - kPass1Bits);
        ws[3 * 8 + col] = descale(tmp13 + o0, kConstBits - kPass1Bits);
        ws[4 * 8 + col] = descale(tmp13 - o0, kConstBits - kPass1Bits);
    }

    /* Pass 2: process rows */
    for (int row = 0; row < 8; ++row) {
        const int64_t* r = ws + row * 8;
        uint8_t* out_r = dst + static_cast<size_t>(row) * dst_stride;

        if (r[1] == 0 && r[2] == 0 && r[3] == 0 && r[4] == 0 && r[5] == 0 && r[6] == 0 && r[7] == 0) {
            const uint8_t dc = clamp_u8(descale(r[0], kPass1Bits + 3) + 128LL);
            std::memset(out_r, dc, 8u);
            continue;
        }

        int64_t z1 = (r[2] + r[6]) * 4433LL;
        int64_t tmp2 = z1 + r[6] * (-15137LL);
        int64_t tmp3 = z1 + r[2] * 6270LL;
        int64_t tmp0 = (r[0] + r[4]) * (1LL << kConstBits);
        int64_t tmp1 = (r[0] - r[4]) * (1LL << kConstBits);

        const int64_t tmp10 = tmp0 + tmp3;
        const int64_t tmp13 = tmp0 - tmp3;
        const int64_t tmp11 = tmp1 + tmp2;
        const int64_t tmp12 = tmp1 - tmp2;

        int64_t o0 = r[7];
        int64_t o1 = r[5];
        int64_t o2 = r[3];
        int64_t o3 = r[1];

        z1 = o0 + o3;
        int64_t z2 = o1 + o2;
        int64_t z3 = o0 + o2;
        int64_t z4 = o1 + o3;
        const int64_t z5 = (z3 + z4) * 9633LL;

        o0 *= 2446LL;
        o1 *= 16819LL;
        o2 *= 25172LL;
        o3 *= 12299LL;
        z1 *= (-7373LL);
        z2 *= (-20995LL);
        z3 *= (-16069LL);
        z4 *= (-3196LL);

        z3 += z5;
        z4 += z5;

        o0 += z1 + z3;
        o1 += z2 + z4;
        o2 += z2 + z3;
        o3 += z1 + z4;

        constexpr int kShift = kConstBits + kPass1Bits + 3;
        out_r[0] = clamp_u8(descale(tmp10 + o3, kShift) + 128LL);
        out_r[7] = clamp_u8(descale(tmp10 - o3, kShift) + 128LL);
        out_r[1] = clamp_u8(descale(tmp11 + o2, kShift) + 128LL);
        out_r[6] = clamp_u8(descale(tmp11 - o2, kShift) + 128LL);
        out_r[2] = clamp_u8(descale(tmp12 + o1, kShift) + 128LL);
        out_r[5] = clamp_u8(descale(tmp12 - o1, kShift) + 128LL);
        out_r[3] = clamp_u8(descale(tmp13 + o0, kShift) + 128LL);
        out_r[4] = clamp_u8(descale(tmp13 - o0, kShift) + 128LL);
    }
}

inline bool decode_jpeg_rgb(const uint8_t* data, size_t len,
                            uint32_t& out_w, uint32_t& out_h,
                            std::vector<uint8_t>& out_rgb,
                            std::string& err,
                            uint32_t max_dim, uint64_t max_pixels) {
    if (len < 4u || data[0] != 0xFFu || data[1] != 0xD8u) {
        err = "invalid JPEG SOI marker";
        return false;
    }

    struct JpegComp {
        uint8_t  id       = 0u;
        uint8_t  h_samp   = 1u;
        uint8_t  v_samp   = 1u;
        uint8_t  tq       = 0u;
        uint32_t blocks_x = 0u;
        uint32_t blocks_y = 0u;
        uint32_t stride   = 0u; /* blocks_x * 8 */
        uint32_t height   = 0u; /* blocks_y * 8 */
        std::vector<uint8_t> plane;  /* used for sequential & final progressive pixels */
        std::vector<int16_t> coeffs; /* used for progressive SOF2 */
    };

    uint16_t qtables[4][64]{};
    bool     qvalid[4]{};
    JpegHuff huff_dc[4]{};
    JpegHuff huff_ac[4]{};

    bool     have_sof       = false;
    bool     is_progressive = false;
    bool     have_scan      = false;
    bool     adobe_rgb      = false;
    uint32_t scan_count     = 0u;
    uint32_t w              = 0u;
    uint32_t h              = 0u;
    uint32_t nf             = 0u;
    uint32_t max_h          = 1u;
    uint32_t max_v          = 1u;
    uint32_t mcu_cols       = 0u;
    uint32_t mcu_rows       = 0u;
    uint16_t restart_int    = 0u;
    JpegComp comps[3]{};

    size_t pos = 2u;
    while (pos < len) {
        /* Find 0xFF marker prefix */
        if (data[pos] != 0xFFu) {
            err = "JPEG expected marker 0xFF";
            return false;
        }
        while (pos < len && data[pos] == 0xFFu) ++pos;
        if (pos >= len) break;
        const uint8_t marker = data[pos++];

        if (marker == 0xD9u) { /* EOI */
            break;
        }
        if (marker == 0x00u || marker == 0xD8u || (marker >= 0xD0u && marker <= 0xD7u) || marker == 0x01u) {
            continue;
        }

        if (len - pos < 2u) {
            err = "JPEG marker segment length truncated";
            return false;
        }
        const uint16_t seg_len = read_be16(data + pos);
        if (seg_len < 2u || static_cast<size_t>(seg_len) > len - pos) {
            err = "JPEG marker segment out of bounds";
            return false;
        }
        const uint8_t* seg = data + pos + 2u;
        const size_t seg_bytes = static_cast<size_t>(seg_len - 2u);
        pos += seg_len;

        if (marker == 0xDBu) { /* DQT */
            size_t qpos = 0u;
            while (qpos < seg_bytes) {
                const uint8_t info = seg[qpos++];
                const uint8_t pq = info >> 4u;
                const uint8_t tq = info & 0x0Fu;
                if (tq >= 4u || pq > 1u) {
                    err = "invalid JPEG DQT header";
                    return false;
                }
                const size_t need = (pq == 0u) ? 64u : 128u;
                if (seg_bytes - qpos < need) {
                    err = "truncated JPEG DQT table";
                    return false;
                }
                if (pq == 0u) {
                    for (int k = 0; k < 64; ++k) qtables[tq][k] = seg[qpos + static_cast<size_t>(k)];
                } else {
                    for (int k = 0; k < 64; ++k) qtables[tq][k] = read_be16(seg + qpos + static_cast<size_t>(k) * 2u);
                }
                qvalid[tq] = true;
                qpos += need;
            }
        } else if (marker == 0xC4u) { /* DHT */
            size_t hpos = 0u;
            while (hpos < seg_bytes) {
                if (seg_bytes - hpos < 17u) {
                    err = "truncated JPEG DHT header";
                    return false;
                }
                const uint8_t info = seg[hpos++];
                const uint8_t tc = info >> 4u;
                const uint8_t th = info & 0x0Fu;
                if (tc > 1u || th >= 4u) {
                    err = "invalid JPEG DHT class/index";
                    return false;
                }
                const uint8_t* bits16 = seg + hpos;
                hpos += 16u;
                int total = 0;
                for (int i = 0; i < 16; ++i) total += bits16[i];
                if (total > 256 || static_cast<size_t>(total) > seg_bytes - hpos) {
                    err = "truncated JPEG DHT symbol table";
                    return false;
                }
                JpegHuff& dst_h = (tc == 0u) ? huff_dc[th] : huff_ac[th];
                if (!dst_h.build(bits16, seg + hpos, total)) {
                    err = "invalid JPEG Huffman tree";
                    return false;
                }
                hpos += static_cast<size_t>(total);
            }
        } else if (marker == 0xDDu) { /* DRI */
            if (seg_bytes != 2u) {
                err = "invalid JPEG DRI segment length";
                return false;
            }
            restart_int = read_be16(seg);
        } else if (marker == 0xEEu) { /* APP14 Adobe */
            if (seg_bytes >= 12u && std::memcmp(seg, "Adobe", 5u) == 0) {
                if (seg[11] == 0u) adobe_rgb = true;
            }
        } else if (marker == 0xC0u || marker == 0xC1u || marker == 0xC2u) { /* SOF0/1/2 */
            if (have_sof) {
                err = "duplicate JPEG SOF marker";
                return false;
            }
            if (seg_bytes < 6u) {
                err = "truncated JPEG SOF segment";
                return false;
            }
            const uint8_t prec = seg[0];
            if (prec != 8u) {
                err = "unsupported JPEG sample precision (only 8-bit supported)";
                return false;
            }
            h = read_be16(seg + 1u);
            w = read_be16(seg + 3u);
            nf = seg[5];
            if (!check_image_dims(w, h, max_dim, max_pixels, err)) return false;
            if (nf != 1u && nf != 3u) {
                err = "unsupported JPEG component count (only 1 or 3 supported)";
                return false;
            }
            if (seg_bytes != 6u + static_cast<size_t>(nf) * 3u) {
                err = "invalid JPEG SOF component table length";
                return false;
            }

            is_progressive = (marker == 0xC2u);
            max_h = 1u;
            max_v = 1u;
            for (uint32_t i = 0u; i < nf; ++i) {
                const uint8_t* cp = seg + 6u + static_cast<size_t>(i) * 3u;
                comps[i].id     = cp[0];
                comps[i].h_samp = cp[1] >> 4u;
                comps[i].v_samp = cp[1] & 0x0Fu;
                comps[i].tq     = cp[2];
                if (comps[i].h_samp == 0u || comps[i].h_samp > 4u ||
                    comps[i].v_samp == 0u || comps[i].v_samp > 4u ||
                    comps[i].tq >= 4u) {
                    err = "invalid JPEG component sampling factor or quant table";
                    return false;
                }
                if (comps[i].h_samp > max_h) max_h = comps[i].h_samp;
                if (comps[i].v_samp > max_v) max_v = comps[i].v_samp;
            }

            const uint32_t mcu_w = max_h * 8u;
            const uint32_t mcu_h = max_v * 8u;
            mcu_cols = (w + mcu_w - 1u) / mcu_w;
            mcu_rows = (h + mcu_h - 1u) / mcu_h;

            /* Verify total buffer size against max_pixels before allocating */
            uint64_t total_plane_bytes = 0ull;
            for (uint32_t i = 0u; i < nf; ++i) {
                comps[i].blocks_x = mcu_cols * comps[i].h_samp;
                comps[i].blocks_y = mcu_rows * comps[i].v_samp;
                comps[i].stride   = comps[i].blocks_x * 8u;
                comps[i].height   = comps[i].blocks_y * 8u;
                total_plane_bytes += static_cast<uint64_t>(comps[i].stride) * comps[i].height;
            }
            const uint64_t padded_limit = (max_pixels + static_cast<uint64_t>(max_dim) * 64ull + 4096ull) * 4ull;
            if (total_plane_bytes > padded_limit) {
                err = "JPEG padded component planes exceed safety limit";
                return false;
            }
            have_sof = true;
        } else if (marker >= 0xC3u && marker <= 0xCFu && marker != 0xC4u && marker != 0xC8u && marker != 0xCCu) {
            err = "unsupported JPEG SOF mode (lossless/arithmetic not supported)";
            return false;
        } else if (marker == 0xDAu) { /* SOS */
            if (!have_sof) {
                err = "JPEG SOS before SOF";
                return false;
            }
            const uint32_t max_scans = is_progressive ? 64u : nf;
            if (scan_count >= max_scans) {
                err = "JPEG exceeds maximum allowed SOS scan count";
                return false;
            }
            ++scan_count;
            if (seg_bytes < 4u) {
                err = "truncated JPEG SOS header";
                return false;
            }
            const uint32_t ns = seg[0];
            if (ns == 0u || ns > nf || seg_bytes != 4u + static_cast<size_t>(ns) * 2u) {
                err = "invalid JPEG SOS component count/length";
                return false;
            }
            uint32_t scan_ci[3]{};
            uint8_t  scan_td[3]{};
            uint8_t  scan_ta[3]{};
            for (uint32_t j = 0u; j < ns; ++j) {
                const uint8_t cid = seg[1u + j * 2u];
                const uint8_t tdta = seg[2u + j * 2u];
                bool found = false;
                for (uint32_t i = 0u; i < nf; ++i) {
                    if (comps[i].id == cid) {
                        scan_ci[j] = i;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    err = "JPEG SOS references unknown component ID";
                    return false;
                }
                scan_td[j] = tdta >> 4u;
                scan_ta[j] = tdta & 0x0Fu;
                if (scan_td[j] >= 4u || scan_ta[j] >= 4u) {
                    err = "invalid JPEG SOS Huffman table selector";
                    return false;
                }
            }
            const int ss = seg[1u + ns * 2u];
            const int se = seg[2u + ns * 2u];
            const uint8_t ahal = seg[3u + ns * 2u];
            const int ah = ahal >> 4u;
            const int al = ahal & 0x0Fu;
            if (ss > se || se > 63 || ah > 13 || al > 13) {
                err = "invalid JPEG SOS spectral/approximation parameters";
                return false;
            }
            if (is_progressive && ((ss == 0) != (se == 0))) {
                err = "JPEG progressive scan mixes DC and AC spectral bands";
                return false;
            }
            if (is_progressive && ss > 0 && ns != 1u) {
                err = "JPEG progressive AC scan must contain exactly 1 component";
                return false;
            }

            /* Determine MCU grid for this scan (interleaved vs non-interleaved) */
            uint32_t scan_cols = mcu_cols;
            uint32_t scan_rows = mcu_rows;
            if (ns == 1u) {
                const JpegComp& c = comps[scan_ci[0]];
                const uint32_t comp_w = (w * c.h_samp + max_h - 1u) / max_h;
                const uint32_t comp_h = (h * c.v_samp + max_v - 1u) / max_v;
                scan_cols = (comp_w + 7u) / 8u;
                scan_rows = (comp_h + 7u) / 8u;
            }
            const uint64_t total_mcus = static_cast<uint64_t>(scan_cols) * scan_rows;

            /* Pre-count SOS markers in progressive JPEGs before allocating large coeff planes
             * so multi-SOS progressive bombs (> max_scans) reject immediately. */
            if (is_progressive && scan_count == 1u) {
                uint32_t total_scans = 1u;
                size_t p_chk = pos;
                bool in_entropy = true;
                while (p_chk < len) {
                    if (in_entropy) {
                        while (p_chk < len) {
                            if (data[p_chk] == 0xFFu) {
                                size_t q = p_chk;
                                while (q < len && data[q] == 0xFFu) ++q;
                                if (q >= len) { p_chk = len; break; }
                                const uint8_t m = data[q];
                                if (m == 0x00u || (m >= 0xD0u && m <= 0xD7u)) {
                                    p_chk = q + 1u;
                                    continue;
                                }
                                p_chk = q - 1u;
                                in_entropy = false;
                                break;
                            }
                            ++p_chk;
                        }
                    } else {
                        if (data[p_chk] != 0xFFu) break;
                        while (p_chk < len && data[p_chk] == 0xFFu) ++p_chk;
                        if (p_chk >= len) break;
                        const uint8_t m = data[p_chk++];
                        if (m == 0xD9u) break;
                        if (m == 0x00u || m == 0xD8u || (m >= 0xD0u && m <= 0xD7u) || m == 0x01u) {
                            continue;
                        }
                        if (len - p_chk < 2u) break;
                        const uint16_t slen = read_be16(data + p_chk);
                        if (slen < 2u || static_cast<size_t>(slen) > len - p_chk) break;
                        p_chk += slen;
                        if (m == 0xDAu) {
                            ++total_scans;
                            if (total_scans > max_scans) {
                                err = "JPEG exceeds maximum allowed SOS scan count";
                                return false;
                            }
                            in_entropy = true;
                        }
                    }
                }
            }

            /* Reject obviously truncated/empty scans BEFORE allocating large component buffers */
            uint64_t blocks_per_mcu = 1ull;
            if (ns > 1u) {
                blocks_per_mcu = 0ull;
                for (uint32_t j = 0u; j < ns; ++j) {
                    const JpegComp& c = comps[scan_ci[j]];
                    blocks_per_mcu += static_cast<uint64_t>(c.h_samp) * c.v_samp;
                }
            }
            const uint64_t scan_blocks = total_mcus * blocks_per_mcu;
            if (scan_blocks > 0ull) {
                uint64_t min_bits = 1ull;
                if (!is_progressive || ss == 0) {
                    /* Every sequential or progressive-DC block consumes >= 1 bit */
                    min_bits = scan_blocks;
                } else {
                    /* Each max-length progressive AC EOBRUN (r=14, 32767 blocks) consumes >= 15 bits */
                    min_bits = ((scan_blocks - 1ull) / 32767ull) * 15ull + 1ull;
                }
                const uint64_t min_bytes = (min_bits + 7ull) / 8ull;
                if (min_bytes > static_cast<uint64_t>(len - pos)) {
                    err = "JPEG scan entropy data truncated";
                    return false;
                }
                uint64_t ent_bytes = 0ull;
                size_t p_ent = pos;
                while (p_ent < len && ent_bytes < min_bytes) {
                    const uint8_t b = data[p_ent++];
                    if (b == 0xFFu) {
                        while (p_ent < len && data[p_ent] == 0xFFu) ++p_ent;
                        if (p_ent >= len) break;
                        const uint8_t m = data[p_ent++];
                        if (m == 0x00u) {
                            ++ent_bytes;
                        } else if (restart_int > 0u && m >= 0xD0u && m <= 0xD7u) {
                            /* Valid restart marker inside entropy segment */
                        } else {
                            /* Terminating / unexpected non-RST marker reached early */
                            break;
                        }
                    } else {
                        ++ent_bytes;
                    }
                }
                if (ent_bytes < min_bytes) {
                    err = "JPEG scan entropy data truncated";
                    return false;
                }
            }

            /* Lazily allocate per-component working buffers only after scan header/size validation */
            for (uint32_t j = 0u; j < ns; ++j) {
                JpegComp& comp = comps[scan_ci[j]];
                const size_t plane_sz = static_cast<size_t>(comp.stride) * comp.height;
                if (is_progressive) {
                    if (comp.coeffs.empty()) {
                        comp.coeffs.assign(plane_sz, 0);
                    }
                } else {
                    if (comp.plane.empty()) {
                        comp.plane.assign(plane_sz, 128u);
                    }
                }
            }

            JpegBitReader br{};
            br.data = data;
            br.len  = len;
            br.pos  = pos;

            int dc_pred[3] = {0, 0, 0};
            uint32_t eobrun = 0u;
            uint32_t mcu_since_rst = 0u;
            uint8_t  rst_idx = 0u;

            uint64_t mcu_idx = 0ull;

            auto handle_restart = [&]() -> bool {
                if (restart_int > 0u) {
                    ++mcu_since_rst;
                    if (mcu_since_rst == restart_int && (mcu_idx + 1ull) < total_mcus) {
                        if (!br.consume_restart(static_cast<uint8_t>(0xD0u + (rst_idx & 7u)))) {
                            err = "missing JPEG restart marker";
                            return false;
                        }
                        rst_idx = static_cast<uint8_t>((rst_idx + 1u) & 7u);
                        mcu_since_rst = 0u;
                        dc_pred[0] = dc_pred[1] = dc_pred[2] = 0;
                        eobrun = 0u;
                    }
                }
                return true;
            };

            if (!is_progressive) {
                for (uint32_t i = 0u; i < ns; ++i) {
                    if (!qvalid[comps[scan_ci[i]].tq]) {
                        err = "JPEG missing quantization table";
                        return false;
                    }
                }
                int16_t block[64];
                for (uint32_t my = 0u; my < scan_rows; ++my) {
                    for (uint32_t mx = 0u; mx < scan_cols; ++mx, ++mcu_idx) {
                        for (uint32_t j = 0u; j < ns; ++j) {
                            const uint32_t ci = scan_ci[j];
                            JpegComp& comp = comps[ci];
                            const uint32_t hs = (ns == 1u) ? 1u : comp.h_samp;
                            const uint32_t vs = (ns == 1u) ? 1u : comp.v_samp;
                            const JpegHuff& hdc = huff_dc[scan_td[j]];
                            const JpegHuff& hac = huff_ac[scan_ta[j]];

                            for (uint32_t bv = 0u; bv < vs; ++bv) {
                                for (uint32_t bh = 0u; bh < hs; ++bh) {
                                    std::memset(block, 0, sizeof(block));
                                    uint8_t s = 0u;
                                    if (!br.decode_huff(hdc, s) || s > 15u) {
                                        err = "JPEG DC Huffman decode failed";
                                        return false;
                                    }
                                    int diff = 0;
                                    if (s > 0u) {
                                        int bits = 0;
                                        if (!br.read_bits(s, bits)) {
                                            err = "JPEG DC bits truncated";
                                            return false;
                                        }
                                        diff = jpeg_extend(bits, s);
                                    }
                                    dc_pred[ci] += diff;
                                    block[0] = static_cast<int16_t>(dc_pred[ci]);

                                    int k = 1;
                                    while (k < 64) {
                                        uint8_t rs = 0u;
                                        if (!br.decode_huff(hac, rs)) {
                                            err = "JPEG AC Huffman decode failed";
                                            return false;
                                        }
                                        const int r = rs >> 4u;
                                        const int acs = rs & 0x0Fu;
                                        if (acs == 0) {
                                            if (r == 15) {
                                                k += 16;
                                            } else {
                                                break; /* EOB */
                                            }
                                        } else {
                                            k += r;
                                            if (k >= 64) {
                                                err = "JPEG AC coefficient index out of range";
                                                return false;
                                            }
                                            int bits = 0;
                                            if (!br.read_bits(acs, bits)) {
                                                err = "JPEG AC bits truncated";
                                                return false;
                                            }
                                            block[k++] = static_cast<int16_t>(jpeg_extend(bits, acs));
                                        }
                                    }

                                    const uint32_t bx = mx * hs + bh;
                                    const uint32_t by = my * vs + bv;
                                    if (bx < comp.blocks_x && by < comp.blocks_y) {
                                        uint8_t* dst = comp.plane.data() +
                                                       static_cast<size_t>(by) * 8u * comp.stride +
                                                       static_cast<size_t>(bx) * 8u;
                                        jpeg_idct_8x8(block, qtables[comp.tq], dst, comp.stride);
                                    }
                                }
                            }
                        }
                        if (!handle_restart()) return false;
                    }
                }
            } else {
                /* Progressive SOF2 scan */
                const int16_t p1 = static_cast<int16_t>(1 << al);
                const int16_t m1 = static_cast<int16_t>(-(1 << al));

                for (uint32_t my = 0u; my < scan_rows; ++my) {
                    for (uint32_t mx = 0u; mx < scan_cols; ++mx, ++mcu_idx) {
                        if (ss == 0 && se == 0) {
                            /* DC scan (first or refine) */
                            for (uint32_t j = 0u; j < ns; ++j) {
                                const uint32_t ci = scan_ci[j];
                                JpegComp& comp = comps[ci];
                                const uint32_t hs = (ns == 1u) ? 1u : comp.h_samp;
                                const uint32_t vs = (ns == 1u) ? 1u : comp.v_samp;
                                const JpegHuff& hdc = huff_dc[scan_td[j]];

                                for (uint32_t bv = 0u; bv < vs; ++bv) {
                                    for (uint32_t bh = 0u; bh < hs; ++bh) {
                                        const uint32_t bx = mx * hs + bh;
                                        const uint32_t by = my * vs + bv;
                                        int16_t dummy = 0;
                                        int16_t* coeff = (bx < comp.blocks_x && by < comp.blocks_y)
                                            ? (comp.coeffs.data() + (static_cast<size_t>(by) * comp.blocks_x + bx) * 64u)
                                            : &dummy;
                                        if (ah == 0) {
                                            uint8_t s = 0u;
                                            if (!br.decode_huff(hdc, s) || s > 15u) {
                                                err = "JPEG progressive DC first decode failed";
                                                return false;
                                            }
                                            int diff = 0;
                                            if (s > 0u) {
                                                int bits = 0;
                                                if (!br.read_bits(s, bits)) {
                                                    err = "JPEG progressive DC bits truncated";
                                                    return false;
                                                }
                                                diff = jpeg_extend(bits, s);
                                            }
                                            dc_pred[ci] += diff;
                                            coeff[0] = static_cast<int16_t>(dc_pred[ci] * p1);
                                        } else {
                                            int bit = 0;
                                            if (!br.read_bits(1, bit)) {
                                                err = "JPEG progressive DC refine bit truncated";
                                                return false;
                                            }
                                            if (bit) {
                                                coeff[0] = static_cast<int16_t>(
                                                    static_cast<uint16_t>(coeff[0]) |
                                                    static_cast<uint16_t>(1u << al));
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            /* AC scan (ns == 1 guaranteed) */
                            const uint32_t ci = scan_ci[0];
                            JpegComp& comp = comps[ci];
                            const JpegHuff& hac = huff_ac[scan_ta[0]];
                            int16_t dummy_blk[64]{};
                            int16_t* block = (mx < comp.blocks_x && my < comp.blocks_y)
                                ? (comp.coeffs.data() + (static_cast<size_t>(my) * comp.blocks_x + mx) * 64u)
                                : dummy_blk;

                            if (ah == 0) {
                                /* AC first scan */
                                if (eobrun > 0u) {
                                    --eobrun;
                                } else {
                                    int k = ss;
                                    while (k <= se) {
                                        uint8_t rs = 0u;
                                        if (!br.decode_huff(hac, rs)) {
                                            err = "JPEG progressive AC first decode failed";
                                            return false;
                                        }
                                        const int r = rs >> 4u;
                                        const int s = rs & 0x0Fu;
                                        if (s == 0) {
                                            if (r == 15) {
                                                k += 16;
                                            } else {
                                                eobrun = (1u << r);
                                                if (r > 0) {
                                                    int extra = 0;
                                                    if (!br.read_bits(r, extra)) {
                                                        err = "JPEG progressive AC EOBRUN truncated";
                                                        return false;
                                                    }
                                                    eobrun += static_cast<uint32_t>(extra);
                                                }
                                                --eobrun;
                                                break;
                                            }
                                        } else {
                                            k += r;
                                            if (k > se) {
                                                err = "JPEG progressive AC first index out of range";
                                                return false;
                                            }
                                            int bits = 0;
                                            if (!br.read_bits(s, bits)) {
                                                err = "JPEG progressive AC first value truncated";
                                                return false;
                                            }
                                            block[k++] = static_cast<int16_t>(jpeg_extend(bits, s) * p1);
                                        }
                                    }
                                }
                            } else {
                                /* AC refinement scan (ITU-T T.81 Annex G.1.2.3) */
                                int k = ss;
                                while (k <= se && eobrun == 0u) {
                                    uint8_t rs = 0u;
                                    if (!br.decode_huff(hac, rs)) {
                                        err = "JPEG progressive AC refine decode failed";
                                        return false;
                                    }
                                    int r = rs >> 4u;
                                    const int s = rs & 0x0Fu;
                                    int16_t val = 0;
                                    if (s != 0) {
                                        if (s != 1) {
                                            err = "JPEG progressive AC refine invalid symbol size";
                                            return false;
                                        }
                                        int sign_bit = 0;
                                        if (!br.read_bits(1, sign_bit)) {
                                            err = "JPEG progressive AC refine sign truncated";
                                            return false;
                                        }
                                        val = sign_bit ? p1 : m1;
                                    } else {
                                        if (r != 15) {
                                            eobrun = (1u << r);
                                            if (r > 0) {
                                                int extra = 0;
                                                if (!br.read_bits(r, extra)) {
                                                    err = "JPEG progressive AC refine EOBRUN truncated";
                                                    return false;
                                                }
                                                eobrun += static_cast<uint32_t>(extra);
                                            }
                                            break;
                                        }
                                    }

                                    do {
                                        int16_t& c = block[k];
                                        if (c != 0) {
                                            int bit = 0;
                                            if (!br.read_bits(1, bit)) {
                                                err = "JPEG progressive AC refine bit truncated";
                                                return false;
                                            }
                                            if (bit) {
                                                if (c > 0) {
                                                    if ((c & p1) == 0) c = static_cast<int16_t>(c + p1);
                                                } else {
                                                    if (((-c) & p1) == 0) c = static_cast<int16_t>(c + m1);
                                                }
                                            }
                                        } else {
                                            if (--r < 0) break;
                                        }
                                        ++k;
                                    } while (k <= se);

                                    if (val != 0 && k <= se) {
                                        block[k] = val;
                                    }
                                    ++k;
                                }

                                if (eobrun > 0u) {
                                    for (; k <= se; ++k) {
                                        int16_t& c = block[k];
                                        if (c != 0) {
                                            int bit = 0;
                                            if (!br.read_bits(1, bit)) {
                                                err = "JPEG progressive AC refine tail bit truncated";
                                                return false;
                                            }
                                            if (bit) {
                                                if (c > 0) {
                                                    if ((c & p1) == 0) c = static_cast<int16_t>(c + p1);
                                                } else {
                                                    if (((-c) & p1) == 0) c = static_cast<int16_t>(c + m1);
                                                }
                                            }
                                        }
                                    }
                                    --eobrun;
                                }
                            }
                        }
                        if (!handle_restart()) return false;
                    }
                }
            }

            have_scan = true;
            br.sync_to_next_marker(pos);
        }
    }

    if (!have_sof || !have_scan) {
        err = "JPEG missing SOF or SOS scan data";
        return false;
    }

    /* For progressive JPEG, perform final IDCT across all blocks of all components */
    if (is_progressive) {
        for (uint32_t ci = 0u; ci < nf; ++ci) {
            JpegComp& comp = comps[ci];
            const size_t plane_sz = static_cast<size_t>(comp.stride) * comp.height;
            if (comp.coeffs.empty()) {
                comp.plane.assign(plane_sz, 128u);
                continue;
            }
            if (!qvalid[comp.tq]) {
                err = "JPEG progressive missing quantization table";
                return false;
            }
            comp.plane.resize(plane_sz);
            for (uint32_t by = 0u; by < comp.blocks_y; ++by) {
                for (uint32_t bx = 0u; bx < comp.blocks_x; ++bx) {
                    const int16_t* blk = comp.coeffs.data() +
                                         (static_cast<size_t>(by) * comp.blocks_x + bx) * 64u;
                    uint8_t* dst = comp.plane.data() +
                                   static_cast<size_t>(by) * 8u * comp.stride +
                                   static_cast<size_t>(bx) * 8u;
                    jpeg_idct_8x8(blk, qtables[comp.tq], dst, comp.stride);
                }
            }
        }
    } else {
        for (uint32_t ci = 0u; ci < nf; ++ci) {
            JpegComp& comp = comps[ci];
            if (comp.plane.empty()) {
                const size_t plane_sz = static_cast<size_t>(comp.stride) * comp.height;
                comp.plane.assign(plane_sz, 128u);
            }
        }
    }

    out_rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);

    if (nf == 1u) {
        const JpegComp& ycomp = comps[0];
        for (uint32_t y = 0u; y < h; ++y) {
            const uint8_t* src = ycomp.plane.data() + static_cast<size_t>(y) * ycomp.stride;
            uint8_t* dst = out_rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
            for (uint32_t x = 0u; x < w; ++x) {
                const uint8_t g = src[x];
                dst[static_cast<size_t>(x) * 3u]      = g;
                dst[static_cast<size_t>(x) * 3u + 1u] = g;
                dst[static_cast<size_t>(x) * 3u + 2u] = g;
            }
        }
        out_w = w;
        out_h = h;
        return true;
    }

    /* Upsample each component to full (w, h) using libjpeg-matching triangle (3:1 / 9:3:3:1) filter */
    auto sample_comp_row = [&](const JpegComp& c, uint32_t y, std::vector<uint8_t>& row_out) {
        const uint32_t cw = std::max(1u, (w * c.h_samp + max_h - 1u) / max_h);
        const uint32_t ch = std::max(1u, (h * c.v_samp + max_v - 1u) / max_v);
        const uint32_t rx = max_h / c.h_samp;
        const uint32_t ry = max_v / c.v_samp;

        if (c.h_samp == max_h && c.v_samp == max_v) {
            const uint8_t* src = c.plane.data() + static_cast<size_t>(y) * c.stride;
            std::memcpy(row_out.data(), src, w);
            return;
        }

        auto get_px = [&](uint32_t cx, uint32_t cy) -> int {
            if (cx >= cw) cx = cw - 1u;
            if (cy >= ch) cy = ch - 1u;
            return c.plane[static_cast<size_t>(cy) * c.stride + cx];
        };

        if (rx == 2u && ry == 2u && (max_h % c.h_samp == 0u) && (max_v % c.v_samp == 0u)) {
            const uint32_t cy0 = y >> 1u;
            const uint32_t cy1 = ((y & 1u) == 0u)
                ? (cy0 > 0u ? cy0 - 1u : 0u)
                : std::min(cy0 + 1u, ch - 1u);
            const uint8_t* r0 = c.plane.data() + static_cast<size_t>(cy0) * c.stride;
            const uint8_t* r1 = c.plane.data() + static_cast<size_t>(cy1) * c.stride;
            for (uint32_t x = 0u; x < w; ++x) {
                const uint32_t cx0 = x >> 1u;
                const bool is_even = ((x & 1u) == 0u);
                const uint32_t cx1 = is_even
                    ? (cx0 > 0u ? cx0 - 1u : 0u)
                    : std::min(cx0 + 1u, cw - 1u);
                const int bias = is_even ? 8 : 7;
                const int v = 9 * r0[cx0] + 3 * r0[cx1] + 3 * r1[cx0] + r1[cx1] + bias;
                row_out[x] = static_cast<uint8_t>(v >> 4);
            }
        } else if (rx == 2u && ry == 1u && (max_h % c.h_samp == 0u) && (max_v % c.v_samp == 0u)) {
            const uint8_t* r0 = c.plane.data() + static_cast<size_t>(std::min(y, ch - 1u)) * c.stride;
            for (uint32_t x = 0u; x < w; ++x) {
                const uint32_t cx0 = x >> 1u;
                const bool is_even = ((x & 1u) == 0u);
                const uint32_t cx1 = is_even
                    ? (cx0 > 0u ? cx0 - 1u : 0u)
                    : std::min(cx0 + 1u, cw - 1u);
                const int bias = is_even ? 1 : 2;
                row_out[x] = static_cast<uint8_t>((3 * r0[cx0] + r0[cx1] + bias) >> 2);
            }
        } else if (rx == 1u && ry == 2u && (max_h % c.h_samp == 0u) && (max_v % c.v_samp == 0u)) {
            const uint32_t cy0 = y >> 1u;
            const bool is_even_y = ((y & 1u) == 0u);
            const uint32_t cy1 = is_even_y
                ? (cy0 > 0u ? cy0 - 1u : 0u)
                : std::min(cy0 + 1u, ch - 1u);
            const int bias = is_even_y ? 1 : 2;
            const uint8_t* r0 = c.plane.data() + static_cast<size_t>(cy0) * c.stride;
            const uint8_t* r1 = c.plane.data() + static_cast<size_t>(cy1) * c.stride;
            for (uint32_t x = 0u; x < w; ++x) {
                const uint32_t cx = std::min(x, cw - 1u);
                row_out[x] = static_cast<uint8_t>((3 * r0[cx] + r1[cx] + bias) >> 2);
            }
        } else {
            const uint32_t cy = static_cast<uint32_t>((static_cast<uint64_t>(y) * c.v_samp) / max_v);
            for (uint32_t x = 0u; x < w; ++x) {
                const uint32_t cx = static_cast<uint32_t>((static_cast<uint64_t>(x) * c.h_samp) / max_h);
                row_out[x] = static_cast<uint8_t>(get_px(cx, cy));
            }
        }
    };

    const bool is_rgb = adobe_rgb ||
        (comps[0].id == 'R' && comps[1].id == 'G' && comps[2].id == 'B');

    std::vector<uint8_t> row_c0(w), row_c1(w), row_c2(w);
    for (uint32_t y = 0u; y < h; ++y) {
        sample_comp_row(comps[0], y, row_c0);
        sample_comp_row(comps[1], y, row_c1);
        sample_comp_row(comps[2], y, row_c2);
        uint8_t* dst = out_rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
        if (is_rgb) {
            for (uint32_t x = 0u; x < w; ++x) {
                dst[static_cast<size_t>(x) * 3u]      = row_c0[x];
                dst[static_cast<size_t>(x) * 3u + 1u] = row_c1[x];
                dst[static_cast<size_t>(x) * 3u + 2u] = row_c2[x];
            }
        } else {
            for (uint32_t x = 0u; x < w; ++x) {
                const int Y  = static_cast<int>(row_c0[x]);
                const int Cb = static_cast<int>(row_c1[x]) - 128;
                const int Cr = static_cast<int>(row_c2[x]) - 128;
                const int r  = Y + ((91881 * Cr + 32768) >> 16);
                const int g  = Y + ((-22554 * Cb - 46802 * Cr + 32768) >> 16);
                const int b  = Y + ((116130 * Cb + 32768) >> 16);
                dst[static_cast<size_t>(x) * 3u]      = clamp_u8(r);
                dst[static_cast<size_t>(x) * 3u + 1u] = clamp_u8(g);
                dst[static_cast<size_t>(x) * 3u + 2u] = clamp_u8(b);
            }
        }
    }

    out_w = w;
    out_h = h;
    return true;
}

/* ============================================================================
 * 5. BMP Decoder (24-bit & 32-bit uncompressed BI_RGB)
 * ============================================================================ */

inline bool decode_bmp_rgb(const uint8_t* data, size_t len,
                           uint32_t& out_w, uint32_t& out_h,
                           std::vector<uint8_t>& out_rgb,
                           std::string& err,
                           uint32_t max_dim, uint64_t max_pixels) {
    if (len < 54u || data[0] != 'B' || data[1] != 'M') {
        err = "invalid or truncated BMP header";
        return false;
    }
    const uint32_t pixel_offset = read_le32(data + 10u);
    const uint32_t dib_size     = read_le32(data + 14u);
    if (dib_size < 40u || static_cast<size_t>(dib_size) > len - 14u) {
        err = "unsupported or truncated BMP DIB header";
        return false;
    }
    if (pixel_offset < 14u || pixel_offset >= len) {
        err = "BMP pixel offset out of bounds";
        return false;
    }

    const int32_t raw_w = static_cast<int32_t>(read_le32(data + 18u));
    const int32_t raw_h = static_cast<int32_t>(read_le32(data + 22u));
    if (raw_w <= 0 || raw_h == 0 || raw_h == std::numeric_limits<int32_t>::min()) {
        err = "invalid BMP dimensions";
        return false;
    }
    const bool top_down = (raw_h < 0);
    const uint32_t w = static_cast<uint32_t>(raw_w);
    const uint32_t h = static_cast<uint32_t>(top_down ? -raw_h : raw_h);
    if (!check_image_dims(w, h, max_dim, max_pixels, err)) return false;

    const uint16_t planes      = read_le16(data + 26u);
    const uint16_t bpp         = read_le16(data + 28u);
    const uint32_t compression = read_le32(data + 30u);
    if (planes != 1u || (bpp != 24u && bpp != 32u) || compression != 0u) {
        err = "unsupported BMP format (only uncompressed 24-bit and 32-bit BI_RGB supported)";
        return false;
    }

    const uint32_t src_bpp = bpp / 8u;
    const uint64_t row_stride = (static_cast<uint64_t>(w) * src_bpp + 3ull) & ~3ull;
    const uint64_t need_bytes = row_stride * static_cast<uint64_t>(h);
    if (need_bytes > static_cast<uint64_t>(len - pixel_offset)) {
        err = "BMP pixel data truncated";
        return false;
    }

    out_rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (uint32_t y = 0u; y < h; ++y) {
        const uint32_t src_y = top_down ? y : (h - 1u - y);
        const uint8_t* src_row = data + pixel_offset + static_cast<size_t>(src_y) * static_cast<size_t>(row_stride);
        uint8_t* dst_row = out_rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
        for (uint32_t x = 0u; x < w; ++x) {
            const uint8_t* sp = src_row + static_cast<size_t>(x) * src_bpp;
            dst_row[static_cast<size_t>(x) * 3u]      = sp[2]; /* R */
            dst_row[static_cast<size_t>(x) * 3u + 1u] = sp[1]; /* G */
            dst_row[static_cast<size_t>(x) * 3u + 2u] = sp[0]; /* B */
        }
    }

    out_w = w;
    out_h = h;
    return true;
}

/* ============================================================================
 * 6. PPM (P6) Decoder
 * ============================================================================ */

inline bool decode_ppm_rgb(const uint8_t* data, size_t len,
                           uint32_t& out_w, uint32_t& out_h,
                           std::vector<uint8_t>& out_rgb,
                           std::string& err,
                           uint32_t max_dim, uint64_t max_pixels) {
    if (len < 3u || data[0] != 'P' || data[1] != '6') {
        err = "invalid PPM P6 magic";
        return false;
    }
    size_t pos = 2u;

    auto read_uint_tok = [&](uint32_t& out_val) -> bool {
        while (pos < len) {
            const char c = static_cast<char>(data[pos]);
            if (is_ascii_space(c)) {
                ++pos;
            } else if (c == '#') {
                while (pos < len && data[pos] != '\n') ++pos;
            } else {
                break;
            }
        }
        if (pos >= len || data[pos] < '0' || data[pos] > '9') return false;
        uint64_t v = 0ull;
        while (pos < len && data[pos] >= '0' && data[pos] <= '9') {
            v = v * 10ull + static_cast<uint64_t>(data[pos++] - '0');
            if (v > std::numeric_limits<uint32_t>::max()) return false;
        }
        out_val = static_cast<uint32_t>(v);
        return true;
    };

    uint32_t w = 0u, h = 0u, maxval = 0u;
    if (!read_uint_tok(w) || !read_uint_tok(h) || !read_uint_tok(maxval)) {
        err = "malformed PPM P6 header";
        return false;
    }
    if (!check_image_dims(w, h, max_dim, max_pixels, err)) return false;
    if (maxval == 0u || maxval > 65535u) {
        err = "invalid PPM P6 maxval";
        return false;
    }
    /* Exactly one whitespace character separates maxval from raster bytes */
    if (pos >= len || !is_ascii_space(static_cast<char>(data[pos]))) {
        err = "PPM P6 missing header/raster separator whitespace";
        return false;
    }
    ++pos;

    const uint64_t total_samples = static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 3ull;
    const uint64_t need_bytes = total_samples * ((maxval > 255u) ? 2ull : 1ull);
    if (need_bytes > static_cast<uint64_t>(len - pos)) {
        err = "PPM P6 raster data truncated";
        return false;
    }

    out_rgb.resize(static_cast<size_t>(total_samples));
    const uint8_t* src = data + pos;
    if (maxval == 255u) {
        std::memcpy(out_rgb.data(), src, static_cast<size_t>(total_samples));
    } else if (maxval < 255u) {
        for (size_t i = 0u; i < static_cast<size_t>(total_samples); ++i) {
            const uint32_t v = std::min<uint32_t>(static_cast<uint32_t>(src[i]), maxval);
            out_rgb[i] = static_cast<uint8_t>((v * 255u + (maxval / 2u)) / maxval);
        }
    } else {
        for (size_t i = 0u; i < static_cast<size_t>(total_samples); ++i) {
            const uint32_t v = std::min<uint32_t>(read_be16(src + i * 2u), maxval);
            out_rgb[i] = static_cast<uint8_t>((v * 255u + (maxval / 2u)) / maxval);
        }
    }

    out_w = w;
    out_h = h;
    return true;
}

} /* namespace detail */

/* ============================================================================
 * Public API
 * ============================================================================ */

inline bool decode_base64(const std::string& in,
                          std::vector<uint8_t>& out,
                          size_t max_bytes,
                          std::string& err) {
    out.clear();
    err.clear();

    const size_t approx = (in.size() / 4u) * 3u;
    out.reserve(std::min(approx, max_bytes));

    uint8_t quad[4]{};
    int     qlen       = 0;
    int     pad_count  = 0;
    bool    seen_pad   = false;

    for (size_t i = 0u; i < in.size(); ++i) {
        const char ch = in[i];
        if (detail::is_ascii_space(ch)) continue;

        if (ch == '=') {
            if (qlen < 2) {
                out.clear();
                err = "malformed base64 padding position";
                return false;
            }
            seen_pad = true;
            quad[qlen++] = 0u;
            ++pad_count;
            if (qlen == 4) {
                const size_t emit = static_cast<size_t>(3 - pad_count);
                if (emit > max_bytes - out.size()) {
                    out.clear();
                    err = "base64 decoded payload exceeds max_bytes limit";
                    return false;
                }
                const uint32_t triple = (static_cast<uint32_t>(quad[0]) << 18u) |
                                        (static_cast<uint32_t>(quad[1]) << 12u) |
                                        (static_cast<uint32_t>(quad[2]) << 6u);
                if (emit >= 1u) out.push_back(static_cast<uint8_t>((triple >> 16u) & 0xFFu));
                if (emit >= 2u) out.push_back(static_cast<uint8_t>((triple >> 8u) & 0xFFu));
                qlen = 0;
                pad_count = 0;
            }
            continue;
        }

        if (seen_pad) {
            out.clear();
            err = "unexpected base64 characters after padding";
            return false;
        }

        const int8_t v = detail::b64_val(static_cast<unsigned char>(ch));
        if (v < 0) {
            out.clear();
            err = "invalid character in base64 payload";
            return false;
        }
        quad[qlen++] = static_cast<uint8_t>(v);
        if (qlen == 4) {
            if (3u > max_bytes - out.size()) {
                out.clear();
                err = "base64 decoded payload exceeds max_bytes limit";
                return false;
            }
            const uint32_t triple = (static_cast<uint32_t>(quad[0]) << 18u) |
                                    (static_cast<uint32_t>(quad[1]) << 12u) |
                                    (static_cast<uint32_t>(quad[2]) << 6u)  |
                                    static_cast<uint32_t>(quad[3]);
            out.push_back(static_cast<uint8_t>((triple >> 16u) & 0xFFu));
            out.push_back(static_cast<uint8_t>((triple >> 8u) & 0xFFu));
            out.push_back(static_cast<uint8_t>(triple & 0xFFu));
            qlen = 0;
        }
    }

    if (qlen != 0) {
        out.clear();
        err = "malformed base64 length";
        return false;
    }
    return true;
}

inline bool parse_image_data_uri(const std::string& uri,
                                 std::vector<uint8_t>& out_bytes,
                                 std::string& out_mime,
                                 size_t max_bytes,
                                 std::string& err) {
    out_bytes.clear();
    out_mime.clear();
    err.clear();

    /* Trim leading/trailing ASCII whitespace */
    size_t start = 0u;
    while (start < uri.size() && detail::is_ascii_space(uri[start])) ++start;
    size_t end = uri.size();
    while (end > start && detail::is_ascii_space(uri[end - 1u])) --end;

    if (end - start < 5u) {
        err = "remote image URLs are disabled; pass a base64 data URI";
        return false;
    }

    /* Case-insensitive check for "data:" prefix */
    const char* pfx = "data:";
    bool is_data_uri = true;
    for (size_t i = 0u; i < 5u; ++i) {
        if (detail::ascii_lower(uri[start + i]) != pfx[i]) {
            is_data_uri = false;
            break;
        }
    }
    if (!is_data_uri) {
        err = "remote image URLs are disabled; pass a base64 data URI";
        return false;
    }

    const size_t comma = uri.find(',', start + 5u);
    if (comma == std::string::npos || comma >= end) {
        err = "malformed image data URI: missing comma separator";
        return false;
    }

    /* Parse metadata tokens between "data:" and ',' */
    const std::string meta = uri.substr(start + 5u, comma - (start + 5u));
    std::vector<std::string> tokens;
    size_t tpos = 0u;
    while (tpos <= meta.size()) {
        size_t semi = meta.find(';', tpos);
        if (semi == std::string::npos) semi = meta.size();
        size_t ts = tpos;
        size_t te = semi;
        while (ts < te && detail::is_ascii_space(meta[ts])) ++ts;
        while (te > ts && detail::is_ascii_space(meta[te - 1u])) --te;
        std::string tok;
        tok.reserve(te - ts);
        for (size_t k = ts; k < te; ++k) tok.push_back(detail::ascii_lower(meta[k]));
        tokens.push_back(std::move(tok));
        if (semi == meta.size()) break;
        tpos = semi + 1u;
    }

    if (tokens.size() < 2u) {
        err = "malformed image data URI: expected data:image/<subtype>;base64,...";
        return false;
    }
    const std::string& mime = tokens[0];
    if (mime.size() <= 6u || mime.compare(0u, 6u, "image/") != 0) {
        err = "unsupported data URI media type (expected image/*)";
        return false;
    }
    if (tokens.back() != "base64") {
        err = "image data URI must specify ;base64 encoding";
        return false;
    }

    const std::string payload = uri.substr(comma + 1u, end - (comma + 1u));
    if (!decode_base64(payload, out_bytes, max_bytes, err)) {
        return false;
    }
    if (out_bytes.empty()) {
        err = "image data URI contains empty payload";
        return false;
    }

    out_mime = mime;
    return true;
}

namespace detail {
// Use the public simple decoder ABI. Keep the optional library loaded for
// the process lifetime, including concurrent HTTP workers.
struct WebPDecoder {
    using Info = int (*)(const uint8_t*, size_t, int*, int*);
    using Decode = uint8_t* (*)(const uint8_t*, size_t, uint8_t*, size_t, int);
    Info info = nullptr;
    Decode decode = nullptr;
    WebPDecoder() {
#if defined(__linux__)
        if (void* lib = dlopen("libwebp.so.7", RTLD_LOCAL | RTLD_NOW)) {
            info = reinterpret_cast<Info>(dlsym(lib, "WebPGetInfo"));
            decode = reinterpret_cast<Decode>(dlsym(lib, "WebPDecodeRGBInto"));
        }
#endif
    }
};

inline const WebPDecoder& webp_decoder() {
    static const WebPDecoder decoder;
    return decoder;
}

inline bool decode_webp_rgb(const uint8_t* data, size_t len, uint32_t& w, uint32_t& h,
                            std::vector<uint8_t>& rgb, std::string& err,
                            uint32_t max_dim, uint64_t max_pixels) {
    if (len < 21 || read_le32(data + 4) != len - 8 ||
        (!std::memcmp(data + 12, "VP8X", 4) && (data[20] & 2))) {
        err = "invalid or animated WebP";
        return false;
    }
    const auto& lib = webp_decoder();
    if (!lib.info || !lib.decode) {
        err = "WebP requires libwebp.so.7";
        return false;
    }
    int width = 0, height = 0;
    if (!lib.info(data, len, &width, &height) || width <= 0 || height <= 0 || width > INT32_MAX / 3) {
        err = "invalid WebP header";
        return false;
    }
    if (!check_image_dims(width, height, max_dim, max_pixels, err)) return false;
    rgb.resize(size_t(width) * height * 3);
    if (!lib.decode(data, len, rgb.data(), rgb.size(), width * 3)) {
        err = "WebP decode failed";
        return false;
    }
    w = width;
    h = height;
    return true;
}
} // namespace detail

inline bool decode_image_rgb(const uint8_t* data, size_t len,
                             uint32_t& out_w, uint32_t& out_h,
                             std::vector<uint8_t>& out_rgb,
                             std::string& err,
                             uint32_t max_dim = 16384u,
                             uint64_t max_pixels = 67108864ull) {
    out_w = 0u;
    out_h = 0u;
    out_rgb.clear();
    err.clear();

    if (data == nullptr || len < 3u) {
        err = "empty or truncated image input";
        return false;
    }

    bool ok = false;
    if (len >= 12 && !std::memcmp(data, "RIFF", 4) && !std::memcmp(data + 8, "WEBP", 4)) {
        ok = detail::decode_webp_rgb(data, len, out_w, out_h, out_rgb, err, max_dim, max_pixels);
    } else if (len >= 8u &&
        data[0] == 0x89u && data[1] == 0x50u && data[2] == 0x4Eu && data[3] == 0x47u &&
        data[4] == 0x0Du && data[5] == 0x0Au && data[6] == 0x1Au && data[7] == 0x0Au) {
        ok = detail::decode_png_rgb(data, len, out_w, out_h, out_rgb, err, max_dim, max_pixels);
    } else if (len >= 2u && data[0] == 0xFFu && data[1] == 0xD8u) {
        ok = detail::decode_jpeg_rgb(data, len, out_w, out_h, out_rgb, err, max_dim, max_pixels);
    } else if (len >= 2u && data[0] == 'B' && data[1] == 'M') {
        ok = detail::decode_bmp_rgb(data, len, out_w, out_h, out_rgb, err, max_dim, max_pixels);
    } else if (data[0] == 'P' && data[1] == '6' &&
               (detail::is_ascii_space(static_cast<char>(data[2])) || data[2] == '#')) {
        ok = detail::decode_ppm_rgb(data, len, out_w, out_h, out_rgb, err, max_dim, max_pixels);
    } else {
        err = "unsupported or unrecognized image format";
        return false;
    }

    if (!ok) {
        out_w = 0u;
        out_h = 0u;
        out_rgb.clear();
        return false;
    }
    return true;
}

} /* namespace sparkles */
