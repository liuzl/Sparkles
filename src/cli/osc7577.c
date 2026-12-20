/*
 * osc7577.c — Pure-C11, zero-dependency implementation of the
 * Program Resume Protocol (OSC 7577, Rev 0.6).
 *
 * Implements:
 *   - Compact FIPS 180-4 SHA-256 (streaming, zero heap allocations)
 *   - RFC 4648 base64 encoding
 *   - Strict UTF-8 + C0/DEL/C1 control-character validation
 *   - OSC 7577 report & clear sequence formatting within spec limits
 *   - TTY + OSC7577_TOKEN gated emission with monotonic timestamps
 *
 * Expected compile flags:
 *   gcc -O2 -std=c11 -Wall -Wextra -Wpedantic -Wno-unused-parameter \
 *       -D_POSIX_C_SOURCE=200809L -Isrc/cli
 */

#include "osc7577.h"

#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* ========================================================================== */
/* Section 1: Secure memory wipe                                               */
/* ========================================================================== */

static void secure_zero(void *ptr, size_t len) {
    volatile unsigned char *p = (volatile unsigned char *)ptr;
    while (len--) {
        *p++ = 0u;
    }
}

/* ========================================================================== */
/* Section 2: FIPS 180-4 SHA-256 (zero-dep, streaming)                         */
/* ========================================================================== */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
} Sha256Ctx;

static const uint32_t k_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_compress(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx->state[0];
    uint32_t b = ctx->state[1];
    uint32_t c = ctx->state[2];
    uint32_t d = ctx->state[3];
    uint32_t e = ctx->state[4];
    uint32_t f = ctx->state[5];
    uint32_t g = ctx->state[6];
    uint32_t h = ctx->state[7];

    for (int i = 0; i < 64; i++) {
        uint32_t S1  = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch  = (e & f) ^ ((~e) & g);
        uint32_t t1  = h + S1 + ch + k_sha256_k[i] + w[i];
        uint32_t S0  = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2  = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;

    secure_zero(w, sizeof(w));
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen   = 0u;
    ctx->buflen   = 0u;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    if (!data || len == 0u) {
        return;
    }
    ctx->bitlen += (uint64_t)len * 8u;

    size_t off = 0u;
    if (ctx->buflen > 0u) {
        size_t need = 64u - ctx->buflen;
        size_t take = len < need ? len : need;
        memcpy(ctx->buf + ctx->buflen, data, take);
        ctx->buflen += take;
        off += take;
        if (ctx->buflen == 64u) {
            sha256_compress(ctx, ctx->buf);
            ctx->buflen = 0u;
        }
    }

    while (len - off >= 64u) {
        sha256_compress(ctx, data + off);
        off += 64u;
    }

    if (off < len) {
        size_t rem = len - off;
        memcpy(ctx->buf, data + off, rem);
        ctx->buflen = rem;
    }
}

static void sha256_final_hex(Sha256Ctx *ctx, char out_hex[65]) {
    static const char hex_digits[] = "0123456789abcdef";

    ctx->buf[ctx->buflen++] = 0x80u;
    if (ctx->buflen > 56u) {
        memset(ctx->buf + ctx->buflen, 0, 64u - ctx->buflen);
        sha256_compress(ctx, ctx->buf);
        ctx->buflen = 0u;
    }
    memset(ctx->buf + ctx->buflen, 0, 56u - ctx->buflen);

    uint64_t bits = ctx->bitlen;
    for (int i = 0; i < 8; i++) {
        ctx->buf[63 - i] = (uint8_t)(bits & 0xffu);
        bits >>= 8;
    }
    sha256_compress(ctx, ctx->buf);

    for (int i = 0; i < 8; i++) {
        uint32_t v = ctx->state[i];
        out_hex[i * 8 + 0] = hex_digits[(v >> 28) & 0xfu];
        out_hex[i * 8 + 1] = hex_digits[(v >> 24) & 0xfu];
        out_hex[i * 8 + 2] = hex_digits[(v >> 20) & 0xfu];
        out_hex[i * 8 + 3] = hex_digits[(v >> 16) & 0xfu];
        out_hex[i * 8 + 4] = hex_digits[(v >> 12) & 0xfu];
        out_hex[i * 8 + 5] = hex_digits[(v >> 8) & 0xfu];
        out_hex[i * 8 + 6] = hex_digits[(v >> 4) & 0xfu];
        out_hex[i * 8 + 7] = hex_digits[v & 0xfu];
    }
    out_hex[64] = '\0';

    secure_zero(ctx, sizeof(*ctx));
}

void osc7577_sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    Sha256Ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final_hex(&ctx, out_hex);
}

void osc7577_compute_mac(const char *body, size_t body_len,
                         const char *token, size_t token_len,
                         char out_hex[65]) {
    static const uint8_t colon = (uint8_t)':';
    Sha256Ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, (const uint8_t *)body, body_len);
    sha256_update(&ctx, &colon, 1u);
    sha256_update(&ctx, (const uint8_t *)token, token_len);
    sha256_final_hex(&ctx, out_hex);
}

/* ========================================================================== */
/* Section 3: RFC 4648 Base64 encoding                                         */
/* ========================================================================== */

int osc7577_base64_encode(const uint8_t *src, size_t src_len,
                          char *dst, size_t dst_cap, size_t *out_len) {
    static const char b64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    if (!dst || dst_cap == 0u || (src_len > 0u && !src)) {
        return OSC7577_ERR_INVALID;
    }

    size_t encoded_len = ((src_len + 2u) / 3u) * 4u;
    if (encoded_len >= dst_cap) {
        dst[0] = '\0';
        return OSC7577_ERR_TOO_LONG;
    }

    size_t j = 0u;
    size_t i = 0u;
    while (i + 3u <= src_len) {
        uint32_t v = ((uint32_t)src[i] << 16) |
                     ((uint32_t)src[i + 1] << 8) |
                     ((uint32_t)src[i + 2]);
        dst[j++] = b64[(v >> 18) & 0x3fu];
        dst[j++] = b64[(v >> 12) & 0x3fu];
        dst[j++] = b64[(v >> 6) & 0x3fu];
        dst[j++] = b64[v & 0x3fu];
        i += 3u;
    }

    size_t rem = src_len - i;
    if (rem == 1u) {
        uint32_t v = (uint32_t)src[i] << 16;
        dst[j++] = b64[(v >> 18) & 0x3fu];
        dst[j++] = b64[(v >> 12) & 0x3fu];
        dst[j++] = '=';
        dst[j++] = '=';
    } else if (rem == 2u) {
        uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1] << 8);
        dst[j++] = b64[(v >> 18) & 0x3fu];
        dst[j++] = b64[(v >> 12) & 0x3fu];
        dst[j++] = b64[(v >> 6) & 0x3fu];
        dst[j++] = '=';
    }

    dst[j] = '\0';
    if (out_len) {
        *out_len = j;
    }
    return OSC7577_OK;
}

/* ========================================================================== */
/* Section 4: UTF-8, control-character, and path validation                    */
/* ========================================================================== */

bool osc7577_validate_text(const char *s, size_t len) {
    if (!s && len > 0u) {
        return false;
    }

    size_t i = 0u;
    while (i < len) {
        uint8_t b0 = (uint8_t)s[i];
        uint32_t cp = 0u;
        size_t need = 0u;

        if (b0 < 0x80u) {
            cp = b0;
            need = 1u;
        } else if ((b0 & 0xe0u) == 0xc0u) {
            if (b0 < 0xc2u) {
                return false; /* overlong 2-byte sequence */
            }
            need = 2u;
            if (i + need > len) {
                return false;
            }
            uint8_t b1 = (uint8_t)s[i + 1];
            if ((b1 & 0xc0u) != 0x80u) {
                return false;
            }
            cp = ((uint32_t)(b0 & 0x1fu) << 6) | (uint32_t)(b1 & 0x3fu);
        } else if ((b0 & 0xf0u) == 0xe0u) {
            need = 3u;
            if (i + need > len) {
                return false;
            }
            uint8_t b1 = (uint8_t)s[i + 1];
            uint8_t b2 = (uint8_t)s[i + 2];
            if ((b1 & 0xc0u) != 0x80u || (b2 & 0xc0u) != 0x80u) {
                return false;
            }
            if (b0 == 0xe0u && b1 < 0xa0u) {
                return false; /* overlong 3-byte sequence */
            }
            if (b0 == 0xedu && b1 >= 0xa0u) {
                return false; /* UTF-16 surrogate U+D800..U+DFFF */
            }
            cp = ((uint32_t)(b0 & 0x0fu) << 12) |
                 ((uint32_t)(b1 & 0x3fu) << 6) |
                 (uint32_t)(b2 & 0x3fu);
        } else if ((b0 & 0xf8u) == 0xf0u) {
            if (b0 > 0xf4u) {
                return false;
            }
            need = 4u;
            if (i + need > len) {
                return false;
            }
            uint8_t b1 = (uint8_t)s[i + 1];
            uint8_t b2 = (uint8_t)s[i + 2];
            uint8_t b3 = (uint8_t)s[i + 3];
            if ((b1 & 0xc0u) != 0x80u || (b2 & 0xc0u) != 0x80u ||
                (b3 & 0xc0u) != 0x80u) {
                return false;
            }
            if (b0 == 0xf0u && b1 < 0x90u) {
                return false; /* overlong 4-byte sequence */
            }
            if (b0 == 0xf4u && b1 > 0x8fu) {
                return false; /* > U+10FFFF */
            }
            cp = ((uint32_t)(b0 & 0x07u) << 18) |
                 ((uint32_t)(b1 & 0x3fu) << 12) |
                 ((uint32_t)(b2 & 0x3fu) << 6) |
                 (uint32_t)(b3 & 0x3fu);
        } else {
            return false; /* stray continuation or invalid lead byte */
        }

        /* Reject C0 (U+0000..U+001F), DEL (U+007F), and C1 (U+0080..U+009F). */
        if (cp <= 0x1fu || cp == 0x7fu || (cp >= 0x80u && cp <= 0x9fu)) {
            return false;
        }
        i += need;
    }

    return true;
}

static bool is_valid_argv0(const char *s, size_t len) {
    if (!s || len == 0u) {
        return false;
    }
    if (!osc7577_validate_text(s, len)) {
        return false;
    }
    /* Absolute POSIX path: starts with '/'. */
    if (s[0] == '/') {
        return true;
    }
    /* Bare command name: no '/' and cannot start with '-'. */
    if (s[0] == '-') {
        return false;
    }
    if (memchr(s, '/', len) != NULL) {
        return false; /* relative path such as "./sparkles" or "build/sparkles" */
    }
    return true;
}

static bool is_valid_abs_path(const char *s, size_t len) {
    if (!s || len == 0u || s[0] != '/') {
        return false;
    }
    return osc7577_validate_text(s, len);
}

static bool has_dot_segments(const char *path) {
    if (strstr(path, "/./") != NULL || strstr(path, "/../") != NULL) {
        return true;
    }
    size_t n = strlen(path);
    if (n >= 2u && strcmp(path + n - 2u, "/.") == 0) {
        return true;
    }
    if (n >= 3u && strcmp(path + n - 3u, "/..") == 0) {
        return true;
    }
    return false;
}

int osc7577_resolve_exe(const char *argv0, char *buf, size_t bufsz) {
    if (!buf || bufsz < 2u) {
        return OSC7577_ERR_INVALID;
    }
    buf[0] = '\0';

    /* 1. Clean absolute path passed in argv[0] (preserves Nix/user symlinks). */
    if (argv0 && argv0[0] == '/' && !has_dot_segments(argv0)) {
        size_t n = strlen(argv0);
        if (n >= bufsz) {
            return OSC7577_ERR_TOO_LONG;
        }
        if (!osc7577_validate_text(argv0, n)) {
            return OSC7577_ERR_UTF8_CTRL;
        }
        memcpy(buf, argv0, n + 1u);
        return OSC7577_OK;
    }

    /* 2. Bare command name on PATH (no '/', not starting with '-'). */
    if (argv0 && argv0[0] != '\0' && argv0[0] != '-' &&
        strchr(argv0, '/') == NULL) {
        size_t n = strlen(argv0);
        if (n >= bufsz) {
            return OSC7577_ERR_TOO_LONG;
        }
        if (!osc7577_validate_text(argv0, n)) {
            return OSC7577_ERR_UTF8_CTRL;
        }
        memcpy(buf, argv0, n + 1u);
        return OSC7577_OK;
    }

    /* 3. Relative path (e.g. "./build/sparkles") or NULL: resolve via realpath
     *    or /proc/self/exe. */
    if (argv0 && argv0[0] != '\0') {
        char resolved[PATH_MAX];
        if (realpath(argv0, resolved) != NULL && resolved[0] == '/') {
            size_t n = strlen(resolved);
            if (n < bufsz && osc7577_validate_text(resolved, n)) {
                memcpy(buf, resolved, n + 1u);
                return OSC7577_OK;
            }
        }
    }

    {
        char exe_path[PATH_MAX];
        ssize_t len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1u);
        if (len > 0) {
            exe_path[len] = '\0';
            if ((size_t)len >= bufsz) {
                return OSC7577_ERR_TOO_LONG;
            }
            if (!is_valid_abs_path(exe_path, (size_t)len)) {
                return OSC7577_ERR_BAD_PATH;
            }
            memcpy(buf, exe_path, (size_t)len + 1u);
            return OSC7577_OK;
        }
    }

    return OSC7577_ERR_BAD_PATH;
}

/* ========================================================================== */
/* Section 5: OSC 7577 sequence formatting                                     */
/* ========================================================================== */

/* Fixed overhead around <body>:
 *   "\x1b]7577;" (7) + ":mac=" (5) + 64 hex (64) + "\x1b\\" (2) = 78 bytes. */
#define OSC7577_PREFIX_STR     "\x1b]7577;"
#define OSC7577_PREFIX_LEN     7u
#define OSC7577_MAC_SEP_STR    ":mac="
#define OSC7577_MAC_SEP_LEN    5u
#define OSC7577_ST_STR         "\x1b\\"
#define OSC7577_ST_LEN         2u
#define OSC7577_ENVELOPE_LEN   (OSC7577_PREFIX_LEN + OSC7577_MAC_SEP_LEN + \
                                OSC7577_SHA256_HEX_LEN + OSC7577_ST_LEN)
#define OSC7577_MAX_BODY_LEN   (OSC7577_MAX_TOTAL_LEN - OSC7577_ENVELOPE_LEN)

static int append_str(char *buf, size_t cap, size_t *pos,
                      const char *s, size_t n) {
    if (*pos + n > cap) {
        return OSC7577_ERR_TOO_LONG;
    }
    memcpy(buf + *pos, s, n);
    *pos += n;
    return OSC7577_OK;
}

static int finalize_sequence(char *out, size_t out_cap, size_t *out_len,
                             const char *body, size_t body_len,
                             const char *token, size_t token_len) {
    size_t total_len = OSC7577_ENVELOPE_LEN + body_len;
    if (total_len > OSC7577_MAX_TOTAL_LEN || total_len >= out_cap) {
        if (out_cap > 0u) {
            out[0] = '\0';
        }
        return OSC7577_ERR_TOO_LONG;
    }

    char mac_hex[65];
    osc7577_compute_mac(body, body_len, token, token_len, mac_hex);

    size_t pos = 0u;
    memcpy(out + pos, OSC7577_PREFIX_STR, OSC7577_PREFIX_LEN);
    pos += OSC7577_PREFIX_LEN;
    memcpy(out + pos, body, body_len);
    pos += body_len;
    memcpy(out + pos, OSC7577_MAC_SEP_STR, OSC7577_MAC_SEP_LEN);
    pos += OSC7577_MAC_SEP_LEN;
    memcpy(out + pos, mac_hex, OSC7577_SHA256_HEX_LEN);
    pos += OSC7577_SHA256_HEX_LEN;
    memcpy(out + pos, OSC7577_ST_STR, OSC7577_ST_LEN);
    pos += OSC7577_ST_LEN;
    out[pos] = '\0';

    if (out_len) {
        *out_len = pos;
    }
    return OSC7577_OK;
}

int osc7577_format_report(char *out, size_t out_cap, size_t *out_len,
                          pid_t pid, int64_t timestamp,
                          const char *const *argv, int argc,
                          const char *cwd,
                          const char *token) {
    if (!out || out_cap == 0u) {
        return OSC7577_ERR_INVALID;
    }
    out[0] = '\0';
    if (out_len) {
        *out_len = 0u;
    }

    if (pid <= 0 || timestamp <= 0 || !argv || argc < 1 ||
        argc > OSC7577_MAX_ARGV || !token || token[0] == '\0') {
        return OSC7577_ERR_INVALID;
    }

    size_t token_len = strlen(token);
    if (token_len > OSC7577_MAX_TOKEN_LEN) {
        return OSC7577_ERR_INVALID;
    }

    /* Validate argv[0] (must be absolute path or valid bare command name). */
    if (!argv[0]) {
        return OSC7577_ERR_INVALID;
    }
    size_t a0_len = strlen(argv[0]);
    if (!osc7577_validate_text(argv[0], a0_len)) {
        return OSC7577_ERR_UTF8_CTRL;
    }
    if (!is_valid_argv0(argv[0], a0_len)) {
        return OSC7577_ERR_BAD_PATH;
    }

    /* Validate argv[1..argc-1] (empty strings allowed; UTF-8 + no control chars). */
    for (int i = 1; i < argc; i++) {
        if (!argv[i]) {
            return OSC7577_ERR_INVALID;
        }
        size_t alen = strlen(argv[i]);
        if (!osc7577_validate_text(argv[i], alen)) {
            return OSC7577_ERR_UTF8_CTRL;
        }
    }

    /* Validate optional cwd (must be absolute POSIX path, valid UTF-8, no ctrl). */
    size_t cwd_len = 0u;
    if (cwd) {
        cwd_len = strlen(cwd);
        if (!osc7577_validate_text(cwd, cwd_len)) {
            return OSC7577_ERR_UTF8_CTRL;
        }
        if (!is_valid_abs_path(cwd, cwd_len)) {
            return OSC7577_ERR_BAD_PATH;
        }
    }

    char body[OSC7577_MAX_BODY_LEN + 1u];
    size_t bpos = 0u;

    int hdr_n = snprintf(body, sizeof(body), "pid=%lld:time=%lld:argv=",
                         (long long)pid, (long long)timestamp);
    if (hdr_n <= 0 || (size_t)hdr_n > OSC7577_MAX_BODY_LEN) {
        return OSC7577_ERR_TOO_LONG;
    }
    bpos = (size_t)hdr_n;

    for (int i = 0; i < argc; i++) {
        if (i > 0) {
            if (append_str(body, OSC7577_MAX_BODY_LEN, &bpos, ",", 1u) != OSC7577_OK) {
                return OSC7577_ERR_TOO_LONG;
            }
        }
        size_t alen = strlen(argv[i]);
        size_t b64_len = 0u;
        size_t avail = (OSC7577_MAX_BODY_LEN - bpos) + 1u;
        int rc = osc7577_base64_encode((const uint8_t *)argv[i], alen,
                                       body + bpos, avail, &b64_len);
        if (rc != OSC7577_OK) {
            return rc;
        }
        bpos += b64_len;
    }

    if (cwd) {
        if (append_str(body, OSC7577_MAX_BODY_LEN, &bpos, ":cwd=", 5u) != OSC7577_OK) {
            return OSC7577_ERR_TOO_LONG;
        }
        size_t b64_len = 0u;
        size_t avail = (OSC7577_MAX_BODY_LEN - bpos) + 1u;
        int rc = osc7577_base64_encode((const uint8_t *)cwd, cwd_len,
                                       body + bpos, avail, &b64_len);
        if (rc != OSC7577_OK) {
            return rc;
        }
        bpos += b64_len;
    }

    body[bpos] = '\0';
    return finalize_sequence(out, out_cap, out_len, body, bpos, token, token_len);
}

int osc7577_format_clear(char *out, size_t out_cap, size_t *out_len,
                         pid_t pid, int64_t timestamp,
                         const char *token) {
    if (!out || out_cap == 0u) {
        return OSC7577_ERR_INVALID;
    }
    out[0] = '\0';
    if (out_len) {
        *out_len = 0u;
    }

    if (pid <= 0 || timestamp <= 0 || !token || token[0] == '\0') {
        return OSC7577_ERR_INVALID;
    }

    size_t token_len = strlen(token);
    if (token_len > OSC7577_MAX_TOKEN_LEN) {
        return OSC7577_ERR_INVALID;
    }

    char body[128];
    int n = snprintf(body, sizeof(body), "pid=%lld:time=%lld:clear=1",
                     (long long)pid, (long long)timestamp);
    if (n <= 0 || (size_t)n >= sizeof(body)) {
        return OSC7577_ERR_TOO_LONG;
    }

    return finalize_sequence(out, out_cap, out_len, body, (size_t)n,
                             token, token_len);
}

/* ========================================================================== */
/* Section 6: TTY-gated session emitter                                        */
/* ========================================================================== */

static int write_all_fd(int fd, const char *data, size_t len) {
    size_t off = 0u;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN) {
                struct pollfd pfd;
                pfd.fd      = fd;
                pfd.events  = POLLOUT;
                pfd.revents = 0;
                if (poll(&pfd, 1, 100) < 0 && errno != EINTR) {
                    return OSC7577_ERR_IO;
                }
                continue;
            }
            return OSC7577_ERR_IO;
        }
        if (n == 0) {
            return OSC7577_ERR_IO;
        }
        off += (size_t)n;
    }
    return OSC7577_OK;
}

static int64_t next_monotonic_unix_sec(int64_t last_time) {
    int64_t now = (int64_t)time(NULL);
    if (now < 1) {
        now = 1;
    }
    if (now < last_time) {
        now = last_time;
    }
    return now;
}

void osc7577_session_init(Osc7577Session *sess, int tty_fd, bool strip_env) {
    if (!sess) {
        return;
    }
    memset(sess, 0, sizeof(*sess));
    sess->fd = -1;

    if (tty_fd < 0 || !isatty(tty_fd)) {
        return;
    }

    const char *tok = getenv(OSC7577_ENV_TOKEN);
    if (!tok || tok[0] == '\0') {
        return;
    }

    size_t tok_len = strlen(tok);
    if (tok_len > OSC7577_MAX_TOKEN_LEN) {
        return;
    }

    memcpy(sess->token, tok, tok_len + 1u);
    sess->fd        = tty_fd;
    sess->last_time = 0;
    sess->active    = true;
    sess->reported  = false;

    if (strip_env) {
        unsetenv(OSC7577_ENV_TOKEN);
    }
}

int osc7577_session_report(Osc7577Session *sess,
                           const char *const *argv, int argc,
                           const char *cwd) {
    if (!sess || !sess->active) {
        return OSC7577_OK;
    }
    if (sess->fd < 0 || !isatty(sess->fd)) {
        return OSC7577_OK;
    }

    int64_t now = next_monotonic_unix_sec(sess->last_time);
    char seq[OSC7577_MAX_TOTAL_LEN + 1u];
    size_t seq_len = 0u;

    int rc = osc7577_format_report(seq, sizeof(seq), &seq_len,
                                   getpid(), now, argv, argc, cwd,
                                   sess->token);
    if (rc != OSC7577_OK) {
        /* Per OSC 7577 spec: if a program's new command cannot be reported
         * (e.g. control character or >2048 bytes), clear any earlier record
         * so the stale command is not resumed in its place. */
        if (sess->reported) {
            (void)osc7577_session_clear(sess);
        }
        return rc;
    }

    rc = write_all_fd(sess->fd, seq, seq_len);
    if (rc == OSC7577_OK) {
        sess->reported  = true;
        sess->last_time = now;
    }
    return rc;
}

int osc7577_session_clear(Osc7577Session *sess) {
    if (!sess || !sess->active || !sess->reported) {
        return OSC7577_OK;
    }
    if (sess->fd < 0 || !isatty(sess->fd)) {
        sess->reported = false;
        return OSC7577_OK;
    }

    int64_t now = next_monotonic_unix_sec(sess->last_time);
    char seq[256];
    size_t seq_len = 0u;

    int rc = osc7577_format_clear(seq, sizeof(seq), &seq_len,
                                  getpid(), now, sess->token);
    if (rc != OSC7577_OK) {
        return rc;
    }

    rc = write_all_fd(sess->fd, seq, seq_len);
    sess->reported  = false;
    sess->last_time = now;
    return rc;
}

void osc7577_session_destroy(Osc7577Session *sess) {
    if (!sess) {
        return;
    }
    secure_zero(sess->token, sizeof(sess->token));
    sess->fd        = -1;
    sess->last_time = 0;
    sess->active    = false;
    sess->reported  = false;
}
