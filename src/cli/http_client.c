/*
 * http_client.c — minimal blocking HTTP/1.1 GET client (pure C11 + POSIX).
 *
 * Zero dependencies beyond libc/POSIX. Uses getaddrinfo for resolution,
 * non-blocking connect with poll() enforcing a single total deadline across
 * connect, send, and recv phases. Supports Content-Length, chunked
 * Transfer-Encoding, and read-to-EOF response bodies.
 */

#include "sparkles_cli.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#define HTTP_MAX_BODY_BYTES (4u * 1024u * 1024u) /* 4 MiB cap */
#define HTTP_RECV_CHUNK     8192u
#define HTTP_HEADER_CAP     65536u

/* ---- monotonic clock (sub-ms precision for latency) ---------------------- */

static double mono_ms_precise(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static uint64_t mono_ms_u64(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0u;
    }
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

/* ---- growable byte buffer ------------------------------------------------- */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} ByteBuf;

static bool bb_reserve(ByteBuf *bb, size_t need) {
    if (need <= bb->cap) {
        return true;
    }
    size_t ncap = (bb->cap == 0u) ? HTTP_RECV_CHUNK : bb->cap;
    while (ncap < need) {
        ncap *= 2u;
    }
    if (ncap > HTTP_MAX_BODY_BYTES + HTTP_HEADER_CAP) {
        ncap = HTTP_MAX_BODY_BYTES + HTTP_HEADER_CAP;
    }
    if (ncap < need) {
        return false; /* would exceed hard cap */
    }
    char *nb = (char *)realloc(bb->data, ncap);
    if (!nb) {
        return false;
    }
    bb->data = nb;
    bb->cap  = ncap;
    return true;
}

static bool bb_append(ByteBuf *bb, const char *src, size_t n) {
    if (bb->len + n > HTTP_MAX_BODY_BYTES + HTTP_HEADER_CAP) {
        return false;
    }
    if (!bb_reserve(bb, bb->len + n)) {
        return false;
    }
    memcpy(bb->data + bb->len, src, n);
    bb->len += n;
    return true;
}

static void bb_free(ByteBuf *bb) {
    free(bb->data);
    bb->data = NULL;
    bb->len  = 0u;
    bb->cap  = 0u;
}

/* ---- case-insensitive header search --------------------------------------- */

/* Find header `name` in the header block [hdr, hdr_len). Returns pointer to
 * the value start (after ": ") and sets *val_len, or NULL if absent. */
static const char *find_header(const char *hdr, size_t hdr_len,
                               const char *name, size_t *val_len) {
    size_t name_len = strlen(name);
    size_t pos = 0u;
    /* Skip the status line (first line) */
    while (pos < hdr_len && hdr[pos] != '\n') {
        pos++;
    }
    if (pos < hdr_len) {
        pos++; /* consume '\n' */
    }
    while (pos < hdr_len) {
        size_t line_start = pos;
        while (pos < hdr_len && hdr[pos] != '\n') {
            pos++;
        }
        size_t line_len = pos - line_start;
        if (pos < hdr_len) {
            pos++; /* consume '\n' */
        }
        /* Strip trailing '\r' */
        if (line_len > 0u && hdr[line_start + line_len - 1u] == '\r') {
            line_len--;
        }
        if (line_len == 0u) {
            break; /* end of headers */
        }
        if (line_len > name_len &&
            strncasecmp(hdr + line_start, name, name_len) == 0 &&
            hdr[line_start + name_len] == ':') {
            size_t vstart = line_start + name_len + 1u;
            /* Skip leading whitespace after ':' */
            while (vstart < line_start + line_len &&
                   (hdr[vstart] == ' ' || hdr[vstart] == '\t')) {
                vstart++;
            }
            *val_len = (line_start + line_len) - vstart;
            return hdr + vstart;
        }
    }
    return NULL;
}

/* ---- chunked decoding ------------------------------------------------------ */

/* Decode chunked body in-place. `src`/`src_len` is the raw chunked payload.
 * Returns 0 on success (out/ out_len set), non-zero on malformed input. */
static int decode_chunked(const char *src, size_t src_len,
                          char **out, size_t *out_len) {
    ByteBuf decoded = { NULL, 0u, 0u };
    size_t pos = 0u;

    for (;;) {
        /* Parse chunk size line (hex, possibly with chunk extensions) */
        size_t line_start = pos;
        while (pos < src_len && src[pos] != '\n') {
            pos++;
        }
        if (pos >= src_len) {
            bb_free(&decoded);
            return -1; /* unterminated chunk-size line */
        }
        size_t line_len = pos - line_start;
        pos++; /* consume '\n' */
        /* Strip '\r' */
        if (line_len > 0u && src[line_start + line_len - 1u] == '\r') {
            line_len--;
        }
        /* Parse hex size, stop at ';' (chunk extension) */
        size_t i = 0u;
        unsigned long long chunk_size = 0ull;
        bool saw_digit = false;
        while (i < line_len) {
            char c = src[line_start + i];
            int digit;
            if (c >= '0' && c <= '9')      digit = c - '0';
            else if (c >= 'a' && c <= 'f') digit = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') digit = c - 'A' + 10;
            else break;
            if (chunk_size > (unsigned long long)HTTP_MAX_BODY_BYTES) {
                bb_free(&decoded);
                return -1;
            }
            chunk_size = chunk_size * 16u + (unsigned long long)digit;
            saw_digit = true;
            i++;
        }
        if (!saw_digit) {
            bb_free(&decoded);
            return -1;
        }
        if (chunk_size == 0ull) {
            /* Last chunk. Consume optional trailers until empty line. */
            for (;;) {
                if (pos >= src_len) {
                    break; /* EOF after last-chunk is acceptable */
                }
                size_t tstart = pos;
                while (pos < src_len && src[pos] != '\n') {
                    pos++;
                }
                size_t tlen = pos - tstart;
                if (pos < src_len) {
                    pos++;
                }
                if (tlen > 0u && src[tstart + tlen - 1u] == '\r') {
                    tlen--;
                }
                if (tlen == 0u) {
                    break; /* empty line = end of trailers */
                }
            }
            break;
        }
        if (chunk_size > HTTP_MAX_BODY_BYTES ||
            decoded.len > HTTP_MAX_BODY_BYTES - (size_t)chunk_size) {
            bb_free(&decoded);
            return -1;
        }
        if (pos + (size_t)chunk_size > src_len) {
            bb_free(&decoded);
            return -1; /* truncated chunk data */
        }
        if (!bb_append(&decoded, src + pos, (size_t)chunk_size)) {
            bb_free(&decoded);
            return -1;
        }
        pos += (size_t)chunk_size;
        /* Expect CRLF after chunk data */
        if (pos < src_len && src[pos] == '\r') {
            pos++;
        }
        if (pos < src_len && src[pos] == '\n') {
            pos++;
        }
    }

    if (decoded.len > HTTP_MAX_BODY_BYTES ||
        !bb_reserve(&decoded, decoded.len + 1u)) {
        bb_free(&decoded);
        return -1;
    }
    decoded.data[decoded.len] = '\0';
    *out = decoded.data;
    *out_len = decoded.len;
    return 0;
}

/* ---- poll helper with deadline --------------------------------------------- */

/* Wait until fd is readable/writable or the absolute deadline passes.
 * Returns 1 when ready, 0 on timeout, -1 on error. */
static int wait_fd(int fd, short events, uint64_t deadline_ms) {
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = events;
    pfd.revents = 0;

    for (;;) {
        uint64_t now = mono_ms_u64();
        if (now >= deadline_ms) {
            return 0;
        }
        uint64_t remaining = deadline_ms - now;
        int timeout = (remaining > 2147483647u) ? 2147483647 : (int)remaining;
        int rc = poll(&pfd, 1u, timeout);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (rc == 0) {
            return 0; /* timeout */
        }
        if (pfd.revents & (events | POLLERR | POLLHUP)) {
            return 1;
        }
        /* Spurious wakeup (e.g. POLLNVAL); loop to re-check deadline. */
        if (pfd.revents & POLLNVAL) {
            return -1;
        }
    }
}

/* ---- public API ------------------------------------------------------------ */

void http_response_free(HttpResponse *r) {
    if (!r) {
        return;
    }
    free(r->body);
    memset(r, 0, sizeof(*r));
}

static void set_err(HttpResponse *out, const char *msg) {
    snprintf(out->err, sizeof(out->err), "%s", msg);
}

int http_get(const char *host, int port, const char *path, int timeout_ms,
             HttpResponse *out) {
    memset(out, 0, sizeof(*out));

    if (!host || !*host || port <= 0 || port > 65535 || !path || !*path) {
        set_err(out, "invalid argument");
        return -1;
    }
    for (const char *p = host; *p; ++p) {
        if (*p == '\r' || *p == '\n' || *p == ' ' || *p == '\t') {
            set_err(out, "invalid character in host");
            return -1;
        }
    }
    for (const char *p = path; *p; ++p) {
        if (*p == '\r' || *p == '\n' || *p == ' ' || *p == '\t') {
            set_err(out, "invalid character in path");
            return -1;
        }
    }
    if (timeout_ms <= 0) {
        timeout_ms = 5000;
    }

    const double t_start = mono_ms_precise();
    const uint64_t deadline_ms = mono_ms_u64() + (uint64_t)timeout_ms;

    /* Treat 0.0.0.0 as 127.0.0.1 for client connects (servers bind 0.0.0.0
     * but clients must connect to a specific address). Also strip optional
     * IPv6 brackets for getaddrinfo while keeping them for Host:. */
    char unbracketed_host[128];
    const char *connect_host = host;
    const char *host_hdr = host;
    bool is_ipv6_literal = false;
    if (host[0] == '[') {
        size_t hlen = strlen(host);
        if (hlen >= 3u && host[hlen - 1u] == ']' &&
            hlen - 2u < sizeof(unbracketed_host)) {
            memcpy(unbracketed_host, host + 1, hlen - 2u);
            unbracketed_host[hlen - 2u] = '\0';
            connect_host = unbracketed_host;
            host_hdr = unbracketed_host;
            is_ipv6_literal = true;
        }
    } else if (strchr(host, ':') != NULL) {
        is_ipv6_literal = true;
    }
    if (strcmp(connect_host, "0.0.0.0") == 0) {
        connect_host = "127.0.0.1";
    }

    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);

    /* ---- resolve ---- */
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = 0;

    struct addrinfo *res = NULL;
    int gai_rc = getaddrinfo(connect_host, port_str, &hints, &res);
    if (gai_rc != 0 || !res) {
        set_err(out, "getaddrinfo failed");
        return -1;
    }

    /* Prefer IPv4: partition results, try AF_INET first, then others. */
    struct addrinfo *ai = NULL;
    int fd = -1;
    int last_errno = 0;

    for (int pass = 0; pass < 2 && fd < 0; ++pass) {
        for (ai = res; ai != NULL; ai = ai->ai_next) {
            bool is_v4 = (ai->ai_family == AF_INET);
            if ((pass == 0 && !is_v4) || (pass == 1 && is_v4)) {
                continue;
            }
            fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if (fd < 0) {
                last_errno = errno;
                continue;
            }
            /* Set non-blocking */
            int flags = fcntl(fd, F_GETFL, 0);
            if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
                last_errno = errno;
                close(fd);
                fd = -1;
                continue;
            }
            int crc = connect(fd, ai->ai_addr, ai->ai_addrlen);
            if (crc < 0 && errno != EINPROGRESS) {
                last_errno = errno;
                close(fd);
                fd = -1;
                continue;
            }
            if (crc < 0) {
                /* EINPROGRESS: wait for writability */
                int wr = wait_fd(fd, POLLOUT, deadline_ms);
                if (wr <= 0) {
                    last_errno = (wr == 0) ? ETIMEDOUT : errno;
                    close(fd);
                    fd = -1;
                    continue;
                }
                /* Check connect result via SO_ERROR */
                int so_err = 0;
                socklen_t slen = sizeof(so_err);
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) < 0 ||
                    so_err != 0) {
                    last_errno = so_err ? so_err : errno;
                    close(fd);
                    fd = -1;
                    continue;
                }
            }
            break; /* connected */
        }
    }

    if (fd < 0) {
        freeaddrinfo(res);
        snprintf(out->err, sizeof(out->err), "connect failed: %s",
                 strerror(last_errno));
        return -1;
    }
    freeaddrinfo(res);

    /* ---- send request ---- */
    char req[512];
    int req_len = snprintf(req, sizeof(req),
        is_ipv6_literal
            ? "GET %s HTTP/1.1\r\n"
              "Host: [%s]:%d\r\n"
              "Connection: close\r\n"
              "User-Agent: sparkles-cli/%s\r\n"
              "Accept: application/json\r\n"
              "\r\n"
            : "GET %s HTTP/1.1\r\n"
              "Host: %s:%d\r\n"
              "Connection: close\r\n"
              "User-Agent: sparkles-cli/%s\r\n"
              "Accept: application/json\r\n"
              "\r\n",
        path, host_hdr, port, SPARKLES_CLI_VERSION);
    if (req_len <= 0 || (size_t)req_len >= sizeof(req)) {
        close(fd);
        set_err(out, "request too long");
        return -1;
    }

    size_t sent = 0u;
    while (sent < (size_t)req_len) {
        ssize_t n = send(fd, req + sent, (size_t)req_len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                int wr = wait_fd(fd, POLLOUT, deadline_ms);
                if (wr <= 0) {
                    close(fd);
                    set_err(out, (wr == 0) ? "send timeout" : "send poll error");
                    return -1;
                }
                continue;
            }
            close(fd);
            snprintf(out->err, sizeof(out->err), "send failed: %s",
                     strerror(errno));
            return -1;
        }
        sent += (size_t)n;
    }

    /* ---- receive response ---- */
    ByteBuf raw = { NULL, 0u, 0u };
    bool header_done = false;
    size_t header_end = 0u;   /* offset just past "\r\n\r\n" */
    int status_code = 0;
    bool is_chunked = false;
    long content_length = -1;

    for (;;) {
        uint64_t now = mono_ms_u64();
        if (now >= deadline_ms) {
            bb_free(&raw);
            close(fd);
            set_err(out, "recv timeout");
            return -1;
        }

        char chunk[HTTP_RECV_CHUNK];
        ssize_t n = recv(fd, chunk, sizeof(chunk), 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                int wr = wait_fd(fd, POLLIN, deadline_ms);
                if (wr <= 0) {
                    bb_free(&raw);
                    close(fd);
                    set_err(out, (wr == 0) ? "recv timeout" : "recv poll error");
                    return -1;
                }
                continue;
            }
            bb_free(&raw);
            close(fd);
            snprintf(out->err, sizeof(out->err), "recv failed: %s",
                     strerror(errno));
            return -1;
        }
        if (n == 0) {
            break; /* EOF: server closed connection */
        }
        if (!bb_append(&raw, chunk, (size_t)n)) {
            bb_free(&raw);
            close(fd);
            set_err(out, "response too large");
            return -1;
        }

        if (!header_done) {
            /* Look for "\r\n\r\n" */
            if (raw.len >= 4u) {
                for (size_t i = 0u; i + 3u < raw.len; ++i) {
                    if (raw.data[i]   == '\r' && raw.data[i + 1u] == '\n' &&
                        raw.data[i + 2u] == '\r' && raw.data[i + 3u] == '\n') {
                        header_done = true;
                        header_end = i + 4u;
                        break;
                    }
                }
            }
            if (header_done) {
                /* Parse status line: "HTTP/1.x <status> ..." (first line only) */
                const char *nl = memchr(raw.data, '\n', header_end);
                size_t first_line_len = nl ? (size_t)(nl - raw.data) : header_end;
                const char *sp = memchr(raw.data, ' ', first_line_len);
                if (!sp) {
                    bb_free(&raw);
                    close(fd);
                    set_err(out, "malformed status line");
                    return -1;
                }
                status_code = atoi(sp + 1);
                if (status_code <= 0) {
                    bb_free(&raw);
                    close(fd);
                    set_err(out, "malformed status code");
                    return -1;
                }
                /* Parse headers */
                size_t vlen = 0u;
                const char *v = find_header(raw.data, header_end,
                                            "Transfer-Encoding", &vlen);
                if (v && vlen > 0u) {
                    /* Case-insensitive "chunked" check */
                    for (size_t i = 0u; i + 7u <= vlen; ++i) {
                        if (strncasecmp(v + i, "chunked", 7u) == 0) {
                            is_chunked = true;
                            break;
                        }
                    }
                }
                v = find_header(raw.data, header_end, "Content-Length", &vlen);
                if (v && vlen > 0u) {
                    while (vlen > 0u &&
                           (v[vlen - 1u] == ' ' || v[vlen - 1u] == '\t')) {
                        vlen--;
                    }
                    char cl_buf[32];
                    if (vlen == 0u || vlen >= sizeof(cl_buf) ||
                        !isdigit((unsigned char)v[0])) {
                        bb_free(&raw);
                        close(fd);
                        set_err(out, "malformed Content-Length");
                        return -1;
                    }
                    memcpy(cl_buf, v, vlen);
                    cl_buf[vlen] = '\0';
                    char *end = NULL;
                    errno = 0;
                    unsigned long long parsed_cl = strtoull(cl_buf, &end, 10);
                    if (errno != 0 || end == cl_buf || *end != '\0' ||
                        parsed_cl > (unsigned long long)HTTP_MAX_BODY_BYTES) {
                        bb_free(&raw);
                        close(fd);
                        set_err(out, "invalid Content-Length");
                        return -1;
                    }
                    content_length = (long)parsed_cl;
                }
            }
        }

        /* Early exit: we have the full body already */
        if (header_done && !is_chunked && content_length >= 0) {
            size_t body_have = raw.len - header_end;
            if (body_have >= (size_t)content_length) {
                break;
            }
        }
    }

    close(fd);

    if (!header_done) {
        bb_free(&raw);
        set_err(out, "no HTTP response received");
        return -1;
    }

    /* ---- assemble body ---- */
    const char *body_ptr = raw.data + header_end;
    size_t body_len = raw.len - header_end;
    char *final_body = NULL;
    size_t final_len = 0u;

    if (is_chunked) {
        if (decode_chunked(body_ptr, body_len, &final_body, &final_len) != 0) {
            bb_free(&raw);
            set_err(out, "malformed chunked body");
            return -1;
        }
    } else if (content_length >= 0) {
        size_t want = (size_t)content_length;
        if (want > body_len) {
            want = body_len; /* truncated; take what we have */
        }
        if (want > HTTP_MAX_BODY_BYTES) {
            want = HTTP_MAX_BODY_BYTES;
        }
        final_body = (char *)malloc(want + 1u);
        if (!final_body) {
            bb_free(&raw);
            set_err(out, "out of memory");
            return -1;
        }
        memcpy(final_body, body_ptr, want);
        final_len = want;
    } else {
        /* Read to EOF */
        size_t want = body_len;
        if (want > HTTP_MAX_BODY_BYTES) {
            want = HTTP_MAX_BODY_BYTES;
        }
        final_body = (char *)malloc(want + 1u);
        if (!final_body) {
            bb_free(&raw);
            set_err(out, "out of memory");
            return -1;
        }
        memcpy(final_body, body_ptr, want);
        final_len = want;
    }

    bb_free(&raw);

    final_body[final_len] = '\0';
    out->status = status_code;
    out->body = final_body;
    out->body_len = final_len;
    out->latency_ms = mono_ms_precise() - t_start;
    return 0;
}
