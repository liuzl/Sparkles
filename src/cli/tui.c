/*
 * tui.c — pure-C11 live ANSI terminal UI and output renderer for the
 * Sparkles monitor CLI (sparkles top).
 *
 * Zero dependencies beyond C11/POSIX (termios, sys/ioctl, signal, poll,
 * unistd). No ncurses. Flicker-free frame assembly via a growable in-memory
 * buffer flushed with synchronized output (DEC private mode 2026) and
 * explicit 1-based cursor positioning (\x1b[<row>;1H) with ANSI-aware
 * horizontal clipping and strict viewport height budgeting.
 *
 * Public entry points (declared in sparkles_cli.h):
 *   sparkles_run_top                 — interactive loop + non-interactive modes
 *   sparkles_render_snapshot_once    — one human-readable frame to any FILE*
 *   sparkles_render_interactive_frame — one strict-viewport interactive frame
 *   sparkles_tui_handle_input        — keyboard & ANSI sequence handler
 *   sparkles_tui_visible_width       — ANSI-aware visible column width
 *   sparkles_tui_clip_ansi           — ANSI-aware horizontal clipper
 *   sparkles_tui_order_slots         — active-first slot ordering & filtering
 *   sparkles_print_snapshot_json     — one compact JSON document to any FILE*
 */

#include "sparkles_cli.h"
#include "osc7577.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>

/* ========================================================================== */
/* Section 1: FrameBuf — growable in-memory string buffer                      */
/* ========================================================================== */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} FrameBuf;

static void fb_init(FrameBuf *fb) {
    fb->data = NULL;
    fb->len  = 0;
    fb->cap  = 0;
}

static void fb_free(FrameBuf *fb) {
    free(fb->data);
    fb->data = NULL;
    fb->len  = 0;
    fb->cap  = 0;
}

static void fb_reset(FrameBuf *fb) {
    fb->len = 0;
    if (fb->data) {
        fb->data[0] = '\0';
    }
}

static bool fb_reserve(FrameBuf *fb, size_t extra) {
    if (fb->len + extra + 1 <= fb->cap) {
        return true;
    }
    size_t ncap = fb->cap ? fb->cap : 4096;
    while (ncap < fb->len + extra + 1) {
        ncap *= 2;
    }
    char *nb = (char *)realloc(fb->data, ncap);
    if (!nb) {
        return false;
    }
    fb->data = nb;
    fb->cap  = ncap;
    return true;
}

static void fb_appendn(FrameBuf *fb, const char *s, size_t n) {
    if (!s || n == 0) {
        return;
    }
    if (!fb_reserve(fb, n)) {
        return;
    }
    memcpy(fb->data + fb->len, s, n);
    fb->len += n;
    fb->data[fb->len] = '\0';
}

static void fb_append(FrameBuf *fb, const char *s) {
    if (!s) {
        return;
    }
    fb_appendn(fb, s, strlen(s));
}

static void fb_putc(FrameBuf *fb, char c) {
    if (!fb_reserve(fb, 1)) {
        return;
    }
    fb->data[fb->len++] = c;
    fb->data[fb->len]   = '\0';
}

static void fb_spaces(FrameBuf *fb, int n) {
    if (n <= 0) {
        return;
    }
    if (!fb_reserve(fb, (size_t)n)) {
        return;
    }
    memset(fb->data + fb->len, ' ', (size_t)n);
    fb->len += (size_t)n;
    fb->data[fb->len] = '\0';
}

static void fb_printf(FrameBuf *fb, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list aq;
    va_copy(aq, ap);
    int n = vsnprintf(NULL, 0, fmt, aq);
    va_end(aq);
    if (n < 0) {
        va_end(ap);
        return;
    }
    if (!fb_reserve(fb, (size_t)n)) {
        va_end(ap);
        return;
    }
    vsnprintf(fb->data + fb->len, fb->cap - fb->len, fmt, ap);
    va_end(ap);
    fb->len += (size_t)n;
}

static void fb_repeat(FrameBuf *fb, const char *s, int n) {
    for (int i = 0; i < n; i++) {
        fb_append(fb, s);
    }
}

/* Append server/external string with ASCII control characters (< 0x20 and 0x7f,
 * including ESC) stripped to prevent terminal escape injection. */
static void fb_append_sanitized(FrameBuf *fb, const char *s) {
    if (!s) {
        return;
    }
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p < 0x20u || *p == 0x7fu) {
            continue;
        }
        fb_putc(fb, (char)*p);
    }
}

/* Copy up to dstsz-1 bytes from src into dst, stripping control chars (< 0x20, 0x7f). */
static void sanitize_copy(char *dst, size_t dstsz, const char *src) {
    if (!dst || dstsz == 0u) {
        return;
    }
    size_t w = 0u;
    if (src) {
        for (const unsigned char *p = (const unsigned char *)src;
             *p && w + 1u < dstsz; p++) {
            if (*p < 0x20u || *p == 0x7fu) {
                continue;
            }
            dst[w++] = (char)*p;
        }
    }
    dst[w] = '\0';
}

/* Honor https://no-color.org/: NO_COLOR disables color only when non-empty. */
static bool env_no_color(void) {
    const char *nc = getenv("NO_COLOR");
    return nc && nc[0] != '\0';
}

/* ========================================================================== */
/* Section 2: Terminal helpers                                                 */
/* ========================================================================== */

static int detect_term_cols(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
        return (int)ws.ws_col;
    }
    return 0;
}

static int detect_term_rows(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
        return (int)ws.ws_row;
    }
    return 0;
}

static int clamp_interactive_cols(int cols) {
    if (cols <= 0) {
        return 80;
    }
    if (cols < 40) {
        return 40;
    }
    if (cols > 512) {
        return 512;
    }
    return cols;
}

static int clamp_interactive_rows(int rows) {
    if (rows <= 0) {
        return 24;
    }
    if (rows < 12) {
        return 12;
    }
    if (rows > 512) {
        return 512;
    }
    return rows;
}

static bool detect_utf8(void) {
    const char *vars[] = { "LC_ALL", "LC_CTYPE", "LANG" };
    for (size_t i = 0; i < sizeof(vars) / sizeof(vars[0]); i++) {
        const char *v = getenv(vars[i]);
        if (!v || !*v) {
            continue;
        }
        if (strstr(v, "UTF-8") || strstr(v, "utf8") ||
            strstr(v, "UTF8") || strstr(v, "utf-8")) {
            return true;
        }
    }
    return false;
}

static int write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN) {
                struct pollfd pfd = { fd, POLLOUT, 0 };
                poll(&pfd, 1, 100);
                continue;
            }
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

/* ========================================================================== */
/* Section 3: Signal handling — volatile sig_atomic_t flags only               */
/* ========================================================================== */

static volatile sig_atomic_t g_sigint   = 0;
static volatile sig_atomic_t g_sigterm  = 0;
static volatile sig_atomic_t g_sigwinch = 0;
static volatile sig_atomic_t g_sigcont  = 0;

static void on_sigint(int signo) {
    (void)signo;
    g_sigint = 1;
}

static void on_sigterm(int signo) {
    (void)signo;
    g_sigterm = 1;
}

static void on_sigwinch(int signo) {
    (void)signo;
    g_sigwinch = 1;
}

static void on_sigcont(int signo) {
    (void)signo;
    g_sigcont = 1;
}

static void install_signal_handlers(void) {
    g_sigint   = 0;
    g_sigterm  = 0;
    g_sigwinch = 0;
    g_sigcont  = 0;

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;

    sa.sa_handler = on_sigint;
    sigaction(SIGINT, &sa, NULL);

    sa.sa_handler = on_sigterm;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGHUP, &sa, NULL);
    sigaction(SIGQUIT, &sa, NULL);

    sa.sa_handler = on_sigwinch;
    sigaction(SIGWINCH, &sa, NULL);

    sa.sa_handler = on_sigcont;
    sigaction(SIGCONT, &sa, NULL);

    sa.sa_handler = SIG_IGN;
    sigaction(SIGPIPE, &sa, NULL);
}

/* ========================================================================== */
/* Section 4: Color palette & glyph sets                                       */
/* ========================================================================== */

typedef struct {
    bool        enabled;
    const char *reset;
    const char *bold;
    const char *dim;
    const char *cyan;
    const char *green;
    const char *bcyan;
    const char *yellow;
    const char *red;
    const char *gray;
    const char *white;
    const char *bg_cyan;
} Palette;

static void palette_init(Palette *p, bool color) {
    p->enabled = color;
    p->reset   = color ? "\x1b[0m"       : "";
    p->bold    = color ? "\x1b[1m"       : "";
    p->dim     = color ? "\x1b[2m"       : "";
    p->cyan    = color ? "\x1b[36m"      : "";
    p->green   = color ? "\x1b[32m"      : "";
    p->bcyan   = color ? "\x1b[96m"      : "";
    p->yellow  = color ? "\x1b[33m"      : "";
    p->red     = color ? "\x1b[31m"      : "";
    p->gray    = color ? "\x1b[90m"      : "";
    p->white   = color ? "\x1b[37m"      : "";
    p->bg_cyan = color ? "\x1b[48;5;25m" : "";
}

typedef struct {
    const char *box_tl, *box_tr, *box_bl, *box_br, *box_h, *box_v;
    const char *rnd_tl, *rnd_tr, *rnd_bl, *rnd_br;
    const char *bar_full, *bar_empty;
    const char *spark[8];
    const char *dot_live, *dot_wait, *dot_rec, *paused;
    const char *star;
    const char *sep_dot;
    const char *sb_thumb;
    const char *sb_track;
    const char *arrows_ud;
} Glyphs;

static void glyphs_init(Glyphs *g, bool ascii) {
    if (ascii) {
        g->box_tl = "+"; g->box_tr = "+"; g->box_bl = "+"; g->box_br = "+";
        g->box_h  = "-"; g->box_v  = "|";
        g->rnd_tl = "+"; g->rnd_tr = "+"; g->rnd_bl = "+"; g->rnd_br = "+";
        g->bar_full  = "#";
        g->bar_empty = "-";
        g->spark[0] = "."; g->spark[1] = "_"; g->spark[2] = "-"; g->spark[3] = "=";
        g->spark[4] = ":"; g->spark[5] = "+"; g->spark[6] = "*"; g->spark[7] = "#";
        g->dot_live  = "*"; g->dot_wait = "o"; g->dot_rec = ".";
        g->paused    = "||";
        g->star      = "*";
        g->sep_dot   = "|";
        g->sb_thumb  = "#";
        g->sb_track  = "|";
        g->arrows_ud = "j/k";
    } else {
        g->box_tl = "\xe2\x94\x8c";
        g->box_tr = "\xe2\x94\x90";
        g->box_bl = "\xe2\x94\x94";
        g->box_br = "\xe2\x94\x98";
        g->box_h  = "\xe2\x94\x80";
        g->box_v  = "\xe2\x94\x82";
        g->rnd_tl = "\xe2\x95\xad";
        g->rnd_tr = "\xe2\x95\xae";
        g->rnd_bl = "\xe2\x95\xb0";
        g->rnd_br = "\xe2\x95\xaf";
        g->bar_full  = "\xe2\x96\x88";
        g->bar_empty = "\xe2\x96\x91";
        g->spark[0] = "\xe2\x96\x81";
        g->spark[1] = "\xe2\x96\x82";
        g->spark[2] = "\xe2\x96\x83";
        g->spark[3] = "\xe2\x96\x84";
        g->spark[4] = "\xe2\x96\x85";
        g->spark[5] = "\xe2\x96\x86";
        g->spark[6] = "\xe2\x96\x87";
        g->spark[7] = "\xe2\x96\x88";
        g->dot_live  = "\xe2\x97\x8f";
        g->dot_wait  = "\xe2\x97\x8c";
        g->dot_rec   = "\xe2\x97\x8b";
        g->paused    = "\xe2\x9d\x9a\xe2\x9d\x9a";
        g->star      = "\xe2\x9c\xa6";
        g->sep_dot   = "\xc2\xb7";
        g->sb_thumb  = "\xe2\x94\x83";
        g->sb_track  = "\xe2\x94\x82";
        g->arrows_ud = "\xe2\x86\x91/\xe2\x86\x93";
    }
}

/* ========================================================================== */
/* Section 5: Formatting helpers                                               */
/* ========================================================================== */

static void fmt_count(char *buf, size_t sz, uint64_t v) {
    if (v < 1000u) {
        snprintf(buf, sz, "%llu", (unsigned long long)v);
    } else if (v < 1000000u) {
        snprintf(buf, sz, "%.1fK", (double)v / 1000.0);
    } else if (v < 1000000000ull) {
        snprintf(buf, sz, "%.1fM", (double)v / 1000000.0);
    } else {
        snprintf(buf, sz, "%.1fG", (double)v / 1000000000.0);
    }
}

static void fmt_tokens(char *buf, size_t sz, int64_t v) {
    if (v >= 1000000) {
        double m = (double)v / 1000000.0;
        if (m >= 10.0) {
            snprintf(buf, sz, "%.0fM", m);
        } else {
            snprintf(buf, sz, "%.1fM", m);
        }
    } else if (v >= 1000) {
        snprintf(buf, sz, "%.0fK", (double)v / 1000.0);
    } else {
        snprintf(buf, sz, "%lld", (long long)v);
    }
}

static void fmt_uptime(char *buf, size_t sz, int64_t sec) {
    if (sec < 0) {
        sec = 0;
    }
    int64_t h = sec / 3600;
    int64_t m = (sec % 3600) / 60;
    int64_t s = sec % 60;
    if (h > 0) {
        snprintf(buf, sz, "%lldh%02lldm",
                 (long long)h, (long long)m);
    } else if (m > 0) {
        snprintf(buf, sz, "%lldm%02llds",
                 (long long)m, (long long)s);
    } else {
        snprintf(buf, sz, "%llds", (long long)s);
    }
}

static void fb_cell_right(FrameBuf *fb, const char *s, int col_w) {
    if (col_w <= 0) {
        return;
    }
    if (!s) {
        s = "";
    }
    size_t slen = strlen(s);
    if ((int)slen <= col_w) {
        fb_spaces(fb, col_w - (int)slen);
        fb_appendn(fb, s, slen);
    } else if (col_w >= 2) {
        fb_appendn(fb, s, (size_t)(col_w - 1));
        fb_putc(fb, '~');
    } else {
        fb_putc(fb, s[0]);
    }
}

static void fb_cell_left(FrameBuf *fb, const char *s, int col_w) {
    if (col_w <= 0) {
        return;
    }
    if (!s) {
        s = "";
    }
    size_t slen = strlen(s);
    if ((int)slen <= col_w) {
        fb_appendn(fb, s, slen);
        fb_spaces(fb, col_w - (int)slen);
    } else if (col_w >= 2) {
        fb_appendn(fb, s, (size_t)(col_w - 1));
        fb_putc(fb, '~');
    } else {
        fb_putc(fb, s[0]);
    }
}

static void fmt_compact_u64(char *buf, size_t sz, uint64_t v, int max_w) {
    if (!buf || sz == 0) {
        return;
    }
    if (max_w < 1) {
        max_w = 1;
    }
    int n = snprintf(buf, sz, "%llu", (unsigned long long)v);
    if (n >= 0 && n <= max_w) {
        return;
    }

    static const double scales[4] = { 1e3, 1e6, 1e9, 1e12 };
    static const char   sufs[4]   = { 'K', 'M', 'G', 'T' };
    double dv = (double)v;
    int    ui = 0;
    while (ui < 3 && dv >= scales[ui] * 999.95) {
        ui++;
    }
    double scaled = dv / scales[ui];
    if (scaled < 100.0) {
        n = snprintf(buf, sz, "%.1f%c", scaled, sufs[ui]);
        if (n >= 0 && n <= max_w) {
            return;
        }
    }
    if (ui < 3 && scaled >= 999.5) {
        ui++;
        scaled = dv / scales[ui];
        if (scaled < 100.0) {
            n = snprintf(buf, sz, "%.1f%c", scaled, sufs[ui]);
            if (n >= 0 && n <= max_w) {
                return;
            }
        }
    }
    snprintf(buf, sz, "%.0f%c", scaled, sufs[ui]);
}

static void fmt_half_compact(char *buf, size_t sz, int64_t v, bool allow_dec) {
    if (v < 0) {
        v = 0;
    }
    if (v < 1000) {
        snprintf(buf, sz, "%lld", (long long)v);
        return;
    }
    static const double scales[4] = { 1e3, 1e6, 1e9, 1e12 };
    static const char   sufs[4]   = { 'K', 'M', 'G', 'T' };
    double dv = (double)v;
    int    ui = 0;
    while (ui < 3 && dv >= scales[ui] * 999.5) {
        ui++;
    }
    double scaled = dv / scales[ui];
    if (allow_dec && scaled < 100.0) {
        snprintf(buf, sz, "%.1f%c", scaled, sufs[ui]);
    } else {
        snprintf(buf, sz, "%.0f%c", scaled, sufs[ui]);
    }
}

static void fmt_pair_fit(char *buf, size_t sz, int64_t a, int64_t b, int max_w) {
    if (!buf || sz == 0) {
        return;
    }
    if (max_w < 1) {
        max_w = 1;
    }
    int n = snprintf(buf, sz, "%lld/%lld", (long long)a, (long long)b);
    if (n >= 0 && n <= max_w) {
        return;
    }
    char sa[16], sb[16];
    fmt_half_compact(sa, sizeof(sa), a, true);
    fmt_half_compact(sb, sizeof(sb), b, true);
    n = snprintf(buf, sz, "%s/%s", sa, sb);
    if (n >= 0 && n <= max_w) {
        return;
    }
    fmt_half_compact(sa, sizeof(sa), a, false);
    fmt_half_compact(sb, sizeof(sb), b, false);
    snprintf(buf, sz, "%s/%s", sa, sb);
}

static void fmt_rate_fit(char *buf, size_t sz, double rate, int max_w) {
    if (!buf || sz == 0) {
        return;
    }
    if (rate < 0.0) {
        rate = 0.0;
    }
    if (max_w < 1) {
        max_w = 1;
    }
    int n = snprintf(buf, sz, "%.1f", rate);
    if (n >= 0 && n <= max_w) {
        return;
    }
    n = snprintf(buf, sz, "%.0f", rate);
    if (n >= 0 && n <= max_w) {
        return;
    }
    fmt_compact_u64(buf, sz, (uint64_t)(rate + 0.5), max_w);
}

static void fmt_duration_fit(char *buf, size_t sz, double ms, int max_w) {
    if (!buf || sz == 0) {
        return;
    }
    if (ms < 0.0) {
        ms = 0.0;
    }
    if (max_w < 1) {
        max_w = 1;
    }
    int n;
    if (ms < 999.5) {
        n = snprintf(buf, sz, "%.0fms", ms);
        if (n >= 0 && n <= max_w) {
            return;
        }
    }
    if (ms < 59950.0) {
        n = snprintf(buf, sz, "%.1fs", ms / 1000.0);
        if (n >= 0 && n <= max_w) {
            return;
        }
        n = snprintf(buf, sz, "%.0fs", ms / 1000.0);
        if (n >= 0 && n <= max_w) {
            return;
        }
    }
    if (ms < 3597000.0) {
        n = snprintf(buf, sz, "%.1fm", ms / 60000.0);
        if (n >= 0 && n <= max_w) {
            return;
        }
        n = snprintf(buf, sz, "%.0fm", ms / 60000.0);
        if (n >= 0 && n <= max_w) {
            return;
        }
    }
    double hours = ms / 3600000.0;
    if (hours < 100.0) {
        int64_t total_min = (int64_t)(ms / 60000.0 + 0.5);
        int64_t h = total_min / 60;
        int64_t m = total_min % 60;
        n = snprintf(buf, sz, "%lldh%02lldm", (long long)h, (long long)m);
        if (n >= 0 && n <= max_w) {
            return;
        }
        n = snprintf(buf, sz, "%.1fh", hours);
        if (n >= 0 && n <= max_w) {
            return;
        }
    }
    if (hours < 10000.0) {
        n = snprintf(buf, sz, "%.0fh", hours);
        if (n >= 0 && n <= max_w) {
            return;
        }
    }
    snprintf(buf, sz, "%.0fd", hours / 24.0);
}

/* ========================================================================== */
/* Section 6: ANSI-aware visible width, clipping & growable LineList           */
/* ========================================================================== */

static size_t ansi_seq_len(const char *s, size_t len, size_t i) {
    if (i >= len || (unsigned char)s[i] != 0x1bu) {
        return 0;
    }
    if (i + 1 < len && s[i + 1] == '[') {
        size_t j = i + 2;
        while (j < len) {
            unsigned char b = (unsigned char)s[j];
            if (b >= 0x40u && b <= 0x7eu) {
                return (j - i) + 1u;
            }
            if (b < 0x20u || b > 0x3fu) {
                return j - i;
            }
            j++;
        }
        return len - i;
    }
    if (i + 1 < len && s[i + 1] == 'O') {
        return (i + 2 < len) ? 3u : (len - i);
    }
    return (i + 1 < len) ? 2u : 1u;
}

static size_t utf8_cp_len(const char *s, size_t len, size_t i) {
    unsigned char c = (unsigned char)s[i];
    if (c < 0x80u) {
        return 1u;
    }
    size_t n = 1u;
    while (i + n < len && n < 4u &&
           (((unsigned char)s[i + n] & 0xc0u) == 0x80u)) {
        n++;
    }
    return n;
}

int sparkles_tui_visible_width(const char *s, size_t len) {
    if (!s || len == 0) {
        return 0;
    }
    int    w = 0;
    size_t i = 0;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        if (c == 0x1bu) {
            i += ansi_seq_len(s, len, i);
        } else if (c < 0x20u || c == 0x7fu) {
            i++;
        } else if (c >= 0x80u) {
            w++;
            i += utf8_cp_len(s, len, i);
        } else {
            w++;
            i++;
        }
    }
    return w;
}

int sparkles_tui_clip_ansi(const char *src, size_t src_len, int max_cols,
                           char *dst, size_t dst_cap, size_t *out_len) {
    if (out_len) {
        *out_len = 0;
    }
    if (!dst || dst_cap == 0) {
        return 0;
    }
    if (!src || src_len == 0 || max_cols <= 0) {
        dst[0] = '\0';
        return 0;
    }

    size_t w            = 0;
    int    vis          = 0;
    bool   style_active = false;
    bool   clipped      = false;
    size_t i            = 0;

    while (i < src_len) {
        unsigned char c = (unsigned char)src[i];
        if (c == 0x1bu) {
            size_t slen = ansi_seq_len(src, src_len, i);
            bool   is_sgr = (slen >= 3u && src[i + 1] == '[' &&
                             src[i + slen - 1] == 'm');
            bool   is_reset = is_sgr &&
                              (slen == 3u ||
                               (slen == 4u && src[i + 2] == '0'));

            if (vis < max_cols) {
                if (w + slen + 5u <= dst_cap) {
                    memcpy(dst + w, src + i, slen);
                    w += slen;
                    if (is_sgr) {
                        style_active = !is_reset;
                    }
                }
            } else if (is_reset && style_active) {
                if (w + slen + 1u <= dst_cap) {
                    memcpy(dst + w, src + i, slen);
                    w += slen;
                    style_active = false;
                }
            }
            i += slen;
            continue;
        }

        if (c < 0x20u || c == 0x7fu) {
            i++;
            continue;
        }

        size_t clen = utf8_cp_len(src, src_len, i);
        if (vis + 1 > max_cols) {
            clipped = true;
            break;
        }
        size_t reserve = style_active ? 5u : 1u;
        if (w + clen + reserve > dst_cap) {
            clipped = true;
            break;
        }
        memcpy(dst + w, src + i, clen);
        w += clen;
        vis++;
        i += clen;
    }

    if (clipped && style_active && w + 5u <= dst_cap) {
        memcpy(dst + w, "\x1b[0m", 4u);
        w += 4u;
    }

    dst[w] = '\0';
    if (out_len) {
        *out_len = w;
    }
    return vis;
}

static int fb_append_clipped_ansi(FrameBuf *fb, const char *s, size_t len,
                                  int max_cols) {
    if (!s || len == 0 || max_cols <= 0) {
        return 0;
    }
    if (!fb_reserve(fb, len + 16u)) {
        return 0;
    }
    size_t written = 0;
    int    vis     = sparkles_tui_clip_ansi(s, len, max_cols,
                                            fb->data + fb->len,
                                            fb->cap - fb->len,
                                            &written);
    fb->len += written;
    fb->data[fb->len] = '\0';
    return vis;
}

typedef struct {
    char **lines;
    int   *widths;
    int    count;
    int    cap;
} LineList;

static void ll_init(LineList *ll) {
    ll->lines  = NULL;
    ll->widths = NULL;
    ll->count  = 0;
    ll->cap    = 0;
}

static void ll_free(LineList *ll) {
    for (int i = 0; i < ll->count; i++) {
        free(ll->lines[i]);
    }
    free(ll->lines);
    free(ll->widths);
    ll->lines  = NULL;
    ll->widths = NULL;
    ll->count  = 0;
    ll->cap    = 0;
}

static bool ll_push_line(LineList *ll, const char *s, size_t len) {
    if (ll->count >= ll->cap) {
        int ncap = ll->cap ? ll->cap * 2 : 32;
        char **nl = (char **)realloc(ll->lines, (size_t)ncap * sizeof(char *));
        if (!nl) {
            return false;
        }
        ll->lines = nl;
        int *nw = (int *)realloc(ll->widths, (size_t)ncap * sizeof(int));
        if (!nw) {
            return false;
        }
        ll->widths = nw;
        ll->cap    = ncap;
    }
    char *copy = (char *)malloc(len + 1u);
    if (!copy) {
        return false;
    }
    if (len > 0 && s) {
        memcpy(copy, s, len);
    }
    copy[len] = '\0';
    ll->lines[ll->count]  = copy;
    ll->widths[ll->count] = sparkles_tui_visible_width(copy, len);
    ll->count++;
    return true;
}

static void ll_push_fb_line(LineList *ll, FrameBuf *fb) {
    if (fb->data && fb->len > 0) {
        ll_push_line(ll, fb->data, fb->len);
    } else {
        ll_push_line(ll, "", 0);
    }
    fb_reset(fb);
}

/* ========================================================================== */
/* Section 7: Sparkline & bar widgets                                          */
/* ========================================================================== */

static void render_sparkline(FrameBuf *fb, const SparklesRing *ring,
                             const Glyphs *g, const Palette *pal,
                             const char *color, int width) {
    if (width <= 0) {
        return;
    }
    if (!ring || ring->count <= 0) {
        fb_append(fb, pal->dim);
        for (int i = 0; i < width; i++) {
            fb_append(fb, g->spark[0]);
        }
        fb_append(fb, pal->reset);
        return;
    }

    int n     = ring->count < width ? ring->count : width;
    int start = ring->count - n;

    double maxv = 0.0;
    for (int i = 0; i < n; i++) {
        double v = ring_get(ring, start + i);
        if (v > maxv) {
            maxv = v;
        }
    }
    if (maxv <= 0.0) {
        maxv = 1.0;
    }

    int pad = width - n;
    if (pad > 0) {
        fb_append(fb, pal->dim);
        for (int i = 0; i < pad; i++) {
            fb_append(fb, g->spark[0]);
        }
        fb_append(fb, pal->reset);
    }

    fb_append(fb, color);
    for (int i = 0; i < n; i++) {
        double v     = ring_get(ring, start + i);
        int    level = (int)((v / maxv) * 7.0 + 0.5);
        if (level < 0) {
            level = 0;
        }
        if (level > 7) {
            level = 7;
        }
        fb_append(fb, g->spark[level]);
    }
    fb_append(fb, pal->reset);
}

static void render_bar(FrameBuf *fb, int width, double pct,
                       const Glyphs *g, const Palette *pal,
                       const char *fill_color) {
    if (width <= 0) {
        return;
    }
    if (pct < 0.0) {
        pct = 0.0;
    }
    if (pct > 1.0) {
        pct = 1.0;
    }
    int filled = (int)(pct * (double)width + 0.5);
    if (filled > width) {
        filled = width;
    }
    if (filled > 0) {
        fb_append(fb, fill_color);
        for (int i = 0; i < filled; i++) {
            fb_append(fb, g->bar_full);
        }
        fb_append(fb, pal->reset);
    }
    if (filled < width) {
        fb_append(fb, pal->dim);
        for (int i = filled; i < width; i++) {
            fb_append(fb, g->bar_empty);
        }
        fb_append(fb, pal->reset);
    }
}

static const char *pct_color(const Palette *pal, double pct) {
    if (pct >= 0.90) {
        return pal->red;
    }
    if (pct >= 0.70) {
        return pal->yellow;
    }
    return pal->green;
}

/* ========================================================================== */
/* Section 8: Slot ordering & Frame rendering context                          */
/* ========================================================================== */

static int slot_state_rank(SparklesSlotState st) {
    switch (st) {
    case SLOT_DECODE:
    case SLOT_PREFILL:
        return 0; /* Active slots first */
    case SLOT_WARM:
        return 1;
    case SLOT_FREE:
    default:
        return 2;
    }
}

static bool slot_is_active(SparklesSlotState st) {
    return st == SLOT_DECODE || st == SLOT_PREFILL;
}

int sparkles_tui_order_slots(const SparklesSnapshot *snap, bool active_only,
                             int *out_indices, int max_out) {
    if (!snap || !out_indices || max_out <= 0) {
        return 0;
    }
    int n = snap->num_slots;
    if (n > SPARKLES_MAX_SLOTS) {
        n = SPARKLES_MAX_SLOTS;
    }
    if (n <= 0) {
        return 0;
    }

    int count = 0;
    for (int i = 0; i < n && count < max_out; i++) {
        if (active_only && !slot_is_active(snap->slots[i].state)) {
            continue;
        }
        out_indices[count++] = i;
    }

    /* Stable insertion sort by (active/warm/free rank, slot_id, original index). */
    for (int i = 1; i < count; i++) {
        int key_idx = out_indices[i];
        int key_rank = slot_state_rank(snap->slots[key_idx].state);
        int key_id   = snap->slots[key_idx].slot_id;
        int j = i - 1;
        while (j >= 0) {
            int cur_idx  = out_indices[j];
            int cur_rank = slot_state_rank(snap->slots[cur_idx].state);
            int cur_id   = snap->slots[cur_idx].slot_id;
            bool after = (cur_rank > key_rank) ||
                         (cur_rank == key_rank && cur_id > key_id);
            if (!after) {
                break;
            }
            out_indices[j + 1] = cur_idx;
            j--;
        }
        out_indices[j + 1] = key_idx;
    }

    return count;
}

typedef enum {
    STATUS_LIVE = 0,
    STATUS_RECONNECTING,
    STATUS_WAITING,
    STATUS_PAUSED
} StatusPill;

typedef struct {
    const SparklesSnapshot       *snap;
    const SparklesMetricsTracker *tr;
    const SparklesSysMetrics     *sys;
    const SparklesSession        *sess;
    int                           num_sessions;
    int                           current_idx;

    int  cols;
    int  rows;        /* > 0 in interactive mode; 0 in --once mode */
    bool interactive;
    bool color;
    bool ascii;

    StatusPill status;
    bool       paused;
    bool       active_only;
    int        interval_ms;
    int        scroll_row;

    bool                   show_help;
    bool                   show_picker;
    int                    picker_sel;
    const SparklesSession *all_sessions;
    int                    all_num_sessions;

    Palette pal;
    Glyphs  glyphs;
} FrameCtx;

static void frame_ctx_init(FrameCtx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->current_idx = -1;
    ctx->status      = STATUS_WAITING;
}

/* ========================================================================== */
/* Section 9: Section renderers (into LineLists for exact row budgeting)       */
/* ========================================================================== */

static void push_hrule_line(LineList *out, const FrameCtx *ctx) {
    FrameBuf fb;
    fb_init(&fb);
    fb_append(&fb, ctx->pal.dim);
    fb_repeat(&fb, ctx->glyphs.box_h, ctx->cols > 0 ? ctx->cols : 0);
    fb_append(&fb, ctx->pal.reset);
    ll_push_fb_line(out, &fb);
    fb_free(&fb);
}

/* Compose a line with left-aligned and right-aligned halves spanning ctx->cols. */
static void push_lr_line(LineList *out, const FrameBuf *left,
                         const FrameBuf *right, int width) {
    FrameBuf line;
    fb_init(&line);
    int lw = left->data ? sparkles_tui_visible_width(left->data, left->len) : 0;
    int rw = right->data ? sparkles_tui_visible_width(right->data, right->len) : 0;

    if (left->data && left->len > 0) {
        fb_appendn(&line, left->data, left->len);
    }
    if (right->data && right->len > 0) {
        int gap = width - lw - rw;
        if (gap < 2) {
            gap = 2;
        }
        fb_spaces(&line, gap);
        fb_appendn(&line, right->data, right->len);
    }
    ll_push_fb_line(out, &line);
    fb_free(&line);
}

static void render_header_ll(LineList *out, const FrameCtx *ctx) {
    const Palette *pal = &ctx->pal;
    const Glyphs  *g   = &ctx->glyphs;
    char           uptime_buf[32];
    char           ctx_buf[32];

    FrameBuf left, right;
    fb_init(&left);
    fb_init(&right);

    /* Line 1: title + status pill on left, endpoint/pid/uptime/latency on right */
    fb_append(&left, pal->bold);
    fb_append(&left, pal->cyan);
    fb_append(&left, g->star);
    fb_append(&left, " sparkles top");
    fb_append(&left, pal->reset);
    fb_append(&left, "  ");

    switch (ctx->status) {
    case STATUS_LIVE:
        fb_append(&left, pal->green);
        fb_append(&left, g->dot_live);
        fb_append(&left, " LIVE");
        break;
    case STATUS_RECONNECTING:
        fb_append(&left, pal->red);
        fb_append(&left, g->dot_rec);
        fb_append(&left, " RECONNECTING");
        break;
    case STATUS_WAITING:
        fb_append(&left, pal->yellow);
        fb_append(&left, g->dot_wait);
        fb_append(&left, " WAITING");
        break;
    case STATUS_PAUSED:
        fb_append(&left, pal->yellow);
        fb_append(&left, g->paused);
        fb_append(&left, " PAUSED");
        break;
    }
    fb_append(&left, pal->reset);

    if (ctx->num_sessions > 1 && ctx->current_idx >= 0) {
        fb_append(&left, pal->dim);
        fb_printf(&left, "  [%d/%d]", ctx->current_idx + 1, ctx->num_sessions);
        fb_append(&left, pal->reset);
    }

    if (ctx->sess) {
        fb_append(&right, pal->dim);
        fb_append_sanitized(&right, ctx->sess->host);
        fb_printf(&right, ":%d", ctx->sess->port);
        if (ctx->sess->pid > 0) {
            fb_printf(&right, "  pid:%d", ctx->sess->pid);
        }
        if (ctx->snap && ctx->snap->ok && ctx->snap->uptime_sec > 0) {
            fmt_uptime(uptime_buf, sizeof(uptime_buf), ctx->snap->uptime_sec);
            fb_printf(&right, "  up:%s", uptime_buf);
        }
        if (ctx->snap && ctx->snap->ok && ctx->snap->http_latency_ms > 0.0) {
            fb_printf(&right, "  %.1fms", ctx->snap->http_latency_ms);
        }
        fb_append(&right, pal->reset);
    }

    push_lr_line(out, &left, &right, ctx->cols);

    /* Line 2: model + arch + batch + ctx + badges */
    fb_reset(&left);
    if (ctx->snap && ctx->snap->ok) {
        const SparklesSnapshot *snap = ctx->snap;

        if (snap->model[0]) {
            fb_append(&left, pal->white);
            fb_append_sanitized(&left, snap->model);
            fb_append(&left, pal->reset);
        }
        if (snap->model_arch[0]) {
            fb_append(&left, pal->dim);
            fb_append(&left, "  ");
            fb_append_sanitized(&left, snap->model_arch);
            fb_append(&left, pal->reset);
        }
        if (snap->max_batch > 0) {
            fb_append(&left, pal->dim);
            fb_printf(&left, "  batch:%d", snap->max_batch);
            fb_append(&left, pal->reset);
        }
        if (snap->max_ctx > 0) {
            fmt_tokens(ctx_buf, sizeof(ctx_buf), snap->max_ctx);
            fb_append(&left, pal->dim);
            fb_printf(&left, "  ctx:%s", ctx_buf);
            fb_append(&left, pal->reset);
        }

        for (int i = 0; i < snap->num_badges && i < SPARKLES_MAX_BADGES; i++) {
            if (snap->badges[i][0]) {
                fb_append(&left, pal->cyan);
                fb_append(&left, " [");
                fb_append_sanitized(&left, snap->badges[i]);
                fb_append(&left, "]");
                fb_append(&left, pal->reset);
            }
        }
    } else if (ctx->sess) {
        fb_append(&left, pal->dim);
        fb_append(&left, "Connecting to ");
        fb_append_sanitized(&left, ctx->sess->host);
        fb_printf(&left, ":%d...", ctx->sess->port);
        fb_append(&left, pal->reset);
    } else {
        fb_append(&left, pal->dim);
        fb_append(&left, "No session attached");
        fb_append(&left, pal->reset);
    }
    ll_push_fb_line(out, &left);

    fb_free(&left);
    fb_free(&right);

    /* Line 3: full-width rule */
    push_hrule_line(out, ctx);
}

/* Render the throughput section into a LineList (one entry per line). */
static void render_throughput_col(LineList *out, const FrameCtx *ctx,
                                  int col_width, bool two_col) {
    FrameBuf       fb;
    const Palette *pal = &ctx->pal;
    const Glyphs  *g   = &ctx->glyphs;
    char           buf[64];
    char           buf2[64];
    char           buf3[64];

    fb_init(&fb);

    fb_append(&fb, pal->bold);
    fb_append(&fb, pal->cyan);
    fb_append(&fb, "Throughput");
    fb_append(&fb, pal->reset);
    ll_push_fb_line(out, &fb);

    if (!ctx->snap || !ctx->snap->ok) {
        fb_append(&fb, pal->dim);
        fb_append(&fb, "  (no data)");
        fb_append(&fb, pal->reset);
        ll_push_fb_line(out, &fb);
        fb_free(&fb);
        return;
    }

    const SparklesSnapshot       *snap = ctx->snap;
    const SparklesMetricsTracker *tr   = ctx->tr;

    if (two_col) {
        /* 2-column wide layout: fixed-width rate/peak fields so Decode and
         * Prefill sparklines always start at the exact same column and never
         * overflow into the vertical divider. */
        const int rate_w = 8;
        const int peak_w = 8;
        const int prefix_w = 10 + peak_w + 2; /* "    peak  " + num + "  " */
        int spark_w = col_width - prefix_w;
        if (spark_w < 0) { spark_w = 0; }
        if (spark_w > SPARKLES_HISTORY_LEN) { spark_w = SPARKLES_HISTORY_LEN; }

        fmt_rate_fit(buf, sizeof(buf), tr ? tr->decode_tok_s_ema : 0.0, rate_w);
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "Decode  ");
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->green);
        fb_cell_right(&fb, buf, rate_w);
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->dim);
        fb_append(&fb, " tok/s");
        if (tr && tr->decode_tok_s > 0.0) {
            fmt_rate_fit(buf2, sizeof(buf2), tr->decode_tok_s, rate_w);
            fb_printf(&fb, " (inst %s)", buf2);
        }
        fb_append(&fb, pal->reset);
        ll_push_fb_line(out, &fb);

        fmt_rate_fit(buf, sizeof(buf), tr ? tr->peak_decode_tok_s : 0.0, peak_w);
        fb_append(&fb, pal->dim);
        fb_append(&fb, "    peak  ");
        fb_cell_right(&fb, buf, peak_w);
        fb_append(&fb, "  ");
        fb_append(&fb, pal->reset);
        render_sparkline(&fb, tr ? &tr->hist_decode_tps : NULL,
                         g, pal, pal->green, spark_w);
        ll_push_fb_line(out, &fb);

        fmt_rate_fit(buf, sizeof(buf), tr ? tr->prefill_tok_s_ema : 0.0, rate_w);
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "Prefill ");
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->bcyan);
        fb_cell_right(&fb, buf, rate_w);
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->dim);
        fb_append(&fb, " tok/s");
        if (tr && tr->prefill_tok_s > 0.0) {
            fmt_rate_fit(buf2, sizeof(buf2), tr->prefill_tok_s, rate_w);
            fb_printf(&fb, " (inst %s)", buf2);
        }
        fb_append(&fb, pal->reset);
        ll_push_fb_line(out, &fb);

        fmt_rate_fit(buf, sizeof(buf), tr ? tr->peak_prefill_tok_s : 0.0, peak_w);
        fb_append(&fb, pal->dim);
        fb_append(&fb, "    peak  ");
        fb_cell_right(&fb, buf, peak_w);
        fb_append(&fb, "  ");
        fb_append(&fb, pal->reset);
        render_sparkline(&fb, tr ? &tr->hist_prefill_tps : NULL,
                         g, pal, pal->bcyan, spark_w);
        ll_push_fb_line(out, &fb);
    } else {
        /* Compact stacked layout (cols < 96): 1 line per metric, fixed-width
         * rate & peak columns so both sparklines start at the exact same col. */
        const int rate_w = 8;
        const int peak_w = 8;
        char rate_s[32], peak_s[32];

        fmt_rate_fit(rate_s, sizeof(rate_s), tr ? tr->decode_tok_s_ema : 0.0, rate_w);
        fmt_rate_fit(peak_s, sizeof(peak_s), tr ? tr->peak_decode_tok_s : 0.0, peak_w);
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "Decode  ");
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->green);
        fb_cell_right(&fb, rate_s, rate_w);
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->dim);
        fb_append(&fb, " tok/s pk ");
        fb_cell_right(&fb, peak_s, peak_w);
        fb_putc(&fb, ' ');
        fb_append(&fb, pal->reset);
        int used_w  = sparkles_tui_visible_width(fb.data, fb.len);
        int spark_w = col_width - used_w;
        if (spark_w > 36) { spark_w = 36; }
        if (spark_w >= 6) {
            render_sparkline(&fb, tr ? &tr->hist_decode_tps : NULL,
                             g, pal, pal->green, spark_w);
        }
        ll_push_fb_line(out, &fb);

        fmt_rate_fit(rate_s, sizeof(rate_s), tr ? tr->prefill_tok_s_ema : 0.0, rate_w);
        fmt_rate_fit(peak_s, sizeof(peak_s), tr ? tr->peak_prefill_tok_s : 0.0, peak_w);
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "Prefill ");
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->bcyan);
        fb_cell_right(&fb, rate_s, rate_w);
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->dim);
        fb_append(&fb, " tok/s pk ");
        fb_cell_right(&fb, peak_s, peak_w);
        fb_putc(&fb, ' ');
        fb_append(&fb, pal->reset);
        used_w  = sparkles_tui_visible_width(fb.data, fb.len);
        spark_w = col_width - used_w;
        if (spark_w > 36) { spark_w = 36; }
        if (spark_w >= 6) {
            render_sparkline(&fb, tr ? &tr->hist_prefill_tps : NULL,
                             g, pal, pal->bcyan, spark_w);
        }
        ll_push_fb_line(out, &fb);
    }

    /* Request & token totals on one concise line */
    fmt_count(buf, sizeof(buf), snap->total_requests);
    fmt_count(buf2, sizeof(buf2), snap->total_prefill_tokens);
    fmt_count(buf3, sizeof(buf3), snap->total_decode_tokens);
    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Req ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, buf);
    fb_append(&fb, pal->dim);
    fb_append(&fb, "  Prompt ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, buf2);
    fb_append(&fb, pal->dim);
    fb_append(&fb, "  Decode ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, buf3);
    if (tr && tr->req_per_min > 0.0) {
        fb_append(&fb, pal->dim);
        fb_printf(&fb, "  (%.1f/m)", tr->req_per_min);
        fb_append(&fb, pal->reset);
    }
    ll_push_fb_line(out, &fb);

    if (snap->mixed_piggyback_waves > 0 ||
        snap->mixed_piggyback_decode_tokens > 0) {
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "Piggyback ");
        fb_append(&fb, pal->reset);
        fmt_count(buf, sizeof(buf), snap->mixed_piggyback_waves);
        fb_append(&fb, buf);
        fb_append(&fb, pal->dim);
        fb_append(&fb, " waves / ");
        fb_append(&fb, pal->reset);
        fmt_count(buf2, sizeof(buf2), snap->mixed_piggyback_decode_tokens);
        fb_append(&fb, buf2);
        fb_append(&fb, pal->dim);
        fb_append(&fb, " tok");
        fb_append(&fb, pal->reset);
        ll_push_fb_line(out, &fb);
    }

    fb_free(&fb);
}

/* Render the slots & KV section into a LineList. */
static void render_slots_kv_col(LineList *out, const FrameCtx *ctx,
                                int col_width) {
    FrameBuf       fb;
    const Palette *pal = &ctx->pal;
    const Glyphs  *g   = &ctx->glyphs;
    char           buf[64];
    char           buf2[64];

    fb_init(&fb);

    fb_append(&fb, pal->bold);
    fb_append(&fb, pal->cyan);
    fb_append(&fb, "Slots & KV");
    fb_append(&fb, pal->reset);
    ll_push_fb_line(out, &fb);

    if (!ctx->snap || !ctx->snap->ok) {
        fb_append(&fb, pal->dim);
        fb_append(&fb, "  (no data)");
        fb_append(&fb, pal->reset);
        ll_push_fb_line(out, &fb);
        fb_free(&fb);
        return;
    }

    const SparklesSnapshot *snap = ctx->snap;

    int max_batch  = snap->max_batch > 0 ? snap->max_batch : 1;
    int decoding   = snap->decoding_slots;
    int prefilling = snap->prefilling_slots;
    int warm       = snap->idle_warm_slots;

    /* Scale slot bar cleanly to col_width */
    char count_suffix[32];
    snprintf(count_suffix, sizeof(count_suffix), " %d/%d",
             snap->active_slots, max_batch);
    int max_bar_slots = col_width - 10 - (int)strlen(count_suffix);
    if (max_bar_slots < 0)  { max_bar_slots = 0; }
    if (max_bar_slots > 64) { max_bar_slots = 64; }
    int bar_slots = max_batch < max_bar_slots ? max_batch : max_bar_slots;

    int d_show = max_batch > bar_slots ? (decoding * bar_slots) / max_batch : decoding;
    int p_show = max_batch > bar_slots ? (prefilling * bar_slots) / max_batch : prefilling;
    int w_show = max_batch > bar_slots ? (warm * bar_slots) / max_batch : warm;
    if (d_show + p_show + w_show > bar_slots) {
        w_show = bar_slots - d_show - p_show;
        if (w_show < 0) { w_show = 0; }
    }
    int f_show = bar_slots - d_show - p_show - w_show;
    if (f_show < 0) { f_show = 0; }

    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Slots ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, "[");
    fb_append(&fb, pal->green);
    for (int i = 0; i < d_show; i++) { fb_putc(&fb, 'D'); }
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->bcyan);
    for (int i = 0; i < p_show; i++) { fb_putc(&fb, 'P'); }
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->yellow);
    for (int i = 0; i < w_show; i++) { fb_putc(&fb, 'W'); }
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    for (int i = 0; i < f_show; i++) { fb_putc(&fb, '.'); }
    fb_append(&fb, pal->reset);
    fb_append(&fb, "]");
    fb_append(&fb, pal->dim);
    fb_append(&fb, count_suffix);
    fb_append(&fb, pal->reset);
    ll_push_fb_line(out, &fb);

    /* Queue + KV tokens/cached summary */
    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Queue ");
    fb_append(&fb, pal->reset);
    if (snap->waiting_requests > 0) { fb_append(&fb, pal->yellow); }
    fb_printf(&fb, "%d", snap->waiting_requests);
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    fb_printf(&fb, "/%d waiting", snap->max_queue > 0 ? snap->max_queue : 0);
    if (snap->kv_pages_total > 0 && snap->kv_page_tokens > 0) {
        int64_t used_tok  = (int64_t)snap->kv_pages_used * snap->kv_page_tokens;
        int64_t total_tok = (int64_t)snap->kv_pages_total * snap->kv_page_tokens;
        fmt_tokens(buf, sizeof(buf), used_tok);
        fmt_tokens(buf2, sizeof(buf2), total_tok);
        fb_printf(&fb, "  tok %s/%s", buf, buf2);
    }
    fb_append(&fb, pal->reset);
    ll_push_fb_line(out, &fb);

    /* Dynamically scaled KV progress bar filling col_width */
    if (snap->kv_pages_total > 0) {
        double kv_pct = (double)snap->kv_pages_used /
                        (double)snap->kv_pages_total;
        char kv_suffix[64];
        snprintf(kv_suffix, sizeof(kv_suffix), " %5.1f%% %d/%d pg",
                 kv_pct * 100.0, snap->kv_pages_used, snap->kv_pages_total);
        int bar_w = col_width - 5 - (int)strlen(kv_suffix);
        if (bar_w < 0)  { bar_w = 0; }
        if (bar_w > 80) { bar_w = 80; }

        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "KV ");
        fb_append(&fb, pal->reset);
        render_bar(&fb, bar_w, kv_pct, g, pal, pct_color(pal, kv_pct));
        fb_append(&fb, " ");
        fb_append(&fb, pct_color(pal, kv_pct));
        fb_printf(&fb, "%5.1f%%", kv_pct * 100.0);
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->dim);
        fb_printf(&fb, " %d/%d pg", snap->kv_pages_used, snap->kv_pages_total);
        fb_append(&fb, pal->reset);
        ll_push_fb_line(out, &fb);
    }

    /* Prefix cache hits + cached tokens */
    fb_append(&fb, "  ");
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Prefix ");
    fb_append(&fb, pal->reset);
    fb_printf(&fb, "%d/%d ckpt",
              snap->protected_prefix_checkpoints, snap->prefix_checkpoints);
    if (snap->prefix_cache_hits > 0 || snap->visible_cache_hits > 0 ||
        snap->slot_affinity_hits > 0 || snap->prefix_coalesce_hits > 0) {
        fb_append(&fb, pal->dim);
        fb_append(&fb, "  hits ");
        fb_append(&fb, pal->reset);
        fmt_count(buf, sizeof(buf), snap->prefix_cache_hits);
        fb_append(&fb, buf);
        fb_append(&fb, pal->dim);
        fb_append(&fb, "/");
        fb_append(&fb, pal->reset);
        fmt_count(buf, sizeof(buf), snap->visible_cache_hits);
        fb_append(&fb, buf);
        fb_append(&fb, pal->dim);
        fb_append(&fb, "/");
        fb_append(&fb, pal->reset);
        fmt_count(buf, sizeof(buf), snap->slot_affinity_hits);
        fb_append(&fb, buf);
        fb_append(&fb, pal->dim);
        fb_append(&fb, "/");
        fb_append(&fb, pal->reset);
        fmt_count(buf, sizeof(buf), snap->prefix_coalesce_hits);
        fb_append(&fb, buf);
    }
    if (snap->total_cached_tokens > 0) {
        fmt_count(buf, sizeof(buf), snap->total_cached_tokens);
        int cur_w = sparkles_tui_visible_width(fb.data, fb.len);
        int add_w = 13 + (int)strlen(buf); /* "  cached X tok" */
        if (cur_w + add_w <= col_width) {
            fb_append(&fb, pal->dim);
            fb_append(&fb, "  cached ");
            fb_append(&fb, pal->reset);
            fb_append(&fb, buf);
            fb_append(&fb, pal->dim);
            fb_append(&fb, " tok");
            fb_append(&fb, pal->reset);
        }
    }
    ll_push_fb_line(out, &fb);

    if (snap->kv_disk_enabled) {
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "DiskKV ");
        fb_append(&fb, pal->reset);
        fb_printf(&fb, "%d entries", snap->kv_disk_entries);
        fb_append(&fb, pal->dim);
        fb_printf(&fb, "  %.1f MB", snap->kv_disk_used_mb);
        fb_append(&fb, pal->reset);
        if (snap->kv_disk_hits > 0 || snap->kv_disk_spills > 0) {
            fb_append(&fb, pal->dim);
            fb_append(&fb, "  ");
            fb_append(&fb, pal->reset);
            fmt_count(buf, sizeof(buf), snap->kv_disk_hits);
            fb_append(&fb, buf);
            fb_append(&fb, pal->dim);
            fb_append(&fb, " hits / ");
            fb_append(&fb, pal->reset);
            fmt_count(buf, sizeof(buf), snap->kv_disk_spills);
            fb_append(&fb, buf);
            fb_append(&fb, pal->dim);
            fb_append(&fb, " spills");
            fb_append(&fb, pal->reset);
        }
        ll_push_fb_line(out, &fb);
    }

    if (snap->spec_dflash2_steps > 0 || snap->spec_solo_mtp_steps > 0 ||
        snap->spec_suffix_steps > 0 || snap->spec_batch_mtp_steps > 0 ||
        snap->spec_drafted_tokens > 0) {
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "Spec ");
        fb_append(&fb, pal->reset);

        if (snap->spec_drafted_tokens > 0) {
            double accept_pct =
                100.0 * (double)snap->spec_accepted_tokens /
                (double)snap->spec_drafted_tokens;
            uint64_t total_steps = snap->spec_dflash2_steps +
                                   snap->spec_solo_mtp_steps +
                                   snap->spec_suffix_steps +
                                   snap->spec_batch_mtp_steps;
            double avg_per_step = total_steps > 0
                                      ? (double)snap->spec_accepted_tokens /
                                        (double)total_steps
                                      : 0.0;
            fb_append(&fb, pal->green);
            fb_printf(&fb, "%.0f%% accept", accept_pct);
            fb_append(&fb, pal->reset);
            fb_append(&fb, pal->dim);
            fb_printf(&fb, "  %.2f tok/step", avg_per_step);
            fb_append(&fb, pal->reset);
        }
        if (snap->spec_dflash2_steps > 0) {
            fb_append(&fb, pal->dim);
            fb_append(&fb, "  DFlash2 ");
            fb_append(&fb, pal->reset);
            fmt_count(buf, sizeof(buf), snap->spec_dflash2_steps);
            fb_append(&fb, buf);
        }
        if (snap->spec_solo_mtp_steps > 0) {
            fb_append(&fb, pal->dim);
            fb_append(&fb, "  SoloMTP ");
            fb_append(&fb, pal->reset);
            fmt_count(buf, sizeof(buf), snap->spec_solo_mtp_steps);
            fb_append(&fb, buf);
        }
        if (snap->spec_suffix_steps > 0) {
            fb_append(&fb, pal->dim);
            fb_append(&fb, "  Suffix ");
            fb_append(&fb, pal->reset);
            fmt_count(buf, sizeof(buf), snap->spec_suffix_steps);
            fb_append(&fb, buf);
        }
        if (snap->spec_batch_mtp_steps > 0) {
            fb_append(&fb, pal->dim);
            fb_append(&fb, "  MTP ");
            fb_append(&fb, pal->reset);
            fmt_count(buf, sizeof(buf), snap->spec_batch_mtp_steps);
            fb_append(&fb, buf);
        }
        ll_push_fb_line(out, &fb);
    }

    if (snap->gpu_allocated_gb > 0.0 && !ctx->sys) {
        fb_append(&fb, "  ");
        fb_append(&fb, pal->dim);
        fb_append(&fb, "GPU alloc ");
        fb_append(&fb, pal->reset);
        fb_printf(&fb, "%.1f GB", snap->gpu_allocated_gb);
        ll_push_fb_line(out, &fb);
    }

    fb_free(&fb);
}

/* Merge two columns side by side into out LineList with exact column widths. */
static void merge_columns_ll(LineList *out, const LineList *left,
                             const LineList *right, int left_w, int right_w,
                             const FrameCtx *ctx) {
    FrameBuf fb;
    fb_init(&fb);
    int n = left->count > right->count ? left->count : right->count;
    for (int i = 0; i < n; i++) {
        const char *ll = i < left->count  ? left->lines[i]  : "";
        const char *rl = i < right->count ? right->lines[i] : "";

        int lw = fb_append_clipped_ansi(&fb, ll, strlen(ll), left_w);
        if (lw < left_w) {
            fb_spaces(&fb, left_w - lw);
        }
        fb_append(&fb, ctx->pal.dim);
        fb_putc(&fb, ' ');
        fb_append(&fb, ctx->glyphs.box_v);
        fb_putc(&fb, ' ');
        fb_append(&fb, ctx->pal.reset);
        fb_append_clipped_ansi(&fb, rl, strlen(rl), right_w);
        ll_push_fb_line(out, &fb);
    }
    fb_free(&fb);
}

static void render_throughput_section_ll(LineList *out, const FrameCtx *ctx) {
    bool two_col = ctx->cols >= 96;

    if (two_col) {
        int left_w  = (ctx->cols - 3) / 2;
        int right_w = ctx->cols - 3 - left_w;

        LineList left, right;
        ll_init(&left);
        ll_init(&right);
        render_throughput_col(&left, ctx, left_w, true);
        render_slots_kv_col(&right, ctx, right_w);
        merge_columns_ll(out, &left, &right, left_w, right_w, ctx);
        ll_free(&left);
        ll_free(&right);
    } else {
        LineList col;
        ll_init(&col);
        render_throughput_col(&col, ctx, ctx->cols, false);
        for (int i = 0; i < col.count; i++) {
            ll_push_line(out, col.lines[i], strlen(col.lines[i]));
        }
        ll_free(&col);

        ll_init(&col);
        render_slots_kv_col(&col, ctx, ctx->cols);
        for (int i = 0; i < col.count; i++) {
            ll_push_line(out, col.lines[i], strlen(col.lines[i]));
        }
        ll_free(&col);
    }
    push_hrule_line(out, ctx);
}

/* Compact 2-line + hrule metrics summary for very short terminals (< 18 rows). */
static void render_compact_metrics_ll(LineList *out, const FrameCtx *ctx) {
    const Palette                *pal  = &ctx->pal;
    const Glyphs                 *g    = &ctx->glyphs;
    const SparklesSnapshot       *snap = ctx->snap;
    const SparklesMetricsTracker *tr   = ctx->tr;

    if (!snap || !snap->ok) {
        return;
    }

    FrameBuf fb;
    fb_init(&fb);

    fb_append(&fb, pal->dim);
    fb_append(&fb, "Decode ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->green);
    fb_printf(&fb, "%.1f", tr ? tr->decode_tok_s_ema : 0.0);
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    fb_printf(&fb, " tok/s (pk %.1f)  ", tr ? tr->peak_decode_tok_s : 0.0);
    fb_append(&fb, g->box_v);
    fb_append(&fb, "  Prefill ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->bcyan);
    fb_printf(&fb, "%.1f", tr ? tr->prefill_tok_s_ema : 0.0);
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    fb_printf(&fb, " tok/s (pk %.1f)", tr ? tr->peak_prefill_tok_s : 0.0);
    fb_append(&fb, pal->reset);
    ll_push_fb_line(out, &fb);

    int max_batch = snap->max_batch > 0 ? snap->max_batch : 1;
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Slots ");
    fb_append(&fb, pal->reset);
    fb_printf(&fb, "%d/%d", snap->active_slots, max_batch);
    fb_append(&fb, pal->dim);
    fb_printf(&fb, " (Q:%d)  ", snap->waiting_requests);
    fb_append(&fb, g->box_v);
    fb_append(&fb, "  KV ");
    fb_append(&fb, pal->reset);
    if (snap->kv_pages_total > 0) {
        double kv_pct = (double)snap->kv_pages_used / (double)snap->kv_pages_total;
        int    bar_w  = ctx->cols > 64 ? 16 : 8;
        render_bar(&fb, bar_w, kv_pct, g, pal, pct_color(pal, kv_pct));
        fb_append(&fb, " ");
        fb_append(&fb, pct_color(pal, kv_pct));
        fb_printf(&fb, "%.1f%%", kv_pct * 100.0);
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->dim);
        fb_printf(&fb, " %d/%d pg", snap->kv_pages_used, snap->kv_pages_total);
        fb_append(&fb, pal->reset);
    } else {
        fb_append(&fb, pal->dim);
        fb_append(&fb, "-");
        fb_append(&fb, pal->reset);
    }
    ll_push_fb_line(out, &fb);

    fb_free(&fb);
    push_hrule_line(out, ctx);
}

/* Render the host & GPU hardware strip (1 line + hrule), spanning ctx->cols. */
static void render_host_strip_ll(LineList *out, const FrameCtx *ctx) {
    const Palette            *pal = &ctx->pal;
    const Glyphs             *g   = &ctx->glyphs;
    const SparklesSysMetrics *sys = ctx->sys;

    if (!sys) {
        return;
    }

    FrameBuf left, right;
    fb_init(&left);
    fb_init(&right);

    bool has_host = sys->mem_valid && sys->mem_total_gb > 0.0;
    bool has_right = false;

    if (sys->gpu_valid) {
        fb_append(&right, pal->dim);
        fb_append(&right, "GPU ");
        fb_append(&right, pal->reset);
        if (sys->gpu_name[0]) {
            fb_append(&right, pal->white);
            fb_append_sanitized(&right, sys->gpu_name);
            fb_append(&right, pal->reset);
        }
        if (sys->gpu_util_pct >= 0) {
            const char *util_col = pal->green;
            if (sys->gpu_util_pct >= 90) {
                util_col = pal->red;
            } else if (sys->gpu_util_pct >= 70) {
                util_col = pal->yellow;
            }
            fb_append(&right, " ");
            fb_append(&right, util_col);
            fb_printf(&right, "%3d%%", sys->gpu_util_pct);
            fb_append(&right, pal->reset);
        }
        fb_append(&right, pal->dim);
        if (sys->gpu_temp_c >= 0) {
            fb_printf(&right, ctx->ascii ? "  %dC" : "  %d\xc2\xb0" "C",
                      sys->gpu_temp_c);
        }
        if (sys->gpu_power_w >= 0.0) {
            fb_printf(&right, "  %.0fW", sys->gpu_power_w);
        }
        if (sys->gpu_clock_mhz >= 0) {
            fb_printf(&right, "  %dMHz", sys->gpu_clock_mhz);
        }
        fb_append(&right, pal->reset);
        has_right = true;
    }

    if (ctx->snap && ctx->snap->ok && ctx->snap->gpu_allocated_gb > 0.0) {
        if (has_right) {
            fb_append(&right, "  ");
        }
        fb_append(&right, pal->dim);
        fb_append(&right, "SrvGPU ");
        fb_append(&right, pal->reset);
        fb_printf(&right, "%.1f GB", ctx->snap->gpu_allocated_gb);
        has_right = true;
    }

    if (has_host) {
        double pct = sys->mem_used_gb / sys->mem_total_gb;
        fb_append(&left, pal->dim);
        fb_append(&left, "Host ");
        fb_append(&left, pal->reset);
        fb_printf(&left, "%.1f/%.1f GB ", sys->mem_used_gb, sys->mem_total_gb);

        int label_w = sparkles_tui_visible_width(left.data, left.len);
        int right_w = has_right ? sparkles_tui_visible_width(right.data, right.len) : 0;
        int avail   = ctx->cols - label_w - (has_right ? right_w + 4 : 0);
        int bar_w   = avail;
        if (bar_w > 32) { bar_w = 32; }
        if (bar_w >= 4) {
            render_bar(&left, bar_w, pct, g, pal, pct_color(pal, pct));
        }
    }

    if (has_host || has_right) {
        if (has_host) {
            push_lr_line(out, &left, &right, ctx->cols);
        } else {
            ll_push_fb_line(out, &right);
        }
        push_hrule_line(out, ctx);
    }

    fb_free(&left);
    fb_free(&right);
}

/* Column layout plan for responsive slot table. */
typedef struct {
    int  tier;        /* 0 = narrow (<80), 1 = standard (80..114), 2 = wide (>=115) */
    int  gap;         /* spaces between columns */
    int  w_slot;
    int  w_state;
    int  w_req;
    int  w_prompt;
    int  w_cached;
    int  w_cache_pct;
    int  w_gen;
    int  w_prog;
    int  w_kvpg;
    int  w_ttft;
    int  w_toks;
    int  w_elapsed;
    bool show_cached;
    bool show_cache_pct;
    bool show_prog;
    bool show_kvpg;
    bool show_scrollbar;
    int  content_w;   /* width available for table columns (excluding scrollbar) */
} SlotTableLayout;

static void compute_slot_table_layout(SlotTableLayout *lay, int cols,
                                      bool show_scrollbar) {
    memset(lay, 0, sizeof(*lay));
    lay->show_scrollbar = show_scrollbar;
    int tw = show_scrollbar ? (cols - 2) : cols;
    if (tw < 40) { tw = 40; }
    lay->content_w = tw;

    if (tw >= 115) {
        lay->tier           = 2;
        lay->show_cached    = true;
        lay->show_cache_pct = true;
        lay->show_prog      = true;
        lay->show_kvpg      = true;
        lay->w_slot         = 4;
        lay->w_state        = 7;
        lay->w_req          = 8;
        lay->w_prompt       = 13; /* fits 128003/128003 verbatim */
        lay->w_cached       = 7;  /* fits 1048576 verbatim */
        lay->w_cache_pct    = 6;
        lay->w_gen          = 11; /* fits 16384/16384 verbatim */
        lay->w_kvpg         = 6;
        lay->w_ttft         = 7;
        lay->w_toks         = 7;
        lay->w_elapsed      = 8;
        /* Fixed cols sum = 84, leading space = 1, 11 gaps */
        int fixed_no_prog = 1 + 84;
        if (tw - fixed_no_prog - 11 * 4 >= 30) {
            lay->gap = 4;
        } else if (tw - fixed_no_prog - 11 * 3 >= 24) {
            lay->gap = 3;
        } else if (tw - fixed_no_prog - 11 * 2 >= 10) {
            lay->gap = 2;
        } else {
            lay->gap = 1;
        }
        int rem = tw - fixed_no_prog - 11 * lay->gap;
        lay->w_prog = rem;
        if (lay->w_prog < 10) { lay->w_prog = 10; }
        if (lay->w_prog > 30) { lay->w_prog = 30; }
    } else if (tw >= 80) {
        lay->tier           = 1;
        lay->show_cached    = true;
        lay->show_cache_pct = false;
        lay->show_prog      = false;
        lay->show_kvpg      = true;
        if (tw >= 100) {
            /* Fixed cols sum = 78, leading space = 1, 9*2 = 18 -> 97 <= 100 */
            lay->gap       = 2;
            lay->w_slot    = 4;
            lay->w_state   = 7;
            lay->w_req     = 8;
            lay->w_prompt  = 13;
            lay->w_cached  = 7;
            lay->w_gen     = 11;
            lay->w_kvpg    = 6;
            lay->w_ttft    = 7;
            lay->w_toks    = 7;
            lay->w_elapsed = 8;
        } else if (tw >= 92) {
            /* Fixed cols sum = 77, leading space = 1 -> 78 + 9*gap */
            lay->gap       = (tw >= 96) ? 2 : 1;
            lay->w_slot    = 4;
            lay->w_state   = 7;
            lay->w_req     = 8;
            lay->w_prompt  = 13;
            lay->w_cached  = 7;
            lay->w_gen     = 10;
            lay->w_kvpg    = 6;
            lay->w_ttft    = 7;
            lay->w_toks    = 7;
            lay->w_elapsed = 8;
        } else {
            /* Fixed cols sum = 68, leading space = 1 -> 69 + 9*gap (78 @ 80) */
            lay->gap       = (tw >= 87) ? 2 : 1;
            lay->w_slot    = 4;
            lay->w_state   = 7;
            lay->w_req     = 7;
            lay->w_prompt  = 11;
            lay->w_cached  = 6;
            lay->w_gen     = 9;
            lay->w_kvpg    = 5;
            lay->w_ttft    = 6;
            lay->w_toks    = 6;
            lay->w_elapsed = 7;
        }
    } else {
        /* Fixed cols sum = 55, leading space = 1, 7*1 = 7 -> 63 <= 78 */
        lay->tier           = 0;
        lay->show_cached    = false;
        lay->show_cache_pct = false;
        lay->show_prog      = false;
        lay->show_kvpg      = false;
        lay->gap            = 1;
        lay->w_slot         = 4;
        lay->w_state        = 7;
        lay->w_req          = 7;
        lay->w_prompt       = 9;
        lay->w_gen          = 9;
        lay->w_ttft         = 6;
        lay->w_toks         = 6;
        lay->w_elapsed      = 7;
    }
}

/* Render the live active slots table into out LineList.
 * avail_rows < 0 means unlimited (--once mode). */
static void render_slots_table_ll(LineList *out, const FrameCtx *ctx,
                                  int avail_rows, int *out_clamped_scroll,
                                  int *out_visible_total) {
    const Palette          *pal  = &ctx->pal;
    const Glyphs           *g    = &ctx->glyphs;
    const SparklesSnapshot *snap = ctx->snap;

    if (out_clamped_scroll) { *out_clamped_scroll = 0; }
    if (out_visible_total)  { *out_visible_total = 0; }

    if (!snap || !snap->ok) {
        return;
    }

    if (!snap->has_stats_endpoint) {
        FrameBuf fb;
        fb_init(&fb);
        fb_append(&fb, pal->dim);
        fb_append(&fb, "Connected via /health (upgrade server for per-slot /stats live view)");
        fb_append(&fb, pal->reset);
        ll_push_fb_line(out, &fb);
        fb_free(&fb);
        return;
    }

    if (snap->num_slots == 0) {
        FrameBuf fb;
        fb_init(&fb);
        fb_append(&fb, pal->dim);
        fb_append(&fb, ctx->ascii
                           ? "No active requests (server idle - waiting for traffic)"
                           : "No active requests (server idle \xe2\x80\x94 waiting for traffic)");
        fb_append(&fb, pal->reset);
        ll_push_fb_line(out, &fb);
        fb_free(&fb);
        return;
    }

    /* Count active / warm / idle across all snapshot slots */
    int total_raw = snap->num_slots > SPARKLES_MAX_SLOTS
                        ? SPARKLES_MAX_SLOTS
                        : snap->num_slots;
    int n_active = 0, n_warm = 0, n_idle = 0;
    for (int i = 0; i < total_raw; i++) {
        if (slot_is_active(snap->slots[i].state)) {
            n_active++;
        } else if (snap->slots[i].state == SLOT_WARM) {
            n_warm++;
        } else {
            n_idle++;
        }
    }

    /* Active-first ordering & optional active-only filtering */
    int order[SPARKLES_MAX_SLOTS];
    int visible_total = sparkles_tui_order_slots(snap, ctx->active_only,
                                                 order, SPARKLES_MAX_SLOTS);
    if (out_visible_total) {
        *out_visible_total = visible_total;
    }

    int max_display = avail_rows >= 0 ? avail_rows : visible_total;
    if (max_display < 0) { max_display = 0; }

    int max_scroll = (visible_total > max_display)
                         ? (visible_total - max_display)
                         : 0;
    int start = ctx->scroll_row;
    if (start < 0) { start = 0; }
    if (start > max_scroll) { start = max_scroll; }
    if (out_clamped_scroll) {
        *out_clamped_scroll = start;
    }

    int shown = visible_total - start;
    if (shown > max_display) { shown = max_display; }
    if (shown < 0) { shown = 0; }

    bool scrollable = (avail_rows >= 0) && (visible_total > max_display) &&
                      (max_display >= 2);

    /* Section header: slot summary on left, scroll window indicator on right */
    FrameBuf left, right;
    fb_init(&left);
    fb_init(&right);

    fb_append(&left, pal->bold);
    fb_append(&left, pal->cyan);
    fb_append(&left, "Slots");
    fb_append(&left, pal->reset);
    fb_append(&left, pal->dim);
    if (ctx->active_only) {
        fb_printf(&left, " (%d active %s ", n_active, g->sep_dot);
        fb_append(&left, pal->reset);
        fb_append(&left, pal->cyan);
        fb_append(&left, "active-only");
        fb_append(&left, pal->reset);
        fb_append(&left, pal->dim);
        fb_printf(&left, " %s %d hidden)", g->sep_dot, n_warm + n_idle);
    } else {
        fb_printf(&left, " (%d active %s %d warm %s %d idle)",
                  n_active, g->sep_dot, n_warm, g->sep_dot, n_idle);
    }
    fb_append(&left, pal->reset);

    if (visible_total > 0) {
        fb_append(&right, pal->dim);
        if (avail_rows >= 0 && visible_total > max_display && shown > 0) {
            fb_printf(&right, "[rows %d-%d/%d  %s PgUp/PgDn]",
                      start + 1, start + shown, visible_total, g->arrows_ud);
        } else if (shown > 0) {
            fb_printf(&right, "[rows 1-%d/%d]", shown, visible_total);
        }
        fb_append(&right, pal->reset);
    }
    push_lr_line(out, &left, &right, ctx->cols);
    fb_free(&left);
    fb_free(&right);

    if (visible_total == 0) {
        FrameBuf fb;
        fb_init(&fb);
        fb_append(&fb, pal->dim);
        fb_printf(&fb,
                  "  No active slots (press 'a' to show all %d warm/idle slots)",
                  n_warm + n_idle);
        fb_append(&fb, pal->reset);
        ll_push_fb_line(out, &fb);
        fb_free(&fb);
        return;
    }

    SlotTableLayout lay;
    compute_slot_table_layout(&lay, ctx->cols, scrollable);

    /* Column header line — uses the exact same shared lay.w_* and exact-width
     * cell emitters as every data row so headers and values never drift. */
    FrameBuf fb;
    fb_init(&fb);
    fb_append(&fb, pal->bold);
    fb_append(&fb, pal->dim);
    fb_putc(&fb, ' ');
    fb_cell_right(&fb, "SLOT", lay.w_slot);
    fb_spaces(&fb, lay.gap);
    fb_cell_left(&fb, "STATE", lay.w_state);
    fb_spaces(&fb, lay.gap);
    fb_cell_right(&fb, "REQ_ID", lay.w_req);
    fb_spaces(&fb, lay.gap);
    fb_cell_right(&fb, "PROMPT", lay.w_prompt);
    if (lay.show_cached) {
        fb_spaces(&fb, lay.gap);
        fb_cell_right(&fb, "CACHED", lay.w_cached);
    }
    if (lay.show_cache_pct) {
        fb_spaces(&fb, lay.gap);
        fb_cell_right(&fb, "CACHE%", lay.w_cache_pct);
    }
    fb_spaces(&fb, lay.gap);
    fb_cell_right(&fb, "GEN/MAX", lay.w_gen);
    if (lay.show_prog) {
        fb_spaces(&fb, lay.gap);
        fb_cell_left(&fb, "PROGRESS", lay.w_prog);
    }
    if (lay.show_kvpg) {
        fb_spaces(&fb, lay.gap);
        fb_cell_right(&fb, "KV_PG", lay.w_kvpg);
    }
    fb_spaces(&fb, lay.gap);
    fb_cell_right(&fb, "TTFT", lay.w_ttft);
    fb_spaces(&fb, lay.gap);
    fb_cell_right(&fb, "TOK/S", lay.w_toks);
    fb_spaces(&fb, lay.gap);
    fb_cell_right(&fb, "ELAPSED", lay.w_elapsed);
    fb_append(&fb, pal->reset);
    ll_push_fb_line(out, &fb);

    /* Scrollbar thumb geometry */
    int thumb_h = 1;
    int thumb_y = 0;
    if (scrollable && shown > 0 && visible_total > 0) {
        thumb_h = (shown * shown) / visible_total;
        if (thumb_h < 1) { thumb_h = 1; }
        if (thumb_h > shown) { thumb_h = shown; }
        if (max_scroll > 0 && shown > thumb_h) {
            thumb_y = (start * (shown - thumb_h) + max_scroll / 2) / max_scroll;
            if (thumb_y < 0) { thumb_y = 0; }
            if (thumb_y > shown - thumb_h) { thumb_y = shown - thumb_h; }
        }
    }

    for (int i = 0; i < shown; i++) {
        int                     slot_idx = order[start + i];
        const SparklesSlotInfo *slot     = &snap->slots[slot_idx];
        char                    slot_buf[32];
        char                    elapsed_buf[32];
        char                    ttft_buf[32];
        char                    prompt_buf[32];
        char                    cached_buf[32];
        char                    kvpg_buf[32];
        char                    gen_buf[32];
        char                    req_buf[32];
        char                    cache_pct_buf[16];
        char                    toks_buf[32];

        fb_putc(&fb, ' ');
        if (slot->slot_id >= 0) {
            fmt_compact_u64(slot_buf, sizeof(slot_buf),
                            (uint64_t)slot->slot_id, lay.w_slot);
        } else {
            snprintf(slot_buf, sizeof(slot_buf), "%d", slot->slot_id);
        }
        fb_cell_right(&fb, slot_buf, lay.w_slot);
        fb_spaces(&fb, lay.gap);

        switch (slot->state) {
        case SLOT_DECODE:
            fb_append(&fb, pal->green);
            fb_cell_left(&fb, "DECODE", lay.w_state);
            break;
        case SLOT_PREFILL:
            fb_append(&fb, pal->bcyan);
            fb_cell_left(&fb, "PREFILL", lay.w_state);
            break;
        case SLOT_WARM:
            fb_append(&fb, pal->yellow);
            fb_cell_left(&fb, "WARM", lay.w_state);
            break;
        default:
            fb_append(&fb, pal->dim);
            fb_cell_left(&fb, "FREE", lay.w_state);
            break;
        }
        fb_append(&fb, pal->reset);

        fb_spaces(&fb, lay.gap);
        if (slot->request_id > 0) {
            fmt_compact_u64(req_buf, sizeof(req_buf),
                            slot->request_id, lay.w_req);
            fb_cell_right(&fb, req_buf, lay.w_req);
        } else {
            fb_append(&fb, pal->dim);
            fb_cell_right(&fb, "-", lay.w_req);
            fb_append(&fb, pal->reset);
        }

        fb_spaces(&fb, lay.gap);
        if (slot->state == SLOT_PREFILL && slot->prompt_tokens > 0) {
            fmt_pair_fit(prompt_buf, sizeof(prompt_buf),
                         (int64_t)slot->prefill_done,
                         (int64_t)slot->prompt_tokens, lay.w_prompt);
        } else {
            uint64_t pt = slot->prompt_tokens > 0
                              ? (uint64_t)slot->prompt_tokens
                              : 0u;
            fmt_compact_u64(prompt_buf, sizeof(prompt_buf), pt, lay.w_prompt);
        }
        fb_cell_right(&fb, prompt_buf, lay.w_prompt);

        if (lay.show_cached) {
            fb_spaces(&fb, lay.gap);
            uint64_t ct = slot->cached_tokens > 0
                              ? (uint64_t)slot->cached_tokens
                              : 0u;
            fmt_compact_u64(cached_buf, sizeof(cached_buf), ct, lay.w_cached);
            fb_cell_right(&fb, cached_buf, lay.w_cached);
        }

        if (lay.show_cache_pct) {
            fb_spaces(&fb, lay.gap);
            if (slot->prompt_tokens > 0 && slot->cached_tokens > 0) {
                double cp = 100.0 * (double)slot->cached_tokens /
                            (double)slot->prompt_tokens;
                if (cp < 0.0)   { cp = 0.0; }
                if (cp > 100.0) { cp = 100.0; }
                snprintf(cache_pct_buf, sizeof(cache_pct_buf), "%.0f%%", cp);
                fb_append(&fb, pal->cyan);
                fb_cell_right(&fb, cache_pct_buf, lay.w_cache_pct);
                fb_append(&fb, pal->reset);
            } else {
                fb_append(&fb, pal->dim);
                fb_cell_right(&fb, "-", lay.w_cache_pct);
                fb_append(&fb, pal->reset);
            }
        }

        fb_spaces(&fb, lay.gap);
        fmt_pair_fit(gen_buf, sizeof(gen_buf),
                     (int64_t)slot->generated_tokens,
                     (int64_t)slot->max_tokens, lay.w_gen);
        fb_cell_right(&fb, gen_buf, lay.w_gen);

        if (lay.show_prog) {
            fb_spaces(&fb, lay.gap);
            if (slot->state == SLOT_DECODE && slot->max_tokens > 0) {
                double p = (double)slot->generated_tokens /
                           (double)slot->max_tokens;
                render_bar(&fb, lay.w_prog, p, g, pal, pal->green);
            } else if (slot->state == SLOT_PREFILL && slot->prompt_tokens > 0) {
                double p = (double)slot->prefill_done /
                           (double)slot->prompt_tokens;
                render_bar(&fb, lay.w_prog, p, g, pal, pal->bcyan);
            } else {
                fb_append(&fb, pal->dim);
                fb_repeat(&fb, g->bar_empty, lay.w_prog);
                fb_append(&fb, pal->reset);
            }
        }

        if (lay.show_kvpg) {
            fb_spaces(&fb, lay.gap);
            uint64_t kp = slot->kv_pages > 0 ? (uint64_t)slot->kv_pages : 0u;
            fmt_compact_u64(kvpg_buf, sizeof(kvpg_buf), kp, lay.w_kvpg);
            fb_cell_right(&fb, kvpg_buf, lay.w_kvpg);
        }

        fb_spaces(&fb, lay.gap);
        if (slot->ttft_ms > 0.0) {
            fmt_duration_fit(ttft_buf, sizeof(ttft_buf),
                             slot->ttft_ms, lay.w_ttft);
            fb_cell_right(&fb, ttft_buf, lay.w_ttft);
        } else {
            fb_append(&fb, pal->dim);
            fb_cell_right(&fb, "-", lay.w_ttft);
            fb_append(&fb, pal->reset);
        }

        fb_spaces(&fb, lay.gap);
        if (slot->decode_tok_s > 0.0) {
            fmt_rate_fit(toks_buf, sizeof(toks_buf),
                         slot->decode_tok_s, lay.w_toks);
            fb_append(&fb, pal->green);
            fb_cell_right(&fb, toks_buf, lay.w_toks);
            fb_append(&fb, pal->reset);
        } else {
            fb_append(&fb, pal->dim);
            fb_cell_right(&fb, "-", lay.w_toks);
            fb_append(&fb, pal->reset);
        }

        fb_spaces(&fb, lay.gap);
        fmt_duration_fit(elapsed_buf, sizeof(elapsed_buf),
                         slot->elapsed_ms, lay.w_elapsed);
        fb_cell_right(&fb, elapsed_buf, lay.w_elapsed);

        if (scrollable) {
            int row_w = sparkles_tui_visible_width(fb.data, fb.len);
            int pad   = (ctx->cols - 1) - row_w;
            if (pad > 0) {
                fb_spaces(&fb, pad);
            } else if (pad < 0) {
                /* Clip content to cols-2 + 1 space so scrollbar stays at col cols */
                FrameBuf clipped_fb;
                fb_init(&clipped_fb);
                int cw = fb_append_clipped_ansi(&clipped_fb, fb.data, fb.len,
                                                ctx->cols - 2);
                fb_reset(&fb);
                fb_appendn(&fb, clipped_fb.data, clipped_fb.len);
                fb_free(&clipped_fb);
                if (cw < ctx->cols - 1) {
                    fb_spaces(&fb, (ctx->cols - 1) - cw);
                }
            }
            bool in_thumb = (i >= thumb_y && i < thumb_y + thumb_h);
            fb_append(&fb, in_thumb ? pal->cyan : pal->dim);
            fb_append(&fb, in_thumb ? g->sb_thumb : g->sb_track);
            fb_append(&fb, pal->reset);
        }

        ll_push_fb_line(out, &fb);
    }

    fb_free(&fb);
}

static void render_footer_ll(LineList *out, const FrameCtx *ctx) {
    const Palette *pal = &ctx->pal;

    push_hrule_line(out, ctx);

    FrameBuf fb;
    fb_init(&fb);
    if (ctx->cols < 96) {
        fb_append(&fb, pal->dim);
        fb_append(&fb, " [q]Quit ");
        if (ctx->active_only) {
            fb_append(&fb, pal->reset);
            fb_append(&fb, pal->cyan);
            fb_append(&fb, "[a]Act:ON");
            fb_append(&fb, pal->reset);
            fb_append(&fb, pal->dim);
        } else {
            fb_append(&fb, "[a]Act");
        }
        fb_append(&fb, " [j/k]Scr [g/G]End");
        if (ctx->num_sessions > 1) {
            fb_printf(&fb, " [s]S(%d)", ctx->num_sessions);
        } else {
            fb_append(&fb, " [s]Sess");
        }
        fb_printf(&fb, " [p]Pause [+/-]%dms [r]Ref [?]Help", ctx->interval_ms);
        fb_append(&fb, pal->reset);
    } else if (ctx->cols < 134) {
        fb_append(&fb, pal->dim);
        fb_append(&fb, " [q] Quit  ");
        if (ctx->active_only) {
            fb_append(&fb, pal->reset);
            fb_append(&fb, pal->cyan);
            fb_append(&fb, "[a] Active:ON");
            fb_append(&fb, pal->reset);
            fb_append(&fb, pal->dim);
        } else {
            fb_append(&fb, "[a] Active");
        }
        if (ctx->num_sessions > 1) {
            fb_printf(&fb, "  [s/Tab] Sess(%d)", ctx->num_sessions);
        } else {
            fb_append(&fb, "  [s/Tab] Sess");
        }
        fb_append(&fb, "  [p] Pause");
        fb_printf(&fb, "  [+/-] %dms", ctx->interval_ms);
        fb_append(&fb, "  [j/k/g/G] Scroll");
        fb_append(&fb, "  [r] Ref");
        fb_append(&fb, "  [?] Help");
        fb_append(&fb, pal->reset);
    } else {
        fb_append(&fb, pal->dim);
        fb_append(&fb, " [q] Quit  ");
        if (ctx->active_only) {
            fb_append(&fb, pal->reset);
            fb_append(&fb, pal->cyan);
            fb_append(&fb, "[a] Active:ON");
            fb_append(&fb, pal->reset);
            fb_append(&fb, pal->dim);
        } else {
            fb_append(&fb, "[a] Active");
        }
        if (ctx->num_sessions > 1) {
            fb_printf(&fb, "  [s/Tab] Sessions (%d)", ctx->num_sessions);
        } else {
            fb_append(&fb, "  [s/Tab] Sessions");
        }
        fb_append(&fb, "  [p/Space] Pause");
        fb_printf(&fb, "  [+/-] Rate (%dms)", ctx->interval_ms);
        fb_append(&fb, "  [j/k/PgUp/PgDn/g/G] Scroll");
        fb_append(&fb, "  [r] Refresh");
        fb_append(&fb, "  [?] Help");
        fb_append(&fb, pal->reset);
    }
    ll_push_fb_line(out, &fb);
    fb_free(&fb);
}

static void render_waiting_body_ll(LineList *out, const FrameCtx *ctx) {
    const Palette *pal = &ctx->pal;
    const Glyphs  *g   = &ctx->glyphs;
    FrameBuf       fb;
    fb_init(&fb);

    ll_push_line(out, "", 0);

    int pad = (ctx->cols - 50) / 2;
    if (pad < 0) { pad = 0; }

    fb_spaces(&fb, pad);
    fb_append(&fb, pal->yellow);
    fb_append(&fb, g->dot_wait);
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->bold);
    fb_append(&fb, " Waiting for a running sparkles serve session...");
    fb_append(&fb, pal->reset);
    ll_push_fb_line(out, &fb);

    fb_spaces(&fb, pad);
    fb_append(&fb, pal->dim);
    fb_append(&fb, "Start one with: ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->cyan);
    fb_append(&fb, "sparkles serve --model <path>");
    fb_append(&fb, pal->reset);
    ll_push_fb_line(out, &fb);

    ll_push_line(out, "", 0);

    fb_spaces(&fb, pad);
    fb_append(&fb, pal->dim);
    fb_append(&fb, ctx->ascii
                       ? "Re-scanning every 1s - auto-attach when a session appears."
                       : "Re-scanning every 1s \xe2\x80\x94 auto-attach when a session appears.");
    fb_append(&fb, pal->reset);
    ll_push_fb_line(out, &fb);

    fb_free(&fb);
}

/* ========================================================================== */
/* Section 10: Overlay renderers                                               */
/* ========================================================================== */

static void render_picker_overlay_ll(LineList *body, LineList *footer,
                                     const FrameCtx *ctx, int max_body_rows) {
    const Palette *pal = &ctx->pal;
    const Glyphs  *g   = &ctx->glyphs;
    FrameBuf       fb;
    fb_init(&fb);

    fb_append(&fb, pal->bold);
    fb_append(&fb, pal->cyan);
    fb_append(&fb, "Session Picker");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    fb_append(&fb, "  (j/k navigate, Enter attach, Esc close)");
    fb_append(&fb, pal->reset);
    ll_push_fb_line(body, &fb);

    push_hrule_line(body, ctx);

    const int w_pid   = 7;
    const int w_ep    = 21;
    const int w_model = 20;
    const int w_slots = 7;
    const int w_kv    = 5;
    const int gap     = 2;

    fb_append(&fb, pal->bold);
    fb_append(&fb, pal->dim);
    fb_append(&fb, "   ");
    fb_cell_right(&fb, "PID", w_pid);
    fb_spaces(&fb, gap);
    fb_cell_left(&fb, "ENDPOINT", w_ep);
    fb_spaces(&fb, gap);
    fb_cell_left(&fb, "MODEL", w_model);
    fb_spaces(&fb, gap);
    fb_cell_right(&fb, "SLOTS", w_slots);
    fb_spaces(&fb, gap);
    fb_cell_right(&fb, "KV%", w_kv);
    fb_spaces(&fb, gap);
    fb_append(&fb, "STATUS");
    fb_append(&fb, pal->reset);
    ll_push_fb_line(body, &fb);

    int n = ctx->all_num_sessions;
    if (n > SPARKLES_MAX_SESSIONS) { n = SPARKLES_MAX_SESSIONS; }

    int avail = max_body_rows > 0 ? max_body_rows - body->count : n;
    if (avail < 1) { avail = 1; }
    int start = 0;
    if (n > avail) {
        start = ctx->picker_sel - avail / 2;
        if (start < 0) { start = 0; }
        if (start > n - avail) { start = n - avail; }
    }
    int end = start + avail;
    if (end > n) { end = n; }

    for (int i = start; i < end; i++) {
        const SparklesSession *s   = &ctx->all_sessions[i];
        bool                   sel = (i == ctx->picker_sel);
        char                   pid_buf[32];
        char                   ep_buf[160];
        char                   kv_buf[16];
        char                   slots_buf[32];
        char                   host_san[128];
        char                   model_san[256];

        if (sel) { fb_append(&fb, pal->bg_cyan); }

        sanitize_copy(host_san, sizeof(host_san), s->host);
        sanitize_copy(model_san, sizeof(model_san), s->model);

        fmt_compact_u64(pid_buf, sizeof(pid_buf),
                        s->pid > 0 ? (uint64_t)s->pid : 0u, w_pid);
        snprintf(ep_buf, sizeof(ep_buf), "%s:%d", host_san, s->port);
        fmt_pair_fit(slots_buf, sizeof(slots_buf),
                     (int64_t)s->active_slots, (int64_t)s->max_batch, w_slots);

        if (s->kv_pages_total > 0) {
            double kp = 100.0 * (double)s->kv_pages_used /
                        (double)s->kv_pages_total;
            if (kp < 0.0)   { kp = 0.0; }
            if (kp > 100.0) { kp = 100.0; }
            snprintf(kv_buf, sizeof(kv_buf), "%.0f%%", kp);
        } else {
            snprintf(kv_buf, sizeof(kv_buf), "-");
        }

        fb_append(&fb, sel ? " > " : "   ");
        fb_cell_right(&fb, pid_buf, w_pid);
        fb_spaces(&fb, gap);
        fb_cell_left(&fb, ep_buf, w_ep);
        fb_spaces(&fb, gap);
        fb_cell_left(&fb, model_san, w_model);
        fb_spaces(&fb, gap);
        fb_cell_right(&fb, slots_buf, w_slots);
        fb_spaces(&fb, gap);
        fb_cell_right(&fb, kv_buf, w_kv);
        fb_spaces(&fb, gap);

        if (s->reachable) {
            fb_append(&fb, pal->green);
            fb_printf(&fb, "%s LIVE", g->dot_live);
        } else if (s->alive) {
            fb_append(&fb, pal->yellow);
            fb_printf(&fb, "%s starting", g->dot_wait);
        } else {
            fb_append(&fb, pal->red);
            fb_append(&fb, "dead");
        }
        fb_append(&fb, pal->reset);
        ll_push_fb_line(body, &fb);
    }

    if (n == 0) {
        fb_append(&fb, pal->dim);
        fb_append(&fb, "  No sessions discovered.");
        fb_append(&fb, pal->reset);
        ll_push_fb_line(body, &fb);
    }

    push_hrule_line(footer, ctx);
    fb_append(&fb, pal->dim);
    fb_append(&fb, " [Enter] Attach  [j/k] Navigate  [Esc/s] Close");
    fb_append(&fb, pal->reset);
    ll_push_fb_line(footer, &fb);
    fb_free(&fb);
}

static void render_help_overlay_ll(LineList *body, LineList *footer,
                                   const FrameCtx *ctx) {
    const Palette *pal = &ctx->pal;
    FrameBuf       fb;
    fb_init(&fb);

    fb_append(&fb, pal->bold);
    fb_append(&fb, pal->cyan);
    fb_append(&fb, ctx->ascii ? "Help - sparkles top"
                              : "Help \xe2\x80\x94 sparkles top");
    fb_append(&fb, pal->reset);
    ll_push_fb_line(body, &fb);

    push_hrule_line(body, ctx);

    static const char *rows[][2] = {
        { "q, Ctrl-C",    "Quit" },
        { "a",            "Toggle active-only slot filter (hide warm/idle)" },
        { "j, Down",      "Scroll slot table / picker down 1 row" },
        { "k, Up",        "Scroll slot table / picker up 1 row" },
        { "PgDn, Ctrl-D", "Scroll slot table down 1 page" },
        { "PgUp, Ctrl-U", "Scroll slot table up 1 page" },
        { "g, Home",      "Jump to top of slot table" },
        { "G, End",       "Jump to bottom of slot table" },
        { "p, Space",     "Pause / resume live polling" },
        { "r",            "Force immediate re-scan + poll" },
        { "s",            "Toggle session picker overlay" },
        { "Tab",          "Cycle to next discovered session" },
        { "+, =",         "Faster refresh (min 50ms)" },
        { "-, _",         "Slower refresh (max 5000ms)" },
        { "?, h",         "Toggle this help overlay" },
        { "Esc",          "Close active overlay" },
    };

    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        fb_append(&fb, "  ");
        fb_append(&fb, pal->cyan);
        fb_printf(&fb, "%-14s", rows[i][0]);
        fb_append(&fb, pal->reset);
        fb_append(&fb, pal->dim);
        fb_append(&fb, rows[i][1]);
        fb_append(&fb, pal->reset);
        ll_push_fb_line(body, &fb);
    }

    ll_push_line(body, "", 0);
    fb_append(&fb, pal->dim);
    fb_append(&fb, " Status pills: ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->green);
    fb_append(&fb, ctx->glyphs.dot_live);
    fb_append(&fb, " LIVE");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    fb_append(&fb, " (connected), ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->red);
    fb_append(&fb, ctx->glyphs.dot_rec);
    fb_append(&fb, " RECONNECTING");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    fb_append(&fb, " (lost connection), ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->yellow);
    fb_append(&fb, ctx->glyphs.dot_wait);
    fb_append(&fb, " WAITING");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->dim);
    fb_append(&fb, " (no session), ");
    fb_append(&fb, pal->reset);
    fb_append(&fb, pal->yellow);
    fb_append(&fb, ctx->glyphs.paused);
    fb_append(&fb, " PAUSED");
    fb_append(&fb, pal->reset);
    ll_push_fb_line(body, &fb);

    push_hrule_line(footer, ctx);
    fb_append(&fb, pal->dim);
    fb_append(&fb, " Press any key to close");
    fb_append(&fb, pal->reset);
    ll_push_fb_line(footer, &fb);
    fb_free(&fb);
}

/* ========================================================================== */
/* Section 11: Strict interactive viewport assembly & --once rendering         */
/* ========================================================================== */

static void append_ll_into_screen(const LineList *src,
                                  const char **screen_rows,
                                  int *cursor, int limit) {
    for (int i = 0; i < src->count && *cursor < limit; i++) {
        screen_rows[(*cursor)++] = src->lines[i];
    }
}

/* Build one complete interactive frame with DEC-2026 sync, explicit 1-based
 * cursor row positioning (\x1b[<row>;1H) for rows 1..term_rows, ANSI-aware
 * horizontal clipping to term_cols, unused-row clearing, bottom-pinned footer
 * on row term_rows, and ZERO trailing \r\n on row term_rows. */
static void build_interactive_frame_buf(FrameBuf *out,
                                        const SparklesSnapshot *snap,
                                        const SparklesMetricsTracker *tr,
                                        const SparklesSysMetrics *sys,
                                        const SparklesSession *sessions,
                                        int num_sessions,
                                        SparklesTuiView *view) {
    int term_cols = clamp_interactive_cols(view->cols);
    int term_rows = clamp_interactive_rows(view->rows);

    FrameCtx ctx;
    frame_ctx_init(&ctx);
    ctx.snap             = snap;
    ctx.tr               = tr;
    ctx.sys              = sys;
    ctx.sess             = (sessions && view->current_idx >= 0 &&
                            view->current_idx < num_sessions)
                               ? &sessions[view->current_idx]
                               : NULL;
    ctx.num_sessions     = num_sessions;
    ctx.current_idx      = view->current_idx;
    ctx.cols             = term_cols;
    ctx.rows             = term_rows;
    ctx.interactive      = true;
    ctx.color            = view->color;
    ctx.ascii            = view->ascii;
    ctx.paused           = view->paused;
    ctx.active_only      = view->active_only;
    ctx.interval_ms      = view->interval_ms > 0 ? view->interval_ms : 250;
    ctx.scroll_row       = view->scroll_row;
    ctx.show_help        = view->show_help;
    ctx.show_picker      = view->show_picker;
    ctx.picker_sel       = view->picker_sel;
    ctx.all_sessions     = sessions;
    ctx.all_num_sessions = num_sessions;

    if (view->paused) {
        ctx.status = STATUS_PAUSED;
    } else if (!ctx.sess) {
        ctx.status = STATUS_WAITING;
    } else if (!snap || !snap->ok) {
        ctx.status = STATUS_RECONNECTING;
    } else {
        ctx.status = STATUS_LIVE;
    }

    palette_init(&ctx.pal, ctx.color);
    glyphs_init(&ctx.glyphs, ctx.ascii);

    const char **screen_rows = (const char **)calloc((size_t)term_rows,
                                                     sizeof(const char *));
    if (!screen_rows) {
        return;
    }

    LineList header_ll, metrics_ll, compact_ll, host_ll, slots_ll, footer_ll;
    ll_init(&header_ll);
    ll_init(&metrics_ll);
    ll_init(&compact_ll);
    ll_init(&host_ll);
    ll_init(&slots_ll);
    ll_init(&footer_ll);

    if (ctx.show_help) {
        render_help_overlay_ll(&header_ll, &footer_ll, &ctx);
        int top_limit = term_rows - footer_ll.count;
        if (top_limit < 0) { top_limit = 0; }
        int cur = 0;
        append_ll_into_screen(&header_ll, screen_rows, &cur, top_limit);
        for (int i = 0; i < footer_ll.count && (top_limit + i) < term_rows; i++) {
            screen_rows[top_limit + i] = footer_ll.lines[i];
        }
    } else if (ctx.show_picker) {
        int footer_reserve = 2;
        render_picker_overlay_ll(&header_ll, &footer_ll, &ctx,
                                 term_rows - footer_reserve);
        int top_limit = term_rows - footer_ll.count;
        if (top_limit < 0) { top_limit = 0; }
        int cur = 0;
        append_ll_into_screen(&header_ll, screen_rows, &cur, top_limit);
        for (int i = 0; i < footer_ll.count && (top_limit + i) < term_rows; i++) {
            screen_rows[top_limit + i] = footer_ll.lines[i];
        }
    } else if (ctx.status == STATUS_WAITING && !ctx.sess) {
        render_header_ll(&header_ll, &ctx);
        render_waiting_body_ll(&metrics_ll, &ctx);
        render_footer_ll(&footer_ll, &ctx);
        int top_limit = term_rows - footer_ll.count;
        if (top_limit < 0) { top_limit = 0; }
        int cur = 0;
        append_ll_into_screen(&header_ll, screen_rows, &cur, top_limit);
        append_ll_into_screen(&metrics_ll, screen_rows, &cur, top_limit);
        for (int i = 0; i < footer_ll.count && (top_limit + i) < term_rows; i++) {
            screen_rows[top_limit + i] = footer_ll.lines[i];
        }
    } else {
        render_header_ll(&header_ll, &ctx);
        render_footer_ll(&footer_ll, &ctx);
        render_throughput_section_ll(&metrics_ll, &ctx);
        render_host_strip_ll(&host_ll, &ctx);

        int top_limit = term_rows - footer_ll.count;
        if (top_limit < 0) { top_limit = 0; }
        int body_budget = top_limit - header_ll.count;
        if (body_budget < 0) { body_budget = 0; }

        bool has_slot_table = (snap && snap->ok && snap->has_stats_endpoint &&
                               snap->num_slots > 0);
        int slot_hdr_rows = has_slot_table ? 2 : 1;
        int min_slot_rows = (term_rows >= 20) ? 3 : 1;

        bool use_full_metrics    = false;
        bool use_compact_metrics = false;
        bool use_host            = false;
        int  used_body           = 0;

        if (metrics_ll.count + host_ll.count + slot_hdr_rows + min_slot_rows <= body_budget) {
            use_full_metrics = true;
            use_host         = (host_ll.count > 0);
            used_body        = metrics_ll.count + host_ll.count;
        } else if (metrics_ll.count + slot_hdr_rows + min_slot_rows <= body_budget) {
            use_full_metrics = true;
            used_body        = metrics_ll.count;
        } else {
            render_compact_metrics_ll(&compact_ll, &ctx);
            if (compact_ll.count + host_ll.count + slot_hdr_rows + 1 <= body_budget) {
                use_compact_metrics = (compact_ll.count > 0);
                use_host            = (host_ll.count > 0);
                used_body           = compact_ll.count + host_ll.count;
            } else if (compact_ll.count + slot_hdr_rows + 1 <= body_budget) {
                use_compact_metrics = (compact_ll.count > 0);
                used_body           = compact_ll.count;
            } else if (host_ll.count + slot_hdr_rows + 1 <= body_budget) {
                use_host  = (host_ll.count > 0);
                used_body = host_ll.count;
            } else {
                used_body = 0;
            }
        }

        int avail_slot_rows = body_budget - used_body - slot_hdr_rows;
        if (avail_slot_rows < 1 && body_budget > slot_hdr_rows) {
            avail_slot_rows = 1;
        }
        if (avail_slot_rows < 0) {
            avail_slot_rows = 0;
        }

        int clamped_scroll = 0;
        int visible_total  = 0;
        render_slots_table_ll(&slots_ll, &ctx, avail_slot_rows,
                              &clamped_scroll, &visible_total);

        view->scroll_row           = clamped_scroll;
        view->last_avail_slot_rows = avail_slot_rows > 0 ? avail_slot_rows : 1;
        view->last_visible_slots   = visible_total;

        int cur = 0;
        append_ll_into_screen(&header_ll, screen_rows, &cur, top_limit);
        if (use_full_metrics) {
            append_ll_into_screen(&metrics_ll, screen_rows, &cur, top_limit);
        } else if (use_compact_metrics) {
            append_ll_into_screen(&compact_ll, screen_rows, &cur, top_limit);
        }
        if (use_host) {
            append_ll_into_screen(&host_ll, screen_rows, &cur, top_limit);
        }
        append_ll_into_screen(&slots_ll, screen_rows, &cur, top_limit);

        /* Pin footer strictly to bottom rows of the terminal */
        for (int i = 0; i < footer_ll.count && (top_limit + i) < term_rows; i++) {
            screen_rows[top_limit + i] = footer_ll.lines[i];
        }
    }

    /* Emit DEC-2026 synchronized frame with explicit 1-based cursor row
     * positioning and hard ANSI-aware horizontal clipping to term_cols. */
    fb_append(out, "\x1b[?2026h");
    for (int r = 0; r < term_rows; r++) {
        fb_printf(out, "\x1b[%d;1H", r + 1);
        int vis = 0;
        if (screen_rows[r] && screen_rows[r][0] != '\0') {
            vis = fb_append_clipped_ansi(out, screen_rows[r],
                                         strlen(screen_rows[r]), term_cols);
        }
        if (vis < term_cols) {
            fb_append(out, "\x1b[K");
        }
        /* Emit CRLF on non-final rows that did not hit right margin (preserves
         * raw-mode CRLF invariants; never emits \r\n on final row term_rows). */
        if (r + 1 < term_rows && vis < term_cols) {
            fb_append(out, "\r\n");
        }
    }
    fb_append(out, "\x1b[?2026l");

    ll_free(&header_ll);
    ll_free(&metrics_ll);
    ll_free(&compact_ll);
    ll_free(&host_ll);
    ll_free(&slots_ll);
    ll_free(&footer_ll);
    free(screen_rows);
}

void sparkles_render_interactive_frame(FILE *fp,
                                       const SparklesSnapshot *snap,
                                       const SparklesMetricsTracker *tr,
                                       const SparklesSysMetrics *sys,
                                       const SparklesSession *sessions,
                                       int num_sessions,
                                       SparklesTuiView *view) {
    if (!fp || !view) {
        return;
    }
    FrameBuf out;
    fb_init(&out);
    build_interactive_frame_buf(&out, snap, tr, sys, sessions, num_sessions, view);
    if (out.data && out.len > 0) {
        fwrite(out.data, 1, out.len, fp);
    }
    fb_free(&out);
}

/* ========================================================================== */
/* Section 12: sparkles_render_snapshot_once (public)                          */
/* ========================================================================== */

static void emit_ll_plain(FrameBuf *fb, const LineList *ll) {
    for (int i = 0; i < ll->count; i++) {
        if (ll->lines[i] && ll->lines[i][0] != '\0') {
            fb_append(fb, ll->lines[i]);
        }
        fb_putc(fb, '\n');
    }
}

void sparkles_render_snapshot_once(FILE *fp, const SparklesSnapshot *snap,
                                   const SparklesMetricsTracker *tr,
                                   const SparklesSysMetrics *sys,
                                   const SparklesSession *sess, int num_sessions,
                                   int cols, bool color, bool ascii) {
    if (!fp) {
        return;
    }

    FrameCtx ctx;
    frame_ctx_init(&ctx);
    ctx.snap         = snap;
    ctx.tr           = tr;
    ctx.sys          = sys;
    ctx.sess         = sess;
    ctx.num_sessions = num_sessions;
    ctx.current_idx  = sess ? 0 : -1;
    ctx.cols         = cols > 0 ? cols : 100;
    ctx.rows         = 0;
    ctx.interactive  = false;
    ctx.color        = color;
    ctx.ascii        = ascii;
    ctx.interval_ms  = 250;
    ctx.status       = STATUS_LIVE;

    if (!snap || !snap->ok) {
        ctx.status = sess ? STATUS_RECONNECTING : STATUS_WAITING;
    }

    palette_init(&ctx.pal, color);
    glyphs_init(&ctx.glyphs, ascii);

    LineList header_ll, body_ll, host_ll, slots_ll, footer_ll;
    ll_init(&header_ll);
    ll_init(&body_ll);
    ll_init(&host_ll);
    ll_init(&slots_ll);
    ll_init(&footer_ll);

    FrameBuf fb;
    fb_init(&fb);

    if (ctx.status == STATUS_WAITING && !ctx.sess) {
        render_header_ll(&header_ll, &ctx);
        render_waiting_body_ll(&body_ll, &ctx);
        render_footer_ll(&footer_ll, &ctx);
        emit_ll_plain(&fb, &header_ll);
        emit_ll_plain(&fb, &body_ll);
        fb_putc(&fb, '\n');
        emit_ll_plain(&fb, &footer_ll);
    } else {
        render_header_ll(&header_ll, &ctx);
        render_throughput_section_ll(&body_ll, &ctx);
        render_host_strip_ll(&host_ll, &ctx);
        render_slots_table_ll(&slots_ll, &ctx, -1, NULL, NULL);
        render_footer_ll(&footer_ll, &ctx);

        emit_ll_plain(&fb, &header_ll);
        emit_ll_plain(&fb, &body_ll);
        emit_ll_plain(&fb, &host_ll);
        emit_ll_plain(&fb, &slots_ll);
        emit_ll_plain(&fb, &footer_ll);
    }

    if (fb.data && fb.len > 0) {
        fwrite(fb.data, 1, fb.len, fp);
    }

    fb_free(&fb);
    ll_free(&header_ll);
    ll_free(&body_ll);
    ll_free(&host_ll);
    ll_free(&slots_ll);
    ll_free(&footer_ll);
}

/* ========================================================================== */
/* Section 13: sparkles_print_snapshot_json (public)                           */
/* ========================================================================== */

void sparkles_print_snapshot_json(FILE *fp, const SparklesSnapshot *snap,
                                  const SparklesMetricsTracker *tr,
                                  const SparklesSysMetrics *sys) {
    if (!fp || !snap) {
        return;
    }

    fprintf(fp, "{");

    fprintf(fp, "\"ok\":%s,", snap->ok ? "true" : "false");
    fprintf(fp, "\"http_status\":%d,", snap->http_status);
    fprintf(fp, "\"http_latency_ms\":%.2f,", snap->http_latency_ms);
    fprintf(fp, "\"has_stats_endpoint\":%s,",
            snap->has_stats_endpoint ? "true" : "false");

    fprintf(fp, "\"session_id\":");
    json_write_escaped(fp, snap->session_id);
    fprintf(fp, ",\"host\":");
    json_write_escaped(fp, snap->host);
    fprintf(fp, ",\"port\":%d,", snap->port);
    fprintf(fp, "\"pid\":%d,", snap->pid);
    fprintf(fp, "\"uptime_sec\":%lld,", (long long)snap->uptime_sec);
    fprintf(fp, "\"status\":");
    json_write_escaped(fp, snap->status);
    fprintf(fp, ",\"model\":");
    json_write_escaped(fp, snap->model);
    fprintf(fp, ",\"model_arch\":");
    json_write_escaped(fp, snap->model_arch);

    fprintf(fp, ",\"max_batch\":%d,", snap->max_batch);
    fprintf(fp, "\"max_ctx\":%d,", snap->max_ctx);

    fprintf(fp, "\"active_slots\":%d,", snap->active_slots);
    fprintf(fp, "\"decoding_slots\":%d,", snap->decoding_slots);
    fprintf(fp, "\"prefilling_slots\":%d,", snap->prefilling_slots);
    fprintf(fp, "\"idle_warm_slots\":%d,", snap->idle_warm_slots);
    fprintf(fp, "\"waiting_requests\":%d,", snap->waiting_requests);

    fprintf(fp, "\"kv_pages_used\":%d,", snap->kv_pages_used);
    fprintf(fp, "\"kv_pages_total\":%d,", snap->kv_pages_total);
    fprintf(fp, "\"kv_page_tokens\":%d,", snap->kv_page_tokens);
    fprintf(fp, "\"gpu_allocated_gb\":%.2f,", snap->gpu_allocated_gb);

    fprintf(fp, "\"total_requests\":%llu,",
            (unsigned long long)snap->total_requests);
    fprintf(fp, "\"requests_completed_total\":%llu,",
            (unsigned long long)snap->requests_completed_total);
    fprintf(fp, "\"total_prefill_tokens\":%llu,",
            (unsigned long long)snap->total_prefill_tokens);
    fprintf(fp, "\"total_decode_tokens\":%llu,",
            (unsigned long long)snap->total_decode_tokens);

    fprintf(fp, "\"rates\":{");
    fprintf(fp, "\"decode_tok_s\":%.2f,", tr ? tr->decode_tok_s : 0.0);
    fprintf(fp, "\"decode_tok_s_ema\":%.2f,",
            tr ? tr->decode_tok_s_ema : 0.0);
    fprintf(fp, "\"prefill_tok_s\":%.2f,", tr ? tr->prefill_tok_s : 0.0);
    fprintf(fp, "\"prefill_tok_s_ema\":%.2f,",
            tr ? tr->prefill_tok_s_ema : 0.0);
    fprintf(fp, "\"req_per_min\":%.2f,", tr ? tr->req_per_min : 0.0);
    fprintf(fp, "\"peak_decode_tok_s\":%.2f,",
            tr ? tr->peak_decode_tok_s : 0.0);
    fprintf(fp, "\"peak_prefill_tok_s\":%.2f",
            tr ? tr->peak_prefill_tok_s : 0.0);
    fprintf(fp, "},");

    fprintf(fp, "\"system\":{");
    fprintf(fp, "\"mem_total_gb\":%.2f,", sys ? sys->mem_total_gb : 0.0);
    fprintf(fp, "\"mem_used_gb\":%.2f,", sys ? sys->mem_used_gb : 0.0);
    fprintf(fp, "\"gpu_valid\":%s,",
            (sys && sys->gpu_valid) ? "true" : "false");
    if (sys && sys->gpu_valid && sys->gpu_util_pct >= 0) {
        fprintf(fp, "\"gpu_util_pct\":%d,", sys->gpu_util_pct);
    } else {
        fprintf(fp, "\"gpu_util_pct\":null,");
    }
    if (sys && sys->gpu_valid && sys->gpu_temp_c >= 0) {
        fprintf(fp, "\"gpu_temp_c\":%d,", sys->gpu_temp_c);
    } else {
        fprintf(fp, "\"gpu_temp_c\":null,");
    }
    if (sys && sys->gpu_valid && sys->gpu_power_w >= 0.0) {
        fprintf(fp, "\"gpu_power_w\":%.1f,", sys->gpu_power_w);
    } else {
        fprintf(fp, "\"gpu_power_w\":null,");
    }
    if (sys && sys->gpu_valid && sys->gpu_clock_mhz >= 0) {
        fprintf(fp, "\"gpu_clock_mhz\":%d", sys->gpu_clock_mhz);
    } else {
        fprintf(fp, "\"gpu_clock_mhz\":null");
    }
    fprintf(fp, "},");

    fprintf(fp, "\"slots\":[");
    for (int i = 0; i < snap->num_slots && i < SPARKLES_MAX_SLOTS; i++) {
        const SparklesSlotInfo *s = &snap->slots[i];
        if (i > 0) { fprintf(fp, ","); }
        fprintf(fp, "{");
        fprintf(fp, "\"slot_id\":%d,", s->slot_id);
        fprintf(fp, "\"state\":%d,", (int)s->state);
        fprintf(fp, "\"request_id\":%llu,",
                (unsigned long long)s->request_id);
        fprintf(fp, "\"prompt_tokens\":%d,", s->prompt_tokens);
        fprintf(fp, "\"prefill_done\":%d,", s->prefill_done);
        fprintf(fp, "\"cached_tokens\":%d,", s->cached_tokens);
        fprintf(fp, "\"generated_tokens\":%d,", s->generated_tokens);
        fprintf(fp, "\"max_tokens\":%d,", s->max_tokens);
        fprintf(fp, "\"kv_pages\":%d,", s->kv_pages);
        fprintf(fp, "\"elapsed_ms\":%.1f,", s->elapsed_ms);
        fprintf(fp, "\"ttft_ms\":%.1f,", s->ttft_ms);
        fprintf(fp, "\"decode_tok_s\":%.2f", s->decode_tok_s);
        fprintf(fp, "}");
    }
    fprintf(fp, "]}");
}

/* ========================================================================== */
/* Section 14: Input handling & viewport scroll clamping                       */
/* ========================================================================== */

static int view_visible_slots(const SparklesTuiView *view,
                              const SparklesSnapshot *snap) {
    if (!snap || !snap->ok || !snap->has_stats_endpoint) {
        return 0;
    }
    int order[SPARKLES_MAX_SLOTS];
    return sparkles_tui_order_slots(snap, view->active_only,
                                    order, SPARKLES_MAX_SLOTS);
}

static int view_avail_slot_rows(const SparklesTuiView *view) {
    if (view->last_avail_slot_rows > 0) {
        return view->last_avail_slot_rows;
    }
    int rows  = clamp_interactive_rows(view->rows);
    int avail = rows - 16;
    return avail > 0 ? avail : 1;
}

static void clamp_view_scroll(SparklesTuiView *view,
                              const SparklesSnapshot *snap) {
    int vis   = view_visible_slots(view, snap);
    int avail = view_avail_slot_rows(view);
    int max_s = vis > avail ? (vis - avail) : 0;
    if (view->scroll_row < 0) {
        view->scroll_row = 0;
    }
    if (view->scroll_row > max_s) {
        view->scroll_row = max_s;
    }
    view->last_visible_slots = vis;
}

static void scroll_slots_by(SparklesTuiView *view,
                            const SparklesSnapshot *snap, int delta) {
    int vis   = view_visible_slots(view, snap);
    int avail = view_avail_slot_rows(view);
    int max_s = vis > avail ? (vis - avail) : 0;
    if (view->scroll_row > max_s) {
        view->scroll_row = max_s;
    }
    view->scroll_row += delta;
    if (view->scroll_row < 0) {
        view->scroll_row = 0;
    }
    if (view->scroll_row > max_s) {
        view->scroll_row = max_s;
    }
    view->last_visible_slots = vis;
}

static int handle_single_key(SparklesTuiView *view,
                             const SparklesSnapshot *snap,
                             int num_sessions,
                             char c,
                             bool *out_need_refresh,
                             bool *out_need_picker_scan,
                             int *out_switch_session_idx) {
    if (c == 'q' || c == 'Q' || c == '\x03') {
        return 1;
    }

    /* Help overlay closes on any non-quit key (matches "Press any key to close"). */
    if (view->show_help) {
        view->show_help = false;
        return 0;
    }

    int page = view_avail_slot_rows(view);
    if (page > 1) {
        page -= 1;
    }
    if (page < 1) {
        page = 1;
    }

    switch (c) {
    case 'p':
    case ' ':
        view->paused = !view->paused;
        return 0;

    case 'a':
    case 'A':
        if (!view->show_picker) {
            view->active_only = !view->active_only;
            view->scroll_row  = 0;
            clamp_view_scroll(view, snap);
        }
        return 0;

    case 'r':
    case 'R':
        if (out_need_refresh) {
            *out_need_refresh = true;
        }
        return 0;

    case 's':
    case 'S':
        if (view->show_picker) {
            view->show_picker = false;
        } else {
            view->show_picker = true;
            view->show_help   = false;
            view->picker_sel  = view->current_idx >= 0 ? view->current_idx : 0;
            if (out_need_picker_scan) {
                *out_need_picker_scan = true;
            }
        }
        return 0;

    case '\t':
        if (num_sessions > 1 && view->current_idx >= 0) {
            int next_idx = (view->current_idx + 1) % num_sessions;
            view->current_idx = next_idx;
            view->scroll_row  = 0;
            if (out_switch_session_idx) {
                *out_switch_session_idx = next_idx;
            }
        }
        return 0;

    case '+':
    case '=':
        if (view->interval_ms > 50) {
            view->interval_ms = view->interval_ms > 100
                                    ? view->interval_ms / 2
                                    : view->interval_ms - 10;
            if (view->interval_ms < 50) { view->interval_ms = 50; }
        }
        return 0;

    case '-':
    case '_':
        if (view->interval_ms < 5000) {
            view->interval_ms = view->interval_ms < 1000
                                    ? view->interval_ms + 100
                                    : view->interval_ms + 500;
            if (view->interval_ms > 5000) { view->interval_ms = 5000; }
        }
        return 0;

    case 'j':
        if (view->show_picker) {
            if (view->picker_sel < num_sessions - 1) { view->picker_sel++; }
        } else {
            scroll_slots_by(view, snap, 1);
        }
        return 0;

    case 'k':
        if (view->show_picker) {
            if (view->picker_sel > 0) { view->picker_sel--; }
        } else {
            scroll_slots_by(view, snap, -1);
        }
        return 0;

    case '\x04': /* Ctrl-D: page down */
        if (view->show_picker) {
            view->picker_sel += page;
            if (view->picker_sel >= num_sessions) {
                view->picker_sel = num_sessions > 0 ? num_sessions - 1 : 0;
            }
        } else {
            scroll_slots_by(view, snap, page);
        }
        return 0;

    case '\x15': /* Ctrl-U: page up */
        if (view->show_picker) {
            view->picker_sel -= page;
            if (view->picker_sel < 0) { view->picker_sel = 0; }
        } else {
            scroll_slots_by(view, snap, -page);
        }
        return 0;

    case 'g':
        if (view->show_picker) {
            view->picker_sel = 0;
        } else {
            view->scroll_row = 0;
            clamp_view_scroll(view, snap);
        }
        return 0;

    case 'G':
        if (view->show_picker) {
            view->picker_sel = num_sessions > 0 ? num_sessions - 1 : 0;
        } else {
            int vis   = view_visible_slots(view, snap);
            int avail = view_avail_slot_rows(view);
            view->scroll_row = vis > avail ? (vis - avail) : 0;
            view->last_visible_slots = vis;
        }
        return 0;

    case '?':
    case 'h':
    case 'H':
        view->show_help   = true;
        view->show_picker = false;
        return 0;

    case '\r':
    case '\n':
        if (view->show_picker && view->picker_sel >= 0 &&
            view->picker_sel < num_sessions) {
            view->current_idx = view->picker_sel;
            view->show_picker = false;
            view->scroll_row  = 0;
            if (out_switch_session_idx) {
                *out_switch_session_idx = view->picker_sel;
            }
        }
        return 0;

    default:
        return 0;
    }
}

int sparkles_tui_handle_input(SparklesTuiView *view,
                              const SparklesSnapshot *snap,
                              int num_sessions,
                              const char *buf, size_t len,
                              bool *out_need_refresh,
                              bool *out_need_picker_scan,
                              int *out_switch_session_idx) {
    if (out_need_refresh)       { *out_need_refresh       = false; }
    if (out_need_picker_scan)   { *out_need_picker_scan   = false; }
    if (out_switch_session_idx) { *out_switch_session_idx = -1; }
    if (!view || !buf || len == 0) {
        return 0;
    }

    for (size_t i = 0; i < len; i++) {
        char c = buf[i];

        /* ANSI CSI sequences: \x1b[... */
        if (c == '\x1b' && i + 2 < len && buf[i + 1] == '[') {
            char seq = buf[i + 2];
            if (seq >= '0' && seq <= '9') {
                /* Extended CSI like \x1b[5~ (PgUp), \x1b[6~ (PgDn), \x1b[1~ / \x1b[7~ (Home), \x1b[4~ / \x1b[8~ (End) */
                size_t j = i + 2;
                while (j < len && (unsigned char)buf[j] >= 0x20u &&
                       (unsigned char)buf[j] <= 0x3fu) {
                    j++;
                }
                if (j < len && buf[j] == '~') {
                    if (view->show_help) {
                        view->show_help = false;
                    } else if (seq == '5') {
                        handle_single_key(view, snap, num_sessions, '\x15',
                                          out_need_refresh,
                                          out_need_picker_scan,
                                          out_switch_session_idx);
                    } else if (seq == '6') {
                        handle_single_key(view, snap, num_sessions, '\x04',
                                          out_need_refresh,
                                          out_need_picker_scan,
                                          out_switch_session_idx);
                    } else if (seq == '1' || seq == '7') {
                        handle_single_key(view, snap, num_sessions, 'g',
                                          out_need_refresh,
                                          out_need_picker_scan,
                                          out_switch_session_idx);
                    } else if (seq == '4' || seq == '8') {
                        handle_single_key(view, snap, num_sessions, 'G',
                                          out_need_refresh,
                                          out_need_picker_scan,
                                          out_switch_session_idx);
                    }
                    i = j;
                    continue;
                }
            }

            if (view->show_help) {
                view->show_help = false;
            } else if (seq == 'A') {
                handle_single_key(view, snap, num_sessions, 'k',
                                  out_need_refresh, out_need_picker_scan,
                                  out_switch_session_idx);
            } else if (seq == 'B') {
                handle_single_key(view, snap, num_sessions, 'j',
                                  out_need_refresh, out_need_picker_scan,
                                  out_switch_session_idx);
            } else if (seq == 'H') {
                handle_single_key(view, snap, num_sessions, 'g',
                                  out_need_refresh, out_need_picker_scan,
                                  out_switch_session_idx);
            } else if (seq == 'F') {
                handle_single_key(view, snap, num_sessions, 'G',
                                  out_need_refresh, out_need_picker_scan,
                                  out_switch_session_idx);
            }
            i += 2;
            continue;
        }

        /* SS3 sequences: \x1bOA (Up), \x1bOB (Down), \x1bOH (Home), \x1bOF (End) */
        if (c == '\x1b' && i + 2 < len && buf[i + 1] == 'O') {
            char seq = buf[i + 2];
            if (view->show_help) {
                view->show_help = false;
            } else if (seq == 'A') {
                handle_single_key(view, snap, num_sessions, 'k',
                                  out_need_refresh, out_need_picker_scan,
                                  out_switch_session_idx);
            } else if (seq == 'B') {
                handle_single_key(view, snap, num_sessions, 'j',
                                  out_need_refresh, out_need_picker_scan,
                                  out_switch_session_idx);
            } else if (seq == 'H') {
                handle_single_key(view, snap, num_sessions, 'g',
                                  out_need_refresh, out_need_picker_scan,
                                  out_switch_session_idx);
            } else if (seq == 'F') {
                handle_single_key(view, snap, num_sessions, 'G',
                                  out_need_refresh, out_need_picker_scan,
                                  out_switch_session_idx);
            }
            i += 2;
            continue;
        }

        if (c == '\x1b') {
            if (view->show_help || view->show_picker) {
                view->show_help   = false;
                view->show_picker = false;
            }
            continue;
        }

        if (handle_single_key(view, snap, num_sessions, c,
                              out_need_refresh, out_need_picker_scan,
                              out_switch_session_idx) != 0) {
            return 1;
        }
    }

    return 0;
}

/* ========================================================================== */
/* Section 15: Interactive loop helpers                                        */
/* ========================================================================== */

static struct termios g_orig_termios;
static bool           g_termios_saved = false;
static bool           g_alt_screen    = false;

static void restore_terminal(void) {
    if (g_alt_screen) {
        if (write_all(STDOUT_FILENO, "\x1b[?25h\x1b[?1049l", 14) == 0) {
            g_alt_screen = false;
        }
    }
    if (g_termios_saved) {
        tcsetattr(STDIN_FILENO, TCSANOW, &g_orig_termios);
        g_termios_saved = false;
    }
}

static void cleanup_at_exit(void) {
    restore_terminal();
}

static bool enter_raw_mode(void) {
    if (tcgetattr(STDIN_FILENO, &g_orig_termios) != 0) {
        return false;
    }
    g_termios_saved = true;

    struct termios raw = g_orig_termios;
    raw.c_iflag &= (tcflag_t)~(BRKINT | ICRNL | INPCK | ISTRIP | IXON);
    raw.c_oflag &= (tcflag_t)~(OPOST);
    raw.c_cflag |= (CS8);
    raw.c_lflag &= (tcflag_t)~(ECHO | ICANON | IEXTEN | ISIG);
    raw.c_cc[VMIN]  = 0;
    raw.c_cc[VTIME] = 0;

    if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0) {
        g_termios_saved = false;
        return false;
    }
    return true;
}

static void sleep_interruptible(int ms) {
    uint64_t deadline = sparkles_mono_ms() + (uint64_t)ms;
    while (!g_sigint && !g_sigterm) {
        uint64_t now = sparkles_mono_ms();
        if (now >= deadline) { break; }
        uint64_t remaining = deadline - now;
        int      chunk     = remaining > 50 ? 50 : (int)remaining;
        struct timespec ts = { chunk / 1000,
                               (long)(chunk % 1000) * 1000000L };
        nanosleep(&ts, NULL);
    }
}

static int find_session_idx(const SparklesSession *sessions, int n,
                            const char *session_id) {
    for (int i = 0; i < n; i++) {
        if (strcmp(sessions[i].session_id, session_id) == 0) {
            return i;
        }
    }
    return -1;
}

/* ========================================================================== */
/* Section 16: Non-interactive modes                                           */
/* ========================================================================== */

static int resolve_target_session(const SparklesTopConfig *cfg,
                                  SparklesSession *out) {
    if (cfg->attach_target) {
        char err[256];
        if (sparkles_resolve_target(cfg->attach_target, out, err,
                                    sizeof(err)) != 0) {
            fprintf(stderr, "sparkles: %s\n", err);
            return -1;
        }
        return 0;
    }

    SparklesSession sessions[SPARKLES_MAX_SESSIONS];
    int n = sparkles_discover_sessions(sessions, SPARKLES_MAX_SESSIONS,
                                       true, 500);
    if (n <= 0) {
        fprintf(stderr,
                "sparkles: no running sessions found (start one with: "
                "sparkles serve --model <path>)\n");
        return -1;
    }

    int pick = 0;
    for (int i = 0; i < n; i++) {
        if (sessions[i].reachable) {
            pick = i;
            break;
        }
    }
    *out = sessions[pick];
    return 0;
}

static int run_non_interactive(const SparklesTopConfig *cfg) {
    SparklesSession sess;
    memset(&sess, 0, sizeof(sess));

    if (resolve_target_session(cfg, &sess) != 0) {
        return 1;
    }

    if (cfg->json_mode) {
        SparklesSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        if (sparkles_fetch_snapshot(sess.host, sess.port, 3000, &snap) != 0) {
            fprintf(stderr, "sparkles: fetch failed: %s\n", snap.err);
            return 1;
        }
        SparklesMetricsTracker tr;
        metrics_init(&tr);
        metrics_update(&tr, &snap);
        SparklesSysMetrics sys;
        memset(&sys, 0, sizeof(sys));
        sample_sys_metrics(&sys, sparkles_mono_ms());
        sparkles_print_snapshot_json(stdout, &snap, &tr, &sys);
        fprintf(stdout, "\n");
        return snap.ok ? 0 : 1;
    }

    if (cfg->jsonl_mode) {
        install_signal_handlers();
        SparklesMetricsTracker tr;
        metrics_init(&tr);
        int interval = cfg->interval_ms > 0 ? cfg->interval_ms : 250;

        while (!g_sigint && !g_sigterm) {
            SparklesSnapshot snap;
            memset(&snap, 0, sizeof(snap));
            sparkles_fetch_snapshot(sess.host, sess.port, 3000, &snap);
            metrics_update(&tr, &snap);
            SparklesSysMetrics sys;
            memset(&sys, 0, sizeof(sys));
            sample_sys_metrics(&sys, sparkles_mono_ms());
            sparkles_print_snapshot_json(stdout, &snap, &tr, &sys);
            fprintf(stdout, "\n");
            fflush(stdout);
            sleep_interruptible(interval);
        }
        return 0;
    }

    if (cfg->once) {
        SparklesSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        if (sparkles_fetch_snapshot(sess.host, sess.port, 3000, &snap) != 0) {
            fprintf(stderr, "sparkles: fetch failed: %s\n", snap.err);
            return 1;
        }
        SparklesMetricsTracker tr;
        metrics_init(&tr);
        metrics_update(&tr, &snap);
        SparklesSysMetrics sys;
        memset(&sys, 0, sizeof(sys));
        sample_sys_metrics(&sys, sparkles_mono_ms());

        int  cols  = detect_term_cols();
        bool color = !cfg->no_color && !env_no_color() &&
                     isatty(STDOUT_FILENO);
        bool ascii = cfg->ascii_only || !detect_utf8();
        if (cols <= 0) { cols = 100; }

        sparkles_render_snapshot_once(stdout, &snap, &tr, &sys,
                                      &sess, 1, cols, color, ascii);
        return snap.ok ? 0 : 1;
    }

    return 0;
}

/* ========================================================================== */
/* Section 17: Interactive TUI loop                                            */
/* ========================================================================== */

typedef struct {
    const SparklesTopConfig *cfg;

    SparklesSession sessions[SPARKLES_MAX_SESSIONS];
    int             num_sessions;

    SparklesSnapshot       snap;
    SparklesMetricsTracker tr;
    SparklesSysMetrics     sys;

    SparklesTuiView view;

    uint64_t last_poll_ms;
    uint64_t last_rescan_ms;
    uint64_t next_refresh_ms;
} TopState;

static void rescan_sessions(TopState *st, bool probe) {
    if (st->cfg->attach_target) { return; }

    char prev_id[64] = "";
    if (st->view.current_idx >= 0 && st->view.current_idx < st->num_sessions) {
        snprintf(prev_id, sizeof(prev_id), "%s",
                 st->sessions[st->view.current_idx].session_id);
    }

    SparklesSession found[SPARKLES_MAX_SESSIONS];
    int n = sparkles_discover_sessions(found, SPARKLES_MAX_SESSIONS,
                                       probe, 200);
    if (n < 0) { return; }

    /* When rescanning without HTTP probing, preserve cached probe metadata
     * for matching sessions so the Session Picker never wipes live fields. */
    if (!probe) {
        for (int i = 0; i < n; i++) {
            int old_idx = find_session_idx(st->sessions, st->num_sessions,
                                           found[i].session_id);
            if (old_idx >= 0) {
                const SparklesSession *old = &st->sessions[old_idx];
                found[i].reachable      = old->reachable;
                found[i].active_slots   = old->active_slots;
                found[i].max_batch      = old->max_batch;
                found[i].kv_pages_used  = old->kv_pages_used;
                found[i].kv_pages_total = old->kv_pages_total;
                found[i].uptime_sec     = old->uptime_sec;
                if (old->status_str[0] && !found[i].status_str[0]) {
                    snprintf(found[i].status_str, sizeof(found[i].status_str),
                             "%s", old->status_str);
                }
                if (old->model[0] && !found[i].model[0]) {
                    snprintf(found[i].model, sizeof(found[i].model),
                             "%s", old->model);
                }
                if (old->arch[0] && !found[i].arch[0]) {
                    snprintf(found[i].arch, sizeof(found[i].arch),
                             "%s", old->arch);
                }
            }
        }
    }

    memcpy(st->sessions, found, (size_t)n * sizeof(SparklesSession));
    st->num_sessions = n;

    st->view.current_idx = -1;
    if (prev_id[0]) {
        st->view.current_idx = find_session_idx(st->sessions, n, prev_id);
    }
    if (st->view.current_idx < 0 && n > 0) {
        st->view.current_idx = 0;
        for (int i = 0; i < n; i++) {
            if (st->sessions[i].reachable) {
                st->view.current_idx = i;
                break;
            }
        }
        metrics_reset(&st->tr);
        memset(&st->snap, 0, sizeof(st->snap));
    }

    if (st->view.picker_sel >= n) {
        st->view.picker_sel = n > 0 ? n - 1 : 0;
    }
}

static void poll_current_session(TopState *st) {
    if (st->view.current_idx < 0 || st->view.current_idx >= st->num_sessions) {
        return;
    }

    const SparklesSession *sess = &st->sessions[st->view.current_idx];
    SparklesSnapshot       new_snap;
    memset(&new_snap, 0, sizeof(new_snap));

    int rc = sparkles_fetch_snapshot(sess->host, sess->port, 1500, &new_snap);
    if (rc == 0 && new_snap.ok) {
        st->snap = new_snap;
        clamp_view_scroll(&st->view, &st->snap);
        st->sessions[st->view.current_idx].reachable = true;
        if (new_snap.model[0]) {
            snprintf(st->sessions[st->view.current_idx].model,
                     sizeof(st->sessions[st->view.current_idx].model),
                     "%s", new_snap.model);
        }
        st->sessions[st->view.current_idx].active_slots   = new_snap.active_slots;
        st->sessions[st->view.current_idx].max_batch      = new_snap.max_batch;
        st->sessions[st->view.current_idx].kv_pages_used  = new_snap.kv_pages_used;
        st->sessions[st->view.current_idx].kv_pages_total = new_snap.kv_pages_total;
    } else {
        st->snap.ok = false;
        snprintf(st->snap.err, sizeof(st->snap.err), "%s", new_snap.err);
        st->sessions[st->view.current_idx].reachable = false;
    }

    metrics_update(&st->tr, &st->snap);
    sample_sys_metrics(&st->sys, sparkles_mono_ms());
}

static void emit_interactive_frame(TopState *st) {
    FrameBuf out;
    fb_init(&out);
    build_interactive_frame_buf(&out, &st->snap, &st->tr, &st->sys,
                                st->sessions, st->num_sessions, &st->view);
    if (out.data && out.len > 0) {
        write_all(STDOUT_FILENO, out.data, out.len);
    }
    fb_free(&out);
}

static void emit_top_osc7577_report(Osc7577Session *osc,
                                    const TopState *st,
                                    const char *switched_target) {
    if (!osc || !osc->active || !st || !st->cfg) {
        return;
    }

    char exe_buf[4096];
    if (osc7577_resolve_exe(st->cfg->argv0, exe_buf, sizeof(exe_buf)) != OSC7577_OK) {
        return;
    }

    const char *base = strrchr(exe_buf, '/');
    base = base ? base + 1 : exe_buf;

    const char *argv[16];
    int argc = 0;
    argv[argc++] = exe_buf;
    if (strcmp(base, "sparkles-top") != 0) {
        argv[argc++] = "top";
    }

    const char *target = (switched_target && switched_target[0])
                             ? switched_target
                             : st->cfg->attach_target;
    if (target && target[0]) {
        argv[argc++] = "--attach";
        argv[argc++] = target;
    } else if (st->cfg->attach_mode) {
        argv[argc++] = "--attach";
    }

    char interval_buf[32];
    if (st->view.interval_ms > 0 && st->view.interval_ms != 250) {
        snprintf(interval_buf, sizeof(interval_buf), "%d", st->view.interval_ms);
        argv[argc++] = "-i";
        argv[argc++] = interval_buf;
    }
    if (st->cfg->no_color) {
        argv[argc++] = "--no-color";
    }
    if (st->cfg->ascii_only) {
        argv[argc++] = "--ascii";
    }

    (void)osc7577_session_report(osc, argv, argc, NULL);
}

static int run_interactive(const SparklesTopConfig *cfg) {
    TopState st;
    memset(&st, 0, sizeof(st));
    st.cfg = cfg;

    st.view.color       = !cfg->no_color && !env_no_color() &&
                          isatty(STDOUT_FILENO);
    st.view.ascii       = cfg->ascii_only || !detect_utf8();
    st.view.cols        = clamp_interactive_cols(detect_term_cols());
    st.view.rows        = clamp_interactive_rows(detect_term_rows());
    st.view.interval_ms = cfg->interval_ms > 0 ? cfg->interval_ms : 250;
    st.view.current_idx = -1;

    install_signal_handlers();

    if (!enter_raw_mode()) {
        fprintf(stderr, "sparkles: stdin is not a terminal\n");
        return 1;
    }
    atexit(cleanup_at_exit);

    write_all(STDOUT_FILENO, "\x1b[?1049h\x1b[?25l", 16);
    g_alt_screen = true;

    metrics_init(&st.tr);

    if (cfg->attach_target) {
        char err[256];
        SparklesSession s;
        memset(&s, 0, sizeof(s));
        if (sparkles_resolve_target(cfg->attach_target, &s, err,
                                    sizeof(err)) != 0) {
            restore_terminal();
            fprintf(stderr, "sparkles: %s\n", err);
            return 1;
        }
        s.source             = SRC_EXPLICIT;
        st.sessions[0]       = s;
        st.num_sessions      = 1;
        st.view.current_idx  = 0;
    } else {
        rescan_sessions(&st, true);
    }

    /* OSC 7577 Program Resume: initialize after TTY + target validation succeed,
     * strip OSC7577_TOKEN from environment so child processes (e.g. nvidia-smi)
     * never inherit it, and emit initial resume report. */
    Osc7577Session osc;
    osc7577_session_init(&osc, STDOUT_FILENO, /*strip_env=*/true);
    char switched_target[160] = "";
    emit_top_osc7577_report(&osc, &st, switched_target);

    st.last_poll_ms    = 0;
    st.last_rescan_ms  = sparkles_mono_ms();
    st.next_refresh_ms = 0;

    bool user_quit = false;

    while (!g_sigint && !g_sigterm) {
        uint64_t now = sparkles_mono_ms();

        if (g_sigcont) {
            g_sigcont = 0;
            /* Per OSC 7577 spec: re-report when regaining the terminal after
             * being stopped (Ctrl-Z / fg). */
            emit_top_osc7577_report(&osc, &st, switched_target);
        }

        if (g_sigwinch) {
            g_sigwinch = 0;
            int c = detect_term_cols();
            int r = detect_term_rows();
            if (c > 0) { st.view.cols = clamp_interactive_cols(c); }
            if (r > 0) { st.view.rows = clamp_interactive_rows(r); }
            st.view.last_avail_slot_rows = 0;
            clamp_view_scroll(&st.view, &st.snap);
        }

        if (!cfg->attach_target) {
            if (st.view.current_idx < 0) {
                if (now - st.last_rescan_ms >= 1000) {
                    st.last_rescan_ms = now;
                    rescan_sessions(&st, true);
                }
            } else if (now - st.last_rescan_ms >= 3000) {
                st.last_rescan_ms = now;
                rescan_sessions(&st, false);
            }
        }

        if (st.view.current_idx >= 0 && !st.view.paused &&
            now >= st.next_refresh_ms) {
            poll_current_session(&st);
            st.last_poll_ms    = now;
            st.next_refresh_ms = now + (uint64_t)st.view.interval_ms;
        }

        emit_interactive_frame(&st);

        int timeout_ms;
        if (st.view.paused || st.view.current_idx < 0) {
            timeout_ms = 500;
        } else {
            uint64_t n2 = sparkles_mono_ms();
            if (n2 >= st.next_refresh_ms) {
                timeout_ms = 0;
            } else {
                uint64_t rem = st.next_refresh_ms - n2;
                timeout_ms   = rem > 250 ? 250 : (int)rem;
            }
        }

        struct pollfd pfd = { STDIN_FILENO, POLLIN, 0 };
        int prc = poll(&pfd, 1, timeout_ms);
        if (prc > 0 && (pfd.revents & POLLIN)) {
            char    buf[64];
            ssize_t nr = read(STDIN_FILENO, buf, sizeof(buf));
            if (nr > 0) {
                bool need_refresh     = false;
                bool need_picker_scan = false;
                int  switch_idx       = -1;
                int  prev_interval_ms = st.view.interval_ms;
                if (sparkles_tui_handle_input(&st.view, &st.snap,
                                              st.num_sessions,
                                              buf, (size_t)nr,
                                              &need_refresh,
                                              &need_picker_scan,
                                              &switch_idx) != 0) {
                    user_quit = true;
                    break;
                }
                bool need_osc_update = (st.view.interval_ms != prev_interval_ms);
                if (need_picker_scan) {
                    rescan_sessions(&st, true);
                    st.last_rescan_ms = sparkles_mono_ms();
                    st.view.picker_sel = st.view.current_idx >= 0
                                             ? st.view.current_idx
                                             : 0;
                }
                if (switch_idx >= 0) {
                    metrics_reset(&st.tr);
                    memset(&st.snap, 0, sizeof(st.snap));
                    st.next_refresh_ms = 0;
                    if (st.view.current_idx >= 0 &&
                        st.view.current_idx < st.num_sessions) {
                        const SparklesSession *sel = &st.sessions[st.view.current_idx];
                        if (sel->host[0] && sel->port > 0) {
                            snprintf(switched_target, sizeof(switched_target),
                                     "%s:%d", sel->host, sel->port);
                            need_osc_update = true;
                        }
                    }
                }
                if (need_osc_update) {
                    emit_top_osc7577_report(&osc, &st, switched_target);
                }
                if (need_refresh) {
                    st.next_refresh_ms = 0;
                    st.last_rescan_ms  = 0;
                }
            } else if (nr == 0) {
                break;
            } else if (errno != EINTR) {
                break;
            }
        }
    }

    if (g_sigint) {
        user_quit = true;
    }

    restore_terminal();

    /* Per OSC 7577 spec: emit clear=1 on user-initiated exit ('q', Ctrl-C,
     * SIGINT), and MUST NOT emit clear=1 on SIGHUP, SIGTERM, or terminal loss. */
    if (user_quit) {
        (void)osc7577_session_clear(&osc);
    }
    osc7577_session_destroy(&osc);
    return 0;
}

/* ========================================================================== */
/* Section 18: sparkles_run_top (public)                                       */
/* ========================================================================== */

int sparkles_run_top(const SparklesTopConfig *cfg) {
    if (!cfg) {
        return 1;
    }

    if (cfg->once || cfg->json_mode || cfg->jsonl_mode) {
        return run_non_interactive(cfg);
    }

    return run_interactive(cfg);
}
