/*
 * discovery.c — session discovery, target resolution, and snapshot fetching
 * for the Sparkles monitor CLI (pure C11 + POSIX).
 *
 * Discovers running sparkles_server instances via two mechanisms:
 *   1. The session registry directory ($SPARKLES_RUN_DIR or
 *      $XDG_RUNTIME_DIR/sparkles/sessions or /tmp/sparkles-sessions-<euid>)
 *      containing session-<pid>-<port>.json files written by the server.
 *   2. A /proc scan for processes whose comm/cmdline matches sparkles_server.
 *
 * Also implements --attach target resolution (URL, host:port, :port, bare
 * number as PID/port, session-id prefix) and snapshot JSON parsing for the
 * /stats and /health endpoints.
 */

#include "sparkles_cli.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* Safe string copy into a fixed-size buffer; always NUL-terminates.
 * Uses a precision specifier to avoid -Wformat-truncation warnings. */
static void copy_str(char *dst, size_t dstsz, const char *src) {
    if (dstsz == 0u) {
        return;
    }
    if (!src) {
        src = "";
    }
    snprintf(dst, dstsz, "%.*s", (int)dstsz - 1, src);
}

/* ---- sparkles_session_dir -------------------------------------------------- */

int sparkles_session_dir(char *buf, size_t bufsz) {
    if (!buf || bufsz == 0u) {
        return -1;
    }
    const char *sparkles_run = getenv("SPARKLES_RUN_DIR");
    if (sparkles_run && *sparkles_run) {
        size_t len = strlen(sparkles_run);
        if (len >= bufsz) {
            return -1;
        }
        memcpy(buf, sparkles_run, len + 1u);
        return 0;
    }
    const char *xdg = getenv("XDG_RUNTIME_DIR");
    if (xdg && *xdg) {
        static const char suffix[] = "/sparkles/sessions";
        size_t xlen = strlen(xdg);
        size_t slen = sizeof(suffix) - 1u;
        if (xlen + slen >= bufsz) {
            return -1;
        }
        memcpy(buf, xdg, xlen);
        memcpy(buf + xlen, suffix, slen + 1u);
        return 0;
    }
    int n = snprintf(buf, bufsz, "/tmp/sparkles-sessions-%ld",
                     (long)geteuid());
    return (n < 0 || (size_t)n >= bufsz) ? -1 : 0;
}

/* ---- /proc/<pid>/stat starttime (field 22) --------------------------------- */

/* Read /proc/<pid>/stat field 22 (starttime, clock ticks since boot).
 * Returns the starttime value, or 0 on error / unreadable. */
static unsigned long long read_proc_starttime(pid_t pid) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%ld/stat", (long)pid);

    FILE *f = fopen(path, "r");
    if (!f) {
        return 0ull;
    }
    char buf[4096];
    size_t n = fread(buf, 1u, sizeof(buf) - 1u, f);
    fclose(f);
    if (n == 0u) {
        return 0ull;
    }
    buf[n] = '\0';

    /* comm (field 2) may contain spaces or parens; find the LAST ')'. */
    char *rparen = strrchr(buf, ')');
    if (!rparen) {
        return 0ull;
    }
    /* Fields after ')': state(3) ppid(4) ... starttime(22) => 20th token. */
    char *p = rparen + 1;
    int field = 3;
    while (*p && field <= 22) {
        while (*p == ' ') {
            ++p;
        }
        if (!*p) {
            break;
        }
        if (field == 22) {
            return strtoull(p, NULL, 10);
        }
        while (*p && *p != ' ') {
            ++p;
        }
        ++field;
    }
    return 0ull;
}

/* Check whether a process is alive: kill(pid, 0) == 0 or errno == EPERM. */
static bool proc_alive(pid_t pid) {
    if (pid <= 0) {
        return false;
    }
    if (kill(pid, 0) == 0) {
        return true;
    }
    return errno == EPERM;
}

/* ---- /proc/<pid>/comm and /proc/<pid>/cmdline helpers ---------------------- */

/* Read /proc/<pid>/comm into buf (NUL-terminated, trailing newline stripped).
 * Returns 0 on success, non-zero on error. */
static int read_proc_comm(pid_t pid, char *buf, size_t bufsz) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%ld/comm", (long)pid);
    FILE *f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    size_t n = fread(buf, 1u, bufsz - 1u, f);
    fclose(f);
    if (n == 0u) {
        return -1;
    }
    buf[n] = '\0';
    /* Strip trailing newline */
    while (n > 0u && (buf[n - 1u] == '\n' || buf[n - 1u] == '\r')) {
        buf[--n] = '\0';
    }
    return 0;
}

/* Read /proc/<pid>/cmdline (NUL-separated args) into buf.
 * Returns the total bytes read, or -1 on error. */
static ssize_t read_proc_cmdline(pid_t pid, char *buf, size_t bufsz) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%ld/cmdline", (long)pid);
    FILE *f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    size_t n = fread(buf, 1u, bufsz - 1u, f);
    fclose(f);
    buf[n] = '\0';
    return (ssize_t)n;
}

/* Check if a cmdline buffer's argv[0] matches "sparkles_server" (either
 * exactly or as a basename ending in "/sparkles_server"). */
static bool cmdline_is_sparkles_server(const char *cmdline, ssize_t len) {
    if (len <= 0) {
        return false;
    }
    /* argv[0] is the first NUL-terminated string */
    const char *arg0 = cmdline;
    size_t arg0_len = strnlen(arg0, (size_t)len);
    if (arg0_len == 0u) {
        return false;
    }
    const char *base = strrchr(arg0, '/');
    base = base ? base + 1 : arg0;
    return strcmp(base, "sparkles_server") == 0;
}

/* Extract the value following flag `flag` from a NUL-separated cmdline.
 * Supports both "--flag value" and "--flag=value" forms.
 * Returns pointer into cmdline (NUL-terminated) or NULL if absent. */
static const char *cmdline_get_flag(const char *cmdline, ssize_t len,
                                    const char *flag) {
    size_t flag_len = strlen(flag);
    size_t pos = 0u;
    while (pos < (size_t)len) {
        const char *arg = cmdline + pos;
        size_t arg_len = strnlen(arg, (size_t)len - pos);
        if (arg_len == 0u) {
            break;
        }
        if (strncmp(arg, flag, flag_len) == 0) {
            if (arg_len == flag_len) {
                /* "--flag value" form: next arg is the value */
                size_t next = pos + arg_len + 1u;
                if (next < (size_t)len) {
                    return cmdline + next;
                }
                return NULL;
            }
            if (arg[flag_len] == '=') {
                /* "--flag=value" form */
                return arg + flag_len + 1u;
            }
        }
        pos += arg_len + 1u;
    }
    return NULL;
}

/* ---- session file parsing ---------------------------------------------------- */

/* Parse one session-<pid>-<port>.json file into sess.
 * Returns 0 on success, non-zero on parse/validation failure. */
static int parse_session_file(const char *path, SparklesSession *sess) {
    FILE *f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    char buf[8192];
    size_t n = fread(buf, 1u, sizeof(buf) - 1u, f);
    fclose(f);
    if (n == 0u) {
        return -1;
    }

    JsonVal *root = json_parse(buf, n);
    if (!root || root->type != JTYPE_OBJECT) {
        json_free(root);
        return -1;
    }

    memset(sess, 0, sizeof(*sess));

    copy_str(sess->session_id, sizeof(sess->session_id),
             json_get_str(root, "session_id", ""));

    sess->pid = (pid_t)json_get_i64(root, "pid", 0);
    sess->starttime = (unsigned long long)json_get_i64(root, "starttime", 0);

    copy_str(sess->host, sizeof(sess->host),
             json_get_str(root, "host", "127.0.0.1"));

    sess->port = (int)json_get_i64(root, "port", 0);

    copy_str(sess->model, sizeof(sess->model),
             json_get_str(root, "model", ""));

    copy_str(sess->arch, sizeof(sess->arch),
             json_get_str(root, "arch", ""));

    sess->started_at = json_get_i64(root, "started_at", 0);
    sess->source = SRC_REGISTRY;

    json_free(root);

    /* Validate required fields */
    if (sess->pid <= 0 || sess->port <= 0 || sess->session_id[0] == '\0') {
        return -1;
    }
    return 0;
}

/* ---- /proc fallback scan ----------------------------------------------------- */

/* Scan /proc for sparkles_server processes not already in the list.
 * Appends found sessions to out[] (up to max_out). Returns new count. */
static int scan_proc_sessions(SparklesSession *out, int max_out, int count) {
    DIR *dir = opendir("/proc");
    if (!dir) {
        return count;
    }

    struct dirent *de;
    while ((de = readdir(dir)) != NULL && count < max_out) {
        /* Numeric PID directories only */
        const char *name = de->d_name;
        if (!isdigit((unsigned char)name[0])) {
            continue;
        }
        char *end = NULL;
        long pid_l = strtol(name, &end, 10);
        if (!end || *end != '\0' || pid_l <= 0 || pid_l > 4194304L) {
            continue;
        }
        pid_t pid = (pid_t)pid_l;

        /* Check comm first (cheap filter) */
        char comm[256];
        if (read_proc_comm(pid, comm, sizeof(comm)) != 0) {
            continue;
        }
        bool match = (strcmp(comm, "sparkles_server") == 0);

        char cmdline[4096];
        ssize_t cmdline_len = -1;
        if (!match) {
            cmdline_len = read_proc_cmdline(pid, cmdline, sizeof(cmdline));
            if (cmdline_len > 0 &&
                cmdline_is_sparkles_server(cmdline, cmdline_len)) {
                match = true;
            }
        }
        if (!match) {
            continue;
        }

        /* Skip if already discovered by PID */
        bool already = false;
        for (int i = 0; i < count; ++i) {
            if (out[i].pid == pid) {
                already = true;
                break;
            }
        }
        if (already) {
            continue;
        }

        if (cmdline_len < 0) {
            cmdline_len = read_proc_cmdline(pid, cmdline, sizeof(cmdline));
        }

        SparklesSession *s = &out[count];
        memset(s, 0, sizeof(*s));
        s->pid = pid;
        s->starttime = read_proc_starttime(pid);
        s->source = SRC_PROC;
        s->alive = proc_alive(pid);

        /* Extract flags from cmdline */
        const char *host = NULL;
        const char *port_s = NULL;
        const char *model = NULL;
        const char *arch = NULL;
        if (cmdline_len > 0) {
            host   = cmdline_get_flag(cmdline, cmdline_len, "--host");
            port_s = cmdline_get_flag(cmdline, cmdline_len, "--port");
            model  = cmdline_get_flag(cmdline, cmdline_len, "--model-name");
            if (!model) {
                model = cmdline_get_flag(cmdline, cmdline_len, "--model");
            }
            arch   = cmdline_get_flag(cmdline, cmdline_len, "--arch");
        }

        copy_str(s->host, sizeof(s->host),
                 (host && *host) ? host : "127.0.0.1");
        s->port = (port_s && *port_s) ? atoi(port_s) : 8000;
        if (s->port <= 0 || s->port > 65535) {
            s->port = 8000;
        }
        if (model && *model) {
            copy_str(s->model, sizeof(s->model), model);
        }
        if (arch && *arch) {
            copy_str(s->arch, sizeof(s->arch), arch);
        }

        /* Synthesize session_id: proc_<pid>_<port> */
        snprintf(s->session_id, sizeof(s->session_id), "proc_%ld_%d",
                 (long)pid, s->port);

        /* started_at from /proc is unavailable; use 0 */
        s->started_at = 0;

        count++;
    }

    closedir(dir);
    return count;
}

/* ---- dedup ------------------------------------------------------------------- */

/* Remove duplicate sessions by (pid, port) or (host, port).
 * Returns the new count. */
static int dedup_sessions(SparklesSession *out, int count) {
    int w = 0;
    for (int r = 0; r < count; ++r) {
        bool dup = false;
        for (int i = 0; i < w; ++i) {
            if (out[i].pid == out[r].pid && out[i].port == out[r].port) {
                dup = true;
                break;
            }
            if (out[i].port == out[r].port &&
                strcmp(out[i].host, out[r].host) == 0) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            if (w != r) {
                out[w] = out[r];
            }
            w++;
        }
    }
    return w;
}

/* ---- sorting ----------------------------------------------------------------- */

/* Compare for qsort: reachable first, then newest started_at, then lowest port. */
static int session_cmp(const void *a, const void *b) {
    const SparklesSession *sa = (const SparklesSession *)a;
    const SparklesSession *sb = (const SparklesSession *)b;

    if (sa->reachable != sb->reachable) {
        return sa->reachable ? -1 : 1;
    }
    if (sa->started_at != sb->started_at) {
        return (sa->started_at > sb->started_at) ? -1 : 1;
    }
    if (sa->port != sb->port) {
        return sa->port - sb->port;
    }
    return (sa->pid > sb->pid) - (sa->pid < sb->pid);
}

/* ---- sparkles_discover_sessions ------------------------------------------------ */

int sparkles_discover_sessions(SparklesSession *out, int max_out,
                               bool probe_http, int timeout_ms) {
    if (!out || max_out <= 0) {
        return -1;
    }

    int count = 0;
    char dir_path[512];
    if (sparkles_session_dir(dir_path, sizeof(dir_path)) != 0) {
        return -1;
    }

    /* ---- Pass 1: session registry directory ---- */
    DIR *dir = opendir(dir_path);
    if (dir) {
        struct dirent *de;
        while ((de = readdir(dir)) != NULL && count < max_out) {
            const char *name = de->d_name;
            /* Match session-*.json */
            if (strncmp(name, "session-", 8u) != 0) {
                continue;
            }
            size_t nl = strlen(name);
            if (nl < 5u || strcmp(name + nl - 5u, ".json") != 0) {
                continue;
            }
            char path[1024];
            snprintf(path, sizeof(path), "%.*s/%.*s",
                     (int)sizeof(path) - 1 - 1 - 256, dir_path,
                     256, name);

            SparklesSession sess;
            if (parse_session_file(path, &sess) != 0) {
                continue; /* ignore malformed/stale files cleanly */
            }

            /* Verify process is alive */
            sess.alive = proc_alive(sess.pid);
            if (!sess.alive) {
                continue; /* dead process; skip */
            }

            /* Verify starttime matches (protects against PID reuse) */
            if (sess.starttime != 0ull) {
                unsigned long long cur = read_proc_starttime(sess.pid);
                if (cur != 0ull && cur != sess.starttime) {
                    continue; /* PID reused; skip */
                }
            }

            out[count++] = sess;
        }
        closedir(dir);
    }

    /* ---- Pass 2: /proc fallback scan ---- */
    count = scan_proc_sessions(out, max_out, count);

    /* ---- Dedup ---- */
    count = dedup_sessions(out, count);

    /* ---- HTTP probe ---- */
    if (probe_http && timeout_ms > 0) {
        for (int i = 0; i < count; ++i) {
            SparklesSnapshot snap;
            if (sparkles_fetch_snapshot(out[i].host, out[i].port,
                                        timeout_ms, &snap) == 0 && snap.ok) {
                out[i].reachable = true;
                copy_str(out[i].status_str, sizeof(out[i].status_str),
                         snap.status);
                /* Fill model/arch from probe if registry had them empty */
                if (out[i].model[0] == '\0' && snap.model[0] != '\0') {
                    copy_str(out[i].model, sizeof(out[i].model), snap.model);
                }
                if (out[i].arch[0] == '\0' && snap.model_arch[0] != '\0') {
                    copy_str(out[i].arch, sizeof(out[i].arch),
                             snap.model_arch);
                }
                out[i].active_slots  = snap.active_slots;
                out[i].max_batch     = snap.max_batch;
                out[i].kv_pages_used  = snap.kv_pages_used;
                out[i].kv_pages_total = snap.kv_pages_total;
                out[i].uptime_sec    = snap.uptime_sec;
            } else {
                out[i].reachable = false;
                copy_str(out[i].status_str, sizeof(out[i].status_str),
                         snap.err[0] ? snap.err : "unreachable");
            }
        }
    }

    /* ---- Sort ---- */
    qsort(out, (size_t)count, sizeof(SparklesSession), session_cmp);

    return count;
}

/* ---- sparkles_resolve_target -------------------------------------------------- */

/* Check if a string is all digits. */
static bool is_all_digits(const char *s) {
    if (!s || !*s) {
        return false;
    }
    for (const char *p = s; *p; ++p) {
        if (!isdigit((unsigned char)*p)) {
            return false;
        }
    }
    return true;
}

/* Parse a TCP port strictly (all digits, 1..65535). Returns 0 on success. */
static int parse_port_strict(const char *s, int *out_port) {
    if (!is_all_digits(s)) {
        return -1;
    }
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < 1L || v > 65535L) {
        return -1;
    }
    *out_port = (int)v;
    return 0;
}

int sparkles_resolve_target(const char *target, SparklesSession *out,
                            char *err, size_t errsz) {
    if (!target || !*target || !out) {
        snprintf(err, errsz, "empty target");
        return -1;
    }
    for (const char *p = target; *p; ++p) {
        if (*p == '\r' || *p == '\n') {
            snprintf(err, errsz, "invalid control character in target");
            return -1;
        }
    }

    memset(out, 0, sizeof(*out));
    out->source = SRC_EXPLICIT;

    /* ---- Reject unsupported https:// scheme ---- */
    if (strncmp(target, "https://", 8u) == 0) {
        snprintf(err, errsz, "https:// is not supported (use http://)");
        return -1;
    }

    /* ---- Format 1: URL (http://host[:port][/path] or http://[ipv6][:port]) ---- */
    if (strncmp(target, "http://", 7u) == 0) {
        const char *p = target + 7;

        /* Strip trailing path */
        const char *slash = strchr(p, '/');
        size_t hostport_len = slash ? (size_t)(slash - p) : strlen(p);
        if (hostport_len == 0u) {
            snprintf(err, errsz, "missing host in URL '%.100s'", target);
            return -1;
        }

        char hostport[256];
        if (hostport_len >= sizeof(hostport)) {
            snprintf(err, errsz, "host too long in URL");
            return -1;
        }
        memcpy(hostport, p, hostport_len);
        hostport[hostport_len] = '\0';

        if (hostport[0] == '[') {
            /* IPv6 literal: [addr] or [addr]:port */
            char *rbrack = strchr(hostport, ']');
            if (!rbrack || rbrack == hostport + 1) {
                snprintf(err, errsz, "invalid IPv6 host in '%.100s'", target);
                return -1;
            }
            *rbrack = '\0';
            const char *rest = rbrack + 1;
            if (*rest == '\0') {
                out->port = 8000;
            } else if (*rest == ':') {
                int port = 0;
                if (parse_port_strict(rest + 1, &port) != 0) {
                    snprintf(err, errsz, "invalid port in '%.100s'", target);
                    return -1;
                }
                out->port = port;
            } else {
                snprintf(err, errsz, "invalid URL authority in '%.100s'", target);
                return -1;
            }
            copy_str(out->host, sizeof(out->host), hostport + 1);
        } else {
            /* Host[:port] */
            char *colon = strrchr(hostport, ':');
            if (colon) {
                *colon = '\0';
                if (hostport[0] == '\0') {
                    snprintf(err, errsz, "missing host in URL '%.100s'", target);
                    return -1;
                }
                int port = 0;
                if (parse_port_strict(colon + 1, &port) != 0) {
                    snprintf(err, errsz, "invalid port in '%.100s'", target);
                    return -1;
                }
                out->port = port;
            } else {
                out->port = 8000;
            }
            copy_str(out->host, sizeof(out->host), hostport);
        }
        snprintf(out->session_id, sizeof(out->session_id),
                 "explicit_%.40s_%d", out->host, out->port);
        return 0;
    }

    /* ---- Format 3: ":port" ---- */
    if (target[0] == ':') {
        int port = 0;
        if (parse_port_strict(target + 1, &port) != 0) {
            snprintf(err, errsz, "invalid port in '%.100s'", target);
            return -1;
        }
        copy_str(out->host, sizeof(out->host), "127.0.0.1");
        out->port = port;
        snprintf(out->session_id, sizeof(out->session_id),
                 "explicit_127.0.0.1_%d", port);
        return 0;
    }

    /* ---- Format 2a: "[ipv6]:port" ---- */
    if (target[0] == '[') {
        const char *rbrack = strchr(target, ']');
        if (!rbrack || rbrack == target + 1 || rbrack[1] != ':') {
            snprintf(err, errsz, "invalid IPv6 target '%.100s'", target);
            return -1;
        }
        int port = 0;
        if (parse_port_strict(rbrack + 2, &port) != 0) {
            snprintf(err, errsz, "invalid port in '%.100s'", target);
            return -1;
        }
        char host_buf[128];
        size_t hlen = (size_t)(rbrack - (target + 1));
        if (hlen >= sizeof(host_buf)) {
            hlen = sizeof(host_buf) - 1u;
        }
        memcpy(host_buf, target + 1, hlen);
        host_buf[hlen] = '\0';
        copy_str(out->host, sizeof(out->host), host_buf);
        out->port = port;
        snprintf(out->session_id, sizeof(out->session_id),
                 "explicit_%.40s_%d", out->host, port);
        return 0;
    }

    /* ---- Format 2b: "host:port" ---- */
    {
        const char *colon = strchr(target, ':');
        if (colon && colon != target) {
            /* Make sure there's no second colon (bare IPv6 requires brackets) */
            const char *colon2 = strchr(colon + 1, ':');
            if (!colon2) {
                char host_buf[128];
                size_t hlen = (size_t)(colon - target);
                if (hlen >= sizeof(host_buf)) {
                    hlen = sizeof(host_buf) - 1u;
                }
                memcpy(host_buf, target, hlen);
                host_buf[hlen] = '\0';

                int port = 0;
                if (parse_port_strict(colon + 1, &port) != 0) {
                    snprintf(err, errsz, "invalid port in '%.100s'", target);
                    return -1;
                }
                copy_str(out->host, sizeof(out->host), host_buf);
                out->port = port;
                snprintf(out->session_id, sizeof(out->session_id),
                         "explicit_%.40s_%d", out->host, port);
                return 0;
            }
        }
    }

    /* ---- Format 4: all-digits (PID or port) ---- */
    if (is_all_digits(target)) {
        long val = atol(target);

        /* First check discovered sessions for PID or port match */
        SparklesSession sessions[SPARKLES_MAX_SESSIONS];
        int n = sparkles_discover_sessions(sessions, SPARKLES_MAX_SESSIONS,
                                           false, 0);
        if (n > 0) {
            for (int i = 0; i < n; ++i) {
                if ((long)sessions[i].pid == val ||
                    (long)sessions[i].port == val) {
                    *out = sessions[i];
                    return 0;
                }
            }
        }

        /* Fall back: treat as port if in valid range */
        if (val >= 1 && val <= 65535) {
            copy_str(out->host, sizeof(out->host), "127.0.0.1");
            out->port = (int)val;
            snprintf(out->session_id, sizeof(out->session_id),
                     "explicit_127.0.0.1_%ld", val);
            return 0;
        }

        snprintf(err, errsz, "no running session with PID %ld", val);
        return -1;
    }

    /* ---- Format 5: session ID or prefix ---- */
    {
        SparklesSession sessions[SPARKLES_MAX_SESSIONS];
        int n = sparkles_discover_sessions(sessions, SPARKLES_MAX_SESSIONS,
                                           false, 0);
        if (n <= 0) {
            snprintf(err, errsz, "no running sessions found");
            return -1;
        }

        /* Exact match on session_id */
        for (int i = 0; i < n; ++i) {
            if (strcmp(sessions[i].session_id, target) == 0) {
                *out = sessions[i];
                return 0;
            }
        }

        /* Unique prefix match on session_id */
        int prefix_matches[SPARKLES_MAX_SESSIONS];
        int num_prefix = 0;
        size_t tlen = strlen(target);
        for (int i = 0; i < n; ++i) {
            if (strncmp(sessions[i].session_id, target, tlen) == 0) {
                prefix_matches[num_prefix++] = i;
            }
        }
        if (num_prefix == 1) {
            *out = sessions[prefix_matches[0]];
            return 0;
        }
        if (num_prefix > 1) {
            snprintf(err, errsz,
                     "ambiguous session prefix '%.80s' (%d matches)",
                     target, num_prefix);
            return -1;
        }

        /* Unique substring match on model */
        int model_matches[SPARKLES_MAX_SESSIONS];
        int num_model = 0;
        for (int i = 0; i < n; ++i) {
            if (sessions[i].model[0] != '\0' &&
                strstr(sessions[i].model, target) != NULL) {
                model_matches[num_model++] = i;
            }
        }
        if (num_model == 1) {
            *out = sessions[model_matches[0]];
            return 0;
        }
        if (num_model > 1) {
            snprintf(err, errsz,
                     "ambiguous model substring '%.80s' (%d matches)",
                     target, num_model);
            return -1;
        }

        snprintf(err, errsz, "no session matching '%.80s'", target);
        return -1;
    }
}

/* ---- badge helpers ------------------------------------------------------------- */

static void add_badge(SparklesSnapshot *out, const char *badge) {
    if (out->num_badges >= SPARKLES_MAX_BADGES) {
        return;
    }
    /* Avoid duplicates */
    for (int i = 0; i < out->num_badges; ++i) {
        if (strcmp(out->badges[i], badge) == 0) {
            return;
        }
    }
    copy_str(out->badges[out->num_badges], sizeof(out->badges[0]), badge);
    out->num_badges++;
}

/* Check if a string field represents a "non-default" truthy value for
 * badge purposes (not empty, not "false", not "0", not "disabled",
 * not "homogeneous", not "bf16", not "auto", not "unknown"). */
static bool is_nondefault_string(const char *s) {
    if (!s || !*s) {
        return false;
    }
    if (strcmp(s, "false") == 0 || strcmp(s, "0") == 0 ||
        strcmp(s, "disabled") == 0 || strcmp(s, "homogeneous") == 0 ||
        strcmp(s, "bf16") == 0 || strcmp(s, "auto") == 0 ||
        strcmp(s, "unknown") == 0 || strcmp(s, "none") == 0) {
        return false;
    }
    return true;
}

/* ---- sparkles_parse_snapshot_json ------------------------------------------------ */

int sparkles_parse_snapshot_json(const char *json, size_t len, bool is_stats,
                                 SparklesSnapshot *out) {
    if (!json || len == 0u || !out) {
        return -1;
    }

    JsonVal *root = json_parse(json, len);
    if (!root || root->type != JTYPE_OBJECT) {
        json_free(root);
        return -1;
    }

    /* ---- Identity ---- */
    copy_str(out->status, sizeof(out->status),
             json_get_str(root, "status", ""));
    copy_str(out->model, sizeof(out->model),
             json_get_str(root, "model", ""));
    copy_str(out->model_arch, sizeof(out->model_arch),
             json_get_str(root, "model_arch", ""));
    copy_str(out->session_id, sizeof(out->session_id),
             json_get_str(root, "session_id", ""));
    copy_str(out->host, sizeof(out->host),
             json_get_str(root, "host", ""));
    out->port = (int)json_get_i64(root, "port", 0);
    out->pid = (int)json_get_i64(root, "pid", 0);
    out->uptime_sec = json_get_i64(root, "uptime_sec", 0);

    /* ---- Capacity / features ---- */
    out->max_batch = (int)json_get_i64(root, "max_batch", 0);
    out->max_ctx = (int)json_get_i64(root, "max_ctx", 0);
    out->max_queue = (int)json_get_i64(root, "max_queue", 0);
    out->paged_kv = json_get_bool(root, "paged_kv", false);
    out->has_vision = json_get_bool(root, "has_vision", false);
    out->kv_page_tokens = (int)json_get_i64(root, "kv_page_tokens", 0);
    out->gpu_allocated_gb = json_get_f64(root, "gpu_allocated_gb", 0.0);

    /* pcore_affinity is a string in the JSON */
    {
        const char *pcore = json_get_str(root, "pcore_affinity", "");
        out->pcore_affinity = is_nondefault_string(pcore);
        copy_str(out->chat_template_mode, sizeof(out->chat_template_mode),
                 json_get_str(root, "chat_template_mode", ""));
    }

    /* ---- Scheduler slot counts ---- */
    out->active_slots = (int)json_get_i64(root, "active_slots", 0);
    out->decoding_slots = (int)json_get_i64(root, "decoding_slots", 0);
    out->prefilling_slots = (int)json_get_i64(root, "prefilling_slots", 0);
    out->idle_warm_slots = (int)json_get_i64(root, "idle_warm_slots", 0);
    out->waiting_requests = (int)json_get_i64(root, "waiting_requests", 0);

    /* ---- KV & prefix cache ---- */
    out->kv_pages_total = (int)json_get_i64(root, "kv_pages_total", 0);
    out->kv_pages_used = (int)json_get_i64(root, "kv_pages_used", 0);
    out->prefix_checkpoints = (int)json_get_i64(root, "prefix_checkpoints", 0);
    out->protected_prefix_checkpoints =
        (int)json_get_i64(root, "protected_prefix_checkpoints", 0);
    out->prefix_cache_hits = (uint64_t)json_get_i64(root, "prefix_cache_hits", 0);
    out->visible_cache_hits = (uint64_t)json_get_i64(root, "visible_cache_hits", 0);
    out->slot_affinity_hits = (uint64_t)json_get_i64(root, "slot_affinity_hits", 0);
    out->prefix_coalesce_hits =
        (uint64_t)json_get_i64(root, "prefix_coalesce_hits", 0);
    out->total_cached_tokens =
        (uint64_t)json_get_i64(root, "total_cached_tokens", 0);

    /* ---- Disk KV ---- */
    out->kv_disk_enabled = json_get_bool(root, "kv_disk_enabled", false);
    out->kv_disk_entries = (int)json_get_i64(root, "kv_disk_entries", 0);
    out->kv_disk_used_mb = json_get_f64(root, "kv_disk_used_mb", 0.0);
    out->kv_disk_hits = (uint64_t)json_get_i64(root, "kv_disk_hits", 0);
    out->kv_disk_spills = (uint64_t)json_get_i64(root, "kv_disk_spills", 0);
    out->kv_disk_restore_ms_last =
        json_get_f64(root, "kv_disk_restore_ms_last", 0.0);

    /* ---- Token & request counters ---- */
    out->total_requests = (uint64_t)json_get_i64(root, "total_requests", 0);
    out->requests_completed_total =
        (uint64_t)json_get_i64(root, "requests_completed_total", 0);
    out->total_prefill_tokens =
        (uint64_t)json_get_i64(root, "total_prefill_tokens", 0);
    out->total_decode_tokens =
        (uint64_t)json_get_i64(root, "total_decode_tokens", 0);

    /* ---- Speculative & mixed-batch counters ---- */
    out->spec_dflash2_steps =
        (uint64_t)json_get_i64(root, "spec_dflash2_steps", 0);
    out->spec_solo_mtp_steps =
        (uint64_t)json_get_i64(root, "spec_solo_mtp_steps", 0);
    out->spec_suffix_steps =
        (uint64_t)json_get_i64(root, "spec_suffix_steps", 0);
    out->spec_batch_mtp_steps =
        (uint64_t)json_get_i64(root, "spec_batch_mtp_steps", 0);
    out->spec_batch_mtp_k1_steps =
        (uint64_t)json_get_i64(root, "spec_batch_mtp_k1_steps", 0);
    out->spec_batch_mtp_k2_steps =
        (uint64_t)json_get_i64(root, "spec_batch_mtp_k2_steps", 0);
    out->spec_batch_mtp_k3_steps =
        (uint64_t)json_get_i64(root, "spec_batch_mtp_k3_steps", 0);
    out->spec_drafted_tokens =
        (uint64_t)json_get_i64(root, "spec_drafted_tokens", 0);
    out->spec_accepted_tokens =
        (uint64_t)json_get_i64(root, "spec_accepted_tokens", 0);
    out->mixed_piggyback_waves =
        (uint64_t)json_get_i64(root, "mixed_piggyback_waves", 0);
    out->mixed_piggyback_decode_tokens =
        (uint64_t)json_get_i64(root, "mixed_piggyback_decode_tokens", 0);

    /* ---- Feature badges ---- */
    if (out->paged_kv) {
        add_badge(out, "PagedKV");
    }
    if (out->has_vision) {
        add_badge(out, "Vision");
    }
    if (out->kv_disk_enabled) {
        add_badge(out, "DiskKV");
    }
    if (json_get_bool(root, "kv_fp8", false)) {
        add_badge(out, "KV-FP8");
    }
    if (json_get_bool(root, "kv_nvfp4", false)) {
        add_badge(out, "KV-NVFP4");
    }
    if (json_get_bool(root, "dflash2", false)) {
        add_badge(out, "DFlash2");
    }
    if (json_get_bool(root, "mtp_enabled", false) ||
        json_get_bool(root, "batch_mtp", false)) {
        add_badge(out, "MTP");
    }
    if (json_get_bool(root, "vision_fp8", false)) {
        add_badge(out, "Vis-FP8");
    }
    /* dense_mode is a string: "auto"/"bf16"/"fp8"/"nvfp4"/"int8" */
    {
        const char *dm = json_get_str(root, "dense_mode", "");
        if (is_nondefault_string(dm)) {
            if (strstr(dm, "int8") != NULL) {
                add_badge(out, "Int8");
            } else {
                add_badge(out, "Dense");
            }
        }
    }
    if (json_get_bool(root, "dense_int8", false)) {
        add_badge(out, "Int8");
    }
    if (json_get_bool(root, "dspark", false) ||
        json_get_bool(root, "dspark_nvfp4", false)) {
        add_badge(out, "DSpark");
    }
    /* Also check dspark_quant string for nvfp4 */
    {
        const char *dq = json_get_str(root, "dspark_quant", "");
        if (dq && strstr(dq, "nvfp4") != NULL) {
            add_badge(out, "DSpark");
        }
    }
    if (json_get_bool(root, "indexer_fp8", false)) {
        add_badge(out, "Idx-FP8");
    }
    if (json_get_bool(root, "gdn_state_bf16", false)) {
        add_badge(out, "GDN-BF16");
    }
    if (out->pcore_affinity) {
        add_badge(out, "P-Core");
    }

    /* ---- Per-slot array (stats endpoint only) ---- */
    if (is_stats) {
        const JsonVal *slots = json_obj_get(root, "slots");
        if (slots && slots->type == JTYPE_ARRAY) {
            out->has_stats_endpoint = true;
            size_t nslots = slots->len;
            if (nslots > SPARKLES_MAX_SLOTS) {
                nslots = SPARKLES_MAX_SLOTS;
            }
            for (size_t i = 0u; i < nslots; ++i) {
                const JsonVal *sv = slots->items[i];
                if (!sv || sv->type != JTYPE_OBJECT) {
                    continue;
                }
                SparklesSlotInfo *si = &out->slots[out->num_slots];
                memset(si, 0, sizeof(*si));
                si->slot_id = (int)json_get_i64(sv, "slot_id", (int)i);
                int state = (int)json_get_i64(sv, "state", 0);
                if (state < 0 || state > 3) {
                    state = 0;
                }
                si->state = (SparklesSlotState)state;
                si->request_id =
                    (uint64_t)json_get_i64(sv, "request_id", 0);
                si->prompt_tokens =
                    (int)json_get_i64(sv, "prompt_tokens", 0);
                si->prefill_done =
                    (int)json_get_i64(sv, "prefill_done", 0);
                si->cached_tokens =
                    (int)json_get_i64(sv, "cached_tokens", 0);
                si->generated_tokens =
                    (int)json_get_i64(sv, "generated_tokens", 0);
                si->max_tokens =
                    (int)json_get_i64(sv, "max_tokens", 0);
                si->kv_pages = (int)json_get_i64(sv, "kv_pages", 0);
                si->elapsed_ms = json_get_f64(sv, "elapsed_ms", 0.0);
                si->ttft_ms = json_get_f64(sv, "ttft_ms", 0.0);
                si->decode_tok_s = json_get_f64(sv, "decode_tok_s", 0.0);
                out->num_slots++;
            }
        }
    }

    json_free(root);
    return 0;
}

/* ---- sparkles_fetch_snapshot ------------------------------------------------------ */

int sparkles_fetch_snapshot(const char *host, int port, int timeout_ms,
                            SparklesSnapshot *out) {
    if (!host || !*host || port <= 0 || !out) {
        if (out) {
            memset(out, 0, sizeof(*out));
            copy_str(out->err, sizeof(out->err), "invalid argument");
        }
        return -1;
    }

    memset(out, 0, sizeof(*out));

    HttpResponse resp;
    int rc = http_get(host, port, "/stats", timeout_ms, &resp);
    if (rc != 0) {
        /* Transport error (connect refused / timeout): do not double-wait
         * by retrying /health. */
        copy_str(out->err, sizeof(out->err), resp.err);
        http_response_free(&resp);
        return -1;
    }

    bool used_stats = true;
    if (resp.status == 404 || resp.status == 405) {
        /* /stats not supported; fall back to /health */
        http_response_free(&resp);
        rc = http_get(host, port, "/health", timeout_ms, &resp);
        used_stats = false;
        if (rc != 0) {
            copy_str(out->err, sizeof(out->err), resp.err);
            http_response_free(&resp);
            return -1;
        }
    }

    out->http_status = resp.status;
    out->http_latency_ms = resp.latency_ms;
    out->sample_mono_ms = sparkles_mono_ms();

    if (resp.status != 200) {
        snprintf(out->err, sizeof(out->err), "HTTP %d", resp.status);
        http_response_free(&resp);
        return -1;
    }

    /* Parse JSON body */
    if (sparkles_parse_snapshot_json(resp.body, resp.body_len,
                                     used_stats, out) != 0) {
        copy_str(out->err, sizeof(out->err), "JSON parse failed");
        http_response_free(&resp);
        return -1;
    }

    http_response_free(&resp);

    /* Fill fallback host/port if absent in JSON */
    if (out->host[0] == '\0') {
        copy_str(out->host, sizeof(out->host), host);
    }
    if (out->port == 0) {
        out->port = port;
    }

    out->ok = true;
    return 0;
}
