/*
 * sparkles_main.c — unified CLI entrypoint for the pure-C11 Sparkles
 * monitor (build/sparkles).
 *
 * Subcommands:
 *   sparkles top [options] [target]   interactive monitor / snapshot / JSONL
 *   sparkles ps [--json] [--no-probe] list discovered sessions
 *   sparkles health [target] [--json] one-shot health summary
 *   sparkles serve [args...]          exec the sparkles_server binary
 *   sparkles --help | --version       top-level usage / version
 *
 * Also supports invocation as `sparkles-top` (argv[0] basename) which
 * implies the `top` subcommand.
 *
 * Pure C11 + POSIX. Zero dependencies beyond the C standard library,
 * POSIX.1-2008, and the sibling modules declared in sparkles_cli.h.
 *
 * Compile flags:
 *   gcc -O2 -std=c11 -Wall -Wextra -Wpedantic -Wno-unused-parameter \
 *       -D_POSIX_C_SOURCE=200809L -Isrc/cli
 */

#include "sparkles_cli.h"
#include "osc7577.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ---- Constants ------------------------------------------------------------ */

#define SPARKLES_DEFAULT_INTERVAL_MS 250
#define SPARKLES_MIN_INTERVAL_MS 50
#define SPARKLES_MAX_INTERVAL_MS 10000
#define SPARKLES_HEALTH_TIMEOUT_MS 3000
#define SPARKLES_PS_PROBE_TIMEOUT_MS 500

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* ---- Utilities ------------------------------------------------------------ */

/* Return the basename of a path (pointer into the original string). */
static const char *path_basename(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

/* Parse a non-negative integer from str. Returns 0 on success, -1 on error. */
static int parse_int(const char *str, int *out) {
    if (!str || !*str) {
        return -1;
    }
    char *end = NULL;
    errno = 0;
    long val = strtol(str, &end, 10);
    if (errno != 0 || end == str || *end != '\0' || val < 0 || val > INT32_MAX) {
        return -1;
    }
    *out = (int)val;
    return 0;
}

/* Clamp v to [lo, hi]. */
static int clamp_int(int v, int lo, int hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

/* Map a SparklesSessionSource to a short string. */
static const char *source_str(SparklesSessionSource src) {
    switch (src) {
    case SRC_REGISTRY:
        return "registry";
    case SRC_PROC:
        return "proc";
    case SRC_EXPLICIT:
        return "explicit";
    default:
        return "unknown";
    }
}

/* Format seconds as a compact human-readable uptime string into buf. */
static void format_uptime(char *buf, size_t bufsz, int64_t sec) {
    if (sec < 0) {
        sec = 0;
    }
    int64_t d = sec / 86400;
    int64_t h = (sec % 86400) / 3600;
    int64_t m = (sec % 3600) / 60;
    int64_t s = sec % 60;
    if (d > 0) {
        snprintf(buf, bufsz, "%ldd%02ldh", (long)d, (long)h);
    } else if (h > 0) {
        snprintf(buf, bufsz, "%ldh%02ldm", (long)h, (long)m);
    } else if (m > 0) {
        snprintf(buf, bufsz, "%ldm%02lds", (long)m, (long)s);
    } else {
        snprintf(buf, bufsz, "%lds", (long)s);
    }
}

/* ---- Usage printers ------------------------------------------------------- */

static void print_top_usage(FILE *fp) {
    fprintf(fp,
            "Usage: sparkles top [options] [target]\n"
            "\n"
            "Interactive real-time monitor for a running sparkles_server.\n"
            "\n"
            "Target (optional):\n"
            "  <target>              host:port, :port, port, PID, or session id\n"
            "  --attach [target]     attach (auto-discover when no target given)\n"
            "  -a [target]           shorthand for --attach\n"
            "  --url <url>           alias for --attach <url>\n"
            "\n"
            "Options:\n"
            "  -i, --interval <ms>   refresh interval in ms (50..10000, default 250)\n"
            "  --once, --snapshot    print a single frame and exit\n"
            "  --json                print one JSON snapshot and exit\n"
            "  --jsonl               stream JSONL snapshots every interval\n"
            "  --no-color            disable ANSI colors\n"
            "  --ascii               force pure ASCII glyphs\n"
            "  -h, --help            show this help\n"
            "\n"
            "Examples:\n"
            "  sparkles top                      # auto-discover and attach\n"
            "  sparkles top --attach             # same as above\n"
            "  sparkles top --attach 8000        # attach to port 8000\n"
            "  sparkles top 127.0.0.1:8000       # attach to explicit endpoint\n"
            "  sparkles top --once               # single frame, then exit\n"
            "  sparkles top --json               # single JSON snapshot\n"
            "  sparkles top --jsonl -i 500       # stream JSONL every 500ms\n"
            "\n"
            "Keybindings (interactive mode):\n"
            "  q, Ctrl-C       quit\n"
            "  s               toggle session picker\n"
            "  Tab             cycle to next session\n"
            "  p, Space        pause/resume refresh\n"
            "  +, -            adjust refresh rate (50ms..5000ms)\n"
            "  j/k, Up/Down    scroll active slots (or session picker)\n"
            "  r               force immediate refresh and rescan\n"
            "  ?, h            toggle help overlay\n"
            "  Esc             close overlay\n");
}

static void print_ps_usage(FILE *fp) {
    fprintf(fp,
            "Usage: sparkles ps [options]\n"
            "\n"
            "List running sparkles_server sessions.\n"
            "\n"
            "Options:\n"
            "  --json        output as a JSON array\n"
            "  --no-probe    skip HTTP health probe (faster, less detail)\n"
            "  -h, --help    show this help\n"
            "\n"
            "Aliases: sparkles ls, sparkles list\n"
            "\n"
            "Examples:\n"
            "  sparkles ps\n"
            "  sparkles ps --json\n"
            "  sparkles ps --no-probe\n");
}

static void print_health_usage(FILE *fp) {
    fprintf(fp,
            "Usage: sparkles health [options] [target]\n"
            "\n"
            "Print a one-shot health summary for a sparkles_server.\n"
            "\n"
            "Target (optional, auto-discovers first session when omitted):\n"
            "  <target>              host:port, :port, port, PID, or session id\n"
            "  --attach [target]     attach to specific target\n"
            "  -a [target]           shorthand for --attach\n"
            "  --url <url>           alias for --attach <url>\n"
            "\n"
            "Options:\n"
            "  --json        output as JSON\n"
            "  -h, --help    show this help\n"
            "\n"
            "Alias: sparkles status\n"
            "\n"
            "Examples:\n"
            "  sparkles health\n"
            "  sparkles health 8000\n"
            "  sparkles health --attach 127.0.0.1:8000 --json\n");
}

static void print_main_usage(FILE *fp) {
    fprintf(fp,
            "sparkles %s — monitor and manage Sparkles inference servers\n"
            "\n"
            "Usage: sparkles <command> [options]\n"
            "\n"
            "Commands:\n"
            "  serve [args...]   start a sparkles_server (forwards all args)\n"
            "  top [options]     interactive real-time monitor\n"
            "  ps [options]      list running sessions (aliases: ls, list)\n"
            "  health [options]  one-shot health summary (alias: status)\n"
            "  help              show this help\n"
            "  version           show version\n"
            "\n"
            "Options:\n"
            "  -h, --help        show this help\n"
            "  -V, --version     show version\n"
            "\n"
            "Examples:\n"
            "  sparkles serve --model models/qwen4.q4gb10\n"
            "  sparkles top --attach\n"
            "  sparkles top --attach 8000\n"
            "  sparkles ps\n"
            "  sparkles health\n"
            "\n"
            "Environment:\n"
            "  SPARKLES_SERVER_BIN   path to sparkles_server binary for 'serve'\n"
            "  SPARKLES_RUN_DIR      session registry directory\n",
            SPARKLES_CLI_VERSION);
}

/* ---- Subcommand: top ------------------------------------------------------ */

static int cmd_top(const char *orig_argv0, int argc, char **argv) {
    SparklesTopConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.argv0 = orig_argv0;
    cfg.interval_ms = SPARKLES_DEFAULT_INTERVAL_MS;

    const char *positional_target = NULL;

    for (int i = 0; i < argc; ++i) {
        const char *arg = argv[i];

        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_top_usage(stdout);
            return 0;
        } else if (strcmp(arg, "--attach") == 0) {
            cfg.attach_mode = true;
            /* Consume next arg as target if it exists and doesn't start with '-' */
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.attach_target = argv[++i];
            } else {
                cfg.attach_target = NULL;
            }
        } else if (strncmp(arg, "--attach=", 9u) == 0) {
            cfg.attach_mode = true;
            cfg.attach_target = arg + 9;
        } else if (strcmp(arg, "-a") == 0) {
            cfg.attach_mode = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.attach_target = argv[++i];
            } else {
                cfg.attach_target = NULL;
            }
        } else if (strncmp(arg, "-a=", 3u) == 0) {
            cfg.attach_mode = true;
            cfg.attach_target = arg + 3;
        } else if (strcmp(arg, "--url") == 0) {
            cfg.attach_mode = true;
            if (i + 1 < argc) {
                cfg.attach_target = argv[++i];
            } else {
                fprintf(stderr, "sparkles top: --url requires an argument\n");
                return 2;
            }
        } else if (strncmp(arg, "--url=", 6u) == 0) {
            cfg.attach_mode = true;
            cfg.attach_target = arg + 6;
        } else if (strcmp(arg, "-i") == 0 || strcmp(arg, "--interval") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "sparkles top: %s requires an argument\n", arg);
                return 2;
            }
            int ms = 0;
            if (parse_int(argv[++i], &ms) != 0) {
                fprintf(stderr, "sparkles top: invalid interval '%s'\n", argv[i]);
                return 2;
            }
            cfg.interval_ms = clamp_int(ms, SPARKLES_MIN_INTERVAL_MS,
                                        SPARKLES_MAX_INTERVAL_MS);
        } else if (strncmp(arg, "--interval=", 11u) == 0) {
            int ms = 0;
            if (parse_int(arg + 11, &ms) != 0) {
                fprintf(stderr, "sparkles top: invalid interval '%s'\n", arg + 11);
                return 2;
            }
            cfg.interval_ms = clamp_int(ms, SPARKLES_MIN_INTERVAL_MS,
                                        SPARKLES_MAX_INTERVAL_MS);
        } else if (strncmp(arg, "-i=", 3u) == 0) {
            int ms = 0;
            if (parse_int(arg + 3, &ms) != 0) {
                fprintf(stderr, "sparkles top: invalid interval '%s'\n", arg + 3);
                return 2;
            }
            cfg.interval_ms = clamp_int(ms, SPARKLES_MIN_INTERVAL_MS,
                                        SPARKLES_MAX_INTERVAL_MS);
        } else if (strcmp(arg, "--once") == 0 || strcmp(arg, "--snapshot") == 0) {
            cfg.once = true;
        } else if (strcmp(arg, "--json") == 0) {
            cfg.json_mode = true;
        } else if (strcmp(arg, "--jsonl") == 0) {
            cfg.jsonl_mode = true;
        } else if (strcmp(arg, "--no-color") == 0) {
            cfg.no_color = true;
        } else if (strcmp(arg, "--ascii") == 0) {
            cfg.ascii_only = true;
        } else if (arg[0] == '-') {
            fprintf(stderr, "sparkles top: unknown option '%s'\n", arg);
            fprintf(stderr, "Try 'sparkles top --help' for usage.\n");
            return 2;
        } else {
            /* Bare positional target */
            if (positional_target != NULL) {
                fprintf(stderr, "sparkles top: multiple targets specified ('%s' and '%s')\n",
                        positional_target, arg);
                return 2;
            }
            positional_target = arg;
        }
    }

    /* Positional target acts as an implicit --attach <target> */
    if (positional_target != NULL) {
        if (cfg.attach_target != NULL) {
            fprintf(stderr, "sparkles top: multiple targets specified ('%s' and '%s')\n",
                    cfg.attach_target, positional_target);
            return 2;
        }
        cfg.attach_mode = true;
        cfg.attach_target = positional_target;
    }

    return sparkles_run_top(&cfg);
}

/* ---- Subcommand: ps ------------------------------------------------------- */

static int cmd_ps(int argc, char **argv) {
    bool json_output = false;
    bool no_probe = false;

    for (int i = 0; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_ps_usage(stdout);
            return 0;
        } else if (strcmp(arg, "--json") == 0) {
            json_output = true;
        } else if (strcmp(arg, "--no-probe") == 0) {
            no_probe = true;
        } else {
            fprintf(stderr, "sparkles ps: unknown option '%s'\n", arg);
            fprintf(stderr, "Try 'sparkles ps --help' for usage.\n");
            return 2;
        }
    }

    SparklesSession sessions[SPARKLES_MAX_SESSIONS];
    int n = sparkles_discover_sessions(sessions, SPARKLES_MAX_SESSIONS,
                                       !no_probe, SPARKLES_PS_PROBE_TIMEOUT_MS);
    if (n < 0) {
        fprintf(stderr, "sparkles ps: discovery failed\n");
        return 1;
    }

    if (n == 0) {
        if (json_output) {
            printf("[]\n");
        } else {
            printf("No running sparkles serve sessions found.\n");
            printf("Start one with: sparkles serve --model <path>\n");
        }
        return 0;
    }

    if (json_output) {
        printf("[");
        for (int i = 0; i < n; ++i) {
            const SparklesSession *s = &sessions[i];
            if (i > 0) {
                printf(",");
            }
            printf("{\"session_id\":");
            json_write_escaped(stdout, s->session_id);
            printf(",\"pid\":%ld", (long)s->pid);
            printf(",\"host\":");
            json_write_escaped(stdout, s->host);
            printf(",\"port\":%d", s->port);
            printf(",\"model\":");
            json_write_escaped(stdout, s->model);
            printf(",\"arch\":");
            json_write_escaped(stdout, s->arch);
            printf(",\"source\":");
            json_write_escaped(stdout, source_str(s->source));
            printf(",\"alive\":%s", s->alive ? "true" : "false");
            printf(",\"reachable\":%s", s->reachable ? "true" : "false");
            printf(",\"status\":");
            json_write_escaped(stdout, s->status_str);
            printf(",\"active_slots\":%d", s->active_slots);
            printf(",\"max_batch\":%d", s->max_batch);
            printf(",\"kv_pages_used\":%d", s->kv_pages_used);
            printf(",\"kv_pages_total\":%d", s->kv_pages_total);
            printf(",\"uptime_sec\":%ld", (long)s->uptime_sec);
            printf("}");
        }
        printf("]\n");
    } else {
        /* Header */
        printf("%-24s %-8s %-18s %-26s %-8s %-12s %-6s %-9s %s\n",
               "SESSION", "PID", "ENDPOINT", "MODEL", "ARCH",
               "SLOTS", "KV%", "UPTIME", "STATUS");

        for (int i = 0; i < n; ++i) {
            const SparklesSession *s = &sessions[i];

            char endpoint[160];
            snprintf(endpoint, sizeof(endpoint), "%s:%d", s->host, s->port);

            char slots[32];
            if (s->max_batch > 0) {
                snprintf(slots, sizeof(slots), "%d/%d",
                         s->active_slots, s->max_batch);
            } else {
                snprintf(slots, sizeof(slots), "%d", s->active_slots);
            }

            char kv_pct[16];
            if (s->kv_pages_total > 0) {
                snprintf(kv_pct, sizeof(kv_pct), "%d%%",
                         (int)((100LL * s->kv_pages_used) / s->kv_pages_total));
            } else {
                snprintf(kv_pct, sizeof(kv_pct), "-");
            }

            char uptime[32];
            format_uptime(uptime, sizeof(uptime), s->uptime_sec);

            const char *status = s->status_str[0] ? s->status_str
                                : (s->reachable ? "ok"
                                   : (s->alive ? "unreachable" : "dead"));

            /* Truncate session_id for display (first 20 chars + ellipsis) */
            char sess_display[28];
            size_t sid_len = strlen(s->session_id);
            if (sid_len > 24u) {
                snprintf(sess_display, sizeof(sess_display), "%.20s...", s->session_id);
            } else {
                snprintf(sess_display, sizeof(sess_display), "%s", s->session_id);
            }

            char model_display[28];
            size_t model_len = strlen(s->model);
            if (model_len > 24u) {
                snprintf(model_display, sizeof(model_display), "%.20s...", s->model);
            } else {
                snprintf(model_display, sizeof(model_display), "%s",
                         s->model[0] ? s->model : "-");
            }

            printf("%-24s %-8ld %-18s %-26s %-8s %-12s %-6s %-9s %s\n",
                   sess_display, (long)s->pid, endpoint, model_display,
                   s->arch[0] ? s->arch : "-", slots, kv_pct, uptime, status);
        }
    }

    return 0;
}

/* ---- Subcommand: health --------------------------------------------------- */

static int cmd_health(int argc, char **argv) {
    bool json_output = false;
    const char *target = NULL;

    for (int i = 0; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_health_usage(stdout);
            return 0;
        } else if (strcmp(arg, "--json") == 0) {
            json_output = true;
        } else if (strcmp(arg, "--attach") == 0 || strcmp(arg, "-a") == 0) {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                target = argv[++i];
            }
            /* bare --attach with no target: auto-discover (target stays NULL) */
        } else if (strncmp(arg, "--attach=", 9u) == 0) {
            target = arg + 9;
        } else if (strncmp(arg, "-a=", 3u) == 0) {
            target = arg + 3;
        } else if (strcmp(arg, "--url") == 0) {
            if (i + 1 < argc) {
                target = argv[++i];
            } else {
                fprintf(stderr, "sparkles health: --url requires an argument\n");
                return 2;
            }
        } else if (strncmp(arg, "--url=", 6u) == 0) {
            target = arg + 6;
        } else if (arg[0] == '-') {
            fprintf(stderr, "sparkles health: unknown option '%s'\n", arg);
            fprintf(stderr, "Try 'sparkles health --help' for usage.\n");
            return 2;
        } else {
            /* Bare positional target */
            if (target != NULL) {
                fprintf(stderr, "sparkles health: multiple targets specified\n");
                return 2;
            }
            target = arg;
        }
    }

    /* Resolve the target into a session */
    SparklesSession sess;
    memset(&sess, 0, sizeof(sess));

    if (target != NULL) {
        char err[256];
        if (sparkles_resolve_target(target, &sess, err, sizeof(err)) != 0) {
            fprintf(stderr, "sparkles health: cannot resolve target '%s': %s\n",
                    target, err);
            return 1;
        }
    } else {
        /* Auto-discover: use the first reachable session */
        SparklesSession sessions[SPARKLES_MAX_SESSIONS];
        int n = sparkles_discover_sessions(sessions, SPARKLES_MAX_SESSIONS,
                                           true, SPARKLES_HEALTH_TIMEOUT_MS);
        if (n <= 0) {
            fprintf(stderr, "sparkles health: no running sessions found\n");
            fprintf(stderr, "Start one with: sparkles serve --model <path>\n");
            return 1;
        }
        sess = sessions[0];
    }

    /* Fetch a snapshot */
    SparklesSnapshot snap;
    if (sparkles_fetch_snapshot(sess.host, sess.port,
                                SPARKLES_HEALTH_TIMEOUT_MS, &snap) != 0) {
        if (json_output) {
            printf("{\"ok\":false,\"error\":");
            json_write_escaped(stdout, snap.err[0] ? snap.err : "fetch failed");
            printf("}\n");
        } else {
            fprintf(stderr, "sparkles health: %s:%d: %s\n",
                    sess.host, sess.port,
                    snap.err[0] ? snap.err : "fetch failed");
        }
        return 1;
    }

    if (json_output) {
        sparkles_print_snapshot_json(stdout, &snap, NULL, NULL);
        printf("\n");
        return snap.ok ? 0 : 1;
    }

    /* Human-readable compact summary */
    {
        char uptime[32];
        format_uptime(uptime, sizeof(uptime), snap.uptime_sec);

        int kv_pct = 0;
        if (snap.kv_pages_total > 0) {
            kv_pct = (int)((100LL * snap.kv_pages_used) / snap.kv_pages_total);
        }

        printf("Endpoint:   http://%s:%d\n", sess.host, sess.port);
        printf("Status:     %s\n", snap.status[0] ? snap.status : "unknown");
        printf("Model:      %s\n", snap.model[0] ? snap.model : "-");
        printf("Arch:       %s\n", snap.model_arch[0] ? snap.model_arch : "-");
        printf("Uptime:     %s\n", uptime);
        printf("Slots:      %d/%d active\n", snap.active_slots, snap.max_batch);
        printf("KV cache:   %d/%d pages (%d%%)\n",
               snap.kv_pages_used, snap.kv_pages_total, kv_pct);
        if (snap.gpu_allocated_gb > 0.0) {
            printf("GPU alloc:  %.1f GiB\n", snap.gpu_allocated_gb);
        }
        printf("Latency:    %.1f ms\n", snap.http_latency_ms);

        /* Feature badges */
        if (snap.num_badges > 0) {
            printf("Badges:     ");
            for (int i = 0; i < snap.num_badges; ++i) {
                printf("%s%s", i > 0 ? " " : "", snap.badges[i]);
            }
            printf("\n");
        }
    }

    return snap.ok ? 0 : 1;
}

/* ---- Subcommand: serve ---------------------------------------------------- */

/* Check if a path exists and is executable. */
static bool is_executable(const char *path) {
    return path && *path && access(path, X_OK) == 0;
}

/* Try to find the sparkles_server binary. Returns a pointer to a static
 * buffer containing the resolved path, or NULL if not found. */
static const char *find_server_binary(char *buf, size_t bufsz) {
    /* 1. $SPARKLES_SERVER_BIN env var */
    const char *env = getenv("SPARKLES_SERVER_BIN");
    if (is_executable(env)) {
        snprintf(buf, bufsz, "%s", env);
        return buf;
    }

    /* 2. Same directory as the sparkles binary (via /proc/self/exe) */
    {
        char exe_path[PATH_MAX];
        ssize_t len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1u);
        if (len > 0) {
            exe_path[len] = '\0';
            char *slash = strrchr(exe_path, '/');
            if (slash) {
                *slash = '\0';
                size_t dir_len = strlen(exe_path);
                const char *suffix = "/sparkles_server";
                size_t suffix_len = strlen(suffix);
                if (dir_len + suffix_len < bufsz) {
                    memcpy(buf, exe_path, dir_len);
                    memcpy(buf + dir_len, suffix, suffix_len + 1u);
                    if (is_executable(buf)) {
                        return buf;
                    }
                }
            }
        }
    }

    /* 3. ./build/sparkles_server relative to CWD */
    if (is_executable("./build/sparkles_server")) {
        snprintf(buf, bufsz, "./build/sparkles_server");
        return buf;
    }

    /* 4. Fall back to PATH lookup via execvp (caller handles) */
    return NULL;
}

static bool serve_args_request_help(int argc, char **argv) {
    for (int i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0 ||
            strcmp(argv[i], "--version") == 0) {
            return true;
        }
    }
    return false;
}

static int cmd_serve(const char *orig_argv0, int argc, char **argv) {
    char server_path[PATH_MAX];
    const char *resolved = find_server_binary(server_path, sizeof(server_path));

    /* Build the new argv: [resolved_path or "sparkles_server", args..., NULL] */
    int new_argc = argc + 1;
    char **new_argv = malloc((size_t)(new_argc + 1) * sizeof(char *));
    if (!new_argv) {
        fprintf(stderr, "sparkles serve: out of memory\n");
        return 127;
    }

    new_argv[0] = (char *)(resolved ? resolved : "sparkles_server");
    for (int i = 0; i < argc; ++i) {
        new_argv[i + 1] = argv[i];
    }
    new_argv[new_argc] = NULL;

    /* Emit OSC 7577 Program Resume report right before execv (which preserves PID)
     * when running on a TTY with OSC7577_TOKEN set and not invoking --help.
     * Keep OSC7577_TOKEN in the environment across execv because sparkles_server
     * IS the same owning PID and will clear the record on Ctrl-C (SIGINT) or
     * early startup failure, while preserving it on SIGTERM/SIGHUP/crash. */
    Osc7577Session osc;
    memset(&osc, 0, sizeof(osc));
    bool emitted_osc = false;
    if (!serve_args_request_help(argc, argv)) {
        int tty_fd = isatty(STDOUT_FILENO) ? STDOUT_FILENO
                   : (isatty(STDERR_FILENO) ? STDERR_FILENO : -1);
        osc7577_session_init(&osc, tty_fd, /*strip_env=*/false);
        if (osc.active) {
            char exe_path[PATH_MAX];
            if (osc7577_resolve_exe(orig_argv0, exe_path, sizeof(exe_path)) == OSC7577_OK &&
                argc <= OSC7577_MAX_ARGV - 2) {
                const char *resume_argv[OSC7577_MAX_ARGV];
                int resume_argc = 0;
                resume_argv[resume_argc++] = exe_path;
                resume_argv[resume_argc++] = "serve";
                for (int i = 0; i < argc && resume_argc < OSC7577_MAX_ARGV; ++i) {
                    resume_argv[resume_argc++] = argv[i];
                }
                char cwd_buf[PATH_MAX];
                const char *cwd = getcwd(cwd_buf, sizeof(cwd_buf));
                if (osc7577_session_report(&osc, resume_argv, resume_argc, cwd) == OSC7577_OK &&
                    osc.reported) {
                    emitted_osc = true;
                    setenv(OSC7577_ENV_REPORTED, "1", 1);
                }
            }
        }
    }

    if (resolved) {
        execv(resolved, new_argv);
    } else {
        execvp("sparkles_server", new_argv);
    }

    /* exec failed: clear the resume record we just emitted so a broken serve
     * command is not left behind in the terminal. */
    int saved_errno = errno;
    if (emitted_osc) {
        (void)osc7577_session_clear(&osc);
        unsetenv(OSC7577_ENV_REPORTED);
    }
    osc7577_session_destroy(&osc);
    free(new_argv);

    fprintf(stderr, "sparkles serve: failed to execute sparkles_server: %s\n",
            strerror(saved_errno));
    fprintf(stderr, "\n");
    fprintf(stderr, "To build the server, run:\n");
    fprintf(stderr, "  make server\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Or set SPARKLES_SERVER_BIN to the path of an existing\n");
    fprintf(stderr, "sparkles_server binary:\n");
    fprintf(stderr, "  export SPARKLES_SERVER_BIN=/path/to/sparkles_server\n");
    return 127;
}

/* ---- main ----------------------------------------------------------------- */

int main(int argc, char **argv) {
    if (argc < 1) {
        print_main_usage(stderr);
        return 2;
    }

    const char *basename = path_basename(argv[0]);

    /* Invoked as `sparkles-top` → imply the `top` subcommand */
    if (strcmp(basename, "sparkles-top") == 0) {
        return cmd_top(argv[0], argc - 1, argv + 1);
    }

    /* Need at least one argument (the subcommand) */
    if (argc < 2) {
        print_main_usage(stdout);
        return 0;
    }

    const char *cmd = argv[1];

    if (strcmp(cmd, "top") == 0) {
        return cmd_top(argv[0], argc - 2, argv + 2);
    } else if (strcmp(cmd, "ps") == 0 || strcmp(cmd, "ls") == 0 ||
               strcmp(cmd, "list") == 0) {
        return cmd_ps(argc - 2, argv + 2);
    } else if (strcmp(cmd, "health") == 0 || strcmp(cmd, "status") == 0) {
        return cmd_health(argc - 2, argv + 2);
    } else if (strcmp(cmd, "serve") == 0) {
        return cmd_serve(argv[0], argc - 2, argv + 2);
    } else if (strcmp(cmd, "help") == 0 || strcmp(cmd, "-h") == 0 ||
               strcmp(cmd, "--help") == 0) {
        print_main_usage(stdout);
        return 0;
    } else if (strcmp(cmd, "version") == 0 || strcmp(cmd, "-V") == 0 ||
               strcmp(cmd, "--version") == 0) {
        printf("sparkles %s\n", SPARKLES_CLI_VERSION);
        return 0;
    } else {
        fprintf(stderr, "sparkles: unknown command '%s'\n", cmd);
        fprintf(stderr, "Try 'sparkles --help' for usage.\n");
        return 2;
    }
}
