/*
 * metrics.c — rate tracker, history ring buffers, monotonic time utility,
 * and host/GPU system sampler for the Sparkles monitor CLI.
 * See sparkles_cli.h for the contract.
 */

#include "sparkles_cli.h"

#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include <sys/wait.h>

/* ---- Time utility ------------------------------------------------------- */

uint64_t sparkles_mono_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

/* ---- Ring buffer -------------------------------------------------------- */

void ring_push(SparklesRing *r, double v) {
    int next;
    if (r->count == 0) {
        next = 0;
    } else {
        next = (r->head + 1) % SPARKLES_HISTORY_LEN;
    }
    r->vals[next] = v;
    r->head = next;
    if (r->count < SPARKLES_HISTORY_LEN) {
        r->count++;
    }
}

double ring_get(const SparklesRing *r, int idx_from_oldest) {
    int oldest_idx;
    int actual_idx;
    if (idx_from_oldest < 0 || idx_from_oldest >= r->count) {
        return 0.0;
    }
    oldest_idx = (r->head - r->count + 1 + SPARKLES_HISTORY_LEN) % SPARKLES_HISTORY_LEN;
    actual_idx = (oldest_idx + idx_from_oldest) % SPARKLES_HISTORY_LEN;
    return r->vals[actual_idx];
}

/* ---- Metrics tracker ---------------------------------------------------- */

void metrics_init(SparklesMetricsTracker *tr) {
    memset(tr, 0, sizeof(*tr));
}

void metrics_reset(SparklesMetricsTracker *tr) {
    memset(tr, 0, sizeof(*tr));
}

void metrics_update(SparklesMetricsTracker *tr, const SparklesSnapshot *snap) {
    double kv_pct = 0.0;
    double active_slots = 0.0;
    bool reset_baseline = false;

    if (!snap || !snap->ok) {
        /* Disconnected / invalid sample: decay rates toward 0 and push
         * gaps into the history rings so the sparkline shows the dropout. */
        tr->decode_tok_s = 0.0;
        tr->prefill_tok_s = 0.0;
        tr->req_per_min = 0.0;
        tr->decode_tok_s_ema *= 0.5;
        tr->prefill_tok_s_ema *= 0.5;

        ring_push(&tr->hist_decode_tps, 0.0);
        ring_push(&tr->hist_prefill_tps, 0.0);
        if (tr->hist_kv_pct.count > 0) {
            ring_push(&tr->hist_kv_pct,
                      ring_get(&tr->hist_kv_pct, tr->hist_kv_pct.count - 1));
        } else {
            ring_push(&tr->hist_kv_pct, 0.0);
        }
        ring_push(&tr->hist_active_slots, 0.0);
        return;
    }

    /* snap->ok == true */
    if (snap->kv_pages_total > 0) {
        kv_pct = 100.0 * (double)snap->kv_pages_used / (double)snap->kv_pages_total;
    }
    active_slots = (double)snap->active_slots;

    /* Detect session switch or server restart: session id changed (when both
     * non-empty), any counter went backwards, or the monotonic timestamp
     * did not advance. */
    if (tr->has_prev) {
        if (tr->prev_session_id[0] != '\0' && snap->session_id[0] != '\0' &&
            strcmp(tr->prev_session_id, snap->session_id) != 0) {
            reset_baseline = true;
        }
        if (snap->total_decode_tokens < tr->prev_decode_tokens) {
            reset_baseline = true;
        }
        if (snap->total_prefill_tokens < tr->prev_prefill_tokens) {
            reset_baseline = true;
        }
        if (snap->sample_mono_ms <= tr->prev_mono_ms) {
            reset_baseline = true;
        }
    }

    if (reset_baseline) {
        /* Server restarted or session switched: drop the baseline and clear
         * stale EMA/peak stats without recording a bogus negative/huge spike. */
        tr->decode_tok_s = 0.0;
        tr->prefill_tok_s = 0.0;
        tr->req_per_min = 0.0;
        tr->decode_tok_s_ema = 0.0;
        tr->prefill_tok_s_ema = 0.0;
        tr->peak_decode_tok_s = 0.0;
        tr->peak_prefill_tok_s = 0.0;
    } else if (tr->has_prev) {
        double dt_sec = (double)(snap->sample_mono_ms - tr->prev_mono_ms) / 1000.0;
        if (dt_sec >= 0.01) {
            double inst_decode =
                (double)(snap->total_decode_tokens - tr->prev_decode_tokens) / dt_sec;
            double inst_prefill =
                (double)(snap->total_prefill_tokens - tr->prev_prefill_tokens) / dt_sec;
            double inst_req =
                (double)(snap->total_requests >= tr->prev_requests
                             ? snap->total_requests - tr->prev_requests
                             : 0) *
                60.0 / dt_sec;

            /* Smart fallback for older servers that report total_decode_tokens
             * == 0 but expose per-slot decode rates. */
            if (snap->total_decode_tokens == 0) {
                double slot_sum = 0.0;
                int i;
                for (i = 0; i < snap->num_slots && i < SPARKLES_MAX_SLOTS; i++) {
                    if (snap->slots[i].decode_tok_s > 0.0) {
                        slot_sum += snap->slots[i].decode_tok_s;
                    }
                }
                if (slot_sum > 0.0) {
                    inst_decode = slot_sum;
                }
            }

            tr->decode_tok_s = inst_decode;
            tr->prefill_tok_s = inst_prefill;
            tr->req_per_min = inst_req;

            /* EMA smoothing (alpha = 0.35). Seed on the first rate sample
             * (EMA still at its zero-initialised value). */
            if (tr->decode_tok_s_ema == 0.0) {
                tr->decode_tok_s_ema = inst_decode;
            } else {
                tr->decode_tok_s_ema = 0.35 * inst_decode + 0.65 * tr->decode_tok_s_ema;
            }
            if (tr->prefill_tok_s_ema == 0.0) {
                tr->prefill_tok_s_ema = inst_prefill;
            } else {
                tr->prefill_tok_s_ema = 0.35 * inst_prefill + 0.65 * tr->prefill_tok_s_ema;
            }

            /* Peak tracking */
            if (inst_decode > tr->peak_decode_tok_s) {
                tr->peak_decode_tok_s = inst_decode;
            }
            if (inst_prefill > tr->peak_prefill_tok_s) {
                tr->peak_prefill_tok_s = inst_prefill;
            }
        }
    }

    /* Advance the baseline */
    tr->prev_mono_ms = snap->sample_mono_ms;
    tr->prev_decode_tokens = snap->total_decode_tokens;
    tr->prev_prefill_tokens = snap->total_prefill_tokens;
    tr->prev_requests = snap->total_requests;
    snprintf(tr->prev_session_id, sizeof(tr->prev_session_id), "%s", snap->session_id);
    tr->has_prev = true;

    /* Push history rings */
    ring_push(&tr->hist_decode_tps, tr->decode_tok_s);
    ring_push(&tr->hist_prefill_tps, tr->prefill_tok_s);
    ring_push(&tr->hist_kv_pct, kv_pct);
    ring_push(&tr->hist_active_slots, active_slots);
}

/* ---- System metrics ----------------------------------------------------- */

/* Read /proc/meminfo into out. Always called (fast, <0.1ms). */
static void read_meminfo(SparklesSysMetrics *out) {
    FILE *fp;
    char line[256];
    unsigned long long mem_total_kb = 0;
    unsigned long long mem_avail_kb = 0;
    unsigned long long mem_free_kb = 0;
    unsigned long long buffers_kb = 0;
    unsigned long long cached_kb = 0;
    bool has_mem_available = false;

    out->mem_valid = false;
    out->mem_total_gb = 0.0;
    out->mem_used_gb = 0.0;
    out->mem_avail_gb = 0.0;

    fp = fopen("/proc/meminfo", "r");
    if (!fp) {
        return;
    }

    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "MemTotal:", 9) == 0) {
            (void)sscanf(line + 9, "%llu", &mem_total_kb);
        } else if (strncmp(line, "MemAvailable:", 13) == 0) {
            (void)sscanf(line + 13, "%llu", &mem_avail_kb);
            has_mem_available = true;
        } else if (strncmp(line, "MemFree:", 8) == 0) {
            (void)sscanf(line + 8, "%llu", &mem_free_kb);
        } else if (strncmp(line, "Buffers:", 8) == 0) {
            (void)sscanf(line + 8, "%llu", &buffers_kb);
        } else if (strncmp(line, "Cached:", 7) == 0) {
            (void)sscanf(line + 7, "%llu", &cached_kb);
        }
    }
    fclose(fp);

    if (mem_total_kb == 0) {
        return;
    }

    if (!has_mem_available) {
        mem_avail_kb = mem_free_kb + buffers_kb + cached_kb;
    }

    out->mem_valid = true;
    out->mem_total_gb = (double)mem_total_kb / (1024.0 * 1024.0);
    out->mem_avail_gb = (double)mem_avail_kb / (1024.0 * 1024.0);
    out->mem_used_gb = out->mem_total_gb - out->mem_avail_gb;
}

/* Trim leading/trail whitespace in-place; returns pointer into s. */
static char *trim(char *s) {
    char *end;
    while (*s == ' ' || *s == '\t') {
        s++;
    }
    end = s + strlen(s);
    while (end > s && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' ||
                       end[-1] == '\n')) {
        *--end = '\0';
    }
    return s;
}

/* Return true when an nvidia-smi CSV field is empty or a known unavailable
 * sentinel ([Not Supported], [N/A], N/A, Not Supported). */
static bool is_nvidia_smi_unavailable(const char *s) {
    if (!s || !*s) {
        return true;
    }
    return strcasecmp(s, "[Not Supported]") == 0 ||
           strcasecmp(s, "Not Supported") == 0 ||
           strcasecmp(s, "[N/A]") == 0 ||
           strcasecmp(s, "N/A") == 0;
}

/* Parse a non-negative integer field strictly (no partial/garbage parses). */
static bool parse_nonneg_int_field(const char *s, int *out_val) {
    if (is_nvidia_smi_unavailable(s)) {
        return false;
    }
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < 0 || v > 100000000L) {
        return false;
    }
    *out_val = (int)v;
    return true;
}

/* Parse a non-negative floating-point field strictly. */
static bool parse_nonneg_double_field(const char *s, double *out_val) {
    if (is_nvidia_smi_unavailable(s)) {
        return false;
    }
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v) || v < 0.0) {
        return false;
    }
    *out_val = v;
    return true;
}

/* Parse one CSV line from nvidia-smi --query-gpu=... --format=csv,noheader,nounits.
 * Fields: name, utilization.gpu, temperature.gpu, power.draw, clocks.current.graphics
 * Each field is parsed independently; [Not Supported], [N/A], and N/A are
 * treated as unavailable (-1 / -1.0) instead of reporting bogus zeros.
 * Returns true when at least the name or one numeric field parsed. */
static bool parse_nvidia_smi_csv(char *buf, SparklesSysMetrics *out) {
    char *fields[8];
    int num_fields = 0;
    char *p = buf;
    char *start = buf;
    bool got_any = false;
    char name[64];
    int util = -1;
    int temp = -1;
    double power = -1.0;
    int clock_mhz = -1;

    name[0] = '\0';

    /* Split first CSV line on commas; stop at first newline so multi-GPU
     * output does not bleed into fields of GPU 0. */
    while (*p && num_fields < 8) {
        if (*p == '\n' || *p == '\r') {
            *p = '\0';
            fields[num_fields++] = start;
            start = p;
            break;
        }
        if (*p == ',') {
            *p = '\0';
            fields[num_fields++] = start;
            start = p + 1;
        }
        p++;
    }
    if (start < p && num_fields < 8) {
        fields[num_fields++] = start;
    }

    if (num_fields > 0) {
        char *s = trim(fields[0]);
        if (!is_nvidia_smi_unavailable(s)) {
            snprintf(name, sizeof(name), "%s", s);
            got_any = true;
        }
    }
    if (num_fields > 1) {
        char *s = trim(fields[1]);
        if (parse_nonneg_int_field(s, &util)) {
            got_any = true;
        }
    }
    if (num_fields > 2) {
        char *s = trim(fields[2]);
        if (parse_nonneg_int_field(s, &temp)) {
            got_any = true;
        }
    }
    if (num_fields > 3) {
        char *s = trim(fields[3]);
        if (parse_nonneg_double_field(s, &power)) {
            got_any = true;
        }
    }
    if (num_fields > 4) {
        char *s = trim(fields[4]);
        if (parse_nonneg_int_field(s, &clock_mhz)) {
            got_any = true;
        }
    }

    out->gpu_valid = false;
    out->gpu_name[0] = '\0';
    out->gpu_util_pct = -1;
    out->gpu_temp_c = -1;
    out->gpu_power_w = -1.0;
    out->gpu_clock_mhz = -1;

    if (!got_any) {
        return false;
    }

    out->gpu_valid = true;
    if (name[0]) {
        snprintf(out->gpu_name, sizeof(out->gpu_name), "%s", name);
    }
    out->gpu_util_pct = util;
    out->gpu_temp_c = temp;
    out->gpu_power_w = power;
    out->gpu_clock_mhz = clock_mhz;
    return true;
}

bool sparkles_parse_nvidia_smi_csv(const char *csv, SparklesSysMetrics *out) {
    if (!csv || !out) {
        return false;
    }
    char copy[512];
    snprintf(copy, sizeof(copy), "%.*s", (int)sizeof(copy) - 1, csv);
    return parse_nvidia_smi_csv(copy, out);
}

/* Fork + exec nvidia-smi with a strict 300ms poll() timeout (EINTR-safe).
 * Returns true when usable GPU data was parsed into out. */
static bool sample_nvidia_smi(SparklesSysMetrics *out) {
    int pipefd[2];
    pid_t pid;
    char buf[512];
    size_t total_read = 0;
    int status;
    struct pollfd pfd;
    int poll_result = 0;
    uint64_t deadline_ms;

    out->gpu_valid = false;
    out->gpu_util_pct = -1;
    out->gpu_temp_c = -1;
    out->gpu_power_w = -1.0;
    out->gpu_clock_mhz = -1;
    out->gpu_name[0] = '\0';

    if (pipe(pipefd) != 0) {
        return false;
    }

    pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return false;
    }

    if (pid == 0) {
        /* Child: wire stdout to the pipe, stderr to /dev/null, then exec. */
        int devnull;
        close(pipefd[0]);
        if (dup2(pipefd[1], STDOUT_FILENO) < 0) {
            _exit(127);
        }
        close(pipefd[1]);
        devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        unsetenv("OSC7577_TOKEN");
        execlp("nvidia-smi", "nvidia-smi",
               "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw,clocks.current.graphics",
               "--format=csv,noheader,nounits",
               (char *)NULL);
        _exit(127);
    }

    /* Parent: close the write end, poll the read end with a 300ms deadline. */
    close(pipefd[1]);

    deadline_ms = sparkles_mono_ms() + 300u;
    pfd.fd = pipefd[0];
    pfd.events = POLLIN;
    pfd.revents = 0;

    for (;;) {
        uint64_t now = sparkles_mono_ms();
        if (now >= deadline_ms) {
            poll_result = 0;
            break;
        }
        pfd.revents = 0;
        poll_result = poll(&pfd, 1, (int)(deadline_ms - now));
        if (poll_result < 0 && errno == EINTR) {
            continue;
        }
        break;
    }

    if (poll_result > 0 && (pfd.revents & (POLLIN | POLLHUP))) {
        /* Drain whatever the child wrote; brief re-poll to catch stragglers. */
        for (;;) {
            ssize_t n;
            uint64_t straggler_deadline;
            int pr = 0;
            if (total_read >= sizeof(buf) - 1) {
                break;
            }
            n = read(pipefd[0], buf + total_read, sizeof(buf) - 1 - total_read);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                break;
            }
            if (n == 0) {
                break;
            }
            total_read += (size_t)n;
            straggler_deadline = sparkles_mono_ms() + 50u;
            for (;;) {
                uint64_t now = sparkles_mono_ms();
                if (now >= straggler_deadline) {
                    pr = 0;
                    break;
                }
                pfd.revents = 0;
                pr = poll(&pfd, 1, (int)(straggler_deadline - now));
                if (pr < 0 && errno == EINTR) {
                    continue;
                }
                break;
            }
            if (pr <= 0 || !(pfd.revents & (POLLIN | POLLHUP))) {
                break;
            }
        }
    }

    close(pipefd[0]);

    /* Reap the child unconditionally so we never leave a zombie.
     * If it already exited, kill() is a no-op (ESRCH). */
    kill(pid, SIGKILL);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }

    if (total_read == 0) {
        return false;
    }

    buf[total_read] = '\0';
    return parse_nvidia_smi_csv(buf, out);
}

void sample_sys_metrics(SparklesSysMetrics *out, uint64_t now_mono_ms) {
    /* Rate-limit bookkeeping for the expensive nvidia-smi probe. */
    static uint64_t last_gpu_attempt_ms = 0;
    static uint64_t gpu_fail_cooldown_until_ms = 0;
    static bool has_cached_gpu = false;
    static bool cached_gpu_valid = false;
    static int cached_gpu_util_pct = -1;
    static int cached_gpu_temp_c = -1;
    static double cached_gpu_power_w = -1.0;
    static int cached_gpu_clock_mhz = -1;
    static char cached_gpu_name[64] = {0};

    /* Host memory is cheap: read it every call. */
    read_meminfo(out);

    /* GPU sampling is rate-limited to one attempt per 1500ms. */
    if (now_mono_ms < gpu_fail_cooldown_until_ms) {
        /* Inside the 10s failure cooldown: report cached (invalid) state. */
        out->gpu_valid = false;
        out->gpu_util_pct = -1;
        out->gpu_temp_c = -1;
        out->gpu_power_w = -1.0;
        out->gpu_clock_mhz = -1;
        out->gpu_name[0] = '\0';
        return;
    }

    if (has_cached_gpu && (now_mono_ms - last_gpu_attempt_ms) < 1500u) {
        /* Too soon: serve from cache. */
        out->gpu_valid = cached_gpu_valid;
        out->gpu_util_pct = cached_gpu_util_pct;
        out->gpu_temp_c = cached_gpu_temp_c;
        out->gpu_power_w = cached_gpu_power_w;
        out->gpu_clock_mhz = cached_gpu_clock_mhz;
        memcpy(out->gpu_name, cached_gpu_name, sizeof(out->gpu_name));
        return;
    }

    /* Time for a fresh sample. */
    last_gpu_attempt_ms = now_mono_ms;
    has_cached_gpu = true;

    if (sample_nvidia_smi(out)) {
        cached_gpu_valid = true;
        cached_gpu_util_pct = out->gpu_util_pct;
        cached_gpu_temp_c = out->gpu_temp_c;
        cached_gpu_power_w = out->gpu_power_w;
        cached_gpu_clock_mhz = out->gpu_clock_mhz;
        memcpy(cached_gpu_name, out->gpu_name, sizeof(cached_gpu_name));
        gpu_fail_cooldown_until_ms = 0;
    } else {
        cached_gpu_valid = false;
        out->gpu_valid = false;
        /* Cache the failure for 10s so CPU-only machines don't fork-bomb. */
        gpu_fail_cooldown_until_ms = now_mono_ms + 10000u;
    }
}
