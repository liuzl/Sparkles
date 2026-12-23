#ifndef SPARKLES_CLI_H_
#define SPARKLES_CLI_H_

/*
 * sparkles_cli.h — shared data contracts and module APIs for the pure-C11
 * Sparkles monitor CLI (build/sparkles).
 *
 * Wave 1A contract header, consumed by the Wave 2 modules: http_client.c,
 * discovery.c, metrics.c, tui.c and sparkles_main.c. Zero dependencies
 * beyond the C11/POSIX standard library and json_mini.h.
 *
 * Expected compile flags:
 *   gcc -O2 -std=c11 -Wall -Wextra -Wpedantic -Wno-unused-parameter \
 *       -D_POSIX_C_SOURCE=200809L -Isrc/cli
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>      /* FILE */
#include <sys/types.h>  /* pid_t */

#include "json_mini.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Constants ---------------------------------------------------------- */

#define SPARKLES_CLI_VERSION "0.1.0"
#define SPARKLES_MAX_SESSIONS 64
#define SPARKLES_MAX_SLOTS 64
#define SPARKLES_HISTORY_LEN 256
#define SPARKLES_MAX_BADGES 16

/* ---- Enums -------------------------------------------------------------- */

typedef enum {
    SLOT_FREE = 0,
    SLOT_PREFILL = 1,
    SLOT_DECODE = 2,
    SLOT_WARM = 3
} SparklesSlotState;

typedef enum {
    SRC_REGISTRY = 0, /* discovered via the session registry directory */
    SRC_PROC = 1,     /* discovered by scanning /proc */
    SRC_EXPLICIT = 2  /* user-specified via --attach */
} SparklesSessionSource;

/* ---- Structs ------------------------------------------------------------ */

/* One discovered Sparkles server session. */
typedef struct {
    char session_id[64];
    pid_t pid;
    unsigned long long starttime; /* /proc/<pid>/stat field 22; identity check vs PID reuse */
    char host[128];
    int port;
    char model[256];
    char arch[64];
    int64_t started_at; /* unix seconds */
    SparklesSessionSource source;
    bool alive;     /* process exists */
    bool reachable; /* answered an HTTP probe */
    char status_str[32];
    int active_slots;
    int max_batch;
    int kv_pages_used;
    int kv_pages_total;
    int64_t uptime_sec;
} SparklesSession;

/* Live state of one scheduler slot (stats endpoint). */
typedef struct {
    int slot_id;
    SparklesSlotState state;
    uint64_t request_id;
    int prompt_tokens;
    int prefill_done;    /* prompt tokens prefilled so far */
    int cached_tokens;
    int generated_tokens;
    int max_tokens;
    int kv_pages;
    double elapsed_ms;
    double ttft_ms;      /* time to first token; 0.0 when not yet known */
    double decode_tok_s; /* instantaneous per-slot decode rate; 0.0 when idle */
} SparklesSlotInfo;

/* One poll sample of a session: connection meta, identity, capacity,
 * scheduler/KV/speculative counters and the per-slot live array. All fields
 * are plain values; the producer (discovery.c) memsets the struct to 0
 * before filling it, so absent JSON fields read as 0/false/"".
 */
typedef struct {
    /* Connection / meta */
    bool ok;
    int http_status;
    double http_latency_ms;
    uint64_t sample_mono_ms; /* monotonic timestamp of this sample (sparkles_mono_ms) */
    bool has_stats_endpoint;
    char err[160];

    /* Identity */
    char status[32];
    char model[256];
    char model_arch[64];
    char session_id[64];
    char host[128];
    int port;
    int pid;
    int64_t uptime_sec;

    /* Capacity / features */
    int max_batch;
    int max_ctx;
    int max_queue;
    bool paged_kv;
    bool has_vision;
    int kv_page_tokens;
    bool pcore_affinity;
    char chat_template_mode[64];
    double gpu_allocated_gb;

    /* Feature badges extracted from backend extra fields (kv_fp8, kv_nvfp4,
     * dflash2, mtp_enabled, vision_fp8, dense_mode, kv_disk_enabled, ...) */
    char badges[SPARKLES_MAX_BADGES][32];
    int num_badges;

    /* Scheduler slot counts */
    int active_slots;
    int decoding_slots;
    int prefilling_slots;
    int idle_warm_slots;
    int waiting_requests;

    /* KV & prefix cache */
    int kv_pages_total;
    int kv_pages_used;
    int prefix_checkpoints;
    int protected_prefix_checkpoints;
    uint64_t prefix_cache_hits;
    uint64_t visible_cache_hits;
    uint64_t slot_affinity_hits;
    uint64_t prefix_coalesce_hits;
    uint64_t total_cached_tokens;

    /* Disk KV */
    bool kv_disk_enabled;
    int kv_disk_entries;
    double kv_disk_used_mb;
    uint64_t kv_disk_hits;
    uint64_t kv_disk_spills;
    double kv_disk_restore_ms_last;

    /* Token & request counters */
    uint64_t total_requests;
    uint64_t requests_completed_total;
    uint64_t total_prefill_tokens;
    uint64_t total_decode_tokens;

    /* Speculative & mixed-batch counters */
    uint64_t spec_dflash2_steps;
    uint64_t spec_solo_mtp_steps;
    uint64_t spec_suffix_steps;
    uint64_t spec_batch_mtp_steps;
    uint64_t spec_batch_mtp_k1_steps;
    uint64_t spec_batch_mtp_k2_steps;
    uint64_t spec_batch_mtp_k3_steps;
    uint64_t spec_drafted_tokens;
    uint64_t spec_accepted_tokens;
    uint64_t mixed_piggyback_waves;
    uint64_t mixed_piggyback_decode_tokens;

    /* Per-slot live array; valid entries are slots[0..num_slots) */
    SparklesSlotInfo slots[SPARKLES_MAX_SLOTS];
    int num_slots;
} SparklesSnapshot;

/* Host memory + GPU sample (nvidia-smi / /proc/meminfo). */
typedef struct {
    bool mem_valid;
    double mem_total_gb;
    double mem_used_gb;
    double mem_avail_gb;

    bool gpu_valid;
    int gpu_util_pct;
    int gpu_temp_c;
    double gpu_power_w;
    int gpu_clock_mhz;
    char gpu_name[64];
} SparklesSysMetrics;

/* Fixed-capacity ring of double samples. head is the index of the newest
 * sample; count is the number of valid samples (<= SPARKLES_HISTORY_LEN). */
typedef struct {
    double vals[SPARKLES_HISTORY_LEN];
    int head;
    int count;
} SparklesRing;

/* Rate tracker: keeps the previous snapshot for counter deltas, instantaneous
 * and EMA-smoothed rates, peaks, and history rings for the TUI sparkline. */
typedef struct {
    /* Previous snapshot (for rate deltas) */
    bool has_prev;
    uint64_t prev_mono_ms;
    uint64_t prev_decode_tokens;
    uint64_t prev_prefill_tokens;
    uint64_t prev_requests;
    char prev_session_id[64];

    /* Instantaneous rates (recomputed per metrics_update) */
    double decode_tok_s;
    double prefill_tok_s;
    double req_per_min;

    /* Smoothed exponential-moving-average rates */
    double decode_tok_s_ema;
    double prefill_tok_s_ema;

    /* Peak rates since metrics_init/metrics_reset */
    double peak_decode_tok_s;
    double peak_prefill_tok_s;

    /* History rings (oldest..newest via ring_get) */
    SparklesRing hist_decode_tps;
    SparklesRing hist_prefill_tps;
    SparklesRing hist_kv_pct;
    SparklesRing hist_active_slots;
} SparklesMetricsTracker;

/* Top-level CLI configuration (parsed from argv in sparkles_main.c). */
typedef struct {
    const char *argv0;         /* original argv[0] for OSC 7577 resume resolution (optional) */
    const char *attach_target; /* NULL: auto-discover; non-NULL: explicit host:port / session id */
    bool attach_mode;          /* true when --attach was passed */
    int interval_ms;           /* refresh interval, default 250 */
    bool once;                 /* render a single frame and exit */
    bool json_mode;            /* emit one JSON document */
    bool jsonl_mode;           /* emit one JSON document per line, streaming */
    bool no_color;
    bool ascii_only;
} SparklesTopConfig;

/* ---- Time utility (metrics.c) ------------------------------------------- */

/* Monotonic clock in milliseconds (CLOCK_MONOTONIC). */
uint64_t sparkles_mono_ms(void);

/* ---- HTTP (http_client.c) ------------------------------------------------ */

typedef struct {
    int status;     /* HTTP status code; 0 on transport error */
    char *body;     /* owned buffer of body_len+1 bytes, NUL-terminated (body may contain NULs; use body_len) */
    size_t body_len;
    double latency_ms;
    char err[160];  /* human-readable error when status == 0 */
} HttpResponse;

/* Blocking GET of http://host:port/path with the given timeout.
 * Returns 0 when an HTTP response was received (any status code),
 * non-zero on transport error (out->err filled, out->status == 0). */
int http_get(const char *host, int port, const char *path, int timeout_ms, HttpResponse *out);

/* Frees out->body and zeroes the struct. NULL-safe. */
void http_response_free(HttpResponse *r);

/* ---- Discovery (discovery.c) --------------------------------------------- */

/* Writes the Sparkles session registry directory path into buf.
 * Returns 0 on success, non-zero on error. */
int sparkles_session_dir(char *buf, size_t bufsz);

/* Enumerate sessions into out[0..max_out). When probe_http is true, each
 * session is probed over HTTP with timeout_ms and alive/reachable/status
 * fields are filled. Returns the session count, or -1 on error. */
int sparkles_discover_sessions(SparklesSession *out, int max_out, bool probe_http, int timeout_ms);

/* Resolve an explicit --attach target ("host:port", "http://host:port", or a
 * session id) into out. Returns 0 on success, non-zero with err filled. */
int sparkles_resolve_target(const char *target, SparklesSession *out, char *err, size_t errsz);

/* Fetch a snapshot from http://host:port: tries the richer stats endpoint
 * first, falls back to /health. Returns 0 on success (out->ok == true),
 * non-zero on transport/parse failure (out->err filled). */
int sparkles_fetch_snapshot(const char *host, int port, int timeout_ms, SparklesSnapshot *out);

/* Parse one snapshot JSON document into out (the caller memsets out to 0
 * first). is_stats selects the richer stats-endpoint schema (per-slot array,
 * disk-KV and mixed-batch counters) versus the plain /health schema.
 * Returns 0 on success, non-zero on syntax error. */
int sparkles_parse_snapshot_json(const char *json, size_t len, bool is_stats, SparklesSnapshot *out);

/* ---- Metrics (metrics.c) -------------------------------------------------- */

void metrics_init(SparklesMetricsTracker *tr);
void metrics_reset(SparklesMetricsTracker *tr);

/* Fold a new snapshot into the tracker: updates instantaneous/EMA/peak rates
 * and pushes the history rings. Safe to call with snap->ok == false (rates
 * decay toward 0, history still advances). */
void metrics_update(SparklesMetricsTracker *tr, const SparklesSnapshot *snap);

void ring_push(SparklesRing *r, double v);

/* idx_from_oldest: 0 = oldest retained sample, r->count-1 = newest.
 * Returns 0.0 when out of range. */
double ring_get(const SparklesRing *r, int idx_from_oldest);

/* Sample host memory and GPU metrics into out. now_mono_ms is the current
 * sparkles_mono_ms(); expensive sources (nvidia-smi) are rate-limited
 * internally, so call it every frame. */
void sample_sys_metrics(SparklesSysMetrics *out, uint64_t now_mono_ms);

/* Parse one CSV line from nvidia-smi --query-gpu=... --format=csv,noheader,nounits.
 * Unavailable numeric fields ([Not Supported], [N/A], N/A) are left at -1/-1.0.
 * Returns true if at least one valid GPU field parsed. */
bool sparkles_parse_nvidia_smi_csv(const char *csv, SparklesSysMetrics *out);

/* ---- TUI & output (tui.c) ------------------------------------------------- */

/* Interactive viewport state (used by the live TUI loop and unit tests). */
typedef struct {
    int  cols;
    int  rows;
    bool color;
    bool ascii;
    bool paused;
    bool active_only;
    bool show_help;
    bool show_picker;
    int  picker_sel;
    int  scroll_row;
    int  interval_ms;
    int  current_idx;
    /* Updated during interactive frame layout/render: */
    int  last_avail_slot_rows;
    int  last_visible_slots;
} SparklesTuiView;

/* Run the interactive monitor loop until 'q'/Ctrl-C (or one frame when
 * cfg->once / cfg->json_mode / cfg->jsonl_mode). Returns the process exit
 * code. */
int sparkles_run_top(const SparklesTopConfig *cfg);

/* ANSI-aware visible column width of UTF-8 text (ignores CSI escapes). */
int sparkles_tui_visible_width(const char *s, size_t len);

/* ANSI-aware horizontal clip to at most max_cols visible columns into dst.
 * Preserves escape sequences; appends "\x1b[0m" if clipped while an SGR
 * style is active. Returns visible columns written (<= max_cols). */
int sparkles_tui_clip_ansi(const char *src, size_t src_len, int max_cols,
                           char *dst, size_t dst_cap, size_t *out_len);

/* Order snapshot slots into out_indices[0..max_out): active slots (DECODE,
 * PREFILL) first ordered by slot_id, followed by WARM then FREE ordered by
 * slot_id (omitted when active_only is true). Returns count written. */
int sparkles_tui_order_slots(const SparklesSnapshot *snap, bool active_only,
                             int *out_indices, int max_out);

/* Render one complete interactive frame (DEC-2026 sync, explicit 1-based
 * \x1b[<row>;1H row positioning for rows 1..view->rows, ANSI-aware clipping
 * to view->cols, and bottom-pinned footer at row view->rows with zero
 * trailing \r\n) to fp. Clamps view->scroll_row and updates
 * view->last_avail_slot_rows / view->last_visible_slots. */
void sparkles_render_interactive_frame(FILE *fp,
                                       const SparklesSnapshot *snap,
                                       const SparklesMetricsTracker *tr,
                                       const SparklesSysMetrics *sys,
                                       const SparklesSession *sessions,
                                       int num_sessions,
                                       SparklesTuiView *view);

/* Process terminal input bytes against view + snap. Handles single keys and
 * ANSI CSI/SS3 sequences (Up/Down/PgUp/PgDn/Home/End, Ctrl-U/Ctrl-D, a, g/G,
 * j/k, p/Space, s, Tab, +/-, r, ?, Esc, Enter, q/Ctrl-C).
 * Returns 1 if quit requested, 0 otherwise. */
int sparkles_tui_handle_input(SparklesTuiView *view,
                              const SparklesSnapshot *snap,
                              int num_sessions,
                              const char *buf, size_t len,
                              bool *out_need_refresh,
                              bool *out_need_picker_scan,
                              int *out_switch_session_idx);

/* Render one human-readable frame. cols is the terminal width (0 = unknown);
 * color/ascii select ANSI color and Unicode-vs-ASCII glyphs. sess may be NULL
 * when num_sessions == 0. */
void sparkles_render_snapshot_once(FILE *fp, const SparklesSnapshot *snap,
                                   const SparklesMetricsTracker *tr,
                                   const SparklesSysMetrics *sys,
                                   const SparklesSession *sess, int num_sessions,
                                   int cols, bool color, bool ascii);

/* Emit the snapshot + rates + sys metrics as one JSON document (uses
 * json_write_escaped for all string values). */
void sparkles_print_snapshot_json(FILE *fp, const SparklesSnapshot *snap,
                                  const SparklesMetricsTracker *tr,
                                  const SparklesSysMetrics *sys);

#ifdef __cplusplus
}
#endif

#endif /* SPARKLES_CLI_H_ */
