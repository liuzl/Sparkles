#ifndef SPARKLES_OSC7577_H_
#define SPARKLES_OSC7577_H_

/*
 * osc7577.h — Pure-C11, zero-dependency implementation of the
 * Program Resume Protocol (OSC 7577, Rev 0.6).
 *
 * Wire format:
 *   ESC ] 7577 ; <body> :mac=<64-lower-hex-sha256> ESC \
 *   mac = SHA-256(<body> ":" <OSC7577_TOKEN>)
 *
 * Report body:
 *   pid=<pid>:time=<unix_sec>:argv=<b64_0>[,<b64_1>...][:cwd=<b64_cwd>]
 * Clear body:
 *   pid=<pid>:time=<unix_sec>:clear=1
 *
 * C11 and C++17 compatible (extern "C"). Zero external dependencies beyond
 * C11 and POSIX.1-2008.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h> /* pid_t */

#ifdef __cplusplus
extern "C" {
#endif

/* Protocol constants (OSC 7577 Rev 0.6). */
#define OSC7577_ENV_TOKEN        "OSC7577_TOKEN"
#define OSC7577_ENV_REPORTED     "SPARKLES_OSC7577_REPORTED"
#define OSC7577_MAX_TOTAL_LEN    2048u
#define OSC7577_MAX_ARGV         64
#define OSC7577_SHA256_HEX_LEN   64u
#define OSC7577_MAX_TOKEN_LEN    255u

/* Error codes returned by osc7577_* functions (0 = success). */
#define OSC7577_OK               0
#define OSC7577_ERR_INVALID      (-1)
#define OSC7577_ERR_UTF8_CTRL    (-2)
#define OSC7577_ERR_BAD_PATH     (-3)
#define OSC7577_ERR_TOO_LONG     (-4)
#define OSC7577_ERR_IO           (-5)

/* Process-local OSC 7577 reporting session.
 * Never print or log sess->token. Always destroy with osc7577_session_destroy. */
typedef struct {
    char    token[OSC7577_MAX_TOKEN_LEN + 1u];
    int     fd;
    int64_t last_time;
    bool    active;
    bool    reported;
} Osc7577Session;

/* ---- Cryptographic & encoding primitives (also exposed for unit tests) ---- */

/* Compute FIPS 180-4 SHA-256 of data[0..len) as 64 lowercase hex chars + NUL. */
void osc7577_sha256_hex(const uint8_t *data, size_t len, char out_hex[65]);

/* Compute OSC 7577 MAC: SHA-256(body[0..body_len) + ":" + token[0..token_len)).
 * Writes 64 lowercase hex chars + NUL to out_hex. */
void osc7577_compute_mac(const char *body, size_t body_len,
                         const char *token, size_t token_len,
                         char out_hex[65]);

/* RFC 4648 standard base64 encode (with '=' padding).
 * Writes NUL-terminated base64 into dst[0..dst_cap). Sets *out_len if non-NULL.
 * Returns OSC7577_OK or OSC7577_ERR_TOO_LONG / OSC7577_ERR_INVALID. */
int osc7577_base64_encode(const uint8_t *src, size_t src_len,
                          char *dst, size_t dst_cap, size_t *out_len);

/* Validate that s[0..len) is valid UTF-8 and contains no forbidden control
 * characters (U+0000..U+001F, U+007F, U+0080..U+009F). */
bool osc7577_validate_text(const char *s, size_t len);

/* Resolve an executable path suitable for OSC 7577 argv[0]:
 * - If argv0 is already a clean absolute POSIX path, copies it.
 * - If argv0 is a valid bare command name (no '/', doesn't start with '-'),
 *   copies it.
 * - Otherwise (relative path like "./build/sparkles", NULL, or starts with '-'),
 *   resolves via realpath(argv0) or readlink("/proc/self/exe").
 * Returns OSC7577_OK on success, negative error code on failure. */
int osc7577_resolve_exe(const char *argv0, char *buf, size_t bufsz);

/* ---- Pure sequence formatters (no I/O, no env lookups) -------------------- */

/* Format a complete OSC 7577 report sequence into out[0..out_cap):
 *   \x1b]7577;pid=<pid>:time=<ts>:argv=<b64,...>[:cwd=<b64>]:mac=<hex>\x1b\\
 * Enforces all spec rules (valid pid/time, 1 <= argc <= 64, valid argv[0],
 * valid UTF-8 without control chars, absolute cwd if provided, total length
 * <= OSC7577_MAX_TOTAL_LEN). On error, sets out[0] = '\0' if out_cap > 0. */
int osc7577_format_report(char *out, size_t out_cap, size_t *out_len,
                          pid_t pid, int64_t timestamp,
                          const char *const *argv, int argc,
                          const char *cwd,
                          const char *token);

/* Format a complete OSC 7577 clear sequence into out[0..out_cap):
 *   \x1b]7577;pid=<pid>:time=<ts>:clear=1:mac=<hex>\x1b\\
 * On error, sets out[0] = '\0' if out_cap > 0. */
int osc7577_format_clear(char *out, size_t out_cap, size_t *out_len,
                         pid_t pid, int64_t timestamp,
                         const char *token);

/* ---- TTY-gated session lifecycle ------------------------------------------ */

/* Initialize an OSC 7577 session for tty_fd.
 * Strictly gated on: tty_fd >= 0 && isatty(tty_fd) AND OSC7577_TOKEN env var
 * present and non-empty. If either condition is false, sess->active = false
 * and subsequent report/clear calls are strict no-ops.
 * When strip_env is true and the token was captured, removes OSC7577_TOKEN
 * from the process environment so child processes do not inherit it. */
void osc7577_session_init(Osc7577Session *sess, int tty_fd, bool strip_env);

/* Emit an OSC 7577 report to sess->fd using getpid() and current Unix time
 * (monotonically clamped >= sess->last_time).
 * If formatting fails (e.g. command exceeds 2048 bytes or has control chars)
 * and a prior report was active, automatically emits a clear report per spec
 * so stale state is not resumed.
 * Returns OSC7577_OK on success or no-op, negative error code on failure. */
int osc7577_session_report(Osc7577Session *sess,
                           const char *const *argv, int argc,
                           const char *cwd);

/* Emit an OSC 7577 clear=1 sequence to sess->fd if a report is active.
 * Per spec: call on user-initiated exit (e.g. 'q', Ctrl-C / SIGINT), and
 * MUST NOT call on SIGHUP, SIGTERM, or terminal loss.
 * Returns OSC7577_OK on success or no-op, negative error code on I/O error. */
int osc7577_session_clear(Osc7577Session *sess);

/* Securely wipe the in-memory token and deactivate the session. */
void osc7577_session_destroy(Osc7577Session *sess);

#ifdef __cplusplus
}
#endif

#endif /* SPARKLES_OSC7577_H_ */
