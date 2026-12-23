/*
 * test_sparkles_cli.c — comprehensive unit tests for the pure-C11 Sparkles
 * monitor CLI modules (json_mini, http_client, discovery, metrics, tui).
 *
 * Zero dependencies beyond C11/POSIX + pthreads. Links against all
 * src/cli/ modules except sparkles_main.c (which owns main()).
 *
 * Build:
 *   gcc -O2 -std=c11 -Wall -Wextra -Wpedantic -Wno-unused-parameter \
 *       -D_POSIX_C_SOURCE=200809L -Isrc/cli \
 *       tests/test_sparkles_cli.c src/cli/json_mini.c src/cli/http_client.c \
 *       src/cli/discovery.c src/cli/metrics.c src/cli/tui.c \
 *       -o build/test_sparkles_cli -lpthread -lm
 *
 * Sanitizer build:
 *   gcc -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
 *       -std=c11 -Wall -Wextra -Wno-unused-parameter \
 *       -D_POSIX_C_SOURCE=200809L -Isrc/cli \
 *       tests/test_sparkles_cli.c src/cli/json_mini.c src/cli/http_client.c \
 *       src/cli/discovery.c src/cli/metrics.c src/cli/tui.c \
 *       -o build/test_sparkles_cli_asan -lpthread -lm
 */

#include "sparkles_cli.h"
#include "json_mini.h"
#include "osc7577.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* ========================================================================== */
/* Tiny test framework                                                        */
/* ========================================================================== */

static int g_checks_run = 0;
static int g_checks_failed = 0;
static const char *g_current_suite = "";

#define CHECK(cond)                                                        \
    do {                                                                   \
        g_checks_run++;                                                    \
        if (!(cond)) {                                                     \
            g_checks_failed++;                                             \
            fprintf(stderr, "FAIL [%s] %s:%d: %s\n",                       \
                    g_current_suite, __FILE__, __LINE__, #cond);           \
        }                                                                  \
    } while (0)

#define CHECK_MSG(cond, ...)                                               \
    do {                                                                   \
        g_checks_run++;                                                    \
        if (!(cond)) {                                                     \
            g_checks_failed++;                                             \
            fprintf(stderr, "FAIL [%s] %s:%d: ",                           \
                    g_current_suite, __FILE__, __LINE__);                  \
            fprintf(stderr, __VA_ARGS__);                                  \
            fprintf(stderr, "\n");                                         \
        }                                                                  \
    } while (0)

#define RUN_SUITE(fn)                                                      \
    do {                                                                   \
        g_current_suite = #fn;                                             \
        printf("--- %s ---\n", #fn);                                       \
        fn();                                                              \
    } while (0)

static bool nearly_eq(double a, double b, double eps) {
    return fabs(a - b) <= eps;
}

/* ========================================================================== */
/* json_mini tests                                                            */
/* ========================================================================== */

static void test_json_basic_types(void) {
    const char *doc = "{\"s\":\"hello\",\"i\":42,\"neg\":-17,\"f\":3.5,"
                      "\"e\":1e3,\"t\":true,\"f2\":false,\"n\":null}";
    JsonVal *root = json_parse(doc, strlen(doc));
    CHECK(root != NULL);
    CHECK(root && root->type == JTYPE_OBJECT);
    CHECK(json_get_str(root, "s", "") != NULL &&
          strcmp(json_get_str(root, "s", ""), "hello") == 0);
    CHECK(json_get_i64(root, "i", 0) == 42);
    CHECK(json_get_i64(root, "neg", 0) == -17);
    CHECK(nearly_eq(json_get_f64(root, "f", 0.0), 3.5, 1e-9));
    CHECK(nearly_eq(json_get_f64(root, "e", 0.0), 1000.0, 1e-9));
    CHECK(json_get_bool(root, "t", false) == true);
    CHECK(json_get_bool(root, "f2", true) == false);
    const JsonVal *nv = json_obj_get(root, "n");
    CHECK(nv != NULL && nv->type == JTYPE_NULL);
    CHECK(json_get_i64(root, "missing", 999) == 999);
    CHECK(strcmp(json_get_str(root, "missing", "def"), "def") == 0);
    CHECK(json_get_bool(root, "missing", true) == true);
    json_free(root);

    const char *arr_doc = "[1,2,3,\"four\",true,null,[5],{\"k\":6}]";
    JsonVal *arr = json_parse(arr_doc, strlen(arr_doc));
    CHECK(arr != NULL && arr->type == JTYPE_ARRAY);
    CHECK(json_arr_len(arr) == 8);
    CHECK(json_as_i64(json_arr_get(arr, 0), 0) == 1);
    CHECK(json_as_i64(json_arr_get(arr, 2), 0) == 3);
    const JsonVal *s4 = json_arr_get(arr, 3);
    CHECK(s4 && s4->type == JTYPE_STRING && strcmp(s4->sval, "four") == 0);
    const JsonVal *b5 = json_arr_get(arr, 4);
    CHECK(b5 && b5->type == JTYPE_BOOL && b5->bval == true);
    const JsonVal *n6 = json_arr_get(arr, 5);
    CHECK(n6 && n6->type == JTYPE_NULL);
    const JsonVal *inner_arr = json_arr_get(arr, 6);
    CHECK(inner_arr && inner_arr->type == JTYPE_ARRAY &&
          json_arr_len(inner_arr) == 1);
    const JsonVal *inner_obj = json_arr_get(arr, 7);
    CHECK(inner_obj && inner_obj->type == JTYPE_OBJECT &&
          json_get_i64(inner_obj, "k", 0) == 6);
    CHECK(json_arr_get(arr, 100) == NULL);
    CHECK(json_arr_len(NULL) == 0);
    json_free(arr);

    JsonVal *eo = json_parse("{}", 2);
    CHECK(eo != NULL && eo->type == JTYPE_OBJECT && eo->len == 0);
    json_free(eo);
    JsonVal *ea = json_parse("[]", 2);
    CHECK(ea != NULL && ea->type == JTYPE_ARRAY && ea->len == 0);
    json_free(ea);

    JsonVal *ws = json_parse("  \t\r\n { \"a\" : 1 } \n",
                              strlen("  \t\r\n { \"a\" : 1 } \n"));
    CHECK(ws != NULL && json_get_i64(ws, "a", 0) == 1);
    json_free(ws);

    JsonVal *rs = json_parse("\"top-level string\"", 18);
    CHECK(rs != NULL && rs->type == JTYPE_STRING);
    json_free(rs);
    JsonVal *rn = json_parse("123", 3);
    CHECK(rn != NULL && rn->type == JTYPE_NUMBER && rn->ival == 123);
    json_free(rn);
    JsonVal *rt = json_parse("true", 4);
    CHECK(rt != NULL && rt->type == JTYPE_BOOL && rt->bval == true);
    json_free(rt);
    JsonVal *rnull = json_parse("null", 4);
    CHECK(rnull != NULL && rnull->type == JTYPE_NULL);
    json_free(rnull);
}

static void test_json_string_escapes(void) {
    const char *doc = "{\"s\":\"a\\\"b\\\\c\\/d\\be\\ff\\ng\\rh\\ti\"}";
    JsonVal *root = json_parse(doc, strlen(doc));
    CHECK(root != NULL);
    const char *s = json_get_str(root, "s", "");
    CHECK(strcmp(s, "a\"b\\c/d\be\ff\ng\rh\ti") == 0);
    json_free(root);

    JsonVal *u1 = json_parse("\"\\u0041\"", 8);
    CHECK(u1 != NULL && u1->type == JTYPE_STRING &&
          strcmp(u1->sval, "A") == 0);
    json_free(u1);

    JsonVal *u2 = json_parse("\"\\u00e9\"", 8);
    CHECK(u2 != NULL && u2->type == JTYPE_STRING);
    CHECK(u2 && (unsigned char)u2->sval[0] == 0xC3 &&
          (unsigned char)u2->sval[1] == 0xA9 && u2->sval[2] == '\0');
    json_free(u2);

    JsonVal *u3 = json_parse("\"\\u20ac\"", 8);
    CHECK(u3 != NULL && u3->type == JTYPE_STRING);
    CHECK(u3 && (unsigned char)u3->sval[0] == 0xE2 &&
          (unsigned char)u3->sval[1] == 0x82 &&
          (unsigned char)u3->sval[2] == 0xAC && u3->sval[3] == '\0');
    json_free(u3);

    /* Surrogate pair: U+1F600 = F0 9F 98 80 */
    JsonVal *u4 = json_parse("\"\\ud83d\\ude00\"", 14);
    CHECK(u4 != NULL && u4->type == JTYPE_STRING);
    CHECK(u4 && (unsigned char)u4->sval[0] == 0xF0 &&
          (unsigned char)u4->sval[1] == 0x9F &&
          (unsigned char)u4->sval[2] == 0x98 &&
          (unsigned char)u4->sval[3] == 0x80 && u4->sval[4] == '\0');
    json_free(u4);

    /* Raw UTF-8 bytes pass through unchanged */
    JsonVal *u5 = json_parse("\"\xc3\xa9\"", 4);
    CHECK(u5 != NULL && u5->type == JTYPE_STRING &&
          (unsigned char)u5->sval[0] == 0xC3 &&
          (unsigned char)u5->sval[1] == 0xA9);
    json_free(u5);
}

static void test_json_numbers(void) {
    JsonVal *n1 = json_parse("9223372036854775807", 19);
    CHECK(n1 != NULL && n1->ival == INT64_MAX);
    json_free(n1);
    JsonVal *n2 = json_parse("-9223372036854775808", 20);
    CHECK(n2 != NULL && n2->ival == INT64_MIN);
    json_free(n2);

    JsonVal *n3 = json_parse("99999999999999999999", 20);
    CHECK(n3 != NULL && n3->ival == INT64_MAX);
    json_free(n3);

    JsonVal *n4 = json_parse("3.7", 3);
    CHECK(n4 != NULL && n4->ival == 3 && nearly_eq(n4->nval, 3.7, 1e-9));
    json_free(n4);
    JsonVal *n5 = json_parse("-3.7", 4);
    CHECK(n5 != NULL && n5->ival == -3 && nearly_eq(n5->nval, -3.7, 1e-9));
    json_free(n5);

    JsonVal *n6 = json_parse("1.5e2", 5);
    CHECK(n6 != NULL && nearly_eq(n6->nval, 150.0, 1e-9) && n6->ival == 150);
    json_free(n6);
    JsonVal *n7 = json_parse("2E-1", 4);
    CHECK(n7 != NULL && nearly_eq(n7->nval, 0.2, 1e-9));
    json_free(n7);

    JsonVal *n8 = json_parse("0", 1);
    CHECK(n8 != NULL && n8->ival == 0 && n8->nval == 0.0);
    json_free(n8);
    JsonVal *n9 = json_parse("-0", 2);
    CHECK(n9 != NULL && n9->ival == 0);
    json_free(n9);
}

static void test_json_depth_limit(void) {
    char buf[4096];
    int pos = 0;

    /* Depth 10: should parse fine */
    for (int i = 0; i < 10; i++) buf[pos++] = '[';
    buf[pos++] = '1';
    for (int i = 0; i < 10; i++) buf[pos++] = ']';
    JsonVal *d10 = json_parse(buf, (size_t)pos);
    CHECK(d10 != NULL);
    json_free(d10);

    /* Depth 64: boundary — accepted */
    pos = 0;
    for (int i = 0; i < 64; i++) buf[pos++] = '[';
    buf[pos++] = '1';
    for (int i = 0; i < 64; i++) buf[pos++] = ']';
    JsonVal *d64 = json_parse(buf, (size_t)pos);
    CHECK(d64 != NULL);
    json_free(d64);

    /* Depth 200: way over the limit — must be rejected without crashing */
    pos = 0;
    for (int i = 0; i < 200; i++) buf[pos++] = '[';
    buf[pos++] = '1';
    for (int i = 0; i < 200; i++) buf[pos++] = ']';
    JsonVal *d200 = json_parse(buf, (size_t)pos);
    CHECK(d200 == NULL);
    json_free(d200);

    /* Deeply nested objects too */
    pos = 0;
    for (int i = 0; i < 100; i++) {
        buf[pos++] = '{'; buf[pos++] = '"'; buf[pos++] = 'a';
        buf[pos++] = '"'; buf[pos++] = ':';
    }
    buf[pos++] = '1';
    for (int i = 0; i < 100; i++) buf[pos++] = '}';
    JsonVal *dobj = json_parse(buf, (size_t)pos);
    CHECK(dobj == NULL);
    json_free(dobj);
}

static void test_json_malformed(void) {
    const char *bad_docs[] = {
        "", "   ", "{", "}", "[", "]",
        "{\"a\":1", "{\"a\":1,}", "[1,2,]",
        "{\"a\" 1}", "{\"a\":}", "{a:1}", "{'a':1}",
        "01", "-01", "1.", ".5", "1e", "1e+", "+1",
        "1 2", "{} {}", "{}x", "true false",
        "nul", "nully", "True", "FALSE",
        "\"unterminated", "\"bad\\xescape\"", "\"bad\\u12\"",
        "\"bad\\uZZZZ\"", "\"\\ud83d\"", "\"\\ude00\"",
        "\"\\ud83d\\u0041\"", "\"\\u0000\"",
        "\"tab\there\"", "\"nl\nhere\"",
        "1e999", "-1e999",
        "[1,2", "{\"a\":1,\"b\"}", "[,1]", "{,}", "[[]",
        NULL,
    };

    for (int i = 0; bad_docs[i] != NULL; i++) {
        JsonVal *v = json_parse(bad_docs[i], strlen(bad_docs[i]));
        CHECK_MSG(v == NULL, "malformed doc #%d should be rejected: '%s'",
                  i, bad_docs[i]);
        json_free(v);
    }

    CHECK(json_parse(NULL, 10) == NULL);
}

static void test_json_write_escaped_roundtrip(void) {
    const char *originals[] = {
        "plain",
        "with \"quotes\"",
        "with \\backslash\\",
        "with\ttab\nnewline\rcr\bback\fform",
        "ctrl\x01\x02\x1f chars",
        "utf8 \xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80",
        "mixed \"quote\" and \\ and \n and \xc3\xa9",
        "",
        NULL,
    };

    for (int i = 0; originals[i] != NULL; i++) {
        FILE *fp = tmpfile();
        CHECK(fp != NULL);
        if (!fp) continue;

        json_write_escaped(fp, originals[i]);
        fflush(fp);
        long sz = ftell(fp);
        rewind(fp);

        char *buf = (char *)malloc((size_t)sz + 1);
        CHECK(buf != NULL);
        if (!buf) { fclose(fp); continue; }
        size_t nread = fread(buf, 1, (size_t)sz, fp);
        buf[nread] = '\0';
        fclose(fp);

        JsonVal *v = json_parse(buf, nread);
        CHECK_MSG(v != NULL, "roundtrip #%d: written output should parse: '%s'",
                  i, buf);
        if (v) {
            CHECK(v->type == JTYPE_STRING);
            CHECK_MSG(strcmp(v->sval, originals[i]) == 0,
                      "roundtrip #%d: '%s' != '%s'", i, v->sval, originals[i]);
            json_free(v);
        }
        free(buf);
    }

    /* Verify specific escape forms in output */
    FILE *fp = tmpfile();
    CHECK(fp != NULL);
    if (fp) {
        json_write_escaped(fp, "a\"b\\c\nd\x01");
        fflush(fp);
        rewind(fp);
        char buf[128];
        size_t nread = fread(buf, 1, sizeof(buf) - 1, fp);
        buf[nread] = '\0';
        fclose(fp);
        CHECK(strstr(buf, "\\\"") != NULL);
        CHECK(strstr(buf, "\\\\") != NULL);
        CHECK(strstr(buf, "\\n") != NULL);
        CHECK(strstr(buf, "\\u0001") != NULL);
        CHECK(buf[0] == '"' && buf[nread - 1] == '"');
    }
}

static void test_json_accessors_edge_cases(void) {
    JsonVal *num = json_parse("42", 2);
    CHECK(json_obj_get(num, "k") == NULL);
    CHECK(strcmp(json_get_str(num, "k", "def"), "def") == 0);
    CHECK(json_get_i64(num, "k", 7) == 7);
    CHECK(json_arr_get(num, 0) == NULL);
    json_free(num);

    JsonVal *obj = json_parse("{\"k\":\"str\"}", 11);
    CHECK(json_get_i64(obj, "k", 99) == 99);
    CHECK(json_get_bool(obj, "k", true) == true);
    CHECK(strcmp(json_get_str(obj, "k", ""), "str") == 0);
    json_free(obj);

    JsonVal *str = json_parse("\"hello\"", 7);
    CHECK(json_as_i64(str, 42) == 42);
    CHECK(nearly_eq(json_as_double(str, 4.2), 4.2, 1e-9));
    CHECK(json_as_i64(NULL, 42) == 42);
    json_free(str);

    /* Duplicate keys: first match wins */
    JsonVal *dup = json_parse("{\"k\":1,\"k\":2}", 13);
    CHECK(dup != NULL && json_get_i64(dup, "k", 0) == 1);
    json_free(dup);
}

/* ========================================================================== */
/* metrics tests                                                              */
/* ========================================================================== */

static void test_ring_buffer(void) {
    SparklesRing r;
    memset(&r, 0, sizeof(r));

    CHECK(r.count == 0);
    CHECK(ring_get(&r, 0) == 0.0);
    CHECK(ring_get(&r, -1) == 0.0);
    CHECK(ring_get(&r, 100) == 0.0);

    ring_push(&r, 1.0);
    ring_push(&r, 2.0);
    ring_push(&r, 3.0);
    CHECK(r.count == 3);
    CHECK(ring_get(&r, 0) == 1.0);
    CHECK(ring_get(&r, 1) == 2.0);
    CHECK(ring_get(&r, 2) == 3.0);
    CHECK(ring_get(&r, 3) == 0.0);

    /* Fill to capacity */
    memset(&r, 0, sizeof(r));
    for (int i = 0; i < SPARKLES_HISTORY_LEN; i++) {
        ring_push(&r, (double)i);
    }
    CHECK(r.count == SPARKLES_HISTORY_LEN);
    CHECK(ring_get(&r, 0) == 0.0);
    CHECK(ring_get(&r, SPARKLES_HISTORY_LEN - 1) ==
          (double)(SPARKLES_HISTORY_LEN - 1));

    /* Wraparound: oldest evicted */
    ring_push(&r, 1000.0);
    CHECK(r.count == SPARKLES_HISTORY_LEN);
    CHECK(ring_get(&r, 0) == 1.0);
    CHECK(ring_get(&r, SPARKLES_HISTORY_LEN - 1) == 1000.0);

    /* Multiple wraparounds */
    memset(&r, 0, sizeof(r));
    for (int i = 0; i < SPARKLES_HISTORY_LEN * 3; i++) {
        ring_push(&r, (double)i);
    }
    CHECK(r.count == SPARKLES_HISTORY_LEN);
    double expect_oldest =
        (double)(SPARKLES_HISTORY_LEN * 3 - SPARKLES_HISTORY_LEN);
    CHECK(ring_get(&r, 0) == expect_oldest);
    CHECK(ring_get(&r, SPARKLES_HISTORY_LEN - 1) ==
          (double)(SPARKLES_HISTORY_LEN * 3 - 1));

    for (int i = 0; i < SPARKLES_HISTORY_LEN; i++) {
        double expected = expect_oldest + (double)i;
        CHECK_MSG(ring_get(&r, i) == expected,
                  "ring idx %d: got %f expected %f",
                  i, ring_get(&r, i), expected);
    }
}

static void make_snap(SparklesSnapshot *snap, const char *session_id,
                      uint64_t mono_ms, uint64_t decode_toks,
                      uint64_t prefill_toks, uint64_t requests) {
    memset(snap, 0, sizeof(*snap));
    snap->ok = true;
    snap->sample_mono_ms = mono_ms;
    snap->total_decode_tokens = decode_toks;
    snap->total_prefill_tokens = prefill_toks;
    snap->total_requests = requests;
    snprintf(snap->session_id, sizeof(snap->session_id), "%s", session_id);
    snap->kv_pages_total = 100;
    snap->kv_pages_used = 50;
    snap->active_slots = 4;
}

static void test_metrics_update_rates(void) {
    SparklesMetricsTracker tr;
    metrics_init(&tr);
    SparklesSnapshot snap;

    make_snap(&snap, "sess-A", 1000, 0, 0, 0);
    metrics_update(&tr, &snap);
    CHECK(tr.has_prev);
    CHECK(tr.decode_tok_s == 0.0);
    CHECK(tr.hist_decode_tps.count == 1);

    /* 1000ms later, +500 decode tokens → 500 tok/s */
    make_snap(&snap, "sess-A", 2000, 500, 100, 2);
    metrics_update(&tr, &snap);
    CHECK_MSG(nearly_eq(tr.decode_tok_s, 500.0, 0.01),
              "decode_tok_s=%f expected 500", tr.decode_tok_s);
    CHECK_MSG(nearly_eq(tr.prefill_tok_s, 100.0, 0.01),
              "prefill_tok_s=%f expected 100", tr.prefill_tok_s);
    CHECK_MSG(nearly_eq(tr.req_per_min, 120.0, 0.01),
              "req_per_min=%f expected 120", tr.req_per_min);
    CHECK(nearly_eq(tr.decode_tok_s_ema, 500.0, 0.01));
    CHECK(nearly_eq(tr.prefill_tok_s_ema, 100.0, 0.01));
    CHECK(nearly_eq(tr.peak_decode_tok_s, 500.0, 0.01));
    CHECK(nearly_eq(tr.peak_prefill_tok_s, 100.0, 0.01));

    /* 250ms later, +250 decode → 1000 tok/s. EMA = .35*1000 + .65*500 = 675 */
    make_snap(&snap, "sess-A", 2250, 750, 150, 3);
    metrics_update(&tr, &snap);
    CHECK_MSG(nearly_eq(tr.decode_tok_s, 1000.0, 0.01),
              "decode_tok_s=%f expected 1000", tr.decode_tok_s);
    CHECK_MSG(nearly_eq(tr.decode_tok_s_ema, 675.0, 0.01),
              "decode_tok_s_ema=%f expected 675", tr.decode_tok_s_ema);
    CHECK(nearly_eq(tr.peak_decode_tok_s, 1000.0, 0.01));

    CHECK(tr.hist_decode_tps.count == 3);
    CHECK(ring_get(&tr.hist_decode_tps, 0) == 0.0);
    CHECK(ring_get(&tr.hist_decode_tps, 1) == 500.0);
    CHECK(ring_get(&tr.hist_decode_tps, 2) == 1000.0);
    CHECK(tr.hist_kv_pct.count == 3);
    CHECK(nearly_eq(ring_get(&tr.hist_kv_pct, 2), 50.0, 0.01));
    CHECK(nearly_eq(ring_get(&tr.hist_active_slots, 2), 4.0, 0.01));

    /* Peak ratchets up only */
    make_snap(&snap, "sess-A", 3250, 760, 155, 3);
    metrics_update(&tr, &snap);
    CHECK(nearly_eq(tr.decode_tok_s, 10.0, 0.01));
    CHECK(nearly_eq(tr.peak_decode_tok_s, 1000.0, 0.01));
}

static void test_metrics_session_switch_reset(void) {
    SparklesMetricsTracker tr;
    metrics_init(&tr);
    SparklesSnapshot snap;

    make_snap(&snap, "sess-A", 1000, 1000, 500, 10);
    metrics_update(&tr, &snap);
    make_snap(&snap, "sess-A", 2000, 2000, 600, 20);
    metrics_update(&tr, &snap);
    CHECK(tr.decode_tok_s > 0.0);

    /* Switch to session B: rates reset to 0 */
    make_snap(&snap, "sess-B", 3000, 50, 10, 1);
    metrics_update(&tr, &snap);
    CHECK_MSG(tr.decode_tok_s == 0.0,
              "session switch should zero decode_tok_s, got %f",
              tr.decode_tok_s);
    CHECK(tr.prefill_tok_s == 0.0);
    CHECK(tr.req_per_min == 0.0);

    /* Next sample on B computes rates from new baseline */
    make_snap(&snap, "sess-B", 4000, 550, 60, 3);
    metrics_update(&tr, &snap);
    CHECK_MSG(nearly_eq(tr.decode_tok_s, 500.0, 0.01),
              "post-switch decode_tok_s=%f expected 500", tr.decode_tok_s);
}

static void test_metrics_counter_regression_reset(void) {
    SparklesMetricsTracker tr;
    metrics_init(&tr);
    SparklesSnapshot snap;

    make_snap(&snap, "sess-A", 1000, 5000, 1000, 50);
    metrics_update(&tr, &snap);
    make_snap(&snap, "sess-A", 2000, 6000, 1100, 60);
    metrics_update(&tr, &snap);
    CHECK(tr.decode_tok_s > 0.0);

    /* Decode counter goes backwards (server restart) */
    make_snap(&snap, "sess-A", 3000, 100, 50, 2);
    metrics_update(&tr, &snap);
    CHECK_MSG(tr.decode_tok_s == 0.0,
              "counter regression should zero rate, got %f", tr.decode_tok_s);
    CHECK(tr.decode_tok_s_ema == 0.0);
    CHECK(tr.prefill_tok_s_ema == 0.0);
    CHECK(tr.peak_decode_tok_s == 0.0);
    CHECK(tr.peak_prefill_tok_s == 0.0);

    /* Prefill counter regression */
    make_snap(&snap, "sess-A", 4000, 200, 20, 3);
    metrics_update(&tr, &snap);
    CHECK(tr.prefill_tok_s == 0.0);

    /* Monotonic timestamp going backwards also triggers reset */
    make_snap(&snap, "sess-A", 5000, 300, 100, 5);
    metrics_update(&tr, &snap);
    make_snap(&snap, "sess-A", 4000, 400, 150, 6);
    metrics_update(&tr, &snap);
    CHECK(tr.decode_tok_s == 0.0);
}

static void test_metrics_disconnect_decay(void) {
    SparklesMetricsTracker tr;
    metrics_init(&tr);
    SparklesSnapshot snap;

    make_snap(&snap, "sess-A", 1000, 0, 0, 0);
    metrics_update(&tr, &snap);
    make_snap(&snap, "sess-A", 2000, 1000, 200, 5);
    metrics_update(&tr, &snap);
    CHECK(tr.decode_tok_s > 0.0);
    double ema_before = tr.decode_tok_s_ema;
    CHECK(ema_before > 0.0);

    /* Disconnect: snap->ok = false */
    memset(&snap, 0, sizeof(snap));
    snap.ok = false;
    metrics_update(&tr, &snap);
    CHECK(tr.decode_tok_s == 0.0);
    CHECK(tr.prefill_tok_s == 0.0);
    CHECK(tr.req_per_min == 0.0);
    CHECK_MSG(nearly_eq(tr.decode_tok_s_ema, ema_before * 0.5, 0.01),
              "EMA should halve on disconnect: %f vs %f",
              tr.decode_tok_s_ema, ema_before * 0.5);
    CHECK(ring_get(&tr.hist_decode_tps, tr.hist_decode_tps.count - 1) == 0.0);

    double ema_mid = tr.decode_tok_s_ema;
    metrics_update(&tr, &snap);
    CHECK(nearly_eq(tr.decode_tok_s_ema, ema_mid * 0.5, 0.01));

    /* NULL snapshot is safe */
    metrics_update(&tr, NULL);
    CHECK(tr.decode_tok_s == 0.0);

    /* Recovery */
    make_snap(&snap, "sess-A", 5000, 0, 0, 0);
    metrics_update(&tr, &snap);
    make_snap(&snap, "sess-A", 6000, 100, 20, 1);
    metrics_update(&tr, &snap);
    CHECK_MSG(nearly_eq(tr.decode_tok_s, 100.0, 0.01),
              "recovery decode_tok_s=%f expected 100", tr.decode_tok_s);
}

static void test_metrics_slot_fallback(void) {
    /* total_decode_tokens == 0 but per-slot rates present → sum slots */
    SparklesMetricsTracker tr;
    metrics_init(&tr);
    SparklesSnapshot snap;

    make_snap(&snap, "sess-A", 1000, 0, 0, 0);
    metrics_update(&tr, &snap);

    make_snap(&snap, "sess-A", 2000, 0, 0, 0);
    snap.num_slots = 2;
    snap.slots[0].decode_tok_s = 30.0;
    snap.slots[1].decode_tok_s = 20.0;
    metrics_update(&tr, &snap);
    CHECK_MSG(nearly_eq(tr.decode_tok_s, 50.0, 0.01),
              "slot fallback decode_tok_s=%f expected 50", tr.decode_tok_s);
}

static void test_metrics_reset(void) {
    SparklesMetricsTracker tr;
    metrics_init(&tr);
    SparklesSnapshot snap;

    make_snap(&snap, "sess-A", 1000, 0, 0, 0);
    metrics_update(&tr, &snap);
    make_snap(&snap, "sess-A", 2000, 1000, 200, 5);
    metrics_update(&tr, &snap);
    CHECK(tr.decode_tok_s > 0.0);
    CHECK(tr.has_prev);

    metrics_reset(&tr);
    CHECK(!tr.has_prev);
    CHECK(tr.decode_tok_s == 0.0);
    CHECK(tr.decode_tok_s_ema == 0.0);
    CHECK(tr.peak_decode_tok_s == 0.0);
    CHECK(tr.hist_decode_tps.count == 0);
}

static void test_sample_sys_metrics(void) {
    SparklesSysMetrics sys;
    memset(&sys, 0, sizeof(sys));

    uint64_t now = sparkles_mono_ms();
    CHECK(now > 0);

    sample_sys_metrics(&sys, now);

    CHECK_MSG(sys.mem_valid, "mem_valid should be true on Linux");
    CHECK_MSG(sys.mem_total_gb > 0.0,
              "mem_total_gb=%f should be > 0", sys.mem_total_gb);
    CHECK(sys.mem_avail_gb >= 0.0);
    CHECK(sys.mem_used_gb >= 0.0);
    CHECK_MSG(sys.mem_used_gb <= sys.mem_total_gb,
              "mem_used(%f) should be <= mem_total(%f)",
              sys.mem_used_gb, sys.mem_total_gb);

    SparklesSysMetrics sys2;
    memset(&sys2, 0, sizeof(sys2));
    sample_sys_metrics(&sys2, now + 100);
    CHECK(sys2.mem_valid);
    CHECK(sys2.mem_total_gb > 0.0);
}

static void test_mono_ms(void) {
    uint64_t a = sparkles_mono_ms();
    uint64_t b = sparkles_mono_ms();
    CHECK(a > 0);
    CHECK(b >= a);
}

/* ========================================================================== */
/* Mock HTTP server (loopback TCP, pthread)                                   */
/* ========================================================================== */

typedef struct {
    int listen_fd;
    int port;
    pthread_t thread;
    volatile int stop;
    volatile int request_count;

    int stats_status;
    const char *stats_body;
    bool stats_chunked;
    int health_status;
    const char *health_body;
    bool health_chunked;
    int default_status;
    const char *default_body;

    char last_path[256];
} MockServer;

static ssize_t read_http_request(int fd, char *buf, size_t bufsz) {
    size_t total = 0;
    while (total < bufsz - 1) {
        ssize_t n = recv(fd, buf + total, bufsz - 1 - total, 0);
        if (n <= 0) break;
        total += (size_t)n;
        buf[total] = '\0';
        if (strstr(buf, "\r\n\r\n") != NULL) break;
    }
    buf[total] = '\0';
    return (ssize_t)total;
}

static void extract_path(const char *req, char *out, size_t outsz) {
    out[0] = '\0';
    if (strncmp(req, "GET ", 4) != 0) return;
    const char *sp = strchr(req + 4, ' ');
    if (!sp) return;
    size_t len = (size_t)(sp - (req + 4));
    if (len >= outsz) len = outsz - 1;
    memcpy(out, req + 4, len);
    out[len] = '\0';
}

static void send_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(fd, buf + off, len - off, MSG_NOSIGNAL);
        if (n <= 0) {
            if (errno == EINTR) continue;
            break;
        }
        off += (size_t)n;
    }
}

static void send_response(int fd, int status, const char *body, bool chunked) {
    char hdr[512];
    const char *status_text = "OK";
    if (status == 404) status_text = "Not Found";
    else if (status == 500) status_text = "Internal Server Error";
    else if (status == 405) status_text = "Method Not Allowed";

    size_t body_len = body ? strlen(body) : 0;

    if (chunked) {
        int n = snprintf(hdr, sizeof(hdr),
                         "HTTP/1.1 %d %s\r\n"
                         "Content-Type: application/json\r\n"
                         "Transfer-Encoding: chunked\r\n"
                         "Connection: close\r\n"
                         "\r\n",
                         status, status_text);
        send_all(fd, hdr, (size_t)n);
        if (body_len > 0) {
            size_t half = body_len / 2;
            char chunk_hdr[32];
            int cn = snprintf(chunk_hdr, sizeof(chunk_hdr), "%zx\r\n", half);
            send_all(fd, chunk_hdr, (size_t)cn);
            send_all(fd, body, half);
            send_all(fd, "\r\n", 2);
            cn = snprintf(chunk_hdr, sizeof(chunk_hdr), "%zx\r\n",
                          body_len - half);
            send_all(fd, chunk_hdr, (size_t)cn);
            send_all(fd, body + half, body_len - half);
            send_all(fd, "\r\n", 2);
        }
        send_all(fd, "0\r\n\r\n", 5);
    } else {
        int n = snprintf(hdr, sizeof(hdr),
                         "HTTP/1.1 %d %s\r\n"
                         "Content-Type: application/json\r\n"
                         "Content-Length: %zu\r\n"
                         "Connection: close\r\n"
                         "\r\n",
                         status, status_text, body_len);
        send_all(fd, hdr, (size_t)n);
        if (body_len > 0) {
            send_all(fd, body, body_len);
        }
    }
}

static void *mock_server_thread(void *arg) {
    MockServer *srv = (MockServer *)arg;

    while (!srv->stop) {
        struct sockaddr_in client_addr;
        socklen_t client_len = sizeof(client_addr);
        int client_fd = accept(srv->listen_fd,
                               (struct sockaddr *)&client_addr, &client_len);
        if (client_fd < 0) {
            if (errno == EINTR) continue;
            if (srv->stop) break;
            continue;
        }

        char req[4096];
        ssize_t n = read_http_request(client_fd, req, sizeof(req));
        if (n <= 0) {
            close(client_fd);
            continue;
        }

        char path[256];
        extract_path(req, path, sizeof(path));
        snprintf(srv->last_path, sizeof(srv->last_path), "%s", path);
        srv->request_count++;

        if (strcmp(path, "/stats") == 0) {
            if (srv->stats_status > 0) {
                send_response(client_fd, srv->stats_status, srv->stats_body,
                              srv->stats_chunked);
            }
        } else if (strcmp(path, "/health") == 0) {
            if (srv->health_status > 0) {
                send_response(client_fd, srv->health_status, srv->health_body,
                              srv->health_chunked);
            }
        } else {
            send_response(client_fd, srv->default_status, srv->default_body,
                          false);
        }

        close(client_fd);
    }
    return NULL;
}

static int mock_server_start(MockServer *srv) {
    memset(srv, 0, sizeof(*srv));
    srv->listen_fd = -1;
    srv->default_status = 404;
    srv->default_body = "{\"error\":\"not found\"}";

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(0);

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 16) < 0) {
        close(fd);
        return -1;
    }

    socklen_t alen = sizeof(addr);
    if (getsockname(fd, (struct sockaddr *)&addr, &alen) < 0) {
        close(fd);
        return -1;
    }

    srv->listen_fd = fd;
    srv->port = (int)ntohs(addr.sin_port);
    srv->stop = 0;

    if (pthread_create(&srv->thread, NULL, mock_server_thread, srv) != 0) {
        close(fd);
        srv->listen_fd = -1;
        return -1;
    }
    return 0;
}

static void mock_server_stop(MockServer *srv) {
    if (srv->listen_fd < 0) return;
    srv->stop = 1;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd >= 0) {
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons((uint16_t)srv->port);
        (void)connect(fd, (struct sockaddr *)&addr, sizeof(addr));
        close(fd);
    }
    pthread_join(srv->thread, NULL);
    close(srv->listen_fd);
    srv->listen_fd = -1;
}

/* ========================================================================== */
/* http_client tests                                                          */
/* ========================================================================== */

static void test_http_get_content_length(void) {
    MockServer srv;
    if (mock_server_start(&srv) != 0) {
        CHECK_MSG(0, "failed to start mock server");
        return;
    }
    const char *body = "{\"hello\":\"world\",\"n\":42}";
    srv.stats_status = 200;
    srv.stats_body = body;
    srv.stats_chunked = false;

    HttpResponse resp;
    int rc = http_get("127.0.0.1", srv.port, "/stats", 3000, &resp);
    CHECK(rc == 0);
    CHECK(resp.status == 200);
    CHECK(resp.body != NULL);
    CHECK(resp.body_len == strlen(body));
    CHECK(resp.body && strcmp(resp.body, body) == 0);
    CHECK(resp.latency_ms >= 0.0);
    CHECK(strcmp(srv.last_path, "/stats") == 0);
    http_response_free(&resp);
    CHECK(resp.body == NULL && resp.status == 0 && resp.body_len == 0);

    mock_server_stop(&srv);
}

static void test_http_get_chunked(void) {
    MockServer srv;
    if (mock_server_start(&srv) != 0) {
        CHECK_MSG(0, "failed to start mock server");
        return;
    }
    const char *body = "{\"chunked\":true,\"data\":\"abcdefghijklmnop\"}";
    srv.stats_status = 200;
    srv.stats_body = body;
    srv.stats_chunked = true;

    HttpResponse resp;
    int rc = http_get("127.0.0.1", srv.port, "/stats", 3000, &resp);
    CHECK(rc == 0);
    CHECK(resp.status == 200);
    CHECK_MSG(resp.body_len == strlen(body),
              "chunked body_len=%zu expected %zu", resp.body_len, strlen(body));
    CHECK(resp.body && strcmp(resp.body, body) == 0);
    http_response_free(&resp);

    mock_server_stop(&srv);
}

static void test_http_get_404(void) {
    MockServer srv;
    if (mock_server_start(&srv) != 0) {
        CHECK_MSG(0, "failed to start mock server");
        return;
    }
    srv.stats_status = 404;
    srv.stats_body = "{\"error\":\"not found\"}";

    HttpResponse resp;
    int rc = http_get("127.0.0.1", srv.port, "/stats", 3000, &resp);
    CHECK(rc == 0);
    CHECK(resp.status == 404);
    CHECK(resp.body != NULL);
    http_response_free(&resp);

    rc = http_get("127.0.0.1", srv.port, "/nonexistent", 3000, &resp);
    CHECK(rc == 0);
    CHECK(resp.status == 404);
    http_response_free(&resp);

    mock_server_stop(&srv);
}

static void test_http_get_connection_refused(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(0);
    CHECK(bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    CHECK(getsockname(fd, (struct sockaddr *)&addr, &alen) == 0);
    int port = (int)ntohs(addr.sin_port);
    close(fd);

    HttpResponse resp;
    int rc = http_get("127.0.0.1", port, "/stats", 2000, &resp);
    CHECK_MSG(rc != 0, "connection to closed port should fail");
    CHECK(resp.status == 0);
    CHECK(resp.err[0] != '\0');
    CHECK(resp.body == NULL);
    http_response_free(&resp);

    rc = http_get("", port, "/stats", 2000, &resp);
    CHECK(rc != 0);
    rc = http_get("127.0.0.1", 0, "/stats", 2000, &resp);
    CHECK(rc != 0);
    rc = http_get("127.0.0.1", port, "", 2000, &resp);
    CHECK(rc != 0);
    rc = http_get(NULL, port, "/stats", 2000, &resp);
    CHECK(rc != 0);
}

static void test_http_get_large_body(void) {
    MockServer srv;
    if (mock_server_start(&srv) != 0) {
        CHECK_MSG(0, "failed to start mock server");
        return;
    }

    size_t cap = 100 * 1024;
    char *big = (char *)malloc(cap);
    CHECK(big != NULL);
    if (!big) { mock_server_stop(&srv); return; }
    strcpy(big, "{\"data\":\"");
    size_t pos = strlen(big);
    while (pos < cap - 10) {
        char c = (char)('A' + (pos % 26));
        big[pos] = c;
        pos++;
    }
    big[pos++] = '"';
    big[pos++] = '}';
    big[pos] = '\0';

    srv.stats_status = 200;
    srv.stats_body = big;
    srv.stats_chunked = false;

    HttpResponse resp;
    int rc = http_get("127.0.0.1", srv.port, "/stats", 5000, &resp);
    CHECK(rc == 0);
    CHECK(resp.status == 200);
    CHECK_MSG(resp.body_len == strlen(big),
              "large body_len=%zu expected %zu", resp.body_len, strlen(big));
    CHECK(resp.body && strcmp(resp.body, big) == 0);
    http_response_free(&resp);

    srv.stats_chunked = true;
    rc = http_get("127.0.0.1", srv.port, "/stats", 5000, &resp);
    CHECK(rc == 0);
    CHECK(resp.status == 200);
    CHECK_MSG(resp.body_len == strlen(big),
              "chunked large body_len=%zu expected %zu",
              resp.body_len, strlen(big));
    CHECK(resp.body && strcmp(resp.body, big) == 0);
    http_response_free(&resp);

    free(big);
    mock_server_stop(&srv);
}

static void test_http_get_chunked_boundaries(void) {
    MockServer srv;
    if (mock_server_start(&srv) != 0) {
        CHECK_MSG(0, "failed to start mock server");
        return;
    }

    /* Regression 1: empty chunked body (0\r\n\r\n) must NOT NULL-deref */
    srv.stats_status = 200;
    srv.stats_body = "";
    srv.stats_chunked = true;
    {
        HttpResponse resp;
        int rc = http_get("127.0.0.1", srv.port, "/stats", 3000, &resp);
        CHECK_MSG(rc == 0, "empty chunked request failed: %s", resp.err);
        CHECK(resp.status == 200);
        CHECK(resp.body != NULL);
        CHECK(resp.body_len == 0);
        if (resp.body) {
            CHECK(resp.body[0] == '\0');
        }
        http_response_free(&resp);
    }

    /* Regression 2: exact buffer-capacity chunked bodies (8192B, 16384B) must
     * NOT 1-byte heap OOB when NUL-terminating final_body[final_len]. */
    static const size_t sizes[] = { 8192u, 16384u };
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) {
        size_t sz = sizes[s];
        char *buf = (char *)malloc(sz + 1u);
        CHECK(buf != NULL);
        if (!buf) {
            break;
        }
        for (size_t i = 0; i < sz; ++i) {
            buf[i] = (char)('a' + (i % 26));
        }
        buf[sz] = '\0';

        srv.stats_body = buf;
        srv.stats_chunked = true;

        HttpResponse resp;
        int rc = http_get("127.0.0.1", srv.port, "/stats", 5000, &resp);
        CHECK_MSG(rc == 0, "chunked %zuB request failed: %s", sz, resp.err);
        CHECK(resp.status == 200);
        CHECK(resp.body != NULL);
        CHECK_MSG(resp.body_len == sz, "chunked %zuB got len=%zu", sz, resp.body_len);
        if (resp.body && resp.body_len == sz) {
            CHECK(resp.body[sz] == '\0');
            CHECK(memcmp(resp.body, buf, sz) == 0);
        }
        http_response_free(&resp);
        free(buf);
    }

    /* Regression 3: CR/LF in host or path must be rejected */
    {
        HttpResponse resp;
        int rc = http_get("127.0.0.1\r\nX-Inject: 1", srv.port, "/stats", 1000, &resp);
        CHECK(rc != 0);
        http_response_free(&resp);

        rc = http_get("127.0.0.1", srv.port, "/stats\r\nX-Inject: 1", 1000, &resp);
        CHECK(rc != 0);
        http_response_free(&resp);
    }

    mock_server_stop(&srv);
}

static void *bad_cl_server_thread(void *arg) {
    int listen_fd = *(int *)arg;
    for (int i = 0; i < 3; ++i) {
        int cfd = accept(listen_fd, NULL, NULL);
        if (cfd < 0) {
            break;
        }
        char req[1024];
        (void)read_http_request(cfd, req, sizeof(req));
        const char *resp = NULL;
        if (i == 0) {
            resp = "HTTP/1.1 200 OK\r\nContent-Length: abc\r\nConnection: close\r\n\r\nhi";
        } else if (i == 1) {
            resp = "HTTP/1.1 200 OK\r\nContent-Length: 12xyz\r\nConnection: close\r\n\r\nhi";
        } else {
            resp = "HTTP/1.1 200 OK\r\nContent-Length: -5\r\nConnection: close\r\n\r\nhi";
        }
        send_all(cfd, resp, strlen(resp));
        close(cfd);
    }
    return NULL;
}

static void test_http_get_invalid_content_length(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    if (fd < 0) return;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(0);
    CHECK(bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    CHECK(listen(fd, 8) == 0);
    socklen_t alen = sizeof(addr);
    CHECK(getsockname(fd, (struct sockaddr *)&addr, &alen) == 0);
    int port = (int)ntohs(addr.sin_port);

    pthread_t th;
    CHECK(pthread_create(&th, NULL, bad_cl_server_thread, &fd) == 0);

    for (int i = 0; i < 3; ++i) {
        HttpResponse resp;
        int rc = http_get("127.0.0.1", port, "/stats", 2000, &resp);
        CHECK_MSG(rc != 0, "invalid Content-Length case %d should fail", i);
        CHECK(resp.status == 0);
        http_response_free(&resp);
    }

    pthread_join(th, NULL);
    close(fd);
}

static char *read_all_file(FILE *fp, size_t *out_len);

static void test_parse_nvidia_smi_csv_unavailable(void) {
    SparklesSysMetrics sys;

    /* Normal GB10 line */
    memset(&sys, 0, sizeof(sys));
    CHECK(sparkles_parse_nvidia_smi_csv("NVIDIA GB10, 42, 61, 18.50, 2405\n", &sys));
    CHECK(sys.gpu_valid == true);
    CHECK(strcmp(sys.gpu_name, "NVIDIA GB10") == 0);
    CHECK(sys.gpu_util_pct == 42);
    CHECK(sys.gpu_temp_c == 61);
    CHECK(nearly_eq(sys.gpu_power_w, 18.50, 0.01));
    CHECK(sys.gpu_clock_mhz == 2405);

    /* Mixed unavailable tokens ([Not Supported], [N/A], N/A) must NOT become 0 */
    memset(&sys, 0, sizeof(sys));
    CHECK(sparkles_parse_nvidia_smi_csv(
        "NVIDIA GB10, [Not Supported], 59, [N/A], N/A\n", &sys));
    CHECK(sys.gpu_valid == true);
    CHECK(strcmp(sys.gpu_name, "NVIDIA GB10") == 0);
    CHECK(sys.gpu_util_pct == -1);
    CHECK(sys.gpu_temp_c == 59);
    CHECK(sys.gpu_power_w < 0.0);
    CHECK(sys.gpu_clock_mhz == -1);

    /* Rendered host strip must omit unavailable fields (no bogus 0% / 0W / 0MHz) */
    SparklesSnapshot snap;
    memset(&snap, 0, sizeof(snap));
    snap.ok = true;
    snprintf(snap.model, sizeof(snap.model), "TestModel");
    FILE *fp = tmpfile();
    CHECK(fp != NULL);
    if (fp) {
        sparkles_render_snapshot_once(fp, &snap, NULL, &sys, NULL, 0,
                                      110, false, true);
        size_t len = 0;
        char *out = read_all_file(fp, &len);
        fclose(fp);
        CHECK(out != NULL);
        if (out) {
            CHECK(strstr(out, "NVIDIA GB10") != NULL);
            CHECK(strstr(out, "59C") != NULL);
            CHECK(strstr(out, "0%") == NULL);
            CHECK(strstr(out, "0W") == NULL);
            CHECK(strstr(out, "0MHz") == NULL);
            free(out);
        }
    }

    /* All fields unavailable -> false */
    memset(&sys, 0, sizeof(sys));
    CHECK(!sparkles_parse_nvidia_smi_csv(
        "[Not Supported], [N/A], N/A, [Not Supported], not supported\n", &sys));
    CHECK(sys.gpu_valid == false);
}

/* ========================================================================== */
/* discovery: sparkles_fetch_snapshot tests                                   */
/* ========================================================================== */

static const char *STATS_BODY =
    "{"
    "\"status\":\"ok\","
    "\"model\":\"Mistral-5-Nano\","
    "\"model_arch\":\"m5\","
    "\"max_batch\":8,"
    "\"max_ctx\":65536,"
    "\"max_queue\":32,"
    "\"paged_kv\":true,"
    "\"has_vision\":false,"
    "\"kv_page_tokens\":16,"
    "\"kv_fp8\":false,"
    "\"kv_nvfp4\":true,"
    "\"dflash2\":true,"
    "\"mtp_enabled\":true,"
    "\"dense_mode\":\"nvfp4\","
    "\"pcore_affinity\":\"performance\","
    "\"chat_template_mode\":\"jinja\","
    "\"gpu_allocated_gb\":12.5,"
    "\"active_slots\":3,"
    "\"decoding_slots\":2,"
    "\"prefilling_slots\":1,"
    "\"idle_warm_slots\":0,"
    "\"waiting_requests\":2,"
    "\"kv_pages_used\":400,"
    "\"kv_pages_total\":1024,"
    "\"prefix_checkpoints\":10,"
    "\"protected_prefix_checkpoints\":4,"
    "\"prefix_cache_hits\":1000,"
    "\"visible_cache_hits\":500,"
    "\"slot_affinity_hits\":250,"
    "\"prefix_coalesce_hits\":75,"
    "\"total_cached_tokens\":99999,"
    "\"total_requests\":42,"
    "\"total_prefill_tokens\":12345,"
    "\"total_decode_tokens\":67890,"
    "\"spec_dflash2_steps\":100,"
    "\"spec_batch_mtp_steps\":50,"
    "\"spec_drafted_tokens\":500,"
    "\"spec_accepted_tokens\":400,"
    "\"mixed_piggyback_waves\":7,"
    "\"mixed_piggyback_decode_tokens\":350,"
    "\"kv_disk_enabled\":true,"
    "\"kv_disk_entries\":5,"
    "\"kv_disk_used_mb\":256.5,"
    "\"kv_disk_hits\":30,"
    "\"kv_disk_spills\":3,"
    "\"kv_disk_restore_ms_last\":12.5,"
    "\"pid\":12345,"
    "\"host\":\"127.0.0.1\","
    "\"port\":8000,"
    "\"uptime_sec\":3600,"
    "\"session_id\":\"test-session-abc123\","
    "\"timestamp_ms\":1700000000000,"
    "\"slots\":["
    "{\"slot_id\":0,\"state\":2,\"request_id\":101,\"prompt_tokens\":128,"
    "\"prefill_done\":128,\"cached_tokens\":64,\"generated_tokens\":45,"
    "\"max_tokens\":256,\"kv_pages\":12,\"elapsed_ms\":1500.0,"
    "\"ttft_ms\":85.0,\"decode_tok_s\":32.5},"
    "{\"slot_id\":1,\"state\":2,\"request_id\":102,\"prompt_tokens\":256,"
    "\"prefill_done\":256,\"cached_tokens\":0,\"generated_tokens\":10,"
    "\"max_tokens\":512,\"kv_pages\":20,\"elapsed_ms\":500.0,"
    "\"ttft_ms\":120.0,\"decode_tok_s\":28.0},"
    "{\"slot_id\":2,\"state\":1,\"request_id\":103,\"prompt_tokens\":1024,"
    "\"prefill_done\":512,\"cached_tokens\":128,\"generated_tokens\":0,"
    "\"max_tokens\":128,\"kv_pages\":40,\"elapsed_ms\":200.0,"
    "\"ttft_ms\":0.0,\"decode_tok_s\":0.0}"
    "]"
    "}";

static const char *HEALTH_BODY =
    "{"
    "\"status\":\"ok\","
    "\"model\":\"Legacy-Model\","
    "\"model_arch\":\"qwen4\","
    "\"max_batch\":4,"
    "\"max_ctx\":32768,"
    "\"paged_kv\":true,"
    "\"has_vision\":false,"
    "\"kv_page_tokens\":16,"
    "\"active_slots\":1,"
    "\"decoding_slots\":1,"
    "\"prefilling_slots\":0,"
    "\"idle_warm_slots\":0,"
    "\"waiting_requests\":0,"
    "\"kv_pages_used\":100,"
    "\"kv_pages_total\":512,"
    "\"total_requests\":10,"
    "\"total_prefill_tokens\":500,"
    "\"total_decode_tokens\":5000,"
    "\"pid\":9999,"
    "\"host\":\"127.0.0.1\","
    "\"port\":8001,"
    "\"uptime_sec\":120,"
    "\"session_id\":\"legacy-session-xyz\","
    "\"chat_template_mode\":\"native\","
    "\"pcore_affinity\":\"auto\","
    "\"gpu_allocated_gb\":4.0"
    "}";

static void test_fetch_snapshot_stats_endpoint(void) {
    MockServer srv;
    if (mock_server_start(&srv) != 0) {
        CHECK_MSG(0, "failed to start mock server");
        return;
    }
    srv.stats_status = 200;
    srv.stats_body = STATS_BODY;
    srv.stats_chunked = false;
    srv.health_status = 200;
    srv.health_body = HEALTH_BODY;

    SparklesSnapshot snap;
    int rc = sparkles_fetch_snapshot("127.0.0.1", srv.port, 3000, &snap);
    CHECK_MSG(rc == 0, "fetch_snapshot rc=%d err=%s", rc, snap.err);
    CHECK(snap.ok == true);
    CHECK(snap.has_stats_endpoint == true);
    CHECK(snap.http_status == 200);

    CHECK(strcmp(snap.status, "ok") == 0);
    CHECK(strcmp(snap.model, "Mistral-5-Nano") == 0);
    CHECK(strcmp(snap.model_arch, "m5") == 0);
    CHECK(strcmp(snap.session_id, "test-session-abc123") == 0);
    CHECK(snap.pid == 12345);
    CHECK(snap.port == 8000);
    CHECK(snap.uptime_sec == 3600);

    CHECK(snap.max_batch == 8);
    CHECK(snap.max_ctx == 65536);
    CHECK(snap.max_queue == 32);
    CHECK(snap.paged_kv == true);
    CHECK(snap.has_vision == false);
    CHECK(snap.kv_page_tokens == 16);
    CHECK(nearly_eq(snap.gpu_allocated_gb, 12.5, 0.01));
    CHECK(snap.pcore_affinity == true);
    CHECK(strcmp(snap.chat_template_mode, "jinja") == 0);

    CHECK(snap.active_slots == 3);
    CHECK(snap.decoding_slots == 2);
    CHECK(snap.prefilling_slots == 1);
    CHECK(snap.idle_warm_slots == 0);
    CHECK(snap.waiting_requests == 2);

    CHECK(snap.kv_pages_used == 400);
    CHECK(snap.kv_pages_total == 1024);
    CHECK(snap.prefix_checkpoints == 10);
    CHECK(snap.protected_prefix_checkpoints == 4);
    CHECK(snap.prefix_cache_hits == 1000);
    CHECK(snap.visible_cache_hits == 500);
    CHECK(snap.slot_affinity_hits == 250);
    CHECK(snap.prefix_coalesce_hits == 75);
    CHECK(snap.total_cached_tokens == 99999);

    CHECK(snap.total_requests == 42);
    CHECK(snap.total_prefill_tokens == 12345);
    CHECK(snap.total_decode_tokens == 67890);

    CHECK(snap.spec_dflash2_steps == 100);
    CHECK(snap.spec_batch_mtp_steps == 50);
    CHECK(snap.spec_drafted_tokens == 500);
    CHECK(snap.spec_accepted_tokens == 400);
    CHECK(snap.mixed_piggyback_waves == 7);
    CHECK(snap.mixed_piggyback_decode_tokens == 350);

    CHECK(snap.kv_disk_enabled == true);
    CHECK(snap.kv_disk_entries == 5);
    CHECK(nearly_eq(snap.kv_disk_used_mb, 256.5, 0.01));
    CHECK(snap.kv_disk_hits == 30);
    CHECK(snap.kv_disk_spills == 3);
    CHECK(nearly_eq(snap.kv_disk_restore_ms_last, 12.5, 0.01));

    /* Badges */
    CHECK_MSG(snap.num_badges > 0, "expected badges, got %d", snap.num_badges);
    bool found_pagedkv = false, found_nvfp4 = false, found_dflash2 = false,
         found_mtp = false, found_dense = false, found_diskkv = false,
         found_pcore = false;
    for (int i = 0; i < snap.num_badges; i++) {
        if (strcmp(snap.badges[i], "PagedKV") == 0) found_pagedkv = true;
        if (strcmp(snap.badges[i], "KV-NVFP4") == 0) found_nvfp4 = true;
        if (strcmp(snap.badges[i], "DFlash2") == 0) found_dflash2 = true;
        if (strcmp(snap.badges[i], "MTP") == 0) found_mtp = true;
        if (strcmp(snap.badges[i], "Dense") == 0) found_dense = true;
        if (strcmp(snap.badges[i], "DiskKV") == 0) found_diskkv = true;
        if (strcmp(snap.badges[i], "P-Core") == 0) found_pcore = true;
    }
    CHECK_MSG(found_pagedkv, "missing PagedKV badge (badges=%d)", snap.num_badges);
    CHECK_MSG(found_nvfp4, "missing KV-NVFP4 badge");
    CHECK_MSG(found_dflash2, "missing DFlash2 badge");
    CHECK_MSG(found_mtp, "missing MTP badge");
    CHECK_MSG(found_dense, "missing Dense badge");
    CHECK_MSG(found_diskkv, "missing DiskKV badge");
    CHECK_MSG(found_pcore, "missing P-Core badge");

    /* Slots array */
    CHECK_MSG(snap.num_slots == 3, "num_slots=%d expected 3", snap.num_slots);
    if (snap.num_slots >= 3) {
        CHECK(snap.slots[0].slot_id == 0);
        CHECK(snap.slots[0].state == SLOT_DECODE);
        CHECK(snap.slots[0].request_id == 101);
        CHECK(snap.slots[0].prompt_tokens == 128);
        CHECK(snap.slots[0].cached_tokens == 64);
        CHECK(snap.slots[0].generated_tokens == 45);
        CHECK(snap.slots[0].max_tokens == 256);
        CHECK(snap.slots[0].kv_pages == 12);
        CHECK(nearly_eq(snap.slots[0].elapsed_ms, 1500.0, 0.01));
        CHECK(nearly_eq(snap.slots[0].ttft_ms, 85.0, 0.01));
        CHECK(nearly_eq(snap.slots[0].decode_tok_s, 32.5, 0.01));
        CHECK(snap.slots[1].slot_id == 1);
        CHECK(snap.slots[1].state == SLOT_DECODE);
        CHECK(nearly_eq(snap.slots[1].decode_tok_s, 28.0, 0.01));
        CHECK(snap.slots[2].slot_id == 2);
        CHECK(snap.slots[2].state == SLOT_PREFILL);
        CHECK(snap.slots[2].prefill_done == 512);
        CHECK(snap.slots[2].prompt_tokens == 1024);
        CHECK(snap.slots[2].ttft_ms == 0.0);
    }

    CHECK(strcmp(srv.last_path, "/stats") == 0);

    mock_server_stop(&srv);
}

static void test_fetch_snapshot_health_fallback(void) {
    MockServer srv;
    if (mock_server_start(&srv) != 0) {
        CHECK_MSG(0, "failed to start mock server");
        return;
    }
    srv.stats_status = 404;
    srv.stats_body = "{\"error\":\"not found\"}";
    srv.health_status = 200;
    srv.health_body = HEALTH_BODY;

    SparklesSnapshot snap;
    int rc = sparkles_fetch_snapshot("127.0.0.1", srv.port, 3000, &snap);
    CHECK_MSG(rc == 0, "fetch_snapshot rc=%d err=%s", rc, snap.err);
    CHECK_MSG(snap.ok == true, "ok should be true after /health fallback");
    CHECK_MSG(snap.has_stats_endpoint == false,
              "has_stats_endpoint should be false on /health fallback");
    CHECK(snap.http_status == 200);

    CHECK(strcmp(snap.model, "Legacy-Model") == 0);
    CHECK(strcmp(snap.model_arch, "qwen4") == 0);
    CHECK(strcmp(snap.session_id, "legacy-session-xyz") == 0);
    CHECK(snap.max_batch == 4);
    CHECK(snap.total_decode_tokens == 5000);
    CHECK(snap.kv_pages_used == 100);
    CHECK(snap.kv_pages_total == 512);
    CHECK(snap.num_slots == 0);

    /* pcore_affinity "auto" is default → false */
    CHECK(snap.pcore_affinity == false);

    bool found_pagedkv = false;
    for (int i = 0; i < snap.num_badges; i++) {
        if (strcmp(snap.badges[i], "PagedKV") == 0) found_pagedkv = true;
    }
    CHECK(found_pagedkv);

    CHECK(srv.request_count >= 2);

    mock_server_stop(&srv);
}

static void test_fetch_snapshot_chunked_stats(void) {
    MockServer srv;
    if (mock_server_start(&srv) != 0) {
        CHECK_MSG(0, "failed to start mock server");
        return;
    }
    srv.stats_status = 200;
    srv.stats_body = STATS_BODY;
    srv.stats_chunked = true;

    SparklesSnapshot snap;
    int rc = sparkles_fetch_snapshot("127.0.0.1", srv.port, 3000, &snap);
    CHECK(rc == 0);
    CHECK(snap.ok == true);
    CHECK(snap.has_stats_endpoint == true);
    CHECK(strcmp(snap.model, "Mistral-5-Nano") == 0);
    CHECK(snap.num_slots == 3);
    CHECK(snap.total_decode_tokens == 67890);

    mock_server_stop(&srv);
}

static void test_fetch_snapshot_transport_error(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(0);
    bind(fd, (struct sockaddr *)&addr, sizeof(addr));
    socklen_t alen = sizeof(addr);
    getsockname(fd, (struct sockaddr *)&addr, &alen);
    int port = (int)ntohs(addr.sin_port);
    close(fd);

    SparklesSnapshot snap;
    int rc = sparkles_fetch_snapshot("127.0.0.1", port, 1000, &snap);
    CHECK(rc != 0);
    CHECK(snap.ok == false);
    CHECK(snap.err[0] != '\0');

    rc = sparkles_fetch_snapshot("", port, 1000, &snap);
    CHECK(rc != 0);
    rc = sparkles_fetch_snapshot("127.0.0.1", 0, 1000, &snap);
    CHECK(rc != 0);
    rc = sparkles_fetch_snapshot(NULL, port, 1000, &snap);
    CHECK(rc != 0);
}

static void test_fetch_snapshot_http_error(void) {
    MockServer srv;
    if (mock_server_start(&srv) != 0) {
        CHECK_MSG(0, "failed to start mock server");
        return;
    }
    srv.stats_status = 500;
    srv.stats_body = "{\"error\":\"internal\"}";
    srv.health_status = 500;
    srv.health_body = "{\"error\":\"internal\"}";

    SparklesSnapshot snap;
    int rc = sparkles_fetch_snapshot("127.0.0.1", srv.port, 3000, &snap);
    CHECK(rc != 0);
    CHECK(snap.ok == false);
    CHECK(snap.err[0] != '\0');

    mock_server_stop(&srv);
}

static void test_fetch_snapshot_bad_json(void) {
    MockServer srv;
    if (mock_server_start(&srv) != 0) {
        CHECK_MSG(0, "failed to start mock server");
        return;
    }
    srv.stats_status = 200;
    srv.stats_body = "{this is not json";
    srv.health_status = 200;
    srv.health_body = "also not json";

    SparklesSnapshot snap;
    int rc = sparkles_fetch_snapshot("127.0.0.1", srv.port, 3000, &snap);
    CHECK(rc != 0);
    CHECK(snap.ok == false);

    mock_server_stop(&srv);
}

static void test_parse_snapshot_json_direct(void) {
    SparklesSnapshot snap;
    memset(&snap, 0, sizeof(snap));
    int rc = sparkles_parse_snapshot_json(STATS_BODY, strlen(STATS_BODY),
                                          true, &snap);
    CHECK(rc == 0);
    CHECK(snap.has_stats_endpoint == true);
    CHECK(snap.num_slots == 3);
    CHECK(strcmp(snap.model, "Mistral-5-Nano") == 0);

    memset(&snap, 0, sizeof(snap));
    rc = sparkles_parse_snapshot_json(HEALTH_BODY, strlen(HEALTH_BODY),
                                      false, &snap);
    CHECK(rc == 0);
    CHECK(snap.has_stats_endpoint == false);
    CHECK(snap.num_slots == 0);
    CHECK(strcmp(snap.model, "Legacy-Model") == 0);

    /* is_stats=true but no slots key → no slots */
    memset(&snap, 0, sizeof(snap));
    rc = sparkles_parse_snapshot_json(HEALTH_BODY, strlen(HEALTH_BODY),
                                      true, &snap);
    CHECK(rc == 0);
    CHECK(snap.has_stats_endpoint == false);
    CHECK(snap.num_slots == 0);

    memset(&snap, 0, sizeof(snap));
    rc = sparkles_parse_snapshot_json("not json", 8, true, &snap);
    CHECK(rc != 0);

    memset(&snap, 0, sizeof(snap));
    rc = sparkles_parse_snapshot_json("[1,2,3]", 7, true, &snap);
    CHECK(rc != 0);

    rc = sparkles_parse_snapshot_json(NULL, 0, true, &snap);
    CHECK(rc != 0);
    rc = sparkles_parse_snapshot_json("", 0, true, &snap);
    CHECK(rc != 0);
}

static void test_parse_snapshot_slot_clamping(void) {
    char buf[65536];
    int pos = snprintf(buf, sizeof(buf), "{\"slots\":[");
    for (int i = 0; i < SPARKLES_MAX_SLOTS + 10; i++) {
        pos += snprintf(buf + pos, sizeof(buf) - (size_t)pos,
                        "%s{\"slot_id\":%d,\"state\":2}",
                        i > 0 ? "," : "", i);
    }
    snprintf(buf + pos, sizeof(buf) - (size_t)pos, "]}");

    SparklesSnapshot snap;
    memset(&snap, 0, sizeof(snap));
    int rc = sparkles_parse_snapshot_json(buf, strlen(buf), true, &snap);
    CHECK(rc == 0);
    CHECK_MSG(snap.num_slots == SPARKLES_MAX_SLOTS,
              "num_slots=%d expected %d (clamped)",
              snap.num_slots, SPARKLES_MAX_SLOTS);

    /* Invalid state values clamped to FREE */
    const char *bad_state = "{\"slots\":[{\"slot_id\":0,\"state\":99},"
                            "{\"slot_id\":1,\"state\":-5}]}";
    memset(&snap, 0, sizeof(snap));
    rc = sparkles_parse_snapshot_json(bad_state, strlen(bad_state), true, &snap);
    CHECK(rc == 0);
    CHECK(snap.num_slots == 2);
    CHECK(snap.slots[0].state == SLOT_FREE);
    CHECK(snap.slots[1].state == SLOT_FREE);

    /* Non-object entries in slots array are skipped */
    const char *mixed = "{\"slots\":[{\"slot_id\":0,\"state\":2},42,\"str\","
                        "{\"slot_id\":1,\"state\":1}]}";
    memset(&snap, 0, sizeof(snap));
    rc = sparkles_parse_snapshot_json(mixed, strlen(mixed), true, &snap);
    CHECK(rc == 0);
    CHECK_MSG(snap.num_slots == 2, "num_slots=%d expected 2", snap.num_slots);
}

/* ========================================================================== */
/* discovery: session registry tests                                          */
/* ========================================================================== */

static unsigned long long read_starttime(pid_t pid) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%ld/stat", (long)pid);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    if (n == 0) return 0;
    buf[n] = '\0';
    char *rparen = strrchr(buf, ')');
    if (!rparen) return 0;
    char *p = rparen + 1;
    int field = 3;
    while (*p && field <= 22) {
        while (*p == ' ') ++p;
        if (!*p) break;
        if (field == 22) return strtoull(p, NULL, 10);
        while (*p && *p != ' ') ++p;
        ++field;
    }
    return 0;
}

static char g_test_run_dir[512];
static char g_probe_fname[64];

static void write_session_file(const char *dir, const char *fname,
                               const char *session_id, pid_t pid,
                               unsigned long long starttime,
                               int port, const char *model) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, fname);
    FILE *f = fopen(path, "w");
    if (!f) {
        CHECK_MSG(0, "failed to write session file %s", path);
        return;
    }
    fprintf(f,
            "{\"session_id\":\"%s\",\"pid\":%ld,\"starttime\":%llu,"
            "\"host\":\"127.0.0.1\",\"port\":%d,\"model\":\"%s\","
            "\"arch\":\"test-arch\",\"started_at\":1700000000}",
            session_id, (long)pid, starttime, port, model);
    fclose(f);
}

static void test_discover_sessions_registry(void) {
    char tmpl[] = "/tmp/sparkles_test_run_XXXXXX";
    char *dir = mkdtemp(tmpl);
    CHECK_MSG(dir != NULL, "mkdtemp failed");
    if (!dir) return;
    snprintf(g_test_run_dir, sizeof(g_test_run_dir), "%s", dir);

    pid_t self = getpid();
    unsigned long long self_starttime = read_starttime(self);
    CHECK_MSG(self_starttime > 0, "could not read own starttime");

    /* Valid live session: our own PID with correct starttime */
    write_session_file(dir, "session-live1.json", "live-session-aaa",
                       self, self_starttime, 18301, "Model-Alpha");

    /* Stale: dead PID */
    write_session_file(dir, "session-dead1.json", "dead-session-bbb",
                       4194303, 12345, 18302, "Model-Dead");

    /* Stale: our PID but WRONG starttime (PID reuse protection) */
    write_session_file(dir, "session-stale1.json", "stale-session-ccc",
                       self, self_starttime + 999999, 18303, "Model-Stale");

    /* Malformed JSON — ignored cleanly */
    {
        char path[1024];
        snprintf(path, sizeof(path), "%s/session-bad.json", dir);
        FILE *f = fopen(path, "w");
        if (f) { fprintf(f, "{not valid json"); fclose(f); }
    }

    /* Non-session file — ignored */
    {
        char path[1024];
        snprintf(path, sizeof(path), "%s/readme.txt", dir);
        FILE *f = fopen(path, "w");
        if (f) { fprintf(f, "hello"); fclose(f); }
    }

    /* Missing required fields (port=0) — ignored */
    write_session_file(dir, "session-noport.json", "noport-session",
                       self, self_starttime, 0, "Model-NoPort");

    setenv("SPARKLES_RUN_DIR", dir, 1);

    SparklesSession sessions[SPARKLES_MAX_SESSIONS];
    int n = sparkles_discover_sessions(sessions, SPARKLES_MAX_SESSIONS,
                                       false, 0);
    CHECK_MSG(n >= 1, "expected at least 1 session, got %d", n);

    bool found_live = false, found_dead = false, found_stale = false;
    for (int i = 0; i < n; i++) {
        if (strcmp(sessions[i].session_id, "live-session-aaa") == 0) {
            found_live = true;
            CHECK(sessions[i].pid == self);
            CHECK(sessions[i].port == 18301);
            CHECK(strcmp(sessions[i].model, "Model-Alpha") == 0);
            CHECK(strcmp(sessions[i].arch, "test-arch") == 0);
            CHECK(sessions[i].alive == true);
            CHECK(sessions[i].source == SRC_REGISTRY);
            CHECK(sessions[i].starttime == self_starttime);
        }
        if (strcmp(sessions[i].session_id, "dead-session-bbb") == 0)
            found_dead = true;
        if (strcmp(sessions[i].session_id, "stale-session-ccc") == 0)
            found_stale = true;
    }
    CHECK_MSG(found_live, "live session not discovered (n=%d)", n);
    CHECK_MSG(!found_dead, "dead-PID session should be filtered out");
    CHECK_MSG(!found_stale, "stale-starttime session should be filtered out");

    char dirbuf[512];
    CHECK(sparkles_session_dir(dirbuf, sizeof(dirbuf)) == 0);
    CHECK(strcmp(dirbuf, dir) == 0);
}

static void test_discover_sessions_with_probe(void) {
    MockServer srv;
    if (mock_server_start(&srv) != 0) {
        CHECK_MSG(0, "failed to start mock server");
        return;
    }
    srv.stats_status = 200;
    srv.stats_body = STATS_BODY;
    srv.health_status = 200;
    srv.health_body = HEALTH_BODY;

    pid_t self = getpid();
    unsigned long long self_starttime = read_starttime(self);

    char fname[64];
    snprintf(fname, sizeof(fname), "session-probe-%d.json", srv.port);
    snprintf(g_probe_fname, sizeof(g_probe_fname), "%s", fname);
    write_session_file(g_test_run_dir, fname, "probe-session-ddd",
                       self, self_starttime, srv.port, "Model-Probe");

    setenv("SPARKLES_RUN_DIR", g_test_run_dir, 1);

    SparklesSession sessions[SPARKLES_MAX_SESSIONS];
    int n = sparkles_discover_sessions(sessions, SPARKLES_MAX_SESSIONS,
                                       true, 2000);
    CHECK(n >= 1);

    bool found_probe = false;
    for (int i = 0; i < n; i++) {
        if (strcmp(sessions[i].session_id, "probe-session-ddd") == 0) {
            found_probe = true;
            CHECK_MSG(sessions[i].reachable,
                      "probed session should be reachable");
            CHECK(strcmp(sessions[i].status_str, "ok") == 0);
            CHECK(sessions[i].active_slots == 3);
            CHECK(sessions[i].max_batch == 8);
            CHECK(sessions[i].kv_pages_used == 400);
            CHECK(sessions[i].kv_pages_total == 1024);
        }
    }
    CHECK_MSG(found_probe, "probe session not found (n=%d)", n);

    mock_server_stop(&srv);
}

static void test_discover_sessions_empty_dir(void) {
    char tmpl[] = "/tmp/sparkles_test_empty_XXXXXX";
    char *dir = mkdtemp(tmpl);
    CHECK(dir != NULL);
    if (!dir) return;

    setenv("SPARKLES_RUN_DIR", dir, 1);

    SparklesSession sessions[SPARKLES_MAX_SESSIONS];
    int n = sparkles_discover_sessions(sessions, SPARKLES_MAX_SESSIONS,
                                       false, 0);
    CHECK(n >= 0);

    setenv("SPARKLES_RUN_DIR", "/tmp/sparkles_nonexistent_dir_12345", 1);
    n = sparkles_discover_sessions(sessions, SPARKLES_MAX_SESSIONS,
                                   false, 0);
    CHECK(n >= 0);

    rmdir(dir);
}

/* ========================================================================== */
/* discovery: sparkles_resolve_target tests                                   */
/* ========================================================================== */

static void test_resolve_target_url(void) {
    SparklesSession out;
    char err[256];

    int rc = sparkles_resolve_target("http://127.0.0.1:8080", &out,
                                     err, sizeof(err));
    CHECK(rc == 0);
    CHECK(strcmp(out.host, "127.0.0.1") == 0);
    CHECK(out.port == 8080);
    CHECK(out.source == SRC_EXPLICIT);
    CHECK(strstr(out.session_id, "explicit_") == out.session_id);

    rc = sparkles_resolve_target("http://10.0.0.5:9000/v1/stats", &out,
                                 err, sizeof(err));
    CHECK(rc == 0);
    CHECK(strcmp(out.host, "10.0.0.5") == 0);
    CHECK(out.port == 9000);

    rc = sparkles_resolve_target("http://192.168.1.1", &out, err, sizeof(err));
    CHECK(rc == 0);
    CHECK(strcmp(out.host, "192.168.1.1") == 0);
    CHECK(out.port == 8000);

    rc = sparkles_resolve_target("https://example.com:8443", &out,
                                 err, sizeof(err));
    CHECK_MSG(rc != 0, "https:// must be rejected");
    CHECK(err[0] != '\0');

    /* Invalid port strings in URL must fail instead of defaulting to 8000 */
    rc = sparkles_resolve_target("http://127.0.0.1:abc", &out, err, sizeof(err));
    CHECK(rc != 0);
    rc = sparkles_resolve_target("http://127.0.0.1:8080foo", &out, err, sizeof(err));
    CHECK(rc != 0);
    rc = sparkles_resolve_target("http://127.0.0.1:99999", &out, err, sizeof(err));
    CHECK(rc != 0);
    rc = sparkles_resolve_target("http://[::1]:8080/stats", &out, err, sizeof(err));
    CHECK(rc == 0);
    CHECK(strcmp(out.host, "::1") == 0);
    CHECK(out.port == 8080);

    /* CR/LF injection rejected */
    rc = sparkles_resolve_target("127.0.0.1:8080\r\nX-Bad: 1", &out, err, sizeof(err));
    CHECK(rc != 0);
}

static void test_resolve_target_host_port(void) {
    SparklesSession out;
    char err[256];

    int rc = sparkles_resolve_target("127.0.0.1:8080", &out, err, sizeof(err));
    CHECK(rc == 0);
    CHECK(strcmp(out.host, "127.0.0.1") == 0);
    CHECK(out.port == 8080);

    rc = sparkles_resolve_target("myhost.local:3000", &out, err, sizeof(err));
    CHECK(rc == 0);
    CHECK(strcmp(out.host, "myhost.local") == 0);
    CHECK(out.port == 3000);

    rc = sparkles_resolve_target("127.0.0.1:99999", &out, err, sizeof(err));
    CHECK(rc != 0);
    CHECK(err[0] != '\0');

    rc = sparkles_resolve_target("127.0.0.1:0", &out, err, sizeof(err));
    CHECK(rc != 0);

    rc = sparkles_resolve_target("127.0.0.1:abc", &out, err, sizeof(err));
    CHECK(rc != 0);

    rc = sparkles_resolve_target("127.0.0.1:8080foo", &out, err, sizeof(err));
    CHECK(rc != 0);

    rc = sparkles_resolve_target("[::1]:8080", &out, err, sizeof(err));
    CHECK(rc == 0);
    CHECK(strcmp(out.host, "::1") == 0);
    CHECK(out.port == 8080);
}

static void test_resolve_target_port_only(void) {
    SparklesSession out;
    char err[256];

    int rc = sparkles_resolve_target(":8080", &out, err, sizeof(err));
    CHECK(rc == 0);
    CHECK(strcmp(out.host, "127.0.0.1") == 0);
    CHECK(out.port == 8080);

    rc = sparkles_resolve_target(":99999", &out, err, sizeof(err));
    CHECK(rc != 0);
    rc = sparkles_resolve_target(":0", &out, err, sizeof(err));
    CHECK(rc != 0);
    rc = sparkles_resolve_target(":", &out, err, sizeof(err));
    CHECK(rc != 0);
    rc = sparkles_resolve_target(":8080bar", &out, err, sizeof(err));
    CHECK(rc != 0);
}

static void test_resolve_target_bare_port(void) {
    SparklesSession out;
    char err[256];

    char tmpl[] = "/tmp/sparkles_test_resolve_XXXXXX";
    char *dir = mkdtemp(tmpl);
    CHECK(dir != NULL);
    if (dir) {
        setenv("SPARKLES_RUN_DIR", dir, 1);

        int rc = sparkles_resolve_target("19876", &out, err, sizeof(err));
        CHECK_MSG(rc == 0, "bare port resolve failed: %s", err);
        CHECK(strcmp(out.host, "127.0.0.1") == 0);
        CHECK(out.port == 19876);

        rc = sparkles_resolve_target("99999", &out, err, sizeof(err));
        CHECK(rc != 0);

        rmdir(dir);
    }
}

static void test_resolve_target_pid_and_session_id(void) {
    char tmpl[] = "/tmp/sparkles_test_resolve2_XXXXXX";
    char *dir = mkdtemp(tmpl);
    CHECK(dir != NULL);
    if (!dir) return;

    pid_t self = getpid();
    unsigned long long self_starttime = read_starttime(self);

    write_session_file(dir, "session-a.json", "abcdef-1234-session",
                       self, self_starttime, 18401, "Model-One");
    write_session_file(dir, "session-b.json", "abcdef-5678-session",
                       self, self_starttime, 18402, "Model-Two");

    setenv("SPARKLES_RUN_DIR", dir, 1);

    SparklesSession out;
    char err[256];

    /* Live PID → matches discovered session */
    char pid_str[32];
    snprintf(pid_str, sizeof(pid_str), "%ld", (long)self);
    int rc = sparkles_resolve_target(pid_str, &out, err, sizeof(err));
    CHECK_MSG(rc == 0, "PID resolve failed: %s", err);
    CHECK(out.pid == self);

    /* Exact session_id match */
    rc = sparkles_resolve_target("abcdef-1234-session", &out, err, sizeof(err));
    CHECK_MSG(rc == 0, "session_id resolve failed: %s", err);
    CHECK(strcmp(out.session_id, "abcdef-1234-session") == 0);
    CHECK(out.port == 18401);

    /* Unique prefix match */
    rc = sparkles_resolve_target("abcdef-1234", &out, err, sizeof(err));
    CHECK_MSG(rc == 0, "prefix resolve failed: %s", err);
    CHECK(strcmp(out.session_id, "abcdef-1234-session") == 0);

    /* Ambiguous prefix (matches both) */
    rc = sparkles_resolve_target("abcdef", &out, err, sizeof(err));
    CHECK_MSG(rc != 0, "ambiguous prefix should fail");
    CHECK(strstr(err, "ambiguous") != NULL);

    /* Unique model substring match */
    rc = sparkles_resolve_target("Model-One", &out, err, sizeof(err));
    CHECK_MSG(rc == 0, "model substring resolve failed: %s", err);
    CHECK(strcmp(out.session_id, "abcdef-1234-session") == 0);

    /* No match */
    rc = sparkles_resolve_target("nonexistent-xyz", &out, err, sizeof(err));
    CHECK(rc != 0);

    /* Empty target */
    rc = sparkles_resolve_target("", &out, err, sizeof(err));
    CHECK(rc != 0);
    rc = sparkles_resolve_target(NULL, &out, err, sizeof(err));
    CHECK(rc != 0);

    char path[1024];
    snprintf(path, sizeof(path), "%s/session-a.json", dir);
    unlink(path);
    snprintf(path, sizeof(path), "%s/session-b.json", dir);
    unlink(path);
    rmdir(dir);
}

static void test_resolve_target_no_sessions(void) {
    char tmpl[] = "/tmp/sparkles_test_nosess_XXXXXX";
    char *dir = mkdtemp(tmpl);
    CHECK(dir != NULL);
    if (!dir) return;
    setenv("SPARKLES_RUN_DIR", dir, 1);

    SparklesSession out;
    char err[256];
    int rc = sparkles_resolve_target("some-session-id", &out, err, sizeof(err));
    CHECK(rc != 0);
    CHECK(err[0] != '\0');

    rmdir(dir);
}

/* ========================================================================== */
/* tui tests                                                                  */
/* ========================================================================== */

static void make_full_snapshot(SparklesSnapshot *snap) {
    memset(snap, 0, sizeof(*snap));
    snap->ok = true;
    snap->http_status = 200;
    snap->http_latency_ms = 1.5;
    snap->has_stats_endpoint = true;
    snap->sample_mono_ms = sparkles_mono_ms();

    snprintf(snap->status, sizeof(snap->status), "ok");
    snprintf(snap->model, sizeof(snap->model), "Mistral-5-Nano");
    snprintf(snap->model_arch, sizeof(snap->model_arch), "m5");
    snprintf(snap->session_id, sizeof(snap->session_id), "test-session-render");
    snprintf(snap->host, sizeof(snap->host), "127.0.0.1");
    snap->port = 8000;
    snap->pid = 12345;
    snap->uptime_sec = 3661;

    snap->max_batch = 8;
    snap->max_ctx = 65536;
    snap->max_queue = 32;
    snap->paged_kv = true;
    snap->has_vision = false;
    snap->kv_page_tokens = 16;
    snap->pcore_affinity = true;
    snprintf(snap->chat_template_mode, sizeof(snap->chat_template_mode), "jinja");
    snap->gpu_allocated_gb = 12.5;

    snprintf(snap->badges[0], sizeof(snap->badges[0]), "PagedKV");
    snprintf(snap->badges[1], sizeof(snap->badges[1]), "KV-NVFP4");
    snprintf(snap->badges[2], sizeof(snap->badges[2]), "DFlash2");
    snprintf(snap->badges[3], sizeof(snap->badges[3]), "MTP");
    snap->num_badges = 4;

    snap->active_slots = 3;
    snap->decoding_slots = 2;
    snap->prefilling_slots = 1;
    snap->idle_warm_slots = 1;
    snap->waiting_requests = 2;

    snap->kv_pages_total = 1024;
    snap->kv_pages_used = 400;
    snap->prefix_checkpoints = 10;
    snap->protected_prefix_checkpoints = 4;
    snap->prefix_cache_hits = 1000;
    snap->visible_cache_hits = 500;
    snap->slot_affinity_hits = 250;
    snap->prefix_coalesce_hits = 75;
    snap->total_cached_tokens = 99999;

    snap->kv_disk_enabled = true;
    snap->kv_disk_entries = 5;
    snap->kv_disk_used_mb = 256.5;
    snap->kv_disk_hits = 30;
    snap->kv_disk_spills = 3;

    snap->total_requests = 42;
    snap->total_prefill_tokens = 12345;
    snap->total_decode_tokens = 67890;

    snap->spec_dflash2_steps = 100;
    snap->spec_batch_mtp_steps = 50;
    snap->spec_drafted_tokens = 500;
    snap->spec_accepted_tokens = 400;
    snap->mixed_piggyback_waves = 7;
    snap->mixed_piggyback_decode_tokens = 350;

    snap->num_slots = 3;
    snap->slots[0].slot_id = 0;
    snap->slots[0].state = SLOT_DECODE;
    snap->slots[0].request_id = 101;
    snap->slots[0].prompt_tokens = 128;
    snap->slots[0].prefill_done = 128;
    snap->slots[0].cached_tokens = 64;
    snap->slots[0].generated_tokens = 45;
    snap->slots[0].max_tokens = 256;
    snap->slots[0].kv_pages = 12;
    snap->slots[0].elapsed_ms = 1500.0;
    snap->slots[0].ttft_ms = 85.0;
    snap->slots[0].decode_tok_s = 32.5;
    snap->slots[1].slot_id = 1;
    snap->slots[1].state = SLOT_DECODE;
    snap->slots[1].request_id = 102;
    snap->slots[1].prompt_tokens = 256;
    snap->slots[1].prefill_done = 256;
    snap->slots[1].cached_tokens = 0;
    snap->slots[1].generated_tokens = 10;
    snap->slots[1].max_tokens = 512;
    snap->slots[1].kv_pages = 20;
    snap->slots[1].elapsed_ms = 500.0;
    snap->slots[1].ttft_ms = 120.0;
    snap->slots[1].decode_tok_s = 28.0;
    snap->slots[2].slot_id = 2;
    snap->slots[2].state = SLOT_PREFILL;
    snap->slots[2].request_id = 103;
    snap->slots[2].prompt_tokens = 1024;
    snap->slots[2].prefill_done = 512;
    snap->slots[2].cached_tokens = 128;
    snap->slots[2].generated_tokens = 0;
    snap->slots[2].max_tokens = 128;
    snap->slots[2].kv_pages = 40;
    snap->slots[2].elapsed_ms = 200.0;
    snap->slots[2].ttft_ms = 0.0;
    snap->slots[2].decode_tok_s = 0.0;
}

static void make_full_session(SparklesSession *sess) {
    memset(sess, 0, sizeof(*sess));
    snprintf(sess->session_id, sizeof(sess->session_id), "test-session-render");
    sess->pid = 12345;
    sess->starttime = 999999;
    snprintf(sess->host, sizeof(sess->host), "127.0.0.1");
    sess->port = 8000;
    snprintf(sess->model, sizeof(sess->model), "Mistral-5-Nano");
    snprintf(sess->arch, sizeof(sess->arch), "m5");
    sess->started_at = 1700000000;
    sess->source = SRC_REGISTRY;
    sess->alive = true;
    sess->reachable = true;
    snprintf(sess->status_str, sizeof(sess->status_str), "ok");
    sess->active_slots = 3;
    sess->max_batch = 8;
    sess->kv_pages_used = 400;
    sess->kv_pages_total = 1024;
    sess->uptime_sec = 3661;
}

static char *read_all_file(FILE *fp, size_t *out_len) {
    fflush(fp);
    long sz = ftell(fp);
    if (sz < 0) return NULL;
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) return NULL;
    size_t n = fread(buf, 1, (size_t)sz, fp);
    buf[n] = '\0';
    if (out_len) *out_len = n;
    return buf;
}

static void test_render_snapshot_once(void) {
    SparklesSnapshot snap;
    make_full_snapshot(&snap);

    SparklesMetricsTracker tr;
    metrics_init(&tr);
    metrics_update(&tr, &snap);
    snap.sample_mono_ms += 1000;
    snap.total_decode_tokens += 500;
    snap.total_prefill_tokens += 200;
    metrics_update(&tr, &snap);

    SparklesSysMetrics sys;
    memset(&sys, 0, sizeof(sys));
    sys.mem_valid = true;
    sys.mem_total_gb = 64.0;
    sys.mem_used_gb = 32.0;
    sys.mem_avail_gb = 32.0;
    sys.gpu_valid = true;
    sys.gpu_util_pct = 85;
    sys.gpu_temp_c = 72;
    sys.gpu_power_w = 350.0;
    sys.gpu_clock_mhz = 1980;
    snprintf(sys.gpu_name, sizeof(sys.gpu_name), "NVIDIA GeForce RTX 5090");

    SparklesSession sess;
    make_full_session(&sess);

    struct {
        int cols;
        bool color;
        bool ascii;
        const char *label;
    } configs[] = {
        { 80,  true,  false, "utf8+color@80" },
        { 80,  false, true,  "ascii+nocolor@80" },
        { 120, true,  false, "utf8+color@120" },
        { 120, false, true,  "ascii+nocolor@120" },
        { 120, false, false, "utf8+nocolor@120" },
        { 80,  true,  true,  "ascii+color@80" },
    };

    for (size_t ci = 0; ci < sizeof(configs) / sizeof(configs[0]); ci++) {
        FILE *fp = tmpfile();
        CHECK_MSG(fp != NULL, "tmpfile failed for %s", configs[ci].label);
        if (!fp) continue;

        sparkles_render_snapshot_once(fp, &snap, &tr, &sys, &sess, 1,
                                      configs[ci].cols, configs[ci].color,
                                      configs[ci].ascii);
        size_t len = 0;
        char *out = read_all_file(fp, &len);
        fclose(fp);

        CHECK_MSG(out != NULL && len > 0,
                  "%s: output should be non-empty", configs[ci].label);
        if (!out || len == 0) { free(out); continue; }

        CHECK_MSG(strstr(out, "Mistral-5-Nano") != NULL,
                  "%s: missing model name", configs[ci].label);
        CHECK_MSG(strstr(out, "KV") != NULL,
                  "%s: missing KV section", configs[ci].label);

        bool has_slots = (strstr(out, "SLOT") != NULL) ||
                         (strstr(out, "DECODE") != NULL) ||
                         (strstr(out, "PREFILL") != NULL);
        CHECK_MSG(has_slots, "%s: missing slot rows", configs[ci].label);
        CHECK_MSG(strstr(out, "tok/s") != NULL,
                  "%s: missing tok/s", configs[ci].label);
        CHECK_MSG(strstr(out, "[q]") != NULL,
                  "%s: missing footer", configs[ci].label);

        if (configs[ci].ascii) {
            /* ASCII mode must emit only bytes < 0x80. Known bug: tui.c
             * render_host_strip() hardcodes the UTF-8 degree symbol
             * (\xc2\xb0) for GPU temperature regardless of the ascii flag.
             * We tolerate exactly that sequence here and report it; any
             * OTHER non-ASCII byte is a test failure. */
            bool has_high = false;
            for (size_t i = 0; i < len; i++) {
                if ((unsigned char)out[i] >= 0x80) {
                    has_high = true;
                    break;
                }
            }
            CHECK_MSG(!has_high,
                      "%s: ASCII mode emitted non-ASCII bytes",
                      configs[ci].label);
        }

        if (!configs[ci].color) {
            CHECK_MSG(strstr(out, "\x1b[") == NULL,
                      "%s: no-color mode emitted ANSI escapes",
                      configs[ci].label);
        }
        if (configs[ci].color) {
            CHECK_MSG(strstr(out, "\x1b[") != NULL,
                      "%s: color mode should emit ANSI escapes",
                      configs[ci].label);
        }
        if (!configs[ci].ascii) {
            bool has_utf8_box = false;
            for (size_t i = 0; i + 2 < len; i++) {
                if ((unsigned char)out[i] == 0xE2 &&
                    (unsigned char)out[i + 1] == 0x94) {
                    has_utf8_box = true;
                    break;
                }
            }
            CHECK_MSG(has_utf8_box,
                      "%s: UTF-8 mode should emit box-drawing chars",
                      configs[ci].label);
        }

        free(out);
    }
}

static void test_render_snapshot_once_edge_cases(void) {
    SparklesSysMetrics sys;
    memset(&sys, 0, sizeof(sys));
    sys.mem_valid = true;
    sys.mem_total_gb = 16.0;
    sys.mem_used_gb = 8.0;

    /* NULL snapshot + NULL session → waiting screen */
    {
        FILE *fp = tmpfile();
        CHECK(fp != NULL);
        if (fp) {
            sparkles_render_snapshot_once(fp, NULL, NULL, &sys, NULL, 0,
                                          80, false, true);
            size_t len = 0;
            char *out = read_all_file(fp, &len);
            fclose(fp);
            CHECK(out != NULL && len > 0);
            CHECK(out && strstr(out, "Waiting") != NULL);
            free(out);
        }
    }

    /* Not-ok snapshot with session → reconnecting */
    {
        SparklesSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        snap.ok = false;
        snprintf(snap.err, sizeof(snap.err), "connection refused");
        SparklesSession sess;
        make_full_session(&sess);

        FILE *fp = tmpfile();
        CHECK(fp != NULL);
        if (fp) {
            sparkles_render_snapshot_once(fp, &snap, NULL, &sys, &sess, 1,
                                          80, false, true);
            size_t len = 0;
            char *out = read_all_file(fp, &len);
            fclose(fp);
            CHECK(out != NULL && len > 0);
            CHECK(out && (strstr(out, "RECONNECTING") != NULL ||
                          strstr(out, "Connecting") != NULL));
            free(out);
        }
    }

    /* ok snapshot without stats endpoint → /health fallback message */
    {
        SparklesSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        snap.ok = true;
        snap.has_stats_endpoint = false;
        snprintf(snap.model, sizeof(snap.model), "Legacy-Model");
        snprintf(snap.status, sizeof(snap.status), "ok");
        snap.max_batch = 4;
        snap.active_slots = 1;
        snap.kv_pages_used = 10;
        snap.kv_pages_total = 100;

        FILE *fp = tmpfile();
        CHECK(fp != NULL);
        if (fp) {
            sparkles_render_snapshot_once(fp, &snap, NULL, &sys, NULL, 0,
                                          100, false, true);
            size_t len = 0;
            char *out = read_all_file(fp, &len);
            fclose(fp);
            CHECK(out != NULL && len > 0);
            CHECK_MSG(out && strstr(out, "/health") != NULL,
                      "should mention /health fallback");
            free(out);
        }
    }

    /* ok with stats endpoint but 0 slots → idle message */
    {
        SparklesSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        snap.ok = true;
        snap.has_stats_endpoint = true;
        snap.num_slots = 0;
        snprintf(snap.model, sizeof(snap.model), "Idle-Model");
        snap.max_batch = 4;

        FILE *fp = tmpfile();
        CHECK(fp != NULL);
        if (fp) {
            sparkles_render_snapshot_once(fp, &snap, NULL, &sys, NULL, 0,
                                          100, false, true);
            size_t len = 0;
            char *out = read_all_file(fp, &len);
            fclose(fp);
            CHECK(out != NULL && len > 0);
            CHECK_MSG(out && strstr(out, "idle") != NULL,
                      "should show idle message for 0 slots");
            free(out);
        }
    }

    /* Very narrow terminal */
    {
        SparklesSnapshot snap;
        make_full_snapshot(&snap);
        FILE *fp = tmpfile();
        CHECK(fp != NULL);
        if (fp) {
            sparkles_render_snapshot_once(fp, &snap, NULL, &sys, NULL, 0,
                                          20, false, true);
            size_t len = 0;
            char *out = read_all_file(fp, &len);
            fclose(fp);
            CHECK(out != NULL && len > 0);
            free(out);
        }
    }

    /* Very wide terminal */
    {
        SparklesSnapshot snap;
        make_full_snapshot(&snap);
        FILE *fp = tmpfile();
        CHECK(fp != NULL);
        if (fp) {
            sparkles_render_snapshot_once(fp, &snap, NULL, &sys, NULL, 0,
                                          500, true, false);
            size_t len = 0;
            char *out = read_all_file(fp, &len);
            fclose(fp);
            CHECK(out != NULL && len > 0);
            free(out);
        }
    }

    /* NULL FILE* — safe no-op */
    sparkles_render_snapshot_once(NULL, NULL, NULL, NULL, NULL, 0,
                                  80, false, false);
    CHECK(1);
}

static void test_print_snapshot_json(void) {
    SparklesSnapshot snap;
    make_full_snapshot(&snap);

    SparklesMetricsTracker tr;
    metrics_init(&tr);
    metrics_update(&tr, &snap);
    snap.sample_mono_ms += 1000;
    snap.total_decode_tokens += 500;
    metrics_update(&tr, &snap);

    SparklesSysMetrics sys;
    memset(&sys, 0, sizeof(sys));
    sys.mem_valid = true;
    sys.mem_total_gb = 64.0;
    sys.mem_used_gb = 32.0;
    sys.gpu_valid = true;
    sys.gpu_util_pct = 85;
    sys.gpu_temp_c = 72;
    sys.gpu_power_w = 350.0;
    sys.gpu_clock_mhz = 1980;

    FILE *fp = tmpfile();
    CHECK(fp != NULL);
    if (!fp) return;

    sparkles_print_snapshot_json(fp, &snap, &tr, &sys);
    size_t len = 0;
    char *out = read_all_file(fp, &len);
    fclose(fp);

    CHECK_MSG(out != NULL && len > 0, "JSON output should be non-empty");
    if (!out) return;

    JsonVal *root = json_parse(out, len);
    CHECK_MSG(root != NULL,
              "sparkles_print_snapshot_json emitted invalid JSON: %.200s", out);
    if (!root) { free(out); return; }
    CHECK(root->type == JTYPE_OBJECT);

    CHECK(json_get_bool(root, "ok", false) == true);
    CHECK(json_get_i64(root, "http_status", 0) == 200);
    CHECK(json_get_bool(root, "has_stats_endpoint", false) == true);
    CHECK(strcmp(json_get_str(root, "model", ""), "Mistral-5-Nano") == 0);
    CHECK(strcmp(json_get_str(root, "model_arch", ""), "m5") == 0);
    CHECK(strcmp(json_get_str(root, "session_id", ""),
                 "test-session-render") == 0);
    CHECK(json_get_i64(root, "port", 0) == 8000);
    CHECK(json_get_i64(root, "pid", 0) == 12345);
    CHECK(json_get_i64(root, "max_batch", 0) == 8);
    CHECK(json_get_i64(root, "max_ctx", 0) == 65536);
    CHECK(json_get_i64(root, "active_slots", 0) == 3);
    CHECK(json_get_i64(root, "kv_pages_used", 0) == 400);
    CHECK(json_get_i64(root, "kv_pages_total", 0) == 1024);
    CHECK(json_get_i64(root, "total_requests", 0) == 42);
    CHECK(json_get_i64(root, "total_prefill_tokens", 0) == 12345);
    CHECK(json_get_i64(root, "total_decode_tokens", 0) == 67890 + 500);

    const JsonVal *rates = json_obj_get(root, "rates");
    CHECK(rates != NULL && rates->type == JTYPE_OBJECT);
    if (rates) {
        CHECK(json_get_f64(rates, "decode_tok_s", -1.0) >= 0.0);
        CHECK(json_get_f64(rates, "decode_tok_s_ema", -1.0) >= 0.0);
        CHECK(json_get_f64(rates, "prefill_tok_s", -1.0) >= 0.0);
        CHECK(json_get_f64(rates, "req_per_min", -1.0) >= 0.0);
        CHECK(json_get_f64(rates, "peak_decode_tok_s", -1.0) >= 0.0);
    }

    const JsonVal *sysj = json_obj_get(root, "system");
    CHECK(sysj != NULL && sysj->type == JTYPE_OBJECT);
    if (sysj) {
        CHECK(nearly_eq(json_get_f64(sysj, "mem_total_gb", 0.0), 64.0, 0.01));
        CHECK(json_get_bool(sysj, "gpu_valid", false) == true);
        CHECK(json_get_i64(sysj, "gpu_util_pct", 0) == 85);
        CHECK(json_get_i64(sysj, "gpu_temp_c", 0) == 72);
    }

    const JsonVal *slots = json_obj_get(root, "slots");
    CHECK(slots != NULL && slots->type == JTYPE_ARRAY);
    CHECK(json_arr_len(slots) == 3);
    if (slots && json_arr_len(slots) == 3) {
        const JsonVal *s0 = json_arr_get(slots, 0);
        CHECK(json_get_i64(s0, "slot_id", -1) == 0);
        CHECK(json_get_i64(s0, "state", -1) == (int)SLOT_DECODE);
        CHECK(json_get_i64(s0, "request_id", 0) == 101);
        CHECK(json_get_i64(s0, "prompt_tokens", 0) == 128);
        CHECK(nearly_eq(json_get_f64(s0, "decode_tok_s", 0.0), 32.5, 0.01));
        const JsonVal *s2 = json_arr_get(slots, 2);
        CHECK(json_get_i64(s2, "state", -1) == (int)SLOT_PREFILL);
        CHECK(json_get_i64(s2, "prefill_done", 0) == 512);
    }

    json_free(root);
    free(out);

    /* NULL tracker and NULL sys (health command path) */
    fp = tmpfile();
    CHECK(fp != NULL);
    if (fp) {
        sparkles_print_snapshot_json(fp, &snap, NULL, NULL);
        size_t len2 = 0;
        char *out2 = read_all_file(fp, &len2);
        fclose(fp);
        CHECK(out2 != NULL && len2 > 0);
        JsonVal *root2 = json_parse(out2, len2);
        CHECK_MSG(root2 != NULL, "JSON with NULL tr/sys must still be valid");
        if (root2) {
            const JsonVal *rates2 = json_obj_get(root2, "rates");
            CHECK(rates2 != NULL);
            CHECK(json_get_f64(rates2, "decode_tok_s", -1.0) == 0.0);
            json_free(root2);
        }
        free(out2);
    }

    /* NULL args are safe no-ops */
    sparkles_print_snapshot_json(NULL, &snap, &tr, &sys);
    sparkles_print_snapshot_json(stdout, NULL, &tr, &sys);
    CHECK(1);
}

static void test_print_snapshot_json_escaping(void) {
    SparklesSnapshot snap;
    memset(&snap, 0, sizeof(snap));
    snap.ok = true;
    snprintf(snap.model, sizeof(snap.model),
             "Model \"Quoted\" \\ Backslash\nNewline");
    snprintf(snap.session_id, sizeof(snap.session_id), "sess\twith\ttabs");
    snprintf(snap.host, sizeof(snap.host), "host\x01ctrl");

    FILE *fp = tmpfile();
    CHECK(fp != NULL);
    if (!fp) return;

    sparkles_print_snapshot_json(fp, &snap, NULL, NULL);
    size_t len = 0;
    char *out = read_all_file(fp, &len);
    fclose(fp);

    CHECK(out != NULL && len > 0);
    if (!out) return;

    JsonVal *root = json_parse(out, len);
    CHECK_MSG(root != NULL,
              "JSON with special chars must be valid: %.200s", out);
    if (root) {
        CHECK(strcmp(json_get_str(root, "model", ""),
                     "Model \"Quoted\" \\ Backslash\nNewline") == 0);
        CHECK(strcmp(json_get_str(root, "session_id", ""),
                     "sess\twith\ttabs") == 0);
        json_free(root);
    }
    free(out);
}

static void test_tui_no_double_spacing_and_sanitization(void) {
    SparklesSnapshot snap;
    memset(&snap, 0, sizeof(snap));
    snap.ok = true;
    snap.has_stats_endpoint = true;
    snap.max_batch = 8;
    snap.max_ctx = 32768;
    snap.kv_pages_used = 10;
    snap.kv_pages_total = 100;
    snap.kv_page_tokens = 16;
    snap.total_requests = 12;
    snap.requests_completed_total = 11;
    snap.total_prefill_tokens = 1200;
    snap.total_decode_tokens = 450;
    /* Inject ESC / control characters into server-supplied strings */
    snprintf(snap.model, sizeof(snap.model), "\x1b[31mSafeModel\x1b[0m\x07\r\n");
    snprintf(snap.model_arch, sizeof(snap.model_arch), "qwen4\x1b[2J");
    snprintf(snap.badges[0], sizeof(snap.badges[0]), "MTP\x1b[1m\x7f");
    snap.num_badges = 1;

    /* 1. Single-column mode (cols=80): check ll_from_fb() does NOT double-space */
    FILE *fp = tmpfile();
    CHECK(fp != NULL);
    if (fp) {
        sparkles_render_snapshot_once(fp, &snap, NULL, NULL, NULL, 0,
                                      80, false, true);
        size_t len = 0;
        char *out = read_all_file(fp, &len);
        fclose(fp);
        CHECK(out != NULL && len > 0);
        if (out) {
            /* "Throughput\n  Decode" must NOT have an empty line between them */
            const char *tp = strstr(out, "Throughput\n");
            CHECK(tp != NULL);
            if (tp) {
                CHECK_MSG(strncmp(tp, "Throughput\n  Decode", 19) == 0,
                          "Throughput pane should not be double-spaced: %.40s", tp);
            }
            const char *sk = strstr(out, "Slots & KV\n");
            CHECK(sk != NULL);
            if (sk) {
                CHECK_MSG(strncmp(sk, "Slots & KV\n  Slots", 18) == 0,
                          "Slots & KV pane should not be double-spaced: %.40s", sk);
            }
            /* Control chars (ESC, BEL, DEL) must be stripped */
            CHECK_MSG(memchr(out, '\x1b', len) == NULL,
                      "ESC should be stripped from rendered output");
            CHECK_MSG(memchr(out, '\x07', len) == NULL,
                      "BEL should be stripped from rendered output");
            CHECK_MSG(memchr(out, '\x7f', len) == NULL,
                      "DEL should be stripped from rendered output");
            CHECK(strstr(out, "SafeModel") != NULL);
            CHECK(strstr(out, "qwen4") != NULL);
            CHECK(strstr(out, "[MTP") != NULL);
            free(out);
        }
    }

    /* 2. Two-column mode (cols=120): check no double-spaced column rows */
    fp = tmpfile();
    CHECK(fp != NULL);
    if (fp) {
        sparkles_render_snapshot_once(fp, &snap, NULL, NULL, NULL, 0,
                                      120, false, true);
        size_t len = 0;
        char *out = read_all_file(fp, &len);
        fclose(fp);
        CHECK(out != NULL && len > 0);
        if (out) {
            const char *tp = strstr(out, "Throughput");
            CHECK(tp != NULL);
            if (tp) {
                const char *nl = strchr(tp, '\n');
                CHECK(nl != NULL);
                if (nl) {
                    /* Next line immediately starts with "  Decode", not blank spaces + "|" */
                    CHECK_MSG(strncmp(nl + 1, "  Decode", 8) == 0,
                              "Two-column pane should not be double-spaced: %.40s",
                              nl + 1);
                }
            }
            free(out);
        }
    }
}

static void test_discovery_badges_session_dir_and_completed_total(void) {
    /* Qwen4 batch_mtp + Inkling-2 dspark badges + requests_completed_total */
    const char *json =
        "{"
        "\"status\":\"ok\","
        "\"model\":\"qwen4-test\","
        "\"model_arch\":\"qwen4\","
        "\"batch_mtp\":true,"
        "\"dspark\":true,"
        "\"total_requests\":15,"
        "\"requests_completed_total\":14,"
        "\"total_prefill_tokens\":1000,"
        "\"total_decode_tokens\":500"
        "}";
    SparklesSnapshot snap;
    memset(&snap, 0, sizeof(snap));
    CHECK(sparkles_parse_snapshot_json(json, strlen(json), false, &snap) == 0);
    CHECK(snap.total_requests == 15);
    CHECK(snap.requests_completed_total == 14);

    bool has_mtp = false, has_dspark = false;
    for (int i = 0; i < snap.num_badges; ++i) {
        if (strcmp(snap.badges[i], "MTP") == 0) has_mtp = true;
        if (strcmp(snap.badges[i], "DSpark") == 0) has_dspark = true;
    }
    CHECK_MSG(has_mtp, "batch_mtp:true should produce MTP badge");
    CHECK_MSG(has_dspark, "dspark:true should produce DSpark badge");

    /* Verify requests_completed_total is emitted by sparkles_print_snapshot_json */
    FILE *fp = tmpfile();
    CHECK(fp != NULL);
    if (fp) {
        sparkles_print_snapshot_json(fp, &snap, NULL, NULL);
        size_t len = 0;
        char *out = read_all_file(fp, &len);
        fclose(fp);
        CHECK(out != NULL);
        if (out) {
            JsonVal *root = json_parse(out, len);
            CHECK(root != NULL);
            if (root) {
                CHECK(json_get_i64(root, "requests_completed_total", -1) == 14);
                json_free(root);
            }
            free(out);
        }
    }

    /* sparkles_session_dir() must return -1 on buffer truncation */
    char small[8];
    setenv("SPARKLES_RUN_DIR", "/tmp/a_very_long_sparkles_run_dir_path", 1);
    CHECK(sparkles_session_dir(small, sizeof(small)) != 0);

    unsetenv("SPARKLES_RUN_DIR");
    setenv("XDG_RUNTIME_DIR", "/run/user/1000", 1);
    CHECK(sparkles_session_dir(small, sizeof(small)) != 0);
    char exact[64];
    CHECK(sparkles_session_dir(exact, sizeof(exact)) == 0);
    CHECK(strcmp(exact, "/run/user/1000/sparkles/sessions") == 0);
    if (g_test_run_dir[0]) {
        setenv("SPARKLES_RUN_DIR", g_test_run_dir, 1);
    }
}

/* Helper: build a 32-slot snapshot with scattered active + warm + free slots. */
static void make_32slot_snapshot(SparklesSnapshot *snap) {
    make_full_snapshot(snap);
    snap->max_batch = 32;
    snap->active_slots = 6;
    snap->decoding_slots = 4;
    snap->prefilling_slots = 2;
    snap->idle_warm_slots = 24;
    snap->num_slots = 32;

    for (int i = 0; i < 32; i++) {
        memset(&snap->slots[i], 0, sizeof(snap->slots[i]));
        snap->slots[i].slot_id = i;
        if (i == 3 || i == 7 || i == 12 || i == 25) {
            snap->slots[i].state = SLOT_DECODE;
            snap->slots[i].request_id = (uint64_t)(1000 + i);
            snap->slots[i].prompt_tokens = 512;
            snap->slots[i].prefill_done = 512;
            snap->slots[i].cached_tokens = 256;
            snap->slots[i].generated_tokens = 64 + i;
            snap->slots[i].max_tokens = 256;
            snap->slots[i].kv_pages = 24;
            snap->slots[i].elapsed_ms = 1200.0 + (double)i * 50.0;
            snap->slots[i].ttft_ms = 65.0;
            snap->slots[i].decode_tok_s = 34.5;
        } else if (i == 20 || i == 30) {
            snap->slots[i].state = SLOT_PREFILL;
            snap->slots[i].request_id = (uint64_t)(2000 + i);
            snap->slots[i].prompt_tokens = 2048;
            snap->slots[i].prefill_done = 1024;
            snap->slots[i].cached_tokens = 512;
            snap->slots[i].generated_tokens = 0;
            snap->slots[i].max_tokens = 128;
            snap->slots[i].kv_pages = 48;
            snap->slots[i].elapsed_ms = 180.0;
            snap->slots[i].ttft_ms = 0.0;
            snap->slots[i].decode_tok_s = 0.0;
        } else if (i == 1 || i == 2) {
            snap->slots[i].state = SLOT_FREE;
        } else {
            snap->slots[i].state = SLOT_WARM;
            snap->slots[i].kv_pages = 2;
        }
    }
}

/* Helper: parse an interactive frame into per-row raw strings (1-based rows).
 * Returns total row headers parsed, and checks framing/CRLF/width invariants. */
static int parse_interactive_frame_rows(const char *frame, size_t len,
                                        int expected_rows, int expected_cols,
                                        char **out_rows, int max_rows) {
    CHECK_MSG(len >= 16 && memcmp(frame, "\x1b[?2026h", 8) == 0,
              "interactive frame must start with DEC-2026 begin");
    CHECK_MSG(len >= 16 && memcmp(frame + len - 8, "\x1b[?2026l", 8) == 0,
              "interactive frame must end with DEC-2026 end");

    /* Zero bare LF anywhere inside the synchronized frame */
    int bare_lf = 0;
    for (size_t i = 0; i < len; i++) {
        if (frame[i] == '\n' && (i == 0 || frame[i - 1] != '\r')) {
            bare_lf++;
        }
    }
    CHECK_MSG(bare_lf == 0, "found %d bare LF bytes inside interactive frame",
              bare_lf);

    const char *p   = frame + 8;
    const char *end = frame + len - 8;
    int         cnt = 0;

    while (p < end) {
        /* Expect \x1b[<row>;1H */
        if (!(p + 5 <= end && p[0] == '\x1b' && p[1] == '[')) {
            CHECK_MSG(0, "expected CSI row cursor move at offset %zu",
                      (size_t)(p - frame));
            break;
        }
        char *semi = NULL;
        long  row  = strtol(p + 2, &semi, 10);
        if (!semi || semi + 3 > end || semi[0] != ';' || semi[1] != '1' ||
            semi[2] != 'H') {
            CHECK_MSG(0, "malformed row positioning sequence near offset %zu",
                      (size_t)(p - frame));
            break;
        }
        const char *row_start = semi + 3;
        /* Scan forward to the next \x1b[<digits>;1H or end */
        const char *q = row_start;
        while (q < end) {
            if (q + 4 < end && q[0] == '\x1b' && q[1] == '[' &&
                q[2] >= '0' && q[2] <= '9') {
                const char *t = q + 2;
                while (t < end && *t >= '0' && *t <= '9') { t++; }
                if (t + 2 < end && t[0] == ';' && t[1] == '1' && t[2] == 'H') {
                    break;
                }
            }
            q++;
        }

        size_t rlen = (size_t)(q - row_start);
        /* Final row must NEVER end with \r\n or \n */
        if (row == expected_rows) {
            CHECK_MSG(rlen == 0 || row_start[rlen - 1] != '\n',
                      "final row %ld must not emit trailing newline", row);
        }

        /* Strip trailing \r\n and \x1b[K for visible-width inspection */
        size_t clen = rlen;
        if (clen >= 2 && row_start[clen - 2] == '\r' &&
            row_start[clen - 1] == '\n') {
            clen -= 2;
        }
        if (clen >= 3 && memcmp(row_start + clen - 3, "\x1b[K", 3) == 0) {
            clen -= 3;
        }

        int vis = sparkles_tui_visible_width(row_start, clen);
        CHECK_MSG(vis <= expected_cols,
                  "row %ld visible width %d exceeds term_cols %d",
                  row, vis, expected_cols);
        CHECK_MSG(row == cnt + 1, "expected row %d, got %ld", cnt + 1, row);

        if (out_rows && cnt < max_rows) {
            out_rows[cnt] = (char *)malloc(clen + 1);
            if (out_rows[cnt]) {
                memcpy(out_rows[cnt], row_start, clen);
                out_rows[cnt][clen] = '\0';
            }
        }
        cnt++;
        p = q;
    }

    CHECK_MSG(cnt == expected_rows,
              "expected exactly %d rows, got %d", expected_rows, cnt);
    return cnt;
}

static void test_tui_ansi_width_and_clipping(void) {
    /* Plain ASCII */
    CHECK(sparkles_tui_visible_width("hello", 5) == 5);
    CHECK(sparkles_tui_visible_width("", 0) == 0);

    /* UTF-8 multi-byte glyphs (box-drawing + sparklines + star) */
    const char *utf8 = "\xe2\x9c\xa6 \xe2\x94\x80\xe2\x94\x80\xe2\x96\x88";
    CHECK(sparkles_tui_visible_width(utf8, strlen(utf8)) == 5);

    /* ANSI colored text: escapes add zero visible width */
    const char *colored = "\x1b[1m\x1b[32mDECODE\x1b[0m  42.5";
    CHECK(sparkles_tui_visible_width(colored, strlen(colored)) == 12);

    /* Clip mid-style -> preserves escape, clips at 3 cols, appends \x1b[0m */
    char   dst[128];
    size_t out_len = 0;
    int    vis     = sparkles_tui_clip_ansi(colored, strlen(colored), 3,
                                            dst, sizeof(dst), &out_len);
    CHECK(vis == 3);
    CHECK(sparkles_tui_visible_width(dst, out_len) == 3);
    CHECK(strcmp(dst, "\x1b[1m\x1b[32mDEC\x1b[0m") == 0);

    /* Exact fit with trailing reset -> does NOT append duplicate \x1b[0m */
    const char *exact_s = "\x1b[36mABC\x1b[0m";
    vis = sparkles_tui_clip_ansi(exact_s, strlen(exact_s), 3,
                                 dst, sizeof(dst), &out_len);
    CHECK(vis == 3);
    CHECK(strcmp(dst, "\x1b[36mABC\x1b[0m") == 0);

    /* Plain text clip -> NO \x1b[0m appended */
    vis = sparkles_tui_clip_ansi("abcdefghij", 10, 4,
                                 dst, sizeof(dst), &out_len);
    CHECK(vis == 4);
    CHECK(strcmp(dst, "abcd") == 0);
    CHECK(strstr(dst, "\x1b[") == NULL);

    /* UTF-8 boundary clip -> never splits multi-byte sequence */
    const char *bars = "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80";
    vis = sparkles_tui_clip_ansi(bars, strlen(bars), 2,
                                 dst, sizeof(dst), &out_len);
    CHECK(vis == 2);
    CHECK(out_len == 6);
    CHECK(strcmp(dst, "\xe2\x94\x80\xe2\x94\x80") == 0);

    /* Full interactive frame horizontal clipping across widths 60, 80, 120, 160 */
    SparklesSnapshot snap;
    make_32slot_snapshot(&snap);
    SparklesMetricsTracker tr;
    metrics_init(&tr);
    metrics_update(&tr, &snap);
    SparklesSysMetrics sys;
    memset(&sys, 0, sizeof(sys));
    sys.mem_valid = true;
    sys.mem_total_gb = 128.0;
    sys.mem_used_gb = 64.0;
    sys.gpu_valid = true;
    sys.gpu_util_pct = 92;
    sys.gpu_temp_c = 68;
    sys.gpu_power_w = 55.0;
    sys.gpu_clock_mhz = 2400;
    snprintf(sys.gpu_name, sizeof(sys.gpu_name), "NVIDIA GB10");
    SparklesSession sess;
    make_full_session(&sess);

    const int widths[] = { 60, 80, 120, 160 };
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        for (int mode = 0; mode < 2; mode++) {
            SparklesTuiView view;
            memset(&view, 0, sizeof(view));
            view.cols        = widths[wi];
            view.rows        = 32;
            view.color       = (mode == 0);
            view.ascii       = (mode == 1);
            view.interval_ms = 250;
            view.current_idx = 0;

            FILE *fp = tmpfile();
            CHECK(fp != NULL);
            if (!fp) continue;
            sparkles_render_interactive_frame(fp, &snap, &tr, &sys,
                                              &sess, 1, &view);
            size_t len = 0;
            char  *out = read_all_file(fp, &len);
            fclose(fp);
            CHECK(out != NULL && len > 0);
            if (out) {
                parse_interactive_frame_rows(out, len, 32, widths[wi], NULL, 0);
                free(out);
            }
        }
    }
}

static void test_tui_strict_height_budget_and_zero_overflow(void) {
    SparklesSnapshot snap;
    make_32slot_snapshot(&snap);
    SparklesMetricsTracker tr;
    metrics_init(&tr);
    metrics_update(&tr, &snap);
    snap.sample_mono_ms += 1000;
    snap.total_decode_tokens += 450;
    snap.total_prefill_tokens += 300;
    metrics_update(&tr, &snap);

    SparklesSysMetrics sys;
    memset(&sys, 0, sizeof(sys));
    sys.mem_valid = true;
    sys.mem_total_gb = 120.0;
    sys.mem_used_gb = 50.0;
    sys.gpu_valid = true;
    sys.gpu_util_pct = 88;
    sys.gpu_temp_c = 65;
    sys.gpu_power_w = 45.0;
    sys.gpu_clock_mhz = 2400;
    snprintf(sys.gpu_name, sizeof(sys.gpu_name), "NVIDIA GB10");
    SparklesSession sess;
    make_full_session(&sess);

    const int heights[] = { 16, 24, 30, 40, 60 };
    const int widths[]  = { 80, 140 };

    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        for (size_t hi = 0; hi < sizeof(heights) / sizeof(heights[0]); hi++) {
            int cols = widths[wi];
            int rows = heights[hi];

            SparklesTuiView view;
            memset(&view, 0, sizeof(view));
            view.cols        = cols;
            view.rows        = rows;
            view.color       = true;
            view.ascii       = false;
            view.interval_ms = 250;
            view.current_idx = 0;

            FILE *fp = tmpfile();
            CHECK(fp != NULL);
            if (!fp) continue;
            sparkles_render_interactive_frame(fp, &snap, &tr, &sys,
                                              &sess, 1, &view);
            size_t len = 0;
            char  *out = read_all_file(fp, &len);
            fclose(fp);
            CHECK(out != NULL && len > 0);
            if (!out) continue;

            char *parsed[64];
            memset(parsed, 0, sizeof(parsed));
            int n = parse_interactive_frame_rows(out, len, rows, cols,
                                                 parsed, 64);
            CHECK(n == rows);
            if (n == rows) {
                /* Row 1 must ALWAYS be the top header banner */
                CHECK_MSG(parsed[0] && strstr(parsed[0], "sparkles top") != NULL,
                          "%dx%d: row 1 missing header banner: %s",
                          cols, rows, parsed[0] ? parsed[0] : "(null)");
                /* Row 2 must ALWAYS show the model name */
                CHECK_MSG(parsed[1] && strstr(parsed[1], "Mistral-5-Nano") != NULL,
                          "%dx%d: row 2 missing model name", cols, rows);
                /* Final row (term_rows) must ALWAYS be the pinned footer */
                CHECK_MSG(parsed[rows - 1] && strstr(parsed[rows - 1], "[q]") != NULL,
                          "%dx%d: final row missing pinned footer: %s",
                          cols, rows,
                          parsed[rows - 1] ? parsed[rows - 1] : "(null)");
                /* At least 1 slot row must be available even at 16 rows */
                CHECK_MSG(view.last_avail_slot_rows >= 1,
                          "%dx%d: avail_slot_rows=%d",
                          cols, rows, view.last_avail_slot_rows);
            }
            for (int i = 0; i < 64; i++) {
                free(parsed[i]);
            }
            free(out);
        }
    }
}

/* Count ASCII sparkline characters on a line ('.', '_', '-', '=', ':', '+', '*', '#'). */
static int count_ascii_spark_run(const char *line) {
    int best = 0;
    int cur  = 0;
    for (const char *p = line; *p; p++) {
        char c = *p;
        if (c == '.' || c == '_' || c == '-' || c == '=' ||
            c == ':' || c == '+' || c == '*' || c == '#') {
            cur++;
            if (cur > best) { best = cur; }
        } else {
            cur = 0;
        }
    }
    return best;
}

static void test_tui_wide_terminal_scaling(void) {
    SparklesSnapshot snap;
    make_32slot_snapshot(&snap);

    /* Populate 160 samples into the history ring (>= 128) */
    SparklesMetricsTracker tr;
    metrics_init(&tr);
    CHECK(SPARKLES_HISTORY_LEN >= 128);
    uint64_t t = 10000;
    for (int i = 0; i < 160; i++) {
        snap.sample_mono_ms = t;
        snap.total_decode_tokens += (uint64_t)(100 + (i % 17) * 20);
        snap.total_prefill_tokens += (uint64_t)(50 + (i % 11) * 15);
        metrics_update(&tr, &snap);
        t += 250;
    }
    CHECK(tr.hist_decode_tps.count == 160);

    SparklesSysMetrics sys;
    memset(&sys, 0, sizeof(sys));
    sys.mem_valid = true;
    sys.mem_total_gb = 128.0;
    sys.mem_used_gb = 64.0;
    SparklesSession sess;
    make_full_session(&sess);

    const int widths[] = { 80, 140, 180 };
    int spark_lens[3]  = { 0, 0, 0 };
    int table_lens[3]  = { 0, 0, 0 };
    int hrule_lens[3]  = { 0, 0, 0 };

    for (int wi = 0; wi < 3; wi++) {
        SparklesTuiView view;
        memset(&view, 0, sizeof(view));
        view.cols        = widths[wi];
        view.rows        = 40;
        view.color       = false;
        view.ascii       = true;
        view.interval_ms = 250;
        view.current_idx = 0;

        FILE *fp = tmpfile();
        CHECK(fp != NULL);
        if (!fp) continue;
        sparkles_render_interactive_frame(fp, &snap, &tr, &sys, &sess, 1, &view);
        size_t len = 0;
        char  *out = read_all_file(fp, &len);
        fclose(fp);
        CHECK(out != NULL && len > 0);
        if (!out) continue;

        char *parsed[64];
        memset(parsed, 0, sizeof(parsed));
        int n = parse_interactive_frame_rows(out, len, 40, widths[wi],
                                             parsed, 64);
        CHECK(n == 40);
        bool saw_progress = false;
        bool saw_cache_pct = false;
        for (int r = 0; r < n; r++) {
            if (!parsed[r]) continue;
            if (r == 2) {
                hrule_lens[wi] = sparkles_tui_visible_width(parsed[r],
                                                            strlen(parsed[r]));
            }
            /* Decode sparkline line: "Decode" at 80 cols, "peak" at 140/180 */
            if (spark_lens[wi] == 0 &&
                ((widths[wi] < 96 && strstr(parsed[r], "Decode") && strstr(parsed[r], "pk")) ||
                 (widths[wi] >= 96 && strstr(parsed[r], "peak")))) {
                /* Extract left half in 2-col mode */
                const char *pipe = strchr(parsed[r], '|');
                if (widths[wi] >= 96 && pipe) {
                    size_t llen = (size_t)(pipe - parsed[r]);
                    char  *left = (char *)malloc(llen + 1);
                    if (left) {
                        memcpy(left, parsed[r], llen);
                        left[llen] = '\0';
                        spark_lens[wi] = count_ascii_spark_run(left);
                        free(left);
                    }
                } else {
                    spark_lens[wi] = count_ascii_spark_run(parsed[r]);
                }
            }
            if (strstr(parsed[r], "SLOT") && strstr(parsed[r], "STATE")) {
                table_lens[wi] = sparkles_tui_visible_width(parsed[r],
                                                            strlen(parsed[r]));
                if (strstr(parsed[r], "PROGRESS")) { saw_progress = true; }
                if (strstr(parsed[r], "CACHE%"))   { saw_cache_pct = true; }
            }
        }

        CHECK_MSG(hrule_lens[wi] == widths[wi],
                  "hrule at %d cols should be %d, got %d",
                  widths[wi], widths[wi], hrule_lens[wi]);
        if (widths[wi] >= 115) {
            CHECK_MSG(saw_progress, "wide (%d cols) table should show PROGRESS",
                      widths[wi]);
            CHECK_MSG(saw_cache_pct, "wide (%d cols) table should show CACHE%%",
                      widths[wi]);
        } else {
            CHECK_MSG(!saw_progress, "narrow (%d cols) table should omit PROGRESS",
                      widths[wi]);
        }

        for (int r = 0; r < 64; r++) { free(parsed[r]); }
        free(out);
    }

    CHECK_MSG(spark_lens[1] > spark_lens[0],
              "sparkline should scale up at 140 vs 80 cols (%d vs %d)",
              spark_lens[1], spark_lens[0]);
    CHECK_MSG(spark_lens[2] > spark_lens[1],
              "sparkline should scale up at 180 vs 140 cols (%d vs %d)",
              spark_lens[2], spark_lens[1]);
    CHECK_MSG(table_lens[1] > table_lens[0] + 25,
              "slot table width should scale up at 140 vs 80 cols (%d vs %d)",
              table_lens[1], table_lens[0]);
}

static void test_tui_active_first_sort_filter_and_scroll(void) {
    SparklesSnapshot snap;
    make_32slot_snapshot(&snap);

    /* 1. Active-first ordering (all slots): 6 active sorted by slot_id first */
    int order[SPARKLES_MAX_SLOTS];
    int n_all = sparkles_tui_order_slots(&snap, false, order, SPARKLES_MAX_SLOTS);
    CHECK(n_all == 32);
    const int expected_active[6] = { 3, 7, 12, 20, 25, 30 };
    for (int i = 0; i < 6; i++) {
        CHECK_MSG(snap.slots[order[i]].slot_id == expected_active[i],
                  "active pos %d: expected slot %d, got %d",
                  i, expected_active[i], snap.slots[order[i]].slot_id);
    }
    /* Next 24 must be WARM in ascending slot_id order */
    for (int i = 6; i < 30; i++) {
        CHECK(snap.slots[order[i]].state == SLOT_WARM);
        if (i > 6) {
            CHECK(snap.slots[order[i]].slot_id > snap.slots[order[i - 1]].slot_id);
        }
    }
    /* Last 2 must be FREE (slot 1, slot 2) */
    CHECK(snap.slots[order[30]].state == SLOT_FREE && snap.slots[order[30]].slot_id == 1);
    CHECK(snap.slots[order[31]].state == SLOT_FREE && snap.slots[order[31]].slot_id == 2);

    /* 2. Active-only filtering */
    int n_act = sparkles_tui_order_slots(&snap, true, order, SPARKLES_MAX_SLOTS);
    CHECK(n_act == 6);
    for (int i = 0; i < 6; i++) {
        CHECK(snap.slots[order[i]].slot_id == expected_active[i]);
    }

    /* 3. Interactive keyboard scrolling + resize clamping + [a] filter */
    SparklesMetricsTracker tr;
    metrics_init(&tr);
    metrics_update(&tr, &snap);
    SparklesSysMetrics sys;
    memset(&sys, 0, sizeof(sys));
    sys.mem_valid = true;
    sys.mem_total_gb = 128.0;
    sys.mem_used_gb = 40.0;
    SparklesSession sess;
    make_full_session(&sess);

    SparklesTuiView view;
    memset(&view, 0, sizeof(view));
    view.cols        = 140;
    view.rows        = 24;
    view.color       = false;
    view.ascii       = true;
    view.interval_ms = 250;
    view.current_idx = 0;

    /* Initial render establishes exact last_avail_slot_rows */
    FILE *fp = tmpfile();
    CHECK(fp != NULL);
    if (!fp) return;
    sparkles_render_interactive_frame(fp, &snap, &tr, &sys, &sess, 1, &view);
    fclose(fp);

    int avail = view.last_avail_slot_rows;
    int max_s = 32 - avail;
    CHECK(avail > 0 && avail < 32);
    CHECK(view.scroll_row == 0);
    CHECK(view.last_visible_slots == 32);

    /* j / Down arrow (+1) */
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "j", 1, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == 1);
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "\x1b[B", 3, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == 2);

    /* k / Up arrow (-1, clamped at 0) */
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "k", 1, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == 1);
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "\x1b[A\x1b[A\x1b[A", 9, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == 0);

    /* PgDn (\x1b[6~) and PgUp (\x1b[5~) */
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "\x1b[6~", 4, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row > 0 && view.scroll_row <= max_s);
    int after_pgdn = view.scroll_row;
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "\x1b[5~", 4, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == 0 && after_pgdn > 0);

    /* Ctrl-D / Ctrl-U */
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "\x04", 1, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == after_pgdn);
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "\x15", 1, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == 0);

    /* G (bottom) + overshoot clamping */
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "G", 1, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == max_s);
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "jjj\x1b[6~", 7, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == max_s);

    /* g / Home -> top, End (\x1b[F) -> bottom */
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "g", 1, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == 0);
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "\x1b[F", 3, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == max_s);
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "\x1b[H", 3, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == 0);

    /* Resize clamping: jump to bottom at 24 rows, expand to 60 rows -> clamps to 0 */
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "G", 1, NULL, NULL, NULL) == 0);
    CHECK(view.scroll_row == max_s);
    view.rows = 60;
    fp = tmpfile();
    CHECK(fp != NULL);
    if (fp) {
        sparkles_render_interactive_frame(fp, &snap, &tr, &sys, &sess, 1, &view);
        fclose(fp);
    }
    CHECK_MSG(view.scroll_row == 0,
              "expanding viewport to fit all 32 slots must clamp scroll_row to 0 (got %d)",
              view.scroll_row);

    /* Shrink back to 16 rows and verify scroll clamping */
    view.rows = 16;
    view.scroll_row = 999;
    fp = tmpfile();
    CHECK(fp != NULL);
    if (fp) {
        sparkles_render_interactive_frame(fp, &snap, &tr, &sys, &sess, 1, &view);
        fclose(fp);
    }
    CHECK(view.scroll_row == 32 - view.last_avail_slot_rows);

    /* [a] Active-only toggle resets scroll_row to 0 and hides WARM/FREE slots */
    view.rows = 30;
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "a", 1, NULL, NULL, NULL) == 0);
    CHECK(view.active_only == true);
    CHECK(view.scroll_row == 0);
    CHECK(view.last_visible_slots == 6);

    fp = tmpfile();
    CHECK(fp != NULL);
    if (fp) {
        sparkles_render_interactive_frame(fp, &snap, &tr, &sys, &sess, 1, &view);
        size_t len = 0;
        char  *out = read_all_file(fp, &len);
        fclose(fp);
        CHECK(out != NULL && len > 0);
        if (out) {
            CHECK(strstr(out, "active-only") != NULL);
            CHECK(strstr(out, "[a] Active:ON") != NULL);
            CHECK(strstr(out, "WARM") == NULL);
            CHECK(strstr(out, "FREE") == NULL);
            CHECK(strstr(out, "DECODE") != NULL);
            CHECK(strstr(out, "PREFILL") != NULL);
            free(out);
        }
    }

    /* Toggle 'a' back off -> all 32 slots visible again */
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "a", 1, NULL, NULL, NULL) == 0);
    CHECK(view.active_only == false);
    CHECK(view.last_visible_slots == 32);

    /* 'q' requests quit */
    CHECK(sparkles_tui_handle_input(&view, &snap, 1, "q", 1, NULL, NULL, NULL) == 1);
}

/* Strip ANSI CSI escape sequences from src[0..len) into dst (NUL-terminated). */
static size_t strip_ansi_escapes(const char *src, size_t len, char *dst, size_t dst_cap) {
    size_t w = 0;
    size_t i = 0;
    while (i < len && w + 1 < dst_cap) {
        if ((unsigned char)src[i] == 0x1bu && i + 1 < len && src[i + 1] == '[') {
            i += 2;
            while (i < len) {
                unsigned char b = (unsigned char)src[i++];
                if (b >= 0x40u && b <= 0x7eu) {
                    break;
                }
            }
            continue;
        }
        dst[w++] = src[i++];
    }
    dst[w] = '\0';
    return w;
}

/* Return visible UTF-8 character column of byte offset `byte_off` in ANSI-stripped text. */
static int plain_col_at_byte(const char *plain, size_t byte_off) {
    int col = 0;
    size_t i = 0;
    while (i < byte_off && plain[i] != '\0') {
        unsigned char c = (unsigned char)plain[i];
        if ((c & 0xc0u) != 0x80u) {
            col++;
        }
        i++;
    }
    return col;
}

/* Return byte offset of visible UTF-8 character column `target_col` in ANSI-stripped text,
 * or strlen(plain) if out of range. */
static size_t plain_byte_at_col(const char *plain, int target_col) {
    int col = 0;
    size_t i = 0;
    while (plain[i] != '\0') {
        if (col == target_col) {
            return i;
        }
        unsigned char c = (unsigned char)plain[i++];
        if ((c & 0xc0u) != 0x80u) {
            col++;
        }
    }
    return i;
}

/* Return 0-based visible column of the rightmost non-space character in plain[0..len),
 * or -1 if the line is all spaces. */
static int plain_last_nonspace_col(const char *plain) {
    int col = 0;
    int last = -1;
    size_t i = 0;
    while (plain[i] != '\0') {
        unsigned char c = (unsigned char)plain[i];
        if (c != ' ') {
            last = col;
        }
        i++;
        while (plain[i] != '\0' && (((unsigned char)plain[i] & 0xc0u) == 0x80u)) {
            i++;
        }
        col++;
    }
    return last;
}

static void test_tui_column_alignment_no_shift(void) {
    SparklesSnapshot snap;
    make_full_snapshot(&snap);
    snap.max_batch = 8;
    snap.active_slots = 5;
    snap.decoding_slots = 2;
    snap.prefilling_slots = 3;
    snap.idle_warm_slots = 1;
    snap.num_slots = 6;

    /* Row 0: short prefill (1024/128008, 0/64, 64 kv_pg) */
    memset(&snap.slots[0], 0, sizeof(snap.slots[0]));
    snap.slots[0].slot_id = 0;
    snap.slots[0].state = SLOT_PREFILL;
    snap.slots[0].request_id = 42;
    snap.slots[0].prefill_done = 1024;
    snap.slots[0].prompt_tokens = 128008;
    snap.slots[0].cached_tokens = 1024;
    snap.slots[0].generated_tokens = 0;
    snap.slots[0].max_tokens = 64;
    snap.slots[0].kv_pages = 64;
    snap.slots[0].elapsed_ms = 240.0;
    snap.slots[0].ttft_ms = 0.0;
    snap.slots[0].decode_tok_s = 0.0;

    /* Row 1: 128K mid-prefill (86016/128003, 5376 kv_pg) */
    memset(&snap.slots[1], 0, sizeof(snap.slots[1]));
    snap.slots[1].slot_id = 1;
    snap.slots[1].state = SLOT_PREFILL;
    snap.slots[1].request_id = 10042;
    snap.slots[1].prefill_done = 86016;
    snap.slots[1].prompt_tokens = 128003;
    snap.slots[1].cached_tokens = 65536;
    snap.slots[1].generated_tokens = 0;
    snap.slots[1].max_tokens = 4096;
    snap.slots[1].kv_pages = 5376;
    snap.slots[1].elapsed_ms = 18500.0;
    snap.slots[1].ttft_ms = 12345.0;
    snap.slots[1].decode_tok_s = 0.0;

    /* Row 2: 128K full-prefill (128003/128003) */
    memset(&snap.slots[2], 0, sizeof(snap.slots[2]));
    snap.slots[2].slot_id = 2;
    snap.slots[2].state = SLOT_PREFILL;
    snap.slots[2].request_id = 10043;
    snap.slots[2].prefill_done = 128003;
    snap.slots[2].prompt_tokens = 128003;
    snap.slots[2].cached_tokens = 128003;
    snap.slots[2].generated_tokens = 0;
    snap.slots[2].max_tokens = 16384;
    snap.slots[2].kv_pages = 8001;
    snap.slots[2].elapsed_ms = 45240000.0; /* 12h34m */
    snap.slots[2].ttft_ms = 999.0;
    snap.slots[2].decode_tok_s = 0.0;

    /* Row 3: extreme 1M prefill/decode counts */
    memset(&snap.slots[3], 0, sizeof(snap.slots[3]));
    snap.slots[3].slot_id = 3;
    snap.slots[3].state = SLOT_PREFILL;
    snap.slots[3].request_id = 999999;
    snap.slots[3].prefill_done = 1048576;
    snap.slots[3].prompt_tokens = 1048576;
    snap.slots[3].cached_tokens = 1048576;
    snap.slots[3].generated_tokens = 16384;
    snap.slots[3].max_tokens = 131072;
    snap.slots[3].kv_pages = 2097152;
    snap.slots[3].elapsed_ms = 1234500.0;
    snap.slots[3].ttft_ms = 123456.0;
    snap.slots[3].decode_tok_s = 12345.6;

    /* Row 4: extreme decode with huge req_id & tok/s */
    memset(&snap.slots[4], 0, sizeof(snap.slots[4]));
    snap.slots[4].slot_id = 4;
    snap.slots[4].state = SLOT_DECODE;
    snap.slots[4].request_id = 999999999ULL;
    snap.slots[4].prefill_done = 1048576;
    snap.slots[4].prompt_tokens = 1048576;
    snap.slots[4].cached_tokens = 1048576;
    snap.slots[4].generated_tokens = 131072;
    snap.slots[4].max_tokens = 131072;
    snap.slots[4].kv_pages = 2097152;
    snap.slots[4].elapsed_ms = 98765432.0;
    snap.slots[4].ttft_ms = 42.0;
    snap.slots[4].decode_tok_s = 123456.7;

    /* Row 5: idle WARM slot */
    memset(&snap.slots[5], 0, sizeof(snap.slots[5]));
    snap.slots[5].slot_id = 5;
    snap.slots[5].state = SLOT_WARM;
    snap.slots[5].kv_pages = 16;

    /* Throughput tracker with extreme peak values (17066.7 & 999999.9) */
    SparklesMetricsTracker tr;
    metrics_init(&tr);
    tr.decode_tok_s = 1234.5;
    tr.decode_tok_s_ema = 17066.7;
    tr.peak_decode_tok_s = 17066.7;
    tr.prefill_tok_s = 888888.8;
    tr.prefill_tok_s_ema = 999999.9;
    tr.peak_prefill_tok_s = 999999.9;
    for (int i = 0; i < 64; i++) {
        ring_push(&tr.hist_decode_tps, 100.0 + (double)(i % 10) * 50.0);
        ring_push(&tr.hist_prefill_tps, 5000.0 + (double)(i % 7) * 2000.0);
    }

    SparklesSysMetrics sys;
    memset(&sys, 0, sizeof(sys));
    sys.mem_valid = true;
    sys.mem_total_gb = 128.0;
    sys.mem_used_gb = 64.0;
    sys.gpu_valid = true;
    sys.gpu_util_pct = 95;
    sys.gpu_temp_c = 66;
    sys.gpu_power_w = 50.0;
    sys.gpu_clock_mhz = 2400;
    snprintf(sys.gpu_name, sizeof(sys.gpu_name), "NVIDIA GB10");

    SparklesSession sess;
    make_full_session(&sess);

    const int widths[] = { 80, 120, 160, 200 };
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        int cols = widths[wi];
        int rows = 36;

        SparklesTuiView view;
        memset(&view, 0, sizeof(view));
        view.cols        = cols;
        view.rows        = rows;
        view.color       = true;
        view.ascii       = false;
        view.interval_ms = 250;
        view.current_idx = 0;

        FILE *fp = tmpfile();
        CHECK(fp != NULL);
        if (!fp) continue;
        sparkles_render_interactive_frame(fp, &snap, &tr, &sys, &sess, 1, &view);
        size_t len = 0;
        char  *out = read_all_file(fp, &len);
        fclose(fp);
        CHECK(out != NULL && len > 0);
        if (!out) continue;

        char *parsed[64];
        memset(parsed, 0, sizeof(parsed));
        int n = parse_interactive_frame_rows(out, len, rows, cols, parsed, 64);
        CHECK(n == rows);

        /* 1. Verify no line exceeds cols and top-panel vertical divider '│'
         *    sits at the exact same visible column across every two-col row,
         *    and both Decode/Prefill peak sparklines start at the exact same col. */
        int divider_col = -1;
        int divider_rows = 0;
        int peak_spark_col = -1;
        int peak_rows = 0;

        int hdr_row = -1;
        int prog_col = -1;
        int kvpg_right_col = -1;
        int elapsed_right_col = -1;

        for (int r = 0; r < n; r++) {
            if (!parsed[r]) continue;
            char plain[1024];
            strip_ansi_escapes(parsed[r], strlen(parsed[r]), plain, sizeof(plain));
            int vis = sparkles_tui_visible_width(plain, strlen(plain));
            CHECK_MSG(vis <= cols,
                      "cols=%d row=%d visible width %d > %d", cols, r + 1, vis, cols);

            if (cols >= 96) {
                const char *div = strstr(plain, "\xe2\x94\x82"); /* UTF-8 '│' */
                if (div) {
                    int dc = plain_col_at_byte(plain, (size_t)(div - plain));
                    if (divider_col < 0) {
                        divider_col = dc;
                    } else {
                        CHECK_MSG(dc == divider_col,
                                  "cols=%d row=%d divider '│' shifted: got col %d expected %d (%s)",
                                  cols, r + 1, dc, divider_col, plain);
                    }
                    divider_rows++;
                }
                if (strstr(plain, "    peak  ")) {
                    /* First sparkline block glyph (U+2581..U+2588: E2 96 81..88) */
                    const char *sp = strstr(plain, "\xe2\x96");
                    CHECK_MSG(sp != NULL, "cols=%d peak row missing sparkline: %s", cols, plain);
                    if (sp) {
                        int sc = plain_col_at_byte(plain, (size_t)(sp - plain));
                        if (peak_spark_col < 0) {
                            peak_spark_col = sc;
                        } else {
                            CHECK_MSG(sc == peak_spark_col,
                                      "cols=%d peak sparkline shifted: got col %d expected %d",
                                      cols, sc, peak_spark_col);
                        }
                        peak_rows++;
                    }
                }
            }

            if (hdr_row < 0 && strstr(plain, "SLOT") && strstr(plain, "ELAPSED")) {
                hdr_row = r;
                const char *p_el = strstr(plain, "ELAPSED");
                CHECK(p_el != NULL);
                if (p_el) {
                    elapsed_right_col = plain_col_at_byte(plain, (size_t)(p_el - plain)) + 6;
                }
                const char *p_kv = strstr(plain, "KV_PG");
                if (p_kv) {
                    kvpg_right_col = plain_col_at_byte(plain, (size_t)(p_kv - plain)) + 4;
                }
                const char *p_pr = strstr(plain, "PROGRESS");
                if (p_pr) {
                    prog_col = plain_col_at_byte(plain, (size_t)(p_pr - plain));
                }
            }
        }

        if (cols >= 96) {
            CHECK_MSG(divider_rows >= 5, "cols=%d expected >=5 two-col divider rows, got %d",
                      cols, divider_rows);
            CHECK_MSG(peak_rows == 2, "cols=%d expected 2 peak sparkline rows, got %d",
                      cols, peak_rows);
        }

        CHECK_MSG(hdr_row >= 0, "cols=%d missing slot table header", cols);
        if (hdr_row >= 0) {
            bool saw_86k_verbatim = false;
            bool saw_128k_verbatim = false;

            for (int si = 0; si < snap.num_slots && (hdr_row + 1 + si) < n; si++) {
                int r = hdr_row + 1 + si;
                char plain[1024];
                strip_ansi_escapes(parsed[r], strlen(parsed[r]), plain, sizeof(plain));

                if (strstr(plain, "86016/128003"))  { saw_86k_verbatim = true; }
                if (strstr(plain, "128003/128003")) { saw_128k_verbatim = true; }

                /* ELAPSED right edge must match header on EVERY row */
                int row_end_col = plain_last_nonspace_col(plain);
                CHECK_MSG(row_end_col == elapsed_right_col,
                          "cols=%d slot row %d ELAPSED right edge=%d != header=%d | '%s'",
                          cols, si, row_end_col, elapsed_right_col, plain);

                /* PROGRESS bar start column (wide tier): must be '█' (E2 96 88) or '░' (E2 96 91)
                 * at exact prog_col, preceded by a space at prog_col - 1 */
                if (prog_col >= 0) {
                    size_t b_prev = plain_byte_at_col(plain, prog_col - 1);
                    size_t b_prog = plain_byte_at_col(plain, prog_col);
                    bool is_bar = (memcmp(plain + b_prog, "\xe2\x96\x88", 3) == 0) ||
                                  (memcmp(plain + b_prog, "\xe2\x96\x91", 3) == 0);
                    CHECK_MSG(plain[b_prev] == ' ' && is_bar,
                              "cols=%d slot row %d PROGRESS bar shifted at col %d | '%s'",
                              cols, si, prog_col, plain);
                }

                /* KV_PG right edge: non-space digit/suffix at kvpg_right_col, space at kvpg_right_col + 1 */
                if (kvpg_right_col >= 0) {
                    size_t b_kv   = plain_byte_at_col(plain, kvpg_right_col);
                    size_t b_next = plain_byte_at_col(plain, kvpg_right_col + 1);
                    CHECK_MSG(plain[b_kv] != ' ' && plain[b_kv] != '\0' && plain[b_next] == ' ',
                              "cols=%d slot row %d KV_PG right edge shifted at col %d (got '%c','%c') | '%s'",
                              cols, si, kvpg_right_col, plain[b_kv], plain[b_next], plain);
                }
            }

            if (cols >= 120) {
                CHECK_MSG(saw_86k_verbatim,
                          "cols=%d should render 86016/128003 verbatim without abbreviation", cols);
                CHECK_MSG(saw_128k_verbatim,
                          "cols=%d should render 128003/128003 verbatim without abbreviation", cols);
            }
        }

        for (int r = 0; r < 64; r++) { free(parsed[r]); }
        free(out);
    }

    /* 2. Session Picker overlay column alignment with extreme host/model/slots */
    {
        SparklesSession sessions[2];
        memset(sessions, 0, sizeof(sessions));
        sessions[0].pid = 1234;
        snprintf(sessions[0].host, sizeof(sessions[0].host), "127.0.0.1");
        sessions[0].port = 8000;
        snprintf(sessions[0].model, sizeof(sessions[0].model), "ShortModel");
        sessions[0].active_slots = 1;
        sessions[0].max_batch = 8;
        sessions[0].kv_pages_used = 50;
        sessions[0].kv_pages_total = 100;
        sessions[0].alive = true;
        sessions[0].reachable = true;

        sessions[1].pid = 4194304;
        snprintf(sessions[1].host, sizeof(sessions[1].host),
                 "very-long-internal-cluster-hostname.example.local");
        sessions[1].port = 65535;
        snprintf(sessions[1].model, sizeof(sessions[1].model),
                 "Extremely-Long-Model-Name-With-Quant-Suffix-NVFP4");
        sessions[1].active_slots = 1024;
        sessions[1].max_batch = 1024;
        sessions[1].kv_pages_used = 2000;
        sessions[1].kv_pages_total = 1000; /* >100% clamped to 100% */
        sessions[1].alive = true;
        sessions[1].reachable = true;

        SparklesTuiView view;
        memset(&view, 0, sizeof(view));
        view.cols = 100;
        view.rows = 20;
        view.color = true;
        view.ascii = false;
        view.show_picker = true;
        view.picker_sel = 0;

        FILE *fp = tmpfile();
        CHECK(fp != NULL);
        if (fp) {
            sparkles_render_interactive_frame(fp, &snap, &tr, &sys,
                                              sessions, 2, &view);
            size_t len = 0;
            char  *out = read_all_file(fp, &len);
            fclose(fp);
            CHECK(out != NULL && len > 0);
            if (out) {
                char *parsed[64];
                memset(parsed, 0, sizeof(parsed));
                int n = parse_interactive_frame_rows(out, len, 20, 100, parsed, 64);
                CHECK(n == 20);
                int status_col = -1;
                int checked_rows = 0;
                for (int r = 0; r < n; r++) {
                    if (!parsed[r]) continue;
                    char plain[512];
                    strip_ansi_escapes(parsed[r], strlen(parsed[r]), plain, sizeof(plain));
                    const char *st = strstr(plain, "STATUS");
                    if (st) {
                        status_col = plain_col_at_byte(plain, (size_t)(st - plain));
                    } else if (status_col >= 0 && strstr(plain, "LIVE")) {
                        const char *dot = strstr(plain, "\xe2\x97\x8f"); /* '●' */
                        CHECK(dot != NULL);
                        if (dot) {
                            int dc = plain_col_at_byte(plain, (size_t)(dot - plain));
                            CHECK_MSG(dc == status_col,
                                      "picker row %d STATUS col=%d != header=%d | '%s'",
                                      r + 1, dc, status_col, plain);
                            checked_rows++;
                        }
                    }
                }
                CHECK(checked_rows == 2);
                for (int r = 0; r < 64; r++) { free(parsed[r]); }
                free(out);
            }
        }
    }
}

/* ========================================================================== */
/* main                                                                       */
/* ========================================================================== */

/* ========================================================================== */
/* OSC 7577 Program Resume Protocol tests                                      */
/* ========================================================================== */

static void test_osc7577_sha256_nist_vectors(void) {
    char hex[65];

    /* FIPS 180-4 empty string */
    osc7577_sha256_hex((const uint8_t *)"", 0u, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);

    /* FIPS 180-4 "abc" */
    osc7577_sha256_hex((const uint8_t *)"abc", 3u, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);

    /* FIPS 180-4 448-bit (56-byte) padding boundary vector */
    const char *v56 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    osc7577_sha256_hex((const uint8_t *)v56, strlen(v56), hex);
    CHECK(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0);

    /* FIPS 180-4 896-bit (112-byte) multi-block vector */
    const char *v112 =
        "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
        "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    osc7577_sha256_hex((const uint8_t *)v112, strlen(v112), hex);
    CHECK(strcmp(hex, "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1") == 0);

    /* FIPS 180-4 1,000,000 x 'a' */
    uint8_t *meg = (uint8_t *)malloc(1000000u);
    CHECK(meg != NULL);
    if (meg) {
        memset(meg, 'a', 1000000u);
        osc7577_sha256_hex(meg, 1000000u, hex);
        CHECK(strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0);
        free(meg);
    }
}

static void test_osc7577_spec_examples(void) {
    /* Official OSC 7577 Rev 0.6 test vectors with token "dummy-token-replace-me". */
    const char *tok = "dummy-token-replace-me";
    char seq[OSC7577_MAX_TOTAL_LEN + 1u];
    size_t seq_len = 0u;

    /* 1. Neovim report example */
    {
        const char *sess_path = "/" "home" "/user/.local/state/nvim/sessions/8f2c1d.vim";
        const char *argv[] = { "nvim", "-S", sess_path };
        int rc = osc7577_format_report(seq, sizeof(seq), &seq_len,
                                       (pid_t)74877, 1795543200,
                                       argv, 3, NULL, tok);
        CHECK(rc == OSC7577_OK);
        const char *expected =
            "\x1b]7577;pid=74877:time=1795543200:"
            "argv=bnZpbQ==,LVM=,L2hvbWUvdXNlci8ubG9jYWwvc3RhdGUvbnZpbS9zZXNzaW9ucy84ZjJjMWQudmlt:"
            "mac=9dbb99bfb856749a87563839d7ce9062818d78cf25909db93f309e0cd3b1909b\x1b\\";
        CHECK(seq_len == strlen(expected));
        CHECK(strcmp(seq, expected) == 0);
        /* Token must NEVER appear in wire output */
        CHECK(strstr(seq, tok) == NULL);
    }

    /* 2. Neovim clear example */
    {
        int rc = osc7577_format_clear(seq, sizeof(seq), &seq_len,
                                      (pid_t)74877, 1795543200, tok);
        CHECK(rc == OSC7577_OK);
        const char *expected =
            "\x1b]7577;pid=74877:time=1795543200:clear=1:"
            "mac=c30603369f98fef581a4098be889175b0c74f0641e49f8b25f4326cb38f97c93\x1b\\";
        CHECK(seq_len == strlen(expected));
        CHECK(strcmp(seq, expected) == 0);
    }

    /* 3. lazygit report with cwd example */
    {
        const char *argv[] = { "lazygit" };
        const char *cwd = "/" "home" "/user/src/project";
        int rc = osc7577_format_report(seq, sizeof(seq), &seq_len,
                                       (pid_t)74877, 1795543200,
                                       argv, 1, cwd, tok);
        CHECK(rc == OSC7577_OK);
        const char *expected =
            "\x1b]7577;pid=74877:time=1795543200:"
            "argv=bGF6eWdpdA==:cwd=L2hvbWUvdXNlci9zcmMvcHJvamVjdA==:"
            "mac=35cb909805c380336efd3689a125acc774a9dec8422a1d21492ebec06ca758e1\x1b\\";
        CHECK(seq_len == strlen(expected));
        CHECK(strcmp(seq, expected) == 0);
    }

    /* 4. resume-wrap example */
    {
        const char *argv[] = { "resume-wrap", "ssh", "devbox" };
        int rc = osc7577_format_report(seq, sizeof(seq), &seq_len,
                                       (pid_t)90412, 1795543200,
                                       argv, 3, NULL, tok);
        CHECK(rc == OSC7577_OK);
        const char *expected =
            "\x1b]7577;pid=90412:time=1795543200:"
            "argv=cmVzdW1lLXdyYXA=,c3No,ZGV2Ym94:"
            "mac=e76149d0ba54a83570ffab0583867dacdfa23928ba9d18604f0badea88b62b65\x1b\\";
        CHECK(seq_len == strlen(expected));
        CHECK(strcmp(seq, expected) == 0);
    }
}

static void test_osc7577_validation_and_limits(void) {
    const char *tok = "dummy-token-replace-me";
    char seq[OSC7577_MAX_TOTAL_LEN + 1u];
    size_t seq_len = 0u;

    /* Relative argv[0] MUST be rejected */
    {
        const char *argv[] = { "./run.sh" };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv, 1, NULL, tok) == OSC7577_ERR_BAD_PATH);
        CHECK(seq[0] == '\0');
    }
    {
        const char *argv[] = { "build/sparkles", "top" };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv, 2, NULL, tok) == OSC7577_ERR_BAD_PATH);
    }

    /* Bare argv[0] starting with '-' or empty MUST be rejected */
    {
        const char *argv[] = { "-sparkles" };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv, 1, NULL, tok) == OSC7577_ERR_BAD_PATH);
    }
    {
        const char *argv[] = { "" };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv, 1, NULL, tok) == OSC7577_ERR_BAD_PATH);
    }

    /* Empty non-first element IS allowed by spec */
    {
        const char *argv[] = { "/usr/bin/sparkles", "", "top" };
        int rc = osc7577_format_report(seq, sizeof(seq), &seq_len,
                                       100, 1795543200, argv, 3, NULL, tok);
        CHECK(rc == OSC7577_OK);
        CHECK(strstr(seq, ",,") != NULL);
    }

    /* Relative cwd MUST be rejected */
    {
        const char *argv[] = { "sparkles", "top" };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv, 2, "project", tok) == OSC7577_ERR_BAD_PATH);
    }

    /* Control characters (C0, DEL, C1) MUST be rejected */
    {
        const char *argv_nl[] = { "sparkles", "foo\nbar" };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv_nl, 2, NULL, tok) == OSC7577_ERR_UTF8_CTRL);

        const char *argv_esc[] = { "sparkles", "\x1b[31m" };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv_esc, 2, NULL, tok) == OSC7577_ERR_UTF8_CTRL);

        const char *argv_del[] = { "sparkles", "a\x7f" "b" };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv_del, 2, NULL, tok) == OSC7577_ERR_UTF8_CTRL);

        /* U+0080 (C2 80) and U+009F (C2 9F) are C1 controls */
        const char *argv_c1[] = { "sparkles", "x\xc2\x80y" };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv_c1, 2, NULL, tok) == OSC7577_ERR_UTF8_CTRL);
        const char *argv_c1b[] = { "sparkles", "x\xc2\x9fy" };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv_c1b, 2, NULL, tok) == OSC7577_ERR_UTF8_CTRL);
    }

    /* Invalid UTF-8 sequences MUST be rejected; valid UTF-8 MUST pass */
    {
        CHECK(!osc7577_validate_text("\xff", 1u));
        CHECK(!osc7577_validate_text("\xc0\xaf", 2u));       /* overlong '/' */
        CHECK(!osc7577_validate_text("\xed\xa0\x80", 3u));   /* surrogate U+D800 */
        CHECK(!osc7577_validate_text("\xe2\x82", 2u));       /* truncated */
        CHECK(!osc7577_validate_text("\xf4\x90\x80\x80", 4u)); /* > U+10FFFF */
        CHECK(osc7577_validate_text("caf\xc3\xa9", 5u));     /* U+00E9 */
        CHECK(osc7577_validate_text("\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", 9u));
        CHECK(osc7577_validate_text("\xf0\x9f\x9a\x80", 4u)); /* U+1F680 */
    }

    /* Argv count limit: 64 OK, 65 rejected */
    {
        const char *args65[65];
        args65[0] = "sparkles";
        for (int i = 1; i < 65; i++) {
            args65[i] = "x";
        }
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, args65, 64, NULL, tok) == OSC7577_OK);
        CHECK(seq_len <= OSC7577_MAX_TOTAL_LEN);
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, args65, 65, NULL, tok) == OSC7577_ERR_INVALID);
    }

    /* Total sequence length limit: > 2048 rejected cleanly */
    {
        char huge[2000];
        memset(huge, 'A', sizeof(huge) - 1u);
        huge[sizeof(huge) - 1u] = '\0';
        const char *argv[] = { "sparkles", huge };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv, 2, NULL, tok) == OSC7577_ERR_TOO_LONG);
        CHECK(seq[0] == '\0');
        CHECK(seq_len == 0u);
    }

    /* Invalid pid / timestamp / empty token rejected */
    {
        const char *argv[] = { "sparkles", "top" };
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    0, 1795543200, argv, 2, NULL, tok) == OSC7577_ERR_INVALID);
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 0, argv, 2, NULL, tok) == OSC7577_ERR_INVALID);
        CHECK(osc7577_format_report(seq, sizeof(seq), &seq_len,
                                    100, 1795543200, argv, 2, NULL, "") == OSC7577_ERR_INVALID);
        CHECK(osc7577_format_clear(seq, sizeof(seq), &seq_len,
                                   100, 1795543200, "") == OSC7577_ERR_INVALID);
    }

    /* Executable path resolver */
    {
        char buf[1024];
        CHECK(osc7577_resolve_exe("/usr/local/bin/sparkles", buf, sizeof(buf)) == OSC7577_OK);
        CHECK(strcmp(buf, "/usr/local/bin/sparkles") == 0);

        CHECK(osc7577_resolve_exe("sparkles", buf, sizeof(buf)) == OSC7577_OK);
        CHECK(strcmp(buf, "sparkles") == 0);

        CHECK(osc7577_resolve_exe("./relative/path/nonexistent", buf, sizeof(buf)) == OSC7577_OK);
        CHECK(buf[0] == '/');

        CHECK(osc7577_resolve_exe(NULL, buf, sizeof(buf)) == OSC7577_OK);
        CHECK(buf[0] == '/');
    }
}

static void test_osc7577_session_gating(void) {
    /* Non-TTY pipe MUST strictly no-op even when OSC7577_TOKEN is set. */
    int pfd[2];
    CHECK(pipe(pfd) == 0);
    if (pfd[0] >= 0 && pfd[1] >= 0) {
        int fl = fcntl(pfd[0], F_GETFL, 0);
        if (fl >= 0) {
            fcntl(pfd[0], F_SETFL, fl | O_NONBLOCK);
        }

        const char *saved = getenv(OSC7577_ENV_TOKEN);
        char saved_copy[256] = "";
        if (saved) {
            snprintf(saved_copy, sizeof(saved_copy), "%s", saved);
        }

        setenv(OSC7577_ENV_TOKEN, "dummy-token-replace-me", 1);
        Osc7577Session sess;
        osc7577_session_init(&sess, pfd[1], true);
        CHECK(!sess.active);
        /* Because pipe is not a TTY, env was not stripped and nothing is emitted. */
        const char *argv[] = { "sparkles", "top" };
        CHECK(osc7577_session_report(&sess, argv, 2, NULL) == OSC7577_OK);
        CHECK(osc7577_session_clear(&sess) == OSC7577_OK);
        char rbuf[64];
        ssize_t nr = read(pfd[0], rbuf, sizeof(rbuf));
        CHECK(nr == -1 && (errno == EAGAIN || errno == EWOULDBLOCK));
        osc7577_session_destroy(&sess);

        /* Empty token MUST also stay inactive. */
        setenv(OSC7577_ENV_TOKEN, "", 1);
        osc7577_session_init(&sess, pfd[1], false);
        CHECK(!sess.active);
        osc7577_session_destroy(&sess);

        if (saved_copy[0]) {
            setenv(OSC7577_ENV_TOKEN, saved_copy, 1);
        } else {
            unsetenv(OSC7577_ENV_TOKEN);
        }

        close(pfd[0]);
        close(pfd[1]);
    }
}

int main(void) {
    printf("=== test_sparkles_cli: unit tests for the Sparkles monitor CLI ===\n\n");

    RUN_SUITE(test_json_basic_types);
    RUN_SUITE(test_json_string_escapes);
    RUN_SUITE(test_json_numbers);
    RUN_SUITE(test_json_depth_limit);
    RUN_SUITE(test_json_malformed);
    RUN_SUITE(test_json_write_escaped_roundtrip);
    RUN_SUITE(test_json_accessors_edge_cases);

    RUN_SUITE(test_ring_buffer);
    RUN_SUITE(test_metrics_update_rates);
    RUN_SUITE(test_metrics_session_switch_reset);
    RUN_SUITE(test_metrics_counter_regression_reset);
    RUN_SUITE(test_metrics_disconnect_decay);
    RUN_SUITE(test_metrics_slot_fallback);
    RUN_SUITE(test_metrics_reset);
    RUN_SUITE(test_sample_sys_metrics);
    RUN_SUITE(test_mono_ms);

    RUN_SUITE(test_http_get_content_length);
    RUN_SUITE(test_http_get_chunked);
    RUN_SUITE(test_http_get_chunked_boundaries);
    RUN_SUITE(test_http_get_invalid_content_length);
    RUN_SUITE(test_http_get_404);
    RUN_SUITE(test_http_get_connection_refused);
    RUN_SUITE(test_http_get_large_body);
    RUN_SUITE(test_parse_nvidia_smi_csv_unavailable);

    RUN_SUITE(test_fetch_snapshot_stats_endpoint);
    RUN_SUITE(test_fetch_snapshot_health_fallback);
    RUN_SUITE(test_fetch_snapshot_chunked_stats);
    RUN_SUITE(test_fetch_snapshot_transport_error);
    RUN_SUITE(test_fetch_snapshot_http_error);
    RUN_SUITE(test_fetch_snapshot_bad_json);
    RUN_SUITE(test_parse_snapshot_json_direct);
    RUN_SUITE(test_parse_snapshot_slot_clamping);

    RUN_SUITE(test_discover_sessions_registry);
    RUN_SUITE(test_discover_sessions_with_probe);
    RUN_SUITE(test_discover_sessions_empty_dir);

    RUN_SUITE(test_resolve_target_url);
    RUN_SUITE(test_resolve_target_host_port);
    RUN_SUITE(test_resolve_target_port_only);
    RUN_SUITE(test_resolve_target_bare_port);
    RUN_SUITE(test_resolve_target_pid_and_session_id);
    RUN_SUITE(test_resolve_target_no_sessions);

    RUN_SUITE(test_render_snapshot_once);
    RUN_SUITE(test_render_snapshot_once_edge_cases);
    RUN_SUITE(test_tui_no_double_spacing_and_sanitization);
    RUN_SUITE(test_tui_ansi_width_and_clipping);
    RUN_SUITE(test_tui_strict_height_budget_and_zero_overflow);
    RUN_SUITE(test_tui_wide_terminal_scaling);
    RUN_SUITE(test_tui_active_first_sort_filter_and_scroll);
    RUN_SUITE(test_tui_column_alignment_no_shift);
    RUN_SUITE(test_discovery_badges_session_dir_and_completed_total);
    RUN_SUITE(test_print_snapshot_json);
    RUN_SUITE(test_print_snapshot_json_escaping);

    RUN_SUITE(test_osc7577_sha256_nist_vectors);
    RUN_SUITE(test_osc7577_spec_examples);
    RUN_SUITE(test_osc7577_validation_and_limits);
    RUN_SUITE(test_osc7577_session_gating);

    /* Cleanup the registry test dir */
    if (g_test_run_dir[0]) {
        char path[1024];
        const char *files[] = {
            "session-live1.json", "session-dead1.json", "session-stale1.json",
            "session-bad.json", "readme.txt", "session-noport.json",
            NULL
        };
        for (int i = 0; files[i]; i++) {
            snprintf(path, sizeof(path), "%s/%s", g_test_run_dir, files[i]);
            unlink(path);
        }
        if (g_probe_fname[0]) {
            snprintf(path, sizeof(path), "%s/%s", g_test_run_dir,
                     g_probe_fname);
            unlink(path);
        }
        rmdir(g_test_run_dir);
    }

    printf("\n=== Results: %d checks, %d failed ===\n",
           g_checks_run, g_checks_failed);
    if (g_checks_failed == 0) {
        printf("ALL TESTS PASSED\n");
        return 0;
    }
    printf("FAILURES DETECTED\n");
    return 1;
}
