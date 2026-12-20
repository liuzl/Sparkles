/*
 * json_mini.c — minimal, zero-dependency DOM/tree JSON parser (pure C11).
 * See json_mini.h for the contract.
 */

#include "json_mini.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Maximum nesting depth (arrays + objects) accepted before the parse fails. */
#define JSON_MINI_MAX_DEPTH 64

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
} JsonParser;

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
} StrBuf;

static JsonVal *parse_value(JsonParser *p, int depth);
static JsonVal *parse_array(JsonParser *p, int depth);
static JsonVal *parse_object(JsonParser *p, int depth);

static JsonVal *json_new(JsonType type) {
    JsonVal *v = (JsonVal *)calloc(1u, sizeof(JsonVal));
    if (v) {
        v->type = type;
    }
    return v;
}

static void skip_ws(JsonParser *p) {
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            break;
        }
        p->pos++;
    }
}

/* Current input byte, or -1 at end of input. */
static int peek(const JsonParser *p) {
    return (p->pos < p->len) ? (int)(unsigned char)p->src[p->pos] : -1;
}

static bool match_literal(JsonParser *p, const char *lit) {
    size_t n = strlen(lit);
    if (p->pos + n > p->len) {
        return false;
    }
    if (memcmp(p->src + p->pos, lit, n) != 0) {
        return false;
    }
    p->pos += n;
    return true;
}

static int hex_val(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static bool parse_hex4(JsonParser *p, uint32_t *out) {
    uint32_t v = 0u;
    int i;
    if (p->pos + 4u > p->len) {
        return false;
    }
    for (i = 0; i < 4; ++i) {
        int h = hex_val((unsigned char)p->src[p->pos + (size_t)i]);
        if (h < 0) {
            return false;
        }
        v = (v << 4) | (uint32_t)h;
    }
    p->pos += 4u;
    *out = v;
    return true;
}

static bool sb_push(StrBuf *sb, char c) {
    if (sb->len + 1u >= sb->cap) {
        size_t ncap = (sb->cap == 0u) ? 16u : sb->cap * 2u;
        char *nb = (char *)realloc(sb->buf, ncap);
        if (!nb) {
            return false;
        }
        sb->buf = nb;
        sb->cap = ncap;
    }
    sb->buf[sb->len++] = c;
    return true;
}

/* Append code point cp (must not be a surrogate or 0) as UTF-8. */
static bool sb_push_utf8(StrBuf *sb, uint32_t cp) {
    if (cp < 0x80u) {
        return sb_push(sb, (char)cp);
    }
    if (cp < 0x800u) {
        return sb_push(sb, (char)(0xC0u | (cp >> 6))) &&
               sb_push(sb, (char)(0x80u | (cp & 0x3Fu)));
    }
    if (cp < 0x10000u) {
        return sb_push(sb, (char)(0xE0u | (cp >> 12))) &&
               sb_push(sb, (char)(0x80u | ((cp >> 6) & 0x3Fu))) &&
               sb_push(sb, (char)(0x80u | (cp & 0x3Fu)));
    }
    return sb_push(sb, (char)(0xF0u | (cp >> 18))) &&
           sb_push(sb, (char)(0x80u | ((cp >> 12) & 0x3Fu))) &&
           sb_push(sb, (char)(0x80u | ((cp >> 6) & 0x3Fu))) &&
           sb_push(sb, (char)(0x80u | (cp & 0x3Fu)));
}

/* Parse a string literal at p->pos (which must point at the opening quote).
 * Returns a malloc'd, NUL-terminated, unescaped UTF-8 string, or NULL on
 * syntax error or allocation failure. */
static char *parse_string_raw(JsonParser *p) {
    StrBuf sb = { NULL, 0u, 0u };
    p->pos++; /* consume opening quote */
    for (;;) {
        int c;
        if (p->pos >= p->len) {
            goto fail; /* unterminated string */
        }
        c = (int)(unsigned char)p->src[p->pos];
        if (c == '"') {
            p->pos++;
            if (!sb_push(&sb, '\0')) {
                goto fail;
            }
            return sb.buf;
        }
        if (c == '\\') {
            int e;
            p->pos++;
            if (p->pos >= p->len) {
                goto fail;
            }
            e = (int)(unsigned char)p->src[p->pos];
            p->pos++;
            switch (e) {
                case '"':  if (!sb_push(&sb, '"'))  goto fail; break;
                case '\\': if (!sb_push(&sb, '\\')) goto fail; break;
                case '/':  if (!sb_push(&sb, '/'))  goto fail; break;
                case 'b':  if (!sb_push(&sb, '\b')) goto fail; break;
                case 'f':  if (!sb_push(&sb, '\f')) goto fail; break;
                case 'n':  if (!sb_push(&sb, '\n')) goto fail; break;
                case 'r':  if (!sb_push(&sb, '\r')) goto fail; break;
                case 't':  if (!sb_push(&sb, '\t')) goto fail; break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!parse_hex4(p, &cp)) {
                        goto fail;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        /* High surrogate: a low surrogate \uDC00-\uDFFF must follow. */
                        uint32_t lo = 0u;
                        if (p->pos + 2u > p->len) {
                            goto fail;
                        }
                        if (p->src[p->pos] != '\\' || p->src[p->pos + 1u] != 'u') {
                            goto fail;
                        }
                        p->pos += 2u;
                        if (!parse_hex4(p, &lo)) {
                            goto fail;
                        }
                        if (lo < 0xDC00u || lo > 0xDFFFu) {
                            goto fail;
                        }
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        goto fail; /* lone low surrogate */
                    }
                    if (cp == 0u) {
                        goto fail; /* U+0000 not representable in a C string */
                    }
                    if (!sb_push_utf8(&sb, cp)) {
                        goto fail;
                    }
                    break;
                }
                default:
                    goto fail;
            }
            continue;
        }
        if (c < 0x20) {
            goto fail; /* raw control characters must be escaped */
        }
        p->pos++;
        if (!sb_push(&sb, (char)c)) {
            goto fail;
        }
    }
fail:
    free(sb.buf);
    return NULL;
}

/* UB-free double -> int64 conversion (out-of-range clamps). */
static int64_t double_to_i64(double d) {
    if (d >= 0x1p63) {
        return INT64_MAX;
    }
    if (d <= -0x1p63) {
        return INT64_MIN;
    }
    return (int64_t)d;
}

static JsonVal *parse_number(JsonParser *p) {
    size_t start = p->pos;
    size_t n;
    int c;
    bool is_int = true;
    char *tmp;
    char *end = NULL;
    double d;
    JsonVal *v;

    if (peek(p) == '-') {
        p->pos++;
    }
    c = peek(p);
    if (c == '0') {
        p->pos++;
    } else if (c >= '1' && c <= '9') {
        while (peek(p) >= '0' && peek(p) <= '9') {
            p->pos++;
        }
    } else {
        return NULL;
    }
    if (peek(p) == '.') {
        is_int = false;
        p->pos++;
        if (!(peek(p) >= '0' && peek(p) <= '9')) {
            return NULL;
        }
        while (peek(p) >= '0' && peek(p) <= '9') {
            p->pos++;
        }
    }
    if (peek(p) == 'e' || peek(p) == 'E') {
        is_int = false;
        p->pos++;
        if (peek(p) == '+' || peek(p) == '-') {
            p->pos++;
        }
        if (!(peek(p) >= '0' && peek(p) <= '9')) {
            return NULL;
        }
        while (peek(p) >= '0' && peek(p) <= '9') {
            p->pos++;
        }
    }

    /* The token passed grammar validation above, so strtod/strtoll must
     * consume it entirely; the end-pointer check is cheap insurance. */
    n = p->pos - start;
    tmp = (char *)malloc(n + 1u);
    if (!tmp) {
        return NULL;
    }
    memcpy(tmp, p->src + start, n);
    tmp[n] = '\0';

    v = json_new(JTYPE_NUMBER);
    if (!v) {
        free(tmp);
        return NULL;
    }

    d = strtod(tmp, &end);
    if (end != tmp + n || !isfinite(d)) {
        free(tmp);
        json_free(v);
        return NULL;
    }
    v->nval = d;

    if (is_int) {
        /* strtoll clamps to LLONG_MAX/LLONG_MIN on overflow. */
        v->ival = (int64_t)strtoll(tmp, NULL, 10);
    } else {
        v->ival = double_to_i64(d);
    }
    free(tmp);
    return v;
}

static JsonVal *parse_array(JsonParser *p, int depth) {
    JsonVal *arr;
    p->pos++; /* consume '[' */
    arr = json_new(JTYPE_ARRAY);
    if (!arr) {
        return NULL;
    }
    skip_ws(p);
    if (peek(p) == ']') {
        p->pos++;
        return arr;
    }
    for (;;) {
        JsonVal *item = parse_value(p, depth + 1);
        int c;
        if (!item) {
            json_free(arr);
            return NULL;
        }
        if (arr->len == arr->cap) {
            size_t ncap = (arr->cap == 0u) ? 4u : arr->cap * 2u;
            JsonVal **ni = (JsonVal **)realloc(arr->items, ncap * sizeof(JsonVal *));
            if (!ni) {
                json_free(item);
                json_free(arr);
                return NULL;
            }
            arr->items = ni;
            arr->cap = ncap;
        }
        arr->items[arr->len++] = item;
        skip_ws(p);
        c = peek(p);
        if (c == ',') {
            p->pos++;
            skip_ws(p);
            continue;
        }
        if (c == ']') {
            p->pos++;
            return arr;
        }
        json_free(arr);
        return NULL;
    }
}

static JsonVal *parse_object(JsonParser *p, int depth) {
    JsonVal *obj;
    p->pos++; /* consume '{' */
    obj = json_new(JTYPE_OBJECT);
    if (!obj) {
        return NULL;
    }
    skip_ws(p);
    if (peek(p) == '}') {
        p->pos++;
        return obj;
    }
    for (;;) {
        char *key;
        JsonVal *val;
        int c;
        if (peek(p) != '"') {
            json_free(obj);
            return NULL;
        }
        key = parse_string_raw(p);
        if (!key) {
            json_free(obj);
            return NULL;
        }
        skip_ws(p);
        if (peek(p) != ':') {
            free(key);
            json_free(obj);
            return NULL;
        }
        p->pos++;
        val = parse_value(p, depth + 1);
        if (!val) {
            free(key);
            json_free(obj);
            return NULL;
        }
        if (obj->len == obj->cap) {
            size_t ncap = (obj->cap == 0u) ? 4u : obj->cap * 2u;
            char **nk = (char **)realloc(obj->keys, ncap * sizeof(char *));
            JsonVal **nv;
            if (!nk) {
                free(key);
                json_free(val);
                json_free(obj);
                return NULL;
            }
            obj->keys = nk;
            nv = (JsonVal **)realloc(obj->vals, ncap * sizeof(JsonVal *));
            if (!nv) {
                free(key);
                json_free(val);
                json_free(obj);
                return NULL;
            }
            obj->vals = nv;
            obj->cap = ncap;
        }
        obj->keys[obj->len] = key;
        obj->vals[obj->len] = val;
        obj->len++;
        skip_ws(p);
        c = peek(p);
        if (c == ',') {
            p->pos++;
            skip_ws(p);
            continue;
        }
        if (c == '}') {
            p->pos++;
            return obj;
        }
        json_free(obj);
        return NULL;
    }
}

static JsonVal *parse_value(JsonParser *p, int depth) {
    int c;
    if (depth > JSON_MINI_MAX_DEPTH) {
        return NULL;
    }
    skip_ws(p);
    c = peek(p);
    switch (c) {
        case '{':
            return parse_object(p, depth);
        case '[':
            return parse_array(p, depth);
        case '"': {
            char *s = parse_string_raw(p);
            JsonVal *v;
            if (!s) {
                return NULL;
            }
            v = json_new(JTYPE_STRING);
            if (!v) {
                free(s);
                return NULL;
            }
            v->sval = s;
            return v;
        }
        case 't': {
            JsonVal *v;
            if (!match_literal(p, "true")) {
                return NULL;
            }
            v = json_new(JTYPE_BOOL);
            if (v) {
                v->bval = true;
            }
            return v;
        }
        case 'f': {
            JsonVal *v;
            if (!match_literal(p, "false")) {
                return NULL;
            }
            v = json_new(JTYPE_BOOL);
            if (v) {
                v->bval = false;
            }
            return v;
        }
        case 'n':
            if (!match_literal(p, "null")) {
                return NULL;
            }
            return json_new(JTYPE_NULL);
        default:
            if (c == '-' || (c >= '0' && c <= '9')) {
                return parse_number(p);
            }
            return NULL;
    }
}

JsonVal *json_parse(const char *src, size_t len) {
    JsonParser p;
    JsonVal *v;
    if (!src) {
        return NULL;
    }
    p.src = src;
    p.len = len;
    p.pos = 0u;
    v = parse_value(&p, 0);
    if (!v) {
        return NULL;
    }
    skip_ws(&p);
    if (p.pos != p.len) {
        json_free(v);
        return NULL; /* trailing garbage after the root value */
    }
    return v;
}

void json_free(JsonVal *v) {
    size_t i;
    if (!v) {
        return;
    }
    switch (v->type) {
        case JTYPE_STRING:
            free(v->sval);
            break;
        case JTYPE_ARRAY:
            for (i = 0u; i < v->len; ++i) {
                json_free(v->items[i]);
            }
            free(v->items);
            break;
        case JTYPE_OBJECT:
            for (i = 0u; i < v->len; ++i) {
                free(v->keys[i]);
                json_free(v->vals[i]);
            }
            free(v->keys);
            free(v->vals);
            break;
        default:
            break;
    }
    free(v);
}

const JsonVal *json_obj_get(const JsonVal *obj, const char *key) {
    size_t i;
    if (!obj || obj->type != JTYPE_OBJECT || !key) {
        return NULL;
    }
    for (i = 0u; i < obj->len; ++i) {
        if (strcmp(obj->keys[i], key) == 0) {
            return obj->vals[i];
        }
    }
    return NULL;
}

const char *json_get_str(const JsonVal *obj, const char *key, const char *def) {
    const JsonVal *v = json_obj_get(obj, key);
    return (v && v->type == JTYPE_STRING) ? v->sval : def;
}

int64_t json_get_i64(const JsonVal *obj, const char *key, int64_t def) {
    const JsonVal *v = json_obj_get(obj, key);
    return (v && v->type == JTYPE_NUMBER) ? v->ival : def;
}

double json_get_f64(const JsonVal *obj, const char *key, double def) {
    const JsonVal *v = json_obj_get(obj, key);
    return (v && v->type == JTYPE_NUMBER) ? v->nval : def;
}

bool json_get_bool(const JsonVal *obj, const char *key, bool def) {
    const JsonVal *v = json_obj_get(obj, key);
    return (v && v->type == JTYPE_BOOL) ? v->bval : def;
}

const JsonVal *json_arr_get(const JsonVal *arr, size_t idx) {
    if (!arr || arr->type != JTYPE_ARRAY || idx >= arr->len) {
        return NULL;
    }
    return arr->items[idx];
}

size_t json_arr_len(const JsonVal *arr) {
    return (arr && arr->type == JTYPE_ARRAY) ? arr->len : 0u;
}

int64_t json_as_i64(const JsonVal *v, int64_t def) {
    return (v && v->type == JTYPE_NUMBER) ? v->ival : def;
}

double json_as_double(const JsonVal *v, double def) {
    return (v && v->type == JTYPE_NUMBER) ? v->nval : def;
}

void json_write_escaped(FILE *fp, const char *s) {
    const unsigned char *p;
    if (!fp || !s) {
        return;
    }
    fputc('"', fp);
    for (p = (const unsigned char *)s; *p != 0u; ++p) {
        unsigned char c = *p;
        switch (c) {
            case '"':  fputs("\\\"", fp); break;
            case '\\': fputs("\\\\", fp); break;
            case '\b': fputs("\\b", fp);  break;
            case '\f': fputs("\\f", fp);  break;
            case '\n': fputs("\\n", fp);  break;
            case '\r': fputs("\\r", fp);  break;
            case '\t': fputs("\\t", fp);  break;
            default:
                if (c < 0x20) {
                    fprintf(fp, "\\u%04x", (unsigned int)c);
                } else {
                    fputc((int)c, fp);
                }
                break;
        }
    }
    fputc('"', fp);
}
