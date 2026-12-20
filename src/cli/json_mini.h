#ifndef JSON_MINI_H_
#define JSON_MINI_H_

/*
 * json_mini.h — minimal, zero-dependency DOM/tree JSON parser (pure C11).
 *
 * Strict RFC 8259 subset: objects, arrays, strings (with full \uXXXX and
 * surrogate-pair decoding to UTF-8), numbers (exact int64 in ival, double in
 * nval; non-finite results such as 1e999 are rejected), booleans, and null.
 * Trailing commas, leading zeros, raw control characters in strings, lone
 * UTF-16 surrogates, and trailing garbage after the root value are all syntax
 * errors. U+0000 is rejected because it cannot be represented in a
 * NUL-terminated C string. Recursion depth is capped at 64 so hostile input
 * cannot overflow the stack.
 *
 * All memory is owned by the tree; release everything with json_free().
 * Accessors never fail: they return the caller's default when the key or
 * index is missing or the JSON type does not match.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h> /* FILE */

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    JTYPE_NULL = 0,
    JTYPE_BOOL,
    JTYPE_NUMBER,
    JTYPE_STRING,
    JTYPE_ARRAY,
    JTYPE_OBJECT
} JsonType;

typedef struct JsonVal JsonVal;

struct JsonVal {
    JsonType type;

    bool bval;    /* JTYPE_BOOL */
    double nval;  /* JTYPE_NUMBER: value as double */
    int64_t ival; /* JTYPE_NUMBER: value as int64 — exact for integer literals,
                     clamped to INT64_MIN/INT64_MAX on overflow, truncated
                     toward zero for fractional/exponent literals */
    char *sval;   /* JTYPE_STRING: owned, unescaped, NUL-terminated UTF-8 */

    /* JTYPE_ARRAY uses items[0..len); JTYPE_OBJECT uses keys/vals[0..len).
     * len and cap are shared between the two representations. */
    JsonVal **items; /* array elements */
    char **keys;     /* object keys (owned, NUL-terminated) */
    JsonVal **vals;  /* object values */
    size_t len;      /* element count (array or object) */
    size_t cap;      /* allocated capacity of items / keys+vals */
};

/* Parse src[0..len) as exactly one JSON document (trailing non-whitespace is
 * an error). src does not need to be NUL-terminated. Returns the root value,
 * or NULL on syntax error, depth-limit exceedance, or allocation failure. */
JsonVal *json_parse(const char *src, size_t len);

/* Recursively free a tree returned by json_parse. NULL-safe. */
void json_free(JsonVal *v);

/* Object access: first matching key, or NULL when absent / not an object. */
const JsonVal *json_obj_get(const JsonVal *obj, const char *key);

/* Typed convenience accessors: return def when the key is missing or the
 * value has the wrong JSON type. */
const char *json_get_str(const JsonVal *obj, const char *key, const char *def);
int64_t json_get_i64(const JsonVal *obj, const char *key, int64_t def);
double json_get_f64(const JsonVal *obj, const char *key, double def);
bool json_get_bool(const JsonVal *obj, const char *key, bool def);

/* Array access: NULL / 0 when out of range or not an array. */
const JsonVal *json_arr_get(const JsonVal *arr, size_t idx);
size_t json_arr_len(const JsonVal *arr);

/* Scalar conversion helpers for direct JsonVal* (non-object) contexts:
 * return def when v is NULL or not a JTYPE_NUMBER. */
int64_t json_as_i64(const JsonVal *v, int64_t def);
double json_as_double(const JsonVal *v, double def);

/* Write s to fp as a complete JSON string literal, including the surrounding
 * double quotes. Escapes '"', '\\', and control characters (< 0x20) using the
 * short forms \b \f \n \r \t where applicable, else \u00XX; all other bytes
 * (including UTF-8 multibyte sequences) pass through unchanged. */
void json_write_escaped(FILE *fp, const char *s);

#ifdef __cplusplus
}
#endif

#endif /* JSON_MINI_H_ */
