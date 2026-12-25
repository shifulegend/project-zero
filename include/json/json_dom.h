#ifndef TN_API_JSON_DOM_H
#define TN_API_JSON_DOM_H

/*
 * json_dom.h — a small JSON tree for the places that must rebuild JSON text (tool definitions,
 * tool-call arguments), not just skip over it. Bounded: JD_MAX_DEPTH levels, JD_MAX_NODES nodes.
 * Strings are decoded (escapes, \uXXXX) and written back escaped; numbers keep their literal text.
 */

#include <stddef.h>

#include "json/json_write.h"

#define JD_MAX_DEPTH 32
#define JD_MAX_NODES 8192

typedef enum { JD_NULL, JD_BOOL, JD_NUM, JD_STR, JD_ARR, JD_OBJ } JdType;

typedef struct JsonNode {
    JdType type;
    int b;               /* JD_BOOL */
    char *text;          /* JD_STR: the decoded string; JD_NUM: the literal */
    struct JsonNode **v; /* JD_ARR elements, or JD_OBJ values */
    char **k;            /* JD_OBJ keys (parallel to v) */
    int n, cap;
} JsonNode;

/* Parses `text` (one JSON value, nothing but whitespace after it). NULL when it is malformed,
 * nests deeper than JD_MAX_DEPTH, has more than JD_MAX_NODES nodes or on out of memory. */
JsonNode *jd_parse(const char *text);
/* jd_parse with the node cap given by the caller instead of JD_MAX_NODES (the depth cap stays).
 * For a trusted-size document that legitimately has more nodes, such as the model catalogue
 * (CAT_MAX_NODES); every other caller keeps jd_parse and its 8192-node cap. NULL for max < 1. */
JsonNode *jd_parse_ex(const char *text, int max_nodes);
void jd_free(JsonNode *n);

/* The member `key` of an object, or NULL (also when `n` is not an object). */
const JsonNode *jd_get(const JsonNode *n, const char *key);
/* The decoded string of a JD_STR node, or NULL for any other node (and for NULL). */
const char *jd_str(const JsonNode *n);

/* Appends the node as compact JSON text. */
void jd_write(JsonBuf *jb, const JsonNode *n);
/* The node as compact JSON text on the heap, or NULL on out of memory. */
char *jd_dump(const JsonNode *n);

#endif /* TN_API_JSON_DOM_H */
