/*
 * json/json_dom.c — a bounded JSON tree. See json/json_dom.h.
 */

#include "json/json_dom.h"

#include <stdlib.h>
#include <string.h>

#include "json/json_scan.h"
#include "sampling/grammar.h"

typedef struct {
    const char *p;
    int nodes;
    int max_nodes;
} Jd;

static JsonNode *parse_value(Jd *j, int depth);

static JsonNode *new_node(Jd *j, JdType type) {
    if (++j->nodes > j->max_nodes) return NULL;
    JsonNode *n = (JsonNode *)calloc(1, sizeof(*n));
    if (n) n->type = type;
    return n;
}

void jd_free(JsonNode *n) {
    if (!n) return;
    for (int i = 0; i < n->n; i++) {
        jd_free(n->v[i]);
        if (n->k) free(n->k[i]);
    }
    free(n->v);
    free(n->k);
    free(n->text);
    free(n);
}

/* Room for one more child (and key). */
static int grow(JsonNode *p) {
    int cap      = p->cap ? p->cap * 2 : 4;
    JsonNode **v = (JsonNode **)realloc(p->v, (size_t)cap * sizeof(*v));
    if (!v) return 0;
    p->v = v;
    if (p->type == JD_OBJ) {
        char **k = (char **)realloc(p->k, (size_t)cap * sizeof(*k));
        if (!k) return 0;
        p->k = k;
    }
    p->cap = cap;
    return 1;
}

/* Appends a child (and its key, for an object); takes both on success, frees them on failure. */
static int add_child(JsonNode *parent, char *key, JsonNode *child) {
    if (parent->n == parent->cap && !grow(parent)) {
        free(key);
        jd_free(child);
        return 0;
    }
    if (parent->type == JD_OBJ) parent->k[parent->n] = key;
    parent->v[parent->n++] = child;
    return 1;
}

static JsonNode *parse_string(Jd *j) {
    JsonNode *n = new_node(j, JD_STR);
    if (!n) return NULL;
    n->text = json_parse_string_heap(&j->p);
    if (n->text) return n;
    jd_free(n);
    return NULL;
}

/* A number is the longest run of number characters, accepted only when it is valid JSON. */
static JsonNode *parse_number(Jd *j) {
    size_t len = strspn(j->p, "+-.0123456789eE");
    JsonGrammarState g;
    json_grammar_init(&g);
    for (size_t i = 0; i < len; i++) json_grammar_step(&g, j->p[i]);
    json_grammar_finalize(&g);
    if (len == 0 || !json_grammar_is_complete(&g)) return NULL;
    JsonNode *n = new_node(j, JD_NUM);
    if (!n) return NULL;
    n->text = strndup(j->p, len);
    j->p += len;
    if (n->text) return n;
    jd_free(n);
    return NULL;
}

static JsonNode *parse_word(Jd *j) {
    static const struct {
        const char *word;
        JdType type;
        int b;
    } k_words[] = {{"true", JD_BOOL, 1}, {"false", JD_BOOL, 0}, {"null", JD_NULL, 0}};
    for (size_t i = 0; i < sizeof(k_words) / sizeof(k_words[0]); i++) {
        size_t len = strlen(k_words[i].word);
        if (strncmp(j->p, k_words[i].word, len) != 0) continue;
        JsonNode *n = new_node(j, k_words[i].type);
        j->p += len;
        if (n) n->b = k_words[i].b;
        return n;
    }
    return NULL;
}

/* After an element: ',' (more follow) or the closing bracket; 1 to go on, 0 when done or bad. */
static int next_element(Jd *j, char close, int *ok) {
    json_skip_ws(&j->p);
    if (*j->p == ',') {
        j->p++;
        json_skip_ws(&j->p);
        return 1;
    }
    *ok = *j->p == close;
    if (*ok) j->p++;
    return 0;
}

static JsonNode *parse_array(Jd *j, int depth) {
    JsonNode *a = new_node(j, JD_ARR);
    if (!a) return NULL;
    j->p++;
    json_skip_ws(&j->p);
    int ok = 1;
    if (*j->p == ']') {
        j->p++;
        return a;
    }
    do {
        JsonNode *c = parse_value(j, depth + 1);
        if (!c || !add_child(a, NULL, c)) {
            jd_free(a);
            return NULL;
        }
    } while (next_element(j, ']', &ok));
    if (ok) return a;
    jd_free(a);
    return NULL;
}

/* One "key": value member. */
static int parse_member(Jd *j, JsonNode *o, int depth) {
    if (*j->p != '"') return 0;
    char *key = json_parse_string_heap(&j->p);
    if (!key) return 0;
    if (!json_expect_char(&j->p, ':')) {
        free(key);
        return 0;
    }
    json_skip_ws(&j->p);
    JsonNode *c = parse_value(j, depth + 1);
    if (!c) {
        free(key);
        return 0;
    }
    return add_child(o, key, c);
}

static JsonNode *parse_object(Jd *j, int depth) {
    JsonNode *o = new_node(j, JD_OBJ);
    if (!o) return NULL;
    j->p++;
    json_skip_ws(&j->p);
    int ok = 1;
    if (*j->p == '}') {
        j->p++;
        return o;
    }
    do {
        if (!parse_member(j, o, depth)) {
            jd_free(o);
            return NULL;
        }
    } while (next_element(j, '}', &ok));
    if (ok) return o;
    jd_free(o);
    return NULL;
}

static JsonNode *parse_value(Jd *j, int depth) {
    if (depth > JD_MAX_DEPTH) return NULL;
    json_skip_ws(&j->p);
    switch (*j->p) {
        case '{':
            return parse_object(j, depth);
        case '[':
            return parse_array(j, depth);
        case '"':
            return parse_string(j);
        default:
            return (*j->p && strchr("-0123456789", *j->p)) ? parse_number(j) : parse_word(j);
    }
}

JsonNode *jd_parse_ex(const char *text, int max_nodes) {
    if (!text || max_nodes < 1) return NULL;
    Jd j        = {text, 0, max_nodes};
    JsonNode *n = parse_value(&j, 0);
    if (!n) return NULL;
    json_skip_ws(&j.p);
    if (*j.p == '\0') return n;
    jd_free(n);
    return NULL;
}

JsonNode *jd_parse(const char *text) {
    return jd_parse_ex(text, JD_MAX_NODES);
}

const JsonNode *jd_get(const JsonNode *n, const char *key) {
    if (!n || n->type != JD_OBJ) return NULL;
    for (int i = n->n - 1; i >= 0; i--) /* a repeated key: the last wins, as in most parsers */
        if (strcmp(n->k[i], key) == 0) return n->v[i];
    return NULL;
}

const char *jd_str(const JsonNode *n) {
    return n && n->type == JD_STR ? n->text : NULL;
}

/* An array or object: the members between brackets, each object member after its key. */
static void write_container(JsonBuf *jb, const JsonNode *n) {
    jb_raw(jb, n->type == JD_ARR ? "[" : "{");
    for (int i = 0; i < n->n; i++) {
        if (i) jb_raw(jb, ",");
        if (n->type == JD_OBJ) jb_key(jb, n->k[i]);
        jd_write(jb, n->v[i]);
    }
    jb_raw(jb, n->type == JD_ARR ? "]" : "}");
}

void jd_write(JsonBuf *jb, const JsonNode *n) {
    switch (n->type) {
        case JD_NULL:
            jb_raw(jb, "null");
            break;
        case JD_BOOL:
            jb_raw(jb, n->b ? "true" : "false");
            break;
        case JD_NUM:
            jb_raw(jb, n->text);
            break;
        case JD_STR:
            jb_str(jb, n->text);
            break;
        default:
            write_container(jb, n);
    }
}

char *jd_dump(const JsonNode *n) {
    JsonBuf jb;
    jb_init(&jb);
    jd_write(&jb, n);
    return jb_finish(&jb);
}
