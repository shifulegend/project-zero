/*
 * api/json_schema_compile.c — json_schema_compile(): JSON Schema text into a JsonSchema. See
 * api/json_schema_compile.h for the subset.
 *
 * A sub-schema is read in two steps: one pass over its members records where each known keyword's
 * value starts (an unknown keyword is refused there), then the keywords are read in the order that
 * suits them (type before properties, properties before required).
 */

#include "api/json_schema_compile.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/json_scan.h"
#include "json/json_write.h"
#include "sampling/grammar.h"

typedef struct {
    JsonSchema *s;
    char *err;
    size_t errcap;
} Cx;

/* Always 0, so a caller can `return refuse(...)`. */
static int refuse(Cx *c, const char *fmt, const char *arg) {
    if (c->err && c->errcap) snprintf(c->err, c->errcap, fmt, arg);
    return 0;
}

/* Where each supported keyword's value starts in the sub-schema being read. */
typedef struct {
    const char *type, *properties, *required, *enum_values, *const_value, *items, *additional;
} Keywords;

static const struct {
    const char *name;
    size_t off;
} k_keywords[] = {
    {"type", offsetof(Keywords, type)},
    {"properties", offsetof(Keywords, properties)},
    {"required", offsetof(Keywords, required)},
    {"enum", offsetof(Keywords, enum_values)},
    {"const", offsetof(Keywords, const_value)},
    {"items", offsetof(Keywords, items)},
    {"additionalProperties", offsetof(Keywords, additional)},
};

/* Annotations: read and ignored. */
static const char *const k_annotations[] = {"description", "title",   "$schema", "$id",
                                            "$comment",    "default", "examples"};

static int is_annotation(const char *key) {
    for (size_t i = 0; i < sizeof(k_annotations) / sizeof(k_annotations[0]); i++)
        if (strcmp(key, k_annotations[i]) == 0) return 1;
    return 0;
}

/* Records the keyword's value start, or refuses an unknown keyword. */
static int note_keyword(Cx *c, Keywords *kw, const char *key, const char *value) {
    for (size_t i = 0; i < sizeof(k_keywords) / sizeof(k_keywords[0]); i++)
        if (strcmp(key, k_keywords[i].name) == 0) {
            *(const char **)((char *)kw + k_keywords[i].off) = value;
            return 1;
        }
    if (is_annotation(key)) return 1;
    return refuse(c, "unsupported JSON Schema keyword \"%s\"", key);
}

/* Reads the members of the object at *p, leaving *p after its closing brace. */
static int scan_keywords(Cx *c, const char **p, Keywords *kw) {
    if (!json_expect_char(p, '{')) return refuse(c, "%s", "a schema must be a JSON object");
    json_skip_ws(p);
    while (**p && **p != '}') {
        char key[64];
        if (!json_parse_string(p, key, sizeof(key)) || !json_expect_char(p, ':'))
            return refuse(c, "%s", "the schema is not valid JSON");
        json_skip_ws(p);
        const char *value = *p;
        json_skip_value(p);
        if (*p == value) return refuse(c, "%s", "the schema is not valid JSON");
        if (!note_keyword(c, kw, key, value)) return 0;
        json_skip_ws(p);
        if (**p == ',') (*p)++;
        json_skip_ws(p);
    }
    return json_expect_char(p, '}') ? 1 : refuse(c, "%s", "the schema is not valid JSON");
}

/* ── type ─────────────────────────────────────────────────────────────────────────────── */

static const struct {
    const char *name;
    unsigned bit;
} k_types[] = {{"string", SCHEMA_T_STRING},   {"number", SCHEMA_T_NUMBER},
               {"integer", SCHEMA_T_INTEGER}, {"boolean", SCHEMA_T_BOOLEAN},
               {"null", SCHEMA_T_NULL},       {"object", SCHEMA_T_OBJECT},
               {"array", SCHEMA_T_ARRAY}};

static int add_type(Cx *c, const char **p, unsigned *mask) {
    char name[32];
    if (!json_parse_string(p, name, sizeof(name))) return refuse(c, "%s", "type must be a string");
    for (size_t i = 0; i < sizeof(k_types) / sizeof(k_types[0]); i++)
        if (strcmp(name, k_types[i].name) == 0) {
            *mask |= k_types[i].bit;
            return 1;
        }
    return refuse(c, "unsupported JSON Schema type \"%s\"", name);
}

/* "type": "name" or ["name", ...]. */
static int parse_types(Cx *c, const char *v, unsigned *mask) {
    const char *p = v;
    if (*p != '[') return add_type(c, &p, mask);
    p++;
    json_skip_ws(&p);
    while (*p && *p != ']') {
        if (!add_type(c, &p, mask)) return 0;
        json_skip_ws(&p);
        if (*p == ',') p++;
        json_skip_ws(&p);
    }
    if (*mask == 0) return refuse(c, "%s", "type must name at least one type");
    return 1;
}

/* ── enum and const ───────────────────────────────────────────────────────────────────── */

/* Longest literal (a property name or an enum value) in bytes; SchemaLit.len is 16 bits. */
#define LIT_MAX 4096

/* 1 when the JSON string starting at `p` (its opening quote) holds a \u0000 escape. A NUL ends
 * a C string, so such a literal would be matched cut short: the schema is refused instead. */
static int raw_has_nul(const char *p) {
    for (p++; *p && *p != '"'; p++) {
        if (*p != '\\') continue;
        if (p[1] == 'u' && strncmp(p + 2, "0000", 4) == 0) return 1;
        if (p[1]) p++;
    }
    return 0;
}

/* The text of a string value, quoted and escaped; NULL on allocation failure. */
static char *quoted(const char *s) {
    JsonBuf jb;
    jb_init(&jb);
    jb_str(&jb, s);
    return jb_finish(&jb);
}

/* A JSON number at *p, copied as written; its kind includes INTEGER when it has no fraction or
 * exponent. NULL when the token is not a valid JSON number. */
static char *literal_number(const char **p, unsigned *kind) {
    size_t n = strspn(*p, "+-.0123456789eE");
    JsonGrammarState g;
    json_grammar_init(&g);
    for (size_t i = 0; i < n; i++) json_grammar_step(&g, (*p)[i]);
    json_grammar_finalize(&g);
    if (n == 0 || !json_grammar_is_complete(&g)) return NULL;
    *kind = SCHEMA_T_NUMBER;
    if (strspn(*p, "-0123456789") == n) *kind |= SCHEMA_T_INTEGER;
    char *text = strndup(*p, n);
    *p += n;
    return text;
}

/* true, false or null at *p: the text, or NULL. */
static char *literal_word(const char **p, unsigned *kind) {
    static const struct {
        const char *word;
        unsigned kind;
    } k_words[] = {
        {"true", SCHEMA_T_BOOLEAN}, {"false", SCHEMA_T_BOOLEAN}, {"null", SCHEMA_T_NULL}};
    for (size_t i = 0; i < sizeof(k_words) / sizeof(k_words[0]); i++) {
        size_t n = strlen(k_words[i].word);
        if (strncmp(*p, k_words[i].word, n) != 0) continue;
        *p += n;
        *kind = k_words[i].kind;
        return strdup(k_words[i].word);
    }
    return NULL;
}

/* The JSON text of the enum / const value at *p (heap) and its SCHEMA_T_* kind. */
static char *literal_text(const char **p, unsigned *kind) {
    json_skip_ws(p);
    if (**p == '"') {
        if (raw_has_nul(*p)) return NULL;
        char *s = json_parse_string_heap(p);
        char *q = s ? quoted(s) : NULL;
        free(s);
        *kind = SCHEMA_T_STRING;
        return q;
    }
    char *w = literal_word(p, kind);
    return w ? w : literal_number(p, kind);
}

/* Reads one literal into *out; a type list, when the schema has one, must allow it. */
static int read_literal(Cx *c, const char **p, unsigned types, SchemaLit *out) {
    unsigned kind = 0;
    char *text    = literal_text(p, &kind);
    if (!text || strlen(text) > LIT_MAX) {
        free(text);
        return refuse(
            c, "%s", "enum and const take strings (without \\u0000), numbers, true, false or null");
    }
    if (types && !(kind & types)) {
        free(text);
        return refuse(c, "%s", "an enum or const value does not match the schema's type");
    }
    out->text = text;
    out->len  = (unsigned short)strlen(text);
    return 1;
}

static int add_enum_value(Cx *c, const char **p, unsigned types, SchemaNode *n) {
    if (n->n_enum >= SCHEMA_MAX_ENUM) return refuse(c, "%s", "enum has more than 64 values");
    if (!read_literal(c, p, types, &n->enums[n->n_enum])) return 0;
    n->n_enum++;
    return 1;
}

/* "enum": [values] or "const": value. */
static int parse_enum(Cx *c, const char *v, int is_const, unsigned types, SchemaNode *n) {
    const char *p = v;
    n->enums      = (SchemaLit *)calloc(SCHEMA_MAX_ENUM, sizeof(SchemaLit));
    if (!n->enums) return refuse(c, "%s", "out of memory");
    if (is_const) return add_enum_value(c, &p, types, n);
    if (!json_expect_char(&p, '[')) return refuse(c, "%s", "enum must be an array");
    json_skip_ws(&p);
    while (*p && *p != ']') {
        if (!add_enum_value(c, &p, types, n)) return 0;
        json_skip_ws(&p);
        if (*p == ',') p++;
        json_skip_ws(&p);
    }
    return n->n_enum ? 1 : refuse(c, "%s", "enum must have at least one value");
}

/* ── object and array ─────────────────────────────────────────────────────────────────── */

static int compile_node(Cx *c, const char **p, int depth, int *out);

static int find_prop(const SchemaNode *n, const char *quoted_name) {
    for (int j = 0; j < n->n_props; j++)
        if (strcmp(n->props[j].name.text, quoted_name) == 0) return j;
    return -1;
}

/* One "name": {schema} member of "properties", the cursor at the key. */
static int add_property(Cx *c, const char **p, SchemaNode *n, int depth) {
    char key[LIT_MAX];
    json_skip_ws(p);
    if (**p == '"' && raw_has_nul(*p)) return refuse(c, "%s", "a property name holds \\u0000");
    if (!json_parse_string(p, key, sizeof(key)) || !json_expect_char(p, ':'))
        return refuse(c, "%s", "properties is not valid JSON");
    if (strlen(key) >= sizeof(key) - 1) return refuse(c, "%s", "a property name is too long");
    if (n->n_props >= SCHEMA_MAX_PROPS) return refuse(c, "%s", "more than 64 properties");
    char *name = quoted(key);
    if (!name) return refuse(c, "%s", "out of memory");
    if (find_prop(n, name) >= 0) {
        free(name);
        return refuse(c, "properties repeats the name \"%s\"", key);
    }
    SchemaProp *pr = &n->props[n->n_props++];
    pr->name.text  = name;
    pr->name.len   = (unsigned short)strlen(name);
    int child      = 0;
    if (!compile_node(c, p, depth + 1, &child)) return 0;
    pr->node = (unsigned char)child;
    return 1;
}

static int parse_properties(Cx *c, const char *v, SchemaNode *n, int depth) {
    const char *p = v;
    if (!json_expect_char(&p, '{')) return refuse(c, "%s", "properties must be an object");
    json_skip_ws(&p);
    while (*p && *p != '}') {
        if (!add_property(c, &p, n, depth)) return 0;
        json_skip_ws(&p);
        if (*p == ',') p++;
        json_skip_ws(&p);
    }
    return 1;
}

/* "required": ["name", ...]; every name must be a listed property. */
static int parse_required(Cx *c, const char *v, SchemaNode *n) {
    const char *p = v;
    if (!json_expect_char(&p, '[')) return refuse(c, "%s", "required must be an array");
    json_skip_ws(&p);
    while (*p && *p != ']') {
        char key[LIT_MAX];
        if (!json_parse_string(&p, key, sizeof(key))) return refuse(c, "%s", "required is bad");
        char *name = quoted(key);
        int j      = name ? find_prop(n, name) : -1;
        free(name);
        if (j < 0) return refuse(c, "required names \"%s\", which is not in properties", key);
        n->props[j].required = 1;
        n->req_mask |= (uint64_t)1 << j;
        json_skip_ws(&p);
        if (*p == ',') p++;
        json_skip_ws(&p);
    }
    return 1;
}

/* An object schema lists its properties unless it says no other property is allowed. */
static int build_object(Cx *c, SchemaNode *n, const Keywords *kw, int depth) {
    int closed = 0;
    if (kw->additional) {
        closed = strncmp(kw->additional, "false", 5) == 0;
        if (!closed && strncmp(kw->additional, "true", 4) != 0)
            return refuse(c, "%s",
                          "JSON Schema keyword \"additionalProperties\" must be true or false");
    }
    n->props = (SchemaProp *)calloc(SCHEMA_MAX_PROPS, sizeof(SchemaProp));
    if (!n->props) return refuse(c, "%s", "out of memory");
    if (kw->properties && !parse_properties(c, kw->properties, n, depth)) return 0;
    if (!kw->properties && !closed)
        return refuse(c, "%s",
                      "an object schema needs \"properties\" (or additionalProperties false)");
    return kw->required ? parse_required(c, kw->required, n) : 1;
}

static int build_array(Cx *c, SchemaNode *n, const Keywords *kw, int depth) {
    if (!kw->items) return refuse(c, "%s", "an array schema needs \"items\"");
    const char *p = kw->items;
    int child     = 0;
    if (!compile_node(c, &p, depth + 1, &child)) return 0;
    n->items = (unsigned char)child;
    return 1;
}

/* ── one sub-schema ───────────────────────────────────────────────────────────────────── */

/* The types a schema without "type" is read as: its object or array keywords decide. */
static unsigned inferred_types(const Keywords *kw) {
    if (kw->properties || kw->required || kw->additional) return SCHEMA_T_OBJECT;
    return kw->items ? SCHEMA_T_ARRAY : 0;
}

static int build_literals(Cx *c, SchemaNode *n, const Keywords *kw, unsigned types) {
    if (kw->enum_values && kw->const_value)
        return refuse(c, "%s", "enum and const cannot be combined");
    const char *v = kw->enum_values ? kw->enum_values : kw->const_value;
    return parse_enum(c, v, kw->const_value != NULL, types, n);
}

static int build_structure(Cx *c, SchemaNode *n, const Keywords *kw, int depth) {
    if ((n->types & SCHEMA_T_OBJECT) && !build_object(c, n, kw, depth)) return 0;
    return (n->types & SCHEMA_T_ARRAY) ? build_array(c, n, kw, depth) : 1;
}

static int build_node(Cx *c, SchemaNode *n, const Keywords *kw, int depth) {
    unsigned types = 0;
    if (kw->type && !parse_types(c, kw->type, &types)) return 0;
    if (kw->enum_values || kw->const_value) return build_literals(c, n, kw, types);
    if (!types) types = inferred_types(kw);
    if (!types) return refuse(c, "%s", "a schema needs \"type\", \"enum\" or \"const\"");
    n->types = (unsigned char)types;
    return build_structure(c, n, kw, depth);
}

static int compile_node(Cx *c, const char **p, int depth, int *out) {
    if (depth >= SCHEMA_MAX_DEPTH) return refuse(c, "%s", "the schema nests deeper than 16 levels");
    if (c->s->n_nodes >= SCHEMA_MAX_NODES) return refuse(c, "%s", "the schema has over 128 parts");
    Keywords kw;
    memset(&kw, 0, sizeof(kw));
    if (!scan_keywords(c, p, &kw)) return 0;
    int idx = c->s->n_nodes++;
    *out    = idx;
    return build_node(c, &c->s->nodes[idx], &kw, depth);
}

int json_schema_compile(const char *text, JsonSchema **out, char *err, size_t errcap) {
    *out = NULL;
    Cx c = {(JsonSchema *)calloc(1, sizeof(JsonSchema)), err, errcap};
    if (!c.s) return refuse(&c, "%s", "out of memory");
    const char *p = text;
    int root      = 0;
    if (!compile_node(&c, &p, 0, &root)) {
        json_schema_free(c.s);
        return 0;
    }
    *out = c.s;
    return 1;
}

/* ── a call to one of several functions ───────────────────────────────────────────────── */

/* Node 0 is {"name": <enum of the names>, "arguments": <by name>}; node 1 is the name enum. */
static int calls_root(Cx *c, const ToolCallSpec *specs, int n) {
    JsonSchema *s = c->s;
    SchemaNode *r = &s->nodes[0];
    SchemaNode *e = &s->nodes[1];
    s->n_nodes    = 2;
    r->types      = SCHEMA_T_OBJECT;
    r->props      = (SchemaProp *)calloc(SCHEMA_MAX_PROPS, sizeof(SchemaProp));
    r->dispatch   = (unsigned char *)calloc((size_t)n, 1);
    e->enums      = (SchemaLit *)calloc((size_t)n, sizeof(SchemaLit));
    if (!r->props || !r->dispatch || !e->enums) return refuse(c, "%s", "out of memory");
    for (int i = 0; i < n; i++) {
        e->enums[i].text = quoted(specs[i].name);
        if (!e->enums[i].text) return refuse(c, "%s", "out of memory");
        e->enums[i].len = (unsigned short)strlen(e->enums[i].text);
        e->n_enum++;
    }
    static const char *const k_keys[] = {"\"name\"", "\"arguments\""};
    for (int j = 0; j < 2; j++) {
        r->props[j].name.text = strdup(k_keys[j]);
        if (!r->props[j].name.text) return refuse(c, "%s", "out of memory");
        r->props[j].name.len = (unsigned short)strlen(k_keys[j]);
        r->props[j].required = 1;
        r->n_props++;
    }
    r->props[0].node = 1;
    r->req_mask      = 3;
    return 1;
}

/* Compiles the arguments schema of spec `i` and records it as that name's node. */
static int calls_add(Cx *c, const ToolCallSpec *sp, int i) {
    const char *p = sp->arguments;
    int idx       = 0;
    if (!compile_node(c, &p, 1, &idx)) {
        char why[256];
        snprintf(why, sizeof(why), "%s", c->err ? c->err : "");
        if (c->err && c->errcap) snprintf(c->err, c->errcap, "\"%.40s\": %.150s", sp->name, why);
        return 0;
    }
    c->s->nodes[0].dispatch[i] = (unsigned char)idx;
    if (i == 0) c->s->nodes[0].props[1].node = (unsigned char)idx;
    return 1;
}

int json_schema_compile_calls(const ToolCallSpec *specs, int n, JsonSchema **out, char *err,
                              size_t errcap) {
    *out = NULL;
    Cx c = {(JsonSchema *)calloc(1, sizeof(JsonSchema)), err, errcap};
    if (!c.s) return refuse(&c, "%s", "out of memory");
    int ok = n >= 1 && n <= SCHEMA_MAX_ENUM && calls_root(&c, specs, n);
    for (int i = 0; ok && i < n; i++) ok = calls_add(&c, &specs[i], i);
    if (!ok) {
        if (n < 1 || n > SCHEMA_MAX_ENUM) refuse(&c, "%s", "a call takes 1 to 64 functions");
        json_schema_free(c.s);
        return 0;
    }
    *out = c.s;
    return 1;
}
