/*
 * schema_grammar.c — the byte-level automaton behind response_format "json_schema". See
 * sampling/schema_grammar.h.
 *
 * Every open value is a frame on a small stack (an object being written, an array, a literal being
 * matched, a string or number in progress). A byte goes to the top frame; a frame that closes on a
 * byte that belongs to its parent (a number ends on ',') asks for the byte again (R_REDO). Strings,
 * numbers and true / false / null reuse the RFC 8259 states of grammar_json.c.
 */

#include "sampling/schema_grammar.h"

#include <stdlib.h>
#include <string.h>

#include "sampling/grammar.h"

/* What a frame expects next. */
enum {
    PH_VALUE,     /* the first byte of the value of `node` */
    PH_SCALAR,    /* a string, number, true, false or null in progress (`sstate`) */
    PH_ENUM,      /* matching one of the enum literals (`mask`, `pos`) */
    PH_OBJ_FIRST, /* after '{': a key or '}' */
    PH_OBJ_KEY,   /* after ',': a key */
    PH_OBJ_NAME,  /* inside a key, matching the property names (`mask`, `pos`) */
    PH_OBJ_COLON, /* key done (`mask` = its property index): ':' */
    PH_OBJ_AFTER, /* a value done: ',' or '}' */
    PH_ARR_FIRST, /* after '[': a value or ']' */
    PH_ARR_AFTER  /* a value done: ',' or ']' */
};

enum { R_BAD = 0, R_OK = 1, R_REDO = 2 }; /* R_REDO: the byte is for the parent frame */

void json_schema_free(JsonSchema *s) {
    if (!s) return;
    for (int i = 0; i < s->n_nodes; i++) {
        SchemaNode *n = &s->nodes[i];
        for (int j = 0; n->props && j < n->n_props; j++) free(n->props[j].name.text);
        for (int j = 0; n->enums && j < n->n_enum; j++) free(n->enums[j].text);
        free(n->props);
        free(n->enums);
        free(n->dispatch);
    }
    free(s);
}

static int is_ws(char c) {
    return c == ' ' || c == '\n';
}

/* The phases where one space or newline may stand between tokens. */
static int structural(unsigned char phase) {
    return phase != PH_SCALAR && phase != PH_ENUM && phase != PH_OBJ_NAME;
}

static int push(SchemaGrammar *g, int node) {
    if (g->sp >= SCHEMA_MAX_DEPTH) return 0;
    SchemaFrame *f = &g->st[g->sp++];
    memset(f, 0, sizeof(*f));
    f->node  = (unsigned char)node;
    f->phase = PH_VALUE;
    return 1;
}

static void pop(SchemaGrammar *g) {
    if (--g->sp == 0) g->done = 1;
}

void schema_grammar_init(SchemaGrammar *g, const JsonSchema *schema) {
    memset(g, 0, sizeof(*g));
    g->schema = schema;
    g->ws     = 1; /* no whitespace before the document */
    push(g, 0);
}

/* ── Literal matching: enum values and property names ───────────────────────────────────── */

static const SchemaLit *lit_at(const SchemaNode *n, int phase, int j) {
    return phase == PH_ENUM ? &n->enums[j] : &n->props[j].name;
}

/* Keeps the candidates whose next byte is `c` and moves on; 0 when none is left. */
static int match_narrow(const SchemaNode *n, SchemaFrame *f, char c) {
    uint64_t next = 0;
    for (int j = 0; j < 64; j++) {
        if (!((f->mask >> j) & 1)) continue;
        const SchemaLit *l = lit_at(n, f->phase, j);
        if (f->pos < l->len && l->text[f->pos] == c) next |= (uint64_t)1 << j;
    }
    if (!next) return 0;
    f->mask = next;
    f->pos++;
    return 1;
}

/* A candidate that ends exactly here (index) or -1; *longer is 1 when another goes on. */
static int match_complete(const SchemaNode *n, const SchemaFrame *f, int *longer) {
    int done = -1;
    *longer  = 0;
    for (int j = 0; j < 64; j++) {
        if (!((f->mask >> j) & 1)) continue;
        if (lit_at(n, f->phase, j)->len == f->pos)
            done = j;
        else
            *longer = 1;
    }
    return done;
}

static int step_enum(SchemaGrammar *g, SchemaFrame *f, const SchemaNode *n, char c) {
    int longer;
    if (match_narrow(n, f, c)) {
        int done = match_complete(n, f, &longer);
        if (done >= 0 && !longer) {
            g->pick = (unsigned char)done;
            pop(g);
        }
        return R_OK;
    }
    /* No candidate takes `c`: a number literal that is complete ends before it. */
    int done = match_complete(n, f, &longer);
    if (done < 0) return R_BAD;
    g->pick = (unsigned char)done;
    pop(g);
    return R_REDO;
}

static int step_name(SchemaFrame *f, const SchemaNode *n, char c) {
    int longer;
    if (!match_narrow(n, f, c)) return R_BAD;
    int sel = match_complete(n, f, &longer);
    if (sel >= 0) { /* the closing quote: no longer name can follow it */
        f->mask  = (uint64_t)sel;
        f->phase = PH_OBJ_COLON;
    }
    return R_OK;
}

/* ── Values ─────────────────────────────────────────────────────────────────────────────── */

static int is_digit(char c) {
    return c >= '0' && c <= '9';
}

/* The first byte of a literal word, the type it belongs to and the state after it. */
static const struct {
    char first;
    unsigned type;
    JsonState state;
} k_words[] = {{'t', SCHEMA_T_BOOLEAN, JSON_ST_LIT_TRUE_T},
               {'f', SCHEMA_T_BOOLEAN, JSON_ST_LIT_FALSE_F},
               {'n', SCHEMA_T_NULL, JSON_ST_LIT_NULL_N}};

/* The JsonState after the first byte of a number, or INVALID. */
static JsonState number_start(char c) {
    if (c == '-') return JSON_ST_NUM_INT_FIRST;
    if (c == '0') return JSON_ST_NUM_INT_ZERO;
    return is_digit(c) ? JSON_ST_NUM_INT : JSON_ST_INVALID;
}

/* The JsonState after the first byte of a scalar of the allowed `types`, or INVALID. */
static JsonState scalar_start(unsigned types, char c) {
    if (c == '"') return (types & SCHEMA_T_STRING) ? JSON_ST_STRING : JSON_ST_INVALID;
    if (types & (SCHEMA_T_NUMBER | SCHEMA_T_INTEGER)) {
        JsonState s = number_start(c);
        if (s != JSON_ST_INVALID) return s;
    }
    for (size_t i = 0; i < sizeof(k_words) / sizeof(k_words[0]); i++)
        if (c == k_words[i].first && (types & k_words[i].type)) return k_words[i].state;
    return JSON_ST_INVALID;
}

static int step_value(SchemaGrammar *g, SchemaFrame *f, const SchemaNode *n, char c) {
    if (n->n_enum) {
        f->phase = PH_ENUM;
        f->mask  = n->n_enum >= 64 ? ~(uint64_t)0 : (((uint64_t)1 << n->n_enum) - 1);
        f->pos   = 0;
        return step_enum(g, f, n, c);
    }
    if (c == '{' && (n->types & SCHEMA_T_OBJECT)) {
        f->phase = PH_OBJ_FIRST;
        return R_OK;
    }
    if (c == '[' && (n->types & SCHEMA_T_ARRAY)) {
        f->phase = PH_ARR_FIRST;
        return R_OK;
    }
    JsonState s = scalar_start(n->types, c);
    if (s == JSON_ST_INVALID) return R_BAD;
    f->phase  = PH_SCALAR;
    f->sstate = (unsigned char)s;
    return R_OK;
}

static int is_number_state(JsonState s) {
    return s >= JSON_ST_NUM_INT_FIRST && s <= JSON_ST_NUM_EXP;
}

/* A number is complete as it stands (the next byte may belong to the parent). */
static int number_may_end(JsonState s) {
    return s == JSON_ST_NUM_INT || s == JSON_ST_NUM_INT_ZERO || s == JSON_ST_NUM_FRAC ||
           s == JSON_ST_NUM_EXP;
}

static int number_char(char c) {
    return is_digit(c) || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-';
}

static int step_scalar(SchemaGrammar *g, SchemaFrame *f, const SchemaNode *n, char c) {
    JsonState s = (JsonState)f->sstate;
    if (is_number_state(s)) {
        if (!number_char(c)) {
            if (!number_may_end(s)) return R_BAD;
            pop(g);
            return R_REDO;
        }
        if (!(n->types & SCHEMA_T_NUMBER) && (c == '.' || c == 'e' || c == 'E')) return R_BAD;
    }
    JsonGrammarState t; /* one scalar: no nesting, so the stack is never touched */
    t.state = s;
    t.sp    = 0;
    t.root  = 0;
    s       = json_grammar_step(&t, c);
    if (s == JSON_ST_INVALID) return R_BAD;
    if (s == JSON_ST_DONE) {
        pop(g);
        return R_OK;
    }
    f->sstate = (unsigned char)s;
    return R_OK;
}

/* ── Objects and arrays ─────────────────────────────────────────────────────────────────── */

/* The properties the next key may name: from `idx` up to and including the first required one. */
static uint64_t cand_mask(const SchemaNode *n, int idx) {
    uint64_t m = 0;
    for (int j = idx; j < n->n_props; j++) {
        m |= (uint64_t)1 << j;
        if ((n->req_mask >> j) & 1) break;
    }
    return m;
}

static int required_from(const SchemaNode *n, int idx) {
    return idx < 64 && (n->req_mask >> idx) != 0;
}

/* After '{' (a key or '}') and after ',' (a key). */
static int step_obj_open(SchemaGrammar *g, SchemaFrame *f, const SchemaNode *n, char c) {
    if (c == '}' && f->phase == PH_OBJ_FIRST && !required_from(n, 0)) {
        pop(g);
        return R_OK;
    }
    if (c != '"') return R_BAD;
    f->mask = cand_mask(n, f->idx);
    if (!f->mask) return R_BAD;
    f->phase = PH_OBJ_NAME;
    f->pos   = 0;
    return step_name(f, n, c);
}

/* The node property j is written as: a tagged object picks it by the enum value just matched. */
static int prop_node(const SchemaGrammar *g, const SchemaNode *n, int j) {
    return (n->dispatch && j == 1) ? n->dispatch[g->pick] : n->props[j].node;
}

static int step_obj_colon(SchemaGrammar *g, SchemaFrame *f, const SchemaNode *n, char c) {
    if (c != ':') return R_BAD;
    int j    = (int)f->mask;
    f->phase = PH_OBJ_AFTER;
    f->idx   = (unsigned char)(j + 1);
    return push(g, prop_node(g, n, j)) ? R_OK : R_BAD;
}

static int step_obj_after(SchemaGrammar *g, SchemaFrame *f, const SchemaNode *n, char c) {
    if (c == ',' && f->idx < n->n_props) {
        f->phase = PH_OBJ_KEY;
        return R_OK;
    }
    if (c == '}' && !required_from(n, f->idx)) {
        pop(g);
        return R_OK;
    }
    return R_BAD;
}

static int step_arr_first(SchemaGrammar *g, SchemaFrame *f, const SchemaNode *n, char c) {
    if (c == ']') {
        pop(g);
        return R_OK;
    }
    f->phase = PH_ARR_AFTER;
    return push(g, n->items) ? R_REDO : R_BAD; /* `c` starts the first element */
}

static int step_arr_after(SchemaGrammar *g, const SchemaNode *n, char c) {
    if (c == ',') return push(g, n->items) ? R_OK : R_BAD;
    if (c != ']') return R_BAD;
    pop(g);
    return R_OK;
}

static int step_top(SchemaGrammar *g, SchemaFrame *f, char c) {
    const SchemaNode *n = &g->schema->nodes[f->node];
    switch (f->phase) {
        case PH_VALUE:
            return step_value(g, f, n, c);
        case PH_SCALAR:
            return step_scalar(g, f, n, c);
        case PH_ENUM:
            return step_enum(g, f, n, c);
        case PH_OBJ_FIRST:
        case PH_OBJ_KEY:
            return step_obj_open(g, f, n, c);
        case PH_OBJ_NAME:
            return step_name(f, n, c);
        case PH_OBJ_COLON:
            return step_obj_colon(g, f, n, c);
        case PH_OBJ_AFTER:
            return step_obj_after(g, f, n, c);
        case PH_ARR_FIRST:
            return step_arr_first(g, f, n, c);
        default:
            return step_arr_after(g, n, c);
    }
}

int schema_grammar_step(SchemaGrammar *g, char c) {
    if (g->bad) return 0;
    if (!is_ws(c)) g->ws = 0;
    while (!g->done && g->sp > 0) {
        SchemaFrame *f = &g->st[g->sp - 1];
        if (is_ws(c) && structural(f->phase)) {
            if (g->ws) break; /* a second whitespace byte in a row */
            g->ws = 1;
            return 1;
        }
        int r = step_top(g, f, c);
        if (r == R_OK) return 1;
        if (r == R_BAD) break;
    }
    g->bad = 1;
    return 0;
}

int schema_grammar_can_end(const SchemaGrammar *g) {
    if (g->bad) return 0;
    if (g->done) return 1;
    if (g->sp != 1) return 0;
    const SchemaFrame *f = &g->st[0];
    if (f->phase == PH_SCALAR) return number_may_end((JsonState)f->sstate);
    if (f->phase != PH_ENUM) return 0;
    int longer;
    return match_complete(&g->schema->nodes[f->node], f, &longer) >= 0;
}
