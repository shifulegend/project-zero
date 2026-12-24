#ifndef TN_SCHEMA_GRAMMAR_H
#define TN_SCHEMA_GRAMMAR_H

/*
 * schema_grammar.h — JSON Schema constrained decoding (response_format "json_schema").
 *
 * A JsonSchema is the compiled form of a documented JSON Schema subset (api/json_schema_compile.h
 * builds it): type (one name or a list), properties, required, enum, const, items,
 * additionalProperties (true or false). A SchemaGrammar is a byte-level pushdown automaton over
 * it: every byte sequence it accepts through to end of input validates against the schema, and
 * every prefix of a valid document is accepted, so a token mask built from it (sampling/fsm.h)
 * can only produce documents that validate.
 *
 * Properties are written in the order the schema lists them; an optional one may be skipped, a
 * required one may not. The automaton never writes a property the schema does not list, which
 * keeps additionalProperties true and false both valid. Between tokens one space or newline is
 * allowed; the document has no leading or trailing whitespace.
 */

#include <stdint.h>

#define SCHEMA_MAX_NODES 128 /* schema nodes (one per sub-schema) */
#define SCHEMA_MAX_PROPS 64  /* properties of one object */
#define SCHEMA_MAX_ENUM 64   /* values of one enum */
#define SCHEMA_MAX_DEPTH 16  /* nesting of sub-schemas = automaton stack depth */

/* Bits of SchemaNode.types. */
enum {
    SCHEMA_T_STRING  = 1u << 0,
    SCHEMA_T_NUMBER  = 1u << 1,
    SCHEMA_T_INTEGER = 1u << 2,
    SCHEMA_T_BOOLEAN = 1u << 3,
    SCHEMA_T_NULL    = 1u << 4,
    SCHEMA_T_OBJECT  = 1u << 5,
    SCHEMA_T_ARRAY   = 1u << 6
};

/* A literal the output must match byte for byte: a property name or an enum value, in its JSON
 * text form (strings quoted and escaped). */
typedef struct {
    char *text;
    unsigned short len;
} SchemaLit;

typedef struct {
    SchemaLit name; /* the quoted, escaped key */
    unsigned char node;
    unsigned char required;
} SchemaProp;

typedef struct {
    unsigned char types;   /* SCHEMA_T_* the value may have */
    unsigned char n_props; /* object: properties in order */
    unsigned char n_enum;  /* > 0: the value is one of `enums` (enum / const) */
    unsigned char items;   /* array: node of the elements (0 = none: the root is never a child) */
    uint64_t req_mask;     /* bit j set: props[j] is required */
    SchemaProp *props;
    SchemaLit *enums;
    /* Tagged object (a tool call): props[1] is written as node dispatch[k] when the enum value
     * props[0] took was enums[k] of its node. NULL for every ordinary object. */
    unsigned char *dispatch;
} SchemaNode;

typedef struct {
    SchemaNode nodes[SCHEMA_MAX_NODES]; /* nodes[0] is the root */
    int n_nodes;
} JsonSchema;

/* Frees a schema and everything it owns (NULL is fine; a half-built schema is fine). */
void json_schema_free(JsonSchema *s);

/* One open value: a container being written, or a scalar / literal in progress. */
typedef struct {
    uint64_t mask;        /* candidate literals still matching, or the selected property */
    unsigned short pos;   /* bytes of the literal matched so far */
    unsigned char node;   /* SchemaNode of this value */
    unsigned char phase;  /* what this frame expects next */
    unsigned char sstate; /* scalar in progress: a JsonState of sampling/grammar.h */
    unsigned char idx;    /* object: next property index; */
} SchemaFrame;

typedef struct {
    const JsonSchema *schema;
    SchemaFrame st[SCHEMA_MAX_DEPTH];
    int sp;
    unsigned char ws;   /* the last byte was structural whitespace */
    unsigned char done; /* the root value is closed */
    unsigned char bad;  /* a byte was refused */
    unsigned char pick; /* the enum value the last finished enum literal matched */
} SchemaGrammar;

/* Starts a document: the root value is expected, with no leading whitespace. */
void schema_grammar_init(SchemaGrammar *g, const JsonSchema *schema);

/* Feeds one byte: 1 when it keeps the document a prefix of a valid one, else 0 (and the grammar
 * stays refused). */
int schema_grammar_step(SchemaGrammar *g, char c);

/* 1 when the document may end here: the root value is closed, or it is a number or enum literal
 * that is complete as it stands. */
int schema_grammar_can_end(const SchemaGrammar *g);

#endif /* TN_SCHEMA_GRAMMAR_H */
