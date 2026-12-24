/*
 * test_schema_grammar.c — JSON Schema constrained decoding: the compiler
 * (api/json_schema_compile.c), the automaton (sampling/schema_grammar.c) and the token mask built
 * on it (sampling/fsm.c).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/json_schema_compile.h"
#include "sampling/fsm.h"
#include "sampling/grammar.h"
#include "test_harness.h"

static JsonSchema *compile_ok(const char *schema) {
    JsonSchema *s = NULL;
    char err[160];
    if (!json_schema_compile(schema, &s, err, sizeof(err))) {
        printf("  compile failed: %s\n", err);
        return NULL;
    }
    return s;
}

/* Every byte of `doc` accepted. */
static int prefix_ok(const JsonSchema *s, const char *doc) {
    SchemaGrammar g;
    schema_grammar_init(&g, s);
    for (const char *p = doc; *p; p++)
        if (!schema_grammar_step(&g, *p)) return 0;
    return 1;
}

/* `doc` is a complete document: accepted whole, and the document may end after it. */
static int accepts(const JsonSchema *s, const char *doc) {
    SchemaGrammar g;
    schema_grammar_init(&g, s);
    for (const char *p = doc; *p; p++)
        if (!schema_grammar_step(&g, *p)) return 0;
    return schema_grammar_can_end(&g);
}

#define SCHEMA_PERSON                                                                              \
    "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},"                         \
    "\"age\":{\"type\":\"integer\"}},\"required\":[\"name\"],\"additionalProperties\":false}"

/* How a document must fare: a whole document, not a whole document (a prefix or not), a byte the
 * automaton refuses, or a valid prefix that is not yet a document. */
enum { D_OK, D_NO, D_BAD_BYTE, D_PREFIX };
typedef struct {
    const char *doc;
    int want;
    const char *why;
} Doc;

static void run_docs(const JsonSchema *s, const Doc *d, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int got = 0;
        switch (d[i].want) {
            case D_OK:
                got = accepts(s, d[i].doc);
                break;
            case D_NO:
                got = !accepts(s, d[i].doc);
                break;
            case D_BAD_BYTE:
                got = !prefix_ok(s, d[i].doc);
                break;
            default:
                got = prefix_ok(s, d[i].doc) && !accepts(s, d[i].doc);
        }
        TEST_ASSERT(got, d[i].why);
    }
}
#define RUN_DOCS(s, table) run_docs((s), (table), sizeof(table) / sizeof((table)[0]))

static void test_required_and_optional_properties(void) {
    static const Doc docs[] = {
        {"{\"name\":\"a\"}", D_OK, "required only"},
        {"{\"name\":\"a\",\"age\":3}", D_OK, "required and optional"},
        {"{\"name\":\"a\", \"age\": 3}", D_OK, "one space after , and :"},
        {"{ \"name\" : \"a\" }", D_OK, "one space between every token"},
        {"{\n\"name\":\"a\"}", D_OK, "one newline after {"},
        {"{}", D_NO, "a required property cannot be skipped"},
        {"{\"age\":3}", D_BAD_BYTE, "required name must come first"},
        {"{\"name\":\"a\",\"age\":1.5}", D_BAD_BYTE, "integer refuses a fraction"},
        {"{\"name\":\"a\",\"age\":1e2}", D_BAD_BYTE, "integer refuses an exponent"},
        {"{\"name\":\"a\",\"extra\":1}", D_BAD_BYTE, "no property the schema lacks"},
        {"{\"name\":1}", D_BAD_BYTE, "string refuses a number"},
        {"{\"name\":\"a\",\"name\":\"b\"}", D_BAD_BYTE, "no repeated property"},
        {"{\"name\":\"a\"} ", D_BAD_BYTE, "no trailing whitespace"},
        {" {\"name\":\"a\"}", D_BAD_BYTE, "no leading whitespace"},
        {"{\"name\":\"a\"}{", D_BAD_BYTE, "nothing after the document"},
        {"{  \"name\":\"a\"}", D_BAD_BYTE, "at most one whitespace byte in a gap"},
        {"{\"name\":\"a\",}", D_BAD_BYTE, "no trailing comma"},
        {"{\"name\":\"a\",\"age\":01}", D_BAD_BYTE, "no leading zero"},
        {"[]", D_BAD_BYTE, "an object schema refuses an array"},
        {"{\"na", D_PREFIX, "a prefix is accepted but is not a document"},
        {"{\"nb", D_BAD_BYTE, "a wrong key byte is refused"},
    };
    JsonSchema *s = compile_ok(SCHEMA_PERSON);
    TEST_ASSERT(s != NULL, "person schema compiles");
    if (!s) return;
    RUN_DOCS(s, docs);
    json_schema_free(s);
}

static void test_all_optional_properties_in_order(void) {
    static const Doc docs[] = {
        {"{}", D_OK, "empty object"},
        {"{\"a\":1}", D_OK, "a alone"},
        {"{\"b\":2}", D_OK, "b alone"},
        {"{\"a\":1,\"b\":2}", D_OK, "both, in schema order"},
        {"{\"b\":2,\"a\":1}", D_BAD_BYTE, "schema order only"},
        {"{\"a\":1,\"a\":2}", D_BAD_BYTE, "no repeat"},
        {"{\"a\":1,}", D_BAD_BYTE, "no trailing comma"},
        {"{\"b\":2,\"c\":1}", D_BAD_BYTE, "no unknown key"},
    };
    JsonSchema *s = compile_ok("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},"
                               "\"b\":{\"type\":\"integer\"}}}");
    TEST_ASSERT(s != NULL, "optional schema compiles");
    if (!s) return;
    RUN_DOCS(s, docs);
    json_schema_free(s);
}

static void test_nested_objects_and_arrays(void) {
    static const Doc docs[] = {
        {"{\"tags\":[],\"pos\":{\"x\":1,\"y\":-2.5e3}}", D_OK, "empty array, exponent"},
        {"{\"tags\":[\"a\",\"b\"],\"pos\":{\"x\":0,\"y\":0}}", D_OK, "two tags"},
        {"{\"tags\":[ \"a\", \"b\" ],\"pos\":{\"x\":0,\"y\":0}}", D_OK, "spaced"},
        {"{\"tags\":[1],\"pos\":{\"x\":0,\"y\":0}}", D_BAD_BYTE, "item type enforced"},
        {"{\"tags\":[],\"pos\":{\"x\":0}}", D_BAD_BYTE, "inner required enforced"},
        {"{\"tags\":[\"a\",],\"pos\":{\"x\":0,\"y\":0}}", D_BAD_BYTE, "no trailing comma"},
        {"{\"tags\":[],\"pos\":{\"x\":0,\"y\":0,\"z\":1}}", D_BAD_BYTE, "inner object closed"},
        {"{\"tags\":[],\"pos\":{\"x\":0,\"y\":0}", D_PREFIX, "unclosed is not a document"},
    };
    JsonSchema *s =
        compile_ok("{\"type\":\"object\",\"properties\":{\"tags\":{\"type\":\"array\",\"items\":"
                   "{\"type\":\"string\"}},\"pos\":{\"type\":\"object\",\"properties\":{\"x\":"
                   "{\"type\":\"number\"},\"y\":{\"type\":\"number\"}},\"required\":[\"x\",\"y\"],"
                   "\"additionalProperties\":false}},\"required\":[\"tags\",\"pos\"]}");
    TEST_ASSERT(s != NULL, "nested schema compiles");
    if (!s) return;
    RUN_DOCS(s, docs);
    json_schema_free(s);
}

/* A schema, the documents it is checked with, and how many. */
typedef struct {
    const char *schema;
    const Doc *docs;
    size_t n;
} Case;

static void run_cases(const Case *c, size_t n) {
    for (size_t i = 0; i < n; i++) {
        JsonSchema *s = compile_ok(c[i].schema);
        TEST_ASSERT(s != NULL, c[i].schema);
        if (!s) continue;
        run_docs(s, c[i].docs, c[i].n);
        json_schema_free(s);
    }
}
#define CASE(schema, table)                                                                        \
    { (schema), (table), sizeof(table) / sizeof((table)[0]) }

static void test_scalar_roots_and_type_lists(void) {
    static const Doc integer[] = {
        {"42", D_OK, "integer"},
        {"-7", D_OK, "negative"},
        {"0", D_OK, "zero"},
        {"-", D_NO, "an incomplete number cannot end"},
        {"4.", D_BAD_BYTE, "no fraction"},
        {"01", D_BAD_BYTE, "no leading zero"},
        {"1e2", D_BAD_BYTE, "no exponent"},
        {"42 ", D_BAD_BYTE, "no whitespace after a root"},
    };
    static const Doc nullable[] = {
        {"\"x\"", D_OK, "string"},
        {"null", D_OK, "null"},
        {"1", D_BAD_BYTE, "not a number"},
        {"true", D_BAD_BYTE, "not a boolean"},
    };
    static const Doc boolean[] = {
        {"true", D_OK, "true"},
        {"false", D_OK, "false"},
        {"tru", D_PREFIX, "a half literal cannot end"},
        {"tru e", D_BAD_BYTE, "no space inside a literal"},
    };
    static const Case cases[] = {CASE("{\"type\":\"integer\"}", integer),
                                 CASE("{\"type\":[\"string\",\"null\"]}", nullable),
                                 CASE("{\"type\":\"boolean\"}", boolean)};
    run_cases(cases, sizeof(cases) / sizeof(cases[0]));
}

static void test_enum_and_const(void) {
    static const Doc colors[] = {
        {"\"red\"", D_OK, "red"},
        {"\"green\"", D_OK, "green"},
        {"\"blue\"", D_OK, "blue"},
        {"\"gre\"", D_BAD_BYTE, "not a whole value"},
        {"\"reds\"", D_BAD_BYTE, "longer"},
        {"\"y", D_BAD_BYTE, "no such first letter"},
        {"\"gr", D_PREFIX, "a prefix of a value"},
    };
    static const Doc mixed[] = {
        {"1", D_OK, "1"},
        {"12", D_OK, "12 shares its first digit with 1"},
        {"2", D_OK, "2"},
        {"123", D_BAD_BYTE, "not in the enum"},
        {"3", D_BAD_BYTE, "not in the enum"},
        {"null", D_OK, "null"},
        {"true", D_OK, "true"},
        {"\"a\\\"b\"", D_OK, "a string with an escape"},
    };
    static const Doc fixed[] = {{"\"x\"", D_OK, "const"}, {"\"y\"", D_BAD_BYTE, "not the const"}};
    static const Doc in_object[] = {
        {"{\"n\":1}", D_OK, "1 then }"},
        {"{\"n\":12}", D_OK, "12 then }"},
        {"{\"n\":123}", D_BAD_BYTE, "not in the enum"},
        {"{\"n\":2}", D_BAD_BYTE, "not in the enum"},
    };
    static const Case cases[] = {
        CASE("{\"enum\":[\"red\",\"green\",\"blue\"]}", colors),
        CASE("{\"enum\":[1,12,2,null,true,\"a\\\"b\"]}", mixed), CASE("{\"const\":\"x\"}", fixed),
        CASE("{\"type\":\"object\",\"properties\":{\"n\":{\"enum\":[1,12]}},\"required\":[\"n\"]}",
             in_object)};
    run_cases(cases, sizeof(cases) / sizeof(cases[0]));
}

static void test_property_name_escapes(void) {
    static const Doc docs[] = {
        {"{\"a\\\"b\":1,\"a\":2}", D_OK, "the escaped name is matched as escaped"},
        {"{\"a\"b\":1,\"a\":2}", D_BAD_BYTE, "an unescaped quote ends the key"},
    };
    static const Case cases[] = {
        CASE("{\"type\":\"object\",\"properties\":{\"a\\\"b\":{\"type\":\"integer\"},\"a\":"
             "{\"type\":\"integer\"}},\"required\":[\"a\"]}",
             docs)};
    run_cases(cases, 1);
}

static void test_closed_empty_object_and_annotations(void) {
    static const Doc docs[]   = {{"{}", D_OK, "{}"}, {"{\"a\"", D_BAD_BYTE, "no key"}};
    static const Case cases[] = {
        CASE("{\"type\":\"object\",\"additionalProperties\":false,\"description\":\"d\","
             "\"title\":\"t\",\"$schema\":\"x\",\"default\":{},\"examples\":[1]}",
             docs)};
    run_cases(cases, 1);
}

static void test_depth_fits_the_stack(void) {
    char schema[512] = "{\"type\":\"integer\"}";
    for (int d = 0; d < SCHEMA_MAX_DEPTH - 2; d++) {
        char next[1024];
        snprintf(next, sizeof(next), "{\"type\":\"array\",\"items\":%.400s}", schema);
        strcpy(schema, next);
    }
    JsonSchema *s = compile_ok(schema);
    TEST_ASSERT(s != NULL, "the deepest allowed nesting compiles");
    if (!s) return;
    char doc[64] = "";
    for (int d = 0; d < SCHEMA_MAX_DEPTH - 2; d++) strcat(doc, "[");
    strcat(doc, "1");
    for (int d = 0; d < SCHEMA_MAX_DEPTH - 2; d++) strcat(doc, "]");
    TEST_ASSERT(accepts(s, doc), "and a document that deep is accepted");
    json_schema_free(s);
}

/* The compile refusals: the message names the keyword. */
static int refused_with(const char *schema, const char *word) {
    JsonSchema *s = NULL;
    char err[160];
    if (json_schema_compile(schema, &s, err, sizeof(err))) {
        json_schema_free(s);
        printf("  unexpectedly compiled: %s\n", schema);
        return 0;
    }
    if (!strstr(err, word)) printf("  message \"%s\" does not name %s\n", err, word);
    return s == NULL && strstr(err, word) != NULL;
}

static void test_unsupported_keywords_are_named(void) {
    static const char *const kw[] = {
        "pattern",     "minLength",  "maxLength", "minimum", "maximum",
        "format",      "minItems",   "maxItems",  "anyOf",   "oneOf",
        "allOf",       "$ref",       "not",       "if",      "patternProperties",
        "uniqueItems", "multipleOf", "$defs"};
    for (size_t i = 0; i < sizeof(kw) / sizeof(kw[0]); i++) {
        char schema[160], word[40];
        snprintf(schema, sizeof(schema), "{\"type\":\"string\",\"%s\":1}", kw[i]);
        snprintf(word, sizeof(word), "\"%s\"", kw[i]);
        TEST_ASSERT(refused_with(schema, word), kw[i]);
    }
    TEST_ASSERT(refused_with("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\","
                             "\"pattern\":\"x\"}}}",
                             "\"pattern\""),
                "a nested keyword is named too");
    TEST_ASSERT(refused_with("{\"type\":\"array\",\"items\":{\"anyOf\":[]}}", "\"anyOf\""),
                "items");
}

static void test_other_refusals(void) {
    TEST_ASSERT(refused_with("{\"type\":\"object\",\"additionalProperties\":{\"type\":\"string\"}}",
                             "additionalProperties"),
                "additionalProperties with a schema");
    TEST_ASSERT(refused_with("{\"type\":\"foo\"}", "\"foo\""), "unknown type");
    TEST_ASSERT(refused_with("{\"description\":\"x\"}", "\"type\""), "no type");
    TEST_ASSERT(refused_with("{\"type\":\"object\"}", "\"properties\""), "free-form object");
    TEST_ASSERT(refused_with("{\"type\":\"array\"}", "\"items\""), "array without items");
    TEST_ASSERT(refused_with("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},"
                             "\"required\":[\"b\"]}",
                             "\"b\""),
                "required names an unknown property");
    TEST_ASSERT(refused_with("{\"enum\":[{\"a\":1}]}", "enum"), "an object in an enum");
    TEST_ASSERT(refused_with("{\"enum\":[]}", "enum"), "empty enum");
    TEST_ASSERT(refused_with("{\"type\":\"string\",\"enum\":[1]}", "enum"), "enum against type");
    TEST_ASSERT(refused_with("{\"type\":\"integer\",\"enum\":[1.5]}", "enum"),
                "fraction vs integer");
    TEST_ASSERT(refused_with("true", "object"), "a boolean schema");
    TEST_ASSERT(refused_with("{\"type\":", "JSON"), "truncated");
    TEST_ASSERT(refused_with("{\"enum\":[1,01]}", "enum"), "a bad number literal");
    TEST_ASSERT(refused_with("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"},"
                             "\"a\":{\"type\":\"string\"}}}",
                             "\"a\""),
                "a repeated property name");
}

static void test_limits(void) {
    char schema[4096] = "{\"type\":\"integer\"}";
    for (int d = 0; d < SCHEMA_MAX_DEPTH; d++) {
        char next[8192];
        snprintf(next, sizeof(next), "{\"type\":\"array\",\"items\":%.2000s}", schema);
        strcpy(schema, next);
    }
    TEST_ASSERT(refused_with(schema, "deeper"), "nesting past the stack depth");

    char props[8192] = "{\"type\":\"object\",\"properties\":{";
    for (int i = 0; i <= SCHEMA_MAX_PROPS; i++) {
        char one[48];
        snprintf(one, sizeof(one), "%s\"p%d\":{\"type\":\"null\"}", i ? "," : "", i);
        strcat(props, one);
    }
    strcat(props, "}}");
    TEST_ASSERT(refused_with(props, "64 properties"), "65 properties");

    char many[16384] = "{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{";
    for (int i = 0; i < 20; i++) {
        char one[64];
        snprintf(one, sizeof(one), "%s\"o%d\":{\"type\":\"object\",\"properties\":{", i ? "," : "",
                 i);
        strcat(many, one);
        for (int k = 0; k < 7; k++) {
            snprintf(one, sizeof(one), "%s\"q%d\":{\"type\":\"null\"}", k ? "," : "", k);
            strcat(many, one);
        }
        strcat(many, "}}");
    }
    strcat(many, "}}}");
    TEST_ASSERT(refused_with(many, "128"), "too many sub-schemas");
}

/* ── The token mask ──────────────────────────────────────────────────────────────────────── */

enum { T_LBRACE, T_RBRACE, T_QUOTE, T_A, T_COLON, T_ONE, T_COMMA, T_SPACE, T_EOS, T_VOCAB };

static Tokenizer *tiny_tokenizer(void) {
    static const char *pieces[T_VOCAB] = {"{", "}", "\"", "a", ":", "1", ",", " ", "<eos>"};
    Tokenizer *t                       = (Tokenizer *)calloc(1, sizeof(Tokenizer));
    t->vocab                           = (char **)calloc(T_VOCAB, sizeof(char *));
    for (int i = 0; i < T_VOCAB; i++) t->vocab[i] = (char *)pieces[i];
    t->vocab_size   = T_VOCAB;
    t->bos_token_id = -1;
    t->eos_token_id = T_EOS;
    t->eos_list[0]  = T_EOS;
    t->n_eos        = 1;
    return t;
}

/* Which of the tiny vocabulary the mask leaves, as a string of piece letters. */
static void allowed(FSMState *fsm, Tokenizer *t, int prev, char *out) {
    float logits[T_VOCAB] = {0};
    fsm_compute_token_mask(fsm, t, prev, logits, T_VOCAB);
    static const char *const names = "{}\"a:1, E";
    int n                          = 0;
    for (int i = 0; i < T_VOCAB; i++)
        if (logits[i] > -1e29f) out[n++] = names[i];
    out[n] = '\0';
}

static void test_token_mask_follows_the_schema(void) {
    JsonSchema *s = compile_ok("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},"
                               "\"required\":[\"a\"],\"additionalProperties\":false}");
    TEST_ASSERT(s != NULL, "schema compiles");
    if (!s) return;
    Tokenizer *t = tiny_tokenizer();
    FSMState fsm;
    fsm_init_schema(&fsm, s);
    char ok[16];
    allowed(&fsm, t, -1, ok);
    TEST_ASSERT(strcmp(ok, "{") == 0, "the document opens with {");
    static const int walk[]         = {T_LBRACE, T_QUOTE, T_A, T_QUOTE, T_COLON, T_ONE};
    static const char *const want[] = {"\" ", "a", "\"", ": ", "1 ", NULL};
    int prev                        = -1;
    for (size_t i = 0; i < sizeof(walk) / sizeof(walk[0]); i++) {
        fsm_advance(&fsm, t, prev, walk[i]);
        prev = walk[i];
        allowed(&fsm, t, prev, ok);
        if (want[i]) TEST_ASSERT(strcmp(ok, want[i]) == 0, "the mask after each token");
    }
    /* After {"a":1 : more digits, the closing brace, or a space; not EOS, not a comma (a is the
     * only property). */
    TEST_ASSERT(strchr(ok, '}') && strchr(ok, '1') && !strchr(ok, 'E') && !strchr(ok, ','),
                "after the value only digits, } or a space");
    fsm_advance(&fsm, t, prev, T_RBRACE);
    allowed(&fsm, t, T_RBRACE, ok);
    TEST_ASSERT(strcmp(ok, "E") == 0, "the closed document allows only EOS");
    free(t->vocab);
    free(t);
    json_schema_free(s);
}

/* One random byte the automaton accepts next (from `alphabet`), or 0 after 4096 refusals. */
static char next_accepted(const SchemaGrammar *g, unsigned long long *rng) {
    static const char alphabet[] = "{}[]\":, 0123456789.-eEtruefalsn\\abcdefghijklmnopqrstuvwxyz";
    for (int tries = 0; tries < 4096; tries++) {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        char c              = alphabet[(*rng >> 8) % (sizeof(alphabet) - 1)];
        SchemaGrammar probe = *g;
        if (schema_grammar_step(&probe, c)) return c;
    }
    return 0;
}

/* A random walk until the document may end (and a coin flip says stop); NULL doc when it got stuck
 * or ran long. */
static int walk(const JsonSchema *s, unsigned long long *rng, char *doc, size_t cap) {
    SchemaGrammar g;
    schema_grammar_init(&g, s);
    size_t n = 0;
    while (n + 1 < cap && !(schema_grammar_can_end(&g) && (*rng & 4))) {
        char c = next_accepted(&g, rng);
        if (!c) return 0;
        schema_grammar_step(&g, c);
        doc[n++] = c;
    }
    doc[n] = '\0';
    return schema_grammar_can_end(&g);
}

static int is_plain_json(const char *doc) {
    JsonGrammarState j;
    json_grammar_init(&j);
    for (const char *p = doc; *p; p++)
        if (json_grammar_step(&j, *p) == JSON_ST_INVALID) return 0;
    json_grammar_finalize(&j);
    return json_grammar_is_complete(&j);
}

/* A random walk through the automaton: whatever it lets through to a possible end is JSON, and
 * has the required property. */
static void test_random_walks_end_in_valid_json(void) {
    JsonSchema *s = compile_ok(SCHEMA_PERSON);
    if (!s) return;
    unsigned long long rng = 88172645463325252ULL;
    int finished           = 0;
    for (int run = 0; run < 300; run++) {
        char doc[512];
        if (!walk(s, &rng, doc, sizeof(doc))) continue;
        finished++;
        TEST_ASSERT(is_plain_json(doc) && strstr(doc, "\"name\"") != NULL,
                    "a finished walk is JSON and has the required property");
    }
    TEST_ASSERT(finished > 20, "enough walks finished to mean something");
    json_schema_free(s);
}

int main(void) {
    RUN_TEST(test_required_and_optional_properties);
    RUN_TEST(test_all_optional_properties_in_order);
    RUN_TEST(test_nested_objects_and_arrays);
    RUN_TEST(test_scalar_roots_and_type_lists);
    RUN_TEST(test_enum_and_const);
    RUN_TEST(test_property_name_escapes);
    RUN_TEST(test_closed_empty_object_and_annotations);
    RUN_TEST(test_depth_fits_the_stack);
    RUN_TEST(test_unsupported_keywords_are_named);
    RUN_TEST(test_other_refusals);
    RUN_TEST(test_limits);
    RUN_TEST(test_token_mask_follows_the_schema);
    RUN_TEST(test_random_walks_end_in_valid_json);
    TEST_SUMMARY();
}
