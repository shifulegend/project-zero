/*
 * test_json_dom.c — json/json_dom.c: the bounded JSON tree behind tool definitions and tool-call
 * arguments. Round trips, lookups, malformed input and the depth / node limits.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json/json_dom.h"
#include "test_harness.h"

/* parse -> dump, compared with `want`. */
static int dumps_as(const char *text, const char *want) {
    JsonNode *n = jd_parse(text);
    char *out   = n ? jd_dump(n) : NULL;
    int ok      = out && strcmp(out, want) == 0;
    if (!ok) printf("  %s -> %s (wanted %s)\n", text, out ? out : "(null)", want);
    free(out);
    jd_free(n);
    return ok;
}

static void test_round_trip(void) {
    TEST_ASSERT(dumps_as(" { \"a\" : [ 1 , -2.5e3 , 0 ] , \"b\" : null , \"c\":true,\"d\":false } ",
                         "{\"a\":[1,-2.5e3,0],\"b\":null,\"c\":true,\"d\":false}"),
                "whitespace is dropped, numbers keep their text");
    TEST_ASSERT(dumps_as("\"a\\\"b\\\\c\\n\\u0041\"", "\"a\\\"b\\\\c\\nA\""), "escapes decode");
    TEST_ASSERT(dumps_as("[]", "[]") && dumps_as("{}", "{}"), "empty containers");
    TEST_ASSERT(dumps_as("[[],{},[{}]]", "[[],{},[{}]]"), "nested empties");
    TEST_ASSERT(dumps_as("{\"b\":1,\"a\":2}", "{\"b\":1,\"a\":2}"), "member order is kept");
}

static const char *const k_bad[] = {
    "",      "{",    "[1,]",     "{\"a\"}",   "{\"a\":1,}", "tru",
    "\"abc", "1 2",  "[1 2]",    "{\"a\" 1}", "{1:2}",      "nul",
    "-",     "[,1]", "{\"a\":}", "+1",        "[1]x",       "{\"a\":1}}",
};

static void test_malformed_is_refused(void) {
    for (size_t i = 0; i < sizeof(k_bad) / sizeof(k_bad[0]); i++) {
        JsonNode *n = jd_parse(k_bad[i]);
        if (n) printf("  accepted: %s\n", k_bad[i]);
        TEST_ASSERT(n == NULL, k_bad[i]);
        jd_free(n);
    }
    TEST_ASSERT(jd_parse(NULL) == NULL, "NULL text");
}

static void test_lookup(void) {
    JsonNode *n = jd_parse("{\"k\":1,\"s\":\"x\",\"k\":2,\"a\":[1]}");
    TEST_ASSERT(n != NULL, "parses");
    if (!n) return;
    const JsonNode *k = jd_get(n, "k");
    TEST_ASSERT(k && k->type == JD_NUM && strcmp(k->text, "2") == 0,
                "a repeated key: the last wins");
    TEST_ASSERT(jd_get(n, "zz") == NULL, "missing member");
    TEST_ASSERT(jd_str(jd_get(n, "s")) && strcmp(jd_str(jd_get(n, "s")), "x") == 0, "string");
    TEST_ASSERT(jd_str(jd_get(n, "a")) == NULL && jd_str(NULL) == NULL, "not a string");
    TEST_ASSERT(jd_get(jd_get(n, "a"), "x") == NULL && jd_get(NULL, "x") == NULL, "not an object");
    TEST_ASSERT(jd_get(n, "a")->n == 1, "array length");
    jd_free(n);
}

static char *nested(int depth) {
    char *s = (char *)malloc((size_t)depth * 2 + 1);
    memset(s, '[', (size_t)depth);
    memset(s + depth, ']', (size_t)depth);
    s[depth * 2] = '\0';
    return s;
}

static void test_limits(void) {
    char *ok    = nested(20);
    char *bad   = nested(JD_MAX_DEPTH + 8);
    JsonNode *a = jd_parse(ok);
    JsonNode *b = jd_parse(bad);
    TEST_ASSERT(a != NULL, "20 levels deep is fine");
    TEST_ASSERT(b == NULL, "deeper than JD_MAX_DEPTH is refused");
    jd_free(a);
    jd_free(b);
    free(ok);
    free(bad);

    size_t cap = (size_t)JD_MAX_NODES * 2 + 16;
    char *wide = (char *)malloc(cap);
    char *w    = wide;
    *w++       = '[';
    for (int i = 0; i < JD_MAX_NODES + 5; i++) w += sprintf(w, i ? ",1" : "1");
    *w++ = ']';
    *w   = '\0';
    TEST_ASSERT(jd_parse(wide) == NULL, "more than JD_MAX_NODES nodes is refused");
    free(wide);
}

/* "[0,0,...]" with n elements: n + 1 nodes. */
static char *flat_array(int n) {
    char *t = (char *)malloc((size_t)n * 2 + 3);
    if (!t) return NULL;
    char *p = t;
    *p++    = '[';
    for (int i = 0; i < n; i++) {
        if (i) *p++ = ',';
        *p++ = '0';
    }
    *p++ = ']';
    *p   = '\0';
    return t;
}

static void test_node_cap_boundary(void) {
    char *at_cap = flat_array(JD_MAX_NODES - 1); /* exactly JD_MAX_NODES nodes */
    char *over   = flat_array(JD_MAX_NODES);     /* one more */
    if (!at_cap || !over) {
        free(at_cap);
        free(over);
        TEST_ASSERT(0, "allocation");
        return;
    }
    JsonNode *a = jd_parse(at_cap);
    TEST_ASSERT(a != NULL, "a document of exactly JD_MAX_NODES nodes parses");
    jd_free(a);
    TEST_ASSERT(jd_parse(over) == NULL, "one node more is refused by the default entry point");
    JsonNode *b = jd_parse_ex(over, JD_MAX_NODES + 1);
    TEST_ASSERT(b != NULL && b->n == JD_MAX_NODES, "jd_parse_ex with a larger cap accepts it");
    jd_free(b);
    TEST_ASSERT(jd_parse_ex(over, JD_MAX_NODES) == NULL, "jd_parse_ex enforces its own cap");
    JsonNode *c = jd_parse_ex("[1,2]", 3);
    TEST_ASSERT(c != NULL, "3 nodes under a cap of 3");
    jd_free(c);
    TEST_ASSERT(jd_parse_ex("[1,2]", 2) == NULL, "3 nodes over a cap of 2");
    TEST_ASSERT(jd_parse_ex("[]", 0) == NULL && jd_parse_ex(NULL, 5) == NULL, "bad arguments");
    free(at_cap);
    free(over);
}

int main(void) {
    RUN_TEST(test_node_cap_boundary);
    RUN_TEST(test_round_trip);
    RUN_TEST(test_malformed_is_refused);
    RUN_TEST(test_lookup);
    RUN_TEST(test_limits);
    TEST_SUMMARY();
}
