/*
 * tests/test_template_filter_golden.c — the chat-template filters (`x|length`, `default`, `int`,
 * `string`, `tojson`, `items`, `trim`, `upper`, `replace`, `join`, `indent`, and names that are not
 * filters), with and without arguments, over operands of every value kind: undefined and defined
 * names, none, booleans, ints, strings, arrays, namespaces (objects), ranges and attributes. Each
 * template renders `{{ A|F }}`, and the `items` filter is also iterated with tuple unpacking. The
 * hash covers every rendered result, recorded from the evaluator before filter_value was split.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/chat_template.h"

/* 2026-12-24: `tojson` now writes real JSON (it used to pass its operand through unchanged, so a
 * tools list rendered as the value's text). Every other filter renders as before: the hash of all
 * renders without `tojson` is 0x959fc94382fb0338 under both the old and the new filter code. */
#define EXPECTED_HASH 0x4be3b06bc401a5f8ull

static const char *const OPERANDS[] = {
    "undefd",
    "undefd.a",
    "msg",
    "msg.role",
    "ns",
    "ns.a",
    "ns.missing",
    "messages",
    "messages[0]",
    "messages[9]",
    "none",
    "None",
    "true",
    "false",
    "0",
    "1",
    "42",
    "-7",
    "'abc'",
    "''",
    "'  pad \\n '",
    "'a-b-a'",
    "range(3)",
    "range(0)",
    "namespace()",
    "'a-b'.split('-')",
    "msg|length",
    "x",
    "1 + 2",
    "'x\\ny'",
    "ns2",
    "ns2.inner",
    "'Hello World'",
    "'\\r\\n x \\r'",
};
static const char *const FILTERS[] = {
    "length",
    "count",
    "default",
    "default('D')",
    "default('D', true)",
    "default('D', false)",
    "d('x')",
    "int",
    "string",
    "tojson",
    "safe",
    "e",
    "escape",
    "items",
    "trim",
    "upper",
    "lower",
    "replace('a','b')",
    "replace('','z')",
    "replace('a')",
    "replace('a','aa')",
    "replace('-','--')",
    "join(',')",
    "join",
    "indent(2)",
    "indent(0)",
    "indent",
    "foo",
    "length|string",
    "items|length",
    "default('D')|upper",
    "trim|length",
};

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static int g_rendered, g_total;

static void render(const char *body) {
    char tmpl[512];
    snprintf(tmpl, sizeof tmpl,
             "{%% set msg = messages[0].content %%}{%% set x = 1 %%}{%% set y = undefd %%}"
             "{%% set ns = namespace(a=2, b='two') %%}"
             "{%% set ns2 = namespace(inner=namespace(k=1), z=3) %%}%s",
             body);
    const char *roles[]    = {"user"};
    const char *contents[] = {"hello"};
    char *out              = chat_template_apply(tmpl, roles, contents, 1, "", "", 0);
    int present            = out != NULL;
    mix(&present, sizeof present);
    if (out) mix(out, strlen(out) + 1);
    g_total++;
    g_rendered += present;
    free(out);
}

static void test_filter_golden(void) {
    size_t na = sizeof OPERANDS / sizeof OPERANDS[0], nf = sizeof FILTERS / sizeof FILTERS[0];
    char body[256];
    for (size_t i = 0; i < na; i++) {
        for (size_t f = 0; f < nf; f++) {
            snprintf(body, sizeof body, "[{{ %s|%s }}]", OPERANDS[i], FILTERS[f]);
            render(body);
        }
        snprintf(body, sizeof body, "{%% for k, v in %s|items %%}{{ k }}={{ v }};{%% endfor %%}",
                 OPERANDS[i]);
        render(body);
        snprintf(body, sizeof body, "{%% for v in %s|items %%}<{{ v }}>{%% endfor %%}",
                 OPERANDS[i]);
        render(body);
    }
    if (getenv("TEMPLATE_FILTER_GOLDEN_PRINT"))
        printf("hash 0x%016llxull (%d of %d render)\n", (unsigned long long)g_hash, g_rendered,
               g_total);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "filters match the recorded hash");
}

int main(void) {
    printf("=== chat-template filter golden ===\n");
    RUN_TEST(test_filter_golden);
    TEST_SUMMARY();
}
