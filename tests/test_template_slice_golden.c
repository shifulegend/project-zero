/*
 * tests/test_template_slice_golden.c -- array slices and calls in the chat-template evaluator,
 * hashed over generated templates: `messages[a:b:c]` for 11 starts x 11 stops x 9 steps (each part
 * omitted, negative, past either end, or zero; the two-colon and one-colon spellings) over six
 * messages, and every callable (`range` with 1-3 arguments, `namespace`, `dict`, `list`,
 * `raise_exception`, macros with positional, default and keyword arguments, an unknown name, a
 * string method, a call of a non-name). The hash covers whether the template rendered and its text.
 * Recorded from eval_getslice and eval_call before they were split.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/chat_template.h"

#define EXPECTED_HASH 0x99674cb9087bd57full

static uint64_t g_hash = 0xcbf29ce484222325ull;
static long g_rendered;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static void render_hash(const char *tmpl) {
    static const char *const ROLES[]    = {"user", "user", "user", "user", "user", "user"};
    static const char *const CONTENTS[] = {"0", "1", "2", "3", "4", "5"};
    char *out = chat_template_apply(tmpl, ROLES, CONTENTS, 6, "<s>", "</s>", 1);
    int ok    = out != NULL;
    mix(&ok, sizeof ok);
    if (out) {
        mix(out, strlen(out) + 1);
        g_rendered++;
    }
    free(out);
}

static void slice_case(const char *a, const char *b, const char *c, int colon2) {
    char t[160];
    snprintf(t, sizeof t, "{%% for m in messages[%s:%s%s%s] %%}{{ m.content }},{%% endfor %%}", a,
             b, colon2 ? ":" : "", c);
    render_hash(t);
}

static const char *const BOUNDS[] = {"", "-8", "-6", "-3", "-1", "0", "1", "3", "5", "6", "8"};
static const char *const STEPS[]  = {"", "1", "2", "3", "-1", "-2", "-3", "0", "9"};
#define N_BOUNDS (sizeof BOUNDS / sizeof *BOUNDS)
#define N_STEPS (sizeof STEPS / sizeof *STEPS)

static void slice_steps(const char *a, const char *b) {
    for (size_t s = 0; s < N_STEPS; s++) {
        slice_case(a, b, STEPS[s], 1);
        if (!*STEPS[s]) slice_case(a, b, "", 0);
    }
}

static void test_slices(void) {
    for (size_t a = 0; a < N_BOUNDS; a++)
        for (size_t b = 0; b < N_BOUNDS; b++) slice_steps(BOUNDS[a], BOUNDS[b]);
}

static void test_calls(void) {
    static const char *const T[] = {
        "{{ range(3) | join(',') }}",
        "{{ range(1, 4) | join(',') }}",
        "{{ range(0, 10, 3) | join(',') }}",
        "{{ range(5, 0, -2) | join(',') }}",
        "{{ range(0) | length }}",
        "{{ range() | length }}|",
        "{% for i in range(messages | length) %}{{ i }}{% endfor %}",
        "{% set ns = namespace(a=1, b='x') %}{{ ns.a }}{{ ns.b }}",
        "{% set ns = namespace() %}{% set ns.v = 3 %}{{ ns.v }}",
        "{{ dict() | length }}",
        "{{ dict() }}|{{ list() }}|",
        "{{ dict() is mapping }}{{ list() is mapping }}{{ list() is iterable }}",
        "{{ dict() is none }}{{ list() is string }}",
        "{{ bos_token }}{{ eos_token }}{% if add_generation_prompt %}G{% endif %}",
        "{% for m in messages[:2] %}{{ m.role }}{% endfor %}",
        "{{ list() | length }}",
        "{{ raise_exception('boom') }}|",
        "{{ foo(1) }}|",
        "{{ foo }}|",
        "{% macro m(a, b='d') %}[{{ a }}{{ b }}]{% endmacro %}{{ m('x') }}{{ m('x', 'y') }}",
        "{% macro m(a, b='d') %}[{{ a }}{{ b }}]{% endmacro %}{{ m(b='z', a='w') }}",
        "{% macro m(a) %}[{{ a }}]{% endmacro %}{{ m() }}{{ m(1, 2) }}",
        "{% macro m() %}none{% endmacro %}{{ m() }}{{ m(1) }}",
        "{% macro m(x) %}{{ x }}{% endmacro %}{% macro n(y) %}<{{ m(y) }}>{% endmacro %}{{ n(7) }}",
        "{{ 'a-b-c'.split('-') | length }}",
        "{{ 'abc'.upper() }}",
        "{{ 'abc'.nosuch() }}|",
        "{{ (1)(2) }}|",
        "{{ messages[0].content(1) }}|",
        "{{ range(2)(1) }}|",
    };
    for (size_t i = 0; i < sizeof T / sizeof *T; i++) render_hash(T[i]);
}

static void test_template_slice_golden(void) {
    test_slices();
    test_calls();
    if (getenv("SLICE_GOLDEN_PRINT"))
        printf("hash 0x%016llxull rendered=%ld\n", (unsigned long long)g_hash, g_rendered);
    TEST_ASSERT(g_rendered > 1000, "most templates render");
    TEST_ASSERT(g_hash == EXPECTED_HASH, "slices and calls match the recorded hash");
}

int main(void) {
    printf("=== chat-template slice and call golden ===\n");
    RUN_TEST(test_template_slice_golden);
    TEST_SUMMARY();
}
