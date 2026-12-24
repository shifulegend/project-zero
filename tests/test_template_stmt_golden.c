/*
 * tests/test_template_stmt_golden.c -- the chat-template statement parser (parse_stmt, parse_macro,
 * parse_filter): 6000 templates built by concatenating random fragments (text, `{{ }}` output with
 * and without its closing tag, `{% %}` with no keyword or an unknown one, if/for/set, macros with
 * no parentheses, with defaults, with a missing close or a stray token, with and without
 * `endmacro`,
 * the unsupported block / call / filter / raw constructs with bodies, and filter chains with
 * arguments, a missing name or a missing close). Each template is rendered against fixed messages;
 * the hash covers whether rendering succeeded and every output byte. Recorded from the parser
 * before
 * parse_stmt, parse_macro and parse_filter were split.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/chat_template.h"

#define EXPECTED_HASH 0xc2c96596cb5c4959ull
#define N_CASES 6000

static uint64_t g_hash = 0xcbf29ce484222325ull;
static long g_rendered;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static uint64_t g_rng = 0x1357924680acebdfull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static const char *const FRAG[] = {
    "text ",
    "{{ 1 }}",
    "{{ messages | length }}",
    "{{ messages[0].content ",
    "{{ 'a' | upper }}",
    "{{ 'a' | upper | trim }}",
    "{{ 'a' | }}",
    "{{ 'a' |  }} ",
    "{{ 'a-b' | replace('-', '+') }}",
    "{{ 'abc' | truncate(2 }}",
    "{{ [1,2] | join(',') }}",
    "{{ x | default('d') }}",
    "{{ x | default(d='d') }}",
    "{{ 'a' | center(width=5) }}|",
    "{{ 1 | }}",
    "{% %}",
    "{% 1 %}",
    "{% nosuch %}",
    "{% nosuch x y %}",
    "{% if true %}T{% endif %}",
    "{% if false %}T{% else %}F{% endif %}",
    "{% for m in messages %}{{ m.role }}{% endfor %}",
    "{% set a = 5 %}{{ a }}",
    "{% macro m(a, b='d') %}[{{ a }}{{ b }}]{% endmacro %}",
    "{% macro n %}no params{% endmacro %}",
    "{% macro %}anon{% endmacro %}",
    "{% macro k(a, b %}open{% endmacro %}",
    "{% macro k(a b) %}x{% endmacro %}",
    "{% macro k(1) %}x{% endmacro %}",
    "{% macro k(a=) %}x{% endmacro %}",
    "{% macro k(a,,b) %}{{ a }}{% endmacro %}",
    "{% macro unclosed(a) %}body {{ a }}",
    "{% macro nested(a) %}{% if a %}Y{% endif %}{% endmacro %}",
    "{{ m('x') }}",
    "{{ m(1, 2) }}",
    "{{ n() }}",
    "{{ k(1) }}",
    "{% block b %}blockbody{% endblock %}",
    "{% call m('x') %}callbody{% endcall %}",
    "{% filter upper %}filterbody{% endfilter %}",
    "{% raw %}{{ not parsed }}{% endraw %}",
    "{% block outer %}{% block inner %}x{% endblock %}y{% endblock %}",
    "{% block unclosed %}never ends",
    "{%- if true -%}trim{%- endif -%}",
    "{# comment #}",
    "{% endmacro %}",
    "{% endif %}",
    "{% else %}",
    "{% endfor %}",
    "{% elif true %}",
    "{{",
    "{%",
};

static void render_hash(const char *tmpl) {
    static const char *const ROLES[]    = {"system", "user", "assistant"};
    static const char *const CONTENTS[] = {"s", "hello", "hi"};
    char *out = chat_template_apply(tmpl, ROLES, CONTENTS, 3, "<s>", "</s>", 1);
    int ok    = out != NULL;
    mix(&ok, sizeof ok);
    if (out) {
        mix(out, strlen(out) + 1);
        g_rendered++;
    }
    free(out);
}

static void test_template_stmt_golden(void) {
    size_t nf = sizeof FRAG / sizeof *FRAG;
    for (int c = 0; c < N_CASES; c++) {
        char t[512] = "";
        int k       = 1 + (int)rnd(6);
        for (int i = 0; i < k; i++) {
            const char *f = FRAG[rnd((unsigned)nf)];
            if (strlen(t) + strlen(f) + 1 < sizeof t) strcat(t, f);
        }
        render_hash(t);
    }
    for (size_t i = 0; i < nf; i++) render_hash(FRAG[i]);
    if (getenv("STMT_GOLDEN_PRINT"))
        printf("hash 0x%016llxull rendered=%ld\n", (unsigned long long)g_hash, g_rendered);
    TEST_ASSERT(g_rendered > 1500, "a good share of the templates render");
    TEST_ASSERT(g_hash == EXPECTED_HASH, "statement parsing matches the recorded hash");
}

int main(void) {
    printf("=== chat-template statement parser golden ===\n");
    RUN_TEST(test_template_stmt_golden);
    TEST_SUMMARY();
}
