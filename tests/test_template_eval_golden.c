/*
 * tests/test_template_eval_golden.c -- the expression evaluator's dispatch (`eval`): every node
 * kind reached through a template, with the exact text each one renders. Covers literals (string,
 * int, bool, none), identifiers, subscripts, slices, attributes, calls, filters, unary and binary
 * operators, `is` tests, ternaries (both branches, false-y conditions) and keyword arguments
 * passed straight through (`range`, `namespace`, macros). Expected text was recorded from the
 * evaluator before `eval` was split into per-kind helpers; the integer-arithmetic
 * cases (`+` adds, wrap-around, LLONG_MIN / -1) follow the 2026-12-10 fix.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/chat_template.h"

typedef struct {
    const char *tmpl;
    const char *want;
} Case;

static const Case CASES[] = {
    {"{{ 1 + 2 }}", "3"},
    {"{{ 1 + 2 * 3 }}", "7"},
    {"{{ -3 + 1 }}", "-2"},
    {"{{ 0 + 0 }}", "0"},
    {"{{ 1 + 'a' }}", "1a"},
    {"{{ '1' + 2 }}", "12"},
    {"{{ 'a' + 'b' }}", "ab"},
    {"{{ '1' + '2' }}", "12"},
    {"{{ true + 1 }}", "True1"},
    {"{{ none + 1 }}", "1"},
    {"{{ 1 ~ 2 }}", "12"},
    {"{{ 5 - 7 }}", "-2"},
    {"{{ 7 / 2 }}", "3"},
    {"{{ 7 % 4 }}", "3"},
    {"{{ 7 / 0 }}|", "|"},
    {"{{ 7 % 0 }}|", "|"},
    {"{{ 9223372036854775807 + 1 }}", "-9223372036854775808"},
    {"{{ 9223372036854775807 * 2 }}", "-2"},
    {"{{ -9223372036854775807 - 2 }}", "9223372036854775807"},
    {"{{ -9223372036854775807 - 1 }}", "-9223372036854775808"},
    {"{{ (-9223372036854775807 - 1) / -1 }}|", "|"},
    {"{{ (-9223372036854775807 - 1) % -1 }}|", "|"},
    {"{{ 'ab' }}", "ab"},
    {"{{ 42 }}", "42"},
    {"{{ true }}", "True"},
    {"{{ false }}", "False"},
    {"{{ none }}|", "|"},
    {"{{ -7 }}", "-7"},
    {"{{ undefd }}|", "|"},
    {"{{ messages[0].content }}", "hello"},
    {"{{ messages[0]['role'] }}", "user"},
    {"{{ messages[0:1] | length }}", "1"},
    {"{{ messages[1:] | length }}", "0"},
    {"{{ 'a-b-c'.split('-')[1] }}", "b"},
    {"{{ 'a-b-c'.split('-')[-1] }}", "c"},
    {"{{ 'a-b-c'.split('-')[1:] | length }}", "2"},
    {"{{ 7 * 3 - 4 }}", "17"},
    {"{{ not true }}", "False"},
    {"{{ not none }}", "True"},
    {"{{ 3 is odd }}", "True"},
    {"{{ 3 is not odd }}", "False"},
    {"{{ x is defined }}", "False"},
    {"{% set x = 5 %}{{ x is defined }}", "True"},
    {"{{ 'a' if true else 'b' }}", "a"},
    {"{{ 'a' if false else 'b' }}", "b"},
    {"{{ 'a' if none else 'b' }}", "b"},
    {"{{ 'a' if 0 else 'b' }}", "b"},
    {"{{ 'a' if 1 else 'b' }}", "a"},
    {"{{ 'a' if '' else 'b' }}", "b"},
    {"{{ 'a' if 'x' else 'b' }}", "a"},
    {"{{ (1 if true else 2) + (3 if false else 4) }}", "5"},
    {"{{ 'a' if true else 'b' if true else 'c' }}", "a"},
    {"{{ 'a' if false else 'b' if false else 'c' }}", "b"},
    {"{% for i in range(start=1, stop=4) %}{{ i }}{% endfor %}", "123"},
    {"{% for i in range(3) %}{{ i }}{% endfor %}", "012"},
    {"{% set ns = namespace(a=2, b='z') %}{{ ns.a }}{{ ns.b }}", "2z"},
    {"{% macro m(a, b=7) %}{{ a }}-{{ b }}{% endmacro %}{{ m(1) }}|{{ m(1, 2) }}|{{ m(b=3, a=9) }}",
     "1-7|1-2|9-3"},
    {"{% macro m(a, b=7) %}{{ a }}-{{ b }}{% endmacro %}{{ m(a=1) }}|{{ m(2, b=5) }}", "1-7|2-5"},
    {"{{ dict() | length }}", "0"},
    {"{{ list() | length }}", "0"},
    {"{{ unknown_fn(1) }}|", "|"},
    {"{{ 'a-b'.split('-') | length }}", "2"},
    {"{{ 'abc' | upper }}", "ABC"},
    {"{{ 'abc' | length }}", "3"},
    {"{{ 'abc' | replace(old='b', new='X') }}", "aXc"},
    {"{{ messages | length }}", "1"},
    {"{{ messages[0] is mapping }}", "True"},
    {"{{ 1 == 1 }}", "True"},
    {"{{ 1 < 2 and 2 < 1 }}", "False"},
    {"{{ 'x' in 'xyz' }}", "True"},
    {"{{ 'abc' ~ 1 }}", "abc1"},
    {"{{ undefd.a }}|", "|"},
};

static char *render(const char *tmpl) {
    const char *roles[]    = {"user"};
    const char *contents[] = {"hello"};
    return chat_template_apply(tmpl, roles, contents, 1, "", "", 0);
}

static void test_eval_dispatch(void) {
    size_t n = sizeof CASES / sizeof CASES[0];
    int bad  = 0;
    for (size_t i = 0; i < n; i++) {
        char *out = render(CASES[i].tmpl);
        if (getenv("TEMPLATE_EVAL_GOLDEN_PRINT")) {
            printf("    {\"%s\", %s%s%s},\n", CASES[i].tmpl, out ? "\"" : "", out ? out : "NULL",
                   out ? "\"" : "");
        } else if (!out || strcmp(out, CASES[i].want) != 0) {
            printf("  case %zu: %s => %s\n", i, CASES[i].tmpl, out ? out : "NULL");
            bad++;
        }
        free(out);
    }
    TEST_ASSERT(bad == 0, "every expression renders its recorded text");
}

int main(void) {
    printf("=== chat-template eval dispatch golden ===\n");
    RUN_TEST(test_eval_dispatch);
    TEST_SUMMARY();
}
