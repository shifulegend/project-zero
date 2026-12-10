/*
 * tests/test_template_compare_golden.c -- the comparison level of the chat-template expression
 * parser: every comparison operator (== != < <= > >=), `is [not] <test>`, `in` and `not in`, alone
 * and chained in any order (a < b < c, a == b is defined, a in b == c, a is x in y, not a in b),
 * with operands of several kinds, `is` or `not` left without their test or operand, and
 * expressions cut short. Each template renders `{{ expr }}`; the hash covers whether rendering
 * succeeded and every output byte, recorded from the parser before parse_compare was split
 * (re-recorded 2026-12-10 when integer `+` began adding; templates without `+` are unchanged).
 * Print the hash with TEMPLATE_COMPARE_GOLDEN_PRINT=1.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/chat_template.h"

#define EXPECTED_HASH 0xac69c4e0c7d91c92ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static const char *const HEAD[] = {"1",    "2",     "'ab'", "x",     "msgs",  "none",
                                   "true", "undef", "ns.a", "x + 1", "[1, 2]"};
static const char *const SEG[]  = {
    "",           " == 1",        " != 2",           " < 2",          " <= 'ab'",     " > x",
    " >= 1",      " is defined",  " is not defined", " is none",      " is not none", " is string",
    " is odd",    " is",          " is not",         " is 3",         " in msgs",     " in 'abcd'",
    " in [1, 2]", " not in msgs", " not in 'q'",     " not in",       " in",          " not",
    " not x",     " + 1 < 5",     " == (1)",         " == 'ab' ~ 'c'"};

#define COUNT(a) (sizeof(a) / sizeof *(a))

static void render_one(const char *expr) {
    const char *roles[]    = {"user"};
    const char *contents[] = {"hello"};
    char tmpl[300];
    snprintf(tmpl, sizeof tmpl,
             "{%% set msgs = ['a', 1] %%}{%% set x = 1 %%}{%% set ns = namespace(a=2) %%}{{ %s }}",
             expr);
    char *out   = chat_template_apply(tmpl, roles, contents, 1, "<s>", "</s>", 1);
    int present = out != NULL;
    mix(&present, sizeof present);
    if (out) mix(out, strlen(out) + 1);
    free(out);
}

static void chain(size_t h, size_t a, size_t b) {
    char expr[160];
    snprintf(expr, sizeof expr, "%s%s%s", HEAD[h], SEG[a], SEG[b]);
    render_one(expr);
    snprintf(expr, sizeof expr, "not %s%s%s", HEAD[h], SEG[a], SEG[b]);
    render_one(expr);
}

static void test_compare_golden(void) {
    for (size_t h = 0; h < COUNT(HEAD); h++)
        for (size_t a = 0; a < COUNT(SEG); a++)
            for (size_t b = 0; b < COUNT(SEG); b++) chain(h, a, b);
    render_one("");
    render_one("is");
    render_one("not in");
    if (getenv("TEMPLATE_COMPARE_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "comparisons match the recorded hash");
}

int main(void) {
    printf("=== chat-template comparison golden ===\n");
    RUN_TEST(test_compare_golden);
    TEST_SUMMARY();
}
