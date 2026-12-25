/*
 * tests/test_template_equals_golden.c -- Value::equals and Parser::at_block_end (chat_template_
 * internal.hpp), hashed through rendering: `==` and `!=` over every pair of 16 values
 * (ints, strings
 * that look like ints, true / false, none, an undefined name, an empty and a non-empty array, an
 * object, and `1 == 1` style repeats), and `{% KW %}` inside an if body and a macro body for every
 * block terminator, near misses and non-terminators. The hash covers whether the template rendered
 * and its text. Recorded from the code before the two were reduced to a type switch and a table.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/chat_template.h"

#define EXPECTED_HASH 0xc789d394ce53021aull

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
    static const char *const ROLES[]    = {"user", "assistant"};
    static const char *const CONTENTS[] = {"1", "x"};
    char *out = chat_template_apply(tmpl, ROLES, CONTENTS, 2, "<s>", "</s>", 0);
    int ok    = out != NULL;
    mix(&ok, sizeof ok);
    if (out) {
        mix(out, strlen(out) + 1);
        g_rendered++;
    }
    free(out);
}

static const char *const VALS[] = {
    "0",        "1",    "2",           "'1'",      "'a'",
    "''",       "true", "false",       "none",     "nosuch",
    "[]",       "[1]",  "messages[0]", "messages", "add_generation_prompt",
    "bos_token"};
#define NV (sizeof VALS / sizeof *VALS)

static void test_equals(void) {
    char t[160];
    for (size_t a = 0; a < NV; a++) {
        for (size_t b = 0; b < NV; b++) {
            snprintf(t, sizeof t, "{{ %s == %s }}{{ %s != %s }}", VALS[a], VALS[b], VALS[a],
                     VALS[b]);
            render_hash(t);
        }
    }
}

static void test_block_ends(void) {
    static const char *const KW[] = {"endif",     "endfor",  "else",      "elif true", "endblock",
                                     "endmacro",  "endcall", "endfilter", "endset",    "endraw",
                                     "endwhile",  "end",     "endiff",    "ENDIF",     "endif2",
                                     "set x = 1", "",        "1",         "macro q()", "else if",
                                     "'endif'",   "'else'"};
    char t[200];
    for (size_t i = 0; i < sizeof KW / sizeof *KW; i++) {
        snprintf(t, sizeof t, "{%% if true %%}A{%% %s %%}B{%% endif %%}C", KW[i]);
        render_hash(t);
        snprintf(t, sizeof t, "{%% macro m() %%}x{%% %s %%}y{%% endmacro %%}{{ m() }}z", KW[i]);
        render_hash(t);
        snprintf(t, sizeof t, "{%% for q in messages %%}<{%% %s %%}>{%% endfor %%}", KW[i]);
        render_hash(t);
    }
    render_hash("{%");
    render_hash("{% if true %}A{%");
    render_hash("{% if true %}A{% 1");
}

static void test_template_equals_golden(void) {
    test_equals();
    test_block_ends();
    if (getenv("EQUALS_GOLDEN_PRINT"))
        printf("hash 0x%016llxull rendered=%ld\n", (unsigned long long)g_hash, g_rendered);
    TEST_ASSERT(g_rendered > 200, "most templates render");
    TEST_ASSERT(g_hash == EXPECTED_HASH, "equality and block ends match the recorded hash");
}

int main(void) {
    printf("=== chat-template equals / block-end golden ===\n");
    RUN_TEST(test_template_equals_golden);
    TEST_SUMMARY();
}
