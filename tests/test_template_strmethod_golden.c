/*
 * tests/test_template_strmethod_golden.c -- the string methods of the chat-template language
 * (`split`, `strip`, `lstrip`, `rstrip`, `startswith`, `endswith`, and names that are not methods)
 * with no, empty, one-character, multi-character, absent, too-long and missing arguments, over
 * receivers of every kind (empty, padded, repeated separators, undefined, numbers, none, arrays).
 * Each template renders `{{ A.m(args) }}` and also joins a split; the hash covers every rendered
 * result, recorded from the evaluator before jinja_string_method was split. Print it with
 * TEMPLATE_STRMETHOD_GOLDEN_PRINT=1.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/chat_template.h"

#define EXPECTED_HASH 0x8029b12d9da6a454ull

static const char *const RECV[] = {"'a-b-a'", "''",       "'  pad \\n '", "'xx'",         "'--x--'",
                                   "'a--b'",  "'abc'",    "msg",          "undefd",       "42",
                                   "none",    "messages", "ns.a",         "'\\n\\tz\\r '"};
static const char *const CALLS[] = {"split('-')",
                                    "split('--')",
                                    "split('')",
                                    "split('z')",
                                    "split()",
                                    "split('a')",
                                    "split('a-b-a')",
                                    "split('abcd')",
                                    "strip()",
                                    "strip(' ')",
                                    "strip('-')",
                                    "strip('ax')",
                                    "strip('')",
                                    "strip('xyz-')",
                                    "lstrip()",
                                    "lstrip('-')",
                                    "lstrip('a')",
                                    "lstrip('')",
                                    "rstrip()",
                                    "rstrip('-')",
                                    "rstrip('a')",
                                    "rstrip('')",
                                    "startswith('a')",
                                    "startswith('')",
                                    "startswith('a-b-a')",
                                    "startswith('a-b-a-')",
                                    "startswith()",
                                    "startswith('x')",
                                    "endswith('a')",
                                    "endswith('')",
                                    "endswith('b-a')",
                                    "endswith('-a-b-a')",
                                    "endswith()",
                                    "endswith('z')",
                                    "foo()",
                                    "foo('a')",
                                    "upper()",
                                    "split('-')|length",
                                    "split('-')|join('+')",
                                    "split('--')|join('+')",
                                    "split('--')|length",
                                    "split('ab')|join('+')",
                                    "split('-a')|join('+')"};

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

#define COUNT(a) (sizeof(a) / sizeof *(a))

static void render(const char *recv, const char *call) {
    char tmpl[400];
    snprintf(
        tmpl, sizeof tmpl,
        "{%% set msg = messages[0].content %%}{%% set ns = namespace(a='xay') %%}[{{ %s.%s }}]",
        recv, call);
    const char *roles[]    = {"user"};
    const char *contents[] = {"hello"};
    char *out              = chat_template_apply(tmpl, roles, contents, 1, "", "", 0);
    int present            = out != NULL;
    mix(&present, sizeof present);
    if (out) mix(out, strlen(out) + 1);
    free(out);
}

static void test_strmethod_golden(void) {
    for (size_t r = 0; r < COUNT(RECV); r++)
        for (size_t c = 0; c < COUNT(CALLS); c++) render(RECV[r], CALLS[c]);
    if (getenv("TEMPLATE_STRMETHOD_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "string methods match the recorded hash");
}

int main(void) {
    printf("=== chat-template string methods golden ===\n");
    RUN_TEST(test_strmethod_golden);
    TEST_SUMMARY();
}
