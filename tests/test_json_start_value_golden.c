/*
 * tests/test_json_start_value_golden.c -- the state the JSON grammar enters when a value starts,
 * for every byte, before and after start_value became a table lookup. The automaton is fed every
 * one-byte and every two-byte input from a fresh state, and every byte after '[' ',' ':' and
 * a space (the places a value can start); the hash covers the state numbers reached and was
 * recorded from the if-chain version on gcc and clang.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "sampling/grammar.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xa6170eb579ccb7e1ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_int(int v) {
    const unsigned char *b = (const unsigned char *)&v;
    for (size_t i = 0; i < sizeof v; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static void test_single_bytes(void) {
    for (int c = 0; c < 256; c++) {
        JsonGrammarState g;
        json_grammar_init(&g);
        mix_int((int)json_grammar_step(&g, (char)c));
    }
    TEST_ASSERT(1, "one-byte inputs stepped");
}

static void test_two_bytes(void) {
    for (int a = 0; a < 256; a++) {
        for (int b = 0; b < 256; b++) {
            JsonGrammarState g;
            json_grammar_init(&g);
            json_grammar_step(&g, (char)a);
            mix_int((int)json_grammar_step(&g, (char)b));
        }
    }
    TEST_ASSERT(1, "two-byte inputs stepped");
}

static void test_after_openers(void) {
    static const char *const prefixes[] = {
        "[", "[1,", "{\"a\":", "{\"a\":1,\"b\":", "  ", "[[", ""};
    for (size_t p = 0; p < sizeof prefixes / sizeof prefixes[0]; p++) {
        for (int c = 0; c < 256; c++) {
            JsonGrammarState g;
            json_grammar_init(&g);
            for (const char *s = prefixes[p]; *s; s++) json_grammar_step(&g, *s);
            mix_int((int)json_grammar_step(&g, (char)c));
        }
    }
    TEST_ASSERT(1, "bytes after openers stepped");
}

static void test_hash(void) {
    if (getenv("JSON_START_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "states match the recorded hash");
}

int main(void) {
    printf("=== json start_value golden ===\n");
    RUN_TEST(test_single_bytes);
    RUN_TEST(test_two_bytes);
    RUN_TEST(test_after_openers);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
