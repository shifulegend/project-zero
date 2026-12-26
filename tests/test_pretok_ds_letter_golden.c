/*
 * tests/test_pretok_ds_letter_golden.c -- the deepseek-llm letter class (CLS_DS_LETTERS) over every
 * Unicode scalar value 0..0x10FFFF, alone and after one space, plus the surrogate range and
 * values past U+10FFFF. The hash covers the piece count and lengths and is recorded from
 * ds_letter before its range chain became a table.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/pretok_internal.h"

#define EXPECTED_HASH 0x58ff0e1a034c4b86ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

/* Splits [' ', c, '!'] from `ini` and hashes the piece lengths: a letter run is its own piece, the
 * '!' after it a second one, while unmatched text stays in one piece. */
static void split_one(uint32_t c, size_t ini) {
    uint32_t cp[3] = {' ', c, '!'};
    size_t off[4]  = {0, 1, 2, 3};
    size_t out[6];
    Cpts cs = {cp, off, 3, 0};
    Split s;
    memset(&s, 0, sizeof(s));
    s.c    = &cs;
    s.ini  = ini;
    s.end  = 3;
    s.prev = ini;
    s.out  = out;
    s.cap  = 6;
    pretok_split_class(&s, CLS_DS_LETTERS);
    int n = s.n;
    mix(&n, sizeof(n));
    for (int i = 0; i < n; i++) {
        uint32_t len = (uint32_t)out[i];
        mix(&len, sizeof(len));
    }
}

static void test_every_scalar(void) {
    for (uint32_t c = 0; c <= 0x110010; c++) {
        split_one(c, 1);
        split_one(c, 0);
    }
    TEST_ASSERT(1, "all code points split");
}

static void test_hash(void) {
    if (getenv("DS_LETTER_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "ds_letter classes match the recorded hash");
}

int main(void) {
    printf("=== ds_letter golden ===\n");
    RUN_TEST(test_every_scalar);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
