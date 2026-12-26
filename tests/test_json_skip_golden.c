/*
 * tests/test_json_skip_golden.c — json_skip_value over 200,000 generated inputs (objects, arrays,
 * strings with escapes, bare numbers/literals, mismatched and unterminated brackets, truncations).
 * Each input sits in a heap block of exactly its length + NUL, so a read past the end is an ASan
 * failure. The hash covers how far the cursor moved; recorded from the function before the
 * container walk was shared between objects and arrays.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/json_scan.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x7fb07ab938526258ull
#define N_CASES 200000

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(uint64_t v) {
    for (int i = 0; i < 8; i++) {
        g_hash ^= (v >> (i * 8)) & 0xff;
        g_hash *= 0x100000001b3ull;
    }
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static const char *const PIECES[] = {
    "{",  "}",     "[",       "]",       "{",    "}",  "[",           "]",        "\"",
    "\"", "\"k\"", "\"a]b\"", "\"{x}\"", "\\\"", "\\", ",",           ":",        " ",
    "\n", "12",    "-3.5e2",  "true",    "null", "x",  "\"\\u00e9\"", "\"\\\\\"",
};
#define N_PIECES (sizeof(PIECES) / sizeof(PIECES[0]))

static void one_case(void) {
    char buf[256];
    size_t len = 0;
    unsigned n = rnd(24);
    for (unsigned i = 0; i < n; i++) {
        const char *s = PIECES[rnd(N_PIECES)];
        size_t l      = strlen(s);
        if (len + l >= sizeof(buf)) break;
        memcpy(buf + len, s, l);
        len += l;
    }
    char *heap = (char *)malloc(len + 1);
    memcpy(heap, buf, len);
    heap[len]     = '\0';
    const char *p = heap;
    json_skip_value(&p);
    mix((uint64_t)(p - heap));
    free(heap);
}

static void test_json_skip_golden(void) {
    for (int i = 0; i < N_CASES; i++) one_case();
    printf("hash 0x%016llx\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "skip positions match the recorded hash");
}

int main(void) {
    printf("=== json_skip_value golden ===\n");
    RUN_TEST(test_json_skip_golden);
    TEST_SUMMARY();
}
