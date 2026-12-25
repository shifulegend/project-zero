/*
 * tests/test_data_url_golden.c — data_url_decode over 200,000 generated inputs: valid and broken
 * prefixes, repeated markers, payloads of base64 digits mixed with stray bytes and early '=',
 * trailing whitespace and empty payloads. Each input sits in a heap block of exactly its length
 * + NUL (a read past the end is an ASan failure). The hash covers the return code, the decoded
 * length and every decoded byte, recorded from the decoder before it was split into steps.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/data_url.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x8d284e3db3cb77cfull
#define N_CASES 200000

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_byte(unsigned char b) {
    g_hash ^= b;
    g_hash *= 0x100000001b3ull;
}
static void mix(uint64_t v) {
    for (int i = 0; i < 8; i++) mix_byte((unsigned char)(v >> (i * 8)));
}

static uint64_t g_rng = 0x2545f4914f6cdd1dull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static const char *const PREFIXES[] = {
    "data:image/png;base64,",
    "data:;base64,",
    "data:text/plain;base64,",
    "dat:image;base64,",
    "data:image/png,",
    "",
    "data:a;base64,data:b;base64,",
    "DATA:x;base64,",
};
#define N_PREFIX (sizeof(PREFIXES) / sizeof(PREFIXES[0]))
static const char ALPHA[] = "ABCZabcz0189+/";
static const char JUNK[]  = " \n\r\t!-_.%";
static const char TRAIL[] = "\n\r  ";

static void one_case(void) {
    char buf[256];
    size_t len      = 0;
    const char *pre = PREFIXES[rnd(N_PREFIX)];
    size_t pl       = strlen(pre);
    memcpy(buf, pre, pl);
    len        = pl;
    unsigned n = rnd(40);
    for (unsigned i = 0; i < n; i++) {
        unsigned k = rnd(20);
        char c;
        if (k == 0)
            c = '=';
        else if (k < 3)
            c = JUNK[rnd(sizeof(JUNK) - 1)];
        else
            c = ALPHA[rnd(sizeof(ALPHA) - 1)];
        buf[len++] = c;
    }
    unsigned t = rnd(4);
    for (unsigned i = 0; i < t; i++) buf[len++] = TRAIL[rnd(sizeof(TRAIL) - 1)];
    char *heap = (char *)malloc(len + 1);
    memcpy(heap, buf, len);
    heap[len]           = '\0';
    unsigned char *data = NULL;
    size_t dlen         = 7;
    TernaryError err    = data_url_decode(heap, &data, &dlen);
    mix((uint64_t)err);
    mix((uint64_t)dlen);
    for (size_t i = 0; data && i < dlen; i++) mix_byte(data[i]);
    free(data);
    free(heap);
}

static void test_data_url_golden(void) {
    TEST_ASSERT(data_url_decode(NULL, NULL, NULL) == TN_ERR_INVALID_ARGS, "null args rejected");
    for (int i = 0; i < N_CASES; i++) one_case();
    printf("hash 0x%016llx\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "decoded output matches the recorded hash");
}

int main(void) {
    printf("=== data_url_decode golden ===\n");
    RUN_TEST(test_data_url_golden);
    TEST_SUMMARY();
}
