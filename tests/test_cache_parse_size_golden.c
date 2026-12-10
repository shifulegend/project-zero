/*
 * tests/test_cache_parse_size_golden.c -- tn_cache_parse_size over generated size strings: leading
 * and inner white space, numbers from one to twenty digits (the long ones with no unit, since a
 * unit multiplies and the old code overflowed there), every unit letter in both cases, bad units,
 * trailing text, signs and non-numbers. A hash of every result, recorded from the function
 * before it was split into steps; the overflow cases are asserted separately. Print the hash
 * with CACHE_PARSE_GOLDEN_PRINT=1.
 */
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "threading/cache_probe.h"

#define EXPECTED_HASH 0xd9d1d2fd1bf7a076ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static void one(const char *s) {
    long long v = tn_cache_parse_size(s);
    mix(&v, sizeof v);
}

static const char *const LEAD[]  = {"", " ", "\t\n ", "x", "+", "-", "0x"};
static const char *const SHORT[] = {"0", "1", "7", "48", "64", "2048", "260", "00012", "99999999"};
static const char *const UNITS[] = {"",  "K",  "k",   "M",   "m",  "G",   "g",  "T",  "B",
                                    "Q", " K", "\tM", "  g", "KB", "K\n", "Mx", "K K"};
static const char *const TAIL[]  = {"", "\n", " ", "junk", " junk"};
static const char *const LONG[]  = {"123456789012",         "999999999999999999",
                                    "9223372036854775807",  "9223372036854775808",
                                    "99999999999999999999", "18446744073709551616"};

#define COUNT(a) (sizeof(a) / sizeof *(a))

static void one_short(size_t l, size_t n, size_t u) {
    char buf[96];
    for (size_t t = 0; t < COUNT(TAIL); t++) {
        snprintf(buf, sizeof buf, "%s%s%s%s", LEAD[l], SHORT[n], UNITS[u], TAIL[t]);
        one(buf);
    }
}

static void sweep_short(void) {
    for (size_t l = 0; l < COUNT(LEAD); l++)
        for (size_t n = 0; n < COUNT(SHORT); n++)
            for (size_t u = 0; u < COUNT(UNITS); u++) one_short(l, n, u);
}

static void sweep_long(void) {
    char buf[96];
    for (size_t l = 0; l < COUNT(LEAD); l++)
        for (size_t n = 0; n < COUNT(LONG); n++)
            for (size_t t = 0; t < COUNT(TAIL); t++) {
                snprintf(buf, sizeof buf, "%s%s%s", LEAD[l], LONG[n], TAIL[t]);
                one(buf);
            }
}

static void check_overflow(void) {
    /* A unit that would overflow is refused (the old code multiplied past LLONG_MAX). */
    TEST_ASSERT_EQ(tn_cache_parse_size("9223372036854775807K"), -1, "LLONG_MAX K");
    TEST_ASSERT_EQ(tn_cache_parse_size("9007199254740993G"), -1, "9e15 G");
    TEST_ASSERT_EQ(tn_cache_parse_size("8589934591G"), 8589934591LL * 1073741824LL, "largest G");
    TEST_ASSERT_EQ(tn_cache_parse_size("8589934592G"), -1, "2^33 G overflows");
    TEST_ASSERT_EQ(tn_cache_parse_size("9223372036854775807"), LLONG_MAX, "LLONG_MAX plain");
}

static void test_cache_parse_size_golden(void) {
    sweep_short();
    sweep_long();
    one("");
    one(NULL);
    one("K");
    one("-5K");
    if (getenv("CACHE_PARSE_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "parsed sizes match the recorded hash");
    check_overflow();
}

int main(void) {
    printf("=== tn_cache_parse_size golden ===\n");
    RUN_TEST(test_cache_parse_size_golden);
    TEST_SUMMARY();
}
