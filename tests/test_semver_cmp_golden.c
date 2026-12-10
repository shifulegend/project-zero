/*
 * tests/test_semver_cmp_golden.c -- semver_cmp over pairs built from a pool of pre-release strings
 * (none, numeric identifiers incl. leading zeros and values past a long, alphanumeric, mixed,
 * dotted of different lengths, empty identifiers, a lone dot) and from core versions that are
 * equal or differ in the major, minor or patch number. A hash of the sign of every result,
 * recorded from the comparison before the identifier step was split out. Print the hash with
 * SEMVER_CMP_GOLDEN_PRINT=1.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "update/semver.h"

#define EXPECTED_HASH 0xbb1b481d853cf003ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_byte(unsigned char b) {
    g_hash ^= b;
    g_hash *= 0x100000001b3ull;
}

static const char *const PRE[] = {"",
                                  "rc.1",
                                  "rc.2",
                                  "rc.10",
                                  "rc",
                                  "rc.1.1",
                                  "alpha",
                                  "alpha.1",
                                  "alpha.beta",
                                  "beta",
                                  "beta.2",
                                  "beta.11",
                                  "1",
                                  "2",
                                  "10",
                                  "01",
                                  "1.2",
                                  "1.a",
                                  "a.1",
                                  "0",
                                  "00",
                                  "rc.",
                                  "rc..1",
                                  ".",
                                  "..",
                                  "99999999999999999999",
                                  "99999999999999999998",
                                  "9223372036854775807",
                                  "RC.1",
                                  "rc.1-dirty",
                                  "x-y.z",
                                  "1.2.3.4.5.6.7.8",
                                  "rc-1",
                                  "rc!"};
static const int CORE[][3]     = {{1, 2, 3}, {1, 2, 4}, {1, 3, 0}, {2, 0, 0}, {0, 9, 9}};

#define COUNT(a) (sizeof(a) / sizeof *(a))

static SemVer make(const int *core, const char *pre) {
    SemVer v;
    memset(&v, 0, sizeof v);
    v.major = core[0];
    v.minor = core[1];
    v.patch = core[2];
    snprintf(v.pre, sizeof v.pre, "%s", pre);
    return v;
}

static void compare_pair(size_t ca, size_t cb, size_t pa, size_t pb) {
    SemVer a = make(CORE[ca], PRE[pa]);
    SemVer b = make(CORE[cb], PRE[pb]);
    int c    = semver_cmp(&a, &b);
    mix_byte((unsigned char)((c > 0) - (c < 0) + 1));
}

static void compare_pre_pairs(size_t ca, size_t cb) {
    for (size_t pa = 0; pa < COUNT(PRE); pa++)
        for (size_t pb = 0; pb < COUNT(PRE); pb++) compare_pair(ca, cb, pa, pb);
}

static void test_semver_cmp_golden(void) {
    for (size_t ca = 0; ca < COUNT(CORE); ca++)
        for (size_t cb = 0; cb < COUNT(CORE); cb++) compare_pre_pairs(ca, cb);
    if (getenv("SEMVER_CMP_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "version comparisons match the recorded hash");
}

int main(void) {
    printf("=== semver_cmp golden ===\n");
    RUN_TEST(test_semver_cmp_golden);
    TEST_SUMMARY();
}
