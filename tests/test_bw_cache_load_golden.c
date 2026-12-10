/*
 * tests/test_bw_cache_load_golden.c -- tn_bw_cache_load over generated cache files: right and
 * wrong tag and key, bandwidth text (plain, zero, negative, exponent, nan/inf, junk, trailing
 * junk, empty, 1e5 limit), timestamp text (past, zero, negative, future, junk, overflow), one to
 * five tab-separated fields, CRLF and no newline, an empty file, a line longer than the 512-byte
 * buffer, every combination of "now" and maximum age, and a missing file. A hash of the result
 * and the stored bandwidth, recorded from the loader before it was split into steps. Print the
 * hash with BW_LOAD_GOLDEN_PRINT=1.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "core/bw_cache.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x8591cad4d302a6b0ull
#define TAG "pz-membw 1"
#define KEY "host-a"

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static const char *const TAGS[]   = {TAG, "pz-membw 2", "", "x"};
static const char *const KEYS[]   = {KEY, "host-b", ""};
static const char *const VALS[]   = {"12.5", "0",   "-3",       "1e5",   "99999.9", "nan",
                                     "inf",  "abc", "12.5x",    "",      "1e-3",    " 7",
                                     "0x10", "1e4", "100000.1", "5e-324"};
static const char *const STAMPS[] = {
    "1000", "0", "-5", "2000", "1050", "abc", "1050x", "", "9999999999999999999999"};
static const char *const ENDS[] = {"\n", "\r\n", "", "\n\n"};
static const long long NOWS[]   = {1050, 999, 1100, 5000};
static const long MAXAGES[]     = {0, 50, 100, 1000000};

#define COUNT(a) (sizeof(a) / sizeof *(a))

static char g_path[64];

static void write_file(const char *text, size_t n) {
    FILE *f = fopen(g_path, "wb");
    if (!f) return;
    fwrite(text, 1, n, f);
    fclose(f);
}

static void load_all(void) {
    for (size_t a = 0; a < COUNT(NOWS); a++)
        for (size_t b = 0; b < COUNT(MAXAGES); b++) {
            double g = -1.0;
            int hit  = tn_bw_cache_load(g_path, KEY, NOWS[a], MAXAGES[b], &g);
            mix(&hit, sizeof hit);
            if (hit) mix(&g, sizeof g);
        }
}

static void one_file(const char *text) {
    write_file(text, strlen(text));
    load_all();
}

static void fields_variants(const char *tag, const char *key, const char *v, const char *t) {
    char buf[256];
    for (size_t e = 0; e < COUNT(ENDS); e++) {
        snprintf(buf, sizeof buf, "%s\t%s\t%s\t%s%s", tag, key, v, t, ENDS[e]);
        one_file(buf);
    }
    snprintf(buf, sizeof buf, "%s\t%s\t%s\n", tag, key, v);
    one_file(buf);
    snprintf(buf, sizeof buf, "%s\t%s\t%s\t%s\textra\n", tag, key, v, t);
    one_file(buf);
}

static void sweep_values(const char *tag, const char *key) {
    for (size_t v = 0; v < COUNT(VALS); v++)
        for (size_t t = 0; t < COUNT(STAMPS); t++) fields_variants(tag, key, VALS[v], STAMPS[t]);
}

static void sweep(void) {
    for (size_t a = 0; a < COUNT(TAGS); a++)
        for (size_t k = 0; k < COUNT(KEYS); k++) sweep_values(TAGS[a], KEYS[k]);
}

static void odd_files(void) {
    char big[900];
    one_file("");
    one_file("\n");
    one_file(TAG "\t" KEY "\t12.5\t1000");     /* no newline */
    one_file(TAG "\t\t" KEY "\t12.5\t1000\n"); /* empty field collapses in strtok */
    memset(big, 'z', sizeof big);
    memcpy(big, TAG "\t" KEY "\t12.5\t1000\t", sizeof(TAG KEY) + 11);
    big[sizeof big - 1] = '\0';
    one_file(big);
    snprintf(big, sizeof big, TAG "\t" KEY "\t12.5\t1000%*s\n", 600, "");
    one_file(big); /* a long tail after the fields */
    unlink(g_path);
    load_all();
}

static void test_bw_load_golden(void) {
    snprintf(g_path, sizeof g_path, "/tmp/pz_bw_load_golden_%d", (int)getpid());
    sweep();
    odd_files();
    unlink(g_path);
    double g = 0;
    int r    = tn_bw_cache_load(NULL, KEY, 1, 1, &g);
    mix(&r, sizeof r);
    r = tn_bw_cache_load(g_path, NULL, 1, 1, &g);
    mix(&r, sizeof r);
    r = tn_bw_cache_load(g_path, KEY, 1, 1, NULL);
    mix(&r, sizeof r);
    if (getenv("BW_LOAD_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "cache loads match the recorded hash");
}

int main(void) {
    printf("=== bw cache load golden ===\n");
    RUN_TEST(test_bw_load_golden);
    TEST_SUMMARY();
}
