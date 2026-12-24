/*
 * tests/test_bw_cache_save_golden.c -- tn_bw_cache_key and tn_bw_cache_save: the key over CPU
 * model strings (NULL, empty, tabs, newlines, CRs, 127/128/300 characters), core, L3 and RAM
 * values and buffer sizes from 0 to 400 bytes; the save over keys with tabs and newlines,
 * bandwidths (zero, negative, nan, inf, tiny, large, fractions), times, a path whose directories
 * must be created, a path under a regular file and a path that is a directory. A hash of every
 * return value and every byte left on disk, recorded from the code before it was split into
 * steps. PZ_GOLDEN_PRINT=1 prints the hash.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/bw_cache.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xe476b87668f1335eull
#define COUNT(a) (sizeof(a) / sizeof *(a))

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static void key_case(const char *model, size_t buf_n, int phys, int logi, size_t l3, size_t ram) {
    char buf[512];
    memset(buf, 0x7e, sizeof buf);
    int r = tn_bw_cache_key(buf, buf_n, model, phys, logi, l3, ram);
    mix(&r, sizeof r);
    mix(buf, buf_n < sizeof buf ? buf_n : sizeof buf);
}

static void test_key(void) {
    char long127[128], long128[129], long300[301];
    memset(long127, 'a', 127);
    long127[127] = '\0';
    memset(long128, 'b', 128);
    long128[128] = '\0';
    memset(long300, 'c', 300);
    long300[300]         = '\0';
    const char *models[] = {NULL,     "",     "Intel(R) Xeon", "a\tb\nc\rd", "\t\t\n",
                            "x y  z", "\r\n", long127,         long128,      long300};
    size_t sizes[]       = {0, 1, 2, 10, 24, 25, 26, 30, 60, 400};
    size_t rams[]        = {0, 1u << 20, (size_t)16 << 30, ((size_t)64 << 30) + 12345};
    for (size_t m = 0; m < COUNT(models); m++)
        for (size_t s = 0; s < COUNT(sizes); s++)
            for (size_t r = 0; r < COUNT(rams); r++) {
                key_case(models[m], sizes[s], 4, 8, 0, rams[r]);
                key_case(models[m], sizes[s], 0, -1, (size_t)32 << 20, rams[r]);
            }
    int r = tn_bw_cache_key(NULL, 10, "x", 1, 2, 3, 4);
    mix(&r, sizeof r);
}

static void hash_file(const char *path) {
    FILE *f     = fopen(path, "rb");
    int present = f != NULL;
    mix(&present, sizeof present);
    char buf[512];
    size_t n;
    while (f && (n = fread(buf, 1, sizeof buf, f)) > 0) mix(buf, n);
    if (f) fclose(f);
}

static void save_case(const char *path, const char *key, double g, long long now) {
    int r = tn_bw_cache_save(path, key, g, now);
    mix(&r, sizeof r);
    hash_file(path);
    char tmp[700];
    snprintf(tmp, sizeof tmp, "%s.tmp", path ? path : "");
    struct stat st;
    int left = path && stat(tmp, &st) == 0; /* a failed save must not leave its .tmp behind */
    mix(&left, sizeof left);
}

static void test_save(void) {
    char dir[96], path[160], nested[200], under_file[200];
    snprintf(dir, sizeof dir, "/tmp/pz_bw_save_golden_%d", (int)getpid());
    snprintf(path, sizeof path, "%s/membw", dir);
    snprintf(nested, sizeof nested, "%s/a/b/c/membw", dir);
    snprintf(under_file, sizeof under_file, "%s/membw/x/y", dir);
    const char *keys[] = {"host-a|4c|8t", "", "a\tb", "a\nb", "a b", "μ-host"};
    double rates[]     = {12.5, 0.0, -1.0, NAN, INFINITY, -INFINITY, 1e-9, 1e12, 3.14159265, 99999};
    long long nows[]   = {0, 1, 1700000000, -5, 9999999999999LL};
    for (size_t k = 0; k < COUNT(keys); k++)
        for (size_t g = 0; g < COUNT(rates); g++)
            for (size_t t = 0; t < COUNT(nows); t++) {
                save_case(path, keys[k], rates[g], nows[t]);
                save_case(nested, keys[k], rates[g], nows[t]);
            }
    save_case(under_file, "k", 5.0, 5); /* membw is a regular file by now */
    save_case(NULL, "k", 5.0, 5);
    save_case(path, NULL, 5.0, 5);
    char dirpath[200];
    snprintf(dirpath, sizeof dirpath, "%s/asdir", dir);
    mkdir(dirpath, 0700);
    save_case(dirpath, "k", 5.0, 5); /* the target is a directory: rename fails */
    char cmd[400];
    snprintf(cmd, sizeof cmd, "rm -rf %s", dir);
    if (system(cmd) != 0) printf("cleanup failed\n");
}

static void test_all(void) {
    test_key();
    test_save();
    if (getenv("PZ_GOLDEN_PRINT"))
        fprintf(stderr, "hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "key and save results match the recorded hash");
}

int main(void) {
    printf("=== bw cache save golden ===\n");
    RUN_TEST(test_all);
    TEST_SUMMARY();
}
