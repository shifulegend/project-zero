/*
 * tests/test_text_file_golden.c -- tn_read_text_file hashed over files whose size straddles the
 * 4096-byte first buffer, its doublings and the byte limit (0, 1, around 4096 and 8192, 20000)
 * against limits from 0 to 100000, with and without a length out-parameter, plus a missing path,
 * a NULL path and a directory. The hash covers the result being NULL, the length written and the
 * bytes returned. Recorded from the code before the read loop and the buffer growth were split.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "core/text_file.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xb75ab402d7e9daf6ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_bytes(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_int(long long v) {
    mix_bytes(&v, sizeof v);
}

static void read_case(const char *path, size_t max_bytes, int want_len) {
    size_t len = 12345;
    char *buf  = tn_read_text_file(path, max_bytes, want_len ? &len : NULL);
    mix_int(buf != NULL);
    mix_int(want_len ? (long long)len : -1);
    if (buf) mix_bytes(buf, want_len ? len + 1 : strlen(buf) + 1);
    free(buf);
}

static void write_file(const char *path, size_t n) {
    FILE *f = fopen(path, "wb");
    for (size_t i = 0; f && i < n; i++) fputc((int)((i * 31 + 7) & 0xff), f);
    if (f) fclose(f);
}

static void test_text_file_golden(void) {
    static const size_t SIZES[]  = {0,    1,    2,    4093, 4094, 4095, 4096,
                                    4097, 8189, 8190, 8191, 8192, 8193, 20000};
    static const size_t LIMITS[] = {0, 1, 2, 4095, 4096, 4097, 8190, 8192, 8193, 20000, 100000};
    char dir[]                   = "/tmp/pz_textfile_XXXXXX";
    TEST_ASSERT(mkdtemp(dir) != NULL, "temp dir");
    char path[128];
    snprintf(path, sizeof path, "%s/f", dir);
    for (size_t i = 0; i < sizeof SIZES / sizeof *SIZES; i++) {
        write_file(path, SIZES[i]);
        for (size_t j = 0; j < sizeof LIMITS / sizeof *LIMITS; j++) {
            read_case(path, LIMITS[j], 1);
            read_case(path, LIMITS[j], 0);
        }
    }
    unlink(path);
    read_case(path, 100, 1);
    read_case(NULL, 100, 1);
    read_case(dir, 100, 1);
    rmdir(dir);
    if (getenv("TEXT_FILE_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "file reads match the recorded hash");
}

int main(void) {
    printf("=== text file golden ===\n");
    RUN_TEST(test_text_file_golden);
    TEST_SUMMARY();
}
