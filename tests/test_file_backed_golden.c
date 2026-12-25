/*
 * tests/test_file_backed_golden.c -- file_backed_alloc before and after it was split into
 * "create the unlinked file" and "map it". Every argument check (NULL, empty, zero bytes, a size
 * that does not fit off_t, a path that is too long), the open failures (missing directory, a
 * file instead of a directory), a size no disk can hold, and the successful mapping (zeroed,
 * writable, size recorded, no file left behind). The hash covers the error codes and sizes and
 * was recorded from the single-function original on gcc and clang.
 */
#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "memory/file_backed.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x28160a8cea0e8c43ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_int(long long v) {
    const unsigned char *b = (const unsigned char *)&v;
    for (size_t i = 0; i < sizeof v; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

/* Number of directory entries other than . and .. */
static int entries(const char *dir) {
    int n  = 0;
    DIR *d = opendir(dir);
    struct dirent *e;
    if (!d) return -1;
    while ((e = readdir(d)) != NULL)
        if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0) n++;
    closedir(d);
    return n;
}

static void test_argument_checks(void) {
    FileBacked fb;
    char dir[] = "/tmp/pz_fb_golden_XXXXXX";
    TEST_ASSERT(mkdtemp(dir) != NULL, "temp dir");
    memset(&fb, 0, sizeof fb);
    mix_int(file_backed_alloc(NULL, dir, 4096));
    mix_int(file_backed_alloc(&fb, NULL, 4096));
    mix_int(file_backed_alloc(&fb, "", 4096));
    mix_int(file_backed_alloc(&fb, dir, 0));
    fb.base  = (void *)&fb; /* a valid call clears the struct first, even when it then fails */
    fb.bytes = 77;
    TernaryError rc = file_backed_alloc(&fb, dir, SIZE_MAX);
    mix_int(rc);
    mix_int(fb.base == NULL);
    mix_int((long long)fb.bytes);
    char longdir[5000];
    memset(longdir, 'a', sizeof longdir);
    longdir[0]                  = '/';
    longdir[sizeof longdir - 1] = '\0';
    mix_int(file_backed_alloc(&fb, longdir, 4096));
    TEST_ASSERT(rc != TN_OK && fb.base == NULL, "an impossible size fails and leaves no mapping");
    TEST_ASSERT_EQ(entries(dir), 0, "failed checks leave nothing behind");
    rmdir(dir);
}

static void test_open_failures(void) {
    FileBacked fb;
    memset(&fb, 0, sizeof fb);
    mix_int(file_backed_alloc(&fb, "/nonexistent/pz/dir", 4096));
    mix_int(file_backed_alloc(&fb, "/etc/passwd", 4096));
    TEST_ASSERT(fb.base == NULL, "no mapping after an open failure");
}

static void test_no_disk_for_it(void) {
    char dir[] = "/tmp/pz_fb_golden_XXXXXX";
    TEST_ASSERT(mkdtemp(dir) != NULL, "temp dir");
    FileBacked fb;
    memset(&fb, 0, sizeof fb);
    /* the code depends on the file system (no space, or too large a file): only "an error" and
     * "nothing left behind" are fixed */
    TernaryError rc = file_backed_alloc(&fb, dir, (size_t)1 << 60);
    TEST_ASSERT(rc != TN_OK && fb.base == NULL, "a size no disk can hold is refused");
    TEST_ASSERT_EQ(entries(dir), 0, "the temp file is unlinked on failure");
    rmdir(dir);
}

static void test_mapping(void) {
    char dir[] = "/tmp/pz_fb_golden_XXXXXX";
    TEST_ASSERT(mkdtemp(dir) != NULL, "temp dir");
    static const size_t sizes[] = {1, 4096, 4097, 1 << 20};
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; i++) {
        FileBacked fb;
        memset(&fb, 0xAB, sizeof fb);
        TernaryError rc = file_backed_alloc(&fb, dir, sizes[i]);
        mix_int(rc);
        mix_int((long long)fb.bytes);
        TEST_ASSERT_EQ(rc, TN_OK, "mapped");
        if (rc != TN_OK) continue;
        unsigned char *p = (unsigned char *)fb.base;
        int zero         = 1;
        for (size_t k = 0; k < sizes[i]; k++) zero = zero && p[k] == 0;
        p[sizes[i] - 1] = 7;
        mix_int(zero);
        TEST_ASSERT(zero && p[sizes[i] - 1] == 7, "zeroed and writable");
        TEST_ASSERT_EQ(entries(dir), 0, "the file is already unlinked");
        file_backed_free(&fb);
        mix_int(fb.base == NULL);
    }
    rmdir(dir);
}

static void test_hash(void) {
    if (getenv("FILE_BACKED_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "results match the recorded hash");
}

int main(void) {
    printf("=== file_backed golden ===\n");
    RUN_TEST(test_argument_checks);
    RUN_TEST(test_open_failures);
    RUN_TEST(test_no_disk_for_it);
    RUN_TEST(test_mapping);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
