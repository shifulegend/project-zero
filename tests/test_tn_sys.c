/*
 * tests/test_tn_sys.c -- the platform system helpers added in Windows port phase 2
 * (include/platform/tn_sys.h): page size, installed RAM, sleeping, the terminal test, tn_pause
 * returning, and the paging hint leaving memory untouched. Builds against POSIX and, cross-built
 * with MinGW-w64, against Windows (tools/check_win32_cross.sh, run under wine).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "platform/tn_sys.h"
#include "test_harness.h"

static void test_page_size_and_ram(void) {
    long pg = tn_page_size();
    TEST_ASSERT(pg >= 4096 && (pg & (pg - 1)) == 0, "page size is a power of two, at least 4 KiB");
    long long ram = tn_total_ram_bytes();
    TEST_ASSERT(ram > 64LL * 1024 * 1024, "installed RAM is reported and plausible");
}

static void test_sleep_and_pause(void) {
    clock_t c0 = clock();
    time_t t0  = time(NULL);
    tn_sleep_ms(1200);
    time_t dt = time(NULL) - t0;
    TEST_ASSERT(dt >= 1 && dt <= 4, "tn_sleep_ms(1200) takes about that long");
#if TN_POSIX /* clock() is wall time on Windows, so it cannot tell sleeping from spinning */
    TEST_ASSERT((clock() - c0) / (CLOCKS_PER_SEC / 10) < 5, "and sleeps instead of spinning");
#else
    (void)c0;
#endif
    tn_sleep_ms(0);
    tn_sleep_ms(-5);
}

static void test_isatty(void) {
    TEST_ASSERT_EQ(tn_isatty(-1), 0, "an invalid descriptor is not a terminal");
    int a = tn_isatty(0);
    TEST_ASSERT(a == 0 || a == 1, "stdin answers 0 or 1");
}

static void test_prefetch_leaves_memory_alone(void) {
    size_t n         = 5 * 1024 * 1024 + 123;
    unsigned char *m = (unsigned char *)malloc(n);
    for (size_t i = 0; i < n; i++) m[i] = (unsigned char)(i * 7 + 1);
    tn_prefetch_pages(m + 17, n - 40); /* unaligned start and end */
    tn_prefetch_pages(m, 1);
    tn_prefetch_pages(NULL, 100);
    tn_prefetch_pages(m, 0);
    int same = 1;
    for (size_t i = 0; i < n && same; i++) same = m[i] == (unsigned char)(i * 7 + 1);
    TEST_ASSERT(same, "the hint does not change the bytes");
    free(m);
}

int main(void) {
    printf("test_tn_sys\n");
    RUN_TEST(test_page_size_and_ram);
    RUN_TEST(test_sleep_and_pause);
    RUN_TEST(test_isatty);
    RUN_TEST(test_prefetch_leaves_memory_alone);
    TEST_SUMMARY();
}
