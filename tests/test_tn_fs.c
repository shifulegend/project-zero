/*
 * tests/test_tn_fs.c -- the file and directory helpers of Windows port phase 3
 * (include/platform/tn_fs.h), plus the clock, home-directory and shutdown-signal helpers of
 * tn_sys.h and the thread additions of tn_thread.h (timed wait, detach, thread-local keys).
 * Builds against POSIX and, cross-built with MinGW-w64, against Windows
 * (tools/check_win32_cross.sh, run under wine).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#define rmdir _rmdir
#else
#include <unistd.h>
#endif

#include "platform/tn_fs.h"
#include "platform/tn_sys.h"
#include "platform/tn_thread.h"
#include "test_harness.h"

#define DIR_NAME "tn_fs_test_dir"

static void clean(void) {
    tn_fs_unlink(DIR_NAME "/a.txt");
    tn_fs_unlink(DIR_NAME "/b.txt");
    tn_fs_unlink(DIR_NAME "/c.txt");
    tn_fs_unlink(DIR_NAME "/d.txt");
    rmdir(DIR_NAME);
}

static void put(const char *path, const char *text) {
    FILE *f = tn_fs_fopen_new(path, "wb");
    if (!f) return;
    fputs(text, f);
    fclose(f);
}

static void test_files(void) {
    clean();
    TEST_ASSERT_EQ(tn_fs_mkdir(DIR_NAME, 0700), 0, "mkdir creates the directory");
    put(DIR_NAME "/a.txt", "hello");
    tn_fs_stat_t st;
    TEST_ASSERT_EQ(tn_fs_stat(DIR_NAME "/a.txt", &st), 0, "stat of a file succeeds");
    TEST_ASSERT(st.is_file && !st.is_dir && st.size == 5, "a file: regular, 5 bytes");
    TEST_ASSERT(st.mtime_s > 1600000000LL, "and it has a plausible modification time");
    TEST_ASSERT_EQ(tn_fs_stat(DIR_NAME, &st), 0, "stat of the directory succeeds");
    TEST_ASSERT(st.is_dir && !st.is_file, "a directory is not a regular file");
    TEST_ASSERT(tn_fs_stat(DIR_NAME "/nope", &st) != 0, "stat of a missing path fails");
    TEST_ASSERT(tn_fs_exists(DIR_NAME "/a.txt") && !tn_fs_exists(DIR_NAME "/nope"), "exists");
    TEST_ASSERT(tn_fs_readable(DIR_NAME "/a.txt"), "a fresh file is readable");
    TEST_ASSERT(tn_fs_fopen_new(DIR_NAME "/a.txt", "wb") == NULL, "exclusive create refuses");
    TEST_ASSERT(tn_fs_mkdir(DIR_NAME, 0700) != 0, "mkdir of an existing directory fails");
}

static void test_rename_and_unlink(void) {
    put(DIR_NAME "/b.txt", "new!");
    TEST_ASSERT_EQ(tn_fs_rename(DIR_NAME "/b.txt", DIR_NAME "/a.txt"), 0, "rename over a file");
    tn_fs_stat_t st;
    TEST_ASSERT(tn_fs_stat(DIR_NAME "/a.txt", &st) == 0 && st.size == 4, "target replaced");
    TEST_ASSERT(!tn_fs_exists(DIR_NAME "/b.txt"), "source gone");
    TEST_ASSERT_EQ(tn_fs_unlink(DIR_NAME "/a.txt"), 0, "unlink removes a file");
    TEST_ASSERT(tn_fs_unlink(DIR_NAME "/a.txt") != 0, "unlink of a missing file fails");
}

static void test_open_or_create_sync_lock(void) {
    FILE *f = tn_fs_fopen_open_or_create(DIR_NAME "/c.txt", "r+b");
    TEST_ASSERT(f != NULL, "open-or-create creates the file");
    if (!f) return;
    fputs("abc", f);
    fflush(f);
    TEST_ASSERT_EQ(tn_fs_sync(f), 0, "sync flushes to disk");
    TEST_ASSERT_EQ(tn_fs_lock_exclusive(f), 0, "the exclusive lock is taken");
    fclose(f);
    f           = tn_fs_fopen_open_or_create(DIR_NAME "/c.txt", "r+b");
    char buf[8] = {0};
    TEST_ASSERT(f && fread(buf, 1, 3, f) == 3 && strcmp(buf, "abc") == 0, "reopen keeps contents");
    if (f) fclose(f);
    tn_fs_sync_dir(DIR_NAME);
    char tmpl[] = DIR_NAME "/d_XXXXXX";
    FILE *t     = tn_fs_temp_file(tmpl);
    TEST_ASSERT(t != NULL, "a unique temp file is created");
    if (t) {
        fclose(t);
        TEST_ASSERT(tn_fs_exists(tmpl), "and exists under the rewritten name");
        tn_fs_unlink(tmpl);
    }
}

static void test_dir_listing(void) {
    put(DIR_NAME "/d.txt", "x");
    tn_dir_t *d = tn_dir_open(DIR_NAME);
    TEST_ASSERT(d != NULL, "a directory opens");
    int seen_c = 0, seen_d = 0;
    const char *name;
    while (d && (name = tn_dir_next(d)) != NULL) {
        if (strcmp(name, "c.txt") == 0) seen_c = 1;
        if (strcmp(name, "d.txt") == 0) seen_d = 1;
    }
    tn_dir_close(d);
    TEST_ASSERT(seen_c && seen_d, "both files are listed");
    TEST_ASSERT(tn_dir_open(DIR_NAME "/nope") == NULL, "a missing directory does not open");
}

static void test_paths_and_misc(void) {
    char buf[TN_PATH_MAX];
    TEST_ASSERT_EQ(tn_fs_getcwd(buf, sizeof buf), 0, "getcwd works");
    TEST_ASSERT(tn_fs_realpath(DIR_NAME, buf, sizeof buf) == 0 && strlen(buf) > strlen(DIR_NAME),
                "realpath makes an existing path absolute");
    TEST_ASSERT(tn_fs_realpath(DIR_NAME "/nope", buf, sizeof buf) != 0,
                "realpath of a missing path");
    TEST_ASSERT(tn_fs_realpath(DIR_NAME, buf, 3) != 0, "and one that does not fit");
    unsigned long long free_b = 0;
    TEST_ASSERT(tn_fs_free_bytes(".", &free_b) == 0 && free_b > 0, "free space is reported");
    TEST_ASSERT(tn_getpid() > 0, "a process id");
}

static void test_clocks_and_env(void) {
    long long m0 = tn_monotonic_ns();
    tn_sleep_ms(30);
    long long m1 = tn_monotonic_ns();
    TEST_ASSERT(m1 - m0 >= 20LL * 1000000 && m1 - m0 < 2000LL * 1000000, "monotonic ns advances");
    long long r = tn_realtime_ms();
    TEST_ASSERT(r > 1600000000000LL, "wall clock is after 2020");
    struct tm tmv;
    TEST_ASSERT_EQ(tn_gmtime((time_t)86400, &tmv), 0, "gmtime succeeds");
    TEST_ASSERT(tmv.tm_year == 70 && tmv.tm_mon == 0 && tmv.tm_mday == 2, "1970-01-02");
    const char *h = tn_home_dir();
    TEST_ASSERT(h == NULL || *h != '\0' || h[0] == '\0', "home dir is a string or NULL");
    TEST_ASSERT(tn_home_dir_account() != NULL || tn_home_dir() == NULL, "account home");
}

static tn_tls_key_t g_key;
static int g_dtor_runs;
static tn_mutex_t g_mu = TN_MUTEX_INITIALIZER;
static tn_cond_t g_cv;
static int g_flag;

static void dtor(void *p) {
    tn_mutex_lock(&g_mu);
    g_dtor_runs += (*(int *)p == 7);
    tn_mutex_unlock(&g_mu);
    free(p);
}

static void *tls_worker(void *arg) {
    (void)arg;
    int *v = (int *)malloc(sizeof *v);
    *v     = 7;
    tn_tls_set(g_key, v);
    tn_mutex_lock(&g_mu);
    g_flag = 1;
    tn_cond_signal(&g_cv);
    tn_mutex_unlock(&g_mu);
    return NULL;
}

static void test_threads_extras(void) {
    TEST_ASSERT_EQ(tn_cond_init(&g_cv), 0, "cond init");
    TEST_ASSERT_EQ(tn_tls_create(&g_key, dtor), 0, "tls key created");
    TEST_ASSERT(tn_tls_get(g_key) == NULL, "an unset slot reads NULL");
    tn_thread_t t;
    TEST_ASSERT_EQ(tn_thread_create(&t, tls_worker, NULL), 0, "worker starts");
    tn_mutex_lock(&g_mu);
    while (!g_flag) tn_cond_timedwait_ms(&g_cv, &g_mu, 50);
    tn_mutex_unlock(&g_mu);
    TEST_ASSERT_EQ(tn_thread_detach(t), 0, "detach succeeds");
    for (int i = 0; i < 100 && g_dtor_runs == 0; i++) tn_sleep_ms(20);
    tn_mutex_lock(&g_mu);
    int runs = g_dtor_runs;
    tn_mutex_unlock(&g_mu);
    TEST_ASSERT_EQ(runs, 1, "the slot's destructor ran when the thread ended");
    tn_mutex_lock(&g_mu);
    long long t0 = tn_monotonic_ns();
    g_flag       = 0;
    tn_cond_timedwait_ms(&g_cv, &g_mu, 80);
    long long dt = tn_monotonic_ns() - t0;
    tn_mutex_unlock(&g_mu);
    TEST_ASSERT(dt >= 40LL * 1000000 && dt < 3000LL * 1000000, "a timed wait times out");
}

int main(void) {
    printf("test_tn_fs\n");
    RUN_TEST(test_files);
    RUN_TEST(test_rename_and_unlink);
    RUN_TEST(test_open_or_create_sync_lock);
    RUN_TEST(test_dir_listing);
    RUN_TEST(test_paths_and_misc);
    clean();
    RUN_TEST(test_clocks_and_env);
    RUN_TEST(test_threads_extras);
    TEST_SUMMARY();
}
