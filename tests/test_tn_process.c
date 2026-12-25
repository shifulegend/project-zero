/*
 * tests/test_tn_process.c -- the platform process layer (include/platform/tn_process.h). The
 * same file builds against the POSIX forwards and the Windows implementation (cross-built with
 * MinGW-w64 and run under wine, tools/check_win32_cross.sh). It starts itself as the child
 * ("child <mode>"), so it needs no program from the host: stdout and stderr land in one pipe,
 * the exit code arrives, the child's environment is exactly the one given, awkward arguments
 * (blanks, quotes, trailing backslashes) arrive unchanged, a long output streams through a
 * small buffer, a sleeping child is killed and reaped, and a missing executable reads as exit
 * 127 with no output (what cmd_exec relies on).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform/tn_process.h"
#include "platform/tn_sys.h"
#include "test_harness.h"

#define BIG_BYTES (300 * 1024)
#define OUT_CAP 4096

static const char *g_self;

/* ── the child side ──────────────────────────────────────────────────────────────────── */

static int child_main(int argc, char **argv) {
    const char *mode = argv[2];
    if (strcmp(mode, "echo") == 0) {
        fputs("out-line\n", stdout);
        fflush(stdout);
        fputs("err-line\n", stderr);
        fflush(stderr);
        return 7;
    }
    if (strcmp(mode, "args") == 0) {
        for (int i = 3; i < argc; i++) printf("[%s]\n", argv[i]);
        return 0;
    }
    if (strcmp(mode, "env") == 0) {
        const char *v = getenv("TN_TEST_VAR");
        printf("var=%s other=%s\n", v ? v : "(unset)", getenv("TN_TEST_OTHER") ? "set" : "unset");
        return 0;
    }
    if (strcmp(mode, "sleep") == 0) {
        tn_sleep_ms(60 * 1000);
        return 0;
    }
    if (strcmp(mode, "big") == 0) {
        char line[1024];
        memset(line, 'x', sizeof line - 1);
        line[sizeof line - 1] = '\n';
        for (int i = 0; i < BIG_BYTES / (int)sizeof line; i++) fwrite(line, 1, sizeof line, stdout);
        return 0;
    }
    return 2;
}

/* ── the parent side ─────────────────────────────────────────────────────────────────── */

/* Runs the child, reads until end of output, waits. Returns the exit code (-2: no spawn). */
static int run(char *const argv[], char *const envp[], char *out, size_t cap, size_t *len) {
    tn_proc_spec_t spec = {g_self, argv, envp, 0, 0, 0};
    tn_proc_t p;
    *len = 0;
    if (tn_proc_spawn(&p, &spec) != 0) return -2;
    for (;;) {
        long r = tn_proc_read(&p, out + *len, cap - 1 - *len, 100);
        if (r > 0) *len += (size_t)r;
        if (r == 0) break;
    }
    int code = -3;
    tn_proc_wait(&p, &code);
    tn_proc_close(&p);
    out[*len] = '\0';
    /* A Windows child writes text-mode "\r\n": compare with "\n" only. */
    size_t w = 0;
    for (size_t i = 0; i < *len; i++)
        if (out[i] != '\r') out[w++] = out[i];
    out[w] = '\0';
    *len   = w;
    return code;
}

static void test_exit_code_and_both_streams(void) {
    char out[OUT_CAP];
    size_t n;
    char *argv[] = {(char *)g_self, "child", "echo", NULL};
    int code     = run(argv, NULL, out, sizeof out, &n);
    TEST_ASSERT_EQ(code, 7, "the child's exit code arrives");
    TEST_ASSERT(strstr(out, "out-line") != NULL, "stdout is captured");
    TEST_ASSERT(strstr(out, "err-line") != NULL, "stderr lands in the same pipe");
}

static void test_arguments_arrive_unchanged(void) {
    char out[OUT_CAP];
    size_t n;
    char *argv[] = {(char *)g_self, "child",  "args",      "plain", "with space", "say \"hi\"", "",
                    "trail\\",      "a\\\"b", "tab\there", NULL};
    int code     = run(argv, NULL, out, sizeof out, &n);
    TEST_ASSERT_EQ(code, 0, "args child exits 0");
    const char *want =
        "[plain]\n[with space]\n[say \"hi\"]\n[]\n[trail\\]\n[a\\\"b]\n[tab\there]\n";
    TEST_ASSERT(strstr(out, want) != NULL, "blanks, quotes and backslashes survive");
}

static void test_environment_is_exactly_the_given_one(void) {
    char out[OUT_CAP];
    size_t n;
    char *argv[] = {(char *)g_self, "child", "env", NULL};
    char *envp[] = {"TN_TEST_VAR=hello", NULL};
#if TN_POSIX
    setenv("TN_TEST_OTHER", "1", 1); /* set here, must not reach the child */
#endif
    int code = run(argv, envp, out, sizeof out, &n);
    TEST_ASSERT_EQ(code, 0, "env child exits 0");
    TEST_ASSERT(strstr(out, "var=hello other=unset") != NULL,
                "the child sees the given variable and nothing of ours");
}

static void test_long_output_streams(void) {
    char out[OUT_CAP];
    char *argv[]        = {(char *)g_self, "child", "big", NULL};
    tn_proc_spec_t spec = {g_self, argv, NULL, 0, 0, 0};
    tn_proc_t p;
    TEST_ASSERT_EQ(tn_proc_spawn(&p, &spec), 0, "spawn");
    size_t total = 0;
    for (;;) {
        long r = tn_proc_read(&p, out, sizeof out, 100);
        if (r > 0) total += (size_t)r;
        if (r == 0) break;
    }
    int code = -3;
    tn_proc_wait(&p, &code);
    tn_proc_close(&p);
    TEST_ASSERT_EQ(code, 0, "big child exits 0");
    TEST_ASSERT(total >= BIG_BYTES, "every byte of a long output is read");
}

static void test_kill_a_sleeping_child(void) {
    char *argv[]        = {(char *)g_self, "child", "sleep", NULL};
    tn_proc_spec_t spec = {g_self, argv, NULL, 0, 0, 0};
    tn_proc_t p;
    TEST_ASSERT_EQ(tn_proc_spawn(&p, &spec), 0, "spawn");
    char buf[16];
    TEST_ASSERT_EQ(tn_proc_read(&p, buf, sizeof buf, 50), TN_PROC_NODATA,
                   "a silent child yields no data within the wait");
    int code = 12345;
    TEST_ASSERT(!tn_proc_try_wait(&p, &code), "it is still running");
    tn_proc_kill_wait(&p, &code);
    TEST_ASSERT(code != 12345, "kill_wait reaps it and reports a status");
    TEST_ASSERT_EQ(tn_proc_read(&p, buf, sizeof buf, 100), 0, "its output then ends");
    tn_proc_close(&p);
}

static void test_missing_executable_reads_as_127(void) {
    char *argv[]        = {"nothing", NULL};
    tn_proc_spec_t spec = {NULL, argv, NULL, 0, 0, 0};
    tn_proc_t p;
    TEST_ASSERT_EQ(tn_proc_spawn(&p, &spec), 0, "spawn without an executable still succeeds");
    char buf[16];
    TEST_ASSERT_EQ(tn_proc_read(&p, buf, sizeof buf, 100), 0, "no output, then the end");
    int code = -3;
    tn_proc_wait(&p, &code);
    TEST_ASSERT_EQ(code, 127, "it reads as exit code 127");
    tn_proc_close(&p);
}

int main(int argc, char **argv) {
    if (argc > 2 && strcmp(argv[1], "child") == 0) return child_main(argc, argv);
    g_self = argv[0];
    printf("test_tn_process\n");
    RUN_TEST(test_exit_code_and_both_streams);
    RUN_TEST(test_arguments_arrive_unchanged);
    RUN_TEST(test_environment_is_exactly_the_given_one);
    RUN_TEST(test_long_output_streams);
    RUN_TEST(test_kill_a_sleeping_child);
    RUN_TEST(test_missing_executable_reads_as_127);
    TEST_SUMMARY();
}
