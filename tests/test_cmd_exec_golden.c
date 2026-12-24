/*
 * tests/test_cmd_exec_golden.c -- execute_command before and after it moved onto the platform
 * process layer (platform/tn_process.h, Windows port phase 2, issue #92). Every field the
 * caller sees (exit code, timeout flag, captured length, and the captured bytes where they are
 * the same on every host) over the cases below is hashed; the hash was recorded with the
 * original fork/pipe/select/waitpid implementation on gcc and clang. POSIX only: the
 * allow-listed commands live in /bin and /usr/bin.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "agent/cmd_exec.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x082cb0d9f8e785a8ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_int(long v) {
    mix(&v, sizeof v);
}

/* Runs one command; `exact` 1: the output bytes are the same on every host, 0: only their
 * count is hashed, -1: neither. */
static void run_case(char *const argv[], int timeout, size_t cap, int exact, int null_buf) {
    char out[512];
    memset(out, 0, sizeof out);
    ExecResult r = execute_command(argv, timeout, null_buf ? NULL : out, null_buf ? 0 : cap);
    if (getenv("GOLDEN_VERBOSE"))
        printf("  %s: exit %d timed_out %d len %zu\n", argv[0] ? argv[0] : "(none)", r.exit_code,
               r.timed_out, r.stdout_len);
    mix_int(r.exit_code);
    mix_int(r.timed_out);
    if (exact < 0) return; /* output differs between hosts: the exit code is all that is hashed */
    mix_int((long)r.stdout_len);
    if (!null_buf && cap > 0) {
        mix_int((long)strnlen(out, sizeof out));
        if (exact) mix(out, strnlen(out, sizeof out));
    }
}

static void test_commands(void) {
    char *echo[]   = {"echo", "hello", "world", NULL};
    char *echo0[]  = {"echo", NULL};
    char *rm[]     = {"rm", "-rf", "x", NULL};
    char *nols[]   = {"ls", "no_such_file_zz", NULL};
    char *nocat[]  = {"cat", "no_such_file_zz", NULL};
    char *abscat[] = {"cat", "/etc/hostname", NULL};
    char *pwd[]    = {"pwd", NULL};
    char *date[]   = {"date", "+%Y", NULL};
    char *setd[]   = {"date", "-s", "2000-01-01", NULL};
    char *id[]     = {"id", "-u", NULL};
    char *lsdir[]  = {"ls", "-1", "include/core/platform.h", NULL};
    char *emptyv[] = {NULL};

    run_case(echo, 2, 512, 1, 0);
    run_case(echo, 2, 4, 1, 0);   /* output larger than the buffer: truncated, child stopped */
    run_case(echo, 2, 7, 1, 0);   /* "hello " fits exactly minus NUL */
    run_case(echo, 2, 1, 1, 0);   /* no room for a byte */
    run_case(echo, 2, 12, 1, 0);  /* exactly "hello world\n" + NUL */
    run_case(echo, 0, 512, 1, 0); /* no timeout */
    run_case(echo, 2, 0, 1, 1);   /* NULL buffer */
    run_case(echo0, 2, 512, 1, 0);
    run_case(rm, 1, 512, 1, 0);
    run_case(nols, 2, 512, -1, 0);
    run_case(nocat, 2, 512, -1, 0);
    run_case(abscat, 2, 512, 1, 0);
    run_case(pwd, 2, 512, -1, 0);
    run_case(date, 2, 512, -1, 0);
    run_case(setd, 2, 512, 1, 0);
    run_case(id, 2, 512, -1, 0);
    run_case(lsdir, 2, 512, 1, 0);
    run_case(emptyv, 2, 512, 1, 0);
    ExecResult n = execute_command(NULL, 2, NULL, 0);
    mix_int(n.exit_code);
    mix_int(n.timed_out);
    mix_int((long)n.stdout_len);
}

int main(void) {
    printf("test_cmd_exec_golden\n");
    test_commands();
    printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "execute_command results match the recorded hash");
    TEST_SUMMARY();
}
