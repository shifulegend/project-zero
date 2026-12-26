/*
 * tests/test_agent_tail_golden.c — exec_policy_allows_args (path_arg_is_safe and the symlink
 * check inside it), ti_process_piece and user_approval_prompt over generated inputs, hashed as
 * return values and output bytes. Policy cases run inside a scratch directory holding a file, a
 * subdirectory and symlinks that stay inside, point outside, dangle or loop; tag cases feed the
 * parser pieces cut at every kind of boundary; prompt cases set stdin and stdout to files and run
 * every auto-approve value and answer line. Constants were recorded from the functions before
 * they were split into helpers. PZ_GOLDEN_PRINT=1 prints the current hashes.
 */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "agent/agent_loop.h"
#include "agent/cmd_exec.h"
#include "agent/tool_interceptor.h"
#include "test_harness.h"

static uint64_t g_hash;
static uint64_t g_rng;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_int(long long v) {
    mix(&v, sizeof v);
}
static void mix_str(const char *s) {
    mix(s, strlen(s) + 1);
}
static void start(void) {
    g_hash = 0xcbf29ce484222325ull;
    g_rng  = 0xabcdef12ULL;
}
static uint32_t rnd(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(g_rng >> 33);
}

/* Enters a fresh scratch directory (remembering the old one in `saved`) and fills it. */
static int enter_fixture(char *saved, size_t n) {
    char dir[] = "/tmp/pz_agent_golden_XXXXXX";
    if (!getcwd(saved, n) || !mkdtemp(dir) || chdir(dir) != 0) return 0;
    FILE *f = fopen("file.txt", "w");
    if (f) fclose(f);
    (void)mkdir("sub", 0700);
    (void)symlink("file.txt", "inlink");
    (void)symlink("/etc/passwd", "escape");
    (void)symlink("..", "up");
    (void)symlink("nowhere/at/all", "dangling");
    (void)symlink("loop", "loop");
    (void)symlink("sub", "sublink");
    return 1;
}

static uint64_t run_policy(void) {
    start();
    char saved[4096];
    if (!enter_fixture(saved, sizeof saved)) return 0;
    static const char *frags[] = {"file.txt",
                                  "sub",
                                  "inlink",
                                  "escape",
                                  "up",
                                  "dangling",
                                  "loop",
                                  "sublink",
                                  "..",
                                  ".",
                                  "...",
                                  "a..b",
                                  "/",
                                  "~",
                                  "-l",
                                  "-",
                                  "+%Y",
                                  "+",
                                  "",
                                  "x/..",
                                  "../x",
                                  "sub/..",
                                  "sub/../file.txt",
                                  "./file.txt",
                                  "sub/",
                                  "..a",
                                  "a/..b/c",
                                  "/etc",
                                  "~/x"};
    static const char *cmds[]  = {"cat", "ls", "date", "echo", "rm", "pwd", "git", "cat "};
    const int nf = (int)(sizeof frags / sizeof *frags), nc = (int)(sizeof cmds / sizeof *cmds);
    for (int i = 0; i < 6000; i++) {
        char *argv[6];
        int n   = (int)(rnd() % 4);
        argv[0] = (char *)cmds[rnd() % (unsigned)nc];
        for (int j = 1; j <= n; j++) argv[j] = (char *)frags[rnd() % (unsigned)nf];
        argv[n + 1] = NULL;
        mix_int(exec_policy_allows_args(argv));
    }
    for (int i = 0; i < nf; i++)
        for (int c = 0; c < 3; c++) {
            char *argv[3] = {(char *)cmds[c], (char *)frags[i], NULL};
            mix_int(exec_policy_allows_args(argv));
        }
    char *empty[] = {NULL};
    mix_int(exec_policy_allows_args(NULL));
    mix_int(exec_policy_allows_args(empty));
    /* a removed working directory fails closed */
    char *cat_file[] = {(char *)"cat", (char *)"file.txt", NULL};
    mix_int(exec_policy_allows_args(cat_file));
    if (chdir(saved) != 0) return 0;
    if (system("rm -rf /tmp/pz_agent_golden_* >/dev/null 2>&1") != 0) return 0;
    return g_hash;
}

static uint64_t run_tags(void) {
    start();
    static const char *pieces[] = {"<exec>",
                                   "</exec>",
                                   "<think>",
                                   "</think>",
                                   "<save_memory>",
                                   "</save_memory>",
                                   "<search_memory>",
                                   "</search_memory>",
                                   "<result>",
                                   "</result>",
                                   "<",
                                   "exec",
                                   ">",
                                   "</",
                                   "x",
                                   "ls -l",
                                   "",
                                   "\n",
                                   "<exec>a</exec>",
                                   "</exec><think>",
                                   "<think>t</thi",
                                   "nk>",
                                   "<result>r</res",
                                   "ult>",
                                   "<save_memory>m</save_memory><exec>c</exec>"};
    const int np                = (int)(sizeof pieces / sizeof *pieces);
    TiParser p;
    for (int run = 0; run < 400; run++) {
        ti_init(&p);
        int steps = 3 + (int)(rnd() % 12);
        for (int st = 0; st < steps; st++) {
            char out[40];
            memset(out, 'Z', sizeof out);
            size_t cap        = (rnd() % 5 == 0) ? 0 : (size_t)(rnd() % 3 == 0 ? 6 : sizeof out);
            const char *piece = (rnd() % 20 == 0) ? NULL : pieces[rnd() % (unsigned)np];
            int tag           = ti_process_piece(&p, piece, (rnd() % 11 == 0) ? NULL : out, cap);
            mix_int(tag);
            mix(out, sizeof out);
            mix_int((long long)p.pos);
            mix(p.buffer, p.pos + 1);
        }
        if (run % 7 == 0) ti_reset(&p);
    }
    /* a piece larger than the buffer */
    char big[8192];
    memset(big, 'q', sizeof big - 1);
    big[sizeof big - 1] = '\0';
    ti_init(&p);
    mix_int(ti_process_piece(&p, big, NULL, 0));
    mix_int((long long)p.pos);
    mix_int(ti_process_piece(&p, "<tool_call>", NULL, 0));
    return g_hash;
}

static uint64_t run_prompt(void) {
    start();
    static const char *envs[]   = {NULL, "",   "1", "0",     "yes", "Y", "true",
                                   "T",  "no", "n", "false", "x1",  " y"};
    static const char *inputs[] = {"",        "y\n", "Y\n",  "n\n", "\n",     "yes\nmore\n", "yy",
                                   "no\ny\n", "y",   " y\n", "N\n", "q\ny\n", "Y\r\n"};
    char in_path[]              = "/tmp/pz_approval_in_XXXXXX";
    char out_path[]             = "/tmp/pz_approval_out_XXXXXX";
    int in_fd = mkstemp(in_path), out_fd = mkstemp(out_path);
    if (in_fd < 0 || out_fd < 0) return 0;
    close(in_fd);
    fflush(stdout);
    int saved_out = dup(1), saved_in = dup(0);
    for (size_t e = 0; e < sizeof envs / sizeof *envs; e++)
        for (size_t i = 0; i < sizeof inputs / sizeof *inputs; i++) {
            FILE *f = fopen(in_path, "w");
            fputs(inputs[i], f);
            fclose(f);
            if (!freopen(in_path, "r", stdin)) return 0;
            fflush(stdout);
            ftruncate(out_fd, 0);
            lseek(out_fd, 0, SEEK_SET);
            dup2(out_fd, 1);
            if (envs[e])
                setenv("PROJECT_ZERO_AGENT_AUTO_APPROVE", envs[e], 1);
            else
                unsetenv("PROJECT_ZERO_AGENT_AUTO_APPROVE");
            int r = user_approval_prompt("ls -l");
            int s = user_approval_prompt(NULL);
            fflush(stdout);
            dup2(saved_out, 1);
            mix_int(r);
            mix_int(s);
            char buf[512];
            lseek(out_fd, 0, SEEK_SET);
            ssize_t n          = read(out_fd, buf, sizeof buf - 1);
            buf[n < 0 ? 0 : n] = '\0';
            mix_str(buf);
            /* what is left unread on stdin */
            int rest = getchar();
            mix_int(rest);
            clearerr(stdin);
        }
    dup2(saved_in, 0);
    close(saved_out);
    close(saved_in);
    unsetenv("PROJECT_ZERO_AGENT_AUTO_APPROVE");
    unlink(in_path);
    unlink(out_path);
    close(out_fd);
    return g_hash;
}

static void check(const char *name, uint64_t got, uint64_t want) {
    if (getenv("PZ_GOLDEN_PRINT")) {
        printf("%s 0x%016llxULL\n", name, (unsigned long long)got);
        return;
    }
    TEST_ASSERT(got == want, name);
}

int main(void) {
    check("policy", run_policy(), 0x7d432aa9766908e4ULL);
    check("tags", run_tags(), 0x9af189027ff3e3e4ULL);
    check("prompt", run_prompt(), 0xac89ce7fa5f30f20ULL);
    TEST_SUMMARY();
}
