/*
 * tests/test_session_meta.c -- metadata-only commands (--plan-layers, --watermark-detect) run on
 * the model's header (and tokenizer), not on a loaded engine (issue #126). The model here is a
 * native header with no weights at all: a command that tried to map weights, build a
 * run state or start the thread pool could not succeed on it.
 */
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include "cli/args.h"
#include "cli/session.h"
#include "core/config.h"
#include "core/platform.h"
#include "memory/mapped_file.h"
#include "test_harness.h"

#define PAD_MB 32
static char g_model[64];

/* magic, version and the 10 config ints (dim, hidden, layers, heads, kv heads, vocab, seq, act,
 * rope_theta, scale_mode), then PAD_MB of zeros standing in for the weights. */
static void write_header_only_model(int n_layers) {
    unsigned char b[8 + sizeof(Config)];
    memset(b, 0, sizeof(b));
    tn_u32 magic = TN_MAGIC, version = TN_VERSION;
    int cfg[10] = {64, 128, n_layers, 4, 4, 100, 32, 0, 0, 0};
    float theta = 10000.0f;
    memcpy(b, &magic, 4);
    memcpy(b + 4, &version, 4);
    memcpy(cfg + 8, &theta, 4);
    memcpy(b + 8, cfg, sizeof(cfg));
    FILE *f = fopen(g_model, "wb");
    if (!f) return;
    fwrite(b, 1, sizeof(b), f);
    static unsigned char pad[1 << 20]; /* "weights" the command must never read */
    for (int i = 0; i < PAD_MB; i++) fwrite(pad, 1, sizeof(pad), f);
    fclose(f);
}

/* Resident set in bytes from /proc/self/statm; -1 where there is no procfs. */
static long rss_bytes(void) {
    long size = 0, resident = -1;
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return -1;
    if (fscanf(f, "%ld %ld", &size, &resident) != 2) resident = -1;
    fclose(f);
    return resident < 0 ? -1 : resident * sysconf(_SC_PAGESIZE);
}

static int run_meta(PzSession *ses, const char *flag, const char *value) {
    char *argv[] = {"pz", "--model", g_model, (char *)flag, (char *)value};
    memset(ses, 0, sizeof(*ses));
    TEST_ASSERT_EQ(parse_args(&ses->args, 5, argv), TN_OK, "parses");
    return session_metadata_command(ses);
}

/* Peak resident set (KiB) over every child waited for so far, after one more that runs
 * `--plan-layers` on the padded model, or does nothing when `idle`. Run the idle child first: the
 * difference is what the command itself made resident. */
static long child_peak_kb(int idle) {
    pid_t pid = fork();
    if (pid == 0) {
        static PzSession ses; /* 4 MB: kept off the stack, and touched by both children */
        memset(&ses, 1, sizeof(ses));
        if (!idle) run_meta(&ses, "--plan-layers", "4,4");
        _exit(0);
    }
    int status = 0;
    struct rusage ru;
    waitpid(pid, &status, 0);
    getrusage(RUSAGE_CHILDREN, &ru);
    return ru.ru_maxrss;
}

static void test_plan_layers_needs_only_the_header(void) {
    PzSession ses;
    int rc = run_meta(&ses, "--plan-layers", "4,4");
    TEST_ASSERT_EQ(rc, 0, "the plan is printed and the run ends with status 0");
    TEST_ASSERT_EQ(ses.exit_code, 0, "no error recorded");
    TEST_ASSERT(ses.s == NULL, "no run state (KV cache) was built");
    TEST_ASSERT(ses.tp == NULL, "no thread pool was started");
    TEST_ASSERT(ses.gguf_store == NULL && ses.mf.data == NULL, "nothing is left mapped");
    long idle_kb   = child_peak_kb(1);
    long growth_kb = child_peak_kb(0) - idle_kb;
    TEST_ASSERT(growth_kb < 4 * 1024, "the 32 MiB of weights were not read");
}

/* mapped_file_open() pre-faults the whole file; the lazy open must leave it on disk. */
static void test_lazy_open_does_not_prefault(void) {
    enum { MB = 1 << 20, FILE_MB = 48 };
    char path[64];
    snprintf(path, sizeof(path), "/tmp/pz_lazy_%d.bin", (int)getpid());
    FILE *f = fopen(path, "wb");
    static unsigned char chunk[MB];
    for (int i = 0; f && i < FILE_MB; i++) fwrite(chunk, 1, sizeof(chunk), f);
    if (f) fclose(f);
    if (rss_bytes() < 0) {
        remove(path);
        return; /* no procfs: nothing to measure */
    }
    MappedFile lazy, full;
    long before = rss_bytes();
    TEST_ASSERT_EQ(mapped_file_open_lazy(&lazy, path), TN_OK, "lazy open");
    long lazy_growth = rss_bytes() - before;
    TEST_ASSERT(lazy_growth < 4L * MB, "the lazy open reads no pages");
    mapped_file_close(&lazy);
    before = rss_bytes();
    TEST_ASSERT_EQ(mapped_file_open(&full, path), TN_OK, "open");
    TEST_ASSERT(rss_bytes() - before > 16L * MB, "the normal open pre-faults the file");
    mapped_file_close(&full);
    remove(path);
}

static void test_other_modes_are_not_metadata_commands(void) {
    PzSession ses;
    TEST_ASSERT_EQ(run_meta(&ses, "--prompt", "hi"), -1, "a generation run is not one");
}

/* --self-check and --perplexity were always run in preference to --watermark-detect, which
 * needs the engine for them; only --plan-layers outranks them. */
static void test_precedence_is_kept(void) {
    static PzSession ses;
    char *a1[] = {"pz", "--model", g_model, "--self-check", "--watermark-detect", "x"};
    memset(&ses, 0, sizeof(ses));
    TEST_ASSERT_EQ(parse_args(&ses.args, 6, a1), TN_OK, "parses");
    TEST_ASSERT_EQ(session_metadata_command(&ses), -1, "--self-check wins over --watermark-detect");
    char *a2[] = {"pz", "--model", g_model, "--perplexity", g_model, "--watermark-detect", "x"};
    memset(&ses, 0, sizeof(ses));
    TEST_ASSERT_EQ(parse_args(&ses.args, 7, a2), TN_OK, "parses");
    TEST_ASSERT_EQ(session_metadata_command(&ses), -1, "--perplexity wins over --watermark-detect");
}

int main(void) {
    snprintf(g_model, sizeof(g_model), "/tmp/pz_meta_%d.bin", (int)getpid());
    write_header_only_model(8);
    printf("=== Session Metadata Tests ===\n");
    RUN_TEST(test_plan_layers_needs_only_the_header);
    RUN_TEST(test_lazy_open_does_not_prefault);
    RUN_TEST(test_precedence_is_kept);
    RUN_TEST(test_other_modes_are_not_metadata_commands);
    remove(g_model);
    TEST_SUMMARY();
}
