/*
 * tests/test_preflight.c -- args_preflight() refuses a contradictory or unreadable command line
 * before any model I/O (issue #125): cross-flag dependencies and every input file named by a
 * flag. Each case returns non-zero with a message naming the flag; a valid line returns 0.
 */
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "cli/args.h"
#include "cli/preflight.h"
#include "test_harness.h"

static char g_file[64];

/* parse_args() on `argv` (argc entries), then args_preflight(); the preflight result. */
static int preflight(int argc, char **argv) {
    static CliArgs args;
    memset(&args, 0, sizeof(args));
    if (parse_args(&args, argc, argv) != TN_OK) return -1;
    return args_preflight(&args);
}

/* Preflight of `pz --model <existing file> <args...>`; the argument list ends with NULL. */
static int run(const char *first, ...) {
    char *av[24] = {"pz", "--model", g_file};
    int n        = 3;
    va_list ap;
    va_start(ap, first);
    for (const char *a = first; a && n < 23; a = va_arg(ap, const char *)) av[n++] = (char *)a;
    va_end(ap);
    return preflight(n, av);
}
#define RUN(...) run(__VA_ARGS__, (const char *)NULL)

static void test_valid_line_passes(void) {
    TEST_ASSERT_EQ(RUN("--prompt", "hi"), 0, "an existing model and a prompt pass");
    TEST_ASSERT_EQ(RUN("--image", g_file, "--vision", g_file, "--proj", g_file), 0, "image ok");
    TEST_ASSERT_EQ(RUN("--server", "--cors", "--cors-origin", "http://a"), 0, "cors ok");
    TEST_ASSERT_EQ(RUN("--rpc-worker", "9000", "--layers", "0-4"), 0, "worker ok");
}

static void test_cross_flag_rules(void) {
    TEST_ASSERT(RUN("--image", g_file) > 0, "--image needs --vision and --proj");
    TEST_ASSERT(RUN("--image", g_file, "--vision", g_file) > 0, "--image needs --proj");
    TEST_ASSERT(RUN("--image", g_file, "--proj", g_file) > 0, "--image needs --vision");
    TEST_ASSERT(RUN("--server", "--cors-origin", "http://a") > 0, "--cors-origin needs --cors");
    TEST_ASSERT(RUN("--layers", "0-4") > 0, "--layers needs --rpc-worker");
    TEST_ASSERT(RUN("--rpc-worker", "9000") > 0, "--rpc-worker needs --layers");
    TEST_ASSERT(RUN("--rpc-worker", "9000", "--layers", "4-4") > 0, "empty layer range");
    TEST_ASSERT(RUN("--rpc-worker", "9000", "--layers", "x") > 0, "layer range syntax");
    TEST_ASSERT(RUN("--rpc-bind-all") > 0, "--rpc-bind-all needs --rpc-worker");
    TEST_ASSERT(RUN("--plan-layers", "4,x") > 0, "a node size that is no number");
    TEST_ASSERT(RUN("--plan-layers", ",") > 0, "empty node sizes");
    TEST_ASSERT(RUN("--plan-layers", "4,0") > 0, "a zero node size");
    TEST_ASSERT(RUN("--plan-layers", "1,2,3,4,5,6,7,8,9") > 0, "more nodes than the plan holds");
    TEST_ASSERT_EQ(RUN("--plan-layers", "16,8.5,8"), 0, "valid sizes pass");
    TEST_ASSERT(RUN("--remote-layers", "h:1@0-1", "--draft-model", g_file) > 0, "draft + remote");
}

static void test_missing_files(void) {
    static const char *const flags[] = {"--tokenizer", "--image", "--vision", "--proj", "--lora",
                                        "--draft-model", "--chat-template-file", "--perplexity",
                                        "--prm"};
    for (size_t i = 0; i < sizeof(flags) / sizeof(flags[0]); i++) {
        char *av[] = {"pz", "--model", g_file, (char *)flags[i], "/nonexistent/file", "--vision",
                      g_file, "--proj", g_file};
        int n = 5;
        if (strcmp(flags[i], "--image") == 0) n = 9;
        TEST_ASSERT(preflight(n, av) > 0, flags[i]);
    }
    char *none[] = {"pz", "--model", "/nonexistent/m.gguf"};
    TEST_ASSERT(preflight(3, none) > 0, "a missing model is refused");
    char *dir[] = {"pz", "--model", "/tmp"};
    TEST_ASSERT(preflight(3, dir) > 0, "a directory is not a model file");
}

static void test_no_model_commands(void) {
    char *v[] = {"pz", "--check-update"};
    TEST_ASSERT_EQ(preflight(2, v), 0, "--check-update needs no model");
}

int main(void) {
    snprintf(g_file, sizeof(g_file), "/tmp/pz_preflight_%d.bin", (int)getpid());
    FILE *f = fopen(g_file, "wb");
    if (f) {
        fputs("x", f);
        fclose(f);
    }
    printf("=== Preflight Tests ===\n");
    RUN_TEST(test_valid_line_passes);
    RUN_TEST(test_cross_flag_rules);
    RUN_TEST(test_missing_files);
    RUN_TEST(test_no_model_commands);
    remove(g_file);
    TEST_SUMMARY();
}
