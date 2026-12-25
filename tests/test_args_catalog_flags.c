/*
 * tests/test_args_catalog_flags.c — the model-list refresh flags of parse_args(): defaults,
 * --catalog-interval over its range edges, --catalog-url over the https / loopback rules and
 * --no-catalog-refresh. Direct assertions; the golden files only pin the hash of the lot.
 */
#include <stdio.h>
#include <string.h>

#include "cli/args.h"
#include "test_harness.h"

static int parse2(CliArgs *a, const char *flag, const char *value) {
    char *av[6] = {"pz", "--model", "m.gguf", (char *)flag, (char *)value, NULL};
    memset(a, 0, sizeof *a);
    return (int)parse_args(a, value ? 5 : 4, av);
}

static void test_defaults(void) {
    CliArgs a;
    char *av[4] = {"pz", "--model", "m.gguf", NULL};
    memset(&a, 0, sizeof a);
    TEST_ASSERT_EQ((int)parse_args(&a, 3, av), 0, "no flags parse");
    TEST_ASSERT_EQ(a.update.no_catalog_refresh, 0, "refresh is on by default");
    TEST_ASSERT(a.update.catalog_url == NULL, "no URL override by default");
    TEST_ASSERT_EQ(a.update.catalog_interval_h, -1, "-1 = not set (24 h applies)");
}

static void test_interval(void) {
    CliArgs a;
    TEST_ASSERT_EQ(parse2(&a, "--catalog-interval", "1"), 0, "1 h is the lowest");
    TEST_ASSERT_EQ(a.update.catalog_interval_h, 1, "stored");
    TEST_ASSERT_EQ(parse2(&a, "--catalog-interval", "8760"), 0, "a year is the highest");
    TEST_ASSERT_EQ(a.update.catalog_interval_h, 8760, "stored");
    TEST_ASSERT(parse2(&a, "--catalog-interval", "0") != 0, "0 is refused");
    TEST_ASSERT(parse2(&a, "--catalog-interval", "8761") != 0, "8761 is refused");
    TEST_ASSERT(parse2(&a, "--catalog-interval", "abc") != 0, "words are refused");
    TEST_ASSERT(parse2(&a, "--catalog-interval", "-3") != 0, "negatives are refused");
    TEST_ASSERT(parse2(&a, "--catalog-interval", NULL) != 0, "a missing value is refused");
}

static void test_url(void) {
    CliArgs a;
    TEST_ASSERT_EQ(parse2(&a, "--catalog-url", "https://example.org/c.json"), 0, "https");
    TEST_ASSERT(a.update.catalog_url &&
                    strcmp(a.update.catalog_url, "https://example.org/c.json") == 0,
                "stored");
    TEST_ASSERT_EQ(parse2(&a, "--catalog-url", "http://127.0.0.1:8080/c.json"), 0, "loopback http");
    TEST_ASSERT(parse2(&a, "--catalog-url", "http://example.org/c.json") != 0, "http elsewhere");
    TEST_ASSERT(parse2(&a, "--catalog-url", "ftp://example.org/c.json") != 0, "other schemes");
    TEST_ASSERT(parse2(&a, "--catalog-url", "file:///etc/passwd") != 0, "file:");
    TEST_ASSERT(parse2(&a, "--catalog-url", "") != 0, "empty");
}

static void test_switch(void) {
    CliArgs a;
    TEST_ASSERT_EQ(parse2(&a, "--no-catalog-refresh", NULL), 0, "the switch parses");
    TEST_ASSERT_EQ(a.update.no_catalog_refresh, 1, "and is set");
}

int main(void) {
    printf("=== args catalog flags ===\n");
    RUN_TEST(test_defaults);
    RUN_TEST(test_interval);
    RUN_TEST(test_url);
    RUN_TEST(test_switch);
    TEST_SUMMARY();
}
