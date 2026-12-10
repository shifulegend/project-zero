/*
 * tests/test_dist_plan_golden.c -- dist_plan_parse over generated node lists: hosts (empty, long,
 * with colons), ports (0, negative, 65535, 65536, text, trailing text, empty), layer ranges
 * (empty, reversed, negative, past the model, malformed, with spaces or extra dashes), missing or
 * repeated '@' and ':', one to DIST_MAX_NODES + 1 nodes, adjacent and overlapping ranges, empty
 * tokens, and specs longer than the 1,024-byte parse buffer, for model sizes 0 to 40. The hash
 * covers the return value and every byte of the resulting plan (including the partly filled
 * node a failing parse leaves behind), recorded from the parser before it was split into steps.
 * Print it with DIST_PLAN_GOLDEN_PRINT=1.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "distributed/dist_plan.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xebfd0881d5a93cedull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static unsigned long long g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static const char *const HOSTS[]  = {"a",          "127.0.0.1", "node-1.example", "",
                                     "::1",        "h:p",       "host name",      "x@y",
                                     "0123456789", "[fe80::1]"};
static const char *const PORTS[]  = {"1",   "9101", "65535", "65536", "0",           "-1",
                                     "abc", "12x",  "",      " 80",   "99999999999", "08"};
static const char *const RANGES[] = {
    "0-4", "4-8",   "0-1",  "1-1",   "5-4",  "-1-3",  "0-99",  "0-12",        "a-b",
    "1",   "1-2-3", " 1-2", "0- 4",  "3-30", "0-0",   "",      "-",           "2-",
    "-2",  "00-04", "8-12", "12-12", "0-40", "10-20", "20-30", "2147483647-1"};
static const int LAYERS[] = {0, 1, 4, 12, 30, 40};

#define COUNT(a) (sizeof(a) / sizeof *(a))

static int g_ok, g_total;

static void run_one(const char *spec, int n_layers) {
    DistPlan dp;
    memset(&dp, 0x5a, sizeof dp); /* the parser must not rely on the caller's contents */
    int rc = dist_plan_parse(&dp, spec, n_layers);
    mix(&rc, sizeof rc);
    mix(&dp, sizeof dp);
    g_total++;
    g_ok += rc == 0;
}

/* One node "host:port@range" built from random picks. */
static void node(char *out, size_t cap) {
    const char *h = HOSTS[rnd(COUNT(HOSTS))]; /* one rnd() per statement: argument order varies */
    const char *p = PORTS[rnd(COUNT(PORTS))];
    const char *r = RANGES[rnd(COUNT(RANGES))];
    snprintf(out, cap, "%s:%s@%s", h, p, r);
}

/* Every host x port x range once. */
static void all_triples(int n_layers) {
    char spec[512];
    for (size_t h = 0; h < COUNT(HOSTS); h++)
        for (size_t p = 0; p < COUNT(PORTS); p++)
            for (size_t r = 0; r < COUNT(RANGES); r++) {
                snprintf(spec, sizeof spec, "%s:%s@%s", HOSTS[h], PORTS[p], RANGES[r]);
                run_one(spec, n_layers);
            }
}

/* A list of random nodes, some with a separator dropped or an empty token. */
static void random_list(char *spec, size_t cap, int nodes) {
    char one[300];
    spec[0] = '\0';
    for (int i = 0; i < nodes; i++) {
        node(one, sizeof one);
        if (rnd(8) == 0) one[strcspn(one, "@:")] = '\0'; /* drop a separator */
        if (rnd(12) == 0) one[0] = '\0';                 /* empty token */
        strncat(spec, one, cap - strlen(spec) - 2);
        if (i + 1 < nodes) strcat(spec, ",");
    }
}

/* Well-formed back-to-back lists of `count` nodes, now and then with one overlapping pair. */
static void adjacent_list(char *spec, int count) {
    spec[0] = '\0';
    for (int i = 0; i < count; i++) {
        char part[64];
        int a = i * 3, b = i * 3 + 3 - (int)(rnd(5) == 0);
        snprintf(part, sizeof part, "%sh%d:%d@%d-%d", i ? "," : "", i, 9000 + i, a, b);
        strcat(spec, part);
    }
}

static void lists_for(int n_layers) {
    char spec[2048];
    for (int round = 0; round < 1500; round++) {
        random_list(spec, sizeof spec, 1 + (int)rnd(10));
        run_one(spec, n_layers);
    }
    for (int count = 1; count <= 9; count++) {
        adjacent_list(spec, count);
        run_one(spec, n_layers);
    }
}

static void test_dist_plan_parse(void) {
    char spec[2048];
    for (size_t l = 0; l < COUNT(LAYERS); l++) {
        all_triples(LAYERS[l]);
        lists_for(LAYERS[l]);
    }
    /* longer than the 1,024-byte parse buffer, and NULL arguments */
    memset(spec, 'a', 1500);
    memcpy(spec + 1500, ":1@0-4", 7);
    run_one(spec, 12);
    int rc = dist_plan_parse(NULL, "a:1@0-4", 12);
    mix(&rc, sizeof rc);
    DistPlan dp;
    rc = dist_plan_parse(&dp, NULL, 12);
    mix(&rc, sizeof rc);
    if (getenv("DIST_PLAN_GOLDEN_PRINT"))
        printf("hash 0x%016llxull (%d of %d plans accepted)\n", (unsigned long long)g_hash, g_ok,
               g_total);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "plans match the recorded hash");
}

#define EXPECTED_RAM_HASH 0x89f917c3633d421dull

static const long long RAMS[] = {0,         -1,        1,          2,         3,           7,
                                 1LL << 20, 8LL << 30, 24LL << 30, 1LL << 40, (1LL << 62), 5};

static void ram_case(int n_layers, int n_nodes, int use_null) {
    long long ram[9];
    int starts[9], ends[9];
    for (int i = 0; i < 9; i++) {
        long long v = RAMS[rnd(COUNT(RAMS))];
        ram[i]      = v;
        starts[i]   = -7;
        ends[i]     = -9;
    }
    dist_plan_layers_by_ram(n_layers, use_null ? NULL : ram, n_nodes, starts, ends);
    mix(starts, sizeof starts);
    mix(ends, sizeof ends);
}

static void test_layers_by_ram_golden(void) {
    g_hash = 0xcbf29ce484222325ull;
    for (int layers = -1; layers <= 45; layers++)
        for (int nodes = -1; nodes <= 8; nodes++)
            for (int rep = 0; rep < 12; rep++) ram_case(layers, nodes, rep == 0);
    if (getenv("DIST_PLAN_GOLDEN_PRINT"))
        printf("ram hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_RAM_HASH, "layer splits match the recorded hash");
}

int main(void) {
    printf("=== dist_plan_parse golden ===\n");
    RUN_TEST(test_dist_plan_parse);
    RUN_TEST(test_layers_by_ram_golden);
    TEST_SUMMARY();
}
