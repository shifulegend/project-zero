/*
 * tests/test_cpuinfo_cores_golden.c -- tn_cpuinfo_core_count against a copy of the loop
 * body of the old detect_physical_cores (thread_pool.c, before it was split), on generated
 * /proc/cpuinfo-style texts: repeated and distinct (physical id, core id) pairs, missing or
 * negative halves, lines without a colon, non-numeric values, lines longer than the read
 * buffer, and 511 / 512 / 513 / 600 distinct pairs (the cap). The hash covers the counts and is
 * recorded from the old code.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "threading/cpuinfo_cores.h"

#define EXPECTED_HASH 0xa1c6e0fb9d225215ull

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

/* The old loop (thread_pool.c before the split), cut into helpers; same statements, same order.
 * The hash below was recorded from the single-function original. */
typedef struct {
    int phys[512], core[512], count;
} OldSet;

static void old_field(char *line, int *cur) {
    char *p = strchr(line, ':');
    if (p) *cur = (int)strtol(p + 1, NULL, 10);
}

static void old_record(OldSet *s, int cur_phys, int cur_core) {
    if (!(cur_phys >= 0 && cur_core >= 0 && s->count < 512)) return;
    int found = 0;
    for (int i = 0; i < s->count; i++) {
        if (s->phys[i] == cur_phys && s->core[i] == cur_core) {
            found = 1;
            break;
        }
    }
    if (found) return;
    s->phys[s->count] = cur_phys;
    s->core[s->count] = cur_core;
    s->count++;
}

static int old_count(FILE *f) {
    OldSet set;
    set.count    = 0;
    int cur_phys = -1, cur_core = -1;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "physical id", 11) == 0) {
            old_field(line, &cur_phys);
        } else if (strncmp(line, "core id", 7) == 0) {
            old_field(line, &cur_core);
            old_record(&set, cur_phys, cur_core);
            cur_phys = -1;
            cur_core = -1;
        }
    }
    return set.count;
}

static const char *const LINES[] = {
    "processor\t: 0\n",       "physical id\t: 0\n",     "physical id\t: 1\n",
    "physical id\t: 2\n",     "physical id\t: -1\n",    "physical id\t: abc\n",
    "physical id 3\n",        "physical id:7\n",        "core id\t\t: 0\n",
    "core id\t\t: 1\n",       "core id\t\t: 2\n",       "core id\t\t: 3\n",
    "core id\t\t: -1\n",      "core id\t\t: x\n",       "core id 4\n",
    "core id:5\n",            "\n",                     "model name\t: Test CPU\n",
    "physical id\t: 99999999999\n",                     "core id\t\t: 1junk\n",
    "cpu cores\t: 4\n",       "  physical id\t: 0\n",   "Core id\t\t: 0\n",
    "physical id",            "core id",                "core ix\t\t: 9\n",
    "physical ix\t: 9\n",
};
#define N_LINES ((int)(sizeof LINES / sizeof LINES[0]))

/* Run both counters on the text in `buf` and mix the answers; returns 1 when they agree. */
static int compare_text(const char *buf, size_t n) {
    FILE *a = tmpfile(), *b = tmpfile();
    fwrite(buf, 1, n, a);
    fwrite(buf, 1, n, b);
    rewind(a);
    rewind(b);
    int o = old_count(a), v = tn_cpuinfo_core_count(b);
    fclose(a);
    fclose(b);
    mix(&o, sizeof o);
    mix(&v, sizeof v);
    return o == v;
}

static void test_generated_texts(void) {
    char buf[8192];
    int agree = 1;
    for (int it = 0; it < 4000; it++) {
        size_t n = 0;
        int k    = (int)rnd(40);
        for (int i = 0; i < k; i++) {
            const char *l = LINES[rnd(N_LINES)];
            memcpy(buf + n, l, strlen(l));
            n += strlen(l);
            if (rnd(40) == 0) { /* a line longer than the 256-byte read buffer */
                memset(buf + n, 'x', 300);
                n += 300;
                buf[n++] = '\n';
            }
        }
        agree = compare_text(buf, n) && agree;
    }
    TEST_ASSERT(agree, "counts equal the old loop on generated texts");
}

static void test_pair_cap(void) {
    static char buf[512 * 40];
    int agree = 1;
    int sizes[] = {1, 511, 512, 513, 600};
    for (int s = 0; s < 5; s++) {
        size_t n = 0;
        for (int i = 0; i < sizes[s]; i++)
            n += (size_t)sprintf(buf + n, "physical id\t: %d\ncore id\t\t: %d\n", i / 64, i % 64);
        agree = compare_text(buf, n) && agree;
    }
    TEST_ASSERT(agree, "counts equal the old loop around the 512-pair cap");
}

static void test_hash(void) {
    if (getenv("CPUINFO_CORES_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "counts match the recorded hash");
}

int main(void) {
    printf("=== tn_cpuinfo_core_count golden ===\n");
    RUN_TEST(test_generated_texts);
    RUN_TEST(test_pair_cap);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
