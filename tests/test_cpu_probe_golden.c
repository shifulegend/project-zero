/*
 * tests/test_cpu_probe_golden.c -- the thread-count decision and the block-form /proc/cpuinfo
 * counter of cpu_probe.c against verbatim copies of the old code (before tn_thread_count_pick
 * and tn_cpuinfo_block_core_count were split out). Inputs: every (logical, physical, avx512)
 * triple in a grid, and generated cpuinfo texts with blank-line blocks, missing or negative
 * halves, non-numeric values, lines without a colon and 511 / 512 / 513 / 600 blocks (the cap).
 * The hash covers the old answers and was recorded from the old code on gcc and clang.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "threading/cpu_probe.h"
#include "threading/cpuinfo_cores.h"

#define EXPECTED_HASH 0x3f438ce0ab0fba63ull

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

/* The decision of the old tn_get_optimal_thread_count, x86 branch, with the physical count and
 * the AVX-512 flag passed in instead of read from the host. */
static int old_pick(int logical, int physical, int avx512) {
    if (avx512) {
        if (physical <= 0) {
            int threads = logical / 2;
            if (threads < 1) threads = 1;
            return threads;
        }
        int optimal = physical;
        if (logical > physical) {
            int cap = logical - 2;
            if (cap < 1) cap = 1;
            if (optimal > cap) optimal = cap;
        }
        if (optimal < 1) optimal = 1;
        return optimal;
    }
    {
        int threads = logical / 2;
        if (threads < 1) threads = 1;
        return threads;
    }
}

/* The old count_physical_cores_linux with the file passed in, its loop body cut into helpers
 * (same statements, same order). */
typedef struct {
    int phys[512], core[512], count;
} OldSet;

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

static void old_field(char *line, int *cur) {
    char *p = strchr(line, ':');
    if (p) *cur = (int)strtol(p + 1, NULL, 10);
}

static void old_line(OldSet *s, char *line, int *cur_phys, int *cur_core) {
    if (strncmp(line, "physical id", 11) == 0) {
        old_field(line, cur_phys);
    } else if (strncmp(line, "core id", 7) == 0) {
        old_field(line, cur_core);
    } else if (line[0] == '\n') {
        old_record(s, *cur_phys, *cur_core);
        *cur_phys = -1;
        *cur_core = -1;
    }
}

static int old_count(FILE *f) {
    OldSet set;
    set.count    = 0;
    int cur_phys = -1, cur_core = -1;
    char line[256];
    while (fgets(line, sizeof(line), f)) old_line(&set, line, &cur_phys, &cur_core);
    return set.count;
}

/* Old and new decision for one (logical, physical) pair, both AVX-512 settings. */
static int pick_row(int logical, int physical) {
    int agree = 1;
    for (int avx = 0; avx <= 1; avx++) {
        int o = old_pick(logical, physical, avx);
        mix(&o, sizeof o);
        if (o != tn_thread_count_pick(logical, physical, avx)) agree = 0;
    }
    return agree;
}

static void test_pick_grid(void) {
    int agree = 1;
    for (int logical = -1; logical <= 130; logical++)
        for (int physical = -2; physical <= 130; physical++)
            agree = pick_row(logical, physical) && agree;
    TEST_ASSERT(agree, "tn_thread_count_pick equals the old decision over the grid");
    TEST_ASSERT_EQ(tn_thread_count_pick(8, 4, 1), 4, "4 cores, 8 threads, AVX-512: 4");
    TEST_ASSERT_EQ(tn_thread_count_pick(4, 4, 1), 4, "no hyperthreads: all cores");
    TEST_ASSERT_EQ(tn_thread_count_pick(8, 0, 1), 4, "unknown cores: half");
    TEST_ASSERT_EQ(tn_thread_count_pick(8, 4, 0), 4, "no AVX-512: half");
    TEST_ASSERT_EQ(tn_thread_count_pick(1, 1, 0), 1, "never below 1");
}

static const char *const LINES[] = {
    "processor\t: 0\n",
    "physical id\t: 0\n",
    "physical id\t: 1\n",
    "physical id\t: -1\n",
    "physical id\t: abc\n",
    "physical id 3\n",
    "core id\t\t: 0\n",
    "core id\t\t: 1\n",
    "core id\t\t: 2\n",
    "core id\t\t: -1\n",
    "core id\t\t: x\n",
    "core id 4\n",
    "\n",
    "\n",
    "\n",
    "model name\t: T\n",
    "physical id\t: 99999999999\n",
    "core id\t\t: 1junk\n",
    "  core id\t: 5\n",
    "physical id",
    "core id",
    "\r\n",
    " \n",
};
#define N_LINES ((int)(sizeof LINES / sizeof LINES[0]))

/* Run the old and the new counter on `buf`; mix the old answer; 1 when they agree. */
static int compare_text(const char *buf, size_t n) {
    FILE *a = tmpfile(), *b = tmpfile();
    fwrite(buf, 1, n, a);
    fwrite(buf, 1, n, b);
    rewind(a);
    rewind(b);
    int o = old_count(a), v = tn_cpuinfo_block_core_count(b);
    fclose(a);
    fclose(b);
    mix(&o, sizeof o);
    return o == v;
}

static void test_generated_texts(void) {
    static char buf[16384];
    int agree = 1;
    for (int it = 0; it < 4000; it++) {
        size_t n = 0;
        int k    = (int)rnd(50);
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
    TEST_ASSERT(agree, "block counts equal the old loop on generated texts");
}

static void test_pair_cap(void) {
    static char buf[700 * 48];
    int agree   = 1;
    int sizes[] = {1, 511, 512, 513, 600};
    for (int s = 0; s < 5; s++) {
        size_t n = 0;
        for (int i = 0; i < sizes[s]; i++)
            n += (size_t)sprintf(buf + n, "physical id\t: %d\ncore id\t\t: %d\n\n", i / 64, i % 64);
        agree = compare_text(buf, n) && agree;
    }
    TEST_ASSERT(agree, "block counts equal the old loop around the 512-pair cap");
}

static void test_hash(void) {
    if (getenv("CPU_PROBE_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "answers match the recorded hash");
}

int main(void) {
    printf("=== cpu_probe golden ===\n");
    RUN_TEST(test_pick_grid);
    RUN_TEST(test_generated_texts);
    RUN_TEST(test_pair_cap);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
