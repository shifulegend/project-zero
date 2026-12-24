/*
 * tests/test_cache_probe_golden.c -- tn_cache_probe_sysfs and tn_cache_apply_leaf4 against
 * verbatim copies of the old probe_sysfs / probe_cpuid (cache_probe.c before the split), on
 * generated fake sysfs trees (missing, empty and odd level/type/size/line files, instruction
 * caches, gaps, unit letters) and generated CPUID leaf 4 sub-leaf tables. The sysfs copy takes
 * the directory as a parameter; the CPUID copy reads its sub-leaves from a table instead of the
 * instruction. The hash covers every CacheInfo field and the return value, recorded from the old
 * copies on gcc and clang.
 */
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "test_harness.h"
#include "threading/cache_probe.h"

#define EXPECTED_HASH 0xf0e92987bff9b165ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
/* Mix a CacheInfo field by field (never the struct bytes: padding differs by compiler). */
static void mix_info(const CacheInfo *ci, int ret) {
    mix(&ci->l1d_bytes, sizeof ci->l1d_bytes);
    mix(&ci->l2_bytes, sizeof ci->l2_bytes);
    mix(&ci->l3_bytes, sizeof ci->l3_bytes);
    mix(&ci->line_bytes, sizeof ci->line_bytes);
    mix(&ret, sizeof ret);
}
static int same_info(const CacheInfo *a, const CacheInfo *b) {
    return a->l1d_bytes == b->l1d_bytes && a->l2_bytes == b->l2_bytes &&
           a->l3_bytes == b->l3_bytes && a->line_bytes == b->line_bytes;
}

static unsigned long long g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static int old_read_line(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int ok = fgets(buf, (int)cap, f) != NULL;
    fclose(f);
    if (ok) buf[strcspn(buf, "\r\n")] = '\0';
    return ok;
}

/* The old level / size assignments, shared by both probes. */
static void old_set(CacheInfo *ci, int lv, long long bytes) {
    if (lv == 1)
        ci->l1d_bytes = (int)bytes;
    else if (lv == 2)
        ci->l2_bytes = (int)bytes;
    else if (lv == 3)
        ci->l3_bytes = bytes;
}

/* One index of the old probe_sysfs loop: -1 = break, 0 = continue, 1 = recorded. */
static int old_index(CacheInfo *ci, const char *dir, int idx) {
    char path[256], level[16], type[32], size[32], line[16];
    snprintf(path, sizeof(path), "%s/index%d/level", dir, idx);
    if (!old_read_line(path, level, sizeof(level))) return -1;
    snprintf(path, sizeof(path), "%s/index%d/type", dir, idx);
    if (!old_read_line(path, type, sizeof(type))) return 0;
    snprintf(path, sizeof(path), "%s/index%d/size", dir, idx);
    if (!old_read_line(path, size, sizeof(size))) return 0;
    long long bytes = tn_cache_parse_size(size);
    if (bytes <= 0) return 0;
    int lv = atoi(level);
    if (strcmp(type, "Instruction") == 0) return 0;
    old_set(ci, lv, bytes);
    snprintf(path, sizeof(path), "%s/index%d/coherency_line_size", dir, idx);
    if (old_read_line(path, line, sizeof(line)) && atoi(line) > 0) ci->line_bytes = atoi(line);
    return 1;
}

static int old_probe_sysfs(CacheInfo *ci, const char *dir) {
    int found = 0;
    for (int idx = 0; idx < 8; idx++) {
        int r = old_index(ci, dir, idx);
        if (r < 0) break;
        if (r > 0) found = 1;
    }
    return found && ci->l1d_bytes > 0;
}

typedef struct {
    unsigned eax, ebx, ecx;
} Leaf;

/* One sub-leaf of the old probe_cpuid loop: -1 = break, 0 = continue, 1 = recorded. */
static int old_leaf(CacheInfo *ci, Leaf l) {
    unsigned type = l.eax & 0x1f;
    if (type == 0) return -1;
    if (type == 2) return 0;
    unsigned level = (l.eax >> 5) & 0x7;
    long long ways = ((l.ebx >> 22) & 0x3ff) + 1, parts = ((l.ebx >> 12) & 0x3ff) + 1;
    long long line = (l.ebx & 0xfff) + 1, sets = (long long)l.ecx + 1;
    long long bytes = ways * parts * line * sets;
    old_set(ci, (int)level, bytes);
    ci->line_bytes = (int)line;
    return 1;
}

/* The old probe_cpuid loop; `leaves` stands in for __get_cpuid_count (n_leaves available). */
static int old_probe_cpuid(CacheInfo *ci, const Leaf *leaves, unsigned n_leaves) {
    int found = 0;
    for (unsigned sub = 0; sub < 8; sub++) {
        if (sub >= n_leaves) break;
        int r = old_leaf(ci, leaves[sub]);
        if (r < 0) break;
        if (r > 0) found = 1;
    }
    return found && ci->l1d_bytes > 0;
}

/* The new loop over the same table: what probe_cpuid does around tn_cache_apply_leaf4. */
static int new_probe_cpuid(CacheInfo *ci, const Leaf *leaves, unsigned n_leaves) {
    int found = 0;
    for (unsigned sub = 0; sub < 8 && sub < n_leaves; sub++) {
        int r = tn_cache_apply_leaf4(ci, leaves[sub].eax, leaves[sub].ebx, leaves[sub].ecx);
        if (r < 0) break;
        if (r > 0) found = 1;
    }
    return found && ci->l1d_bytes > 0;
}

static const char *const LEVELS[] = {"1", "2", "3", "4", "0", "", "x", "2 ", "-1", "1\n"};
static const char *const TYPES[]  = {"Data", "Unified", "Instruction", "data", "", "Trace"};
static const char *const SIZES[]  = {
    "32K", "48K", "512K", "2048K",           "260M", "1G",  "0", "-4K", "64",
    "abc", "12Q", "",     "99999999999999G", " 8K",  "16 K"};
static const char *const LINES[] = {"64", "128", "0", "-8", "x", "", "32", "65536000"};

static void put(const char *dir, int idx, const char *name, const char *text) {
    char path[256];
    snprintf(path, sizeof(path), "%s/index%d", dir, idx);
    mkdir(path, 0700);
    snprintf(path, sizeof(path), "%s/index%d/%s", dir, idx, name);
    FILE *f = fopen(path, "w");
    if (!f) return;
    fputs(text, f);
    fputc('\n', f);
    fclose(f);
}

/* Write a random fake tree for index 0..n-1; each file is present with probability 7/8 (the
 * level file 15/16) and holds a random pick from its list. */
static void make_tree(const char *dir, int n) {
    for (int idx = 0; idx < n; idx++) {
        if (rnd(16)) put(dir, idx, "level", LEVELS[rnd(10)]);
        if (rnd(8)) put(dir, idx, "type", TYPES[rnd(6)]);
        if (rnd(8)) put(dir, idx, "size", SIZES[rnd(15)]);
        if (rnd(8)) put(dir, idx, "coherency_line_size", LINES[rnd(8)]);
    }
}

static void test_sysfs_trees(void) {
    char dir[] = "/tmp/pz_cache_golden_XXXXXX";
    TEST_ASSERT(mkdtemp(dir) != NULL, "temp dir");
    char cmd[300];
    int agree = 1;
    for (int it = 0; it < 600; it++) {
        snprintf(cmd, sizeof(cmd), "rm -rf '%s'/index*", dir);
        if (system(cmd) != 0) break;
        make_tree(dir, (int)rnd(10));
        CacheInfo o, n;
        memset(&o, 0, sizeof o);
        memset(&n, 0, sizeof n);
        o.line_bytes = n.line_bytes = CACHE_PROBE_FALLBACK_LINE;
        int ro = old_probe_sysfs(&o, dir), rn = tn_cache_probe_sysfs(&n, dir);
        mix_info(&o, ro);
        if (ro != rn || !same_info(&o, &n)) agree = 0;
    }
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    if (system(cmd) != 0) agree = 0;
    TEST_ASSERT(agree, "sysfs probe equals the old probe on generated trees");
}

static void test_sysfs_missing_dir(void) {
    CacheInfo ci;
    memset(&ci, 0, sizeof ci);
    TEST_ASSERT(tn_cache_probe_sysfs(&ci, "/nonexistent/pz/cache") == 0, "no dir: not found");
    TEST_ASSERT(ci.l1d_bytes == 0, "no dir: untouched");
}

static unsigned pick_u(unsigned a, unsigned b, unsigned c, unsigned d) {
    switch (rnd(4)) {
        case 0:
            return a;
        case 1:
            return b;
        case 2:
            return c;
        default:
            return d;
    }
}

/* 1 when every sub-leaf the probes read gives a size that fits a long long. */
static int fits(const Leaf *leaves, unsigned n) {
    for (unsigned sub = 0; sub < 8 && sub < n; sub++) {
        unsigned ebx               = leaves[sub].ebx;
        unsigned long long per_set = (unsigned long long)(((ebx >> 22) & 0x3ff) + 1) *
                                     (((ebx >> 12) & 0x3ff) + 1) * ((ebx & 0xfff) + 1);
        if ((unsigned long long)leaves[sub].ecx + 1 > (unsigned long long)LLONG_MAX / per_set)
            return 0;
        if ((leaves[sub].eax & 0x1f) == 0) break;
    }
    return 1;
}

static void test_cpuid_tables(void) {
    int agree = 1;
    for (int it = 0; it < 20000; it++) {
        Leaf leaves[10];
        unsigned n = rnd(11);
        for (unsigned i = 0; i < 10; i++) {
            unsigned type = pick_u(1, 2, 3, 0) & 0x1f;
            if (rnd(4) == 0) type = rnd(32);
            leaves[i].eax = type | (pick_u(1, 2, 3, rnd(8)) << 5) | (rnd(0xfff) << 14);
            leaves[i].ebx = pick_u(0x01c0003f, 0xffffffffu, 0, (unsigned)rnd(0x7fffffff) * 2);
            leaves[i].ecx = pick_u(63, 0xffffffffu, 0, (unsigned)rnd(0x7fffffff) * 2);
        }
        if (!fits(leaves, n)) continue; /* the old product overflowed (undefined): see below */
        CacheInfo o, v;
        memset(&o, 0, sizeof o);
        memset(&v, 0, sizeof v);
        int ro = old_probe_cpuid(&o, leaves, n), rv = new_probe_cpuid(&v, leaves, n);
        mix_info(&o, ro);
        if (ro != rv || !same_info(&o, &v)) agree = 0;
    }
    TEST_ASSERT(agree, "leaf 4 decoding equals the old probe on generated tables");
}

static void test_leaf4_known(void) {
    CacheInfo ci;
    memset(&ci, 0, sizeof ci);
    /* 8-way, 1 partition, 64-byte lines, 64 sets: 32 KiB, level 1, type 1 (data) */
    TEST_ASSERT_EQ(tn_cache_apply_leaf4(&ci, 0x21, (7u << 22) | 63, 63), 1, "data cache");
    TEST_ASSERT_EQ(ci.l1d_bytes, 32768, "32 KiB");
    TEST_ASSERT_EQ(ci.line_bytes, 64, "64-byte line");
    TEST_ASSERT_EQ(tn_cache_apply_leaf4(&ci, 0x22, 0, 0), 0, "instruction cache ignored");
    TEST_ASSERT_EQ(tn_cache_apply_leaf4(&ci, 0, 0, 0), -1, "type 0 ends the list");
}

static void test_leaf4_saturates(void) {
    CacheInfo ci;
    memset(&ci, 0, sizeof ci);
    /* 1024 ways, 1024 partitions, 4096-byte lines, 2^32 sets: 2^64 bytes, level 3 */
    TEST_ASSERT_EQ(tn_cache_apply_leaf4(&ci, 0x61, 0xffffffffu, 0xffffffffu), 1, "data cache");
    TEST_ASSERT(ci.l3_bytes == LLONG_MAX, "an overflowing size saturates instead of wrapping");
}

static void test_hash(void) {
    if (getenv("CACHE_PROBE_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "answers match the recorded hash");
}

int main(void) {
    printf("=== cache_probe golden ===\n");
    RUN_TEST(test_sysfs_trees);
    RUN_TEST(test_sysfs_missing_dir);
    RUN_TEST(test_cpuid_tables);
    RUN_TEST(test_leaf4_known);
    RUN_TEST(test_leaf4_saturates);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
