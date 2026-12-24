/*
 * tests/test_cpu_decode.c -- the pure CPUID and HWCAP decoders of core/cpu_features: every single
 * bit of every register word sets exactly the flag it names (checked against an independent bit
 * table), random words agree with that table, the decoders leave the other fields alone, and on
 * x86 the real CPUID leaves of this host decode to the same flags tn_cpu_features_detect()
 * reports (it may only clear VBMI and VNNI, after running one instruction of each).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/cpu_features.h"
#include "test_harness.h"

#if TN_ARCH_X86
#include <cpuid.h>
#endif

typedef struct {
    const char *name;
    int word; /* 0 ebx, 1 ecx, 2 edx (leaf 7); 3 eax (leaf 7.1); 4 hwcap; 5 hwcap2 */
    int bit;
    size_t off;
} BitSpec;

#define SPEC(n, w, b, field)                                                                       \
    { n, w, b, offsetof(TnCpuFeatures, field) }
static const BitSpec SPECS[] = {
    SPEC("avx2", 0, 5, avx2),
    SPEC("avx512f", 0, 16, avx512f),
    SPEC("avx512bw", 0, 30, avx512bw),
    SPEC("avx512vnni", 1, 11, avx512vnni),
    SPEC("avx512vbmi", 1, 1, avx512vbmi),
    SPEC("avx512fp16", 2, 23, avx512fp16),
    SPEC("avx_vnni", 3, 4, avx_vnni),
    SPEC("avx512bf16", 3, 5, avx512bf16),
    SPEC("arm_dotprod", 4, 20, arm_dotprod),
    SPEC("arm_sve2", 5, 1, arm_sve2),
    SPEC("arm_bf16", 5, 14, arm_bf16),
};
#define N_SPECS (sizeof SPECS / sizeof *SPECS)

static bool flag(const TnCpuFeatures *f, size_t off) {
    bool v;
    memcpy(&v, (const char *)f + off, sizeof v);
    return v;
}

static void decode_all(TnCpuFeatures *f, const uint64_t w[6]) {
    tn_cpu_decode_x86_leaf7(f, (unsigned)w[0], (unsigned)w[1], (unsigned)w[2]);
    tn_cpu_decode_x86_leaf7_1(f, (unsigned)w[3]);
    tn_cpu_decode_arm_hwcap(f, (unsigned long)w[4], (unsigned long)w[5]);
}

static int expected(const uint64_t w[6], const BitSpec *s) {
    return (int)((w[s->word] >> s->bit) & 1u);
}

static int matches_table(const uint64_t w[6]) {
    TnCpuFeatures f;
    memset(&f, 0, sizeof f);
    decode_all(&f, w);
    for (size_t i = 0; i < N_SPECS; i++)
        if (flag(&f, SPECS[i].off) != (bool)expected(w, &SPECS[i])) return 0;
    return !f.neon && !f.apple_silicon && f.best_backend[0] == '\0';
}

static void test_single_bits(void) {
    int ok = 1;
    for (int word = 0; word < 6; word++)
        for (int bit = 0; bit < 32; bit++) {
            uint64_t w[6] = {0, 0, 0, 0, 0, 0};
            w[word]       = 1ull << bit;
            ok &= matches_table(w);
        }
    TEST_ASSERT(ok, "each single bit sets exactly the flag the table names");
}

static void test_random_words(void) {
    uint32_t seed = 99;
    int ok        = 1;
    for (int n = 0; n < 5000; n++) {
        uint64_t w[6];
        for (int i = 0; i < 6; i++) {
            seed = seed * 1664525u + 1013904223u;
            w[i] = seed;
        }
        ok &= matches_table(w);
    }
    TEST_ASSERT(ok, "random register words decode like the table");
}

static void test_other_fields_kept(void) {
    TnCpuFeatures f;
    memset(&f, 0, sizeof f);
    f.neon = f.apple_silicon = true;
    strcpy(f.best_backend, "keep");
    uint64_t w[6] = {~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull};
    decode_all(&f, w);
    TEST_ASSERT(f.neon && f.apple_silicon && strcmp(f.best_backend, "keep") == 0,
                "decoders leave neon, apple_silicon and the name alone");
    uint64_t z[6] = {0, 0, 0, 0, 0, 0};
    decode_all(&f, z);
    TEST_ASSERT(!f.avx2 && !f.arm_bf16 && f.neon, "a zero word clears the decoded flags only");
}

#if TN_ARCH_X86
/* The flags CPUID alone decides (VNNI and VBMI may be cleared by the execution probe). */
static int same_plain_flags(const TnCpuFeatures *a, const TnCpuFeatures *b) {
    return a->avx2 == b->avx2 && a->avx512f == b->avx512f && a->avx512bw == b->avx512bw &&
           a->avx512fp16 == b->avx512fp16 && a->avx_vnni == b->avx_vnni &&
           a->avx512bf16 == b->avx512bf16;
}

static void host_cpuid(TnCpuFeatures *h) {
    unsigned a, b, c, d;
    memset(h, 0, sizeof *h);
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) tn_cpu_decode_x86_leaf7(h, b, c, d);
    if (__get_cpuid_count(7, 1, &a, &b, &c, &d)) tn_cpu_decode_x86_leaf7_1(h, a);
}
#endif

static void test_host_agrees(void) {
#if TN_ARCH_X86
    TnCpuFeatures h;
    host_cpuid(&h);
    const TnCpuFeatures *r = tn_cpu_features_detect();
    TEST_ASSERT(same_plain_flags(&h, r), "host CPUID decodes to what detect() reports");
    TEST_ASSERT(!r->avx512vnni || h.avx512vnni, "detect() never adds VNNI");
    TEST_ASSERT(!r->avx512vbmi || h.avx512vbmi, "detect() never adds VBMI");
#else
    TEST_ASSERT(tn_cpu_features_detect() != NULL, "detect() answers");
#endif
}

int main(void) {
    printf("=== cpu feature decoders ===\n");
    RUN_TEST(test_single_bits);
    RUN_TEST(test_random_words);
    RUN_TEST(test_other_fields_kept);
    RUN_TEST(test_host_agrees);
    TEST_SUMMARY();
}
