/*
 * tests/test_cpu_features_golden.c -- tn_cpu_features_report and tn_cpu_best_backend_name over
 * every combination of the thirteen feature flags (8192 structs): the text the report prints
 * (captured from stdout) and the backend name are hashed. The constant was recorded from the code
 * before it was split into per-architecture helpers; the report text is compared on x86 only
 * (an ARM build prints other lines). PZ_GOLDEN_PRINT=1 prints the current hash.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "core/cpu_features.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x55727a43cc4885a5ull
#define N_FLAGS 13

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static TnCpuFeatures from_mask(unsigned m) {
    TnCpuFeatures f;
    memset(&f, 0, sizeof f);
    bool *flags[N_FLAGS] = {&f.avx2,         &f.avx512f,     &f.avx512vnni, &f.avx_vnni,
                            &f.avx512bf16,   &f.avx512fp16,  &f.avx512bw,   &f.avx512vbmi,
                            &f.neon,         &f.arm_dotprod, &f.arm_sve2,   &f.arm_bf16,
                            &f.apple_silicon};
    for (int i = 0; i < N_FLAGS; i++) *flags[i] = (m >> i) & 1u;
    return f;
}

/* Runs the report with stdout redirected to a file and hashes what it wrote. */
static void hash_report(const TnCpuFeatures *f, const char *path) {
    fflush(stdout);
    int saved = dup(1);
    FILE *out = freopen(path, "w", stdout);
    if (!out) return;
    tn_cpu_features_report(f);
    fflush(stdout);
    dup2(saved, 1);
    close(saved);
    clearerr(stdout);
    FILE *in = fopen(path, "r");
    char buf[4096];
    size_t n;
    while (in && (n = fread(buf, 1, sizeof buf, in)) > 0) mix(buf, n);
    if (in) fclose(in);
}

static void test_all_combinations(void) {
    char path[64];
    snprintf(path, sizeof path, "/tmp/pz_cpu_golden_%d", (int)getpid());
    for (unsigned m = 0; m < (1u << N_FLAGS); m++) {
        TnCpuFeatures f = from_mask(m);
        const char *nm  = tn_cpu_best_backend_name(&f);
        mix(nm, strlen(nm) + 1);
#if TN_ARCH_X86
        hash_report(&f, path);
#endif
    }
    unlink(path);
    if (getenv("PZ_GOLDEN_PRINT"))
        fprintf(stderr, "hash 0x%016llxull\n", (unsigned long long)g_hash);
#if TN_ARCH_X86
    TEST_ASSERT(g_hash == EXPECTED_HASH, "report text and backend names match the recorded hash");
#else
    TEST_ASSERT(1, "report text is recorded on x86 only");
#endif
}

int main(void) {
    printf("=== cpu features golden ===\n");
    RUN_TEST(test_all_combinations);
    TEST_SUMMARY();
}
