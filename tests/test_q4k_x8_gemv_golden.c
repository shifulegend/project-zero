/*
 * tests/test_q4k_x8_gemv_golden.c — bit-exact golden for the 8-row Q4_K GEMV behind
 * parallel_matmul_q4k_x8_preq: random repacked blocks (random nibbles, scales and mins, finite
 * fp16 column scales) and random Q8K activations, 1..3 super-blocks and 1..3 row groups per case.
 * The kernel is plain integer intrinsics plus explicit fmadd, so the output bits do not depend on
 * the compiler; the hash is recorded from the kernel before it was split into helpers. Checked
 * on AVX2 builds only (the scalar fallback is not bit-stable across compilers and targets).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/platform.h"
#include "math/matmul_q4k_x8.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xafed21d162563a11ull
#define N_CASES 400

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

/* A finite, modest fp16 (exponent 8..16, random sign and mantissa). */
static uint16_t rnd_fp16(void) {
    return (uint16_t)((rnd(2) << 15) | ((8 + rnd(9)) << 10) | rnd(1024));
}

static void fill_weights(TnQ4KX8Block *w, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < 8; j++) {
            w[i].d[j]    = rnd_fp16();
            w[i].dmin[j] = rnd_fp16();
        }
        for (size_t k = 0; k < sizeof w[i].scales; k++) w[i].scales[k] = (uint8_t)rnd(256);
        for (size_t k = 0; k < sizeof w[i].qs; k++) w[i].qs[k] = (uint8_t)rnd(256);
    }
}

static void fill_acts(TnQ8KActBlock *a, int n) {
    for (int i = 0; i < n; i++) {
        a[i].d = (float)(1 + rnd(255)) / 4096.0f;
        for (int k = 0; k < 256; k++) a[i].qs[k] = (int8_t)((int)rnd(256) - 128);
        for (int j = 0; j < 16; j++) {
            int s = 0;
            for (int k = 0; k < 16; k++) s += a[i].qs[j * 16 + k];
            a[i].bsums[j] = (int16_t)s;
        }
    }
}

static void one_case(void) {
    int n_blocks     = 1 + (int)rnd(3);
    int groups       = 1 + (int)rnd(3);
    TnQ4KX8Block *w  = (TnQ4KX8Block *)malloc(sizeof *w * (size_t)(n_blocks * groups));
    TnQ8KActBlock *a = (TnQ8KActBlock *)malloc(sizeof *a * (size_t)n_blocks);
    float out[24];
    memset(out, 0, sizeof out);
    fill_weights(w, n_blocks * groups);
    fill_acts(a, n_blocks);
    parallel_matmul_q4k_x8_preq(out, a, w, n_blocks, groups * 8, NULL);
    for (int i = 0; i < groups * 8; i++) {
        uint32_t u;
        memcpy(&u, &out[i], 4);
        if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu)) u = 0x7fc00000u;
        mix(&u, 4);
    }
    free(w);
    free(a);
}

static void test_x8_gemv_golden(void) {
    for (int i = 0; i < N_CASES; i++) one_case();
    if (getenv("Q4K_X8_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
#if TN_HAS_AVX2
    TEST_ASSERT(g_hash == EXPECTED_HASH, "x8 GEMV output matches the recorded hash");
#else
    /* The scalar fallback's float expression contracts differently per compiler and target;
     * x86 scalar (-mno-avx2) records 0xd3e082fb2b768729 on gcc and clang. */
    printf("  skipped: AVX2 kernel not compiled in\n");
#endif
}

int main(void) {
    printf("=== Q4_K x8 GEMV golden ===\n");
    RUN_TEST(test_x8_gemv_golden);
    TEST_SUMMARY();
}
