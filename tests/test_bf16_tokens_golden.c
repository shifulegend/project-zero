/*
 * tests/test_bf16_tokens_golden.c -- parallel_matmul_bf16_tokens (the batched BF16 LM-head
 * kernel) and parallel_matmul_bf16 (its single-token sibling) over generated shapes: row
 * lengths around the 8- and 16-lane SIMD widths (1 to 100),
 * 1 to 10 output rows, 1 to 9 tokens (partial and full BF16_TOK_TILE tiles), with and without a
 * thread pool, weights that include zeros, negatives and tiny/large exponents. Every output
 * float is compared with a double-precision reference (within 1e-4 of the sum of |w x|: the
 * SIMD tiers sum in different orders), and a canary after the output buffer must stay untouched.
 * It must hold on the AVX-512, AVX2 and scalar builds alike. Since the sum order differs per
 * build, bit-for-bit refactor checks compare the hash printed by BF16_TOKENS_GOLDEN_PRINT=1 of
 * the old and new kernel built the same way.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "math/parallel_matmul.h"
#include "test_harness.h"
#include "threading/thread_pool.h"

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

static const int NS[]  = {1, 2, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 47, 64, 100};
static const int DS[]  = {1, 3, 10};
static const int NTS[] = {1, 2, 3, 4, 5, 7, 8, 9};

/* A BF16 weight: sign, exponent 100..150 (about 1e-9 .. 1e+3), mantissa; some exact zeros. */
static tn_u16 rnd_bf16(void) {
    if (rnd(16) == 0) return 0;
    unsigned sign = rnd(2), exp = 100 + rnd(51), man = rnd(128);
    return (tn_u16)((sign << 15) | (exp << 7) | man);
}

static float rnd_x(void) {
    return ((float)rnd(2001) - 1000.0f) / 250.0f;
}

#define CANARY 0x7fc0beefu

static float bf16_value(tn_u16 h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

/* True when `got` equals sum_j w[j] * x[j] within 1e-4 of sum_j |w[j] * x[j]|. */
static int matches_reference(const tn_u16 *w, const float *x, int n, float got) {
    double sum = 0.0, mag = 0.0;
    for (int j = 0; j < n; j++) {
        double p = (double)bf16_value(w[j]) * (double)x[j];
        sum += p;
        mag += fabs(p);
    }
    return fabs((double)got - sum) <= 1e-4 * mag + 1e-30;
}

static void run_case(int n, int d, int nt, ThreadPool *tp) {
    tn_u16 *w = malloc((size_t)n * d * sizeof *w);
    float *x  = malloc((size_t)n * nt * sizeof *x);
    float *o  = malloc(((size_t)nt * d + 4) * sizeof *o);
    for (int i = 0; i < n * d; i++) w[i] = rnd_bf16();
    for (int i = 0; i < n * nt; i++) x[i] = rnd_x();
    uint32_t canary = CANARY;
    for (int i = 0; i < nt * d + 4; i++) memcpy(&o[i], &canary, sizeof canary);
    parallel_matmul_bf16_tokens(o, x, w, n, d, nt, tp);
    int close = 1;
    for (int t = 0; t < nt; t++)
        for (int i = 0; i < d; i++) {
            mix(&o[(size_t)t * d + i], sizeof o[0]);
            close &=
                matches_reference(&w[(size_t)i * n], &x[(size_t)t * n], n, o[(size_t)t * d + i]);
        }
    TEST_ASSERT(close, "bf16 tokens: every output matches the double-precision reference");
    float *o1 = malloc((size_t)d * sizeof *o1);
    parallel_matmul_bf16(o1, x, w, n, d, tp);
    for (int i = 0; i < d; i++) {
        mix(&o1[i], sizeof o1[0]);
        close &= matches_reference(&w[(size_t)i * n], x, n, o1[i]);
    }
    TEST_ASSERT(close, "bf16 single token: every output matches the double-precision reference");
    free(o1);
    for (int i = nt * d; i < nt * d + 4; i++) {
        uint32_t c;
        memcpy(&c, &o[i], sizeof c);
        TEST_ASSERT(c == CANARY, "bf16 tokens: nothing written past the output");
    }
    free(w);
    free(x);
    free(o);
}

static void test_bf16_tokens_golden(void) {
    ThreadPool *pool = threadpool_create(3);
    TEST_ASSERT(pool != NULL, "bf16 tokens: pool created");
    for (size_t a = 0; a < sizeof NS / sizeof *NS; a++)
        for (size_t b = 0; b < sizeof DS / sizeof *DS; b++)
            for (size_t c = 0; c < sizeof NTS / sizeof *NTS; c++) {
                run_case(NS[a], DS[b], NTS[c], NULL);
                run_case(NS[a], DS[b], NTS[c], pool);
            }
    threadpool_destroy(pool);
    if (getenv("BF16_TOKENS_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
}

int main(void) {
    printf("=== BF16 multi-token matmul golden ===\n");
    RUN_TEST(test_bf16_tokens_golden);
    TEST_SUMMARY();
}
