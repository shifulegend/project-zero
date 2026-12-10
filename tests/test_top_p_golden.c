/*
 * tests/test_top_p_golden.c -- sample_top_p over generated logit vectors, hashed with the RNG state
 * it leaves behind: vocabularies of 1 to 9,000 (peaked, flat, few-candidate, tied, wide-range,
 * with -inf, +inf and NaN entries, all equal), top_p from 0 to above 1, and several seeds per
 * vector, so the candidate filter, the stack/heap switch, the non-finite fallbacks, the cutoff
 * and the draw are all pinned. Recorded from the function before it was split into steps.
 * Print the hash with TOP_P_GOLDEN_PRINT=1.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sampling/rng.h"
#include "sampling/sampling.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x391c418e758d4528ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static int g_out_of_range;
static unsigned long long g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}
static float rndf(void) {
    return (float)rnd(1000000) / 1000000.0f;
}

static const int SIZES[]   = {1, 2, 3, 7, 50, 300, 4095, 4096, 4097, 9000};
static const float TOPPS[] = {0.0f, 0.1f, 0.5f, 0.9f, 0.95f, 0.999f, 1.0f, 1.5f};

/* One logit of the shape picked by `kind`. */
static float one_logit(int kind) {
    if (kind == 0) return rndf() * 6.0f - 3.0f;                   /* mild spread */
    if (kind == 1) return -30.0f * rndf();                        /* wide range */
    if (kind == 2) return 1.0f;                                   /* all equal */
    if (kind == 3) return (float)(rnd(4));                        /* heavy ties */
    if (kind == 4) return rnd(50) == 0 ? 10.0f + rndf() : -40.0f; /* few candidates */
    return rndf() * 0.01f;                                        /* flat */
}

/* Fills logits with the shape picked by `kind` (6: some non-finite; 7: all -inf). */
static void fill(float *l, int n, int kind) {
    for (int i = 0; i < n; i++) l[i] = one_logit(kind);
    if (kind == 6 && n > 3) {
        l[rnd((unsigned)n)] = -INFINITY;
        l[rnd((unsigned)n)] = INFINITY;
        l[rnd((unsigned)n)] = NAN;
    }
    if (kind == 7)
        for (int i = 0; i < n; i++) l[i] = -INFINITY;
}

/* Every top_p value and seed on one logit vector. */
static void sample_all(const float *logits, int n, int rep) {
    for (size_t pi = 0; pi < sizeof TOPPS / sizeof *TOPPS; pi++) {
        for (unsigned long long seed = 1; seed <= 3; seed++) {
            unsigned long long st;
            rng_seed(&st, seed * 7919ull + (unsigned long long)rep);
            int tok = sample_top_p((float *)logits, n, TOPPS[pi], &st);
            mix(&tok, sizeof tok);
            mix(&st, sizeof st);
            g_out_of_range += tok < 0 || tok >= n;
        }
    }
}

static void test_top_p_golden(void) {
    static float logits[9000];
    for (size_t si = 0; si < sizeof SIZES / sizeof *SIZES; si++) {
        for (int kind = 0; kind < 8; kind++) {
            for (int rep = 0; rep < 3; rep++) {
                fill(logits, SIZES[si], kind);
                sample_all(logits, SIZES[si], rep);
            }
        }
    }
    int zero = sample_top_p(logits, 0, 0.9f, &g_rng);
    mix(&zero, sizeof zero);
    if (getenv("TOP_P_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_out_of_range == 0, "every sampled token is inside the vocabulary");
#ifdef __GLIBC__
    TEST_ASSERT(g_hash == EXPECTED_HASH, "top-p samples match the recorded hash");
#else
    /* expf differs in its last bit between C libraries, which can move a cutoff or a draw by one
     * token; the exact picks are pinned where the hash was recorded (glibc). */
    printf("  (exact top-p picks are pinned on glibc only)\n");
#endif
}

int main(void) {
    printf("=== sample_top_p golden ===\n");
    RUN_TEST(test_top_p_golden);
    TEST_SUMMARY();
}
