/*
 * test_hadamard.c — normalized Walsh-Hadamard transform vs the explicit definition
 * H[i][j] = (-1)^popcount(i&j)/sqrt(n) evaluated in double, plus the algebraic properties the
 * Prism fold relies on (involution, norm preservation, sign-then-H / H-then-sign inverses).
 */
#include <math.h>
#include <stdlib.h>

#include "math/hadamard.h"
#include "test_harness.h"

static float frand(unsigned *st) {
    *st = *st * 1664525u + 1013904223u;
    return ((float)((*st >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
}

static void fill(float *x, int n, unsigned seed) {
    for (int i = 0; i < n; i++) x[i] = frand(&seed);
}

static void naive(const float *x, double *y, int n) {
    for (int i = 0; i < n; i++) {
        double acc = 0.0;
        for (int j = 0; j < n; j++) acc += ((__builtin_popcount(i & j) & 1) ? -1.0 : 1.0) * x[j];
        y[i] = acc / sqrt((double)n);
    }
}

static void check_vs_naive(int n) {
    float *x = malloc(n * sizeof(float)), *t = malloc(n * sizeof(float));
    double *ref = malloc(n * sizeof(double));
    fill(x, n, 7u + (unsigned)n);
    for (int i = 0; i < n; i++) t[i] = x[i];
    naive(x, ref, n);
    tn_hadamard_block(t, n);
    double err = 0.0, nrm = 0.0;
    for (int i = 0; i < n; i++) {
        err += (t[i] - ref[i]) * (t[i] - ref[i]);
        nrm += ref[i] * ref[i];
    }
    TEST_ASSERT(sqrt(err / nrm) < 1e-5, "WHT matches explicit matrix (rel L2 < 1e-5)");
    free(x);
    free(t);
    free(ref);
}

static void test_matches_naive(void) {
    check_vs_naive(2);
    check_vs_naive(64);
    check_vs_naive(512);
    check_vs_naive(1024);
}

static void test_involution_and_norm(void) {
    const int n = 1024;
    float *x = malloc(n * sizeof(float)), *t = malloc(n * sizeof(float));
    fill(x, n, 99u);
    for (int i = 0; i < n; i++) t[i] = x[i];
    tn_hadamard_block(t, n);
    double n0 = 0.0, n1 = 0.0;
    for (int i = 0; i < n; i++) {
        n0 += (double)x[i] * x[i];
        n1 += (double)t[i] * t[i];
    }
    TEST_ASSERT(fabs(n1 / n0 - 1.0) < 1e-5, "H preserves the L2 norm");
    tn_hadamard_block(t, n);
    double err = 0.0;
    for (int i = 0; i < n; i++) err = fmax(err, fabs(t[i] - x[i]));
    TEST_ASSERT(err < 1e-5, "H(H(x)) == x");
    free(x);
    free(t);
}

static void test_signed_apply_roundtrip(void) {
    const int w = 2048, b = 512; /* 4 blocks, 2B-model shape */
    float *x = malloc(w * sizeof(float)), *t = malloc(w * sizeof(float)),
          *s = malloc(w * sizeof(float));
    fill(x, w, 5u);
    for (int i = 0; i < w; i++) {
        s[i] = (i * 7 % 3) ? 1.0f : -1.0f;
        t[i] = x[i];
    }
    tn_hadamard_apply(t, s, w, b);         /* H * (D x) per block  */
    tn_hadamard_inverse_apply(t, s, w, b); /* D * (H y)  -> x      */
    double err = 0.0;
    for (int i = 0; i < w; i++) err = fmax(err, fabs(t[i] - x[i]));
    TEST_ASSERT(err < 1e-5, "inverse_apply undoes apply");
    TEST_ASSERT(tn_hadamard_block_ok(1024) && !tn_hadamard_block_ok(1000) &&
                    !tn_hadamard_block_ok(1),
                "block validity");
    free(x);
    free(t);
    free(s);
}

int main(void) {
    RUN_TEST(test_matches_naive);
    RUN_TEST(test_involution_and_norm);
    RUN_TEST(test_signed_apply_roundtrip);
    TEST_SUMMARY();
}
