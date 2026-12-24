/*
 * tests/test_calibration_tail_golden.c -- tn_calib_pick_simd and tn_calibration_act_timing on
 * generated inputs: sample series with ties, near-ties, clear wins and zeros (no NaN: a NaN sample makes the median
 * depend on the compiler); availability
 * masks; round counts from 0 to past the maximum; margins around 1; timing results with every
 * tier at zero, negative, equal, NaN or ahead, for both values of auto_is_int8 and with either
 * output pointer NULL. The hash covers every return value and output, recorded from the
 * functions before they were split into helpers.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/calibration.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x87c0f29b7bf9bfadull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

/* NaN and -0.0 hash by a fixed token so a compiler's NaN payload never reaches the hash. */
static void mix_double(double v) {
    uint64_t bits = 0x7ff8000000000000ull;
    if (v == v) {
        if (v == 0.0) v = 0.0;
        memcpy(&bits, &v, sizeof(bits));
    }
    mix(&bits, sizeof(bits));
}

static uint64_t g_rng = 0x2545f4914f6cdd1dull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

/* Exact multiples of 1/8 so no compiler's float contraction changes an input. */
static double pick_value(void) {
    switch (rnd(12)) {
        case 0:
            return 0.0;
        case 1:
            return -1.0;
        case 2:
            return 5.0;
        case 3:
            return 10.0;
        default:
            return (double)(1 + rnd(400)) / 8.0;
    }
}

/* One of four shapes of sample series (random, tied, ahead, near-tied) for all six candidates. */
static double sample_value(int mode, int c) {
    double base = (double)(c * (int)rnd(3)) * 2.0;
    if (mode == 0) return pick_value();
    if (mode == 1) return 50.0 + base + (double)rnd(9) / 8.0;
    if (mode == 2) return 50.0 + (double)(c * 4) + (double)rnd(5);
    return c == 0 ? 50.0 : 50.0 + (double)(rnd(3) * 3);
}

static void fill_samples(double s[6][TN_CALIB_MAX_ROUNDS], int mode) {
    for (int c = 0; c < 6; c++)
        for (int r = 0; r < TN_CALIB_MAX_ROUNDS; r++) s[c][r] = sample_value(mode, c);
}

static void test_pick_simd(void) {
    static double s[6][TN_CALIB_MAX_ROUNDS];
    static const int ROUNDS[]     = {0, 1, 3, 5, 9, 15, 20, 31, 32};
    static const double MARGINS[] = {0.5, 1.0, 1.01, 1.05, 2.0};
    for (int iter = 0; iter < 30000; iter++) {
        int n_cand = (int)rnd(8) - 1;
        if (n_cand > 6) n_cand = 6;
        int n_rounds = ROUNDS[rnd(9)];
        bool avail[6];
        for (int c = 0; c < 6; c++) avail[c] = rnd(5) != 0;
        fill_samples(s, (int)rnd(4));
        double margin = MARGINS[rnd(5)];
        int pick      = tn_calib_pick_simd((const double(*)[TN_CALIB_MAX_ROUNDS])s, avail,
                                      n_cand < 0 ? 0 : n_cand, n_rounds, margin);
        mix(&pick, sizeof(pick));
    }
    TEST_ASSERT(1, "generated pick cases ran");
}

static void test_act_timing(void) {
    static const double V[] = {0.0, -2.0, 1.5, 3.0, 3.0, 7.25, NAN, 100.0};
    for (int iter = 0; iter < 60000; iter++) {
        TnCalibrationResult r;
        memset(&r, 0, sizeof(r));
        r.valid = rnd(8) != 0;
        for (int i = 0; i < TN_CALIB_SIMD_N; i++) r.simd_tokps[i] = V[rnd(8)];
        double i8 = 0.0, fl = 0.0;
        int use_i8 = rnd(5) != 0, use_fl = rnd(5) != 0;
        int null_res = rnd(40) == 0, auto_i8 = (int)rnd(2); /* drawn in a fixed order */
        int rc = tn_calibration_act_timing(null_res ? NULL : &r, auto_i8, use_i8 ? &i8 : NULL,
                                           use_fl ? &fl : NULL);
        mix(&rc, sizeof(rc));
        mix_double(i8);
        mix_double(fl);
    }
    TEST_ASSERT(1, "generated timing cases ran");
}

static void test_hash(void) {
    if (getenv("CALIB_TAIL_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "calibration tail results match the recorded hash");
}

int main(void) {
    printf("=== calibration tail golden ===\n");
    RUN_TEST(test_pick_simd);
    RUN_TEST(test_act_timing);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
