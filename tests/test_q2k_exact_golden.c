/*
 * tests/test_q2k_exact_golden.c -- parallel_matvec_q2k on inputs whose every product and sum is
 * exact in float (inputs are multiples of 1/8 in [-4, 4], super-block scales d and dmin are small
 * powers of two, the packed 2-bit values and 4-bit scales are random), so the result does not
 * depend on the summation order, a fused multiply-add, the compiler or the SIMD path. The hash
 * covers the output bits for row widths 256..1024, 1..33 output rows, with and without a thread
 * pool, and with blocks whose d or dmin is NaN (skipped by the kernel). Recorded from the kernel
 * before matvec_q2k_task was split into helpers; the AVX2 and the scalar build give the same hash.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "math/matmul_q2k.h"
#include "test_harness.h"
#include "threading/thread_pool.h"

#define EXPECTED_HASH 0x6141d4dfa2401ee2ull
#define Q2K_BYTES 84

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_u32(uint32_t v) {
    const unsigned char *b = (const unsigned char *)&v;
    for (size_t i = 0; i < sizeof(v); i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static uint64_t g_rng = 0x1234567887654321ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

/* fp16 bit patterns of 0.25, 0.5, 1, 2 and a NaN. */
static const uint16_t D_BITS[] = {0x3400, 0x3800, 0x3c00, 0x4000};
#define FP16_NAN 0x7e00

static void fill_block(uint8_t *blk, int nan_chance) {
    for (int i = 0; i < 80; i++) blk[i] = (uint8_t)rnd(256);
    uint16_t d    = D_BITS[rnd(4)];
    uint16_t dmin = D_BITS[rnd(4)];
    if (nan_chance && rnd((unsigned)nan_chance) == 0) {
        if (rnd(2))
            d = FP16_NAN;
        else
            dmin = FP16_NAN;
    }
    memcpy(blk + 80, &d, 2);
    memcpy(blk + 82, &dmin, 2);
}

static void run_case(int in_dim, int out_dim, int nan_chance, ThreadPool *tp) {
    int bpr        = in_dim / 256;
    size_t w_bytes = (size_t)out_dim * bpr * Q2K_BYTES;
    uint8_t *w     = (uint8_t *)malloc(w_bytes);
    float *inp     = (float *)malloc((size_t)in_dim * sizeof(float));
    float *out     = (float *)malloc((size_t)out_dim * sizeof(float));
    for (int i = 0; i < out_dim * bpr; i++) fill_block(w + (size_t)i * Q2K_BYTES, nan_chance);
    for (int i = 0; i < in_dim; i++) inp[i] = (float)((int)rnd(65) - 32) / 8.0f;
    for (int i = 0; i < out_dim; i++) out[i] = 12345.0f; /* every row must be written */
    parallel_matvec_q2k(out, inp, w, in_dim, out_dim, tp);
    for (int i = 0; i < out_dim; i++) {
        float v = out[i] == 0.0f ? 0.0f : out[i]; /* -0.0 hashes as 0.0 */
        uint32_t bits;
        memcpy(&bits, &v, 4);
        mix_u32(bits);
    }
    free(w);
    free(inp);
    free(out);
}

static void test_grid(void) {
    static const int DIMS[] = {256, 512, 1024};
    static const int ROWS[] = {1, 2, 3, 7, 33};
    static const int NANS[] = {0, 5};
    ThreadPool *pool        = threadpool_create(3);
    for (int rep = 0; rep < 4; rep++)
        for (int i = 0; i < 3 * 5 * 2; i++)
            for (int t = 0; t < 2; t++)
                run_case(DIMS[i % 3], ROWS[(i / 3) % 5], NANS[(i / 15) % 2], t ? pool : NULL);
    if (pool) threadpool_destroy(pool);
    TEST_ASSERT(1, "all shapes ran");
}

static void test_hash(void) {
    if (getenv("Q2K_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "Q2_K matvec output matches the recorded hash");
}

int main(void) {
    printf("=== Q2_K matvec exact golden ===\n");
    RUN_TEST(test_grid);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
