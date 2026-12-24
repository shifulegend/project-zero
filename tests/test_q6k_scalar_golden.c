/*
 * tests/test_q6k_scalar_golden.c -- tn_dot_q6k_row_q8k_scalar, the oracle of the Q6_K kernels, on
 * random super-blocks: random packed 6-bit values and int8 scales, random int8 activations, and
 * fp16 / activation scales that are powers of two, so every product and sum is exact in float and
 * the result does not depend on a fused multiply-add or on the compiler. The hash covers the
 * output bits for 1..5 blocks; it was recorded before the function was split into a block-half
 * helper. The dispatching kernel tn_dot_q6k_row_q8k (AVX2 where compiled in) must equal the
 * oracle bit for bit on the same inputs.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "math/matmul_q4k.h"
#include "math/matmul_q6k.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x97a24d19b172895dull
#define Q6K_BYTES 210

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_u32(uint32_t v) {
    const unsigned char *b = (const unsigned char *)&v;
    for (size_t i = 0; i < sizeof(v); i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static uint64_t g_rng = 0x0badc0ffee123457ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static void fill_row(uint8_t *row, TnQ8KActBlock *acts, int n_blocks) {
    static const uint16_t D_BITS[] = {0x3800, 0x3c00, 0x3400}; /* 0.5, 1, 0.25 */
    static const float ACT_D[]     = {0.5f, 1.0f, 0.25f};
    for (int b = 0; b < n_blocks; b++) {
        uint8_t *blk = row + (size_t)b * Q6K_BYTES;
        for (int i = 0; i < 208; i++) blk[i] = (uint8_t)rnd(256);
        uint16_t d = D_BITS[rnd(3)];
        memcpy(blk + 208, &d, 2);
        acts[b].d = ACT_D[rnd(3)];
        for (int j = 0; j < 16; j++) {
            int s = 0;
            for (int k = 0; k < 16; k++) {
                int8_t q               = (int8_t)((int)rnd(255) - 127);
                acts[b].qs[j * 16 + k] = q;
                s += q;
            }
            acts[b].bsums[j] = (int16_t)s;
        }
    }
}

static void test_random_rows(void) {
    int agree = 1;
    for (int iter = 0; iter < 3000; iter++) {
        int n_blocks = 1 + iter % 5;
        uint8_t row[5 * Q6K_BYTES];
        TnQ8KActBlock acts[5];
        fill_row(row, acts, n_blocks);
        float want = tn_dot_q6k_row_q8k_scalar(row, acts, n_blocks);
        float got  = tn_dot_q6k_row_q8k(row, acts, n_blocks);
        agree      = agree && memcmp(&want, &got, sizeof(float)) == 0;
        float v    = want == 0.0f ? 0.0f : want; /* -0.0 hashes as 0.0 */
        uint32_t bits;
        memcpy(&bits, &v, 4);
        mix_u32(bits);
    }
    TEST_ASSERT(agree, "the dispatching kernel equals the scalar oracle bit for bit");
}

static void test_hash(void) {
    if (getenv("Q6K_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "Q6_K scalar dot results match the recorded hash");
}

int main(void) {
    printf("=== Q6_K scalar dot golden ===\n");
    RUN_TEST(test_random_rows);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
