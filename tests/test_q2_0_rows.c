/* parallel_matmul_q2_0_rows: one weight matrix times m activation rows must equal m separate
 * parallel_matmul_q2_0_g calls bit for bit, for both group sizes and past the m <= 8 fast path. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "core/q2_0_layout.h"
#include "math/matmul_q2_0.h"
#include "test_harness.h"

static void fill_weights(uint8_t *w, size_t bytes, size_t block_bytes) {
    uint16_t d = 0x2800; /* fp16 0.03125 */
    for (size_t i = 0; i < bytes; i++) w[i] = (uint8_t)((i * 37 + 11) ^ (i >> 3));
    for (size_t b = 0; b + block_bytes <= bytes; b += block_bytes) memcpy(w + b, &d, 2);
}

static void run_case(int group, int n, int d, int m) {
    size_t bb = (size_t)tn_q2_0_block_bytes(group), row_bytes = (size_t)(n / group) * bb;
    uint8_t *w  = (uint8_t *)malloc(row_bytes * d);
    float *x    = (float *)malloc((size_t)m * n * sizeof(float));
    float *got  = (float *)malloc((size_t)m * d * sizeof(float));
    float *want = (float *)malloc((size_t)m * d * sizeof(float));
    fill_weights(w, row_bytes * d, bb);
    for (int i = 0; i < m * n; i++) x[i] = (float)((i * 29 + 5) % 41 - 20) * 0.11f;
    parallel_matmul_q2_0_rows(got, x, m, w, n, d, group, NULL);
    for (int r = 0; r < m; r++)
        parallel_matmul_q2_0_g(want + (size_t)r * d, x + (size_t)r * n, w, n, d, group, NULL);
    TEST_ASSERT(memcmp(got, want, (size_t)m * d * sizeof(float)) == 0, "rows == m single calls");
    free(w);
    free(x);
    free(got);
    free(want);
}

static void test_rows_match_single(void) {
    int ms[] = {1, 2, 3, 5, 8, 9};
    for (size_t i = 0; i < sizeof(ms) / sizeof(ms[0]); i++) {
        run_case(TN_Q2_0_G64, 2048, 37, ms[i]);
        run_case(TN_Q2_0_G128, 2048, 37, ms[i]);
        run_case(TN_Q2_0_G64, 6144, 11, ms[i]);
    }
}

int main(void) {
    RUN_TEST(test_rows_match_single);
    TEST_SUMMARY();
}
