/**
 * test_packed_group_scales.c — per-group scales are laid out [row][group]: every float tier of
 * the packed ternary matmul must index them by row (the AVX-512 kernel once read scales[g], so
 * all rows shared row 0's scales).
 */

#include <math.h>
#include <string.h>

#include "core/platform.h"
#include "core/unpack.h"
#include "math/simd_core_ops.h"
#include "math/simd_dispatch.h"
#include "math/ternary_matmul.h"
#include "math/ternary_matmul_packed.h"
#include "test_harness.h"

static void check_group_tier(const char *name, tn_matmul_packed_fn fn, const tn_u8 *packed,
                             const float *x, const float *scales, int n, int d, int group_size) {
    float ref[5], got[5];
    ternary_matmul_packed(ref, x, packed, n, d, scales, group_size);
    fn(got, x, packed, n, d, scales, group_size);
    for (int i = 0; i < d; i++) {
        float tol = 1e-3f * (1.0f + fabsf(ref[i]));
        TEST_ASSERT(fabsf(ref[i] - got[i]) < tol, name);
    }
}

static void test_group_scales_index_by_row(void) {
    enum { N = 100, D = 5, GS = 32 };
    int n_groups  = (N + GS - 1) / GS;
    unsigned seed = 555;
    float x[N];
    for (int i = 0; i < N; i++) {
        seed = seed * 1103515245 + 12345;
        x[i] = ((float)(seed >> 16) / 32768.0f) - 1.0f;
    }
    float scales[D * 4];
    for (int i = 0; i < D * n_groups; i++) scales[i] = 1.0f + (float)i;

    size_t row_bytes = packed_bytes(N);
    tn_u8 packed[D * 25];
    memset(packed, 0, sizeof(packed));
    for (int i = 0; i < D; i++)
        for (int j = 0; j < N; j++) {
            seed = seed * 1103515245 + 12345;
            pack_ternary(&packed[i * row_bytes], j, (tn_i8)((int)((seed >> 16) % 3) - 1));
        }

#if TN_HAS_AVX2
    check_group_tier("avx2 per-group scales index by row", ternary_matmul_packed_avx2, packed, x,
                     scales, N, D, GS);
#endif
#if TN_HAS_AVX512
    check_group_tier("avx512 per-group scales index by row", ternary_matmul_packed_avx512, packed,
                     x, scales, N, D, GS);
#endif
}

int main(void) {
    tn_simd_init();
    RUN_TEST(test_group_scales_index_by_row);
    TEST_SUMMARY();
}
