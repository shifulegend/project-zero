/*
 * tests/test_mamba_weights_golden.c -- mamba_weights_alloc / mamba_weights_free: argument checks
 * (NULL out, 0 and negative layer counts leave *out untouched), then for several layer counts
 * every one of the 14 per-layer tables is present, zeroed, exactly n_layers long (every entry is
 * written and read back, so a short table is an ASan error and a table freed twice or not at all
 * is a sanitizer / leak failure), and distinct from the others. Freeing NULL is a no-op.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/mamba_state.h"
#include "test_harness.h"

/* The pointer tables of `mw` as void* (float**, tn_i8** and int* alike), in a fixed order. */
static void *table_ptr(const MambaWeights *mw, int k) {
    void *t[] = {mw->norm,    mw->conv_w,  mw->conv_b,  mw->dt_b,    mw->A,
                 mw->D,       mw->in_proj, mw->x_proj,  mw->dt_proj, mw->out_proj,
                 mw->in_type, mw->x_type,  mw->dt_type, mw->out_type};
    return t[k];
}

#define N_TABLES 14

static int tables_distinct(const MambaWeights *mw) {
    for (int a = 0; a < N_TABLES; a++) {
        if (!table_ptr(mw, a)) return 0;
        for (int b = a + 1; b < N_TABLES; b++)
            if (table_ptr(mw, a) == table_ptr(mw, b)) return 0;
    }
    return 1;
}

static int all_zero(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++)
        if (b[i]) return 0;
    return 1;
}

/* Every table starts zeroed: 10 pointer tables, then 4 integer tables. */
static int tables_zeroed(const MambaWeights *mw, int L) {
    for (int k = 0; k < N_TABLES; k++) {
        size_t elem = k < 10 ? sizeof(void *) : sizeof(int);
        if (!all_zero(table_ptr(mw, k), (size_t)L * elem)) return 0;
    }
    return 1;
}

/* Writes then reads back every entry of every table (a short table is an ASan error). */
static int tables_writable(MambaWeights *mw, int L) {
    static float f;
    static tn_i8 b;
    for (int l = 0; l < L; l++) {
        mw->norm[l]     = &f;
        mw->conv_w[l]   = &f;
        mw->conv_b[l]   = &f;
        mw->dt_b[l]     = &f;
        mw->A[l]        = &f;
        mw->D[l]        = &f;
        mw->in_proj[l]  = &b;
        mw->x_proj[l]   = &b;
        mw->dt_proj[l]  = &b;
        mw->out_proj[l] = &b;
        mw->in_type[l]  = l + 1;
        mw->x_type[l]   = l + 2;
        mw->dt_type[l]  = l + 3;
        mw->out_type[l] = l + 4;
    }
    int ok = 1;
    for (int l = 0; l < L; l++)
        ok &= mw->norm[l] == &f && mw->out_proj[l] == &b && mw->in_type[l] == l + 1 &&
              mw->out_type[l] == l + 4;
    return ok;
}

static void test_mamba_weights(void) {
    MambaWeights *keep = (MambaWeights *)0x1;
    MambaWeights *mw   = keep;
    TEST_ASSERT_EQ(mamba_weights_alloc(NULL, 4), TN_ERR_INVALID_ARGS, "NULL out rejected");
    TEST_ASSERT_EQ(mamba_weights_alloc(&mw, 0), TN_ERR_INVALID_ARGS, "0 layers rejected");
    TEST_ASSERT_EQ(mamba_weights_alloc(&mw, -3), TN_ERR_INVALID_ARGS, "negative layers rejected");
    TEST_ASSERT(mw == keep, "*out untouched on error");
    mamba_weights_free(NULL);

    static const int LAYERS[] = {1, 2, 3, 7, 24, 64, 257};
    for (size_t i = 0; i < sizeof LAYERS / sizeof LAYERS[0]; i++) {
        int L = LAYERS[i];
        mw    = NULL;
        TEST_ASSERT_EQ(mamba_weights_alloc(&mw, L), TN_OK, "alloc succeeds");
        TEST_ASSERT(mw && mw->n_layers == L, "layer count recorded");
        if (!mw) continue;
        TEST_ASSERT(tables_distinct(mw), "14 distinct tables present");
        TEST_ASSERT(tables_zeroed(mw, L), "tables start zeroed");
        TEST_ASSERT(tables_writable(mw, L), "every table holds n_layers entries");
        mamba_weights_free(mw);
    }
}

int main(void) {
    printf("=== Mamba weight table allocation ===\n");
    RUN_TEST(test_mamba_weights);
    TEST_SUMMARY();
}
