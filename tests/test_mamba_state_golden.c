/*
 * tests/test_mamba_state_golden.c -- mamba_state_alloc over generated layer counts and SSM
 * dimensions: every invalid argument (NULL, zero or negative layer count and each dimension), a
 * product that overflows, d_conv of 1, 2 and larger, and valid shapes. A hash of the return code,
 * the stored dimensions, the alignment and contents (all zero) of every buffer, the buffer sizes
 * (by writing the last element of each), and the effect of mamba_state_reset, recorded from the
 * function before it was split into steps. Print the hash with MAMBA_STATE_GOLDEN_PRINT=1.
 */
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/mamba_state.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x75ad9d4b45805ea0ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static int all_zero(const float *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (p[i] != 0.0f) return 0;
    return 1;
}

/* Hashes one buffer: aligned, zero, and writable through its last of `n` elements. */
static void hash_buffer(float *p, size_t n) {
    int aligned = p && ((uintptr_t)p % 64) == 0;
    int zero    = p && all_zero(p, n);
    mix(&aligned, sizeof aligned);
    mix(&zero, sizeof zero);
    if (p) p[n - 1] = 1.5f;
}

static void hash_state(MambaState *ms, size_t conv_n, size_t ssm_n) {
    mix(&ms->n_layers, sizeof ms->n_layers);
    mix(&ms->d_inner, sizeof ms->d_inner);
    mix(&ms->d_state, sizeof ms->d_state);
    mix(&ms->d_conv, sizeof ms->d_conv);
    mix(&ms->dt_rank, sizeof ms->dt_rank);
    hash_buffer(ms->conv_state, conv_n);
    hash_buffer(ms->ssm_state, ssm_n);
    hash_buffer(ms->xz, (size_t)ms->d_inner * 2);
    hash_buffer(ms->xc, (size_t)ms->d_inner);
    hash_buffer(ms->xdb, (size_t)ms->dt_rank + 2u * (size_t)ms->d_state);
    hash_buffer(ms->dt, (size_t)ms->d_inner);
    hash_buffer(ms->y, (size_t)ms->d_inner);
    mamba_state_reset(ms);
    int reset_ok = all_zero(ms->conv_state, conv_n) && all_zero(ms->ssm_state, ssm_n);
    mix(&reset_ok, sizeof reset_ok);
}

static void one(int n_layers, int inner, int state, int conv, int rank) {
    MoEConfig mc;
    memset(&mc, 0, sizeof mc);
    mc.ssm_inner_size     = inner;
    mc.ssm_state_size     = state;
    mc.ssm_conv_kernel    = conv;
    mc.ssm_time_step_rank = rank;
    MambaState *ms        = NULL;
    int rc                = (int)mamba_state_alloc(&ms, n_layers, &mc);
    mix(&rc, sizeof rc);
    if (rc != TN_OK) {
        int null_out = ms == NULL;
        mix(&null_out, sizeof null_out);
        return;
    }
    size_t cw = conv > 1 ? (size_t)conv - 1 : 1;
    hash_state(ms, (size_t)n_layers * (size_t)inner * cw, (size_t)n_layers * inner * state);
    mamba_state_free(ms);
}

/* Valid shapes: every combination of a few layer counts and dimensions. */
static void valid_shapes(void) {
    static const int LAYERS[] = {1, 2, 7, 24};
    static const int INNER[]  = {1, 16, 100};
    static const int STATE[]  = {1, 16};
    static const int CONV[]   = {1, 2, 4};
    static const int RANK[]   = {1, 5};
    for (size_t n = 0; n < 4 * 3 * 2 * 3 * 2; n++) {
        size_t a = n / 36, b = n / 12 % 3, c = n / 6 % 2, d = n / 2 % 3, e = n % 2;
        one(LAYERS[a], INNER[b], STATE[c], CONV[d], RANK[e]);
    }
}

/* Invalid arguments: each field alone at -1 and 0, then products that overflow size_t. */
static void invalid_shapes(void) {
    for (int n = 0; n < 10; n++) {
        int f[5] = {4, 8, 4, 4, 2};
        f[n / 2] = n % 2 - 1;
        one(f[0], f[1], f[2], f[3], f[4]);
    }
    one(INT_MAX, INT_MAX, INT_MAX, INT_MAX, 1);
}

static void test_mamba_state_golden(void) {
    valid_shapes();
    invalid_shapes();
    MoEConfig mc;
    memset(&mc, 0, sizeof mc);
    MambaState *ms = NULL;
    int rc         = (int)mamba_state_alloc(NULL, 2, &mc);
    mix(&rc, sizeof rc);
    rc = (int)mamba_state_alloc(&ms, 2, NULL);
    mix(&rc, sizeof rc);
    mamba_state_free(NULL);
    mamba_state_reset(NULL);
    if (getenv("MAMBA_STATE_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "mamba state allocations match the recorded hash");
}

int main(void) {
    printf("=== mamba_state_alloc golden ===\n");
    RUN_TEST(test_mamba_state_golden);
    TEST_SUMMARY();
}
