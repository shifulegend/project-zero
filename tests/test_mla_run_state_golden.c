/*
 * tests/test_mla_run_state_golden.c -- mla_run_state_alloc over layer counts, rope widths,
 * sequence lengths and rope thetas, with MLA off, a missing MoEConfig and invalid sizes. The hash
 * covers the return code, which pointers are set, that every cache row is zero and that the
 * frequency table equals rope_precompute_freqs for the rope width (compared in the test, not
 * hashed, so no float bit pattern reaches the hash). Recorded from the function before its
 * allocations moved into helpers; the free path runs on every success.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "math/rope.h"
#include "runtime/run_state.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xc5c4fb5203e63025ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_int(int v) {
    const unsigned char *b = (const unsigned char *)&v;
    for (size_t i = 0; i < sizeof(v); i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static int cache_is_zero(const RunState *s, int n_layers, size_t elems) {
    for (int l = 0; l < n_layers; l++) {
        if (!s->mla.k_rope_cache[l]) return 0;
        for (size_t i = 0; i < elems; i++)
            if (s->mla.k_rope_cache[l][i] != 0.0f) return 0;
    }
    return 1;
}

static int freq_matches(const RunState *s, int rope_dim, float theta) {
    float want[64];
    if (rope_dim / 2 > 64) return 1;
    rope_precompute_freqs(want, rope_dim, theta > 0.0f ? theta : 10000.0f);
    return memcmp(want, s->mla.mla_rope_freq, (size_t)(rope_dim / 2) * sizeof(float)) == 0;
}

static void run_case(int enabled, int use_mc, int n_layers, int rope_dim, int seq, float theta) {
    Config cfg;
    MoEConfig mc;
    RunState s;
    memset(&cfg, 0, sizeof(cfg));
    memset(&mc, 0, sizeof(mc));
    memset(&s, 0, sizeof(s));
    cfg.n_layers            = n_layers;
    cfg.rope_theta          = theta;
    mc.mla.enabled          = enabled;
    mc.mla.qk_rope_head_dim = rope_dim;
    int rc                  = (int)mla_run_state_alloc(&s, &cfg, use_mc ? &mc : NULL, seq);
    mix_int(rc);
    mix_int(s.mla.k_rope_cache != NULL);
    mix_int(s.mla.mla_rope_freq != NULL);
    if (rc == 0 && s.mla.k_rope_cache) {
        mix_int(cache_is_zero(&s, n_layers, (size_t)seq * (size_t)rope_dim));
        mix_int(freq_matches(&s, rope_dim, theta));
    }
    mla_run_state_free(&s, n_layers);
    mix_int(s.mla.k_rope_cache != NULL);
    mix_int(s.mla.mla_rope_freq != NULL);
}

static void test_grid(void) {
    static const int LAYERS[]  = {-1, 0, 1, 3};
    static const int ROPE[]    = {-2, 0, 1, 2, 4, 64};
    static const int SEQ[]     = {-1, 0, 1, 5, 130};
    static const float THETA[] = {0.0f, -1.0f, 10000.0f, 500000.0f};
    /* one flat index over the 2 x 2 x 4 x 6 x 5 x 4 grid, decoded digit by digit */
    for (int i = 0; i < 2 * 2 * 4 * 6 * 5 * 4; i++) {
        int k = i;
        int d = k % 4, c = (k /= 4) % 5, b = (k /= 5) % 6, a = (k /= 6) % 4;
        int m = (k /= 4) % 2, e = (k / 2) % 2;
        run_case(e, m, LAYERS[a], ROPE[b], SEQ[c], THETA[d]);
    }
    TEST_ASSERT(1, "all configurations ran and freed");
}

static void test_free_null(void) {
    mla_run_state_free(NULL, 3);
    TEST_ASSERT(1, "free of NULL is a no-op");
}

static void test_hash(void) {
    if (getenv("MLA_RS_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "mla_run_state_alloc results match the recorded hash");
}

int main(void) {
    printf("=== mla_run_state_alloc golden ===\n");
    RUN_TEST(test_grid);
    RUN_TEST(test_free_null);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
