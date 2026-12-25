/*
 * tests/test_qwen3moe_run_state_golden.c -- qwen3moe_run_state_alloc over layer counts, kv head
 * counts, head widths, sequence lengths and thetas, with the arch off, a missing MoEConfig and
 * invalid sizes, and with a generic key/value cache already present (the function frees it). The
 * hash covers the return code, which pointers are set, that every cache row and the scratch are
 * zero and that the frequency table equals rope_precompute_freqs (checked in the test, not hashed,
 * so no float bit pattern reaches the hash). Recorded before the allocations moved into helpers.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "math/rope.h"
#include "memory/aligned_alloc.h"
#include "runtime/run_state.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x383c75508893c525ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_int(int v) {
    const unsigned char *b = (const unsigned char *)&v;
    for (size_t i = 0; i < sizeof(v); i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static int all_zero(const float *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (p[i] != 0.0f) return 0;
    return 1;
}

static int caches_ok(const RunState *s, int n_layers, size_t kv_elems) {
    for (int l = 0; l < n_layers; l++) {
        if (!s->qwen3moe.key_cache[l] || !s->qwen3moe.value_cache[l]) return 0;
        if (!all_zero(s->qwen3moe.key_cache[l], kv_elems)) return 0;
        if (!all_zero(s->qwen3moe.value_cache[l], kv_elems)) return 0;
    }
    return 1;
}

static int freq_ok(const RunState *s, int head_dim, float theta) {
    float want[64];
    if (head_dim / 2 > 64) return 1;
    rope_precompute_freqs(want, head_dim, theta > 0.0f ? theta : 10000.0f);
    return memcmp(want, s->qwen3moe.rope_freq, (size_t)(head_dim / 2) * sizeof(float)) == 0;
}

typedef struct {
    int has_qk, use_mc, preset, n_layers, n_kv, head_dim, seq;
    float theta;
} Case;

static void check_success(const RunState *s, const Config *cfg, const Case *c) {
    size_t kv = (size_t)c->n_kv * (size_t)c->seq * (size_t)c->head_dim;
    size_t width =
        2 * (size_t)cfg->n_heads * (size_t)c->head_dim + 2 * (size_t)c->n_kv * c->head_dim;
    mix_int(caches_ok(s, c->n_layers, kv));
    mix_int(freq_ok(s, c->head_dim, c->theta));
    mix_int(all_zero(s->qwen3moe.scratch, width));
}

static void run_case(const Case *c) {
    Config cfg;
    MoEConfig mc;
    RunState s;
    memset(&cfg, 0, sizeof(cfg));
    memset(&mc, 0, sizeof(mc));
    memset(&s, 0, sizeof(s));
    cfg.n_layers     = c->n_layers;
    cfg.n_kv_heads   = c->n_kv;
    cfg.n_heads      = 4;
    cfg.rope_theta   = c->theta;
    mc.has_qk_norm   = c->has_qk;
    mc.attn_head_dim = c->head_dim;
    if (c->preset) {
        s.key_cache   = (float *)tn_aligned_calloc(16, sizeof(float), 64);
        s.value_cache = (float *)tn_aligned_calloc(16, sizeof(float), 64);
    }
    int rc = (int)qwen3moe_run_state_alloc(&s, &cfg, c->use_mc ? &mc : NULL, c->seq);
    mix_int(rc);
    mix_int(s.key_cache != NULL);
    mix_int(s.value_cache != NULL);
    mix_int(s.qwen3moe.key_cache != NULL);
    mix_int(s.qwen3moe.value_cache != NULL);
    mix_int(s.qwen3moe.rope_freq != NULL);
    mix_int(s.qwen3moe.scratch != NULL);
    if (rc == 0 && s.qwen3moe.scratch) check_success(&s, &cfg, c);
    qwen3moe_run_state_free(&s, &cfg);
    mix_int(s.qwen3moe.key_cache != NULL || s.qwen3moe.rope_freq != NULL);
    tn_aligned_free(s.key_cache);
    tn_aligned_free(s.value_cache);
}

static void test_grid(void) {
    static const int LAYERS[]  = {-1, 0, 1, 3};
    static const int KV[]      = {-1, 0, 1, 2};
    static const int HD[]      = {-2, 0, 1, 2, 8, 64};
    static const int SEQ[]     = {-1, 0, 1, 5};
    static const float THETA[] = {0.0f, -1.0f, 10000.0f, 1000000.0f};
    /* one flat index over 2 x 2 x 2 x 4 x 4 x 6 x 4 x 4, decoded digit by digit */
    for (int i = 0; i < 2 * 2 * 2 * 4 * 4 * 6 * 4 * 4; i++) {
        int k = i;
        Case c;
        c.theta    = THETA[k % 4];
        c.seq      = SEQ[(k /= 4) % 4];
        c.head_dim = HD[(k /= 4) % 6];
        c.n_kv     = KV[(k /= 6) % 4];
        c.n_layers = LAYERS[(k /= 4) % 4];
        c.preset   = (k /= 4) % 2;
        c.use_mc   = (k /= 2) % 2;
        c.has_qk   = (k / 2) % 2;
        run_case(&c);
    }
    TEST_ASSERT(1, "all configurations ran and freed");
}

static void test_free_null(void) {
    qwen3moe_run_state_free(NULL, NULL);
    RunState s;
    memset(&s, 0, sizeof(s));
    qwen3moe_run_state_free(&s, NULL);
    TEST_ASSERT(1, "free of NULL and of an empty state are no-ops");
}

static void test_hash(void) {
    if (getenv("Q3MOE_RS_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "qwen3moe_run_state_alloc results match the hash");
}

int main(void) {
    printf("=== qwen3moe_run_state_alloc golden ===\n");
    RUN_TEST(test_grid);
    RUN_TEST(test_free_null);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
