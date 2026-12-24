/*
 * tests/test_kv_strategy_golden.c — select_kv_strategy_ex, kv_strategy_bytes_per_token and
 * kv_strategy_budget_tokens over a grid: free RAM at and one byte either side of every former tier
 * threshold (2, 5, 8 and 32 GiB), zero and negative; models with a context from 100 to 163,840
 * (around the 512 and 1024 windows), different layer, head and KV-head counts (including
 * n_kv_heads of zero) with and without an attention head dimension override; options absent or with
 * a requested context, RAM fraction (unset, small, above the cap, negative), KV type (F32, I8, I4,
 * and an unknown one) and an offload directory that does not exist (so free space is unknown) or,
 * for a model whose cache is tiny, a real one. Every result is checked against the formula
 * min(model length, --ctx-size, budget positions) floored at 512 (issue #121), and the hash of
 * all results pins the grid. (Re-recorded when the fixed 1024/512 tier windows were removed: the
 * old hash 0xfe94a4b470ab3a2f described the tiered sizing.)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/config.h"
#include "core/moe_config.h"
#include "kv_cache/kv_strategy.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x87b6fea4eefcc75bull
#define GIB ((tn_i64)1024 * 1024 * 1024)

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static const tn_i64 RAMS[] = {
    -100 * GIB,   -5,          0,           1,           GIB - 1,      2 * GIB - 1,
    2 * GIB,      2 * GIB + 1, 3 * GIB,     5 * GIB - 1, 5 * GIB,      5 * GIB + 1,
    8 * GIB - 1,  8 * GIB,     8 * GIB + 1, 16 * GIB,    32 * GIB - 1, 32 * GIB,
    32 * GIB + 1, 64 * GIB,    1024 * GIB,
};
static const int SEQS[]   = {100, 511, 512, 513, 1023, 1024, 1025, 4096, 32768, 163840};
static const int LAYERS[] = {0, 2, 24, 61};
static const int KVH[]    = {0, 2, 8, 16};

static int g_bad; /* grid cases where the result is not what the formula gives */

/* The context is min(model length, --ctx-size, positions the budget holds), floored at 512 when
 * the budget is what limits it (issue #121); budget_ctx is kv_strategy_budget_tokens. */
static void run_one(const Config *cfg, tn_i64 ram, const MoEConfig *mc,
                    const KVStrategyOptions *opt) {
    KVStrategyResult r = select_kv_strategy_ex(cfg, ram, mc, opt);
    tn_i64 pt          = kv_strategy_bytes_per_token(cfg, mc, opt);
    tn_i64 bt          = kv_strategy_budget_tokens(cfg, mc, ram, opt);
    mix(&r.max_seq_len, sizeof r.max_seq_len);
    mix(&pt, sizeof pt);
    mix(&bt, sizeof bt);
    int want = cfg->seq_len;
    if (opt && opt->ctx_size > 0 && opt->ctx_size < want) want = opt->ctx_size;
    int expect = want;
    if (pt > 0 && want > (bt < 512 ? 512 : bt)) expect = (int)(bt < 512 ? 512 : bt);
    if (r.max_seq_len != expect || r.budget_ctx != bt) g_bad++;
}

static Config make_cfg(int layers, int kv_heads, int seq_len) {
    Config cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.dim        = 2048;
    cfg.hidden_dim = 5632;
    cfg.n_layers   = layers;
    cfg.n_heads    = 16;
    cfg.n_kv_heads = kv_heads;
    cfg.vocab_size = 32000;
    cfg.seq_len    = seq_len;
    return cfg;
}

/* Every option combination for one model at one amount of free RAM. */
static void option_grid(const Config *cfg, tn_i64 ram, const MoEConfig *mc) {
    const int ctxs[]         = {0, 1, 100, 700, 3000, 1000000};
    const float fracs[]      = {0.0f, 0.1f, 0.5f, 0.95f, 2.0f, -1.0f};
    const int types[]        = {0, 1, 2, 7};
    const char *const dirs[] = {NULL, "/nonexistent_pz_kv_dir"};
    size_t nc = sizeof ctxs / sizeof ctxs[0], nf = sizeof fracs / sizeof fracs[0];
    size_t nt = sizeof types / sizeof types[0];
    for (size_t i = 0; i < nc * nf * nt * 2; i++) {
        size_t c = i % nc, f = (i / nc) % nf, t = (i / (nc * nf)) % nt, d = i / (nc * nf * nt);
        KVStrategyOptions o = {ctxs[c], fracs[f], types[t], dirs[d]};
        run_one(cfg, ram, (c + f) % 2 ? mc : NULL, &o);
    }
}

static void model_grid(tn_i64 ram) {
    MoEConfig mc;
    memset(&mc, 0, sizeof mc);
    mc.attn_head_dim = 256;
    for (size_t si = 0; si < sizeof SEQS / sizeof SEQS[0]; si++)
        for (size_t li = 0; li < sizeof LAYERS / sizeof LAYERS[0]; li++)
            for (size_t ki = 0; ki < sizeof KVH / sizeof KVH[0]; ki++) {
                Config cfg = make_cfg(LAYERS[li], KVH[ki], SEQS[si]);
                run_one(&cfg, ram, NULL, NULL);
                run_one(&cfg, ram, &mc, NULL);
                option_grid(&cfg, ram, &mc);
            }
}

static void test_strategy_golden(void) {
    for (size_t ri = 0; ri < sizeof RAMS / sizeof RAMS[0]; ri++) model_grid(RAMS[ri]);
    /* a model whose whole cache is tiny: the answer does not depend on the disk's free space */
    Config tiny;
    memset(&tiny, 0, sizeof tiny);
    tiny.dim               = 64;
    tiny.hidden_dim        = 128;
    tiny.n_layers          = 2;
    tiny.n_heads           = 2;
    tiny.n_kv_heads        = 2;
    tiny.vocab_size        = 100;
    tiny.seq_len           = 100;
    KVStrategyOptions disk = {0, 0.0f, 0, "/tmp"};
    for (size_t ri = 0; ri < sizeof RAMS / sizeof RAMS[0]; ri++) {
        KVStrategyResult r = select_kv_strategy_ex(&tiny, RAMS[ri], NULL, &disk);
        mix(&r.max_seq_len, sizeof r.max_seq_len);
        if (r.max_seq_len != tiny.seq_len) g_bad++; /* the tiny cache always fits */
    }
    TEST_ASSERT(g_bad == 0, "every grid result equals the formula");
    if (getenv("KV_STRATEGY_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "KV strategy results match the recorded hash");
}

int main(void) {
    printf("=== KV strategy golden ===\n");
    RUN_TEST(test_strategy_golden);
    TEST_SUMMARY();
}
