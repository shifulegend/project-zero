/*
 * tests/test_kv_sizing.c — the automatic context length (issue #121): the model's own length,
 * limited only by what the KV budget holds (60% of free RAM by default, at the chosen --kv-type)
 * and by --ctx-size, and the reason it reports. The old RAM tiers cut it to a 1024 window.
 */
#include <stdio.h>
#include <string.h>

#include "core/config.h"
#include "kv_cache/kv_strategy.h"
#include "test_harness.h"

/* One position costs 32 layers * 8 KV heads * 128 head_dim * 2 (K+V) * 4 B = 256 KiB at F32; the
 * default budget is 60% of free RAM. Every case below follows from those two numbers. */
#define POS_BYTES ((tn_i64)262144)
#define GIB1 ((tn_i64)1024 * 1024 * 1024)

static void test_sizing_fits_whole_context(void) {
    Config cfg = {.dim        = 4096,
                  .hidden_dim = 11008,
                  .n_layers   = 32,
                  .n_heads    = 32,
                  .n_kv_heads = 8,
                  .vocab_size = 32000,
                  .seq_len    = 4096};
    /* The model's own context is used whenever the budget holds it, at any RAM size above ~1.2 GB:
     * the old tiers cut a 6 GB host to a 1024 window (issue #121). */
    tn_i64 rams[] = {36 * GIB1, 10 * GIB1, 6 * GIB1, 3 * GIB1};
    for (int i = 0; i < 4; i++) {
        KVStrategyResult r = select_kv_strategy(&cfg, rams[i], NULL);
        TEST_ASSERT_EQ(r.max_seq_len, 4096, "full model context when the budget holds it");
        TEST_ASSERT(r.limit == KV_LIMIT_MODEL, "limit is the model's own context");
        TEST_ASSERT(r.budget_ctx >= 4096, "budget holds at least the context");
    }
    cfg.seq_len        = 8192; /* the issue's 8192-token model on ~7 GB free */
    KVStrategyResult u = select_kv_strategy(&cfg, 7 * GIB1, NULL);
    TEST_ASSERT_EQ(u.max_seq_len, 8192, "8192-token model keeps all 8192 tokens on 7 GB free");
}

static void test_sizing_budget_limits_context(void) {
    Config cfg         = {.dim        = 4096,
                          .hidden_dim = 11008,
                          .n_layers   = 32,
                          .n_heads    = 32,
                          .n_kv_heads = 8,
                          .vocab_size = 32000,
                          .seq_len    = 4096};
    tn_i64 ram         = 512 * 1024 * 1024;
    KVStrategyResult r = select_kv_strategy(&cfg, ram, NULL);
    TEST_ASSERT(r.limit == KV_LIMIT_BUDGET, "a small budget is reported as the limit");
    TEST_ASSERT_EQ(r.max_seq_len, (int)r.budget_ctx, "context is exactly what the budget holds");
    TEST_ASSERT_EQ(r.budget_ctx,
                   (tn_i64)((double)ram * (double)KV_DEFAULT_RAM_FRACTION) / POS_BYTES,
                   "budget_ctx = 60% of RAM / bytes per position");
    TEST_ASSERT(r.max_seq_len > 512 && r.max_seq_len < 4096, "between the floor and the model");

    cfg.seq_len           = (int)r.budget_ctx + 1; /* one position over what the budget holds */
    KVStrategyResult edge = select_kv_strategy(&cfg, ram, NULL);
    TEST_ASSERT_EQ(edge.max_seq_len, (int)r.budget_ctx, "one over the budget is cut by one");
    cfg.seq_len = (int)r.budget_ctx; /* exactly what it holds */
    TEST_ASSERT(select_kv_strategy(&cfg, ram, NULL).limit == KV_LIMIT_MODEL,
                "an exact fit is fine");
    cfg.seq_len = 4096;

    KVStrategyResult t = select_kv_strategy(&cfg, 100 * 1024 * 1024, NULL);
    TEST_ASSERT_EQ(t.max_seq_len, 512, "never below 512 positions");
    TEST_ASSERT(t.limit == KV_LIMIT_BUDGET, "the floor is still the budget's doing");

    KVStrategyOptions i8 = {0, 0.0f, 1, NULL}; /* --kv-type i8 holds more positions */
    KVStrategyResult q   = select_kv_strategy_ex(&cfg, ram, NULL, &i8);
    TEST_ASSERT(q.budget_ctx > r.budget_ctx, "a quantized cache fits more positions");
}

static void test_sizing_request_limit(void) {
    Config cfg            = {.dim        = 4096,
                             .hidden_dim = 11008,
                             .n_layers   = 32,
                             .n_heads    = 32,
                             .n_kv_heads = 8,
                             .vocab_size = 32000,
                             .seq_len    = 4096};
    KVStrategyOptions ask = {2000, 0.0f, 0, NULL};
    KVStrategyResult r    = select_kv_strategy_ex(&cfg, 36 * GIB1, NULL, &ask);
    TEST_ASSERT_EQ(r.max_seq_len, 2000, "--ctx-size below the model's context is honoured");
    TEST_ASSERT(r.limit == KV_LIMIT_REQUEST, "limit is the request");
    KVStrategyOptions more = {100000, 0.0f, 0, NULL};
    KVStrategyResult m     = select_kv_strategy_ex(&cfg, 36 * GIB1, NULL, &more);
    TEST_ASSERT(m.max_seq_len == 4096 && m.limit == KV_LIMIT_MODEL, "capped at the model's length");
    KVStrategyResult b = select_kv_strategy_ex(&cfg, 512 * 1024 * 1024, NULL, &more);
    TEST_ASSERT(b.limit == KV_LIMIT_BUDGET && b.max_seq_len < 4096, "a request over budget is cut");
}

static void test_sizing_names(void) {
    TEST_ASSERT(strcmp(kv_limit_name(KV_LIMIT_MODEL), "the model's full context") == 0, "model");
    TEST_ASSERT(strcmp(kv_limit_name(KV_LIMIT_BUDGET), "limited by the budget") == 0, "budget");
    TEST_ASSERT(strcmp(kv_limit_name(KV_LIMIT_REQUEST), "--ctx-size") == 0, "request");
}

int main(void) {
    RUN_TEST(test_sizing_fits_whole_context);
    RUN_TEST(test_sizing_budget_limits_context);
    RUN_TEST(test_sizing_request_limit);
    RUN_TEST(test_sizing_names);
    TEST_SUMMARY();
}
