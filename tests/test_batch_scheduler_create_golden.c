/*
 * tests/test_batch_scheduler_create_golden.c -- the argument checks of batch_scheduler_create and
 * batch_scheduler_supported (they return before anything is built), and kv_make_room with an idle
 * slot whose KV memory cannot be released. Fixtures: batch_scheduler_fixture.h.
 * PZ_GOLDEN_PRINT=1 prints the hash.
 */
#include "batch_scheduler_fixture.h"

/* ── argument checks of create / supported ──────────────────────────────────── */
static Config tiny_config(void) {
    Config cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.dim = 16, cfg.hidden_dim = 32, cfg.n_layers = 1, cfg.n_heads = 2, cfg.n_kv_heads = 2;
    cfg.vocab_size = 8, cfg.seq_len = 600, cfg.rms_norm_eps = 1e-5f, cfg.rope_freq_scale = 1.0f;
    return cfg;
}

static void create_once(const Config *c, const TransformerWeights *w, RunState *s0, PrefixCache *pc,
                        Tokenizer *tok, const BatchSchedulerOptions *opt, int null_mask) {
    BatchScheduler *r =
        under_test_create((null_mask & 1) ? NULL : c, (null_mask & 2) ? NULL : w,
                          (null_mask & 4) ? NULL : s0, (null_mask & 8) ? NULL : pc, NULL, NULL,
                          (null_mask & 16) ? NULL : tok, NULL, (null_mask & 32) ? NULL : opt);
    mix_i(r != NULL);
    if (!r) return;
    BatchSchedulerStats st;
    under_test_stats(r, &st);
    mix_i(st.n_slots), mix_i(st.active), mix_i(st.pending), mix_i(st.kv_budget_tokens);
    under_test_destroy(r);
}

static void create_shapes(const Config *cfg, TransformerWeights *w, RunState *slot0,
                          PrefixCache *pc, Tokenizer *tok, int mask, int n_slots) {
    BatchSchedulerOptions opt;
    memset(&opt, 0, sizeof opt);
    for (int d = -1; d <= 1; d++) {
        opt.n_slots          = n_slots;
        opt.max_batch_rows   = n_slots + d;
        opt.kv_budget_tokens = 40 + d;
        if (mask == 0 || mask == 32 || (mask & 1) || n_slots == 2)
            create_once(cfg, w, slot0, pc, tok, &opt, mask);
    }
}

static void create_sweep(const Config *cfg, TransformerWeights *w, RunState *slot0, PrefixCache *pc,
                         Tokenizer *tok) {
    int ns[] = {-3, 0, 1, 2, 3};
    for (int mask = 0; mask < 64; mask++)
        for (size_t i = 0; i < sizeof ns / sizeof *ns; i++)
            create_shapes(cfg, w, slot0, pc, tok, mask, ns[i]);
}

static void supported_sweep(void) {
    for (int bits = 0; bits < 128; bits++) {
        TransformerWeights w2;
        MoEConfig m2;
        RunState s2;
        memset(&w2, 0, sizeof w2), memset(&m2, 0, sizeof m2), memset(&s2, 0, sizeof s2);
        w2.q35.is_q2_0_model = bits & 1;
        m2.is_moe            = (bits >> 1) & 1;
        m2.mla.enabled       = (bits >> 2) & 1;
        m2.has_linear_attn   = (bits >> 3) & 1;
        m2.has_qk_norm       = (bits >> 4) & 1;
        m2.is_ssm            = (bits >> 5) & 1;
        if ((bits >> 6) & 1) s2.dist = (void *)&g_pstore_dummy;
        mix_i(under_test_supported(&w2, &m2, &s2));
        mix_i(under_test_supported(&w2, NULL, &s2));
    }
}

static void test_create_args(void) {
    g_hash     = 0xcbf29ce484222325ull;
    Config cfg = tiny_config();
    TransformerWeights w;
    RunState slot0;
    PrefixCache pc;
    Tokenizer tok;
    BatchSchedulerOptions opt;
    memset(&w, 0, sizeof w), memset(&pc, 0, sizeof pc), memset(&tok, 0, sizeof tok);
    TEST_ASSERT(run_state_alloc(&slot0, &cfg, 96) == TN_OK, "slot 0 run state");
    create_sweep(&cfg, &w, &slot0, &pc, &tok);
    run_state_free(&slot0);
    prefix_cache_free(&pc);
    RunState dist;
    TEST_ASSERT(run_state_alloc(&dist, &cfg, 96) == TN_OK, "distributed run state");
    dist.dist = (void *)&g_pstore_dummy; /* not local: the scheduler refuses the model */
    memset(&opt, 0, sizeof opt);
    opt.n_slots = 2, opt.max_batch_rows = 4;
    create_once(&cfg, &w, &dist, &pc, &tok, &opt, 0);
    run_state_free(&dist);
    supported_sweep();
    if (getenv("PZ_GOLDEN_PRINT"))
        fprintf(stderr, "create 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == HASH_CREATE, "create argument checks match the recorded hash");
}

/* An idle slot whose KV memory cannot be released used to be picked as the victim again and again,
 * spinning with the scheduler lock held (2026-12-24). It now ends the search: the request waits
 * for an active one to finish, or starts when none is running. */
static void test_unreleasable_victim(void) {
    fixture_init();
    BatchScheduler sc;
    setup_sched(&sc, 2, 40);
    for (int i = 0; i < 2; i++) {
        g_rs[i].key_cache    = (float *)g_kv[i][0];
        g_rs[i].value_cache  = (float *)g_kv[i][1];
        g_rs[i].kv_committed = 30;
        sc.slots[i].job      = NULL;
    }
    g_rs[1].key_cache             = NULL; /* slot 1 cannot give its memory back */
    g_jobs[0].j.g.prompt.n_tokens = 30;
    g_jobs[0].j.g.req.max_tokens  = 0;
    alarm(20); /* a regression spins forever: fail the run instead */
    sc.n_active = 1;
    TEST_ASSERT(kv_make_room(&sc, 0, 2, &g_jobs[0].j) == 0, "waits while a request is active");
    sc.n_active = 0;
    TEST_ASSERT(kv_make_room(&sc, 0, 2, &g_jobs[0].j) == 1, "starts when nothing is running");
    alarm(0);
    free_sched(&sc);
    fixture_free();
}

int main(void) {
    printf("=== batch scheduler create golden ===\n");
    (void)rnd; /* shared fixture helper, unused here */
    RUN_TEST(test_create_args);
    RUN_TEST(test_unreleasable_victim);
    TEST_SUMMARY();
    return 0;
}
