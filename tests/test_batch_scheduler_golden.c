/*
 * tests/test_batch_scheduler_golden.c -- the scheduler's admission and KV-budget logic without a
 * model. The source file is included here (its functions are static; the public names and the
 * three gen_session_* calls it makes are renamed to stubs that log what they were asked), then:
 *  - kv_make_room over 30,000 generated states: up to four slots with committed positions, busy
 *    and idle, a budget, a request size, a prefix match and an active count; the answer and every
 *    slot's committed positions and prefix length afterwards are hashed;
 *  - admit over 6,000 generated states: slots busy or idle, a staged job or not, up to five
 *    pending jobs (prepare fails, an abort already set, cache use, sizes), a stopping flag and a
 *    budget; the stub call log, every job's final state, the queue, the slots and the counters
 *    are hashed;
 *  - batch_scheduler_generate against a feeder thread that plays the scheduler thread: queued
 *    pieces (empty, long, many), a callback that stops early, no callback, no stats, a stopped
 *    scheduler; the callback sequence and the stats the call leaves are hashed;
 *  - the argument checks of batch_scheduler_create, which return NULL before anything is built.
 * The constants were recorded from the code before the four functions were split.
 * PZ_GOLDEN_PRINT=1 prints the hashes.
 */
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "api/batch_scheduler.h"
#include "api/batch_scheduler_internal.h"
#include "core/log.h"
#include "kv_cache/kv_quant_ops.h"
#include "runtime/run_state.h"
#include "runtime/spec_scratch.h"
#include "test_harness.h"
#include "transformer/forward.h"
#include "transformer/gen_session.h"

#define HASH_KV_ROOM 0xf75583ffdcca8b42ull
#define HASH_ADMIT 0xf12cea3936275814ull
#define HASH_GENERATE 0x17e7abce51e14ff5ull
#define HASH_CREATE 0x1188b2c3d3fe8865ull

#define MAXS 4
#define MAXJ 6
#define SEQ 64

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_i(long long v) {
    mix(&v, sizeof v);
}

typedef struct {
    int ok, ntok, maxtok, seed;
} Script;
typedef struct {
    BatchJob j; /* first member: a BatchJob * is an FJob * */
    int id;
    int toks[SEQ];
    Script sc;
} FJob;

static FJob g_jobs[MAXJ], g_busy[MAXS];
static RunState g_rs[MAXS];
static PrefixCache g_pc[MAXS];
static int g_pc_tok[MAXS][SEQ];
static Config g_cfg;
static void *g_kv[MAXS][2];
static char g_pstore_dummy;

static FJob *fjob_of_gen(GenSession *g) {
    return (FJob *)((char *)g - offsetof(BatchJob, g));
}

static int slot_index(const RunState *s) {
    for (int i = 0; i < MAXS; i++)
        if (&g_rs[i] == s) return i;
    return -1;
}

/* ── stubs for the three gen_session calls admit makes ─────────────────────── */
static int stub_prepare(GenSession *g, const Config *cfg, const TransformerWeights *w,
                        const MoEConfig *mc, Tokenizer *tok, ThreadPool *tp, const char *prompt,
                        const GenerationParams *gp, TokenCallback cb, void *ud) {
    (void)cfg, (void)w, (void)mc, (void)tok, (void)tp, (void)gp, (void)cb, (void)ud;
    const Script *sc = (const Script *)prompt;
    FJob *fj         = fjob_of_gen(g);
    mix_i(1), mix_i(fj->id), mix_i(sc->ok);
    if (!sc->ok) return -1;
    for (int i = 0; i < sc->ntok; i++) fj->toks[i] = (sc->seed * 7 + i * 3) % 3;
    g->prompt.tokens   = fj->toks;
    g->prompt.n_tokens = sc->ntok;
    g->req.max_tokens  = sc->maxtok;
    return 0;
}

static int stub_start(GenSession *g, RunState *s, PrefixCache *pc, PromptStore *ps) {
    FJob *fj = fjob_of_gen(g);
    mix_i(2), mix_i(fj->id), mix_i(slot_index(s)), mix_i(pc != NULL), mix_i(ps != NULL);
    long long want = g->prompt.n_tokens + (g->req.max_tokens > 0 ? g->req.max_tokens : 0);
    if (want > SEQ) want = SEQ;
    if (want > s->kv_committed) s->kv_committed = (int)want;
    return 0;
}

static void stub_end(GenSession *g) {
    mix_i(3), mix_i(fjob_of_gen(g)->id);
}

#define gen_session_prepare stub_prepare
#define gen_session_start stub_start
#define gen_session_end stub_end
#define batch_scheduler_supported under_test_supported
#define batch_scheduler_create under_test_create
#define batch_scheduler_stop under_test_stop
#define batch_scheduler_destroy under_test_destroy
#define batch_scheduler_generate under_test_generate
#define batch_scheduler_reset_caches under_test_reset_caches
#define batch_scheduler_stats under_test_stats
#include "../src/api/batch_scheduler.c"

static uint32_t g_seed = 20261224;
static uint32_t rnd(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed >> 8;
}
#define PICK(arr) ((arr)[rnd() % (sizeof(arr) / sizeof *(arr))])

/* Page-aligned so that madvise can release it, as for a real KV cache. */
static void *page_buf(void) {
    void *p = NULL;
    return posix_memalign(&p, 4096, 16384) == 0 ? p : NULL;
}

static void fixture_init(void) {
    memset(&g_cfg, 0, sizeof g_cfg);
    g_cfg.dim = 64, g_cfg.n_heads = 1, g_cfg.n_kv_heads = 1, g_cfg.n_layers = 1;
    g_cfg.seq_len = SEQ, g_cfg.vocab_size = 8;
    for (int i = 0; i < MAXS; i++) {
        memset(&g_rs[i], 0, sizeof g_rs[i]);
        g_rs[i].max_seq_len = SEQ;
        g_rs[i].kvs.type    = KV_TYPE_F32;
        g_rs[i].key_cache   = (float *)page_buf();
        g_rs[i].value_cache = (float *)page_buf();
        g_pc[i].tokens      = g_pc_tok[i];
        g_pc[i].capacity    = SEQ;
        g_kv[i][0]          = g_rs[i].key_cache;
        g_kv[i][1]          = g_rs[i].value_cache;
        memset(g_rs[i].key_cache, 1, 16384);
        memset(g_rs[i].value_cache, 1, 16384);
        pthread_cond_init(&g_busy[i].j.cv, NULL);
    }
    for (int i = 0; i < MAXJ; i++) {
        g_jobs[i].id = i;
        pthread_cond_init(&g_jobs[i].j.cv, NULL);
    }
}

static void fixture_free(void) {
    for (int i = 0; i < MAXS; i++) {
        free(g_kv[i][0]);
        free(g_kv[i][1]);
        pthread_cond_destroy(&g_busy[i].j.cv);
    }
    for (int i = 0; i < MAXJ; i++) pthread_cond_destroy(&g_jobs[i].j.cv);
}

static const long long BUDGETS[] = {0, 1, 20, 50, 64, 100, 128, 200, 1000};
static const int COMMITS[]       = {0, 4, 16, 33, 64};

static void setup_sched(BatchScheduler *sc, int n_slots, long long budget) {
    memset(sc, 0, sizeof *sc);
    sc->cfg                  = &g_cfg;
    sc->pstore               = (PromptStore *)&g_pstore_dummy;
    sc->opt.n_slots          = n_slots;
    sc->opt.max_batch_rows   = n_slots;
    sc->opt.kv_budget_tokens = budget;
    sc->slots                = (BatchSlot *)calloc((size_t)n_slots, sizeof(BatchSlot));
    pthread_mutex_init(&sc->mu, NULL);
    pthread_cond_init(&sc->cv, NULL);
    for (int i = 0; i < n_slots; i++) {
        sc->slots[i].s  = &g_rs[i];
        sc->slots[i].pc = &g_pc[i];
    }
}

static void free_sched(BatchScheduler *sc) {
    pthread_mutex_destroy(&sc->mu);
    pthread_cond_destroy(&sc->cv);
    free(sc->slots);
}

/* Random committed positions, prefix caches and (for a third of them) a running job. */
static void random_slots(BatchScheduler *sc) {
    for (int i = 0; i < sc->opt.n_slots; i++) {
        g_rs[i].key_cache    = (float *)g_kv[i][0];
        g_rs[i].value_cache  = (float *)g_kv[i][1];
        g_rs[i].kv_committed = PICK(COMMITS);
        g_pc[i].n            = (int)(rnd() % 9);
        for (int k = 0; k < SEQ; k++) g_pc_tok[i][k] = (int)(rnd() % 3);
        sc->slots[i].job = (rnd() % 3 == 0) ? &g_busy[i].j : NULL;
        if (sc->slots[i].job) sc->n_active++;
        sc->slots[i].admit_seq = rnd() % 50;
    }
}

static void mix_slots(const BatchScheduler *sc) {
    for (int i = 0; i < sc->opt.n_slots; i++) {
        mix_i(g_rs[i].kv_committed);
        mix_i(g_pc[i].n);
    }
}

static void case_kv_room(void) {
    static const int NTOK[] = {0, 1, 10, 30, 63, 64, 100};
    static const int MAXT[] = {-5, 0, 1, 20, 64};
    int n                   = 1 + (int)(rnd() % MAXS);
    BatchScheduler sc;
    setup_sched(&sc, n, PICK(BUDGETS));
    random_slots(&sc);
    FJob *job                = &g_jobs[0];
    job->j.g.prompt.n_tokens = PICK(NTOK);
    job->j.g.req.max_tokens  = PICK(MAXT);
    int idx                  = (int)(rnd() % (unsigned)n);
    if (rnd() % 4 == 0) g_rs[idx].key_cache = NULL; /* its own KV cannot be released */
    sc.n_active = (int)(rnd() % 4);
    int match   = (int)(rnd() & 1) * 2;
    mix_i(kv_make_room(&sc, idx, match, &job->j));
    mix_slots(&sc);
    free_sched(&sc);
}

static void reset_job(FJob *fj, BatchScheduler *sc) {
    pthread_cond_destroy(&fj->j.cv);
    memset(&fj->j, 0, sizeof fj->j);
    pthread_cond_init(&fj->j.cv, NULL);
    static const int MAXT[] = {-1, 0, 5, 20, 40};
    fj->sc.ok               = rnd() % 5 != 0;
    fj->sc.ntok             = 1 + (int)(rnd() % 30);
    fj->sc.maxtok           = PICK(MAXT);
    fj->sc.seed             = (int)(rnd() % 5);
    fj->j.prompt            = (const char *)&fj->sc;
    fj->j.use_cache         = (int)(rnd() & 1);
    fj->j.abort             = rnd() % 7 == 0;
    fj->j.sched             = sc;
}

static int job_id(const BatchJob *j) {
    if (!j) return -1;
    for (int i = 0; i < MAXJ; i++)
        if (j == &g_jobs[i].j) return i;
    return 100;
}

static void mix_admit_result(const BatchScheduler *sc, const BatchJob *staged) {
    for (int i = 0; i < MAXJ; i++) mix_i(g_jobs[i].j.done), mix_i(g_jobs[i].j.abort);
    for (const BatchJob *q = sc->pend_head; q; q = q->next) mix_i(job_id(q));
    mix_i(job_id(sc->pend_tail)), mix_i(job_id(staged));
    for (int i = 0; i < sc->opt.n_slots; i++) {
        mix_i(job_id(sc->slots[i].job));
        mix_i((long long)sc->slots[i].admit_seq);
    }
    mix_slots(sc);
    mix_i(sc->n_pending), mix_i(sc->n_active), mix_i(sc->kv_committed), mix_i((long long)sc->seq);
}

static void queue_jobs(BatchScheduler *sc, int k) {
    for (int i = 0; i < k; i++) {
        reset_job(&g_jobs[i], sc);
        if (sc->pend_tail)
            sc->pend_tail->next = &g_jobs[i].j;
        else
            sc->pend_head = &g_jobs[i].j;
        sc->pend_tail = &g_jobs[i].j;
        sc->n_pending++;
    }
}

static void case_admit(void) {
    int n = 1 + (int)(rnd() % 3);
    BatchScheduler sc;
    setup_sched(&sc, n, PICK(BUDGETS));
    random_slots(&sc);
    queue_jobs(&sc, (int)(rnd() % 6));
    BatchJob *staged = NULL;
    if (rnd() % 4 == 0) { /* a job prepared by an earlier call */
        FJob *fj = &g_jobs[MAXJ - 1];
        reset_job(fj, &sc);
        fj->sc.ok = 1;
        stub_prepare(&fj->j.g, NULL, NULL, NULL, NULL, NULL, fj->j.prompt, NULL, NULL, NULL);
        staged = &fj->j;
        sc.n_pending++;
    }
    sc.stopping = rnd() % 8 == 0;
    pthread_mutex_lock(&sc.mu);
    admit(&sc, &staged);
    pthread_mutex_unlock(&sc.mu);
    mix_admit_result(&sc, staged);
    free_sched(&sc);
}

static void test_kv_room_and_admit(void) {
    fixture_init();
    for (int i = 0; i < 30000; i++) case_kv_room();
    unsigned long long h = g_hash;
    if (getenv("PZ_GOLDEN_PRINT")) fprintf(stderr, "kv_room 0x%016llxull\n", h);
    TEST_ASSERT(h == HASH_KV_ROOM, "kv_make_room matches the recorded hash");
    g_hash = 0xcbf29ce484222325ull;
    for (int i = 0; i < 6000; i++) case_admit();
    if (getenv("PZ_GOLDEN_PRINT"))
        fprintf(stderr, "admit 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == HASH_ADMIT, "admit matches the recorded hash");
    fixture_free();
}

/* ── batch_scheduler_generate against a feeder thread ───────────────────────── */
typedef struct {
    BatchScheduler *sc;
    int n_pieces;
    int wait_abort; /* hold the job open until the consumer has stopped it (bounded wait) */
    int saw_abort;
} Feed;

static void *feeder(void *arg) {
    Feed *f            = (Feed *)arg;
    BatchScheduler *sc = f->sc;
    pthread_mutex_lock(&sc->mu);
    while (!sc->pend_head) pthread_cond_wait(&sc->cv, &sc->mu);
    BatchJob *job = sc->pend_head;
    sc->pend_head = job->next;
    if (!sc->pend_head) sc->pend_tail = NULL;
    sc->n_pending--;
    pthread_mutex_unlock(&sc->mu);
    char big[1600];
    memset(big, 'x', sizeof big);
    big[sizeof big - 1] = '\0';
    for (int i = 0; i < f->n_pieces; i++) {
        char small[32];
        snprintf(small, sizeof small, "p%d", i);
        const char *piece = i % 7 == 0 ? "" : (i % 11 == 5 ? big : small);
        job_enqueue(piece, job);
    }
    job_enqueue(NULL, job);
    for (int spin = 0; f->wait_abort && spin < 200000; spin++) {
        pthread_mutex_lock(&sc->mu);
        f->saw_abort = job->abort;
        pthread_mutex_unlock(&sc->mu);
        if (f->saw_abort) break;
        nanosleep(&(struct timespec){0, 10000}, NULL);
    }
    pthread_mutex_lock(&sc->mu);
    job_finish_locked(job);
    pthread_mutex_unlock(&sc->mu);
    return NULL;
}

typedef struct {
    int calls, stop_after;
} Sink;

static int sink_cb(const char *piece, void *ud) {
    Sink *k = (Sink *)ud;
    k->calls++;
    mix_i((long long)strlen(piece)), mix(piece, strlen(piece));
    return k->stop_after > 0 && k->calls >= k->stop_after;
}

/* Variant 1 passes no callback, so nothing can stop the job. */
static int k_cb(int variant) {
    return variant != 1;
}

static void case_generate(int n_pieces, int stop_after, int variant, int stopping) {
    BatchScheduler sc;
    setup_sched(&sc, 1, 0);
    sc.stopping = stopping;
    GenerationStats st;
    GenerationParams gp;
    memset(&gp, 0, sizeof gp);
    memset(&st, 0xAB, sizeof st);
    gp.stats = variant == 2 ? NULL : &st;
    Sink k   = {0, stop_after};
    Feed f   = {&sc, n_pieces, stop_after > 0 && n_pieces >= stop_after && k_cb(variant), 0};
    pthread_t th;
    int feed = !stopping;
    if (feed) pthread_create(&th, NULL, feeder, &f);
    under_test_generate(&sc, "prompt", variant == 3 ? NULL : &gp, variant & 1,
                        variant == 1 ? NULL : sink_cb, &k);
    if (feed) pthread_join(th, NULL);
    mix_i(k.calls), mix_i(sc.n_pending), mix_i(f.saw_abort);
    if (variant != 2 && variant != 3) mix(&st, sizeof st);
    free_sched(&sc);
}

static void test_generate(void) {
    static const int PIECES[] = {0, 1, 5, 40, 200};
    static const int STOPS[]  = {0, 1, 3, 17};
    g_hash                    = 0xcbf29ce484222325ull;
    for (size_t a = 0; a < sizeof PIECES / sizeof *PIECES; a++)
        for (size_t b = 0; b < sizeof STOPS / sizeof *STOPS; b++)
            for (int v = 0; v < 4; v++) case_generate(PIECES[a], STOPS[b], v, 0);
    for (int v = 0; v < 4; v++) case_generate(3, 0, v, 1);
    if (getenv("PZ_GOLDEN_PRINT"))
        fprintf(stderr, "generate 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == HASH_GENERATE, "generate matches the recorded hash");
}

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
    printf("=== batch scheduler golden ===\n");
    RUN_TEST(test_kv_room_and_admit);
    RUN_TEST(test_generate);
    RUN_TEST(test_create_args);
    RUN_TEST(test_unreleasable_victim);
    TEST_SUMMARY();
}
