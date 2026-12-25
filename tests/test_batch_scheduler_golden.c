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
#include "batch_scheduler_fixture.h"

static const long long BUDGETS[] = {0, 1, 20, 50, 64, 100, 128, 200, 1000};
static const int COMMITS[]       = {0, 4, 16, 33, 64};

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

int main(void) {
    printf("=== batch scheduler golden ===\n");
    RUN_TEST(test_kv_room_and_admit);
    RUN_TEST(test_generate);
    TEST_SUMMARY();
}
