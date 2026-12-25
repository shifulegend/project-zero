/*
 * tests/batch_scheduler_fixture.h -- shared by the batch scheduler golden tests: the stubs for
 * gen_session_*, the included scheduler sources (public names renamed), fixtures and slot set-up.
 */
#ifndef TN_TEST_BATCH_SCHEDULER_FIXTURE_H
#define TN_TEST_BATCH_SCHEDULER_FIXTURE_H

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
#define kv_make_room under_test_kv_make_room
#define kv_committed_total under_test_kv_committed_total
#define batch_scheduler_supported under_test_supported
#define batch_scheduler_create under_test_create
#define batch_scheduler_stop under_test_stop
#define batch_scheduler_destroy under_test_destroy
#define batch_scheduler_generate under_test_generate
#define batch_scheduler_reset_caches under_test_reset_caches
#define batch_scheduler_stats under_test_stats
#include "../src/api/batch_kv.c"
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


#endif
