/*
 * Phase 23 stage 2b — src/api/batch_scheduler.c
 * See include/api/batch_scheduler.h for responsibility.
 */

#include "api/batch_scheduler.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/batch_scheduler_internal.h"
#include "core/log.h"
#include "runtime/run_state.h"
#include "runtime/spec_scratch.h"
#include "transformer/forward.h"
#include "transformer/gen_session.h"

int batch_scheduler_supported(const TransformerWeights *w, const MoEConfig *mc, const RunState *s) {
    return !s->dist && transformer_forward_multi_supported(w, mc);
}

/* ── Output channel ───────────────────────────────────────────────────── */

/* GenSession callback, on the scheduler thread: queue the piece for the
 * request's own thread. Returns non-zero once that thread asked to stop. */
static int job_enqueue(const char *piece, void *userdata) {
    BatchJob *job         = (BatchJob *)userdata;
    BatchScheduler *sched = job->sched;
    size_t n              = piece ? strlen(piece) : 0;
    pthread_mutex_lock(&sched->mu);
    int stop = job->abort;
    if (!stop && piece) {
        if (job->out_len + n + 1 > job->out_cap) {
            size_t cap = job->out_cap ? job->out_cap * 2 : BATCH_JOB_OUT_INIT_CAP;
            while (cap < job->out_len + n + 1) cap *= 2;
            char *nb = (char *)realloc(job->out, cap);
            if (!nb) {
                job->abort = stop = 1;
            } else {
                job->out     = nb;
                job->out_cap = cap;
            }
        }
        if (!stop) {
            memcpy(job->out + job->out_len, piece, n + 1);
            job->out_len += n + 1;
            job->out_pieces++;
            pthread_cond_signal(&job->cv);
        }
    }
    pthread_mutex_unlock(&sched->mu);
    return stop;
}

static void job_finish_locked(BatchJob *job) {
    job->done = 1;
    pthread_cond_signal(&job->cv);
}

/* ── Slots and KV budget ──────────────────────────────────────────────── */

static long long kv_need(const GenSession *g, const Config *cfg) {
    long long need = g->prompt.n_tokens + (g->req.max_tokens > 0 ? g->req.max_tokens : 0);
    return need < cfg->seq_len ? need : cfg->seq_len;
}

static long long kv_committed_total(const BatchScheduler *sched) {
    long long t = 0;
    for (int i = 0; i < sched->opt.n_slots; i++) t += sched->slots[i].s->kv_committed;
    return t;
}

/* Drops the slot's cached prefix and gives its KV memory back; returns the positions released
 * (0 when nothing could be released). */
static int slot_release_kv(BatchScheduler *sched, BatchSlot *slot) {
    prefix_cache_reset(slot->pc); /* the cached prefix is about to vanish */
    return run_state_kv_release(slot->s, sched->cfg);
}

/* Free slot best suited to the job: the longest reusable prefix, else the
 * least memory already committed (keeps other slots' caches warm). */
static int pick_slot(BatchScheduler *sched, const BatchJob *job, int *match_out) {
    int best = -1, best_match = -1;
    long long best_commit = 0;
    const GenPrompt *jp   = &job->g.prompt;
    for (int i = 0; i < sched->opt.n_slots; i++) {
        BatchSlot *slot = &sched->slots[i];
        if (slot->job) continue;
        int m       = job->use_cache ? prefix_cache_match(slot->pc, jp->tokens, jp->n_tokens) : 0;
        long long c = slot->s->kv_committed;
        if (best < 0 || m > best_match || (m == best_match && c < best_commit)) {
            best        = i;
            best_match  = m;
            best_commit = c;
        }
    }
    *match_out = best_match;
    return best;
}

/* Total committed positions if slot `idx` were to hold `need` (it keeps what it has when that is
 * more). */
static long long kv_after_start(const BatchScheduler *sched, int idx, long long need) {
    long long own_c = sched->slots[idx].s->kv_committed;
    return kv_committed_total(sched) - own_c + (own_c > need ? own_c : need);
}

/* The idle slot other than `idx` that holds the most memory; -1 if none holds any. */
static int pick_victim(const BatchScheduler *sched, int idx) {
    int victim = -1;
    for (int i = 0; i < sched->opt.n_slots; i++) {
        const BatchSlot *slot = &sched->slots[i];
        if (i == idx || slot->job || slot->s->kv_committed <= 0) continue;
        if (victim < 0 || slot->s->kv_committed > sched->slots[victim].s->kv_committed) victim = i;
    }
    return victim;
}

/* Shrinks slot `idx`'s own KV when it holds more than the request needs and no cached prefix of
 * the request would be lost; 1 when memory was released. */
static int release_own_excess(BatchScheduler *sched, int idx, int match, long long need) {
    BatchSlot *own = &sched->slots[idx];
    if (own->s->kv_committed <= need || match != 0) return 0;
    if (run_state_kv_release(own->s, sched->cfg) <= 0) return 0;
    prefix_cache_reset(own->pc);
    return 1;
}

/* Makes room for job on slot `idx`; returns 1 when it may start now. */
static int kv_make_room(BatchScheduler *sched, int idx, int match, const BatchJob *job) {
    long long budget = sched->opt.kv_budget_tokens;
    if (budget <= 0) return 1;
    long long need = kv_need(&job->g, sched->cfg);
    while (kv_after_start(sched, idx, need) > budget) {
        /* Release the idle slot holding the most memory. A slot whose memory cannot be released
         * would be picked again forever: stop and wait like for active requests (2026-12-24). */
        int victim = pick_victim(sched, idx);
        if (victim >= 0) {
            if (slot_release_kv(sched, &sched->slots[victim]) <= 0) return sched->n_active == 0;
            continue;
        }
        if (release_own_excess(sched, idx, match, need)) continue;
        /* Active requests hold the rest: wait for one to finish, unless
         * none is running (then nothing would ever free it). */
        return sched->n_active == 0;
    }
    return 1;
}

/* ── Scheduler thread ─────────────────────────────────────────────────── */

static void start_job(BatchScheduler *sched, int idx, BatchJob *job) {
    BatchSlot *slot      = &sched->slots[idx];
    slot->s->current_pos = 0;                          /* every request is a fresh conversation */
    if (!job->use_cache) prefix_cache_reset(slot->pc); /* KV is about to be overwritten */
    gen_session_start(&job->g, slot->s, job->use_cache ? slot->pc : NULL,
                      job->use_cache ? sched->pstore : NULL);
    slot->job       = job;
    slot->admit_seq = ++sched->seq;
}

static int free_slot_count(const BatchScheduler *sched) {
    int n = 0;
    for (int i = 0; i < sched->opt.n_slots; i++)
        if (!sched->slots[i].job) n++;
    return n;
}

typedef enum { STAGE_EMPTY, STAGE_SKIPPED, STAGE_READY } StageResult;

/* Takes the next pending job and prepares its prompt (mu is dropped meanwhile). STAGE_EMPTY: no
 * job waits; STAGE_SKIPPED: the job ended without starting (aborted, shutting down or nothing to
 * generate); STAGE_READY: *staged is the prepared job. Called with mu held. */
static StageResult stage_next(BatchScheduler *sched, BatchJob **staged) {
    BatchJob *j = sched->pend_head;
    if (!j) return STAGE_EMPTY;
    sched->pend_head = j->next;
    if (!sched->pend_head) sched->pend_tail = NULL;
    sched->n_pending--;
    j->next = NULL;
    if (j->abort || sched->stopping) { /* gone before it started */
        job_finish_locked(j);
        return STAGE_SKIPPED;
    }
    pthread_mutex_unlock(&sched->mu);
    int ok = gen_session_prepare(&j->g, sched->cfg, sched->w, sched->mc, sched->tok, sched->tp,
                                 j->prompt, j->gp, job_enqueue, j) == 0;
    if (!ok) gen_session_end(&j->g);
    pthread_mutex_lock(&sched->mu);
    if (!ok) {
        job_finish_locked(j);
        return STAGE_SKIPPED;
    }
    *staged = j;
    sched->n_pending++; /* still waiting, from the caller's view */
    return STAGE_READY;
}

/* Starts the staged job on slot `idx` (mu is dropped meanwhile). */
static void launch_staged(BatchScheduler *sched, int idx, BatchJob **staged) {
    BatchJob *j = *staged;
    *staged     = NULL;
    sched->n_pending--;
    sched->n_active++;
    pthread_mutex_unlock(&sched->mu);
    start_job(sched, idx, j);
    pthread_mutex_lock(&sched->mu);
    sched->kv_committed = kv_committed_total(sched);
}

/* Called with sched->mu held; may drop it while preparing prompts. */
static void admit(BatchScheduler *sched, BatchJob **staged) {
    for (;;) {
        if (!free_slot_count(sched)) return;
        if (!*staged) {
            StageResult r = stage_next(sched, staged);
            if (r == STAGE_EMPTY) return;
            if (r == STAGE_SKIPPED) continue;
        }
        int match = 0;
        int idx   = pick_slot(sched, *staged, &match);
        if (!kv_make_room(sched, idx, match, *staged)) return; /* wait for a finish */
        launch_staged(sched, idx, staged);
    }
}

/* The slot with the oldest request that has nothing in this step yet and, for pass 0, needs
 * logits (decoding) or, for pass 1, does not (prefill); -1 if none. */
static int pick_oldest(const BatchScheduler *sched, const int *count, int pass) {
    int pick = -1;
    for (int i = 0; i < sched->opt.n_slots; i++) {
        const BatchSlot *slot = &sched->slots[i];
        if (!slot->job || count[i] || slot->job->g.progress.done) continue;
        if (gen_session_needs_logits(&slot->job->g) != (pass == 0)) continue;
        if (pick < 0 || slot->admit_seq < sched->slots[pick].admit_seq) pick = i;
    }
    return pick;
}

/* Fills the step's rows: decode rows first (one each), so generation never waits behind a long
 * prompt; prefill chunks take what is left, oldest request first. Returns the row count and sets
 * *n_order to the number of slots that contribute (their indices in sched->order). */
static int gather_rows(BatchScheduler *sched, int *n_order) {
    int cap    = sched->opt.max_batch_rows;
    int *order = sched->order, *count = sched->count;
    int rows = 0;
    *n_order = 0;
    memset(count, 0, (size_t)sched->opt.n_slots * sizeof(int));

    for (int pass = 0; pass < 2 && rows < cap; pass++) {
        for (;;) {
            int pick = pick_oldest(sched, count, pass);
            if (pick < 0 || rows >= cap) break;
            const GenSession *g = &sched->slots[pick].job->g;
            int n =
                gen_session_input_rows(g, sched->row_tok + rows, sched->row_pos + rows, cap - rows);
            if (n <= 0) {
                count[pick] = -1;
                continue;
            }
            for (int k = 0; k < n; k++) {
                sched->row_state[rows + k] = sched->slots[pick].s;
                sched->row_want[rows + k]  = (g->progress.step + k >= g->prompt.n_tokens - 1);
            }
            count[pick]         = n;
            order[(*n_order)++] = pick;
            rows += n;
        }
    }
    return rows;
}

/* Runs the forward pass over the gathered rows. One row (a lone request decoding): the
 * single-sequence forward is ~5% faster than a one-row batch and is exactly what generate_ex runs;
 * *single is then its logits. Otherwise the logits of the rows that want them are in
 * sched->logits. */
static TernaryError forward_rows(BatchScheduler *sched, int rows, float **single) {
    TernaryError err = TN_OK;
    *single          = NULL;
    if (rows == 1)
        *single = transformer_forward(sched->row_tok[0], sched->row_pos[0], sched->cfg, sched->w,
                                      sched->row_state[0], sched->mc, sched->tp);
    else
        err = transformer_forward_multi_ex(sched->row_tok, sched->row_pos, sched->row_state, rows,
                                           sched->row_want, sched->cfg, sched->w, &sched->sb,
                                           sched->mc, sched->tp, sched->logits);
    if (err != TN_OK)
        TN_LOG_ERR("parallel", "[parallel] batched forward failed: %s\n", tn_error_str(err));
    return err;
}

/* The logits of row r: none if the row does not want any, the lone request's own, or the next
 * block of the batched output (*out counts the blocks used). */
static float *row_logits(const BatchScheduler *sched, int r, float *single, int *out) {
    if (!sched->row_want[r]) return NULL;
    if (single) return single;
    return sched->logits + (size_t)(*out)++ * sched->cfg->vocab_size;
}

/* A forward error finishes the request as failed; otherwise it consumes its row. */
static void consume_row(GenSession *g, float *lg, TernaryError err) {
    if (err != TN_OK) {
        g->progress.finish = GEN_FINISH_ERROR;
        g->progress.done   = 1;
    } else if (!g->progress.done) {
        gen_session_consume(g, lg);
    }
}

/* Hands each contributing slot its rows' logits (or marks it failed after a forward error). */
static void deliver_rows(BatchScheduler *sched, int n_order, float *single, TernaryError err) {
    const int *order = sched->order, *count = sched->count;
    int r = 0, out = 0;
    for (int o = 0; o < n_order; o++) {
        GenSession *g = &sched->slots[order[o]].job->g;
        for (int k = 0; k < count[order[o]]; k++, r++)
            consume_row(g, row_logits(sched, r, single, &out), err);
    }
}

/* One batched forward pass over every active request. */
static void step(BatchScheduler *sched) {
    int n_order;
    int rows = gather_rows(sched, &n_order);
    if (rows == 0) return;
    float *single;
    TernaryError err = forward_rows(sched, rows, &single);
    deliver_rows(sched, n_order, single, err);
}

static void finish_done(BatchScheduler *sched) {
    for (int i = 0; i < sched->opt.n_slots; i++) {
        BatchSlot *slot = &sched->slots[i];
        if (!slot->job || !slot->job->g.progress.done) continue;
        BatchJob *j = slot->job;
        gen_session_end(&j->g); /* flush, snapshot, stats */
        pthread_mutex_lock(&sched->mu);
        slot->job = NULL;
        sched->n_active--;
        /* Last look at slot memory for this request: once it is marked done
         * its caller may hand the engine (slot 0 included) to the
         * sequential path, so an idle scheduler never reads slot state. */
        sched->kv_committed = kv_committed_total(sched);
        job_finish_locked(j);
        pthread_mutex_unlock(&sched->mu);
    }
}

/* Shutdown: every running job is told to abort, and a job that was prepared but never started
 * ends here (mu is released around gen_session_end). Called with mu held. */
static void stop_all_locked(BatchScheduler *sched, BatchJob **staged) {
    for (int i = 0; i < sched->opt.n_slots; i++)
        if (sched->slots[i].job) sched->slots[i].job->abort = 1;
    if (!*staged) return;
    BatchJob *j = *staged; /* prepared but never started */
    *staged     = NULL;
    sched->n_pending--;
    pthread_mutex_unlock(&sched->mu);
    gen_session_end(&j->g);
    pthread_mutex_lock(&sched->mu);
    job_finish_locked(j);
}

/* A request whose client stopped listening ends now, even mid-prompt. */
static void cancel_aborted(BatchScheduler *sched) {
    for (int i = 0; i < sched->opt.n_slots; i++) {
        BatchJob *j = sched->slots[i].job;
        if (j && j->abort && !j->g.progress.done) {
            j->g.progress.finish = GEN_FINISH_CANCELLED;
            j->g.progress.done   = 1;
        }
    }
}

static int any_slot_done(const BatchScheduler *sched) {
    for (int i = 0; i < sched->opt.n_slots; i++)
        if (sched->slots[i].job && sched->slots[i].job->g.progress.done) return 1;
    return 0;
}

static void *scheduler_main(void *arg) {
    BatchScheduler *sched = (BatchScheduler *)arg;
    BatchJob *staged      = NULL;
    pthread_mutex_lock(&sched->mu);
    for (;;) {
        if (sched->stopping) stop_all_locked(sched, &staged);
        cancel_aborted(sched);
        admit(sched, &staged);
        if (sched->n_active == 0) {
            if (sched->stopping && !sched->pend_head && !staged) break;
            pthread_cond_wait(&sched->cv, &sched->mu);
            continue;
        }
        int any_done = any_slot_done(sched);
        pthread_mutex_unlock(&sched->mu);
        if (!any_done) step(sched);
        finish_done(sched);
        pthread_mutex_lock(&sched->mu);
    }
    pthread_mutex_unlock(&sched->mu);
    return NULL;
}

/* ── Public API ───────────────────────────────────────────────────────── */

/* The arguments create() cannot work without, and the model must be one the scheduler serves. */
static int create_args_ok(const Config *cfg, const TransformerWeights *w, const RunState *slot0,
                          const PrefixCache *slot0_cache, const MoEConfig *mc, const Tokenizer *tok,
                          const BatchSchedulerOptions *opt) {
    if (!cfg || !w || !slot0 || !slot0_cache || !tok || !opt) return 0;
    if (opt->n_slots < 1 || opt->max_batch_rows < opt->n_slots) return 0;
    return batch_scheduler_supported(w, mc, slot0);
}

BatchScheduler *batch_scheduler_create(const Config *cfg, const TransformerWeights *w,
                                       RunState *slot0, PrefixCache *slot0_cache,
                                       PromptStore *pstore, const MoEConfig *mc, Tokenizer *tok,
                                       ThreadPool *tp, const BatchSchedulerOptions *opt) {
    if (!create_args_ok(cfg, w, slot0, slot0_cache, mc, tok, opt)) return NULL;
    BatchScheduler *sched = (BatchScheduler *)calloc(1, sizeof(*sched));
    if (!sched) return NULL;
    sched->cfg    = cfg;
    sched->w      = w;
    sched->mc     = mc;
    sched->tok    = tok;
    sched->tp     = tp;
    sched->pstore = pstore;
    sched->opt    = *opt;
    if (!batch_scheduler_setup(sched, cfg, slot0, slot0_cache, scheduler_main)) {
        TN_LOG_ERR("parallel", "[parallel] could not set up %d slots (out of memory?)\n",
                   opt->n_slots);
        batch_scheduler_release(sched);
        free(sched);
        return NULL;
    }
    return sched;
}

void batch_scheduler_stop(BatchScheduler *sched) {
    if (!sched || !sched->thread_started) return;
    pthread_mutex_lock(&sched->mu);
    sched->stopping = 1;
    pthread_cond_broadcast(&sched->cv);
    pthread_mutex_unlock(&sched->mu);
    pthread_join(sched->thread, NULL);
    sched->thread_started = 0;
}

void batch_scheduler_destroy(BatchScheduler *sched) {
    if (!sched) return;
    batch_scheduler_stop(sched);
    pthread_cond_destroy(&sched->cv);
    pthread_mutex_destroy(&sched->mu);
    batch_scheduler_release(sched);
    free(sched);
}

static void init_job(BatchJob *job, BatchScheduler *sched, const char *prompt,
                     const GenerationParams *gp, int use_cache) {
    memset(job, 0, sizeof(*job));
    job->prompt    = prompt;
    job->gp        = gp;
    job->use_cache = use_cache;
    job->sched     = sched;
    pthread_cond_init(&job->cv, NULL);
}

/* Appends the job to the pending queue and wakes the scheduler; 0 if it is shutting down.
 * Called with mu held. */
static int queue_job_locked(BatchScheduler *sched, BatchJob *job) {
    if (sched->stopping) return 0;
    if (sched->pend_tail)
        sched->pend_tail->next = job;
    else
        sched->pend_head = job;
    sched->pend_tail = job;
    sched->n_pending++;
    pthread_cond_signal(&sched->cv);
    return 1;
}

/* Takes the queued pieces out of the job's channel by swapping its buffer with *buf (the caller's
 * previous one, reused). Called with mu held. */
static void swap_out_buffer(BatchJob *job, char **buf, size_t *cap) {
    char *tmp       = *buf;
    *buf            = job->out;
    job->out        = tmp;
    size_t tcap     = *cap;
    *cap            = job->out_cap;
    job->out_cap    = tcap;
    job->out_len    = 0;
    job->out_pieces = 0;
}

/* Hands `pieces` NUL-separated pieces to the callback until it asks to stop; *stopped is set then. */
static void deliver_pieces(const char *p, int pieces, TokenCallback callback, void *userdata,
                           int *stopped) {
    for (int i = 0; i < pieces; i++) {
        if (!*stopped && callback && callback(p, userdata)) *stopped = 1;
        p += strlen(p) + 1;
    }
}

/* Delivers queued pieces on the calling thread until the request is finished. Called with mu held
 * and returns with it held. */
static void deliver_until_done(BatchScheduler *sched, BatchJob *job, TokenCallback callback,
                               void *userdata) {
    char *buf   = NULL;
    size_t cap  = 0;
    int stopped = 0;
    for (;;) {
        while (!job->out_pieces && !job->done) pthread_cond_wait(&job->cv, &sched->mu);
        int pieces = job->out_pieces, done = job->done;
        swap_out_buffer(job, &buf, &cap);
        pthread_mutex_unlock(&sched->mu);
        deliver_pieces(buf, pieces, callback, userdata, &stopped);
        pthread_mutex_lock(&sched->mu);
        if (stopped) job->abort = 1;
        if (done) break;
    }
    free(buf);
}

void batch_scheduler_generate(BatchScheduler *sched, const char *prompt, const GenerationParams *gp,
                              int use_cache, TokenCallback callback, void *userdata) {
    BatchJob job;
    init_job(&job, sched, prompt, gp, use_cache);
    if (gp && gp->stats) {
        memset(gp->stats, 0, sizeof(*gp->stats));
        gp->stats->finish_reason = GEN_FINISH_CANCELLED; /* until the session reports */
    }
    pthread_mutex_lock(&sched->mu);
    if (queue_job_locked(sched, &job)) deliver_until_done(sched, &job, callback, userdata);
    pthread_mutex_unlock(&sched->mu);
    free(job.out);
    pthread_cond_destroy(&job.cv);
}

void batch_scheduler_reset_caches(BatchScheduler *sched) {
    if (!sched) return;
    for (int i = 0; i < sched->opt.n_slots; i++) prefix_cache_reset(sched->slots[i].pc);
}

void batch_scheduler_stats(BatchScheduler *sched, BatchSchedulerStats *out) {
    memset(out, 0, sizeof(*out));
    if (!sched) return;
    pthread_mutex_lock(&sched->mu);
    out->n_slots             = sched->opt.n_slots;
    out->active              = sched->n_active;
    out->pending             = sched->n_pending;
    out->kv_committed_tokens = sched->kv_committed;
    out->kv_budget_tokens    = sched->opt.kv_budget_tokens;
    pthread_mutex_unlock(&sched->mu);
}
