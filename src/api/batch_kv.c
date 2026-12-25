/*
 * src/api/batch_kv.c — the batch scheduler's KV budget: how much cache a request needs and which
 * idle slot gives memory back to make room for it. Part of batch_scheduler.c's state
 * (api/batch_scheduler_internal.h).
 */

#include <stddef.h>

#include "api/batch_scheduler_internal.h"
#include "runtime/run_state.h"

static long long kv_need(const GenSession *g, const Config *cfg) {
    long long need = g->prompt.n_tokens + (g->req.max_tokens > 0 ? g->req.max_tokens : 0);
    return need < cfg->seq_len ? need : cfg->seq_len;
}

long long kv_committed_total(const BatchScheduler *sched) {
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
int kv_make_room(BatchScheduler *sched, int idx, int match, const BatchJob *job) {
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
