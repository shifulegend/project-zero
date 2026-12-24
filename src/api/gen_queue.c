#include "api/gen_queue.h"

#include <errno.h>
#include <time.h>

#include "core/clamp.h"

void gen_queue_init(GenQueue *q, int max_waiting) {
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->cv, NULL);
    q->capacity = 1;
    q->in_use   = 0;
    q->head = q->tail = NULL;
    q->n_waiting      = 0;
    q->max_waiting    = max_waiting > 0 ? max_waiting : 0;
}

void gen_queue_destroy(GenQueue *q) {
    pthread_cond_destroy(&q->cv);
    pthread_mutex_destroy(&q->mu);
}

void gen_queue_set_max_waiting(GenQueue *q, int max_waiting) {
    pthread_mutex_lock(&q->mu);
    q->max_waiting = max_waiting > 0 ? max_waiting : 0;
    pthread_mutex_unlock(&q->mu);
}

void gen_queue_set_capacity(GenQueue *q, int capacity) {
    pthread_mutex_lock(&q->mu);
    q->capacity = capacity > 0 ? capacity : 1;
    pthread_mutex_unlock(&q->mu);
}

int gen_queue_capacity(GenQueue *q) {
    pthread_mutex_lock(&q->mu);
    int c = q->capacity;
    pthread_mutex_unlock(&q->mu);
    return c;
}

static int clamp_units(const GenQueue *q, int units) {
    return tn_clampi(units, 1, q->capacity);
}

/* Take `units` now when nobody is ahead and they fit (lock held). */
static int take_if_free(GenQueue *q, int units) {
    if (q->head || q->in_use + units > q->capacity) return 0;
    q->in_use += units;
    return 1;
}

GenQueueResult gen_queue_try_acquire_n(GenQueue *q, int units) {
    pthread_mutex_lock(&q->mu);
    GenQueueResult r = take_if_free(q, clamp_units(q, units)) ? GEN_QUEUE_OK : GEN_QUEUE_FULL;
    pthread_mutex_unlock(&q->mu);
    return r;
}

GenQueueResult gen_queue_try_acquire(GenQueue *q) {
    return gen_queue_try_acquire_n(q, 1);
}

static int position_of(const GenQueue *q, const GenWaiter *w) {
    int pos = 1;
    for (const GenWaiter *it = q->head; it && it != w; it = it->next) pos++;
    return pos;
}

static void unlink_waiter(GenQueue *q, GenWaiter *w) {
    GenWaiter *prev = NULL;
    for (GenWaiter *it = q->head; it; prev = it, it = it->next) {
        if (it != w) continue;
        if (prev)
            prev->next = it->next;
        else
            q->head = it->next;
        if (q->tail == it) q->tail = prev;
        q->n_waiting--;
        return;
    }
}

static long long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (long long)ts.tv_sec * 1000LL + ts.tv_nsec / 1000000;
}

/* Grant units to waiters from the head, in order, while they fit. */
static void grant_waiters(GenQueue *q) {
    int granted = 0;
    while (q->head && q->in_use + q->head->units <= q->capacity) {
        GenWaiter *w = q->head;
        q->head      = w->next;
        if (!q->head) q->tail = NULL;
        q->n_waiting--;
        q->in_use += w->units;
        w->granted = 1;
        granted    = 1;
    }
    if (granted) pthread_cond_broadcast(&q->cv);
}

GenQueueResult gen_queue_acquire(GenQueue *q, int timeout_ms, GenQueueWaitFn on_wait,
                                 void *userdata) {
    return gen_queue_acquire_n(q, 1, timeout_ms, on_wait, userdata);
}

static void enqueue_waiter(GenQueue *q, GenWaiter *w) {
    if (q->tail)
        q->tail->next = w;
    else
        q->head = w;
    q->tail = w;
    q->n_waiting++;
}

/* Leave the line without a grant; the waiters behind may have been held back by this one. */
static void leave_queue(GenQueue *q, GenWaiter *w) {
    unlink_waiter(q, w);
    grant_waiters(q);
}

/* Tell on_wait the 1-based position (lock dropped around the call). ABORTED when it asked to
 * stop before the grant arrived, else OK (me->granted may have been set meanwhile). */
static GenQueueResult report_position(GenQueue *q, GenWaiter *me, GenQueueWaitFn on_wait,
                                      void *userdata) {
    int pos = position_of(q, me);
    pthread_mutex_unlock(&q->mu);
    int stop = on_wait(pos, userdata);
    pthread_mutex_lock(&q->mu);
    if (!stop || me->granted) return GEN_QUEUE_OK;
    leave_queue(q, me);
    return GEN_QUEUE_ABORTED;
}

/* Sleep until a wake-up, one second or the deadline. True when the deadline passed ungranted
 * (the waiter has left the line). */
static int sleep_until_wake(GenQueue *q, GenWaiter *me, long long deadline) {
    long long wake = now_ms() + 1000;
    if (deadline && wake > deadline) wake = deadline;
    struct timespec ts = {(time_t)(wake / 1000), (long)((wake % 1000) * 1000000L)};
    pthread_cond_timedwait(&q->cv, &q->mu, &ts);
    if (me->granted || !deadline || now_ms() < deadline) return 0;
    leave_queue(q, me);
    return 1;
}

/* Wait in line (lock held) until granted, aborted by on_wait, or timeout_ms (<= 0: forever). */
static GenQueueResult wait_for_grant(GenQueue *q, GenWaiter *me, int timeout_ms,
                                     GenQueueWaitFn on_wait, void *userdata) {
    long long deadline = timeout_ms > 0 ? now_ms() + timeout_ms : 0;
    while (!me->granted) {
        if (on_wait) {
            if (report_position(q, me, on_wait, userdata) == GEN_QUEUE_ABORTED)
                return GEN_QUEUE_ABORTED;
            if (me->granted) break;
        }
        if (sleep_until_wake(q, me, deadline)) return GEN_QUEUE_TIMEOUT;
    }
    return GEN_QUEUE_OK;
}

GenQueueResult gen_queue_acquire_n(GenQueue *q, int units, int timeout_ms, GenQueueWaitFn on_wait,
                                   void *userdata) {
    pthread_mutex_lock(&q->mu);
    units = clamp_units(q, units);
    if (take_if_free(q, units)) {
        pthread_mutex_unlock(&q->mu);
        return GEN_QUEUE_OK;
    }
    if (q->max_waiting <= 0 || q->n_waiting >= q->max_waiting) {
        pthread_mutex_unlock(&q->mu);
        return GEN_QUEUE_FULL;
    }
    GenWaiter me = {NULL, units, 0};
    enqueue_waiter(q, &me);
    GenQueueResult result = wait_for_grant(q, &me, timeout_ms, on_wait, userdata);
    pthread_mutex_unlock(&q->mu);
    return result;
}

void gen_queue_release(GenQueue *q) {
    gen_queue_release_n(q, 1);
}

void gen_queue_release_n(GenQueue *q, int units) {
    pthread_mutex_lock(&q->mu);
    q->in_use -= clamp_units(q, units);
    if (q->in_use < 0) q->in_use = 0;
    grant_waiters(q); /* units pass straight to the waiters in order */
    pthread_mutex_unlock(&q->mu);
}

int gen_queue_in_use(GenQueue *q) {
    pthread_mutex_lock(&q->mu);
    int n = q->in_use;
    pthread_mutex_unlock(&q->mu);
    return n;
}

int gen_queue_waiting(GenQueue *q) {
    pthread_mutex_lock(&q->mu);
    int n = q->n_waiting;
    pthread_mutex_unlock(&q->mu);
    return n;
}
