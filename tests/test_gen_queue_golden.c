/*
 * tests/test_gen_queue_golden.c -- gen_queue_acquire_n over a grid of single-threaded scenarios:
 * capacity 1-3, units held 0..capacity, 0-2 waiters already in the list (any size), max_waiting
 * 0-3, requested units from -1 to 5 (clamped), a 1 ms timeout, and an on_wait callback that is
 * absent, stops at once, releases the held units (granting the waiters in FIFO order, the new
 * request last), or releases then stops. The callback runs without the queue lock, so it can
 * call gen_queue_release_n from the same thread. The hash covers the result, in_use, n_waiting,
 * the first position the callback saw, the grant flag of every pre-seeded waiter and the list
 * that is left. Recorded from the function before it was split.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "api/gen_queue.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xb771c74c55c6fb76ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_int(long long v) {
    unsigned char b[sizeof v];
    memcpy(b, &v, sizeof v);
    for (size_t i = 0; i < sizeof v; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

typedef struct {
    GenQueue *q;
    int mode; /* 0 none, 1 stop, 2 release held, 3 release held then stop */
    int release_units;
    int calls;
    int first_pos;
} Cb;

static int on_wait(int position, void *ud) {
    Cb *c = (Cb *)ud;
    if (c->calls++ == 0) c->first_pos = position;
    if (c->calls > 1) return c->mode == 1 || c->mode == 3 || c->mode == 4;
    if (c->mode == 2 || c->mode == 3) gen_queue_release_n(c->q, c->release_units);
    return c->mode == 1 || c->mode == 3;
}

static void scenario(int cap, int in_use, int n_ahead, const int *ahead_units, int max_waiting,
                     int units, int mode, int timeout_ms) {
    GenQueue q;
    gen_queue_init(&q, max_waiting);
    gen_queue_set_capacity(&q, cap);
    q.in_use = in_use;
    GenWaiter ahead[2];
    for (int i = 0; i < n_ahead; i++) {
        ahead[i].next    = NULL;
        ahead[i].units   = ahead_units[i];
        ahead[i].granted = 0;
        if (q.tail)
            q.tail->next = &ahead[i];
        else
            q.head = &ahead[i];
        q.tail = &ahead[i];
        q.n_waiting++;
    }
    Cb cb            = {&q, mode, in_use, 0, -1};
    GenQueueResult r = gen_queue_acquire_n(&q, units, timeout_ms, mode ? on_wait : NULL, &cb);
    mix_int(r);
    mix_int(q.in_use);
    mix_int(q.n_waiting);
    mix_int(cb.first_pos);
    for (int i = 0; i < n_ahead; i++) mix_int(ahead[i].granted);
    int len = 0;
    for (GenWaiter *w = q.head; w; w = w->next) len = len * 7 + w->units + 1;
    mix_int(len);
    mix_int(q.head == NULL);
    mix_int(q.tail == NULL);
    q.head = q.tail = NULL; /* the seeded waiters live on this stack frame */
    gen_queue_destroy(&q);
}

/* Every callback mode for one request size. */
static void run_modes(int cap, int in_use, int n_ahead, const int *ahead, int mw, int units) {
    for (int mode = 0; mode <= 3; mode++) {
        scenario(cap, in_use, n_ahead, ahead, mw, units, mode, 1);
        /* no deadline: only where the callback always ends the wait */
        if (mode == 1 || mode == 3) scenario(cap, in_use, n_ahead, ahead, mw, units, mode, 0);
    }
}

/* Every request size and max_waiting for one queue state. */
static void run_requests(int cap, int in_use, int n_ahead, const int *ahead) {
    static const int UNITS[] = {-1, 0, 1, 2, 3, 5};
    for (int mw = 0; mw <= 3; mw++)
        for (int ui = 0; ui < 6; ui++) run_modes(cap, in_use, n_ahead, ahead, mw, UNITS[ui]);
}

/* Every size of the (up to two) waiters already queued. */
static void run_waiters(int cap, int in_use, int n_ahead) {
    for (int a0 = 1; a0 <= (n_ahead > 0 ? cap : 1); a0++) {
        for (int a1 = 1; a1 <= (n_ahead > 1 ? cap : 1); a1++) {
            int ahead[2] = {a0, a1};
            run_requests(cap, in_use, n_ahead, ahead);
        }
    }
}

static void test_gen_queue_golden(void) {
    for (int cap = 1; cap <= 3; cap++)
        for (int in_use = 0; in_use <= cap; in_use++)
            for (int n_ahead = 0; n_ahead <= 2; n_ahead++) run_waiters(cap, in_use, n_ahead);
    if (getenv("GEN_QUEUE_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "queue outcomes match the recorded hash");
}

/* A waiter with a deadline leaves at the deadline, not at the one-second wake-up cap. */
static void test_timeout_leaves_at_deadline(void) {
    GenQueue q;
    gen_queue_init(&q, 2);
    TEST_ASSERT(gen_queue_try_acquire(&q) == GEN_QUEUE_OK, "the only unit is taken");
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    GenQueueResult r = gen_queue_acquire_n(&q, 1, 40, NULL, NULL);
    clock_gettime(CLOCK_MONOTONIC, &b);
    long ms = (long)((b.tv_sec - a.tv_sec) * 1000 + (b.tv_nsec - a.tv_nsec) / 1000000);
    TEST_ASSERT(r == GEN_QUEUE_TIMEOUT, "the waiter times out");
    TEST_ASSERT(ms >= 30 && ms < 600, "it leaves near the 40 ms deadline");
    TEST_ASSERT(gen_queue_waiting(&q) == 0, "and is no longer queued");
    gen_queue_destroy(&q);
}

/* timeout_ms 0 means wait with no deadline: the first wake-up (one second) is not a timeout. */
static void test_no_deadline_keeps_waiting(void) {
    GenQueue q;
    gen_queue_init(&q, 1);
    q.in_use         = 1;
    Cb cb            = {&q, 4, 0, 0, -1};
    GenQueueResult r = gen_queue_acquire_n(&q, 1, 0, on_wait, &cb);
    TEST_ASSERT(r == GEN_QUEUE_ABORTED && cb.calls == 2, "still waiting at the second wake-up");
    gen_queue_destroy(&q);
}

/* A grant made inside the callback ends the wait at once, with or without a deadline. */
static void test_grant_in_callback_returns_at_once(void) {
    GenQueue q;
    gen_queue_init(&q, 1);
    q.in_use = 1;
    Cb cb    = {&q, 2, 1, 0, -1};
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    GenQueueResult r = gen_queue_acquire_n(&q, 1, 0, on_wait, &cb);
    clock_gettime(CLOCK_MONOTONIC, &b);
    long ms = (long)((b.tv_sec - a.tv_sec) * 1000 + (b.tv_nsec - a.tv_nsec) / 1000000);
    TEST_ASSERT(r == GEN_QUEUE_OK && cb.calls == 1, "granted on the first callback");
    TEST_ASSERT(ms < 400, "without sleeping until the next wake-up");
    gen_queue_destroy(&q);
}

int main(void) {
    printf("=== gen_queue_acquire_n golden ===\n");
    RUN_TEST(test_timeout_leaves_at_deadline);
    RUN_TEST(test_grant_in_callback_returns_at_once);
    RUN_TEST(test_no_deadline_keeps_waiting);
    RUN_TEST(test_gen_queue_golden);
    TEST_SUMMARY();
}
