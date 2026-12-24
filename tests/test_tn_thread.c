/*
 * tests/test_tn_thread.c -- the platform thread layer (include/platform/tn_thread.h and
 * tn_sys.h). The same file builds against the POSIX forwards and the Windows implementation
 * (cross-built with MinGW-w64 and run under wine, tools/check_win32_cross.sh), so it asserts
 * behaviour, not types: a mutex gives mutual exclusion, a condition variable wakes one or all
 * waiters, a thread receives its argument and joins, and the processor counts are sane.
 * Clean under TSan when built by hand (it is not in the Makefile's TSAN_TESTS list).
 */
#include <stdio.h>
#include <stdlib.h>

#include "platform/tn_sys.h"
#include "platform/tn_thread.h"
#include "test_harness.h"

#define N_THREADS 4
#define N_ROUNDS 20000

typedef struct {
    tn_mutex_t mutex;
    tn_cond_t cond;
    long counter;
    int go;      /* set under the mutex to release the waiters */
    int waiting; /* waiters that have reached tn_cond_wait */
    int woken;
} Shared;

static void *count_worker(void *arg) {
    Shared *s = (Shared *)arg;
    for (int i = 0; i < N_ROUNDS; i++) {
        tn_mutex_lock(&s->mutex);
        s->counter++;
        tn_mutex_unlock(&s->mutex);
    }
    return NULL;
}

static void *wait_worker(void *arg) {
    Shared *s = (Shared *)arg;
    tn_mutex_lock(&s->mutex);
    s->waiting++;
    while (!s->go) tn_cond_wait(&s->cond, &s->mutex);
    s->woken++;
    tn_mutex_unlock(&s->mutex);
    return NULL;
}

static void shared_init(Shared *s) {
    *s = (Shared){0};
    TEST_ASSERT_EQ(tn_mutex_init(&s->mutex), 0, "mutex init succeeds");
    TEST_ASSERT_EQ(tn_cond_init(&s->cond), 0, "cond init succeeds");
}

static void shared_destroy(Shared *s) {
    tn_cond_destroy(&s->cond);
    tn_mutex_destroy(&s->mutex);
}

static void test_mutex_exclusion(void) {
    Shared s;
    shared_init(&s);
    tn_thread_t t[N_THREADS];
    for (int i = 0; i < N_THREADS; i++)
        TEST_ASSERT_EQ(tn_thread_create(&t[i], count_worker, &s), 0, "thread starts");
    for (int i = 0; i < N_THREADS; i++) TEST_ASSERT_EQ(tn_thread_join(t[i]), 0, "thread joins");
    TEST_ASSERT_EQ(s.counter, (long)N_THREADS * N_ROUNDS, "no increment lost under the mutex");
    shared_destroy(&s);
}

/* Spin (with the lock released between looks) until `n` waiters are inside tn_cond_wait. */
static void wait_for_waiters(Shared *s, int n) {
    for (;;) {
        tn_mutex_lock(&s->mutex);
        int w = s->waiting;
        tn_mutex_unlock(&s->mutex);
        if (w >= n) return;
    }
}

static void test_cond_broadcast(void) {
    Shared s;
    shared_init(&s);
    tn_thread_t t[N_THREADS];
    for (int i = 0; i < N_THREADS; i++)
        TEST_ASSERT_EQ(tn_thread_create(&t[i], wait_worker, &s), 0, "waiter starts");
    wait_for_waiters(&s, N_THREADS);
    tn_mutex_lock(&s.mutex);
    s.go = 1;
    tn_cond_broadcast(&s.cond);
    tn_mutex_unlock(&s.mutex);
    for (int i = 0; i < N_THREADS; i++) TEST_ASSERT_EQ(tn_thread_join(t[i]), 0, "waiter joins");
    TEST_ASSERT_EQ(s.woken, N_THREADS, "broadcast woke every waiter");
    shared_destroy(&s);
}

static void test_cond_signal(void) {
    Shared s;
    shared_init(&s);
    tn_thread_t t;
    TEST_ASSERT_EQ(tn_thread_create(&t, wait_worker, &s), 0, "waiter starts");
    wait_for_waiters(&s, 1);
    tn_mutex_lock(&s.mutex);
    s.go = 1;
    tn_cond_signal(&s.cond);
    tn_mutex_unlock(&s.mutex);
    TEST_ASSERT_EQ(tn_thread_join(t), 0, "waiter joins");
    TEST_ASSERT_EQ(s.woken, 1, "signal woke the waiter");
    shared_destroy(&s);
}

static void *arg_worker(void *arg) {
    *(int *)arg = 42;
    return NULL;
}

static void test_thread_argument(void) {
    int value = 0;
    tn_thread_t t;
    TEST_ASSERT_EQ(tn_thread_create(&t, arg_worker, &value), 0, "thread starts");
    TEST_ASSERT_EQ(tn_thread_join(t), 0, "thread joins");
    TEST_ASSERT_EQ(value, 42, "the thread saw its argument and its write is visible after join");
}

static void test_core_counts(void) {
    int logical  = tn_logical_cores();
    int physical = tn_physical_cores_os();
    TEST_ASSERT(logical >= 1, "at least one logical core");
    TEST_ASSERT(physical >= 0, "physical core count is 0 (unknown) or positive");
}

int main(void) {
    printf("=== platform thread layer ===\n");
    RUN_TEST(test_mutex_exclusion);
    RUN_TEST(test_cond_broadcast);
    RUN_TEST(test_cond_signal);
    RUN_TEST(test_thread_argument);
    RUN_TEST(test_core_counts);
    TEST_SUMMARY();
}
