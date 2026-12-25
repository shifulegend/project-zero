/*
 * tests/test_thread_pool_golden.c -- threadpool_create and threadpool_dispatch before and after
 * the split into helpers. For pool sizes 1..9 and many totals, every slice must be handed to
 * the task exactly once with the row range the old caller-slice arithmetic gives (a verbatim
 * copy of it is the reference), the pool's fields must be set as threadpool_create set them,
 * and the bad-argument calls must do nothing. The hash covers the (n, total, idx, start, end)
 * records and was recorded with the original single-function code on gcc and clang. Runs under
 * TSan (TSAN_TESTS).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "threading/thread_pool.h"

#define EXPECTED_HASH 0x96686ffe63e0c2daull
#define MAX_SLICES 16

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_int(int v) {
    const unsigned char *b = (const unsigned char *)&v;
    for (size_t i = 0; i < sizeof v; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

typedef struct {
    atomic_int calls[MAX_SLICES];
    int start[MAX_SLICES], end[MAX_SLICES];
} Seen;

static void record(void *arg, int idx, int start, int end) {
    Seen *s       = (Seen *)arg;
    s->start[idx] = start;
    s->end[idx]   = end;
    atomic_fetch_add(&s->calls[idx], 1);
}

/* The old caller-slice arithmetic of threadpool_dispatch, for slice `idx` of `n`. */
static void old_range(int total, int n, int idx, int *start, int *end) {
    int chunk     = total / n;
    int remainder = total % n;
    if (idx < remainder) {
        *start = idx * (chunk + 1);
        *end   = *start + chunk + 1;
    } else {
        *start = remainder * (chunk + 1) + (idx - remainder) * chunk;
        *end   = *start + chunk;
    }
}

static int check_dispatch(ThreadPool *tp, int n, int total) {
    Seen s;
    memset(&s, 0, sizeof s);
    threadpool_dispatch(tp, record, &s, total);
    int ok = 1;
    for (int idx = 0; idx < n; idx++) {
        int start, end;
        old_range(total, n, idx, &start, &end);
        int want = start < total ? 1 : 0;
        int got  = atomic_load(&s.calls[idx]);
        mix_int(n);
        mix_int(total);
        mix_int(idx);
        mix_int(want ? start : -1);
        mix_int(want ? end : -1);
        mix_int(want);
        if (got != want) ok = 0;
        if (want && (s.start[idx] != start || s.end[idx] != end)) ok = 0;
    }
    return ok;
}

static void test_dispatch_slices(void) {
    static const int totals[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 100, 1000, 4097};
    int ok                    = 1;
    for (int n = 1; n <= 9; n++) {
        ThreadPool *tp = threadpool_create(n);
        TEST_ASSERT(tp != NULL, "pool created");
        if (!tp) return;
        for (size_t t = 0; t < sizeof totals / sizeof totals[0]; t++)
            ok = check_dispatch(tp, n, totals[t]) && ok;
        /* the same pool, back to back: epochs must not leak between dispatches */
        for (int rep = 0; rep < 50; rep++) ok = check_dispatch(tp, n, 33 + rep) && ok;
        threadpool_destroy(tp);
    }
    TEST_ASSERT(ok, "every slice runs once with the old row range");
}

static void test_create_fields(void) {
    TEST_ASSERT(threadpool_create(0) == NULL, "n = 0 gives no pool");
    TEST_ASSERT(threadpool_create(-3) == NULL, "n < 0 gives no pool");
    int ok = 1;
    for (int n = 1; n <= 6; n++) {
        ThreadPool *tp = threadpool_create(n);
        if (!tp) return;
        ok = ok && tp->num_threads == n && tp->num_workers == n - 1;
        ok = ok && tp->physical_cores >= 1;
        ok = ok && tp->use_blocking_wait == (n >= tp->physical_cores * 2);
        ok = ok && tp->task_fn == NULL && !atomic_load(&tp->shutdown);
        mix_int(tp->num_threads);
        mix_int(tp->num_workers);
        threadpool_destroy(tp);
    }
    TEST_ASSERT(ok, "fields are set as before");
}

static void test_bad_arguments(void) {
    Seen s;
    memset(&s, 0, sizeof s);
    ThreadPool *tp = threadpool_create(3);
    threadpool_dispatch(NULL, record, &s, 10);
    threadpool_dispatch(tp, NULL, &s, 10);
    threadpool_dispatch(tp, record, &s, 0);
    threadpool_dispatch(tp, record, &s, -4);
    int calls = 0;
    for (int i = 0; i < MAX_SLICES; i++) calls += atomic_load(&s.calls[i]);
    TEST_ASSERT_EQ(calls, 0, "a NULL pool, a NULL task and total <= 0 run nothing");
    threadpool_destroy(tp);
    threadpool_destroy(NULL);
}

static void test_hash(void) {
    if (getenv("THREAD_POOL_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "records match the recorded hash");
}

int main(void) {
    printf("=== thread pool golden ===\n");
    RUN_TEST(test_dispatch_slices);
    RUN_TEST(test_create_fields);
    RUN_TEST(test_bad_arguments);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
