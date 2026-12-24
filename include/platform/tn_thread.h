#ifndef TN_PLATFORM_TN_THREAD_H
#define TN_PLATFORM_TN_THREAD_H

/*
 * Threads, mutexes and condition variables behind one small interface (2026-12-24, Windows
 * port phase 1, issue #92).
 *
 * POSIX: the types are the pthread types themselves and every function forwards to the one
 * pthread call it is named after (src/platform/posix/tn_thread.c), so the code that used
 * pthread directly behaves as before. Windows: SRWLOCK, CONDITION_VARIABLE and
 * _beginthreadex (src/platform/win32/tn_thread.c); the types there are pointer-sized opaque
 * handles so this header does not need <windows.h>.
 *
 * Every init/lock-style function returns 0 on success, non-zero on failure. A mutex is not
 * recursive and a condition variable is used only with the mutex it waits on.
 */

#include "core/platform.h"

#if TN_POSIX
#include <pthread.h>
typedef pthread_mutex_t tn_mutex_t;
typedef pthread_cond_t tn_cond_t;
typedef pthread_t tn_thread_t;
#else
typedef struct {
    void *opaque; /* an SRWLOCK */
} tn_mutex_t;
typedef struct {
    void *opaque; /* a CONDITION_VARIABLE */
} tn_cond_t;
typedef struct {
    void *handle; /* the thread HANDLE; NULL when not started */
} tn_thread_t;
#endif

/** Thread entry point: the pthread signature, so existing workers need no change. */
typedef void *(*tn_thread_fn)(void *arg);

int tn_mutex_init(tn_mutex_t *m);
void tn_mutex_destroy(tn_mutex_t *m);
void tn_mutex_lock(tn_mutex_t *m);
void tn_mutex_unlock(tn_mutex_t *m);

int tn_cond_init(tn_cond_t *c);
void tn_cond_destroy(tn_cond_t *c);
/** Atomically releases `m`, sleeps until signalled, re-acquires `m`. Spurious wakeups happen. */
void tn_cond_wait(tn_cond_t *c, tn_mutex_t *m);
void tn_cond_signal(tn_cond_t *c);
void tn_cond_broadcast(tn_cond_t *c);

/** Starts `fn(arg)` on a new thread. Returns 0 on success; `*t` is valid only then. */
int tn_thread_create(tn_thread_t *t, tn_thread_fn fn, void *arg);
/** Waits for the thread to finish and releases it. Returns 0 on success. */
int tn_thread_join(tn_thread_t t);

#endif /* TN_PLATFORM_TN_THREAD_H */
