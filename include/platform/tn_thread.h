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

#include "platform/tn_os.h"

#if TN_POSIX
#include <pthread.h>
typedef pthread_mutex_t tn_mutex_t;
typedef pthread_cond_t tn_cond_t;
typedef pthread_t tn_thread_t;
typedef pthread_key_t tn_tls_key_t;
/** Static initialiser for a mutex with static storage duration (no tn_mutex_init needed). */
#define TN_MUTEX_INITIALIZER PTHREAD_MUTEX_INITIALIZER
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
typedef unsigned long tn_tls_key_t; /* a fiber-local storage index */
/** Static initialiser for a mutex with static storage duration: a zeroed SRWLOCK is unlocked. */
#define TN_MUTEX_INITIALIZER                                                                       \
    { 0 }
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
/**
 * Like tn_cond_wait but gives up after `ms` milliseconds (at least 1 is waited). `m` is held
 * again on return either way; the caller re-checks its predicate and the clock.
 */
void tn_cond_timedwait_ms(tn_cond_t *c, tn_mutex_t *m, int ms);
void tn_cond_signal(tn_cond_t *c);
void tn_cond_broadcast(tn_cond_t *c);

/** Starts `fn(arg)` on a new thread. Returns 0 on success; `*t` is valid only then. */
int tn_thread_create(tn_thread_t *t, tn_thread_fn fn, void *arg);
/** Waits for the thread to finish and releases it. Returns 0 on success. */
int tn_thread_join(tn_thread_t t);

/** Lets a thread release its resources when it ends, with nobody joining it. 0 on success. */
int tn_thread_detach(tn_thread_t t);

/**
 * Thread-local storage slot holding one pointer per thread (NULL until set). `dtor`, when not
 * NULL, runs with a thread's non-NULL value as that thread exits (pthread_key_create /
 * FlsAlloc). create returns 0 on success.
 */
int tn_tls_create(tn_tls_key_t *k, void (*dtor)(void *));
void *tn_tls_get(tn_tls_key_t k);
/** 0 on success. */
int tn_tls_set(tn_tls_key_t k, void *value);

#endif /* TN_PLATFORM_TN_THREAD_H */
