#include "platform/tn_thread.h"

#if TN_WIN32

#include <process.h> /* _beginthreadex */
#include <stdint.h>
#include <stdlib.h>
#include <windows.h>

/* The opaque types in the header must be exactly as large as the Windows objects they hold. */
typedef char tn_mutex_size_check[sizeof(tn_mutex_t) == sizeof(SRWLOCK) ? 1 : -1];
typedef char tn_cond_size_check[sizeof(tn_cond_t) == sizeof(CONDITION_VARIABLE) ? 1 : -1];

static SRWLOCK *srw(tn_mutex_t *m) {
    return (SRWLOCK *)m;
}

static CONDITION_VARIABLE *cv(tn_cond_t *c) {
    return (CONDITION_VARIABLE *)c;
}

int tn_mutex_init(tn_mutex_t *m) {
    InitializeSRWLock(srw(m));
    return 0;
}

void tn_mutex_destroy(tn_mutex_t *m) {
    (void)m; /* an SRWLOCK owns no kernel object */
}

void tn_mutex_lock(tn_mutex_t *m) {
    AcquireSRWLockExclusive(srw(m));
}

void tn_mutex_unlock(tn_mutex_t *m) {
    ReleaseSRWLockExclusive(srw(m));
}

int tn_cond_init(tn_cond_t *c) {
    InitializeConditionVariable(cv(c));
    return 0;
}

void tn_cond_destroy(tn_cond_t *c) {
    (void)c; /* a CONDITION_VARIABLE owns no kernel object */
}

void tn_cond_wait(tn_cond_t *c, tn_mutex_t *m) {
    SleepConditionVariableSRW(cv(c), srw(m), INFINITE, 0);
}

void tn_cond_timedwait_ms(tn_cond_t *c, tn_mutex_t *m, int ms) {
    SleepConditionVariableSRW(cv(c), srw(m), (DWORD)(ms > 0 ? ms : 1), 0);
}

void tn_cond_signal(tn_cond_t *c) {
    WakeConditionVariable(cv(c));
}

void tn_cond_broadcast(tn_cond_t *c) {
    WakeAllConditionVariable(cv(c));
}

/* What the new thread needs; heap-allocated because the creator's stack may be gone by then. */
typedef struct {
    tn_thread_fn fn;
    void *arg;
} TnThreadStart;

static unsigned __stdcall thread_trampoline(void *opaque) {
    TnThreadStart start = *(TnThreadStart *)opaque;
    free(opaque);
    start.fn(start.arg);
    return 0;
}

int tn_thread_create(tn_thread_t *t, tn_thread_fn fn, void *arg) {
    TnThreadStart *start = (TnThreadStart *)malloc(sizeof *start);
    if (!start) return -1;
    start->fn   = fn;
    start->arg  = arg;
    uintptr_t h = _beginthreadex(NULL, 0, thread_trampoline, start, 0, NULL);
    if (h == 0) {
        free(start);
        return -1;
    }
    t->handle = (void *)h;
    return 0;
}

int tn_thread_join(tn_thread_t t) {
    if (!t.handle) return -1;
    DWORD r = WaitForSingleObject((HANDLE)t.handle, INFINITE);
    CloseHandle((HANDLE)t.handle);
    return r == WAIT_OBJECT_0 ? 0 : -1;
}

int tn_thread_detach(tn_thread_t t) {
    if (!t.handle) return -1;
    return CloseHandle((HANDLE)t.handle) ? 0 : -1; /* the thread keeps running */
}

int tn_tls_create(tn_tls_key_t *k, void (*dtor)(void *)) {
    DWORD i = FlsAlloc((PFLS_CALLBACK_FUNCTION)dtor);
    if (i == FLS_OUT_OF_INDEXES) return -1;
    *k = (tn_tls_key_t)i;
    return 0;
}

void *tn_tls_get(tn_tls_key_t k) {
    return FlsGetValue((DWORD)k);
}

int tn_tls_set(tn_tls_key_t k, void *value) {
    return FlsSetValue((DWORD)k, value) ? 0 : -1;
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_win32_thread_unused;
#endif /* TN_WIN32 */
