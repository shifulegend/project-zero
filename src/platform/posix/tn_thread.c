#include "platform/tn_thread.h"

#if TN_POSIX

#include <time.h>

/* Each function is the pthread call it is named after, with the same arguments. */

int tn_mutex_init(tn_mutex_t *m) {
    return pthread_mutex_init(m, NULL);
}

void tn_mutex_destroy(tn_mutex_t *m) {
    pthread_mutex_destroy(m);
}

void tn_mutex_lock(tn_mutex_t *m) {
    pthread_mutex_lock(m);
}

void tn_mutex_unlock(tn_mutex_t *m) {
    pthread_mutex_unlock(m);
}

int tn_cond_init(tn_cond_t *c) {
    return pthread_cond_init(c, NULL);
}

void tn_cond_destroy(tn_cond_t *c) {
    pthread_cond_destroy(c);
}

void tn_cond_wait(tn_cond_t *c, tn_mutex_t *m) {
    pthread_cond_wait(c, m);
}

/* The absolute CLOCK_REALTIME deadline the call sites computed inline before. */
void tn_cond_timedwait_ms(tn_cond_t *c, tn_mutex_t *m, int ms) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    long long ns = (long long)ts.tv_nsec + (long long)(ms > 0 ? ms : 1) * 1000000LL;
    ts.tv_sec += (time_t)(ns / 1000000000LL);
    ts.tv_nsec = (long)(ns % 1000000000LL);
    pthread_cond_timedwait(c, m, &ts);
}

void tn_cond_signal(tn_cond_t *c) {
    pthread_cond_signal(c);
}

void tn_cond_broadcast(tn_cond_t *c) {
    pthread_cond_broadcast(c);
}

int tn_thread_create(tn_thread_t *t, tn_thread_fn fn, void *arg) {
    return pthread_create(t, NULL, fn, arg);
}

int tn_thread_join(tn_thread_t t) {
    return pthread_join(t, NULL);
}

int tn_thread_detach(tn_thread_t t) {
    return pthread_detach(t);
}

int tn_tls_create(tn_tls_key_t *k, void (*dtor)(void *)) {
    return pthread_key_create(k, dtor);
}

void *tn_tls_get(tn_tls_key_t k) {
    return pthread_getspecific(k);
}

int tn_tls_set(tn_tls_key_t k, void *value) {
    return pthread_setspecific(k, value);
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_posix_thread_unused;
#endif /* TN_POSIX */
