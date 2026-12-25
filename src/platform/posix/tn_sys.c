/* _DEFAULT_SOURCE for madvise()/MADV_WILLNEED under strict -std=c99 on Linux. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include "platform/tn_sys.h"

#if TN_POSIX

#include <pwd.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h> /* sysconf, isatty, pause */

int tn_logical_cores(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (int)n : 1;
}

/* POSIX has no portable physical-core query; the caller parses /proc/cpuinfo where it exists. */
int tn_physical_cores_os(void) {
    return 0;
}

int tn_isatty(int fd) {
    return isatty(fd);
}

void tn_sleep_ms(int ms) {
    if (ms <= 0) return;
    struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
}

void tn_pause(void) {
    pause();
}

long tn_page_size(void) {
    long pg = sysconf(_SC_PAGESIZE);
    return pg > 0 ? pg : 4096;
}

long long tn_total_ram_bytes(void) {
#if defined(_SC_PHYS_PAGES)
    long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psz > 0) return (long long)pages * (long long)psz;
#endif
    return 0;
}

/* madvise needs a page-aligned start: round it down and cover up to the end of the range. */
void tn_prefetch_pages(const void *p, size_t len) {
    if (!p || len == 0) return;
    uintptr_t pg = (uintptr_t)tn_page_size();
    uintptr_t a  = (uintptr_t)p & ~(pg - 1);
    uintptr_t e  = (uintptr_t)p + len;
#if defined(MADV_WILLNEED)
    madvise((void *)a, (size_t)(e - a), MADV_WILLNEED);
#else
    posix_madvise((void *)a, (size_t)(e - a), POSIX_MADV_WILLNEED);
#endif
}

const char *tn_home_dir(void) {
    return getenv("HOME");
}

const char *tn_home_dir_account(void) {
    const char *home = getenv("HOME");
    if (home) return home;
    struct passwd *pw = getpwuid(getuid());
    return pw ? pw->pw_dir : NULL;
}

void tn_on_shutdown_signals(void (*handler)(int)) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}

static long long clock_ns(clockid_t id) {
    struct timespec ts;
    clock_gettime(id, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

long long tn_monotonic_ns(void) {
    return clock_ns(CLOCK_MONOTONIC);
}

long long tn_realtime_ns(void) {
    return clock_ns(CLOCK_REALTIME);
}

long long tn_realtime_ms(void) {
    return clock_ns(CLOCK_REALTIME) / 1000000LL;
}

int tn_gmtime(time_t t, struct tm *out) {
    return gmtime_r(&t, out) ? 0 : -1;
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_posix_sys_unused;
#endif /* TN_POSIX */
