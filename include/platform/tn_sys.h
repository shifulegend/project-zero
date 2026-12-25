#ifndef TN_PLATFORM_TN_SYS_H
#define TN_PLATFORM_TN_SYS_H

/*
 * Small system queries behind one interface (2026-12-24, Windows port, issue #92). Phase 1:
 * processor counts. Phase 2: terminal test, sleeping, pause-until-signal, page size, installed
 * RAM and a paging hint. POSIX (src/platform/posix/tn_sys.c): each is the one call it is named
 * after (sysconf, isatty, nanosleep, pause, madvise); Windows (src/platform/win32/tn_sys.c):
 * GetSystemInfo, GetLogicalProcessorInformation, _isatty, Sleep, GlobalMemoryStatusEx,
 * PrefetchVirtualMemory.
 */

#include <stddef.h>
#include <time.h>

#include "platform/tn_os.h"

/** Logical processors online, at least 1. */
int tn_logical_cores(void);

/**
 * Physical cores as the OS reports them directly; 0 when it has no direct answer (POSIX: the
 * caller reads /proc/cpuinfo or falls back to tn_logical_cores()).
 */
int tn_physical_cores_os(void);

/** 1 when file descriptor `fd` (0 stdin, 1 stdout, 2 stderr) is a terminal. */
int tn_isatty(int fd);

/** Sleeps for `ms` milliseconds (a signal may end it early on POSIX). */
void tn_sleep_ms(int ms);

/**
 * Blocks until a signal handler has run (POSIX: pause()); Windows has no signals to wait for, so
 * it sleeps a short while and returns. Callers loop on a flag the handler sets:
 * `while (!flag) tn_pause();`.
 */
void tn_pause(void);

/** Virtual-memory page size in bytes, at least 1 (4096 when the OS does not say). */
long tn_page_size(void);

/** Installed physical RAM in bytes; 0 when the OS does not say. */
long long tn_total_ram_bytes(void);

/**
 * Hint that [p, p+len) will be read soon, so the OS may page it in ahead of time (POSIX:
 * madvise(MADV_WILLNEED) on the enclosing pages; Windows: PrefetchVirtualMemory). Best effort,
 * no result; never changes the contents.
 */
void tn_prefetch_pages(const void *p, size_t len);

/**
 * The user's home directory as the environment gives it (POSIX: $HOME, Windows: %USERPROFILE%);
 * NULL when unset. The string belongs to the environment: do not modify or free it.
 */
const char *tn_home_dir(void);
/** Like tn_home_dir but, when $HOME is unset, asks the account database (POSIX getpwuid). */
const char *tn_home_dir_account(void);

/**
 * Makes SIGINT and SIGTERM (Ctrl+C / Ctrl+Break on Windows) call `handler(signo)` instead of
 * ending the process. POSIX: sigaction with no flags; Windows: the CRT's signal().
 */
void tn_on_shutdown_signals(void (*handler)(int));

/** Monotonic clock in nanoseconds (clock_gettime(CLOCK_MONOTONIC) / QueryPerformanceCounter). */
long long tn_monotonic_ns(void);
/** Wall clock in nanoseconds since 1970-01-01 UTC (CLOCK_REALTIME / system time as FILETIME). */
long long tn_realtime_ns(void);
/** Wall clock in milliseconds since 1970-01-01 UTC. */
long long tn_realtime_ms(void);
/** Broken-down UTC time of `t` into `*out` (gmtime_r / gmtime_s). 0 on success. */
int tn_gmtime(time_t t, struct tm *out);

#endif /* TN_PLATFORM_TN_SYS_H */
