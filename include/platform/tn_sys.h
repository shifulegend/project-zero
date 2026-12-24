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

#include "core/platform.h"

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

#endif /* TN_PLATFORM_TN_SYS_H */
