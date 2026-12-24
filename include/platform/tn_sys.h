#ifndef TN_PLATFORM_TN_SYS_H
#define TN_PLATFORM_TN_SYS_H

/*
 * Processor counts behind one interface (2026-12-24, Windows port phase 1, issue #92).
 * POSIX: sysconf (src/platform/posix/tn_sys.c); Windows: GetSystemInfo and
 * GetLogicalProcessorInformation (src/platform/win32/tn_sys.c). Later phases add the other
 * tn_sys.h helpers named in the issue (isatty, sleep, prefetch, page size).
 */

#include "core/platform.h"

/** Logical processors online, at least 1. */
int tn_logical_cores(void);

/**
 * Physical cores as the OS reports them directly; 0 when it has no direct answer (POSIX: the
 * caller reads /proc/cpuinfo or falls back to tn_logical_cores()).
 */
int tn_physical_cores_os(void);

#endif /* TN_PLATFORM_TN_SYS_H */
