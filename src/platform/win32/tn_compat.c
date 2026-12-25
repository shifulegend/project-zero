/*
 * POSIX functions the Windows C runtime lacks, for call sites that have not moved onto the
 * platform modules yet (2026-12-25, Windows port phase 3, issue #92): setenv/unsetenv in
 * cli/session_startup.c, math/simd_dispatch.c and runtime/calib_run.c, clock_gettime in
 * transformer/forward.c, strndup in api/chat_tools_*.c and api/json_dom.c. Each shim is the
 * POSIX contract in terms of the CRT, so those files build unchanged on Windows; a call site that
 * migrates later stops using its shim, and a shim with no caller left is deleted.
 */
#include "platform/tn_os.h"

#if TN_WIN32

#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "platform/tn_compat.h"
#include "platform/tn_sys.h"

static int env_name_ok(const char *name) {
    if (!name || !*name) return 0;
    return strchr(name, '=') == NULL;
}

int setenv(const char *name, const char *value, int overwrite) {
    if (!env_name_ok(name) || !value) return -1;
    if (!overwrite && getenv(name)) return 0;
    return _putenv_s(name, value);
}

/* _putenv_s with an empty value removes the variable from the environment. */
int unsetenv(const char *name) {
    if (!env_name_ok(name)) return -1;
    return _putenv_s(name, "");
}

/* Newer MinGW-w64 headers (winpthreads, e.g. GCC 16 / MinGW-w64 14) already define clock_gettime
 * as an inline wrapper in <time.h>; a second definition would not compile. */
#ifndef WINPTHREAD_CLOCK_DECL
int clock_gettime(clockid_t id, struct timespec *ts) {
    long long ns = (id == CLOCK_REALTIME) ? tn_realtime_ns() : tn_monotonic_ns();
    ts->tv_sec   = (time_t)(ns / 1000000000LL);
    ts->tv_nsec  = (long)(ns % 1000000000LL);
    return 0;
}
#endif /* WINPTHREAD_CLOCK_DECL */

char *strndup(const char *s, size_t n) {
    size_t len = 0;
    while (len < n && s[len]) len++;
    char *p = (char *)malloc(len + 1);
    if (!p) return NULL;
    memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_win32_compat_unused;
#endif /* TN_WIN32 */
