#ifndef TN_PLATFORM_TN_COMPAT_H
#define TN_PLATFORM_TN_COMPAT_H

/*
 * Prototypes for the POSIX shims in src/platform/win32/tn_compat.c (2026-12-25, issue #92).
 * The Windows build force-includes this header into every C file (CMakeLists.txt and
 * tools/check_win32_cross.sh), so call sites that have not moved onto the platform layer yet
 * compile unchanged. GCC 14 and later reject a call to an undeclared function, so without these
 * prototypes a native MinGW-w64 GCC 16 build fails where an older cross GCC only warned.
 * clock_gettime is not declared here: newer MinGW-w64 headers already provide it (an inline
 * wrapper in pthread_time.h), and tn_compat.c defines its own only when they do not.
 */

#include "platform/tn_os.h"

#if TN_WIN32
#include <stddef.h>

int   setenv(const char *name, const char *value, int overwrite);
int   unsetenv(const char *name);
char *strndup(const char *s, size_t n);
#endif /* TN_WIN32 */

#endif /* TN_PLATFORM_TN_COMPAT_H */
