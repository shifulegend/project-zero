#include "platform/tn_sys.h"

#if TN_POSIX

#include <unistd.h> /* sysconf(_SC_NPROCESSORS_ONLN) */

int tn_logical_cores(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (int)n : 1;
}

/* POSIX has no portable physical-core query; the caller parses /proc/cpuinfo where it exists. */
int tn_physical_cores_os(void) {
    return 0;
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_posix_sys_unused;
#endif /* TN_POSIX */
