#include "platform/tn_sys.h"

#if TN_WIN32

#include <stdlib.h>
#include <windows.h>

/* GetSystemInfo counts the processors of the calling thread's group (at most 64). */
int tn_logical_cores(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (int)si.dwNumberOfProcessors : 1;
}

/* Number of RelationProcessorCore records in `buf` (`bytes` long). */
static int count_core_records(const SYSTEM_LOGICAL_PROCESSOR_INFORMATION *buf, DWORD bytes) {
    int cores = 0;
    for (DWORD i = 0; i < bytes / sizeof *buf; i++) {
        if (buf[i].Relationship == RelationProcessorCore) cores++;
    }
    return cores;
}

int tn_physical_cores_os(void) {
    DWORD bytes = 0;
    GetLogicalProcessorInformation(NULL, &bytes);
    if (bytes == 0) return 0;
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION *buf =
        (SYSTEM_LOGICAL_PROCESSOR_INFORMATION *)malloc(bytes);
    if (!buf) return 0;
    int cores = GetLogicalProcessorInformation(buf, &bytes) ? count_core_records(buf, bytes) : 0;
    free(buf);
    return cores;
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_win32_sys_unused;
#endif /* TN_WIN32 */
