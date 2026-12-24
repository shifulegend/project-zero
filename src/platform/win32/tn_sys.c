#include "platform/tn_sys.h"

#if TN_WIN32

#include <io.h> /* _isatty */
#include <stdint.h>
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

int tn_isatty(int fd) {
    return _isatty(fd) ? 1 : 0;
}

void tn_sleep_ms(int ms) {
    if (ms > 0) Sleep((DWORD)ms);
}

/* No signals to wait for: a short sleep makes `while (!flag) tn_pause();` a cheap poll. */
void tn_pause(void) {
    Sleep(50);
}

long tn_page_size(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize > 0 ? (long)si.dwPageSize : 4096;
}

long long tn_total_ram_bytes(void) {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (long long)ms.ullTotalPhys : 0;
}

/* PrefetchVirtualMemory needs Windows 8 or later, the minimum this port targets. */
void tn_prefetch_pages(const void *p, size_t len) {
    if (!p || len == 0) return;
    WIN32_MEMORY_RANGE_ENTRY r;
    r.VirtualAddress = (PVOID)p;
    r.NumberOfBytes  = len;
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_win32_sys_unused;
#endif /* TN_WIN32 */
