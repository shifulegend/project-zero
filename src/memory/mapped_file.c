#include "memory/mapped_file.h"

#include <stdint.h>
#include <string.h>

#include "core/platform.h"

#if TN_POSIX

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* Pre-fault and back with huge pages (the settings of a file about to be run through), see the
 * comments in mapped_file_open_impl(). */
static void advise_resident(void *data, size_t file_size) {
    /* RANDOM: MoE routing accesses expert weights in arbitrary order —
     * disable read-ahead which would waste bandwidth pre-loading unused pages.
     * WILLNEED: belt-and-suspenders for kernels that ignore MAP_POPULATE. */
    posix_madvise(data, file_size, POSIX_MADV_RANDOM);
    posix_madvise(data, file_size, POSIX_MADV_WILLNEED);

    /*
     * K-3 RAM optimization: request Transparent Huge Pages (THP) backing.
     *
     * For the 1.18 GB weight file, this reduces TLB misses significantly —
     * each 2 MB huge page covers 512× more address space than a 4 KB base
     * page, so the TLB can hold the entire hot working set for all 24+ layers.
     *
     * Linux: MADV_HUGEPAGE asks the kernel THP daemon to back this mapping
     *   with 2 MB pages when they become available.  No-op if THP is disabled
     *   (transparent — never fails the open).
     * macOS: VM_FLAGS_SUPERPAGE_SIZE_2MB requires MAP_ALIGNED_SUPER at mmap
     *   time; we use madvise(MADV_ZERO_WIRED_PAGES) as the nearest equivalent
     *   to reduce wired page pressure (best-effort, safe to ignore on failure).
     * Windows: Handled separately in the Win32 branch below.
     */
#if defined(__linux__)
    madvise(data, file_size, MADV_HUGEPAGE);
#elif defined(__APPLE__)
    madvise(data, file_size, MADV_ZERO_WIRED_PAGES);
#endif
}

/* `resident`: pre-fault the whole file (inference) or leave it to be read on demand (a command
 * that only reads the header, mapped_file_open_lazy). */
static TernaryError mapped_file_open_impl(MappedFile *mf, const char *path, int resident) {
    memset(mf, 0, sizeof(*mf));
    mf->fd = -1;

    int fd = open(path, O_RDONLY);
    TN_CHECK(fd != -1, TN_ERR_FILE_OPEN);

    /* Enforce an OS-level shared read lock to prevent another process
     * from truncating or modifying the weights file while mmapped,
     * which would otherwise cause a fatal SIGBUS crash. */
    if (flock(fd, LOCK_SH | LOCK_NB) != 0) {
        close(fd);
        return TN_ERR_FILE_OPEN;
    }

    struct stat sb;
    if (fstat(fd, &sb) == -1) {
        flock(fd, LOCK_UN);
        close(fd);
        return TN_ERR_FILE_STAT;
    }

    /* Validate size before casting: negative off_t would become a huge
     * size_t, and zero-size files cannot be mmapped. Also must close fd
     * and release flock on failure (TN_CHECK does a bare return). */
    if (sb.st_size <= 0) {
        flock(fd, LOCK_UN);
        close(fd);
        return TN_ERR_FILE_STAT;
    }
    size_t file_size = (size_t)sb.st_size;

    /* MAP_POPULATE pre-faults all pages at mmap time, eliminating minor page
     * faults during inference.  Without it, MoE random expert access causes
     * a page fault on every 4KB page (5–10 µs each), adding ~30 ms per MoE
     * layer and reducing effective bandwidth from 16 GB/s to ~2 GB/s.
     *
     * MAP_POPULATE trades ~2–5 seconds of startup I/O for sustained inference
     * at near-peak DRAM bandwidth.  On systems with insufficient RAM the kernel
     * silently ignores the flag, so it is always safe to set. */
    /* MAP_POPULATE is Linux-only; on macOS/BSD we fall back to MAP_PRIVATE and
     * rely on POSIX_MADV_WILLNEED below to trigger prefaulting. */
#ifndef MAP_POPULATE
#define MAP_POPULATE 0
#endif
    void *data = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE | (resident ? MAP_POPULATE : 0), fd,
                      0);
    if (data == MAP_FAILED) {
        flock(fd, LOCK_UN);
        close(fd);
        return TN_ERR_MMAP_FAILED;
    }
    if (resident) advise_resident(data, file_size);

    mf->data = data;
    mf->size = file_size;
    mf->fd   = fd;
    return TN_OK;
}

TernaryError mapped_file_open(MappedFile *mf, const char *path) {
    return mapped_file_open_impl(mf, path, 1);
}

TernaryError mapped_file_open_lazy(MappedFile *mf, const char *path) {
    return mapped_file_open_impl(mf, path, 0);
}

void mapped_file_close(MappedFile *mf) {
    /* mf->data and mf->fd are only ever set together, on mapped_file_open()'s
     * single success path (both NULL/-1 on any of its failure paths and on a
     * struct that was simply zero-initialized and never opened at all) — so
     * gating the fd teardown on mf->data is what actually delivers this
     * function's "safe to call on a zeroed MappedFile" doc promise. Without
     * it, a zeroed struct has fd == 0, and `close(0)` would silently close
     * stdin instead of being the no-op callers rely on (2026-09-22: found
     * while adding a caller — loaded_model_free() in runtime/model_load.c — that
     * is documented to make exactly this zeroed-struct call). */
    if (mf->data) {
        munmap(mf->data, mf->size);
        if (mf->fd >= 0) {
            flock(mf->fd, LOCK_UN);
            close(mf->fd);
        }
    }
    memset(mf, 0, sizeof(*mf));
    mf->fd = -1;
}

#elif TN_WIN32

#include <windows.h>

TernaryError mapped_file_open(MappedFile *mf, const char *path) {
    memset(mf, 0, sizeof(*mf));

    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, NULL);
    TN_CHECK(hFile != INVALID_HANDLE_VALUE, TN_ERR_FILE_OPEN);

    LARGE_INTEGER file_size;
    if (!GetFileSizeEx(hFile, &file_size)) {
        CloseHandle(hFile);
        return TN_ERR_FILE_STAT;
    }

    HANDLE hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMapping) {
        CloseHandle(hFile);
        return TN_ERR_MMAP_FAILED;
    }

    void *data = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMapping);
    if (!data) {
        CloseHandle(hFile);
        return TN_ERR_MMAP_FAILED;
    }

    mf->data   = data;
    mf->size   = (size_t)file_size.QuadPart;
    mf->handle = hFile; /* store native HANDLE without truncation (QA-BUG-003) */
    return TN_OK;
}

/* A Windows view is demand-paged already. */
TernaryError mapped_file_open_lazy(MappedFile *mf, const char *path) {
    return mapped_file_open(mf, path);
}

void mapped_file_close(MappedFile *mf) {
    if (mf->data) {
        UnmapViewOfFile(mf->data);
    }
    if (mf->handle) {
        CloseHandle(mf->handle);
    }
    memset(mf, 0, sizeof(*mf));
}

#endif

void mapped_file_release(const void *p, size_t n) {
#if defined(__linux__)
    long pg = sysconf(_SC_PAGESIZE);
    if (!p || pg <= 0) return;
    uintptr_t a = (uintptr_t)p, e = a + n;
    uintptr_t lo = (a + (uintptr_t)pg - 1) & ~((uintptr_t)pg - 1);
    uintptr_t hi = e & ~((uintptr_t)pg - 1);
    /* Read-only private file mapping: MADV_DONTNEED drops the pages; the
     * next access refaults them from the file, never zero-fills. */
    if (hi > lo) (void)madvise((void *)lo, hi - lo, MADV_DONTNEED);
#else
    (void)p;
    (void)n;
#endif
}
