#ifndef TN_PLATFORM_TN_FS_H
#define TN_PLATFORM_TN_FS_H

/*
 * Files and directories behind one small interface (2026-12-25, Windows port phase 3, issue
 * #92). POSIX (src/platform/posix/tn_fs.c): each function is the one call, or the short fixed
 * sequence (open O_EXCL then fdopen), the call sites made inline before, so Linux and macOS
 * behave as they did. Windows (src/platform/win32/tn_fs.c): _stat64, _access, _mkdir,
 * MoveFileEx, _open/_fdopen, _commit, LockFileEx, GetDiskFreeSpaceEx, FindFirstFile.
 *
 * Paths are char strings in the OS's narrow code page. Functions return 0 on success and -1 on
 * failure unless the comment says otherwise; errno is set by the POSIX bodies (callers that
 * test EEXIST do so right after tn_fs_mkdir).
 */

#include <stddef.h>
#include <stdio.h>

#include "platform/tn_os.h"

/** What tn_fs_stat reports. */
typedef struct {
    int is_file;       /* a regular file */
    int is_dir;        /* a directory */
    long long size;    /* bytes */
    long long mtime_s; /* last modification, seconds since 1970 */
} tn_fs_stat_t;

/** stat(): follows links. 0 and `*st` filled, or -1. */
int tn_fs_stat(const char *path, tn_fs_stat_t *st);
/** 1 when the path exists / can be opened for reading by this user. */
int tn_fs_exists(const char *path);
int tn_fs_readable(const char *path);

/** A buffer size that holds any path the call sites handle (PATH_MAX where there is one). */
#define TN_PATH_MAX 4096

/** 1 when the path can be executed by this user (access X_OK; Windows: it exists). */
int tn_fs_executable(const char *path);
/**
 * Canonical absolute path of an existing `path` with links resolved, into `out` (`cap` bytes,
 * at least TN_PATH_MAX recommended). 0 on success; -1 when it does not exist or does not fit.
 */
int tn_fs_realpath(const char *path, char *out, size_t cap);
/** Current directory into `out`. 0 on success, -1 on failure or when it does not fit. */
int tn_fs_getcwd(char *out, size_t cap);

/** mkdir with permission bits `mode` (ignored on Windows). EEXIST is left in errno. */
int tn_fs_mkdir(const char *path, int mode);
int tn_fs_unlink(const char *path);
/** Renames, replacing an existing `to` atomically (rename / MoveFileEx REPLACE_EXISTING). */
int tn_fs_rename(const char *from, const char *to);

/**
 * Creates `path` that must not exist yet, owner-only (mode 0600), and returns a stream on it
 * (open O_CREAT|O_EXCL then fdopen). `mode` is the fopen mode: "wb"/"w" write-only, "r+b"
 * read-write. NULL when it exists or cannot be created.
 */
FILE *tn_fs_fopen_new(const char *path, const char *mode);
/** Like tn_fs_fopen_new but opens the file when it exists (never truncates); 0600 on create. */
FILE *tn_fs_fopen_open_or_create(const char *path, const char *mode);
/**
 * Creates a unique owner-only file from `tmpl` (ends in "XXXXXX", rewritten in place) and
 * returns a "wb" stream on it. NULL on failure.
 */
FILE *tn_fs_temp_file(char *tmpl);

/** Flushes the file's data to disk (fsync). The caller fflush()es the stream first. */
int tn_fs_sync(FILE *f);
/** Best effort: makes a rename into directory `dir` durable (fsync of the directory). */
void tn_fs_sync_dir(const char *dir);
/** Takes an exclusive advisory lock on the whole file without waiting. 0 = held. */
int tn_fs_lock_exclusive(FILE *f);

/** Bytes a non-privileged writer can still create under `dir`. 0 and `*out`, or -1. */
int tn_fs_free_bytes(const char *dir, unsigned long long *out);

/** Calling process id (getpid / GetCurrentProcessId). */
unsigned long tn_getpid(void);

/** Directory listing. Names include "." and ".." as readdir reports them; callers skip them. */
typedef struct tn_dir tn_dir_t;
/** NULL when the directory cannot be opened. */
tn_dir_t *tn_dir_open(const char *path);
/** Next entry name, valid until the next call or tn_dir_close; NULL at the end. */
const char *tn_dir_next(tn_dir_t *d);
void tn_dir_close(tn_dir_t *d);

#endif /* TN_PLATFORM_TN_FS_H */
