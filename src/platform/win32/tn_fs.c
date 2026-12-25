#include "platform/tn_fs.h"

#if TN_WIN32

#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <windows.h>

int tn_fs_stat(const char *path, tn_fs_stat_t *st) {
    struct _stat64 s;
    if (_stat64(path, &s) != 0) return -1;
    st->is_file = (s.st_mode & _S_IFREG) ? 1 : 0;
    st->is_dir  = (s.st_mode & _S_IFDIR) ? 1 : 0;
    st->size    = (long long)s.st_size;
    st->mtime_s = (long long)s.st_mtime;
    return 0;
}

int tn_fs_exists(const char *path) {
    return _access(path, 0) == 0;
}

int tn_fs_readable(const char *path) {
    return _access(path, 4) == 0;
}

int tn_fs_executable(const char *path) {
    return _access(path, 0) == 0; /* Windows has no execute bit: existing is the test */
}

/* _fullpath makes the path absolute and collapses "." and ".."; it does not resolve links. */
int tn_fs_realpath(const char *path, char *out, size_t cap) {
    if (_access(path, 0) != 0) return -1;
    char tmp[TN_PATH_MAX];
    if (!_fullpath(tmp, path, sizeof tmp) || strlen(tmp) >= cap) return -1;
    memcpy(out, tmp, strlen(tmp) + 1);
    return 0;
}

int tn_fs_getcwd(char *out, size_t cap) {
    return _getcwd(out, (int)cap) ? 0 : -1;
}

int tn_fs_mkdir(const char *path, int mode) {
    (void)mode; /* Windows directories carry ACLs, not permission bits */
    return _mkdir(path);
}

int tn_fs_unlink(const char *path) {
    return _unlink(path);
}

/* MoveFileEx with REPLACE_EXISTING is the closest thing to POSIX rename() over a file. */
int tn_fs_rename(const char *from, const char *to) {
    return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 0 : -1;
}

static int open_flags(const char *mode) {
    return (strchr(mode, '+') ? _O_RDWR : _O_WRONLY) | _O_BINARY;
}

static FILE *stream_or_close(int fd, const char *mode) {
    if (fd < 0) return NULL;
    FILE *f = _fdopen(fd, mode);
    if (!f) _close(fd);
    return f;
}

FILE *tn_fs_fopen_new(const char *path, const char *mode) {
    int fd = _open(path, open_flags(mode) | _O_CREAT | _O_EXCL, _S_IREAD | _S_IWRITE);
    return stream_or_close(fd, mode);
}

FILE *tn_fs_fopen_open_or_create(const char *path, const char *mode) {
    int fd = _open(path, open_flags(mode) | _O_CREAT, _S_IREAD | _S_IWRITE);
    return stream_or_close(fd, mode);
}

FILE *tn_fs_temp_file(char *tmpl) {
    if (_mktemp_s(tmpl, strlen(tmpl) + 1) != 0) return NULL;
    return tn_fs_fopen_new(tmpl, "wb");
}

int tn_fs_sync(FILE *f) {
    return _commit(_fileno(f));
}

void tn_fs_sync_dir(const char *dir) {
    (void)dir; /* a directory cannot be flushed through the CRT; MOVEFILE_WRITE_THROUGH covers it */
}

int tn_fs_lock_exclusive(FILE *f) {
    HANDLE h = (HANDLE)_get_osfhandle(_fileno(f));
    OVERLAPPED ov;
    memset(&ov, 0, sizeof ov);
    DWORD flags = LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY;
    return LockFileEx(h, flags, 0, 0xFFFFFFFFu, 0xFFFFFFFFu, &ov) ? 0 : -1;
}

int tn_fs_free_bytes(const char *dir, unsigned long long *out) {
    ULARGE_INTEGER avail;
    if (!dir || !GetDiskFreeSpaceExA(dir, &avail, NULL, NULL)) return -1;
    *out = avail.QuadPart;
    return 0;
}

unsigned long tn_getpid(void) {
    return (unsigned long)GetCurrentProcessId();
}

struct tn_dir {
    HANDLE h;
    WIN32_FIND_DATAA data;
    int first; /* `data` already holds the first entry */
};

tn_dir_t *tn_dir_open(const char *path) {
    size_t n  = strlen(path);
    char *pat = (char *)malloc(n + 3);
    if (!pat) return NULL;
    memcpy(pat, path, n);
    memcpy(pat + n, "\\*", 3);
    tn_dir_t *d = (tn_dir_t *)calloc(1, sizeof *d);
    if (d) {
        d->h = FindFirstFileA(pat, &d->data);
        if (d->h == INVALID_HANDLE_VALUE) {
            free(d);
            d = NULL;
        } else {
            d->first = 1;
        }
    }
    free(pat);
    return d;
}

const char *tn_dir_next(tn_dir_t *d) {
    if (d->first) {
        d->first = 0;
        return d->data.cFileName;
    }
    return FindNextFileA(d->h, &d->data) ? d->data.cFileName : NULL;
}

void tn_dir_close(tn_dir_t *d) {
    if (!d) return;
    FindClose(d->h);
    free(d);
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_win32_fs_unused;
#endif /* TN_WIN32 */
