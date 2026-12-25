/* _DEFAULT_SOURCE for flock()/mkstemp()/fdopen() under strict -std=c99 on Linux. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include "platform/tn_fs.h"

#if TN_POSIX

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>

int tn_fs_stat(const char *path, tn_fs_stat_t *st) {
    struct stat s;
    if (stat(path, &s) != 0) return -1;
    st->is_file = S_ISREG(s.st_mode) ? 1 : 0;
    st->is_dir  = S_ISDIR(s.st_mode) ? 1 : 0;
    st->size    = (long long)s.st_size;
    st->mtime_s = (long long)s.st_mtime;
    return 0;
}

int tn_fs_exists(const char *path) {
    return access(path, F_OK) == 0;
}

int tn_fs_readable(const char *path) {
    return access(path, R_OK) == 0;
}

int tn_fs_executable(const char *path) {
    return access(path, X_OK) == 0;
}

/* realpath() writes up to PATH_MAX bytes: go through a local buffer, then copy what fits. */
int tn_fs_realpath(const char *path, char *out, size_t cap) {
    char tmp[PATH_MAX];
    if (!realpath(path, tmp) || strlen(tmp) >= cap) return -1;
    memcpy(out, tmp, strlen(tmp) + 1);
    return 0;
}

int tn_fs_getcwd(char *out, size_t cap) {
    return getcwd(out, cap) ? 0 : -1;
}

int tn_fs_mkdir(const char *path, int mode) {
    return mkdir(path, (mode_t)mode);
}

int tn_fs_unlink(const char *path) {
    return unlink(path);
}

int tn_fs_rename(const char *from, const char *to) {
    return rename(from, to);
}

/* O_RDWR when the fopen mode has a '+', else O_WRONLY: all the call sites needed. */
static int open_flags(const char *mode) {
    return strchr(mode, '+') ? O_RDWR : O_WRONLY;
}

static FILE *stream_or_close(int fd, const char *mode) {
    if (fd < 0) return NULL;
    FILE *f = fdopen(fd, mode);
    if (!f) close(fd);
    return f;
}

FILE *tn_fs_fopen_new(const char *path, const char *mode) {
    return stream_or_close(open(path, open_flags(mode) | O_CREAT | O_EXCL, 0600), mode);
}

FILE *tn_fs_fopen_open_or_create(const char *path, const char *mode) {
    return stream_or_close(open(path, open_flags(mode) | O_CREAT, 0600), mode);
}

FILE *tn_fs_temp_file(char *tmpl) {
    return stream_or_close(mkstemp(tmpl), "wb");
}

int tn_fs_sync(FILE *f) {
    return fsync(fileno(f));
}

void tn_fs_sync_dir(const char *dir) {
    int dfd = open(dir, O_RDONLY);
    if (dfd < 0) return;
    (void)fsync(dfd);
    close(dfd);
}

int tn_fs_lock_exclusive(FILE *f) {
    return flock(fileno(f), LOCK_EX | LOCK_NB);
}

int tn_fs_free_bytes(const char *dir, unsigned long long *out) {
    struct statvfs sv;
    if (!dir || statvfs(dir, &sv) != 0) return -1;
    *out = (unsigned long long)sv.f_bavail * (unsigned long long)sv.f_frsize;
    return 0;
}

unsigned long tn_getpid(void) {
    return (unsigned long)getpid();
}

struct tn_dir {
    DIR *d;
};

tn_dir_t *tn_dir_open(const char *path) {
    DIR *d = opendir(path);
    if (!d) return NULL;
    tn_dir_t *h = (tn_dir_t *)malloc(sizeof *h);
    if (!h) {
        closedir(d);
        return NULL;
    }
    h->d = d;
    return h;
}

const char *tn_dir_next(tn_dir_t *d) {
    struct dirent *e = readdir(d->d);
    return e ? e->d_name : NULL;
}

void tn_dir_close(tn_dir_t *d) {
    if (!d) return;
    closedir(d->d);
    free(d);
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_posix_fs_unused;
#endif /* TN_POSIX */
