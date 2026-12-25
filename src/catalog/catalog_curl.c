/*
 * catalog/catalog_curl.c — the catalogue's HTTP transport: curl run with an argv (no shell), the
 * same pattern as update/update_transport.c: https pinned for the request and every redirect, the
 * body read from a pipe with a hard cap (curl is killed when it is exceeded), headers into a
 * private file that is deleted afterwards. See catalog/catalog_fetch.h.
 */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "catalog/catalog_fetch.h"
#include "catalog/catalog_state.h"
#include "core/fs_util.h"
#include "core/platform.h"
#include "platform/tn_fs.h"

#if TN_POSIX
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

#define HDR_MAX 65536
#define ARGV_MAX 40

void catalog_get_res_free(CatGetRes *res) {
    free(res->body);
    res->body = NULL;
    res->len  = 0;
}

/* The host part of "http://host[:port]/..." is a loopback name or address. */
static int loopback_host(const char *h) {
    static const char *const local[] = {"127.0.0.1", "localhost", "[::1]"};
    for (size_t i = 0; i < sizeof(local) / sizeof(local[0]); i++) {
        size_t n = strlen(local[i]);
        if (strncmp(h, local[i], n) == 0 && strchr(":/", h[n]) != NULL) return 1;
    }
    return 0;
}

static int url_chars_ok(const char *url) {
    for (const char *p = url; *p; p++)
        if (isspace((unsigned char)*p) || strchr("\"'\\", *p) || (unsigned char)*p < 0x20) return 0;
    return 1;
}

const char *catalog_url_proto(const char *url) {
    if (!url || strlen(url) > 255 || !url_chars_ok(url)) return NULL;
    if (strncmp(url, "https://", 8) == 0) return url[8] ? "https" : NULL;
    if (strncmp(url, "http://", 7) == 0 && loopback_host(url + 7)) return "http";
    return NULL;
}

int catalog_url_valid(const char *url) {
    return catalog_url_proto(url) != NULL;
}

#if TN_POSIX
typedef struct {
    char *buf;
    size_t len;
    int over;
} Body;

/* Reads fd to EOF into b; stops and sets over when more than cap bytes arrive. */
static void read_body(int fd, size_t cap, Body *b) {
    size_t room = 65536;
    b->buf      = (char *)malloc(room + 1);
    for (; b->buf;) {
        if (b->len == room) {
            if (room >= cap + 1) {
                b->over = 1;
                return;
            }
            size_t nr = room * 2 > cap + 1 ? cap + 1 : room * 2;
            char *nb  = (char *)realloc(b->buf, nr + 1);
            if (!nb) {
                free(b->buf);
                b->buf = NULL;
                return;
            }
            b->buf = nb;
            room   = nr;
        }
        ssize_t r = read(fd, b->buf + b->len, room - b->len);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return;
        b->len += (size_t)r;
    }
}

static void push(const char **v, int *n, const char *s) {
    if (*n < ARGV_MAX - 1) v[(*n)++] = s;
}

typedef struct {
    char proto[8], tmo[16], hdr[1300], inm[200];
} ArgText;

static int build_argv(const CatGetReq *r, const char *hdrpath, ArgText *t, const char **v) {
    int n = 0;
    snprintf(t->proto, sizeof(t->proto), "=%s", r->proto);
    snprintf(t->tmo, sizeof(t->tmo), "%d", r->timeout_s > 0 ? r->timeout_s : CAT_HTTP_TIMEOUT_S);
    snprintf(t->hdr, sizeof(t->hdr), "%s", hdrpath);
    const char *fixed[] = {"curl",
                           "-q",
                           "-sS",
                           "-L",
                           "--max-redirs",
                           "3",
                           "--proto",
                           t->proto,
                           "--proto-redir",
                           "=https",
                           "--connect-timeout",
                           "5",
                           "--max-time",
                           t->tmo,
                           "-D",
                           t->hdr,
                           "-A",
                           r->ua};
    for (size_t i = 0; i < sizeof(fixed) / sizeof(fixed[0]); i++) push(v, &n, fixed[i]);
    if (strcmp(r->proto, "http") == 0) {
        push(v, &n, "--noproxy");
        push(v, &n, "*");
    }
    if (r->etag) {
        snprintf(t->inm, sizeof(t->inm), "If-None-Match: %s", r->etag);
        push(v, &n, "-H");
        push(v, &n, t->inm);
    }
    push(v, &n, "--url");
    push(v, &n, r->url);
    v[n] = NULL;
    return n;
}

/* Spawns curl with stdout on a pipe; the child's pid and the read end, or -1. */
static int spawn_curl(char *const argv[], pid_t *pid, int *rfd) {
    int fds[2];
    if (pipe(fds) != 0) return -1;
    posix_spawn_file_actions_t fa;
    if (posix_spawn_file_actions_init(&fa) != 0) {
        close(fds[0]);
        close(fds[1]);
        return -1;
    }
    posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa, fds[0]);
    posix_spawn_file_actions_addclose(&fa, fds[1]);
    int rc = posix_spawnp(pid, "curl", &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    if (rc != 0) {
        close(fds[0]);
        return -1;
    }
    *rfd = fds[0];
    return 0;
}

static int token_eq(const char *s, const char *name, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (tolower((unsigned char)s[i]) != name[i]) return 0;
    return 1;
}

/* Status and ETag of the last response block in the header file text. */
static char *last_block(char *text) {
    char *block = text;
    for (char *p = text; (p = strstr(p, "HTTP/")) != NULL; p++)
        if (p == text || p[-1] == '\n') block = p;
    return block;
}

/* Copies the value of the ETag header line starting at `line` (the "\n" before it). */
static void read_etag(const char *line, char *etag, size_t etag_n) {
    const char *v = line + 6;
    while (*v == ' ' || *v == '\t') v++;
    size_t n = strcspn(v, "\r\n");
    if (n > 0 && n < etag_n) {
        memcpy(etag, v, n);
        etag[n] = '\0';
    }
    if (!catalog_etag_ok(etag)) etag[0] = '\0';
}

static int parse_headers(char *text, int *status, char *etag, size_t etag_n) {
    char *block = last_block(text);
    *status     = 0;
    etag[0]     = '\0';
    if (strncmp(block, "HTTP/", 5) != 0) return -1;
    const char *sp = strchr(block, ' ');
    if (!sp) return -1;
    *status = atoi(sp + 1);
    for (char *line = strchr(block, '\n'); line; line = strchr(line + 1, '\n'))
        if (token_eq(line + 1, "etag:", 5)) read_etag(line, etag, etag_n);
    return *status > 0 ? 0 : -1;
}

static int load_headers(const char *path, CatGetRes *res) {
    char *text = catalog_read_file(path, HDR_MAX, NULL);
    if (!text) return -1;
    int rc = parse_headers(text, &res->status, res->etag, sizeof(res->etag));
    free(text);
    return rc;
}

static void reap(pid_t pid, int kill_it, int *exit_ok) {
    int st = 0;
    if (kill_it) kill(pid, SIGKILL);
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    *exit_ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

int catalog_curl_get(const CatGetReq *req, CatGetRes *res) {
    char hdrpath[1200];
    memset(res, 0, sizeof(*res));
    if (snprintf(hdrpath, sizeof(hdrpath), "%s/.catalog.hdr.%lu", req->scratch_dir, tn_getpid()) >=
        (int)sizeof(hdrpath))
        return -1;
    tn_mkdir_parents(hdrpath);
    tn_fs_unlink(hdrpath);
    ArgText t;
    const char *v[ARGV_MAX];
    build_argv(req, hdrpath, &t, v);
    pid_t pid;
    int fd, ok = 0;
    if (spawn_curl((char *const *)v, &pid, &fd) != 0) return -1;
    Body b = {NULL, 0, 0};
    read_body(fd, req->max_bytes, &b);
    close(fd);
    reap(pid, b.over || !b.buf, &ok);
    int got = ok && b.buf && !b.over && load_headers(hdrpath, res) == 0;
    tn_fs_unlink(hdrpath);
    res->too_large = b.over;
    if (!got) {
        free(b.buf);
        res->status = 0;
        return -1;
    }
    if (b.len == 0) {
        free(b.buf);
    } else {
        b.buf[b.len] = '\0';
        res->body    = b.buf;
        res->len     = b.len;
    }
    return 0;
}
#else
int catalog_curl_get(const CatGetReq *req, CatGetRes *res) {
    (void)req;
    memset(res, 0, sizeof(*res));
    return -1;
}
#endif
