/*
 * cli/http_fetch.c — see cli/http_fetch.h.
 */
#include "cli/http_fetch.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>

#include "core/platform.h"
#if TN_POSIX
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

#define FETCH_ARGV_MAX 24
#define TOKEN_MAX 512

int pz_token_ok(const char *token) {
    static const char alphabet[] =
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_-.~+/=";
    if (!token || !*token) return 0;
    size_t n = strlen(token);
    return n <= TOKEN_MAX && strspn(token, alphabet) == n;
}

#if TN_POSIX
/* Runs argv (no shell); returns the exit code, or -1 when it could not be started. */
static int spawn_wait(char *const argv[]) {
    pid_t pid;
    if (posix_spawnp(&pid, argv[0], NULL, NULL, argv, environ) != 0) return -1;
    int st = 0;
    while (waitpid(pid, &st, 0) < 0)
        if (errno != EINTR) return -1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static void push(const char **v, int *n, const char *s) {
    if (*n < FETCH_ARGV_MAX - 1) v[(*n)++] = s;
}

/* The scheme the whole transfer is held to, as a curl --proto value ("=https"). */
static void push_protocols(const char **v, int *n, const char *proto, char *own, size_t cap) {
    snprintf(own, cap, "=%s", proto);
    push(v, n, "--proto");
    push(v, n, own);
    push(v, n, "--proto-redir");
    push(v, n, strcmp(proto, "https") == 0 ? "=https" : "=https,http,file");
}

static int build_argv(const PzFetch *f, const char *proto, const char *cfg, const char **v,
                      char *own, size_t cap) {
    int n = 0;
    push(v, &n, "curl");
    push(v, &n, "-fL");
    push(v, &n, "--retry");
    push(v, &n, "3");
    push_protocols(v, &n, proto, own, cap);
    if (f->resume) {
        push(v, &n, "-C");
        push(v, &n, "-");
    }
    push(v, &n, f->progress ? "--progress-bar" : "-sS");
    if (cfg) {
        push(v, &n, "-K");
        push(v, &n, cfg);
    }
    push(v, &n, "-o");
    push(v, &n, f->dest);
    push(v, &n, "--url");
    push(v, &n, f->url);
    v[n] = NULL;
    return n;
}

/* Writes the Authorization header into a private file next to dest; 0 on success. */
static int write_token_cfg(const char *path, const char *token) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return -1;
    FILE *f = fdopen(fd, "w");
    if (!f) {
        close(fd);
        unlink(path);
        return -1;
    }
    int rc = fprintf(f, "header = \"Authorization: Bearer %s\"\n", token) > 0 ? 0 : -1;
    if (fclose(f) != 0) rc = -1;
    if (rc != 0) unlink(path);
    return rc;
}

int pz_fetch(const PzFetch *f) {
    const char *proto = f->proto ? f->proto : "https";
    char cfg[1100], own[16];
    const char *tok = strcmp(proto, "https") == 0 ? f->token : NULL;
    if (tok && !pz_token_ok(tok)) return PZ_FETCH_BAD_TOKEN;
    int have_cfg = 0;
    if (tok) {
        snprintf(cfg, sizeof(cfg), "%s.curlcfg", f->dest);
        unlink(cfg);
        if (write_token_cfg(cfg, tok) != 0) return PZ_FETCH_NO_CURL;
        have_cfg = 1;
    }
    const char *v[FETCH_ARGV_MAX];
    build_argv(f, proto, have_cfg ? cfg : NULL, v, own, sizeof(own));
    int rc = spawn_wait((char *const *)v);
    if (have_cfg) unlink(cfg);
    return rc < 0 ? PZ_FETCH_NO_CURL : rc;
}
#else
int pz_fetch(const PzFetch *f) {
    (void)f;
    return PZ_FETCH_NO_CURL;
}
#endif
