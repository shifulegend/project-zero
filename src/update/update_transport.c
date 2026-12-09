#include "update/update_transport.h"

#include <stdio.h>
#include <stdlib.h>

#include "core/platform.h"
#include "update/update_check.h"

#if TN_POSIX
#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

#if TN_POSIX
/* Spawn curl with stdout on a pipe; returns the child's pid and the read end, or -1. */
static int spawn_curl(const char *url, int timeout_s, const char *ua, pid_t *pid, int *read_fd) {
    int fds[2];
    if (pipe(fds) != 0) return -1;
    char tmo[16];
    snprintf(tmo, sizeof(tmo), "%d", timeout_s > 0 ? timeout_s : UPDATE_DEFAULT_TIMEOUT_S);
    char maxsz[24];
    snprintf(maxsz, sizeof(maxsz), "%u", UPDATE_MAX_BODY);
    /* posix_spawnp, not fork+exec: the server is multithreaded, and spawn
     * gives the child a clean start without running anything async-unsafe. */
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
    /* argv goes straight to the program — no shell, so nothing in url/ua is interpreted. */
    char *const argv[] = {"curl",
                          "-fsSL",
                          "--proto",
                          "=https",
                          "--proto-redir",
                          "=https",
                          "--max-time",
                          tmo,
                          "--max-filesize",
                          maxsz,
                          "-H",
                          "Accept: application/vnd.github+json",
                          "-H",
                          "X-GitHub-Api-Version: 2022-11-28",
                          "-A",
                          (char *)ua,
                          (char *)url,
                          NULL};
    int rc             = posix_spawnp(pid, "curl", &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    if (rc != 0) {
        close(fds[0]);
        return -1;
    }
    *read_fd = fds[0];
    return 0;
}

/* Read the pipe to EOF into a NUL-terminated heap buffer of at most UPDATE_MAX_BODY bytes.
 * Returns NULL on allocation failure or when the output reaches the limit (*over set). */
static char *read_capped(int fd, size_t *out_len, int *over) {
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap + 1);
    *over     = 0;
    for (;;) {
        if (!buf) break;
        if (len == cap) {
            if (cap >= UPDATE_MAX_BODY) {
                *over = 1;
                break;
            }
            size_t nc = cap * 2 > UPDATE_MAX_BODY ? UPDATE_MAX_BODY : cap * 2;
            char *nb  = (char *)realloc(buf, nc + 1);
            if (!nb) {
                free(buf);
                buf = NULL;
                break;
            }
            buf = nb;
            cap = nc;
        }
        ssize_t r = read(fd, buf + len, cap - len);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        len += (size_t)r;
    }
    *out_len = len;
    return buf;
}

/* 1 when the child exited normally with status 0 (not killed by a signal). */
static int exited_ok(int st) {
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

int update_curl_fetch(const char *url, int timeout_s, const char *ua, char **body) {
    *body = NULL;
    pid_t pid;
    int fd;
    if (spawn_curl(url, timeout_s, ua, &pid, &fd) != 0) return -1;
    size_t len;
    int over;
    char *buf = read_capped(fd, &len, &over);
    close(fd);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    int got_body = buf && !over && len > 0;
    if (!got_body || !exited_ok(st)) {
        free(buf);
        return -1;
    }
    buf[len] = '\0';
    *body    = buf;
    return 0;
}
#else
int update_curl_fetch(const char *url, int timeout_s, const char *ua, char **body) {
    (void)url;
    (void)timeout_s;
    (void)ua;
    *body = NULL;
    return -1;
}
#endif
