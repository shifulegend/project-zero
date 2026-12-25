/* _DEFAULT_SOURCE for realpath() under strict -std=c99 on Linux/glibc —
 * defined before any system header to take effect. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif

#include "agent/cmd_exec.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/select.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* Very small allow-list to prevent destructive commands. Extend as needed. */
static const char *allowlist[] = {"echo", "ls", "cat", "pwd", "uname", "date", "id", NULL};

/* Trusted directories to resolve an allow-listed command name against,
 * instead of the process's own (possibly attacker-influenced) $PATH --
 * closes the "PATH hijacking" known gap: execvp() searches $PATH, so a
 * malicious "ls" placed in a directory earlier in PATH than the real one
 * would otherwise win. Fixed, never sourced from the environment: these
 * are the standard POSIX-utility locations on every Linux distro (whether
 * or not /bin is itself a symlink to /usr/bin) and macOS -- every
 * allow-listed command is always in one of them. (2026-09-19: see
 * docs/ai/mistakes.md for the differential run that flagged this gap.) */
static const char *trusted_bin_dirs[] = {"/bin", "/usr/bin", NULL};

/* Resolves `cmd_name` to an absolute, executable path inside
 * trusted_bin_dirs. Returns 1 and NUL-terminates `out` on success, 0 if no
 * trusted directory has an executable file by that name. */
static int resolve_trusted_path(const char *cmd_name, char *out, size_t out_size) {
    for (int i = 0; trusted_bin_dirs[i]; i++) {
        int n = snprintf(out, out_size, "%s/%s", trusted_bin_dirs[i], cmd_name);
        if (n < 0 || (size_t)n >= out_size) continue;
        if (access(out, X_OK) == 0) return 1;
    }
    return 0;
}

int exec_policy_allows(const char *cmd_name) {
    if (!cmd_name) return 0;
    for (size_t i = 0; allowlist[i] != NULL; i++) {
        if (strcmp(cmd_name, allowlist[i]) == 0) return 1;
    }
    return 0;
}

/* True if `arg` is a relative path with no ".." traversal segment anywhere
 * in it -- confines file-reading commands to the current working
 * directory's subtree. Rejects absolute paths (leading '/') and home-dir
 * shortcuts (leading '~'). A ".." must be its own path segment (bounded by
 * '/' or string start/end) to match -- "foo..bar" or "..." are not
 * traversal and are left alone. */
/* True when arg[i] starts a ".." path segment (bounded by '/' or the string ends). */
static int dotdot_segment_at(const char *arg, size_t len, size_t i) {
    if (arg[i] != '.') return 0;
    if (i != 0 && arg[i - 1] != '/') return 0;
    if (i + 1 >= len || arg[i + 1] != '.') return 0;
    return i + 2 == len || arg[i + 2] == '/';
}

static int path_arg_is_safe(const char *arg) {
    if (!arg || !arg[0]) return 1;
    if (arg[0] == '/' || arg[0] == '~') return 0;
    size_t len = strlen(arg);
    for (size_t i = 0; i < len; i++)
        if (dotdot_segment_at(arg, len, i)) return 0; /* found a ".." path segment */
    return 1;
}

/* True if `arg` (an already lexically-safe relative path) does not escape
 * the CWD subtree via a symlink. path_arg_is_safe() only rejects literal
 * ".." segments and absolute/home paths -- a plain relative name that is
 * itself a symlink pointing outside the CWD (e.g. "escape" -> "/etc/passwd")
 * passes that check but still reads arbitrary host files. Resolves both
 * sides with realpath() (which also collapses any symlinks in the CWD
 * itself, so the comparison is canonical-to-canonical) and requires the
 * resolved path to be the CWD itself or a real descendant of it. If `arg`
 * doesn't exist (ENOENT), realpath() fails and this defers to the lexical
 * check alone -- cat/ls on a nonexistent relative path is already handled
 * (and rejected, harmlessly, by the command itself) without a filesystem
 * probe here. (2026-09-18: closes the "symlink escape" known gap flagged
 * in the test plan -- was previously accepted as unfixed.) */
static int path_escapes_cwd_via_symlink(const char *arg) {
    char resolved[PATH_MAX];
    char cwd[PATH_MAX];
    /* Fail closed: if the CWD cannot be determined (deleted, unreadable) there
     * is no subtree to confine to, so the argument is refused. */
    if (!getcwd(cwd, sizeof(cwd))) return 1;
    if (!realpath(arg, resolved)) return 0; /* doesn't exist -- not this check's problem */
    size_t cwd_len = strlen(cwd);
    if (strncmp(resolved, cwd, cwd_len) != 0) return 1; /* escaped */
    if (resolved[cwd_len] != '\0' && resolved[cwd_len] != '/')
        return 1; /* e.g. cwd="/a/b", resolved="/a/bc" */
    return 0;
}

/* cat/ls: flags (leading '-') aren't paths; everything else is treated as a path candidate and
 * must stay within the CWD subtree. */
static int file_args_allowed(char *const argv[]) {
    for (int i = 1; argv[i]; i++) {
        if (argv[i][0] == '-') continue;
        if (!path_arg_is_safe(argv[i])) return 0;
        if (path_escapes_cwd_via_symlink(argv[i])) return 0;
    }
    return 1;
}

/* `date` with no args, or a `+FORMAT` string, is read-only. Every other form (notably -s/--set,
 * which changes the system clock) is rejected outright -- this allow-listed "diagnostic" command
 * has no business mutating host state. */
static int date_args_allowed(char *const argv[]) {
    for (int i = 1; argv[i]; i++)
        if (argv[i][0] != '+') return 0;
    return 1;
}

int exec_policy_allows_args(char *const argv[]) {
    if (!argv || !argv[0]) return 0;
    if (!exec_policy_allows(argv[0])) return 0;
    if (strcmp(argv[0], "cat") == 0 || strcmp(argv[0], "ls") == 0) return file_args_allowed(argv);
    if (strcmp(argv[0], "date") == 0) return date_args_allowed(argv);
    return 1;
}

extern char **environ;

size_t exec_build_child_env(char *out[], size_t cap) {
    static const char path_entry[] = "PATH=/usr/bin:/bin";
    size_t n                       = 0;
    if (cap < 2) {
        if (cap) out[0] = NULL;
        return 0;
    }
    out[n++] = (char *)path_entry; /* read-only: the child's environment is never written */
    for (char **e = environ; e && *e && n + 1 < cap; e++) {
        if (strncmp(*e, "TZ=", 3) == 0 || strncmp(*e, "LANG=", 5) == 0 ||
            strncmp(*e, "LC_", 3) == 0)
            out[n++] = *e;
    }
    out[n] = NULL;
    return n;
}

/* Defense-in-depth resource caps, independent of the parent's own
 * timeout/SIGKILL loop (which is cooperative and could be delayed by scheduler pressure): a hard
 * CPU-time kill via SIGXCPU, and a bounded address space. The allow-listed commands (echo, ls,
 * cat, pwd, uname, date, id) never legitimately need more than this. Best-effort -- if setrlimit
 * itself fails, still proceed to exec rather than silently hang the agent turn.
 *
 * RLIMIT_CPU is reliably enforced on both Linux and macOS (verified
 * via tests/test_cmd_exec_rlimits.c on both, including a real
 * macOS CI runner). RLIMIT_AS is NOT: on macOS/Darwin, the XNU
 * kernel does not enforce RLIMIT_AS the way Linux does -- a child's
 * address space can grow past this cap with no effect (confirmed
 * 2026-09-21 via the same test failing specifically, and only, on
 * a real macOS runner; see docs/ai/mistakes.md). Still set here
 * (harmless, and does bound things on Linux/most other POSIX
 * targets), but on macOS deployments the parent's timeout/SIGKILL
 * loop is the ONLY real backstop against a memory-hungry child --
 * a genuine, currently-unmitigated platform gap, not fixed here
 * (a real per-platform memory watchdog, e.g. polling task_info()
 * on Darwin, is a real architectural addition, not a small one). */
static void set_child_rlimits(int timeout_sec) {
    struct rlimit cpu_limit;
    cpu_limit.rlim_cur = (rlim_t)(timeout_sec > 0 ? timeout_sec + 2 : 30);
    cpu_limit.rlim_max = cpu_limit.rlim_cur;
    setrlimit(RLIMIT_CPU, &cpu_limit);

    struct rlimit as_limit;
    as_limit.rlim_cur = (rlim_t)256 * 1024 * 1024; /* 256 MiB */
    as_limit.rlim_max = as_limit.rlim_cur;
    setrlimit(RLIMIT_AS, &as_limit);
}

/* The forked child: stdout and stderr into the pipe, resource caps, exec of the trusted binary.
 * Never returns. It must not allocate or call getenv() (the environment is built before fork). */
static void run_child(char *const argv[], int timeout_sec, const int pipefd[2],
                      char *const child_env[]) {
    dup2(pipefd[1], STDOUT_FILENO);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[0]);
    close(pipefd[1]);
    set_child_rlimits(timeout_sec);

    char resolved[PATH_MAX];
    if (resolve_trusted_path(argv[0], resolved, sizeof(resolved))) {
        execve(resolved, argv, child_env);
    }
    /* Not found in a trusted directory, or exec itself failed --
     * never fall back to execvp()'s $PATH search here. */
    _exit(127);
}

typedef enum { CHUNK_NONE, CHUNK_AGAIN, CHUNK_FULL, CHUNK_EOF } ChunkResult;

/* One read from the pipe: more data (AGAIN), a full buffer, EOF, or nothing usable (an error or
 * would-block, NONE). */
static ChunkResult read_chunk(int fd, char *out_buf, size_t out_buf_size, size_t *total_read) {
    ssize_t r = read(fd, (out_buf ? out_buf + *total_read : NULL),
                     (out_buf_size > *total_read ? out_buf_size - *total_read - 1 : 0));
    if (r > 0) {
        *total_read += (size_t)r;
        return *total_read >= out_buf_size - 1 ? CHUNK_FULL : CHUNK_AGAIN;
    }
    return r == 0 ? CHUNK_EOF : CHUNK_NONE;
}

/* Stops a child whose output we no longer read and reaps it, so it cannot linger as a zombie. The
 * wait status is not reported: the caller's exit code for a truncated run is unchanged. */
static void stop_and_reap(pid_t pid) {
    int ignored = 0;
    kill(pid, SIGKILL);
    waitpid(pid, &ignored, 0);
}

/* Reads the child's output into out_buf until EOF, a full buffer, the child's exit or the timeout
 * (which kills it). Returns the bytes read; *status is the wait status, *timed_out is set on a
 * timeout. */
static size_t collect_output(pid_t pid, int fd, int timeout_sec, char *out_buf, size_t out_buf_size,
                             int *status, int *timed_out) {
    /* Set non-blocking read */
    int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);

    size_t total_read = 0;
    time_t start      = time(NULL);

    while (1) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(fd, &rfds);
        struct timeval tv;
        tv.tv_sec         = 0;
        tv.tv_usec        = 100000; /* 100ms polling */
        int rv            = select(fd + 1, &rfds, NULL, NULL, &tv);
        ChunkResult chunk = CHUNK_NONE;
        if (rv > 0 && FD_ISSET(fd, &rfds))
            chunk = read_chunk(fd, out_buf, out_buf_size, &total_read);
        if (chunk == CHUNK_AGAIN) continue;
        if (chunk == CHUNK_FULL) {
            stop_and_reap(pid);
            break;
        }
        if (chunk == CHUNK_EOF) {
            /* EOF: the pipe's write end closed (dup'd stdout+stderr),
             * which happens at/around child exit but is not itself
             * proof the child has been reaped yet -- do a blocking
             * waitpid here rather than leaving `status` at its default
             * 0 (which WIFEXITED/WEXITSTATUS decode as "exited
             * normally with code 0", silently misreporting any real
             * nonzero exit code as success; found via the TS-3.1
             * adversarial corpus, 2026-09-18 -- see mistakes.md). */
            waitpid(pid, status, 0);
            break;
        }
        if (waitpid(pid, status, WNOHANG) == pid) break;
        if (timeout_sec > 0 && (time(NULL) - start) >= timeout_sec) {
            /* timeout */
            kill(pid, SIGKILL);
            waitpid(pid, status, 0);
            *timed_out = 1;
            break;
        }
    }
    return total_read;
}

/* NUL-terminates the output and fills in the length and exit code. */
static void finish_result(ExecResult *res, char *out_buf, size_t out_buf_size, size_t total_read,
                          int status) {
    if (out_buf && out_buf_size > 0)
        out_buf[total_read < out_buf_size ? total_read : out_buf_size - 1] = '\0';
    res->stdout_len = total_read;
    if (!res->timed_out && WIFEXITED(status)) res->exit_code = WEXITSTATUS(status);
}

ExecResult execute_command(char *const argv[], int timeout_sec, char *out_buf,
                           size_t out_buf_size) {
    ExecResult res = {.exit_code = -1, .timed_out = 0, .stdout_len = 0};
    if (!argv || !argv[0]) return res;
    if (!exec_policy_allows_args(argv)) {
        res.exit_code = 127; /* policy denied */
        return res;
    }

    int pipefd[2];
    if (pipe(pipefd) != 0) {
        return res;
    }

    /* Built before fork(): the child must not allocate or call getenv(). */
    char *child_env[64];
    exec_build_child_env(child_env, sizeof(child_env) / sizeof(child_env[0]));

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return res;
    }
    if (pid == 0) run_child(argv, timeout_sec, pipefd, child_env);

    /* parent */
    close(pipefd[1]);
    int status = 0;
    size_t total_read =
        collect_output(pid, pipefd[0], timeout_sec, out_buf, out_buf_size, &status, &res.timed_out);

    close(pipefd[0]);
    finish_result(&res, out_buf, out_buf_size, total_read, status);
    return res;
}
