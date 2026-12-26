#include "agent/cmd_exec.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "platform/tn_fs.h"
#include "platform/tn_process.h"

/* Very small allow-list to prevent destructive commands. Extend as needed. */
static const char *allowlist[] = {"echo", "ls", "cat", "pwd", "uname", "date", "id", NULL};

#ifndef _WIN32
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
        if (tn_fs_executable(out)) return 1;
    }
    return 0;
}

#endif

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
    char resolved[TN_PATH_MAX];
    char cwd[TN_PATH_MAX];
    /* Fail closed: if the CWD cannot be determined (deleted, unreadable) there
     * is no subtree to confine to, so the argument is refused. */
    if (tn_fs_getcwd(cwd, sizeof(cwd)) != 0) return 1;
    if (tn_fs_realpath(arg, resolved, sizeof(resolved)) != 0)
        return 0; /* doesn't exist -- not this check's problem */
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

size_t exec_build_child_env(char *out[], size_t cap) {
    static const char path_entry[] = "PATH=/usr/bin:/bin";
    size_t n                       = 0;
    if (cap < 2) {
        if (cap) out[0] = NULL;
        return 0;
    }
    out[n++] = (char *)path_entry; /* read-only: the child's environment is never written */
    for (char **e = tn_environ(); e && *e && n + 1 < cap; e++) {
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
 * itself fails, still proceed to exec rather than silently hang the agent turn. They are applied
 * by tn_proc_spawn (src/platform/posix/tn_process.c: setrlimit in the child before exec).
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
#define CHILD_AS_LIMIT_BYTES ((unsigned long long)256 * 1024 * 1024) /* 256 MiB */

#define POLL_MS 100 /* wait for output at most this long per loop */

#ifndef _WIN32
typedef enum { CHUNK_NONE, CHUNK_AGAIN, CHUNK_FULL, CHUNK_EOF } ChunkResult;

/* One read from the pipe: more data (AGAIN), a full buffer, EOF, or nothing usable (an error or
 * would-block, NONE). */
static ChunkResult read_chunk(tn_proc_t *p, char *out_buf, size_t out_buf_size,
                              size_t *total_read) {
    long r =
        tn_proc_read(p, (out_buf ? out_buf + *total_read : NULL),
                     (out_buf_size > *total_read ? out_buf_size - *total_read - 1 : 0), POLL_MS);
    if (r > 0) {
        *total_read += (size_t)r;
        return *total_read >= out_buf_size - 1 ? CHUNK_FULL : CHUNK_AGAIN;
    }
    return r == 0 ? CHUNK_EOF : CHUNK_NONE;
}

/* Stops a child whose output we no longer read and reaps it, so it cannot linger as a zombie. The
 * exit code is not reported: the caller's exit code for a truncated run is unchanged. */
static void stop_and_reap(tn_proc_t *p) {
    tn_proc_kill_wait(p, NULL);
}

/* Reads the child's output into out_buf until EOF, a full buffer, the child's exit or the timeout
 * (which kills it). Returns the bytes read; *code is the child's exit code, *timed_out is set on
 * a timeout. */
static size_t collect_output(tn_proc_t *p, int timeout_sec, char *out_buf, size_t out_buf_size,
                             int *code, int *timed_out) {
    size_t total_read = 0;
    time_t start      = time(NULL);

    while (1) {
        ChunkResult chunk = read_chunk(p, out_buf, out_buf_size, &total_read);
        if (chunk == CHUNK_AGAIN) continue;
        if (chunk == CHUNK_FULL) {
            stop_and_reap(p);
            break;
        }
        if (chunk == CHUNK_EOF) {
            /* EOF: the pipe's write end closed (dup'd stdout+stderr),
             * which happens at/around child exit but is not itself
             * proof the child has been reaped yet -- do a blocking
             * wait here rather than leaving the code at its default
             * 0 (which reads as "exited normally with code 0",
             * silently misreporting any real nonzero exit code as
             * success; found via the TS-3.1 adversarial corpus,
             * 2026-09-18 -- see mistakes.md). */
            tn_proc_wait(p, code);
            break;
        }
        if (tn_proc_try_wait(p, code)) break;
        if (timeout_sec > 0 && (time(NULL) - start) >= timeout_sec) {
            /* timeout */
            tn_proc_kill_wait(p, code);
            *timed_out = 1;
            break;
        }
    }
    return total_read;
}

/* NUL-terminates the output and fills in the length and exit code. */
static void finish_result(ExecResult *res, char *out_buf, size_t out_buf_size, size_t total_read,
                          int code) {
    if (out_buf && out_buf_size > 0)
        out_buf[total_read < out_buf_size ? total_read : out_buf_size - 1] = '\0';
    res->stdout_len = total_read;
    if (!res->timed_out && code >= 0) res->exit_code = code;
}

#endif

#ifdef _WIN32
ExecResult execute_command(char *const argv[], int timeout_sec, char *out_buf,
                           size_t out_buf_size) {
    (void)argv;
    (void)timeout_sec;
    ExecResult res = {.exit_code = 127, .timed_out = 0, .stdout_len = 0};
    if (out_buf && out_buf_size > 0) {
        snprintf(out_buf, out_buf_size, "Agent commands are not supported on Windows.\n");
        res.stdout_len = strlen(out_buf);
    }
    return res;
}
#else
ExecResult execute_command(char *const argv[], int timeout_sec, char *out_buf,
                           size_t out_buf_size) {
    ExecResult res = {.exit_code = -1, .timed_out = 0, .stdout_len = 0};
    if (!argv || !argv[0]) return res;
    if (!exec_policy_allows_args(argv)) {
        res.exit_code = 127; /* policy denied */
        return res;
    }

    /* Built before the spawn: the child must not allocate or call getenv(). */
    char *child_env[64];
    exec_build_child_env(child_env, sizeof(child_env) / sizeof(child_env[0]));

    /* No trusted directory has it: the spawn then starts nothing and the child reads as 127;
     * never fall back to a $PATH search. */
    char resolved[TN_PATH_MAX];
    tn_proc_spec_t spec = {
        resolve_trusted_path(argv[0], resolved, sizeof(resolved)) ? resolved : NULL, argv,
        child_env, timeout_sec > 0 ? timeout_sec + 2 : 30, CHILD_AS_LIMIT_BYTES, 0};
    tn_proc_t proc;
    if (tn_proc_spawn(&proc, &spec) != 0) return res;

    int code = 0; /* what an exit-less wait leaves: a truncated run reports 0 */
    size_t total_read =
        collect_output(&proc, timeout_sec, out_buf, out_buf_size, &code, &res.timed_out);
    tn_proc_close(&proc);
    finish_result(&res, out_buf, out_buf_size, total_read, code);
    return res;
}
#endif
