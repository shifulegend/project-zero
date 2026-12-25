#ifndef TN_PLATFORM_TN_PROCESS_H
#define TN_PLATFORM_TN_PROCESS_H

/*
 * Child processes with captured output behind one small interface (2026-12-24, Windows port
 * phase 2, issue #92).
 *
 * A child runs `exe` with the given argv and environment; its stdout AND stderr go into one
 * pipe the parent reads. POSIX (src/platform/posix/tn_process.c): pipe, fork, dup2, optional
 * setrlimit caps, execve in the child, then select/read/waitpid/kill in the parent: the exact
 * calls agent/cmd_exec.c made inline before. Windows (src/platform/win32/tn_process.c):
 * CreatePipe, CreateProcess with redirected handles, PeekNamedPipe/ReadFile, a job object for
 * the limits, WaitForSingleObject, TerminateProcess.
 *
 * Exit codes are the child's own exit code (0..255 on POSIX); -1 means it did not exit
 * normally (killed by a signal; on Windows never produced).
 */

#include <stddef.h>

#include "platform/tn_os.h"

#if TN_POSIX
#include <sys/types.h>
typedef struct {
    pid_t pid;
    int fd;    /* read end of the output pipe */
    int group; /* the child leads its own process group: tn_proc_kill_wait ends the whole group */
} tn_proc_t;
#else
typedef struct {
    void *process; /* process HANDLE; NULL when the spawn already failed */
    void *job;     /* job object HANDLE holding the limits; may be NULL */
    void *pipe;    /* read end of the output pipe */
    int failed;    /* the child could not be started: it reads as exited with code 127 */
} tn_proc_t;
#endif

/** What to run. Zero or NULL fields mean "no limit" / "inherit nothing extra". */
typedef struct {
    const char *exe;   /* path to run; NULL = start nothing, the child exits 127 */
    char *const *argv; /* NULL-terminated, argv[0] included */
    char *const *envp; /* NULL-terminated "NAME=value" strings: the child's whole env */
    int cpu_limit_s;   /* CPU-time cap in seconds (RLIMIT_CPU / job object); 0 = none */
    unsigned long long as_limit_bytes; /* address-space cap (RLIMIT_AS / job memory); 0 = none */
    int own_group; /* POSIX: run in a new process group, so a kill also reaches what the child
                    * started (the catalogue's `pz pull` runs curl); 0 = the parent's group */
} tn_proc_spec_t;

/** Result of tn_proc_read when nothing usable arrived (nothing yet, or a transient error). */
#define TN_PROC_NODATA (-1)

/** Starts the child. Returns 0 on success; `*p` is valid only then. */
int tn_proc_spawn(tn_proc_t *p, const tn_proc_spec_t *spec);

/**
 * Waits up to `wait_ms` for output, then reads at most `cap` bytes into `buf` without blocking
 * further. Returns bytes read (> 0), 0 at end of output (every write end closed or `cap` is 0),
 * or TN_PROC_NODATA when nothing was readable in time.
 */
long tn_proc_read(tn_proc_t *p, void *buf, size_t cap, int wait_ms);

/** Non-blocking wait: 1 and `*code` set when the child has exited, else 0. */
int tn_proc_try_wait(tn_proc_t *p, int *code);
/** Blocks until the child exits; sets `*code`. On a wait error `*code` is left untouched. */
void tn_proc_wait(tn_proc_t *p, int *code);
/** Kills the child, then reaps it (`*code` as tn_proc_wait; NULL = ignore the status). */
void tn_proc_kill_wait(tn_proc_t *p, int *code);

/** The process environment as a NULL-terminated "NAME=value" array (environ / _environ). */
char **tn_environ(void);

/** Releases the output pipe. Call once, after the child has been waited for. */
void tn_proc_close(tn_proc_t *p);

/**
 * Runs `argv` (resolved on the PATH) detached: no output captured, not waited for. Used to open
 * the desktop's browser. Returns 0 if it started.
 */
int tn_proc_start_detached(char *const argv[]);

/**
 * Replaces this process with `argv`: tries `exe` first when it is not NULL, then argv[0] looked
 * up on the PATH. POSIX: execv then execvp, returns only on failure. Windows has no exec: it
 * runs the child, waits, and exits with its code, so it returns only if no child could be
 * started.
 */
void tn_proc_replace_self(const char *exe, char *const argv[]);

#endif /* TN_PLATFORM_TN_PROCESS_H */
