#include "platform/tn_process.h"

#if TN_WIN32

#include <stdlib.h>
#include <string.h>
#include <windows.h>

#define EXIT_NOT_STARTED 127 /* what a child that could not be started reads as */
#define POLL_STEP_MS 5       /* pipe polling granularity of tn_proc_read */

/* ── command line and environment block ──────────────────────────────────────────────── */

/* An argument is quoted when empty or holding a blank or a quote. */
static int needs_quotes(const char *arg) {
    return !*arg || strpbrk(arg, " \t\n\v\"") != NULL;
}

/* Appends `arg` in quotes by the CommandLineToArgvW rules: backslashes are literal except
 * before a quote (and before the closing one), where each is doubled. Room: 2 * strlen + 2. */
static char *append_quoted(char *out, const char *arg) {
    size_t slashes = 0;
    *out++         = '"';
    for (; *arg; arg++) {
        if (*arg == '\\') {
            slashes++;
            *out++ = '\\';
            continue;
        }
        if (*arg == '"') {
            for (size_t i = 0; i < slashes; i++) *out++ = '\\';
            *out++ = '\\';
        }
        slashes = 0;
        *out++  = *arg;
    }
    for (size_t i = 0; i < slashes; i++) *out++ = '\\';
    *out++ = '"';
    return out;
}

/* Appends `arg` to `out` (room: 2 * strlen + 2); returns the new end. */
static char *append_arg(char *out, const char *arg) {
    if (needs_quotes(arg)) return append_quoted(out, arg);
    size_t n = strlen(arg);
    memcpy(out, arg, n);
    return out + n;
}

/* A malloc'd command line for argv; NULL when out of memory. */
static char *build_cmdline(char *const argv[]) {
    size_t cap = 1;
    for (size_t i = 0; argv[i]; i++) cap += 2 * strlen(argv[i]) + 4;
    char *line = (char *)malloc(cap);
    if (!line) return NULL;
    char *out = line;
    for (size_t i = 0; argv[i]; i++) {
        if (i) *out++ = ' ';
        out = append_arg(out, argv[i]);
    }
    *out = '\0';
    return line;
}

/* The double-NUL-terminated block CreateProcess takes; NULL for "inherit" or out of memory. */
static char *build_env_block(char *const envp[]) {
    if (!envp) return NULL;
    size_t cap = 2;
    for (size_t i = 0; envp[i]; i++) cap += strlen(envp[i]) + 1;
    char *block = (char *)calloc(cap, 1);
    if (!block) return NULL;
    char *out = block;
    for (size_t i = 0; envp[i]; i++) {
        size_t n = strlen(envp[i]) + 1;
        memcpy(out, envp[i], n);
        out += n;
    }
    return block;
}

/* ── limits ──────────────────────────────────────────────────────────────────────────── */

/* A job object holding the CPU-time and memory caps (and killing the child with the job);
 * NULL when no cap is asked for or the job could not be made. */
static HANDLE make_job(const tn_proc_spec_t *spec) {
    if (spec->cpu_limit_s <= 0 && spec->as_limit_bytes == 0) return NULL;
    HANDLE job = CreateJobObjectA(NULL, NULL);
    if (!job) return NULL;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
    memset(&li, 0, sizeof li);
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (spec->cpu_limit_s > 0) {
        li.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_TIME;
        li.BasicLimitInformation.PerProcessUserTimeLimit.QuadPart =
            (LONGLONG)spec->cpu_limit_s * 10000000LL; /* 100 ns units */
    }
    if (spec->as_limit_bytes > 0) {
        li.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        li.ProcessMemoryLimit = (SIZE_T)spec->as_limit_bytes;
    }
    SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li);
    return job;
}

/* ── spawn ───────────────────────────────────────────────────────────────────────────── */

/* The read end stays ours (not inherited); the write end is given to the child as its stdout
 * and stderr. Returns 0 on success. */
static int make_pipe(HANDLE *read_end, HANDLE *write_end) {
    SECURITY_ATTRIBUTES sa;
    sa.nLength              = sizeof sa;
    sa.lpSecurityDescriptor = NULL;
    sa.bInheritHandle       = TRUE;
    if (!CreatePipe(read_end, write_end, &sa, 0)) return -1;
    SetHandleInformation(*read_end, HANDLE_FLAG_INHERIT, 0);
    return 0;
}

/* stdin of the child is NUL: an inherited console handle may not be inheritable. */
static HANDLE open_nul(void) {
    SECURITY_ATTRIBUTES sa;
    sa.nLength              = sizeof sa;
    sa.lpSecurityDescriptor = NULL;
    sa.bInheritHandle       = TRUE;
    return CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING,
                       FILE_ATTRIBUTE_NORMAL, NULL);
}

/* CreateProcess for `spec` with stdout/stderr on `out_w`; the child starts suspended so it can
 * join the job first. Returns 1 on success. */
static int create_child(const tn_proc_spec_t *spec, HANDLE out_w, PROCESS_INFORMATION *pi) {
    char *cmd = build_cmdline(spec->argv);
    char *env = build_env_block(spec->envp);
    HANDLE in = open_nul();
    STARTUPINFOA si;
    memset(&si, 0, sizeof si);
    si.cb         = sizeof si;
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdInput  = in;
    si.hStdOutput = out_w;
    si.hStdError  = out_w;
    int ok        = cmd && in != INVALID_HANDLE_VALUE &&
             CreateProcessA(spec->exe, cmd, NULL, NULL, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW,
                            env, NULL, &si, pi);
    if (in != INVALID_HANDLE_VALUE) CloseHandle(in);
    free(cmd);
    free(env);
    return ok;
}

int tn_proc_spawn(tn_proc_t *p, const tn_proc_spec_t *spec) {
    memset(p, 0, sizeof *p);
    if (!spec->exe) { /* nothing to run: a child that exited 127 without output */
        p->failed = 1;
        return 0;
    }
    HANDLE rd, wr;
    if (make_pipe(&rd, &wr) != 0) return -1;
    PROCESS_INFORMATION pi;
    if (!create_child(spec, wr, &pi)) {
        CloseHandle(rd);
        CloseHandle(wr);
        return -1;
    }
    CloseHandle(wr); /* the child holds the only write end: EOF when it exits */
    p->job = make_job(spec);
    if (p->job) AssignProcessToJobObject(p->job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    p->process = pi.hProcess;
    p->pipe    = rd;
    return 0;
}

/* ── reading and waiting ─────────────────────────────────────────────────────────────── */

long tn_proc_read(tn_proc_t *p, void *buf, size_t cap, int wait_ms) {
    if (p->failed || cap == 0) return 0;
    for (int waited = 0;; waited += POLL_STEP_MS) {
        DWORD avail = 0;
        if (!PeekNamedPipe((HANDLE)p->pipe, NULL, 0, NULL, &avail, NULL)) return 0; /* closed */
        if (avail > 0) {
            DWORD got = 0, want = avail < cap ? avail : (DWORD)cap;
            if (!ReadFile((HANDLE)p->pipe, buf, want, &got, NULL)) return 0;
            return (long)got;
        }
        if (waited >= wait_ms) return TN_PROC_NODATA;
        Sleep(POLL_STEP_MS);
    }
}

static int exit_code_of(HANDLE process) {
    DWORD code = 0;
    return GetExitCodeProcess(process, &code) ? (int)code : -1;
}

int tn_proc_try_wait(tn_proc_t *p, int *code) {
    if (p->failed) {
        *code = EXIT_NOT_STARTED;
        return 1;
    }
    if (WaitForSingleObject((HANDLE)p->process, 0) != WAIT_OBJECT_0) return 0;
    *code = exit_code_of((HANDLE)p->process);
    return 1;
}

void tn_proc_wait(tn_proc_t *p, int *code) {
    if (p->failed) {
        if (code) *code = EXIT_NOT_STARTED;
        return;
    }
    if (WaitForSingleObject((HANDLE)p->process, INFINITE) == WAIT_OBJECT_0 && code)
        *code = exit_code_of((HANDLE)p->process);
}

void tn_proc_kill_wait(tn_proc_t *p, int *code) {
    if (!p->failed) TerminateProcess((HANDLE)p->process, 1);
    tn_proc_wait(p, code);
}

void tn_proc_close(tn_proc_t *p) {
    if (p->pipe) CloseHandle((HANDLE)p->pipe);
    if (p->process) CloseHandle((HANDLE)p->process);
    if (p->job) CloseHandle((HANDLE)p->job);
    memset(p, 0, sizeof *p);
}

/* ── detached start and replace ──────────────────────────────────────────────────────── */

/* Starts argv (searched on the PATH, stdio inherited); returns the process handle or NULL. */
static HANDLE start_inherit(const char *exe, char *const argv[], DWORD flags) {
    char *cmd = build_cmdline(argv);
    if (!cmd) return NULL;
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof si);
    si.cb   = sizeof si;
    BOOL ok = CreateProcessA(exe, cmd, NULL, NULL, TRUE, flags, NULL, NULL, &si, &pi);
    free(cmd);
    if (!ok) return NULL;
    CloseHandle(pi.hThread);
    return pi.hProcess;
}

char **tn_environ(void) {
    return _environ;
}

int tn_proc_start_detached(char *const argv[]) {
    HANDLE h = start_inherit(NULL, argv, CREATE_NO_WINDOW);
    if (!h) return -1;
    CloseHandle(h);
    return 0;
}

void tn_proc_replace_self(const char *exe, char *const argv[]) {
    HANDLE h = start_inherit(exe, argv, 0);
    if (!h && exe) h = start_inherit(NULL, argv, 0);
    if (!h) return;
    WaitForSingleObject(h, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(h, &code);
    ExitProcess(code);
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_win32_process_unused;
#endif /* TN_WIN32 */
