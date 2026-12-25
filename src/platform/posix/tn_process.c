#include "platform/tn_process.h"

#if TN_POSIX

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/select.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

/* The forked child: stdout and stderr into the pipe, resource caps, exec. Never returns. It
 * must not allocate (the environment is built by the caller before the fork). */
static void run_child(const tn_proc_spec_t *spec, const int pipefd[2]) {
    if (spec->own_group) setpgid(0, 0);
    dup2(pipefd[1], STDOUT_FILENO);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[0]);
    close(pipefd[1]);
    if (spec->cpu_limit_s > 0) {
        struct rlimit cpu_limit;
        cpu_limit.rlim_cur = (rlim_t)spec->cpu_limit_s;
        cpu_limit.rlim_max = cpu_limit.rlim_cur;
        setrlimit(RLIMIT_CPU, &cpu_limit);
    }
    if (spec->as_limit_bytes > 0) {
        struct rlimit as_limit;
        as_limit.rlim_cur = (rlim_t)spec->as_limit_bytes;
        as_limit.rlim_max = as_limit.rlim_cur;
        setrlimit(RLIMIT_AS, &as_limit);
    }
    if (spec->exe) execve(spec->exe, spec->argv, spec->envp);
    _exit(127);
}

int tn_proc_spawn(tn_proc_t *p, const tn_proc_spec_t *spec) {
    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) run_child(spec, pipefd);
    close(pipefd[1]);
    if (spec->own_group) setpgid(pid, pid); /* also here: the child may not have run yet */
    p->pid   = pid;
    p->fd    = pipefd[0];
    p->group = spec->own_group;
    return 0;
}

long tn_proc_read(tn_proc_t *p, void *buf, size_t cap, int wait_ms) {
    int flags = fcntl(p->fd, F_GETFL, 0);
    fcntl(p->fd, F_SETFL, flags | O_NONBLOCK);
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(p->fd, &rfds);
    struct timeval tv;
    tv.tv_sec  = wait_ms / 1000;
    tv.tv_usec = (wait_ms % 1000) * 1000;
    int rv     = select(p->fd + 1, &rfds, NULL, NULL, &tv);
    if (!(rv > 0 && FD_ISSET(p->fd, &rfds))) return TN_PROC_NODATA;
    ssize_t r = read(p->fd, buf, cap);
    if (r > 0) return (long)r;
    return r == 0 ? 0 : TN_PROC_NODATA;
}

static int decode(int status) {
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

int tn_proc_try_wait(tn_proc_t *p, int *code) {
    int status = 0;
    if (waitpid(p->pid, &status, WNOHANG) != p->pid) return 0;
    *code = decode(status);
    return 1;
}

void tn_proc_wait(tn_proc_t *p, int *code) {
    int status = 0;
    if (waitpid(p->pid, &status, 0) == p->pid && code) *code = decode(status);
}

void tn_proc_kill_wait(tn_proc_t *p, int *code) {
    kill(p->group ? -p->pid : p->pid, SIGKILL);
    tn_proc_wait(p, code);
}

void tn_proc_close(tn_proc_t *p) {
    close(p->fd);
}

extern char **environ;

char **tn_environ(void) {
    return environ;
}

int tn_proc_start_detached(char *const argv[]) {
    pid_t pid;
    return posix_spawnp(&pid, argv[0], NULL, NULL, argv, environ);
}

void tn_proc_replace_self(const char *exe, char *const argv[]) {
    if (exe) execv(exe, argv);
    execvp(argv[0], argv);
}

#else  /* a translation unit may not be empty (-Wpedantic) */
typedef int tn_posix_process_unused;
#endif /* TN_POSIX */
