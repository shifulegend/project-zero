/*
 * api/catalog_jobs.c — see api/catalog_jobs.h.
 */
#include "api/catalog_jobs.h"
#include "api/catalog_jobs_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform/tn_fs.h"
#include "platform/tn_process.h"
#include "platform/tn_sys.h"
#include "platform/tn_thread.h"

long long cj_now_ms(void) {
    return tn_monotonic_ns() / 1000000;
}

static int nonempty(const char *s) {
    return s && *s;
}

const char *catalog_job_phase_name(CjPhase p) {
    static const char *const names[] = {"resolving", "downloading", "verifying", "ready",
                                        "failed",    "cancelled",   "queued"};
    return (unsigned)p < sizeof(names) / sizeof(names[0]) ? names[p] : "failed";
}

/* ── One job ─────────────────────────────────────────────────────────────── */

static void append_out(Job *j, const char *buf, size_t n) {
    if (n >= sizeof(j->out) - 1) {
        buf += n - (sizeof(j->out) - 1);
        n          = sizeof(j->out) - 1;
        j->out_len = 0;
    } else if (j->out_len + n > sizeof(j->out) - 1) {
        size_t keep = sizeof(j->out) - 1 - n;
        memmove(j->out, j->out + j->out_len - keep, keep);
        j->out_len = keep;
    }
    memcpy(j->out + j->out_len, buf, n);
    j->out_len += n;
    j->out[j->out_len] = '\0';
}

/* Reads what the child has written so far, without waiting. */
static void drain(Job *j) {
    char buf[512];
    for (int i = 0; i < 16; i++) {
        long r = tn_proc_read(&j->proc, buf, sizeof(buf), 0);
        if (r <= 0) return;
        append_out(j, buf, (size_t)r);
    }
}

/* Size of the biggest *.part file in `dir` (0 when none). */
static long long biggest_part(const char *dir) {
    tn_fs_stat_t st;
    long long best = 0;
    tn_dir_t *d    = tn_dir_open(dir);
    const char *name;
    while (d && (name = tn_dir_next(d)) != NULL) {
        size_t n = strlen(name);
        char path[DIR_MAX + 256];
        if (n < 6 || n > 200 || strcmp(name + n - 5, ".part") != 0) continue;
        snprintf(path, sizeof(path), "%s/%s", dir, name);
        if (tn_fs_stat(path, &st) == 0 && st.size > best) best = st.size;
    }
    if (d) tn_dir_close(d);
    return best;
}

/* Size of the partial download: the exact file when known, else the biggest *.part file of the
 * repository's folder (a custom reference does not say which file it will select). */
static long long part_size(const Job *j) {
    tn_fs_stat_t st;
    if (j->part[0]) return tn_fs_stat(j->part, &st) == 0 ? st.size : 0;
    return biggest_part(j->dir);
}

/* The path the child reported ("Done: <path>" or "...verified: <path>"), "" when it did not. */
void cj_reported_path(const Job *j, char *buf, size_t n) {
    static const char *const marks[] = {"Done: ", "verified: "};
    buf[0]                           = '\0';
    for (size_t i = 0; i < 2; i++) {
        const char *p = strstr(j->out, marks[i]);
        if (!p) continue;
        p += strlen(marks[i]);
        size_t len = strcspn(p, "\r\n");
        if (len >= n) len = n - 1;
        memcpy(buf, p, len);
        buf[len] = '\0';
        return;
    }
}

static void finish(Job *j, int code) {
    j->running     = 0;
    j->finished_ms = cj_now_ms();
    tn_proc_close(&j->proc);
    if (code == 0) {
        j->phase = CJ_READY;
        if (j->spec.total_bytes > 0) j->bytes_done = j->spec.total_bytes;
        return;
    }
    j->phase = CJ_FAILED;
    catalog_job_explain(j->out, &j->err_code, &j->err_text);
    if (code == 127) {
        j->err_code = "start";
        j->err_text = "The download could not be started (this program could not run itself).";
    }
}

static void running_phase(Job *j) {
    j->bytes_done = part_size(j);
    long long tot = j->spec.total_bytes;
    if (tot > 0 && j->bytes_done >= tot)
        j->phase = CJ_VERIFYING;
    else
        j->phase = j->bytes_done > 0 ? CJ_DOWNLOADING : CJ_RESOLVING;
}

/* Brings a running job up to date: output drained, child reaped when it is done. */
static void refresh(Job *j) {
    int code = -1;
    if (!j->used || !j->running) return;
    drain(j);
    if (tn_proc_try_wait(&j->proc, &code)) {
        drain(j);
        finish(j, code);
    } else {
        running_phase(j);
    }
}

void cj_expire(CatalogJobs *c) {
    long long now = cj_now_ms();
    for (int i = 0; i < CJ_MAX; i++) {
        Job *j = &c->jobs[i];
        int finished = j->used && !j->running && !j->queued;
        if (finished && now - j->finished_ms > (long long)CJ_EXPIRE_S * 1000)
            j->used = 0;
    }
}

Job *cj_find(CatalogJobs *c, const char *id) {
    for (int i = 0; i < CJ_MAX; i++)
        if (c->jobs[i].used && strcmp(c->jobs[i].id, id) == 0) return &c->jobs[i];
    return NULL;
}

/* A free slot, else the finished job that ended first. Never a running one. */
static Job *take_slot(CatalogJobs *c) {
    Job *best = NULL;
    for (int i = 0; i < CJ_MAX; i++) {
        Job *j = &c->jobs[i];
        if (!j->used) return j;
        if (!j->running && !j->queued && (!best || j->finished_ms < best->finished_ms)) best = j;
    }
    return best;
}

/* ── The table ───────────────────────────────────────────────────────────── */

CatalogJobs *catalog_jobs_new(void) {
    CatalogJobs *c = (CatalogJobs *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    tn_mutex_init(&c->lock);
    c->queue_size = CJ_QUEUE_DEFAULT;
    return c;
}

void catalog_jobs_set_queue_size(CatalogJobs *c, int n) {
    if (!c) return;
    tn_mutex_lock(&c->lock);
    c->queue_size = n < 0 ? 0 : (n > CJ_QUEUE_MAX ? CJ_QUEUE_MAX : n);
    tn_mutex_unlock(&c->lock);
}

void catalog_jobs_stop(CatalogJobs *c) {
    if (!c) return;
    tn_mutex_lock(&c->lock);
    for (int i = 0; i < CJ_MAX; i++) {
        Job *j = &c->jobs[i];
        if (j->used && j->queued) {
            j->queued      = 0;
            j->phase       = CJ_CANCELLED;
            j->finished_ms = cj_now_ms();
        }
        if (!j->used || !j->running) continue;
        tn_proc_kill_wait(&j->proc, NULL);
        tn_proc_close(&j->proc);
        j->running     = 0;
        j->phase       = CJ_CANCELLED;
        j->finished_ms = cj_now_ms();
    }
    tn_mutex_unlock(&c->lock);
}

void catalog_jobs_free(CatalogJobs *c) {
    if (!c) return;
    catalog_jobs_stop(c);
    tn_mutex_destroy(&c->lock);
    free(c);
}

static Job *running_job(CatalogJobs *c) {
    for (int i = 0; i < CJ_MAX; i++) {
        refresh(&c->jobs[i]);
        if (c->jobs[i].used && c->jobs[i].running) return &c->jobs[i];
    }
    return NULL;
}

/* Fills the folder and the .part path of a new job; 0, or -1 when they do not fit. */
static int set_paths(Job *j, const char *models_dir) {
    const char *repo  = j->spec.repo[0] ? j->spec.repo : j->spec.ref;
    const char *colon = strchr(repo, ':');
    int rn            = colon ? (int)(colon - repo) : (int)strlen(repo);
    int n             = snprintf(j->dir, sizeof(j->dir), "%s/%.*s", models_dir, rn, repo);
    if (n < 0 || n >= (int)sizeof(j->dir)) return -1;
    j->part[0] = '\0';
    if (!j->spec.file[0]) return 0;
    n = snprintf(j->part, sizeof(j->part), "%s/%s.part", j->dir, j->spec.file);
    return n < 0 || n >= (int)sizeof(j->part) ? -1 : 0;
}

static int spawn_job(Job *j, const char *exe) {
    char *argv[4] = {(char *)exe, (char *)"pull", j->spec.ref, NULL};
    tn_proc_spec_t ps;
    memset(&ps, 0, sizeof(ps));
    ps.exe       = exe;
    ps.argv      = argv;
    ps.envp      = tn_environ();
    ps.own_group = 1; /* a cancel must reach the curl that `pz pull` runs */
    return tn_proc_spawn(&j->proc, &ps);
}

/* Starts the child of a job that is set up (new, or leaving the queue). */
static void launch(CatalogJobs *c, Job *j) {
    j->queued     = 0;
    j->started_ms = cj_now_ms();
    if (spawn_job(j, c->exe) != 0) {
        j->phase       = CJ_FAILED;
        j->finished_ms = cj_now_ms();
        j->err_code    = "start";
        j->err_text    = "The download could not be started (this program could not run itself).";
        return;
    }
    j->running = 1;
    j->phase   = CJ_RESOLVING;
    running_phase(j);
}

static Job *first_queued(CatalogJobs *c) {
    Job *best = NULL;
    for (int i = 0; i < CJ_MAX; i++) {
        Job *j = &c->jobs[i];
        if (j->used && j->queued && (!best || j->order < best->order)) best = j;
    }
    return best;
}

/* With nothing running, the job that has waited longest starts. Returns the running job. */
Job *cj_advance(CatalogJobs *c) {
    Job *run = running_job(c);
    Job *next;
    while (!run && (next = first_queued(c)) != NULL) {
        launch(c, next);
        if (next->running) run = next;
    }
    return run;
}

int cj_queue_place(CatalogJobs *c, const Job *j) {
    int place = 1;
    for (int i = 0; i < CJ_MAX; i++) {
        const Job *o = &c->jobs[i];
        int waiting = o->used && o->queued;
        if (o != j && waiting && o->order < j->order) place++;
    }
    return place;
}

static int queued_count(CatalogJobs *c) {
    int n = 0;
    for (int i = 0; i < CJ_MAX; i++) n += c->jobs[i].used && c->jobs[i].queued;
    return n;
}

/* The running or queued job for the same reference, or NULL. */
static Job *same_ref(CatalogJobs *c, const char *ref) {
    for (int i = 0; i < CJ_MAX; i++) {
        Job *j = &c->jobs[i];
        if (j->used && (j->running || j->queued) && strcmp(j->spec.ref, ref) == 0) return j;
    }
    return NULL;
}

/* A new entry for spec, set up but not started: NULL when the table or the paths do not allow
 * it. */
static Job *new_job(CatalogJobs *c, const CatalogJobSpec *spec, const char *models_dir) {
    Job *j = take_slot(c);
    if (!j) return NULL;
    memset(j, 0, sizeof(*j));
    j->spec = *spec;
    if (set_paths(j, models_dir) != 0) return NULL;
    j->used  = 1;
    j->order = ++c->seq;
    snprintf(j->id, sizeof(j->id), "j%lx-%lx", (unsigned long)(cj_now_ms() & 0xffffff), j->order);
    return j;
}

/* A new job: queued behind the running one, or launched now. */
static int admit_new(CatalogJobs *c, Job *run, const CatalogJobSpec *spec, const char *models_dir,
                     char id[CJ_ID_MAX], int *position) {
    Job *j = new_job(c, spec, models_dir);
    if (!j) return -1;
    snprintf(id, CJ_ID_MAX, "%s", j->id);
    if (run) {
        j->queued = 1;
        j->phase  = CJ_QUEUED;
        if (position) *position = cj_queue_place(c, j);
        return CJ_START_QUEUED;
    }
    launch(c, j);
    if (j->phase == CJ_FAILED) {
        j->used = 0;
        return -1;
    }
    if (position) *position = 0;
    return CJ_START_OK;
}

static int start_locked(CatalogJobs *c, const char *models_dir, const CatalogJobSpec *spec,
                        char id[CJ_ID_MAX], int *position) {
    Job *run = cj_advance(c);
    Job *dup = same_ref(c, spec->ref);
    if (dup) {
        snprintf(id, CJ_ID_MAX, "%s", dup->id);
        if (position) *position = dup->queued ? cj_queue_place(c, dup) : 0;
        return CJ_START_JOINED;
    }
    if (run && queued_count(c) >= c->queue_size) {
        snprintf(id, CJ_ID_MAX, "%s", run->id);
        return CJ_START_FULL;
    }
    return admit_new(c, run, spec, models_dir, id, position);
}

int catalog_jobs_start(CatalogJobs *c, const char *exe, const char *models_dir,
                       const CatalogJobSpec *spec, char id[CJ_ID_MAX], int *position) {
    if (!c || !spec) return -1;
    if (!nonempty(exe) || !nonempty(models_dir)) return -1;
    tn_mutex_lock(&c->lock);
    cj_expire(c);
    c->exe = exe;
    snprintf(c->models_dir, sizeof(c->models_dir), "%s", models_dir);
    int rc = start_locked(c, models_dir, spec, id, position);
    tn_mutex_unlock(&c->lock);
    return rc;
}

static long long remaining(const Job *j) {
    long long left = j->spec.total_bytes - (j->running ? j->bytes_done : 0);
    return left > 0 ? left : 0;
}

long long catalog_jobs_pending_bytes(CatalogJobs *c) {
    long long sum = 0;
    if (!c) return 0;
    tn_mutex_lock(&c->lock);
    cj_advance(c);
    for (int i = 0; i < CJ_MAX; i++)
        if (c->jobs[i].used && (c->jobs[i].running || c->jobs[i].queued))
            sum += remaining(&c->jobs[i]);
    tn_mutex_unlock(&c->lock);
    return sum;
}

/* Time left of a running job from its speed so far, in whole seconds; -1 when not known. */
static int eta_s(const Job *j) {
    long long el = cj_now_ms() - j->started_ms;
    if (!j->running || el <= 0) return -1;
    if (j->spec.total_bytes <= 0 || j->bytes_done <= 0) return -1;
    double rate = (double)j->bytes_done / ((double)el / 1000.0);
    double left = (double)(j->spec.total_bytes - j->bytes_done) / rate;
    return left < 1 ? 1 : (left > 86400 ? 86400 : (int)(left + 0.5));
}

int catalog_jobs_retry_after_s(CatalogJobs *c) {
    int s = -1;
    if (!c) return CJ_STALL_S;
    tn_mutex_lock(&c->lock);
    Job *run = cj_advance(c);
    if (run) s = eta_s(run);
    tn_mutex_unlock(&c->lock);
    return s > 0 ? s : CJ_STALL_S;
}

static void cancel_locked(Job *j) {
    if (j->queued) {
        j->queued      = 0;
        j->phase       = CJ_CANCELLED;
        j->finished_ms = cj_now_ms();
        return;
    }
    tn_proc_kill_wait(&j->proc, NULL);
    tn_proc_close(&j->proc);
    j->running     = 0;
    j->phase       = CJ_CANCELLED;
    j->finished_ms = cj_now_ms();
    j->bytes_done  = part_size(j);
}

int catalog_jobs_cancel(CatalogJobs *c, const char *id) {
    if (!c || !id) return -1;
    tn_mutex_lock(&c->lock);
    Job *j = cj_find(c, id);
    int rc = -1;
    if (j) {
        refresh(j);
        rc = (j->running || j->queued) ? 1 : 0;
        if (rc) cancel_locked(j);
        cj_advance(c);
    }
    tn_mutex_unlock(&c->lock);
    return rc;
}
