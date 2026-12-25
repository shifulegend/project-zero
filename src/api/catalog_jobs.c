/*
 * api/catalog_jobs.c — see api/catalog_jobs.h.
 */
#include "api/catalog_jobs.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json/json_write.h"
#include "platform/tn_fs.h"
#include "platform/tn_process.h"
#include "platform/tn_sys.h"
#include "platform/tn_thread.h"

#define DIR_MAX 1400
#define OUT_MAX 1536

typedef struct {
    char id[CJ_ID_MAX];
    int used, running;
    CjPhase phase;
    tn_proc_t proc;
    CatalogJobSpec spec;
    char dir[DIR_MAX];  /* <models>/<owner>/<repo> */
    char part[DIR_MAX]; /* the exact .part file, "" when the file is not known */
    char out[OUT_MAX];  /* the tail of what the child printed */
    size_t out_len;
    long long bytes_done, started_ms, finished_ms;
    const char *err_code, *err_text;
} Job;

struct CatalogJobs {
    tn_mutex_t lock;
    Job jobs[CJ_MAX];
    unsigned long seq;
};

static long long now_ms(void) {
    return tn_monotonic_ns() / 1000000;
}

const char *catalog_job_phase_name(CjPhase p) {
    static const char *const names[] = {"resolving", "downloading", "verifying",
                                        "ready",     "failed",      "cancelled"};
    return (unsigned)p < sizeof(names) / sizeof(names[0]) ? names[p] : "failed";
}

/* ── Why a download failed ───────────────────────────────────────────────── */

typedef struct {
    const char *needle, *code, *text;
} Reason;

static const Reason k_reasons[] = {
    {"Not enough free disk space", "disk_full",
     "The disk is full. Free some space in the models folder, then press Retry; the download "
     "continues where it stopped."},
    {"HF_TOKEN is malformed", "bad_token",
     "The HF_TOKEN that pz was started with is not a valid token. Fix it and restart pz."},
    {"curl is required", "no_curl",
     "Downloads need curl, which is not installed. Install curl, then press Retry."},
    {"does not match the checksum", "checksum",
     "The file did not match the checksum the hub lists, so it was discarded. Press Retry to "
     "download it again."},
    {"cannot resume", "resume",
     "The hub cannot resume the partial file, so it was removed. Press Retry to start over."},
    {"no .gguf", "not_found",
     "That repository has no downloadable .gguf file for this name. Check the name or choose a "
     "model from the catalogue."},
};

/* The number after "curl exit " in the output, or -1. */
static int curl_exit_of(const char *out) {
    const char *p = strstr(out, "curl exit ");
    if (!p) return -1;
    char *end;
    long v = strtol(p + 10, &end, 10);
    return end == p + 10 ? -1 : (int)v;
}

/* curl exit codes that mean "no route to the hub": resolve, connect, timeout, TLS, send, recv. */
static int curl_offline(int rc) {
    static const int k_offline[] = {6, 7, 28, 35, 52, 56};
    for (size_t i = 0; i < sizeof(k_offline) / sizeof(k_offline[0]); i++)
        if (rc == k_offline[i]) return 1;
    return 0;
}

static int nonempty(const char *s) {
    return s && *s;
}

static void explain_curl(int rc, const char **code, const char **text) {
    if (rc == 22 || rc == 37) { /* 37: a file:// hub without that repository */
        *code = "refused";
        *text = "The model hub refused the request. If this repository is gated or private, "
                "accept its terms on the hub, start pz with HF_TOKEN set, then press Retry. "
                "Otherwise check the name.";
    } else if (curl_offline(rc)) {
        *code = "offline";
        *text = "Could not reach the model hub. Check the internet connection, then press Retry; "
                "the download continues where it stopped.";
    } else {
        *code = "interrupted";
        *text = "The download stopped. Press Retry; it continues where it stopped.";
    }
}

void catalog_job_explain(const char *output, const char **code, const char **text) {
    for (size_t i = 0; output && i < sizeof(k_reasons) / sizeof(k_reasons[0]); i++) {
        if (!strstr(output, k_reasons[i].needle)) continue;
        *code = k_reasons[i].code;
        *text = k_reasons[i].text;
        return;
    }
    explain_curl(output ? curl_exit_of(output) : -1, code, text);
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
static void reported_path(const Job *j, char *buf, size_t n) {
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
    j->finished_ms = now_ms();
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

static void expire(CatalogJobs *c) {
    long long now = now_ms();
    for (int i = 0; i < CJ_MAX; i++) {
        Job *j = &c->jobs[i];
        if (j->used && !j->running && now - j->finished_ms > (long long)CJ_EXPIRE_S * 1000)
            j->used = 0;
    }
}

static Job *find(CatalogJobs *c, const char *id) {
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
        if (!j->running && (!best || j->finished_ms < best->finished_ms)) best = j;
    }
    return best;
}

/* ── The table ───────────────────────────────────────────────────────────── */

CatalogJobs *catalog_jobs_new(void) {
    CatalogJobs *c = (CatalogJobs *)calloc(1, sizeof(*c));
    if (c) tn_mutex_init(&c->lock);
    return c;
}

void catalog_jobs_stop(CatalogJobs *c) {
    if (!c) return;
    tn_mutex_lock(&c->lock);
    for (int i = 0; i < CJ_MAX; i++) {
        Job *j = &c->jobs[i];
        if (!j->used || !j->running) continue;
        tn_proc_kill_wait(&j->proc, NULL);
        tn_proc_close(&j->proc);
        j->running     = 0;
        j->phase       = CJ_CANCELLED;
        j->finished_ms = now_ms();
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
    const char *colon = strchr(j->spec.ref, ':');
    int rn            = colon ? (int)(colon - j->spec.ref) : (int)strlen(j->spec.ref);
    int n             = snprintf(j->dir, sizeof(j->dir), "%s/%.*s", models_dir, rn, j->spec.ref);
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

int catalog_jobs_start(CatalogJobs *c, const char *exe, const char *models_dir,
                       const CatalogJobSpec *spec, char id[CJ_ID_MAX]) {
    if (!c || !nonempty(exe) || !nonempty(models_dir)) return -1;
    tn_mutex_lock(&c->lock);
    expire(c);
    Job *busy = running_job(c);
    if (busy) {
        snprintf(id, CJ_ID_MAX, "%s", busy->id);
        tn_mutex_unlock(&c->lock);
        return 1;
    }
    Job *j = take_slot(c);
    int rc = -1;
    if (j) {
        memset(j, 0, sizeof(*j));
        j->spec = *spec;
        if (set_paths(j, models_dir) == 0 && spawn_job(j, exe) == 0) {
            j->used       = 1;
            j->running    = 1;
            j->phase      = CJ_RESOLVING;
            j->started_ms = now_ms();
            snprintf(j->id, sizeof(j->id), "j%lx-%lx", (unsigned long)(now_ms() & 0xffffff),
                     ++c->seq);
            running_phase(j);
            snprintf(id, CJ_ID_MAX, "%s", j->id);
            rc = 0;
        }
    }
    tn_mutex_unlock(&c->lock);
    return rc;
}

static void write_error(JsonBuf *jb, const Job *j) {
    jb_raw(jb, ",");
    jb_key(jb, "error");
    jb_str(jb, j->phase == CJ_FAILED ? j->err_text : NULL);
    jb_raw(jb, ",");
    jb_key(jb, "error_code");
    jb_str(jb, j->phase == CJ_FAILED ? j->err_code : NULL);
}

static void write_job(JsonBuf *jb, const Job *j) {
    char path[512];
    reported_path(j, path, sizeof(path));
    long long end = j->running ? now_ms() : j->finished_ms;
    jb_raw(jb, "{");
    jb_key(jb, "job");
    jb_str(jb, j->id);
    jb_raw(jb, ",");
    jb_key(jb, "model");
    jb_str(jb, j->spec.label);
    jb_raw(jb, ",");
    jb_key(jb, "ref");
    jb_str(jb, j->spec.ref);
    jb_raw(jb, ",");
    jb_key(jb, "phase");
    jb_str(jb, catalog_job_phase_name(j->phase));
    jb_raw(jb, ",");
    jb_key(jb, "bytes_done");
    jb_int(jb, j->bytes_done);
    jb_raw(jb, ",");
    jb_key(jb, "bytes_total");
    jb_int(jb, j->spec.total_bytes);
    jb_raw(jb, ",");
    jb_key(jb, "elapsed_ms");
    jb_int(jb, end - j->started_ms);
    jb_raw(jb, ",");
    jb_key(jb, "path");
    jb_str(jb, j->phase == CJ_READY && path[0] ? path : NULL);
    write_error(jb, j);
    jb_raw(jb, "}");
}

char *catalog_jobs_status_json(CatalogJobs *c, const char *id) {
    if (!c || !id) return NULL;
    tn_mutex_lock(&c->lock);
    expire(c);
    Job *j = find(c, id);
    JsonBuf jb;
    jb_init(&jb);
    if (j) {
        refresh(j);
        write_job(&jb, j);
    }
    tn_mutex_unlock(&c->lock);
    if (!j) {
        jb_free(&jb);
        return NULL;
    }
    return jb_finish(&jb);
}

int catalog_jobs_cancel(CatalogJobs *c, const char *id) {
    if (!c || !id) return -1;
    tn_mutex_lock(&c->lock);
    Job *j = find(c, id);
    int rc = -1;
    if (j) {
        refresh(j);
        rc = j->running ? 1 : 0;
        if (j->running) {
            tn_proc_kill_wait(&j->proc, NULL);
            tn_proc_close(&j->proc);
            j->running     = 0;
            j->phase       = CJ_CANCELLED;
            j->finished_ms = now_ms();
            j->bytes_done  = part_size(j);
        }
    }
    tn_mutex_unlock(&c->lock);
    return rc;
}
