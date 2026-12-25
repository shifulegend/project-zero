/*
 * api/catalog_jobs_json.c — the JSON of the download jobs (see api/catalog_jobs.h).
 */
#include <stdio.h>
#include <string.h>

#include "api/catalog_jobs.h"
#include "api/catalog_jobs_internal.h"
#include "json/json_write.h"
#include "platform/tn_thread.h"

static void write_error(JsonBuf *jb, const Job *j) {
    jb_raw(jb, ",");
    jb_key(jb, "error");
    jb_str(jb, j->phase == CJ_FAILED ? j->err_text : NULL);
    jb_raw(jb, ",");
    jb_key(jb, "error_code");
    jb_str(jb, j->phase == CJ_FAILED ? j->err_code : NULL);
}

static void write_job(JsonBuf *jb, CatalogJobs *c, const Job *j) {
    char path[512];
    cj_reported_path(j, path, sizeof(path));
    long long end = j->running ? cj_now_ms() : j->finished_ms;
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
    jb_key(jb, "position");
    if (j->queued)
        jb_int(jb, cj_queue_place(c, j));
    else
        jb_raw(jb, "null");
    jb_raw(jb, ",");
    jb_key(jb, "bytes_done");
    jb_int(jb, j->bytes_done);
    jb_raw(jb, ",");
    jb_key(jb, "bytes_total");
    jb_int(jb, j->spec.total_bytes);
    jb_raw(jb, ",");
    jb_key(jb, "elapsed_ms");
    jb_int(jb, j->queued ? 0 : end - j->started_ms);
    jb_raw(jb, ",");
    jb_key(jb, "path");
    jb_str(jb, j->phase == CJ_READY && path[0] ? path : NULL);
    write_error(jb, j);
    jb_raw(jb, "}");
}

char *catalog_jobs_status_json(CatalogJobs *c, const char *id) {
    if (!c || !id) return NULL;
    tn_mutex_lock(&c->lock);
    cj_expire(c);
    cj_advance(c);
    Job *j = cj_find(c, id);
    JsonBuf jb;
    jb_init(&jb);
    if (j) write_job(&jb, c, j);
    tn_mutex_unlock(&c->lock);
    if (!j) {
        jb_free(&jb);
        return NULL;
    }
    return jb_finish(&jb);
}

/* Listing order: running, then queued by place, then finished (newest first). */
static int list_rank(const Job *j) {
    return j->running ? 0 : (j->queued ? 1 : 2);
}

static int list_before(const Job *a, const Job *b) {
    if (list_rank(a) != list_rank(b)) return list_rank(a) < list_rank(b);
    return list_rank(a) == 1 ? a->order < b->order : a->finished_ms > b->finished_ms;
}

static int sorted_jobs(CatalogJobs *c, const Job **out) {
    int n = 0;
    for (int i = 0; i < CJ_MAX; i++)
        if (c->jobs[i].used) out[n++] = &c->jobs[i];
    for (int i = 1; i < n; i++)
        for (int k = i; k > 0 && list_before(out[k], out[k - 1]); k--) {
            const Job *t = out[k];
            out[k]       = out[k - 1];
            out[k - 1]   = t;
        }
    return n;
}

char *catalog_jobs_list_json(CatalogJobs *c) {
    const Job *order[CJ_MAX];
    if (!c) return NULL;
    JsonBuf jb;
    jb_init(&jb);
    tn_mutex_lock(&c->lock);
    cj_expire(c);
    cj_advance(c);
    int n = sorted_jobs(c, order);
    jb_raw(&jb, "{");
    jb_key(&jb, "queue_size");
    jb_int(&jb, c->queue_size);
    jb_raw(&jb, ",");
    jb_key(&jb, "jobs");
    jb_raw(&jb, "[");
    for (int i = 0; i < n; i++) {
        if (i) jb_raw(&jb, ",");
        write_job(&jb, c, order[i]);
    }
    jb_raw(&jb, "]}");
    tn_mutex_unlock(&c->lock);
    return jb_finish(&jb);
}

