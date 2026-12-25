#ifndef TN_API_CATALOG_JOBS_INTERNAL_H
#define TN_API_CATALOG_JOBS_INTERNAL_H

/*
 * api/catalog_jobs_internal — the job table shared by catalog_jobs.c (lifecycle and queue) and
 * catalog_jobs_json.c (its JSON). Not for other modules. Every cj_* call expects c->lock held.
 */

#include <stddef.h>

#include "api/catalog_jobs.h"
#include "platform/tn_process.h"
#include "platform/tn_thread.h"

#define DIR_MAX 1400
#define OUT_MAX 1536

typedef struct {
    char id[CJ_ID_MAX];
    int used, running, queued;
    unsigned long order; /* queue order: lower waits less */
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
    int queue_size;
    const char *exe;        /* for the queued jobs: what started the first one */
    char models_dir[DIR_MAX];
};

long long cj_now_ms(void);
/* The path the child reported ("Done: <path>" or "...verified: <path>"), "" when it did not. */
void cj_reported_path(const Job *j, char *buf, size_t n);
/* 1-based place of a queued job. */
int cj_queue_place(CatalogJobs *c, const Job *j);
/* Drops finished jobs older than CJ_EXPIRE_S. */
void cj_expire(CatalogJobs *c);
/* Brings every job up to date and starts the next queued one when nothing runs. */
Job *cj_advance(CatalogJobs *c);
Job *cj_find(CatalogJobs *c, const char *id);

#endif /* TN_API_CATALOG_JOBS_INTERNAL_H */
