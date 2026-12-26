#ifndef TN_API_CATALOG_JOBS_H
#define TN_API_CATALOG_JOBS_H

/*
 * api/catalog_jobs — model downloads started from the web UI (2026-12-25). A job is a child
 * process `<exe> pull <owner/repo[:quant]>` (platform/tn_process): the download code stays the
 * one in cli/model_pull, a crash or Ctrl+C of the child cannot take the server down, and no
 * connection thread ever waits for it. There is no worker thread: every call that reads a job
 * first drains the child's output and reaps it (non-blocking), so a job only advances while
 * somebody asks, which is exactly when its state is needed.
 *
 * Progress is the size of the `.part` file next to the final file against the file's size
 * (known for a catalogue model; a custom reference reports 0 for the total). One job runs at a
 * time; the table keeps the CJ_MAX most recent and finished jobs expire after CJ_EXPIRE_S.
 *
 * Issue #150: a second download waits instead of failing. The same reference joins the job
 * that is running or queued for it; another one joins a FIFO queue of at most queue_size jobs
 * (memory only: a restart forgets it, the running .part stays and resumes). The queue advances
 * whenever the table is read, like the running job does. Only a full queue refuses.
 */

#include <stddef.h>

#define CJ_MAX 16
#define CJ_EXPIRE_S 600
#define CJ_QUEUE_DEFAULT 3 /* download.queue_size: jobs that may wait behind the running one */
#define CJ_QUEUE_MAX 8     /* its largest value: leaves room in the table for finished jobs */
#define CJ_STALL_S 60      /* Retry-After when the running download's time left is unknown */
#define CJ_ID_MAX 24
#define CJ_REF_MAX 320 /* "owner/repo:QUANT", longest accepted */

typedef struct CatalogJobs CatalogJobs;

/* What to download. ref is "owner/repo" or "owner/repo:QUANT", already validated. */
typedef struct {
    char ref[CJ_REF_MAX];        /* the argument of `pz pull`: a catalogue "id:QUANT" */
    char repo[CJ_REF_MAX];       /* "owner/repo": the folder the file lands in */
    char label[CJ_REF_MAX + 16]; /* shown to the person: the model name or the reference */
    char file[201];              /* the file the reference selects, "" = not known */
    long long total_bytes;       /* its size, 0 = not known */
} CatalogJobSpec;

typedef enum {
    CJ_RESOLVING,
    CJ_DOWNLOADING,
    CJ_VERIFYING,
    CJ_READY,
    CJ_FAILED,
    CJ_CANCELLED,
    CJ_QUEUED
} CjPhase;

/* catalog_jobs_start results. */
#define CJ_START_OK 0
#define CJ_START_FULL 1   /* the queue is full (or queue_size is 0 and a job runs): nothing added */
#define CJ_START_QUEUED 2 /* waits behind the running job; *position is its place, from 1 */
#define CJ_START_JOINED 3 /* the same reference is already running or queued: id names that job */

CatalogJobs *catalog_jobs_new(void);
/* How many jobs may wait behind the running one (0..CJ_QUEUE_MAX; 0 refuses a second download).
 * The default is CJ_QUEUE_DEFAULT. */
void catalog_jobs_set_queue_size(CatalogJobs *j, int n);
/* Kills a running child, keeping the table (a connection may still read it). NULL is fine. */
void catalog_jobs_stop(CatalogJobs *j);
/* catalog_jobs_stop, then frees the table. NULL is fine. */
void catalog_jobs_free(CatalogJobs *j);

/* Starts or queues a download. Returns CJ_START_OK, CJ_START_QUEUED (*position set),
 * CJ_START_JOINED (id is the existing job's) or CJ_START_FULL (id is the running job's), with
 * the job id in id; -1 when the child could not be started or the table is unusable. position
 * may be NULL. */
int catalog_jobs_start(CatalogJobs *j, const char *exe, const char *models_dir,
                       const CatalogJobSpec *spec, char id[CJ_ID_MAX], int *position);

/* Bytes still to download for the running and the queued jobs (for the disk check). */
long long catalog_jobs_pending_bytes(CatalogJobs *j);

/* Seconds until the running download should end (its time left from its speed so far), or
 * CJ_STALL_S when that is not known: the Retry-After of a refusal. */
int catalog_jobs_retry_after_s(CatalogJobs *j);

/* Every job the table holds, running first, then queued in order, then finished, as
 * {"queue_size":N,"jobs":[...]} (caller frees), or NULL. */
char *catalog_jobs_list_json(CatalogJobs *j);

/* The status of a job as JSON (caller frees), or NULL when there is no such job. */
char *catalog_jobs_status_json(CatalogJobs *j, const char *id);

/* Stops a running job (the .part file stays, so a later start resumes) or removes a queued one.
 * Returns 1 when it was running or queued and is now cancelled, 0 when it had already finished,
 * -1 when there is no such job. */
int catalog_jobs_cancel(CatalogJobs *j, const char *id);

/* Pure helpers, exposed for tests. */
const char *catalog_job_phase_name(CjPhase p);
/* Plain-language reason and a fix from the child's output (never echoes the output itself):
 * writes the machine code ("offline", "gated", "not_found", "disk_full", ...) and the sentence. */
void catalog_job_explain(const char *output, const char **code, const char **text);

#endif /* TN_API_CATALOG_JOBS_H */
