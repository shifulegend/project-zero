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
 */

#include <stddef.h>

#define CJ_MAX 8
#define CJ_EXPIRE_S 600
#define CJ_ID_MAX 24
#define CJ_REF_MAX 320 /* "owner/repo:QUANT", longest accepted */

typedef struct CatalogJobs CatalogJobs;

/* What to download. ref is "owner/repo" or "owner/repo:QUANT", already validated. */
typedef struct {
    char ref[CJ_REF_MAX];
    char label[CJ_REF_MAX + 16]; /* shown to the person: the model name or the reference */
    char file[201];        /* the file the reference selects, "" = not known */
    long long total_bytes; /* its size, 0 = not known */
} CatalogJobSpec;

typedef enum {
    CJ_RESOLVING,
    CJ_DOWNLOADING,
    CJ_VERIFYING,
    CJ_READY,
    CJ_FAILED,
    CJ_CANCELLED
} CjPhase;

CatalogJobs *catalog_jobs_new(void);
/* Kills a running child, keeping the table (a connection may still read it). NULL is fine. */
void catalog_jobs_stop(CatalogJobs *j);
/* catalog_jobs_stop, then frees the table. NULL is fine. */
void catalog_jobs_free(CatalogJobs *j);

/* Starts a download: 0 and the job id in id; 1 when one is already running (its id in id); -1
 * when the child could not be started or the table is unusable. */
int catalog_jobs_start(CatalogJobs *j, const char *exe, const char *models_dir,
                       const CatalogJobSpec *spec, char id[CJ_ID_MAX]);

/* The status of a job as JSON (caller frees), or NULL when there is no such job. */
char *catalog_jobs_status_json(CatalogJobs *j, const char *id);

/* Stops a running job (the .part file stays, so a later start resumes). Returns 1 when it was
 * running and is now cancelled, 0 when it had already finished, -1 when there is no such job. */
int catalog_jobs_cancel(CatalogJobs *j, const char *id);

/* Pure helpers, exposed for tests. */
const char *catalog_job_phase_name(CjPhase p);
/* Plain-language reason and a fix from the child's output (never echoes the output itself):
 * writes the machine code ("offline", "gated", "not_found", "disk_full", ...) and the sentence. */
void catalog_job_explain(const char *output, const char **code, const char **text);

#endif /* TN_API_CATALOG_JOBS_H */
