#ifndef TN_API_CATALOG_HOST_H
#define TN_API_CATALOG_HOST_H

/*
 * api/catalog_host — what the model catalogue routes need from the process that runs the
 * server (2026-12-25): the models folder, the path of this executable (a download is a child
 * `pz pull`) and the check "is this file downloaded". The api layer cannot include cli headers, so
 * cli/session_server.c fills this in before api_server_start(); a context left zeroed (tests,
 * embedders) still answers GET /v1/catalog, with nothing marked installed and downloads off.
 */

#include "api/model_slot.h"
#include "catalog/catalog_view.h"

#define CATALOG_HOST_PATH_MAX 1024

struct CatalogJobs;

typedef struct {
    char models_dir[CATALOG_HOST_PATH_MAX]; /* "" = unknown: no downloads */
    char exe[CATALOG_HOST_PATH_MAX];        /* this binary, run as `<exe> pull <ref>` */
    CatInstalledFn installed;               /* NULL = nothing is marked installed */
    CatCpu cpu;                             /* this processor; zero = do not judge */
    struct CatalogJobs *jobs;               /* created by api_context_init, freed on stop */
    /* A server started without --model: the model it is waiting for or loading (issue #153). */
    ApiModelSlot slot;
} ApiCatalogHost;

#endif /* TN_API_CATALOG_HOST_H */
