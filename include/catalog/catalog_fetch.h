#ifndef TN_CATALOG_CATALOG_FETCH_H
#define TN_CATALOG_CATALOG_FETCH_H

/*
 * catalog/catalog_fetch — the self-updating part of the catalogue (2026-12-25, phase 4). One
 * refresh is a conditional GET of the catalogue file (If-None-Match with the cached ETag), then of
 * its detached signature (<url>.sig), then the trust checks of catalog_verify (signature, schema,
 * catalog_version never lower than the highest seen, not expired), and only then an atomic write
 * into the user cache. Nothing here runs at startup, in `pz list`, during inference or a model
 * load: the callers (`pz catalog`, the REPL's /catalog, the server's catalogue route) start a
 * refresh in the background or, for `pz catalog --refresh`, wait for it.
 *
 * Switches that stop the lazy path: --no-catalog-refresh / the catalog-refresh setting, the
 * environment variables DO_NOT_TRACK and CI, and an interval not yet elapsed (catalog-interval
 * hours, default 24; a failed attempt is retried after one hour at most). PZ_OFFLINE=1 stops every
 * refresh, the explicit one too. Only a GET is sent, with `User-Agent: pz/<version>` and
 * If-None-Match; no identifier, no cookie, no body. Transport: curl (argv, no shell), https only
 * (plain http only to a loopback address, for tests and local mirrors), body capped at
 * CAT_MAX_BYTES.
 */

#include <stddef.h>

#include "catalog/catalog_verify.h"

/* The one place the default catalogue address lives (docs/CATALOG.md names it): the file
 * catalog/catalog.json on the repository's `catalog` branch. `catalog-url` overrides it. */
#define CAT_DEFAULT_URL                                                                            \
    "https://raw.githubusercontent.com/shifulegend/project-zero/catalog/catalog.json"
#define CAT_DEFAULT_INTERVAL_H 24
#define CAT_MAX_INTERVAL_H 8760
#define CAT_RETRY_AFTER_FAILURE_S 3600
#define CAT_HTTP_TIMEOUT_S 10
#define CAT_SIG_MAX_BYTES 256 /* the signature answer is 64 bytes; anything bigger is refused */

/* One GET as the refresh sees it (the transport is injectable for tests). */
typedef struct {
    const char *url;
    const char *proto; /* "https", or "http" for a loopback address */
    const char *etag;  /* NULL = unconditional */
    const char *ua;    /* User-Agent value */
    const char *scratch_dir;
    int timeout_s;
    size_t max_bytes;
} CatGetReq;

typedef struct {
    int status; /* HTTP status; 0 = no answer (could not run curl, timeout, refused, too large) */
    char etag[128];
    char *body; /* malloc'd, NUL-terminated; NULL for an empty body */
    size_t len;
    int too_large;
} CatGetRes;

typedef int (*CatGetFn)(const CatGetReq *req, CatGetRes *res);

/* The real transport: curl. Returns 0 when curl ran and an HTTP answer came, else -1. */
int catalog_curl_get(const CatGetReq *req, CatGetRes *res);
void catalog_get_res_free(CatGetRes *res);

/* "https", "http" (loopback host only) or NULL when the URL may not be used. */
const char *catalog_url_proto(const char *url);
/* 1 when catalog_url_proto accepts it (the validator behind --catalog-url). */
int catalog_url_valid(const char *url);

typedef struct {
    const char *cache_dir;
    const char *url;      /* NULL = CAT_DEFAULT_URL */
    const char *version;  /* pz version for the User-Agent */
    int interval_hours;   /* <= 0 = CAT_DEFAULT_INTERVAL_H */
    int lazy_off;         /* --no-catalog-refresh / catalog-refresh = false */
    int explicit_request; /* `pz catalog --refresh`: ignores the interval and the lazy switches */
    long long now;        /* epoch seconds */
    int timeout_s;        /* <= 0 = CAT_HTTP_TIMEOUT_S */
    CatGetFn get;         /* NULL = catalog_curl_get */
    const unsigned char (*keys)[CAT_KEY_BYTES]; /* NULL = the embedded keys */
    int nkeys;
} CatRefreshOpts;

typedef enum {
    CAT_REFRESH_UPDATED, /* a newer verified catalogue is now in the cache */
    CAT_REFRESH_CURRENT, /* the server says the cached copy is current (304) or it is unchanged */
    CAT_REFRESH_SKIPPED, /* not asked: off, offline, or not due yet; msg says which */
    CAT_REFRESH_FAILED   /* refused or failed; msg says why */
} CatRefreshStatus;

typedef struct {
    CatRefreshStatus status;
    int version; /* catalog_version now in the cache (UPDATED / CURRENT) */
    char msg[240];
} CatRefreshResult;

/* Why a refresh may not run now ("offline (PZ_OFFLINE)", "DO_NOT_TRACK is set", "not due yet",
 * ...), or NULL when it may. */
const char *catalog_refresh_blocker(const CatRefreshOpts *o);

/* Runs one refresh per the rules above. Never touches the cache unless every check passed. */
CatRefreshStatus catalog_refresh(const CatRefreshOpts *o, CatRefreshResult *out);

/* The lazy refresh on a background thread (detached; it frees `opts` itself). A copy of *o is
 * made; strings it points to are copied too. Returns 0 when a thread started, -1 when not (then
 * nothing runs: callers never wait on it). */
int catalog_refresh_background(const CatRefreshOpts *o);

/* Same, but returns a handle so a short-lived process (`pz catalog`) can wait for it before
 * exiting; handle must be passed to catalog_refresh_wait exactly once. NULL when not started. */
typedef struct CatRefreshJob CatRefreshJob;
CatRefreshJob *catalog_refresh_start(const CatRefreshOpts *o);
void catalog_refresh_wait(CatRefreshJob *job);

#endif /* TN_CATALOG_CATALOG_FETCH_H */
