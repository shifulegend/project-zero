#ifndef TN_API_CATALOG_ENDPOINT_H
#define TN_API_CATALOG_ENDPOINT_H

/*
 * api/catalog_endpoint — the model catalogue over HTTP (2026-12-25, catalogue phase 3).
 *
 *   GET    /v1/catalog[?family=<id>]   families -> models -> variants, each variant with its fit
 *                                      against THIS machine's free RAM and disk (state and the
 *                                      numbers), whether it is downloaded, the variant
 *                                      recommended for this machine, and where the list came from
 *                                      ("snapshot" built in, "cache", or "override").
 *   POST   /v1/catalog/pull            {"model":"<id>[:QUANT]" | "<owner>/<repo>[:quant]"}
 *                                      -> 202 {"job":"<id>"}; 409 {"job":...} while one runs.
 *   GET    /v1/catalog/pull?job=<id>   {phase, bytes_done, bytes_total, elapsed_ms, error, ...}
 *   DELETE /v1/catalog/pull?job=<id>   stops the child; the .part file stays, so a new pull of
 *                                      the same file resumes.
 *
 * A download runs as a child `pz pull <ref>` (api/catalog_jobs); the server never blocks on it
 * and the model being served is not swapped (a downloaded model is used by restarting pz).
 * The two writing routes need what POST /v1/config/defaults needs (api_config_write_allowed)
 * and are off with --no-config-write; /v1/config reports features.catalog and
 * features.catalog_download. Every identifier is checked with the catalogue's name rules before
 * it reaches a path or an argument vector; nothing goes through a shell.
 */

#include "api/api_server.h"
#include "api/catalog_jobs.h"
#include "catalog/catalog.h"
#include "json/json_write.h"

#define CATALOG_BODY_MAX 1024      /* a pull request body */
#define CATALOG_JSON_MAX (3 << 20) /* the listing is cut off with a 500 beyond this */

/* 1 when downloads can run: a models folder, this executable's path, the job table and
 * --no-config-write not given. */
int api_catalog_download_enabled(const ApiContext *ctx);

/* The listing as JSON on the heap (NULL on error, with an HTTP status and a plain message in
 * *status / err). family may be NULL; an unknown family is a 404. */
char *api_catalog_json(const ApiContext *ctx, const char *family, int *status, char *err,
                       size_t errn);
/* api_catalog_json with a search (catalog_search: every word must match; NULL = everything):
 * families with no matching model are left out. GET /v1/catalog?q= */
char *api_catalog_json_q(const ApiContext *ctx, const char *family, const char *query, int *status,
                         char *err, size_t errn);

/* The value of `key` in a query string as words: letters, digits, `.`, `_`, `-`, and `+` or
 * `%20` for a space. 1 (copied, decoded), 0 when absent, -1 when invalid or too long. */
int api_catalog_query_words(const char *query, const char *key, char *out, size_t n);

/* What a pull request names: a catalogue id (with an optional :QUANT) or owner/repo[:quant].
 * 0 and *spec, or -1 with a status and a plain message. free_bytes picks the recommended
 * variant of a catalogue id. */
int api_catalog_resolve(const Catalog *c, const char *model, long long free_bytes,
                        CatalogJobSpec *spec, int *status, char *err, size_t errn);

/* The value of `key` in a query string ("a=1&b=2"): 1 and the value in out, 0 when absent, -1
 * when present but empty, too long or not made of [A-Za-z0-9._-]. */
int api_catalog_query_value(const char *query, const char *key, char *out, size_t n);

/* Route handlers: each sends its own reply and returns the status. `query` is the text after
 * the '?' of the request path ("" when none). */
int http_handle_catalog_get(int fd, const char *query, ApiContext *ctx, const char *headers);
int http_handle_catalog_pull(int fd, const char *body, size_t body_len, const char *content_type,
                             const char *origin, const char *host, ApiContext *ctx,
                             const char *headers);
int http_handle_catalog_pull_status(int fd, const char *query, ApiContext *ctx,
                                    const char *headers);
int http_handle_catalog_pull_cancel(int fd, const char *query, const char *origin, const char *host,
                                    ApiContext *ctx, const char *headers);

#endif /* TN_API_CATALOG_ENDPOINT_H */
