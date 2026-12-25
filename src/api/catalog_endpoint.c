/*
 * api/catalog_endpoint.c — the model catalogue routes. See api/catalog_endpoint.h.
 */
#include "api/catalog_endpoint.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/config_endpoint.h"
#include "api/http_response.h"
#include "api/http_status.h"
#include "catalog/catalog_fit.h"
#include "catalog/catalog_names.h"
#include "catalog/catalog_search.h"
#include "catalog/catalog_store.h"
#include "core/log.h"
#include "json/json_dom.h"
#include "memory/free_ram.h"
#include "platform/tn_fs.h"

#define CATALOG_RETRY_HDRS_BUF 768 /* the connection's extra headers (<= 640) + Retry-After */

int api_catalog_download_enabled(const ApiContext *ctx) {
    return ctx && ctx->catalog.jobs && ctx->catalog.exe[0] && ctx->catalog.models_dir[0] &&
           ctx->server_config.chat.allow_config_write;
}

/* ── Query strings ───────────────────────────────────────────────────────── */

static int id_char_ok(char c) {
    if (c >= 'a' && c <= 'z') return 1;
    if (c >= 'A' && c <= 'Z') return 1;
    if (c >= '0' && c <= '9') return 1;
    return c == '.' || c == '_' || c == '-';
}

static int id_chars_ok(const char *s, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!id_char_ok(s[i])) return 0;
    return 1;
}

int api_catalog_query_value(const char *query, const char *key, char *out, size_t n) {
    size_t kl = strlen(key);
    for (const char *p = query; p && *p;) {
        size_t seg = strcspn(p, "&");
        if (seg > kl && strncmp(p, key, kl) == 0 && p[kl] == '=') {
            size_t vl = seg - kl - 1;
            if (vl == 0 || vl >= n || !id_chars_ok(p + kl + 1, vl)) return -1;
            memcpy(out, p + kl + 1, vl);
            out[vl] = '\0';
            return 1;
        }
        p += seg + (p[seg] == '&');
    }
    return 0;
}

/* The character that p[i] stands for in a query value ("+" and "%20" are a space; *skip gets the
 * extra input characters used), or -1 when it is outside the id alphabet. */
static int query_char(const char *p, size_t i, size_t seg, size_t *skip) {
    char c = p[i];
    if (c == '%' && i + 2 < seg && strncmp(p + i + 1, "20", 2) == 0) {
        *skip = 2;
        return ' ';
    }
    if (c == '+') return ' ';
    return id_char_ok(c) ? c : -1;
}

/* Decodes p[from, seg) into out (n bytes). Returns 0, or -1 for a bad character or a value that
 * does not fit. */
static int decode_query_value(const char *p, size_t from, size_t seg, char *out, size_t n) {
    size_t o = 0;
    for (size_t i = from; i < seg; i++) {
        size_t skip = 0;
        int c       = query_char(p, i, seg, &skip);
        if (c < 0 || o + 1 >= n) return -1;
        out[o++] = (char)c;
        i += skip;
    }
    out[o] = '\0';
    return 0;
}

int api_catalog_query_words(const char *query, const char *key, char *out, size_t n) {
    size_t kl = strlen(key);
    for (const char *p = query; p && *p;) {
        size_t seg = strcspn(p, "&");
        if (seg > kl && strncmp(p, key, kl) == 0 && p[kl] == '=')
            return decode_query_value(p, kl + 1, seg, out, n) == 0 ? 1 : -1;
        p += seg + (p[seg] == '&');
    }
    return 0;
}

/* ── What a pull request names ───────────────────────────────────────────── */

static int fail(int *status, char *err, size_t errn, int code, const char *msg) {
    *status = code;
    snprintf(err, errn, "%s", msg);
    return -1;
}

/* The child runs `pz pull <id>:<QUANT>`: a catalogue pull, pinned revision and checksum. */
static void fill_spec(CatalogJobSpec *spec, const CatModel *m, const CatVariant *v) {
    memset(spec, 0, sizeof(*spec));
    snprintf(spec->ref, sizeof(spec->ref), "%s:%s", m->id, v->quant);
    snprintf(spec->repo, sizeof(spec->repo), "%s", m->repo);
    snprintf(spec->label, sizeof(spec->label), "%s %s", m->name, v->quant);
    snprintf(spec->file, sizeof(spec->file), "%s", v->file);
    spec->total_bytes = v->bytes;
}

static int resolve_id(const Catalog *c, const char *id, const char *quant, long long free_bytes,
                      CatalogJobSpec *spec, int *status, char *err, size_t errn) {
    const CatModel *m = catalog_find_model(c, id, NULL);
    if (!m)
        return fail(status, err, errn, HTTP_NOT_FOUND,
                    "No model with that id in the catalogue. Pick one from the list.");
    const CatVariant *v = NULL;
    if (quant)
        v = catalog_find_variant(m, quant);
    else if (catalog_recommend(m, free_bytes) >= 0)
        v = &m->variants[catalog_recommend(m, free_bytes)];
    if (!v)
        return fail(status, err, errn, HTTP_NOT_FOUND,
                    "That model has no file with that quantisation.");
    fill_spec(spec, m, v);
    return 0;
}

/* "head[:quant]" -> head (copied) and quant (points into model, NULL when absent). */
static int split_ref(const char *model, char *head, size_t headn, const char **quant, int *status,
                     char *err, size_t errn) {
    size_t n = model ? strlen(model) : 0;
    if (n == 0 || n >= headn || model[0] == '-')
        return fail(status, err, errn, HTTP_BAD_REQUEST, "\"model\" is missing or too long.");
    size_t hl = strcspn(model, ":");
    memcpy(head, model, hl);
    head[hl]         = '\0';
    const char *rest = model[hl] == ':' ? model + hl + 1 : NULL;
    if (rest && !*rest)
        return fail(status, err, errn, HTTP_BAD_REQUEST, "The quantisation after ':' is empty.");
    *quant = rest;
    return 0;
}

int api_catalog_resolve(const Catalog *c, const char *model, long long free_bytes,
                        CatalogJobSpec *spec, int *status, char *err, size_t errn) {
    char head[CJ_REF_MAX];
    const char *quant = NULL;
    if (split_ref(model, head, sizeof(head), &quant, status, err, errn) != 0) return -1;
    if (strchr(head, '/'))
        return fail(status, err, errn, HTTP_BAD_REQUEST,
                    "Only catalogue ids can be downloaded here; for owner/repo use pz pull.");
    if (!catalog_name_quant_ok(head) || (quant && !catalog_name_quant_ok(quant)))
        return fail(status, err, errn, HTTP_BAD_REQUEST, "That is not a model id or name.");
    return resolve_id(c, head, quant, free_bytes, spec, status, err, errn);
}

/* ── Guards ──────────────────────────────────────────────────────────────── */

/* 1 when a writing route may run; else sends the refusal. DELETE is never a "simple" browser
 * request (it needs a CORS preflight that only --cors answers), so it passes the JSON content
 * type the guard looks for; POST must declare it itself. */
static int write_guard(int fd, ApiContext *ctx, const char *content_type, const char *origin,
                       const char *host, const char *headers) {
    int has_key = ctx->server_config.auth.api_key != NULL;
    if (!ctx->server_config.chat.allow_config_write) {
        http_send_error_ex(fd, HTTP_FORBIDDEN, "Downloads are turned off (--no-config-write)",
                           headers);
        return 0;
    }
    if (api_config_write_allowed(content_type, origin, host, &ctx->server_config.cors, has_key))
        return 1;
    http_send_error_ex(fd, HTTP_FORBIDDEN,
                       "Download refused: send Content-Type: application/json from the server's "
                       "own origin, or set --api-key and present it",
                       headers);
    return 0;
}

static int download_available(int fd, ApiContext *ctx, const char *headers) {
    if (api_catalog_download_enabled(ctx)) return 1;
    http_send_error_ex(fd, HTTP_SERVICE_UNAVAILABLE, "Downloads are not available on this server",
                       headers);
    return 0;
}

/* ── Handlers ────────────────────────────────────────────────────────────── */

int http_handle_catalog_get(int fd, const char *query, ApiContext *ctx, const char *headers) {
    char family[CAT_ID_MAX + 1], err[400];
    char words[CAT_QUERY_MAX + 1];
    int q = api_catalog_query_value(query, "family", family, sizeof(family));
    int w = api_catalog_query_words(query, "q", words, sizeof(words));
    if (q < 0 || w < 0) {
        http_send_error_ex(fd, HTTP_BAD_REQUEST, q < 0 ? "Invalid family" : "Invalid search",
                           headers);
        return HTTP_BAD_REQUEST;
    }
    int status = HTTP_OK;
    char *json = api_catalog_json_q(ctx, q ? family : NULL, w ? words : NULL, &status, err,
                                    sizeof(err));
    if (!json) {
        http_send_error_ex(fd, status, err, headers);
        return status;
    }
    http_send_json_heap(fd, HTTP_OK, json, headers);
    return HTTP_OK;
}

/* The "model" string of {"model":"..."}: heap copy, or NULL for anything else. */
static char *model_of_body(const char *body, size_t len) {
    if (len == 0 || len > CATALOG_BODY_MAX) return NULL;
    char *text = (char *)malloc(len + 1);
    if (!text) return NULL;
    memcpy(text, body, len);
    text[len]      = '\0';
    JsonNode *root = jd_parse(text);
    free(text);
    const char *m = jd_str(jd_get(root, "model"));
    char *copy    = m ? strdup(m) : NULL;
    jd_free(root);
    return copy;
}

/* 202 for a new job (started or queued), 200 when the request joined an existing one. */
static void send_job(int fd, int status, const char *id, const char *state, int position,
                     const char *headers) {
    char body[160];
    if (position > 0)
        snprintf(body, sizeof(body), "{\"job\":\"%s\",\"state\":\"%s\",\"position\":%d}", id,
                 state, position);
    else
        snprintf(body, sizeof(body), "{\"job\":\"%s\",\"state\":\"%s\"}", id, state);
    http_send_response_ex(fd, status, "application/json", body, 0, headers);
}

/* The queue is full (or the server allows no queue): 429, Retry-After, a stable code. */
static int send_full(int fd, ApiContext *ctx, const char *headers) {
    int none   = ctx->server_config.limits.download_queue_size == 0;
    int retry  = catalog_jobs_retry_after_s(ctx->catalog.jobs);
    const char *msg = none ? "A download is already running. Try again when it ends."
                           : "The download queue is full. Try again when a download ends.";
    char hdrs[CATALOG_RETRY_HDRS_BUF];
    snprintf(hdrs, sizeof hdrs, "%sRetry-After: %d\r\n", headers ? headers : "", retry);
    http_send_error_code(fd, HTTP_TOO_MANY_REQUESTS, msg,
                         none ? "download_in_flight" : "download_queue_full", hdrs);
    return HTTP_TOO_MANY_REQUESTS;
}

/* The disk check before anything is queued: the bytes still to come for the running and queued
 * downloads count too. 1 when there is room (or it cannot be told). */
static int disk_has_room(ApiContext *ctx, const CatalogJobSpec *spec) {
    unsigned long long avail;
    if (tn_fs_free_bytes(ctx->catalog.models_dir, &avail) != 0) return 1;
    long long need = spec->total_bytes + catalog_jobs_pending_bytes(ctx->catalog.jobs);
    return (double)avail >= (double)need;
}

/* Resolves the request body to a job spec against the catalogue; sends the refusal on failure. */
static int spec_of_request(int fd, const char *body, size_t body_len, CatalogJobSpec *spec,
                           const char *headers) {
    char err[300];
    int status    = HTTP_BAD_REQUEST;
    char *model   = model_of_body(body, body_len);
    const char *m = model;
    Catalog c;
    CatSource src;
    char note[300];
    int rc = -1;
    if (!model) {
        snprintf(err, sizeof(err), "Send {\"model\": \"<id>[:QUANT]\"}");
    } else if (catalog_load(&c, &src, note, sizeof(note)) != 0) {
        status = HTTP_INTERNAL_ERROR;
        snprintf(err, sizeof(err), "The model list could not be loaded");
    } else {
        rc = api_catalog_resolve(&c, m, (long long)tn_get_free_ram(), spec, &status, err,
                                 sizeof(err));
        catalog_free(&c);
    }
    free(model);
    if (rc != 0) http_send_error_ex(fd, status, err, headers);
    return rc == 0 ? 0 : status;
}

/* Starts or queues the job and answers 202 (new), 200 (joined) or the refusal. */
static int start_pull(int fd, ApiContext *ctx, const CatalogJobSpec *spec, const char *headers) {
    char id[CJ_ID_MAX];
    int position = 0;
    int rc       = catalog_jobs_start(ctx->catalog.jobs, ctx->catalog.exe, ctx->catalog.models_dir,
                                      spec, id, &position);
    if (rc == CJ_START_FULL) return send_full(fd, ctx, headers);
    if (rc < 0) {
        http_send_error_ex(fd, HTTP_INTERNAL_ERROR, "The download could not be started", headers);
        return HTTP_INTERNAL_ERROR;
    }
    if (rc == CJ_START_JOINED) {
        send_job(fd, HTTP_OK, id, position > 0 ? "queued" : "running", position, headers);
        return HTTP_OK;
    }
    TN_LOG_INF("api", "[API] catalogue download %s (job %s)\n",
               rc == CJ_START_QUEUED ? "queued" : "started", id);
    send_job(fd, HTTP_ACCEPTED, id, rc == CJ_START_QUEUED ? "queued" : "start", position, headers);
    return HTTP_ACCEPTED;
}

int http_handle_catalog_pull(int fd, const char *body, size_t body_len, const char *content_type,
                             const char *origin, const char *host, ApiContext *ctx,
                             const char *headers) {
    if (!write_guard(fd, ctx, content_type, origin, host, headers)) return HTTP_FORBIDDEN;
    if (!download_available(fd, ctx, headers)) return HTTP_SERVICE_UNAVAILABLE;
    CatalogJobSpec spec;
    int bad = spec_of_request(fd, body, body_len, &spec, headers);
    if (bad) return bad;
    if (!disk_has_room(ctx, &spec)) {
        http_send_error_code(fd, HTTP_INSUFFICIENT_STORAGE,
                             "Not enough free disk space in the models folder for this download "
                             "and the ones before it.",
                             "disk_full", headers);
        return HTTP_INSUFFICIENT_STORAGE;
    }
    return start_pull(fd, ctx, &spec, headers);
}

/* The job id of ?job=, or a 400 sent. */
static int job_param(int fd, const char *query, char *job, size_t n, const char *headers) {
    if (api_catalog_query_value(query, "job", job, n) == 1) return 1;
    http_send_error_ex(fd, HTTP_BAD_REQUEST, "Missing or invalid job", headers);
    return 0;
}

int http_handle_catalog_pull_status(int fd, const char *query, ApiContext *ctx,
                                    const char *headers) {
    char job[CJ_ID_MAX + 8];
    if (api_catalog_query_value(query, "job", job, sizeof(job)) == 0) {
        http_send_json_heap(fd, HTTP_OK, catalog_jobs_list_json(ctx->catalog.jobs), headers);
        return HTTP_OK;
    }
    if (!job_param(fd, query, job, sizeof(job), headers)) return HTTP_BAD_REQUEST;
    char *json = catalog_jobs_status_json(ctx->catalog.jobs, job);
    if (!json) {
        http_send_error_ex(fd, HTTP_NOT_FOUND, "No such download (it may have expired)", headers);
        return HTTP_NOT_FOUND;
    }
    http_send_json_heap(fd, HTTP_OK, json, headers);
    return HTTP_OK;
}

int http_handle_catalog_pull_cancel(int fd, const char *query, const char *origin, const char *host,
                                    ApiContext *ctx, const char *headers) {
    if (!write_guard(fd, ctx, "application/json", origin, host, headers)) return HTTP_FORBIDDEN;
    char job[CJ_ID_MAX + 8];
    if (!job_param(fd, query, job, sizeof(job), headers)) return HTTP_BAD_REQUEST;
    int rc = catalog_jobs_cancel(ctx->catalog.jobs, job);
    if (rc < 0) {
        http_send_error_ex(fd, HTTP_NOT_FOUND, "No such download (it may have expired)", headers);
        return HTTP_NOT_FOUND;
    }
    char *json = catalog_jobs_status_json(ctx->catalog.jobs, job);
    http_send_json_heap(fd, HTTP_OK, json ? json : strdup("{}"), headers);
    return HTTP_OK;
}
