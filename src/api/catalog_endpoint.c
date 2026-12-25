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
#include "catalog/catalog_store.h"
#include "core/log.h"
#include "json/json_dom.h"
#include "memory/free_ram.h"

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

/* ── What a pull request names ───────────────────────────────────────────── */

static int fail(int *status, char *err, size_t errn, int code, const char *msg) {
    *status = code;
    snprintf(err, errn, "%s", msg);
    return -1;
}

static void fill_spec(CatalogJobSpec *spec, const CatModel *m, const CatVariant *v) {
    memset(spec, 0, sizeof(*spec));
    snprintf(spec->ref, sizeof(spec->ref), "%s:%s", m->repo, v->quant);
    snprintf(spec->label, sizeof(spec->label), "%s %s", m->name, v->quant);
    snprintf(spec->file, sizeof(spec->file), "%s", v->file);
    spec->total_bytes = v->bytes;
}

/* A catalogue model whose repository is `repo` and that ships `quant`, or NULL. */
static const CatModel *model_of_repo(const Catalog *c, const char *repo, const char *quant,
                                     const CatVariant **v) {
    for (int f = 0; f < c->n_families; f++)
        for (int i = 0; i < c->families[f].n_models; i++) {
            const CatModel *m = &c->families[f].models[i];
            if (strcmp(m->repo, repo) != 0) continue;
            *v = catalog_find_variant(m, quant);
            if (*v) return m;
        }
    return NULL;
}

/* owner/repo[:quant]: only checked names, so it can become an argument of `pz pull`. */
static int repo_names_ok(const char *head, const char *quant, int *status, char *err, size_t errn) {
    if (!catalog_name_repo_ok(head) || head[0] == '-')
        return fail(status, err, errn, HTTP_BAD_REQUEST,
                    "That is not a model name. Use owner/repo or owner/repo:QUANT.");
    if (quant && !catalog_name_quant_ok(quant))
        return fail(status, err, errn, HTTP_BAD_REQUEST,
                    "That quantisation name has characters it may not have.");
    return 0;
}

static int resolve_repo(const Catalog *c, const char *head, const char *quant, CatalogJobSpec *spec,
                        int *status, char *err, size_t errn) {
    if (repo_names_ok(head, quant, status, err, errn) != 0) return -1;
    const CatVariant *v = NULL;
    const CatModel *m   = quant ? model_of_repo(c, head, quant, &v) : NULL;
    if (m) {
        fill_spec(spec, m, v);
        return 0;
    }
    memset(spec, 0, sizeof(*spec));
    int n = snprintf(spec->ref, sizeof(spec->ref), "%s%s%s", head, quant ? ":" : "",
                     quant ? quant : "");
    if (n < 0 || n >= (int)sizeof(spec->ref))
        return fail(status, err, errn, HTTP_BAD_REQUEST, "That model name is too long.");
    snprintf(spec->label, sizeof(spec->label), "%s", spec->ref);
    return 0;
}

static int resolve_id(const Catalog *c, const char *id, const char *quant, long long free_bytes,
                      CatalogJobSpec *spec, int *status, char *err, size_t errn) {
    const CatModel *m = catalog_find_model(c, id, NULL);
    if (!m)
        return fail(status, err, errn, HTTP_NOT_FOUND,
                    "No model with that id in the catalogue. Pick one from the list, or enter "
                    "owner/repo.");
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
    if (strchr(head, '/')) return resolve_repo(c, head, quant, spec, status, err, errn);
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
    int q = api_catalog_query_value(query, "family", family, sizeof(family));
    if (q < 0) {
        http_send_error_ex(fd, HTTP_BAD_REQUEST, "Invalid family", headers);
        return HTTP_BAD_REQUEST;
    }
    int status = HTTP_OK;
    char *json = api_catalog_json(ctx, q ? family : NULL, &status, err, sizeof(err));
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

static void send_started(int fd, const char *id, const char *headers) {
    char body[96];
    snprintf(body, sizeof(body), "{\"job\":\"%s\"}", id);
    http_send_response_ex(fd, HTTP_ACCEPTED, "application/json", body, 0, headers);
}

static void send_busy(int fd, const char *id, const char *headers) {
    char body[256];
    snprintf(body, sizeof(body),
             "{\"error\":{\"message\":\"A download is already running\",\"type\":"
             "\"invalid_request_error\"},\"job\":\"%s\"}",
             id);
    http_send_response_ex(fd, HTTP_CONFLICT, "application/json", body, 0, headers);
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
        snprintf(err, sizeof(err), "Send {\"model\": \"<id>[:QUANT]\" or \"owner/repo[:quant]\"}");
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

int http_handle_catalog_pull(int fd, const char *body, size_t body_len, const char *content_type,
                             const char *origin, const char *host, ApiContext *ctx,
                             const char *headers) {
    if (!write_guard(fd, ctx, content_type, origin, host, headers)) return HTTP_FORBIDDEN;
    if (!download_available(fd, ctx, headers)) return HTTP_SERVICE_UNAVAILABLE;
    CatalogJobSpec spec;
    int bad = spec_of_request(fd, body, body_len, &spec, headers);
    if (bad) return bad;
    char id[CJ_ID_MAX];
    int rc =
        catalog_jobs_start(ctx->catalog.jobs, ctx->catalog.exe, ctx->catalog.models_dir, &spec, id);
    if (rc == 1) {
        send_busy(fd, id, headers);
        return HTTP_CONFLICT;
    }
    if (rc != 0) {
        http_send_error_ex(fd, HTTP_INTERNAL_ERROR, "The download could not be started", headers);
        return HTTP_INTERNAL_ERROR;
    }
    TN_LOG_INF("api", "[API] catalogue download started (job %s)\n", id);
    send_started(fd, id, headers);
    return HTTP_ACCEPTED;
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
