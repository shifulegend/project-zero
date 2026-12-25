/*
 * api/model_endpoint.c — see api/model_endpoint.h and api/model_slot.h.
 */
#include "api/model_endpoint.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/config_endpoint.h"
#include "api/http_response.h"
#include "api/http_status.h"
#include "catalog/catalog_fit.h"
#include "catalog/catalog_names.h"
#include "catalog/catalog_store.h"
#include "catalog/catalog_view.h"
#include "core/log.h"
#include "json/json_dom.h"
#include "memory/free_ram.h"

#define MODEL_BODY_MAX 1024
#define MODEL_HDRS_BUF 768 /* the connection's extra headers (<= 640) + Retry-After */

int api_model_pending(const ApiContext *ctx) {
    return ctx && atomic_load(&ctx->catalog.slot.phase) != API_MODEL_READY;
}

int api_model_send_unavailable(int fd, const ApiContext *ctx, const char *headers) {
    int loading = atomic_load(&ctx->catalog.slot.phase) == API_MODEL_LOADING;
    char hdrs[MODEL_HDRS_BUF];
    snprintf(hdrs, sizeof hdrs, "%sRetry-After: %d\r\n", headers ? headers : "", loading ? 2 : 30);
    http_send_error_code(fd, HTTP_SERVICE_UNAVAILABLE,
                         loading ? "The model is still loading. Try again in a moment."
                                 : "No model is loaded yet. Pick one in the web UI (Models) or "
                                   "POST /v1/models/load.",
                         loading ? "model_loading" : "no_model_loaded", hdrs);
    return HTTP_SERVICE_UNAVAILABLE;
}

static const char *phase_name(int phase) {
    if (phase == API_MODEL_LOADING) return "loading";
    return phase == API_MODEL_NONE ? "none" : "ready";
}

void api_model_state_json(JsonBuf *jb, const ApiContext *ctx) {
    if (!ctx || !ctx->catalog.slot.load) return;
    const ApiModelSlot *s = &ctx->catalog.slot;
    jb_raw(jb, ",");
    jb_key(jb, "model_state");
    jb_raw(jb, "{");
    jb_key(jb, "phase");
    jb_str(jb, phase_name(atomic_load(&s->phase)));
    jb_raw(jb, ",");
    jb_key(jb, "name");
    jb_str(jb, s->name[0] ? s->name : NULL);
    jb_raw(jb, ",");
    jb_key(jb, "error");
    jb_str(jb, s->error[0] ? s->error : NULL);
    jb_raw(jb, "}");
}

/* ── The load ────────────────────────────────────────────────────────────── */

static void *load_thread(void *arg) {
    ApiContext *ctx               = (ApiContext *)arg;
    ApiModelSlot *s               = &ctx->catalog.slot;
    char err[API_MODEL_ERROR_MAX] = "";
    /* repo and quant are not written again while the phase is loading */
    int rc = s->load(s->data, s->repo, s->quant, err, sizeof(err));
    if (rc == 0) return NULL; /* the host published it: the phase is ready */
    tn_mutex_lock(&s->lock);
    snprintf(s->error, sizeof(s->error), "%s", err[0] ? err : "The model could not be loaded.");
    atomic_store(&s->phase, API_MODEL_NONE);
    tn_mutex_unlock(&s->lock);
    return NULL;
}

typedef struct {
    char name[API_MODEL_NAME_MAX];
    char repo[API_MODEL_NAME_MAX];
    char quant[48];
} LoadPick;

/* "id[:QUANT]" against the catalogue and the models folder: 0, or the status of the refusal that
 * was sent. */
static int pick_model(int fd, const ApiContext *ctx, const char *ref, LoadPick *p,
                      const char *headers) {
    char id[CAT_ID_MAX + 2];
    size_t idn        = strcspn(ref, ":");
    const char *quant = ref[idn] == ':' ? ref + idn + 1 : NULL;
    if (idn == 0 || idn >= sizeof(id) || (quant && !catalog_name_quant_ok(quant))) {
        http_send_error_ex(fd, HTTP_BAD_REQUEST, "That is not a model id or name.", headers);
        return HTTP_BAD_REQUEST;
    }
    memcpy(id, ref, idn);
    id[idn] = '\0';
    Catalog c;
    CatSource src;
    char note[300];
    if (catalog_load(&c, &src, note, sizeof(note)) != 0) {
        http_send_error_ex(fd, HTTP_INTERNAL_ERROR, "The model list could not be loaded", headers);
        return HTTP_INTERNAL_ERROR;
    }
    const CatModel *m = catalog_find_model(&c, id, NULL);
    const CatVariant *v =
        m ? catalog_installed_variant(m, quant, (long long)tn_get_free_ram(),
                                      ctx->catalog.installed, (void *)ctx->catalog.models_dir)
          : NULL;
    int status = 0;
    if (!m) {
        status = HTTP_NOT_FOUND;
        http_send_error_code(fd, status, "No model with that id in the catalogue.", "not_found",
                             headers);
    } else if (!v) {
        status = HTTP_CONFLICT;
        http_send_error_code(fd, status, "That model is not downloaded yet. Download it first.",
                             "not_downloaded", headers);
    } else {
        memset(p, 0, sizeof(*p));
        snprintf(p->name, sizeof(p->name), "%s:%s", m->id, v->quant);
        snprintf(p->repo, sizeof(p->repo), "%s", m->repo);
        snprintf(p->quant, sizeof(p->quant), "%s", v->quant);
    }
    catalog_free(&c);
    return status;
}

static int send_state(int fd, int status, const char *state, const char *headers) {
    char body[48];
    snprintf(body, sizeof(body), "{\"state\":\"%s\"}", state);
    http_send_response_ex(fd, status, "application/json", body, 0, headers);
    return status;
}

static int refuse(int fd, const char *msg, const char *code, const char *headers) {
    http_send_error_code(fd, HTTP_CONFLICT, msg, code, headers);
    return HTTP_CONFLICT;
}

/* Starts the load thread; the previous one (a failed load) is joined first. Lock held. */
static int start_thread(ApiContext *ctx, const LoadPick *p) {
    ApiModelSlot *s = &ctx->catalog.slot;
    if (s->thread_live) tn_thread_join(s->thread); /* it has released the lock already */
    s->thread_live = 0;
    snprintf(s->name, sizeof(s->name), "%s", p->name);
    snprintf(s->repo, sizeof(s->repo), "%s", p->repo);
    snprintf(s->quant, sizeof(s->quant), "%s", p->quant);
    s->error[0] = '\0';
    atomic_store(&s->phase, API_MODEL_LOADING);
    if (tn_thread_create(&s->thread, load_thread, ctx) == 0) {
        s->thread_live = 1;
        return 0;
    }
    atomic_store(&s->phase, API_MODEL_NONE);
    return -1;
}

/* One model per server: what a request for p gets, under the lock. */
static int load_locked(int fd, ApiContext *ctx, const LoadPick *p, const char *headers) {
    ApiModelSlot *s = &ctx->catalog.slot;
    int phase       = atomic_load(&s->phase);
    int same        = strcmp(s->name, p->name) == 0;
    if (phase == API_MODEL_READY)
        return same ? send_state(fd, HTTP_OK, "ready", headers)
                    : refuse(fd, "A model is already loaded. Restart pz to use another one.",
                             "model_already_loaded", headers);
    if (phase == API_MODEL_LOADING)
        return same ? send_state(fd, HTTP_ACCEPTED, "loading", headers)
                    : refuse(fd, "Another model is loading.", "model_loading", headers);
    if (!atomic_load(&ctx->running) || start_thread(ctx, p) != 0) {
        http_send_error_ex(fd, HTTP_SERVICE_UNAVAILABLE, "The model could not be loaded now",
                           headers);
        return HTTP_SERVICE_UNAVAILABLE;
    }
    TN_LOG_INF("api", "[API] loading %s\n", s->name);
    return send_state(fd, HTTP_ACCEPTED, "loading", headers);
}

/* The "model" string of {"model":"..."} copied into out; 0 when there is none that fits. */
static int model_of_body(const char *body, size_t len, char *out, size_t n) {
    if (len == 0 || len > MODEL_BODY_MAX) return 0;
    char text[MODEL_BODY_MAX + 1];
    memcpy(text, body, len);
    text[len]      = '\0';
    JsonNode *root = jd_parse(text);
    const char *m  = jd_str(jd_get(root, "model"));
    int ok         = m && m[0] && strlen(m) < n;
    if (ok) snprintf(out, n, "%s", m);
    jd_free(root);
    return ok;
}

int http_handle_model_load(int fd, const char *body, size_t body_len, const char *content_type,
                           const char *origin, const char *host, ApiContext *ctx,
                           const char *headers) {
    if (!api_config_write_allowed(content_type, origin, host, &ctx->server_config.cors,
                                  ctx->server_config.auth.api_key != NULL)) {
        http_send_error_ex(fd, HTTP_FORBIDDEN,
                           "Load refused: send Content-Type: application/json from the server's "
                           "own origin, or set --api-key and present it",
                           headers);
        return HTTP_FORBIDDEN;
    }
    if (!ctx->catalog.slot.load)
        return refuse(fd, "This server already has its model (--model).", "model_already_loaded",
                      headers);
    char ref[API_MODEL_NAME_MAX];
    if (!model_of_body(body, body_len, ref, sizeof(ref))) {
        http_send_error_ex(fd, HTTP_BAD_REQUEST, "Send {\"model\": \"<id>[:QUANT]\"}", headers);
        return HTTP_BAD_REQUEST;
    }
    LoadPick p;
    int bad = pick_model(fd, ctx, ref, &p, headers);
    if (bad) return bad;
    tn_mutex_lock(&ctx->catalog.slot.lock);
    int status = load_locked(fd, ctx, &p, headers);
    tn_mutex_unlock(&ctx->catalog.slot.lock);
    return status;
}

void api_model_publish_begin(ApiContext *ctx) {
    tn_mutex_lock(&ctx->catalog.slot.lock);
}

void api_model_publish_end(ApiContext *ctx) {
    ctx->catalog.slot.on_ready(ctx); /* prefix cache, --parallel scheduler */
    /* last, after every field: a reader that sees ready skips the lock */
    atomic_store(&ctx->catalog.slot.phase, API_MODEL_READY);
    tn_mutex_unlock(&ctx->catalog.slot.lock);
    TN_OUT_INF("api", "[API] model ready: %s\n", ctx->catalog.slot.name);
}

void api_model_join(ApiContext *ctx) {
    ApiModelSlot *s = &ctx->catalog.slot;
    tn_mutex_lock(&s->lock);
    int live       = s->thread_live;
    s->thread_live = 0;
    tn_mutex_unlock(&s->lock);
    if (!live) return;
    if (atomic_load(&s->phase) == API_MODEL_LOADING)
        TN_LOG_INF("api", "[API] waiting for the model to finish loading...\n");
    tn_thread_join(s->thread);
}
