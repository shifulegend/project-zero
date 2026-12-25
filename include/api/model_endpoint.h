#ifndef TN_API_MODEL_ENDPOINT_H
#define TN_API_MODEL_ENDPOINT_H

/*
 * api/model_endpoint — POST /v1/models/load and the model state of a server started without
 * --model (api/model_slot.h).
 */

#include <stddef.h>

#include "api/api_server.h"
#include "json/json_write.h"

/* 1 until the server has a model. */
int api_model_pending(const ApiContext *ctx);
/* 503 no_model_loaded / model_loading with Retry-After; returns the status. */
int api_model_send_unavailable(int fd, const ApiContext *ctx, const char *headers);
/* ,"model_state":{phase,name,error} for a server started without --model, else nothing. Call with
 * the slot's lock held while pending. */
void api_model_state_json(JsonBuf *jb, const ApiContext *ctx);
int http_handle_model_load(int fd, const char *body, size_t body_len, const char *content_type,
                           const char *origin, const char *host, ApiContext *ctx,
                           const char *headers);
/* The host's two calls around writing the loaded model into the context (cfg, weights, ...):
 * begin takes the slot's lock; end starts the serving state (slot.on_ready), marks
 * the server ready and releases it. Only from the load callback. */
void api_model_publish_begin(ApiContext *ctx);
void api_model_publish_end(ApiContext *ctx);
/* Waits for a load that is still running (server shutdown: the host frees the model next). */
void api_model_join(ApiContext *ctx);

#endif /* TN_API_MODEL_ENDPOINT_H */
