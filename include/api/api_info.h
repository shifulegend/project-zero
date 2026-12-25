#ifndef TN_API_INFO_H
#define TN_API_INFO_H

/*
 * api_info.h — JSON bodies for the discovery endpoints:
 *   GET /v1/models  — OpenAI model list, plus this engine's model metadata
 *   GET /v1/config  — server-side generation defaults, valid ranges and
 *                     feature flags. The web UI builds every control from
 *                     this response, so nothing in the front end is a
 *                     hardcoded default or limit.
 * Return heap strings (caller frees) or NULL on OOM.
 */

#include "api/api_server.h"
#include "json/json_write.h"

char *api_models_json(const ApiContext *ctx);
char *api_config_json(const ApiContext *ctx);
/* Phase 26 store stats: {enabled, supported, entries, bytes_used, budget_bytes,
 * hits, misses, evictions, live_tokens}. */
char *api_prompt_cache_json(const ApiContext *ctx);

/* Model metadata members (id, architecture, context, ...) shared by /v1/models and /v1/config,
 * and whether image input is configured. */
void api_model_meta(JsonBuf *jb, const ApiContext *ctx);
/* The model ID /v1/models lists and responses name ("local-model" when none is configured). */
const char *api_model_id(const ApiContext *ctx);
int api_vision_enabled(const ApiContext *ctx);
/* The "runtime" member of /v1/config, with a trailing comma (config_runtime_json.c). */
void api_config_runtime(JsonBuf *jb, const ApiContext *ctx);

/* Effective per-request max_tokens cap: server_config.max_tokens_limit when
 * set, else the model context length. */
int api_max_tokens_limit(const ApiContext *ctx);

#endif /* TN_API_INFO_H */
