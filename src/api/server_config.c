/*
 * Phase 22 — src/api/server_config.c
 * See include/api/server_config.h for responsibility.
 */

#include "api/server_config.h"

#include <stdlib.h>
#include <string.h>

#include "reasoning/best_of.h"

void server_config_init(ServerConfig *sc) {
    if (!sc) return;
    memset(sc, 0, sizeof(*sc));
    sc->ui.web_ui = WEBUI_MODE_AUTO;
    gen_params_default(&sc->gen_defaults);
    sc->limits.max_tokens_limit       = 0; /* 0 = no cap beyond the model context */
    sc->cache.prompt_cache            = 1; /* reuse shared prompt prefixes by default */
    sc->cache.prompt_cache_mb         = 0; /* main.c sets the CLI value (default 256) */
    sc->cache.prompt_cache_min_tokens = 32;
    sc->chat.chat_format              = -1;
    sc->chat.allow_request_template   = 1;
    sc->catalog.refresh               = 1;
    sc->catalog.interval_hours =
        24; /* CAT_DEFAULT_INTERVAL_H, kept here so api stays below catalog */
    sc->search.mcts_max = 64;
    mcts_options_defaults(&sc->search.mcts);
    sc->search.best_of          = 1;
    sc->limits.queue_size       = 8;
    sc->limits.download_queue_size = 3;
    sc->limits.queue_timeout_s  = 120;
    sc->limits.rate_limit       = 20; /* generous for the web UI, stops a flood of cheap calls */
    sc->limits.max_prompt_bytes = 1024 * 1024; /* 1 MiB of message text; 0 = no cap */
    sc->limits.client_timeout_s = 30;          /* a stalled client frees its thread after 30 s */
    sc->limits.max_connections =
        64; /* excess clients get 503 instead of an unbounded thread each */
    sc->limits.parallel       = 1;
    sc->limits.parallel_batch = PZ_PARALLEL_BATCH_DEFAULT;
    sc->search.best_of_max    = BEST_OF_MAX_DEFAULT;
}

int server_config_add_cors_origin(ServerConfig *sc, const char *origin) {
    if (!sc || !origin) return -1;
    if (sc->cors.num_origins >= SERVER_CORS_MAX_ORIGINS) return -1;
    char *copy = strdup(origin);
    if (!copy) return -1;
    sc->cors.origins[sc->cors.num_origins++] = copy;
    return 0;
}

void server_config_free(ServerConfig *sc) {
    if (!sc) return;
    for (int i = 0; i < sc->cors.num_origins; i++) {
        free(sc->cors.origins[i]);
        sc->cors.origins[i] = NULL;
    }
    sc->cors.num_origins = 0;
    free(sc->auth.api_key);
    sc->auth.api_key = NULL;
    free(sc->ui.static_dir);
    sc->ui.static_dir = NULL;
    free(sc->vision.vision_path);
    sc->vision.vision_path = NULL;
    free(sc->vision.proj_path);
    sc->vision.proj_path = NULL;
    free(sc->model_id);
    sc->model_id = NULL;
    free(sc->catalog.url);
    sc->catalog.url = NULL;
    free(sc->ui.ui_title);
    sc->ui.ui_title = NULL;
}
