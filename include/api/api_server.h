#ifndef TN_API_SERVER_H
#define TN_API_SERVER_H

/*
 * Phase 21 — OpenAI-Compatible API Layer
 * Phase 22 — CORS/auth/metrics/OpenAPI/cancel hardening + concurrency
 *            rearchitecture (per-connection threads + a generation mutex).
 *
 * Public interface for the embedded HTTP API server.
 *
 * Usage (from main.c):
 *   ApiContext ctx;
 *   api_context_init(&ctx, cfg, weights, run_state, moe_cfg, tok, tp);
 *   ctx.server_config = ...;             // optional, set before api_server_start
 *   api_server_start(port, &ctx);        // launches listener thread
 *   // ... main thread blocks or runs REPL ...
 *   api_server_stop(&ctx);
 */

#include <stdatomic.h>

#include "api/model_slot.h"
#include "api/cancel.h"
#include "api/catalog_host.h"
#include "api/gen_queue.h"
#include "api/metrics.h"
#include "api/rate_limit.h"
#include "api/server_config.h"
#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "kv_cache/prefix_cache.h"
#include "platform/tn_thread.h"
#include "rag/embedder.h"
#include "runtime/prompt_store.h"
#include "runtime/run_state.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"
#include "update/update_check.h"

/* The --parallel scheduler (NULL = sequential) and what it ended up running: slots, the KV budget
 * and why fewer slots than requested. */
typedef struct {
    struct BatchScheduler *sched;
    int slots;
    const char *note;
    long long kv_budget;
    int store_ready; /* the prompt store (ApiContext.prompt_store) is initialised */
} ApiParallel;

/* POST /v1/embeddings: the embedder (rag/embedder.h) with its own RunState, created on the
 * first request and freed by api_server_stop(); a server never asked for embeddings pays
 * nothing. */
typedef struct {
    Embedder emb;
    int ready;
} ApiEmbed;

/* ── Inference context passed from main to API handler ──────────────────── */
typedef struct {
    const Config *cfg;
    const TransformerWeights *weights;
    RunState *run_state;
    const MoEConfig *moe_cfg;
    Tokenizer *tok;
    ThreadPool *tp;
    struct PrmModel *prm;  /* Phase 30 judge for "mcts" requests; NULL = self-scored */
    UpdateService *update; /* /v1/update state, owned by the caller; NULL = no update info */

    /* Phase 22: server hardening state. server_config may be populated by
     * the caller (main.c) any time before api_server_start(); the others are
     * initialised internally by api_context_init(). */
    ServerConfig server_config;
    MetricsState metrics;
    CancelState cancel;
    tn_mutex_t config_save_lock; /* serialises load -> change -> save of the config file */
    tn_mutex_t generation_mutex; /* serializes generate_with_callback calls */
    /* Phase 23 stage 1: FIFO admission to the generation slot (max_waiting =
     * --queue-size, default 8; 0 answers 429 when busy). */
    GenQueue gen_queue;
    /* Phase 21.5: which tokens currently sit in run_state's KV cache, so the
     * next request can skip its shared prefix. Allocated lazily by the chat
     * handler (under generation_mutex); process-lifetime like the rest. */
    PrefixCache prefix_cache;
    /* Phase 26: snapshots of several sequences (LRU, byte budget from
     * --prompt-cache-mb). Lazily initialised with prefix_cache. */
    PromptStore prompt_store;
    /* Phase 23 stage 2b: the --parallel scheduler (NULL = sequential) and
     * what it ended up running: slots, and why fewer than requested. */
    ApiParallel parallel;
    ApiEmbed embed;
    /* Model catalogue routes: what the host process provides + the download jobs. */
    ApiCatalogHost catalog;
    /* A server started without --model: the model it is waiting for or loading (issue #153). */
    ApiModelSlot slot;

    /* Server state (filled by api_server_start) */
    int server_fd;                 /* listening socket fd, -1 when stopped */
    void *listener_thread;         /* tn_thread_t, opaque */
    RateLimiter rate_limiter;      /* non-generation routes (--rate-limit) */
    atomic_int active_connections; /* connection threads alive (listener +1, thread exit -1) */
    atomic_ulong request_seq;      /* counter behind generated request IDs */
    atomic_int
        running; /* 1 = running, 0 = stop requested (read by the listener and connection threads) */
} ApiContext;

/* Initialise an ApiContext with all inference state.
 * Does NOT start the server. cfg == NULL: no model yet (set ctx->slot.load before starting). */
void api_context_init(ApiContext *ctx, const Config *cfg, const TransformerWeights *weights,
                      RunState *run_state, const MoEConfig *moe_cfg, Tokenizer *tok,
                      ThreadPool *tp);

/* Start the HTTP listener on the given port.
 * Spawns a background thread; returns immediately.
 * Returns TN_OK on success or an error code. */
TernaryError api_server_start(int port, ApiContext *ctx);

/* Signal the server to stop accepting new connections and
 * wait for the listener thread to exit. */
void api_server_stop(ApiContext *ctx);

#endif /* TN_API_SERVER_H */
