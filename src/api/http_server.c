/*
 * Phase 21 — OpenAI-Compatible API Layer
 * Phase 22 — CORS/auth/metrics/OpenAPI/cancel hardening + concurrency
 *            rearchitecture
 * src/api/http_server.c
 *
 * Minimal POSIX HTTP/1.1 server using only standard system calls (socket,
 * bind, listen, accept, read, write).  No external dependencies beyond
 * what the rest of the engine already uses.
 *
 * Supported routes
 * ────────────────
 *   GET  /v1/models                       → JSON model list (+ model metadata)
 *   GET  /v1/config                       → Server generation defaults, valid
 *                                            ranges and feature flags (drives
 *                                            every web UI control)
 *   POST /v1/config/defaults              → Phase 40.3 save one default to the
 *                                            `pz config` file (next start)
 *   POST /v1/watermark/detect             → Phase 33 watermark z-score for text
 *   POST /v1/selfcheck                    → accuracy probe of the loaded model and settings
 *   GET  /v1/prompt_cache                 → Phase 26 prompt-cache stats
 *   POST /v1/prompt_cache/clear           → drop all cached prompt snapshots
 *   GET  /v1/update                       → Phase 38 update-check state (notify only)
 *   POST /v1/update/check                 → re-check now (rate-limited)
 *   POST /v1/chat/completions             → Chat completion (streaming + non-streaming;
 *                                            image_url content parts run the vision
 *                                            pipeline when --vision/--proj are set)
 *   POST /v1/chat/completions/cancel      → Cancel the in-flight generation
 *   POST /v1/completions                  → Text completion of a raw prompt (streaming + not)
 *   POST /v1/embeddings                   → Embedding vectors from the model's embedder
 *   GET  /health                          → {"status":"ok"} (never gated by auth)
 *   GET  /metrics                         → Prometheus text exposition (if --metrics)
 *   GET  /docs                            → Hand-rolled API docs page
 *   GET  /openapi.json                    → Static OpenAPI 3.0 description
 *   GET  / and files under /assets/        → Web chat UI (Phase 22.2, unless --web-ui off)
 *   OPTIONS *                             → CORS preflight (if --cors)
 *
 * Threading model (Phase 22)
 * ───────────────────────────
 * The listener thread calls accept() in a loop and spawns a detached
 * per-connection thread for each accepted socket, so static/metrics/docs/
 * cancel requests are never blocked behind an in-flight generation. Only
 * one generate_with_callback() call may run at a time — routes that
 * generate take the slot through ctx->gen_queue (Phase 23 stage 1): 429
 * immediately when busy with --queue-size 0, or (the default, 8 waiting) wait in FIFO order
 * (--queue-size N); generation_mutex is then locked uncontended.
 *
 * Security notes
 * ──────────────
 *   • Listens only on 127.0.0.1 (loopback) by default — not exposed to LAN.
 *   • Request body size is capped at HTTP_MAX_BODY_BYTES.
 *   • Buffer overflows are guarded with explicit size checks.
 *   • CORS and API-key auth are both OFF by default (opt-in via --cors /
 *     --api-key) so existing loopback workflows are unaffected.
 */

/* _GNU_SOURCE for strcasestr / strncasecmp on Linux —
 * defined before any system header to take effect. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "api/api_info.h"
#include "api/api_server.h"
#include "api/auth.h"
#include "api/batch_scheduler.h"
#include "api/cancel.h"
#include "api/catalog_jobs.h"
#include "api/chat_compile.h"
#include "api/chat_image.h"
#include "api/chat_request.h"
#include "api/config_endpoint.h"
#include "api/cors.h"
#include "api/data_url.h"
#include "api/gen_queue.h"
#include "api/http_connection.h"
#include "api/http_headers.h"
#include "api/http_request.h"
#include "api/http_response.h"
#include "api/http_routes.h"
#include "api/http_status.h"
#include "api/metrics.h"
#include "api/model_endpoint.h"
#include "api/net_io.h"
#include "api/openapi.h"
#include "api/rate_limit.h"
#include "api/request_params.h"
#include "api/selfcheck_endpoint.h"
#include "api/sse_stream.h"
#include "api/static_assets.h"
#include "api/update_endpoint.h"
#include "api/watermark_endpoint.h"
#include "core/debug.h"
#include "core/log.h"
#include "json/json_write.h"
#include "kv_cache/kv_strategy.h"
#include "multimodal/vision_pipeline.h"
#include "platform/tn_socket.h"
#include "platform/tn_sys.h"
#include "platform/tn_thread.h"
#include "reasoning/best_of.h"
#include "reasoning/mcts.h"
#include "transformer/generate.h"

/* ── Tuning constants ────────────────────────────────────────────────────── */
#define HTTP_BACKLOG 16

/* Fixed buffer capacities (bytes). Each is the size of one stack/static array below. */
#define HTTP_EXTRA_HDRS_BUF 640 /* CORS headers + X-Request-ID added to a response */
#define HTTP_RETRY_HDRS_BUF (HTTP_EXTRA_HDRS_BUF + 128) /* extra headers + Retry-After */
#define HTTP_BUSY_REPLY_BUF 320 /* complete 503 reply to a refused connection */

/* ── Per-connection thread trampoline (Phase 22 concurrency rearchitecture) ── */

typedef struct {
    int conn_fd;
    ApiContext *ctx;
} ConnArgs;

static void *connection_thread_fn(void *arg) {
    ConnArgs *ca = (ConnArgs *)arg;
    metrics_connection_opened(&ca->ctx->metrics);
    api_handle_connection(ca->conn_fd, ca->ctx);
    metrics_connection_closed(&ca->ctx->metrics);
    atomic_fetch_sub(&ca->ctx->active_connections, 1);
    free(ca);
    return NULL;
}

/* ── Listener thread ─────────────────────────────────────────────────────── */

/* Bound the work a client can hold: a read/write timeout so a stalled (slowloris) peer cannot
 * pin its thread forever, and a connection cap so a flood cannot spawn unbounded threads. 0
 * disables either. Returns 0 after refusing the connection (503) when the cap is reached. */
static int admit_connection(ApiContext *ctx, int conn_fd) {
    if (ctx->server_config.limits.client_timeout_s > 0) {
        tn_socket_set_timeouts(conn_fd, ctx->server_config.limits.client_timeout_s);
    }
    int cap = ctx->server_config.limits.max_connections;
    if (cap <= 0 || atomic_load(&ctx->active_connections) < cap) return 1;
    static const char body[] =
        "{\"error\":{\"message\":\"Too many open connections\",\"type\":\"server_error\"}}";
    char busy[HTTP_BUSY_REPLY_BUF];
    int bn = snprintf(busy, sizeof(busy),
                      "HTTP/1.1 503 Service Unavailable\r\n"
                      "Content-Type: application/json\r\n"
                      "Retry-After: 1\r\n"
                      "Connection: close\r\n"
                      "Content-Length: %zu\r\n\r\n%s",
                      sizeof(body) - 1, body);
    if (bn > 0) (void)net_write_all(conn_fd, busy, (size_t)bn);
    tn_socket_close(conn_fd);
    return 0;
}

/* Hands the connection to its own detached thread; closes it when that is not possible. */
static void spawn_connection(ApiContext *ctx, int conn_fd) {
    ConnArgs *ca = (ConnArgs *)malloc(sizeof(ConnArgs));
    if (!ca) {
        tn_socket_close(conn_fd);
        return;
    }
    ca->conn_fd = conn_fd;
    ca->ctx     = ctx;
    tn_thread_t tid;
    atomic_fetch_add(&ctx->active_connections, 1);
    if (tn_thread_create(&tid, connection_thread_fn, ca) != 0) {
        atomic_fetch_sub(&ctx->active_connections, 1);
        tn_socket_close(conn_fd);
        free(ca);
        return;
    }
    tn_thread_detach(tid);
}

static void *listener_thread_fn(void *arg) {
    ApiContext *ctx = (ApiContext *)arg;
    /* api_server_stop() sets ctx->server_fd = -1 after joining this thread; read it once,
     * here (ordered after api_server_start by pthread_create). */
    const int listen_fd = ctx->server_fd;

    while (atomic_load(&ctx->running)) {
        uint32_t client_addr = 0;
        int conn_fd          = tn_socket_accept(listen_fd, &client_addr);
        if (conn_fd < 0) {
            if (!atomic_load(&ctx->running)) break;
            continue;
        }
        if (g_tn_verbose) {
            /* The last octet is masked: the log names the network, not the client. */
            char peer[18]; /* "255.255.255.x" and a NUL fit with room to spare */
            net_format_peer_masked(&client_addr, peer, sizeof(peer));
            TN_LOG_INF("api", "[API] Connection from %s\n", peer);
        }
        if (admit_connection(ctx, conn_fd)) spawn_connection(ctx, conn_fd);
    }
    return NULL;
}

/* ── Public API ──────────────────────────────────────────────────────────── */

static void start_parallel(ApiContext *ctx);
static void serving_model_start(void *arg);

void api_context_init(ApiContext *ctx, const Config *cfg, const TransformerWeights *weights,
                      RunState *run_state, const MoEConfig *moe_cfg, Tokenizer *tok,
                      ThreadPool *tp) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    ctx->cfg       = cfg;
    ctx->weights   = weights;
    ctx->run_state = run_state;
    ctx->moe_cfg   = moe_cfg;
    ctx->tok       = tok;
    ctx->tp        = tp;
    ctx->server_fd = -1;
    atomic_store(&ctx->running, 0);
    server_config_init(&ctx->server_config);
    metrics_init(&ctx->metrics);
    cancel_state_init(&ctx->cancel);
    tn_mutex_init(&ctx->generation_mutex);
    tn_mutex_init(&ctx->config_save_lock);
    tn_mutex_init(&ctx->catalog.slot.lock);
    ctx->catalog.slot.on_ready = serving_model_start;
    if (!cfg) atomic_store(&ctx->catalog.slot.phase, API_MODEL_NONE);
    gen_queue_init(&ctx->gen_queue, 0);
}

/* Closes the listening socket after a failed start. */
static void close_listener(ApiContext *ctx) {
    tn_socket_close(ctx->server_fd);
    ctx->server_fd = -1;
}

/* Creates the TCP socket and binds it to loopback only (not exposed to the network). */
static TernaryError open_listen_socket(int port, ApiContext *ctx) {
    ctx->server_fd = tn_tcp_socket();
    if (ctx->server_fd < 0) return TN_ERR_SOCKET_CREATE;

    /* Allow immediate reuse of the port after restart */
    tn_socket_set_reuseaddr(ctx->server_fd);

    if (tn_socket_bind_ipv4(ctx->server_fd, port, 1) != 0) { /* 127.0.0.1 */
        close_listener(ctx);
        return TN_ERR_SOCKET_BIND;
    }
    if (tn_socket_listen(ctx->server_fd, HTTP_BACKLOG) != 0) {
        close_listener(ctx);
        return TN_ERR_SOCKET_LISTEN;
    }
    return TN_OK;
}

/* What needs the model (prefix cache, --parallel): at the start, or from slot.on_ready. */
static void serving_model_start(void *arg) {
    ApiContext *ctx = (ApiContext *)arg;
    if (!ctx->prefix_cache.tokens && ctx->run_state)
        prefix_cache_init(&ctx->prefix_cache, ctx->run_state->max_seq_len);
    start_parallel(ctx);
}

/* Phase 21.5 / 26: the live prefix record and snapshot store exist for the server's lifetime (the
 * parallel scheduler's slot 0 shares them); then the scheduler (with a model) and the rate
 * limiter start. */
static void init_serving_state(ApiContext *ctx) {
    if (!ctx->parallel.store_ready) {
        prompt_store_init(&ctx->prompt_store,
                          (size_t)(ctx->server_config.cache.prompt_cache_mb > 0
                                       ? ctx->server_config.cache.prompt_cache_mb
                                       : 0) *
                              1024u * 1024u,
                          ctx->server_config.cache.prompt_cache_min_tokens);
        ctx->parallel.store_ready = 1;
    }
    if (atomic_load(&ctx->catalog.slot.phase) == API_MODEL_READY) serving_model_start(ctx);
    rate_limit_init(&ctx->rate_limiter, (double)ctx->server_config.limits.rate_limit,
                    2.0 * (double)ctx->server_config.limits.rate_limit);
    atomic_store(&ctx->running, 1);
}

/* Spawns the listener thread; on failure the listening socket is closed and the server marked
 * stopped. */
static TernaryError start_listener(ApiContext *ctx) {
    tn_thread_t *tid = (tn_thread_t *)malloc(sizeof(tn_thread_t));
    if (tid && tn_thread_create(tid, listener_thread_fn, ctx) == 0) {
        ctx->listener_thread = tid;
        return TN_OK;
    }
    free(tid);
    close_listener(ctx);
    atomic_store(&ctx->running, 0);
    return TN_ERR_THREAD_CREATE;
}

static void print_no_model(int port, const ApiContext *ctx) {
    if (atomic_load(&ctx->catalog.slot.phase) == API_MODEL_READY) return;
    if (ctx->server_config.ui.web_ui != WEBUI_MODE_OFF)
        TN_OUT_INF("api",
                   "[API] No model loaded. Open http://127.0.0.1:%d/ and pick one under "
                   "Models.\n",
                   port);
    else
        TN_OUT_INF("api", "[API] No model loaded. POST /v1/models/load to load one.\n");
}

static void print_endpoints(int port, const ApiContext *ctx) {
    TN_OUT_INF("api", "[API] Server listening on http://127.0.0.1:%d\n", port);
    TN_OUT_INF("api", "[API] Endpoints:\n");
    TN_OUT_INF("api", "[API]   GET  http://127.0.0.1:%d/v1/models\n", port);
    TN_OUT_INF("api", "[API]   POST http://127.0.0.1:%d/v1/chat/completions\n", port);
    TN_OUT_INF("api", "[API]   POST http://127.0.0.1:%d/v1/chat/completions/cancel\n", port);
    TN_OUT_INF("api", "[API]   POST http://127.0.0.1:%d/v1/completions\n", port);
    TN_OUT_INF("api", "[API]   POST http://127.0.0.1:%d/v1/embeddings\n", port);
    TN_OUT_INF("api", "[API]   GET  http://127.0.0.1:%d/health\n", port);
    TN_OUT_INF("api", "[API]   GET  http://127.0.0.1:%d/docs\n", port);
    if (ctx->server_config.ui.web_ui != WEBUI_MODE_OFF)
        TN_OUT_INF("api", "[API]   GET  http://127.0.0.1:%d/  (web chat UI%s)\n", port,
                   ctx->server_config.ui.static_dir ? ", served from disk" : "");
    if (ctx->server_config.metrics.enabled)
        TN_OUT_INF("api", "[API]   GET  http://127.0.0.1:%d/metrics\n", port);
    if (ctx->server_config.cors.enabled)
        TN_OUT_INF("api", "[API]   CORS enabled (%d allowed origin%s)\n",
                   ctx->server_config.cors.num_origins,
                   ctx->server_config.cors.num_origins == 1 ? "" : "s");
    if (ctx->server_config.auth.api_key)
        TN_OUT_INF("api", "[API]   Auth enabled (Authorization: Bearer <key> required)\n");
    print_no_model(port, ctx);
}

TernaryError api_server_start(int port, ApiContext *ctx) {
    if (!ctx) return TN_ERR_INVALID_ARGS;

    /* 2026-07-15: without this, any client that disconnects mid-response
     * (e.g. a short curl --max-time, or a browser navigating away during
     * streaming) delivers SIGPIPE to write()/send() on that socket, whose
     * default disposition kills the WHOLE process — not just the one
     * connection. Standard for any long-running socket server. */
    tn_net_ignore_sigpipe();

    if (tn_net_init() != 0) return TN_ERR_SOCKET_CREATE;
    TernaryError err = open_listen_socket(port, ctx);
    if (err != TN_OK) return err;
    init_serving_state(ctx);
    ctx->catalog.jobs = catalog_jobs_new(); /* NULL: downloads answer 503, the rest works */
    err               = start_listener(ctx);
    if (err != TN_OK) {
        catalog_jobs_free(ctx->catalog.jobs);
        ctx->catalog.jobs = NULL;
        return err;
    }
    print_endpoints(port, ctx);
    return TN_OK;
}

/* Builds the scheduler for `want` slots. All slots share one KV pool: the context's, or
 * --kv-ram-fraction of free memory if that is larger. */
static void start_scheduler(ApiContext *ctx, int want) {
    int rows = ctx->server_config.limits.parallel_batch;
    if (rows < want) rows = want; /* every slot needs a row per step */
    const KVStrategyOptions *kv = &ctx->server_config.kv;
    long long budget = kv_strategy_budget_tokens(ctx->cfg, ctx->moe_cfg, tn_get_free_ram(), kv);
    if (budget < ctx->run_state->max_seq_len) budget = ctx->run_state->max_seq_len;
    BatchSchedulerOptions o = {want, rows, budget, kv};
    ctx->parallel.sched =
        batch_scheduler_create(ctx->cfg, ctx->weights, ctx->run_state, &ctx->prefix_cache,
                               &ctx->prompt_store, ctx->moe_cfg, ctx->tok, ctx->tp, &o);
    if (!ctx->parallel.sched) {
        ctx->parallel.note = "could not allocate the parallel slots (out of memory?)";
        return;
    }
    ctx->parallel.slots     = want;
    ctx->parallel.kv_budget = budget;
}

static void print_parallel(const ApiContext *ctx) {
    TN_OUT_INF("api", "[API] Parallel: %d request%s at once%s%s%s\n", ctx->parallel.slots,
               ctx->parallel.slots == 1 ? "" : "s", ctx->parallel.note ? " — " : "",
               ctx->parallel.note ? ctx->parallel.note : "",
               ctx->parallel.note ? "" : " (batched)");
}

/* Phase 23 stage 2b: --parallel N > 1 starts the batch scheduler when the
 * model can run batched; otherwise (or if it cannot be set up) the server
 * stays sequential and /v1/config says why. */
static void start_parallel(ApiContext *ctx) {
    int want        = ctx->server_config.limits.parallel;
    int store_ready = ctx->parallel.store_ready; /* not the scheduler's: survives the reset */
    ctx->parallel =
        (ApiParallel){NULL, 1, NULL, 0, store_ready}; /* sched, slots, note, kv, store */
    if (want > 1 && !batch_scheduler_supported(ctx->weights, ctx->moe_cfg, ctx->run_state))
        ctx->parallel.note = "this model architecture runs one request at a time "
                             "(batched serving covers dense attention models)";
    else if (want > 1)
        start_scheduler(ctx, want);
    gen_queue_set_capacity(&ctx->gen_queue, ctx->parallel.slots);
    if (want > 1) print_parallel(ctx);
}

/* Poll interval of the shutdown waits. */
static void shutdown_nap(void) {
    tn_sleep_ms(10);
}

/* Wake the blocking accept() in listener_thread_fn and join the thread. close() alone is
 * *not* reliable here: POSIX explicitly leaves "another thread blocked
 * in accept() on an fd this thread closes" unspecified, and in practice
 * on Linux a bare close() from a different thread frequently does not
 * unblock a concurrent accept() at all — confirmed by this exact hang
 * the first time api_server_stop() became reachable (previously dead
 * code, since main()'s pause() had no signal handler installed and so
 * never returned). shutdown(SHUT_RDWR) first reliably makes the
 * blocked accept() return (ECONNABORTED/EINVAL, both handled by the
 * `if (!atomic_load(&ctx->running)) break;` check in the listener) before the fd is closed. */
static void stop_listener(ApiContext *ctx) {
    tn_socket_shutdown(ctx->server_fd);
    tn_socket_close(ctx->server_fd);
    if (ctx->listener_thread) {
        tn_thread_join(*(tn_thread_t *)ctx->listener_thread);
        free(ctx->listener_thread);
        ctx->listener_thread = NULL;
    }
    /* After the join: the listener reads server_fd once at start-up, and a stop right after the
     * start used to write -1 while it was still doing so (a data race, found by TSan). */
    ctx->server_fd = -1;
}

/* Generations still running would read the model main() frees next: cancel them all (also any
 * that start from here on) and wait until the queue is empty. 2026-10-22: before, an in-flight
 * request kept generating on freed weights at exit. */
static void wait_generations_done(ApiContext *ctx) {
    cancel_registry_shutdown(&ctx->cancel);
    for (int waited_ms = 0;
         gen_queue_in_use(&ctx->gen_queue) > 0 || gen_queue_waiting(&ctx->gen_queue) > 0;
         waited_ms += 10) {
        if (waited_ms == 2000)
            TN_LOG_INF("api", "[API] waiting for in-flight generations to stop...\n");
        shutdown_nap();
    }
}

/* Slack added to the client timeout before the connection drain gives up (ms). */
#define CONN_DRAIN_SLACK_MS 500

/* Longest wait for the connection threads (ms): the client timeout plus slack, never more than
 * 5 s, and 5 s too when no timeout is set. */
static int connection_drain_cap_ms(const ApiContext *ctx) {
    int cap_ms = ctx->server_config.limits.client_timeout_s > 0
                     ? ctx->server_config.limits.client_timeout_s * 1000 + CONN_DRAIN_SLACK_MS
                     : 0;
    return (cap_ms > 5000 || cap_ms == 0) ? 5000 : cap_ms;
}

/* Drain the detached connection threads: wait (bounded) until every one
 * has finished. An idle client is dropped by its read timeout
 * (--client-timeout), so the wait ends within that time; the cap keeps a
 * long timeout from delaying exit more than a few seconds. */
static void wait_connections_drained(ApiContext *ctx) {
    int cap_ms    = connection_drain_cap_ms(ctx);
    int waited_ms = 0;
    while (atomic_load(&ctx->active_connections) > 0 && waited_ms < cap_ms) {
        shutdown_nap();
        waited_ms += 10;
    }
    int left = atomic_load(&ctx->active_connections);
    if (left > 0)
        TN_LOG_INF("api", "[API] %d connection(s) still open after %d ms; exiting anyway\n", left,
                   cap_ms);
}

/* A running catalogue download is a child process: end it with the server (its .part file stays,
 * so the next pull resumes). The table is freed only when no connection can still use it. */
static void stop_catalog_jobs(ApiContext *ctx) {
    catalog_jobs_stop(ctx->catalog.jobs);
    if (atomic_load(&ctx->active_connections) > 0) return;
    catalog_jobs_free(ctx->catalog.jobs);
    ctx->catalog.jobs = NULL;
}

void api_server_stop(ApiContext *ctx) {
    if (!ctx || ctx->server_fd < 0) return;
    atomic_store(&ctx->running, 0);
    stop_listener(ctx);
    api_model_join(ctx); /* a model still loading: it publishes before anything is torn down */
    wait_generations_done(ctx);
    http_stop_engine_users(ctx); /* the queue is empty: no generation, no embedding */
    wait_connections_drained(ctx);
    stop_catalog_jobs(ctx);
    /* server_config/cancel/generation_mutex are still not freed here: a
     * connection that outlived the wait above may reference them, so these
     * small, process-lifetime resources are left for the OS to reclaim at
     * exit rather than risking a use-after-free. */
}
