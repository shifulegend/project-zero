/*
 * tests/test_http_server_golden.c -- start_parallel and api_server_stop of api/http_server.c (the
 * source is included here: the first is static; the public names, the free-RAM probe and the
 * engine-user shutdown are renamed to stubs that record what they saw).
 *  - start_parallel over 480 generated contexts: requested slots, batch rows, free RAM, a model
 *    the scheduler can or cannot serve, a tokenizer or none (create then fails); the text it
 *    prints (captured from stdout), the slots, note and KV budget it leaves, whether a scheduler
 *    was built and the queue capacity are hashed. The constant was recorded from the code before
 *    it was split.
 *  - api_server_stop on a real listening socket and listener thread: a NULL context and a
 *    stopped one are no-ops; a stop wakes and joins the listener, cancels, waits for an
 *    in-flight generation before the engine users are stopped, and waits (bounded) for lingering
 *    connections: finishing ones, a never-ending one with a short and a long client timeout.
 * PZ_GOLDEN_PRINT=1 prints the hash.
 */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "api/api_server.h"
#include "api/batch_scheduler.h"
#include "memory/free_ram.h"
#include "test_harness.h"

#define HASH_START_PARALLEL 0x946670ff3422d425ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_i(long long v) {
    mix(&v, sizeof v);
}

static tn_i64 g_free_ram;
static tn_i64 stub_free_ram(void) {
    return g_free_ram;
}

typedef struct {
    int calls, in_use, waiting, cancelled;
} StopSeen;
static StopSeen g_seen;

static void stub_stop_engine_users(ApiContext *ctx) {
    g_seen.calls++;
    g_seen.in_use    = ctx->gen_queue.in_use;
    g_seen.waiting   = ctx->gen_queue.n_waiting;
    g_seen.cancelled = ctx->cancel.shutdown;
    batch_scheduler_stop(ctx->parallel.sched);
}

#define tn_get_free_ram stub_free_ram
#define http_stop_engine_users stub_stop_engine_users
#define api_context_init under_test_context_init
#define api_server_start under_test_server_start
#define api_server_stop under_test_server_stop
#include "../src/api/http_server.c"

static Config tiny_config(void) {
    Config cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.dim = 16, cfg.hidden_dim = 32, cfg.n_layers = 1, cfg.n_heads = 2, cfg.n_kv_heads = 2;
    cfg.vocab_size = 8, cfg.seq_len = 600, cfg.rms_norm_eps = 1e-5f, cfg.rope_freq_scale = 1.0f;
    return cfg;
}

/* Runs start_parallel with stdout redirected to a file; hashes what it printed. */
static void run_start_parallel(ApiContext *ctx, const char *path) {
    fflush(stdout);
    int saved = dup(1);
    if (!freopen(path, "w", stdout)) return;
    start_parallel(ctx);
    fflush(stdout);
    dup2(saved, 1);
    close(saved);
    clearerr(stdout);
    FILE *in = fopen(path, "r");
    char buf[2048];
    size_t n;
    while (in && (n = fread(buf, 1, sizeof buf, in)) > 0) mix(buf, n);
    if (in) fclose(in);
}

static void case_parallel(const Config *cfg, int want, int rows, int ram_i, int model, int tok_ok,
                          const char *path) {
    static const tn_i64 RAMS[] = {0, 1 << 20, (tn_i64)1 << 28, (tn_i64)1 << 34};
    static TransformerWeights w;
    static Tokenizer tok;
    static RunState rs;
    static MoEConfig moe;
    memset(&moe, 0, sizeof moe);
    if (run_state_alloc(&rs, cfg, 96) != TN_OK) return;
    if (model == 1) rs.dist = (void *)&g_free_ram; /* a remote plan: not served in parallel */
    if (model == 2) moe.is_moe = 1;
    ApiContext ctx;
    under_test_context_init(&ctx, cfg, &w, &rs, model == 2 ? &moe : NULL, tok_ok ? &tok : NULL,
                            NULL);
    ctx.server_config.limits.parallel       = want;
    ctx.server_config.limits.parallel_batch = rows;
    g_free_ram                              = RAMS[ram_i];
    run_start_parallel(&ctx, path);
    mix_i(ctx.parallel.slots), mix_i(ctx.parallel.sched != NULL), mix_i(ctx.parallel.kv_budget);
    mix_i(ctx.parallel.note ? (long long)strlen(ctx.parallel.note) : -1);
    if (ctx.parallel.note) mix(ctx.parallel.note, strlen(ctx.parallel.note));
    mix_i(gen_queue_capacity(&ctx.gen_queue));
    batch_scheduler_destroy(ctx.parallel.sched);
    prefix_cache_free(&ctx.prefix_cache);
    gen_queue_destroy(&ctx.gen_queue);
    run_state_free(&rs);
}

static void parallel_models(const Config *cfg, int want, int rows, const char *path) {
    for (int ram = 0; ram < 4; ram++)
        for (int model = 0; model < 3; model++) {
            case_parallel(cfg, want, rows, ram, model, 0, path);
            case_parallel(cfg, want, rows, ram, model, 1, path);
        }
}

static void test_start_parallel(void) {
    Config cfg = tiny_config();
    char path[64];
    snprintf(path, sizeof path, "/tmp/pz_http_golden_%d", (int)getpid());
    static const int WANTS[] = {-1, 0, 1, 2, 3};
    static const int ROWS[]  = {0, 1, 2, 5};
    for (size_t a = 0; a < sizeof WANTS / sizeof *WANTS; a++)
        for (size_t b = 0; b < sizeof ROWS / sizeof *ROWS; b++)
            parallel_models(&cfg, WANTS[a], ROWS[b], path);
    unlink(path);
    if (getenv("PZ_GOLDEN_PRINT"))
        fprintf(stderr, "start_parallel 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == HASH_START_PARALLEL, "start_parallel matches the recorded hash");
}

/* ── api_server_stop ───────────────────────────────────────────────────────── */
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void sleep_ms(int ms) {
    struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
}

/* A context with a listening socket on an ephemeral loopback port and the real listener thread. */
static void serve(ApiContext *ctx) {
    under_test_context_init(ctx, NULL, NULL, NULL, NULL, NULL, NULL);
    ctx->server_fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family      = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(ctx->server_fd, (struct sockaddr *)&a, sizeof a) != 0) printf("bind failed\n");
    if (listen(ctx->server_fd, 4) != 0) printf("listen failed\n");
    atomic_store(&ctx->running, 1);
    if (start_listener(ctx) != TN_OK) printf("listener failed\n");
}

typedef struct {
    ApiContext *ctx;
    int delay_ms;
    int what; /* 0 release a generation unit, 1 drop a connection */
} Later;

static void *later_fn(void *p) {
    Later *l = (Later *)p;
    sleep_ms(l->delay_ms);
    if (l->what == 0)
        gen_queue_release(&l->ctx->gen_queue);
    else
        atomic_fetch_sub(&l->ctx->active_connections, 1);
    return NULL;
}

static void test_stop_noops(void) {
    under_test_server_stop(NULL);
    ApiContext ctx;
    under_test_context_init(&ctx, NULL, NULL, NULL, NULL, NULL, NULL);
    atomic_store(&ctx.running, 7);
    under_test_server_stop(&ctx); /* server_fd is -1: nothing to stop */
    TEST_ASSERT(atomic_load(&ctx.running) == 7 && g_seen.calls == 0,
                "a stopped server is left alone");
}

static void test_stop_plain(void) {
    ApiContext ctx;
    serve(&ctx);
    g_seen    = (StopSeen){0, 0, 0, 0};
    double t0 = now_ms();
    under_test_server_stop(&ctx);
    TEST_ASSERT(atomic_load(&ctx.running) == 0 && ctx.server_fd == -1 && !ctx.listener_thread,
                "stop clears the running flag, the socket and the listener thread");
    TEST_ASSERT(g_seen.calls == 1 && g_seen.cancelled == 1,
                "engine users stopped once, cancel armed");
    TEST_ASSERT(now_ms() - t0 < 2000, "an idle server stops at once");
    under_test_server_stop(&ctx); /* a second stop is a no-op */
    TEST_ASSERT(g_seen.calls == 1, "stopping twice stops the engine users once");
}

static void test_stop_without_listener(void) {
    ApiContext ctx;
    under_test_context_init(&ctx, NULL, NULL, NULL, NULL, NULL, NULL);
    ctx.server_fd = socket(AF_INET, SOCK_STREAM, 0); /* no listener thread was started */
    atomic_store(&ctx.running, 1);
    under_test_server_stop(&ctx);
    TEST_ASSERT(ctx.server_fd == -1 && atomic_load(&ctx.running) == 0, "stops without a thread");
}

static void test_stop_waits_for_generation(void) {
    ApiContext ctx;
    serve(&ctx);
    g_seen = (StopSeen){0, 0, 0, 0};
    gen_queue_acquire(&ctx.gen_queue, 0, NULL, NULL);
    Later l = {&ctx, 150, 0};
    pthread_t th;
    pthread_create(&th, NULL, later_fn, &l);
    double t0 = now_ms();
    under_test_server_stop(&ctx);
    double dt = now_ms() - t0;
    pthread_join(th, NULL);
    TEST_ASSERT(dt >= 140, "stop waits for the in-flight generation");
    TEST_ASSERT(g_seen.in_use == 0 && g_seen.waiting == 0,
                "engine users stop once the queue is empty");
}

static void test_stop_waits_for_connections(void) {
    ApiContext ctx;
    serve(&ctx);
    g_seen                                    = (StopSeen){0, 0, 0, 0};
    ctx.server_config.limits.client_timeout_s = 0; /* no timeout: the cap is 5 s */
    atomic_store(&ctx.active_connections, 1);
    Later l = {&ctx, 120, 1};
    pthread_t th;
    pthread_create(&th, NULL, later_fn, &l);
    double t0 = now_ms();
    under_test_server_stop(&ctx);
    double dt = now_ms() - t0;
    pthread_join(th, NULL);
    TEST_ASSERT(dt >= 110 && dt < 3000, "stop waits for a connection that finishes");
    TEST_ASSERT(atomic_load(&ctx.active_connections) == 0, "and sees it gone");
}

static double stop_with_stuck_connection(int timeout_s) {
    ApiContext ctx;
    serve(&ctx);
    ctx.server_config.limits.client_timeout_s = timeout_s;
    atomic_store(&ctx.active_connections, 1);
    double t0 = now_ms();
    under_test_server_stop(&ctx);
    double dt = now_ms() - t0;
    TEST_ASSERT(atomic_load(&ctx.active_connections) == 1, "a stuck connection is left behind");
    return dt;
}

static void test_stop_stuck_connection(void) {
    double short_to = stop_with_stuck_connection(1);
    TEST_ASSERT(short_to >= 1400 && short_to < 3500, "client timeout 1 s: waits about 1.5 s");
    double long_to = stop_with_stuck_connection(100);
    TEST_ASSERT(long_to >= 4900 && long_to < 8000, "a long client timeout is capped at 5 s");
}

int main(void) {
    printf("=== http server golden ===\n");
    RUN_TEST(test_start_parallel);
    RUN_TEST(test_stop_noops);
    RUN_TEST(test_stop_plain);
    RUN_TEST(test_stop_without_listener);
    RUN_TEST(test_stop_waits_for_generation);
    RUN_TEST(test_stop_waits_for_connections);
    RUN_TEST(test_stop_stuck_connection);
    TEST_SUMMARY();
}
