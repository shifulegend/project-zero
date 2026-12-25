/*
 * tests/test_configure_server_golden.c — configure_server (cli/session_server.c, static: the
 * source is included here) over 100,000 generated sessions: every command-line field it copies
 * into the server configuration, the PRM / chat-template / vision / limit combinations, and
 * long and short model paths. After each call every field it may have written is hashed (strings
 * by content, pointers by presence), along with the queue limit and the PRM link. Recorded from
 * the function before it was split by topic.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define session_run_server test_unused_session_run_server
#include "../src/cli/session_server.c"
#include "test_harness.h"

#define EXPECTED_HASH 0x662343e667973f8eull /* 2026-12-25: + limits.download_queue_size (#150) */
#define N_CASES 100000

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_bytes(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
#define MIX(x) mix_bytes(&(x), sizeof(x))
static void mix_str(const char *s) {
    unsigned char present = s != NULL;
    mix_bytes(&present, 1);
    if (s) mix_bytes(s, strlen(s) + 1);
}

static uint64_t g_rng = 0x3c6ef372fe94f82bull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static char *pick(const char *const *opts, unsigned n) {
    unsigned i = rnd(n + 1);
    return i == n ? NULL : (char *)opts[i];
}

static const char *const KEYS[]   = {"", "k", "secret-key"};
static const char *const TITLES[] = {"", "My UI", "t"};
static const char *const DIRS[]   = {"/srv/ui", "ui", ""};
static const char *const MODELS[] = {"m.gguf", "/models/a/b.gguf", "dir/", "/x", ""};
static const char *const PATHS[]  = {"v.bin", "/p/q.bin", ""};
static const char *const PRMS[]   = {"prm.gguf", "/m/prm.gguf", "d/"};
static const char *const ORIGS[]  = {"http://a", "*", "https://b:8080"};

static void hash_config(const ApiContext *ctx) {
    const ServerConfig *c = &ctx->server_config;
    MIX(c->cors.enabled);
    MIX(c->cors.num_origins);
    for (int i = 0; i < c->cors.num_origins; i++) mix_str(c->cors.origins[i]);
    mix_str(c->auth.api_key);
    MIX(c->metrics.enabled);
    MIX(c->ui.web_ui);
    mix_str(c->ui.static_dir);
    mix_str(c->ui.ui_title);
    MIX(c->ui.ui_logo);
    mix_str(c->vision.vision_path);
    mix_str(c->vision.proj_path);
    MIX(c->cache);
    MIX(c->limits);
    MIX(c->chat.chat_format);
    MIX(c->chat.allow_request_template);
    MIX(c->chat.allow_config_write);
    mix_str(c->chat.chat_template_source);
    MIX(c->numerics);
    MIX(c->search.best_of);
    MIX(c->search.best_of_max);
    MIX(c->search.mcts);
    MIX(c->search.mcts_max);
    mix_str(c->search.prm_model);
    mix_str(c->model_id);
    MIX(c->gen_defaults.sampler);
    MIX(c->gen_defaults.max_tokens);
    int has_prm = ctx->prm != NULL;
    MIX(has_prm);
    MIX(ctx->gen_queue.max_waiting);
}

static void fill_session(PzSession *ses) {
    CliServer *sv        = &ses->args.server;
    sv->cors_enabled     = rnd(2);
    sv->num_cors_origins = (int)rnd(4);
    for (int i = 0; i < sv->num_cors_origins; i++) sv->cors_origins[i] = (char *)ORIGS[rnd(3)];
    sv->api_key                       = pick(KEYS, 3);
    sv->metrics_enabled               = rnd(2);
    sv->static_dir                    = pick(DIRS, 3);
    sv->web_ui_mode                   = (WebUiMode)rnd(3);
    sv->no_request_template           = rnd(2);
    sv->no_config_write               = rnd(2);
    sv->ui_title                      = pick(TITLES, 3);
    sv->ui_logo                       = (int)rnd(2);
    sv->queue_size                    = (int)rnd(40) - 5;
    sv->queue_timeout_s               = (int)rnd(300);
    sv->rate_limit                    = (int)rnd(50);
    sv->client_timeout_s              = (int)rnd(90);
    sv->max_connections               = (int)rnd(200);
    sv->max_prompt_bytes              = (int)rnd(5) * 1000;
    sv->parallel                      = 1 + (int)rnd(8);
    sv->parallel_batch                = 1 + (int)rnd(256);
    sv->download_queue_size           = (int)rnd(9);
    ses->args.eval.act_quant          = (int)rnd(3);
    ses->args.eval.quality_tolerance  = rnd(100) / 8.0;
    ses->args.eval.self_check_tokens  = (int)rnd(64);
    ses->args.search.mcts_max         = (int)rnd(50);
    ses->args.search.mcts.simulations = (int)rnd(20);
    ses->args.search.prm_path         = pick(PRMS, 3);
    ses->prm.loaded                   = (int)rnd(2) && ses->args.search.prm_path != NULL;
    ses->args.input.model_path        = pick(MODELS, 5);
    if (!ses->args.input.model_path) ses->args.input.model_path = (char *)"x";
    ses->args.input.vision_path            = pick(PATHS, 3);
    ses->args.input.proj_path              = pick(PATHS, 3);
    ses->args.perf.prompt_cache            = rnd(2);
    ses->args.perf.prompt_cache_mb         = (int)rnd(512);
    ses->args.perf.prompt_cache_min_tokens = (int)rnd(64);
    ses->args.sampling.chat_format         = (int)rnd(4) - 1;
    ses->args.sampling.best_of             = 1 + (int)rnd(4);
    ses->args.sampling.best_of_max         = 1 + (int)rnd(8);
    ses->args.sampling.max_tokens_limit    = (int)rnd(5) * 100 - 100;
    ses->args.sampling.temperature         = rnd(20) / 10.0f;
    ses->args.sampling.top_p               = rnd(11) / 10.0f;
    ses->args.sampling.top_k               = (int)rnd(100);
    ses->args.sampling.max_tokens          = (int)rnd(1000);
    ses->p.seq_len                         = 1 + (int)rnd(600);
    static char tmpl[]                     = "t";
    ses->t.chat_template                   = rnd(2) ? tmpl : NULL;
    ses->chat_template_from_file           = (int)rnd(2);
    ses->chat_template_builtin             = (int)rnd(2);
}

static void one_case(void) {
    PzSession *ses = (PzSession *)calloc(1, sizeof(*ses));
    fill_session(ses);
    ApiContext ctx;
    api_context_init(&ctx, &ses->p, &ses->w, ses->s, &ses->mc, &ses->t, ses->tp);
    configure_server(ses, &ctx);
    hash_config(&ctx);
    server_config_free(&ctx.server_config);
    free(ses);
}

static void test_configure_server_golden(void) {
    for (int i = 0; i < N_CASES; i++) one_case();
    printf("hash 0x%016llx\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "server settings match the recorded hash");
}

int main(void) {
    printf("=== configure_server golden ===\n");
    RUN_TEST(test_configure_server_golden);
    TEST_SUMMARY();
}
