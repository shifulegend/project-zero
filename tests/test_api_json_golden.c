/*
 * tests/test_api_json_golden.c — the JSON documents of GET /v1/models, /v1/config and
 * /v1/prompt-cache (api_models_json, api_config_json, api_prompt_cache_json) over several hundred
 * generated ApiContexts (no context, bare, and every switch the builders read: vision paths,
 * model id, chat format and template, MoE/MLA/recurrent flags, KV type and offload, distributed
 * plan, thread count, search limits and judge, parallel slots, cache budgets and counters), and
 * /v1/update (api_update_json) for services in every state. Host-specific values (SIMD backend,
 * cache sizes, classifier, effective activation numerics, the time of the last update check) are
 * blanked before hashing so the constants hold on any machine. Recorded from the builders before
 * they were split into helpers. PZ_GOLDEN_PRINT=1 prints the current hashes.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "api/api_info.h"
#include "api/server_config.h"
#include "api/update_endpoint.h"
#include "distributed/dist_plan.h"
#include "test_harness.h"
#include "update/update_check.h"

static uint64_t g_hash;
static uint64_t g_rng;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_str(const char *s) {
    mix(s, strlen(s) + 1);
}
static void start(void) {
    g_hash = 0xcbf29ce484222325ull;
    g_rng  = 0x13572468ULL;
}
static uint32_t rnd(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(g_rng >> 33);
}
static int coin(void) {
    return (int)(rnd() & 1);
}

/* Removes `"key":<scalar>` values (up to the next ',' or '}') so host values stay out of the
 * hash. */
static void blank_value(char *json, const char *key) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        p += strlen(pat);
        char *e    = p;
        int in_str = 0;
        while (*e && (in_str || (*e != ',' && *e != '}'))) {
            if (*e == '"' && e[-1] != '\\') in_str = !in_str;
            e++;
        }
        memmove(p, e, strlen(e) + 1);
    }
}

/* Removes the whole member `,"key":<scalar or {object}>`: a field added after the hash was
 * recorded must not change it (the recorded document is the old one; the old fields are what stay
 * byte-identical). */
static void drop_member(char *json, const char *key) {
    char pat[64];
    snprintf(pat, sizeof pat, ",\"%s\":", key);
    char *p;
    while ((p = strstr(json, pat)) != NULL) {
        char *e   = p + strlen(pat);
        int depth = 0;
        while (*e && (depth > 0 || (*e != ',' && *e != '}'))) {
            if (*e == '{') depth++;
            if (*e == '}') depth--;
            e++;
        }
        memmove(p, e, strlen(e) + 1);
    }
}

static void mix_json(char *json) {
    if (!json) {
        mix_str("(null)");
        return;
    }
    static const char *host_keys[] = {"simd",
                                      "effective",
                                      "classifier",
                                      "l1d_bytes",
                                      "l2_bytes",
                                      "l3_bytes",
                                      "source",
                                      "checked_at",
                                      "attention_kernel",
                                      "attention_tile",
                                      "attention_parallel_min_ctx",
                                      "rope_layout"};
    for (size_t i = 0; i < sizeof host_keys / sizeof *host_keys; i++)
        blank_value(json, host_keys[i]);
    drop_member(json, "catalog"); /* 2026-12-25: features.catalog, features.catalog_download */
    drop_member(json, "catalog_download");
    drop_member(json, "download_queue_size"); /* 2026-12-25: issue #150 download queue */
    mix_str(json);
    if (getenv("PZ_GOLDEN_DUMP")) printf("%s\n", json);
    free(json);
}

static ApiContext g_ctx;
static Config g_cfg;
static MoEConfig g_moe;
static Tokenizer g_tok;
static RunState g_rs;
static DistPlan g_dp;
static ThreadPool g_tp;
static char g_title[] = "project-zero";

/* The model side of a generated context: config, MoE flags, tokenizer. */
static void ctx_model(int variant) {
    if (variant % 7 == 0) {
        g_ctx.cfg = NULL;
    } else {
        g_cfg.seq_len     = (int)(rnd() % 3) * 1024;
        g_cfg.vocab_size  = (int)(rnd() % 3) * 16000;
        g_cfg.n_layers    = 4;
        g_cfg.dim         = 64;
        g_cfg.n_heads     = 4;
        g_cfg.n_kv_heads  = 2;
        g_cfg.rope_layout = (int)(rnd() % 2);
        g_ctx.cfg         = &g_cfg;
    }
    if (coin()) {
        g_moe.is_moe          = coin();
        g_moe.mla.enabled     = coin();
        g_moe.has_linear_attn = (rnd() % 4 == 0);
        g_moe.is_ssm          = (rnd() % 5 == 0);
        g_moe.has_qk_norm     = (rnd() % 5 == 0);
        g_ctx.moe_cfg         = &g_moe;
    }
    if (coin()) {
        if (coin()) g_tok.chat_template = (char *)"{{ messages }}";
        g_tok.vocab_size = 0;
        g_ctx.tok        = &g_tok;
    }
}

/* A distributed plan of one to three nodes. */
static void ctx_dist_plan(void) {
    g_dp.n = 1 + (int)(rnd() % 3);
    for (int i = 0; i < g_dp.n; i++) {
        snprintf(g_dp.nodes[i].host, sizeof g_dp.nodes[i].host, "10.0.0.%d", i + 1);
        g_dp.nodes[i].port  = 7000 + i;
        g_dp.nodes[i].start = i * 2;
        g_dp.nodes[i].end   = i * 2 + 2;
    }
    g_rs.dist = &g_dp;
}

/* The run state (KV type, offload, plan) and the thread pool. */
static void ctx_runtime(void) {
    if (coin()) {
        g_rs.kvs.type = (int)(rnd() % 3);
        if (coin()) g_rs.kvs.offload_base = (void *)&g_rs;
        if (coin()) ctx_dist_plan();
        g_ctx.run_state = &g_rs;
    }
    if (coin()) {
        g_tp.num_threads = 1 + (int)(rnd() % 16);
        g_ctx.tp         = &g_tp;
    }
}

/* Model id, vision, chat and search switches. */
static void ctx_switches(ServerConfig *sc) {
    if (coin()) sc->model_id = (char *)"my-model";
    if (coin()) {
        sc->vision.vision_path = (char *)"v.bin";
        if (coin()) sc->vision.proj_path = (char *)"p.bin";
    }
    sc->chat.chat_format            = coin() ? -1 : (int)(rnd() % 6);
    sc->chat.allow_request_template = coin();
    sc->search.best_of_max          = (int)(rnd() % 4);
    sc->search.mcts_max             = (int)(rnd() % 3) * 100;
    if (coin()) {
        sc->search.prm_model = "judge.gguf";
        if (coin()) g_ctx.prm = (struct PrmModel *)&g_rs;
    }
}

/* Limits, cache budget, metrics and numerics. */
static void ctx_limits(ServerConfig *sc) {
    sc->limits.queue_size       = (int)(rnd() % 4);
    sc->limits.rate_limit       = (int)(rnd() % 3) * 30;
    sc->limits.client_timeout_s = (int)(rnd() % 3) * 10;
    sc->limits.max_prompt_bytes = (int)(rnd() % 3) * 4096;
    sc->limits.max_connections  = (int)(rnd() % 3) * 8;
    sc->limits.parallel         = 1 + (int)(rnd() % 4);
    sc->limits.parallel_batch   = (int)(rnd() % 3) * 64;
    sc->limits.max_tokens_limit = (int)(rnd() % 3) * 500;
    sc->cache.prompt_cache_mb   = (int)(rnd() % 3) * 64 - (int)(rnd() % 2);
    sc->cache.prompt_cache      = coin();
    sc->metrics.enabled         = coin();
    sc->numerics.act_quant      = (int)(rnd() % 3);
}

/* Scheduler and cache counters, and the UI title. */
static void ctx_counters(ServerConfig *sc) {
    g_ctx.parallel.slots     = (int)(rnd() % 4);
    g_ctx.parallel.kv_budget = (int)(rnd() % 3) * 1000;
    if (coin()) g_ctx.parallel.note = "one at a time";
    g_ctx.prompt_store.n          = (int)(rnd() % 4);
    g_ctx.prompt_store.bytes_used = rnd() % 100000;
    g_ctx.prompt_store.hits       = rnd() % 50;
    g_ctx.prompt_store.misses     = rnd() % 50;
    g_ctx.prompt_store.evictions  = rnd() % 9;
    g_ctx.prefix_cache.n          = (int)(rnd() % 300);
    if (coin()) {
        sc->ui.ui_title = g_title;
        sc->ui.ui_logo  = (int)(rnd() % 2);
    }
}

/* One generated context; `variant` picks which optional parts exist. */
static ApiContext *make_ctx(int variant) {
    memset(&g_ctx, 0, sizeof g_ctx);
    memset(&g_cfg, 0, sizeof g_cfg);
    memset(&g_moe, 0, sizeof g_moe);
    memset(&g_tok, 0, sizeof g_tok);
    memset(&g_rs, 0, sizeof g_rs);
    memset(&g_dp, 0, sizeof g_dp);
    memset(&g_tp, 0, sizeof g_tp);
    server_config_init(&g_ctx.server_config);
    ctx_model(variant);
    ctx_runtime();
    ctx_switches(&g_ctx.server_config);
    ctx_limits(&g_ctx.server_config);
    ctx_counters(&g_ctx.server_config);
    return &g_ctx;
}

static uint64_t run_context_docs(void) {
    start();
    for (int v = 0; v < 600; v++) {
        ApiContext *ctx = make_ctx(v);
        mix_json(api_models_json(v % 11 == 0 ? NULL : ctx));
        mix_json(api_prompt_cache_json(v % 13 == 0 ? NULL : ctx));
        mix_json(api_config_json(v % 17 == 0 ? NULL : ctx));
    }
    return g_hash;
}

static const char *RELEASES =
    "[{\"tag_name\":\"v0.3.0\",\"html_url\":\"https://example.com/r/0.3.0\","
    "\"published_at\":\"2026-02-01T00:00:00Z\",\"prerelease\":false},"
    "{\"tag_name\":\"v0.4.0-rc.1\",\"html_url\":\"https://example.com/r/0.4.0-rc.1\","
    "\"published_at\":\"2026-03-01T00:00:00Z\",\"prerelease\":true},"
    "{\"tag_name\":\"v0.2.0\",\"html_url\":\"http://example.com/r/0.2.0\",\"draft\":false}]";
static int g_fail;
static volatile int g_release = 1; /* 0 holds a fetch in flight until the test lets it go */
static int fake_fetch(const char *url, int timeout_s, const char *ua, char **body) {
    (void)url;
    (void)timeout_s;
    (void)ua;
    while (!g_release) {
        struct timespec ts = {0, 500000};
        nanosleep(&ts, NULL);
    }
    if (g_fail) return -1;
    *body = strdup(RELEASES);
    return *body ? 0 : -1;
}

/* One JSON read with any check it starts held in flight until the read is done, then reaped. */
static void mix_gated(UpdateService *svc, int force) {
    g_release = 0;
    char *j   = api_update_json(svc, force);
    g_release = 1;
    update_service_wait(svc);
    mix_json(j);
}

static uint64_t run_update(void) {
    start();
    static const char *currents[] = {
        "v0.1.0", "v0.3.0", "v0.3.0-5-gabc1234", "v0.4.0-rc.1", "v1.0.0", "", "junk", "0.2.0"};
    static const char *bases[] = {"https://api.github.com", "https://ghe.corp/api/v3",
                                  "https://api.gitlab.example/", "https://x.y/z"};
    char cache[]               = "/tmp/pz_upd_json_XXXXXX";
    int fd                     = mkstemp(cache);
    if (fd < 0) return 0;
    close(fd);
    for (int i = 0; i < 160; i++) {
        UpdateOptions o;
        update_options_default(&o);
        o.enabled              = (i % 5) != 0;
        o.interval_hours       = (i % 7 == 0) ? 0 : 24;
        o.channel              = i % 3;
        o.force_min_interval_s = 30 + (i % 4) * 30; /* a forced check is rate-limited, not racy */
        snprintf(o.api_base, sizeof o.api_base, "%s", bases[i % 4]);
        if (i % 9 == 0) snprintf(o.repo, sizeof o.repo, "bad repo");
        snprintf(o.cache_path, sizeof o.cache_path, "%s", cache);
        unlink(cache);
        g_fail = (i % 6 == 0);
        UpdateService svc;
        memset(&svc, 0, sizeof svc);
        if (i % 23 == 0) {
            mix_json(api_update_json(&svc, i & 1)); /* unconfigured */
            continue;
        }
        update_service_set_fetcher(&svc, fake_fetch);
        update_service_init(&svc, &o, currents[i % 8]);
        mix_gated(&svc, 0);
        mix_gated(&svc, 0);
        mix_gated(&svc, 1);
        mix_gated(&svc, 0);
    }
    unlink(cache);
    return g_hash;
}

static void check(const char *name, uint64_t got, uint64_t want) {
    if (getenv("PZ_GOLDEN_PRINT")) {
        printf("%s 0x%016llxULL\n", name, (unsigned long long)got);
        return;
    }
    TEST_ASSERT(got == want, name);
}

int main(void) {
    /* The update cases assume checks are allowed; CI=true (set by CI runners) turns them off. */
    unsetenv("CI");
    unsetenv("DO_NOT_TRACK");
    unsetenv("PZ_NO_UPDATE_CHECK");
    check("context_docs", run_context_docs(), 0x47edb55402a8fc79ULL);
    check("update", run_update(), 0x65f6723e26c63a0eULL);
    TEST_SUMMARY();
}
