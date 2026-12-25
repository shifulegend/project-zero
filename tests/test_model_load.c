/* A server started without --model (issue #153): what it answers before a model, how
 * POST /v1/models/load picks and refuses, and what it answers once the load published. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "api/api_server.h"
#include "api/http_connection.h"
#include "api/model_endpoint.h"
#include "catalog/catalog_store.h"
#include "test_harness.h"

#define REPLY_MAX (64 * 1024)

static char g_reply[REPLY_MAX];

/* Sends one request through the connection handler and keeps the reply in g_reply. */
static const char *request(ApiContext *ctx, const char *method, const char *path,
                           const char *body) {
    int sv[2];
    char req[2048];
    g_reply[0] = '\0';
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return g_reply;
    int n = snprintf(req, sizeof(req),
                     "%s %s HTTP/1.1\r\nHost: localhost:80\r\nOrigin: http://localhost:80\r\n"
                     "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                     method, path, strlen(body), body);
    if (write(sv[0], req, (size_t)n) == n) {
        api_handle_connection(sv[1], ctx); /* closes sv[1] */
        size_t got = 0;
        ssize_t r;
        while (got + 1 < sizeof(g_reply) &&
               (r = read(sv[0], g_reply + got, sizeof(g_reply) - 1 - got)) > 0)
            got += (size_t)r;
        g_reply[got] = '\0';
    }
    close(sv[0]);
    return g_reply;
}

static int has(const char *reply, const char *text) {
    return strstr(reply, text) != NULL;
}

/* The host: nothing is on disk except what g_have says, and a load publishes no weights. */
static int g_have;
static int g_fail_load;
static char g_loaded[128];

static int fake_installed(const CatModel *m, const CatVariant *v, void *dir) {
    (void)v;
    (void)dir;
    return g_have && strcmp(m->id, "smollm2-135m") == 0;
}

static int fake_load(void *data, const char *repo, const char *quant, char *err, size_t errn) {
    ApiContext *ctx = (ApiContext *)data;
    if (g_fail_load) {
        snprintf(err, errn, "no such file");
        return -1;
    }
    snprintf(g_loaded, sizeof(g_loaded), "%s %s", repo, quant);
    api_model_publish_begin(ctx);
    api_model_publish_end(ctx);
    return 0;
}

static void test_before_a_model(ApiContext *ctx) {
    const char *r = request(ctx, "GET", "/v1/models", "");
    TEST_ASSERT(has(r, "\"data\":[]"), "no model is listed");
    r = request(ctx, "GET", "/v1/config", "");
    TEST_ASSERT(has(r, "\"model\":null"), "config has no model");
    TEST_ASSERT(has(r, "\"model_state\":{\"phase\":\"none\""), "config says none");
    r = request(ctx, "GET", "/health", "");
    TEST_ASSERT(has(r, "200 OK"), "health answers");
    static const char *const k_engine[] = {"/v1/chat/completions", "/v1/completions",
                                           "/v1/embeddings",       "/v1/selfcheck",
                                           "/v1/watermark/detect", "/v1/prompt_cache/clear"};
    for (size_t i = 0; i < sizeof(k_engine) / sizeof(k_engine[0]); i++) {
        r = request(ctx, "POST", k_engine[i], "{}");
        TEST_ASSERT(has(r, "503") && has(r, "no_model_loaded") && has(r, "Retry-After"),
                    k_engine[i]);
    }
}

static void test_refusals(ApiContext *ctx) {
    const char *r = request(ctx, "POST", "/v1/models/load", "{}");
    TEST_ASSERT(has(r, "400"), "a body without a model");
    r = request(ctx, "POST", "/v1/models/load", "{\"model\":\"no-such-model\"}");
    TEST_ASSERT(has(r, "404"), "an unknown id");
    r = request(ctx, "POST", "/v1/models/load", "{\"model\":\"smollm2-135m\"}");
    TEST_ASSERT(has(r, "409") && has(r, "not_downloaded"), "a model that is not on disk");
}

/* Waits for the load thread, as api_server_stop() does. */
static void test_failed_then_loaded(ApiContext *ctx) {
    g_have        = 1;
    g_fail_load   = 1;
    const char *r = request(ctx, "POST", "/v1/models/load", "{\"model\":\"smollm2-135m\"}");
    TEST_ASSERT(has(r, "202") && has(r, "loading"), "a load is accepted");
    api_model_join(ctx);
    r = request(ctx, "GET", "/v1/config", "");
    TEST_ASSERT(has(r, "\"phase\":\"none\"") && has(r, "no such file"), "a failed load says why");
    g_fail_load = 0;
    r           = request(ctx, "POST", "/v1/models/load", "{\"model\":\"smollm2-135m\"}");
    TEST_ASSERT(has(r, "202"), "and can be tried again");
    api_model_join(ctx);
    TEST_ASSERT(strstr(g_loaded, "SmolLM2-135M") != NULL, "the host got the repository");
    r = request(ctx, "GET", "/v1/config", "");
    TEST_ASSERT(has(r, "\"phase\":\"ready\""), "ready once published");
    TEST_ASSERT(!has(r, "\"model\":null"), "config has the model");
    r = request(ctx, "POST", "/v1/models/load", "{\"model\":\"smollm2-135m\"}");
    TEST_ASSERT(has(r, "200 OK") && has(r, "ready"), "the same model again");
    r = request(ctx, "POST", "/v1/models/load", "{\"model\":\"smollm2-135m:F16\"}");
    TEST_ASSERT(has(r, "200 OK") || has(r, "model_already_loaded"), "one model per server");
}

int main(void) {
    static ApiContext ctx;
    api_context_init(&ctx, NULL, NULL, NULL, NULL, NULL, NULL);
    ctx.slot.load         = fake_load;
    ctx.slot.data         = &ctx;
    ctx.catalog.installed = fake_installed;
    snprintf(ctx.catalog.models_dir, sizeof(ctx.catalog.models_dir), "/nonexistent");
    atomic_store(&ctx.running, 1);

    test_before_a_model(&ctx);
    test_refusals(&ctx);
    test_failed_then_loaded(&ctx);
    TEST_SUMMARY();
}
