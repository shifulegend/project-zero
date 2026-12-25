/* Embeddings route (POST /v1/embeddings): the model's own embedder (rag/embedder.h, the one behind
 * --memory-db: mean-pooled final hidden state, L2-normalised) behind OpenAI's request and reply.
 * The embedder runs on the engine, so a request takes every unit and the generation mutex like a
 * cache reset; its RunState is its own and the chat KV is untouched. */

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "api/api_info.h"
#include "api/batch_scheduler.h"
#include "api/embeddings_request.h"
#include "api/gen_queue.h"
#include "api/http_admit.h"
#include "api/http_response.h"
#include "api/http_routes.h"
#include "api/http_status.h"
#include "platform/tn_thread.h"

/* Tokens of `text`, or -1 when it needs more than the embedder's window (EMBEDDER_MAX_SEQ) or
 * cannot be tokenized. Tokenizer lookups are read-only: no engine needed. */
static int embed_token_count(Tokenizer *tok, const char *text) {
    int ids[EMBEDDER_MAX_SEQ + 1];
    int n = tokenizer_encode(tok, text, strlen(text), ids, EMBEDDER_MAX_SEQ + 1);
    return (n <= 0 || n > EMBEDDER_MAX_SEQ) ? -1 : n;
}

/* Every input must fit the window and, with --max-prompt-bytes, the server's cap. Sums the token
 * count into *total. Answers 400 and returns 0 on the first input that does not. */
static int embed_inputs_ok(int fd, const ApiContext *ctx, const EmbeddingsRequest *req, int *total,
                           const char *extra_headers) {
    long cap = ctx->server_config.limits.max_prompt_bytes;
    for (int i = 0; i < req->n_inputs; i++) {
        int n = embed_token_count(ctx->tok, req->inputs[i]);
        if (n < 0 || (cap > 0 && strlen(req->inputs[i]) > (size_t)cap)) {
            char msg[128];
            snprintf(msg, sizeof(msg),
                     "input %d is empty after tokenizing, over this server's prompt cap or longer "
                     "than %d tokens (the embedder's window)",
                     i, EMBEDDER_MAX_SEQ);
            http_send_error_ex(fd, HTTP_BAD_REQUEST, msg, extra_headers);
            return 0;
        }
        *total += n;
    }
    return 1;
}

/* The embedder, created on first use (caller holds the generation mutex). */
static int embed_ensure(ApiContext *ctx) {
    if (ctx->embed.ready) return 1;
    if (embedder_init(&ctx->embed.emb, ctx->cfg) != TN_OK) return 0;
    ctx->embed.emb.state->attn = ctx->run_state->attn; /* the server's attention kernel settings */
    ctx->embed.ready           = 1;
    return 1;
}

/* One vector per input into `vecs`; 0 when one fails, is not finite or the server is stopping. */
static int embed_all(ApiContext *ctx, const EmbeddingsRequest *req, float *vecs) {
    int dim = ctx->cfg->dim;
    for (int i = 0; i < req->n_inputs; i++) {
        float *v = vecs + (size_t)i * (size_t)dim;
        if (!atomic_load(&ctx->running)) return 0;
        if (embedder_generate(&ctx->embed.emb, v, req->inputs[i], ctx->cfg, ctx->weights, ctx->tok,
                              ctx->tp) <= 0)
            return 0;
        for (int j = 0; j < dim; j++)
            if (!isfinite(v[j])) return 0;
    }
    return 1;
}

/* Takes the engine, embeds and releases it. Returns the vectors (heap, n_inputs * dim), or NULL
 * with a 500 / 503 already sent. */
static float *embed_run(int fd, ApiContext *ctx, const EmbeddingsRequest *req,
                        const char *extra_headers) {
    int units = http_engine_units(ctx);
    QueueWaitCtx qw;
    if (!http_admit_units(fd, ctx, units, 0, extra_headers, &qw)) return NULL;
    tn_mutex_lock(&ctx->generation_mutex);
    float *vecs = (float *)calloc((size_t)req->n_inputs * (size_t)ctx->cfg->dim, sizeof(float));
    int ok      = vecs && embed_ensure(ctx) && embed_all(ctx, req, vecs);
    http_release_generation_slot(ctx, units, 1);
    if (ok) return vecs;
    free(vecs);
    int stopping = !atomic_load(&ctx->running);
    http_send_error_ex(fd, stopping ? HTTP_SERVICE_UNAVAILABLE : HTTP_INTERNAL_ERROR,
                       stopping ? "Server is shutting down" : "The embedder failed on this input",
                       extra_headers);
    return NULL;
}

/* Parses the body into `req`; answers 400 itself (a field this server cannot honour included). */
static int embed_parse(int fd, const char *body_start, size_t body_len, EmbeddingsRequest *req,
                       const char *extra_headers) {
    char *body = (char *)malloc(body_len + 1);
    if (!body) {
        http_send_error_ex(fd, HTTP_INTERNAL_ERROR, "OOM", extra_headers);
        return 0;
    }
    memcpy(body, body_start, body_len);
    body[body_len] = '\0';
    embeddings_request_init(req);
    TernaryError err = embeddings_request_parse(body, req);
    free(body);
    if (err == TN_OK && !req->unsupported) return 1;
    char msg[160];
    if (err == TN_OK)
        snprintf(msg, sizeof(msg),
                 "Unsupported parameter: '%s' (this server does not implement it)",
                 req->unsupported);
    http_send_error_ex(fd, HTTP_BAD_REQUEST,
                       err == TN_OK ? msg : embeddings_request_error_message(err), extra_headers);
    embeddings_request_free(req);
    return 0;
}

void http_stop_engine_users(ApiContext *ctx) {
    batch_scheduler_stop(ctx->parallel.sched);
    if (ctx->embed.ready) embedder_free(&ctx->embed.emb);
    ctx->embed.ready = 0;
}

void http_handle_embeddings(int fd, const char *body_start, size_t body_len, ApiContext *ctx,
                            const char *extra_headers) {
    if (!embedder_supported(ctx->weights, ctx->moe_cfg)) {
        http_send_error_ex(fd, HTTP_NOT_IMPLEMENTED,
                           "This model cannot produce embeddings (the embedder covers dense "
                           "transformers only: no MoE, MLA, state-space or Q2_0 models)",
                           extra_headers);
        return;
    }
    EmbeddingsRequest req;
    int tokens = 0;
    if (!embed_parse(fd, body_start, body_len, &req, extra_headers)) return;
    if (!embed_inputs_ok(fd, ctx, &req, &tokens, extra_headers)) {
        embeddings_request_free(&req);
        return;
    }
    float *vecs = embed_run(fd, ctx, &req, extra_headers);
    if (vecs) {
        char *json =
            embeddings_format_response(&req, vecs, ctx->cfg->dim, api_model_id(ctx), tokens);
        free(vecs);
        http_send_json_heap(fd, HTTP_OK, json, extra_headers); /* NULL answers 500 */
    }
    embeddings_request_free(&req);
}
