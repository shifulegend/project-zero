/* Chat completions route (POST /v1/chat/completions): parse, wait for engine units, render the
 * prompt, run the generation and write the reply. Split out of http_server.c so each step is a
 * function of its own (acquire units, build prompt, run, send). */

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "api/api_info.h"
#include "api/api_server.h"
#include "api/batch_scheduler.h"
#include "api/cancel.h"
#include "api/chat_compile.h"
#include "api/chat_image.h"
#include "api/chat_request.h"
#include "api/chat_stream.h"
#include "api/chat_tools.h"
#include "api/chat_tools_prompt.h"
#include "api/chat_tools_reply.h"
#include "api/gen_queue.h"
#include "api/http_admit.h"
#include "api/http_completions.h"
#include "api/http_request.h"
#include "api/http_response.h"
#include "api/http_routes.h"
#include "api/http_status.h"
#include "api/metrics.h"
#include "api/net_io.h"
#include "api/request_params.h"
#include "api/sse_stream.h"
#include "core/log.h"
#include "json/json_write.h"
#include "platform/tn_thread.h"
#include "reasoning/best_of.h"
#include "reasoning/mcts.h"
#include "tokenizer/chat_template.h"
#include "transformer/gen_prompt.h"
#include "transformer/generate.h"

#define HTTP_MAX_PROMPT_BYTES (65536) /* compiled prompt size cap */

/* Waits for `units` engine units. Returns 1 once they are held; on any failure the request is
 * freed, the client has its answer, and 0 is returned. */
static int chat_acquire_units(int fd, ApiContext *ctx, ChatRequest *reqp, int units,
                              QueueWaitCtx *qwp, const char *extra_headers) {
    if (http_admit_units(fd, ctx, units, reqp->output.stream, extra_headers, qwp)) return 1;
    chat_request_free(reqp);
    return 0;
}

/* Ends a request that cannot be generated: frees it, releases its slot, answers `status`. */
static int chat_prompt_fail(int fd, ApiContext *ctx, ChatRequest *req, int units, int batched,
                            int status, const char *msg, const char *extra_headers) {
    chat_request_free(req);
    http_release_generation_slot(ctx, units, !batched);
    http_send_error_ex(fd, status, msg, extra_headers);
    return 0;
}

/* A request's own chat_template that does not render, or renders nothing (an unknown tag is
 * skipped silently, so bad syntax ends up here), is the client's mistake: it is answered with 400
 * instead of generating from an empty prompt (issue #138). Renders the real messages once; the
 * model's own template is not checked here. */
static int request_template_renders(const GenerationParams *gp, const Tokenizer *tok) {
    if (!gp->chat_template) return 1;
    int id_ok       = tok->bos_token_id >= 0 && tok->bos_token_id < tok->vocab_size;
    const char *bos = id_ok ? tok->vocab[tok->bos_token_id] : "";
    char *out = gp->messages_json ? chat_template_apply_ex(gp->chat_template, gp->messages_json,
                                                           gp->tools_json, bos, "", 1)
                                  : chat_template_apply(gp->chat_template, gp->roles, gp->contents,
                                                        gp->n_messages, bos, "", 1);
    int ok    = out != NULL && out[0] != '\0'; /* a template that renders nothing is no template */
    free(out);
    return ok;
}

/* GGUF tokenizer or request template: the Jinja template renders the whole conversation
 * (system/user/assistant turns) inside generate(); the history is handed over as roles/contents.
 * 2026-10-18: this used to forward only the last user message, silently dropping all earlier
 * turns and any system message. */
static void chat_collect_messages(const ChatRequest *req, GenerationParams *gp, const char **roles,
                                  const char **contents, char **prompt, int image_msg) {
    int n = 0;
    for (int i = 0; i < req->num_messages && n < CHAT_MAX_MESSAGES; i++) {
        if (!req->messages[i].content) continue;
        if (i == image_msg) gp->image_at = n + 1; /* 1-based, see GenerationParams */
        roles[n]      = req->messages[i].role[0] ? req->messages[i].role : "user";
        contents[n++] = req->messages[i].content;
    }
    gp->roles      = roles;
    gp->contents   = contents;
    gp->n_messages = n;
    *prompt        = (char *)(n > 0 ? contents[n - 1] : "");
}

/* Message text is content, never chat markup (prompt-injection defence, 2026-10-22): neutralise
 * control tokens before the built-in formats wrap it in their own. 0 on out of memory. */
static int chat_neutralize_messages(ChatRequest *req, const Tokenizer *tok) {
    for (int i = 0; i < req->num_messages; i++) {
        if (!req->messages[i].content) continue;
        char *safe = tokenizer_neutralize_control(tok, req->messages[i].content);
        if (!safe) return 0; /* fail closed */
        free(req->messages[i].content);
        req->messages[i].content = safe;
    }
    return 1;
}

/* Legacy tokenizer without a template: compiles all messages into one formatted prompt that the
 * caller frees. Returns the prompt, or NULL with *status / *msg set. */
static char *chat_compile_legacy(ApiContext *ctx, ChatRequest *req, int *status, const char **msg) {
    *status        = HTTP_INTERNAL_ERROR;
    char *compiled = (char *)malloc(HTTP_MAX_PROMPT_BYTES);
    if (!compiled) {
        *msg = "OOM";
        return NULL;
    }
    ChatTemplateType tmpl = ctx->server_config.chat.chat_format >= 0
                                ? (ChatTemplateType)ctx->server_config.chat.chat_format
                                : chat_template_detect_vocab(ctx->tok);
    if (!chat_neutralize_messages(req, ctx->tok)) {
        free(compiled);
        *msg = "OOM";
        return NULL;
    }
    if (chat_compile_prompt(req, tmpl, compiled, HTTP_MAX_PROMPT_BYTES) != TN_OK) {
        free(compiled);
        *msg = "Prompt compilation failed";
        return NULL;
    }
    return compiled;
}

/* Resolves the generation settings and renders the prompt: the GGUF chat template handles the
 * whole history itself (gp->roles/contents), a legacy tokenizer gets a compiled prompt that the
 * caller frees when *free_prompt is set. `roles`/`contents` must outlive `gp`. Returns 1 on
 * success; on failure the slot is released, the client has its answer, and 0 is returned. */
static int chat_build_prompt(int fd, ApiContext *ctx, ChatRequest *req, GenerationParams *gp,
                             const char **roles, const char **contents, int units, int batched,
                             const char *extra_headers, char **prompt, int *free_prompt,
                             ToolsPrompt *tp, int image_msg) {
    /* Server defaults (CLI flags) overlaid with whatever the client sent, clamped to range. */
    request_params_resolve(req, &ctx->server_config.gen_defaults, api_max_tokens_limit(ctx), gp);
    /* Per-request templates only when the operator allows them. */
    if (!ctx->server_config.chat.allow_request_template) gp->chat_template = NULL;
    const char *tmpl =
        gp->chat_template && gp->chat_template[0] ? gp->chat_template : ctx->tok->chat_template;
    if (!chat_tools_prepare(ctx->tok, tmpl, req, gp, tp))
        return chat_prompt_fail(fd, ctx, req, units, batched, HTTP_BAD_REQUEST,
                                "tools: could not add the tool definitions to the prompt",
                                extra_headers);

    if (ctx->tok->chat_template || gp->chat_template) {
        chat_collect_messages(req, gp, roles, contents, prompt, image_msg);
        if (request_template_renders(gp, ctx->tok)) return 1;
        return chat_prompt_fail(fd, ctx, req, units, batched, HTTP_BAD_REQUEST,
                                "chat_template did not render a prompt (check its Jinja syntax)",
                                extra_headers);
    }
    int status      = 0;
    const char *msg = NULL;
    char *compiled  = chat_compile_legacy(ctx, req, &status, &msg);
    if (!compiled)
        return chat_prompt_fail(fd, ctx, req, units, batched, status, msg, extra_headers);
    *prompt      = compiled;
    *free_prompt = 1;
    return 1;
}

/* Runs the generation that matches the request: the parallel scheduler, tree search, best-of-N
 * or the plain loop. Outcome goes to `gstats` and, for the two search modes, `bres` / `mres`. */
/* The text of the last user message with content, or "" (the question the tree search scores). */
static const char *last_user_question(const ChatRequest *req) {
    for (int i = req->num_messages - 1; i >= 0; i--)
        if (req->messages[i].content && strcmp(req->messages[i].role, "user") == 0)
            return req->messages[i].content;
    return "";
}

static void chat_run_generation(ApiContext *ctx, const ChatRequest *req, GenerationParams *gp,
                                char *prompt, int batched, int use_cache, int best_of,
                                const MctsOptions *mopt, StreamState *st, GenerationStats *gstats,
                                BestOfResult *bres, MctsResult *mres) {
    if (batched) {
        batch_scheduler_generate(ctx->parallel.sched, prompt, gp, use_cache,
                                 chat_streaming_token_callback, st);
    } else if (mopt->simulations > 0) {
        const char *question = last_user_question(req);
        if (generate_mcts(ctx->cfg, ctx->weights, ctx->run_state, ctx->moe_cfg, ctx->tok, ctx->tp,
                          prompt, question, gp, mopt, ctx->prm, chat_streaming_token_callback, st,
                          chat_best_of_abort_check, mres) != TN_OK &&
            gstats->completion_tokens == 0)
            gstats->finish_reason = GEN_FINISH_ERROR;
    } else if (best_of > 1) {
        generate_best_of(ctx->cfg, ctx->weights, ctx->run_state, ctx->moe_cfg, ctx->tok, ctx->tp,
                         prompt, gp, best_of, BEST_OF_SCORE_MEAN_LOGPROB,
                         chat_streaming_token_callback, st, chat_best_of_abort_check, bres);
    } else {
        generate_ex(ctx->cfg, ctx->weights, ctx->run_state, ctx->moe_cfg, ctx->tok, ctx->tp, prompt,
                    gp, chat_streaming_token_callback, st);
    }
}

/* Nothing was generated because the prompt could not be prepared (template render or tokenization
 * failed): a non-streaming request is answered 400 instead of with an empty 200 completion.
 * Returns 1 when it answered. */
static int chat_prompt_failed(int fd, ApiContext *ctx, const ChatRequest *req,
                              const GenerationStats *gstats, int units, int batched,
                              const char *extra_headers) {
    if (gstats->finish_reason != GEN_FINISH_ERROR || req->output.stream) return 0;
    http_release_generation_slot(ctx, units, !batched);
    http_send_error_ex(fd, HTTP_BAD_REQUEST, "Prompt could not be tokenized for this model",
                       extra_headers);
    return 1;
}

/* Releases the engine slot and writes the reply (SSE terminator or one JSON body). The slot is
 * freed before the last write: see the 2026-11-11 note below. */
static void chat_send_result(int fd, ApiContext *ctx, const ChatRequest *req, const StreamState *st,
                             const GenerationStats *gstats, int units, int batched, int best_of,
                             const MctsOptions *mopt, const BestOfResult *bres,
                             const MctsResult *mres, const char *extra_headers) {
    const char *finish_reason = gen_finish_reason_str(gstats->finish_reason);
    const SseIdent who        = {st->id, st->created, st->model, st->completion};
    if (chat_prompt_failed(fd, ctx, req, gstats, units, batched, extra_headers)) return;
    if (chat_tools_active(req)) {
        chat_tools_send_result(fd, ctx, req, st, gstats, units, batched, extra_headers);
        return;
    }

    /* Release the engine BEFORE the last write of the response (2026-11-11).
     * Once a client has read the final event / body it may send its next
     * request at once; while the slot was still held at that point, a
     * strictly sequential client got a spurious 429 (no free unit and no
     * --queue-size), and a slow reader held the engine hostage. Nothing
     * below touches engine state: generation has returned (the scheduler
     * marks a job done only after it left its slot), the response is built
     * from request-local buffers (st->accum_buf, gstats, bres, mres), and
     * `finish_reason` is a static string. */
    if (req->output.stream) {
        http_release_generation_slot(ctx, units, !batched);
        sse_write_done_ex(fd, &who, finish_reason, gstats->prompt_tokens, gstats->completion_tokens,
                          gstats->cached_tokens);
    } else {
        /* 2026-07-15: build the JSON body FIRST so Content-Length reflects
         * its real size. The previous code sent "Content-Length: 0" (NULL
         * body) and only then wrote the actual JSON via a second write() —
         * conformant HTTP clients stop reading at 0 bytes and never see it. */
        const char *text = st->accum_buf ? st->accum_buf : "";
        char *json = sse_format_full_response_ex(&who, text, finish_reason, gstats->prompt_tokens,
                                                 gstats->completion_tokens, gstats->cached_tokens);
        if (json && mopt->simulations > 0)
            json = chat_append_mcts_json(json, mres);
        else if (json && best_of > 1)
            json = chat_append_best_of_json(json, bres);
        http_release_generation_slot(ctx, units, !batched);
        if (json)
            http_send_response_ex(fd, HTTP_OK, "application/json", json, 0, extra_headers);
        else
            http_send_error_ex(fd, HTTP_INTERNAL_ERROR, "OOM", extra_headers);
        free(json);
    }
}

/* A parsed request needs at least one message and, with --max-prompt-bytes, message text within
 * the server's cap; otherwise it is answered with 400 and freed. Returns 1 when it may go on. */
static int chat_request_acceptable(int fd, const ApiContext *ctx, ChatRequest *req,
                                   const char *extra_headers) {
    if (req->num_messages == 0) {
        chat_request_free(req);
        http_send_error_ex(fd, HTTP_BAD_REQUEST, "No messages in request", extra_headers);
        return 0;
    }
    long cap = ctx->server_config.limits.max_prompt_bytes;
    if (cap <= 0) return 1;
    size_t text_bytes = 0;
    for (int mi = 0; mi < req->num_messages; mi++)
        if (req->messages[mi].content) text_bytes += strlen(req->messages[mi].content);
    if (text_bytes <= (size_t)cap) return 1;
    chat_request_free(req);
    http_send_error_ex(fd, HTTP_BAD_REQUEST,
                       "Messages are longer than this server allows (--max-prompt-bytes)",
                       extra_headers);
    return 0;
}

/* Copies the body, parses it into `req` and answers 500/400 itself on failure.
 * Parsing touches no shared state, so the request's own settings (stream) are known while it
 * waits for the slot. Returns 1 when `req` is ready (the caller frees it). */
static int chat_parse_body(int fd, const char *body_start, size_t body_len, ChatRequest *req,
                           const char *extra_headers) {
    char *body = (char *)malloc(body_len + 1);
    if (!body) {
        http_send_error_ex(fd, HTTP_INTERNAL_ERROR, "OOM", extra_headers);
        return 0;
    }
    memcpy(body, body_start, body_len);
    body[body_len] = '\0';
    chat_request_init(req);
    TernaryError parse_err = chat_request_parse(body, req);
    free(body);
    if (parse_err == TN_OK && !req->unsupported) return 1;
    const char *bad = parse_err == TN_OK ? NULL : chat_request_error_text(req, parse_err);
    char msg[160];
    if (parse_err == TN_OK)
        snprintf(msg, sizeof(msg),
                 "Unsupported parameter: '%s' (this server does not implement it)",
                 req->unsupported);
    http_send_error_ex(fd, HTTP_BAD_REQUEST, bad ? bad : msg, extra_headers);
    chat_request_free(req);
    return 0;
}

static int chat_vision_configured(const ApiContext *ctx) {
    return ctx->server_config.vision.vision_path && ctx->server_config.vision.proj_path;
}

/* Takes the engine for requests that cannot share it (everything but batched plain chat): the
 * generation mutex (uncontended, the queue granted the engine) and a fresh KV position 0, since
 * every request is a conversation rendered from its full history (2026-10-18: a stale image
 * prefix leaked into later text requests). */
static void chat_take_engine(ApiContext *ctx) {
    tn_mutex_lock(&ctx->generation_mutex);
    ctx->run_state->current_pos = 0;
}

/* Phase 21.5: reuse the KV prefix shared with the previous request unless disabled server-wide
 * (--prompt-cache off) or for this request. Only the exclusive path owns the KV to reuse. */
static void chat_setup_prefix_cache(ApiContext *ctx, GenerationParams *gp, int had_image,
                                    int use_cache) {
    if (had_image) prefix_cache_reset(&ctx->prefix_cache); /* vision prefill rewrote KV */
    if (use_cache && ctx->prefix_cache.tokens) {
        gp->prefix_cache = &ctx->prefix_cache;
        gp->prompt_store = &ctx->prompt_store;
    } else
        prefix_cache_reset(&ctx->prefix_cache); /* KV is about to be overwritten */
}

/* Streaming state of one request; the public ID is the "chatcmpl-<id>" (completions: "cmpl-<id>")
 * string the client sees. */
static void chat_init_stream(StreamState *st, int fd, ApiContext *ctx, const ChatRequest *req,
                             const char *id, int completion) {
    memset(st, 0, sizeof(*st));
    st->conn_fd      = fd;
    st->is_streaming = req->output.stream;
    st->cancel       = &ctx->cancel;
    st->created      = (long long)time(NULL);
    st->model        = api_model_id(ctx);
    snprintf(st->id, sizeof(st->id), "%s", id);
    st->completion = completion;
    snprintf(st->public_id, sizeof(st->public_id), "%s%s", completion ? "cmpl-" : "chatcmpl-", id);
}

/* Phase 30: best-of-N, the request's value or the server default, kept within 1..best_of_max. */
static int chat_resolve_best_of(const ChatRequest *req, const ServerSearch *search) {
    int best_of = (req->set_mask & CHAT_SET_BEST_OF) ? req->search.best_of : search->best_of;
    if (best_of < 1) best_of = 1;
    if (best_of > search->best_of_max) best_of = search->best_of_max;
    return best_of;
}

/* Prefix reuse for this request: its own "cache_prompt", else the server-wide setting. */
static int chat_resolve_use_cache(const ApiContext *ctx, const ChatRequest *req) {
    return (req->set_mask & CHAT_SET_CACHE_PROMPT) ? req->cache_prompt
                                                   : ctx->server_config.cache.prompt_cache;
}

/* Phase 23 stage 2b: plain chat requests share the engine through the parallel scheduler (one
 * unit each); best-of, tree search and image input need all of it. */
static int chat_is_batched(const ApiContext *ctx, int best_of, const MctsOptions *mopt,
                           int wants_image) {
    return ctx->parallel.sched && best_of <= 1 && mopt->simulations <= 0 && !wants_image;
}

/* Decides how the request runs (scheduler slot or the whole engine), waits for its units and, for
 * the exclusive path, takes the engine. Returns 0 when the client has been answered already. */
static int chat_admit(int fd, ApiContext *ctx, ChatRequest *req, int best_of,
                      const MctsOptions *mopt, const char *extra_headers, QueueWaitCtx *qw,
                      int *batched, int *units) {
    chat_image_prepare(req);
    int has_image = chat_image_newest(req) >= 0;
    if (has_image && chat_image_refused(fd, ctx, req, best_of, mopt, extra_headers)) return 0;
    int wants_image = chat_vision_configured(ctx) && has_image;
    *batched        = chat_is_batched(ctx, best_of, mopt, wants_image);
    *units          = *batched ? 1 : http_engine_units(ctx);
    if (!chat_acquire_units(fd, ctx, req, *units, qw, extra_headers)) return 0;
    if (*batched && has_image && !chat_vision_configured(ctx))
        TN_LOG_INF("vision", "[vision] image_url provided but server has no --vision/--proj "
                             "configured; ignoring image\n");
    if (!*batched) chat_take_engine(ctx);
    return 1;
}

/* Opens the reply stream: the state, the SSE headers (unless the queue wait sent them) and, for
 * chat, the role chunk. A completion stream has no role chunk. */
static void gen_open_stream(int fd, ApiContext *ctx, const ChatRequest *req, StreamState *st,
                            const QueueWaitCtx *qw, int completion, const char *extra_headers) {
    char id[32];
    http_new_id(&ctx->request_seq, id, sizeof(id));
    chat_init_stream(st, fd, ctx, req, id, completion);
    if (!req->output.stream) return;
    if (!qw->headers_sent) /* SSE headers go out before generation starts */
        http_send_response_ex(fd, HTTP_OK, "text/event-stream", NULL, 1, extra_headers);
    if (completion) return;
    const SseIdent who = {st->id, st->created, st->model, 0};
    (void)sse_write_role(fd, &who); /* a gone client shows on the first token write */
}

/* A parsed, acceptable request holding its engine units: builds the prompt, runs the generation
 * and answers. Frees the request. */
static void gen_run_request(int fd, ApiContext *ctx, ChatRequest *req, int completion, int best_of,
                            const MctsOptions *mopt, const QueueWaitCtx *qw, int batched, int units,
                            const char *extra_headers) {
    char *prompt    = NULL;
    int free_prompt = 0;
    GenerationParams gp;
    ToolsPrompt tools_prompt;
    memset(&tools_prompt, 0, sizeof(tools_prompt));
    const char *roles[CHAT_MAX_MESSAGES];
    const char *contents[CHAT_MAX_MESSAGES];
    int had_image = 0;
    int image_msg = (completion || batched) ? -1 : chat_image_message(ctx, req);
    if (completion)
        completion_build_prompt(ctx, req, &gp, &prompt);
    else if (!chat_build_prompt(fd, ctx, req, &gp, roles, contents, units, batched, extra_headers,
                                &prompt, &free_prompt, &tools_prompt, image_msg)) {
        chat_tools_prompt_free(&tools_prompt);
        return;
    }
    if (!chat_image_apply(fd, ctx, req, &gp, &prompt, &free_prompt, units, image_msg, extra_headers,
                          &had_image)) {
        if (free_prompt) free(prompt);
        chat_tools_prompt_free(&tools_prompt);
        chat_request_free(req);
        return;
    }

    StreamState st;
    gen_open_stream(fd, ctx, req, &st, qw, completion, extra_headers);
    if (chat_tools_active(req)) st.is_streaming = 0; /* buffered: a call is known only when whole */
    /* Register under public_id: what the client will send back to
     * POST /v1/chat/completions/cancel. */
    cancel_registry_begin(&ctx->cancel, st.public_id);
    int use_cache = chat_resolve_use_cache(ctx, req);
    if (!batched) chat_setup_prefix_cache(ctx, &gp, had_image, use_cache);

    GenerationStats gstats;
    memset(&gstats, 0, sizeof(gstats));
    gp.stats = &gstats;
    BestOfResult bres;
    memset(&bres, 0, sizeof(bres));
    MctsResult mres;
    memset(&mres, 0, sizeof(mres));
    chat_run_generation(ctx, req, &gp, prompt, batched, use_cache, best_of, mopt, &st, &gstats,
                        &bres, &mres);
    cancel_registry_end(&ctx->cancel, st.public_id);
    metrics_add_tokens(&ctx->metrics, st.tokens_emitted);

    chat_send_result(fd, ctx, req, &st, &gstats, units, batched, best_of, mopt, &bres, &mres,
                     extra_headers);

    free(st.accum_buf);
    if (free_prompt) free(prompt);
    chat_tools_prompt_free(&tools_prompt);
    chat_request_free(req);
}

/* Both generation routes: parse, check, wait for the engine, generate. `completion` selects POST
 * /v1/completions (raw "prompt", text_completion replies) over POST /v1/chat/completions. */
static void gen_route(int fd, const char *body_start, size_t body_len, ApiContext *ctx,
                      const char *extra_headers, int completion) {
    const ServerSearch *search_p = &ctx->server_config.search;
    ChatRequest req;
    if (!chat_parse_body(fd, body_start, body_len, &req, extra_headers)) return;
    if (completion ? !completion_request_acceptable(fd, ctx, &req, extra_headers)
                   : !chat_request_acceptable(fd, ctx, &req, extra_headers))
        return;

    /* Phase 30: best-of-N (server default --best-of, capped by --best-of-max)
     * and step-level tree search (server --mcts*, request "mcts"). */
    int best_of = chat_resolve_best_of(&req, search_p);
    MctsOptions mopt;
    request_mcts_resolve(&req, &search_p->mcts, search_p->mcts_max, &mopt);
    int batched, units;
    QueueWaitCtx qw;
    if (!chat_admit(fd, ctx, &req, best_of, &mopt, extra_headers, &qw, &batched, &units)) return;
    gen_run_request(fd, ctx, &req, completion, best_of, &mopt, &qw, batched, units, extra_headers);
}

void http_handle_chat_completions(int fd, const char *body_start, size_t body_len, ApiContext *ctx,
                                  const char *extra_headers) {
    gen_route(fd, body_start, body_len, ctx, extra_headers, 0);
}

void http_handle_completions(int fd, const char *body_start, size_t body_len, ApiContext *ctx,
                             const char *extra_headers) {
    gen_route(fd, body_start, body_len, ctx, extra_headers, 1);
}
