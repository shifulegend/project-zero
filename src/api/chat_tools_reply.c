/*
 * api/chat_tools_reply.c — the reply of a chat request that offers tools.
 * See api/chat_tools_reply.h.
 */

#include "api/chat_tools_reply.h"

#include <stdlib.h>
#include <string.h>

#include "api/http_response.h"
#include "api/http_routes.h"
#include "api/http_status.h"
#include "api/json_write.h"

static void write_call_object(JsonBuf *jb, const ToolCall *c) {
    jb_raw(jb, "{\"id\":");
    jb_str(jb, c->id);
    jb_raw(jb, ",\"type\":\"function\",\"function\":{\"name\":");
    jb_str(jb, c->name);
    jb_raw(jb, ",\"arguments\":");
    jb_str(jb, c->arguments);
    jb_raw(jb, "}}");
}

char *chat_tools_message_json(const ToolReply *r) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"role\":\"assistant\",\"content\":");
    jb_str(&jb, r->content); /* NULL -> null */
    if (r->n > 0) {
        jb_raw(&jb, ",\"tool_calls\":[");
        for (int i = 0; i < r->n; i++) {
            if (i) jb_raw(&jb, ",");
            write_call_object(&jb, &r->calls[i]);
        }
        jb_raw(&jb, "]");
    }
    jb_raw(&jb, "}");
    return jb_finish(&jb);
}

/* The two deltas that announce call `i` and carry its arguments. */
static int write_call_deltas(int fd, const SseIdent *who, const ToolCall *c, int i) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"tool_calls\":[{\"index\":");
    jb_int(&jb, i);
    jb_raw(&jb, ",\"id\":");
    jb_str(&jb, c->id);
    jb_raw(&jb, ",\"type\":\"function\",\"function\":{\"name\":");
    jb_str(&jb, c->name);
    jb_raw(&jb, ",\"arguments\":\"\"}}]}");
    char *first = jb_finish(&jb);
    jb_init(&jb);
    jb_raw(&jb, "{\"tool_calls\":[{\"index\":");
    jb_int(&jb, i);
    jb_raw(&jb, ",\"function\":{\"arguments\":");
    jb_str(&jb, c->arguments);
    jb_raw(&jb, "}}]}");
    char *second = jb_finish(&jb);
    int rc       = first && second ? sse_write_delta(fd, who, first) : -1;
    if (rc >= 0) rc = sse_write_delta(fd, who, second);
    free(first);
    free(second);
    return rc;
}

int chat_tools_write_stream(int fd, const SseIdent *who, const ToolReply *r, const char *finish,
                            const GenerationStats *gstats) {
    if (r->content && sse_write_token(fd, who, r->content) < 0) return -1;
    for (int i = 0; i < r->n; i++)
        if (write_call_deltas(fd, who, &r->calls[i], i) < 0) return -1;
    return sse_write_done_ex(fd, who, finish, gstats->prompt_tokens, gstats->completion_tokens,
                             gstats->cached_tokens);
}

/* Reads the calls out of a finished generation. Only a generation that ended by itself counts:
 * a reply cut off at max_tokens may hold half a call, which stays text. */
static int read_reply(const ChatRequest *req, const StreamState *st, const GenerationStats *gs,
                      ToolReply *r) {
    const char *text = st->accum_buf ? st->accum_buf : "";
    if (gs->finish_reason == GEN_FINISH_STOP)
        return chat_tools_extract(&req->tools, text, st->id, r);
    memset(r, 0, sizeof(*r));
    r->content = strdup(text);
    return 0;
}

void chat_tools_send_result(int fd, ApiContext *ctx, const ChatRequest *req, const StreamState *st,
                            const GenerationStats *gstats, int units, int batched,
                            const char *extra_headers) {
    ToolReply r;
    int calls          = read_reply(req, st, gstats, &r);
    const char *finish = calls ? "tool_calls" : gen_finish_reason_str(gstats->finish_reason);
    const SseIdent who = {st->id, st->created, st->model, 0};
    char *json         = NULL;
    if (!req->output.stream) {
        char *message = chat_tools_message_json(&r);
        json          = message
                            ? sse_format_message_response(&who, message, finish, gstats->prompt_tokens,
                                                          gstats->completion_tokens, gstats->cached_tokens)
                            : NULL;
        free(message);
    }
    http_release_generation_slot(ctx, units, !batched);
    if (req->output.stream)
        (void)chat_tools_write_stream(fd, &who, &r, finish, gstats);
    else if (json)
        http_send_response_ex(fd, HTTP_OK, "application/json", json, 0, extra_headers);
    else
        http_send_error_ex(fd, HTTP_INTERNAL_ERROR, "OOM", extra_headers);
    free(json);
    chat_tools_reply_free(&r);
}
