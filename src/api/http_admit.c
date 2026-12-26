/* Engine admission of the generation routes: the FIFO wait with its streaming keep-alive, and the
 * refusals (shutting down, queue full, timeout). Moved out of http_chat.c unchanged in behaviour
 * when text completions and embeddings needed the same step. */

#include "api/http_admit.h"

#include <stdatomic.h>
#include <stdio.h>

#include "api/gen_queue.h"
#include "api/http_response.h"
#include "api/http_routes.h"
#include "api/http_status.h"
#include "api/net_io.h"

#define HTTP_SSE_EVENT_BUF 224     /* one queue-failure SSE event */
#define HTTP_RETRY_HDRS_BUF 768    /* the connection's extra headers (<= 640) + Retry-After */
#define HTTP_QUEUE_RETRY_AFTER_S 1 /* seconds a refused client should wait before retrying */

/* A failed write means the client left: abandon the wait. */
static int queue_wait_notify(int position, void *userdata) {
    QueueWaitCtx *w = (QueueWaitCtx *)userdata;
    if (!w->stream) return 0;
    if (!w->headers_sent) {
        http_send_response_ex(w->fd, HTTP_OK, "text/event-stream", NULL, 1, w->extra_headers);
        w->headers_sent = 1;
    }
    char line[64];
    int n = snprintf(line, sizeof(line), ": queued %d\n\n", position);
    return net_write_all(w->fd, line, (size_t)n) != 0;
}

/* The client's answer when the queue refused the request: an SSE error event once the stream has
 * begun, else a 429 with a stable `code` and a Retry-After so a client can wait and retry. */
static void refuse_queue_full(const QueueWaitCtx *qw, GenQueueResult qr, const ServerLimits *lim) {
    const char *why  = qr == GEN_QUEUE_TIMEOUT ? "Timed out waiting for the generation queue"
                       : lim->queue_size > 0   ? "Generation queue is full"
                                               : "Another generation is already in flight";
    const char *code = qr == GEN_QUEUE_TIMEOUT ? "queue_timeout"
                       : lim->queue_size > 0   ? "queue_full"
                                               : "generation_in_flight";
    if (!qw->headers_sent) {
        char hdrs[HTTP_RETRY_HDRS_BUF];
        snprintf(hdrs, sizeof hdrs, "%sRetry-After: %d\r\n",
                 qw->extra_headers ? qw->extra_headers : "", HTTP_QUEUE_RETRY_AFTER_S);
        http_send_error_code(qw->fd, HTTP_TOO_MANY_REQUESTS, why, code, hdrs);
        return;
    }
    char ev[HTTP_SSE_EVENT_BUF];
    int n = snprintf(ev, sizeof(ev),
                     "data: {\"error\":{\"message\":\"%s\",\"type\":\"rate_limit_error\","
                     "\"code\":\"%s\"}}\n\n",
                     why, code);
    if (n > 0) (void)net_write_all(qw->fd, ev, (size_t)n); /* peer gone: stream already ended */
}

int http_admit_units(int fd, ApiContext *ctx, int units, int stream, const char *extra_headers,
                     QueueWaitCtx *qw) {
    const ServerLimits *limits_p = &ctx->server_config.limits;
    /* With --parallel N, N batched requests run at once; otherwise one generation at a time. With
     * --queue-size N, up to N requests wait their turn in arrival order (Phase 23 stage 1);
     * with --queue-size 0 a busy server answers 429 immediately (the default is 8 waiting).
     * Unrelated routes (metrics/docs/static/cancel) never touch the queue. */
    *qw               = (QueueWaitCtx){fd, stream ? 1 : 0, 0, extra_headers};
    GenQueueResult qr = gen_queue_acquire_n(
        &ctx->gen_queue, units, limits_p->queue_timeout_s * 1000, queue_wait_notify, qw);
    if (qr == GEN_QUEUE_OK && !atomic_load(&ctx->running)) { /* shutting down: don't start */
        gen_queue_release_n(&ctx->gen_queue, units);
        if (!qw->headers_sent)
            http_send_error_ex(fd, HTTP_SERVICE_UNAVAILABLE, "Server is shutting down",
                               extra_headers);
        return 0;
    }
    if (qr == GEN_QUEUE_OK) return 1;
    if (qr != GEN_QUEUE_ABORTED) refuse_queue_full(qw, qr, limits_p); /* ABORTED: client gone */
    return 0;
}
