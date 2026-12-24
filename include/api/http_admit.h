#ifndef TN_API_HTTP_ADMIT_H
#define TN_API_HTTP_ADMIT_H

/* Admission to the engine for the generation routes (src/api/http_admit.c): waits for units of
 * ctx->gen_queue and answers 429 / 503 itself when they cannot be had. Shared by chat and text
 * completions, and by embeddings, which also run on the engine. */

#include "api/api_server.h"

/* Phase 23 stage 1: while a streaming request waits, the SSE headers go out once and then
 * ": queued <position>" comments (also a keep-alive). */
typedef struct {
    int fd;
    int stream;
    int headers_sent;
    const char *extra_headers;
} QueueWaitCtx;

/* Waits for `units` engine units. Returns 1 once they are held. Otherwise the client has its
 * answer (or is gone), nothing is held, and 0 is returned; the caller frees its own request. */
int http_admit_units(int fd, ApiContext *ctx, int units, int stream, const char *extra_headers,
                     QueueWaitCtx *qw);

#endif /* TN_API_HTTP_ADMIT_H */
