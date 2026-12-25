#ifndef TN_SSE_STREAM_H
#define TN_SSE_STREAM_H

/*
 * Phase 21 — OpenAI-Compatible API Layer
 * include/api/sse_stream.h
 *
 * Server-Sent Events (SSE) helpers for streaming chat completion tokens
 * over an HTTP connection using the OpenAI streaming response format.
 *
 * Wire format (each token):
 *   data: {"id":"chatcmpl-<id>","object":"chat.completion.chunk","created":<n>,"model":"<m>",
 *           "choices":[{"index":0,"delta":{"content":"<token>"},"finish_reason":null}]}\n\n
 *
 * The first chunk of a stream carries delta {"role":"assistant","content":""}.
 *
 * Final event:
 *   data: {"id":"chatcmpl-<id>","object":"chat.completion.chunk","created":<n>,"model":"<m>",
 *           "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n
 *   data: [DONE]\n\n
 */

#include <stddef.h>

/* What every chunk and response states about itself (OpenAI's chat.completion envelope):
 * the raw request ID (the writers add "chatcmpl-"), the Unix time the request was accepted, and
 * the model ID. `model` may be NULL (written as "local-model"). */
typedef struct {
    const char *id;
    long long created;
    const char *model;
    /* 1 = POST /v1/completions: ids read "cmpl-<id>", the object is "text_completion" and each
     * choice is {"text", "index", "logprobs", "finish_reason"} instead of a message / delta. All
     * the writers below follow it; sse_write_role has no completion form and is not called. */
    int completion;
} SseIdent;

/* The first streamed chunk: delta {"role":"assistant","content":""}, as OpenAI sends before any
 * text. Returns bytes written, or -1 on error. */
int sse_write_role(int fd, const SseIdent *who);

/* Write a streaming token chunk to a file descriptor.
 * token_text: decoded token string (may contain JSON-unsafe characters -
 *             they are escaped before writing).
 * who:        the request's identity (see SseIdent).
 * Returns bytes written, or -1 on error. */
int sse_write_token(int fd, const SseIdent *who, const char *token_text);

/* Write the final event and the [DONE] terminator to fd.
 * Returns bytes written, or -1 on error. */
int sse_write_done(int fd, const SseIdent *who);

/* Write a non-streaming (buffered) chat completion JSON response.
 * Returns bytes written, or -1 on error. */
int sse_write_full_response(int fd, const SseIdent *who, const char *full_text);

/* Builds the same non-streaming chat completion JSON as sse_write_full_response() but returns it
 * as a heap-allocated, NUL-terminated string, so the caller can compute a correct Content-Length
 * before sending any bytes. Caller must free() the result. NULL on allocation failure or invalid
 * arguments. */
char *sse_format_full_response(const SseIdent *who, const char *full_text);

/* Variants carrying the real finish_reason ("stop" | "length" | "cancelled") and token usage
 * (cached_tokens = prompt tokens reused from the prefix cache, as
 * usage.prompt_tokens_details.cached_tokens). The streaming done event also includes a "usage"
 * object (OpenAI's stream_options.include_usage shape). */
int sse_write_done_ex(int fd, const SseIdent *who, const char *finish_reason, int prompt_tokens,
                      int completion_tokens, int cached_tokens);
char *sse_format_full_response_ex(const SseIdent *who, const char *full_text,
                                  const char *finish_reason, int prompt_tokens,
                                  int completion_tokens, int cached_tokens);

/* Writes one streamed chunk whose delta is the JSON object `delta_json` (finish_reason null). */
int sse_write_delta(int fd, const SseIdent *who, const char *delta_json);

/* A non-streaming chat completion whose message is the JSON object `message_json`
 * ({"role":"assistant","content":...,"tool_calls":[...]}); finish_reason and usage as in
 * sse_format_full_response_ex(). Heap string, NULL on out of memory. */
char *sse_format_message_response(const SseIdent *who, const char *message_json,
                                  const char *finish_reason, int prompt_tokens,
                                  int completion_tokens, int cached_tokens);

#endif /* TN_SSE_STREAM_H */
