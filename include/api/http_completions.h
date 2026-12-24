#ifndef TN_API_HTTP_COMPLETIONS_H
#define TN_API_HTTP_COMPLETIONS_H

/* The two steps of POST /v1/completions that differ from chat (src/api/http_completions.c): the
 * request check and the prompt. The rest of the route is the chat pipeline of http_chat.c. */

#include "api/api_server.h"
#include "api/chat_request.h"
#include "transformer/gen_params.h"

/* A completion request needs a non-empty "prompt" (a string, or an array holding one string)
 * within --max-prompt-bytes; otherwise it is answered with 400 and freed. Returns 1 when it may
 * go on. */
int completion_request_acceptable(int fd, const ApiContext *ctx, ChatRequest *req,
                                  const char *extra_headers);

/* Resolves the generation settings (server defaults overlaid with the request) for a raw prompt:
 * no chat template, no system prompt, no assistant prefix; the model continues the text as given.
 * `*prompt` borrows req->prompt. */
void completion_build_prompt(ApiContext *ctx, const ChatRequest *req, GenerationParams *gp,
                             char **prompt);

#endif /* TN_API_HTTP_COMPLETIONS_H */
