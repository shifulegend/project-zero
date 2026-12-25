#ifndef TN_API_CHAT_IMAGE_H
#define TN_API_CHAT_IMAGE_H

#include "api/api_server.h"
#include "api/chat_request.h"
#include "reasoning/mcts.h"
#include "transformer/gen_params.h"

/*
 * Image input for a chat request (image_url content parts).
 *
 * Only the newest user message's image is used. Images of earlier user messages are replaced by a
 * text note in their message (CHAT_IMAGE_OLD_NOTE), so a follow-up question after an image turn
 * neither re-encodes the old pictures (about 40 s each) nor leaks their embeddings: the KV cache
 * holds [text before][newest image][text after], rebuilt from the whole history on every request.
 */

/* Shown to the model in place of an image that is not the newest. */
#define CHAT_IMAGE_OLD_NOTE "[An earlier image in this conversation is no longer available.]"

/* Index of the newest user message that carries an image, or -1. */
int chat_image_newest(const ChatRequest *req);

/* Replaces the image of every user message but the newest by CHAT_IMAGE_OLD_NOTE (prepended to its
 * text) and gives an image-only newest message empty text, so it stays in the history. */
void chat_image_prepare(ChatRequest *req);

/* Decodes message `msg`'s data URL and runs the vision pipeline into ctx->run_state's KV cache
 * after `head` (the rendered prompt up to the image; NULL = the image comes first). Returns 1 when
 * the KV cache holds [head][image]; 0 when the image cannot be decoded or encoded, in which case
 * the cache is untouched. The caller holds the engine. */
int chat_image_prefill(ApiContext *ctx, const ChatRequest *req, int msg, const char *head);

/* The message whose image goes into the prompt (the newest one), -1 when there is none or the
 * server has no vision model (the image is then ignored). */
int chat_image_message(const ApiContext *ctx, const ChatRequest *req);

/* Answers 400 and frees the request when its image cannot be served: with best_of / mcts (they
 * re-run generation from one KV state) or with tools. Returns 1 when it answered. */
int chat_image_refused(int fd, const ApiContext *ctx, ChatRequest *req, int best_of,
                       const MctsOptions *mopt, const char *extra_headers);

/* Image input for a rendered prompt: cuts it at the image (the template's own marker, else the
 * start of the message), fills the KV cache with [text before][image] and leaves the text after as
 * the prompt, a continuation. A prompt without a template gets the image in front. Returns 1 to go
 * on (*had_image set when the KV cache was rewritten), 0 when the client has been answered 400 and
 * the slot released; the caller frees what it holds. */
int chat_image_apply(int fd, ApiContext *ctx, const ChatRequest *req, GenerationParams *gp,
                     char **prompt, int *free_prompt, int units, int image_msg,
                     const char *extra_headers, int *had_image);

#endif
