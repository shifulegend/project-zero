#ifndef TN_API_EMBEDDINGS_REQUEST_H
#define TN_API_EMBEDDINGS_REQUEST_H

/* POST /v1/embeddings: the request body (src/api/embeddings_request.c) and the reply
 * (src/api/embeddings_response.c). OpenAI's shape: "input" is a string or an array of strings. */

#include <stddef.h>

#include "api/chat_request.h"
#include "core/error.h"

#define EMBED_MAX_INPUTS 64 /* strings per request, as many as CHAT_MAX_MESSAGES */

typedef struct {
    char model[CHAT_MAX_MODEL_LEN];
    char *inputs[EMBED_MAX_INPUTS]; /* heap strings */
    int n_inputs;
    int base64; /* "encoding_format": "base64" (the openai-python default) instead of "float" */
    /* First field the request asked for that this server does not implement ("dimensions",
     * "encoding_format", "input (token arrays)", ...), a static string; NULL when none. */
    const char *unsupported;
} EmbeddingsRequest;

void embeddings_request_init(EmbeddingsRequest *req);
void embeddings_request_free(EmbeddingsRequest *req);

/* Parses a NUL-terminated JSON body. TN_OK, or TN_ERR_JSON_PARSE / TN_ERR_INVALID_ARGS (no input,
 * more than EMBED_MAX_INPUTS, an input that is empty or longer than CHAT_MAX_CONTENT). */
TernaryError embeddings_request_parse(const char *json_body, EmbeddingsRequest *req);

/* The 400 message for a non-OK embeddings_request_parse() result. */
const char *embeddings_request_error_message(TernaryError err);

/* The reply: `vecs` holds n_inputs vectors of `dim` floats; heap string, NULL on out of memory.
 * `prompt_tokens` feeds usage. */
char *embeddings_format_response(const EmbeddingsRequest *req, const float *vecs, int dim,
                                 const char *model, int prompt_tokens);

#endif /* TN_API_EMBEDDINGS_REQUEST_H */
