/* Text completions (POST /v1/completions): what differs from a chat request. The prompt is fed to
 * the model verbatim (BOS + text, as --raw-prompt does), never wrapped in a chat template. */

#include "api/http_completions.h"

#include <string.h>

#include "api/api_info.h"
#include "api/http_response.h"
#include "api/http_status.h"
#include "api/request_params.h"

int completion_request_acceptable(int fd, const ApiContext *ctx, ChatRequest *req,
                                  const char *extra_headers) {
    const char *why = NULL;
    long cap        = ctx->server_config.limits.max_prompt_bytes;
    if (req->tools.json)
        why = "'tools' are supported on /v1/chat/completions only";
    else if (!req->prompt)
        why = "'prompt' must be a string (or an array holding one string)";
    else if (!req->prompt[0])
        why = "'prompt' is empty";
    else if (cap > 0 && strlen(req->prompt) > (size_t)cap)
        why = "The prompt is longer than this server allows (--max-prompt-bytes)";
    if (!why) return 1;
    chat_request_free(req);
    http_send_error_ex(fd, HTTP_BAD_REQUEST, why, extra_headers);
    return 0;
}

void completion_build_prompt(ApiContext *ctx, const ChatRequest *req, GenerationParams *gp,
                             char **prompt) {
    request_params_resolve(req, &ctx->server_config.gen_defaults, api_max_tokens_limit(ctx), gp);
    gp->raw_prompt       = true;
    gp->chat_template    = NULL;
    gp->system_prompt    = NULL;
    gp->assistant_prefix = NULL;
    gp->roles            = NULL;
    gp->contents         = NULL;
    gp->n_messages       = 0;
    *prompt              = req->prompt;
}
