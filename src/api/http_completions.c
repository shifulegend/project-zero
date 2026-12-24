/* Text completions (POST /v1/completions): what differs from a chat request. The prompt is fed to
 * the model verbatim (BOS + text, as --raw-prompt does), never wrapped in a chat template. */

#include "api/http_completions.h"

#include <string.h>

#include "api/api_info.h"
#include "api/http_response.h"
#include "api/http_status.h"
#include "api/request_params.h"

/* Why a completion request cannot run, or NULL when it can. */
static const char *completion_problem(const ChatRequest *req, long cap) {
    if (req->tools.json) return "'tools' are supported on /v1/chat/completions only";
    if (!req->prompt) return "'prompt' must be a string (or an array holding one string)";
    if (!req->prompt[0]) return "'prompt' is empty";
    if (cap > 0 && strlen(req->prompt) > (size_t)cap)
        return "The prompt is longer than this server allows (--max-prompt-bytes)";
    return NULL;
}

int completion_request_acceptable(int fd, const ApiContext *ctx, ChatRequest *req,
                                  const char *extra_headers) {
    const char *why = completion_problem(req, ctx->server_config.limits.max_prompt_bytes);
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
