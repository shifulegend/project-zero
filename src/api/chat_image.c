/*
 * src/api/chat_image.c
 *
 * Image upload for a chat request: decodes the newest user message's image_url data URL and runs
 * the vision pipeline into the engine's KV cache, mirroring the CLI's --image handling.
 * Split out of http_server.c; the temp file is written by tn_write_temp_file().
 */

#include "api/chat_image.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/chat_tools.h"
#include "api/data_url.h"
#include "api/http_admit.h"
#include "api/http_response.h"
#include "api/http_routes.h"
#include "api/http_status.h"
#include "core/fs_util.h"
#include "core/log.h"
#include "multimodal/vision_pipeline.h"
#include "platform/tn_fs.h"
#include "transformer/gen_prompt.h"

/* Decodes a data: URL into a fresh temp file; the path is written to tmp_path (which must hold
 * "/tmp/pz-vision-upload-XXXXXX"). Returns 1 on success, 0 after logging why not (the file is
 * removed again on a failed write). */
static int write_image_temp_file(const char *data_url, char *tmp_path) {
    unsigned char *img_bytes = NULL;
    size_t img_len           = 0;
    if (data_url_decode(data_url, &img_bytes, &img_len) != TN_OK) {
        TN_LOG_ERR("vision", "[vision] failed to decode image_url data\n");
        return 0;
    }
    int rc = tn_write_temp_file(tmp_path, img_bytes, img_len);
    free(img_bytes);
    if (rc == -1)
        TN_LOG_ERR("vision", "[vision] failed to create temp file for uploaded image\n");
    else if (rc != 0)
        TN_LOG_ERR("vision", "[vision] failed to write temp image file\n");
    return rc == 0;
}

int chat_image_newest(const ChatRequest *req) {
    for (int i = req->num_messages - 1; i >= 0; i--)
        if (strcmp(req->messages[i].role, "user") == 0 && req->messages[i].image_data_url) return i;
    return -1;
}

/* Prepends the note to the message text; false when out of memory (the text is left alone). */
static void prepend_old_note(ChatMessage *m) {
    const char *text = m->content ? m->content : "";
    size_t len       = strlen(CHAT_IMAGE_OLD_NOTE) + 1 + strlen(text) + 1;
    char *joined     = (char *)malloc(len);
    if (!joined) return;
    snprintf(joined, len, "%s %s", CHAT_IMAGE_OLD_NOTE, text);
    free(m->content);
    m->content = joined;
}

void chat_image_prepare(ChatRequest *req) {
    int newest = chat_image_newest(req);
    for (int i = 0; i < req->num_messages; i++) {
        ChatMessage *m = &req->messages[i];
        if (!m->image_data_url) continue;
        if (i != newest) {
            prepend_old_note(m);
            free(m->image_data_url);
            m->image_data_url = NULL;
        } else if (!m->content) {
            m->content = strdup("");
        }
    }
}

int chat_image_prefill(ApiContext *ctx, const ChatRequest *req, int msg, const char *head) {
    char tmp_path[] = "/tmp/pz-vision-upload-XXXXXX";
    if (!write_image_temp_file(req->messages[msg].image_data_url, tmp_path)) return 0;
    /* cfg/weights are declared const in ApiContext (text generation never mutates them); the
     * vision pipeline's KV-cache injection needs non-const pointers even though it doesn't
     * rewrite either -- same underlying objects main.c's CLI path passes non-const. */
    TernaryError err = vision_pipeline_run_after(
        tmp_path, ctx->server_config.vision.vision_path, ctx->server_config.vision.proj_path,
        (Config *)ctx->cfg, (TransformerWeights *)ctx->weights, ctx->run_state, ctx->moe_cfg,
        ctx->tok, ctx->tp, head);
    tn_fs_unlink(tmp_path);
    return err == TN_OK;
}

int chat_image_message(const ApiContext *ctx, const ChatRequest *req) {
    if (!ctx->server_config.vision.vision_path || !ctx->server_config.vision.proj_path) return -1;
    return chat_image_newest(req);
}

int chat_image_refused(int fd, const ApiContext *ctx, ChatRequest *req, int best_of,
                       const MctsOptions *mopt, const char *extra_headers) {
    if (chat_image_message(ctx, req) < 0) return 0;
    const char *why = NULL;
    if (best_of > 1 || mopt->simulations > 0)
        why = "image input cannot be combined with best_of or mcts";
    else if (chat_tools_active(req))
        why = "image input cannot be combined with tools";
    if (!why) return 0;
    chat_request_free(req);
    http_send_error_ex(fd, HTTP_BAD_REQUEST, why, extra_headers);
    return 1;
}

int chat_image_apply(int fd, ApiContext *ctx, const ChatRequest *req, GenerationParams *gp,
                     char **prompt, int *free_prompt, int units, int image_msg,
                     const char *extra_headers, int *had_image) {
    if (image_msg < 0) return 1;
    PromptSplit split;
    memset(&split, 0, sizeof(split));
    const char *err = NULL;
    if (gp->image_at > 0 && gen_prompt_split_image(ctx->tok, gp, *prompt, &split) != 0)
        err = "image input: this model's chat template could not place the image";
    else if (!chat_image_prefill(ctx, req, image_msg, split.head))
        err = "image_url could not be decoded or encoded (expected a PNG/JPEG data: URL)";
    *had_image = err == NULL || ctx->run_state->current_pos > 0;
    if (err) {
        prompt_split_free(&split);
        http_release_generation_slot(ctx, units, 1);
        http_send_error_ex(fd, HTTP_BAD_REQUEST, err, extra_headers);
        return 0;
    }
    if (split.tail) { /* the text after the image replaces the whole prompt */
        if (*free_prompt) free(*prompt);
        *prompt             = split.tail;
        *free_prompt        = 1;
        gp->continue_prompt = true;
        gp->n_messages      = 0;
        gp->image_at        = 0;
    }
    free(split.head);
    return 1;
}
