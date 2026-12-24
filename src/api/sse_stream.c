/*
 * Phase 21 — OpenAI-Compatible API Layer
 * src/api/sse_stream.c
 *
 * Server-Sent Events (SSE) helpers — format and write OpenAI-compatible
 * streaming/non-streaming responses to a file descriptor.
 */

#include "api/sse_stream.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "api/json_write.h"
#include "api/net_io.h"

/* ── JSON string escaping ────────────────────────────────────────────────── */

/*
 * Escape src into dst, adding JSON \-escapes for special characters.
 * dst must have at least (3*src_len + 3) bytes available in the worst case.
 * Returns pointer past end of written content in dst (does NOT NUL-terminate).
 */
static char *json_escape(char *dst, const char *src) {
    while (*src) {
        unsigned char c = (unsigned char)*src++;
        switch (c) {
            case '"':
                *dst++ = '\\';
                *dst++ = '"';
                break;
            case '\\':
                *dst++ = '\\';
                *dst++ = '\\';
                break;
            case '\n':
                *dst++ = '\\';
                *dst++ = 'n';
                break;
            case '\r':
                *dst++ = '\\';
                *dst++ = 'r';
                break;
            case '\t':
                *dst++ = '\\';
                *dst++ = 't';
                break;
            default:
                if (c < 0x20) {
                    /* Control character: emit \uXXXX */
                    dst += sprintf(dst, "\\u%04x", (unsigned)c);
                } else {
                    *dst++ = (char)c;
                }
                break;
        }
    }
    return dst;
}

/* ── Socket write: all bytes or -1 (loops on short writes and EINTR via net_write_all) ───── */
static ssize_t write_all(int fd, const char *buf, size_t len) {
    return net_write_all(fd, buf, len) == 0 ? (ssize_t)len : -1;
}

/* ── Public API ──────────────────────────────────────────────────────────── */

/* The members every chunk and response starts with:
 *   {"id":"chatcmpl-<id>","object":"<object>","created":<n>,"model":"<model>"
 * (no closing brace or comma), after `prefix` ("data: " for an SSE event). Heap string, NULL on
 * out of memory. */
static char *ident_head(const SseIdent *who, const char *object, const char *prefix) {
    const char *model = who->model && who->model[0] ? who->model : "local-model";
    const char *idpre = who->completion ? "cmpl-" : "chatcmpl-";
    if (who->completion) object = "text_completion";
    size_t cap = 6 * strlen(model) + strlen(who->id) + strlen(object) + strlen(prefix) + 96;
    char *esc  = (char *)malloc(6 * strlen(model) + 1);
    char *head = (char *)malloc(cap);
    if (!esc || !head) {
        free(esc);
        free(head);
        return NULL;
    }
    *json_escape(esc, model) = '\0';
    snprintf(head, cap, "%s{\"id\":\"%s%s\",\"object\":\"%s\",\"created\":%lld,\"model\":\"%s\"",
             prefix, idpre, who->id, object, who->created, esc);
    free(esc);
    return head;
}

/* head + tail (+ an escaped `text` between them when non-NULL) as one heap string. */
static char *join_chunk(const char *head, const char *mid, const char *text, const char *tail,
                        size_t *out_len) {
    size_t cap = strlen(head) + strlen(mid) + strlen(tail) + (text ? 6 * strlen(text) : 0) + 1;
    char *buf  = (char *)malloc(cap);
    if (!buf) return NULL;
    char *w = buf;
    w += sprintf(w, "%s%s", head, mid);
    if (text) w = json_escape(w, text);
    w += sprintf(w, "%s", tail);
    *out_len = (size_t)(w - buf);
    return buf;
}

static int write_chunk(int fd, const SseIdent *who, const char *mid, const char *text,
                       const char *tail) {
    if (!who || !who->id) return -1;
    char *head = ident_head(who, "chat.completion.chunk", "data: ");
    if (!head) return -1;
    size_t len = 0;
    char *buf  = join_chunk(head, mid, text, tail, &len);
    free(head);
    if (!buf) return -1;
    int rc = (int)write_all(fd, buf, len);
    free(buf);
    return rc;
}

/* What precedes "finish_reason" in the last chunk's only choice (an empty delta or empty text). */
#define CHAT_FINAL_HEAD ",\"choices\":[{\"index\":0,\"delta\":{},"
#define CMPL_FINAL_HEAD ",\"choices\":[{\"text\":\"\",\"index\":0,\"logprobs\":null,"

int sse_write_role(int fd, const SseIdent *who) {
    return write_chunk(
        fd, who, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"", "",
        "\"},\"finish_reason\":null}]}\n\n");
}

int sse_write_token(int fd, const SseIdent *who, const char *token_text) {
    if (!token_text) return -1;
    /* Pieces are usually a few bytes, but stop-sequence hold-back can release a longer chunk at
     * once: write_chunk sizes its buffer from the text (2026-10-18: was a fixed char[1024]). */
    if (who && who->completion)
        return write_chunk(fd, who, ",\"choices\":[{\"text\":\"", token_text,
                           "\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n");
    return write_chunk(fd, who, ",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"", token_text,
                       "\"},\"finish_reason\":null}]}\n\n");
}

int sse_write_done_ex(int fd, const SseIdent *who, const char *finish_reason, int prompt_tokens,
                      int completion_tokens, int cached_tokens) {
    if (!who || !who->id) return -1;
    if (!finish_reason) finish_reason = "stop";
    char mid[360];
    int n =
        snprintf(mid, sizeof(mid),
                 "%s\"finish_reason\":\"%s\"}],"
                 "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                 "\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}}"
                 "\n\ndata: [DONE]\n\n",
                 who->completion ? CMPL_FINAL_HEAD : CHAT_FINAL_HEAD, finish_reason, prompt_tokens,
                 completion_tokens, prompt_tokens + completion_tokens, cached_tokens);
    if (n < 0 || (size_t)n >= sizeof(mid)) return -1;
    return write_chunk(fd, who, mid, NULL, "");
}

int sse_write_done(int fd, const SseIdent *who) {
    return sse_write_done_ex(fd, who, "stop", 0, 0, 0);
}

/* The text of a non-streaming reply sits between these two pairs of fragments. */
#define CHAT_TEXT_START                                                                            \
    ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
#define CHAT_TEXT_END "\"},"
#define CMPL_TEXT_START ",\"choices\":[{\"text\":\""
#define CMPL_TEXT_END "\",\"index\":0,\"logprobs\":null,"

char *sse_format_full_response_ex(const SseIdent *who, const char *full_text,
                                  const char *finish_reason, int prompt_tokens,
                                  int completion_tokens, int cached_tokens) {
    if (!who || !who->id || !full_text) return NULL;
    if (!finish_reason) finish_reason = "stop";
    char *head = ident_head(who, "chat.completion", "");
    if (!head) return NULL;
    char tail[360];
    int n           = snprintf(tail, sizeof(tail),
                               "%s\"finish_reason\":\"%s\"}],"
                                         "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                                         "\"total_tokens\":%d,"
                                         "\"prompt_tokens_details\":{\"cached_tokens\":%d}}}",
                     who->completion ? CMPL_TEXT_END : CHAT_TEXT_END, finish_reason, prompt_tokens,
                               completion_tokens, prompt_tokens + completion_tokens, cached_tokens);
    size_t len      = 0;
    const char *mid = who->completion ? CMPL_TEXT_START : CHAT_TEXT_START;
    char *buf =
        n < 0 || (size_t)n >= sizeof(tail) ? NULL : join_chunk(head, mid, full_text, tail, &len);
    free(head);
    return buf;
}

char *sse_format_full_response(const SseIdent *who, const char *full_text) {
    return sse_format_full_response_ex(who, full_text, "stop", 0, 0, 0);
}

int sse_write_full_response(int fd, const SseIdent *who, const char *full_text) {
    char *json = sse_format_full_response(who, full_text);
    if (!json) return -1;
    int written = (int)write_all(fd, json, strlen(json));
    free(json);
    return written;
}

int sse_write_delta(int fd, const SseIdent *who, const char *delta_json) {
    if (!delta_json) return -1;
    char *mid = (char *)malloc(strlen(delta_json) + 32);
    if (!mid) return -1;
    sprintf(mid, ",\"choices\":[{\"index\":0,\"delta\":%s", delta_json);
    int rc = write_chunk(fd, who, mid, NULL, ",\"finish_reason\":null}]}\n\n");
    free(mid);
    return rc;
}

char *sse_format_message_response(const SseIdent *who, const char *message_json,
                                  const char *finish_reason, int prompt_tokens,
                                  int completion_tokens, int cached_tokens) {
    if (!who || !who->id || !message_json) return NULL;
    char *head = ident_head(who, "chat.completion", "");
    if (!head) return NULL;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, head);
    free(head);
    jb_raw(&jb, ",\"choices\":[{\"index\":0,\"message\":");
    jb_raw(&jb, message_json);
    jb_raw(&jb, ",\"finish_reason\":");
    jb_str(&jb, finish_reason ? finish_reason : "stop");
    jb_raw(&jb, "}],\"usage\":{\"prompt_tokens\":");
    jb_int(&jb, prompt_tokens);
    jb_raw(&jb, ",\"completion_tokens\":");
    jb_int(&jb, completion_tokens);
    jb_raw(&jb, ",\"total_tokens\":");
    jb_int(&jb, (long long)prompt_tokens + completion_tokens);
    jb_raw(&jb, ",\"prompt_tokens_details\":{\"cached_tokens\":");
    jb_int(&jb, cached_tokens);
    jb_raw(&jb, "}}}");
    return jb_finish(&jb);
}
