/*
 * api/chat_tools_output.c — chat_tools_extract(). See api/chat_tools_output.h.
 */

#include "api/chat_tools_output.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json/json_dom.h"

#define TAG_OPEN "<tool_call>"
#define TAG_CLOSE "</tool_call>"

void chat_tools_reply_free(ToolReply *r) {
    for (int i = 0; i < r->n; i++) {
        free(r->calls[i].name);
        free(r->calls[i].arguments);
    }
    free(r->content);
    memset(r, 0, sizeof(*r));
}

static int is_offered(const JsonNode *tools, const char *name) {
    for (int i = 0; i < tools->n; i++) {
        const char *got = jd_str(jd_get(jd_get(tools->v[i], "function"), "name"));
        if (got && strcmp(got, name) == 0) return 1;
    }
    return 0;
}

/* The argument object of a call as compact JSON text: an object, or a string holding one; a
 * missing value is {}. NULL for anything else. */
static char *arguments_text(const JsonNode *args) {
    if (!args) return strdup("{}");
    if (args->type == JD_OBJ) return jd_dump(args);
    JsonNode *inner = args->type == JD_STR ? jd_parse(args->text) : NULL;
    char *text      = inner && inner->type == JD_OBJ ? jd_dump(inner) : NULL;
    jd_free(inner);
    return text;
}

/* Adds the call `obj` ({"name","arguments"|"parameters"}) when it is well formed. */
static int add_call(const JsonNode *tools, const JsonNode *obj, const char *seed, ToolReply *out) {
    const char *name = jd_str(jd_get(obj, "name"));
    if (out->n >= CHAT_TOOL_CALLS_MAX || !name || !is_offered(tools, name)) return 0;
    const JsonNode *args = jd_get(obj, "arguments");
    if (!args) args = jd_get(obj, "parameters");
    char *text = arguments_text(args);
    if (!text) return 0;
    ToolCall *c = &out->calls[out->n];
    c->name     = strdup(name);
    if (!c->name) {
        free(text);
        return 0;
    }
    c->arguments = text;
    snprintf(c->id, sizeof(c->id), "call_%s%d", seed, out->n);
    out->n++;
    return 1;
}

/* Parses text[0..len) (surrounding whitespace allowed) as one call. */
static int add_call_text(const JsonNode *tools, const char *text, size_t len, const char *seed,
                         ToolReply *out) {
    char *copy = strndup(text, len);
    if (!copy) return 0;
    JsonNode *obj = jd_parse(copy);
    free(copy);
    int ok = obj && obj->type == JD_OBJ && add_call(tools, obj, seed, out);
    jd_free(obj);
    return ok;
}

/* The text before `end`, without surrounding whitespace, as content (NULL when blank). */
static char *trimmed(const char *text, const char *end) {
    while (text < end && strchr(" \t\r\n", *text)) text++;
    while (end > text && strchr(" \t\r\n", end[-1])) end--;
    return end > text ? strndup(text, (size_t)(end - text)) : NULL;
}

/* Form 1: every <tool_call> block. Returns the first block's position, or NULL when none was a
 * call. */
static const char *extract_tagged(const JsonNode *tools, const char *text, const char *seed,
                                  ToolReply *out) {
    const char *first = NULL;
    const char *at    = text;
    for (const char *open; (open = strstr(at, TAG_OPEN)) != NULL;) {
        const char *body  = open + strlen(TAG_OPEN);
        const char *close = strstr(body, TAG_CLOSE);
        size_t len        = close ? (size_t)(close - body) : strlen(body);
        if (add_call_text(tools, body, len, seed, out) && !first) first = open;
        at = body + len;
        if (close) at += strlen(TAG_CLOSE);
    }
    return first;
}

int chat_tools_extract(const ChatTools *tools, const char *text, const char *id_seed,
                       ToolReply *out) {
    memset(out, 0, sizeof(*out));
    JsonNode *offered = tools && tools->json ? jd_parse(tools->json) : NULL;
    if (offered) {
        const char *first = extract_tagged(offered, text, id_seed, out);
        if (first)
            out->content = trimmed(text, first);
        else
            (void)add_call_text(offered, text, strlen(text), id_seed, out);
    }
    jd_free(offered);
    if (out->n == 0) out->content = strdup(text);
    return out->n;
}
