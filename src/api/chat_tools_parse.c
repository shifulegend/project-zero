/*
 * api/chat_tools_parse.c — "tools", "tool_choice" and the tool_calls of history messages.
 * See api/chat_tools.h.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/chat_tools.h"
#include "api/json_scan.h"
#include "json/json_dom.h"
#include "json/json_write.h"

static TernaryError invalid(ChatRequest *req, const char *what, const char *why) {
    snprintf(req->invalid, sizeof(req->invalid), "%s: %s", what, why);
    return TN_ERR_INVALID_ARGS;
}

int chat_tool_name_valid(const char *name) {
    static const char k_allowed[] =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-";
    size_t n = name ? strlen(name) : 0;
    return n >= 1 && n <= CHAT_TOOL_NAME_MAX && strspn(name, k_allowed) == n;
}

/* The value at *p as NUL-terminated text of its own, and the cursor after it. */
static char *copy_value(const char **p) {
    json_skip_ws(p);
    const char *start = *p;
    json_skip_value(p);
    return strndup(start, (size_t)(*p - start));
}

/* ── tools ─────────────────────────────────────────────────────────────────────────────── */

/* Why `tool` is not a usable function tool, or NULL. */
static const char *tool_problem(const JsonNode *tool) {
    if (tool->type != JD_OBJ) return "each tool must be an object";
    const JsonNode *type = jd_get(tool, "type");
    if (type && (!jd_str(type) || strcmp(jd_str(type), "function") != 0))
        return "only tools of type \"function\" are supported";
    const JsonNode *fn = jd_get(tool, "function");
    if (!fn || fn->type != JD_OBJ) return "each tool needs a \"function\" object";
    if (!chat_tool_name_valid(jd_str(jd_get(fn, "name"))))
        return "function.name must be 1-64 characters of A-Z a-z 0-9 _ . -";
    const JsonNode *params = jd_get(fn, "parameters");
    if (params && params->type != JD_OBJ) return "function.parameters must be an object";
    return NULL;
}

/* Why the array is not a usable tool list, or NULL (checks each tool and name uniqueness). */
static const char *tools_problem(const JsonNode *arr) {
    if (arr->n > CHAT_TOOLS_MAX) return "more than 32 tools";
    for (int i = 0; i < arr->n; i++) {
        const char *why = tool_problem(arr->v[i]);
        if (why) return why;
        const char *name = jd_str(jd_get(jd_get(arr->v[i], "function"), "name"));
        for (int j = 0; j < i; j++)
            if (strcmp(name, jd_str(jd_get(jd_get(arr->v[j], "function"), "name"))) == 0)
                return "two tools have the same function name";
    }
    return NULL;
}

/* The tools as compact JSON in one shape: [{"type":"function","function":{...}}]. */
static char *canonical_tools(const JsonNode *arr) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "[");
    for (int i = 0; i < arr->n; i++) {
        if (i) jb_raw(&jb, ",");
        jb_raw(&jb, "{\"type\":\"function\",\"function\":");
        jd_write(&jb, jd_get(arr->v[i], "function"));
        jb_raw(&jb, "}");
    }
    jb_raw(&jb, "]");
    return jb_finish(&jb);
}

TernaryError chat_parse_tools(const char **p, ChatRequest *req) {
    char *text = copy_value(p);
    if (!text) return TN_ERR_OOM;
    JsonNode *arr = jd_parse(text);
    free(text);
    free(req->tools.json); /* a repeated member replaces the earlier one */
    req->tools.json = NULL;
    req->tools.n    = 0;
    if (!arr || arr->type != JD_ARR) {
        jd_free(arr);
        return invalid(req, "tools", "must be an array of {\"type\":\"function\",...} objects");
    }
    const char *why = tools_problem(arr);
    if (why || arr->n == 0) {
        int empty = !why;
        jd_free(arr);
        return empty ? TN_OK : invalid(req, "tools", why);
    }
    req->tools.json = canonical_tools(arr);
    req->tools.n    = arr->n;
    jd_free(arr);
    if (!req->tools.json) return TN_ERR_OOM;
    if (strlen(req->tools.json) <= CHAT_TOOLS_JSON_MAX) return TN_OK;
    return invalid(req, "tools", "definitions are longer than 64 KiB");
}

/* ── tool_choice ───────────────────────────────────────────────────────────────────────── */

static TernaryError choice_by_word(ChatRequest *req, const char *word) {
    static const struct {
        const char *word;
        ToolChoiceMode mode;
    } k_words[] = {
        {"none", TOOL_CHOICE_NONE}, {"auto", TOOL_CHOICE_AUTO}, {"required", TOOL_CHOICE_REQUIRED}};
    for (size_t i = 0; i < sizeof(k_words) / sizeof(k_words[0]); i++)
        if (strcmp(word, k_words[i].word) == 0) {
            req->tools.choice = k_words[i].mode;
            return TN_OK;
        }
    return invalid(req, "tool_choice", "must be 'none', 'auto', 'required' or a function object");
}

static TernaryError choice_by_function(ChatRequest *req, const JsonNode *obj) {
    const JsonNode *type = jd_get(obj, "type");
    const char *name     = jd_str(jd_get(jd_get(obj, "function"), "name"));
    if ((type && !jd_str(type)) || (jd_str(type) && strcmp(jd_str(type), "function") != 0) ||
        !chat_tool_name_valid(name))
        return invalid(req, "tool_choice",
                       "an object must be {\"type\":\"function\","
                       "\"function\":{\"name\":...}}");
    free(req->tools.named);
    req->tools.named = strdup(name);
    if (!req->tools.named) return TN_ERR_OOM;
    req->tools.choice = TOOL_CHOICE_NAMED;
    return TN_OK;
}

TernaryError chat_parse_tool_choice(const char **p, ChatRequest *req) {
    char *text = copy_value(p);
    if (!text) return TN_ERR_OOM;
    JsonNode *v = jd_parse(text);
    free(text);
    TernaryError err;
    if (v && v->type == JD_STR)
        err = choice_by_word(req, v->text);
    else if (v && v->type == JD_OBJ)
        err = choice_by_function(req, v);
    else
        err =
            invalid(req, "tool_choice", "must be 'none', 'auto', 'required' or a function object");
    jd_free(v);
    return err;
}

/* ── tool_calls of a history message ───────────────────────────────────────────────────── */

/* The arguments of a call: an object as sent, or the object a JSON text holds; other text is
 * kept as the string it is. A missing value is {}. */
static void write_arguments(JsonBuf *jb, const JsonNode *args) {
    JsonNode *inner = NULL;
    if (args && args->type == JD_STR) {
        inner = jd_parse(args->text);
        if (inner && inner->type != JD_OBJ) {
            jd_free(inner);
            inner = NULL;
        }
    }
    if (inner)
        jd_write(jb, inner);
    else if (args)
        jd_write(jb, args);
    else
        jb_raw(jb, "{}");
    jd_free(inner);
}

/* One call {"id","type","function":{"name","arguments"}}; 0 when it has no function name. */
static int write_call(JsonBuf *jb, const JsonNode *call, int index) {
    const JsonNode *fn = jd_get(call, "function");
    const char *name   = jd_str(jd_get(fn, "name"));
    if (!chat_tool_name_valid(name)) return 0;
    const char *id = jd_str(jd_get(call, "id"));
    char fallback[24];
    snprintf(fallback, sizeof(fallback), "call_%d", index);
    jb_raw(jb, "{\"id\":");
    jb_str(jb, id && id[0] ? id : fallback);
    jb_raw(jb, ",\"type\":\"function\",\"function\":{\"name\":");
    jb_str(jb, name);
    jb_raw(jb, ",\"arguments\":");
    write_arguments(jb, jd_get(fn, "arguments"));
    jb_raw(jb, "}}");
    return 1;
}

/* The calls as the normalised JSON array text, or NULL when one has no function name. */
static char *normalised_calls(const JsonNode *arr) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "[");
    for (int i = 0; i < arr->n; i++) {
        if (i) jb_raw(&jb, ",");
        if (write_call(&jb, arr->v[i], i)) continue;
        jb_free(&jb);
        return NULL;
    }
    jb_raw(&jb, "]");
    return jb_finish(&jb);
}

TernaryError chat_parse_message_tool_calls(const char **p, ChatRequest *req, ChatMessage *msg) {
    char *text = copy_value(p);
    if (!text) return TN_ERR_OOM;
    JsonNode *arr = jd_parse(text);
    free(text);
    if (arr && arr->type == JD_NULL) {
        jd_free(arr);
        return TN_OK;
    }
    if (!arr || arr->type != JD_ARR || arr->n > CHAT_TOOLS_MAX) {
        jd_free(arr);
        return invalid(req, "messages[].tool_calls", "must be an array of function calls");
    }
    int empty = arr->n == 0;
    char *out = empty ? NULL : normalised_calls(arr);
    jd_free(arr);
    if (!empty && !out)
        return invalid(req, "messages[].tool_calls", "each call needs function.name");
    free(msg->tool_calls); /* a repeated member replaces the earlier one */
    msg->tool_calls = out;
    return TN_OK;
}

/* ── state of a parsed request ─────────────────────────────────────────────────────────── */

int chat_tools_active(const ChatRequest *req) {
    return req->tools.json != NULL && req->tools.choice != TOOL_CHOICE_NONE;
}

int chat_tools_in_history(const ChatRequest *req) {
    for (int i = 0; i < req->num_messages; i++)
        if (req->messages[i].tool_calls || strcmp(req->messages[i].role, "tool") == 0) return 1;
    return 0;
}

void chat_tools_free(ChatTools *t) {
    free(t->json);
    free(t->named);
    memset(t, 0, sizeof(*t));
}
