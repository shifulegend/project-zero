/*
 * api/chat_tools_force.c — chat_tools_finalize(): checks a request's tools against its other
 * settings and turns a forced tool_choice into a grammar. See api/chat_tools.h.
 *
 * A forced call is {"name": "<function>", "arguments": <the function's parameters schema>}, the
 * schema compiled for the grammar-masked sampler, so the model can only write a call that
 * validates. "required" with several tools allows a call to any one of them (the name picks the
 * arguments schema, json_schema_compile_calls). Only the properties a parameters schema lists
 * are allowed as arguments (the JSON Schema subset of api/json_schema_compile.h has no free-form
 * objects).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/chat_tools.h"
#include "api/json_schema_compile.h"
#include "json/json_dom.h"
#include "json/json_write.h"

static TernaryError invalid(ChatRequest *req, const char *fmt, const char *arg) {
    int n = snprintf(req->invalid, sizeof(req->invalid), "tool_choice: ");
    snprintf(req->invalid + n, sizeof(req->invalid) - (size_t)n, fmt, arg ? arg : "");
    return TN_ERR_INVALID_ARGS;
}

/* The "function" object of the offered tool called `name` (inside `tools`), or NULL. */
static const JsonNode *find_function(const JsonNode *tools, const char *name) {
    for (int i = 0; i < tools->n; i++) {
        const JsonNode *fn = jd_get(tools->v[i], "function");
        const char *got    = jd_str(jd_get(fn, "name"));
        if (got && strcmp(got, name) == 0) return fn;
    }
    return NULL;
}

/* The parameters schema of a function as the grammar sees it: an object that lists no
 * "properties" takes none (a function without arguments). */
static void write_parameters(JsonBuf *jb, const JsonNode *params) {
    if (!params) {
        jb_raw(jb, "{\"type\":\"object\",\"properties\":{}}");
        return;
    }
    if (jd_get(params, "properties")) {
        jd_write(jb, params);
        return;
    }
    jb_raw(jb, "{\"properties\":{}");
    for (int i = 0; i < params->n; i++) {
        jb_raw(jb, ",");
        jb_key(jb, params->k[i]);
        jd_write(jb, params->v[i]);
    }
    jb_raw(jb, "}");
}

/* The schema text of a call to `fn`. */
static char *call_schema(const char *name, const JsonNode *fn) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"type\":\"object\",\"properties\":{\"name\":{\"const\":");
    jb_str(&jb, name);
    jb_raw(&jb, "},\"arguments\":");
    write_parameters(&jb, jd_get(fn, "parameters"));
    jb_raw(&jb, "},\"required\":[\"name\",\"arguments\"],\"additionalProperties\":false}");
    return jb_finish(&jb);
}

/* Compiles the call schema into the request and switches the sampler to it. */
static TernaryError force_call(ChatRequest *req, const char *name, const JsonNode *fn) {
    char *text = call_schema(name, fn);
    if (!text) return TN_ERR_OOM;
    char why[CHAT_INVALID_LEN - 64];
    json_schema_free(req->output.schema);
    req->output.schema = NULL;
    int ok             = json_schema_compile(text, &req->output.schema, why, sizeof(why));
    free(text);
    if (!ok) {
        snprintf(req->invalid, sizeof(req->invalid), "tools: parameters of \"%.24s\": %.90s", name,
                 why);
        return TN_ERR_INVALID_ARGS;
    }
    req->output.json_mode = true;
    req->set_mask |= CHAT_SET_JSON_MODE;
    return TN_OK;
}

static void set_forced_schema(ChatRequest *req, JsonSchema *schema) {
    json_schema_free(req->output.schema);
    req->output.schema    = schema;
    req->output.json_mode = true;
    req->set_mask |= CHAT_SET_JSON_MODE;
}

/* The arguments schema text of tool i of `tools` (heap), or NULL. */
static char *arguments_text(const JsonNode *tools, int i) {
    JsonBuf jb;
    jb_init(&jb);
    write_parameters(&jb, jd_get(jd_get(tools->v[i], "function"), "parameters"));
    return jb_finish(&jb);
}

/* "required" with several tools: a call to any ONE of them, the arguments checked against the
 * schema of the name the model writes. */
static TernaryError force_any_call(ChatRequest *req, const JsonNode *tools) {
    ToolCallSpec specs[CHAT_TOOLS_MAX];
    char *texts[CHAT_TOOLS_MAX];
    memset(specs, 0, sizeof(specs));
    int n = tools->n;
    for (int i = 0; i < n; i++) {
        specs[i].name      = jd_str(jd_get(jd_get(tools->v[i], "function"), "name"));
        specs[i].arguments = texts[i] = arguments_text(tools, i);
        if (!texts[i]) {
            while (i-- > 0) free(texts[i]);
            return TN_ERR_OOM;
        }
    }
    char why[CHAT_INVALID_LEN - 64];
    JsonSchema *schema = NULL;
    int ok             = json_schema_compile_calls(specs, n, &schema, why, sizeof(why));
    for (int i = 0; i < n; i++) free(texts[i]);
    if (!ok) {
        snprintf(req->invalid, sizeof(req->invalid), "tools: parameters of %.100s", why);
        return TN_ERR_INVALID_ARGS;
    }
    set_forced_schema(req, schema);
    return TN_OK;
}

/* The tool the request forces: the named one, or the only one for "required". */
static TernaryError forced_tool(ChatRequest *req, const JsonNode *tools, const JsonNode **fn) {
    ChatTools *t = &req->tools;
    if (t->choice == TOOL_CHOICE_REQUIRED) {
        free(t->named);
        t->named  = strdup(jd_str(jd_get(jd_get(tools->v[0], "function"), "name")));
        t->choice = TOOL_CHOICE_NAMED;
        if (!t->named) return TN_ERR_OOM;
    }
    *fn = find_function(tools, t->named);
    if (*fn) return TN_OK;
    return invalid(req, "names \"%s\", which is not one of the offered tools", t->named);
}

/* What a tool request cannot be combined with (their output formats would fight). */
static const char *combination_problem(const ChatRequest *req) {
    if (req->output.json_mode) return "tools cannot be combined with response_format";
    if ((req->set_mask & CHAT_SET_BEST_OF) && req->search.best_of > 1)
        return "tools cannot be combined with best_of";
    if (req->set_mask & CHAT_SET_MCTS) return "tools cannot be combined with mcts";
    return NULL;
}

/* Forces a call: to any one tool ("required" with several), else to the one named or only tool. */
static TernaryError force_tools(ChatRequest *req, const JsonNode *tools) {
    const JsonNode *fn = NULL;
    if (req->tools.choice == TOOL_CHOICE_REQUIRED && req->tools.n > 1)
        return force_any_call(req, tools);
    TernaryError err = forced_tool(req, tools, &fn);
    return err == TN_OK ? force_call(req, req->tools.named, fn) : err;
}

TernaryError chat_tools_finalize(ChatRequest *req) {
    ChatTools *t = &req->tools;
    if (!t->json) {
        if (t->choice != TOOL_CHOICE_REQUIRED && t->choice != TOOL_CHOICE_NAMED) return TN_OK;
        return invalid(req, "needs a non-empty \"tools\" array%s", NULL);
    }
    if (!chat_tools_active(req)) return TN_OK;
    const char *why = combination_problem(req);
    if (why) {
        snprintf(req->invalid, sizeof(req->invalid), "%s", why);
        return TN_ERR_INVALID_ARGS;
    }
    if (t->choice == TOOL_CHOICE_AUTO) return TN_OK;
    JsonNode *tools = jd_parse(t->json);
    if (!tools) return TN_ERR_OOM;
    TernaryError err = force_tools(req, tools);
    jd_free(tools);
    return err;
}
