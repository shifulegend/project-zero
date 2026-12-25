/*
 * api/chat_tools_prompt.c — chat_tools_prepare(). See api/chat_tools_prompt.h.
 */

#include "api/chat_tools_prompt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/chat_tools.h"
#include "json/json_dom.h"
#include "json/json_write.h"

/* ── template path: messages and tools as JSON ─────────────────────────────────────────── */

static void write_message(JsonBuf *jb, const ChatMessage *m) {
    jb_raw(jb, "{\"role\":");
    jb_str(jb, m->role[0] ? m->role : "user");
    jb_raw(jb, ",\"content\":");
    jb_str(jb, m->content ? m->content : "");
    if (m->tool_calls) {
        jb_raw(jb, ",\"tool_calls\":");
        jb_raw(jb, m->tool_calls);
    }
    if (m->tool_call_id) {
        jb_raw(jb, ",\"tool_call_id\":");
        jb_str(jb, m->tool_call_id);
    }
    jb_raw(jb, "}");
}

/* The history as a JSON array; the server's system prompt leads unless the history opens with a
 * system message (as gen_prompt.c does for the roles/contents form). */
static char *messages_json(const ChatRequest *req, const char *system_prompt) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "[");
    int lead = system_prompt && system_prompt[0] &&
               !(req->num_messages > 0 && strcmp(req->messages[0].role, "system") == 0);
    if (lead) {
        jb_raw(&jb, "{\"role\":\"system\",\"content\":");
        jb_str(&jb, system_prompt);
        jb_raw(&jb, "}");
    }
    for (int i = 0; i < req->num_messages; i++) {
        if (i || lead) jb_raw(&jb, ",");
        write_message(&jb, &req->messages[i]);
    }
    jb_raw(&jb, "]");
    return jb_finish(&jb);
}

/* A neutralised copy of `text`, or NULL for NULL (and on out of memory: check `text` first). */
static char *safe_copy(const Tokenizer *tok, const char *text) {
    return text ? tokenizer_neutralize_control(tok, text) : NULL;
}

static int prepare_template(const Tokenizer *tok, ChatRequest *req, GenerationParams *gp,
                            ToolsPrompt *tp) {
    char *raw         = messages_json(req, gp->system_prompt);
    const char *t     = chat_tools_active(req) ? req->tools.json : NULL;
    tp->messages_json = raw ? safe_copy(tok, raw) : NULL;
    tp->tools_json    = safe_copy(tok, t);
    free(raw);
    if (!tp->messages_json || (t && !tp->tools_json)) return 0;
    gp->messages_json = tp->messages_json;
    gp->tools_json    = tp->tools_json;
    return 1;
}

/* ── text layout ───────────────────────────────────────────────────────────────────────── */

char *chat_tools_system_block(const ChatTools *tools) {
    JsonNode *arr = jd_parse(tools->json);
    if (!arr) return NULL;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>");
    for (int i = 0; i < arr->n; i++) {
        jb_raw(&jb, "\n");
        jd_write(&jb, arr->v[i]);
    }
    jb_raw(&jb, "\n</tools>\n\nFor each function call, return a json object with function name "
                "and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
                "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    jd_free(arr);
    return jb_finish(&jb);
}

/* Surrounds the text of a message with `head` and `tail`; 0 on out of memory. */
static int wrap_content(ChatMessage *m, const char *head, const char *tail) {
    const char *old = m->content ? m->content : "";
    char *out       = (char *)malloc(strlen(head) + strlen(old) + strlen(tail) + 1);
    if (!out) return 0;
    strcpy(out, head);
    strcat(out, old);
    strcat(out, tail);
    free(m->content);
    m->content = out;
    return 1;
}

/* An assistant turn's calls as "<tool_call>\n{...}\n</tool_call>" blocks after its text. */
static int calls_to_text(ChatMessage *m) {
    JsonNode *arr = jd_parse(m->tool_calls);
    if (!arr) return 0;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, m->content ? m->content : "");
    for (int i = 0; i < arr->n; i++) {
        const JsonNode *fn = jd_get(arr->v[i], "function");
        jb_raw(&jb, jb.len ? "\n<tool_call>\n{\"name\": " : "<tool_call>\n{\"name\": ");
        jb_str(&jb, jd_str(jd_get(fn, "name")));
        jb_raw(&jb, ", \"arguments\": ");
        jd_write(&jb, jd_get(fn, "arguments"));
        jb_raw(&jb, "}\n</tool_call>");
    }
    jd_free(arr);
    char *text = jb_finish(&jb);
    if (!text) return 0;
    free(m->content);
    m->content = text;
    free(m->tool_calls);
    m->tool_calls = NULL;
    return 1;
}

/* A tool result becomes a user turn, an assistant's calls text. */
static int rewrite_turn(ChatMessage *m) {
    if (m->tool_calls) return calls_to_text(m);
    if (strcmp(m->role, "tool") != 0) return 1;
    memcpy(m->role, "user", sizeof("user"));
    return wrap_content(m, "<tool_response>\n", "\n</tool_response>");
}

/* Adds the tool block to the system message, or opens the conversation with one. */
static int add_system_block(ChatRequest *req, const char *block) {
    if (req->num_messages > 0 && strcmp(req->messages[0].role, "system") == 0) {
        char *tail = (char *)malloc(strlen(block) + 3);
        if (!tail) return 0;
        sprintf(tail, "\n\n%s", block);
        int ok = wrap_content(&req->messages[0], "", tail);
        free(tail);
        return ok;
    }
    if (req->num_messages >= CHAT_MAX_MESSAGES) return 0;
    memmove(&req->messages[1], &req->messages[0], (size_t)req->num_messages * sizeof(ChatMessage));
    req->num_messages++;
    ChatMessage *m = &req->messages[0];
    memset(m, 0, sizeof(*m));
    memcpy(m->role, "system", sizeof("system"));
    return wrap_content(m, block, "");
}

static int prepare_text(ChatRequest *req) {
    for (int i = 0; i < req->num_messages; i++)
        if (!rewrite_turn(&req->messages[i])) return 0;
    if (!chat_tools_active(req)) return 1;
    char *block = chat_tools_system_block(&req->tools);
    int ok      = block && add_system_block(req, block);
    free(block);
    return ok;
}

/* ── entry points ──────────────────────────────────────────────────────────────────────── */

int chat_tools_prepare(const Tokenizer *tok, const char *tmpl, ChatRequest *req,
                       GenerationParams *gp, ToolsPrompt *tp) {
    if (!chat_tools_active(req) && !chat_tools_in_history(req)) return 1;
    return tmpl && strstr(tmpl, "tools") ? prepare_template(tok, req, gp, tp) : prepare_text(req);
}

void chat_tools_prompt_free(ToolsPrompt *tp) {
    free(tp->messages_json);
    free(tp->tools_json);
    memset(tp, 0, sizeof(*tp));
}
