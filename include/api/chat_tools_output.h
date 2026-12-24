#ifndef TN_API_CHAT_TOOLS_OUTPUT_H
#define TN_API_CHAT_TOOLS_OUTPUT_H

/*
 * chat_tools_output.h — reads the tool calls out of what the model wrote.
 *
 * Accepted forms, in this order:
 *   1. <tool_call>{"name": ..., "arguments": {...}}</tool_call>, once or several times (the
 *      closing tag may be missing at the end of the text) — Hermes / Qwen / many fine-tunes;
 *   2. the whole reply is one JSON object {"name": ..., "arguments"|"parameters": {...}} — a
 *      forced tool_choice (grammar-constrained) and Llama 3.1-style models.
 * A call counts only when its name is one of the offered tools and its arguments are a JSON
 * object. Anything else stays ordinary text.
 */

#include "api/chat_request.h"

#define CHAT_TOOL_CALLS_MAX 8 /* calls read from one reply */

typedef struct {
    char id[48];
    char *name;      /* heap */
    char *arguments; /* heap: compact JSON text of the argument object */
} ToolCall;

typedef struct {
    ToolCall calls[CHAT_TOOL_CALLS_MAX];
    int n;
    char *content; /* heap: the text outside the calls; NULL when empty */
} ToolReply;

/* Splits `text` into content and calls. `id_seed` (the request's id) makes the call ids unique:
 * "call_<seed><index>". Returns the number of calls; 0 leaves the whole text in content. */
int chat_tools_extract(const ChatTools *tools, const char *text, const char *id_seed,
                       ToolReply *out);

void chat_tools_reply_free(ToolReply *r);

#endif /* TN_API_CHAT_TOOLS_OUTPUT_H */
