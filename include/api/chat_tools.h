#ifndef TN_API_CHAT_TOOLS_H
#define TN_API_CHAT_TOOLS_H

/*
 * chat_tools.h — OpenAI "tools" / "tool_choice" of a chat request: parsing, the forced-call
 * schema, and the tool turns of the message history. The prompt side is api/chat_tools_prompt.h,
 * the model's reply api/chat_tools_output.h.
 */

#include "api/chat_request.h"
#include "core/error.h"

#define CHAT_TOOLS_MAX 32     /* tools one request may offer */
#define CHAT_TOOL_NAME_MAX 64 /* characters of a function name */
#define CHAT_TOOLS_JSON_MAX 65536

/* "tools": [{"type":"function","function":{"name","description","parameters"}}] at *p. An empty
 * array offers nothing. TN_ERR_INVALID_ARGS with req->invalid set for anything else malformed. */
TernaryError chat_parse_tools(const char **p, ChatRequest *req);

/* "tool_choice": "none" | "auto" | "required" | {"type":"function","function":{"name"}} at *p. */
TernaryError chat_parse_tool_choice(const char **p, ChatRequest *req);

/* The "tool_calls" array of an assistant message at *p, stored on `msg` in the normalised form
 * documented at ChatMessage. `null` and [] leave it unset. */
TernaryError chat_parse_message_tool_calls(const char **p, ChatRequest *req, ChatMessage *msg);

/* After all fields are parsed: checks the combination (tool_choice names an offered tool,
 * no response_format / best_of / mcts next to tools) and, for a forced call, compiles the
 * {"name","arguments"} schema into req->output.schema; "required" allows a call to any one of
 * the offered tools. */
TernaryError chat_tools_finalize(ChatRequest *req);

/* 1 when the model is shown tools (offered and tool_choice is not "none"). */
int chat_tools_active(const ChatRequest *req);

/* 1 when a message of the history is a tool result or an assistant turn with tool calls. */
int chat_tools_in_history(const ChatRequest *req);

/* Frees the heap members of req->tools. */
void chat_tools_free(ChatTools *t);

/* Name check shared by tools and tool_choice: 1..CHAT_TOOL_NAME_MAX of A-Z a-z 0-9 _ . - */
int chat_tool_name_valid(const char *name);

#endif /* TN_API_CHAT_TOOLS_H */
