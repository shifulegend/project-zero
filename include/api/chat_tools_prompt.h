#ifndef TN_API_CHAT_TOOLS_PROMPT_H
#define TN_API_CHAT_TOOLS_PROMPT_H

/*
 * chat_tools_prompt.h — puts tool definitions and tool turns into the prompt.
 *
 *  - A chat template that mentions `tools` (Qwen 2.5/3, Llama 3.1, Mistral, Hermes ...) renders
 *    them itself: the request's messages and tools are handed over as JSON
 *    (GenerationParams.messages_json / tools_json).
 *  - Any other template, and models without one, get the Hermes layout as plain text: a
 *    "# Tools" block with the definitions inside <tools></tools> appended to the system message,
 *    assistant tool calls written as <tool_call>{"name":...,"arguments":...}</tool_call>, and
 *    tool results sent as user turns wrapped in <tool_response></tool_response>.
 * Text from the client (message content, call arguments, results) has its control tokens
 * neutralised on both paths.
 */

#include "api/chat_request.h"
#include "tokenizer/tokenizer.h"
#include "transformer/gen_params.h"

typedef struct {
    char *messages_json; /* heap; the template path only */
    char *tools_json;
} ToolsPrompt;

/* Prepares the tool parts of the prompt for `req` (which may be rewritten in place for the text
 * layout). `tmpl` is the chat template in effect, or NULL. Returns 0 on out of memory or when a
 * system message cannot be added. A request without tools and without tool turns is left alone. */
int chat_tools_prepare(const Tokenizer *tok, const char *tmpl, ChatRequest *req,
                       GenerationParams *gp, ToolsPrompt *tp);

void chat_tools_prompt_free(ToolsPrompt *tp);

/* The "# Tools" block of the text layout for the request's tools (heap). Exposed for tests. */
char *chat_tools_system_block(const ChatTools *tools);

#endif /* TN_API_CHAT_TOOLS_PROMPT_H */
