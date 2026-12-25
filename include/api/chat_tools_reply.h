#ifndef TN_API_CHAT_TOOLS_REPLY_H
#define TN_API_CHAT_TOOLS_REPLY_H

/*
 * chat_tools_reply.h — the reply to a chat request that offers tools. The generation is buffered
 * (nothing is streamed while it runs: a tool call cannot be told from text before it is
 * complete), then answered as one JSON body or as SSE chunks.
 */

#include "api/api_server.h"
#include "api/chat_request.h"
#include "api/chat_stream.h"
#include "api/chat_tools_output.h"
#include "api/sse_stream.h"
#include "transformer/gen_params.h"

/* {"role":"assistant","content":<text|null>,"tool_calls":[{"id","type","function":
 * {"name","arguments":"<JSON text>"}}]} (the key is left out when there are no calls). */
char *chat_tools_message_json(const ToolReply *r);

/* Writes the SSE events of a buffered reply: the text, each call as OpenAI's two deltas (id, type
 * and name with empty arguments; then the arguments), then the final chunk and [DONE]. */
int chat_tools_write_stream(int fd, const SseIdent *who, const ToolReply *r, const char *finish,
                            const GenerationStats *gstats);

/* Answers a finished tools request: reads the calls out of st->accum_buf, releases the engine
 * slot, then writes the reply (SSE or one JSON body). */
void chat_tools_send_result(int fd, ApiContext *ctx, const ChatRequest *req, const StreamState *st,
                            const GenerationStats *gstats, int units, int batched,
                            const char *extra_headers);

#endif /* TN_API_CHAT_TOOLS_REPLY_H */
