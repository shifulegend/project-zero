#ifndef TN_API_CHAT_RESPONSE_FORMAT_H
#define TN_API_CHAT_RESPONSE_FORMAT_H

/*
 * chat_response_format.h — the "response_format" member of a chat or completion request:
 * {"type": "text" | "json_object"} or
 * {"type": "json_schema", "json_schema": {"name": ..., "schema": {...}, "strict": ...}}.
 */

#include "api/chat_request.h"
#include "core/error.h"

/* Parses the value at *p (a non-object is skipped). json_object and json_schema turn on JSON mode;
 * json_schema also compiles the schema into req->output.schema. TN_ERR_INVALID_ARGS with
 * req->invalid set for an unknown type, a missing schema or one that uses an unsupported keyword. */
TernaryError chat_parse_response_format(const char **p, ChatRequest *req);

#endif /* TN_API_CHAT_RESPONSE_FORMAT_H */
