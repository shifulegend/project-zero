#ifndef TN_API_JSON_SCAN_H
#define TN_API_JSON_SCAN_H

/*
 * json_scan.h — the chat request's share of the JSON reader: the nesting guard and the
 * "messages" array. The scanning primitives (whitespace, strings, numbers, skipping a value)
 * live in json/json_scan.h and are re-exported here so api code includes one header.
 */

#include <stddef.h>

#include "api/chat_request.h"
#include "core/error.h"
#include "json/json_scan.h"

/* 1 when `s` nests objects/arrays deeper than `max` (brackets inside strings do not count). */
int json_too_deep(const char *s, int max);

/* "messages": [...] of the chat request (plain strings or content-part arrays); the cursor is at
 * the opening '['. */
TernaryError json_parse_messages(const char **p, ChatRequest *req);

#endif /* TN_API_JSON_SCAN_H */
