/*
 * api/chat_unsupported.c — which OpenAI chat parameters this server cannot honour, judged from
 * a member's name and raw JSON value. See api/chat_unsupported.h.
 */

#include "api/chat_unsupported.h"

#include <stdlib.h>
#include <string.h>

/* The value with all whitespace dropped, in a small buffer (a longer value is returned as is, cut
 * at the buffer: every test below is decided by its first characters or is false for long text). */
#define COMPACT_MAX 96

static size_t compact(const char *v, size_t len, char *out) {
    size_t n = 0;
    for (size_t i = 0; i < len && n < COMPACT_MAX - 1; i++)
        if (!strchr(" \t\n\r", v[i])) out[n++] = v[i];
    out[n] = '\0';
    return n;
}

/* An array or object with at least one member. */
static int non_empty_container(const char *c) {
    if (c[0] == '[') return strcmp(c, "[]") != 0;
    return c[0] == '{' && strcmp(c, "{}") != 0;
}

static int number_above(const char *c, double limit) {
    char *end = NULL;
    double v  = strtod(c, &end);
    if (end == c || *end != '\0') return 0;
    return v > limit;
}

/* Each test sees the whitespace-free value. */
static int is_non_empty(const char *c) {
    return non_empty_container(c);
}
static int is_true(const char *c) {
    return strcmp(c, "true") == 0;
}
static int is_above_one(const char *c) {
    return number_above(c, 1.0);
}
static int is_above_zero(const char *c) {
    return number_above(c, 0.0);
}
/* "logprobs" is a boolean in chat requests and a count in completion requests. */
static int asks_logprobs(const char *c) {
    return is_true(c) || is_above_zero(c);
}
/* "suffix" (completions): any text after the prompt to fill in. */
static int is_non_empty_string(const char *c) {
    return c[0] == '"' && strcmp(c, "\"\"") != 0;
}
/* "tool_choice": "none" and "auto" ask for nothing; anything else names or forces a tool. */
static int forces_tool(const char *c) {
    if (strcmp(c, "\"none\"") == 0 || strcmp(c, "\"auto\"") == 0) return 0;
    return c[0] == '{' || c[0] == '"';
}
/* "modalities": only ["text"] is served. */
static int asks_beyond_text(const char *c) {
    return non_empty_container(c) && strcmp(c, "[\"text\"]") != 0;
}

static const struct {
    const char *key;
    const char *feature; /* NULL = the key itself */
    int (*asks)(const char *compact_value);
} k_unsupported[] = {
    {"tools", NULL, is_non_empty},          {"functions", NULL, is_non_empty},
    {"tool_choice", NULL, forces_tool},     {"function_call", NULL, forces_tool},
    {"n", "n > 1", is_above_one},           {"echo", NULL, is_true},
    {"suffix", NULL, is_non_empty_string},  {"logprobs", NULL, asks_logprobs},
    {"top_logprobs", NULL, is_above_zero},  {"audio", NULL, is_non_empty},
    {"modalities", NULL, asks_beyond_text},
};

const char *chat_unsupported_param(const char *key, const char *value, size_t len) {
    char c[COMPACT_MAX];
    compact(value, len, c);
    for (size_t i = 0; i < sizeof(k_unsupported) / sizeof(k_unsupported[0]); i++)
        if (strcmp(key, k_unsupported[i].key) == 0)
            return k_unsupported[i].asks(c) ? (k_unsupported[i].feature ? k_unsupported[i].feature
                                                                        : k_unsupported[i].key)
                                            : NULL;
    return NULL;
}
