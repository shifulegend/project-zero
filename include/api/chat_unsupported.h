#ifndef TN_API_CHAT_UNSUPPORTED_H
#define TN_API_CHAT_UNSUPPORTED_H

#include <stddef.h>

/* OpenAI request fields this server does not implement. A request that turns one on gets a
 * 400 naming it, instead of an ordinary reply that ignores it (issues #91, #124).
 *
 * `key` is the top-level member name, `value` its JSON text (`len` bytes, not NUL-terminated).
 * Returns a static feature name ("tools", "n > 1", ...) when the value asks for something that
 * is not supported, NULL when the field is unknown to this list or switched off: an empty
 * `tools` array, `n` of 1, `logprobs` false, `tool_choice` "none" or "auto", `modalities`
 * ["text"]. */
const char *chat_unsupported_param(const char *key, const char *value, size_t len);

#endif /* TN_API_CHAT_UNSUPPORTED_H */
