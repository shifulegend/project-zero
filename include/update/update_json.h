#ifndef TN_UPDATE_UPDATE_JSON_H
#define TN_UPDATE_UPDATE_JSON_H

#include <stddef.h>

/* Next top-level element of a JSON array as [*s, *s + *len). `*p` is the cursor (just after the
 * opening bracket, then wherever the last call left it). Returns 0 at the end of the array. */
int update_json_next_element(const char **p, const char **s, size_t *len);

#endif
