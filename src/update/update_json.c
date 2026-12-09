/* Splitting a GitHub release listing (a JSON array of objects) into its elements. */
#include "update/update_json.h"

#include <ctype.h>

/* One step of the scan through a string body: past an escape pair, or the closing quote. */
static const char *string_step(const char *q, int *in_str) {
    if (*q == '\\') return q[1] ? q + 1 : q;
    if (*q == '"') *in_str = 0;
    return q;
}

/* Bracket bookkeeping for one character outside a string. Returns 1 when the element ends here
 * (the array's closing bracket, or a top-level comma) and 2 when it ends just after. */
static int bracket_step(char c, int *depth) {
    if (c == '{' || c == '[') {
        (*depth)++;
        return 0;
    }
    if (c == '}' || c == ']') {
        if (*depth == 0) return 1; /* closing bracket of the array */
        return --*depth == 0 ? 2 : 0;
    }
    return c == ',' && *depth == 0 ? 1 : 0;
}

/* Where the element starting at q stops. */
static const char *element_end(const char *q) {
    int depth = 0, in_str = 0;
    for (; *q; q++) {
        if (in_str) {
            q = string_step(q, &in_str);
            continue;
        }
        if (*q == '"') {
            in_str = 1;
            continue;
        }
        int r = bracket_step(*q, &depth);
        if (r == 2) return q + 1;
        if (r == 1) break;
    }
    return q;
}

int update_json_next_element(const char **p, const char **s, size_t *len) {
    const char *q = *p;
    while (*q && (isspace((unsigned char)*q) || *q == ',')) q++;
    if (!*q || *q == ']') {
        *p = q;
        return 0;
    }
    const char *end = element_end(q);
    *s              = q;
    *len            = (size_t)(end - q);
    *p              = end;
    return *len > 0;
}
