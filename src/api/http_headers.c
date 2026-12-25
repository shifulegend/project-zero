#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "api/http_headers.h"

#include <ctype.h>
#include <stdint.h>
#include <string.h>

#include "platform/tn_strings.h"

static const char *skip_blanks(const char *v) {
    while (*v == ' ' || *v == '\t') v++;
    return v;
}

/* Reads the decimal digits at *v into *out and advances; 0 on overflow. */
static int read_digits(const char **v, size_t *out) {
    size_t val = 0;
    while (isdigit((unsigned char)**v)) {
        size_t d = (size_t)(**v - '0');
        if (val > (SIZE_MAX - d) / 10) return 0; /* overflow */
        val = val * 10 + d;
        (*v)++;
    }
    *out = val;
    return 1;
}

int http_parse_content_length(const char *v, size_t *out) {
    if (!v || !out) return -1;
    v = skip_blanks(v);
    if (!isdigit((unsigned char)*v)) return -1; /* rejects "", "-1", "+5", "abc" */
    size_t val;
    if (!read_digits(&v, &val)) return -1;
    v = skip_blanks(v);
    if (*v != '\0' && *v != '\r' && *v != '\n') return -1; /* trailing junk: "12abc", "1 2" */
    *out = val;
    return 0;
}

#define CL_NAME_LEN 15 /* strlen("content-length:") */
#define TE_NAME_LEN 18 /* strlen("transfer-encoding:") */

/* Content-Length line of ll bytes at p: record its value, or flag it invalid when it is not
 * plain digits, too long, or differs from an earlier Content-Length. */
static void framing_content_length(const char *p, size_t ll, HttpFraming *out) {
    char tmp[64];
    size_t vl = ll - CL_NAME_LEN;
    size_t v;
    if (vl >= sizeof(tmp)) {
        out->content_length_invalid = 1;
        return;
    }
    memcpy(tmp, p + CL_NAME_LEN, vl);
    tmp[vl] = '\0';
    if (http_parse_content_length(tmp, &v) != 0 ||
        (out->has_content_length && v != out->content_length)) {
        out->content_length_invalid = 1;
        return;
    }
    out->has_content_length = 1;
    out->content_length     = v;
}

/* Transfer-Encoding line of ll bytes at p: note it, and whether its value mentions "chunked". */
static void framing_transfer_encoding(const char *p, size_t ll, HttpFraming *out) {
    out->has_transfer_encoding = 1;
    for (size_t i = TE_NAME_LEN; i + 7 <= ll; i++) {
        if (strncasecmp(p + i, "chunked", 7) != 0) continue;
        out->chunked = 1;
        return;
    }
}

/* One header line of ll bytes (without its newline). */
static void framing_line(const char *p, size_t ll, HttpFraming *out) {
    if (ll >= CL_NAME_LEN && strncasecmp(p, "content-length:", CL_NAME_LEN) == 0)
        framing_content_length(p, ll, out);
    else if (ll >= TE_NAME_LEN && strncasecmp(p, "transfer-encoding:", TE_NAME_LEN) == 0)
        framing_transfer_encoding(p, ll, out);
}

void http_scan_framing(const char *hdrs, size_t len, HttpFraming *out) {
    memset(out, 0, sizeof(*out));
    const char *p = hdrs, *end = hdrs + len;
    while (p < end && *p != '\n') p++; /* skip the request line */
    if (p < end) p++;
    while (p < end) {
        const char *eol = memchr(p, '\n', (size_t)(end - p));
        framing_line(p, eol ? (size_t)(eol - p) : (size_t)(end - p), out);
        if (!eol) break;
        p = eol + 1;
    }
}
