#ifndef TN_CLI_HTTP_FETCH_H
#define TN_CLI_HTTP_FETCH_H

/*
 * cli/http_fetch — one file download through curl, no shell (2026-12-24, issue #132). The same
 * transport the starter-model download uses: the program is run with an argv, the scheme is
 * pinned (https, or a user-chosen loopback http / file endpoint for tests and mirrors) and so is
 * every redirect. A bearer token is handed to curl through a 0600 config file, never through
 * argv or the log, and only on https.
 */

#include <stddef.h>

typedef struct {
    const char *url;
    const char *dest;  /* written in place; with resume, appended to */
    const char *proto; /* "https" (default when NULL), "http" (loopback only) or "file" */
    const char *token; /* NULL = none; used only when proto is https */
    int resume;        /* continue a partial dest (curl -C -) */
    int progress;      /* show curl's progress bar on the terminal */
} PzFetch;

#define PZ_FETCH_NO_CURL (-1)   /* curl could not be started */
#define PZ_FETCH_BAD_TOKEN (-2) /* the token has characters a token never has; nothing was run */
#define PZ_FETCH_BAD_RANGE (33) /* curl: the server does not honour a resume */

/* Runs curl. Returns 0 on success, a PZ_FETCH_* code, or curl's own positive exit code. */
int pz_fetch(const PzFetch *f);

/* 1 when `token` is made only of characters a Hugging Face token has (letters, digits, `_-.~+/=`)
 * and is at most 512 long, so it can sit inside a quoted curl config line. */
int pz_token_ok(const char *token);

#endif /* TN_CLI_HTTP_FETCH_H */
