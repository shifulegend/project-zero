/*
 * api/chat_response_format.c — chat_parse_response_format(). See api/chat_response_format.h.
 */

#include "api/chat_response_format.h"

#include <stdio.h>
#include <string.h>

#include "api/json_scan.h"
#include "api/json_schema_compile.h"

/* Where the interesting members of "response_format" start in the request text. */
typedef struct {
    char type[32];
    int has_type;
    const char *schema; /* the value of response_format.json_schema.schema */
} Format;

/* Reads `"key":` and the whitespace after the colon; 0 on a malformed member. */
static int read_key(const char **p, char *key, size_t cap) {
    if (!json_parse_string(p, key, cap) || !json_expect_char(p, ':')) return 0;
    json_skip_ws(p);
    return 1;
}

/* Calls `member(p, key, user)` for each member of the object at *p and leaves *p after it. */
static int each_member(const char **p, int (*member)(const char **, const char *, void *),
                       void *user) {
    if (!json_expect_char(p, '{')) return 0;
    json_skip_ws(p);
    while (**p && **p != '}') {
        char key[64];
        if (!read_key(p, key, sizeof(key)) || !member(p, key, user)) return 0;
        json_skip_ws(p);
        if (**p == ',') (*p)++;
        json_skip_ws(p);
    }
    if (**p == '}') (*p)++; /* a body cut off here is read as before (golden: chat_request) */
    return 1;
}

/* A member of the "json_schema" object: only "schema" matters ("name", "strict", "description"
 * are read and ignored: the schema is always enforced). */
static int json_schema_member(const char **p, const char *key, void *user) {
    Format *f = (Format *)user;
    if (strcmp(key, "schema") == 0) f->schema = *p;
    json_skip_value(p);
    return 1;
}

static int format_member(const char **p, const char *key, void *user) {
    Format *f = (Format *)user;
    if (strcmp(key, "type") == 0) {
        f->has_type = 1;
        return json_parse_string(p, f->type, sizeof(f->type));
    }
    if (strcmp(key, "json_schema") == 0 && **p == '{') return each_member(p, json_schema_member, f);
    json_skip_value(p);
    return 1;
}

static TernaryError invalid(ChatRequest *req, const char *why) {
    snprintf(req->invalid, sizeof(req->invalid), "response_format: %s", why);
    return TN_ERR_INVALID_ARGS;
}

/* The schema text compiled into the request; a refusal names the keyword. */
static TernaryError compile_schema(const char *text, ChatRequest *req) {
    if (!text) return invalid(req, "json_schema.schema is required for type json_schema");
    char why[CHAT_INVALID_LEN - 48];
    if (!json_schema_compile(text, &req->output.schema, why, sizeof(why))) {
        snprintf(req->invalid, sizeof(req->invalid), "response_format.json_schema.schema: %s", why);
        return TN_ERR_INVALID_ARGS;
    }
    return TN_OK;
}

TernaryError chat_parse_response_format(const char **p, ChatRequest *req) {
    json_skip_ws(p);
    if (**p != '{') {
        json_skip_value(p);
        return TN_OK;
    }
    Format f;
    memset(&f, 0, sizeof(f));
    if (!each_member(p, format_member, &f)) return TN_ERR_JSON_PARSE;
    if (!f.has_type) return TN_OK;        /* no type: nothing asked */
    json_schema_free(req->output.schema); /* a repeated member replaces the earlier one */
    req->output.schema = NULL;
    if (strcmp(f.type, "json_schema") == 0) {
        TernaryError err = compile_schema(f.schema, req);
        if (err != TN_OK) return err;
    } else if (strcmp(f.type, "json_object") != 0 && strcmp(f.type, "text") != 0) {
        return invalid(req, "type must be 'text', 'json_object' or 'json_schema'");
    }
    req->output.json_mode = strcmp(f.type, "text") != 0;
    req->set_mask |= CHAT_SET_JSON_MODE;
    return TN_OK;
}
