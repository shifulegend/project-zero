/*
 * api/embeddings_request.c -- the body of POST /v1/embeddings into an EmbeddingsRequest. See
 * api/embeddings_request.h.
 */

#include "api/embeddings_request.h"

#include <stdlib.h>
#include <string.h>

#include "api/json_scan.h"

void embeddings_request_init(EmbeddingsRequest *req) {
    if (!req) return;
    memset(req, 0, sizeof(*req));
    strncpy(req->model, "local", sizeof(req->model) - 1);
}

void embeddings_request_free(EmbeddingsRequest *req) {
    if (!req) return;
    for (int i = 0; i < req->n_inputs; i++) free(req->inputs[i]);
    req->n_inputs = 0;
}

/* Keeps one input string (takes ownership of `s`); an empty, oversized or surplus one is
 * refused. */
static TernaryError add_input(EmbeddingsRequest *req, char *s) {
    if (!s) return TN_ERR_JSON_PARSE;
    if (!s[0] || strlen(s) > CHAT_MAX_CONTENT || req->n_inputs >= EMBED_MAX_INPUTS) {
        free(s);
        return TN_ERR_INVALID_ARGS;
    }
    req->inputs[req->n_inputs++] = s;
    return TN_OK;
}

/* One array element: a string is an input; a number or a nested array is a token-id input, which
 * needs the model's own token ids and is not served. */
static TernaryError parse_input_element(const char **p, EmbeddingsRequest *req) {
    json_skip_ws(p);
    if (**p == '"') return add_input(req, json_parse_string_heap(p));
    const char *before = *p;
    json_skip_value(p);
    if (*p == before) return TN_ERR_JSON_PARSE;
    if (!req->unsupported) req->unsupported = "input (token arrays)";
    return TN_OK;
}

static TernaryError parse_input_array(const char **p, EmbeddingsRequest *req) {
    (*p)++;
    json_skip_ws(p);
    while (**p && **p != ']') {
        TernaryError err = parse_input_element(p, req);
        if (err != TN_OK) return err;
        json_skip_ws(p);
        if (**p == ',') (*p)++;
        json_skip_ws(p);
    }
    return json_expect_char(p, ']') ? TN_OK : TN_ERR_JSON_PARSE;
}

/* "input": "text" | ["text", ...] */
static TernaryError parse_input(const char **p, EmbeddingsRequest *req) {
    json_skip_ws(p);
    if (**p == '"') return add_input(req, json_parse_string_heap(p));
    if (**p == '[') return parse_input_array(p, req);
    json_skip_value(p);
    return TN_ERR_INVALID_ARGS;
}

/* "encoding_format": "float" (default) | "base64"; anything else is not served. */
static TernaryError parse_encoding(const char **p, EmbeddingsRequest *req) {
    char fmt[16];
    if (!json_parse_string(p, fmt, sizeof(fmt))) {
        json_skip_value(p);
        if (!req->unsupported) req->unsupported = "encoding_format";
        return TN_OK;
    }
    req->base64 = strcmp(fmt, "base64") == 0;
    if (!req->base64 && strcmp(fmt, "float") != 0 && !req->unsupported)
        req->unsupported = "encoding_format";
    return TN_OK;
}

/* One top-level member, key and colon consumed. null means "default"; unknown members are
 * skipped, "dimensions" (a shortened vector) is reported. */
static TernaryError parse_member(const char **p, EmbeddingsRequest *req, const char *key) {
    if (!**p) return TN_ERR_JSON_PARSE; /* the body ends before the value */
    if (strncmp(*p, "null", 4) == 0) {
        *p += 4;
        return TN_OK;
    }
    if (strcmp(key, "input") == 0) return parse_input(p, req);
    if (strcmp(key, "model") == 0) {
        if (**p == '"')
            return json_parse_string(p, req->model, sizeof(req->model)) ? TN_OK : TN_ERR_JSON_PARSE;
    } else if (strcmp(key, "encoding_format") == 0) {
        return parse_encoding(p, req);
    } else if (strcmp(key, "dimensions") == 0 && !req->unsupported) {
        req->unsupported = "dimensions";
    }
    json_skip_value(p);
    return TN_OK;
}

/* The members of the top-level object, the cursor just past its '{'. */
static TernaryError parse_members(const char **p, EmbeddingsRequest *req) {
    while (**p && **p != '}') {
        json_skip_ws(p);
        if (**p == '}') break;
        char key[64];
        if (!json_parse_string(p, key, sizeof(key)) || !json_expect_char(p, ':'))
            return TN_ERR_JSON_PARSE;
        json_skip_ws(p);
        TernaryError err = parse_member(p, req, key);
        if (err != TN_OK) return err;
        json_skip_ws(p);
        if (**p == ',') (*p)++;
    }
    return **p == '}' ? TN_OK : TN_ERR_JSON_PARSE;
}

TernaryError embeddings_request_parse(const char *json_body, EmbeddingsRequest *req) {
    if (!json_body || !req) return TN_ERR_INVALID_ARGS;
    if (json_too_deep(json_body, JSON_MAX_DEPTH)) return TN_ERR_JSON_PARSE;
    const char *p = json_body;
    json_skip_ws(&p);
    if (*p != '{') return TN_ERR_JSON_PARSE;
    p++;
    TernaryError err = parse_members(&p, req);
    if (err != TN_OK) return err;
    return (req->n_inputs > 0 || req->unsupported) ? TN_OK : TN_ERR_INVALID_ARGS;
}

const char *embeddings_request_error_message(TernaryError err) {
    if (err == TN_ERR_INVALID_ARGS)
        return "'input' must be a non-empty string or an array of up to 64 non-empty strings "
               "(at most 64 KiB each)";
    return "Invalid JSON in request body";
}
