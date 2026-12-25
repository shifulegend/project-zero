/*
 * api/chat_request_parse.c — chat_request_parse(): a request body into a ChatRequest. Plain
 * numbers and booleans go through a table (name, type, offset, set-mask bit); the fields with
 * their own shape (stop, watermark, mcts, chat_template, response_format, messages) have their own
 * small parsers. See api/chat_request.h.
 */

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/chat_request.h"
#include "api/chat_response_format.h"
#include "api/chat_tools.h"
#include "api/chat_unsupported.h"
#include "api/json_scan.h"
#include "config/pz_config.h"
#include "core/error.h"

/* Keep a parsed stop string (empty ones and those past the cap are dropped). Takes ownership. */
static void add_stop(ChatRequest *req, char *s) {
    if (req->output.n_stop < CHAT_MAX_STOP && s[0])
        req->output.stop[req->output.n_stop++] = s;
    else
        free(s);
}

/* One stop string at *p into the request. */
static TernaryError parse_stop_string(const char **p, ChatRequest *req) {
    char *s = json_parse_string_heap(p);
    if (!s) return TN_ERR_JSON_PARSE;
    add_stop(req, s);
    return TN_OK;
}

/* ["x", "y", ...] with the '[' still ahead. */
static TernaryError parse_stop_list(const char **p, ChatRequest *req) {
    if (!json_expect_char(p, '[')) return TN_ERR_JSON_PARSE;
    json_skip_ws(p);
    while (**p && **p != ']') {
        TernaryError err = parse_stop_string(p, req);
        if (err != TN_OK) return err;
        json_skip_ws(p);
        if (**p == ',') {
            (*p)++;
            json_skip_ws(p);
        }
    }
    return json_expect_char(p, ']') ? TN_OK : TN_ERR_JSON_PARSE;
}

/* "stop": "x" | ["x", "y", ...] | null */
static TernaryError parse_stop(const char **p, ChatRequest *req) {
    json_skip_ws(p);
    if (strncmp(*p, "null", 4) == 0) {
        *p += 4;
        return TN_OK;
    }
    TernaryError err = (**p == '"') ? parse_stop_string(p, req) : parse_stop_list(p, req);
    if (err == TN_OK) req->set_mask |= CHAT_SET_STOP;
    return err;
}

/* "enabled": bool inside the watermark object. */
static TernaryError parse_wm_enabled(const char **p, ChatRequest *req) {
    int e = json_parse_bool(p);
    if (e < 0) return TN_ERR_JSON_PARSE;
    req->watermark.enabled = (e == 1);
    req->set_mask |= CHAT_SET_WATERMARK;
    return TN_OK;
}

/* "key": string inside the watermark object (a later key replaces an earlier one). */
static TernaryError parse_wm_key(const char **p, ChatRequest *req) {
    char *k = json_parse_string_heap(p);
    if (!k) return TN_ERR_JSON_PARSE;
    free(req->watermark.key);
    req->watermark.key = k;
    return TN_OK;
}

/* The value of one watermark member `key`; unknown members are skipped. */
static TernaryError parse_wm_member(const char **p, ChatRequest *req, const char *key) {
    if (strcmp(key, "enabled") == 0) return parse_wm_enabled(p, req);
    if (strcmp(key, "key") == 0) return parse_wm_key(p, req);
    if (strcmp(key, "gamma") == 0) {
        req->watermark.gamma = (float)json_parse_number(p);
        req->set_mask |= CHAT_SET_WM_GAMMA;
    } else if (strcmp(key, "delta") == 0) {
        req->watermark.delta = (float)json_parse_number(p);
        req->set_mask |= CHAT_SET_WM_DELTA;
    } else {
        json_skip_value(p);
    }
    return TN_OK;
}

/* The members of the watermark object, the '{' already consumed; stops before the '}'. */
static TernaryError parse_wm_members(const char **p, ChatRequest *req) {
    while (**p && **p != '}') {
        json_skip_ws(p);
        if (**p == '}') break;
        char key[32];
        if (!json_parse_string(p, key, sizeof(key))) return TN_ERR_JSON_PARSE;
        if (!json_expect_char(p, ':')) return TN_ERR_JSON_PARSE;
        json_skip_ws(p);
        TernaryError err = parse_wm_member(p, req, key);
        if (err != TN_OK) return err;
        json_skip_ws(p);
        if (**p == ',') (*p)++;
    }
    return TN_OK;
}

/* "watermark": {"enabled": bool, "key": str, "gamma": n, "delta": n} | bool */
static TernaryError parse_watermark(const char **p, ChatRequest *req) {
    json_skip_ws(p);
    int b = json_parse_bool(p);
    if (b >= 0) {
        req->watermark.enabled = (b == 1);
        req->set_mask |= CHAT_SET_WATERMARK;
        return TN_OK;
    }
    if (!json_expect_char(p, '{')) return TN_ERR_JSON_PARSE;
    TernaryError err = parse_wm_members(p, req);
    if (err != TN_OK) return err;
    return json_expect_char(p, '}') ? TN_OK : TN_ERR_JSON_PARSE;
}

/* Position of the closing quote of the string whose opening quote is at *s (or of the
 * terminating NUL when it is unterminated); a backslash skips the next byte. */
static const char *string_end(const char *s) {
    for (s++; *s && *s != '"'; s++)
        if (*s == '\\' && s[1]) s++;
    return s;
}

/* 1 for an opening bracket, -1 for a closing one, 0 otherwise. */
static int bracket_step(char c) {
    if (c == '{' || c == '[') return 1;
    return (c == '}' || c == ']') ? -1 : 0;
}

/* 1 when `s` nests objects/arrays deeper than `max`. One iterative pass that
 * skips string contents (so brackets inside strings do not count). */
int json_too_deep(const char *s, int max) {
    int depth = 0;
    for (; *s; s++) {
        if (*s == '"') {
            s = string_end(s);
            if (!*s) break;
            continue;
        }
        int step = bracket_step(*s);
        if (step > 0 && ++depth > max) return 1;
        if (step < 0 && depth > 0) depth--;
    }
    return 0;
}

/* The fields that are one number or one boolean, straight into the request: JSON name, how to
 * store it, where, and which CHAT_SET_* bit records that the client sent it (0 = none). */
typedef enum { FIELD_FLOAT, FIELD_INT, FIELD_LLONG, FIELD_BOOL } FieldKind;

typedef struct {
    const char *name;
    FieldKind kind;
    size_t offset;
    unsigned mask;
    const char *key; /* pz config schema key whose range bounds the value (NULL = unbounded) */
} ScalarField;

static const ScalarField k_scalar_fields[] = {
    {"temperature", FIELD_FLOAT, offsetof(ChatRequest, sampling.temperature), CHAT_SET_TEMPERATURE,
     "temperature"},
    {"top_p", FIELD_FLOAT, offsetof(ChatRequest, sampling.top_p), CHAT_SET_TOP_P, "top-p"},
    {"max_tokens", FIELD_INT, offsetof(ChatRequest, output.max_tokens), CHAT_SET_MAX_TOKENS,
     "max-tokens"},
    {"max_completion_tokens", FIELD_INT, offsetof(ChatRequest, output.max_tokens),
     CHAT_SET_MAX_TOKENS, "max-tokens"},
    {"top_k", FIELD_INT, offsetof(ChatRequest, sampling.top_k), CHAT_SET_TOP_K, "top-k"},
    {"min_p", FIELD_FLOAT, offsetof(ChatRequest, sampling.min_p), CHAT_SET_MIN_P, "min-p"},
    {"repetition_penalty", FIELD_FLOAT, offsetof(ChatRequest, sampling.repetition_penalty),
     CHAT_SET_REP_PENALTY, "repeat-penalty"},
    {"repeat_penalty", FIELD_FLOAT, offsetof(ChatRequest, sampling.repetition_penalty),
     CHAT_SET_REP_PENALTY, "repeat-penalty"},
    {"presence_penalty", FIELD_FLOAT, offsetof(ChatRequest, sampling.presence_penalty),
     CHAT_SET_PRES_PENALTY, "presence-penalty"},
    {"frequency_penalty", FIELD_FLOAT, offsetof(ChatRequest, sampling.frequency_penalty),
     CHAT_SET_FREQ_PENALTY, "frequency-penalty"},
    {"penalty_last_n", FIELD_INT, offsetof(ChatRequest, sampling.penalty_last_n),
     CHAT_SET_PENALTY_N, "repeat-last-n"},
    {"repeat_last_n", FIELD_INT, offsetof(ChatRequest, sampling.penalty_last_n), CHAT_SET_PENALTY_N,
     "repeat-last-n"},
    {"seed", FIELD_LLONG, offsetof(ChatRequest, sampling.seed), CHAT_SET_SEED, "seed"},
    {"best_of", FIELD_INT, offsetof(ChatRequest, search.best_of), CHAT_SET_BEST_OF, NULL},
    {"ignore_eos", FIELD_BOOL, offsetof(ChatRequest, output.ignore_eos), CHAT_SET_IGNORE_EOS, NULL},
    {"cache_prompt", FIELD_BOOL, offsetof(ChatRequest, cache_prompt), CHAT_SET_CACHE_PROMPT, NULL},
    {"stream", FIELD_BOOL, offsetof(ChatRequest, output.stream), 0, NULL},
};

/* The keys of the "mcts" object (the CHAT_SET_MCTS bit is set for the whole field). */
static const ScalarField k_mcts_fields[] = {
    {"simulations", FIELD_INT, offsetof(ChatRequest, search.mcts.simulations), 0, NULL},
    {"expand", FIELD_INT, offsetof(ChatRequest, search.mcts.expand), 0, NULL},
    {"max_depth", FIELD_INT, offsetof(ChatRequest, search.mcts.max_depth), 0, NULL},
    {"step_tokens", FIELD_INT, offsetof(ChatRequest, search.mcts.step_tokens), 0, NULL},
    {"c", FIELD_FLOAT, offsetof(ChatRequest, search.mcts.c_ucb), 0, NULL},
    {"temperature", FIELD_FLOAT, offsetof(ChatRequest, search.mcts.temperature), 0, NULL},
};

static const ScalarField *find_field(const ScalarField *table, size_t n, const char *key) {
    for (size_t i = 0; i < n; i++)
        if (strcmp(key, table[i].name) == 0) return &table[i];
    return NULL;
}

static void store_number(FieldKind kind, char *dst, double v) {
    if (kind == FIELD_FLOAT)
        *(float *)dst = (float)v;
    else if (kind == FIELD_INT)
        *(int *)dst = (int)v;
    else
        *(long long *)dst = (long long)v;
}

/* A bounded field's number must lie in its schema key's range (the one `pz config` and the CLI
 * enforce); a miss records "<field>: <v> is outside <lo>..<hi>" for the 400 and fails. */
static TernaryError check_range(ChatRequest *req, const ScalarField *f, double v) {
    const PzCfgKey *k = f->key ? pz_config_find_key(f->key) : NULL;
    if (!k || pz_config_check_number(k, f->name, v, req->invalid, sizeof(req->invalid)) == 0)
        return TN_OK;
    return TN_ERR_INVALID_ARGS;
}

/* The JSON number of field `f`. Text that is no number ("hot", an empty value) or that is not
 * finite ("1e999") used to read as 0 / infinity and was stored; it is now a 400 naming the field
 * (2026-12-24). */
static TernaryError read_number(const char **p, ChatRequest *req, const ScalarField *f, double *v) {
    json_skip_ws(p);
    const char *start = *p;
    *v                = json_parse_number(p);
    if (*p != start && isfinite(*v)) return TN_OK;
    snprintf(req->invalid, sizeof(req->invalid), "%s: expected a finite number", f->name);
    return TN_ERR_INVALID_ARGS;
}

/* Reads the value of scalar field `f` into the request and records its set-mask bit. */
static TernaryError parse_scalar(const char **p, ChatRequest *req, const ScalarField *f) {
    char *dst = (char *)req + f->offset;
    if (f->kind == FIELD_BOOL) {
        int b = json_parse_bool(p);
        if (b < 0) return TN_ERR_JSON_PARSE;
        *(bool *)dst = (b == 1);
    } else {
        double v;
        TernaryError err = read_number(p, req, f, &v);
        if (err == TN_OK) err = check_range(req, f, v);
        if (err != TN_OK) return err;
        store_number(f->kind, dst, v);
    }
    req->set_mask |= f->mask;
    return TN_OK;
}

/* Reads `"key":` and the whitespace after the colon; 0 on a malformed member. */
static int read_member_key(const char **p, char *key, size_t cap) {
    if (!json_parse_string(p, key, cap)) return 0;
    if (!json_expect_char(p, ':')) return 0;
    json_skip_ws(p);
    return 1;
}

/* "mcts": N (simulations) | {"simulations", "expand", "max_depth", "step_tokens", "c",
 * "temperature"}; unknown keys inside the object are skipped. */
static TernaryError parse_mcts(const char **p, ChatRequest *req) {
    json_skip_ws(p);
    if (**p != '{') {
        req->search.mcts.simulations = (int)json_parse_number(p);
        req->set_mask |= CHAT_SET_MCTS;
        return TN_OK;
    }
    (*p)++;
    while (**p && **p != '}') {
        json_skip_ws(p);
        if (**p == '}') break;
        char mk[32];
        if (!read_member_key(p, mk, sizeof(mk))) return TN_ERR_JSON_PARSE;
        const ScalarField *f = find_field(k_mcts_fields, sizeof(k_mcts_fields) / sizeof(*f), mk);
        if (f)
            parse_scalar(p, req, f);
        else
            json_skip_value(p);
        json_skip_ws(p);
        if (**p == ',') (*p)++;
    }
    if (**p != '}') return TN_ERR_JSON_PARSE;
    (*p)++;
    req->set_mask |= CHAT_SET_MCTS;
    return TN_OK;
}

/* "chat_template": string | null; "" and null mean the server's template */
static TernaryError parse_chat_template(const char **p, ChatRequest *req) {
    json_skip_ws(p);
    if (strncmp(*p, "null", 4) == 0) {
        *p += 4; /* null = use the server's template */
        return TN_OK;
    }
    char *t = json_parse_string_heap(p);
    if (!t) return TN_ERR_JSON_PARSE;
    if (strlen(t) > CHAT_MAX_TEMPLATE) {
        free(t);
        return TN_ERR_INVALID_ARGS;
    }
    free(req->chat_template);
    req->chat_template = NULL;
    if (t[0]) {
        req->chat_template = t;
        req->set_mask |= CHAT_SET_CHAT_TEMPLATE;
    } else
        free(t); /* "" = use the server's template */
    return TN_OK;
}

/* The rest of a "prompt" array after its first string: any further element means a batch of
 * prompts, which this server does not run. Consumes through the closing ']'. */
static TernaryError skip_prompt_tail(const char **p, ChatRequest *req) {
    json_skip_ws(p);
    while (**p && **p != ']') {
        if (!req->unsupported) req->unsupported = "prompt (an array of several prompts)";
        if (**p == ',') (*p)++;
        json_skip_ws(p);
        const char *before = *p;
        json_skip_value(p);
        if (*p == before) return TN_ERR_JSON_PARSE;
        json_skip_ws(p);
    }
    return json_expect_char(p, ']') ? TN_OK : TN_ERR_JSON_PARSE;
}

/* "prompt": "text" | ["text"] (POST /v1/completions). Anything else (token ids, a number) leaves
 * the prompt unset, so the route answers 400. */
static TernaryError parse_prompt(const char **p, ChatRequest *req) {
    json_skip_ws(p);
    const char *start = *p;
    if (**p == '[') {
        (*p)++;
        json_skip_ws(p);
    }
    if (**p != '"') {
        *p = start;
        json_skip_value(p);
        return TN_OK;
    }
    char *s = json_parse_string_heap(p);
    if (!s) return TN_ERR_JSON_PARSE;
    free(req->prompt);
    req->prompt = s;
    return *start == '[' ? skip_prompt_tail(p, req) : TN_OK;
}

/* The fields with their own parser, after the scalar table. */
static const struct {
    const char *name;
    TernaryError (*parse)(const char **p, ChatRequest *req);
} k_object_fields[] = {
    {"stop", parse_stop},
    {"watermark", parse_watermark},
    {"mcts", parse_mcts},
    {"chat_template", parse_chat_template},
    {"response_format", chat_parse_response_format},
    {"tools", chat_parse_tools},
    {"tool_choice", chat_parse_tool_choice},
    {"prompt", parse_prompt},
};

/* One top-level field of the request, the key already read and the colon consumed. An explicit
 * null means "use the default" for any field except model and messages; unknown fields are
 * skipped whole. */
static TernaryError parse_request_field(const char **p, ChatRequest *req, const char *key) {
    if (strcmp(key, "model") == 0)
        return json_parse_string(p, req->model, sizeof(req->model)) ? TN_OK : TN_ERR_JSON_PARSE;
    if (strcmp(key, "messages") == 0) return json_parse_messages(p, req);
    if (strncmp(*p, "null", 4) == 0) {
        *p += 4;
        return TN_OK;
    }
    const ScalarField *f = find_field(k_scalar_fields, sizeof(k_scalar_fields) / sizeof(*f), key);
    if (f) return parse_scalar(p, req, f);
    for (size_t i = 0; i < sizeof(k_object_fields) / sizeof(k_object_fields[0]); i++)
        if (strcmp(key, k_object_fields[i].name) == 0) return k_object_fields[i].parse(p, req);
    const char *start = *p;
    json_skip_value(p);
    if (!req->unsupported)
        req->unsupported = chat_unsupported_param(key, start, (size_t)(*p - start));
    return TN_OK;
}

/* One `"key": value` member of the top-level object at *p, the key still ahead. */
static TernaryError parse_member(const char **p, ChatRequest *req) {
    char key[128];
    if (!json_parse_string(p, key, sizeof(key))) return TN_ERR_JSON_PARSE;
    if (!json_expect_char(p, ':')) return TN_ERR_JSON_PARSE;
    json_skip_ws(p);
    return parse_request_field(p, req, key);
}

/*
 * Parse a raw JSON request body into *req.
 * req must have been initialised with chat_request_init() first.
 */
TernaryError chat_request_parse(const char *json_body, ChatRequest *req) {
    if (!json_body || !req) return TN_ERR_INVALID_ARGS;
    if (json_too_deep(json_body, JSON_MAX_DEPTH)) {
        snprintf(req->invalid, sizeof(req->invalid),
                 "the request nests objects or arrays deeper "
                 "than %d levels",
                 JSON_MAX_DEPTH);
        return TN_ERR_INVALID_ARGS;
    }

    const char *p = json_body;
    json_skip_ws(&p);
    if (*p != '{') return TN_ERR_JSON_PARSE;
    p++; /* skip '{' */

    while (*p && *p != '}') {
        json_skip_ws(&p);
        if (*p == '}') break;
        TernaryError err = parse_member(&p, req);
        if (err != TN_OK) return err;
        json_skip_ws(&p);
        if (*p == ',') p++;
    }
    return chat_tools_finalize(req);
}
