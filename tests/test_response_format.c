/*
 * test_response_format.c -- chat_request_parse() accepts response_format "text", "json_object" and
 * "json_schema" (compiled into req.output.schema) and refuses any other type, a missing schema or
 * an unsupported schema keyword (naming it) instead of silently ignoring it.
 */
#include <stdio.h>
#include <string.h>

#include "api/chat_request.h"

static int g_fail;

/* One json_schema body: its parse result, schema presence, and a word the message must hold. */
static int one_schema(const char *head, const char *rf, TernaryError want, int has_schema,
                      const char *word) {
    char json[1024];
    snprintf(json, sizeof(json), "%s%s}", head, rf);
    ChatRequest req;
    chat_request_init(&req);
    TernaryError err = chat_request_parse(json, &req);
    int ok           = err == want && (req.output.schema != NULL) == has_schema;
    if (word) ok = ok && strstr(req.invalid, word) != NULL;
    if (want == TN_OK) ok = ok && req.output.json_mode == 1;
    printf("%s: response_format %s\n", ok ? "ok" : "FAIL", rf);
    if (!ok) printf("   invalid=\"%s\"\n", req.invalid);
    chat_request_free(&req);
    return !ok;
}

static int check_json_schema(const char *head) {
    static const char *const obj = "\"schema\":{\"type\":\"object\",\"properties\":"
                                   "{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]}";
    char rf[512];
    int bad = 0;
    snprintf(rf, sizeof(rf),
             "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"n\",%s,"
             "\"strict\":true}}",
             obj);
    bad += one_schema(head, rf, TN_OK, 1, NULL);
    snprintf(rf, sizeof(rf), "{\"json_schema\":{%s},\"type\":\"json_schema\"}", obj);
    bad += one_schema(head, rf, TN_OK, 1, NULL); /* members in any order */
    bad += one_schema(head,
                      "{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{\"type\":"
                      "\"string\",\"pattern\":\"x\"}}}",
                      TN_ERR_INVALID_ARGS, 0, "\"pattern\"");
    bad += one_schema(head, "{\"type\":\"json_schema\"}", TN_ERR_INVALID_ARGS, 0, "schema");
    bad += one_schema(head, "{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{}}}",
                      TN_ERR_INVALID_ARGS, 0, "type");
    bad += one_schema(head, "{\"type\":\"grammar\"}", TN_ERR_INVALID_ARGS, 0, "json_schema");
    return bad;
}

int main(void) {
    const char *head =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"response_format\":";
    struct {
        const char *rf;
        TernaryError want;
        int json_mode;
    } cases[] = {
        {"{\"type\":\"json_object\"}", TN_OK, 1},
        {"{\"type\":\"text\"}", TN_OK, 0},
        {"{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\"}}", TN_ERR_INVALID_ARGS, 0},
        {"{\"type\":\"grammar\"}", TN_ERR_INVALID_ARGS, 0},
        {"{\"type\":\"\"}", TN_ERR_INVALID_ARGS, 0},
        {"{}", TN_OK, 0},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char json[512];
        snprintf(json, sizeof(json), "%s%s}", head, cases[i].rf);
        ChatRequest req;
        chat_request_init(&req);
        TernaryError err = chat_request_parse(json, &req);
        int ok =
            err == cases[i].want && (err != TN_OK || req.output.json_mode == cases[i].json_mode);
        printf("%s: response_format %s\n", ok ? "ok" : "FAIL", cases[i].rf);
        g_fail += !ok;
        chat_request_free(&req);
    }
    g_fail += check_json_schema(head);
    printf("=== %s ===\n", g_fail ? "FAILED" : "response_format tests passed");
    return g_fail ? 1 : 0;
}
