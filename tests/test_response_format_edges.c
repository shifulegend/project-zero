/*
 * test_response_format_edges.c -- response_format "json_schema" at its limits: a $ref anywhere
 * is a 400 that names the keyword, nesting and enum sizes are bounded with a clear 400, and
 * literals that cannot be matched byte for byte are refused instead of silently changed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/chat_request.h"
#include "test_harness.h"

/* Parses a request whose response_format schema is `schema`; 1 when it is a 400 containing
 * `word` (NULL: accepted). */
static int verdict(const char *schema, const char *word) {
    size_t cap = strlen(schema) + 256;
    char *json = (char *)malloc(cap);
    snprintf(json, cap,
             "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"response_format\":"
             "{\"type\":\"json_schema\",\"json_schema\":{\"schema\":%s}}}",
             schema);
    ChatRequest req;
    chat_request_init(&req);
    TernaryError err = chat_request_parse(json, &req);
    int ok           = word ? err == TN_ERR_INVALID_ARGS && strstr(req.invalid, word) != NULL
                            : err == TN_OK && req.output.schema != NULL;
    if (!ok)
        printf("  schema %.80s -> %d \"%s\" (wanted %s)\n", schema, err, req.invalid,
               word ? word : "accepted");
    chat_request_free(&req);
    free(json);
    return ok;
}

static void test_ref_is_refused_by_name(void) {
    TEST_ASSERT(verdict("{\"$ref\":\"#/$defs/a\"}", "$ref"), "root $ref");
    TEST_ASSERT(verdict("{\"type\":\"object\",\"properties\":{\"a\":{\"$ref\":\"#/$defs/a\"}},"
                        "\"$defs\":{\"a\":{\"type\":\"string\"}}}",
                        "$"),
                "nested $ref / $defs");
    TEST_ASSERT(verdict("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\","
                        "\"items\":{\"$ref\":\"#\"}}}}",
                        "$ref"),
                "a recursive $ref in items names the keyword");
    TEST_ASSERT(verdict("{\"anyOf\":[{\"type\":\"string\"}]}", "anyOf"), "anyOf");
}

/* `levels` nested {"type":"object","properties":{"a": ...}} around a string. */
static char *nested(int levels) {
    size_t cap = (size_t)levels * 48 + 64;
    char *s    = (char *)calloc(1, cap);
    for (int i = 0; i < levels; i++) strcat(s, "{\"type\":\"object\",\"properties\":{\"a\":");
    strcat(s, "{\"type\":\"string\"}");
    for (int i = 0; i < levels; i++) strcat(s, "}}");
    return s;
}

static void test_depth_is_bounded(void) {
    char *ok = nested(14);
    TEST_ASSERT(verdict(ok, NULL), "14 levels are fine");
    free(ok);
    char *deep = nested(40);
    TEST_ASSERT(verdict(deep, "16 levels"), "40 levels are refused with the limit");
    free(deep);
    char *huge = nested(20000);
    TEST_ASSERT(verdict(huge, "256 levels"), "20000 levels are refused with the request limit");
    free(huge);
    /* arrays of arrays */
    char arr[2048] = "";
    for (int i = 0; i < 40; i++) strcat(arr, "{\"type\":\"array\",\"items\":");
    strcat(arr, "{\"type\":\"string\"}");
    for (int i = 0; i < 40; i++) strcat(arr, "}");
    TEST_ASSERT(verdict(arr, "16 levels"), "40 nested arrays");
}

static void test_enum_is_bounded(void) {
    char e[4096] = "{\"enum\":[";
    for (int i = 0; i < 65; i++) sprintf(e + strlen(e), "%s\"v%d\"", i ? "," : "", i);
    strcat(e, "]}");
    TEST_ASSERT(verdict(e, "more than 64"), "65 enum values");
    char *big = (char *)malloc(20000);
    strcpy(big, "{\"enum\":[\"");
    memset(big + strlen(big), 'x', 9000);
    strcpy(big + strlen(big), "\"]}");
    TEST_ASSERT(verdict(big, "enum"), "a 9000-byte enum value");
    free(big);
    char p[4096] = "{\"type\":\"object\",\"properties\":{";
    for (int i = 0; i < 65; i++)
        sprintf(p + strlen(p), "%s\"p%d\":{\"type\":\"string\"}", i ? "," : "", i);
    strcat(p, "}}");
    TEST_ASSERT(verdict(p, "more than 64"), "65 properties");
}

static void test_unmatchable_literals_are_refused(void) {
    TEST_ASSERT(verdict("{\"enum\":[\"a\\u0000b\"]}", "enum"), "an enum value with \\u0000");
    TEST_ASSERT(
        verdict("{\"type\":\"object\",\"properties\":{\"a\\u0000b\":{\"type\":\"string\"}}}",
                "\\u0000"),
        "a property name with \\u0000");
}

int main(void) {
    RUN_TEST(test_ref_is_refused_by_name);
    RUN_TEST(test_depth_is_bounded);
    RUN_TEST(test_enum_is_bounded);
    RUN_TEST(test_unmatchable_literals_are_refused);
    TEST_SUMMARY();
}
