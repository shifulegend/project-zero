/*
 * tests/test_chat_unsupported.c — OpenAI parameters the server cannot honour are named, and
 * switched-off values pass: tools, tool_choice, n, logprobs, top_logprobs, audio, modalities
 * (issues #91, #124). Checked directly and through chat_request_parse().
 */
#include <string.h>

#include "api/chat_request.h"
#include "api/chat_unsupported.h"
#include "test_harness.h"

typedef struct {
    const char *key;
    const char *value;
    const char *want; /* NULL = supported */
} Case;

static const Case CASES[] = {
    {"tools", "[{\"type\":\"function\"}]", "tools"},
    {"tools", " [ { } ] ", "tools"},
    {"tools", "[]", NULL},
    {"tools", " [ ] ", NULL},
    {"functions", "[{\"name\":\"f\"}]", "functions"},
    {"functions", "[]", NULL},
    {"tool_choice", "\"required\"", "tool_choice"},
    {"tool_choice", "{\"type\":\"function\",\"function\":{\"name\":\"f\"}}", "tool_choice"},
    {"tool_choice", "\"none\"", NULL},
    {"tool_choice", "\"auto\"", NULL},
    {"function_call", "\"f\"", "function_call"},
    {"function_call", "\"none\"", NULL},
    {"n", "2", "n > 1"},
    {"n", "16", "n > 1"},
    {"n", " 3 ", "n > 1"},
    {"n", "1", NULL},
    {"n", "1.0", NULL},
    {"n", "0", NULL},
    {"n", "\"2\"", NULL},
    {"n", "2abc", NULL},
    {"logprobs", "true", "logprobs"},
    {"logprobs", " true", "logprobs"},
    {"logprobs", "false", NULL},
    {"top_logprobs", "5", "top_logprobs"},
    {"top_logprobs", "1", "top_logprobs"},
    {"top_logprobs", "0", NULL},
    {"audio", "{\"voice\":\"alloy\",\"format\":\"wav\"}", "audio"},
    {"audio", "{}", NULL},
    {"modalities", "[\"text\",\"audio\"]", "modalities"},
    {"modalities", "[\"audio\"]", "modalities"},
    {"modalities", "[\"text\"]", NULL},
    {"modalities", "[ \"text\" ]", NULL},
    {"modalities", "[]", NULL},
    {"temperature", "0.5", NULL},
    {"user", "\"someone\"", NULL},
    {"tool", "[1]", NULL},
};

static void test_table(void) {
    int ok = 1;
    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++) {
        const char *got =
            chat_unsupported_param(CASES[i].key, CASES[i].value, strlen(CASES[i].value));
        int same = (got == NULL) == (CASES[i].want == NULL) &&
                   (got == NULL || strcmp(got, CASES[i].want) == 0);
        if (!same) {
            printf("  %s=%s: got %s, want %s\n", CASES[i].key, CASES[i].value, got ? got : "none",
                   CASES[i].want ? CASES[i].want : "none");
            ok = 0;
        }
    }
    TEST_ASSERT(ok, "every case names the right feature (or none)");
}

static void test_length_is_respected(void) {
    /* The value is not NUL-terminated at `len`: only its first `len` bytes count. */
    TEST_ASSERT(chat_unsupported_param("n", "2xyz", 1) != NULL, "n=2 cut out of a longer buffer");
    TEST_ASSERT(chat_unsupported_param("n", "12", 1) == NULL, "n=1 cut out of '12'");
}

static const char *parse_unsupported(const char *json) {
    ChatRequest req;
    chat_request_init(&req);
    TernaryError e = chat_request_parse(json, &req);
    const char *u  = e == TN_OK ? req.unsupported : "(parse error)";
    chat_request_free(&req);
    return u;
}

static void test_in_a_request(void) {
    const char *m = "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]";
    char body[512];
    snprintf(body, sizeof body, "{%s,\"tools\":[{\"type\":\"function\"}]}", m);
    const char *u = parse_unsupported(body);
    TEST_ASSERT(u && strcmp(u, "tools") == 0, "tools in a request is reported");
    snprintf(body, sizeof body, "{\"n\":2,%s,\"logprobs\":true}", m);
    u = parse_unsupported(body);
    TEST_ASSERT(u && strcmp(u, "n > 1") == 0, "the first unsupported field is the one reported");
    snprintf(body, sizeof body, "{%s,\"tools\":[],\"n\":1,\"logprobs\":false,\"temperature\":0.2}",
             m);
    TEST_ASSERT(parse_unsupported(body) == NULL, "switched-off fields pass");
    snprintf(body, sizeof body, "{%s,\"tools\":null,\"n\":null}", m);
    TEST_ASSERT(parse_unsupported(body) == NULL, "explicit nulls mean the default");
    snprintf(body, sizeof body, "{%s}", m);
    TEST_ASSERT(parse_unsupported(body) == NULL, "a plain request is untouched");
}

int main(void) {
    RUN_TEST(test_table);
    RUN_TEST(test_length_is_respected);
    RUN_TEST(test_in_a_request);
    TEST_SUMMARY();
}
