/*
 * test_chat_tools_reply.c — the tool calls read out of a model reply and the reply JSON
 * (api/chat_tools_output.c, api/chat_tools_reply.c).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/chat_request.h"
#include "api/chat_tools.h"
#include "api/chat_tools_output.h"
#include "api/chat_tools_reply.h"
#include "test_harness.h"

#define WEATHER                                                                                    \
    "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather\","   \
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},"          \
    "\"unit\":{\"enum\":[\"c\",\"f\"]}},\"required\":[\"city\"]}}}"
#define TIME "{\"type\":\"function\",\"function\":{\"name\":\"get_time\"}}"
#define USER "{\"role\":\"user\",\"content\":\"hi\"}"

/* A request body with `extra` members after the messages (leading comma included). */
static char *body(const char *messages, const char *extra) {
    char *b = (char *)malloc(strlen(messages) + strlen(extra) + 64);
    sprintf(b, "{\"messages\":[%s]%s}", messages, extra);
    return b;
}

static ChatRequest *tool_request(const char *messages, const char *extra) {
    ChatRequest *r = (ChatRequest *)malloc(sizeof(ChatRequest));
    char *b        = body(messages, extra);
    chat_request_init(r);
    TernaryError e = chat_request_parse(b, r);
    free(b);
    if (e != TN_OK) printf("  setup failed: %s\n", r->invalid);
    return r;
}

static ChatTools offered(void) {
    ChatRequest *r = tool_request(USER, ",\"tools\":[" WEATHER "," TIME "]");
    ChatTools t    = r->tools;
    memset(&r->tools, 0, sizeof(r->tools));
    chat_request_free(r);
    free(r);
    return t;
}

static void test_extract(void) {
    ChatTools t = offered();
    ToolReply r;
    TEST_ASSERT(chat_tools_extract(&t,
                                   "Let me look.\n<tool_call>\n{\"name\": \"get_weather\", "
                                   "\"arguments\": {\"city\": \"Paris\", \"unit\": \"c\"}}\n"
                                   "</tool_call>",
                                   "7-3", &r) == 1,
                "one tagged call");
    TEST_ASSERT(strcmp(r.calls[0].name, "get_weather") == 0 &&
                    strcmp(r.calls[0].arguments, "{\"city\":\"Paris\",\"unit\":\"c\"}") == 0,
                "name and compact arguments");
    TEST_ASSERT(strcmp(r.calls[0].id, "call_7-30") == 0, "id from the request id");
    TEST_ASSERT(r.content && strcmp(r.content, "Let me look.") == 0, "the text before the call");
    chat_tools_reply_free(&r);

    TEST_ASSERT(chat_tools_extract(&t,
                                   "<tool_call>{\"name\":\"get_time\",\"arguments\":{}}"
                                   "</tool_call><tool_call>{\"name\":\"get_weather\","
                                   "\"arguments\":{\"city\":\"A\"}}</tool_call>",
                                   "x", &r) == 2,
                "two calls");
    TEST_ASSERT(r.content == NULL && strcmp(r.calls[1].id, "call_x1") == 0, "no text, ids differ");
    chat_tools_reply_free(&r);

    TEST_ASSERT(
        chat_tools_extract(&t, "<tool_call>{\"name\":\"get_time\",\"arguments\":{}}", "x", &r) == 1,
        "the closing tag may be missing");
    chat_tools_reply_free(&r);
    TEST_ASSERT(chat_tools_extract(&t,
                                   "  {\"name\":\"get_weather\",\"arguments\":{\"city\":\"A\"}}\n",
                                   "x", &r) == 1 &&
                    r.content == NULL,
                "the whole reply as one call object");
    chat_tools_reply_free(&r);
    TEST_ASSERT(chat_tools_extract(&t, "{\"name\":\"get_time\",\"parameters\":{}}", "x", &r) == 1,
                "`parameters` is read as arguments");
    chat_tools_reply_free(&r);
    TEST_ASSERT(chat_tools_extract(&t, "{\"name\":\"get_time\",\"arguments\":\"{\\\"a\\\":1}\"}",
                                   "x", &r) == 1 &&
                    strcmp(r.calls[0].arguments, "{\"a\":1}") == 0,
                "arguments given as JSON text");
    chat_tools_reply_free(&r);

    static const char *const text_only[] = {
        "It is sunny.",
        "<tool_call>{\"name\":\"unknown\",\"arguments\":{}}</tool_call>",
        "<tool_call>not json</tool_call>",
        "<tool_call>{\"name\":\"get_time\",\"arguments\":5}</tool_call>",
        "{\"name\":\"get_time\",\"arguments\":{}} and then some text",
        "{\"name\":\"get_time\"",
        "",
    };
    for (size_t i = 0; i < sizeof(text_only) / sizeof(text_only[0]); i++) {
        int n = chat_tools_extract(&t, text_only[i], "x", &r);
        TEST_ASSERT(n == 0 && r.content && strcmp(r.content, text_only[i]) == 0, text_only[i]);
        chat_tools_reply_free(&r);
    }
    chat_tools_free(&t);
}

static void test_reply_json(void) {
    ChatTools t = offered();
    ToolReply r;
    chat_tools_extract(&t,
                       "Sure.<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"P\"}}"
                       "</tool_call>",
                       "id", &r);
    char *m = chat_tools_message_json(&r);
    TEST_ASSERT(m && strcmp(m,
                            "{\"role\":\"assistant\",\"content\":\"Sure.\",\"tool_calls\":[{\"id\":"
                            "\"call_id0\",\"type\":\"function\",\"function\":{\"name\":"
                            "\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"P\\\"}\"}}]}") == 0,
                m ? m : "(null)");
    free(m);
    chat_tools_reply_free(&r);
    chat_tools_extract(&t, "<tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call>", "i",
                       &r);
    m = chat_tools_message_json(&r);
    TEST_ASSERT(m && strstr(m, "\"content\":null,\"tool_calls\":["), "no text: content is null");
    free(m);
    chat_tools_reply_free(&r);
    chat_tools_extract(&t, "plain", "i", &r);
    m = chat_tools_message_json(&r);
    TEST_ASSERT(m && strcmp(m, "{\"role\":\"assistant\",\"content\":\"plain\"}") == 0,
                "no calls: no tool_calls key");
    free(m);
    chat_tools_reply_free(&r);
    chat_tools_free(&t);
}

int main(void) {
    RUN_TEST(test_extract);
    RUN_TEST(test_reply_json);
    TEST_SUMMARY();
}
