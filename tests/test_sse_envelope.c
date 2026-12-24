/*
 * tests/test_sse_envelope.c — every chat chunk and response names its `created` time and `model`
 * (OpenAI's envelope), the stream opens with a delta of {"role":"assistant"}, and a model name
 * with quotes or control characters stays valid JSON. The expected strings are exact.
 */
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "api/sse_stream.h"
#include "test_harness.h"

/* created is past 2^31 on purpose: a 32-bit format would cut it. */
static const SseIdent WHO = {"abc", 4102444800LL, "my \"model\"\n", 0};
#define HEAD_JSON                                                                                  \
    "{\"id\":\"chatcmpl-abc\",\"object\":\"chat.completion.chunk\",\"created\":4102444800,"        \
    "\"model\":\"my \\\"model\\\"\\n\","

/* Runs `write` into a pipe and returns what it wrote. */
static void capture(char *buf, size_t cap, void (*write_fn)(int)) {
    int pf[2];
    buf[0] = '\0';
    if (pipe(pf) < 0) return;
    write_fn(pf[1]);
    close(pf[1]);
    ssize_t n = read(pf[0], buf, cap - 1);
    close(pf[0]);
    buf[n > 0 ? n : 0] = '\0';
}

static void write_role(int fd) {
    sse_write_role(fd, &WHO);
}
static void write_token(int fd) {
    sse_write_token(fd, &WHO, "a\"b");
}
static void write_done(int fd) {
    sse_write_done_ex(fd, &WHO, "length", 3, 4, 1);
}

static void test_stream_chunks(void) {
    char buf[2048];
    capture(buf, sizeof buf, write_role);
    TEST_ASSERT(strcmp(buf, "data: " HEAD_JSON "\"choices\":[{\"index\":0,\"delta\":{\"role\":"
                            "\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n") == 0,
                "the role chunk is exact");
    capture(buf, sizeof buf, write_token);
    TEST_ASSERT(strcmp(buf, "data: " HEAD_JSON "\"choices\":[{\"index\":0,\"delta\":{\"content\":"
                            "\"a\\\"b\"},\"finish_reason\":null}]}\n\n") == 0,
                "a token chunk is exact and escaped");
    capture(buf, sizeof buf, write_done);
    TEST_ASSERT(strcmp(buf, "data: " HEAD_JSON "\"choices\":[{\"index\":0,\"delta\":{},"
                            "\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":3,"
                            "\"completion_tokens\":4,\"total_tokens\":7,\"prompt_tokens_details\":"
                            "{\"cached_tokens\":1}}}\n\ndata: [DONE]\n\n") == 0,
                "the final chunk carries usage and [DONE]");
}

static void test_full_response(void) {
    char *full = sse_format_full_response_ex(&WHO, "hi \"there\"", "stop", 1, 2, 0);
    TEST_ASSERT(full != NULL &&
                    strcmp(full, "{\"id\":\"chatcmpl-abc\",\"object\":\"chat.completion\","
                                 "\"created\":4102444800,\"model\":\"my \\\"model\\\"\\n\","
                                 "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                                 "\"content\":\"hi \\\"there\\\"\"},\"finish_reason\":\"stop\"}],"
                                 "\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2,"
                                 "\"total_tokens\":3,\"prompt_tokens_details\":"
                                 "{\"cached_tokens\":0}}}") == 0,
                "the full response is exact");
    free(full);
}

static void test_defaults(void) {
    const SseIdent bare = {"x", 5, NULL, 0};
    char *full          = sse_format_full_response(&bare, "t");
    TEST_ASSERT(full && strstr(full, "\"created\":5,\"model\":\"local-model\"") != NULL,
                "no model name is written as local-model");
    free(full);
    const SseIdent empty = {"x", 5, "", 0};
    full                 = sse_format_full_response(&empty, "t");
    TEST_ASSERT(full && strstr(full, "\"model\":\"local-model\"") != NULL,
                "an empty model name is written as local-model");
    free(full);
    TEST_ASSERT(sse_format_full_response(NULL, "t") == NULL, "no identity: no response");
    TEST_ASSERT(sse_write_role(1, NULL) == -1, "no identity: no role chunk");
    const SseIdent no_id = {NULL, 5, "m", 0};
    TEST_ASSERT(sse_format_full_response(&no_id, "t") == NULL, "no request id: no response");
    TEST_ASSERT(sse_write_done(1, &no_id) == -1, "no request id: no final chunk");
}

int main(void) {
    RUN_TEST(test_stream_chunks);
    RUN_TEST(test_full_response);
    RUN_TEST(test_defaults);
    TEST_SUMMARY();
}
