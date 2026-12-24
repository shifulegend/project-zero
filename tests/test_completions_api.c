/*
 * tests/test_completions_api.c -- the pieces of POST /v1/completions and POST /v1/embeddings that
 * need no model: the "prompt" field of the shared request parser, the parameters refused as
 * unsupported, the text_completion wire format, and the embeddings request/response.
 */
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "api/chat_request.h"
#include "api/embeddings_request.h"
#include "api/sse_stream.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "rag/embedder.h"
#include "test_harness.h"

static const char *parse_prompt(const char *json, char **prompt_out, const char **unsup) {
    ChatRequest req;
    chat_request_init(&req);
    TernaryError e = chat_request_parse(json, &req);
    *prompt_out    = req.prompt ? strdup(req.prompt) : NULL;
    *unsup         = req.unsupported;
    chat_request_free(&req);
    return e == TN_OK ? "ok" : "error";
}

static void test_prompt_field(void) {
    char *p;
    const char *u;
    TEST_ASSERT(strcmp(parse_prompt("{\"prompt\":\"Once upon\",\"max_tokens\":4}", &p, &u), "ok") ==
                        0 &&
                    p && strcmp(p, "Once upon") == 0 && !u,
                "a string prompt is kept");
    free(p);
    parse_prompt("{\"prompt\":[\"only one\"]}", &p, &u);
    TEST_ASSERT(p && strcmp(p, "only one") == 0 && !u, "a one-element array is the prompt");
    free(p);
    parse_prompt("{\"prompt\":[\"a\",\"b\"]}", &p, &u);
    TEST_ASSERT(u && strstr(u, "prompt") != NULL, "several prompts are reported as unsupported");
    free(p);
    parse_prompt("{\"prompt\":[1,2,3]}", &p, &u);
    TEST_ASSERT(p == NULL, "a token-id prompt is not a text prompt");
    free(p);
    parse_prompt("{\"prompt\":null}", &p, &u);
    TEST_ASSERT(p == NULL && !u, "null prompt is absent");
    free(p);
    parse_prompt("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", &p, &u);
    TEST_ASSERT(p == NULL, "a chat request has no prompt");
    free(p);
}

static void test_unsupported_completion_params(void) {
    static const char *bad[]  = {"{\"prompt\":\"x\",\"echo\":true}",
                                 "{\"prompt\":\"x\",\"suffix\":\"tail\"}",
                                 "{\"prompt\":\"x\",\"logprobs\":5}", "{\"prompt\":\"x\",\"n\":2}"};
    static const char *good[] = {"{\"prompt\":\"x\",\"echo\":false}",
                                 "{\"prompt\":\"x\",\"suffix\":null}",
                                 "{\"prompt\":\"x\",\"logprobs\":null}",
                                 "{\"prompt\":\"x\",\"logprobs\":0}", "{\"prompt\":\"x\",\"n\":1}"};
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); i++) {
        char *p;
        const char *u;
        parse_prompt(bad[i], &p, &u);
        TEST_ASSERT(u != NULL, bad[i]);
        free(p);
    }
    for (size_t i = 0; i < sizeof(good) / sizeof(*good); i++) {
        char *p;
        const char *u;
        parse_prompt(good[i], &p, &u);
        TEST_ASSERT(u == NULL, good[i]);
        free(p);
    }
}

static const SseIdent CWHO = {"abc", 4102444800LL, "m", 1};
#define CHEAD                                                                                      \
    "{\"id\":\"cmpl-abc\",\"object\":\"text_completion\",\"created\":4102444800,\"model\":\"m\","

static void capture(char *buf, size_t cap, void (*fn)(int)) {
    int pf[2];
    buf[0] = '\0';
    if (pipe(pf) < 0) return;
    fn(pf[1]);
    close(pf[1]);
    ssize_t n = read(pf[0], buf, cap - 1);
    close(pf[0]);
    buf[n > 0 ? n : 0] = '\0';
}
static void w_token(int fd) {
    sse_write_token(fd, &CWHO, "a\"b");
}
static void w_done(int fd) {
    sse_write_done_ex(fd, &CWHO, "length", 3, 4, 1);
}

static void test_completion_wire_format(void) {
    char buf[2048];
    capture(buf, sizeof buf, w_token);
    TEST_ASSERT(strcmp(buf, "data: " CHEAD "\"choices\":[{\"text\":\"a\\\"b\",\"index\":0,"
                            "\"logprobs\":null,\"finish_reason\":null}]}\n\n") == 0,
                "a streamed completion chunk is exact");
    capture(buf, sizeof buf, w_done);
    TEST_ASSERT(strcmp(buf, "data: " CHEAD "\"choices\":[{\"text\":\"\",\"index\":0,"
                            "\"logprobs\":null,\"finish_reason\":\"length\"}],\"usage\":{"
                            "\"prompt_tokens\":3,\"completion_tokens\":4,\"total_tokens\":7,"
                            "\"prompt_tokens_details\":{\"cached_tokens\":1}}}\n\n"
                            "data: [DONE]\n\n") == 0,
                "the final completion chunk carries usage and [DONE]");
    char *full = sse_format_full_response_ex(&CWHO, "hi", "stop", 1, 2, 0);
    TEST_ASSERT(full && strcmp(full, CHEAD "\"choices\":[{\"text\":\"hi\",\"index\":0,"
                                           "\"logprobs\":null,\"finish_reason\":\"stop\"}],"
                                           "\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2,"
                                           "\"total_tokens\":3,\"prompt_tokens_details\":{"
                                           "\"cached_tokens\":0}}}") == 0,
                "the full completion response is exact");
    free(full);
}

static TernaryError eparse(const char *json, EmbeddingsRequest *r) {
    embeddings_request_init(r);
    return embeddings_request_parse(json, r);
}

static void test_embeddings_request(void) {
    EmbeddingsRequest r;
    TEST_ASSERT(eparse("{\"model\":\"m\",\"input\":\"hello\"}", &r) == TN_OK && r.n_inputs == 1 &&
                    strcmp(r.inputs[0], "hello") == 0 && !r.base64 && !r.unsupported,
                "a string input");
    embeddings_request_free(&r);
    TEST_ASSERT(eparse("{\"input\":[\"a\",\"b\",\"c\"],\"encoding_format\":\"base64\"}", &r) ==
                        TN_OK &&
                    r.n_inputs == 3 && r.base64,
                "an array input and base64 output");
    embeddings_request_free(&r);
    TEST_ASSERT(eparse("{\"input\":\"x\",\"encoding_format\":\"float\",\"user\":\"u\"}", &r) ==
                        TN_OK &&
                    !r.base64 && !r.unsupported,
                "float format and user are fine");
    embeddings_request_free(&r);
}

static void test_embeddings_request_unsupported(void) {
    EmbeddingsRequest r;
    TEST_ASSERT(eparse("{\"input\":\"x\",\"dimensions\":8}", &r) == TN_OK && r.unsupported,
                "dimensions is reported as unsupported");
    embeddings_request_free(&r);
    TEST_ASSERT(eparse("{\"input\":\"x\",\"encoding_format\":\"hex\"}", &r) == TN_OK &&
                    r.unsupported,
                "an unknown encoding_format is reported");
    embeddings_request_free(&r);
    TEST_ASSERT(eparse("{\"input\":[[1,2],[3]]}", &r) == TN_OK && r.unsupported,
                "token-id arrays are reported as unsupported");
    embeddings_request_free(&r);
}

static void test_embeddings_request_refusals(void) {
    EmbeddingsRequest r;
    TEST_ASSERT(eparse("{\"model\":\"m\"}", &r) == TN_ERR_INVALID_ARGS, "no input is refused");
    embeddings_request_free(&r);
    TEST_ASSERT(eparse("{\"input\":\"\"}", &r) == TN_ERR_INVALID_ARGS, "empty input is refused");
    embeddings_request_free(&r);
    TEST_ASSERT(eparse("{\"input\":[]}", &r) == TN_ERR_INVALID_ARGS, "empty array is refused");
    embeddings_request_free(&r);
    TEST_ASSERT(eparse("{\"input\":5}", &r) == TN_ERR_INVALID_ARGS, "a number input is refused");
    embeddings_request_free(&r);
    TEST_ASSERT(eparse("{\"input\":", &r) == TN_ERR_JSON_PARSE, "malformed JSON is refused");
    embeddings_request_free(&r);
    char big[1024];
    int n = snprintf(big, sizeof big, "{\"input\":[");
    for (int i = 0; i < EMBED_MAX_INPUTS + 1; i++)
        n += snprintf(big + n, sizeof(big) - (size_t)n, "\"a\",");
    snprintf(big + n - 1, sizeof(big) - (size_t)n + 1, "]}");
    TEST_ASSERT(eparse(big, &r) == TN_ERR_INVALID_ARGS, "too many inputs are refused");
    embeddings_request_free(&r);
}

static void test_embeddings_response(void) {
    EmbeddingsRequest r;
    eparse("{\"input\":[\"a\",\"b\"]}", &r);
    const float vecs[4] = {1.0f, 0.5f, -0.25f, 0.0f};
    char *j             = embeddings_format_response(&r, vecs, 2, "m", 5);
    TEST_ASSERT(j && strcmp(j, "{\"object\":\"list\",\"data\":[{\"object\":\"embedding\","
                               "\"index\":0,\"embedding\":[1,0.5]},{\"object\":\"embedding\","
                               "\"index\":1,\"embedding\":[-0.25,0]}],\"model\":\"m\","
                               "\"usage\":{\"prompt_tokens\":5,\"total_tokens\":5}}") == 0,
                "float response is exact");
    free(j);
    r.base64 = 1;
    j        = embeddings_format_response(&r, vecs, 2, "m", 5);
    /* 1.0f, 0.5f little-endian = 00 00 80 3f 00 00 00 3f -> "AACAPwAAAD8=" */
    TEST_ASSERT(j && strstr(j, "\"embedding\":\"AACAPwAAAD8=\"") != NULL,
                "base64 response carries little-endian float32");
    free(j);
    embeddings_request_free(&r);
}

/* The embedder serves dense models only; the route answers 501 for the rest. */
static void test_embedder_supported(void) {
    TransformerWeights w;
    MoEConfig mc;
    memset(&w, 0, sizeof(w));
    memset(&mc, 0, sizeof(mc));
    TEST_ASSERT(embedder_supported(&w, &mc) == 1, "a dense model can embed");
    TEST_ASSERT(embedder_supported(&w, NULL) == 1, "no MoE configuration is a dense model");
    mc.is_moe = true;
    TEST_ASSERT(embedder_supported(&w, &mc) == 0, "a MoE model cannot");
    mc.is_moe      = false;
    mc.mla.enabled = true;
    TEST_ASSERT(embedder_supported(&w, &mc) == 0, "an MLA model cannot");
    mc.mla.enabled = false;
    mc.is_ssm      = true;
    TEST_ASSERT(embedder_supported(&w, &mc) == 0, "a state-space model cannot");
    TEST_ASSERT(embedder_supported(NULL, &mc) == 0, "no weights cannot embed");
}

int main(void) {
    RUN_TEST(test_prompt_field);
    RUN_TEST(test_unsupported_completion_params);
    RUN_TEST(test_completion_wire_format);
    RUN_TEST(test_embeddings_request);
    RUN_TEST(test_embeddings_request_unsupported);
    RUN_TEST(test_embeddings_request_refusals);
    RUN_TEST(test_embeddings_response);
    RUN_TEST(test_embedder_supported);
    TEST_SUMMARY();
}
