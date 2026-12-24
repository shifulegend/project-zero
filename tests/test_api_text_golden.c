/*
 * tests/test_api_text_golden.c — chat_template_detect and chat_compile_prompt (every template,
 * generated message lists with every role, empty and missing content, and output buffers too small
 * for each piece) and api_watermark_detect (POST /v1/watermark/detect body variants against a
 * small in-memory tokenizer), hashed on exact output. Constants were recorded from the code before
 * the split into helpers. PZ_GOLDEN_PRINT=1 prints the current hashes.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/api_server.h"
#include "api/chat_compile.h"
#include "api/chat_request.h"
#include "api/watermark_endpoint.h"
#include "test_harness.h"
#include "tokenizer/tokenizer.h"

static uint64_t g_hash;
static uint64_t g_rng;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_int(long long v) {
    mix(&v, sizeof v);
}
static void mix_str(const char *s) {
    mix(s, strlen(s) + 1);
}
static void start(void) {
    g_hash = 0xcbf29ce484222325ull;
    g_rng  = 0x2468aceULL;
}
static uint32_t rnd(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(g_rng >> 33);
}

static uint64_t run_detect(void) {
    start();
    static const char *names[] = {NULL,
                                  "",
                                  "llama-3-8b",
                                  "Llama3",
                                  "my-llama3.1",
                                  "mistral-7b",
                                  "Mixtral-8x7B",
                                  "mixtral",
                                  "deepseek-r1",
                                  "DeepSeek-V2",
                                  "qwen2",
                                  "smollm",
                                  "bitnet",
                                  "LLAMA-3",
                                  "llama 3",
                                  "MISTRAL",
                                  "Mistral-7B-Instruct",
                                  "Llama-3.1-8B",
                                  "DeepSeek-R1",
                                  "my-Llama3"};
    for (size_t i = 0; i < sizeof names / sizeof *names; i++)
        mix_int(chat_template_detect(names[i]));
    return g_hash;
}

static ChatRequest g_req;
static char *g_contents[] = {
    (char *)"hi",           (char *)"",          NULL, (char *)"a longer message body",
    (char *)"line1\nline2", (char *)"<|im_end|>"};
static const char *g_roles[] = {"user", "assistant", "system", "tool", "", "User", "x"};

static uint64_t run_compile(void) {
    start();
    static const size_t caps[] = {1, 2, 5, 9, 17, 33, 64, 120, 4096};
    for (int i = 0; i < 4000; i++) {
        memset(&g_req, 0, sizeof g_req);
        g_req.num_messages = (int)(rnd() % 6);
        for (int m = 0; m < g_req.num_messages; m++) {
            snprintf(g_req.messages[m].role, sizeof g_req.messages[m].role, "%s",
                     g_roles[rnd() % 7]);
            g_req.messages[m].content = g_contents[rnd() % 6];
        }
        char out[4096];
        memset(out, 'Q', sizeof out);
        int tmpl       = (int)(rnd() % 7);
        size_t cap     = caps[rnd() % 9];
        TernaryError e = chat_compile_prompt(&g_req, (ChatTemplateType)tmpl, out, cap);
        mix_int(e);
        mix(out, cap + 1 < sizeof out ? cap + 1 : sizeof out);
    }
    char out[16];
    mix_int(chat_compile_prompt(NULL, CHAT_TMPL_CHATML, out, sizeof out));
    mix_int(chat_compile_prompt(&g_req, CHAT_TMPL_CHATML, NULL, 5));
    mix_int(chat_compile_prompt(&g_req, CHAT_TMPL_CHATML, out, 0));
    return g_hash;
}

static char *g_pieces[8] = {(char *)"<unk>", (char *)"a",  (char *)"ab", (char *)"abc",
                            (char *)"b",     (char *)"bc", (char *)"c",  (char *)"d"};
static float g_scores[8] = {-1.0f, 0.0f, 3.0f, 5.0f, 0.0f, 2.0f, 0.0f, 0.0f};
static int g_sorted[8]   = {0, 1, 2, 3, 4, 5, 6, 7};

static uint64_t run_watermark(void) {
    start();
    static ApiContext ctx;
    static Tokenizer tok;
    memset(&ctx, 0, sizeof ctx);
    memset(&tok, 0, sizeof tok);
    tok.vocab                   = g_pieces;
    tok.vocab_scores            = g_scores;
    tok.vocab_size              = 8;
    tok.max_token_len           = 3;
    tok.sorted_vocab_indices    = g_sorted;
    tok.sorted                  = 1;
    ctx.tok                     = &tok;
    static const char *bodies[] = {
        "{\"text\":\"abcabcdabc\"}",
        "{\"text\":\"abcabcdabc\",\"key\":\"k1\"}",
        "{\"text\":\"abcabcdabc\",\"key\":\"k2\",\"gamma\":0.5}",
        "{\"text\":\"abcabcdabc\",\"gamma\":5}",
        "{\"text\":\"abcabcdabc\",\"gamma\":-1}",
        "{\"text\":\"abcabcdabc\",\"z_threshold\":1.5}",
        "{\"text\":\"abcabcdabc\",\"z_threshold\":0}",
        "{\"text\":\"abcabcdabc\",\"z_threshold\":-3}",
        "{\"text\":\"\"}",
        "{\"text\":\"a\"}",
        "{\"text\":\"dddddddddddddddddddd\",\"key\":\"zz\",\"gamma\":0.1,\"z_threshold\":0.1}",
        "{\"key\":\"k\"}",
        "{}",
        "",
        "{\"text\":5}",
        "{\"text\":\"abc\",\"key\":\"\"}",
        "{\"text\":\"abcabcabcabcabcabcabc d d d d d\",\"key\":\"another\",\"gamma\":0.9}"};
    for (int variant = 0; variant < 3; variant++) {
        ctx.server_config.gen_defaults.watermark.gamma = variant == 0 ? 0.25f : 0.6f;
        ctx.server_config.gen_defaults.watermark.key   = variant == 2 ? 0x1234567ull : 0;
        for (size_t i = 0; i < sizeof bodies / sizeof *bodies; i++) {
            int st  = -1;
            char *j = api_watermark_detect(&ctx, bodies[i], &st);
            mix_int(st);
            mix_str(j ? j : "(null)");
            free(j);
            char *j2 = api_watermark_detect(&ctx, bodies[i], NULL);
            mix_str(j2 ? j2 : "(null)");
            free(j2);
        }
    }
    int st  = -1;
    char *j = api_watermark_detect(NULL, "{\"text\":\"a\"}", &st);
    mix_int(st);
    mix_str(j ? j : "(null)");
    free(j);
    ctx.tok = NULL;
    j       = api_watermark_detect(&ctx, "{\"text\":\"a\"}", &st);
    mix_int(st);
    mix_str(j ? j : "(null)");
    free(j);
    return g_hash;
}

static void check(const char *name, uint64_t got, uint64_t want) {
    if (getenv("PZ_GOLDEN_PRINT")) {
        printf("%s 0x%016llxULL\n", name, (unsigned long long)got);
        return;
    }
    TEST_ASSERT(got == want, name);
}

int main(void) {
    check("detect", run_detect(), 0xe33f168f8be14bc6ULL);
    check("compile", run_compile(), 0xcc9cc8436b6009f7ULL);
    check("watermark", run_watermark(), 0xc34ef0fc936fc291ULL);
    TEST_SUMMARY();
}
