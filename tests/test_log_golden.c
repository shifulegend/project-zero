/*
 * tests/test_log_golden.c -- core/log.c rendering and parsing, hashed over a corpus: tn_log_render
 * in text and JSON form for every byte 1..255 inside a message (with and without a trailing
 * newline), for credential shapes (api_key / api-key / apikey with quotes, colon or equals, an
 * Authorization header, a Bearer token) and for a short buffer; tn_log_parse_level and
 * tn_log_parse_format for every name, a near miss and NULL. Recorded from the code before
 * put_escaped, span_api_key and tn_log_parse_level were split.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/log.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xbf3b8b7a9f4bc3edull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_bytes(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_int(long long v) {
    mix_bytes(&v, sizeof v);
}

static void render_one(TnLogFormat fmt, const char *msg, size_t cap) {
    char out[512];
    size_t n = tn_log_render(fmt, msg, out, cap);
    mix_int((long long)n);
    if (cap > 0) mix_bytes(out, strlen(out) + 1);
}

static void render_both(const char *msg) {
    for (int f = 0; f < 2; f++) {
        render_one(f ? TN_LOG_JSON : TN_LOG_TEXT, msg, sizeof(char[512]));
        render_one(f ? TN_LOG_JSON : TN_LOG_TEXT, msg, 7);
    }
}

static void every_byte(void) {
    for (int c = 1; c < 256; c++) {
        char m[8] = {'a', (char)c, 'b', 0};
        render_both(m);
        char m2[8] = {'a', (char)c, 0};
        render_both(m2);
        char m3[8] = {(char)c, '\n', 0};
        render_both(m3);
    }
    render_both("line one\nline two\n");
    render_both("tab\there\r\n");
}

static void credentials(void) {
    static const char *const MSGS[] = {
        "api_key=abc123 rest",
        "API_KEY: abc123",
        "api-key = zzz",
        "api-key=\"quoted value\" tail",
        "apikey='single' tail",
        "apikey:token.with-chars~+/= end",
        "apikey\"=x",
        "api_key\":\"x\"",
        "api_key'='x'",
        "apikey'\":secret",
        "api_key",
        "api_key=",
        "api_key= ",
        "api_keyed",
        "apikeys=1",
        "apikey",
        "apikey=",
        "api_key'",
        "my api_key=ab cd",
        "Authorization: Basic abc==\nnext",
        "authorization:   xyz",
        "Authorization:",
        "Bearer abcdef",
        "bearer short",
        "bearer abcdefghijklmnopq",
        "the bearer of news",
        "Bearer ",
        "x-api-key: k1 and api_key=k2 and Bearer k3",
        "password=1 api_key=\n",
    };
    for (size_t i = 0; i < sizeof MSGS / sizeof *MSGS; i++) render_both(MSGS[i]);
}

static void parsers(void) {
    static const char *const NAMES[] = {"debug", "info",  "warn",  "error", "text",
                                        "json",  "DEBUG", "warn ", "",      "trace"};
    for (size_t i = 0; i < sizeof NAMES / sizeof *NAMES; i++) {
        TnLogLevel lv = (TnLogLevel)99;
        TnLogFormat f = (TnLogFormat)99;
        mix_int(tn_log_parse_level(NAMES[i], &lv));
        mix_int(lv);
        mix_int(tn_log_parse_format(NAMES[i], &f));
        mix_int(f);
    }
    TnLogLevel lv = TN_LOG_INFO;
    mix_int(tn_log_parse_level(NULL, &lv));
    TnLogFormat f = TN_LOG_TEXT;
    mix_int(tn_log_parse_format(NULL, &f));
}

static void test_log_golden(void) {
    every_byte();
    credentials();
    parsers();
    if (getenv("LOG_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "log rendering and parsing match the recorded hash");
}

int main(void) {
    printf("=== log golden ===\n");
    RUN_TEST(test_log_golden);
    TEST_SUMMARY();
}
