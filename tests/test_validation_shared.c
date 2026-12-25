/*
 * tests/test_validation_shared.c -- the three entry points (`pz config`, CLI flags, HTTP request
 * fields) take their numeric bounds from the one schema (src/config/pz_config_schema.c): a value
 * `pz config set` refuses is refused by the flag parser and by the request parser too, and the
 * message names the field and the valid range (issue #123).
 */
#include <stdio.h>
#include <string.h>

#include "api/chat_request.h"
#include "cli/args.h"
#include "config/pz_config.h"
#include "test_harness.h"

/* parse_args() on {pz, --model, m.gguf, flag, value}; the result code. */
static TernaryError parse_flag(const char *flag, const char *value) {
    CliArgs args;
    memset(&args, 0, sizeof(args));
    char *argv[] = {"pz", "--model", "m.gguf", (char *)flag, (char *)value};
    return parse_args(&args, 5, argv);
}

static void test_cli_matches_config(void) {
    static const struct {
        const char *flag, *value;
    } bad[] = {{"--temperature", "-1"},    {"--temperature", "11"},
               {"--top-p", "1.5"},         {"--top-p", "-0.1"},
               {"--min-p", "2"},           {"--top-k", "-3"},
               {"--repeat-penalty", "-1"}, {"--presence-penalty", "99"},
               {"--max-tokens", "0"},      {"--threads", "-2"},
               {"--port", "70000"},        {"--simd", "avx9000"},
               {"--kv-type", "q3"},        {"--repeat-last-n", "-5"},
               {"--queue-timeout", "-1"}};
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        TEST_ASSERT_EQ(parse_flag(bad[i].flag, bad[i].value), TN_ERR_INVALID_CONFIG, bad[i].flag);
        char err[160];
        const PzCfgKey *k = pz_config_find_key(bad[i].flag + 2);
        TEST_ASSERT(k && pz_config_validate(k, bad[i].value, err, sizeof(err)) != 0,
                    "pz config refuses the same value");
    }
    TEST_ASSERT_EQ(parse_flag("--temperature", "0"), TN_OK, "lower bound accepted");
    TEST_ASSERT_EQ(parse_flag("--temperature", "10"), TN_OK, "upper bound accepted");
    TEST_ASSERT_EQ(parse_flag("--top-p", "1"), TN_OK, "top-p 1 accepted");
    TEST_ASSERT_EQ(parse_flag("--seed", "-1"), TN_OK, "seed -1 (random) accepted");
}

static void test_flag_message_names_range(void) {
    char err[160];
    TEST_ASSERT_EQ(pz_config_validate_flag("--temperature", "-1", err, sizeof(err)), -1, "bad");
    TEST_ASSERT(strstr(err, "temperature") && strstr(err, "0..10"), "names field and range");
    TEST_ASSERT_EQ(pz_config_validate_flag("--prompt", "-1", err, sizeof(err)), 0,
                   "strings are not range-checked");
    TEST_ASSERT_EQ(pz_config_validate_flag("--no-such-flag", "-1", err, sizeof(err)), 0,
                   "flags outside the schema are left to the parser");
}

/* chat_request_parse() on a body with one extra member; the result and the message. */
static TernaryError parse_member(const char *member, char *msg, size_t n) {
    char body[256];
    snprintf(body, sizeof(body), "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],%s}",
             member);
    ChatRequest r;
    chat_request_init(&r);
    TernaryError e = chat_request_parse(body, &r);
    snprintf(msg, n, "%s", chat_request_error_text(&r, e));
    chat_request_free(&r);
    return e;
}

static void test_http_rejects_out_of_range(void) {
    static const char *bad[] = {"\"temperature\":-1",
                                "\"temperature\":11",
                                "\"top_p\":2",
                                "\"top_k\":-1",
                                "\"min_p\":-0.5",
                                "\"repetition_penalty\":-2",
                                "\"presence_penalty\":50",
                                "\"frequency_penalty\":-50",
                                "\"max_tokens\":0",
                                "\"max_tokens\":-5",
                                "\"max_completion_tokens\":0",
                                "\"repeat_last_n\":-9",
                                "\"temperature\":1e308",
                                "\"top_k\":1e30"};
    char msg[200];
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        TEST_ASSERT_EQ(parse_member(bad[i], msg, sizeof(msg)), TN_ERR_INVALID_ARGS, bad[i]);
        TEST_ASSERT(strstr(msg, " is outside "), "message names the range");
    }
    TEST_ASSERT_EQ(parse_member("\"temperature\":-1", msg, sizeof(msg)), TN_ERR_INVALID_ARGS, "t");
    TEST_ASSERT(strstr(msg, "temperature") && strstr(msg, "0..10"), "field and range named");
    TEST_ASSERT_EQ(parse_member("\"max_tokens\":0", msg, sizeof(msg)), TN_ERR_INVALID_ARGS, "m");
    TEST_ASSERT(strstr(msg, "max_tokens"), "the JSON name, not the config key");
}

/* A value that is no number used to read as 0 and be stored (2026-12-24). */
static void test_http_rejects_non_numbers(void) {
    static const char *bad[] = {"\"temperature\":\"hot\"", "\"top_k\":\"5\"", "\"seed\":true",
                                "\"max_tokens\":", "\"temperature\":1e999"};
    char msg[200];
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
        TEST_ASSERT_EQ(parse_member(bad[i], msg, sizeof(msg)), TN_ERR_INVALID_ARGS, bad[i]);
    TEST_ASSERT_EQ(parse_member("\"top_k\":\"5\"", msg, sizeof(msg)), TN_ERR_INVALID_ARGS, "s");
    TEST_ASSERT(strstr(msg, "top_k") && strstr(msg, "number"), "names the field");
}

static void test_http_accepts_in_range(void) {
    static const char *ok[] = {"\"temperature\":0",    "\"temperature\":10",  "\"top_p\":1",
                               "\"top_k\":0",          "\"seed\":-1",         "\"max_tokens\":1",
                               "\"temperature\":null", "\"repeat_last_n\":-1"};
    char msg[200];
    for (size_t i = 0; i < sizeof(ok) / sizeof(ok[0]); i++)
        TEST_ASSERT_EQ(parse_member(ok[i], msg, sizeof(msg)), TN_OK, ok[i]);
}

int main(void) {
    printf("=== Shared Validation Tests ===\n");
    RUN_TEST(test_cli_matches_config);
    RUN_TEST(test_flag_message_names_range);
    RUN_TEST(test_http_rejects_out_of_range);
    RUN_TEST(test_http_rejects_non_numbers);
    RUN_TEST(test_http_accepts_in_range);
    TEST_SUMMARY();
}
