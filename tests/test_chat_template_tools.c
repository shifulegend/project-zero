/*
 * test_chat_template_tools.c — chat_template_apply_ex(): a model's own template renders the
 * OpenAI `tools` and the tool-call turns of a conversation (tests/fixtures/qwen25_tools.jinja is
 * the Qwen2.5 template), and `tojson` writes real JSON.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/chat_template.h"

static char *read_fixture(void) {
    FILE *f = fopen("tests/fixtures/qwen25_tools.jinja", "rb");
    if (!f) return NULL;
    char *buf = (char *)calloc(1, 16384);
    size_t n  = buf ? fread(buf, 1, 16383, f) : 0;
    fclose(f);
    if (n == 0) {
        free(buf);
        return NULL;
    }
    return buf;
}

#define TOOLS                                                                                      \
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather\","  \
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},"         \
    "\"required\":[\"city\"]}}}]"

static int has(const char *text, const char *part) {
    return text && strstr(text, part) != NULL;
}

static void test_tools_are_rendered_by_the_template(void) {
    char *tmpl = read_fixture();
    TEST_ASSERT(tmpl != NULL, "fixture readable (run from the repository root)");
    if (!tmpl) return;
    char *out = chat_template_apply_ex(
        tmpl, "[{\"role\":\"user\",\"content\":\"Weather in Paris?\"}]", TOOLS, "", "", 1);
    TEST_ASSERT(out != NULL, "renders");
    TEST_ASSERT(has(out, "# Tools") && has(out, "<tools>\n{"), "the tools block opens");
    TEST_ASSERT(has(out, "\"name\": \"get_weather\""), "tojson writes JSON with Python spacing");
    TEST_ASSERT(has(out, "\"required\": [\"city\"]"), "arrays and nested objects too");
    TEST_ASSERT(has(out, "<|im_start|>user\nWeather in Paris?<|im_end|>\n"), "the user turn");
    TEST_ASSERT(out && strstr(out, "<|im_start|>assistant\n") &&
                    strcmp(out + strlen(out) - 22, "<|im_start|>assistant\n") == 0,
                "ends with the generation prompt");
    free(out);
    free(tmpl);
}

static void test_tool_turns_in_the_history(void) {
    char *tmpl = read_fixture();
    if (!tmpl) return;
    const char *messages =
        "[{\"role\":\"user\",\"content\":\"Weather in Paris?\"},"
        "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\","
        "\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"arguments\":{\"city\":\"Paris\"}}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"18C\"}]";
    char *out = chat_template_apply_ex(tmpl, messages, TOOLS, "", "", 1);
    TEST_ASSERT(has(out, "<|im_start|>assistant\n<tool_call>\n{\"name\": \"get_weather\", "
                         "\"arguments\": {\"city\": \"Paris\"}}\n</tool_call><|im_end|>\n"),
                "the assistant's call is written as the model writes it");
    TEST_ASSERT(has(out, "<|im_start|>user\n<tool_response>\n18C\n</tool_response><|im_end|>\n"),
                "the tool result comes back as a user turn");
    free(out);
    free(tmpl);
}

static void test_without_tools_the_template_is_unchanged(void) {
    char *tmpl = read_fixture();
    if (!tmpl) return;
    const char *messages = "[{\"role\":\"user\",\"content\":\"hi\"}]";
    char *plain          = chat_template_apply_ex(tmpl, messages, NULL, "", "", 1);
    char *empty          = chat_template_apply_ex(tmpl, messages, "", "", "", 1);
    char *via_arrays     = NULL;
    const char *roles[]  = {"user"};
    const char *cont[]   = {"hi"};
    via_arrays           = chat_template_apply(tmpl, roles, cont, 1, "", "", 1);
    TEST_ASSERT(plain && !has(plain, "# Tools"), "no tools block");
    TEST_ASSERT(plain && via_arrays && strcmp(plain, via_arrays) == 0,
                "apply_ex equals apply for plain messages");
    TEST_ASSERT(empty && strcmp(plain, empty) == 0, "an empty tools text means none");
    free(plain);
    free(empty);
    free(via_arrays);
    free(tmpl);
}

static void test_bad_json_is_refused(void) {
    const char *t = "{{ messages|length }}";
    TEST_ASSERT(chat_template_apply_ex(t, "[{\"role\":", NULL, "", "", 0) == NULL, "cut off");
    TEST_ASSERT(chat_template_apply_ex(t, "{}", NULL, "", "", 0) == NULL, "not an array");
    TEST_ASSERT(chat_template_apply_ex(t, "[]", "{\"a\":1}", "", "", 0) == NULL, "tools not array");
    TEST_ASSERT(chat_template_apply_ex(t, "[1,2] x", NULL, "", "", 0) == NULL, "trailing text");
}

static void test_tojson_values(void) {
    const char *t = "{{ messages[0].content | tojson }}|{{ messages[0].n | tojson }}|"
                    "{{ messages[0].f | tojson }}|{{ messages[0].b | tojson }}|"
                    "{{ messages[0].x | tojson }}|{{ messages[0].l | tojson }}";
    const char *m = "[{\"role\":\"user\",\"content\":\"a\\\"b\\n\\u00e9\",\"n\":-12,\"f\":2.5,"
                    "\"b\":true,\"x\":null,\"l\":[1,\"z\",{\"k\":false}]}]";
    char *out     = chat_template_apply_ex(t, m, NULL, "", "", 0);
    TEST_ASSERT(out != NULL, "renders");
    TEST_ASSERT(
        out &&
            strcmp(out, "\"a\\\"b\\n\xc3\xa9\"|-12|2.5|true|null|[1, \"z\", {\"k\": false}]") == 0,
        out ? out : "(null)");
    free(out);
}

int main(void) {
    RUN_TEST(test_tools_are_rendered_by_the_template);
    RUN_TEST(test_tool_turns_in_the_history);
    RUN_TEST(test_without_tools_the_template_is_unchanged);
    RUN_TEST(test_bad_json_is_refused);
    RUN_TEST(test_tojson_values);
    TEST_SUMMARY();
}
