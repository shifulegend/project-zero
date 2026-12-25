/*
 * test_gen_prompt_split.c — the chat prompt cut where an image goes (gen_prompt_split_image): a
 * template with typed content parts (Idefics3/SmolVLM) writes its own marker, found by rendering
 * with and without the image; a string-only template (ChatML) gets the image at the start of the
 * message text. Also the `capitalize` filter that Idefics3's template needs and
 * gen_template_wants_parts.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"
#include "transformer/gen_parts.h"
#include "transformer/gen_prompt.h"

/* SmolVLM-256M-Instruct's tokenizer.chat_template. */
static const char *SMOL =
    "<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}"
    "{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}"
    "{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}"
    "{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}<end_of_utterance>\n"
    "{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}";

static const char *CHATML =
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

static int eq(const char *a, const char *b) {
    return a && b && strcmp(a, b) == 0;
}

static Tokenizer plain_tokenizer(const char *tmpl) {
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    t.bos_token_id  = -1;
    t.eos_token_id  = -1;
    t.chat_template = (char *)tmpl;
    return t;
}

static void test_typed_parts_template_marks_its_own_marker(void) {
    Tokenizer t            = plain_tokenizer(SMOL);
    const char *roles[]    = {"user"};
    const char *contents[] = {"What color is the square?"};
    GenerationParams gp;
    gen_params_default(&gp);
    gp.roles      = roles;
    gp.contents   = contents;
    gp.n_messages = 1;
    gp.image_at   = 1;
    PromptSplit sp;
    TEST_ASSERT(gen_prompt_split_image(&t, &gp, "", &sp) == 0, "split succeeds");
    TEST_ASSERT(eq(sp.head, "<|im_start|>User:"), sp.head ? sp.head : "(null)");
    TEST_ASSERT(eq(sp.tail, "What color is the square?<end_of_utterance>\nAssistant:"),
                sp.tail ? sp.tail : "(null)");
    prompt_split_free(&sp);
}

static void test_history_and_system_prompt(void) {
    Tokenizer t            = plain_tokenizer(SMOL);
    const char *roles[]    = {"user", "assistant", "user"};
    const char *contents[] = {"Hi", "Hello!", "Describe it."};
    GenerationParams gp;
    gen_params_default(&gp);
    gp.roles         = roles;
    gp.contents      = contents;
    gp.n_messages    = 3;
    gp.image_at      = 3; /* the newest user turn */
    gp.system_prompt = "Be brief.";
    PromptSplit sp;
    TEST_ASSERT(gen_prompt_split_image(&t, &gp, "", &sp) == 0, "split succeeds");
    TEST_ASSERT(eq(sp.head, "<|im_start|>System: Be brief.<end_of_utterance>\nUser: Hi"
                            "<end_of_utterance>\nAssistant: Hello!<end_of_utterance>\nUser:"),
                sp.head ? sp.head : "(null)");
    TEST_ASSERT(eq(sp.tail, "Describe it.<end_of_utterance>\nAssistant:"),
                sp.tail ? sp.tail : "(null)");
    prompt_split_free(&sp);
}

static void test_string_template_gets_the_image_in_front_of_the_text(void) {
    Tokenizer t            = plain_tokenizer(CHATML);
    const char *roles[]    = {"user"};
    const char *contents[] = {"A \x01 byte in the text is dropped."};
    GenerationParams gp;
    gen_params_default(&gp);
    gp.roles            = roles;
    gp.contents         = contents;
    gp.n_messages       = 1;
    gp.image_at         = 1;
    gp.assistant_prefix = "Sure:";
    PromptSplit sp;
    TEST_ASSERT(gen_prompt_split_image(&t, &gp, "", &sp) == 0, "split succeeds");
    TEST_ASSERT(eq(sp.head, "<|im_start|>user\n"), sp.head ? sp.head : "(null)");
    TEST_ASSERT(eq(sp.tail, "A  byte in the text is dropped.<|im_end|>\n<|im_start|>assistant\n"
                            "Sure:"),
                sp.tail ? sp.tail : "(null)");
    prompt_split_free(&sp);
}

static void test_nothing_to_split(void) {
    Tokenizer t            = plain_tokenizer(CHATML);
    const char *roles[]    = {"user"};
    const char *contents[] = {"hi"};
    GenerationParams gp;
    gen_params_default(&gp);
    gp.roles      = roles;
    gp.contents   = contents;
    gp.n_messages = 1;
    PromptSplit sp;
    TEST_ASSERT(gen_prompt_split_image(&t, &gp, "", &sp) == -1, "no image message");
    gp.image_at   = 1;
    gp.raw_prompt = true;
    TEST_ASSERT(gen_prompt_split_image(&t, &gp, "", &sp) == -1, "raw prompts have no template");
    gp.raw_prompt   = false;
    t.chat_template = NULL;
    TEST_ASSERT(gen_prompt_split_image(&t, &gp, "", &sp) == -1, "no template");
}

static void test_wants_parts_and_capitalize(void) {
    TEST_ASSERT(gen_template_wants_parts(SMOL) == 1, "the Idefics3 template reads typed parts");
    TEST_ASSERT(gen_template_wants_parts(CHATML) == 0, "a string template does not");
    TEST_ASSERT(gen_template_wants_parts(NULL) == 0, "no template");
    const char *roles[] = {"aSSISTANT"};
    const char *cont[]  = {"x"};
    char *out =
        chat_template_apply("{{ messages[0]['role'] | capitalize }}|{{ 'ab cd-ef' | title }}",
                            roles, cont, 1, "", "", 0);
    TEST_ASSERT(eq(out, "Assistant|Ab Cd-Ef"), out ? out : "(null)");
    free(out);
}

int main(void) {
    RUN_TEST(test_typed_parts_template_marks_its_own_marker);
    RUN_TEST(test_history_and_system_prompt);
    RUN_TEST(test_string_template_gets_the_image_in_front_of_the_text);
    RUN_TEST(test_nothing_to_split);
    RUN_TEST(test_wants_parts_and_capitalize);
    TEST_SUMMARY();
}
