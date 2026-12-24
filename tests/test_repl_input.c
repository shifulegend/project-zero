/*
 * tests/test_repl_input.c — how a REPL line is classified (issue #127): a single leading "/" makes
 * it a command that never reaches the model; "//" escapes a prompt that starts with a slash.
 */
#include <string.h>

#include "cli/repl.h"
#include "test_harness.h"

static void test_command_lines(void) {
    TEST_ASSERT(repl_is_command_line("/help"), "/help is a command");
    TEST_ASSERT(repl_is_command_line("/unknown arg"), "an unknown /word is still a command line");
    TEST_ASSERT(repl_is_command_line("/"), "a lone slash is a command line");
    TEST_ASSERT(!repl_is_command_line("//help"), "// escapes the slash");
    TEST_ASSERT(!repl_is_command_line("hello /help"), "a slash later in the line is a prompt");
    TEST_ASSERT(!repl_is_command_line(" /help"), "a leading space makes it a prompt");
    TEST_ASSERT(!repl_is_command_line(""), "an empty line is not a command");
}

static void test_prompt_text(void) {
    TEST_ASSERT(strcmp(repl_prompt_text("//usr/bin"), "/usr/bin") == 0, "// drops one slash");
    TEST_ASSERT(strcmp(repl_prompt_text("///x"), "//x") == 0, "only one slash is dropped");
    TEST_ASSERT(strcmp(repl_prompt_text("plain"), "plain") == 0, "other text is unchanged");
    TEST_ASSERT(strcmp(repl_prompt_text("/x"), "/x") == 0, "a command line is returned as is");
}

int main(void) {
    RUN_TEST(test_command_lines);
    RUN_TEST(test_prompt_text);
    TEST_SUMMARY();
}
