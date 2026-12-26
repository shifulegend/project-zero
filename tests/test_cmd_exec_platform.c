/* execute_command() on each platform: agent commands run on POSIX and are refused on Windows. */
#include <string.h>

#include "agent/cmd_exec.h"
#include "test_harness.h"

static void test_exec_support(void) {
    char *argv[]  = {"echo", "hello", NULL};
    char out[256] = {0};
    ExecResult r  = execute_command(argv, 2, out, sizeof(out));
#ifdef _WIN32
    TEST_ASSERT(r.exit_code == 127, "refused on Windows");
    TEST_ASSERT(strstr(out, "not supported on Windows") != NULL, "says why");
    TEST_ASSERT(r.stdout_len == strlen(out), "message length reported");
    r = execute_command(argv, 2, NULL, 0);
    TEST_ASSERT(r.exit_code == 127 && r.stdout_len == 0, "no buffer is fine");
#else
    TEST_ASSERT(r.exit_code == 0, "echo runs");
    TEST_ASSERT(strstr(out, "hello") != NULL, "echo output seen");
#endif
}

int main(void) {
    RUN_TEST(test_exec_support);
    TEST_SUMMARY();
}
