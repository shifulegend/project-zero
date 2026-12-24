/*
 * tests/test_model_format.c — model file format detection (issue #130): an empty or short file
 * is "empty", not a native ternary model; a file with neither magic is "unknown".
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "core/model_format.h"
#include "test_harness.h"

static TnModelFormat detect_bytes(const void *bytes, size_t n) {
    char path[] = "/tmp/pz_modelfmt_XXXXXX";
    int fd      = mkstemp(path);
    if (fd < 0) return TN_MODEL_FORMAT_UNREADABLE;
    if (n > 0 && write(fd, bytes, n) != (ssize_t)n) {
        close(fd);
        unlink(path);
        return TN_MODEL_FORMAT_UNREADABLE;
    }
    close(fd);
    TnModelFormat fmt = tn_model_format_detect(path);
    unlink(path);
    return fmt;
}

static void test_formats(void) {
    TEST_ASSERT(detect_bytes("", 0) == TN_MODEL_FORMAT_EMPTY, "0-byte file is empty");
    TEST_ASSERT(detect_bytes("GG", 2) == TN_MODEL_FORMAT_EMPTY, "2-byte file is empty");
    TEST_ASSERT(detect_bytes("GGUF....", 8) == TN_MODEL_FORMAT_GGUF, "GGUF magic");
    TEST_ASSERT(detect_bytes("TRNY....", 8) == TN_MODEL_FORMAT_NATIVE, "native magic");
    TEST_ASSERT(detect_bytes("hello world", 11) == TN_MODEL_FORMAT_UNKNOWN, "other bytes");
    TEST_ASSERT(tn_model_format_detect("/nonexistent/pz_no_such.gguf") ==
                    TN_MODEL_FORMAT_UNREADABLE,
                "missing file is unreadable");
}

static void test_problem_text(void) {
    TEST_ASSERT(strstr(tn_model_format_problem(TN_MODEL_FORMAT_EMPTY), "empty") != NULL,
                "empty file says so");
    TEST_ASSERT(tn_model_format_problem(TN_MODEL_FORMAT_GGUF)[0] == 0, "no problem for GGUF");
}

int main(void) {
    printf("=== model format detection ===\n");
    RUN_TEST(test_formats);
    RUN_TEST(test_problem_text);
    TEST_SUMMARY();
}
