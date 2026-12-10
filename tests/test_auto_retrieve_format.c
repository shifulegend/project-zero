/*
 * tests/test_auto_retrieve_format.c -- the memory block that auto-retrieve injects into the KV
 * cache and the score filter in front of it: the exact text for one to three entries, a missing
 * text, the 0.60 score boundary and order, and entries far longer than the buffer (the old code
 * wrote past it: its remaining-space argument went negative), checked with a canary after the
 * buffer and for the closing tag always being present.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rag/auto_retrieve.h"
#include "test_harness.h"

#define HEAD "\n<memory>\nRelevant context from previous conversations:\n"
#define TAIL "</memory>\n"

static void test_exact_text(void) {
    MemoryResult r[3] = {{"alpha", 0.9f}, {"beta gamma", 0.8f}, {NULL, 0.7f}};
    char buf[512];
    int n = auto_retrieve_format(buf, sizeof buf, r, 1);
    TEST_ASSERT(strcmp(buf, HEAD "- alpha\n" TAIL) == 0, "one entry");
    TEST_ASSERT_EQ(n, (int)strlen(buf), "one entry length");
    n = auto_retrieve_format(buf, sizeof buf, r, 3);
    TEST_ASSERT(strcmp(buf, HEAD "- alpha\n- beta gamma\n- \n" TAIL) == 0,
                "three, NULL text empty");
    TEST_ASSERT_EQ(n, (int)strlen(buf), "three length");
    n = auto_retrieve_format(buf, sizeof buf, r, 0);
    TEST_ASSERT(strcmp(buf, HEAD TAIL) == 0, "no entries");
    TEST_ASSERT_EQ(n, (int)strlen(buf), "no entries length");
}

static void test_bad_buffers(void) {
    MemoryResult r[1] = {{"a", 1.0f}};
    char buf[8];
    TEST_ASSERT_EQ(auto_retrieve_format(NULL, 100, r, 1), -1, "NULL buffer");
    TEST_ASSERT_EQ(auto_retrieve_format(buf, sizeof buf, r, 1), -1, "buffer too small");
}

static void test_entry_room_boundary(void) {
    MemoryResult r[1] = {{"a", 1.0f}};
    char buf[512];
    size_t head = strlen(HEAD);
    auto_retrieve_format(buf, head + 128, r, 1);
    TEST_ASSERT(strcmp(buf, HEAD TAIL) == 0, "128 bytes left or fewer: no entry");
    auto_retrieve_format(buf, head + 129, r, 1);
    TEST_ASSERT(strcmp(buf, HEAD "- a\n" TAIL) == 0, "129 bytes left: entry written");
}

static void test_filter(void) {
    MemoryResult r[5] = {{"a", 0.59f}, {"b", 0.60f}, {"c", 0.95f}, {"d", 0.10f}, {"e", 0.61f}};
    int kept          = auto_retrieve_keep_strong(r, 5);
    TEST_ASSERT_EQ(kept, 3, "three at or above 0.60");
    TEST_ASSERT(strcmp(r[0].text, "b") == 0 && strcmp(r[1].text, "c") == 0 &&
                    strcmp(r[2].text, "e") == 0,
                "order kept");
    TEST_ASSERT_EQ(auto_retrieve_keep_strong(r, 0), 0, "empty");
}

static void test_long_entries(void) {
    enum { CAP = 8192, LONG = 5000 };
    char *text = (char *)malloc(LONG + 1);
    memset(text, 'x', LONG);
    text[LONG]         = '\0';
    MemoryResult r[3]  = {{text, 1.0f}, {text, 1.0f}, {text, 1.0f}};
    unsigned char *raw = (unsigned char *)malloc(CAP + 16);
    memset(raw, 0xA5, CAP + 16);
    int n = auto_retrieve_format((char *)raw, CAP, r, 3);
    TEST_ASSERT(n > 0 && n < CAP, "length inside the buffer");
    TEST_ASSERT_EQ(n, (int)strlen((char *)raw), "length matches the text");
    TEST_ASSERT(strcmp((char *)raw + n - (int)strlen(TAIL), TAIL) == 0, "closing tag kept");
    int canary = 1;
    for (int i = CAP; i < CAP + 16; i++) canary &= raw[i] == 0xA5;
    TEST_ASSERT(canary, "nothing written past the buffer");
    free(raw);
    free(text);
}

int main(void) {
    printf("=== auto-retrieve block golden ===\n");
    RUN_TEST(test_exact_text);
    RUN_TEST(test_bad_buffers);
    RUN_TEST(test_entry_room_boundary);
    RUN_TEST(test_filter);
    RUN_TEST(test_long_entries);
    TEST_SUMMARY();
}
