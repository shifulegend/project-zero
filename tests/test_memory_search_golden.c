/*
 * tests/test_memory_search_golden.c -- memory_search_clamp_k, memory_search_fill and the argument
 * checks of memory_search. The embedding step needs a model, so the end-to-end path is covered by
 * tests/e2e_memory_search.sh; here: the k clamp for every (max_results, entries) pair around the
 * MEMORY_SEARCH_MAX_K limit, the score filter (the 0.5 boundary, skipped entries, the
 * max_results cap, order kept, text pointers into the database), and NULL / empty-database /
 * negative-count handling.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rag/memory_search.h"
#include "test_harness.h"

#define TMP_DB "/tmp/test_memory_search_golden.db"

static void test_clamp_k(void) {
    int ok = 1;
    for (int m = -2; m <= 14; m++)
        for (int n = 0; n <= 14; n++) {
            int want = m;
            if (want > MEMORY_SEARCH_MAX_K) want = MEMORY_SEARCH_MAX_K;
            if (want > n) want = n;
            ok &= memory_search_clamp_k(m, n) == want;
        }
    TEST_ASSERT(ok, "k = min(max_results, 10, entries) for every pair");
    TEST_ASSERT_EQ(memory_search_clamp_k(5, 100), 5, "small request kept");
    TEST_ASSERT_EQ(memory_search_clamp_k(50, 100), MEMORY_SEARCH_MAX_K, "capped at the maximum");
    TEST_ASSERT_EQ(memory_search_clamp_k(5, 3), 3, "capped at the entries");
}

static void open_db(VectorDB *db, int n) {
    memset(db, 0, sizeof *db);
    remove(TMP_DB);
    TEST_ASSERT(vector_db_open(db, TMP_DB, 4) == TN_OK, "database opens");
    for (int i = 0; i < n; i++) {
        float v[4] = {(float)i, 1.0f, 0.0f, 0.0f};
        char text[32];
        snprintf(text, sizeof text, "entry %d", i);
        TEST_ASSERT(vector_db_store(db, v, text) == TN_OK, "entry stored");
    }
}

static void test_fill(void) {
    VectorDB db;
    open_db(&db, 6);
    const int idx[6]     = {4, 1, 5, 0, 3, 2};
    const float score[6] = {0.9f, 0.8f, 0.5f, 0.49f, 0.7f, 0.1f};
    MemoryResult out[8];
    memset(out, 0, sizeof out);
    int n = memory_search_fill(&db, idx, score, 6, 8, out);
    TEST_ASSERT_EQ(n, 4, "entries below 0.5 are skipped, the 0.5 boundary is kept");
    TEST_ASSERT(out[0].text == vector_db_text(&db, 4) && out[0].score == 0.9f, "first result");
    TEST_ASSERT(out[1].text == vector_db_text(&db, 1) && out[1].score == 0.8f, "second result");
    TEST_ASSERT(out[2].text == vector_db_text(&db, 5) && out[2].score == 0.5f, "boundary entry");
    TEST_ASSERT(out[3].text == vector_db_text(&db, 3) && out[3].score == 0.7f, "skips keep order");
    TEST_ASSERT(strcmp(out[0].text, "entry 4") == 0, "text points into the database");
    TEST_ASSERT(out[4].text == NULL, "nothing written past the count");

    TEST_ASSERT_EQ(memory_search_fill(&db, idx, score, 6, 2, out), 2, "max_results caps");
    TEST_ASSERT_EQ(memory_search_fill(&db, idx, score, 6, 0, out), 0, "zero wanted");
    TEST_ASSERT_EQ(memory_search_fill(&db, idx, score, 0, 8, out), 0, "none found");
    TEST_ASSERT_EQ(memory_search_fill(&db, idx, score, 2, 8, out), 2, "found limits the scan");
    const float low[3] = {0.4f, 0.3f, 0.0f};
    TEST_ASSERT_EQ(memory_search_fill(&db, idx, low, 3, 8, out), 0, "all below the minimum");
    vector_db_close(&db);
    remove(TMP_DB);
}

static void test_arguments(void) {
    VectorDB db;
    open_db(&db, 0);
    MemoryResult out[2];
    Config cfg;
    TransformerWeights w;
    Embedder emb;
    Tokenizer tok;
    memset(&cfg, 0, sizeof cfg);
    memset(&w, 0, sizeof w);
    memset(&emb, 0, sizeof emb);
    memset(&tok, 0, sizeof tok);
    TEST_ASSERT_EQ(memory_search(NULL, "q", &cfg, &w, &emb, &tok, NULL, out, 2), -1, "NULL db");
    TEST_ASSERT_EQ(memory_search(&db, NULL, &cfg, &w, &emb, &tok, NULL, out, 2), -1, "NULL query");
    TEST_ASSERT_EQ(memory_search(&db, "q", NULL, &w, &emb, &tok, NULL, out, 2), -1, "NULL cfg");
    TEST_ASSERT_EQ(memory_search(&db, "q", &cfg, NULL, &emb, &tok, NULL, out, 2), -1, "NULL w");
    TEST_ASSERT_EQ(memory_search(&db, "q", &cfg, &w, NULL, &tok, NULL, out, 2), -1, "NULL emb");
    TEST_ASSERT_EQ(memory_search(&db, "q", &cfg, &w, &emb, NULL, NULL, out, 2), -1, "NULL tok");
    TEST_ASSERT_EQ(memory_search(&db, "q", &cfg, &w, &emb, &tok, NULL, NULL, 2), -1, "NULL out");
    TEST_ASSERT_EQ(memory_search(&db, "q", &cfg, &w, &emb, &tok, NULL, out, 2), 0, "empty db");
    vector_db_close(&db);

    open_db(&db, 3);
    TEST_ASSERT_EQ(memory_search(&db, "q", &cfg, &w, &emb, &tok, NULL, out, 0), 0, "zero wanted");
    TEST_ASSERT_EQ(memory_search(&db, "q", &cfg, &w, &emb, &tok, NULL, out, -1), -1, "negative");
    TEST_ASSERT_EQ(memory_search(&db, "q", &cfg, &w, &emb, &tok, NULL, out, 2), -1,
                   "an uninitialised embedder fails the search");
    vector_db_close(&db);
    remove(TMP_DB);
}

int main(void) {
    printf("=== memory_search helpers ===\n");
    RUN_TEST(test_clamp_k);
    RUN_TEST(test_fill);
    RUN_TEST(test_arguments);
    TEST_SUMMARY();
}
