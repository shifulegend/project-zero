/*
 * tests/test_catalog_search.c — the one matching rule of `pz catalog TERM`, /catalog and the web
 * search (issue #150) over the fixture manifest: every word must match some field, ignoring case;
 * counts; and the "Did you mean" suggestions.
 */
#include <string.h>

#include "catalog/catalog_search.h"
#include "catalog_fixture.h"

static Catalog g_cat;

static int matches(const char *id, const char *query) {
    const CatFamily *f = NULL;
    const CatModel *m  = catalog_find_model(&g_cat, id, &f);
    return m && catalog_model_matches(f, m, query);
}

static void test_fields(void) {
    TEST_ASSERT(matches("alpha-small", NULL), "no query matches all");
    TEST_ASSERT(matches("alpha-small", ""), "an empty query too");
    TEST_ASSERT(matches("alpha-small", "small"), "the id");
    TEST_ASSERT(matches("alpha-small", "ALPHA SMALL"), "the name, any case");
    TEST_ASSERT(matches("alpha-small", "acme/alpha"), "the repository");
    TEST_ASSERT(matches("alpha-small", "chat"), "a tag");
    TEST_ASSERT(matches("alpha-small", "acme"), "the vendor");
    TEST_ASSERT(matches("alpha-small", "llama"), "the architecture");
    TEST_ASSERT(matches("alpha-small", "q8_0"), "a file quant");
    TEST_ASSERT(matches("beta-one", "i2_s"), "a ternary quant");
    TEST_ASSERT(!matches("beta-one", "alpha"), "another family's word");
}

static void test_every_word(void) {
    TEST_ASSERT(matches("alpha-small", "alpha Q8_0"), "both words match");
    TEST_ASSERT(!matches("alpha-big", "alpha Q8_0"), "alpha-big has no Q8_0");
    TEST_ASSERT(matches("alpha-small", "  small   chat "), "extra blanks are ignored");
    char longq[CAT_QUERY_MAX + 2];
    memset(longq, 'a', sizeof longq - 1);
    longq[sizeof longq - 1] = '\0';
    TEST_ASSERT(!matches("alpha-small", longq), "an over-long query matches nothing");
}

static void test_counts(void) {
    TEST_ASSERT_EQ(catalog_count_matches(&g_cat, NULL), 3, "three models");
    TEST_ASSERT_EQ(catalog_count_matches(&g_cat, "alpha"), 2, "two alpha models");
    TEST_ASSERT_EQ(catalog_count_matches(&g_cat, "Q4_K_M"), 2, "two with Q4_K_M");
    TEST_ASSERT_EQ(catalog_count_matches(&g_cat, "nothing-like-this"), 0, "none");
}

static void test_suggest(void) {
    char out[3][CAT_ID_MAX + 1];
    TEST_ASSERT_EQ(catalog_suggest(&g_cat, "alpa-small", out, 3), 1, "one typo away from one id");
    TEST_ASSERT(strcmp(out[0], "alpha-small") == 0, "alpha-small");
    TEST_ASSERT_EQ(catalog_suggest(&g_cat, "alpha", out, 3), 2, "a contained word: both alpha ids");
    TEST_ASSERT_EQ(catalog_suggest(&g_cat, "beta", out, 3), 1, "a contained word");
    TEST_ASSERT(strcmp(out[0], "beta-one") == 0, "beta-one");
    TEST_ASSERT_EQ(catalog_suggest(&g_cat, "zzzz", out, 3), 0, "nothing close");
    TEST_ASSERT_EQ(catalog_suggest(&g_cat, "alpha", out, 1), 1, "at most max");
    TEST_ASSERT_EQ(catalog_suggest(&g_cat, NULL, out, 3), 0, "NULL");
}

int main(void) {
    char err[200];
    TEST_ASSERT_EQ(catalog_parse(FIXTURE_JSON, &g_cat, err, sizeof err), 0, "fixture parses");
    RUN_TEST(test_fields);
    RUN_TEST(test_every_word);
    RUN_TEST(test_counts);
    RUN_TEST(test_suggest);
    catalog_free(&g_cat);
    TEST_SUMMARY();
}
