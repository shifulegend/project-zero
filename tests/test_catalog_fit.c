/*
 * tests/test_catalog_fit.c — catalog_fit and catalog_recommend: the 70% / 90% boundaries to the
 * byte, the overhead estimate, and which variant is recommended for a given amount of free RAM.
 */
#include <string.h>

#include "catalog/catalog_fit.h"
#include "test_harness.h"

/* A variant whose stated minimum RAM dominates (the file is tiny), so `need` is exact. */
static CatVariant stated(double gb) {
    CatVariant v;
    memset(&v, 0, sizeof(v));
    v.bytes      = 1000;
    v.min_ram_gb = gb;
    return v;
}

static void test_overhead(void) {
    TEST_ASSERT_EQ(catalog_overhead_bytes(0), 256LL * 1024 * 1024, "a fixed 256 MiB");
    TEST_ASSERT_EQ(catalog_overhead_bytes(8000), 1000 + 256LL * 1024 * 1024, "plus file / 8");
    CatVariant v;
    memset(&v, 0, sizeof(v));
    v.bytes        = 8000000000LL;
    CatFitResult r = catalog_fit(&v, 100000000000LL);
    TEST_ASSERT_EQ(r.need_bytes, 8000000000LL + 1000000000LL + 256LL * 1024 * 1024, "need");
    TEST_ASSERT_EQ(r.free_bytes, 100000000000LL, "free is echoed");
}

static void test_boundaries(void) {
    CatVariant v = stated(7.0); /* need = 7e9 */
    TEST_ASSERT(catalog_fit(&v, 10000000000LL).state == CAT_FIT_FITS, "exactly 70% fits");
    TEST_ASSERT(catalog_fit(&v, 9999999999LL).state == CAT_FIT_TIGHT, "one byte less is tight");
    v = stated(9.0);
    TEST_ASSERT(catalog_fit(&v, 10000000000LL).state == CAT_FIT_TIGHT, "exactly 90% is tight");
    TEST_ASSERT(catalog_fit(&v, 9999999999LL).state == CAT_FIT_TOO_LARGE, "one byte less is large");
    v = stated(0.0);
    TEST_ASSERT(catalog_fit(&v, 1).state == CAT_FIT_TOO_LARGE, "1 byte free");
    TEST_ASSERT(catalog_fit(&v, 0).state == CAT_FIT_UNKNOWN, "0 free = unknown");
    TEST_ASSERT(catalog_fit(&v, -5).state == CAT_FIT_UNKNOWN, "negative free = unknown");
    v       = stated(7.0);
    v.bytes = 8000000000LL; /* the file plus overhead (9.27e9) beats the stated 7e9 */
    TEST_ASSERT(catalog_fit(&v, 14000000000LL).state == CAT_FIT_FITS, "file + overhead wins");
    TEST_ASSERT(catalog_fit(&v, 13000000000LL).state == CAT_FIT_TIGHT, "and sets the boundary");
}

static void test_names(void) {
    TEST_ASSERT(strcmp(catalog_fit_name(CAT_FIT_FITS), "fits") == 0, "fits");
    TEST_ASSERT(strcmp(catalog_fit_name(CAT_FIT_TIGHT), "tight") == 0, "tight");
    TEST_ASSERT(strcmp(catalog_fit_name(CAT_FIT_TOO_LARGE), "too large") == 0, "too large");
    TEST_ASSERT(strcmp(catalog_fit_name(CAT_FIT_UNKNOWN), "unknown") == 0, "unknown");
}

static void set_variant(CatVariant *v, const char *quant, long long bytes, int rec) {
    memset(v, 0, sizeof(*v));
    snprintf(v->quant, sizeof(v->quant), "%s", quant);
    v->bytes       = bytes;
    v->recommended = rec;
}

/* Q4_K_M 1.0 GB (needs 1.39e9), Q5_K_M 1.2 GB (1.62e9), Q8_0 1.7 GB (2.18e9). */
static void test_recommend(void) {
    CatVariant vs[3];
    CatModel m;
    memset(&m, 0, sizeof(m));
    set_variant(&vs[0], "Q8_0", 1700000000LL, 0);
    set_variant(&vs[1], "Q4_K_M", 1000000000LL, 0);
    set_variant(&vs[2], "Q5_K_M", 1200000000LL, 0);
    m.variants   = vs;
    m.n_variants = 3;
    TEST_ASSERT_EQ(catalog_recommend(&m, 64000000000LL), 0, "plenty of RAM: the largest");
    TEST_ASSERT_EQ(catalog_recommend(&m, 3200000000LL), 0, "Q8_0 fits at 70% of 3.2 GB");
    TEST_ASSERT_EQ(catalog_recommend(&m, 3000000000LL), 1, "Q8_0 out, Q5 is close: Q4_K_M");
    TEST_ASSERT_EQ(catalog_recommend(&m, 2400000000LL), 1, "Q5_K_M fits, Q4_K_M preferred");
    TEST_ASSERT_EQ(catalog_recommend(&m, 2000000000LL), 1, "only Q4_K_M fits");
    TEST_ASSERT_EQ(catalog_recommend(&m, 1700000000LL), 1, "Q4_K_M tight: the largest tight");
    TEST_ASSERT_EQ(catalog_recommend(&m, 100), 1, "nothing fits: the smallest file");
    TEST_ASSERT_EQ(catalog_recommend(&m, 0), 1, "unknown RAM, none flagged: Q4_K_M");
    vs[0].recommended = 1;
    TEST_ASSERT_EQ(catalog_recommend(&m, 0), 0, "unknown RAM: the curator's pick");
    TEST_ASSERT_EQ(catalog_recommend(&m, -1), 0, "negative RAM is unknown too");

    /* Without a Q4_K_M, the largest that fits. */
    snprintf(vs[1].quant, sizeof(vs[1].quant), "Q6_K");
    vs[0].recommended = 0;
    TEST_ASSERT_EQ(catalog_recommend(&m, 64000000000LL), 0, "no Q4_K_M: largest");
    TEST_ASSERT_EQ(catalog_recommend(&m, 0), 0, "no Q4_K_M, none flagged: the first");
    m.n_variants = 0;
    TEST_ASSERT_EQ(catalog_recommend(&m, 64000000000LL), -1, "no variants");
}

static void test_prefers_q4_only_when_close(void) {
    CatVariant vs[2];
    CatModel m;
    memset(&m, 0, sizeof(m));
    set_variant(&vs[0], "Q4_K_M", 1000000000LL, 0);
    set_variant(&vs[1], "Q6_K", 1250000000LL, 0); /* exactly 25% bigger */
    m.variants   = vs;
    m.n_variants = 2;
    TEST_ASSERT_EQ(catalog_recommend(&m, 64000000000LL), 0, "25% bigger: Q4_K_M");
    vs[1].bytes = 1250000001LL;
    TEST_ASSERT_EQ(catalog_recommend(&m, 64000000000LL), 1, "more than 25% bigger: the larger");
}

int main(void) {
    RUN_TEST(test_overhead);
    RUN_TEST(test_boundaries);
    RUN_TEST(test_names);
    RUN_TEST(test_recommend);
    RUN_TEST(test_prefers_q4_only_when_close);
    TEST_SUMMARY();
}
