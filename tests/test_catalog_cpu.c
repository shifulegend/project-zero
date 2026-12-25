/*
 * tests/test_catalog_cpu.c — processor fit of a catalogue file (issue #150): the kernel table, the
 * three outcomes, and that every quant the shipped catalogue uses is one the table knows.
 */
#include <stdio.h>
#include <string.h>

#include "catalog/catalog_cpu.h"
#include "catalog/catalog_store.h"
#include "platform/tn_strings.h"
#include "test_harness.h"

static void test_table(void) {
    TEST_ASSERT(strcmp(catalog_cpu_requires("I2_S"), "") == 0, "ternary I2_S needs no AVX2");
    TEST_ASSERT(strcmp(catalog_cpu_requires("i2_s"), "") == 0, "case-insensitive");
    TEST_ASSERT(strcmp(catalog_cpu_requires("TQ2_0"), "") == 0, "TQ2_0 too");
    TEST_ASSERT(strcmp(catalog_cpu_requires("Q4_K_M"), "avx2") == 0, "k-quants need AVX2");
    TEST_ASSERT(strcmp(catalog_cpu_requires("Q8_0"), "avx2") == 0, "Q8_0 needs AVX2");
    TEST_ASSERT(strcmp(catalog_cpu_requires("Q2_0"), "avx2") == 0, "Q2_0 is called directly");
    TEST_ASSERT(strcmp(catalog_cpu_requires("F16"), "avx2") == 0, "F16 too");
    TEST_ASSERT(strcmp(catalog_cpu_requires(NULL), "avx2") == 0, "unknown: assume AVX2");
}

static void test_fit(void) {
    CatCpu old = {1, 0}, modern = {1, 1}, arm = {0, 0};
    TEST_ASSERT_EQ(catalog_cpu_fit("Q4_K_M", &old), CAT_CPU_WONT, "k-quant, no AVX2");
    TEST_ASSERT_EQ(catalog_cpu_fit("I2_S", &old), CAT_CPU_SLOW, "ternary, no AVX2");
    TEST_ASSERT_EQ(catalog_cpu_fit("Q4_K_M", &modern), CAT_CPU_RUNS, "AVX2 runs it");
    TEST_ASSERT_EQ(catalog_cpu_fit("Q4_K_M", &arm), CAT_CPU_RUNS, "not x86: not judged");
    TEST_ASSERT_EQ(catalog_cpu_fit("Q4_K_M", NULL), CAT_CPU_RUNS, "no facts: not judged");
    TEST_ASSERT(strcmp(catalog_cpu_name(CAT_CPU_WONT), "no") == 0, "name");
    TEST_ASSERT(strcmp(catalog_cpu_sentence(CAT_CPU_RUNS), "") == 0, "no sentence at full speed");
    TEST_ASSERT(strstr(catalog_cpu_sentence(CAT_CPU_SLOW), "slower") != NULL, "slower");
}

/* Every quant in the built-in catalogue is either a known ternary type or treated as AVX2. */
static int quant_known(const char *q, const char *const *known, size_t n) {
    for (size_t x = 0; x < n; x++)
        if (strcasecmp(q, known[x]) == 0) return 1;
    return 0;
}

static void test_shipped_quants_known(void) {
    static const char *const known[] = {"I2_S",   "TQ1_0",  "TQ2_0",  "Q2_0", "Q2_K",  "Q3_K_M",
                                        "Q4_K_S", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0",  "F16",
                                        "BF16",   "Q4_0",   "Q5_0",   "Q5_1", "Q5_K_S"};
    Catalog c;
    CatSource src;
    char note[300];
    CatStoreEnv env;
    memset(&env, 0, sizeof(env)); /* no override, no cache: the built-in snapshot */
    TEST_ASSERT_EQ(catalog_load_ex(&env, &c, &src, note, sizeof note), 0, note);
    for (int i = 0; i < c.n_families; i++)
        for (int j = 0; j < c.families[i].n_models; j++)
            for (int k = 0; k < c.families[i].models[j].n_variants; k++) {
                const char *q = c.families[i].models[j].variants[k].quant;
                TEST_ASSERT(quant_known(q, known, sizeof(known) / sizeof(known[0])), q);
            }
    catalog_free(&c);
}

int main(void) {
    RUN_TEST(test_table);
    RUN_TEST(test_fit);
    RUN_TEST(test_shipped_quants_known);
    TEST_SUMMARY();
}
