/*
 * tests/test_catalog_names.c — the catalogue's name checks must agree with the ones `pz pull`
 * applies (cli/model_ref): a manifest entry the catalogue accepts has to be one a pull selects
 * the same way. The corpus mixes valid names, traversal, separators, case, length limits and a
 * deterministic sweep of every short string over a small alphabet.
 */
#include <string.h>

#include "catalog/catalog_names.h"
#include "cli/model_ref.h"
#include "test_harness.h"

static const char *const k_corpus[] = {
    "acme/model",
    "acme/model-GGUF",
    "a/b",
    "a.b/c_d",
    "a/b/c",
    "a",
    "/b",
    "a/",
    "../x",
    "a/..",
    "a/.hidden",
    ".a/b",
    "a b/c",
    "a/b c",
    "a/b:Q4",
    "a:b/c",
    "",
    "o/r\n",
    "o/r\x01",
    "é/x",
    "owner/repo-with-dashes.and.dots_and_underscores",
    "x/y+z",
    "a//b",
    "model.gguf",
    "Model-Q4_K_M.gguf",
    "model-q4_k_m.GGUF",
    ".model.gguf",
    "model.gguf.part",
    "m.bin",
    "mmproj-model.gguf",
    "model-MMPROJ-F16.gguf",
    "m-00001-of-00002.gguf",
    "m-of-1.gguf",
    "m-of-0.gguf",
    "a/b.gguf",
    "../a.gguf",
    "a b.gguf",
    "m+x.gguf",
    "x.gguf",
    ".gguf",
    "gguf",
    "ggml-model-i2_s.gguf",
    "DeepSeek-V2-Lite-Chat.Q4_K_S.gguf",
    "Ternary-Bonsai-2-4B-PQ2_0.gguf",
    "Ternary-Bonsai-2-4B-Q2_0_g64.gguf",
    "Q4_K_M",
    "Q4-K-M",
    "i2_s",
    "Q2_0",
    "Q8_0.gguf",
    "q8_0",
    "Q4_K_M:x",
    "Q 4",
    "Q4/K",
};

static void test_corpus(void) {
    PzModelRef r;
    for (size_t i = 0; i < sizeof(k_corpus) / sizeof(k_corpus[0]); i++) {
        const char *s = k_corpus[i];
        int ref       = pz_model_ref_parse(s, &r) == 0 && r.quant[0] == '\0';
        TEST_ASSERT_EQ(catalog_name_repo_ok(s) != 0, ref != 0, s);
        char probe[128];
        snprintf(probe, sizeof(probe), "o/r:%s", s);
        TEST_ASSERT_EQ(catalog_name_quant_ok(s) != 0, pz_model_ref_parse(probe, &r) == 0, s);
        TEST_ASSERT_EQ(catalog_name_file_ok(s) != 0, pz_gguf_name_ok(s) != 0, s);
        for (size_t j = 0; j < sizeof(k_corpus) / sizeof(k_corpus[0]); j++)
            TEST_ASSERT_EQ(catalog_name_has_quant(s, k_corpus[j]) != 0,
                           pz_name_has_quant(s, k_corpus[j]) != 0, s);
    }
}

/* Every string of length 0..4 over an alphabet that exercises each rule. */
static void check_sweep(char *buf, int len, int max) {
    static const char alpha[] = "a-._/:+ Q";
    PzModelRef r;
    char probe[64];
    buf[len] = '\0';
    int ref  = pz_model_ref_parse(buf, &r) == 0 && r.quant[0] == '\0';
    if (catalog_name_repo_ok(buf) != ref) TEST_ASSERT(0, buf);
    snprintf(probe, sizeof(probe), "o/r:%s", buf);
    if ((catalog_name_quant_ok(buf) != 0) != (pz_model_ref_parse(probe, &r) == 0))
        TEST_ASSERT(0, buf);
    if (catalog_name_has_quant(buf, "a") != pz_name_has_quant(buf, "a")) TEST_ASSERT(0, buf);
    if (len == max) return;
    for (size_t k = 0; k < sizeof(alpha) - 1; k++) {
        buf[len] = alpha[k];
        check_sweep(buf, len + 1, max);
    }
}

static void test_sweep(void) {
    char buf[16];
    check_sweep(buf, 0, 5);
    TEST_ASSERT(1, "sweep finished without a mismatch");
}

static void test_limits(void) {
    char seg[200], text[400], file[300];
    memset(seg, 'a', 97);
    seg[97] = '\0';
    snprintf(text, sizeof(text), "%s/r", seg);
    TEST_ASSERT(!catalog_name_repo_ok(text), "a 97-character owner");
    seg[96] = '\0';
    snprintf(text, sizeof(text), "%s/r", seg);
    TEST_ASSERT(catalog_name_repo_ok(text), "a 96-character owner");
    memset(file, 'a', 196);
    strcpy(file + 196, ".gguf");
    TEST_ASSERT(!catalog_name_file_ok(file), "a 201-character file name");
    memset(file, 'a', 195);
    strcpy(file + 195, ".gguf");
    TEST_ASSERT(catalog_name_file_ok(file), "a 200-character file name");
    TEST_ASSERT(!catalog_name_repo_ok(NULL) && !catalog_name_file_ok(NULL), "NULL");
    TEST_ASSERT(!catalog_name_quant_ok(NULL) && !catalog_name_has_quant(NULL, "x"), "NULL");
}

int main(void) {
    RUN_TEST(test_corpus);
    RUN_TEST(test_sweep);
    RUN_TEST(test_limits);
    TEST_SUMMARY();
}
