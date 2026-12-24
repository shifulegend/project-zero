/*
 * tests/test_lora_gguf.c — standard GGUF LoRA adapters (issue #132) against the .lora.bin path.
 *
 * The same adapter values are written as a .lora.bin (the existing, trusted path) and as GGUF
 * adapters (F16, F32 and BF16 tensors; also converted by tools/lora_bin_to_gguf.py). Every
 * loaded module must be bit-identical, and transformer_forward() over several tokens on a tiny
 * 2-layer GQA model must give bit-identical logits through both paths, all seven targets active
 * (and different from the adapter-free baseline, so the check is not vacuous). Values are
 * multiples of 1/16, exact in F16, BF16 and F32. Refusals: test_lora_gguf_refuse.c.
 */
#include "lora_gguf_fixture.h"

/* ---- tests ---- */
static void paths(char *bin, char *gg, char *py, size_t n, const char *tag) {
    snprintf(bin, n, "/tmp/tn_lg_%d_%s.lora.bin", (int)getpid(), tag);
    snprintf(gg, n, "/tmp/tn_lg_%d_%s.gguf", (int)getpid(), tag);
    snprintf(py, n, "/tmp/tn_lg_%d_%s_py.gguf", (int)getpid(), tag);
}

static int load_both(const Config *c, const char *bin, const char *gg, LoRAWeights *lb,
                     LoRAWeights *lg) {
    int kv          = config_kv_dim(c);
    TernaryError e1 = lora_load_auto(lb, bin, c->dim, c->dim, kv, c->hidden_dim, NL);
    TernaryError e2 = lora_load_auto(lg, gg, c->dim, c->dim, kv, c->hidden_dim, NL);
    return e1 == TN_OK && e2 == TN_OK;
}

static void test_gguf_matches_bin(void) {
    tn_simd_init();
    Config c = tiny_cfg();
    Values x;
    values_make(&x, &c);
    char bin[96], gg[96], py[96];
    paths(bin, gg, py, sizeof(bin), "full");
    write_lora_bin(bin, &c, &x);
    TransformerWeights w;
    model_alloc(&w, &c);
    float base[32], want[32], got[32];
    run_tokens(&c, &w, NULL, base);
    static const int types[3] = {1, 0, 30};
    for (int i = 0; i < 3; i++) {
        GSpec g;
        spec_full(&g, &c, &x, types[i]);
        write_gguf(gg, &g);
        spec_free(&g);
        LoRAWeights lb, lg;
        TEST_ASSERT(load_both(&c, bin, gg, &lb, &lg), "both adapters load");
        TEST_ASSERT(lora_same(&c, &lb, &lg), "GGUF modules are bit-identical to .lora.bin");
        run_tokens(&c, &w, &lb, want);
        run_tokens(&c, &w, &lg, got);
        TEST_ASSERT(memcmp(want, got, sizeof(want)) == 0,
                    "forward logits through the GGUF adapter equal the .lora.bin golden");
        TEST_ASSERT(memcmp(base, got, sizeof(base)) != 0, "the adapter changes the logits");
        lora_free(&lb);
        lora_free(&lg);
    }
    model_free(&w, &c);
    values_free(&x);
    remove(bin);
    remove(gg);
}

static void test_python_converter(void) {
    if (system("python3 -c 'import struct' >/dev/null 2>&1") != 0) {
        printf("  SKIP: python3 not available\n");
        return;
    }
    Config c = tiny_cfg();
    Values x;
    values_make(&x, &c);
    char bin[96], gg[96], py[96], cmd[400];
    paths(bin, gg, py, sizeof(bin), "py");
    write_lora_bin(bin, &c, &x);
    static const char *dt[2] = {"f16", "f32"};
    for (int i = 0; i < 2; i++) {
        snprintf(cmd, sizeof(cmd), "python3 tools/lora_bin_to_gguf.py %s %s --dtype %s", bin, py,
                 dt[i]);
        TEST_ASSERT(system(cmd) == 0, "tools/lora_bin_to_gguf.py converts the .lora.bin");
        LoRAWeights lb, lg;
        TEST_ASSERT(load_both(&c, bin, py, &lb, &lg), "script-built adapter loads");
        TEST_ASSERT(lora_same(&c, &lb, &lg), "script-built GGUF equals the .lora.bin modules");
        lora_free(&lb);
        lora_free(&lg);
    }
    values_free(&x);
    remove(bin);
    remove(py);
}

static void test_auto_dispatch(void) {
    Config c = tiny_cfg();
    Values x;
    values_make(&x, &c);
    char bin[96], gg[96], py[96];
    paths(bin, gg, py, sizeof(bin), "auto");
    write_lora_bin(bin, &c, &x);
    TEST_ASSERT(!lora_file_is_gguf(bin), ".lora.bin is not sniffed as GGUF");
    TEST_ASSERT(!lora_file_is_gguf("/nonexistent/x.gguf"), "a missing file is not GGUF");
    LoRAWeights l;
    TEST_ASSERT(lora_load_auto(&l, bin, c.dim, c.dim, config_kv_dim(&c), c.hidden_dim, NL) == TN_OK,
                ".lora.bin still loads through lora_load_auto");
    lora_free(&l);
    GSpec g;
    spec_full(&g, &c, &x, 1);
    write_gguf(gg, &g);
    TEST_ASSERT(lora_file_is_gguf(gg), "a GGUF adapter is sniffed");
    spec_free(&g);
    values_free(&x);
    remove(bin);
    remove(gg);
}

int main(void) {
    RUN_TEST(test_gguf_matches_bin);
    RUN_TEST(test_python_converter);
    RUN_TEST(test_auto_dispatch);
    TEST_SUMMARY();
}
