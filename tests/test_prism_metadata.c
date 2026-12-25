/*
 * test_prism_metadata.c — q35_load_prism() must fail closed on malformed `prism.hadamard.*`
 * metadata (TN_ERR_INVALID_WEIGHTS, no prism descriptor left behind) and stay out of the way of
 * files that have none. Hand-builds an in-memory header (as test_gguf_truncated.c does), no file.
 */
#include <stdlib.h>
#include <string.h>

#include "core/gguf_reader.h"
#include "core/weights.h"
#include "runtime/gguf_load_q35_prism.h"
#include "runtime/gguf_load_util.h"
#include "runtime/gguf_loader.h"
#include "test_harness.h"

#define PK "prism.hadamard."

static GGUFMeta *add(GGUFHeader *h, const char *key, GGUFValType t) {
    GGUFMeta *m = &h->meta[h->n_meta++];
    memset(m, 0, sizeof(*m));
    snprintf(m->key, sizeof(m->key), "%s", key);
    m->val_type = t;
    return m;
}

static void put_u32(GGUFHeader *h, const char *k, uint32_t v) {
    add(h, k, GGUF_VAL_UINT32)->val.u32 = v;
}

static void put_str(GGUFHeader *h, const char *k, const char *s) {
    GGUFMeta *m       = add(h, k, GGUF_VAL_STRING);
    m->val.string.str = (char *)s;
    m->val.string.len = strlen(s);
}

static void put_i32s(GGUFHeader *h, const char *k, const int32_t *v, uint64_t n) {
    GGUFMeta *m            = add(h, k, GGUF_VAL_ARRAY);
    m->val.array.elem_type = GGUF_VAL_INT32;
    m->val.array.count     = n;
    m->val.array.data      = v;
}

/* Well-formed scalars; the caller adds the arrays (or breaks something on purpose). */
static GGUFHeader *base(uint32_t version, uint32_t block, const char *sign_mode) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(*h));
    snprintf(h->arch, sizeof(h->arch), "qwen35");
    put_u32(h, PK "version", version);
    put_u32(h, PK "block_size", block);
    put_str(h, PK "transform", "normalized-sylvester-walsh-hadamard");
    put_str(h, PK "axis", "input-last-dimension");
    put_str(h, PK "sign_mode", sign_mode);
    return h;
}

static TernaryError load(const GGUFHeader *h, bool *left_prism) {
    TransformerWeights w;
    memset(&w, 0, sizeof(w));
    MoEConfig mc;
    memset(&mc, 0, sizeof(mc));
    GGUFWeightStore *st = gguf_ld_store_alloc();
    TernaryError e      = q35_load_prism(&w, h, &mc, 1, st);
    *left_prism         = w.q35.prism != NULL;
    weights_free_gguf(st);
    return e;
}

static void expect_refused(GGUFHeader *h, const char *what) {
    bool left;
    TernaryError e = load(h, &left);
    TEST_ASSERT(e == TN_ERR_INVALID_WEIGHTS && !left, what);
    free(h);
}

static void test_absent_metadata_is_ignored(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(*h));
    bool left;
    TEST_ASSERT(load(h, &left) == TN_OK && !left, "no prism keys -> loader does nothing");
    free(h);
}

static void test_scalar_validation(void) {
    expect_refused(base(3, 512, "identity"), "version 3 refused");
    expect_refused(base(0, 512, "identity"), "version 0 refused");
    expect_refused(base(2, 1000, "identity"), "block_size not a power of two refused");
    expect_refused(base(2, 0, "identity"), "block_size 0 refused");
    expect_refused(base(2, 512, "random"), "unknown sign_mode refused");
    GGUFHeader *h             = base(2, 512, "identity");
    h->meta[2].val.string.str = (char *)"other"; /* the transform key */
    h->meta[2].val.string.len = 5;
    expect_refused(h, "unknown transform refused");
    h                         = base(2, 512, "identity");
    h->meta[3].val.string.str = (char *)"output-first-dimension"; /* the axis key */
    h->meta[3].val.string.len = strlen("output-first-dimension");
    expect_refused(h, "unknown axis refused");
}

static void test_sign_table_validation(void) {
    static const int32_t w_ok[]      = {512, 1024};
    static const int32_t w_bad[]     = {512, 1000};
    static const int32_t v_bad[1536] = {[0] = 2}; /* not +-1 */
    GGUFHeader *h                    = base(2, 512, "explicit");
    expect_refused(h, "explicit sign_mode without arrays refused");
    h = base(2, 512, "explicit");
    put_i32s(h, PK "sign_widths", w_ok, 2);
    put_i32s(h, PK "sign_values", v_bad, 512); /* 512 != 1536 total */
    expect_refused(h, "sign_values length != sum(sign_widths) refused");
    h = base(2, 512, "explicit");
    put_i32s(h, PK "sign_widths", w_bad, 2);
    put_i32s(h, PK "sign_values", v_bad, 1512);
    expect_refused(h, "width not a multiple of block_size refused");
    h = base(2, 512, "explicit");
    put_i32s(h, PK "sign_widths", w_ok, 2);
    put_i32s(h, PK "sign_values", v_bad, 1536);
    expect_refused(h, "sign value other than +-1 refused");
}

int main(void) {
    RUN_TEST(test_absent_metadata_is_ignored);
    RUN_TEST(test_scalar_validation);
    RUN_TEST(test_sign_table_validation);
    TEST_SUMMARY();
}
