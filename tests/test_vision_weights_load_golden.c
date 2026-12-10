/*
 * tests/test_vision_weights_load_golden.c -- vision_model_load_encoder on generated vision.bin
 * files. A file whose floats are their own index (data[i] == i) lets every loaded pointer be
 * checked against the offset it must start at: the four flat arrays, then nine tensors per
 * layer, for several shapes. Then every way to be wrong: NULL arguments, a missing file, a file
 * under 64 bytes, a bad magic, each header field out of range (including a zero or negative FFN
 * width and dimensions whose size math overflows, which must fail instead of wrapping the bounds
 * check), and a file cut short just before each tensor. A failed load leaves nothing loaded and
 * can be freed; a successful one frees cleanly (ASan / LeakSanitizer).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "multimodal/vision_weights_load.h"
#include "test_harness.h"

#define TMP_BIN "/tmp/test_vision_weights_load_golden.bin"

typedef struct {
    int n_layers, embed, hidden, heads, patch_dim, patches;
} Shape;

static size_t body_floats(const Shape *s) {
    size_t e = (size_t)s->embed, h = (size_t)s->hidden;
    size_t flat  = e * s->patch_dim + e + (size_t)s->patches * e + e;
    size_t layer = 2 * e + 4 * e * e + 3 * h * e;
    return flat + (size_t)s->n_layers * layer;
}

/* Writes a vision.bin with the header of `s` and `n_floats` of body (floats = their index). */
static void write_bin(const Shape *s, uint32_t magic, size_t n_floats) {
    FILE *f = fopen(TMP_BIN, "wb");
    int32_t hdr[16];
    memset(hdr, 0, sizeof hdr);
    memcpy(&hdr[0], &magic, sizeof magic);
    hdr[2] = s->n_layers;
    hdr[3] = s->embed;
    hdr[4] = s->hidden;
    hdr[5] = s->heads;
    hdr[6] = s->patch_dim;
    hdr[7] = s->patches;
    fwrite(hdr, sizeof hdr, 1, f);
    for (size_t i = 16; i < 16 + n_floats; i++) {
        float v = (float)i;
        fwrite(&v, sizeof v, 1, f);
    }
    fclose(f);
}

static int load(const Shape *s, uint32_t magic, size_t n_floats, VisionModel *vm) {
    write_bin(s, magic, n_floats);
    memset(vm, 0, sizeof *vm);
    return vision_model_load_encoder(vm, TMP_BIN) == TN_OK;
}

/* Pointer p must start at float index `*at` (its first value is its index); advances `*at`. */
static int expect_at(const float *p, size_t *at, size_t count) {
    int ok = p && *p == (float)*at;
    *at += count;
    return ok;
}

static int layout_ok(const VisionModel *vm, const Shape *s) {
    const VisionWeights *w = &vm->weights;
    size_t e = (size_t)s->embed, h = (size_t)s->hidden, at = 16;
    int ok = expect_at(w->patch_proj_w, &at, e * s->patch_dim);
    ok &= expect_at(w->patch_proj_b, &at, e);
    ok &= expect_at(w->pos_embed, &at, (size_t)s->patches * e);
    ok &= expect_at(w->rms_final_weight, &at, e);
    for (int l = 0; l < s->n_layers; l++) {
        ok &= expect_at(w->rms_att_weight[l], &at, e);
        ok &= expect_at(w->rms_ffn_weight[l], &at, e);
        ok &= expect_at(w->wq[l], &at, e * e);
        ok &= expect_at(w->wk[l], &at, e * e);
        ok &= expect_at(w->wv[l], &at, e * e);
        ok &= expect_at(w->wo[l], &at, e * e);
        ok &= expect_at(w->w1[l], &at, h * e);
        ok &= expect_at(w->w2[l], &at, h * e);
        ok &= expect_at(w->w3[l], &at, h * e);
    }
    return ok && vm->cfg.n_layers == s->n_layers && vm->cfg.embed_dim == s->embed &&
           vm->cfg.hidden_dim == s->hidden && vm->cfg.n_heads == s->heads &&
           vm->cfg.patch_dim == s->patch_dim && vm->cfg.num_patches == s->patches;
}

static void test_valid_layouts(void) {
    static const Shape SHAPES[] = {{1, 2, 3, 1, 4, 5},  {2, 3, 5, 3, 12, 2}, {3, 4, 1, 2, 3, 7},
                                   {5, 8, 16, 4, 6, 9}, {1, 1, 1, 1, 1, 1},  {4, 6, 24, 2, 48, 16}};
    for (size_t i = 0; i < sizeof SHAPES / sizeof SHAPES[0]; i++) {
        VisionModel vm;
        TEST_ASSERT(load(&SHAPES[i], VISION_BIN_MAGIC, body_floats(&SHAPES[i]), &vm),
                    "an exactly sized file loads");
        TEST_ASSERT(vm.vision_loaded && layout_ok(&vm, &SHAPES[i]), "every tensor starts where "
                                                                    "the file puts it");
        vision_model_free(&vm);
        TEST_ASSERT(!vm.vision_loaded, "freed");
        TEST_ASSERT(load(&SHAPES[i], VISION_BIN_MAGIC, body_floats(&SHAPES[i]) + 40, &vm),
                    "trailing bytes are fine");
        vision_model_free(&vm);
    }
}

/* Every shorter body (cut before each tensor) must fail, and leave nothing loaded. */
static void test_truncated(void) {
    static const Shape S = {2, 3, 5, 3, 12, 2};
    size_t total         = body_floats(&S);
    int all_fail = 1, none_loaded = 1;
    for (size_t cut = 0; cut < total; cut++) {
        VisionModel vm;
        all_fail &= !load(&S, VISION_BIN_MAGIC, cut, &vm);
        none_loaded &= !vm.vision_loaded;
        vision_model_free(&vm);
    }
    TEST_ASSERT(all_fail, "a body shorter by even one float is rejected");
    TEST_ASSERT(none_loaded, "a failed load leaves nothing loaded");
}

static void test_header_errors(void) {
    static const Shape OK = {2, 3, 5, 3, 12, 2};
    VisionModel vm;
    Shape bad[16];
    int n              = 0;
    bad[n]             = OK;
    bad[n++].n_layers  = 0;
    bad[n]             = OK;
    bad[n++].n_layers  = 129;
    bad[n]             = OK;
    bad[n++].embed     = 0;
    bad[n]             = OK;
    bad[n++].embed     = 8193;
    bad[n]             = OK;
    bad[n++].heads     = 0;
    bad[n]             = OK;
    bad[n++].heads     = 65;
    bad[n]             = OK;
    bad[n++].patch_dim = 0;
    bad[n]             = OK;
    bad[n++].patches   = 0;
    bad[n]             = OK;
    bad[n++].hidden    = 0;
    bad[n]             = OK;
    bad[n++].hidden    = -5;
    bad[n]             = OK;
    bad[n++].hidden    = INT32_MAX;
    bad[n]             = OK;
    bad[n].embed       = 8192;
    bad[n].patch_dim   = INT32_MAX;
    bad[n++].patches   = INT32_MAX;
    for (int i = 0; i < n; i++) {
        /* A body big enough for the shape, so only the header can reject it. */
        size_t body = body_floats(&bad[i]);
        if (bad[i].hidden < 1 || body > 4000000) body = body_floats(&OK);
        TEST_ASSERT(!load(&bad[i], VISION_BIN_MAGIC, body, &vm),
                    "an out-of-range or oversized header is rejected");
        vision_model_free(&vm);
    }
    TEST_ASSERT(!load(&OK, 0x12345678u, body_floats(&OK), &vm), "bad magic rejected");
    memset(&vm, 0, sizeof vm);
    FILE *f = fopen(TMP_BIN, "wb");
    fwrite("VISW", 4, 1, f);
    fclose(f);
    TEST_ASSERT(vision_model_load_encoder(&vm, TMP_BIN) != TN_OK, "a file under 64 bytes fails");
    TEST_ASSERT(vision_model_load_encoder(NULL, TMP_BIN) == TN_ERR_INVALID_ARGS, "NULL model");
    TEST_ASSERT(vision_model_load_encoder(&vm, NULL) == TN_ERR_INVALID_ARGS, "NULL path");
    TEST_ASSERT(vision_model_load_encoder(&vm, "/nonexistent/vision.bin") != TN_OK, "no file");
    TEST_ASSERT(!vm.vision_loaded, "nothing loaded after the errors");
    remove(TMP_BIN);
}

int main(void) {
    printf("=== vision encoder weight loading ===\n");
    RUN_TEST(test_valid_layouts);
    RUN_TEST(test_truncated);
    RUN_TEST(test_header_errors);
    TEST_SUMMARY();
}
