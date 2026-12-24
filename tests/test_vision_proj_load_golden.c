/*
 * tests/test_vision_proj_load_golden.c -- vision_model_load_projector on generated projector.bin
 * files (floats are their own index, so every loaded pointer is checked against the offset it must
 * start at). Two-layer MLP and pixel-shuffle shapes, with and without biases, scale factors <= 0
 * (read as 1), > 1, files exactly long enough, one float short, and longer; then each way to be
 * wrong: NULL arguments, a missing file, a file under 64 bytes, a bad magic, a zero or negative
 * dimension. The hash covers the result and the offsets of the four tensors and was recorded from
 * the macro-based original on gcc and clang. Hostile sizes (products that overflow int or size_t)
 * must fail, not wrap.
 */
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "multimodal/vision_weights_load.h"
#include "test_harness.h"

#define TMP_BIN "/tmp/test_vision_proj_load_golden.bin"
#define EXPECTED_HASH 0xee03fea5350d0184ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_i(long long v) {
    const unsigned char *b = (const unsigned char *)&v;
    for (size_t i = 0; i < sizeof v; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

typedef struct {
    int vd, ld, hd, bias, sf;
} Shape;

/* Writes a projector.bin: header from `s`, then `n_floats` floats whose values are their index. */
static void write_bin(const Shape *s, uint32_t magic, size_t n_floats) {
    FILE *f = fopen(TMP_BIN, "wb");
    int32_t hdr[16];
    memset(hdr, 0, sizeof hdr);
    memcpy(&hdr[0], &magic, sizeof magic);
    hdr[2] = s->vd;
    hdr[3] = s->ld;
    hdr[4] = s->hd;
    hdr[5] = s->bias;
    hdr[6] = s->sf;
    fwrite(hdr, sizeof hdr, 1, f);
    for (size_t i = 16; i < 16 + n_floats; i++) {
        float v = (float)i;
        fwrite(&v, sizeof v, 1, f);
    }
    fclose(f);
}

/* Floats the body must hold for shape `s` (computed independently of the loader). */
static size_t need_floats(const Shape *s) {
    int sf   = s->sf <= 0 ? 1 : s->sf;
    size_t b = s->bias ? 1 : 0;
    if (s->hd == 0) return (size_t)s->ld * ((size_t)s->vd * sf * sf) + b * (size_t)s->ld;
    return (size_t)s->hd * s->vd + b * (size_t)s->hd + (size_t)s->ld * s->hd + b * (size_t)s->ld;
}

/* Float index a tensor pointer starts at, or -1 for NULL. */
static long long at_of(const float *p) {
    return p ? (long long)*p : -1;
}

static int load(const Shape *s, uint32_t magic, size_t n_floats, VisionModel *vm) {
    write_bin(s, magic, n_floats);
    memset(vm, 0, sizeof *vm);
    return vision_model_load_projector(vm, TMP_BIN) == TN_OK;
}

static void mix_loaded(int ok, const VisionModel *vm) {
    mix_i(ok);
    mix_i(vm->proj_loaded);
    if (!ok) return;
    mix_i(vm->proj.vision_dim);
    mix_i(vm->proj.llm_dim);
    mix_i(vm->proj.hidden_dim);
    mix_i(vm->proj.scale_factor);
    mix_i(at_of(vm->proj.w_down));
    mix_i(at_of(vm->proj.bias_down));
    mix_i(at_of(vm->proj.w_up));
    mix_i(at_of(vm->proj.bias_up));
}

/* One shape at three body lengths: exact (loads), one short (fails), longer (loads). */
static int check_shape(const Shape *s) {
    size_t need = need_floats(s);
    int good    = 1;
    VisionModel vm;
    int ok = load(s, PROJECTOR_BIN_MAGIC, need, &vm);
    mix_loaded(ok, &vm);
    good &= ok && vm.proj_loaded;
    if (ok) vision_model_free(&vm);
    ok = load(s, PROJECTOR_BIN_MAGIC, need - 1, &vm);
    mix_loaded(ok, &vm);
    good &= !ok && !vm.proj_loaded;
    ok = load(s, PROJECTOR_BIN_MAGIC, need + 9, &vm);
    mix_loaded(ok, &vm);
    good &= ok;
    if (ok) vision_model_free(&vm);
    return good;
}

static void test_shapes(void) {
    static const int vds[] = {1, 3, 8}, lds[] = {1, 4}, hds[] = {0, 1, 5}, biases[] = {0, 1, 2},
                     sfs[] = {-1, 0, 1, 2, 3};
    int good               = 1;
    /* one counter over the 3 x 2 x 3 x 3 x 5 combinations, the last list varying fastest */
    for (int i = 0; i < 3 * 2 * 3 * 3 * 5; i++) {
        Shape s = {vds[i / 90], lds[i / 45 % 2], hds[i / 15 % 3], biases[i / 5 % 3], sfs[i % 5]};
        good &= check_shape(&s);
    }
    TEST_ASSERT(good, "every shape loads when long enough and fails one float short");
}

static void test_layout(void) {
    Shape s = {3, 4, 5, 1, 1};
    VisionModel vm;
    TEST_ASSERT(load(&s, PROJECTOR_BIN_MAGIC, need_floats(&s), &vm), "MLP loads");
    TEST_ASSERT_EQ(at_of(vm.proj.w_down), 16, "w_down first");
    TEST_ASSERT_EQ(at_of(vm.proj.bias_down), 16 + 15, "then bias_down");
    TEST_ASSERT_EQ(at_of(vm.proj.w_up), 16 + 15 + 5, "then w_up");
    TEST_ASSERT_EQ(at_of(vm.proj.bias_up), 16 + 15 + 5 + 20, "then bias_up");
    vision_model_free(&vm);
    Shape t = {3, 4, 0, 1, 2};
    TEST_ASSERT(load(&t, PROJECTOR_BIN_MAGIC, need_floats(&t), &vm), "shuffle loads");
    TEST_ASSERT(vm.proj.w_down == NULL && vm.proj.bias_down == NULL, "no MLP tensors");
    TEST_ASSERT_EQ(at_of(vm.proj.w_up), 16, "w_up first");
    TEST_ASSERT_EQ(at_of(vm.proj.bias_up), 16 + 4 * 12, "bias_up after the 4 x 12 weight");
    vision_model_free(&vm);
}

static void test_bad_files(void) {
    VisionModel vm;
    Shape ok = {3, 4, 5, 1, 1};
    mix_i(vision_model_load_projector(NULL, TMP_BIN));
    mix_i(vision_model_load_projector(&vm, NULL));
    memset(&vm, 0, sizeof vm);
    mix_i(vision_model_load_projector(&vm, "/nonexistent/pz/projector.bin"));
    TEST_ASSERT(!load(&ok, 0x12345678u, need_floats(&ok), &vm), "bad magic");
    mix_loaded(0, &vm);
    /* a header only 32 bytes long */
    FILE *f = fopen(TMP_BIN, "wb");
    for (int i = 0; i < 8; i++) fputc(0, f);
    fclose(f);
    memset(&vm, 0, sizeof vm);
    TEST_ASSERT(vision_model_load_projector(&vm, TMP_BIN) != TN_OK, "file under 64 bytes");
    Shape bad[] = {
        {0, 4, 5, 1, 1}, {3, 0, 5, 1, 1}, {3, 4, -1, 1, 1}, {-2, 4, 5, 0, 1}, {3, -9, 0, 1, 2}};
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        TEST_ASSERT(!load(&bad[i], PROJECTOR_BIN_MAGIC, 400, &vm), "a bad dimension is refused");
        mix_loaded(0, &vm);
    }
}

/* Dimensions whose size math overflows must be refused (not wrapped into a small, passing
 * bound). The result is not hashed: the original read past int range here. */
static void test_hostile_sizes(void) {
    VisionModel vm;
    Shape huge[] = {{INT_MAX, INT_MAX, 0, 1, 1}, {INT_MAX, INT_MAX, INT_MAX, 1, 1},
                    {46341, 4, 0, 1, 46341},     {1 << 20, 1 << 12, 0, 0, 1 << 12},
                    {INT_MAX, 1, 0, 0, INT_MAX}, {65536, 65536, 65536, 1, 1}};
    for (size_t i = 0; i < sizeof huge / sizeof huge[0]; i++)
        TEST_ASSERT(!load(&huge[i], PROJECTOR_BIN_MAGIC, 1000, &vm), "a hostile size is refused");
}

static void test_hash(void) {
    if (getenv("VISION_PROJ_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "results match the recorded hash");
}

int main(void) {
    printf("=== vision projector load golden ===\n");
    RUN_TEST(test_shapes);
    RUN_TEST(test_layout);
    RUN_TEST(test_bad_files);
    RUN_TEST(test_hostile_sizes);
    RUN_TEST(test_hash);
    remove(TMP_BIN);
    TEST_SUMMARY();
}
