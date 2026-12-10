/*
 * tests/test_gguf_load_embedding_golden.c — gguf_ld_dense_embedding for a token_embd.weight tensor
 * of every GGUF type from 0 to 40 (and an unknown one), with random contents, plus a header with no
 * such tensor: BF16 (zero-copy), F32 and F16 (converted to BF16 by truncation), the seven
 * block-quantised types (dequantised to the float table, with a BF16 copy for the classifier) and
 * every unsupported type (an error). The hash covers the result code, the BF16 table, the float
 * table when there is one and which of the two is set; the store is freed, so leaks fail under
 * ASan.
 * Recorded from the loader as it was when it still lived in gguf_loader.c.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/gguf_reader.h"
#include "runtime/gguf_load_util.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x181838737c5f8abbull
#define VOCAB 64
#define DIM 32

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

/* Random block scales decode to NaN now and then, and a NaN's payload depends on the compiler and
 * optimisation level, so NaNs are hashed as one canonical value (bf16 when `bf16`, else f32). */
static void mix_floats(const void *p, size_t count, int bf16) {
    const unsigned char *b = (const unsigned char *)p;
    size_t step            = bf16 ? 2 : 4;
    uint32_t exp_mask      = bf16 ? 0x7f80u : 0x7f800000u;
    uint32_t man_mask      = bf16 ? 0x007fu : 0x007fffffu;
    for (size_t i = 0; i < count; i++) {
        uint32_t u = 0;
        memcpy(&u, b + i * step, step);
        if ((u & exp_mask) == exp_mask && (u & man_mask)) u = exp_mask | ((man_mask + 1) >> 1);
        mix(&u, sizeof u);
    }
}

static uint64_t g_rng = 0x1b873593cc9e2d51ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static size_t tensor_bytes(GGUFType t, size_t n) {
    if (t == GGUF_TYPE_F32) return n * 4;
    if (t == GGUF_TYPE_F16 || t == GGUF_TYPE_BF16) return n * 2;
    size_t q = gguf_ld_quant_bytes(t, n);
    return q ? q : n * 4; /* unsupported types: never read, any size */
}

static void run_type(GGUFHeader *hdr, int type, int with_tensor) {
    const size_t n = (size_t)VOCAB * DIM;
    memset(hdr, 0, 4096);
    hdr->n_tensors      = 0;
    unsigned char *data = NULL;
    if (with_tensor) {
        size_t bytes = tensor_bytes((GGUFType)type, n);
        data         = (unsigned char *)malloc(bytes + 8192);
        for (size_t i = 0; i < bytes; i++) data[i] = (unsigned char)rnd(256);
        GGUFTensor *t = &hdr->tensors[hdr->n_tensors++];
        memset(t, 0, sizeof *t);
        snprintf(t->name, sizeof t->name, "token_embd.weight");
        t->n_dims     = 2;
        t->dims[0]    = DIM;
        t->dims[1]    = VOCAB;
        t->type       = (GGUFType)type;
        t->data       = data;
        t->size_bytes = bytes;
    }
    Config cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.dim                = DIM;
    cfg.vocab_size         = VOCAB;
    TransformerWeights *w  = (TransformerWeights *)calloc(1, sizeof *w);
    GGUFWeightStore *store = gguf_ld_store_alloc();
    int rc                 = (int)gguf_ld_dense_embedding(w, &cfg, hdr, store);
    mix(&rc, sizeof rc);
    int has_bf16 = w->token_embedding_table != NULL, has_f32 = w->embd_f32 != NULL;
    mix(&has_bf16, sizeof has_bf16);
    mix(&has_f32, sizeof has_f32);
    if (has_bf16) mix_floats(w->token_embedding_table, n, 1);
    if (has_f32) mix_floats(w->embd_f32, n, 0);
    weights_free_gguf(store);
    free(w);
    free(data);
}

static void test_embedding_golden(void) {
    GGUFHeader *hdr = (GGUFHeader *)calloc(1, sizeof *hdr);
    for (int type = 0; type <= 40; type++) run_type(hdr, type, 1);
    run_type(hdr, 99, 1);
    run_type(hdr, 0, 0); /* no token_embd.weight */
    /* each supported type again with different contents */
    for (int rep = 0; rep < 3; rep++)
        for (int type = 0; type <= 30; type++) run_type(hdr, type, 1);
    free(hdr);
    if (getenv("GGUF_EMBD_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "embedding tables match the recorded hash");
}

int main(void) {
    if (!getenv("GGUF_EMBD_GOLDEN_VERBOSE")) freopen("/dev/null", "w", stderr);
    printf("=== dense embedding loader golden ===\n");
    RUN_TEST(test_embedding_golden);
    TEST_SUMMARY();
}
