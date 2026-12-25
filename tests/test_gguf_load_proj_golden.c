/*
 * tests/test_gguf_load_proj_golden.c -- the projection and BF16 embedding / output loaders of
 * src/runtime/gguf_load_util.c and gguf_load_proj.c, over a tensor of every GGUF type 0..40 (and
 * an unknown one) with random contents:
 *   gguf_ld_dense_projection  six geometries (so the Q4_K x8 repack, plain zero-copy Q4_K, Q6_K
 *                             and the dequantising fallback each get hit), I2_S too small and
 *                             large enough, and a missing tensor;
 *   gguf_ld_proj_typed        the same types and geometries (F16, F32, Q4_K, Q6_K, Q5_0, Q5_1,
 *                             Q8_0 zero-copy, everything else dequantised);
 *   gguf_ld_bf16_embedding_and_output
 *                             an embedding of every type with an output.weight that is absent,
 *                             F32, F16, BF16, Q4_K, Q6_K (kept raw when dim % 256 == 0), Q8_0,
 *                             Q5_0 or unknown, at two widths, and a missing embedding.
 * The hash covers the result code, the type tag, the scale, whether each field points into the
 * file data or into a buffer the loader built, and the contents of the built buffers (NaNs are
 * canonicalised: their payload is compiler dependent). Recorded from the functions before the
 * if-chains in them became a type-to-layout table; the store is freed so leaks fail under ASan.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/gguf_i2s.h"
#include "core/gguf_reader.h"
#include "core/unpack.h"
#include "math/matmul_q4k_x8.h"
#include "runtime/gguf_load_util.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x112f81be4e49d5beull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_int(int v) {
    mix(&v, sizeof v);
}

/* Floats (32 bit) or bf16 (16 bit) with every NaN hashed as one value. */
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

static uint64_t g_rng = 0x6a09e667f3bcc909ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static size_t tensor_bytes(int type, size_t n) {
    GGUFType t = (GGUFType)type;
    if (t == GGUF_TYPE_F32) return n * 4;
    if (t == GGUF_TYPE_F16 || t == GGUF_TYPE_BF16) return n * 2;
    if (t == GGUF_TYPE_I2_S) return tn_i2s_tensor_bytes(n);
    size_t q = gguf_ld_quant_bytes(t, n);
    return q ? q : n * 4; /* unsupported types: never read, any size */
}

static unsigned char *add_tensor(GGUFHeader *hdr, const char *name, int type, size_t n, int d0,
                                 int d1, size_t size_override) {
    size_t bytes        = tensor_bytes(type, n);
    unsigned char *data = (unsigned char *)malloc(bytes + 8192);
    for (size_t i = 0; i < bytes + 8192; i++) data[i] = (unsigned char)rnd(256);
    GGUFTensor *t = &hdr->tensors[hdr->n_tensors++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->n_dims     = 2;
    t->dims[0]    = d0;
    t->dims[1]    = d1;
    t->type       = (GGUFType)type;
    t->data       = data;
    t->size_bytes = size_override ? size_override : bytes;
    return data;
}

/* Hashes what one loaded projection field points at. */
static void mix_field(const void *field, const unsigned char *data, int type, int d_rows,
                      int n_inner) {
    size_t n = (size_t)d_rows * (size_t)n_inner;
    mix_int(field == (const void *)data);
    if (!field || field == (const void *)data) return;
    if (type == WEIGHT_TYPE_F32)
        mix_floats(field, n, 0);
    else if (type == WEIGHT_TYPE_TERNARY)
        mix(field, (size_t)d_rows * packed_bytes(n_inner));
    else if (type == WEIGHT_TYPE_Q4K_X8)
        mix(field, (size_t)(d_rows / 8) * (size_t)(n_inner / 256) * sizeof(TnQ4KX8Block));
}

typedef struct {
    int d_rows, n_inner;
} Geo;

static const Geo GEOS[] = {{8, 256}, {16, 512}, {8, 128}, {4, 256}, {8, 32},
                           {16, 64}, {32, 128}, {4, 32},  {8, 16},  {2, 96}};

static void run_dense_projection(int type, const Geo *g, int present, size_t size_override) {
    GGUFHeader *hdr        = (GGUFHeader *)calloc(1, sizeof *hdr);
    size_t n               = (size_t)g->d_rows * (size_t)g->n_inner;
    unsigned char *data    = add_tensor(hdr, present ? "blk.1.attn_q.weight" : "blk.1.other.weight",
                                        type, n, g->n_inner, g->d_rows, size_override);
    GGUFWeightStore *store = gguf_ld_store_alloc();
    tn_i8 *field[3]        = {NULL, NULL, NULL};
    int type_out[3]        = {-7, -7, -7};
    float scale_out[3]     = {0.0f, 0.0f, 0.0f};
    int rc = (int)gguf_ld_dense_projection(hdr, store, 1, "attn_q.weight", g->d_rows, g->n_inner,
                                           field, type_out, scale_out);
    mix_int(rc);
    mix_int(type_out[0]);
    mix_int(type_out[1]);
    mix_int(type_out[2]);
    mix_floats(scale_out, 3, 0);
    mix_field(field[1], data, type_out[1], g->d_rows, g->n_inner);
    mix_int(field[0] != NULL || field[2] != NULL);
    weights_free_gguf(store);
    free(data);
    free(hdr);
}

static void run_proj_typed(int type, const Geo *g, int present) {
    GGUFHeader *hdr        = (GGUFHeader *)calloc(1, sizeof *hdr);
    size_t n               = (size_t)g->d_rows * (size_t)g->n_inner;
    unsigned char *data    = add_tensor(hdr, present ? "ssm_in.weight" : "nothing.weight", type, n,
                                        g->n_inner, g->d_rows, 0);
    GGUFWeightStore *store = gguf_ld_store_alloc();
    tn_i8 *out             = NULL;
    int type_out           = -7;
    int rc = (int)gguf_ld_proj_typed(hdr, store, "ssm_in.weight", g->d_rows, g->n_inner, &out,
                                     &type_out);
    mix_int(rc);
    mix_int(type_out);
    mix_field(out, data, type_out, g->d_rows, g->n_inner);
    weights_free_gguf(store);
    free(data);
    free(hdr);
}

static void test_dense_projection(void) {
    for (int type = 0; type <= 40; type++)
        for (size_t gi = 0; gi < sizeof(GEOS) / sizeof(GEOS[0]); gi++)
            run_dense_projection(type, &GEOS[gi], 1, 0);
    run_dense_projection(99, &GEOS[0], 1, 0);
    for (size_t gi = 0; gi < sizeof(GEOS) / sizeof(GEOS[0]); gi++) {
        run_dense_projection(0, &GEOS[gi], 0, 0);
        run_dense_projection(GGUF_TYPE_I2_S, &GEOS[gi], 1, 8); /* too small */
    }
    TEST_ASSERT(1, "dense projections loaded");
}

static void test_proj_typed(void) {
    for (int type = 0; type <= 40; type++)
        for (size_t gi = 0; gi < sizeof(GEOS) / sizeof(GEOS[0]); gi++)
            run_proj_typed(type, &GEOS[gi], 1);
    run_proj_typed(99, &GEOS[0], 1);
    run_proj_typed(0, &GEOS[0], 0);
    TEST_ASSERT(1, "typed projections loaded");
}

static void run_embedding_output(int emb_type, int out_type, int dim, int vocab) {
    GGUFHeader *hdr  = (GGUFHeader *)calloc(1, sizeof *hdr);
    size_t n         = (size_t)dim * (size_t)vocab;
    unsigned char *e = NULL, *o = NULL;
    if (emb_type >= 0) e = add_tensor(hdr, "token_embd.weight", emb_type, n, dim, vocab, 0);
    if (out_type >= 0) o = add_tensor(hdr, "output.weight", out_type, n, dim, vocab, 0);
    Config cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.dim                = dim;
    cfg.vocab_size         = vocab;
    TransformerWeights *w  = (TransformerWeights *)calloc(1, sizeof *w);
    GGUFWeightStore *store = gguf_ld_store_alloc();
    int rc                 = (int)gguf_ld_bf16_embedding_and_output(w, &cfg, hdr, store);
    mix_int(rc);
    mix_int(w->token_embedding_table != NULL);
    if (w->token_embedding_table) mix_floats(w->token_embedding_table, n, 1);
    mix_int(w->cls.w == NULL);
    mix_int(w->cls.w != NULL && w->cls.w == w->token_embedding_table);
    if (w->cls.w && w->cls.w != w->token_embedding_table) mix_floats(w->cls.w, n, 1);
    mix_int(w->cls.raw != NULL && w->cls.raw == (const void *)o);
    mix_int(w->cls.raw_type);
    weights_free_gguf(store);
    free(w);
    free(e);
    free(o);
    free(hdr);
}

static void test_embedding_output(void) {
    static const int OUT_TYPES[] = {-1,
                                    GGUF_TYPE_F32,
                                    GGUF_TYPE_F16,
                                    GGUF_TYPE_BF16,
                                    GGUF_TYPE_Q4_K,
                                    GGUF_TYPE_Q6_K,
                                    GGUF_TYPE_Q8_0,
                                    GGUF_TYPE_Q5_0,
                                    99};
    static const int WIDTHS[]    = {32, 256};
    for (int w = 0; w < 2; w++)
        for (int et = 0; et <= 30; et++)
            for (int ot = 0; ot < 9; ot++) run_embedding_output(et, OUT_TYPES[ot], WIDTHS[w], 8);
    run_embedding_output(-1, GGUF_TYPE_F32, 32, 8); /* no token_embd.weight */
    run_embedding_output(99, -1, 32, 8);
    TEST_ASSERT(1, "embedding and output loaded");
}

static void test_hash(void) {
    if (getenv("GGUF_PROJ_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "loader results match the recorded hash");
}

int main(void) {
    if (!getenv("GGUF_PROJ_GOLDEN_VERBOSE")) freopen("/dev/null", "w", stderr);
    printf("=== gguf projection loaders golden ===\n");
    RUN_TEST(test_dense_projection);
    RUN_TEST(test_proj_typed);
    RUN_TEST(test_embedding_output);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
