/*
 * tests/test_gguf_dense_golden.c — weights_from_gguf on the dense path over 3,000 generated
 * in-memory GGUF headers of two layers: three architectures (llama; qwen3 whose heads are wider
 * than dim / n_heads, so the per-head QK-norm and wide projections apply; bitnet-like with the
 * optional sub-norms), every embedding, norm, projection and output-head type the loader accepts
 * and some it does not, optional tensors (Q/K/V biases, QK-norms, sub-norms, output.weight)
 * present or absent, and a required tensor dropped now and then. The hash covers the result code
 * and, when it loaded, what each weight field ended up pointing at: its type and scale, whether it
 * is zero-copy from the file, and the contents of every buffer the loader built (norms, biases,
 * dequantised projections, the BF16 tables). Recorded from the loader before load_dense_layer and
 * load_dense_output were split into steps.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/gguf_reader.h"
#include "runtime/gguf_load_util.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xc29744b444a8a94cull
#define N_CASES 3000
#define N_LAYERS 2
#define DIM 32
#define HIDDEN 64
#define VOCAB 64
#define HEADS 4
#define KV_HEADS 2

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static uint64_t g_rng = 0xf1ea5eed12345678ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

typedef struct {
    GGUFHeader *hdr;
    void *bufs[64];
    int n_bufs;
} Model;

static size_t type_bytes(GGUFType t, size_t n) {
    if (t == GGUF_TYPE_F32) return n * 4;
    if (t == GGUF_TYPE_F16 || t == GGUF_TYPE_BF16) return n * 2;
    size_t q = gguf_ld_quant_bytes(t, n);
    return q ? q : n * 4;
}

static void add_tensor(Model *m, const char *name, GGUFType type, size_t n) {
    size_t bytes        = type_bytes(type, n);
    unsigned char *data = (unsigned char *)malloc(bytes + 64);
    for (size_t i = 0; i < bytes; i++) data[i] = (unsigned char)rnd(256);
    /* keep float tensors finite: small exponents */
    if (type == GGUF_TYPE_F32)
        for (size_t i = 0; i + 3 < bytes; i += 4) data[i + 3] = (unsigned char)(0x3C + rnd(4));
    m->bufs[m->n_bufs++] = data;
    GGUFTensor *t        = &m->hdr->tensors[m->hdr->n_tensors++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->n_dims     = 1;
    t->dims[0]    = n;
    t->type       = type;
    t->data       = data;
    t->size_bytes = bytes;
}

static void add_meta_u32(GGUFHeader *h, const char *key, uint32_t v) {
    GGUFMeta *e = &h->meta[h->n_meta++];
    memset(e, 0, sizeof *e);
    snprintf(e->key, sizeof e->key, "%s", key);
    e->val_type = GGUF_VAL_UINT32;
    e->val.u32  = v;
}

static GGUFType pick_type(const GGUFType *set, int n) {
    return set[rnd((unsigned)n)];
}

static const GGUFType NORM_TYPES[] = {GGUF_TYPE_F32, GGUF_TYPE_F32, GGUF_TYPE_F16, GGUF_TYPE_BF16};
static const GGUFType PROJ_TYPES[] = {GGUF_TYPE_F16,  GGUF_TYPE_F32,  GGUF_TYPE_Q8_0,
                                      GGUF_TYPE_Q5_0, GGUF_TYPE_Q5_1, GGUF_TYPE_Q4_K,
                                      GGUF_TYPE_Q6_K, GGUF_TYPE_Q4_0};
static const GGUFType EMBD_TYPES[] = {GGUF_TYPE_BF16, GGUF_TYPE_F32,  GGUF_TYPE_F16, GGUF_TYPE_Q8_0,
                                      GGUF_TYPE_Q4_K, GGUF_TYPE_Q6_K, GGUF_TYPE_Q5_0};
static const GGUFType OUT_TYPES[]  = {GGUF_TYPE_BF16, GGUF_TYPE_F32,  GGUF_TYPE_F16, GGUF_TYPE_Q8_0,
                                      GGUF_TYPE_Q4_K, GGUF_TYPE_Q6_K, GGUF_TYPE_Q5_1};
#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))

typedef struct {
    int arch; /* 0 llama, 1 qwen3 with wide heads, 2 bitnet-like */
    int head_dim, q_rows, kv_dim;
} Shape;

/* A tensor is dropped (a required one now and then) when drop == its running index. */
static int g_drop, g_idx;
static int dropped(void) {
    return g_idx++ == g_drop;
}

static void add_norm(Model *m, const char *name, size_t n) {
    if (dropped()) return;
    add_tensor(m, name, pick_type(NORM_TYPES, COUNT(NORM_TYPES)), n);
}

static void add_proj(Model *m, const char *name, size_t n) {
    if (dropped()) return;
    add_tensor(m, name, pick_type(PROJ_TYPES, COUNT(PROJ_TYPES)), n);
}

static void add_layer(Model *m, const Shape *sh, int l) {
    char nm[96];
#define NAME(fmt) (snprintf(nm, sizeof nm, "blk.%d." fmt, l), nm)
    add_norm(m, NAME("attn_norm.weight"), DIM);
    add_norm(m, NAME("ffn_norm.weight"), DIM);
    if (sh->arch == 1 || rnd(6) == 0) {
        add_norm(m, NAME("attn_q_norm.weight"), (size_t)sh->head_dim);
        add_norm(m, NAME("attn_k_norm.weight"), (size_t)sh->head_dim);
    }
    add_proj(m, NAME("attn_q.weight"), (size_t)sh->q_rows * DIM);
    add_proj(m, NAME("attn_k.weight"), (size_t)sh->kv_dim * DIM);
    add_proj(m, NAME("attn_v.weight"), (size_t)sh->kv_dim * DIM);
    add_proj(m, NAME("attn_output.weight"), (size_t)DIM * sh->q_rows);
    add_proj(m, NAME("ffn_gate.weight"), (size_t)HIDDEN * DIM);
    add_proj(m, NAME("ffn_down.weight"), (size_t)DIM * HIDDEN);
    add_proj(m, NAME("ffn_up.weight"), (size_t)HIDDEN * DIM);
    if (rnd(4) == 0) {
        add_norm(m, NAME("attn_q.bias"), (size_t)sh->q_rows);
        add_norm(m, NAME("attn_k.bias"), (size_t)sh->kv_dim);
        add_norm(m, NAME("attn_v.bias"), (size_t)sh->kv_dim);
    }
    if (sh->arch == 2 || rnd(8) == 0) {
        add_norm(m, NAME("attn_sub_norm.weight"), DIM);
        add_norm(m, NAME("ffn_sub_norm.weight"), HIDDEN);
    }
#undef NAME
}

static void build_model(Model *m, Shape *sh, Config *cfg) {
    memset(m->hdr, 0, 4096);
    m->hdr->n_tensors = 0;
    m->hdr->n_meta    = 0;
    m->n_bufs         = 0;
    sh->arch          = (int)rnd(3);
    snprintf(m->hdr->arch, sizeof m->hdr->arch, "%s", sh->arch == 1 ? "qwen3" : "llama");
    sh->head_dim = DIM / HEADS;
    if (sh->arch == 1) {
        sh->head_dim = 16; /* wider than dim / n_heads */
        add_meta_u32(m->hdr, "qwen3.attention.key_length", 16);
        add_meta_u32(m->hdr, "qwen3.embedding_length", DIM);
        add_meta_u32(m->hdr, "qwen3.attention.head_count", HEADS);
    }
    sh->q_rows = sh->arch == 1 ? HEADS * sh->head_dim : DIM;
    sh->kv_dim = (sh->arch == 1 ? sh->head_dim : DIM / HEADS) * KV_HEADS;
    memset(cfg, 0, sizeof *cfg);
    cfg->dim        = DIM;
    cfg->hidden_dim = HIDDEN;
    cfg->n_layers   = N_LAYERS;
    cfg->n_heads    = HEADS;
    cfg->n_kv_heads = KV_HEADS;
    cfg->vocab_size = VOCAB;
    cfg->seq_len    = 64;

    g_idx  = 0;
    g_drop = rnd(8) == 0 ? (int)rnd(40) : -1;
    if (!dropped())
        add_tensor(m, "token_embd.weight", pick_type(EMBD_TYPES, COUNT(EMBD_TYPES)),
                   (size_t)VOCAB * DIM);
    for (int l = 0; l < N_LAYERS; l++) add_layer(m, sh, l);
    add_norm(m, "output_norm.weight", DIM);
    if (rnd(3) != 0)
        add_tensor(m, "output.weight", pick_type(OUT_TYPES, COUNT(OUT_TYPES)), (size_t)VOCAB * DIM);
}

/* The tensor of the file whose data is `p`, or NULL when the loader built that buffer itself. */
static const GGUFTensor *source_of(const Model *m, const void *p) {
    for (uint64_t i = 0; i < m->hdr->n_tensors; i++)
        if (m->hdr->tensors[i].data == p) return &m->hdr->tensors[i];
    return NULL;
}

/* A pointer's identity (null / zero-copy from the file / built by the loader) and its contents:
 * the whole source tensor for zero-copy, `bytes` for a buffer the loader built. */
static int g_floats; /* 0 bytes, 1 f32 table, 2 bf16 table: NaNs hashed without their payload */

/* Random block scales decode to NaN now and then, and the payload a NaN carries depends on the
 * compiler and optimisation level, so NaNs are hashed as one canonical value. */
static void mix_floats(const void *p, size_t bytes, int bf16) {
    const unsigned char *b = (const unsigned char *)p;
    size_t step            = bf16 ? 2 : 4;
    for (size_t i = 0; i + step <= bytes; i += step) {
        uint32_t u = 0;
        memcpy(&u, b + i, step);
        uint32_t exp_mask = bf16 ? 0x7f80u : 0x7f800000u;
        uint32_t man_mask = bf16 ? 0x007fu : 0x007fffffu;
        if ((u & exp_mask) == exp_mask && (u & man_mask)) u = exp_mask | (man_mask + 1) >> 1;
        mix(&u, sizeof u);
    }
}

static void hash_buffer(const Model *m, const void *p, size_t bytes) {
    const GGUFTensor *src = p ? source_of(m, p) : NULL;
    int kind              = p == NULL ? 0 : (src ? 1 : 2);
    mix(&kind, sizeof kind);
    if (kind == 1) mix(p, src->size_bytes);
    if (kind == 2 && g_floats) mix_floats(p, bytes, g_floats == 2);
    if (kind == 2 && !g_floats) mix(p, bytes);
}

static void hash_float_buffer(const Model *m, const void *p, size_t bytes) {
    g_floats = 1;
    hash_buffer(m, p, bytes);
    g_floats = 0;
}

static void hash_bf16_buffer(const Model *m, const void *p, size_t bytes) {
    g_floats = 2;
    hash_buffer(m, p, bytes);
    g_floats = 0;
}

static void hash_projection(const Model *m, tn_i8 *const *field, const int *type,
                            const float *scale, int l, size_t n_elems) {
    mix(&type[l], sizeof type[l]);
    mix(&scale[l], sizeof scale[l]);
    size_t bytes = type[l] == WEIGHT_TYPE_F16   ? n_elems * 2
                   : type[l] == WEIGHT_TYPE_F32 ? n_elems * 4
                                                : gguf_ld_quant_bytes(GGUF_TYPE_Q8_0, n_elems);
    if (type[l] == WEIGHT_TYPE_F32)
        hash_float_buffer(m, field[l], bytes);
    else
        hash_buffer(m, field[l], bytes);
}

static void hash_layer(const Model *m, const TransformerWeights *w, const Shape *sh, int l) {
    hash_float_buffer(m, w->attn.norm[l], DIM * 4);
    hash_float_buffer(m, w->ffn.norm[l], DIM * 4);
    float **qn = sh->arch == 1 ? w->qwen3moe.attn_q_norm : w->q35.attn_q_norm;
    float **kn = sh->arch == 1 ? w->qwen3moe.attn_k_norm : w->q35.attn_k_norm;
    if (qn) hash_float_buffer(m, qn[l], (size_t)sh->head_dim * 4);
    if (kn) hash_float_buffer(m, kn[l], (size_t)sh->head_dim * 4);
    hash_projection(m, w->attn.wq, w->attn.wq_type, w->attn.sq, l, (size_t)sh->q_rows * DIM);
    hash_projection(m, w->attn.wk, w->attn.wk_type, w->attn.sk, l, (size_t)sh->kv_dim * DIM);
    hash_projection(m, w->attn.wv, w->attn.wv_type, w->attn.sv, l, (size_t)sh->kv_dim * DIM);
    hash_projection(m, w->attn.wo, w->attn.wo_type, w->attn.so, l, (size_t)DIM * sh->q_rows);
    hash_projection(m, w->ffn.w1, w->ffn.w1_type, w->ffn.s1, l, (size_t)HIDDEN * DIM);
    hash_projection(m, w->ffn.w2, w->ffn.w2_type, w->ffn.s2, l, (size_t)DIM * HIDDEN);
    hash_projection(m, w->ffn.w3, w->ffn.w3_type, w->ffn.s3, l, (size_t)HIDDEN * DIM);
    hash_float_buffer(m, w->attn.bq[l], (size_t)sh->q_rows * 4);
    hash_float_buffer(m, w->attn.bk[l], (size_t)sh->kv_dim * 4);
    hash_float_buffer(m, w->attn.bv[l], (size_t)sh->kv_dim * 4);
    hash_float_buffer(m, w->attn.sub_norm[l], DIM * 4);
    hash_float_buffer(m, w->ffn.sub_norm[l], HIDDEN * 4);
}

static int g_ok;

static void one_case(Model *m) {
    Shape sh;
    Config cfg;
    build_model(m, &sh, &cfg);
    TransformerWeights *w  = (TransformerWeights *)calloc(1, sizeof *w);
    int rc                 = (int)weights_alloc_pointers(w, &cfg);
    GGUFWeightStore *store = NULL;
    if (rc == 0) rc = (int)weights_from_gguf(w, &cfg, m->hdr, &store);
    mix(&rc, sizeof rc);
    if (rc == 0) {
        g_ok++;
        for (int l = 0; l < N_LAYERS; l++) hash_layer(m, w, &sh, l);
        hash_float_buffer(m, w->rms_final_weight, DIM * 4);
        hash_bf16_buffer(m, w->token_embedding_table, (size_t)VOCAB * DIM * 2);
        hash_float_buffer(m, w->embd_f32, (size_t)VOCAB * DIM * 4);
        hash_bf16_buffer(m, w->cls.w, (size_t)VOCAB * DIM * 2);
        int flags[3] = {w->layers_are_ternary, w->cls.is_ternary, w->cls.raw != NULL};
        mix(flags, sizeof flags);
    }
    weights_free_pointers(w);
    weights_free_gguf(store);
    free(w);
    for (int i = 0; i < m->n_bufs; i++) free(m->bufs[i]);
}

static void test_dense_golden(void) {
    Model m;
    m.hdr = (GGUFHeader *)calloc(1, sizeof *m.hdr);
    for (int t = 0; t < N_CASES; t++) {
        one_case(&m);
        if (getenv("GGUF_DENSE_GOLDEN_TRACE"))
            printf("case %d %016llx\n", t, (unsigned long long)g_hash);
    }
    free(m.hdr);
    if (getenv("GGUF_DENSE_GOLDEN_PRINT"))
        printf("hash 0x%016llxull (%d of %d loaded)\n", (unsigned long long)g_hash, g_ok, N_CASES);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "dense weights match the recorded hash");
}

int main(void) {
    if (!getenv("GGUF_DENSE_GOLDEN_VERBOSE")) freopen("/dev/null", "w", stderr);
    printf("=== dense GGUF loader golden ===\n");
    RUN_TEST(test_dense_golden);
    TEST_SUMMARY();
}
