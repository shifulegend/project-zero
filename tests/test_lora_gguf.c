/*
 * tests/test_lora_gguf.c — standard GGUF LoRA adapters (issue #132) against the .lora.bin path.
 *
 * The same adapter values are written as a .lora.bin (the existing, trusted path) and as GGUF
 * adapters (F16, F32 and BF16 tensors; also converted by tools/lora_bin_to_gguf.py). Every
 * loaded module must be bit-identical, and transformer_forward() over several tokens on a tiny
 * 2-layer GQA model must give bit-identical logits through both paths, all seven targets active
 * (and different from the adapter-free baseline, so the check is not vacuous). Then the refusals:
 * a non-adapter GGUF, a missing alpha, a lone A, a wrong shape, an embedding tensor, a layer past
 * the model, an unsupported dtype, a truncated file. Values are multiples of 1/16, exact in F16,
 * BF16 and F32.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "core/config.h"
#include "core/gguf_reader.h"
#include "core/lora.h"
#include "core/weights.h"
#include "math/simd_dispatch.h"
#include "runtime/lora_gguf.h"
#include "runtime/run_state.h"
#include "test_harness.h"
#include "transformer/forward.h"

#define NL 2
#define RANK 3
#define ALPHA 6.0f
#define MAX_T 64

static const char *k_stem[LORA_TARGET_COUNT] = {"attn_q",   "attn_k", "attn_v",  "attn_output",
                                                "ffn_gate", "ffn_up", "ffn_down"};

static Config tiny_cfg(void) {
    Config c;
    memset(&c, 0, sizeof(c));
    c.dim             = 16;
    c.hidden_dim      = 32;
    c.n_layers        = NL;
    c.n_heads         = 2;
    c.n_kv_heads      = 1; /* GQA: kv_dim 8 */
    c.vocab_size      = 8;
    c.seq_len         = 16;
    c.rms_norm_eps    = 1e-5f;
    c.rope_freq_scale = 1.0f;
    return c;
}

/* (n, d) of target t: A's row width and B's row count. */
static void dims_of(const Config *c, int t, int *n, int *d) {
    int kv          = config_kv_dim(c);
    const int nn[7] = {c->dim, c->dim, c->dim, c->dim, c->dim, c->dim, c->hidden_dim};
    const int dd[7] = {c->dim, kv, kv, c->dim, c->hidden_dim, c->hidden_dim, c->dim};
    *n              = nn[t];
    *d              = dd[t];
}

static uint32_t g_rng = 12345u;
static float next_val(void) { /* k/16 for k in [-8, 8] */
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)((int)((g_rng >> 16) % 17) - 8) / 16.0f;
}

/* ---- adapter values: A then B per (target, layer), in .lora.bin order ---- */
typedef struct {
    float *v[LORA_TARGET_COUNT][NL][2];
} Values;

static void values_make(Values *x, const Config *c) {
    for (int t = 0; t < LORA_TARGET_COUNT; t++) {
        int n, d;
        dims_of(c, t, &n, &d);
        for (int l = 0; l < NL; l++) {
            x->v[t][l][0] = (float *)malloc((size_t)RANK * n * sizeof(float));
            x->v[t][l][1] = (float *)malloc((size_t)d * RANK * sizeof(float));
            for (int i = 0; i < RANK * n; i++) x->v[t][l][0][i] = next_val();
            for (int i = 0; i < d * RANK; i++) x->v[t][l][1][i] = next_val();
        }
    }
}

static void values_free(Values *x) {
    for (int t = 0; t < LORA_TARGET_COUNT; t++)
        for (int l = 0; l < NL; l++) {
            free(x->v[t][l][0]);
            free(x->v[t][l][1]);
        }
}

/* ---- encoders: exact for k/16 values ---- */
static uint16_t enc_f16(float f) {
    if (f == 0.0f) return 0;
    uint32_t b;
    memcpy(&b, &f, 4);
    uint32_t e = ((b >> 23) & 0xff) - 127 + 15;
    return (uint16_t)(((b >> 16) & 0x8000u) | (e << 10) | ((b >> 13) & 0x3ffu));
}
static uint16_t enc_bf16(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return (uint16_t)(b >> 16);
}

/* Bytes of n values in GGUF type ty (0 F32, 1 F16, 30 BF16); caller frees. */
static uint8_t *encode(const float *v, size_t n, int ty, size_t *bytes) {
    size_t w   = ty == 0 ? 4 : 2;
    uint8_t *o = (uint8_t *)malloc(n * w);
    for (size_t i = 0; i < n; i++) {
        if (ty == 0)
            memcpy(o + i * 4, &v[i], 4);
        else {
            uint16_t h = ty == 1 ? enc_f16(v[i]) : enc_bf16(v[i]);
            memcpy(o + i * 2, &h, 2);
        }
    }
    *bytes = n * w;
    return o;
}

/* ---- .lora.bin writer ---- */
static void write_lora_bin(const char *path, const Config *c, const Values *x) {
    FILE *f          = fopen(path, "wb");
    uint32_t hdr[16] = {0};
    float alpha      = ALPHA;
    hdr[0]           = LORA_BIN_MAGIC;
    hdr[1]           = 1;
    hdr[2]           = NL;
    hdr[3]           = RANK;
    memcpy(&hdr[4], &alpha, 4);
    hdr[5] = (uint32_t)c->dim;
    hdr[6] = (uint32_t)c->hidden_dim;
    hdr[7] = 0x7f;
    hdr[8] = (uint32_t)config_kv_dim(c);
    hdr[9] = (uint32_t)c->dim;
    fwrite(hdr, 4, 16, f);
    for (int t = 0; t < LORA_TARGET_COUNT; t++) {
        int n, d;
        dims_of(c, t, &n, &d);
        for (int l = 0; l < NL; l++)
            for (int ab = 0; ab < 2; ab++) {
                size_t cnt = ab ? (size_t)d * RANK : (size_t)RANK * n, by;
                uint8_t *e = encode(x->v[t][l][ab], cnt, 1, &by);
                fwrite(e, 1, by, f);
                free(e);
            }
    }
    fclose(f);
}

/* ---- GGUF writer ---- */
typedef struct {
    char name[96];
    uint64_t d0, d1;
    uint32_t type;
    uint8_t *data;
    size_t bytes;
} TSpec;

typedef struct {
    const char *gtype; /* general.type; NULL omits it */
    int has_alpha;
    TSpec t[MAX_T];
    int n;
} GSpec;

static void put(FILE *f, const void *p, size_t n) {
    fwrite(p, 1, n, f);
}
static void put_str(FILE *f, const char *s) {
    uint64_t n = strlen(s);
    put(f, &n, 8);
    put(f, s, n);
}
static void put_kv_str(FILE *f, const char *k, const char *v) {
    uint32_t ty = 8;
    put_str(f, k);
    put(f, &ty, 4);
    put_str(f, v);
}

static void write_gguf(const char *path, const GSpec *g) {
    FILE *f      = fopen(path, "wb");
    uint32_t ver = 3;
    uint64_t nt = (uint64_t)g->n, nkv = 2 + (g->gtype ? 1 : 0) + (g->has_alpha ? 1 : 0);
    float alpha = ALPHA;
    put(f, "GGUF", 4);
    put(f, &ver, 4);
    put(f, &nt, 8);
    put(f, &nkv, 8);
    if (g->gtype) put_kv_str(f, "general.type", g->gtype);
    put_kv_str(f, "adapter.type", "lora");
    put_kv_str(f, "general.architecture", "llama");
    if (g->has_alpha) {
        uint32_t ty = 6;
        put_str(f, "adapter.lora.alpha");
        put(f, &ty, 4);
        put(f, &alpha, 4);
    }
    uint64_t off = 0;
    for (int i = 0; i < g->n; i++) {
        uint32_t nd = 2;
        put_str(f, g->t[i].name);
        put(f, &nd, 4);
        put(f, &g->t[i].d0, 8);
        put(f, &g->t[i].d1, 8);
        put(f, &g->t[i].type, 4);
        put(f, &off, 8);
        off += (g->t[i].bytes + 31) / 32 * 32;
    }
    long here     = ftell(f);
    uint8_t z[32] = {0};
    put(f, z, (size_t)((32 - here % 32) % 32));
    for (int i = 0; i < g->n; i++) {
        put(f, g->t[i].data, g->t[i].bytes);
        put(f, z, (32 - g->t[i].bytes % 32) % 32);
    }
    fclose(f);
}

static void spec_add(GSpec *g, const char *name, uint64_t d0, uint64_t d1, int ty, const float *v) {
    TSpec *t = &g->t[g->n++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->d0   = d0;
    t->d1   = d1;
    t->type = (uint32_t)ty;
    t->data = encode(v, (size_t)(d0 * d1), ty, &t->bytes);
}

static void spec_free(GSpec *g) {
    for (int i = 0; i < g->n; i++) free(g->t[i].data);
    g->n = 0;
}

/* A full adapter (all 7 targets, every layer) in dtype ty. */
static void spec_full(GSpec *g, const Config *c, const Values *x, int ty) {
    memset(g, 0, sizeof(*g));
    g->gtype     = "adapter";
    g->has_alpha = 1;
    for (int t = 0; t < LORA_TARGET_COUNT; t++) {
        int n, d;
        dims_of(c, t, &n, &d);
        for (int l = 0; l < NL; l++) {
            char na[96], nb[96];
            snprintf(na, sizeof(na), "blk.%d.%s.weight.lora_a", l, k_stem[t]);
            snprintf(nb, sizeof(nb), "blk.%d.%s.weight.lora_b", l, k_stem[t]);
            spec_add(g, na, (uint64_t)n, RANK, ty, x->v[t][l][0]);
            spec_add(g, nb, RANK, (uint64_t)d, ty, x->v[t][l][1]);
        }
    }
}

/* ---- comparing loaded adapters ---- */
static int mod_same(const LoRAModule *a, const LoRAModule *b, int n, int d) {
    if (a->rank != b->rank || memcmp(&a->scale, &b->scale, 4)) return 0;
    if (!a->rank) return 1;
    return !memcmp(a->A, b->A, (size_t)a->rank * n * 4) &&
           !memcmp(a->B, b->B, (size_t)d * a->rank * 4);
}

static int lora_same(const Config *c, const LoRAWeights *a, const LoRAWeights *b) {
    const LoRAModule *am[7] = {a->q, a->k, a->v, a->o, a->gate, a->up, a->down};
    const LoRAModule *bm[7] = {b->q, b->k, b->v, b->o, b->gate, b->up, b->down};
    if (a->n_layers != b->n_layers || a->rank != b->rank || a->alpha != b->alpha) return 0;
    for (int t = 0; t < 7; t++) {
        int n, d;
        dims_of(c, t, &n, &d);
        if (!am[t] != !bm[t]) return 0;
        for (int l = 0; am[t] && l < NL; l++)
            if (!mod_same(&am[t][l], &bm[t][l], n, d)) return 0;
    }
    return 1;
}

/* ---- tiny model ---- */
static float *filled(size_t n, int seed) {
    float *p = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = (float)((int)((i * 7 + (size_t)seed * 13) % 3) - 1);
    return p;
}

static tn_u16 *filled_bf16(size_t n, int seed) {
    float *f  = filled(n, seed);
    tn_u16 *o = (tn_u16 *)malloc(n * sizeof(tn_u16));
    for (size_t i = 0; i < n; i++) o[i] = enc_bf16(f[i]);
    free(f);
    return o;
}

static void model_alloc(TransformerWeights *w, const Config *c) {
    int dim = c->dim, hid = c->hidden_dim, kv = config_kv_dim(c);
    memset(w, 0, sizeof(*w));
    weights_alloc_pointers(w, c);
    w->token_embedding_table = filled_bf16((size_t)c->vocab_size * dim, 42);
    for (int l = 0; l < NL; l++) {
        w->attn.wq[l] = (tn_i8 *)filled((size_t)dim * dim, l * 100 + 1);
        w->attn.wk[l] = (tn_i8 *)filled((size_t)dim * kv, l * 100 + 2);
        w->attn.wv[l] = (tn_i8 *)filled((size_t)dim * kv, l * 100 + 3);
        w->attn.wo[l] = (tn_i8 *)filled((size_t)dim * dim, l * 100 + 4);
        w->ffn.w1[l]  = (tn_i8 *)filled((size_t)dim * hid, l * 100 + 5);
        w->ffn.w2[l]  = (tn_i8 *)filled((size_t)hid * dim, l * 100 + 6);
        w->ffn.w3[l]  = (tn_i8 *)filled((size_t)dim * hid, l * 100 + 7);
        w->attn.sq[l] = w->attn.sk[l] = w->attn.sv[l] = w->attn.so[l] = 1.0f;
        w->ffn.s1[l] = w->ffn.s2[l] = w->ffn.s3[l] = 1.0f;
        w->attn.norm[l]                            = (float *)malloc((size_t)dim * sizeof(float));
        w->ffn.norm[l]                             = (float *)malloc((size_t)dim * sizeof(float));
        for (int i = 0; i < dim; i++) w->attn.norm[l][i] = w->ffn.norm[l][i] = 1.0f;
    }
    w->rms_final_weight = (float *)malloc((size_t)dim * sizeof(float));
    for (int i = 0; i < dim; i++) w->rms_final_weight[i] = 1.0f;
    w->cls.w = filled_bf16((size_t)dim * c->vocab_size, 99);
}

static void model_free(TransformerWeights *w, const Config *c) {
    (void)c;
    free(w->token_embedding_table);
    for (int l = 0; l < NL; l++) {
        free(w->attn.wq[l]);
        free(w->attn.wk[l]);
        free(w->attn.wv[l]);
        free(w->attn.wo[l]);
        free(w->ffn.w1[l]);
        free(w->ffn.w2[l]);
        free(w->ffn.w3[l]);
        free(w->attn.norm[l]);
        free(w->ffn.norm[l]);
    }
    free(w->rms_final_weight);
    free(w->cls.w);
    weights_free_pointers(w);
}

/* Logits of 4 tokens at positions 0..3, concatenated into out[4 * vocab]. */
static void run_tokens(const Config *c, TransformerWeights *w, LoRAWeights *lora, float *out) {
    static const int toks[4] = {1, 3, 5, 2};
    RunState s;
    run_state_alloc(&s, c, c->seq_len);
    sw_init(&s.sw, c->seq_len, 0);
    s.active_lora = lora;
    for (int p = 0; p < 4; p++) {
        float *lg = transformer_forward(toks[p], p, c, w, &s, NULL, NULL);
        memcpy(out + (size_t)p * c->vocab_size, lg, (size_t)c->vocab_size * sizeof(float));
    }
    run_state_free(&s);
}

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

static void test_partial_layers(void) {
    Config c = tiny_cfg();
    Values x;
    values_make(&x, &c);
    GSpec g;
    spec_full(&g, &c, &x, 1);
    /* drop every layer-1 tensor of attn_v (the last two V entries) and all FFN-up tensors */
    int keep = 0;
    for (int i = 0; i < g.n; i++) {
        int drop = strstr(g.t[i].name, "blk.1.attn_v") || strstr(g.t[i].name, "ffn_up");
        if (drop)
            free(g.t[i].data);
        else
            g.t[keep++] = g.t[i];
    }
    g.n = keep;
    char bin[96], gg[96], py[96];
    paths(bin, gg, py, sizeof(bin), "part");
    write_gguf(gg, &g);
    LoRAWeights l;
    TernaryError e = lora_load_gguf(&l, gg, c.dim, c.dim, config_kv_dim(&c), c.hidden_dim, NL);
    TEST_ASSERT(e == TN_OK, "adapter missing some layers/targets loads");
    TEST_ASSERT(l.up == NULL, "target with no tensors stays NULL");
    TEST_ASSERT(l.v && l.v[0].rank == RANK && l.v[1].rank == 0, "missing layer stays inactive");
    TEST_ASSERT_FLOAT_EQ(l.q[0].scale, ALPHA / RANK, 1e-6f, "scale is alpha / rank");
    lora_free(&l);
    spec_free(&g);
    values_free(&x);
    remove(gg);
}

/* Loads gg as a model-sized adapter; 1 when the loader refused it. */
static int refused(const Config *c, const char *gg) {
    LoRAWeights l;
    int r = lora_load_gguf(&l, gg, c->dim, c->dim, config_kv_dim(c), c->hidden_dim, NL) != TN_OK;
    if (!r) lora_free(&l);
    return r;
}

static void test_refusals(void) {
    Config c = tiny_cfg();
    Values x;
    values_make(&x, &c);
    char bin[96], gg[96], py[96];
    paths(bin, gg, py, sizeof(bin), "bad");
    GSpec g;
    spec_full(&g, &c, &x, 1);
    write_gguf(gg, &g);
    TEST_ASSERT(!refused(&c, gg), "control: the unmodified adapter loads");

    g.gtype = "model";
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "a GGUF whose general.type is not adapter is refused");
    g.gtype = NULL;
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "a GGUF with no general.type is refused");
    g.gtype     = "adapter";
    g.has_alpha = 0;
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "an adapter without adapter.lora.alpha is refused");
    g.has_alpha = 1;

    g.t[0].d0 += 1; /* wrong n for blk.0.attn_q A (also shifts its byte size) */
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "an A with the wrong input width is refused");
    g.t[0].d0 -= 1;

    g.t[1].type = GGUF_TYPE_Q8_0;
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "an unsupported tensor dtype is refused");
    g.t[1].type = 1;

    free(g.t[1].data);
    memmove(&g.t[1], &g.t[2], sizeof(TSpec) * (size_t)(g.n - 2)); /* drop attn_q B of layer 0 */
    g.n -= 1;
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "an A without its B is refused");
    spec_free(&g);

    spec_full(&g, &c, &x, 1);
    snprintf(g.t[0].name, sizeof(g.t[0].name), "token_embd.weight.lora_a");
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "an embedding LoRA tensor is refused, not dropped");
    snprintf(g.t[0].name, sizeof(g.t[0].name), "blk.0.attn_q.weight.lora_a");
    spec_add(&g, "blk.7.attn_q.weight.lora_a", (uint64_t)c.dim, RANK, 1, x.v[0][0][0]);
    spec_add(&g, "blk.7.attn_q.weight.lora_b", RANK, (uint64_t)c.dim, 1, x.v[0][0][1]);
    write_gguf(gg, &g);
    TEST_ASSERT(refused(&c, gg), "a layer past the base model is refused");
    spec_free(&g);

    spec_full(&g, &c, &x, 1);
    write_gguf(gg, &g);
    Config other = c;
    other.dim    = 32;
    TEST_ASSERT(refused(&other, gg), "an adapter for a different-width model is refused");
    spec_free(&g);

    FILE *f = fopen(gg, "rb");
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fclose(f);
    TEST_ASSERT(truncate(gg, sz - 40) == 0, "truncate fixture");
    TEST_ASSERT(refused(&c, gg), "a truncated adapter is refused");
    values_free(&x);
    remove(gg);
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
    RUN_TEST(test_partial_layers);
    RUN_TEST(test_refusals);
    RUN_TEST(test_auto_dispatch);
    TEST_SUMMARY();
}
