/*
 * tests/test_rag_tail_golden.c — rag_find_top_k over generated integer-valued embeddings (exact
 * dot products: ties, negative scores, k above and below the entry count, bad arguments) and
 * auto_save_memory on the tiny synthetic embedder model of test_embedder_golden (new text,
 * repeated text, empty text, bad arguments, a full database), hashing return codes, entry counts
 * and stored texts. Constants were recorded from the functions before they were split into
 * helpers. PZ_GOLDEN_PRINT=1 prints the current hashes.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "core/config.h"
#include "math/simd_dispatch.h"
#include "rag/auto_save.h"
#include "rag/embedder.h"
#include "rag/similarity.h"
#include "rag/vector_db.h"
#include "test_harness.h"
#include "tokenizer/tokenizer.h"
#include "transformer/forward.h"

static uint64_t g_hash;
static uint64_t g_rng;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_int(long long v) {
    mix(&v, sizeof v);
}
static uint32_t rnd(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(g_rng >> 33);
}

/* Fill float buffer with a deterministic pattern based on seed */
static void fill_pattern_f32(float *buf, size_t count, int seed) {
    for (size_t i = 0; i < count; i++) {
        /* Generate values in {-1.0, 0.0, 1.0} */
        int v  = ((int)(i * 7 + seed * 13) % 3) - 1;
        buf[i] = (float)v;
    }
}

/* Fill BF16 (tn_u16) buffer using the same pattern */
static void fill_pattern_bf16(tn_u16 *buf, size_t count, int seed) {
    float *tmp = (float *)calloc(count, sizeof(float));
    if (!tmp) return;
    fill_pattern_f32(tmp, count, seed);
    for (size_t i = 0; i < count; i++) {
        uint32_t bits;
        memcpy(&bits, &tmp[i], sizeof(bits));
        buf[i] = (tn_u16)(bits >> 16);
    }
    free(tmp);
}

/* Tiny model config */
static Config tiny_config(void) {
    Config cfg;
    memset(&cfg, 0, sizeof(cfg)); /* zero all fields first */
    cfg.dim             = 16;
    cfg.hidden_dim      = 32;
    cfg.n_layers        = 1;
    cfg.n_heads         = 2;
    cfg.n_kv_heads      = 2;
    cfg.vocab_size      = 8;
    cfg.seq_len         = 600;
    cfg.rms_norm_eps    = 1e-5f; /* required: RMSNorm divides by sqrt(mean^2 + eps) */
    cfg.rope_freq_scale = 1.0f;  /* required: RoPE freq scale (0 = no scaling = correct default) */
    return cfg;
}

/* Allocate a synthetic weight blob and populate TransformerWeights */
static void alloc_synthetic_weights(TransformerWeights *w, const Config *cfg) {
    int dim        = cfg->dim;
    int hidden_dim = cfg->hidden_dim;
    int kv_dim     = config_kv_dim(cfg);
    int nl         = cfg->n_layers;

    /* Zero the struct first — weights_alloc_pointers no longer does this,
   * making it the caller's responsibility (modular design). */
    memset(w, 0, sizeof(*w));

    /* Allocate pointer arrays */
    weights_alloc_pointers(w, cfg);

    /* Token embedding: vocab_size * dim */
    size_t emb_size          = (size_t)cfg->vocab_size * dim;
    w->token_embedding_table = (tn_u16 *)calloc(emb_size, sizeof(tn_u16));
    fill_pattern_bf16(w->token_embedding_table, emb_size, 42);

    /* Per-layer weights */
    for (int l = 0; l < nl; l++) {
        size_t qo_size = (size_t)dim * dim;
        size_t kv_size = (size_t)dim * kv_dim;

        w->attn.wq[l] = (tn_i8 *)calloc(qo_size, sizeof(float));
        fill_pattern_f32((float *)w->attn.wq[l], qo_size, l * 100 + 1);
        w->attn.sq[l] = 1.0f;

        w->attn.wk[l] = (tn_i8 *)calloc(kv_size, sizeof(float));
        fill_pattern_f32((float *)w->attn.wk[l], kv_size, l * 100 + 2);
        w->attn.sk[l] = 1.0f;

        w->attn.wv[l] = (tn_i8 *)calloc(kv_size, sizeof(float));
        fill_pattern_f32((float *)w->attn.wv[l], kv_size, l * 100 + 3);
        w->attn.sv[l] = 1.0f;

        w->attn.wo[l] = (tn_i8 *)calloc(qo_size, sizeof(float));
        fill_pattern_f32((float *)w->attn.wo[l], qo_size, l * 100 + 4);
        w->attn.so[l] = 1.0f;

        size_t gate_size = (size_t)dim * hidden_dim;
        size_t down_size = (size_t)hidden_dim * dim;

        w->ffn.w1[l] = (tn_i8 *)calloc(gate_size, sizeof(float));
        fill_pattern_f32((float *)w->ffn.w1[l], gate_size, l * 100 + 5);
        w->ffn.s1[l] = 1.0f;

        w->ffn.w2[l] = (tn_i8 *)calloc(down_size, sizeof(float));
        fill_pattern_f32((float *)w->ffn.w2[l], down_size, l * 100 + 6);
        w->ffn.s2[l] = 1.0f;

        w->ffn.w3[l] = (tn_i8 *)calloc(gate_size, sizeof(float));
        fill_pattern_f32((float *)w->ffn.w3[l], gate_size, l * 100 + 7);
        w->ffn.s3[l] = 1.0f;

        /* RMS norm weights (all 1.0 for simplicity) */
        w->attn.norm[l] = (float *)calloc(dim, sizeof(float));
        for (int i = 0; i < dim; i++) w->attn.norm[l][i] = 1.0f;

        w->ffn.norm[l] = (float *)calloc(dim, sizeof(float));
        for (int i = 0; i < dim; i++) w->ffn.norm[l][i] = 1.0f;
    }

    /* Final RMS norm */
    w->rms_final_weight = (float *)calloc(dim, sizeof(float));
    for (int i = 0; i < dim; i++) w->rms_final_weight[i] = 1.0f;

    /* Output classifier */
    size_t cls_size = (size_t)dim * cfg->vocab_size;
    w->cls.w        = (tn_u16 *)calloc(cls_size, sizeof(tn_u16));
    fill_pattern_bf16(w->cls.w, cls_size, 99);
}

static void free_synthetic_weights(TransformerWeights *w, const Config *cfg) {
    int nl = cfg->n_layers;

    free(w->token_embedding_table);
    for (int l = 0; l < nl; l++) {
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

static char *g_pieces[8] = {(char *)"<unk>", (char *)"a",  (char *)"ab", (char *)"abc",
                            (char *)"b",     (char *)"bc", (char *)"c",  (char *)"d"};
static float g_scores[8] = {-1.0f, 0.0f, 3.0f, 5.0f, 0.0f, 2.0f, 0.0f, 0.0f};
static int g_sorted[8]   = {0, 1, 2, 3, 4, 5, 6, 7}; /* already in strcmp order */

static uint64_t run_top_k(void) {
    g_hash = 0xcbf29ce484222325ull;
    g_rng  = 0x5151ULL;
    enum { DIM = 8, MAXN = 40 };
    float emb[MAXN * DIM], q[DIM], scores[16];
    int idx[16];
    for (int iter = 0; iter < 4000; iter++) {
        int n = (int)(rnd() % (MAXN + 1));
        int k = (int)(rnd() % 14) - 1;
        for (int i = 0; i < n * DIM; i++) emb[i] = (float)((int)(rnd() % 5) - 2);
        for (int i = 0; i < DIM; i++) q[i] = (float)((int)(rnd() % 5) - 2);
        if (iter % 4 == 0) memcpy(emb, q, sizeof q); /* force ties with a copy of the query */
        memset(scores, 0x7f, sizeof scores);
        memset(idx, 0x7f, sizeof idx);
        int kk  = k < 0 ? 0 : k;
        int got = rag_find_top_k(q, emb, n, DIM, k, idx, scores);
        mix_int(got);
        for (int i = 0; i < kk && i < 16; i++) {
            mix(&idx[i], sizeof idx[i]);
            mix(&scores[i], sizeof scores[i]);
        }
    }
    mix_int(rag_find_top_k(NULL, emb, 3, DIM, 2, idx, scores));
    mix_int(rag_find_top_k(q, NULL, 3, DIM, 2, idx, scores));
    mix_int(rag_find_top_k(q, emb, 3, 0, 2, idx, scores));
    mix_int(rag_find_top_k(q, emb, 3, DIM, 2, NULL, scores));
    mix_int(rag_find_top_k(q, emb, 3, DIM, 2, idx, NULL));
    return g_hash;
}

static uint64_t run_auto_save(void) {
    g_hash = 0xcbf29ce484222325ull;
    tn_simd_init();
    Config cfg = tiny_config();
    TransformerWeights w;
    alloc_synthetic_weights(&w, &cfg);
    Tokenizer tok;
    memset(&tok, 0, sizeof tok);
    tok.vocab                = g_pieces;
    tok.vocab_scores         = g_scores;
    tok.vocab_size           = 8;
    tok.max_token_len        = 3;
    tok.sorted_vocab_indices = g_sorted;
    tok.sorted               = 1;
    Embedder e;
    TernaryError err = embedder_init(&e, &cfg);
    TEST_ASSERT(err == TN_OK, "embedder_init");
    char path[] = "/tmp/pz_autosave_XXXXXX";
    int fd      = mkstemp(path);
    close(fd);
    unlink(path);
    VectorDB db;
    err = vector_db_open(&db, path, 16);
    TEST_ASSERT(err == TN_OK, "vector_db_open");
    const char *texts[] = {"abc", "abc", "a",      "bcbc d", "abc",  "z",      "",
                           "ddd", "a",   "cbabcd", "bcbc d", "dcba", "abcabc", "abcabc"};
    for (size_t i = 0; i < sizeof texts / sizeof *texts; i++) {
        int r = auto_save_memory(texts[i], &db, &cfg, &w, &e, &tok, NULL);
        mix_int(r);
        mix_int(db.num_entries);
        if (getenv("PZ_GOLDEN_PRINT"))
            printf("  auto_save '%s' -> %d (%d)\n", texts[i], r, db.num_entries);
    }
    for (int i = 0; i < db.num_entries; i++)
        mix(vector_db_text(&db, i), strlen(vector_db_text(&db, i)));
    mix_int(auto_save_memory(NULL, &db, &cfg, &w, &e, &tok, NULL));
    mix_int(auto_save_memory("a", NULL, &cfg, &w, &e, &tok, NULL));
    mix_int(auto_save_memory("a", &db, NULL, &w, &e, &tok, NULL));
    mix_int(auto_save_memory("a", &db, &cfg, NULL, &e, &tok, NULL));
    mix_int(auto_save_memory("a", &db, &cfg, &w, NULL, &tok, NULL));
    mix_int(auto_save_memory("a", &db, &cfg, &w, &e, NULL, NULL));
    int saved      = db.num_entries;
    db.num_entries = VRDB_MAX_ENTRIES;
    mix_int(auto_save_memory("fresh text", &db, &cfg, &w, &e, &tok, NULL));
    db.num_entries = saved;
    vector_db_close(&db);
    unlink(path);
    embedder_free(&e);
    free_synthetic_weights(&w, &cfg);
    return g_hash;
}

static void check(const char *name, uint64_t got, uint64_t want) {
    if (getenv("PZ_GOLDEN_PRINT")) {
        printf("%s 0x%016llxULL\n", name, (unsigned long long)got);
        return;
    }
    TEST_ASSERT(got == want, name);
}

int main(void) {
    check("top_k", run_top_k(), 0xe0d776e36c368215ULL);
    check("auto_save", run_auto_save(), 0x8dd96dc637bc76cdULL);
    TEST_SUMMARY();
}
