/*
 * tests/test_embedder_golden.c -- embedder_generate on a tiny synthetic model (dim 16, one
 * layer) with an in-memory 8-piece byte-level BPE vocabulary: the returned token count and the
 * whole output vector, for texts that hit empty / unknown / merged / repeated input, the 512-token
 * limit (511, 512 and 513 bytes), and invalid arguments. Texts run back to back on one embedder
 * (long, then short, then long) so a stale KV cache or position would change the vector. The
 * hash is over the return values and every output float, recorded from the function before it
 * was split, and compared with the same compiler and flags (float sums keep their order).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/config.h"
#include "math/simd_dispatch.h"
#include "rag/embedder.h"
#include "test_harness.h"
#include "tokenizer/tokenizer.h"
#include "transformer/forward.h"

#define EXPECTED_HASH 0x4c7ad329090703b1ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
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

static void embed_text(Embedder *e, const char *text, const Config *cfg,
                       const TransformerWeights *w, Tokenizer *tok) {
    float out[16];
    memset(out, 0, sizeof out);
    int n = embedder_generate(e, out, text, cfg, w, tok, NULL);
    mix(&n, sizeof n);
    mix(out, sizeof out);
    if (getenv("EMBEDDER_GOLDEN_PRINT")) printf("n=%d out[0]=%g out[5]=%g\n", n, out[0], out[5]);
}

static void test_embedder_golden(void) {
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

    char *big = (char *)malloc(520);
    memset(big, 'a', 520);
    const char *texts[] = {"abc", "a",     "abcabc", "bcbc d", "z",      "a b c", "",
                           "ddd", "cbabcd", "abc",    "a",      "abcabc", "dcba"};
    for (size_t i = 0; i < sizeof texts / sizeof texts[0]; i++) {
        embed_text(&e, texts[i], &cfg, &w, &tok);
        if (i == 3) {
            big[511] = '\0';
            embed_text(&e, big, &cfg, &w, &tok);
            big[511] = 'a';
            big[512] = '\0';
            embed_text(&e, big, &cfg, &w, &tok);
            big[512] = 'a';
            big[513] = '\0';
            embed_text(&e, big, &cfg, &w, &tok);
        }
    }
    free(big);
    float out[16];
    int r1 = embedder_generate(NULL, out, "a", &cfg, &w, &tok, NULL);
    int r2 = embedder_generate(&e, NULL, "a", &cfg, &w, &tok, NULL);
    int r3 = embedder_generate(&e, out, NULL, &cfg, &w, &tok, NULL);
    int r4 = embedder_generate(&e, out, "a", NULL, &w, &tok, NULL);
    int r5 = embedder_generate(&e, out, "a", &cfg, NULL, &tok, NULL);
    int r6 = embedder_generate(&e, out, "a", &cfg, &w, NULL, NULL);
    mix(&r1, sizeof r1);
    mix(&r2, sizeof r2);
    mix(&r3, sizeof r3);
    mix(&r4, sizeof r4);
    mix(&r5, sizeof r5);
    mix(&r6, sizeof r6);
    Embedder cold;
    memset(&cold, 0, sizeof cold);
    int r7 = embedder_generate(&cold, out, "a", &cfg, &w, &tok, NULL);
    mix(&r7, sizeof r7);
    embedder_free(&e);
    free_synthetic_weights(&w, &cfg);
    if (getenv("EMBEDDER_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "embeddings match the recorded hash");
}

/* The dedicated state is rewound for every text: position, window and KV cache match a fresh
 * embedder's after the same text, even when a longer text ran first. */
static void test_state_is_reset_per_text(void) {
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
    Embedder fresh, used;
    TEST_ASSERT(embedder_init(&fresh, &cfg) == TN_OK, "init fresh");
    TEST_ASSERT(embedder_init(&used, &cfg) == TN_OK, "init used");
    float out[16];
    embedder_generate(&used, out, "bcbc d", &cfg, &w, &tok, NULL);
    embedder_generate(&used, out, "a", &cfg, &w, &tok, NULL);
    embedder_generate(&fresh, out, "a", &cfg, &w, &tok, NULL);
    size_t kv = (size_t)cfg.n_layers * cfg.n_kv_heads * EMBEDDER_MAX_SEQ * (cfg.dim / cfg.n_heads) *
                sizeof(float);
    TEST_ASSERT(used.state->current_pos == 1, "position is the token count");
    TEST_ASSERT(used.state->sw.system_prompt_len == 1,
                "pinned window length is the token count");
    TEST_ASSERT(memcmp(used.state->key_cache, fresh.state->key_cache, kv) == 0, "keys cleared");
    TEST_ASSERT(memcmp(used.state->value_cache, fresh.state->value_cache, kv) == 0,
                "values cleared");
    embedder_free(&fresh);
    embedder_free(&used);
    free_synthetic_weights(&w, &cfg);
}

int main(void) {
    printf("=== embedder_generate golden ===\n");
    RUN_TEST(test_embedder_golden);
    RUN_TEST(test_state_is_reset_per_text);
    TEST_SUMMARY();
}
