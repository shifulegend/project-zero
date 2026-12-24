/*
 * tests/test_prm_score_golden.c — prm_score on a judge assembled by hand from the tiny synthetic
 * model of test_embedder_golden (dim 16, one layer, an 8-piece vocabulary): a run of questions and
 * step lists that share prefixes with the previous call (so the KV prefix is reused), restart
 * from nothing, repeat exactly, shrink, and overflow the context, with the default and a custom
 * format and with the BOS token on and off; plus an unloaded judge and null arguments. Each score
 * is hashed rounded to 1e-4 (the float sums are not bit-stable between compilers). The constant
 * was recorded from prm_score before it was split. PZ_GOLDEN_PRINT=1 prints the current hash.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/config.h"
#include "math/simd_dispatch.h"
#include "reasoning/prm.h"
#include "runtime/run_state.h"
#include "test_harness.h"
#include "tokenizer/tokenizer.h"
#include "transformer/forward.h"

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

#define MAX_SEQ 96

static void score(PrmModel *pm, const char *q, const char *steps) {
    float f = prm_score(pm, q, steps);
    long long r = (long long)(f * 10000.0f + (f < 0 ? -0.5f : 0.5f));
    mix(&r, sizeof r);
    mix(&pm->n_prev, sizeof pm->n_prev);
    if (getenv("PZ_GOLDEN_PRINT")) printf("  '%s' / '%s' -> %.4f (n_prev %d)\n", q, steps, f, pm->n_prev);
}

int main(void) {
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
    tok.bos_token_id         = 7;
    RunState rs;
    TernaryError err = run_state_alloc(&rs, &cfg, MAX_SEQ);
    TEST_ASSERT(err == TN_OK, "run_state_alloc");

    PrmModel pm;
    memset(&pm, 0, sizeof pm);
    pm.model.config = cfg;
    pm.model.weights = w;
    pm.model.state  = &rs;
    pm.tok          = tok;
    pm.good_id      = 0;
    pm.bad_id       = 7;
    pm.prev         = (int *)malloc(MAX_SEQ * sizeof(int));
    pm.format       = strdup("{question}|{steps}");
    pm.loaded       = 1;
    score(&pm, "abc", "ab");
    score(&pm, "abc", "ab");          /* identical: whole prefix reused except the last token */
    score(&pm, "abc", "abcb");        /* extends the previous call */
    score(&pm, "abc", "a");           /* shrinks */
    score(&pm, "bcd", "dd");          /* shares nothing */
    score(&pm, "abc", "abcabc");
    score(&pm, "abc", "abcabcd");
    score(&pm, "", "");
    score(&pm, NULL, "ab");
    score(&pm, "ab", NULL);
    pm.tok.add_bos_token = 1;
    score(&pm, "abc", "ab");
    score(&pm, "abc", "abc");
    char big[200];
    memset(big, 'a', sizeof big - 1);
    big[sizeof big - 1] = '\0';
    score(&pm, big, "ab"); /* longer than the context */
    score(&pm, "abc", "ab");
    free(pm.format);
    pm.format = strdup(""); /* an empty prompt: only the BOS token, which does not count */
    score(&pm, "abc", "ab");
    pm.tok.add_bos_token = 0;
    score(&pm, "abc", "ab");
    free(pm.format);
    pm.format = NULL; /* default format, whose words are not in the vocabulary */
    score(&pm, "abc", "ab");
    pm.good_id = 99; /* an id outside the vocabulary: the score is -1 */
    score(&pm, "abc", "abcd");
    pm.loaded = 0;
    score(&pm, "abc", "ab");
    mix(&pm.n_prev, sizeof pm.n_prev);
    TEST_ASSERT(prm_score(NULL, "a", "b") < 0.0f, "null judge");
    run_state_free(&rs);
    free(pm.prev);
    free_synthetic_weights(&w, &cfg);

    if (getenv("PZ_GOLDEN_PRINT")) {
        printf("prm_score 0x%016llxULL\n", (unsigned long long)g_hash);
        return 0;
    }
    TEST_ASSERT(g_hash == 0x6c74563b5aa9407bULL, "prm_score hash");
    TEST_SUMMARY();
}
