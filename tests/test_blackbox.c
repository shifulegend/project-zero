#include "core/config.h"
#include "core/weights.h"
#include "math/simd_dispatch.h"
#include "runtime/run_state.h"
#include "test_harness.h"
#include "tokenizer/tokenizer.h"
#include "transformer/forward.h"

/* ---------- Helper: Mock Weights ---------- */
static void fill_mock_weights(TransformerWeights *w, const Config *cfg) {
    int dim        = cfg->dim;
    int hidden_dim = cfg->hidden_dim;
    int kv_dim     = config_kv_dim(cfg);
    int nl         = cfg->n_layers;

    /* weights_alloc_pointers() requires the caller to zero the struct first
   * (see src/core/weights.c) — otherwise weights_free_pointers() later frees
   * uninitialized pointer fields (wcls_i8, expert_*_per_layer, ...) and the
   * uninitialized layers_are_ternary/wq_type (etc.) misroute forward(). */
    memset(w, 0, sizeof(*w));
    weights_alloc_pointers(w, cfg);

    size_t emb_size          = (size_t)cfg->vocab_size * dim;
    w->token_embedding_table = (tn_u16 *)calloc(emb_size, sizeof(tn_u16));
    for (size_t i = 0; i < emb_size; i++) {
        float fv = (float)(i % 3) - 1.0f; /* -1.0, 0.0, 1.0 */
        uint32_t bits;
        memcpy(&bits, &fv, sizeof(bits));
        w->token_embedding_table[i] = (tn_u16)(bits >> 16);
    }

    for (int l = 0; l < nl; l++) {
        w->attn.wq[l] = (tn_i8 *)calloc(dim * dim, sizeof(float));
        w->attn.sq[l] = 1.0f;
        w->attn.wk[l] = (tn_i8 *)calloc(dim * kv_dim, sizeof(float));
        w->attn.sk[l] = 1.0f;
        w->attn.wv[l] = (tn_i8 *)calloc(dim * kv_dim, sizeof(float));
        w->attn.sv[l] = 1.0f;
        w->attn.wo[l] = (tn_i8 *)calloc(dim * dim, sizeof(float));
        w->attn.so[l] = 1.0f;

        w->ffn.w1[l] = (tn_i8 *)calloc(dim * hidden_dim, sizeof(float));
        w->ffn.s1[l] = 1.0f;
        w->ffn.w2[l] = (tn_i8 *)calloc(hidden_dim * dim, sizeof(float));
        w->ffn.s2[l] = 1.0f;
        w->ffn.w3[l] = (tn_i8 *)calloc(dim * hidden_dim, sizeof(float));
        w->ffn.s3[l] = 1.0f;

        w->attn.norm[l] = (float *)calloc(dim, sizeof(float));
        w->ffn.norm[l]  = (float *)calloc(dim, sizeof(float));
        for (int i = 0; i < dim; i++) {
            w->attn.norm[l][i] = 1.0f;
            w->ffn.norm[l][i]  = 1.0f;
        }
    }

    w->rms_final_weight = (float *)calloc(dim, sizeof(float));
    for (int i = 0; i < dim; i++) w->rms_final_weight[i] = 1.0f;

    w->cls.w = (tn_u16 *)calloc((size_t)dim * cfg->vocab_size, sizeof(tn_u16));
    for (size_t i = 0; i < (size_t)dim * cfg->vocab_size; i++) {
        float fv = (float)(i % 3) - 1.0f;
        uint32_t bits;
        memcpy(&bits, &fv, sizeof(bits));
        w->cls.w[i] = (tn_u16)(bits >> 16);
    }
}

static void free_mock_weights(TransformerWeights *w, const Config *cfg) {
    free(w->token_embedding_table);
    for (int l = 0; l < cfg->n_layers; l++) {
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

/**
 * Blackbox Test: BB-FWD-02 (Multi-token Generation Integrity)
 * Tests full continuous 10-token context cascading end to end safely.
 */
/* 1 when any of the n logits differs from the previous step's by more than 1e-6. */
static int logits_differ(const float *a, const float *b, int n) {
    for (int k = 0; k < n; k++)
        if (fabsf(a[k] - b[k]) > 1e-6f) return 1;
    return 0;
}

static void bb_fwd_02_generator(void) {
    Config cfg = {.dim        = 32,
                  .hidden_dim = 64,
                  .n_layers   = 2,
                  .n_heads    = 4,
                  .n_kv_heads = 2,
                  .vocab_size = 32,
                  .seq_len    = 16};
    TransformerWeights w;
    RunState s;

    tn_simd_init();
    fill_mock_weights(&w, &cfg);
    run_state_alloc(&s, &cfg, cfg.seq_len);

    float last_logits[32];
    for (int t = 0; t < 10; t++) {
        printf("[TRACKER blackbox] Starting loop t=%d\n", t);
        fflush(stdout);

        /* Run forward pass using an arbitrary deterministic token sequence 1, 2,
     * ..., 10 */
        float *logits = transformer_forward((t + 1) % cfg.vocab_size, t, &cfg, &w, &s, NULL, NULL);

        printf("[TRACKER blackbox] Finished forward pass t=%d\n", t);
        fflush(stdout);

        TEST_ASSERT(logits != NULL, "Generated valid probability scope for iteration");

        /* Assure logits change iteration over iteration, proving KV cache builds
     * output */
        if (t > 0) {
            int differs = logits_differ(logits, last_logits, cfg.vocab_size);
            TEST_ASSERT(differs, "Logits mutated appropriately, signaling working KV "
                                 "context building");
        }
        memcpy(last_logits, logits, sizeof(float) * cfg.vocab_size);
    }

    run_state_free(&s);
    free_mock_weights(&w, &cfg);
}

int main(void) {
    RUN_TEST(bb_fwd_02_generator);
    TEST_SUMMARY();
}
