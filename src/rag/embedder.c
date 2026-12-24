#include "rag/embedder.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kv_cache/sliding_window.h"
#include "memory/aligned_alloc.h"
#include "transformer/forward.h"

TernaryError embedder_init(Embedder *emb, const Config *cfg) {
    if (!emb || !cfg) return TN_ERR_INVALID_ARGS;
    memset(emb, 0, sizeof(*emb));

    emb->state = (RunState *)malloc(sizeof(RunState));
    if (!emb->state) return TN_ERR_OOM;

    TernaryError err = run_state_alloc(emb->state, cfg, EMBEDDER_MAX_SEQ);
    if (err != TN_OK) {
        free(emb->state);
        emb->state = NULL;
        return err;
    }

    emb->embed_dim   = cfg->dim;
    emb->initialised = 1;
    return TN_OK;
}

int embedder_supported(const TransformerWeights *w, const MoEConfig *mc) {
    return transformer_forward_multi_supported(w, mc);
}

void embedder_free(Embedder *emb) {
    if (!emb) return;
    if (emb->state) {
        run_state_free(emb->state);
        free(emb->state);
        emb->state = NULL;
    }
    emb->initialised = 0;
}

/* Clear the dedicated KV cache and rewind it to position 0 for a fresh text of n_tokens. */
static void embedder_reset_state(RunState *es, const Config *cfg, int n_tokens) {
    size_t kv_floats = (size_t)cfg->n_layers * cfg->n_kv_heads * EMBEDDER_MAX_SEQ *
                       (cfg->dim / cfg->n_heads);
    memset(es->key_cache, 0, kv_floats * sizeof(float));
    memset(es->value_cache, 0, kv_floats * sizeof(float));
    es->current_pos = 0;
    sw_init(&es->sw, EMBEDDER_MAX_SEQ, n_tokens);
}

/* Run every token through the model and sum the final hidden state (after the final RMSNorm). */
static void embedder_accumulate(RunState *es, const int *tokens, int n_tokens, int dim,
                                const Config *cfg, const TransformerWeights *w, ThreadPool *tp,
                                float *accum) {
    for (int i = 0; i < n_tokens; i++) {
        /* transformer_forward updates es->x in place through all layers and applies the final
         * RMSNorm, which is exactly the state to pool. */
        (void)transformer_forward(tokens[i], i, cfg, w, es, NULL, tp);
        for (int j = 0; j < dim; j++) accum[j] += es->x[j];
        es->current_pos = i + 1;
    }
}

/* out = mean of the n summed vectors, scaled to unit length (cos_sim == dot_product). */
static void embedder_pool(float *out, const float *accum, int dim, int n) {
    float inv_n = 1.0f / (float)n;
    for (int j = 0; j < dim; j++) out[j] = accum[j] * inv_n;
    float norm_sq = 0.0f;
    for (int j = 0; j < dim; j++) norm_sq += out[j] * out[j];
    if (norm_sq > 1e-12f) {
        float inv_norm = 1.0f / sqrtf(norm_sq);
        for (int j = 0; j < dim; j++) out[j] *= inv_norm;
    }
}

static int embedder_args_ok(const Embedder *emb, const float *out, const char *text,
                            const Config *cfg, const TransformerWeights *w, const Tokenizer *tok) {
    return emb && emb->initialised && out && text && cfg && w && tok;
}

int embedder_generate(Embedder *emb, float *out, const char *text, const Config *cfg,
                      const TransformerWeights *w, Tokenizer *tok, ThreadPool *tp) {
    if (!embedder_args_ok(emb, out, text, cfg, w, tok)) return -1;

    int *tokens = (int *)malloc((size_t)EMBEDDER_MAX_SEQ * sizeof(int));
    if (!tokens) return -1;
    int n_tokens = tokenizer_encode(tok, text, strlen(text), tokens, EMBEDDER_MAX_SEQ);
    float *accum = (n_tokens > 0) ? (float *)calloc((size_t)emb->embed_dim, sizeof(float)) : NULL;
    if (!accum) {
        free(tokens);
        return -1;
    }
    embedder_reset_state(emb->state, cfg, n_tokens);
    embedder_accumulate(emb->state, tokens, n_tokens, emb->embed_dim, cfg, w, tp, accum);
    embedder_pool(out, accum, emb->embed_dim, n_tokens);
    free(accum);
    free(tokens);
    return n_tokens;
}
