/**
 * mla_run_state.c — Phase 17.7
 *
 * Allocates and frees k_rope_cache and mla_rope_freq for MLA models.
 *
 * The critical fix: standard RoPE precomputes freq[i] = 1/(theta^(2i/head_dim))
 * using head_dim = dim/n_heads = 128. But MLA applies RoPE only to the
 * qk_rope_head_dim = 64 slice. llama.cpp calls rope_ext with n_rot=64, which
 * computes freq[i] = 1/(theta^(2i/64)). Using head_dim=128 vs rope_dim=64
 * makes freq[31] differ by a factor of ~147 — completely wrong positional encoding.
 *
 * Fix: allocate mla_rope_freq with rope_precompute_freqs(buf, rope_dim, theta)
 * so freq[i] = 1/(theta^(2i/rope_dim)), giving exactly 32 correct entries.
 */

#include <stdlib.h> /* malloc, free */
#include <string.h> /* memset */

#include "math/rope.h"
#include "memory/aligned_alloc.h"
#include "runtime/run_state.h"

/* One zeroed [max_seq_len * rope_dim] row per layer; NULL (nothing left allocated) on failure. */
static float **alloc_k_rope_cache(int n_layers, int rope_dim, int max_seq_len) {
    float **cache = (float **)malloc((size_t)n_layers * sizeof(float *));
    if (!cache) return NULL;
    size_t elems = (size_t)max_seq_len * rope_dim;
    for (int l = 0; l < n_layers; l++) {
        cache[l] = (float *)tn_aligned_calloc(elems, sizeof(float), 64);
        if (cache[l]) continue;
        for (int i = 0; i < l; i++) tn_aligned_free(cache[i]); /* free what we already allocated */
        free(cache);
        return NULL;
    }
    return cache;
}

/* Allocates and fills the MLA RoPE frequency table.
 * Must use rope_dim (64) as the "head_dim" argument so that:
 *   mla_rope_freq[i] = 1/(rope_theta ^ (2i / rope_dim))  for i in [0, rope_dim/2)
 * This matches llama.cpp ggml_rope_ext with n_rot = rope_dim. */
static float *alloc_mla_rope_freq(int rope_dim, float rope_theta) {
    float *freq = (float *)tn_aligned_calloc((size_t)(rope_dim / 2), sizeof(float), 64);
    if (!freq) return NULL;
    rope_precompute_freqs(freq, rope_dim, rope_theta > 0.0f ? rope_theta : 10000.0f);
    return freq;
}

TernaryError mla_run_state_alloc(RunState *s, const Config *cfg, const MoEConfig *mc,
                                 int max_seq_len) {
    if (!mc || !mc->mla.enabled) return TN_OK; /* dense or non-MLA model — no-op */

    int n_layers = cfg->n_layers;
    int rope_dim = mc->mla.qk_rope_head_dim;

    if (n_layers <= 0 || rope_dim <= 0 || max_seq_len <= 0) return TN_ERR_INVALID_WEIGHTS;

    float **cache = alloc_k_rope_cache(n_layers, rope_dim, max_seq_len);
    if (!cache) return TN_ERR_OOM;
    s->mla.k_rope_cache = cache;

    s->mla.mla_rope_freq = alloc_mla_rope_freq(rope_dim, cfg->rope_theta);
    if (!s->mla.mla_rope_freq) {
        mla_run_state_free(s, n_layers);
        return TN_ERR_OOM;
    }
    return TN_OK;
}

void mla_run_state_free(RunState *s, int n_layers) {
    if (!s) return;
    if (s->mla.k_rope_cache) {
        for (int l = 0; l < n_layers; l++) {
            tn_aligned_free(s->mla.k_rope_cache[l]);
        }
        free(s->mla.k_rope_cache);
        s->mla.k_rope_cache = NULL;
    }
    if (s->mla.mla_rope_freq) {
        tn_aligned_free(s->mla.mla_rope_freq);
        s->mla.mla_rope_freq = NULL;
    }
}
