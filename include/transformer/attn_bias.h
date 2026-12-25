#ifndef TN_ATTN_BIAS_H
#define TN_ATTN_BIAS_H

/* y += b (n floats); no-op when the model has no bias for this projection. Shared by the
 * single-token (attention.c) and the batched (attention_batch.c) paths. */
static inline void attn_add_bias(float *y, const float *b, int n) {
    if (!b) return;
    for (int i = 0; i < n; i++) y[i] += b[i];
}

#endif /* TN_ATTN_BIAS_H */
