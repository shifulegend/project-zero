#include <math.h>

#include "sampling/rng.h"
#include "sampling/sampling.h"

/* Maximum k for stack-allocated top-k arrays. Values above this are clamped. */
#define TOP_K_MAX 1024

/* Keeps the k best logits sorted by value (O(k*n), fine for typical vocabularies and small k). */
static void select_top_k(const float *logits, int vocab_size, int k, int *indices, float *vals) {
    for (int i = 0; i < k; i++) {
        indices[i] = -1;
        vals[i]    = -1e30f;
    }
    for (int i = 0; i < vocab_size; i++) {
        if (!(logits[i] > vals[k - 1])) continue;
        int j = k - 1;
        while (j > 0 && logits[i] > vals[j - 1]) {
            vals[j]    = vals[j - 1];
            indices[j] = indices[j - 1];
            j--;
        }
        vals[j]    = logits[i];
        indices[j] = i;
    }
}

/* Softmax over the k kept values, in place. */
static void softmax_top_k(float *vals, int k) {
    float max_val = vals[0];
    float sum     = 0.0f;
    for (int i = 0; i < k; i++) {
        vals[i] = expf(vals[i] - max_val);
        sum += vals[i];
    }
    for (int i = 0; i < k; i++) vals[i] /= sum;
}

int sample_top_k(float *logits, int vocab_size, int k, unsigned long long *rng_state) {
    if (k > vocab_size) k = vocab_size;
    if (k <= 0) k = 1;
    /* Clamp k to TOP_K_MAX to prevent stack buffer overflow (QA-BUG-001) */
    if (k > TOP_K_MAX) k = TOP_K_MAX;

    int indices[TOP_K_MAX]; /* Stack buffers; k is clamped to TOP_K_MAX */
    float vals[TOP_K_MAX];
    select_top_k(logits, vocab_size, k, indices, vals);
    softmax_top_k(vals, k);

    float r   = rng_float(rng_state);
    float cdf = 0.0f;
    for (int i = 0; i < k; i++) {
        cdf += vals[i];
        if (r < cdf) return indices[i];
    }
    return indices[0]; /* fallback to top-1 */
}
