#include "multimodal/vision_encoder.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "math/elementwise.h"
#include "math/rmsnorm.h"
#include "math/softmax.h"
#include "memory/aligned_alloc.h"

#ifdef __AVX2__
#include <immintrin.h>

/* AVX2 vectorized float matmul: out = x * W^T + b
 * x is [in_dim], W is [out_dim x in_dim] (row-major), b is [out_dim] (nullable).
 * ~8× faster than scalar for large in_dim (e.g. 768, 3072). */
static void float_matmul(float *out, const float *x, const float *w, const float *b, int in_dim,
                         int out_dim) {
    for (int i = 0; i < out_dim; i++) {
        __m256 acc      = _mm256_setzero_ps();
        const float *wi = w + (size_t)i * in_dim;
        int j           = 0;
        for (; j + 8 <= in_dim; j += 8)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(wi + j), acc);
        /* horizontal reduce */
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        lo        = _mm_add_ps(lo, hi);
        lo        = _mm_hadd_ps(lo, lo);
        lo        = _mm_hadd_ps(lo, lo);
        float val = _mm_cvtss_f32(lo);
        /* scalar tail */
        for (; j < in_dim; j++) val += x[j] * wi[j];
        out[i] = (b ? b[i] : 0.0f) + val;
    }
}

#else /* scalar fallback */

/* out = x * W^T + b.   x is [1 x in_dim], W is [out_dim x in_dim], b is [out_dim] */
static void float_matmul(float *out, const float *x, const float *w, const float *b, int in_dim,
                         int out_dim) {
    for (int i = 0; i < out_dim; i++) {
        float val = b ? b[i] : 0.0f;
        for (int j = 0; j < in_dim; j++) val += x[j] * w[(size_t)i * in_dim + j];
        out[i] = val;
    }
}

#endif /* __AVX2__ */

/* Q, K and V of every patch of `x` (P rows of D floats) into q, k and v. */
static void qkv_project(const float *x, const VisionWeights *w, int layer, int P, int D, float *q,
                        float *k, float *v) {
    for (int p = 0; p < P; p++) {
        float_matmul(&q[p * D], &x[p * D], w->wq[layer], NULL, D, D);
        float_matmul(&k[p * D], &x[p * D], w->wk[layer], NULL, D, D);
        float_matmul(&v[p * D], &x[p * D], w->wv[layer], NULL, D, D);
    }
}

/* Head h for patch p: the softmaxed scores against every patch into att, then the weighted sum
 * of V into the head's slice of out. */
static void attend_patch(int h, int p, int P, int D, int head_dim, float scale, const float *q,
                         const float *k, const float *v, float *att, float *out) {
    // Compute scores for patch p to all other patches
    for (int p2 = 0; p2 < P; p2++) {
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q[p * D + h * head_dim + d] * k[p2 * D + h * head_dim + d];
        }
        att[p * P + p2] = score * scale;
    }
    softmax(&att[p * P], P); // Standard softmax along last dim

    // Weighted sum of V
    for (int d = 0; d < head_dim; d++) {
        float val = 0.0f;
        for (int p2 = 0; p2 < P; p2++) {
            val += att[p * P + p2] * v[p2 * D + h * head_dim + d];
        }
        out[p * D + h * head_dim + d] = val;
    }
}

// Bidirectional Multi-Head Attention for Vision Encoder
static void vision_attention(float *x, const VisionConfig *cfg, const VisionWeights *w, int layer,
                             float *scratch) {
    int P        = cfg->num_patches;
    int D        = cfg->embed_dim;
    int H        = cfg->n_heads;
    int head_dim = D / H;

    float *q   = scratch;
    float *k   = q + P * D;
    float *v   = k + P * D;
    float *att = v + P * D; // P * P per head, we can process one head at a time
    float *out = att + P * P;

    qkv_project(x, w, layer, P, D, q, k, v);

    // Multi-head attention
    float scale = 1.0f / sqrtf((float)head_dim);
    for (int h = 0; h < H; h++)
        for (int p = 0; p < P; p++) attend_patch(h, p, P, D, head_dim, scale, q, k, v, att, out);

    for (int p = 0; p < P; p++) {
        float_matmul(&q[p * D], &out[p * D], w->wo[layer], NULL, D, D);
        // The residual is added by the caller, so we just return the attention output in q.
        // Copy q back to out
        for (int d = 0; d < D; d++) out[p * D + d] = q[p * D + d];
    }
}

static void vision_ffn(float *x, const VisionConfig *cfg, const VisionWeights *w, int layer,
                       float *scratch) {
    int P  = cfg->num_patches;
    int D  = cfg->embed_dim;
    int HD = cfg->hidden_dim;

    float *gate = scratch;
    float *up   = gate + P * HD;
    float *out  = up + P * HD;

    for (int p = 0; p < P; p++) {
        float_matmul(&gate[p * HD], &x[p * D], w->w1[layer], NULL, D, HD);
        float_matmul(&up[p * HD], &x[p * D], w->w3[layer], NULL, D, HD);

        silu(&gate[p * HD], HD);

        for (int d = 0; d < HD; d++) {
            gate[p * HD + d] *= up[p * HD + d];
        }

        float_matmul(&out[p * D], &gate[p * HD], w->w2[layer], NULL, HD, D);
    }
}

/* Patch embeddings: patches @ proj + bias + positional embedding, P rows of D floats. */
static void embed_patches(float *out_embeddings, const float *patches, const VisionConfig *cfg,
                          const VisionWeights *w) {
    int P         = cfg->num_patches;
    int D         = cfg->embed_dim;
    int patch_dim = cfg->patch_dim;
    for (int p = 0; p < P; p++) {
        float_matmul(&out_embeddings[p * D], &patches[p * patch_dim], w->patch_proj_w,
                     w->patch_proj_b, patch_dim, D);
        // Add positional embeddings
        for (int d = 0; d < D; d++) {
            out_embeddings[p * D + d] += w->pos_embed[p * D + d];
        }
    }
}

/* rmsnorm of each of the P rows of src (D floats) with `weight` into dst. */
static void norm_rows(float *dst, const float *src, const float *weight, int P, int D) {
    for (int p = 0; p < P; p++) rmsnorm(&dst[p * D], &src[p * D], weight, D, 1e-6f);
}

/* dst += src over P rows of D floats. */
static void add_residual(float *dst, const float *src, int P, int D) {
    for (int p = 0; p < P; p++) {
        for (int d = 0; d < D; d++) dst[p * D + d] += src[p * D + d];
    }
}

/* One transformer layer on out_embeddings: norm + attention + residual, norm + FFN + residual.
 * vision_attention leaves its result in scratch + P*D*3 + P*P and vision_ffn in
 * scratch + P*hidden*2; `normed` is P*D floats of workspace. */
static void encoder_layer(float *out_embeddings, float *normed, float *scratch,
                          const VisionConfig *cfg, const VisionWeights *w, int l) {
    int P = cfg->num_patches;
    int D = cfg->embed_dim;

    norm_rows(normed, out_embeddings, w->rms_att_weight[l], P, D);
    vision_attention(normed, cfg, w, l, scratch);
    add_residual(out_embeddings, scratch + P * D * 3 + P * P, P, D);

    norm_rows(normed, out_embeddings, w->rms_ffn_weight[l], P, D);
    vision_ffn(normed, cfg, w, l, scratch);
    add_residual(out_embeddings, scratch + P * cfg->hidden_dim * 2, P, D);
}

void vision_encoder_forward(float *out_embeddings, const float *patches, const VisionConfig *cfg,
                            const VisionWeights *w, ThreadPool *tp) {
    (void)tp; // Single threaded for simple implementation
    int P = cfg->num_patches;
    int D = cfg->embed_dim;

    embed_patches(out_embeddings, patches, cfg, w);

    size_t scratch_size = 0;
    tn_size_mul3(P, cfg->hidden_dim, 4, &scratch_size);
    /* size_t arithmetic throughout: int products of patch counts and widths could overflow before
     * the conversion (CodeQL "multiplication result converted to larger type"). */
    const size_t pd   = (size_t)P * (size_t)D;
    const size_t need = pd * 3 + (size_t)P * (size_t)P + pd;
    if (scratch_size < need) scratch_size = need;
    float *scratch = (float *)tn_aligned_alloc(scratch_size * sizeof(float), 64);
    float *normed  = (float *)tn_aligned_alloc(pd * sizeof(float), 64);

    if (!scratch || !normed) {
        if (scratch) tn_aligned_free(scratch);
        if (normed) tn_aligned_free(normed);
        return;
    }

    for (int l = 0; l < cfg->n_layers; l++)
        encoder_layer(out_embeddings, normed, scratch, cfg, w, l);

    // Final norm
    norm_rows(out_embeddings, out_embeddings, w->rms_final_weight, P, D);

    tn_aligned_free(scratch);
    tn_aligned_free(normed);
}
