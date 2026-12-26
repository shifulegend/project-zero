#include "rag/similarity.h"

#include <stdlib.h>
#include <string.h>

#include "math/simd_vec_ops.h"

float rag_cosine_similarity(const float *a, const float *b, int dim) {
    /* Both vectors are pre-normalised → dot product == cosine similarity */
    return tn_vec_dot(a, b, dim);
}

/* First slot whose score `score` beats (descending list), or -1 when it is not in the top k. */
static int insert_position(const float *scores, int k, float score) {
    for (int j = 0; j < k; j++)
        if (score > scores[j]) return j;
    return -1;
}

/* Shifts the tail down one slot and drops (score, index) into `pos`. */
static void insert_at(float *scores, int *indices, int k, int pos, float score, int index) {
    for (int j = k - 1; j > pos; j--) {
        scores[j]  = scores[j - 1];
        indices[j] = indices[j - 1];
    }
    scores[pos]  = score;
    indices[pos] = index;
}

static int top_k_args_ok(const float *query, const float *embeddings, int n_entries, int dim, int k,
                         const int *out_indices, const float *out_scores) {
    return query && embeddings && n_entries > 0 && dim > 0 && k > 0 && out_indices && out_scores;
}

/* Simple insertion-sort into a fixed-size top-k array (descending by score).
 * O(n·k) — fine for k ≤ 10 and n ≤ 100K. */
int rag_find_top_k(const float *query, const float *embeddings, int n_entries, int dim, int k,
                   int *out_indices, float *out_scores) {
    if (!top_k_args_ok(query, embeddings, n_entries, dim, k, out_indices, out_scores)) return 0;

    /* Clamp k to available entries */
    if (k > n_entries) k = n_entries;

    /* Initialise with -2 (below any valid cosine similarity) */
    for (int i = 0; i < k; i++) {
        out_scores[i]  = -2.0f;
        out_indices[i] = -1;
    }

    int filled = 0; /* how many slots actually have a real value */
    for (int i = 0; i < n_entries; i++) {
        float score = rag_cosine_similarity(query, embeddings + (size_t)i * dim, dim);
        int pos     = insert_position(out_scores, k, score);
        if (pos < 0) continue; /* not in top-k */
        insert_at(out_scores, out_indices, k, pos, score, i);
        if (filled < k) filled++;
    }
    return filled;
}
