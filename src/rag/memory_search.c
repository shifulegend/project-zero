#include "rag/memory_search.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "memory/aligned_alloc.h"
#include "rag/similarity.h"

int memory_search_clamp_k(int max_results, int num_entries) {
    int k = max_results;
    if (k > MEMORY_SEARCH_MAX_K) k = MEMORY_SEARCH_MAX_K;
    if (k > num_entries) k = num_entries;
    return k;
}

int memory_search_fill(const VectorDB *db, const int *indices, const float *scores, int found,
                       int max_results, MemoryResult *results) {
    int n_results = 0;
    for (int i = 0; i < found && n_results < max_results; i++) {
        if (scores[i] < MEMORY_SEARCH_MIN_SCORE) continue;
        results[n_results].text  = vector_db_text(db, indices[i]);
        results[n_results].score = scores[i];
        n_results++;
    }
    return n_results;
}

/* Top-`k` search of `query_vec` against the database, filtered into `results`; -1 when the
 * scratch arrays cannot be allocated. */
static int search_top_k(const VectorDB *db, const float *query_vec, int k, int max_results,
                        MemoryResult *results) {
    int *top_indices  = (int *)malloc((size_t)k * sizeof(int));
    float *top_scores = (float *)malloc((size_t)k * sizeof(float));
    int n_results     = -1;
    if (top_indices && top_scores) {
        int found = rag_find_top_k(query_vec, vector_db_embeddings(db), db->num_entries,
                                   db->embed_dim, k, top_indices, top_scores);
        n_results = memory_search_fill(db, top_indices, top_scores, found, max_results, results);
    }
    free(top_indices);
    free(top_scores);
    return n_results;
}

static int args_valid(const VectorDB *db, const char *query_text, const Config *cfg,
                      const TransformerWeights *w, const Embedder *emb, const Tokenizer *tok,
                      const MemoryResult *results) {
    return db && query_text && cfg && w && emb && tok && results;
}

int memory_search(VectorDB *db, const char *query_text, const Config *cfg,
                  const TransformerWeights *w, Embedder *emb, Tokenizer *tok, ThreadPool *tp,
                  MemoryResult *results, int max_results) {
    if (!args_valid(db, query_text, cfg, w, emb, tok, results)) return -1;
    if (db->num_entries == 0) return 0;
    int k = memory_search_clamp_k(max_results, db->num_entries);
    if (k <= 0) return k < 0 ? -1 : 0; /* nothing asked for; negative is a caller error */

    float *query_vec = (float *)tn_aligned_calloc((size_t)emb->embed_dim, sizeof(float), 64);
    if (!query_vec) return -1;
    int n_results = -1;
    if (embedder_generate(emb, query_vec, query_text, cfg, w, tok, tp) > 0)
        n_results = search_top_k(db, query_vec, k, max_results, results);
    tn_aligned_free(query_vec);
    return n_results;
}
