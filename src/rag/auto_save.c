#include "rag/auto_save.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "memory/aligned_alloc.h"
#include "rag/similarity.h"

/* 1 when an existing entry is at least AUTO_SAVE_DEDUP_THRESHOLD similar to `vec`. */
static int is_duplicate(const VectorDB *db, const float *vec) {
    const float *existing = vector_db_embeddings(db);
    for (int i = 0; i < db->num_entries; i++) {
        float sim = rag_cosine_similarity(vec, existing + (size_t)i * db->embed_dim, db->embed_dim);
        if (sim >= AUTO_SAVE_DEDUP_THRESHOLD) return 1;
    }
    return 0;
}

static int args_ok(const char *text, const VectorDB *db, const Config *cfg,
                   const TransformerWeights *w, const Embedder *emb, const Tokenizer *tok) {
    return text && db && cfg && w && emb && tok;
}

int auto_save_memory(const char *text, VectorDB *db, const Config *cfg, const TransformerWeights *w,
                     Embedder *emb, Tokenizer *tok, ThreadPool *tp) {
    if (!args_ok(text, db, cfg, w, emb, tok)) return -1;
    if (db->num_entries >= VRDB_MAX_ENTRIES) return -1;

    /* Generate embedding for new text */
    float *new_vec = (float *)tn_aligned_calloc((size_t)emb->embed_dim, sizeof(float), 64);
    if (!new_vec) return -1;

    int result = -1;
    if (embedder_generate(emb, new_vec, text, cfg, w, tok, tp) > 0) {
        /* Deduplication: skip when any existing entry is too similar; else store it. */
        if (is_duplicate(db, new_vec))
            result = 1;
        else if (vector_db_store(db, new_vec, text) == TN_OK)
            result = 0;
    }
    tn_aligned_free(new_vec);
    return result;
}
