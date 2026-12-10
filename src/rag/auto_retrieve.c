#include "rag/auto_retrieve.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "memory/aligned_alloc.h"
#include "rag/memory_search.h"
#include "transformer/output_inject.h"

/* Maximum size of the formatted injection string */
#define INJECT_BUF_SIZE 8192

static const char MEMORY_OPEN[]  = "\n<memory>\nRelevant context from previous conversations:\n";
static const char MEMORY_CLOSE[] = "</memory>\n";

/* Append `str` at `off`, cutting it so the text, the closing tag and the NUL fit in `cap`. */
static size_t append_clipped(char *buf, size_t cap, size_t off, const char *str) {
    size_t room = cap - 1 - (sizeof MEMORY_CLOSE - 1);
    if (off >= room) return off;
    size_t n = strlen(str);
    if (n > room - off) n = room - off;
    memcpy(buf + off, str, n);
    return off + n;
}

int auto_retrieve_keep_strong(MemoryResult *results, int n) {
    int kept = 0;
    for (int i = 0; i < n; i++)
        if (results[i].score >= AUTO_RETRIEVE_MIN_SCORE) results[kept++] = results[i];
    return kept;
}

int auto_retrieve_format(char *buf, size_t cap, const MemoryResult *results, int n) {
    if (!buf || cap < sizeof MEMORY_OPEN + sizeof MEMORY_CLOSE) return -1;
    size_t off = append_clipped(buf, cap, 0, MEMORY_OPEN);
    for (int i = 0; i < n && off + 128 < cap; i++) {
        off = append_clipped(buf, cap, off, "- ");
        off = append_clipped(buf, cap, off, results[i].text ? results[i].text : "");
        off = append_clipped(buf, cap, off, "\n");
    }
    memcpy(buf + off, MEMORY_CLOSE, sizeof MEMORY_CLOSE); /* includes the NUL */
    return (int)(off + sizeof MEMORY_CLOSE - 1);
}

/* Inject `kept` results into the KV cache; the formatted block lives only for the call. */
static int inject_results(const MemoryResult *results, int kept, const Config *cfg,
                          const TransformerWeights *w, RunState *s, Tokenizer *tok,
                          ThreadPool *tp) {
    char *buf = (char *)malloc(INJECT_BUF_SIZE);
    if (!buf) return -1;
    auto_retrieve_format(buf, INJECT_BUF_SIZE, results, kept);
    int n_injected = inject_text_into_kv(buf, cfg, w, s, tok, tp);
    free(buf);
    return n_injected;
}

static int inputs_valid(const char *prompt, const VectorDB *db, const Config *cfg,
                        const TransformerWeights *w, const RunState *s, const Embedder *emb,
                        const Tokenizer *tok) {
    return prompt && db && cfg && w && s && emb && tok;
}

int auto_retrieve_and_inject(const char *user_prompt, VectorDB *db, const Config *cfg,
                             const TransformerWeights *w, RunState *s, Embedder *emb,
                             Tokenizer *tok, ThreadPool *tp) {
    if (!inputs_valid(user_prompt, db, cfg, w, s, emb, tok)) return -1;
    /* Budget check: don't inject if too little space remains (skip silently) */
    if (cfg->seq_len - s->current_pos < AUTO_RETRIEVE_MIN_FREE_TOKENS) return 0;
    if (db->num_entries == 0) return 0;

    MemoryResult results[AUTO_RETRIEVE_TOP_N];
    int n = memory_search(db, user_prompt, cfg, w, emb, tok, tp, results, AUTO_RETRIEVE_TOP_N);
    if (n <= 0) return 0;
    /* memory_search uses a lower MEMORY_SEARCH_MIN_SCORE; re-filter strictly here */
    int kept = auto_retrieve_keep_strong(results, n);
    if (kept == 0) return 0;
    return inject_results(results, kept, cfg, w, s, tok, tp);
}
