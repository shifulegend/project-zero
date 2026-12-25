#include "runtime/prompt_store.h"

#include <stdlib.h>
#include <string.h>

void prompt_store_init(PromptStore *ps, size_t budget_bytes, int min_tokens) {
    if (!ps) return;
    memset(ps, 0, sizeof(*ps));
    ps->budget_bytes = budget_bytes;
    ps->min_tokens   = min_tokens > 0 ? min_tokens : 1;
}

static void entry_free(PromptStoreEntry *e) {
    free(e->tokens);
    free(e->k);
    free(e->v);
    memset(e, 0, sizeof(*e));
}

static void remove_at(PromptStore *ps, int i) {
    ps->bytes_used -= ps->entries[i].bytes;
    entry_free(&ps->entries[i]);
    ps->entries[i] = ps->entries[ps->n - 1];
    ps->n--;
}

void prompt_store_clear(PromptStore *ps) {
    if (!ps) return;
    while (ps->n > 0) remove_at(ps, ps->n - 1);
}

void prompt_store_free(PromptStore *ps) {
    if (!ps) return;
    prompt_store_clear(ps);
    free(ps->entries);
    ps->entries = NULL;
    ps->cap     = 0;
}

int prompt_store_supported(const MoEConfig *mc) {
    return !(mc && (mc->mla.enabled || moe_is_recurrent(mc) || mc->has_qk_norm));
}

static int kv_heads(const Config *cfg) {
    return cfg->n_kv_heads > 0 ? cfg->n_kv_heads : cfg->n_heads;
}

size_t prompt_store_bytes_per_token(const Config *cfg) {
    if (!cfg) return 0;
    return (size_t)cfg->n_layers * (size_t)kv_heads(cfg) * (size_t)config_head_dim(cfg) * 2u *
           sizeof(float);
}

/* Packs positions [0, len) of every [layer][kv_head] row into a snapshot. */
static void snapshot_kv(const Config *cfg, int max_seq, const float *cache_k, const float *cache_v,
                        float *snap_k, float *snap_v, int len) {
    int nh = kv_heads(cfg), hd = config_head_dim(cfg);
    size_t row = (size_t)len * hd;
    for (int l = 0; l < cfg->n_layers; l++) {
        for (int h = 0; h < nh; h++) {
            size_t off  = KV_CACHE_IDX(l, h, 0, 0, nh, max_seq, hd);
            size_t soff = ((size_t)l * nh + h) * row;
            memcpy(snap_k + soff, cache_k + off, row * sizeof(float));
            memcpy(snap_v + soff, cache_v + off, row * sizeof(float));
        }
    }
}

static int lcp(const int *a, int na, const int *b, int nb) {
    int lim = na < nb ? na : nb, i = 0;
    while (i < lim && a[i] == b[i]) i++;
    return i;
}

/* The stored entry sharing the longest prefix with tokens, longer than min_len; its index (or -1)
 * and the shared length in *len_out. */
static int best_prefix_entry(const PromptStore *ps, const int *tokens, int n, int min_len,
                             int *len_out) {
    int best = -1, best_len = min_len;
    for (int i = 0; i < ps->n; i++) {
        int m = lcp(ps->entries[i].tokens, ps->entries[i].len, tokens, n);
        if (m > best_len) {
            best_len = m;
            best     = i;
        }
    }
    *len_out = best_len;
    return best;
}

/* Copy the first `len` positions of every [layer][head] K/V row of entry e into the run state.
 * The snapshot is packed for e->len positions. */
static void restore_kv_rows(const PromptStoreEntry *e, const Config *cfg, RunState *s, int len) {
    int nh = kv_heads(cfg), hd = config_head_dim(cfg);
    for (int l = 0; l < cfg->n_layers; l++) {
        for (int h = 0; h < nh; h++) {
            size_t off  = KV_CACHE_IDX(l, h, 0, 0, nh, s->max_seq_len, hd);
            size_t soff = ((size_t)l * nh + h) * (size_t)e->len * hd;
            memcpy(s->key_cache + off, e->k + soff, (size_t)len * hd * sizeof(float));
            memcpy(s->value_cache + off, e->v + soff, (size_t)len * hd * sizeof(float));
        }
    }
}

/* Whether a restore can be attempted: a store with a budget and every argument present. */
static int restore_possible(const PromptStore *ps, const Config *cfg, const RunState *s,
                            const PrefixCache *live, const int *tokens) {
    return ps && ps->budget_bytes != 0 && cfg && s && live && live->tokens && tokens;
}

int prompt_store_restore(PromptStore *ps, const Config *cfg, RunState *s, PrefixCache *live,
                         const int *tokens, int n, int live_match) {
    if (!restore_possible(ps, cfg, s, live, tokens)) return live_match;
    int best_len;
    int best = best_prefix_entry(ps, tokens, n, live_match, &best_len);
    if (best < 0) {
        ps->misses++;
        return live_match;
    }
    if (best_len > s->max_seq_len || best_len > live->capacity) return live_match;

    PromptStoreEntry *e = &ps->entries[best];
    restore_kv_rows(e, cfg, s, best_len);
    memcpy(live->tokens, e->tokens, (size_t)best_len * sizeof(int));
    live->n      = best_len;
    e->last_used = ++ps->clock;
    ps->hits++;
    return best_len;
}

static int evict_lru(PromptStore *ps) {
    if (ps->n == 0) return 0;
    int victim = 0;
    for (int i = 1; i < ps->n; i++)
        if (ps->entries[i].last_used < ps->entries[victim].last_used) victim = i;
    remove_at(ps, victim);
    ps->evictions++;
    return 1;
}

/* Whether a sequence of `len` tokens may be stored at all (store on, long enough, fits the
 * context and the budget); the bytes it would take are returned in *bytes. */
static int save_admissible(const PromptStore *ps, const Config *cfg, const RunState *s,
                           const PrefixCache *live, size_t *bytes) {
    if (!ps || ps->budget_bytes == 0 || !cfg) return 0;
    if (!s || !live || !live->tokens) return 0;
    int len = live->n;
    if (len < ps->min_tokens || len > s->max_seq_len) return 0;
    *bytes = (size_t)len * prompt_store_bytes_per_token(cfg) + (size_t)len * sizeof(int);
    return *bytes <= ps->budget_bytes;
}

/* Drops entries this sequence supersedes (same conversation, shorter). Returns 1, after marking it
 * used, if an identical or longer entry already covers the sequence (nothing to save). */
static int supersede_or_dedupe(PromptStore *ps, const PrefixCache *live) {
    int len = live->n;
    for (int i = 0; i < ps->n;) {
        PromptStoreEntry *e = &ps->entries[i];
        int m               = lcp(e->tokens, e->len, live->tokens, len);
        if (m == len && e->len >= len) {
            e->last_used = ++ps->clock;
            return 1;
        }
        if (m == e->len) {
            remove_at(ps, i);
            continue;
        }
        i++;
    }
    return 0;
}

/* Room for one more entry; false if the table cannot grow. */
static int ensure_capacity(PromptStore *ps) {
    if (ps->n < ps->cap) return 1;
    int nc               = ps->cap ? ps->cap * 2 : 8;
    PromptStoreEntry *ne = (PromptStoreEntry *)realloc(ps->entries, (size_t)nc * sizeof(*ne));
    if (!ne) return 0;
    ps->entries = ne;
    ps->cap     = nc;
    return 1;
}

/* Copies the sequence and its K/V rows into *e; false (and nothing owned) on allocation failure. */
static int build_entry(PromptStoreEntry *e, const Config *cfg, const RunState *s,
                       const PrefixCache *live) {
    int len = live->n;
    memset(e, 0, sizeof(*e));
    size_t kv_floats = (size_t)len * (prompt_store_bytes_per_token(cfg) / (2u * sizeof(float)));
    e->tokens        = (int *)malloc((size_t)len * sizeof(int));
    e->k             = (float *)malloc(kv_floats * sizeof(float));
    e->v             = (float *)malloc(kv_floats * sizeof(float));
    if (!e->tokens || !e->k || !e->v) {
        entry_free(e);
        return 0;
    }
    memcpy(e->tokens, live->tokens, (size_t)len * sizeof(int));
    snapshot_kv(cfg, s->max_seq_len, s->key_cache, s->value_cache, e->k, e->v, len);
    return 1;
}

void prompt_store_save(PromptStore *ps, const Config *cfg, const RunState *s,
                       const PrefixCache *live) {
    size_t bytes;
    if (!save_admissible(ps, cfg, s, live, &bytes)) return;
    if (supersede_or_dedupe(ps, live)) return;
    while (ps->bytes_used + bytes > ps->budget_bytes && evict_lru(ps)) {
    }
    if (!ensure_capacity(ps)) return;

    PromptStoreEntry e;
    if (!build_entry(&e, cfg, s, live)) return;
    e.len                = live->n;
    e.bytes              = bytes;
    e.last_used          = ++ps->clock;
    ps->entries[ps->n++] = e;
    ps->bytes_used += bytes;
}
