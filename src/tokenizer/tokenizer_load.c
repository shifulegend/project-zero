#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/platform.h"
#include "tokenizer/tokenizer.h"

/*
 * Portable context-aware sort for vocabulary indices.
 * NEW-01 fix: eliminates the non-reentrant g_vocab_ptr global.
 * Uses quicksort with median-of-three pivot + insertion sort for small
 * partitions. Fully reentrant — vocab pointer is passed as a parameter.
 */
static void swap_int(int *a, int *b) {
    int tmp = *a;
    *a      = *b;
    *b      = tmp;
}

static void vocab_insertion_sort(int *arr, int n, char **vocab) {
    for (int i = 1; i < n; i++) {
        int key = arr[i];
        int j   = i - 1;
        while (j >= 0 && strcmp(vocab[arr[j]], vocab[key]) > 0) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

static void vocab_quicksort(int *arr, int n, char **vocab) {
    while (n > 16) {
        /* Median-of-three pivot selection */
        int mid = n / 2;
        if (strcmp(vocab[arr[0]], vocab[arr[mid]]) > 0) swap_int(&arr[0], &arr[mid]);
        if (strcmp(vocab[arr[0]], vocab[arr[n - 1]]) > 0) swap_int(&arr[0], &arr[n - 1]);
        if (strcmp(vocab[arr[mid]], vocab[arr[n - 1]]) > 0) swap_int(&arr[mid], &arr[n - 1]);
        swap_int(&arr[mid], &arr[n - 2]);
        int pivot = arr[n - 2];

        int i = 0, j = n - 2;
        for (;;) {
            while (strcmp(vocab[arr[++i]], vocab[pivot]) < 0) {
            }
            while (strcmp(vocab[arr[--j]], vocab[pivot]) > 0) {
            }
            if (i >= j) break;
            swap_int(&arr[i], &arr[j]);
        }
        swap_int(&arr[i], &arr[n - 2]);

        /* Recurse on smaller partition, iterate on larger (tail-call optimization) */
        if (i < n - i - 1) {
            vocab_quicksort(arr, i, vocab);
            arr += i + 1;
            n -= i + 1;
        } else {
            vocab_quicksort(arr + i + 1, n - i - 1, vocab);
            n = i;
        }
    }
    vocab_insertion_sort(arr, n, vocab);
}

static void build_sorted_index(Tokenizer *t) {
    for (int i = 0; i < t->vocab_size; i++) {
        t->sorted_vocab_indices[i] = i;
    }
    vocab_quicksort(t->sorted_vocab_indices, t->vocab_size, t->vocab);
    t->sorted = 1;
}

int tokenizer_find_id(const Tokenizer *t, const char *str) {
    if (!t->sorted || !t->sorted_vocab_indices || !str) return -1;
    int lo = 0, hi = t->vocab_size - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        int idx = t->sorted_vocab_indices[mid];
        int cmp = strcmp(t->vocab[idx], str);
        if (cmp == 0) return idx;
        if (cmp < 0)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1;
}

/* vocab_size and max_token_len, range-checked. */
static TernaryError read_bin_header(FILE *fp, Tokenizer *t) {
    if (fread(&t->vocab_size, sizeof(int), 1, fp) != 1) return TN_ERR_TOKENIZER_LOAD;
    if (fread(&t->max_token_len, sizeof(int), 1, fp) != 1) return TN_ERR_TOKENIZER_LOAD;
    if (t->vocab_size <= 0 || t->vocab_size > 1000000) return TN_ERR_TOKENIZER_LOAD;
    if (t->max_token_len <= 0 || t->max_token_len > 4096) return TN_ERR_TOKENIZER_LOAD;
    return TN_OK;
}

/* Allocates the three per-token arrays; frees what it made on failure. */
static TernaryError alloc_bin_arrays(Tokenizer *t) {
    t->vocab = (char **)calloc((size_t)t->vocab_size, sizeof(char *));
    if (!t->vocab) return TN_ERR_OOM;
    t->vocab_scores         = (float *)calloc((size_t)t->vocab_size, sizeof(float));
    t->sorted_vocab_indices = (int *)calloc((size_t)t->vocab_size, sizeof(int));
    if (t->vocab_scores && t->sorted_vocab_indices) return TN_OK;
    tokenizer_free(t);
    return TN_ERR_OOM;
}

/* One token: score(float) len(int) bytes(char[len]). */
static TernaryError read_bin_token(FILE *fp, Tokenizer *t, int i) {
    float score;
    int len;
    if (fread(&score, sizeof(float), 1, fp) != 1) return TN_ERR_TOKENIZER_LOAD;
    if (fread(&len, sizeof(int), 1, fp) != 1) return TN_ERR_TOKENIZER_LOAD;
    if (len < 0 || len > t->max_token_len) return TN_ERR_TOKENIZER_LOAD;

    t->vocab_scores[i] = score;
    t->vocab[i]        = (char *)malloc((size_t)len + 1);
    if (!t->vocab[i]) return TN_ERR_OOM;
    if (len > 0 && fread(t->vocab[i], 1, (size_t)len, fp) != (size_t)len)
        return TN_ERR_TOKENIZER_LOAD;
    t->vocab[i][len] = '\0';
    return TN_OK;
}

/* Header, arrays and every token; the tokenizer is freed on any failure after the header. */
static TernaryError read_bin_vocab(FILE *fp, Tokenizer *t) {
    TernaryError err = read_bin_header(fp, t);
    if (err != TN_OK) return err;
    err = alloc_bin_arrays(t);
    if (err != TN_OK) return err;
    for (int i = 0; i < t->vocab_size; i++) {
        err = read_bin_token(fp, t, i);
        if (err != TN_OK) {
            tokenizer_free(t);
            return err;
        }
    }
    return TN_OK;
}

/* The first of `names` that is in the vocabulary, or -1. */
static int first_known_id(const Tokenizer *t, const char *const *names) {
    for (int k = 0; names[k]; k++) {
        int id = tokenizer_find_id(t, names[k]);
        if (id >= 0) return id;
    }
    return -1;
}

/* ── Derive BOS/EOS token IDs from vocabulary contents ──────────────────
 * Scan the vocabulary for known BOS/EOS token strings and record their
 * actual indices. This replaces any hardcoded numeric fallbacks.
 *
 * MODULARITY RULE: The tokenizer NEVER sets chat_template. That is model
 * metadata, not tokenizer metadata. Chat templates are set by:
 *   1. tokenizer_gguf.c  — reads "tokenizer.chat_template" from the GGUF
 *   2. main.c patch      — copies GGUF chat_template into an external .bin
 *                          tokenizer when both are provided together
 * This ensures base models (e.g. BitNet) are never wrongly given an
 * instruct chat template just because their BPE vocab contains control
 * tokens from the same family as an instruct model.
 * ─────────────────────────────────────────────────────────────────────── */
static void derive_special_ids(Tokenizer *t) {
    /* BOS candidates and the primary EOS candidates — first match wins */
    static const char *const BOS_CANDIDATES[] = {"<|begin_of_text|>", "<s>", "<bos>", NULL};
    static const char *const EOS_PRIMARY[]    = {
        "<|eot_id|>", "<|end_of_text|>", "<|im_end|>",    "</s>",
        "<eos>",      "[EOS]",           "<|endoftext|>", NULL};
    if (t->bos_token_id < 0) t->bos_token_id = first_known_id(t, BOS_CANDIDATES);
    if (t->eos_token_id < 0) t->eos_token_id = first_known_id(t, EOS_PRIMARY);
}

TernaryError tokenizer_load(Tokenizer *t, const char *path) {
    memset(t, 0, sizeof(*t));
    t->add_bos_token = 1; /* legacy .bin tokenizers: the engine always prepended BOS */
    /* sentinel -1 means "not found yet"; memset alone sets these to 0 which is a valid token ID */
    t->bos_token_id = -1;
    t->eos_token_id = -1;

    FILE *fp = fopen(path, "rb");
    TN_CHECK(fp != NULL, TN_ERR_TOKENIZER_LOAD);
    TernaryError err = read_bin_vocab(fp, t);
    fclose(fp);
    if (err != TN_OK) return err;

    /* Build sorted index for binary search during encoding */
    build_sorted_index(t);
    derive_special_ids(t);

    /* ── Populate eos_list (no metadata in a .bin vocab: names only) ─────── */
    tokenizer_collect_eog(t, &t->eos_token_id, 1, 0);

    return TN_OK;
}

static void eog_add(Tokenizer *t, int id) {
    if (id < 0 || id >= t->vocab_size || t->n_eos >= TN_TOKENIZER_MAX_EOG) return;
    for (int i = 0; i < t->n_eos; i++)
        if (t->eos_list[i] == id) return;
    t->eos_list[t->n_eos++] = id;
}

void tokenizer_collect_eog(Tokenizer *t, const int *ids, int n_ids, int require_special) {
    /* llama.cpp llama_vocab::impl::load end-of-generation names, plus the
     * EOS spellings this engine always stopped on. No numeric ids here. */
    static const char *const EOG_NAMES[] = {"<|eot_id|>",
                                            "<|end_of_text|>",
                                            "<|im_end|>",
                                            "<|endoftext|>",
                                            "<|end|>",
                                            "<end_of_turn>",
                                            "<|eom_id|>",
                                            "<EOT>",
                                            "_<EOT>",
                                            "</s>",
                                            "<eos>",
                                            "[EOS]",
                                            "<end_of_utterance>",
                                            NULL};
    t->n_eos                             = 0;
    for (int i = 0; ids && i < n_ids; i++) eog_add(t, ids[i]);
    for (int k = 0; EOG_NAMES[k]; k++) {
        int id = tokenizer_find_id(t, EOG_NAMES[k]);
        if (id < 0) continue;
        if (require_special) {
            int special = 0;
            for (int j = 0; j < t->n_special && !special; j++)
                special = (t->special_token_ids[j] == id);
            if (!special) continue;
        }
        eog_add(t, id);
    }
}

/* Whether generating special entry i ends a chat turn: a CONTROL token the template never writes,
 * or the BOS token (written through the template's bos_token variable, so "used" even when its text
 * is absent; generating it still means a new sequence starts). */
static int special_ends_turn(const Tokenizer *t, int i, const char *chat_template) {
    int id = t->special_token_ids[i];
    if (!t->special_is_control[i] || id < 0 || id >= t->vocab_size) return 0;
    if (id == t->bos_token_id && t->bos_token_id != t->eos_token_id) return 1;
    return strstr(chat_template, t->special_tokens[i]) == NULL;
}

unsigned char *tokenizer_chat_stops_new(const Tokenizer *t, const char *chat_template) {
    if (!t || !chat_template || !chat_template[0]) return NULL;
    if (!t->special_is_control || t->vocab_size <= 0) return NULL;
    unsigned char *m = (unsigned char *)calloc((size_t)t->vocab_size, 1);
    if (!m) return NULL; /* falls back to the declared EOG set */
    for (int i = 0; i < t->n_special; i++)
        if (special_ends_turn(t, i, chat_template)) m[t->special_token_ids[i]] = 1;
    return m;
}

int tokenizer_is_eog(const Tokenizer *t, int id, const unsigned char *chat_stops) {
    if (!t || id < 0) return 0;
    if (id == t->eos_token_id) return 1;
    for (int i = 0; i < t->n_eos; i++)
        if (t->eos_list[i] == id) return 1;
    return chat_stops && id < t->vocab_size && chat_stops[id];
}

void tokenizer_free(Tokenizer *t) {
    if (t->vocab) {
        for (int i = 0; i < t->vocab_size; i++) {
            free(t->vocab[i]);
        }
        free(t->vocab);
    }
    free(t->vocab_scores);
    free(t->sorted_vocab_indices);
    free(t->chat_template);
    if (t->special_tokens) {
        for (int i = 0; i < t->n_special; i++) free(t->special_tokens[i]);
        free(t->special_tokens);
    }
    free(t->special_token_ids);
    free(t->special_is_control);
    memset(t, 0, sizeof(*t));
}
