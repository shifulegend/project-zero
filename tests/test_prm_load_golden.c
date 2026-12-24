/*
 * tests/test_prm_load_golden.c -- prm_load without a model file. The source file is included here
 * (its public names renamed), and the four calls that touch a file or a vocabulary are stubs:
 * the GGUF load answers from a script (ok, or an error code), the tokenizer load likewise, and
 * the encoder maps the good and bad strings to scripted first tokens (none, equal, different).
 * Over every combination of load result, tokenizer result, format, good and bad strings (absent,
 * empty, custom, default) and context length, the return code, what the judge holds afterwards
 * (loaded flag, format text, token ids, KV record) and which stub calls were made (frees on the
 * failure paths) are hashed; NULL arguments too. Recorded from prm_load before it was split.
 * PZ_GOLDEN_PRINT=1 prints the hash.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "reasoning/prm.h"
#include "runtime/model_load.h"
#include "test_harness.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/forward.h"

#define EXPECTED_HASH 0xc82f9bdb4229ec8aull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_i(long long v) {
    mix(&v, sizeof v);
}

static int g_load_err, g_tok_err, g_mode; /* scripts */
static int g_loads, g_tok_loads, g_tok_frees, g_model_frees, g_encodes;
static RunState g_state;

static TernaryError stub_load_gguf_model(LoadedModel *out, const char *path, bool is_primary,
                                         int max_seq_len, ThreadPool *tp, bool a, const void *kv) {
    (void)path, (void)is_primary, (void)tp, (void)a, (void)kv;
    g_loads++;
    if (g_load_err) return (TernaryError)g_load_err;
    memset(&g_state, 0, sizeof g_state);
    g_state.max_seq_len = max_seq_len;
    out->state          = &g_state;
    return TN_OK;
}

static TernaryError stub_tokenizer_load(Tokenizer *t, const GGUFHeader *hdr) {
    (void)t, (void)hdr;
    g_tok_loads++;
    return (TernaryError)g_tok_err;
}

static void stub_tokenizer_free(Tokenizer *t) {
    (void)t;
    g_tok_frees++;
}

static void stub_loaded_model_free(LoadedModel *m) {
    (void)m;
    g_model_frees++;
}

/* The first token of a string: scripted by mode (0 distinct, 1 equal, 2 none for "bad"). */
static int stub_tokenizer_encode(Tokenizer *t, const char *text, size_t len, int *tokens, int cap) {
    (void)t, (void)len, (void)cap;
    g_encodes++;
    if (!text[0]) return 0; /* an empty string has no first token */
    int is_bad = strstr(text, "bad") || strcmp(text, PRM_DEFAULT_BAD) == 0;
    if (g_mode == 2 && is_bad) return 0;
    if (g_mode == 3 && !is_bad) return 0;
    tokens[0] = (g_mode == 1) ? 9 : (is_bad ? 4 : 5);
    return 1;
}

#define load_gguf_model stub_load_gguf_model
#define tokenizer_load_from_gguf stub_tokenizer_load
#define tokenizer_free stub_tokenizer_free
#define loaded_model_free stub_loaded_model_free
#define tokenizer_encode stub_tokenizer_encode
void under_test_prm_free(PrmModel *pm); /* the renamed header declaration */
#define prm_format under_test_prm_format
#define prm_score_from_logits under_test_prm_score_from_logits
#define prm_load under_test_prm_load
#define prm_free under_test_prm_free
#define prm_score under_test_prm_score
#include "../src/reasoning/prm.c"

static void one(const char *path, const char *fmt, const char *good, const char *bad, int seq) {
    PrmModel pm;
    memset(&pm, 0x5a, sizeof pm);
    g_loads = g_tok_loads = g_tok_frees = g_model_frees = g_encodes = 0;
    int rc = under_test_prm_load(&pm, path, fmt, good, bad, seq, (ThreadPool *)&g_state, NULL);
    mix_i(rc);
    mix_i(g_loads), mix_i(g_tok_loads), mix_i(g_tok_frees), mix_i(g_model_frees), mix_i(g_encodes);
    mix_i(pm.loaded), mix_i(pm.good_id), mix_i(pm.bad_id), mix_i(pm.n_prev);
    mix_i(pm.format != NULL), mix_i(pm.prev != NULL), mix_i(pm.tp != NULL);
    if (pm.loaded && pm.format) mix(pm.format, strlen(pm.format) + 1);
    if (rc == TN_OK) under_test_prm_free(&pm);
    mix_i(pm.loaded), mix_i(pm.format != NULL);
}

static void strings(int mode, int load_err, int tok_err) {
    static const char *const FMTS[]  = {NULL, "", "Q:{question} S:{steps}"};
    static const char *const GOODS[] = {NULL, "", "good"};
    static const char *const BADS[]  = {NULL, "", "bad"};
    g_mode                           = mode;
    g_load_err                       = load_err;
    g_tok_err                        = tok_err;
    for (int f = 0; f < 3; f++)
        for (int g = 0; g < 3; g++)
            for (int b = 0; b < 3; b++) one("judge.gguf", FMTS[f], GOODS[g], BADS[b], 64 + 32 * f);
}

static void test_all(void) {
    int lerrs[] = {0, TN_ERR_INVALID_ARGS, TN_ERR_FILE_OPEN};
    int terrs[] = {0, TN_ERR_INVALID_ARGS};
    for (int mode = 0; mode < 4; mode++)
        for (int l = 0; l < 3; l++)
            for (int t = 0; t < 2; t++) strings(mode, lerrs[l], terrs[t]);
    g_mode = g_load_err = g_tok_err = 0;
    mix_i(under_test_prm_load(NULL, "x", NULL, NULL, NULL, 8, NULL, NULL));
    PrmModel pm;
    mix_i(under_test_prm_load(&pm, NULL, NULL, NULL, NULL, 8, NULL, NULL));
    if (getenv("PZ_GOLDEN_PRINT"))
        fprintf(stderr, "hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "prm_load matches the recorded hash");
}

int main(void) {
    printf("=== prm_load golden ===\n");
    RUN_TEST(test_all);
    TEST_SUMMARY();
}
