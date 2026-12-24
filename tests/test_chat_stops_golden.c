/*
 * tests/test_chat_stops_golden.c -- tokenizer_chat_stops_new over hand-built tokenizers: special
 * lists of 0-6 entries (CONTROL or user-defined, ids inside, past the end and negative), BOS equal
 * to EOS or not or absent, a missing control array, a zero vocabulary, and templates that name
 * none, some or all of the tokens (and the empty and NULL template). The hash covers whether a
 * mask came back and every byte of it. Recorded from the function before its per-token test was
 * extracted.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/tokenizer.h"

#define EXPECTED_HASH 0x7db1cdc36f01dda9ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static const char *const TOK[]  = {"<s>", "</s>", "<|a|>", "<|b|>", "<|c|>", "<|d|>"};
static const char *const TMPL[] = {
    NULL,  "", "plain", "<|a|> x", "<|b|><|c|>", "{{ bos_token }}<s>", "<|a|><|b|><|c|><|d|></s>",
    "</s>"};
static const int IDS[] = {0, 1, 2, 3, 4, 5};

static void one(int n_special, unsigned ctl_mask, int bos, int eos, int vocab, int null_ctl,
                int id_shift, const char *tmpl) {
    Tokenizer t;
    memset(&t, 0, sizeof t);
    char *toks[6];
    int ids[6];
    unsigned char ctl[6];
    for (int i = 0; i < 6; i++) {
        toks[i] = (char *)TOK[i];
        ids[i]  = IDS[i] + id_shift;
        ctl[i]  = (ctl_mask >> i) & 1;
    }
    t.vocab_size         = vocab;
    t.n_special          = n_special;
    t.special_tokens     = toks;
    t.special_token_ids  = ids;
    t.special_is_control = null_ctl ? NULL : ctl;
    t.bos_token_id       = bos;
    t.eos_token_id       = eos;
    unsigned char *m     = tokenizer_chat_stops_new(&t, tmpl);
    int ok               = m != NULL;
    mix(&ok, sizeof ok);
    if (m) mix(m, (size_t)vocab);
    free(m);
}

static const int BOS[]   = {-1, 0, 1, 2};
static const int VOC[]   = {0, 3, 6, 8};
static const int SHIFT[] = {0, -3, 4};
#define N_TMPL (sizeof TMPL / sizeof *TMPL)

/* Every template for one tokenizer shape. */
static void all_templates(int n, unsigned c, int bos, int eos, int vocab, int shift) {
    for (size_t m = 0; m < N_TMPL; m++) one(n, c, bos, eos, vocab, 0, shift, TMPL[m]);
}

/* Every vocabulary size and id shift for one special list and BOS/EOS pair. */
static void all_vocabs(int n, unsigned c, int bos, int eos) {
    for (size_t v = 0; v < 4; v++)
        for (size_t s = 0; s < 3; s++) all_templates(n, c, bos, eos, VOC[v], SHIFT[s]);
}

/* Every BOS / EOS pair for one special list. */
static void all_bos_eos(int n, unsigned c) {
    for (size_t b = 0; b < 4; b++)
        for (size_t e = 0; e < 4; e++) all_vocabs(n, c, BOS[b], BOS[e]);
}

static void test_chat_stops_golden(void) {
    for (int n = 0; n <= 6; n++)
        for (unsigned c = 0; c < 64; c += 5) all_bos_eos(n, c);
    one(3, 63, 0, 1, 8, 1, 0, "x");
    if (getenv("STOPS_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "chat stop masks match the recorded hash");
}

int main(void) {
    printf("=== tokenizer_chat_stops_new golden ===\n");
    RUN_TEST(test_chat_stops_golden);
    TEST_SUMMARY();
}
