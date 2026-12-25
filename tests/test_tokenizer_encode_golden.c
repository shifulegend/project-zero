/*
 * tests/test_tokenizer_encode_golden.c -- tokenizer_encode over an in-memory byte-level BPE
 * vocabulary (256 GPT-2 byte tokens, merges, control and user-defined specials), in the three
 * special-token configurations (GGUF list with a control flag array, GGUF list without one, and
 * the legacy fallback list), under three pre-tokenizers, on generated texts that hit every
 * branch: plain text, specials (longest wins, partial, empty entry), neutralised control tokens
 * (placeholders), multi-byte UTF-8, and prompt_len shorter than the string. Each text is encoded
 * with several token budgets, including budgets that run out inside a special, a placeholder and
 * a plain run. The hash covers the return value and the whole output buffer (canary included).
 * Recorded from the function before it was split.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tokenizer/pretokenize.h"
#include "tokenizer/tokenizer.h"

#define EXPECTED_HASH 0x0accb541d3f1e8c5ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static unsigned long long g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

#define MAX_VOCAB 400
static char *g_vocab[MAX_VOCAB];
static float g_scores[MAX_VOCAB];
static int g_sorted[MAX_VOCAB];
static int g_n;

static int cmp_idx(const void *a, const void *b) {
    return strcmp(g_vocab[*(const int *)a], g_vocab[*(const int *)b]);
}

static int add_piece(const char *s, float score) {
    g_vocab[g_n]  = strdup(s);
    g_scores[g_n] = score;
    return g_n++;
}

/* The GPT-2 byte-to-unicode mapping, UTF-8 encoded. */
static void byte_piece(int b, char out[5]) {
    int keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    static int next;
    if (b == 0) next = 0;
    unsigned cp = keep ? (unsigned)b : 256u + (unsigned)next++;
    if (cp < 0x80) {
        out[0] = (char)cp;
        out[1] = 0;
    } else {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        out[2] = 0;
    }
}

static const char *const MERGES[] = {
    "he",
    "ll",
    "hel",
    "hell",
    "hello",
    "\xC4\xA0h",
    "\xC4\xA0he",
    "\xC4\xA0hello",
    "wo",
    "rld",
    "world",
    "\xC4\xA0world",
    "12",
    "123",
    "<|",
    "|>",
    "\xC4\x8A\xC4\x8A",
    "ab",
    "abc",
    "\xC3\xA9",
    "\xC3\xA9\xC3\xA9",
};
static const char *const SPECIALS[] = {"<|im_start|>",  "<|im_end|>", "<|user|>", "<|im",
                                       "<|endoftext|>", "<|eot_id|>", "<unk>",    ""};
#define N_MERGES ((int)(sizeof MERGES / sizeof MERGES[0]))
#define N_SPECIALS ((int)(sizeof SPECIALS / sizeof SPECIALS[0]))

static void build_vocab(void) {
    char p[5];
    for (int b = 0; b < 256; b++) {
        byte_piece(b, p);
        add_piece(p, -100.0f);
    }
    for (int i = 0; i < N_MERGES; i++) add_piece(MERGES[i], 1.0f + (float)(i % 7) * 2.5f);
    for (int i = 0; i < N_SPECIALS; i++)
        if (SPECIALS[i][0]) add_piece(SPECIALS[i], -1.0f);
    for (int i = 0; i < g_n; i++) g_sorted[i] = i;
    qsort(g_sorted, (size_t)g_n, sizeof(int), cmp_idx);
}

static int find_id(const char *s) {
    for (int i = 0; i < g_n; i++)
        if (strcmp(g_vocab[i], s) == 0) return i;
    return -1;
}

static const char *const FRAGS[] = {
    "hello",
    " hello",
    "world",
    " world",
    "he",
    "ll",
    " ",
    "  ",
    "\n",
    "\n\n",
    "12",
    "123",
    "1234",
    "ab",
    "abc",
    "abcd",
    ".",
    "?!",
    "<|im_start|>",
    "<|im_end|>",
    "<|user|>",
    "<|im_st",
    "<|im",
    "<|im>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<unk>",
    "<|",
    "|>",
    "\xC3\xA9",
    "\xC3\xA9\xC3\xA9",
    "\xE4\xB8\xAD",
    "\xF0\x9F\x98\x80",
    "x",
    "Z",
    "\t",
    "<|unknown|>",
};
#define N_FRAGS ((int)(sizeof FRAGS / sizeof FRAGS[0]))

static void gen_text(char *out, size_t cap) {
    size_t n = 0;
    int k    = (int)rnd(7);
    for (int i = 0; i < k; i++) {
        const char *f = FRAGS[rnd(N_FRAGS)];
        size_t l      = strlen(f);
        if (n + l + 1 > cap) break;
        memcpy(out + n, f, l);
        n += l;
    }
    out[n] = '\0';
}

#define CANARY (-777)
static const int BUDGETS[] = {1, 2, 3, 4, 6, 9, 15, 40, 400};

static void encode_one(Tokenizer *t, const char *text, size_t plen) {
    int buf[420];
    for (size_t bi = 0; bi < sizeof BUDGETS / sizeof BUDGETS[0]; bi++) {
        for (int i = 0; i < 420; i++) buf[i] = CANARY;
        int r = tokenizer_encode(t, text, plen, buf, BUDGETS[bi]);
        mix(&r, sizeof r);
        mix(buf, sizeof buf);
    }
}

static void run_texts(Tokenizer *t) {
    char text[256];
    for (int it = 0; it < 700; it++) {
        gen_text(text, sizeof text);
        char *neut              = tokenizer_neutralize_control(t, text);
        const char *variants[2] = {text, neut};
        for (int v = 0; v < 2; v++) {
            size_t len = strlen(variants[v]);
            encode_one(t, variants[v], len);
            if (len > 2) encode_one(t, variants[v], len - 1 - rnd(2));
        }
        free(neut);
    }
}

static void test_encode_golden(void) {
    Tokenizer t;
    memset(&t, 0, sizeof t);
    t.vocab                = g_vocab;
    t.vocab_scores         = g_scores;
    t.vocab_size           = g_n;
    t.max_token_len        = 16;
    t.sorted_vocab_indices = g_sorted;
    t.sorted               = 1;

    char *sp_str[8];
    int sp_id[8];
    unsigned char sp_ctl[8] = {1, 1, 0, 1, 1, 1, 0, 1};
    int ns                  = 0;
    for (int i = 0; i < N_SPECIALS; i++) {
        sp_str[ns] = (char *)SPECIALS[i];
        sp_id[ns]  = SPECIALS[i][0] ? find_id(SPECIALS[i]) : -1;
        ns++;
    }
    int pretoks[3] = {PRETOK_NONE, PRETOK_GPT2, PRETOK_LLAMA3};
    for (int cfg = 0; cfg < 3; cfg++) {
        for (int pt = 0; pt < 3; pt++) {
            t.pretok_type        = pretoks[pt];
            t.n_special          = cfg == 2 ? 0 : ns;
            t.special_tokens     = sp_str;
            t.special_token_ids  = sp_id;
            t.special_is_control = cfg == 0 ? sp_ctl : NULL;
            run_texts(&t);
        }
    }
    /* invalid arguments */
    int buf[4];
    int r1 = tokenizer_encode(&t, NULL, 0, buf, 4);
    int r2 = tokenizer_encode(&t, "a", 1, NULL, 4);
    int r3 = tokenizer_encode(&t, "a", 1, buf, 0);
    int r4 = tokenizer_encode(NULL, "a", 1, buf, 4);
    int r5 = tokenizer_encode(&t, "", 0, buf, 4);
    mix(&r1, sizeof r1);
    mix(&r2, sizeof r2);
    mix(&r3, sizeof r3);
    mix(&r4, sizeof r4);
    mix(&r5, sizeof r5);
    Tokenizer empty;
    memset(&empty, 0, sizeof empty);
    int r6 = tokenizer_encode(&empty, "a", 1, buf, 4);
    mix(&r6, sizeof r6);
    if (getenv("TOKENIZER_ENCODE_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "encoded tokens match the recorded hash");
}

/* A special entry without a token id used to leave tokenizer_encode looping on the same byte. */
static void test_special_without_id_terminates(void) {
    Tokenizer t;
    memset(&t, 0, sizeof t);
    char *sp_str[1]        = {(char *)"<|x|>"};
    int sp_id[1]           = {-1};
    t.vocab                = g_vocab;
    t.vocab_scores         = g_scores;
    t.vocab_size           = g_n;
    t.max_token_len        = 16;
    t.sorted_vocab_indices = g_sorted;
    t.n_special            = 1;
    t.special_tokens       = sp_str;
    t.special_token_ids    = sp_id;
    int buf[64];
    int n  = tokenizer_encode(&t, "a<|x|>b", 7, buf, 64);
    int ok = n == 5; /* a, "<|", x, "|>", b */
    for (int i = 0; i < n; i++) ok = ok && buf[i] >= 0;
    TEST_ASSERT(ok, "text with an id-less special is encoded as plain text");
}

int main(void) {
    printf("=== tokenizer_encode golden ===\n");
    build_vocab();
    RUN_TEST(test_encode_golden);
    RUN_TEST(test_special_without_id_terminates);
    TEST_SUMMARY();
}
