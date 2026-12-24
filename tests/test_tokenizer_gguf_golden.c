/*
 * tests/test_tokenizer_gguf_golden.c -- tokenizer_load_from_gguf over generated GGUF images: BPE
 * ("gpt2") and SentencePiece ("llama") vocabularies of 1 to 400 tokens with duplicate and empty
 * strings, token types 0-6 (so the special-token list is built, and grows past its first 128
 * entries), merges that name existing, missing and duplicated tokens, scores of the right and the
 * wrong length, an absent or non-integer token_type array, BOS/EOS ids and add_bos_token present
 * or not, a chat template, and an unknown `pre` name. The hash covers the result code and every
 * Tokenizer field the loader fills (vocab, scores, sorted index, special lists, ids, EOG list,
 * pre-tokenizer, template) and the encoding of a few strings. Recorded from the loader before
 * find_vocab_token and collect_special_tokens were split.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/gguf_reader.h"
#include "test_harness.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"

#define EXPECTED_HASH 0x16a84a3db243a5a4ull
#define CAP (1 << 16)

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

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

typedef struct {
    uint8_t b[CAP];
    size_t n;
    uint64_t n_kv;
} Img;

static void put(Img *im, const void *p, size_t n) {
    if (im->n + n <= CAP) memcpy(im->b + im->n, p, n);
    im->n += n;
}
static void put_u32(Img *im, uint32_t v) {
    put(im, &v, 4);
}
static void put_u64(Img *im, uint64_t v) {
    put(im, &v, 8);
}
static void put_str(Img *im, const char *s) {
    put_u64(im, strlen(s));
    put(im, s, strlen(s));
}
static void key(Img *im, const char *k, uint32_t type) {
    put_str(im, k);
    put_u32(im, type);
    im->n_kv++;
}
static void kv_str(Img *im, const char *k, const char *v) {
    key(im, k, 8);
    put_str(im, v);
}
static void kv_u32(Img *im, const char *k, uint32_t v) {
    key(im, k, 4);
    put_u32(im, v);
}
static void kv_bool(Img *im, const char *k, int v) {
    key(im, k, 7);
    uint8_t b = (uint8_t)v;
    put(im, &b, 1);
}

static const char *const PIECES[] = {
    "a",          "b",     "ab", "c",  "abc",  "▁", "▁a",  "<s>",    "</s>", "<|im_start|>",
    "<|im_end|>", "<unk>", "",   "bc", "Ġthe", "Ġ", "the", "<0x41>", "x",    "xy"};
#define NP (sizeof PIECES / sizeof *PIECES)

static const char *piece(unsigned i, char *buf, size_t cap) {
    if (i < NP) return PIECES[i];
    snprintf(buf, cap, "<|tok%u|>", i);
    return buf;
}

static void put_tokens(Img *im, unsigned n) {
    key(im, "tokenizer.ggml.tokens", 9);
    put_u32(im, 8);
    put_u64(im, n);
    char buf[32];
    for (unsigned i = 0; i < n; i++) put_str(im, piece(rnd(3) ? i % (NP + 8) : rnd(NP), buf, 32));
}

static void put_types(Img *im, unsigned n, int elem, int all_special) {
    key(im, "tokenizer.ggml.token_type", 9);
    put_u32(im, (uint32_t)elem);
    put_u64(im, n);
    for (unsigned i = 0; i < n; i++) put_u32(im, all_special ? 3 + rnd(2) : rnd(7));
}

static void put_scores(Img *im, unsigned count) {
    key(im, "tokenizer.ggml.scores", 9);
    put_u32(im, 6);
    put_u64(im, count);
    for (unsigned i = 0; i < count; i++) {
        float f = (float)rnd(100) - 50.0f;
        put(im, &f, 4);
    }
}

static void put_merges(Img *im, unsigned n) {
    static const char *const M[] = {"a b",  "ab c",    "b c",  "x y",   "Ġ the",
                                    "a  b", "nospace", "a bc", "ab ab", "q r"};
    key(im, "tokenizer.ggml.merges", 9);
    put_u32(im, 8);
    put_u64(im, n);
    for (unsigned i = 0; i < n; i++) put_str(im, M[rnd(sizeof M / sizeof *M)]);
}

/* Encode into 64 slots with a sentinel after them; hash the count, the ids and the sentinel. */
static void encode_hash(Tokenizer *t, const char *text, size_t len) {
    int ids[65];
    ids[64] = 0x5eed;
    int cnt = tokenizer_encode(t, text, len, ids, 64);
    mix_i(cnt);
    for (int j = 0; j < cnt && j < 64; j++) mix_i(ids[j]);
    mix_i(ids[64]);
}

static void load_and_hash(const uint8_t *bytes, size_t n) {
    uint8_t *copy = (uint8_t *)malloc(n);
    memcpy(copy, bytes, n);
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof *h);
    mix_i(gguf_read_header(h, copy, n));
    Tokenizer t;
    memset(&t, 0, sizeof t);
    TernaryError rc = tokenizer_load_from_gguf(&t, h);
    mix_i(rc);
    if (rc == TN_OK) {
        mix_i(t.vocab_size);
        mix_i(t.max_token_len);
        for (int i = 0; i < t.vocab_size; i++) {
            mix(t.vocab[i], strlen(t.vocab[i]) + 1);
            mix(&t.vocab_scores[i], sizeof(float));
            mix_i(t.sorted_vocab_indices[i]);
        }
        mix_i(t.n_special);
        for (int i = 0; i < t.n_special; i++) {
            mix(t.special_tokens[i], strlen(t.special_tokens[i]) + 1);
            mix_i(t.special_token_ids[i]);
            mix_i(t.special_is_control[i]);
        }
        mix_i(t.bos_token_id);
        mix_i(t.eos_token_id);
        mix_i(t.add_bos_token);
        mix_i(t.n_eos);
        for (int i = 0; i < t.n_eos; i++) mix_i(t.eos_list[i]);
        mix_i(t.pretok_type);
        mix_i(t.chat_template != NULL);
        if (t.chat_template) mix(t.chat_template, strlen(t.chat_template) + 1);
        static const char *const TXT[] = {
            "abc",
            "the a b",
            "<|im_start|>ab<|im_end|>",
            "xyz",
            "",
            "<|im_start|><|im_end|>",
            "<s></s>x",
            "<|im_star",
            "<|tok21|>abc<|tok21|",
            "<unk>a<unk>",
            "ab<|endoftext|>c",
            "<|im_start|",
            "zzq",
            "abababababababababababababababababababababababababababababababababababab"};
        for (size_t k = 0; k < sizeof TXT / sizeof *TXT; k++) {
            size_t full = strlen(TXT[k]);
            encode_hash(&t, TXT[k], full);
            if (full > 3) encode_hash(&t, TXT[k], full - 3); /* a length shorter than the string */
        }
    }
    tokenizer_free(&t);
    gguf_header_free(h);
    free(h);
    free(copy);
}

static long g_imgs;

/* The token_type array, if this variant has one (its element type and length vary). */
static void put_type_variant(Img *im, unsigned n, int types_mode) {
    if (types_mode == 1) put_types(im, n, 5, 0);
    if (types_mode == 2) put_types(im, n, 6, 0);
    if (types_mode == 3) put_types(im, n, 5, 1);
    if (types_mode == 4) put_types(im, n / 2, 4, 0);
}

/* The optional metadata after the tokens: token types, scores (SentencePiece), merges (BPE). */
static void put_vocab_extras(Img *im, int bpe, unsigned n, int types_mode, int scores_mode,
                             unsigned n_merges) {
    put_type_variant(im, n, types_mode);
    if (!bpe && scores_mode) put_scores(im, scores_mode == 1 ? n : n + 1);
    if (bpe && n_merges) put_merges(im, n_merges);
}

/* Special-token ids, the BOS flag and the chat template, each present or not. */
static void put_ids_and_template(Img *im, unsigned n) {
    if (rnd(2)) kv_u32(im, "tokenizer.ggml.bos_token_id", rnd(n + 2));
    if (rnd(2)) kv_u32(im, "tokenizer.ggml.eos_token_id", rnd(n + 2));
    if (rnd(3) == 0) kv_u32(im, "tokenizer.ggml.eot_token_id", rnd(n + 2));
    if (rnd(3) == 0) kv_bool(im, "tokenizer.ggml.add_bos_token", (int)rnd(2));
    if (rnd(2)) kv_str(im, "tokenizer.chat_template", "{{ messages }}");
}

static void one_image(int bpe, unsigned n, int types_mode, int scores_mode, unsigned n_merges) {
    static Img im;
    im.n    = 0;
    im.n_kv = 0;
    put_u32(&im, 0x46554747u);
    put_u32(&im, 3);
    put_u64(&im, 0);
    size_t kv_pos = im.n;
    put_u64(&im, 0);
    kv_str(&im, "tokenizer.ggml.model", bpe ? "gpt2" : "llama");
    if (rnd(2)) kv_str(&im, "tokenizer.ggml.pre", rnd(2) ? "llama3" : rnd(2) ? "qwen2" : "zzz");
    put_tokens(&im, n);
    put_vocab_extras(&im, bpe, n, types_mode, scores_mode, n_merges);
    put_ids_and_template(&im, n);
    memcpy(im.b + kv_pos, &im.n_kv, 8);
    while (im.n % 32) put(&im, "\0", 1);
    put(&im, "dddddddddddddddddddddddddddddddd", 32);
    if (im.n > CAP) return;
    load_and_hash(im.b, im.n);
    g_imgs++;
}

static const unsigned SIZES[] = {1, 2, 5, 20, 60, 140, 300, 400};

/* One variant: skipped when it does not apply to the vocabulary kind. */
static void image_variant(int bpe, unsigned size, int tm, int sm, unsigned m) {
    if ((bpe && sm) || (!bpe && m)) return;
    one_image(bpe, size, tm, sm, m * 4);
}

/* Every type / score / merge variant for one vocabulary kind and size. */
static void image_variants(int bpe, unsigned size) {
    for (int tm = 0; tm <= 4; tm++)
        for (int sm = 0; sm <= 2; sm++)
            for (unsigned m = 0; m < 3; m++) image_variant(bpe, size, tm, sm, m);
}

static void test_tokenizer_gguf_golden(void) {
    for (int bpe = 0; bpe < 2; bpe++)
        for (size_t s = 0; s < sizeof SIZES / sizeof *SIZES; s++) image_variants(bpe, SIZES[s]);
    if (getenv("TOKGGUF_GOLDEN_PRINT"))
        printf("hash 0x%016llxull imgs=%ld\n", (unsigned long long)g_hash, g_imgs);
    TEST_ASSERT(g_imgs > 100, "enough images fit");
    TEST_ASSERT(g_hash == EXPECTED_HASH, "tokenizer loads match the recorded hash");
}

int main(void) {
    printf("=== tokenizer_load_from_gguf golden ===\n");
    RUN_TEST(test_tokenizer_gguf_golden);
    TEST_SUMMARY();
}
