#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/platform.h"
#include "tokenizer/bpe_segment.h"
#include "tokenizer/pretokenize.h"
#include "tokenizer/tokenizer.h"

/* Static fallback special tokens for legacy .bin tokenizers (no token_type array). */
static const struct {
    const char *str;
    int slen;
} FALLBACK_SPECIALS[] = {
    {"<|im_start|>", 12},       {"<|im_end|>", 10},
    {"<end_of_utterance>", 18}, {"<|endoftext|>", 13},
    {"<|begin_of_text|>", 17},  {"<|end_of_text|>", 15},
    {"<|eot_id|>", 10},         {"<|start_header_id|>", 19},
    {"<|end_header_id|>", 17},  {"<|finetune_right_pad_id|>", 25},
};
enum { N_FALLBACK_SPECIALS = 10 };

/* Longest entry of the model's dynamic special list (GGUF token_type) that text[pos..] starts
 * with: its length, and its id in *best_id. 0 when none. */
static size_t match_dynamic_special(const Tokenizer *t, const char *text, size_t pos,
                                    size_t text_len, int *best_id) {
    size_t best_len = 0;
    for (int i = 0; i < t->n_special; i++) {
        size_t slen = strlen(t->special_tokens[i]);
        if (slen > 0 && pos + slen <= text_len &&
            memcmp(text + pos, t->special_tokens[i], slen) == 0 && slen > best_len) {
            best_len = slen;
            *best_id = t->special_token_ids[i];
        }
    }
    return best_len;
}

/* Same for the static fallback list (.bin tokenizers); a name counts only when the vocabulary
 * has it. */
static size_t match_fallback_special(const Tokenizer *t, const char *text, size_t pos,
                                     size_t text_len, int *best_id) {
    size_t best_len = 0;
    for (int i = 0; i < N_FALLBACK_SPECIALS; i++) {
        size_t slen = (size_t)FALLBACK_SPECIALS[i].slen;
        if (pos + slen > text_len || memcmp(text + pos, FALLBACK_SPECIALS[i].str, slen) != 0)
            continue;
        int id = tokenizer_vocab_lookup(t, FALLBACK_SPECIALS[i].str);
        if (id >= 0 && slen > best_len) {
            best_len = slen;
            *best_id = id;
        }
    }
    return best_len;
}

/* Check if text[pos..] starts with any special token from the model's dynamic list
 * or the static fallback list. Returns matched length + fills *out_id.
 * Returns 0 if no match. */
static size_t match_special_token(const Tokenizer *t, const char *text, size_t pos, size_t text_len,
                                  int *out_id) {
    int best_id     = -1;
    size_t best_len = t->n_special > 0 ? match_dynamic_special(t, text, pos, text_len, &best_id)
                                       : match_fallback_special(t, text, pos, text_len, &best_id);
    if (best_len > 0 && out_id) *out_id = best_id;
    return best_len;
}

/* ── Neutralised control tokens (prompt-injection defence, 2026-10-22) ──
 * A CONTROL special token found in untrusted text is replaced by the 4-byte
 * UTF-8 encoding of U+F0000 + i, where i indexes the special list in use
 * (the GGUF list, or FALLBACK_SPECIALS for .bin tokenizers -- all control). */
#define TN_PH_BASE 0xF0000u

static int special_count(const Tokenizer *t) {
    return t->n_special > 0 ? t->n_special : N_FALLBACK_SPECIALS;
}

static const char *special_literal(const Tokenizer *t, int i) {
    return t->n_special > 0 ? t->special_tokens[i] : FALLBACK_SPECIALS[i].str;
}

static int special_is_control(const Tokenizer *t, int i) {
    return t->n_special > 0 ? (t->special_is_control ? t->special_is_control[i] : 1) : 1;
}

/* Index of the placeholder at text[pos], or -1. */
static int placeholder_at(const Tokenizer *t, const char *text, size_t pos, size_t len) {
    const unsigned char *u = (const unsigned char *)text + pos;
    if (pos + 4 > len || (u[0] != 0xF3 && u[0] != 0xF4)) return -1;
    if ((u[1] & 0xC0) != 0x80 || (u[2] & 0xC0) != 0x80 || (u[3] & 0xC0) != 0x80) return -1;
    unsigned cp = ((unsigned)(u[0] & 0x07) << 18) | ((unsigned)(u[1] & 0x3F) << 12) |
                  ((unsigned)(u[2] & 0x3F) << 6) | (unsigned)(u[3] & 0x3F);
    if (cp < TN_PH_BASE) return -1;
    unsigned i = cp - TN_PH_BASE;
    return (i < (unsigned)special_count(t) && special_is_control(t, (int)i)) ? (int)i : -1;
}

/* Longest CONTROL special at text[pos]: its length, index in *out_i. */
static size_t match_control(const Tokenizer *t, const char *text, size_t pos, size_t len,
                            int *out_i) {
    size_t best = 0;
    for (int i = 0; i < special_count(t); i++) {
        if (!special_is_control(t, i)) continue;
        const char *lit = special_literal(t, i);
        size_t l        = strlen(lit);
        if (l > best && pos + l <= len && memcmp(text + pos, lit, l) == 0) {
            best   = l;
            *out_i = i;
        }
    }
    return best;
}

char *tokenizer_neutralize_control(const Tokenizer *t, const char *text) {
    if (!text) return NULL;
    size_t len = strlen(text);
    /* A placeholder is 4 bytes and replaces at least 1, so 4x is a hard bound. */
    char *out = (char *)malloc(len * 4 + 1);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t pos = 0; pos < len;) {
        int i    = -1;
        size_t m = (t && t->vocab && text[pos] != '\0') ? match_control(t, text, pos, len, &i) : 0;
        if (m > 0 && (unsigned)i < 0x20000u - 2) {
            unsigned cp = TN_PH_BASE + (unsigned)i;
            out[o++]    = (char)(0xF0 | (cp >> 18));
            out[o++]    = (char)(0x80 | ((cp >> 12) & 0x3F));
            out[o++]    = (char)(0x80 | ((cp >> 6) & 0x3F));
            out[o++]    = (char)(0x80 | (cp & 0x3F));
            pos += m;
        } else {
            out[o++] = text[pos++];
        }
    }
    out[o] = '\0';
    return out;
}

/* Pre-tokenize (GGUF tokenizer.ggml.pre — see tokenizer/pretokenize.h), then
 * run BPE inside each fragment, as llama.cpp does. 2026-10-18: segments used
 * to be merged whole, so BPE crossed word/digit/punctuation boundaries the
 * model never saw ("?\n\n" as one token instead of "?", "\n", "\n"). */
static int tokenizer_encode_pretokenized(Tokenizer *t, const char *text, size_t len, int *tokens,
                                         int max_tokens) {
    if (t->pretok_type == PRETOK_NONE)
        return tokenizer_encode_bpe_segment(t, text, len, tokens, max_tokens);
    size_t *starts = (size_t *)malloc((len + 1) * sizeof(size_t));
    size_t *lens   = (size_t *)malloc((len + 1) * sizeof(size_t));
    if (!starts || !lens) {
        free(starts);
        free(lens);
        return -1;
    }
    int nf = pretokenize((PretokType)t->pretok_type, text, len, starts, lens, (int)(len + 1));
    int n  = 0;
    for (int i = 0; nf > 0 && i < nf; i++) {
        int k =
            tokenizer_encode_bpe_segment(t, text + starts[i], lens[i], tokens + n, max_tokens - n);
        if (k < 0) {
            n = -1;
            break;
        }
        n += k;
    }
    free(starts);
    free(lens);
    return nf < 0 ? -1 : n;
}

/* The text being encoded and the room left for its tokens. */
typedef struct {
    Tokenizer *t;
    const char *text;
    size_t len;
    int *tokens;
    int max;
} EncodeJob;

/* Pre-tokenize and encode text[from, to); returns the new token count or -1. */
static int encode_text_run(const EncodeJob *j, const char *text, size_t n, int n_tokens) {
    int k = tokenizer_encode_pretokenized(j->t, text, n, j->tokens + n_tokens, j->max - n_tokens);
    return k < 0 ? -1 : n_tokens + k;
}

/* Plain text up to the next special token or placeholder; always takes at least one byte. */
static int encode_plain_run(const EncodeJob *j, size_t *pos, int n_tokens) {
    size_t start = (*pos)++;
    while (*pos < j->len) {
        int dummy;
        if (placeholder_at(j->t, j->text, *pos, j->len) >= 0) break;
        if (match_special_token(j->t, j->text, *pos, j->len, &dummy) > 0) break;
        (*pos)++;
    }
    return encode_text_run(j, j->text + start, *pos - start, n_tokens);
}

/* One step at *pos: a placeholder, a special token or a plain run. New count, or -1. */
static int encode_step(const EncodeJob *j, size_t *pos, int n_tokens) {
    int ph = placeholder_at(j->t, j->text, *pos, j->len);
    if (ph >= 0) {
        const char *lit = special_literal(j->t, ph);
        *pos += 4;
        return encode_text_run(j, lit, strlen(lit), n_tokens);
    }
    int sp_id     = -1;
    size_t sp_len = match_special_token(j->t, j->text, *pos, j->len, &sp_id);
    if (sp_len == 0 || sp_id < 0) return encode_plain_run(j, pos, n_tokens);
    if (n_tokens >= j->max) return -1;
    j->tokens[n_tokens] = sp_id;
    *pos += sp_len;
    return n_tokens + 1;
}

int tokenizer_encode(Tokenizer *t, const char *text, size_t prompt_len, int *tokens,
                     int max_tokens) {
    if (!text || !tokens || max_tokens <= 0) return -1;
    if (!t || !t->vocab) return -1;

    /* Untrusted text is neutralised before it enters a prompt (tokenizer_neutralize_control),
     * so its control-token strings arrive as placeholders that can only become plain text.
     * Text reaching here unneutralised is trusted; an unknown "<|...|>" is ordinary text. */
    EncodeJob job = {t, text, prompt_len, tokens, max_tokens};
    int n_tokens  = 0;
    size_t pos    = 0;
    while (pos < prompt_len && n_tokens >= 0) n_tokens = encode_step(&job, &pos, n_tokens);
    return n_tokens;
}
