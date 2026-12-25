#ifndef TN_BPE_SEGMENT_H
#define TN_BPE_SEGMENT_H

#include <stddef.h>

#include "tokenizer/tokenizer.h"

/* Binary search for a token string in the sorted vocabulary. The token id, or -1 when absent. */
int tokenizer_vocab_lookup(const Tokenizer *t, const char *str);

/* Byte-level BPE encoder for a plain text segment (no special tokens): the GPT-2 byte map, then
 * merges by score. The token count written to `tokens`, or -1 when max_tokens is too small or
 * memory ran out. */
int tokenizer_encode_bpe_segment(Tokenizer *t, const char *text, size_t prompt_len, int *tokens,
                                 int max_tokens);

#endif /* TN_BPE_SEGMENT_H */
