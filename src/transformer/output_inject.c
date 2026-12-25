#include "transformer/output_inject.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "transformer/forward.h"

/* Encodes untrusted text into tokens[0..max): its control-token strings stay plain text
 * (2026-10-22, prompt-injection defence). Returns the token count, or -1 on failure. */
static int encode_untrusted(Tokenizer *tok, const char *text, int *tokens, int max) {
    char *safe = tokenizer_neutralize_control(tok, text);
    if (!safe) return -1;
    int n = tokenizer_encode(tok, safe, strlen(safe), tokens, max);
    free(safe);
    return n;
}

int inject_text_into_kv(const char *text, const Config *cfg, const TransformerWeights *w,
                        RunState *s, Tokenizer *tok, ThreadPool *tp) {
    if (!text || !cfg) return -1;
    if (!w || !s || !tok) return -1;

    /* Heuristic max tokens for the injected text */
    const int MAX_INJECT = 4096;
    int *tokens          = (int *)calloc(MAX_INJECT, sizeof(int));
    if (!tokens) return -1;

    int n = encode_untrusted(tok, text, tokens, MAX_INJECT);
    if (n < 0) {
        free(tokens);
        return -1;
    }

    for (int i = 0; i < n; i++) {
        if (s->current_pos >= cfg->seq_len) {
            /* Can't inject beyond sequence length */
            free(tokens);
            return -2;
        }
        /* Run forward pass for the token in the current_pos to populate KV */
        (void)transformer_forward(tokens[i], s->current_pos, cfg, w, s, NULL, tp);
        s->current_pos++;
    }

    free(tokens);
    return n;
}
