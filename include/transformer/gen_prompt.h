#ifndef TN_GEN_PROMPT_H
#define TN_GEN_PROMPT_H

#include "transformer/gen_session.h"

/* Renders and tokenizes the prompt into g->prompt.tokens / g->prompt.n_tokens (chat template with
 * history, system prompt and assistant prefix, or raw prompt with BOS). Sets g->req.chat_stops.
 * Returns 0, or -1 when there is nothing to generate. */
int gen_session_build_prompt(GenSession *g, const char *prompt);

/* The chat prompt cut where the image goes: `head` (text before it, template BOS included) and
 * `tail` (text after it, up to and including the assistant prefix). */
typedef struct {
    char *head;
    char *tail;
} PromptSplit;

/* Renders the prompt of `gp` / `prompt` with the image in message gp->image_at (1-based) and splits
 * it there. A template with typed content parts writes its own image marker (whatever it is:
 * found by rendering with and without the image part); one without gets the image at the start of
 * the message text. Returns 0 (strings in `out`, free with prompt_split_free), or -1 when there is
 * nothing to split (no template, raw prompt, tools, no image message). */
int gen_prompt_split_image(const Tokenizer *tok, const GenerationParams *gp, const char *prompt,
                           PromptSplit *out);
void prompt_split_free(PromptSplit *split);

#endif /* TN_GEN_PROMPT_H */
