#ifndef TN_GEN_PARAMS_H
#define TN_GEN_PARAMS_H

/*
 * gen_params.h — every per-request generation knob in one value.
 *
 * Filled from CLI flags (main.c), from server-side defaults + the JSON
 * request (src/api/), or from the web UI (which only talks to the API).
 * Nothing here is a compile-time constant: defaults are documented in
 * gen_params_default() and every field is overridable per request.
 */

#include <stdbool.h>

#include "kv_cache/prefix_cache.h"
#include "runtime/prompt_store.h"
#include "sampling/sampler_chain.h"
#include "sampling/schema_grammar.h"
#include "sampling/watermark.h"

#define GEN_MAX_STOP 8

typedef enum {
    GEN_FINISH_STOP = 0,  /* EOS or a stop sequence */
    GEN_FINISH_LENGTH,    /* max_tokens or context length reached */
    GEN_FINISH_CANCELLED, /* the token callback asked to stop */
    GEN_FINISH_ERROR      /* template/tokenization failure, nothing generated */
} GenFinishReason;

/* Filled by generate_ex() when GenerationParams.stats is non-NULL. */
typedef struct {
    int prompt_tokens;
    int completion_tokens;
    int cached_tokens; /* prompt tokens reused from the prefix cache */
    GenFinishReason finish_reason;
    double tokens_per_sec; /* 0 when fewer than 2 tokens */
    /* Sum of log p(token) over emitted tokens under the raw model
     * distribution; only filled when GenerationParams.compute_logprobs. */
    double sum_logprob;
    bool hit_eos; /* ended on an end-of-generation token (vs a stop string) */
} GenerationStats;

/* The one-line throughput report ("[gen] 42.75 tok/s (46 tokens)") on the log stream. */
void gen_log_throughput(double tok_per_sec, int tokens);

/* "stop" | "length" | "cancelled" | "error" — OpenAI finish_reason strings. */
const char *gen_finish_reason_str(GenFinishReason r);

typedef struct {
    int max_tokens;
    SamplerSettings sampler;
    long long seed;                /* < 0 = time-based (non-reproducible) */
    bool json_mode;                /* Phase 20 grammar-constrained JSON   */
    const JsonSchema *json_schema; /* with json_mode: the schema the JSON must validate against
                                    * (borrowed; NULL = any JSON object or array) */
    bool ignore_eos;               /* --ignore-eos / "ignore_eos": EOS logits masked, so
                                      generation runs to max_tokens (benchmarks) */
    bool raw_prompt;               /* --raw-prompt: feed the prompt verbatim (BOS + text),
                                      skipping the model's embedded chat template */
    WatermarkConfig watermark;     /* Phase 33, disabled by default        */

    /* Conversation for chat-template models. When n_messages > 0 the GGUF
     * chat template renders this whole history (system/user/assistant
     * turns) instead of the single `prompt` argument. Borrowed pointers. */
    const char *const *roles;
    const char *const *contents;
    int n_messages;

    /* Tool use (the API's "tools"): when messages_json is set the chat template renders it, a JSON
     * array of message objects that may carry tool_calls / tool_call_id, instead of roles and
     * contents; tools_json (JSON array of tool definitions, or NULL) becomes the template's
     * `tools`. The caller has neutralised control tokens in both. Borrowed. */
    const char *messages_json;
    const char *tools_json;

    /* Image input: 1-based index into roles/contents of the message that carries the image
     * (0 = none). The caller splits the prompt there (gen_prompt_split_image), fills the KV cache
     * with head + image and hands the tail over as the prompt with continue_prompt set. */
    int image_at;
    /* The prompt is the rest of one whose head is already in the KV cache (current_pos > 0):
     * tokenized verbatim, no BOS, no template. */
    bool continue_prompt;

    /* Optional system prompt, prepended as a "system" turn when the
     * template path renders a single prompt (ignored if `roles` already
     * starts with a system message). Borrowed. */
    const char *system_prompt;

    /* Jinja chat template overriding the tokenizer's for this call (an API
     * request's "chat_template"); NULL = tok->chat_template. Borrowed. */
    const char *chat_template;

    /* Text the assistant turn already starts with: appended after the
     * rendered template (or the raw prompt) so generation continues it —
     * Phase 30 MCTS extends a partial reasoning path this way. Borrowed. */
    const char *assistant_prefix;

    /* OpenAI-style stop strings (borrowed). */
    const char *stop[GEN_MAX_STOP];
    int n_stop;

    /* Phase 21.5: KV prefix reuse across calls on the same RunState. NULL =
     * disabled (always recompute the whole prompt). Owned by the caller
     * (the API server keeps one per RunState). */
    PrefixCache *prefix_cache;
    /* Phase 26: multi-entry snapshot store consulted when the live prefix
     * cache matches less than a stored sequence. Requires prefix_cache. */
    PromptStore *prompt_store;

    /* Phase 30: accumulate GenerationStats.sum_logprob (costs one logits
     * copy + log-sum-exp per generated token; off by default). */
    bool compute_logprobs;

    /* The caller prints the "[gen] N tok/s" line itself (gen_log_throughput) once its own buffered
     * output has been flushed, so the line never lands in the middle of a word. */
    bool defer_summary;

    /* Optional out-param: token counts + why generation ended. */
    GenerationStats *stats;
} GenerationParams;

/* max_tokens 256, neutral sampler (sampler_settings_default), random seed,
 * no JSON mode, watermark disabled, no messages/system prompt/stop strings. */
void gen_params_default(GenerationParams *gp);

#endif /* TN_GEN_PARAMS_H */
