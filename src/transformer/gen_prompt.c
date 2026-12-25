/*
 * src/transformer/gen_prompt.c
 *
 * Renders and tokenizes a generation's prompt (chat template or raw), split out of gen_session.c.
 * Logic unchanged.
 */

#include "transformer/gen_prompt.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "core/debug.h"
#include "core/log.h"
#include "core/step_timing.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/template_guard.h"
#include "transformer/gen_parts.h"

/* Max messages rendered through the chat template in one call (system
 * prompt + history). Bounded so the role/content pointer arrays live on the
 * stack; 64 matches the API's CHAT_MAX_MESSAGES. */
#define GEN_MAX_TEMPLATE_MESSAGES 65

/* 2026-10-22: since untrusted text is neutralised instead of rejected, the
 * tokenizer only fails when the prompt does not fit in the context. */
static void report_encode_failure(const char *what, int seq_len) {
    TN_LOG_ERR("error",
               "[error] the %s does not fit in the model's context of %d tokens. "
               "Nothing was generated; shorten it or raise --ctx-size.\n",
               what, seq_len);
}

static int history_opens_with_system(const GenerationParams *gp) {
    return gp->n_messages > 0 && gp->roles && gp->roles[0] && strcmp(gp->roles[0], "system") == 0;
}

/* Appends the caller's history (null roles read "user", null contents ""); returns the new
 * count. */
static int append_history(const GenerationParams *gp, int n_msg, const char **roles,
                          const char **contents) {
    for (int i = 0; i < gp->n_messages && n_msg < GEN_MAX_TEMPLATE_MESSAGES; i++) {
        roles[n_msg]      = gp->roles[i] ? gp->roles[i] : "user";
        contents[n_msg++] = gp->contents[i] ? gp->contents[i] : "";
    }
    return n_msg;
}

/* The conversation to render: the caller's history when supplied, else the single prompt as one
 * user turn; an optional system prompt goes first unless the history already opens with one.
 * Returns the number of messages. */
static int template_messages(const GenerationParams *gp, const char *prompt, const char **roles,
                             const char **contents) {
    int n_msg = 0;
    if (gp->system_prompt && gp->system_prompt[0] && !history_opens_with_system(gp)) {
        roles[n_msg]      = "system";
        contents[n_msg++] = gp->system_prompt;
    }
    if (gp->n_messages > 0 && gp->roles && gp->contents)
        return append_history(gp, n_msg, roles, contents);
    roles[n_msg]      = "user";
    contents[n_msg++] = prompt;
    return n_msg;
}

/* The conversation as the template will see it: messages plus their neutralised copies. */
typedef struct {
    const char *roles[GEN_MAX_TEMPLATE_MESSAGES];
    const char *contents[GEN_MAX_TEMPLATE_MESSAGES];
    char *safe[GEN_MAX_TEMPLATE_MESSAGES];
    int n, n_safe;
} Conversation;

static void conversation_free(Conversation *c) {
    for (int i = 0; i < c->n_safe; i++) free(c->safe[i]);
}

/* Fills `c` from the history (or the single prompt). Message text is content, never chat markup:
 * a "<|im_end|>" typed by a user (or pasted from a document) must not close their turn
 * (2026-10-22, prompt-injection defence; see tokenizer.h). 0 when out of memory. */
static int conversation_build(Conversation *c, const Tokenizer *tok, const GenerationParams *gp,
                              const char *prompt) {
    c->n = template_messages(gp, prompt, c->roles, c->contents);
    for (c->n_safe = 0; c->n_safe < c->n; c->n_safe++) {
        c->safe[c->n_safe] = tokenizer_neutralize_control(tok, c->contents[c->n_safe]);
        if (!c->safe[c->n_safe]) return 0;
        c->contents[c->n_safe] = c->safe[c->n_safe];
    }
    return 1;
}

/* Renders the conversation through the template: typed parts for a template that reads them
 * (image_at = message that carries the image part, -1 for none), plain strings otherwise. */
static char *render_conversation(const char *tmpl, const Conversation *c, const char *bos_str,
                                 const char *eos_str, int image_at, int with_image_part) {
    if (!gen_template_wants_parts(tmpl))
        return chat_template_apply(tmpl, c->roles, c->contents, c->n, bos_str, eos_str, 1);
    char *json = gen_parts_messages_json(c->roles, c->contents, c->n, image_at, with_image_part);
    if (!json) return NULL;
    char *out = chat_template_apply_ex(tmpl, json, NULL, bos_str, eos_str, 1);
    free(json);
    return out;
}

/* Renders the chat template over the messages (heap string, or NULL on failure). */
static char *render_chat_template(const Tokenizer *tok, const char *chat_tmpl,
                                  const GenerationParams *gp, const char *prompt,
                                  const char *bos_str, const char *eos_str) {
    /* Tool use: the caller built the message JSON (control tokens already neutralised). */
    if (gp->messages_json)
        return chat_template_apply_ex(chat_tmpl, gp->messages_json, gp->tools_json, bos_str,
                                      eos_str, /*add_generation_prompt=*/1);
    Conversation c;
    memset(&c, 0, sizeof(c));
    int64_t t_step  = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    char *formatted = conversation_build(&c, tok, gp, prompt)
                          ? render_conversation(chat_tmpl, &c, bos_str, eos_str, -1, 0)
                          : NULL;
    conversation_free(&c);
    if (t_step) tn_step_timing_add(TN_STEP_2_BOS_INJECTION, tn_step_timing_now_ns() - t_step);
    return formatted;
}

/* Appends the assistant prefix (text the reply must start with) to the rendered prompt; frees
 * `formatted` and returns NULL when out of memory. */
static char *append_assistant_prefix(char *formatted, const char *prefix) {
    size_t fl = strlen(formatted), al = strlen(prefix);
    char *joined = (char *)realloc(formatted, fl + al + 1);
    if (!joined) {
        free(formatted);
        return NULL;
    }
    memcpy(joined + fl, prefix, al + 1);
    return joined;
}

/* The text of a special token for the template's bos_token / eos_token, "" when it has none. */
static const char *special_token_text(const Tokenizer *tok, int id) {
    return (id >= 0 && id < tok->vocab_size) ? tok->vocab[id] : "";
}

/* GGUF path: apply the model's own Jinja2 chat template. The template itself renders BOS
 * ({{ bos_token }}), so BOS must NOT be prepended manually: that would produce a double-BOS.
 * Returns the number of prompt tokens, or -1. */
static int build_chat_prompt(GenSession *g, const char *chat_tmpl, const char *prompt) {
    const Config *cfg          = g->model.cfg;
    const GenerationParams *gp = g->req.gp;
    Tokenizer *tok             = g->model.tok;
    const char *bos_str        = special_token_text(tok, tok->bos_token_id);
    const char *eos_str        = special_token_text(tok, tok->eos_token_id);

    char *formatted = render_chat_template(tok, chat_tmpl, gp, prompt, bos_str, eos_str);
    if (!formatted) return -1;

    if (g_tn_verbose) TN_LOG_DBG("dbg", "[DBG] formatted prompt: %s\n", formatted);

    if (gp->assistant_prefix && gp->assistant_prefix[0]) {
        formatted = append_assistant_prefix(formatted, gp->assistant_prefix);
        if (!formatted) return -1;
    }

    /* A generation prompt that ends in the end-of-sequence token makes the
     * model start a new document: generation stops at 0 tokens. */
    if (tn_prompt_ends_with_token(formatted, eos_str)) tn_template_warn_eos_ending_once();

    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    int n_prompt =
        tokenizer_encode(tok, formatted, strlen(formatted), g->prompt.tokens, cfg->seq_len);
    if (t_step) tn_step_timing_add(TN_STEP_1_TOKENIZATION, tn_step_timing_now_ns() - t_step);
    free(formatted);

    if (n_prompt < 0) {
        report_encode_failure("chat-formatted prompt", cfg->seq_len);
        return -1;
    }
    return n_prompt;
}

/* The BOS id a raw prompt starts with, -1 for none. 2026-10-19: honours
 * tokenizer.ggml.add_bos_token: Qwen/SmolLM GGUFs say false, and llama.cpp feeds them no BOS. */
static int raw_bos_id(const Config *cfg, const Tokenizer *tok, const GenerationParams *gp) {
    if (gp->continue_prompt || !tok->add_bos_token) return -1; /* a continuation has its head */
    if (cfg->bos_token_id > 0) return cfg->bos_token_id;
    return tok->bos_token_id >= 0 ? tok->bos_token_id : -1;
}

/* Legacy path / --raw-prompt: raw prompt + manual BOS. 2026-10-19: honours
 * tokenizer.ggml.add_bos_token: Qwen/SmolLM GGUFs say false, and llama.cpp feeds them no BOS.
 * Returns the number of prompt tokens, or -1. */
static int build_raw_prompt(GenSession *g, const char *prompt) {
    const Config *cfg          = g->model.cfg;
    const GenerationParams *gp = g->req.gp;
    Tokenizer *tok             = g->model.tok;
    int n_prompt               = 0;
    int bos                    = raw_bos_id(cfg, tok, gp);
    if (bos >= 0) {
        int64_t t_step               = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        g->prompt.tokens[n_prompt++] = bos;
        if (t_step) tn_step_timing_add(TN_STEP_2_BOS_INJECTION, tn_step_timing_now_ns() - t_step);
    }

    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    int n_encoded  = tokenizer_encode(tok, prompt, strlen(prompt), &g->prompt.tokens[n_prompt],
                                      cfg->seq_len - n_prompt);
    if (t_step) tn_step_timing_add(TN_STEP_1_TOKENIZATION, tn_step_timing_now_ns() - t_step);
    if (n_encoded < 0) {
        report_encode_failure("prompt", cfg->seq_len);
        return -1;
    }
    n_prompt += n_encoded;
    if (gp->assistant_prefix && gp->assistant_prefix[0]) {
        int n_more = tokenizer_encode(tok, gp->assistant_prefix, strlen(gp->assistant_prefix),
                                      &g->prompt.tokens[n_prompt], cfg->seq_len - n_prompt);
        if (n_more < 0) {
            report_encode_failure("assistant prefix", cfg->seq_len);
            return -1;
        }
        n_prompt += n_more;
    }
    return n_prompt;
}

/* Stands where the image goes when the template has no marker of its own; no text can hold it
 * (conversation_strip_slot removes it from the messages first). */
#define IMAGE_SLOT '\x01'

/* Takes the slot byte out of the neutralised message copies. */
static void conversation_strip_slot(Conversation *c) {
    for (int i = 0; i < c->n_safe; i++) {
        char *w = c->safe[i];
        for (const char *r = c->safe[i]; *r; r++)
            if (*r != IMAGE_SLOT) *w++ = *r;
        *w = '\0';
    }
}

/* Length of the common prefix of a and b (at most m bytes). */
static size_t common_prefix(const char *a, const char *b, size_t m) {
    size_t p = 0;
    while (p < m && a[p] == b[p]) p++;
    return p;
}

/* Length of the common suffix of a and b (at most m bytes). */
static size_t common_suffix(const char *a, size_t la, const char *b, size_t lb, size_t m) {
    size_t s = 0;
    while (s < m && a[la - 1 - s] == b[lb - 1 - s]) s++;
    return s;
}

static int is_utf8_continuation(char c) {
    return ((unsigned char)c & 0xC0) == 0x80;
}

/* Splits rendering `a` (the image part present) from `b` (absent) around what only `a` holds: the
 * template's own image marker, wherever and however it writes it. 0 when they do not differ. */
static int split_by_difference(const char *a, const char *b, PromptSplit *out) {
    size_t la = strlen(a), lb = strlen(b), m = la < lb ? la : lb;
    size_t p = common_prefix(a, b, m);
    size_t s = common_suffix(a, la, b, lb, m - p);
    if (la == p + s) return 0;
    while (p > 0 && is_utf8_continuation(a[p])) p--; /* never cut a UTF-8 character */
    size_t tail = la - s;
    while (tail < la && is_utf8_continuation(a[tail])) tail++;
    out->head = (char *)malloc(p + 1);
    out->tail = strdup(a + tail);
    if (!out->head || !out->tail) return -1;
    memcpy(out->head, a, p);
    out->head[p] = '\0';
    return 1;
}

/* The template has no image marker: the slot byte goes in front of the image message's text. */
static int split_at_slot(const char *tmpl, Conversation *c, int idx, const char *bos,
                         const char *eos, PromptSplit *out) {
    conversation_strip_slot(c);
    size_t len = strlen(c->contents[idx]);
    char *with = (char *)malloc(len + 2);
    if (!with) return -1;
    with[0] = IMAGE_SLOT;
    memcpy(with + 1, c->contents[idx], len + 1);
    c->contents[idx] = with;
    char *r          = render_conversation(tmpl, c, bos, eos, -1, 0);
    free(with);
    char *at = r ? strchr(r, IMAGE_SLOT) : NULL;
    if (at) {
        *at       = '\0';
        out->head = strdup(r);
        out->tail = strdup(at + 1);
    }
    free(r);
    return (at && out->head && out->tail) ? 1 : -1;
}

/* Index of the image message among the rendered ones (the system prompt may have been added). */
static int image_index(const Conversation *c, const GenerationParams *gp) {
    int idx = gp->n_messages > 0 ? c->n - gp->n_messages + gp->image_at - 1 : c->n - 1;
    return idx >= 0 && idx < c->n ? idx : -1;
}

/* Heap strings of the assistant prefix glued onto the tail. 0 on out of memory. */
static int tail_add_assistant_prefix(PromptSplit *out, const GenerationParams *gp) {
    if (!gp->assistant_prefix || !gp->assistant_prefix[0]) return 1;
    out->tail = append_assistant_prefix(out->tail, gp->assistant_prefix);
    return out->tail != NULL;
}

/* Cuts the rendered conversation at the image of message `idx`: the marker a typed-parts template
 * writes itself, else the slot byte. 1 on success, -1 on failure. */
static int split_conversation(const char *tmpl, Conversation *c, int idx, const char *bos,
                              const char *eos, PromptSplit *out) {
    int rc = 0;
    if (gen_template_wants_parts(tmpl)) {
        char *with    = render_conversation(tmpl, c, bos, eos, idx, 1);
        char *without = render_conversation(tmpl, c, bos, eos, idx, 0);
        if (with && without) rc = split_by_difference(with, without, out);
        free(with);
        free(without);
    }
    return rc == 0 ? split_at_slot(tmpl, c, idx, bos, eos, out) : rc;
}

/* 1 when `gp` / `tmpl` describe a prompt that has an image message to cut at. */
static int splittable(const char *tmpl, const GenerationParams *gp) {
    if (!tmpl || gp->image_at <= 0) return 0;
    return !gp->raw_prompt && !gp->messages_json;
}

int gen_prompt_split_image(const Tokenizer *tok, const GenerationParams *gp, const char *prompt,
                           PromptSplit *out) {
    memset(out, 0, sizeof(*out));
    const char *tmpl =
        (gp->chat_template && gp->chat_template[0]) ? gp->chat_template : tok->chat_template;
    if (!splittable(tmpl, gp)) return -1;
    const char *bos = special_token_text(tok, tok->bos_token_id);
    const char *eos = special_token_text(tok, tok->eos_token_id);
    Conversation c;
    memset(&c, 0, sizeof(c));
    int idx = -1, rc = -1;
    if (conversation_build(&c, tok, gp, prompt) && (idx = image_index(&c, gp)) >= 0)
        rc = split_conversation(tmpl, &c, idx, bos, eos, out);
    conversation_free(&c);
    if (rc == 1 && tail_add_assistant_prefix(out, gp)) return 0;
    prompt_split_free(out);
    return -1;
}

void prompt_split_free(PromptSplit *split) {
    free(split->head);
    free(split->tail);
    split->head = split->tail = NULL;
}

int gen_session_build_prompt(GenSession *g, const char *prompt) {
    const GenerationParams *gp = g->req.gp;
    Tokenizer *tok             = g->model.tok;

    /* A request's own template (API "chat_template") wins over the model's. */
    const char *chat_tmpl =
        (gp->chat_template && gp->chat_template[0]) ? gp->chat_template : tok->chat_template;
    /* Chat mode ends a turn at any CONTROL token the template never writes
     * (Falcon3's ">>UNUSED_1<<"); raw prompts keep the declared EOG set. The
     * set belongs to this session, so concurrent sessions never share it. */
    g->req.chat_stops =
        tokenizer_chat_stops_new(tok, (chat_tmpl && !gp->raw_prompt) ? chat_tmpl : NULL);
    g->sampling.json_fsm.chat_stops = g->req.chat_stops;

    /* A continuation is the rest of a prompt whose head is already in the KV cache: tokenized as is
     * (no BOS, no template) but still a chat turn, so the chat stops stay. */
    int n_prompt = (chat_tmpl && !gp->raw_prompt && !gp->continue_prompt)
                       ? build_chat_prompt(g, chat_tmpl, prompt)
                       : build_raw_prompt(g, prompt);
    if (n_prompt < 0) return -1;
    g->prompt.n_tokens = n_prompt;
    return 0;
}
