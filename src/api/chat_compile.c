/*
 * Phase 21 — OpenAI-Compatible API Layer
 * src/api/chat_compile.c
 *
 * Compiles a ChatRequest (array of {role, content} messages) into a single
 * prompt string suitable for the inference engine.
 *
 * Template formats supported
 * ──────────────────────────
 *  CHAT_TMPL_CHATML   — <|im_start|>role\ncontent<|im_end|>
 *  CHAT_TMPL_LLAMA3   — <|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>
 *  CHAT_TMPL_DEEPSEEK — <｜begin▁of▁sentence｜>...<｜end▁of▁sentence｜>
 *  CHAT_TMPL_MISTRAL  — [INST] ... [/INST]
 *  CHAT_TMPL_RAW      — Concatenate role: content\n (fallback)
 *
 * When the tokenizer already carries a Jinja2 chat_template string (GGUF
 * models), the inference engine calls chat_template_apply() directly and
 * this module is bypassed.  This module is used only when the tokenizer
 * has no embedded template.
 */

#include "api/chat_compile.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tokenizer/tokenizer.h"

/* ── Snprintf helper: append to a buffer, tracking remaining space ───────── */
static int buf_append(char *dst, size_t *off, size_t cap, const char *src) {
    if (!src) return 1;
    size_t rem = (cap > *off) ? (cap - *off) : 0;
    if (rem == 0) return 0;
    size_t n = strlen(src);
    if (n >= rem) n = rem - 1;
    memcpy(dst + *off, src, n);
    *off += n;
    dst[*off] = '\0';
    return (n > 0 || strlen(src) == 0);
}

/* ── Format detectors (heuristic based on model name) ────────────────────── */
static const struct {
    const char *needle;
    ChatTemplateType type;
} DETECT_MARKERS[] = {
    {"llama-3", CHAT_TMPL_LLAMA3},    {"llama3", CHAT_TMPL_LLAMA3},
    {"Llama-3", CHAT_TMPL_LLAMA3},    {"Llama3", CHAT_TMPL_LLAMA3},
    {"mistral", CHAT_TMPL_MISTRAL},   {"Mistral", CHAT_TMPL_MISTRAL},
    {"mixtral", CHAT_TMPL_MISTRAL},   {"Mixtral", CHAT_TMPL_MISTRAL},
    {"deepseek", CHAT_TMPL_DEEPSEEK}, {"DeepSeek", CHAT_TMPL_DEEPSEEK},
};

ChatTemplateType chat_template_detect(const char *model_name) {
    if (!model_name || model_name[0] == '\0') return CHAT_TMPL_CHATML;
    for (size_t i = 0; i < sizeof DETECT_MARKERS / sizeof DETECT_MARKERS[0]; i++)
        if (strstr(model_name, DETECT_MARKERS[i].needle)) return DETECT_MARKERS[i].type;
    /* Default: ChatML (Qwen, SmolLM, BitNet, etc.) */
    return CHAT_TMPL_CHATML;
}

/* Appends a, b and c in order; stops at the first that does not fit (NULL parts are skipped). */
static int append3(char *out, size_t *off, size_t cap, const char *a, const char *b,
                   const char *c) {
    return buf_append(out, off, cap, a) && buf_append(out, off, cap, b) &&
           buf_append(out, off, cap, c);
}

/* ── ChatML template ─────────────────────────────────────────────────────── */
static TernaryError compile_chatml(const ChatRequest *req, char *out, size_t cap) {
    size_t off = 0;
    for (int i = 0; i < req->num_messages; i++) {
        const ChatMessage *m = &req->messages[i];
        if (!m->content) continue;
        char header[128];
        snprintf(header, sizeof(header), "<|im_start|>%s\n", m->role);
        if (!buf_append(out, &off, cap, header)) return TN_ERR_OOM;
        if (!buf_append(out, &off, cap, m->content)) return TN_ERR_OOM;
        if (!buf_append(out, &off, cap, "<|im_end|>\n")) return TN_ERR_OOM;
    }
    if (!buf_append(out, &off, cap, "<|im_start|>assistant\n")) return TN_ERR_OOM;
    return TN_OK;
}

/* ── Llama-3 template ────────────────────────────────────────────────────── */
static TernaryError compile_llama3(const ChatRequest *req, char *out, size_t cap) {
    size_t off = 0;
    if (!buf_append(out, &off, cap, "<|begin_of_text|>")) return TN_ERR_OOM;
    for (int i = 0; i < req->num_messages; i++) {
        const ChatMessage *m = &req->messages[i];
        if (!m->content) continue;
        char header[256];
        snprintf(header, sizeof(header), "<|start_header_id|>%s<|end_header_id|>\n\n", m->role);
        if (!buf_append(out, &off, cap, header)) return TN_ERR_OOM;
        if (!buf_append(out, &off, cap, m->content)) return TN_ERR_OOM;
        if (!buf_append(out, &off, cap, "<|eot_id|>")) return TN_ERR_OOM;
    }
    if (!buf_append(out, &off, cap, "<|start_header_id|>assistant<|end_header_id|>\n\n"))
        return TN_ERR_OOM;
    return TN_OK;
}

/* ── DeepSeek template ───────────────────────────────────────────────────── */
/* DeepSeek V2/R1 uses <｜begin▁of▁sentence｜> as BOS.
 * Encoded as literal UTF-8 bytes to avoid invalid hex escape warnings. */
static const char DEEPSEEK_BOS[] = "<\xef\xbd\x9c"
                                   "begin\xe2\x96\x81"
                                   "of\xe2\x96\x81"
                                   "sentence\xef\xbd\x9c>";
static const char DEEPSEEK_EOS[] = "<\xef\xbd\x9c"
                                   "end\xe2\x96\x81"
                                   "of\xe2\x96\x81"
                                   "sentence\xef\xbd\x9c>";

static int deepseek_message(const ChatMessage *m, char *out, size_t *off, size_t cap) {
    if (strcmp(m->role, "user") == 0) return append3(out, off, cap, "User: ", m->content, "\n\n");
    if (strcmp(m->role, "assistant") == 0)
        return append3(out, off, cap, "Assistant: ", m->content, DEEPSEEK_EOS);
    return append3(out, off, cap, m->content, "\n\n", NULL); /* system */
}

static TernaryError compile_deepseek(const ChatRequest *req, char *out, size_t cap) {
    size_t off = 0;
    if (!buf_append(out, &off, cap, DEEPSEEK_BOS)) return TN_ERR_OOM;
    for (int i = 0; i < req->num_messages; i++) {
        const ChatMessage *m = &req->messages[i];
        if (!m->content) continue;
        if (!deepseek_message(m, out, &off, cap)) return TN_ERR_OOM;
    }
    if (!buf_append(out, &off, cap, "Assistant:")) return TN_ERR_OOM;
    return TN_OK;
}

/* ── Mistral [INST] template ─────────────────────────────────────────────── */
/* System messages: prepend to first user message in real Mistral; here they are left out. */
static int mistral_message(const ChatMessage *m, char *out, size_t *off, size_t cap) {
    if (strcmp(m->role, "user") == 0)
        return append3(out, off, cap, "[INST] ", m->content, " [/INST]");
    if (strcmp(m->role, "assistant") == 0) return append3(out, off, cap, " ", m->content, "</s>");
    return 1;
}

static TernaryError compile_mistral(const ChatRequest *req, char *out, size_t cap) {
    size_t off = 0;
    if (!buf_append(out, &off, cap, "<s>")) return TN_ERR_OOM;
    for (int i = 0; i < req->num_messages; i++) {
        const ChatMessage *m = &req->messages[i];
        if (!m->content) continue;
        if (!mistral_message(m, out, &off, cap)) return TN_ERR_OOM;
    }
    return TN_OK;
}

/* ── Raw fallback ────────────────────────────────────────────────────────── */
static TernaryError compile_raw(const ChatRequest *req, char *out, size_t cap) {
    size_t off = 0;
    for (int i = 0; i < req->num_messages; i++) {
        const ChatMessage *m = &req->messages[i];
        if (!m->content) continue;
        char header[64];
        snprintf(header, sizeof(header), "%s: ", m->role);
        if (!buf_append(out, &off, cap, header)) return TN_ERR_OOM;
        if (!buf_append(out, &off, cap, m->content)) return TN_ERR_OOM;
        if (!buf_append(out, &off, cap, "\n")) return TN_ERR_OOM;
    }
    /* Generation prompt, so a base model continues as the assistant
     * (2026-10-18: previously absent — the model just continued the user turn). */
    if (!buf_append(out, &off, cap, "assistant:")) return TN_ERR_OOM;
    return TN_OK;
}

/* ── Public API ──────────────────────────────────────────────────────────── */

TernaryError chat_compile_prompt(const ChatRequest *req, ChatTemplateType tmpl, char *out,
                                 size_t cap) {
    if (!req || !out || cap == 0) return TN_ERR_INVALID_ARGS;
    out[0] = '\0';
    switch (tmpl) {
        case CHAT_TMPL_CHATML:
            return compile_chatml(req, out, cap);
        case CHAT_TMPL_LLAMA3:
            return compile_llama3(req, out, cap);
        case CHAT_TMPL_DEEPSEEK:
            return compile_deepseek(req, out, cap);
        case CHAT_TMPL_MISTRAL:
            return compile_mistral(req, out, cap);
        case CHAT_TMPL_RAW:
            return compile_raw(req, out, cap);
        default:
            return compile_chatml(req, out, cap);
    }
}

/* ── Vocabulary-driven format choice ─────────────────────────────────────── */

ChatTemplateType chat_template_detect_vocab(const Tokenizer *t) {
    if (!t) return CHAT_TMPL_RAW;
    if (tokenizer_find_id(t, "<|im_start|>") >= 0 && tokenizer_find_id(t, "<|im_end|>") >= 0)
        return CHAT_TMPL_CHATML;
    if (tokenizer_find_id(t, "<|start_header_id|>") >= 0) return CHAT_TMPL_LLAMA3;
    if (tokenizer_find_id(t, "[INST]") >= 0) return CHAT_TMPL_MISTRAL;
    return CHAT_TMPL_RAW;
}

int chat_template_parse(const char *name) {
    if (!name || strcmp(name, "auto") == 0) return -1;
    if (strcmp(name, "chatml") == 0) return CHAT_TMPL_CHATML;
    if (strcmp(name, "llama3") == 0) return CHAT_TMPL_LLAMA3;
    if (strcmp(name, "deepseek") == 0) return CHAT_TMPL_DEEPSEEK;
    if (strcmp(name, "mistral") == 0) return CHAT_TMPL_MISTRAL;
    if (strcmp(name, "plain") == 0) return CHAT_TMPL_RAW;
    return -2;
}

const char *chat_template_name(ChatTemplateType t) {
    switch (t) {
        case CHAT_TMPL_CHATML:
            return "chatml";
        case CHAT_TMPL_LLAMA3:
            return "llama3";
        case CHAT_TMPL_DEEPSEEK:
            return "deepseek";
        case CHAT_TMPL_MISTRAL:
            return "mistral";
        case CHAT_TMPL_RAW:
            return "plain";
        default:
            return "chatml";
    }
}
