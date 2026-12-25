/* qwen35_lora.c — LoRA corrections on a Qwen3.5/3.6 full-attention layer (see the header). */
#include "transformer/qwen35_lora.h"

#include "core/lora.h"
#include "math/lora_matmul.h"
#include "math/prism_fold.h"

void q35_lora_qkv(RunState *s, const TransformerWeights *w, int layer, int dim, int q_width,
                  int kv_width, float *q_full, float *k_buf, float *v_buf, ThreadPool *tp) {
    const LoRAWeights *lw = s->active_lora;
    if (!lw) return;
    prism_site_unapply(w->q35.prism, PRISM_SITE_ATTN_IN, s->xb, dim);
    lora_apply(q_full, s->xb, lora_mod(lw->q, layer), dim, q_width, tp);
    lora_apply(k_buf, s->xb, lora_mod(lw->k, layer), dim, kv_width, tp);
    lora_apply(v_buf, s->xb, lora_mod(lw->v, layer), dim, kv_width, tp);
}

void q35_lora_o(RunState *s, const TransformerWeights *w, int layer, int dim, int o_width,
                float *attn_concat, ThreadPool *tp) {
    const LoRAWeights *lw = s->active_lora;
    if (!lw) return;
    prism_site_unapply(w->q35.prism, PRISM_SITE_WO, attn_concat, o_width);
    lora_apply(s->xb, attn_concat, lora_mod(lw->o, layer), o_width, dim, tp);
}
