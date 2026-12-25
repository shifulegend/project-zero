/* Qwen3-MoE (e.g. Qwen3-30B-A3B) weight loader. */

#include <stdio.h>
#include <stdlib.h>

#include "core/fp16.h"
#include "core/log.h"
#include "core/moe_config.h"
#include "core/platform.h"
#include "math/matmul_q4k_x8.h"
#include "memory/mapped_file.h"
#include "runtime/gguf_load_util.h"
#include "runtime/gguf_loader.h"
#include "runtime/mamba_state.h"

/* ── weights_from_gguf_qwen3moe() — Qwen3-MoE (e.g. Qwen3-30B-A3B) loader ─
 *
 * Plain GQA attention (per-head QK-norm, no MLA compression) + routed MoE
 * FFN (no shared experts, no leading dense layers). head_dim is independent
 * of dim/n_heads (see MoEConfig.attn_head_dim), so wq/wo widths are q_rows-
 * based, NOT dim*dim like the generic dense loader assumes — consumed by
 * qwen3moe_attention.c's dedicated forward function, not attention.c's
 * generic GQA branch (see that file's header comment for why). */

/* Generic projection loader: F16/F32 zero-copy from mmap, other quantized
 * types dequantized to a heap F32 buffer — same 3-way dispatch as the
 * generic dense loader (this arch is not Q2_0-
 * locked like qwen35, nor Q4_K-heap-copied like deepseek2's MLA path).
 * Sets type_out[l], a per-layer, per-projection array (e.g. w->wq_type) —
 * see weights.h's incident note on why a single shared flag is wrong: the
 * same class of bug (mixed quant types across projections/layers silently
 * misdispatching to the wrong kernel) applies here too if this arch is ever
 * loaded from a mixed-precision GGUF, even though today's F16/F32-only
 * dispatch below doesn't yet have a Q4_K zero-copy branch to trigger it. */
static TernaryError load_layer_proj(const GGUFHeader *hdr, GGUFWeightStore *store, int l,
                                    const char *tname, size_t n_elems, tn_i8 **slot,
                                    int *type_out) {
    char name_buf[128];
    snprintf(name_buf, sizeof(name_buf), "blk.%d.%s", l, tname);
    const GGUFTensor *t = gguf_find_tensor(hdr, name_buf);
    if (!t) {
        TN_LOG_ERR("gguf_loader", "[gguf_loader] missing tensor '%s'\n", name_buf);
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (t->type == GGUF_TYPE_F16 || t->type == GGUF_TYPE_F32) {
        *slot     = (tn_i8 *)t->data;
        *type_out = t->type == GGUF_TYPE_F16 ? WEIGHT_TYPE_F16 : WEIGHT_TYPE_F32;
        return TN_OK;
    }
    float *f = gguf_ld_tensor_to_f32(t, n_elems, store);
    if (!f) return TN_ERR_INVALID_WEIGHTS;
    *slot     = (tn_i8 *)f;
    *type_out = WEIGHT_TYPE_F32;
    return TN_OK;
}

/* Loads the F32 norm weight named by `fmt` (blk.<l>....) into *dst; 0 when the tensor is missing.
 */
static int load_layer_norm(const GGUFHeader *hdr, GGUFWeightStore *store, const char *fmt, int l,
                           size_t n, float **dst) {
    char name[128];
    snprintf(name, sizeof(name), fmt, l);
    *dst = gguf_ld_norm_to_f32(hdr, name, n, store);
    return *dst != NULL;
}

/* Layer l's four norms: attention, FFN and the per-head Q/K norms. */
static TernaryError load_layer_norms(TransformerWeights *w, const GGUFHeader *hdr,
                                     GGUFWeightStore *store, int l, size_t dim, size_t head_dim) {
    if (!load_layer_norm(hdr, store, "blk.%d.attn_norm.weight", l, dim, &w->attn.norm[l]) ||
        !load_layer_norm(hdr, store, "blk.%d.ffn_norm.weight", l, dim, &w->ffn.norm[l]))
        return TN_ERR_INVALID_WEIGHTS;
    if (!load_layer_norm(hdr, store, "blk.%d.attn_q_norm.weight", l, head_dim,
                         &w->qwen3moe.attn_q_norm[l]) ||
        !load_layer_norm(hdr, store, "blk.%d.attn_k_norm.weight", l, head_dim,
                         &w->qwen3moe.attn_k_norm[l]))
        return TN_ERR_INVALID_WEIGHTS;
    return TN_OK;
}

/* GQA attention projections of layer l: q_rows/kv_rows widths (NOT dim*dim; head_dim is
 * independent of dim/n_heads for this arch). */
static TernaryError load_layer_attention(TransformerWeights *w, const GGUFHeader *hdr,
                                         GGUFWeightStore *store, int l, size_t dim, size_t q_rows,
                                         size_t kv_rows) {
    WeightsAttn *wa = &w->attn;
    TernaryError e  = load_layer_proj(hdr, store, l, "attn_q.weight", q_rows * dim, &wa->wq[l],
                                      &wa->wq_type[l]);
    if (e != TN_OK) return e;
    e = load_layer_proj(hdr, store, l, "attn_k.weight", kv_rows * dim, &wa->wk[l], &wa->wk_type[l]);
    if (e != TN_OK) return e;
    e = load_layer_proj(hdr, store, l, "attn_v.weight", kv_rows * dim, &wa->wv[l], &wa->wv_type[l]);
    if (e != TN_OK) return e;
    e = load_layer_proj(hdr, store, l, "attn_output.weight", dim * q_rows, &wa->wo[l],
                        &wa->wo_type[l]);
    wa->sq[l] = wa->sk[l] = wa->sv[l] = wa->so[l] = 1.0f;
    return e;
}

/* Set expert quant flags from layer 0 (first_k_dense_replace=0 means every layer is MoE for this
 * arch, unlike deepseek2's leading-dense layers). */
static void set_expert_quant(TransformerWeights *w, const GGUFHeader *hdr) {
    const GGUFTensor *tg     = gguf_find_tensor(hdr, "blk.0.ffn_gate_exps.weight");
    const GGUFTensor *td     = gguf_find_tensor(hdr, "blk.0.ffn_down_exps.weight");
    w->expert_quant.w13_type = tg ? (int)tg->type : GGUF_TYPE_Q4_K;
    w->expert_quant.w2_type  = td ? (int)td->type : GGUF_TYPE_Q4_K;
    w->expert_quant.present  = true;
}

TernaryError weights_from_gguf_qwen3moe(TransformerWeights *w, const Config *cfg,
                                        const GGUFHeader *hdr, const MoEConfig *mc,
                                        GGUFWeightStore *store) {
    int dim      = cfg->dim;
    int nl       = cfg->n_layers;
    int head_dim = mc->attn_head_dim; /* NOT dim/n_heads for this arch */
    size_t q_rows  = (size_t)cfg->n_heads * (size_t)head_dim;
    size_t kv_rows = (size_t)cfg->n_kv_heads * (size_t)head_dim;

    w->expert_quant.w2_per_layer  = (int *)calloc((size_t)nl, sizeof(int));
    w->expert_quant.w13_per_layer = (int *)calloc((size_t)nl, sizeof(int));
    if (!w->expert_quant.w2_per_layer || !w->expert_quant.w13_per_layer) return TN_ERR_OOM;

    for (int l = 0; l < nl; l++) {
        TernaryError e = load_layer_norms(w, hdr, store, l, (size_t)dim, (size_t)head_dim);
        if (e != TN_OK) return e;
        e = load_layer_attention(w, hdr, store, l, (size_t)dim, q_rows, kv_rows);
        if (e != TN_OK) return e;
        /* Router and stacked routed experts (no shared experts for this arch). */
        e = gguf_ld_moe_layer(hdr, w, l, mc->num_experts,
                              (size_t)mc->expert_hidden_dim * (size_t)dim);
        if (e != TN_OK) return e;
    }

    w->rms_final_weight = gguf_ld_norm_to_f32(hdr, "output_norm.weight", (size_t)dim, store);
    if (!w->rms_final_weight) return TN_ERR_INVALID_WEIGHTS;

    set_expert_quant(w, hdr);
    w->layers_are_ternary = false;
    w->cls.is_ternary     = false;
    w->cls.scale          = 1.0f;
    /* w1_type/w2_type/w3_type stay at their zero-init default (WEIGHT_TYPE_F32): this arch has
     * no dense FFN layers, every layer routes through moe_ffn_forward. */

    TN_OUT_INF("gguf_q3moe",
               "[GGUF-Q3MOE] Weights loaded (%d layers, %d experts/layer, top-%d, "
               "head_dim=%d)\n",
               nl, mc->num_experts, mc->num_experts_per_tok, head_dim);
    return TN_OK;
}
