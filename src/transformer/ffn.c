#include "transformer/ffn.h"

#include <string.h>

#include "core/debug.h"
#include "core/step_timing.h"
#include "core/weights.h"
#include "math/batched_matmul.h"
#include "math/lora_matmul.h"
#include "math/parallel_matmul.h"
#include "math/prism_fold.h"
#include "math/simd_core_ops.h"
#include "math/simd_vec_ops.h"
#include "runtime/spec_scratch.h" /* reads the batch scratch fields */
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/moe_ffn.h"

/* Maximum input dimension supported for layer-level preq stack buffer. */
#define FFN_PREQ_BUF_SIZE 16384

/* Step 6: down projection (Prism fold applied to the SwiGLU product first) + LoRA correction. */
static void ffn_down_project(RunState *s, const TransformerWeights *w, int layer, int dim,
                             int hidden_dim, ThreadPool *tp) {
    prism_site_apply(w->q35.prism, PRISM_SITE_FFN_DOWN, s->hb, hidden_dim);
    /* Step 6: Down projection with Dynamic Dispatch */
    if (w->layers_are_ternary) {
        parallel_ternary_matmul_packed(s->xb, s->hb, (const tn_u8 *)w->ffn.w2[layer], hidden_dim,
                                       dim, w->ffn.s2[layer], tp);
    } else {
        tn_dense_matmul_dispatch(s->xb, s->hb, w->ffn.w2[layer], w->ffn.w2_type[layer], hidden_dim,
                                 dim, tp);
    }
    /* Phase 19: LoRA correction on the down projection. */
    if (s->active_lora) {
        prism_site_unapply(w->q35.prism, PRISM_SITE_FFN_DOWN, s->hb, hidden_dim);
        lora_apply(s->xb, s->hb, lora_mod(s->active_lora->down, layer), hidden_dim, dim, tp);
    }
}

/* Gate and up projections of one dense layer into s->hb / s->hb2 (plus their LoRA correction).
 * Layer-level preq: s->xb is quantised once and reused for both projections when the format
 * allows. */
static void ffn_gate_up(RunState *s, const TransformerWeights *w, int layer, int dim,
                        int hidden_dim, ThreadPool *tp) {
    if (w->layers_are_ternary) {
        int8_t preq_buf[FFN_PREQ_BUF_SIZE];
        TnPreqActivation preq;
        tn_preq_prepare(&preq, preq_buf, s->xb, dim);
        parallel_ternary_matmul_packed_preq(s->hb, s->xb, (const tn_u8 *)w->ffn.w1[layer], dim,
                                            hidden_dim, w->ffn.s1[layer], &preq, tp);
        parallel_ternary_matmul_packed_preq(s->hb2, s->xb, (const tn_u8 *)w->ffn.w3[layer], dim,
                                            hidden_dim, w->ffn.s3[layer], &preq, tp);
    } else if (tn_is_q4k_family(w->ffn.w1_type[layer]) && tn_is_q4k_family(w->ffn.w3_type[layer])) {
        /* Gate and up both read s->xb — quantize to Q8K once and reuse.
         * Bug fixed 2026-07-31: this branch previously called
         * tn_dense_matmul_dispatch() twice, each independently re-quantizing
         * s->xb via parallel_matmul_q4k, despite the comment above already
         * claiming the shared-quantize optimization — it had only ever been
         * wired up for the ternary branch, not this (Q4_K dense) one.
         * Extended 2026-07-31 to also cover WEIGHT_TYPE_Q4K_X8 (the repacked
         * multi-row-GEMV variant, matmul_q4k_x8.c) — both consume the same
         * Q8K activation format, so the shared-quantize win applies to either. */
        TnQ8KActBlock acts[FFN_PREQ_BUF_SIZE / TN_Q8K_BLOCK];
        int n_blocks = dim / TN_Q8K_BLOCK;
        tn_quantize_q8k(acts, s->xb, n_blocks);
        tn_dense_matmul_dispatch_preq(s->hb, acts, w->ffn.w1[layer], w->ffn.w1_type[layer], dim,
                                      hidden_dim, tp);
        tn_dense_matmul_dispatch_preq(s->hb2, acts, w->ffn.w3[layer], w->ffn.w3_type[layer], dim,
                                      hidden_dim, tp);
    } else {
        tn_dense_matmul_dispatch(s->hb, s->xb, w->ffn.w1[layer], w->ffn.w1_type[layer], dim,
                                 hidden_dim, tp);
        tn_dense_matmul_dispatch(s->hb2, s->xb, w->ffn.w3[layer], w->ffn.w3_type[layer], dim,
                                 hidden_dim, tp);
    }
    /* Phase 19: LoRA correction on gate/up (see attention.c's Q/K/V comment
     * for the general convention). */
    if (s->active_lora) {
        prism_site_unapply(w->q35.prism, PRISM_SITE_FFN_IN, s->xb, dim);
        lora_apply(s->hb, s->xb, lora_mod(s->active_lora->gate, layer), dim, hidden_dim, tp);
        lora_apply(s->hb2, s->xb, lora_mod(s->active_lora->up, layer), dim, hidden_dim, tp);
    }
}

void ffn_forward(RunState *s, const TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                 int layer, ThreadPool *tp) {
    /* Phase 17: Route MoE layers to their specialist handler.
     * Dense layers (and all BitNet/Llama models) fall through to the
     * standard SwiGLU path below — zero overhead for dense models. */
    if (moe_layer_is_moe(mc, layer)) {
        moe_ffn_forward(s, w, cfg, mc, layer, tp);
        return;
    }

    int dim        = cfg->dim;
    int hidden_dim = cfg->hidden_dim;

    /* Step 1: RMSNorm — normalize s->x into s->xb */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    tn_rmsnorm(s->xb, s->x, w->ffn.norm[layer], dim, cfg->rms_norm_eps);
    if (t_step) {
        tn_step_timing_add(TN_STEP_13_PRE_FFN_RMSNORM, tn_step_timing_now_ns() - t_step);
    }
    /* Step 13: pre-FFN RMSNorm output (dense layer) */
    DBG_DUMP(layer, "dense_ffn_norm", s->xb, dim);
    prism_site_apply(w->q35.prism, PRISM_SITE_FFN_IN, s->xb, dim);

    /* Step 2: Gate & Up projections
     * Layer-level preq: quantise s->xb once, reuse for both projections.
     * Saves 1 redundant quantisation per FFN layer (2 calls → 1 quantise). */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    ffn_gate_up(s, w, layer, dim, hidden_dim, tp);

    /* Apply activation to Gate */
    if (cfg->act_type == 1) {
        tn_relu2(s->hb, hidden_dim);
    } else {
        tn_silu(s->hb, hidden_dim);
    }
    /* Step 14: gate projection after SiLU activation */
    DBG_DUMP(layer, "dense_gate_act", s->hb, hidden_dim);
    /* Step 14: up projection (before multiply) */
    DBG_DUMP(layer, "dense_up", s->hb2, hidden_dim);

    /* Step 4: Element-wise multiply (SwiGLU/ReGLU gate) — s->hb = s->hb * s->hb2 */
    tn_vec_mul(s->hb, s->hb, s->hb2, hidden_dim);
    /* Step 14: gate * up (SwiGLU intermediate) */
    DBG_DUMP(layer, "dense_swiglu", s->hb, hidden_dim);

    /* Step 5: Apply ffn_sub_norm (BitNet) if present */
    if (w->ffn.sub_norm && w->ffn.sub_norm[layer]) {
        tn_rmsnorm(s->hb, s->hb, w->ffn.sub_norm[layer], hidden_dim, cfg->rms_norm_eps);
    }

    ffn_down_project(s, w, layer, dim, hidden_dim, tp);
    /* Step 14: dense down projection output (pre-residual) */
    DBG_DUMP(layer, "dense_down", s->xb, dim);

    /* Step 7: Residual connection — s->x += s->xb */
    tn_vec_add(s->x, s->x, s->xb, dim);
    if (t_step) {
        tn_step_timing_add(TN_STEP_14_DENSE_FFN, tn_step_timing_now_ns() - t_step);
    }
}

/* ── Phase 18 (speculative decoding): batched multi-token FFN ──────────────
 * See include/transformer/ffn.h for the MoE-fallback rationale. */
/* Optional per-row RMSNorm of the SwiGLU product (BitNet's ffn sub-norm). */
static void rows_sub_norm(float *hb, const TransformerWeights *w, int layer, int hidden_dim,
                          float eps, int n_tokens) {
    if (!w->ffn.sub_norm || !w->ffn.sub_norm[layer]) return;
    for (int k = 0; k < n_tokens; k++) {
        float *row = hb + (size_t)k * hidden_dim;
        tn_rmsnorm(row, row, w->ffn.sub_norm[layer], hidden_dim, eps);
    }
}

/* Batched gate and up projections (plus their LoRA deltas) into sb->hb / sb->hb2. */
static void ffn_gate_up_batch(RunState *s, SpecBatchScratch *sb, const TransformerWeights *w,
                              int layer, int dim, int hidden_dim, int n_tokens, ThreadPool *tp) {
    if (w->layers_are_ternary) {
        tn_ternary_matmul_packed_batch(sb->hb, sb->xb, (const tn_u8 *)w->ffn.w1[layer], dim,
                                       hidden_dim, w->ffn.s1[layer], n_tokens, tp);
        tn_ternary_matmul_packed_batch(sb->hb2, sb->xb, (const tn_u8 *)w->ffn.w3[layer], dim,
                                       hidden_dim, w->ffn.s3[layer], n_tokens, tp);
    } else {
        tn_dense_matmul_dispatch_batch(sb->hb, sb->xb, w->ffn.w1[layer], w->ffn.w1_type[layer], dim,
                                       hidden_dim, n_tokens, tp);
        tn_dense_matmul_dispatch_batch(sb->hb2, sb->xb, w->ffn.w3[layer], w->ffn.w3_type[layer],
                                       dim, hidden_dim, n_tokens, tp);
    }
    if (s->active_lora) { /* Phase 19: gate/up deltas, as the single-token path */
        prism_site_unapply_rows(w->q35.prism, PRISM_SITE_FFN_IN, sb->xb, dim, n_tokens);
        lora_apply_batch(sb->hb, sb->xb, lora_mod(s->active_lora->gate, layer), dim, hidden_dim,
                         n_tokens, tp);
        lora_apply_batch(sb->hb2, sb->xb, lora_mod(s->active_lora->up, layer), dim, hidden_dim,
                         n_tokens, tp);
    }
}

/* Batched down projection of sb->hb into sb->xb (plus its LoRA delta). */
static void ffn_down_batch(RunState *s, SpecBatchScratch *sb, const TransformerWeights *w,
                           int layer, int dim, int hidden_dim, int n_tokens, ThreadPool *tp) {
    prism_site_apply_rows(w->q35.prism, PRISM_SITE_FFN_DOWN, sb->hb, hidden_dim, n_tokens);
    if (w->layers_are_ternary) {
        tn_ternary_matmul_packed_batch(sb->xb, sb->hb, (const tn_u8 *)w->ffn.w2[layer], hidden_dim,
                                       dim, w->ffn.s2[layer], n_tokens, tp);
    } else {
        tn_dense_matmul_dispatch_batch(sb->xb, sb->hb, w->ffn.w2[layer], w->ffn.w2_type[layer],
                                       hidden_dim, dim, n_tokens, tp);
    }
    if (s->active_lora) {
        prism_site_unapply_rows(w->q35.prism, PRISM_SITE_FFN_DOWN, sb->hb, hidden_dim, n_tokens);
        lora_apply_batch(sb->xb, sb->hb, lora_mod(s->active_lora->down, layer), hidden_dim, dim,
                         n_tokens, tp);
    }
}

TernaryError ffn_forward_batch(RunState *s, SpecBatchScratch *sb, const TransformerWeights *w,
                               const Config *cfg, const MoEConfig *mc, int layer, int n_tokens,
                               ThreadPool *tp) {
    int dim        = cfg->dim;
    int hidden_dim = cfg->hidden_dim;

    if (moe_layer_is_moe(mc, layer)) {
        for (int k = 0; k < n_tokens; k++) {
            memcpy(s->x, sb->x + (size_t)k * dim, (size_t)dim * sizeof(float));
            moe_ffn_forward(s, w, cfg, mc, layer, tp);
            memcpy(sb->x + (size_t)k * dim, s->x, (size_t)dim * sizeof(float));
        }
        return TN_OK;
    }

    /* Whole-batch-call step-timing granularity (Stage 5.5): mirrors
     * ffn_forward()'s two step calls (13 pre-FFN RMSNorm, 14 dense FFN) at
     * the equivalent batched call boundaries. */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;

    /* Dense SwiGLU FFN — fully batched. */
    for (int k = 0; k < n_tokens; k++) {
        tn_rmsnorm(sb->xb + (size_t)k * dim, sb->x + (size_t)k * dim, w->ffn.norm[layer], dim,
                   cfg->rms_norm_eps);
    }
    if (t_step) {
        tn_step_timing_add(TN_STEP_13_PRE_FFN_RMSNORM, tn_step_timing_now_ns() - t_step);
    }

    prism_site_apply_rows(w->q35.prism, PRISM_SITE_FFN_IN, sb->xb, dim, n_tokens);
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    ffn_gate_up_batch(s, sb, w, layer, dim, hidden_dim, n_tokens, tp);

    /* Activation + SwiGLU gate: purely elementwise, so one call spanning
     * the full n_tokens*hidden_dim block is equivalent to n_tokens
     * per-row calls. */
    if (cfg->act_type == 1) {
        tn_relu2(sb->hb, n_tokens * hidden_dim);
    } else {
        tn_silu(sb->hb, n_tokens * hidden_dim);
    }
    tn_vec_mul(sb->hb, sb->hb, sb->hb2, n_tokens * hidden_dim);

    rows_sub_norm(sb->hb, w, layer, hidden_dim, cfg->rms_norm_eps, n_tokens);

    ffn_down_batch(s, sb, w, layer, dim, hidden_dim, n_tokens, tp);

    tn_vec_add(sb->x, sb->x, sb->xb, n_tokens * dim);
    if (t_step) {
        tn_step_timing_add(TN_STEP_14_DENSE_FFN, tn_step_timing_now_ns() - t_step);
    }

    return TN_OK;
}
