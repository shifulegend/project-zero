/* Batched multi-token attention (speculative decoding, batch scheduler); split out of
 * attention.c, which keeps the single-token path. */
#include <math.h>
#include <string.h>

#include "core/step_timing.h"
#include "math/lora_matmul.h"
#include "math/rope.h"
#include "math/simd_core_ops.h"
#include "math/simd_vec_ops.h"
#include "transformer/attention.h"
#include "transformer/attn_bias.h"
#include "transformer/attn_internal.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/mla_attention.h"
#include "transformer/qwen35_batch.h"
#include "transformer/qwen3moe_attention.h"

/* ── Phase 18 (speculative decoding): batched multi-token attention ────────
 *
 * Restructures the generic dense/GQA path above into two phases, mirroring
 * the single-token version step-for-step but batched:
 *   WRITE phase (per token k, independent across k): rmsnorm, Q/K/V
 *     projection (one batched matmul call across all n_tokens, not a
 *     per-token loop -- this is what saves RAM bandwidth), optional QK-norm,
 *     RoPE at position pos+k, KV cache store at sw_map_position(pos+k).
 *   READ phase (per token k, NOT batched across k): causal attention scan
 *     over sw_valid_count(pos+k) keys. This step has no weight matrix to
 *     amortize (the KV cache is small and already resident), and each
 *     token's causal window has a different length, so a plain loop over k
 *     reusing s->att is correct and simple -- matches the design plan.
 *
 * Two phases can be fully separated (not interleaved token-by-token) because
 * sw_map_position()/sw_valid_count() are pure functions of the logical
 * position argument alone (see src/kv_cache/sliding_window.c -- they never
 * read sw->write_head/sw->wrapped, only sw_advance() mutates those and
 * nothing reads the mutation back). So the read phase for token k, run
 * after every token's write phase has completed, still sees exactly the
 * causal window it should: real prior history plus the earlier same-batch
 * positions 0..k-1 (already written to the KV cache by the write phase).
 *
 * Q/K/V/O projections: ternary weights get the real batched kernel
 * (tn_ternary_matmul_packed_batch); F16 weights get the real batched kernel
 * via tn_dense_matmul_dispatch_batch(); every other format (Q4_K, Q4_K_X8,
 * Q2_0, F32) falls back to n_tokens sequential single-token calls inside
 * that same dispatch helper -- correct, documented, not the full bandwidth
 * win (Phase 18-B follow-up). The layer-level preq (shared Q8K
 * quantisation across Q/K/V) optimisation used by the single-token path is
 * intentionally not replicated here -- a real perf refinement, not a
 * correctness concern, left for Phase 18-B alongside the Q4_K/Q2_0/F32
 * batched kernels themselves. */
/* One head of the batched read phase for every row (see the call site in
 * attention_forward_rows). */
typedef struct {
    RunState *const *states;
    const int *pos_arr;
    SpecBatchScratch *sb;
    int layer, n_tokens, dim, head_dim, kv_mul, n_kv_heads;
    float inv_sqrt_head_dim;
} RowsHeadArgs;

static void rows_one_head(const RowsHeadArgs *a, int h) {
    const int head_dim = a->head_dim;
    const int kv_h     = h / a->kv_mul;
    for (int k = 0; k < a->n_tokens; k++) {
        RunState *s         = a->states[k];
        const float *q_head = a->sb->q + (size_t)k * a->dim + h * head_dim;
        float *out_head     = a->sb->xb + (size_t)k * a->dim + h * head_dim;
        HeadScan hs         = {s, a->layer, kv_h, a->n_kv_heads, head_dim, a->inv_sqrt_head_dim};
        attn_scan_head(&hs, q_head, out_head, s->att + h * s->max_seq_len, a->pos_arr[k]);
    }
}

static void rows_heads_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    for (int h = start; h < end; h++) rows_one_head((const RowsHeadArgs *)arg, h);
}

/* Write phase, steps 1-2 over all rows: per-row RMSNorm (each token normalises against its own
 * mean square, so it cannot be one batched matmul), one batched Q/K/V projection and the LoRA
 * deltas (Phase 19; the adapter is shared by every sequence in a step: states[0]'s). Whole-batch
 * step-timing granularity (Stage 5.5): one bracket per architectural step spanning all n_tokens,
 * mirroring attention_forward()'s step IDs. */
static void rows_project(RunState *const *states, SpecBatchScratch *sb, const TransformerWeights *w,
                         const Config *cfg, int layer, int n_tokens, float *k_buf_all,
                         float *v_buf_all, ThreadPool *tp) {
    int dim        = cfg->dim;
    int kv_dim     = config_kv_dim(cfg);
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int k = 0; k < n_tokens; k++)
        tn_rmsnorm(sb->xb + (size_t)k * dim, sb->x + (size_t)k * dim, w->attn.norm[layer], dim,
                   cfg->rms_norm_eps);
    if (t_step) tn_step_timing_add(TN_STEP_4_PRE_ATTN_RMSNORM, tn_step_timing_now_ns() - t_step);

    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    attention_project_qkv_rows(sb, w, cfg, layer, n_tokens, k_buf_all, v_buf_all, tp);
    const RunState *s0 = states[0];
    if (s0->active_lora) {
        lora_apply_batch(sb->q, sb->xb, lora_mod(s0->active_lora->q, layer), dim, dim, n_tokens,
                         tp);
        lora_apply_batch(k_buf_all, sb->xb, lora_mod(s0->active_lora->k, layer), dim, kv_dim,
                         n_tokens, tp);
        lora_apply_batch(v_buf_all, sb->xb, lora_mod(s0->active_lora->v, layer), dim, kv_dim,
                         n_tokens, tp);
    }
    if (t_step) tn_step_timing_add(TN_STEP_5_Q_PROJECTION, tn_step_timing_now_ns() - t_step);
}

/* Biases, per-head QK-norm and RoPE at each row's own position, bracketed together as step 9 (in
 * the single-token path QK-norm sits in the step-5 bracket with the projections; here the
 * projections already closed theirs, so QK-norm's small cost is grouped with RoPE). */
static void rows_bias_norm_rope(RunState *const *states, const int *pos_arr, SpecBatchScratch *sb,
                                const TransformerWeights *w, const Config *cfg, int layer,
                                int n_tokens, float *k_buf_all, float *v_buf_all) {
    int dim        = cfg->dim;
    int kv_dim     = config_kv_dim(cfg);
    int head_dim   = config_head_dim(cfg);
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int k = 0; k < n_tokens; k++) {
        float *q_k    = sb->q + (size_t)k * dim;
        float *kbuf_k = k_buf_all + (size_t)k * kv_dim;
        attn_add_bias(q_k, w->attn.bq ? w->attn.bq[layer] : NULL, dim);
        attn_add_bias(kbuf_k, w->attn.bk ? w->attn.bk[layer] : NULL, kv_dim);
        attn_add_bias(v_buf_all + (size_t)k * kv_dim, w->attn.bv ? w->attn.bv[layer] : NULL,
                      kv_dim);
        if (w->q35.attn_q_norm && w->q35.attn_q_norm[layer])
            attn_qk_norm(w, cfg, layer, q_k, kbuf_k);

        float corr[2];
        rope_corr_from_config(cfg, head_dim, corr);
        apply_rope_ex(q_k, kbuf_k, states[k]->rope_freq, head_dim, pos_arr[k], cfg->n_heads,
                      cfg->n_kv_heads, cfg->rope_freq_scale, cfg->rope_yarn_ext_factor,
                      cfg->rope_yarn_attn_factor, corr, cfg->rope_layout);
    }
    if (t_step) tn_step_timing_add(TN_STEP_9_YARN_ROPE, tn_step_timing_now_ns() - t_step);
}

/* KV cache store, per row. The write phase is fully separated from the read phase because
 * sw_map_position()/sw_valid_count() are pure functions of the logical position; sw_advance stays
 * for parity with the single-token path (read-phase correctness does not depend on it). */
static void rows_store_kv(RunState *const *states, const int *pos_arr, const Config *cfg, int layer,
                          int n_tokens, const float *k_buf_all, const float *v_buf_all) {
    int kv_dim     = config_kv_dim(cfg);
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int k = 0; k < n_tokens; k++) {
        RunState *s = states[k];
        store_kv_row(s, cfg, layer, sw_map_position(&s->sw, pos_arr[k]),
                     k_buf_all + (size_t)k * kv_dim, v_buf_all + (size_t)k * kv_dim);
        sw_advance(&s->sw);
    }
    if (t_step) tn_step_timing_add(TN_STEP_10_KV_CACHE_WRITE, tn_step_timing_now_ns() - t_step);
}

/* Read phase: heads are spread over the pool like the single-token path (2026-10-22, Phase 23). A
 * head owns its own s->att row and its slice of every row's output, and walks the rows in order, so
 * rows that share a state (a prefill chunk) never touch the same score row at once. */
static void rows_heads(RunState *const *states, const int *pos_arr, SpecBatchScratch *sb,
                       const Config *cfg, int layer, int n_tokens, ThreadPool *tp) {
    int head_dim    = config_head_dim(cfg);
    int n_heads     = cfg->n_heads;
    int64_t t_step  = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    RowsHeadArgs ra = {states,
                       pos_arr,
                       sb,
                       layer,
                       n_tokens,
                       cfg->dim,
                       head_dim,
                       n_heads / cfg->n_kv_heads,
                       cfg->n_kv_heads,
                       1.0f / sqrtf((float)head_dim)};
    int work        = 0;
    for (int k = 0; k < n_tokens; k++) work += sw_valid_count(&states[k]->sw, pos_arr[k]);
    int min_ctx  = states[0]->attn.parallel_min_ctx;
    int parallel = tp && n_heads > 1;
    parallel     = parallel && min_ctx > 0 && work >= min_ctx;
    if (parallel)
        threadpool_dispatch(tp, rows_heads_task, &ra, n_heads);
    else
        rows_heads_task(&ra, 0, 0, n_heads);
    if (t_step) tn_step_timing_add(TN_STEP_11_ATTN_SCORE, tn_step_timing_now_ns() - t_step);
}

/* attn_sub_norm (BitNet) per row, the output projection as one batched call, the LoRA delta and the
 * residual (elementwise, so one call over the n_tokens*dim span equals n_tokens per-row calls). */
static void rows_output(RunState *const *states, SpecBatchScratch *sb, const TransformerWeights *w,
                        const Config *cfg, int layer, int n_tokens, ThreadPool *tp) {
    int dim        = cfg->dim;
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    if (w->attn.sub_norm && w->attn.sub_norm[layer]) {
        for (int k = 0; k < n_tokens; k++) {
            float *xb_k = sb->xb + (size_t)k * dim;
            tn_rmsnorm(xb_k, xb_k, w->attn.sub_norm[layer], dim, cfg->rms_norm_eps);
        }
    }
    if (w->layers_are_ternary)
        tn_ternary_matmul_packed_batch(sb->xb2, sb->xb, (const tn_u8 *)w->attn.wo[layer], dim, dim,
                                       w->attn.so[layer], n_tokens, tp);
    else
        tn_dense_matmul_dispatch_batch(sb->xb2, sb->xb, w->attn.wo[layer], w->attn.wo_type[layer],
                                       dim, dim, n_tokens, tp);
    const RunState *s0 = states[0];
    if (s0->active_lora)
        lora_apply_batch(sb->xb2, sb->xb, lora_mod(s0->active_lora->o, layer), dim, dim, n_tokens,
                         tp);
    tn_vec_add(sb->x, sb->x, sb->xb2, n_tokens * dim);
    if (t_step) tn_step_timing_add(TN_STEP_12_POST_ATTN, tn_step_timing_now_ns() - t_step);
}

/* Generic dense/GQA batched attention over n_tokens rows whose K/V live in
 * states[k] at position pos_arr[k] (Phase 23, 2026-10-19). One sequence's
 * consecutive tokens (speculative verify) and one token from each of several
 * sequences (continuous batching) are the same computation: weight matmuls
 * batched over all rows, KV writes then reads per row in its own cache. All
 * states share one adapter (states[0]->active_lora). k_buf/v_buf reuse sb->xb2/sb->hb2 exactly as
 * the single-token path reuses s->xb2/s->hb2 (kv_dim <= dim <= width(xb2), kv_dim <= hidden_dim <=
 * width(hb2)). */
static TernaryError attention_forward_rows(RunState *const *states, const int *pos_arr,
                                           SpecBatchScratch *sb, const TransformerWeights *w,
                                           const Config *cfg, int layer, int n_tokens,
                                           ThreadPool *tp) {
    float *k_buf_all = sb->xb2;
    float *v_buf_all = sb->hb2;
    rows_project(states, sb, w, cfg, layer, n_tokens, k_buf_all, v_buf_all, tp);
    rows_bias_norm_rope(states, pos_arr, sb, w, cfg, layer, n_tokens, k_buf_all, v_buf_all);
    rows_store_kv(states, pos_arr, cfg, layer, n_tokens, k_buf_all, v_buf_all);
    rows_heads(states, pos_arr, sb, cfg, layer, n_tokens, tp);
    rows_output(states, sb, w, cfg, layer, n_tokens, tp);
    return TN_OK;
}

/* The batched attention of the architectures that have their own path (MLA, Gated-DeltaNet
 * hybrid, QK-norm MoE); returns 1 and sets *out when one of them took the call, else 0. */
static int attention_batch_special(RunState *s, SpecBatchScratch *sb, const TransformerWeights *w,
                                   const Config *cfg, const MoEConfig *mc, int layer, int pos,
                                   int n_tokens, ThreadPool *tp, TernaryError *out) {
    if (!mc) return 0;
    if (mc->mla.enabled) {
        *out = mla_attention_forward_batch(s, sb, w, cfg, mc, layer, pos, n_tokens, tp);
        return 1;
    }
    if (mc->has_linear_attn) {
        /* Gated-DeltaNet layers hold recurrent state that row k+1 reads after row k's update, so
         * the batched hybrid path runs those stages row by row (qwen35_batch.c). It refuses
         * what qwen35_batch_supported() rejects. */
        *out = qwen35_attention_forward_batch(s, sb, w, cfg, mc, layer, pos, n_tokens, tp);
        return 1;
    }
    if (mc->has_qk_norm) {
        *out = qwen3moe_attention_forward_batch(s, sb, w, cfg, mc, layer, pos, n_tokens, tp);
        return 1;
    }
    return 0;
}

TernaryError attention_forward_batch(RunState *s, SpecBatchScratch *sb, const TransformerWeights *w,
                                     const Config *cfg, const MoEConfig *mc, int layer, int pos,
                                     int n_tokens, ThreadPool *tp) {
    TernaryError special;
    if (attention_batch_special(s, sb, w, cfg, mc, layer, pos, n_tokens, tp, &special))
        return special;

    enum { ROWS_ON_STACK = 64 };
    RunState *st_stack[ROWS_ON_STACK] = {0};
    int pos_stack[ROWS_ON_STACK]      = {0};
    RunState **st                     = st_stack;
    int *ps                           = pos_stack;
    if (n_tokens > ROWS_ON_STACK) {
        st = (RunState **)malloc((size_t)n_tokens * sizeof(*st));
        ps = (int *)malloc((size_t)n_tokens * sizeof(*ps));
        if (!st || !ps) {
            free(st);
            free(ps);
            return TN_ERR_OOM;
        }
    }
    for (int k = 0; k < n_tokens; k++) {
        st[k] = s;
        ps[k] = pos + k;
    }
    TernaryError e = attention_forward_rows(st, ps, sb, w, cfg, layer, n_tokens, tp);
    if (st != st_stack) {
        free(st);
        free(ps);
    }
    return e;
}

TernaryError attention_forward_multi(RunState *const *states, const int *pos_arr,
                                     SpecBatchScratch *sb, const TransformerWeights *w,
                                     const Config *cfg, const MoEConfig *mc, int layer,
                                     int n_tokens, ThreadPool *tp) {
    if (!states || !pos_arr || n_tokens <= 0) return TN_ERR_INVALID_ARGS;
    /* generic dense/GQA path only (stage 2) */
    if (mc && (mc->mla.enabled || mc->has_linear_attn)) return TN_ERR_UNSUPPORTED;
    if (mc && (mc->has_qk_norm || mc->is_ssm)) return TN_ERR_UNSUPPORTED;
    return attention_forward_rows(states, pos_arr, sb, w, cfg, layer, n_tokens, tp);
}
