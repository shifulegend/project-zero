#include "transformer/forward.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "core/debug.h"
#include "core/env_flag.h"
#include "core/gguf_reader.h"
#include "core/log.h"
#include "core/moe_config.h"
#include "core/step_timing.h"
#include "distributed/dist_plan.h"
#include "kv_cache/sliding_window.h"
#include "math/batched_matmul.h"
#include "math/matmul_q2_0.h"
#include "math/matmul_q4k.h"
#include "math/matmul_q6k.h"
#include "math/parallel_matmul.h"
#include "math/simd_core_ops.h"
#include "runtime/hardware_profile.h"
#include "runtime/spec_scratch.h" /* reads the batch scratch fields */
#include "transformer/attention.h"
#include "transformer/embedding.h"
#include "transformer/ffn.h"
#include "transformer/forward_head.h"
#include "transformer/mamba.h"
#include "transformer/qwen35_batch.h"

/*
 * Lightweight per-component profiling, activated by TN_PROFILE=1.
 * Accumulates time across all tokens, prints summary on every Nth token.
 * Zero cost when disabled (checked once at first call).
 */
static atomic_int g_profile_enabled = TN_ENV_FLAG_UNSET; /* TN_PROFILE, read once */

static inline int prof_enabled(void) {
    return tn_env_on_if_one(&g_profile_enabled, "TN_PROFILE");
}
static int64_t g_prof_embed_ns, g_prof_attn_ns;
static int64_t g_prof_norm_ns, g_prof_cls_ns, g_prof_total_ns;
static int64_t g_prof_attn_only_ns, g_prof_ffn_only_ns;
static int g_prof_tokens;

static inline int64_t prof_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/* Step 1: embed the token into s->x (skipped when token < 0: the caller injected s->x). Returns 0
 * when the token is outside the vocabulary and the pass must stop. */
static int forward_embed(int token, int pos, const Config *cfg, const TransformerWeights *w,
                         RunState *s) {
    if (token < 0) return 1;
    if (token >= cfg->vocab_size) return 0;
    int dim        = cfg->dim;
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    if (w->q35.is_q2_0_model) {
        embed_token_q35(s->x, token, &w->q35, dim);
    } else {
        embed_token(s->x, token, w->embd_f32, w->token_embedding_table, dim);
    }
    if (t_step) {
        tn_step_timing_add(TN_STEP_3_TOKEN_EMBEDDING, tn_step_timing_now_ns() - t_step);
    }
    DBG_MSG("token=%d  pos=%d\n", token, pos);
    return 1;
}

/* One layer: a Mamba block, or attention then the feed-forward block. */
static void forward_layer(int l, int pos, const Config *cfg, const TransformerWeights *w,
                          RunState *s, const MoEConfig *mc, ThreadPool *tp) {
    int64_t la = 0, lb = 0;
    if (prof_enabled()) la = prof_now();
    if (mc && mc->is_ssm) {
        /* Phase 22-SSM: a Mamba block replaces attention + FFN. */
        mamba_block_forward(s->x, s->xb, s->xb2, s->mamba, w->mamba, cfg, mc, l, pos, tp);
        if (prof_enabled()) lb = prof_now();
    } else {
        /* Phase 31: disk-backed KV — start reading the next layer's rows now. */
        if (s->kvs.offload_base) {
            if (l == 0) run_state_kv_prefetch_layer(s, cfg, 0, pos + 1);
            run_state_kv_prefetch_layer(s, cfg, l + 1, pos + 1);
        }
        attention_forward(s, w, cfg, mc, l, pos, tp);
        if (prof_enabled()) lb = prof_now();
        ffn_forward(s, w, cfg, mc, l, tp);
    }
    if (prof_enabled()) {
        int64_t lc = prof_now();
        g_prof_attn_only_ns += (lb - la);
        g_prof_ffn_only_ns += (lc - lb);
    }
    DBG_DUMP(l, "l_out", s->x, cfg->dim);
    if (g_tn_verbose) {
        char tag[48];
        snprintf(tag, sizeof(tag), "L%02d post-layer x[dim=%d]", l, cfg->dim);
        dbg_vec_stats(tag, s->x, cfg->dim);
    }
}

/* Step 2: every transformer layer. Returns 0 when a remote layer range failed. */
static int forward_layers(int pos, const Config *cfg, const TransformerWeights *w, RunState *s,
                          const MoEConfig *mc, ThreadPool *tp) {
    DistPlan *dist = s->dist;
    for (int l = 0; l < cfg->n_layers; l++) {
        /* Phase 28: a contiguous range assigned to a remote worker runs there. */
        RemoteNode *rn = dist ? dist_plan_node_starting_at(dist, l) : NULL;
        if (rn) {
            if (dist_forward_remote(dist, rn, s->x, pos, s->sw.system_prompt_len) != TN_OK)
                return 0;
            l = rn->end - 1;
            continue;
        }
        forward_layer(l, pos, cfg, w, s, mc, tp);
    }
    return 1;
}

/* Step 3: final RMSNorm. */
static void forward_final_norm(const Config *cfg, const TransformerWeights *w, RunState *s) {
    if (w->rms_final_weight) {
        int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        tn_rmsnorm(s->x, s->x, w->rms_final_weight, cfg->dim, cfg->rms_norm_eps);
        if (t_step) {
            tn_step_timing_add(TN_STEP_18_FINAL_RMSNORM, tn_step_timing_now_ns() - t_step);
        }
    }
    DBG_DUMP(-1, "result_norm", s->x, cfg->dim);
}

static int already_picked(const int *picked, int n, int idx) {
    for (int j = 0; j < n; j++)
        if (picked[j] == idx) return 1;
    return 0;
}

/* Step 19: dump the top-8 logit values and their token indices for LM head verification. */
static void dump_top8_logits(const Config *cfg, const RunState *s) {
    float top_vals[8];
    int top_idx[8];
    /* top-8 by scanning the vocabulary once per pick (8 passes, each O(vocab)) */
    int vocab = cfg->vocab_size;
    for (int k = 0; k < 8; k++) {
        float best = -1e30f;
        int bi     = 0;
        for (int i = 0; i < vocab; i++) {
            if (!already_picked(top_idx, k, i) && s->logits[i] > best) {
                best = s->logits[i];
                bi   = i;
            }
        }
        top_vals[k] = best;
        top_idx[k]  = bi;
    }
    /* Dump as a synthetic 8-element vector tagged "lm_head_top8" */
    DBG_DUMP(-1, "lm_head_top8", top_vals, 8);
    /* Also dump the corresponding token indices as floats for reference */
    float idx_f[8];
    for (int k = 0; k < 8; k++) idx_f[k] = (float)top_idx[k];
    DBG_DUMP(-1, "lm_head_top8_idx", idx_f, 8);
}

/* TN_PROFILE=1: accumulates the per-component times of one token and prints the running averages
 * on every 20th. t0..t4 bracket embed, layers, final norm and classifier. */
static void profile_token(int64_t t0, int64_t t1, int64_t t2, int64_t t3, int64_t t4) {
    g_prof_embed_ns += (t1 - t0);
    g_prof_attn_ns += (t2 - t1); /* attn + ffn combined (layers) */
    g_prof_norm_ns += (t3 - t2);
    g_prof_cls_ns += (t4 - t3);
    g_prof_total_ns += (t4 - t0);
    g_prof_tokens++;
    if (g_prof_tokens % 20 != 0) return;
    double ms = 1e-6;
    TN_LOG_INF("profile",
               "[PROFILE %d tok] embed=%.2f ms  layers=%.2f ms "
               "(attn=%.2f ffn=%.2f)  "
               "norm=%.2f ms  classifier=%.2f ms  TOTAL=%.2f ms\n",
               g_prof_tokens, g_prof_embed_ns * ms / g_prof_tokens,
               g_prof_attn_ns * ms / g_prof_tokens, g_prof_attn_only_ns * ms / g_prof_tokens,
               g_prof_ffn_only_ns * ms / g_prof_tokens, g_prof_norm_ns * ms / g_prof_tokens,
               g_prof_cls_ns * ms / g_prof_tokens, g_prof_total_ns * ms / g_prof_tokens);
}

float *transformer_forward(int token, int pos, const Config *cfg, const TransformerWeights *w,
                           RunState *s, const MoEConfig *mc, ThreadPool *tp) {
    /* 2026-10-18: a RunState whose sliding window was never initialised maps
   * every position to slot 0 (garbage attention). generate_ex() sets it up,
   * but direct callers (the Phase 28 worker, --perplexity) got it wrong
   * twice — default to a plain window over the whole cache instead. */
    if (s->sw.window_size == 0) sw_init(&s->sw, s->max_seq_len, 0);

    int64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    if (prof_enabled()) t0 = prof_now();
    if (!forward_embed(token, pos, cfg, w, s)) return s->logits;
    if (prof_enabled()) t1 = prof_now();
    if (!forward_layers(pos, cfg, w, s, mc, tp)) return s->logits;
    if (prof_enabled()) t2 = prof_now();
    forward_final_norm(cfg, w, s);
    if (prof_enabled()) t3 = prof_now();
    DBG_VEC("final-norm x", s->x, cfg->dim); /* verbose: stats before the classifier */
    forward_head_classify(cfg, w, s, tp);
    if (g_dump_fp) dump_top8_logits(cfg, s);
    if (prof_enabled()) {
        t4 = prof_now();
        profile_token(t0, t1, t2, t3, t4);
    }
    return s->logits;
}

/* Step 1 of the batched forward: embeds each token into its row of sb->x (zeros when out of
 * range); a Q2_0 model's embedding is dequantised per row and mapped out of the Prism basis. */
static void batch_embed_rows(const int *tokens, int n_tokens, const Config *cfg,
                             const TransformerWeights *w, SpecBatchScratch *sb) {
    int dim = cfg->dim;
    for (int k = 0; k < n_tokens; k++) {
        float *row = sb->x + (size_t)k * dim;
        int token  = tokens[k];
        if (token < 0 || token >= cfg->vocab_size)
            memset(row, 0, (size_t)dim * sizeof(float));
        else if (w->q35.is_q2_0_model)
            embed_token_q35(row, token, &w->q35, dim);
        else
            embed_token(row, token, w->embd_f32, w->token_embedding_table, dim);
    }
}

/* ── Phase 18 (speculative decoding): batched multi-token forward pass ─────
 * See include/transformer/forward.h for the full contract. Orchestrates:
 * embed all n_tokens, loop layers calling the batched attention/FFN
 * functions, batched final RMSNorm, batched classifier matmul.
 *
 * Step-timing coverage (Stage 5.5, 2026-09-24): TN_STEP_TIMING=1 brackets
 * are threaded through this path and every batched sub-function it calls
 * (attention_forward_batch()/mla_attention_forward_batch()/
 * qwen3moe_attention_forward_batch(), ffn_forward_batch()) at
 * whole-batch-call granularity -- one measurement per architectural step
 * spanning all n_tokens in the call, not per-token (per-token timing here
 * would defeat the point of batching). They reuse the exact same step IDs
 * as their single-token counterparts (transformer_forward()/
 * attention_forward()/ffn_forward()) so "cost of this step per token,
 * sequential vs. batched" is directly comparable from one report. DBG_DUMP
 * and TN_PROFILE remain single-token-only (no batched analogue defined for
 * either; not needed for this function's correctness). */
TernaryError transformer_forward_batch(const int *tokens, int pos, int n_tokens, const Config *cfg,
                                       const TransformerWeights *w, RunState *s,
                                       SpecBatchScratch *sb, const MoEConfig *mc, ThreadPool *tp,
                                       float *logits_out) {
    if (s->sw.window_size == 0) sw_init(&s->sw, s->max_seq_len, 0); /* see transformer_forward */
    if (s->dist || (moe_is_recurrent(mc) && !qwen35_batch_supported(w, mc, s))) {
        return TN_ERR_UNSUPPORTED;
    }

    batch_embed_rows(tokens, n_tokens, cfg, w, sb);

    /* Step 2: run through all transformer layers */
    for (int l = 0; l < cfg->n_layers; l++) {
        if (s->kvs.offload_base) {
            if (l == 0) run_state_kv_prefetch_layer(s, cfg, 0, pos + n_tokens);
            run_state_kv_prefetch_layer(s, cfg, l + 1, pos + n_tokens);
        }
        TernaryError err = attention_forward_batch(s, sb, w, cfg, mc, l, pos, n_tokens, tp);
        if (err != TN_OK) return err;
        err = ffn_forward_batch(s, sb, w, cfg, mc, l, n_tokens, tp);
        if (err != TN_OK) return err;
    }

    forward_head_rows(sb, w, cfg, n_tokens, tp, logits_out);
    return TN_OK;
}

/* Phase 23 (2026-10-19): one decode/prefill step for rows from several
 * sequences (see forward.h). Embedding, every weight matmul, the final norm
 * and the classifier are batched across rows; attention runs per row against
 * states[k]'s own KV. */
int transformer_forward_multi_supported(const TransformerWeights *w, const MoEConfig *mc) {
    if (!w || w->q35.is_q2_0_model) return 0;
    if (mc && (moe_is_recurrent(mc) || mc->is_moe || mc->mla.enabled || mc->has_linear_attn ||
               mc->has_qk_norm || mc->is_ssm))
        return 0;
    return 1;
}

TernaryError transformer_forward_multi(const int *tokens, const int *pos_arr,
                                       RunState *const *states, int n_tokens, const Config *cfg,
                                       const TransformerWeights *w, SpecBatchScratch *sb,
                                       const MoEConfig *mc, ThreadPool *tp, float *logits_out) {
    return transformer_forward_multi_ex(tokens, pos_arr, states, n_tokens, NULL, cfg, w, sb, mc, tp,
                                        logits_out);
}

/* Embeds each row's token (zeros for an out-of-range one) and checks its position. */
static TernaryError multi_embed_rows(const int *tokens, const int *pos_arr, RunState *const *states,
                                     int n_tokens, const Config *cfg, const TransformerWeights *w,
                                     SpecBatchScratch *sb) {
    int dim = cfg->dim;
    for (int k = 0; k < n_tokens; k++) {
        if (states[k]->sw.window_size == 0) sw_init(&states[k]->sw, states[k]->max_seq_len, 0);
        if (pos_arr[k] < 0 || pos_arr[k] >= states[k]->max_seq_len) return TN_ERR_INVALID_ARGS;
        int token = tokens[k];
        if (token < 0 || token >= cfg->vocab_size)
            memset(sb->x + (size_t)k * dim, 0, (size_t)dim * sizeof(float));
        else
            embed_token(sb->x + (size_t)k * dim, token, w->embd_f32, w->token_embedding_table, dim);
    }
    return TN_OK;
}

/* 2026-10-22: rows that only feed the KV cache (all but the last row of a prefill chunk) skip the
 * final norm and classifier: the wanted rows' hidden states move to the front, in order. Returns
 * how many rows the head must run on. */
static int compact_wanted_rows(SpecBatchScratch *sb, int dim, int n_tokens,
                               const unsigned char *want_logits) {
    if (!want_logits) return n_tokens;
    int n_out = 0;
    for (int k = 0; k < n_tokens; k++) {
        if (!want_logits[k]) continue;
        if (n_out != k)
            memmove(sb->x + (size_t)n_out * dim, sb->x + (size_t)k * dim,
                    (size_t)dim * sizeof(float));
        n_out++;
    }
    return n_out;
}

/* Every layer for the whole batch: attention for each row, then the batched FFN. */
static TernaryError multi_layers(RunState *const *states, const int *pos_arr, int n_tokens,
                                 const Config *cfg, const TransformerWeights *w,
                                 SpecBatchScratch *sb, const MoEConfig *mc, ThreadPool *tp) {
    for (int l = 0; l < cfg->n_layers; l++) {
        TernaryError err =
            attention_forward_multi(states, pos_arr, sb, w, cfg, mc, l, n_tokens, tp);
        if (err != TN_OK) return err;
        err = ffn_forward_batch(states[0], sb, w, cfg, mc, l, n_tokens, tp);
        if (err != TN_OK) return err;
    }
    return TN_OK;
}

/* The batch's inputs are all present and the scratch is big enough. */
static int multi_args_ok(const int *tokens, const int *pos_arr, RunState *const *states,
                         int n_tokens, const SpecBatchScratch *sb, const float *logits_out) {
    if (!tokens || !pos_arr || !states) return 0;
    if (!sb || !logits_out) return 0;
    return n_tokens > 0 && n_tokens <= sb->n_tokens;
}

TernaryError transformer_forward_multi_ex(const int *tokens, const int *pos_arr,
                                          RunState *const *states, int n_tokens,
                                          const unsigned char *want_logits, const Config *cfg,
                                          const TransformerWeights *w, SpecBatchScratch *sb,
                                          const MoEConfig *mc, ThreadPool *tp, float *logits_out) {
    if (!multi_args_ok(tokens, pos_arr, states, n_tokens, sb, logits_out))
        return TN_ERR_INVALID_ARGS;
    if (!transformer_forward_multi_supported(w, mc)) return TN_ERR_UNSUPPORTED;
    TernaryError err = multi_embed_rows(tokens, pos_arr, states, n_tokens, cfg, w, sb);
    if (err != TN_OK) return err;
    err = multi_layers(states, pos_arr, n_tokens, cfg, w, sb, mc, tp);
    if (err != TN_OK) return err;
    int n_out = compact_wanted_rows(sb, cfg->dim, n_tokens, want_logits);
    if (n_out > 0) forward_head_rows(sb, w, cfg, n_out, tp, logits_out);
    return TN_OK;
}

/* One layer (attention + FFN, or a Mamba block) — the unit both the local
 * layer loop and a distributed worker (Phase 28) execute. */
void transformer_layer_forward(RunState *s, const TransformerWeights *w, const Config *cfg,
                               const MoEConfig *mc, int layer, int pos, ThreadPool *tp) {
    if (mc && mc->is_ssm) {
        mamba_block_forward(s->x, s->xb, s->xb2, s->mamba, w->mamba, cfg, mc, layer, pos, tp);
        return;
    }
    attention_forward(s, w, cfg, mc, layer, pos, tp);
    ffn_forward(s, w, cfg, mc, layer, tp);
}
