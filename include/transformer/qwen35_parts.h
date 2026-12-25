#ifndef TN_QWEN35_PARTS_H
#define TN_QWEN35_PARTS_H
/*
 * The per-row stages of a Qwen3.5/3.6 hybrid layer, shared by the single-token path
 * (qwen35_attention.c) and the batched verify path (qwen35_batch.c). Only the stages that touch
 * sequence state (rotary, KV cache, convolution history, recurrence) are exported: they must
 * run one row at a time, in position order, on caller-provided row buffers.
 */
#include "core/config.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "runtime/gguf_load_q35_fmt.h"
#include "runtime/run_state.h"

/* Weight-type codes of this model's projections (Q2_0 g128/g64; ssm_alpha/beta may be F32). */
static inline int q35_wtype(const TransformerWeights *w) {
    return q35_q2_0_weight_type(w->q35.q2_0_group);
}
static inline int q35_ab_wtype(const TransformerWeights *w) {
    return w->q35.ssm_ab_f32 ? WEIGHT_TYPE_F32 : q35_wtype(w);
}

/* The full-attention layer's shapes. */
typedef struct {
    int dim, n_head, n_kv_h, head_dim, rope_dim, kv_mul, q_width, kv_width, max_seq;
} Q35Full;

/* The linear-attention layer's shapes. */
typedef struct {
    int dim, conv_k, n_k_heads, n_v_heads;
    int state_sz; /* head_k_dim == head_v_dim */
    int key_dim, value_dim, conv_dim;
    float eps;
} Q35Lin;

/* Where each intermediate of a linear layer lives in one row's scratch. */
typedef struct {
    float *qkv_mixed, *z, *beta, *alpha, *g_exp, *conv_out, *core_out;
} Q35LinBuf;

/* Partial NEOX rotary (rotate-half pairing) on the first rope_dim entries of one head. */
void rope_apply_neox_partial(float *v, const float *freq, int rope_dim, int pos);

Q35Full q35_full_dims(const RunState *s, const Config *cfg, const MoEConfig *mc);
void q35_full_norm_rope(const RunState *s, const TransformerWeights *w, const Config *cfg,
                        const Q35Full *d, int layer, int pos, float *q_full, float *k_buf);
void q35_full_store_kv(RunState *s, const Q35Full *d, int layer, int pos, const float *k_buf,
                       const float *v_buf);
void q35_full_attend(const RunState *s, const Q35Full *d, int layer, int pos, const float *q_full,
                     float *attn_concat);

Q35Lin q35_lin_dims(const Config *cfg, const MoEConfig *mc);
/* Lays a linear layer's buffers out inside `base` (see q35_scratch_elems for the size). */
Q35LinBuf q35_lin_buf_at(float *base, const Q35Lin *d);
void q35_lin_decay_gates(const TransformerWeights *w, const Q35Lin *d, const Q35LinBuf *b,
                         int layer);
void q35_lin_conv(RunState *s, const TransformerWeights *w, const Q35Lin *d, const Q35LinBuf *b,
                  int layer);
void q35_lin_recurrence(RunState *s, const Q35Lin *d, const Q35LinBuf *b, int layer);
void q35_lin_gate_norm(const TransformerWeights *w, const Q35Lin *d, const Q35LinBuf *b, int layer);

#endif /* TN_QWEN35_PARTS_H */
