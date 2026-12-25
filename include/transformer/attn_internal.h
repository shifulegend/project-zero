#ifndef TN_ATTN_INTERNAL_H
#define TN_ATTN_INTERNAL_H

/* Pieces shared by the single-token attention (attention.c) and the batched path
 * (attention_batch.c). Not part of the public attention API. */

#include <stddef.h>

#include "core/config.h"
#include "core/weights.h"
#include "runtime/run_state.h"

/* One query head against one sequence's KV cache (see attn_scan_head). */
typedef struct {
    const RunState *s;
    int layer, kv_h, n_kv_heads, head_dim;
    float inv_sqrt_head_dim;
} HeadScan;

/* Scores Q . K[t] / sqrt(head_dim) over the valid window, softmax, then the weighted sum of V into
 * out_head; positions go through the sliding window. */
void attn_scan_head(const HeadScan *hs, const float *q_head, float *out_head, float *att_scores,
                    int pos);

/* Per-head QK-norm of the Qwen3 dense family on one row, before RoPE. */
void attn_qk_norm(const TransformerWeights *w, const Config *cfg, int layer, float *q, float *k);

/* Stores one row's K and V into the KV cache at [layer][kv_head][mapped_pos][:]. */
void store_kv_row(RunState *s, const Config *cfg, int layer, int mapped_pos, const float *k_buf,
                  const float *v_buf);

#endif /* TN_ATTN_INTERNAL_H */
