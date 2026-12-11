#ifndef TN_QWEN35_BATCH_H
#define TN_QWEN35_BATCH_H
/*
 * Batched (several consecutive positions of one sequence) forward of Qwen3.5/3.6 hybrid layers,
 * for speculative verification: the weight matmuls run over all rows in one pass over the weights,
 * while the stages that carry sequence state (KV cache, convolution history, delta-rule
 * recurrence) run row by row in position order, exactly as the single-token path does.
 */
#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "runtime/run_state.h"
#include "runtime/spec_scratch.h"
#include "threading/thread_pool.h"

/* 1 when transformer_forward_batch() can run this model: a Q2_0 hybrid model without an active
 * LoRA adapter (the adapter hooks are single-row). */
int qwen35_batch_supported(const TransformerWeights *w, const MoEConfig *mc, const RunState *s);

/* One layer's attention for n_tokens rows (sb->x holds the residual rows); adds its output to
 * sb->x. Positions are pos .. pos + n_tokens - 1. */
TernaryError qwen35_attention_forward_batch(RunState *s, SpecBatchScratch *sb,
                                            const TransformerWeights *w, const Config *cfg,
                                            const MoEConfig *mc, int layer, int pos, int n_tokens,
                                            ThreadPool *tp);

#endif /* TN_QWEN35_BATCH_H */
