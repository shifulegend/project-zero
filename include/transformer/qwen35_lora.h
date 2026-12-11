#ifndef TN_QWEN35_LORA_H
#define TN_QWEN35_LORA_H
/* LoRA corrections for the full-attention layers of Qwen3.5/3.6 hybrids (q/k/v/o). The projections
 * of a Prism Hadamard-latent model read a transformed input; the adapter was trained on the
 * original one, so each hook first undoes the transform on its input (math/prism_fold.h). A model
 * without Prism folding, or without an active adapter, pays nothing. */
#include "core/weights.h"
#include "runtime/run_state.h"
#include "threading/thread_pool.h"

/* After the q/k/v matmuls of layer `layer`: adds the adapter's deltas to q_full ([query | gate] per
 * head, q_width wide), k_buf and v_buf (kv_width wide). Reads and, with Prism, inverts s->xb. */
void q35_lora_qkv(RunState *s, const TransformerWeights *w, int layer, int dim, int q_width,
                  int kv_width, float *q_full, float *k_buf, float *v_buf, ThreadPool *tp);

/* After the output matmul: adds the adapter's delta to s->xb from attn_concat (o_width wide;
 * inverted in place under Prism). */
void q35_lora_o(RunState *s, const TransformerWeights *w, int layer, int dim, int o_width,
                float *attn_concat, ThreadPool *tp);

#endif /* TN_QWEN35_LORA_H */
