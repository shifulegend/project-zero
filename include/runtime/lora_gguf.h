#ifndef TN_RUNTIME_LORA_GGUF_H
#define TN_RUNTIME_LORA_GGUF_H

/*
 * lora_gguf.h — loader for standard GGUF LoRA adapter files (issue #132).
 *
 * The files llama.cpp's convert_lora_to_gguf.py writes: general.type = "adapter",
 * adapter.type = "lora", a float32 adapter.lora.alpha, and for each adapted projection a pair
 * of tensors `blk.<layer>.<proj>.weight.lora_a` / `.lora_b` with proj one of attn_q, attn_k,
 * attn_v, attn_output, ffn_gate, ffn_up, ffn_down (F32, F16 or BF16).
 *
 * GGUF lists dims innermost first, so lora_a is {n_in, rank} (rank rows of n_in values) and
 * lora_b is {rank, n_out} (n_out rows of rank values): byte for byte the A [rank x n] / B
 * [d x rank] layout of .lora.bin (include/core/lora.h), so nothing is transposed. The scale of
 * a module is adapter.lora.alpha / rank, as in llama.cpp.
 *
 * A layer without a tensor pair for a target stays inactive (rank 0); a target with no tensor
 * at all stays NULL. A tensor this loader cannot apply (embedding/output LoRA, a layer past the
 * base model's, an unsupported dtype) is refused by name instead of being silently dropped.
 */

#include "core/error.h"
#include "core/lora.h"

/* 1 when the file at path starts with the GGUF magic (so it is not a .lora.bin). */
int lora_file_is_gguf(const char *path);

/* Loads a GGUF adapter into *lora; dim/q_dim/kv_dim/hidden_dim/n_layers are the base model's
 * (as for lora_load_ex). Every failure is logged and leaves *lora zeroed. */
TernaryError lora_load_gguf(LoRAWeights *lora, const char *path, int dim, int q_dim, int kv_dim,
                            int hidden_dim, int n_layers);

/* lora_load_gguf() for a GGUF file, lora_load_ex() (.lora.bin) for anything else. */
TernaryError lora_load_auto(LoRAWeights *lora, const char *path, int dim, int q_dim, int kv_dim,
                            int hidden_dim, int n_layers);

/* As lora_load_gguf() with the Q output width q_out_dim (0 = q_dim), as lora_load_q(). */
TernaryError lora_load_gguf_q(LoRAWeights *lora, const char *path, int dim, int q_dim,
                              int q_out_dim, int kv_dim, int hidden_dim, int n_layers);

/* As lora_load_auto() with the Q output width q_out_dim (0 = q_dim), as lora_load_q(). */
TernaryError lora_load_auto_q(LoRAWeights *lora, const char *path, int dim, int q_dim,
                              int q_out_dim, int kv_dim, int hidden_dim, int n_layers);

#endif /* TN_RUNTIME_LORA_GGUF_H */
