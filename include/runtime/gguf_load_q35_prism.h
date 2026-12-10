#ifndef TN_RUNTIME_GGUF_LOAD_Q35_PRISM_H
#define TN_RUNTIME_GGUF_LOAD_Q35_PRISM_H
/* Prism Hadamard-latent metadata -> PrismFold for the Qwen3.5 loader. */
#include "core/error.h"
#include "core/gguf_reader.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "runtime/gguf_load_util.h"

/* Reads `prism.hadamard.*`; leaves w->q35.prism NULL when the file has none. Fails closed
 * (TN_ERR_INVALID_WEIGHTS, logged) on malformed or inconsistent metadata. Call after the Q2_0
 * tensors were resolved (needs token_embd / layer-0 tensor widths). */
TernaryError q35_load_prism(TransformerWeights *w, const GGUFHeader *hdr, const MoEConfig *mc,
                            int n_layers, GGUFWeightStore *store);

#endif
