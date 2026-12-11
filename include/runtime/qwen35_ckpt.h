#ifndef TN_RUNTIME_QWEN35_CKPT_H
#define TN_RUNTIME_QWEN35_CKPT_H
/*
 * Copy of every linear-attention layer's recurrent state (convolution history and delta-rule
 * matrix) at one point of a verify batch. Full-attention layers need none: their KV rows past the
 * accepted position are simply overwritten by the next pass.
 */
#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "runtime/run_state.h"

typedef struct Q35Ckpt {
    float **conv, **recur; /* [n_layers], NULL for full-attention layers */
    int n_layers;
    size_t conv_n, recur_n;
} Q35Ckpt;

TernaryError q35_ckpt_alloc(Q35Ckpt *c, const Config *cfg, const MoEConfig *mc);
void q35_ckpt_free(Q35Ckpt *c);
void q35_ckpt_save_layer(Q35Ckpt *c, const RunState *s, int layer);
/* Puts every saved layer's state back into s. */
void q35_ckpt_restore(const Q35Ckpt *c, RunState *s);

#endif /* TN_RUNTIME_QWEN35_CKPT_H */
