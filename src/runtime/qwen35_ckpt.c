#include "runtime/qwen35_ckpt.h"

#include <stdlib.h>
#include <string.h>

TernaryError q35_ckpt_alloc(Q35Ckpt *c, const Config *cfg, const MoEConfig *mc) {
    memset(c, 0, sizeof(*c));
    c->n_layers = cfg->n_layers;
    q35_lin_state_elems(mc, &c->conv_n, &c->recur_n);
    c->conv  = (float **)calloc((size_t)c->n_layers, sizeof(float *));
    c->recur = (float **)calloc((size_t)c->n_layers, sizeof(float *));
    if (!c->conv || !c->recur) {
        q35_ckpt_free(c);
        return TN_ERR_OOM;
    }
    for (int l = 0; l < c->n_layers; l++) {
        if (q35_layer_is_full_attn(mc, l)) continue;
        c->conv[l]  = (float *)malloc(c->conv_n * sizeof(float));
        c->recur[l] = (float *)malloc(c->recur_n * sizeof(float));
        if (!c->conv[l] || !c->recur[l]) {
            q35_ckpt_free(c);
            return TN_ERR_OOM;
        }
    }
    return TN_OK;
}

void q35_ckpt_free(Q35Ckpt *c) {
    for (int l = 0; c->conv && c->recur && l < c->n_layers; l++) {
        free(c->conv[l]);
        free(c->recur[l]);
    }
    free(c->conv);
    free(c->recur);
    memset(c, 0, sizeof(*c));
}

void q35_ckpt_save_layer(Q35Ckpt *c, const RunState *s, int layer) {
    if (!c->conv[layer]) return;
    memcpy(c->conv[layer], s->q35.conv_state[layer], c->conv_n * sizeof(float));
    memcpy(c->recur[layer], s->q35.recur_state[layer], c->recur_n * sizeof(float));
}

void q35_ckpt_restore(const Q35Ckpt *c, RunState *s) {
    for (int l = 0; l < c->n_layers; l++) {
        if (!c->conv[l]) continue;
        memcpy(s->q35.conv_state[l], c->conv[l], c->conv_n * sizeof(float));
        memcpy(s->q35.recur_state[l], c->recur[l], c->recur_n * sizeof(float));
    }
}
