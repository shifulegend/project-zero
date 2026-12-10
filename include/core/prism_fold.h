#ifndef TN_CORE_PRISM_FOLD_H
#define TN_CORE_PRISM_FOLD_H
/*
 * Prism Hadamard-latent run-time description (GGUF `prism.hadamard.*`).
 *
 * A "folded" projection stores W_f = W * D * H, so its activation input is transformed first:
 * x' = H * (D * x) per `block` floats (math/hadamard.h). Each activation SITE below feeds a group
 * of projections that all share one input (q/k/v, gate/up, ...), so it is transformed once.
 * Token embeddings are stored inverse-folded and are mapped back per row: x = D * (H * row).
 * Built once by the loader (runtime/gguf_load_q35_prism.c); NULL in the weights when absent.
 */
#include <stdbool.h>

#include "math/hadamard.h"

typedef enum {
    PRISM_SITE_ATTN_IN,  /* attn_q/k/v input (full-attention layers)    */
    PRISM_SITE_SSM_IN,   /* attn_qkv/attn_gate input (linear layers)    */
    PRISM_SITE_WO,       /* attn_output input                           */
    PRISM_SITE_SSM_OUT,  /* ssm_out input                               */
    PRISM_SITE_FFN_IN,   /* ffn_gate/ffn_up input                       */
    PRISM_SITE_FFN_DOWN, /* ffn_down input                              */
    PRISM_SITE_HEAD,     /* output head input                           */
    PRISM_SITE_COUNT
} PrismSiteId;

typedef struct {
    bool on;            /* the projections at this site are folded            */
    const float *signs; /* +-1 table of the site's input width, or NULL (identity) */
} PrismSite;

typedef struct PrismFold {
    int version;                    /* prism.hadamard.version (1 untied head, 2 tied)  */
    int block;                      /* transform block size (power of two)              */
    bool gdn_v_grouped;             /* ssm_out folded in grouped V-head order           */
    bool emb_inverse;               /* token_embd rows are stored inverse-folded        */
    const float *emb_signs;         /* sign table at the embedding width (or NULL)      */
    PrismSite site[PRISM_SITE_COUNT];
} PrismFold;

/* Transforms x (`width` floats) for `site`; no-op when the model has no Prism fold or the site is
 * not folded. */
static inline void prism_site_apply(const PrismFold *f, PrismSiteId id, float *x, int width) {
    if (f && f->site[id].on) tn_hadamard_apply(x, f->site[id].signs, width, f->block);
}

/* Maps an inverse-folded embedding row back to the primal basis (H first, then signs). */
static inline void prism_embed_apply(const PrismFold *f, float *row, int width) {
    if (f && f->emb_inverse) tn_hadamard_inverse_apply(row, f->emb_signs, width, f->block);
}

#endif /* TN_CORE_PRISM_FOLD_H */
