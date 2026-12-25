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
    int version;            /* prism.hadamard.version (1 untied head, 2 tied)  */
    int block;              /* transform block size (power of two)              */
    bool gdn_v_grouped;     /* ssm_out folded in grouped V-head order           */
    bool emb_inverse;       /* token_embd rows are stored inverse-folded        */
    const float *emb_signs; /* sign table at the embedding width (or NULL)      */
    PrismSite site[PRISM_SITE_COUNT];
} PrismFold;

/* Transforms x (`width` floats) for `site`; no-op when the model has no Prism fold or the site is
 * not folded. */
static inline void prism_site_apply(const PrismFold *f, PrismSiteId id, float *x, int width) {
    if (f && f->site[id].on) tn_hadamard_apply(x, f->site[id].signs, width, f->block);
}

/* Undoes prism_site_apply (WHT, then signs) so an adapter delta that was trained on the primal
 * input reads the primal basis. The transform is orthogonal, so W_f*T(x) + BA*T^-1(T(x)) equals
 * (W + BA)*x. Call only when a LoRA is active (one extra transform per site). */
static inline void prism_site_unapply(const PrismFold *f, PrismSiteId id, float *x, int width) {
    if (f && f->site[id].on) tn_hadamard_inverse_apply(x, f->site[id].signs, width, f->block);
}

/* prism_site_apply / prism_site_unapply on each of m rows of `width` floats (batched verify). */
static inline void prism_site_apply_rows(const PrismFold *f, PrismSiteId id, float *x, int width,
                                         int m) {
    for (int k = 0; k < m; k++) prism_site_apply(f, id, x + (size_t)k * width, width);
}
static inline void prism_site_unapply_rows(const PrismFold *f, PrismSiteId id, float *x, int width,
                                           int m) {
    for (int k = 0; k < m; k++) prism_site_unapply(f, id, x + (size_t)k * width, width);
}

/* Reorders a gated-delta-net output from tiled [hd, nk, rep] to grouped [hd, rep, nk] value-head
 * order (the order a `gdn_v_grouped` ssm_out was folded in): dst[h + hd*(r + rep*k)] =
 * src[h + hd*(k + nk*r)]. `tmp` must hold hd*nk*rep floats. */
static inline void prism_gdn_v_permute(float *x, float *tmp, int hd, int nk, int rep) {
    for (int r = 0; r < rep; r++)
        for (int k = 0; k < nk; k++)
            for (int h = 0; h < hd; h++) tmp[h + hd * (r + rep * k)] = x[h + hd * (k + nk * r)];
    for (int i = 0; i < hd * nk * rep; i++) x[i] = tmp[i];
}

/* ssm_out input site: grouped-order permutation (when the model was folded that way), then the
 * usual sign + transform. */
static inline void prism_ssm_out_apply(const PrismFold *f, float *x, float *tmp, int hd, int nk,
                                       int nv) {
    if (!f || !f->site[PRISM_SITE_SSM_OUT].on) return;
    if (f->gdn_v_grouped) prism_gdn_v_permute(x, tmp, hd, nk, nv / nk);
    prism_site_apply(f, PRISM_SITE_SSM_OUT, x, hd * nv);
}

/* Maps an inverse-folded embedding row back to the primal basis (H first, then signs). */
static inline void prism_embed_apply(const PrismFold *f, float *row, int width) {
    if (f && f->emb_inverse) tn_hadamard_inverse_apply(row, f->emb_signs, width, f->block);
}

#endif /* TN_CORE_PRISM_FOLD_H */
