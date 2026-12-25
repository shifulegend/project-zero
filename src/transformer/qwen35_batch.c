#include "transformer/qwen35_batch.h"

#include <stdlib.h>
#include <string.h>

#include "math/prism_fold.h"
#include "math/simd_core_ops.h"
#include "math/simd_vec_ops.h"
#include "runtime/qwen35_ckpt.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/qwen35_parts.h"

int qwen35_batch_supported(const TransformerWeights *w, const MoEConfig *mc, const RunState *s) {
    return w && mc && mc->has_linear_attn && w->q35.is_q2_0_model && !s->active_lora;
}

/* Per-layer row buffers, each [n_tokens][width] so they feed the batched matmuls directly. */
typedef struct {
    float *arena;
    float *qf, *kb, *vb, *cat;                        /* full attention */
    float *qkv, *z, *beta, *alpha, *gexp, *cv, *core; /* linear attention */
} Q35Rows;

static float *carve(float **cur, size_t n) {
    float *p = *cur;
    *cur += n;
    return p;
}

static int rows_alloc_full(Q35Rows *r, const Q35Full *d, int m) {
    size_t cat = (size_t)d->n_head * d->head_dim;
    size_t per = (size_t)d->q_width + 2 * (size_t)d->kv_width + cat;
    r->arena   = (float *)malloc((size_t)m * per * sizeof(float));
    if (!r->arena) return 0;
    float *c = r->arena;
    r->qf    = carve(&c, (size_t)m * d->q_width);
    r->kb    = carve(&c, (size_t)m * d->kv_width);
    r->vb    = carve(&c, (size_t)m * d->kv_width);
    r->cat   = carve(&c, (size_t)m * cat);
    return 1;
}

static int rows_alloc_lin(Q35Rows *r, const Q35Lin *d, int m) {
    size_t per = 2 * (size_t)d->conv_dim + 2 * (size_t)d->value_dim + 3 * (size_t)d->n_v_heads;
    r->arena   = (float *)malloc((size_t)m * per * sizeof(float));
    if (!r->arena) return 0;
    float *c = r->arena;
    r->qkv   = carve(&c, (size_t)m * d->conv_dim);
    r->z     = carve(&c, (size_t)m * d->value_dim);
    r->beta  = carve(&c, (size_t)m * d->n_v_heads);
    r->alpha = carve(&c, (size_t)m * d->n_v_heads);
    r->gexp  = carve(&c, (size_t)m * d->n_v_heads);
    r->cv    = carve(&c, (size_t)m * d->conv_dim);
    r->core  = carve(&c, (size_t)m * d->value_dim);
    return 1;
}

static void rows_rmsnorm(SpecBatchScratch *sb, const float *norm, int dim, float eps, int m) {
    for (int k = 0; k < m; k++)
        tn_rmsnorm(sb->xb + (size_t)k * dim, sb->x + (size_t)k * dim, norm, dim, eps);
}

/* Output projection of `in` ([m][n]) into sb->xb, added to the residual rows. */
static void rows_out_add(SpecBatchScratch *sb, const float *in, const tn_i8 *wt, int wtype, int n,
                         int dim, int m, ThreadPool *tp) {
    tn_dense_matmul_dispatch_batch(sb->xb, in, wt, wtype, n, dim, m, tp);
    tn_vec_add(sb->x, sb->x, sb->xb, m * dim);
}

static TernaryError full_layer(RunState *s, SpecBatchScratch *sb, const TransformerWeights *w,
                               const Config *cfg, const MoEConfig *mc, int layer, int pos, int m,
                               ThreadPool *tp) {
    const Q35Full d = q35_full_dims(s, cfg, mc);
    Q35Rows r;
    memset(&r, 0, sizeof(r));
    if (!rows_alloc_full(&r, &d, m)) return TN_ERR_OOM;
    rows_rmsnorm(sb, w->attn.norm[layer], d.dim, cfg->rms_norm_eps, m);
    prism_site_apply_rows(w->q35.prism, PRISM_SITE_ATTN_IN, sb->xb, d.dim, m);
    int wt = q35_wtype(w);
    tn_dense_matmul_dispatch_batch(r.qf, sb->xb, (const tn_i8 *)w->attn.wq[layer], wt, d.dim,
                                   d.q_width, m, tp);
    tn_dense_matmul_dispatch_batch(r.kb, sb->xb, (const tn_i8 *)w->attn.wk[layer], wt, d.dim,
                                   d.kv_width, m, tp);
    tn_dense_matmul_dispatch_batch(r.vb, sb->xb, (const tn_i8 *)w->attn.wv[layer], wt, d.dim,
                                   d.kv_width, m, tp);
    size_t cat = (size_t)d.n_head * d.head_dim;
    for (int k = 0; k < m; k++) { /* sequence state: strictly in position order */
        float *q = r.qf + (size_t)k * d.q_width, *kk = r.kb + (size_t)k * d.kv_width;
        q35_full_norm_rope(s, w, cfg, &d, layer, pos + k, q, kk);
        q35_full_store_kv(s, &d, layer, pos + k, kk, r.vb + (size_t)k * d.kv_width);
        q35_full_attend(s, &d, layer, pos + k, q, r.cat + (size_t)k * cat);
    }
    prism_site_apply_rows(w->q35.prism, PRISM_SITE_WO, r.cat, (int)cat, m);
    rows_out_add(sb, r.cat, (const tn_i8 *)w->attn.wo[layer], wt, (int)cat, d.dim, m, tp);
    free(r.arena);
    return TN_OK;
}

/* The row-k views of the linear layer's buffers. */
static Q35LinBuf lin_row(const Q35Rows *r, const Q35Lin *d, int k) {
    Q35LinBuf b;
    b.qkv_mixed = r->qkv + (size_t)k * d->conv_dim;
    b.z         = r->z + (size_t)k * d->value_dim;
    b.beta      = r->beta + (size_t)k * d->n_v_heads;
    b.alpha     = r->alpha + (size_t)k * d->n_v_heads;
    b.g_exp     = r->gexp + (size_t)k * d->n_v_heads;
    b.conv_out  = r->cv + (size_t)k * d->conv_dim;
    b.core_out  = r->core + (size_t)k * d->value_dim;
    return b;
}

static void lin_project(SpecBatchScratch *sb, const TransformerWeights *w, const Q35Lin *d,
                        const Q35Rows *r, int layer, int m, ThreadPool *tp) {
    rows_rmsnorm(sb, w->attn.norm[layer], d->dim, d->eps, m);
    /* ssm_alpha/beta are never folded: they read the raw normed rows, before the Prism site. */
    int ab = w->q35.ssm_ab_f32 ? WEIGHT_TYPE_F32 : q35_wtype(w);
    tn_dense_matmul_dispatch_batch(r->beta, sb->xb, (const tn_i8 *)w->q35.ssm_beta[layer], ab,
                                   d->dim, d->n_v_heads, m, tp);
    tn_dense_matmul_dispatch_batch(r->alpha, sb->xb, (const tn_i8 *)w->q35.ssm_alpha[layer], ab,
                                   d->dim, d->n_v_heads, m, tp);
    prism_site_apply_rows(w->q35.prism, PRISM_SITE_SSM_IN, sb->xb, d->dim, m);
    tn_dense_matmul_dispatch_batch(r->qkv, sb->xb, (const tn_i8 *)w->q35.ssm_qkv[layer],
                                   q35_wtype(w), d->dim, d->conv_dim, m, tp);
    tn_dense_matmul_dispatch_batch(r->z, sb->xb, (const tn_i8 *)w->q35.ssm_gate[layer],
                                   q35_wtype(w), d->dim, d->value_dim, m, tp);
}

static TernaryError lin_layer(RunState *s, SpecBatchScratch *sb, const TransformerWeights *w,
                              const Config *cfg, const MoEConfig *mc, int layer, int pos, int m,
                              ThreadPool *tp) {
    const Q35Lin d = q35_lin_dims(cfg, mc);
    Q35Rows r;
    memset(&r, 0, sizeof(r));
    if (!rows_alloc_lin(&r, &d, m)) return TN_ERR_OOM;
    if (pos == 0) q35_run_state_reset_layer(s, mc, layer); /* a new sequence starts clean */
    lin_project(sb, w, &d, &r, layer, m, tp);
    for (int k = 0; k < m; k++) { /* conv history and recurrence advance row by row */
        Q35LinBuf b = lin_row(&r, &d, k);
        q35_lin_decay_gates(w, &d, &b, layer);
        q35_lin_conv(s, w, &d, &b, layer);
        q35_lin_recurrence(s, &d, &b, layer);
        q35_lin_gate_norm(w, &d, &b, layer);
        prism_ssm_out_apply(w->q35.prism, b.core_out, s->hb2, d.state_sz, d.n_k_heads, d.n_v_heads);
        if (s->q35.ckpt && k == s->q35.ckpt_row) q35_ckpt_save_layer(s->q35.ckpt, s, layer);
    }
    rows_out_add(sb, r.core, (const tn_i8 *)w->q35.ssm_out[layer], q35_wtype(w), d.value_dim, d.dim,
                 m, tp);
    free(r.arena);
    return TN_OK;
}

TernaryError qwen35_attention_forward_batch(RunState *s, SpecBatchScratch *sb,
                                            const TransformerWeights *w, const Config *cfg,
                                            const MoEConfig *mc, int layer, int pos, int n_tokens,
                                            ThreadPool *tp) {
    if (!qwen35_batch_supported(w, mc, s)) return TN_ERR_UNSUPPORTED;
    if (q35_layer_is_full_attn(mc, layer))
        return full_layer(s, sb, w, cfg, mc, layer, pos, n_tokens, tp);
    return lin_layer(s, sb, w, cfg, mc, layer, pos, n_tokens, tp);
}
