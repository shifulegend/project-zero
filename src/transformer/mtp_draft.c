#include "transformer/mtp_draft.h"

#include <math.h>
#include <string.h>

#include "math/simd_core_ops.h"
#include "math/simd_vec_ops.h"
#include "transformer/attn_flat_kv.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/embedding.h"
#include "transformer/forward_head.h"
#include "transformer/qwen35_parts.h"

/* One token's temporaries, carved out of MtpHead.scratch (sizes: see gguf_load_mtp.c). */
typedef struct {
    float *cat, *cur, *res, *xb, *qf, *kb, *vb, *ac, *hb, *hb2;
} MtpBuf;

static MtpBuf mtp_buf(const MtpHead *m) {
    size_t d = (size_t)m->dim, q = (size_t)m->n_head * m->head_dim;
    size_t kv = (size_t)m->n_kv_h * m->head_dim, h = (size_t)m->hidden;
    MtpBuf b;
    b.cat = m->scratch;
    b.cur = b.cat + 2 * d;
    b.res = b.cur + d;
    b.xb  = b.res + d;
    b.qf  = b.xb + d;
    b.kb  = b.qf + 2 * q;
    b.vb  = b.kb + kv;
    b.ac  = b.vb + kv;
    b.hb  = b.ac + q;
    b.hb2 = b.hb + h;
    return b;
}

static void mat(float *out, const float *x, const MtpHead *m, int which, int n, int d,
                ThreadPool *tp) {
    tn_dense_matmul_dispatch(out, x, (const tn_i8 *)m->mat[which], WEIGHT_TYPE_F16, n, d, tp);
}

/* cur = eh_proj(concat(enorm(embed(token)), hnorm(h_prev))). */
static void mtp_merge(const MtpHead *m, const MtpBuf *b, const TransformerWeights *w,
                      const Config *cfg, int token, const float *h_prev, ThreadPool *tp) {
    int d = m->dim;
    embed_token_q35(b->cat, token, &w->q35, d);
    tn_rmsnorm(b->cat, b->cat, m->norm[MTP_ENORM], d, cfg->rms_norm_eps);
    tn_rmsnorm(b->cat + d, h_prev, m->norm[MTP_HNORM], d, cfg->rms_norm_eps);
    mat(b->cur, b->cat, m, MTP_EH, 2 * d, d, tp);
}

/* Per-head Q/K RMSNorm and partial rotary at pos (q is laid out [head][query | gate]). */
static void mtp_norm_rope(const MtpHead *m, const MtpBuf *b, const RunState *s, float eps,
                          int pos) {
    int hd = m->head_dim;
    for (int h = 0; h < m->n_head; h++) {
        float *q = b->qf + (size_t)h * 2 * hd;
        tn_rmsnorm(q, q, m->norm[MTP_Q_NORM], hd, eps);
        rope_apply_neox_partial(q, s->q35.rope_freq, m->rope_dim, pos);
    }
    for (int k = 0; k < m->n_kv_h; k++) {
        float *kk = b->kb + (size_t)k * hd;
        tn_rmsnorm(kk, kk, m->norm[MTP_K_NORM], hd, eps);
        rope_apply_neox_partial(kk, s->q35.rope_freq, m->rope_dim, pos);
    }
}

/* Attention against the block's own cache, with the sigmoid output gate. */
static void mtp_attend(const MtpHead *m, const MtpBuf *b, const RunState *s, int pos) {
    int hd = m->head_dim, kv_mul = m->n_head / m->n_kv_h;
    for (int h = 0; h < m->n_head; h++) {
        const float *q = b->qf + (size_t)h * 2 * hd, *gate = q + hd;
        float *out = b->ac + (size_t)h * hd;
        attn_flat_head(&s->sw, m->key_cache, m->value_cache, h / kv_mul, m->max_seq, hd, pos, q,
                       s->att + (size_t)h * m->max_seq, out);
        for (int i = 0; i < hd; i++) out[i] *= 1.0f / (1.0f + expf(-gate[i]));
    }
}

/* The block's attention half: norm, q/k/v, rotary, cache, attend, output projection, residual. */
static void mtp_attention(MtpHead *m, const MtpBuf *b, const RunState *s, const Config *cfg,
                          int pos, ThreadPool *tp) {
    int d = m->dim, q = m->n_head * m->head_dim, kv = m->n_kv_h * m->head_dim;
    memcpy(b->res, b->cur, (size_t)d * sizeof(float));
    tn_rmsnorm(b->xb, b->cur, m->norm[MTP_ATTN_NORM], d, cfg->rms_norm_eps);
    mat(b->qf, b->xb, m, MTP_WQ, d, 2 * q, tp);
    mat(b->kb, b->xb, m, MTP_WK, d, kv, tp);
    mat(b->vb, b->xb, m, MTP_WV, d, kv, tp);
    mtp_norm_rope(m, b, s, cfg->rms_norm_eps, pos);
    attn_flat_store(m->key_cache, m->value_cache, m->n_kv_h, m->max_seq, m->head_dim,
                    sw_map_position(&s->sw, pos), b->kb, b->vb);
    mtp_attend(m, b, s, pos);
    mat(b->xb, b->ac, m, MTP_WO, q, d, tp);
    tn_vec_add(b->cur, b->res, b->xb, d);
}

/* The block's SwiGLU half with its post-attention norm and residual. */
static void mtp_ffn(const MtpHead *m, const MtpBuf *b, const Config *cfg, ThreadPool *tp) {
    int d = m->dim, h = m->hidden;
    memcpy(b->res, b->cur, (size_t)d * sizeof(float));
    tn_rmsnorm(b->xb, b->cur, m->norm[MTP_POST_NORM], d, cfg->rms_norm_eps);
    mat(b->hb, b->xb, m, MTP_GATE, d, h, tp);
    mat(b->hb2, b->xb, m, MTP_UP, d, h, tp);
    tn_silu(b->hb, h);
    tn_vec_mul(b->hb, b->hb, b->hb2, h);
    mat(b->xb, b->hb, m, MTP_DOWN, h, d, tp);
    tn_vec_add(b->cur, b->res, b->xb, d);
}

float *mtp_draft_step(MtpHead *m, RunState *s, const TransformerWeights *w, const Config *cfg,
                      int token, const float *h_prev, int pos, int want_logits, ThreadPool *tp) {
    MtpBuf b = mtp_buf(m);
    mtp_merge(m, &b, w, cfg, token, h_prev, tp);
    mtp_attention(m, &b, s, cfg, pos, tp);
    mtp_ffn(m, &b, cfg, tp);
    if (!want_logits) return NULL; /* cache-only step: the K/V rows are all that is needed */
    tn_rmsnorm(s->x, b.cur, m->norm[MTP_HEAD_NORM], m->dim, cfg->rms_norm_eps);
    forward_head_classify(cfg, w, s, tp); /* Prism head site, then the shared output head */
    return s->logits;
}
