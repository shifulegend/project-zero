#include "runtime/gguf_load_mtp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/fp16.h"
#include "core/log.h"
#include "memory/aligned_alloc.h"
#include "runtime/gguf_load_util.h"

/* One row of the tensor table: its name suffix and the shape the model dimensions imply. */
typedef struct {
    const char *suffix;
    size_t in, out;
} MtpShape;

/* The block's own tensor name, e.g. "blk.64.attn_q.weight". */
static const GGUFTensor *mtp_tensor(const GGUFHeader *hdr, int layer, const char *suffix) {
    char name[GGUF_MAX_KEY_LEN];
    snprintf(name, sizeof(name), "blk.%d.%s.weight", layer, suffix);
    const GGUFTensor *t = gguf_find_tensor(hdr, name);
    if (!t) TN_LOG_ERR("mtp", "[mtp] missing tensor '%s'\n", name);
    return t;
}

static int shape_ok(const GGUFTensor *t, size_t in, size_t out) {
    return t->n_dims == 2 && t->dims[0] == in && t->dims[1] == out;
}

/* Dequantises one projection to F32, then stores it as F16 (the draft head only proposes tokens;
 * the target model verifies every one). */
static tn_u16 *load_mat_f16(const GGUFTensor *t, size_t in, size_t out) {
    size_t n   = in * out;
    float *f   = (float *)malloc(n * sizeof(float));
    tn_u16 *h  = (tn_u16 *)malloc(n * sizeof(tn_u16));
    int failed = !f || !h || gguf_ld_dequant(t->type, f, t->data, n) != 0;
    for (size_t i = 0; !failed && i < n; i++) h[i] = tn_fp32_to_fp16(f[i]);
    free(f);
    if (failed) {
        free(h);
        return NULL;
    }
    return h;
}

static float *load_norm(const GGUFTensor *t, size_t n) {
    float *f = (float *)malloc(n * sizeof(float));
    if (f && gguf_ld_dequant(t->type, f, t->data, n) != 0) {
        free(f);
        return NULL;
    }
    return f;
}

static TernaryError load_mats(MtpHead *m, const GGUFHeader *hdr, int layer) {
    static const char *const names[MTP_N_MATS] = {"nextn.eh_proj", "attn_q",      "attn_k",
                                                  "attn_v",        "attn_output", "ffn_gate",
                                                  "ffn_up",        "ffn_down"};
    size_t d = (size_t)m->dim, h = (size_t)m->hidden;
    size_t q = (size_t)m->n_head * m->head_dim, kv = (size_t)m->n_kv_h * m->head_dim;
    const MtpShape sh[MTP_N_MATS] = {{0, 2 * d, d}, {0, d, 2 * q}, {0, d, kv}, {0, d, kv},
                                     {0, q, d},     {0, d, h},     {0, d, h},  {0, h, d}};
    for (int i = 0; i < MTP_N_MATS; i++) {
        const GGUFTensor *t = mtp_tensor(hdr, layer, names[i]);
        if (!t || !shape_ok(t, sh[i].in, sh[i].out)) return TN_ERR_INVALID_WEIGHTS;
        m->mat[i] = load_mat_f16(t, sh[i].in, sh[i].out);
        if (!m->mat[i]) return TN_ERR_OOM;
    }
    return TN_OK;
}

static TernaryError load_norms(MtpHead *m, const GGUFHeader *hdr, int layer) {
    static const char *const names[MTP_N_NORMS] = {
        "nextn.enorm", "nextn.hnorm",           "attn_norm", "post_attention_norm", "attn_q_norm",
        "attn_k_norm", "nextn.shared_head_norm"};
    size_t d = (size_t)m->dim, hd = (size_t)m->head_dim;
    const size_t len[MTP_N_NORMS] = {d, d, d, d, hd, hd, d};
    for (int i = 0; i < MTP_N_NORMS; i++) {
        const GGUFTensor *t = mtp_tensor(hdr, layer, names[i]);
        if (!t || t->n_dims != 1 || t->dims[0] != len[i]) return TN_ERR_INVALID_WEIGHTS;
        m->norm[i] = load_norm(t, len[i]);
        if (!m->norm[i]) return TN_ERR_OOM;
    }
    return TN_OK;
}

/* Floats of one token's temporaries: see mtp_draft.c for the layout. */
static size_t scratch_elems(const MtpHead *m) {
    size_t q = (size_t)m->n_head * m->head_dim, kv = (size_t)m->n_kv_h * m->head_dim;
    return 5 * (size_t)m->dim + 3 * q + 2 * kv + 2 * (size_t)m->hidden;
}

static TernaryError alloc_state(MtpHead *m) {
    size_t kv      = (size_t)m->n_kv_h * m->max_seq * m->head_dim;
    m->key_cache   = (float *)tn_aligned_calloc(kv, sizeof(float), 64);
    m->value_cache = (float *)tn_aligned_calloc(kv, sizeof(float), 64);
    m->scratch     = (float *)tn_aligned_calloc(scratch_elems(m), sizeof(float), 64);
    return m->key_cache && m->value_cache && m->scratch ? TN_OK : TN_ERR_OOM;
}

TernaryError mtp_load(MtpHead *m, const GGUFHeader *hdr, const Config *cfg, const MoEConfig *mc,
                      int max_seq) {
    memset(m, 0, sizeof(*m));
    int layer = cfg->n_layers; /* the block follows the main layers */
    if (!mc || !mc->has_linear_attn || !mtp_tensor(hdr, layer, "nextn.eh_proj"))
        return TN_ERR_UNSUPPORTED;
    m->dim         = cfg->dim;
    m->hidden      = cfg->hidden_dim;
    m->n_head      = cfg->n_heads;
    m->n_kv_h      = cfg->n_kv_heads;
    m->head_dim    = mc->attn_head_dim;
    m->rope_dim    = mc->attn_rope_dim > 0 ? mc->attn_rope_dim : m->head_dim;
    m->max_seq     = max_seq;
    TernaryError e = load_mats(m, hdr, layer);
    if (e == TN_OK) e = load_norms(m, hdr, layer);
    if (e == TN_OK) e = alloc_state(m);
    if (e != TN_OK) mtp_free(m);
    return e;
}

void mtp_free(MtpHead *m) {
    for (int i = 0; i < MTP_N_MATS; i++) free(m->mat[i]);
    for (int i = 0; i < MTP_N_NORMS; i++) free(m->norm[i]);
    tn_aligned_free(m->key_cache);
    tn_aligned_free(m->value_cache);
    tn_aligned_free(m->scratch);
    memset(m, 0, sizeof(*m));
}
