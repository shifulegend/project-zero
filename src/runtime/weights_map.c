/* weights_map: lays a TransformerWeights over the weight section of a native model file (zero
 * copy). The section is a sequence of 64-byte aligned tensors; every position is bounds-checked
 * against the section size. */

#include <stddef.h>
#include <string.h>

#include "core/moe_config.h"
#include "core/moe_weights.h"
#include "core/unpack.h"
#include "core/weights.h"

/* Absolute alignment base of the weight section is 64. */
#define MAP_OFFSET_BASE 64

/* A read position in the section. Once a take runs past the end `err` is set and every later
 * call does nothing, so a caller checks it once per tensor group instead of after each tensor. */
typedef struct {
    tn_i8 *data;
    tn_i8 *ptr;
    size_t size;
    int err;
} MapCursor;

/* Stores the current position in *dest (a pointer slot of any type) and advances by `bytes`. */
static void map_ptr(MapCursor *c, void *dest, size_t bytes) {
    if (c->err) return;
    if ((size_t)(c->ptr - c->data + bytes) > c->size) {
        c->err = 1;
        return;
    }
    void *p = c->ptr;
    memcpy(dest, &p, sizeof p);
    c->ptr += bytes;
}

/* Skips to the next 64-byte boundary of the absolute offset. */
static void map_align(MapCursor *c) {
    if (c->err) return;
    size_t abs_offset = (size_t)(c->ptr - c->data) + MAP_OFFSET_BASE;
    size_t padding    = (64 - (abs_offset % 64)) % 64;
    if (padding == 0) return;
    if ((size_t)(c->ptr - c->data + padding) > c->size) {
        c->err = 1;
        return;
    }
    c->ptr += padding;
}

/* map_ptr followed by the alignment pad. */
static void map_tensor(MapCursor *c, void *dest, size_t bytes) {
    map_ptr(c, dest, bytes);
    map_align(c);
}

/* Copies a 4-byte scale into *dest and aligns. */
static void map_scale(MapCursor *c, float *dest) {
    if (c->err) return;
    if ((size_t)(c->ptr - c->data + 4) > c->size) {
        c->err = 1;
        return;
    }
    memcpy(dest, c->ptr, 4);
    c->ptr += 4;
    map_align(c);
}

/* A packed ternary projection followed by its scale. */
static void map_proj(MapCursor *c, void *dest, size_t packed, float *scale) {
    map_ptr(c, dest, packed);
    map_scale(c, scale);
}

/* MLA path (Phase 17.6): replaces standard wq/wk/wv. Sizes (DeepSeek-V2-Lite example):
 *   mla_wq    : n_heads*(nope+rope) x dim       -> 3072 x 2048
 *   mla_wkv_a : (kv_lora+rope) x dim            -> 576  x 2048
 *   mla_wkv_b : n_kv_heads*(nope+v) x kv_lora   -> 4096 x 512
 * wq[l] and wk[l]/wv[l] are left NULL for MLA layers. */
static void map_mla_attention(MapCursor *c, TransformerWeights *w, const Config *cfg,
                              const MlaDims *md, int l) {
    int dim       = cfg->dim;
    size_t wq_r   = (size_t)cfg->n_heads * (md->qk_nope_head_dim + md->qk_rope_head_dim);
    size_t wkva_r = (size_t)(md->kv_lora_rank + md->qk_rope_head_dim);
    size_t wkvb_r = (size_t)cfg->n_kv_heads * (md->qk_nope_head_dim + md->v_head_dim);

    map_proj(c, &w->mla.wq[l], packed_bytes(wq_r * dim), &w->mla.sq[l]);
    map_proj(c, &w->mla.wkv_a[l], packed_bytes(wkva_r * dim), &w->mla.skv_a[l]);
    map_proj(c, &w->mla.wkv_b[l], packed_bytes(wkvb_r * (size_t)md->kv_lora_rank),
             &w->mla.skv_b[l]);
}

static void map_dense_attention(MapCursor *c, TransformerWeights *w, const Config *cfg, int l) {
    size_t size_q  = (size_t)cfg->dim * cfg->dim;
    size_t size_kv = (size_t)cfg->dim * config_kv_dim(cfg);

    map_proj(c, &w->attn.wq[l], packed_bytes(size_q), &w->attn.sq[l]);
    map_proj(c, &w->attn.wk[l], packed_bytes(size_kv), &w->attn.sk[l]);
    map_proj(c, &w->attn.wv[l], packed_bytes(size_kv), &w->attn.sv[l]);
}

/* Dense FFN gate, up (and BitNet's ffn_sub_norm) and down. */
static void map_dense_ffn(MapCursor *c, TransformerWeights *w, const Config *cfg, int l) {
    size_t size_ffn = (size_t)cfg->dim * cfg->hidden_dim;

    map_proj(c, &w->ffn.w1[l], packed_bytes(size_ffn), &w->ffn.s1[l]);
    map_proj(c, &w->ffn.w3[l], packed_bytes(size_ffn), &w->ffn.s3[l]);
    if (cfg->scale_mode == 0) /* ffn_sub_norm (BitNet only) */
        map_tensor(c, &w->ffn.sub_norm[l], (size_t)cfg->hidden_dim * sizeof(float));
    map_proj(c, &w->ffn.w2[l], packed_bytes(size_ffn), &w->ffn.s2[l]);
}

/* One ternary layer: input norms, attention (MLA or Q/K/V), attn_sub_norm, output projection,
 * dense FFN unless this is a MoE layer. */
static void map_layer(MapCursor *c, TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                      int l) {
    size_t norm_bytes = (size_t)cfg->dim * sizeof(float);

    map_tensor(c, &w->attn.norm[l], norm_bytes);
    map_tensor(c, &w->ffn.norm[l], norm_bytes);
    if (!w->layers_are_ternary) c->err = 1; /* only ternary layers have a known layout */
    if (c->err) return;
    if (mc && mc->mla.enabled)
        map_mla_attention(c, w, cfg, &mc->mla, l);
    else
        map_dense_attention(c, w, cfg, l);
    /* scale_mode=0: ternary + sub_norms (BitNet); scale_mode=2: ternary + MoE, NO sub_norms */
    if (cfg->scale_mode == 0) map_tensor(c, &w->attn.sub_norm[l], norm_bytes);
    map_proj(c, &w->attn.wo[l], packed_bytes((size_t)cfg->dim * cfg->dim), &w->attn.so[l]);
    if (!moe_layer_is_moe(mc, l)) map_dense_ffn(c, w, cfg, l);
}

TernaryError weights_map(TransformerWeights *w, const Config *cfg, const MoEConfig *mc, tn_i8 *data,
                         size_t data_size) {
    MapCursor c = {data, data, data_size, 0};

    /* 1. Token embedding table — bfloat16, 2 bytes per value.
     * Saves ~650 MB vs float32 with zero precision loss (native HF format). */
    map_tensor(&c, &w->token_embedding_table, (size_t)cfg->vocab_size * cfg->dim * sizeof(tn_u16));
    if (c.err) return TN_ERR_INVALID_WEIGHTS;

    /* scale_mode 0 = ternary dense (BitNet), scale_mode 2 = ternary MoE (DeepSeek) */
    w->layers_are_ternary = (cfg->scale_mode == 0 || cfg->scale_mode == 2);

    /* 2. Per-layer weights (DEFINITELY CONFIRMED Microsoft BitNet-b1.58-2B-4T Sequence) */
    for (int l = 0; l < cfg->n_layers; l++) {
        map_layer(&c, w, cfg, mc, l);
        if (c.err) return TN_ERR_INVALID_WEIGHTS;
    }

    /* 3. Final norm */
    map_tensor(&c, &w->rms_final_weight, (size_t)cfg->dim * sizeof(float));
    if (c.err) return TN_ERR_INVALID_WEIGHTS;

    /* 4. Output classifier — weight-tied to bf16 embedding table. */
    w->cls.w          = w->token_embedding_table;
    w->cls.scale      = 1.0f;
    w->cls.is_ternary = false;

    /* 5 & 6. Build INT8 / INT4 quantized classifier variants. */
    weights_build_classifier_quant(w, cfg);

    /* 7. MoE expert weights (immediately follows the regular weight section) */
    if (mc && mc->is_moe) return moe_weights_map(w, cfg, mc, data, data_size, &c.ptr);
    return TN_OK;
}
