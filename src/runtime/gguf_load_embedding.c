/* gguf_load_embedding.c — the token embedding table of the dense GGUF path: BF16 zero-copy,
 * F32 / F16 converted, block-quantised types dequantised (keeping the exact float table for the
 * lookup and a BF16 copy for the weight-tied classifier). */

#include <stdlib.h>
#include <string.h>

#include "core/fp16.h"
#include "core/gguf_quant.h"
#include "core/log.h"
#include "memory/mapped_file.h"
#include "runtime/gguf_load_util.h"

/* Registers `buf` as the BF16 embedding table: owned by the store, and the file pages behind the
 * tensor are no longer needed. Frees buf and fails on an out-of-memory store. */
static TernaryError adopt_bf16_table(TransformerWeights *w, const GGUFTensor *t, tn_u16 *buf,
                                     GGUFWeightStore *store) {
    if (gguf_ld_store_add(store, buf) != 0) {
        free(buf);
        return TN_ERR_OOM;
    }
    w->token_embedding_table = buf;
    mapped_file_release(t->data, t->size_bytes);
    return TN_OK;
}

/* F32 -> BF16: keep the upper 16 bits of the IEEE 754 representation. */
static TernaryError embedding_from_f32(TransformerWeights *w, const GGUFTensor *t, size_t n,
                                       GGUFWeightStore *store) {
    tn_u16 *buf = (tn_u16 *)malloc(n * sizeof(tn_u16));
    if (!buf) return TN_ERR_OOM;
    const float *src = (const float *)t->data;
    for (size_t i = 0; i < n; i++) buf[i] = gguf_ld_f32_to_bf16_trunc(src[i]);
    return adopt_bf16_table(w, t, buf, store);
}

/* F16 -> F32 -> BF16. */
static TernaryError embedding_from_f16(TransformerWeights *w, const GGUFTensor *t, size_t n,
                                       GGUFWeightStore *store) {
    tn_u16 *buf = (tn_u16 *)malloc(n * sizeof(tn_u16));
    if (!buf) return TN_ERR_OOM;
    const uint16_t *src = (const uint16_t *)t->data;
    for (size_t i = 0; i < n; i++) buf[i] = gguf_ld_f32_to_bf16_trunc(tn_fp16_to_f32(src[i]));
    return adopt_bf16_table(w, t, buf, store);
}

static int is_dequantisable(GGUFType type) {
    switch (type) {
        case GGUF_TYPE_Q4_K:
        case GGUF_TYPE_Q8_0:
        case GGUF_TYPE_Q4_0:
        case GGUF_TYPE_Q5_0:
        case GGUF_TYPE_Q5_1:
        case GGUF_TYPE_Q5_K:
        case GGUF_TYPE_Q6_K:
            return 1;
        default:
            return 0;
    }
}

/* Dequantise -> F32 kept as embd_f32 (exact llama.cpp path), plus a BF16 copy for the classifier
 * (wcls weight-tied). */
static TernaryError embedding_from_quant(TransformerWeights *w, const GGUFTensor *t, size_t n,
                                         GGUFWeightStore *store) {
    float *ftmp = (float *)malloc(n * sizeof(float));
    if (!ftmp) return TN_ERR_OOM;
    gguf_ld_dequant(t->type, ftmp, t->data, n); /* the type is one of the seven above */
    /* Keep F32 buffer for embedding lookup — registered in store for cleanup */
    if (gguf_ld_store_add(store, ftmp) != 0) {
        free(ftmp);
        return TN_ERR_OOM;
    }
    w->embd_f32 = ftmp;

    tn_u16 *buf = (tn_u16 *)malloc(n * sizeof(tn_u16));
    if (!buf) return TN_ERR_OOM;
    for (size_t i = 0; i < n; i++) buf[i] = gguf_ld_f32_to_bf16_trunc(ftmp[i]);
    return adopt_bf16_table(w, t, buf, store);
}

/* Token embedding table (vocab_size × dim).
 *
 * BF16/F16/F32 on-disk → stored as BF16 (tn_u16) for classifier (wcls),
 * embd_f32 stays NULL → embed_token uses BF16 bit-shift path.
 *
 * Quantized on-disk (Q4_K etc.) → dequant to F32 kept in embd_f32 so that
 * embed_token does a direct memcpy — exactly llama.cpp's ggml_get_rows path
 * (Q4_K → F32, no BF16 intermediate, no precision loss from truncation).
 * A separate BF16 copy is still built and kept in token_embedding_table for
 * the classifier (wcls weight-tied path). */
TernaryError gguf_ld_dense_embedding(TransformerWeights *w, const Config *cfg,
                                     const GGUFHeader *hdr, GGUFWeightStore *store) {
    const GGUFTensor *t = gguf_find_tensor(hdr, "token_embd.weight");
    if (!t) {
        TN_LOG_ERR("gguf_loader", "[gguf_loader] missing 'token_embd.weight'\n");
        return TN_ERR_INVALID_WEIGHTS;
    }
    size_t n = (size_t)cfg->vocab_size * (size_t)cfg->dim;
    if (t->type == GGUF_TYPE_BF16) {
        /* Zero-copy: BF16 is already uint16 layout, identical to tn_u16 */
        w->token_embedding_table = (tn_u16 *)t->data;
        return TN_OK;
    }
    if (t->type == GGUF_TYPE_F32) return embedding_from_f32(w, t, n, store);
    if (t->type == GGUF_TYPE_F16) return embedding_from_f16(w, t, n, store);
    if (is_dequantisable(t->type)) return embedding_from_quant(w, t, n, store);
    TN_LOG_ERR("gguf_loader",
               "[gguf_loader] unsupported embedding type %d ('%s')\n"
               "[gguf_loader] Supported embedding types: F32, F16, BF16\n",
               (int)t->type, gguf_type_name(t->type));
    return TN_ERR_INVALID_WEIGHTS;
}
