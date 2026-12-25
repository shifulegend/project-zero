#include "transformer/embedding.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "core/gguf_quant.h"
#include "core/q2_0_layout.h"
#include "math/prism_fold.h"

/* Q2_0 embedding row for either packing (core/q2_0_layout.h): row bytes = dim/group blocks. */
void embed_token_q2_0(float *out, int token, const void *embd_q2_0_raw, int dim, int group) {
    size_t row_bytes   = (size_t)(dim / group) * (size_t)tn_q2_0_block_bytes(group);
    const uint8_t *row = (const uint8_t *)embd_q2_0_raw + (size_t)token * row_bytes;
    gguf_dequant_q2_0_g(out, row, (size_t)dim, group);
}

void embed_token_q35(float *out, int token, const WeightsQwen35 *q, int dim) {
    embed_token_q2_0(out, token, q->token_embd_raw, dim, q->q2_0_group);
    prism_embed_apply(q->prism, out, dim);
}

void embed_token(float *out, int token, const float *embd_f32, const tn_u16 *embedding_table,
                 int dim) {
    if (embd_f32) {
        /* F32 path: direct copy — matches llama.cpp's ggml_get_rows().
         * Q4_K → F32 dequant stored at load time, no BF16 intermediate. */
        memcpy(out, embd_f32 + (size_t)token * dim, (size_t)dim * sizeof(float));
    } else {
        /* BF16 path: bit-shift tn_u16 → float32.
         * Used by .bin models and BF16/F16/F32 GGUF embeddings. */
        const tn_u16 *row = &embedding_table[(size_t)token * dim];
        for (int i = 0; i < dim; i++) {
            tn_u32 f = (tn_u32)row[i] << 16;
            memcpy(&out[i], &f, sizeof(float));
        }
    }
}
