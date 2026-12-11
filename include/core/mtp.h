#ifndef TN_CORE_MTP_H
#define TN_CORE_MTP_H
/*
 * The multi-token-prediction ("nextn") block of a Qwen3.5/3.6 GGUF: one extra full-attention layer
 * plus the eh_proj that merges the next token's embedding with the previous position's hidden
 * state. It drafts the token after the one just sampled, so a verify pass can check two tokens for
 * the price of one pass over the weights. Its weights are Q4_0 in the file and are held as F16 here.
 */
#include <stdint.h>

#include "core/platform.h"

enum { MTP_EH, MTP_WQ, MTP_WK, MTP_WV, MTP_WO, MTP_GATE, MTP_UP, MTP_DOWN, MTP_N_MATS };
enum {
    MTP_ENORM,
    MTP_HNORM,
    MTP_ATTN_NORM,
    MTP_POST_NORM,
    MTP_Q_NORM,
    MTP_K_NORM,
    MTP_HEAD_NORM,
    MTP_N_NORMS
};

typedef struct MtpHead {
    int dim, hidden, n_head, n_kv_h, head_dim, rope_dim, max_seq;
    tn_u16 *mat[MTP_N_MATS]; /* F16 projections, row-major [out][in] */
    float
        *norm[MTP_N_NORMS]; /* F32 norm weights (enorm and hnorm are [dim], q/k norms [head_dim]) */
    float *key_cache, *value_cache; /* [n_kv_h][max_seq][head_dim], the block's own KV */
    float *scratch;                 /* one token's temporaries */
} MtpHead;

void mtp_free(MtpHead *m);

#endif /* TN_CORE_MTP_H */
