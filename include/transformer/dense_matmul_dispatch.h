#ifndef TN_DENSE_MATMUL_DISPATCH_H
#define TN_DENSE_MATMUL_DISPATCH_H

/* Shared per-projection matmul dispatch for the generic dense forward path
 * (attention.c / ffn.c). Each projection (wq/wk/wv/wo/w1/w2/w3) carries its
 * own WEIGHT_TYPE_* (see weights.h) since mixed-precision GGUF schemes such
 * as Q4_K_M assign different quant types to different tensor roles within
 * the same model. Centralized here so the dispatch logic exists in exactly
 * one place, not duplicated (and liable to drift) across both call sites. */

#include <stdlib.h>

#include "core/gguf_reader.h"
#include "core/q2_0_layout.h"
#include "core/weights.h"
#include "math/batched_matmul.h"
#include "math/matmul_f16.h"
#include "math/matmul_q2_0.h"
#include "math/matmul_q4k.h"
#include "math/matmul_q4k_x8.h"
#include "math/matmul_q6k.h"
#include "math/parallel_matmul.h"
#include "math/q8_0_act.h"
#include "threading/thread_pool.h"

/* Bound for the stack Q8K activation buffer below — matches
 * ATTN_PREQ_BUF_SIZE/FFN_PREQ_BUF_SIZE's 16384-element cap (attention.c,
 * ffn.c) expressed in 256-element Q8K blocks. */
#define TN_DENSE_DISPATCH_MAX_Q8K_BLOCKS 64

static inline void tn_dense_matmul_dispatch(float *out, const float *x, const tn_i8 *w, int wtype,
                                            int n, int d, ThreadPool *tp) {
    switch (wtype) {
        case WEIGHT_TYPE_F16:
            parallel_matmul_f16(out, x, (const tn_u16 *)w, n, d, tp);
            break;
        case WEIGHT_TYPE_Q4K:
            parallel_matmul_q4k(out, x, (const uint8_t *)w, n, d, tp);
            break;
        case WEIGHT_TYPE_Q4K_X8: {
            int n_blocks = n / 256;
            TnQ8KActBlock acts[TN_DENSE_DISPATCH_MAX_Q8K_BLOCKS];
            tn_quantize_q8k(acts, x, n_blocks);
            parallel_matmul_q4k_x8_preq(out, acts, (const TnQ4KX8Block *)w, n_blocks, d, tp);
            break;
        }
        case WEIGHT_TYPE_Q2_0:
            parallel_matmul_q2_0(out, x, (const uint8_t *)w, n, d, tp);
            break;
        case WEIGHT_TYPE_Q2_0_G64:
            parallel_matmul_q2_0_g(out, x, (const uint8_t *)w, n, d, TN_Q2_0_G64, tp);
            break;
        case WEIGHT_TYPE_Q6K:
            parallel_matmul_q6k(out, x, (const uint8_t *)w, n, d, tp);
            break;
        case WEIGHT_TYPE_Q5_0:
            parallel_matmul_q8a(out, x, (const uint8_t *)w, GGUF_TYPE_Q5_0, n, d, tp);
            break;
        case WEIGHT_TYPE_Q5_1:
            parallel_matmul_q8a(out, x, (const uint8_t *)w, GGUF_TYPE_Q5_1, n, d, tp);
            break;
        case WEIGHT_TYPE_Q8_0:
            parallel_matmul_q8a(out, x, (const uint8_t *)w, GGUF_TYPE_Q8_0, n, d, tp);
            break;
        default: /* WEIGHT_TYPE_F32 */
            parallel_matmul_float32(out, x, (const float *)w, n, d, tp);
            break;
    }
}

/* True for weight types that consume pre-quantized Q8K activation blocks
 * (Q4K and its x8-repacked variant) — used by attention.c/ffn.c to decide
 * whether Q/K/V (or gate/up) share a single quantize-once Q8K buffer
 * instead of each independently re-quantizing the same input. */
static inline int tn_is_q4k_family(int wtype) {
    return wtype == WEIGHT_TYPE_Q4K || wtype == WEIGHT_TYPE_Q4K_X8;
}

/* Like tn_dense_matmul_dispatch but takes pre-quantized Q8K activation
 * blocks — caller must have already checked tn_is_q4k_family(wtype). */
static inline void tn_dense_matmul_dispatch_preq(float *out, const TnQ8KActBlock *acts,
                                                 const tn_i8 *w, int wtype, int n, int d,
                                                 ThreadPool *tp) {
    if (wtype == WEIGHT_TYPE_Q4K_X8) {
        parallel_matmul_q4k_x8_preq(out, acts, (const TnQ4KX8Block *)w, n / 256, d, tp);
    } else {
        parallel_matmul_q4k_preq(out, acts, (const uint8_t *)w, n, d, tp);
    }
}

/* Phase 18 (speculative decoding): batched variant of
 * tn_dense_matmul_dispatch() — `x` is [n_tokens][n] row-major, `out` is
 * [n_tokens][d] row-major (see include/math/batched_matmul.h).
 *
 * WEIGHT_TYPE_F16, F32, Q4_K, Q4_K_X8, Q6_K and (2026-10-22) Q8_0/Q5_0/Q5_1 get real batched
 * kernels (each weight row read from RAM once, reused across all n_tokens candidates). Q2_0 still
 * falls back to n_tokens sequential single-token calls through the exact same per-token dispatch
 * above -- correct (matches the non-batched forward pass bit-for-bit), but without the
 * RAM-bandwidth win for those formats. Documented Phase 18-B follow-up, not silently accepted --
 * see docs/architecture/IMPLEMENTATION_PLAN.md's Phase 18 section and docs/ai/decision-log.md. */
static inline void tn_dense_matmul_dispatch_batch(float *out, const float *x, const tn_i8 *w,
                                                  int wtype, int n, int d, int n_tokens,
                                                  ThreadPool *tp) {
    if (wtype == WEIGHT_TYPE_F16) {
        tn_matmul_f16_batch(out, x, (const tn_u16 *)w, n, d, n_tokens, tp);
        return;
    }
    /* Phase 18-B: Q4_K and its x8-repacked form read the weights once per
     * batch too (bit-identical to the per-token loop below). */
    if (wtype == WEIGHT_TYPE_F32) {
        tn_matmul_f32_batch(out, x, (const float *)w, n, d, n_tokens, tp);
        return;
    }
    if (wtype == WEIGHT_TYPE_Q2_0 ||
        wtype == WEIGHT_TYPE_Q2_0_G64) { /* one pass over the weights */
        parallel_matmul_q2_0_rows(out, x, n_tokens, (const uint8_t *)w, n, d,
                                  wtype == WEIGHT_TYPE_Q2_0 ? TN_Q2_0_G128 : TN_Q2_0_G64, tp);
        return;
    }
    if (wtype == WEIGHT_TYPE_Q6K) {
        parallel_matmul_q6k_tokens(out, x, (const uint8_t *)w, n, d, n_tokens, tp);
        return;
    }
    if (wtype == WEIGHT_TYPE_Q4K) {
        parallel_matmul_q4k_tokens(out, x, (const uint8_t *)w, n, d, n_tokens, tp);
        return;
    }
    /* 2026-10-22 (Phase 23 batched decode): Q8_0/Q5_0/Q5_1 read each weight
     * row once per batch as well. */
    if (wtype == WEIGHT_TYPE_Q8_0 || wtype == WEIGHT_TYPE_Q5_0 || wtype == WEIGHT_TYPE_Q5_1) {
        int gt = wtype == WEIGHT_TYPE_Q8_0   ? GGUF_TYPE_Q8_0
                 : wtype == WEIGHT_TYPE_Q5_0 ? GGUF_TYPE_Q5_0
                                             : GGUF_TYPE_Q5_1;
        if (parallel_matmul_q8a_tokens(out, x, (const uint8_t *)w, gt, n, d, n_tokens, tp) == 0)
            return;
    }
    if (wtype == WEIGHT_TYPE_Q4K_X8) {
        int n_blocks = n / 256;
        TnQ8KActBlock *acts =
            (TnQ8KActBlock *)malloc((size_t)n_tokens * n_blocks * sizeof(TnQ8KActBlock));
        if (acts) {
            for (int k = 0; k < n_tokens; k++)
                tn_quantize_q8k(acts + (size_t)k * n_blocks, x + (size_t)k * n, n_blocks);
            parallel_matmul_q4k_x8_tokens_preq(out, acts, (const TnQ4KX8Block *)w, n_blocks, d,
                                               n_tokens, tp);
            free(acts);
            return;
        }
    }
    for (int k = 0; k < n_tokens; k++) {
        tn_dense_matmul_dispatch(out + (size_t)k * d, x + (size_t)k * n, w, wtype, n, d, tp);
    }
}

#endif /* TN_DENSE_MATMUL_DISPATCH_H */
