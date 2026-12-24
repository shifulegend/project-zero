#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "core/weights.h"
#include "math/batched_matmul.h"
#include "math/parallel_matmul.h"
#include "math/simd_vec_ops.h"

/**
 * Batched classifier-format matmuls (BF16 / block-quantized INT8 / packed
 * INT4). See include/math/batched_matmul.h for the layout convention and
 * the bandwidth-reuse rationale.
 *
 * 2026-09-24 rewrite: see batched_matmul_f16.c's matching header comment for
 * the full root-cause writeup (docs/ai/mistakes.md has the real-model
 * measurement). Same fix applied to all three formats here: dequantize each
 * row to F32 ONCE per row, then reuse the SIMD-dispatched tn_vec_dot() for
 * each of the n_tokens dot products against that row -- the classifier
 * matmul's output width is vocab_size (tens of thousands for real models),
 * making it one of the largest-FLOP calls in the whole forward pass, so a
 * scalar-per-token accumulator here was especially costly.
 */

/* ── BF16 ────────────────────────────────────────────────────────────────── */

void tn_matmul_bf16_batch(float *out, const float *x, const tn_u16 *w, int n, int d, int n_tokens,
                          ThreadPool *tp) {
    /* 2026-10-22: the fused SIMD kernel in parallel_matmul.c (an AVX2 TU)
     * replaces the convert-then-dot task below, which was ~20x slower than
     * the single-token kernel at one row (Phase 23 batched decode). */
    parallel_matmul_bf16_tokens(out, x, w, n, d, n_tokens, tp);
}

/* ── INT8, block-quantized (TN_CLS_QUANT_BLOCK elements/block) ────────────── */

typedef struct {
    float *out;
    const float *x;
    const tn_u8 *w;
    const float *scales;
    int n, d, n_tokens, n_blocks;
} I8BatchArgs;

/* Scalar dot of one INT8 row with xk, block by block with each block's scale. */
static float i8_dot_scalar(const tn_u8 *row, const float *row_scales, const float *xk, int n,
                           int nb) {
    float total = 0.0f;
    for (int b = 0; b < nb; b++) {
        int blk_start = b * TN_CLS_QUANT_BLOCK;
        int blk_len   = n - blk_start;
        if (blk_len > TN_CLS_QUANT_BLOCK) blk_len = TN_CLS_QUANT_BLOCK;
        const tn_u8 *brow = row + blk_start;
        const float *bx   = xk + blk_start;
        float val         = 0.0f;
        for (int j = 0; j < blk_len; j++) {
            val += (float)((int)brow[j] - 128) * bx[j];
        }
        total += val * row_scales[b];
    }
    return total;
}

/* OOM fallback (no row buffer): original scalar-per-token path, still correct. */
static void i8_rows_scalar(const I8BatchArgs *a, int start, int end) {
    for (int i = start; i < end; i++) {
        const tn_u8 *row        = a->w + (size_t)i * a->n;
        const float *row_scales = a->scales + (size_t)i * a->n_blocks;
        for (int k = 0; k < a->n_tokens; k++) {
            const float *xk              = a->x + (size_t)k * a->n;
            a->out[(size_t)k * a->d + i] = i8_dot_scalar(row, row_scales, xk, a->n, a->n_blocks);
        }
    }
}

/* Dequantize one row to F32 ONCE, folding each block's scale in directly -- turns the
 * per-token cost into a single plain dot product over the whole row, not a nested
 * block/element loop repeated per token. */
static inline void i8_row_dequant(float *row_f32, const tn_u8 *row, const float *row_scales, int n,
                                  int nb) {
    for (int b = 0; b < nb; b++) {
        int blk_start = b * TN_CLS_QUANT_BLOCK;
        int blk_len   = n - blk_start;
        if (blk_len > TN_CLS_QUANT_BLOCK) blk_len = TN_CLS_QUANT_BLOCK;
        float s = row_scales[b];
        for (int j = 0; j < blk_len; j++) {
            row_f32[blk_start + j] = (float)((int)row[blk_start + j] - 128) * s;
        }
    }
}

static void matmul_i8_batch_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const I8BatchArgs *a = (const I8BatchArgs *)arg;
    const int nb         = a->n_blocks;

    float *row_f32 = (float *)malloc((size_t)a->n * sizeof(float));
    if (!row_f32) {
        i8_rows_scalar(a, start, end);
        return;
    }

    for (int i = start; i < end; i++) {
        const tn_u8 *row        = a->w + (size_t)i * a->n;
        const float *row_scales = a->scales + (size_t)i * nb;
        i8_row_dequant(row_f32, row, row_scales, a->n, nb);
        for (int k = 0; k < a->n_tokens; k++) {
            const float *xk              = a->x + (size_t)k * a->n;
            a->out[(size_t)k * a->d + i] = tn_vec_dot(row_f32, xk, a->n);
        }
    }
    free(row_f32);
}

void tn_matmul_i8_batch(float *out, const float *x, const tn_u8 *w, const float *scales, int n,
                        int d, int n_tokens, ThreadPool *tp) {
    int n_blocks     = (n + TN_CLS_QUANT_BLOCK - 1) / TN_CLS_QUANT_BLOCK;
    I8BatchArgs args = {.out      = out,
                        .x        = x,
                        .w        = w,
                        .scales   = scales,
                        .n        = n,
                        .d        = d,
                        .n_tokens = n_tokens,
                        .n_blocks = n_blocks};
    if (!tp) {
        matmul_i8_batch_task(&args, 0, 0, d);
        return;
    }
    threadpool_dispatch(tp, matmul_i8_batch_task, &args, d);
}

/* ── INT4, packed 2/byte, block-quantized ──────────────────────────────────
 * Unsigned storage with +8 bias: signed value + 8 -> [1, 15]. */

typedef struct {
    float *out;
    const float *x;
    const tn_u8 *w;
    const float *scales;
    int n, d, n_tokens, n_blocks;
} I4BatchArgs;

/* Unsigned nibble j of a packed INT4 row, minus the +8 bias: [-7, 7]. */
static inline int i4_nibble(const tn_u8 *row, int abs_j) {
    int nibble;
    if (abs_j & 1)
        nibble = (row[abs_j / 2] >> 4) & 0x0F;
    else
        nibble = row[abs_j / 2] & 0x0F;
    return nibble - 8;
}

/* Scalar dot of one packed INT4 row with xk, block by block with each block's scale. */
static float i4_dot_scalar(const tn_u8 *row, const float *row_scales, const float *xk, int n,
                           int nb) {
    float total = 0.0f;
    for (int b = 0; b < nb; b++) {
        int blk_start = b * TN_CLS_QUANT_BLOCK;
        int blk_len   = n - blk_start;
        if (blk_len > TN_CLS_QUANT_BLOCK) blk_len = TN_CLS_QUANT_BLOCK;
        const float *bx = xk + blk_start;
        float val       = 0.0f;
        for (int j = 0; j < blk_len; j++) {
            val += (float)i4_nibble(row, blk_start + j) * bx[j];
        }
        total += val * row_scales[b];
    }
    return total;
}

/* OOM fallback (no row buffer): original scalar-per-token path, still correct. */
static void i4_rows_scalar(const I4BatchArgs *a, int start, int end) {
    size_t row_bytes = ((size_t)a->n + 1) / 2;

    for (int i = start; i < end; i++) {
        const tn_u8 *row        = a->w + (size_t)i * row_bytes;
        const float *row_scales = a->scales + (size_t)i * a->n_blocks;
        for (int k = 0; k < a->n_tokens; k++) {
            const float *xk              = a->x + (size_t)k * a->n;
            a->out[(size_t)k * a->d + i] = i4_dot_scalar(row, row_scales, xk, a->n, a->n_blocks);
        }
    }
}

/* Dequantize one packed INT4 row to F32 once, folding each block's scale in. */
static inline void i4_row_dequant(float *row_f32, const tn_u8 *row, const float *row_scales, int n,
                                  int nb) {
    for (int b = 0; b < nb; b++) {
        int blk_start = b * TN_CLS_QUANT_BLOCK;
        int blk_len   = n - blk_start;
        if (blk_len > TN_CLS_QUANT_BLOCK) blk_len = TN_CLS_QUANT_BLOCK;
        float s = row_scales[b];
        for (int j = 0; j < blk_len; j++) {
            row_f32[blk_start + j] = (float)i4_nibble(row, blk_start + j) * s;
        }
    }
}

static void matmul_i4_batch_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const I4BatchArgs *a = (const I4BatchArgs *)arg;
    size_t row_bytes     = ((size_t)a->n + 1) / 2;
    const int nb         = a->n_blocks;

    float *row_f32 = (float *)malloc((size_t)a->n * sizeof(float));
    if (!row_f32) {
        i4_rows_scalar(a, start, end);
        return;
    }

    for (int i = start; i < end; i++) {
        const tn_u8 *row        = a->w + (size_t)i * row_bytes;
        const float *row_scales = a->scales + (size_t)i * nb;
        i4_row_dequant(row_f32, row, row_scales, a->n, nb);
        for (int k = 0; k < a->n_tokens; k++) {
            const float *xk              = a->x + (size_t)k * a->n;
            a->out[(size_t)k * a->d + i] = tn_vec_dot(row_f32, xk, a->n);
        }
    }
    free(row_f32);
}

void tn_matmul_i4_batch(float *out, const float *x, const tn_u8 *w, const float *scales, int n,
                        int d, int n_tokens, ThreadPool *tp) {
    int n_blocks     = (n + TN_CLS_QUANT_BLOCK - 1) / TN_CLS_QUANT_BLOCK;
    I4BatchArgs args = {.out      = out,
                        .x        = x,
                        .w        = w,
                        .scales   = scales,
                        .n        = n,
                        .d        = d,
                        .n_tokens = n_tokens,
                        .n_blocks = n_blocks};
    if (!tp) {
        matmul_i4_batch_task(&args, 0, 0, d);
        return;
    }
    threadpool_dispatch(tp, matmul_i4_batch_task, &args, d);
}
