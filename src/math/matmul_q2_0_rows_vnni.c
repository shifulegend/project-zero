/*
 * parallel_matmul_q2_0_rows_vnni — one Q2_0 weight matrix times m activation rows (AVX-512 VNNI).
 *
 * Speculative verification feeds several tokens through the same weights. Decode is bound by
 * unpacking and streaming the 2-bit codes, so each weight block is unpacked once here and fed
 * to every activation row; the per-row arithmetic (quantiser, bias trick, float accumulation)
 * is identical to matmul_q2_0_vnni.c, so each output equals the single-row call exactly.
 */

#include "core/platform.h"

#if TN_HAS_AVX512VNNI

#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "math/bitunpack2_vnni.h"
#include "math/matmul_q2_0.h"
#include "math/quantize_i8.h"
#include "threading/thread_pool.h"

#define TN_Q2_0R_G128 128
#define TN_Q2_0R_G128_BYTES 34
#define TN_Q2_0R_G64 64
#define TN_Q2_0R_G64_BYTES 18
#define TN_Q2_0R_MAX_N 20480

/* ── rows ─────
 * Every weight row is read once and dotted with all M quantised activations, so the weight
 * traffic (the decode bottleneck) is shared. Each output equals the single-row call exactly:
 * same quantiser, same row dot. */
#define TN_Q2_0R_MAX_ROWS 8

typedef struct {
    float *out; /* [m][d] */
    const int8_t *q_x[TN_Q2_0R_MAX_ROWS];
    const int32_t *sums[TN_Q2_0R_MAX_ROWS];
    float scale[TN_Q2_0R_MAX_ROWS];
    const uint8_t *w;
    int m, d, n_blocks, group;
    size_t row_bytes;
} MatmulQ2_0RowsArgs;

/* One weight row against all m activations: each block is unpacked once and fed to every
 * activation, with the same per-activation arithmetic (and order) as the single-row dots. */
static inline __attribute__((always_inline)) void rows_dot_m(const MatmulQ2_0RowsArgs *a,
                                                             const uint8_t *row, int i, int m) {
    __m512 accf[TN_Q2_0R_MAX_ROWS];
    float corr[TN_Q2_0R_MAX_ROWS];
    int g64 = a->group == TN_Q2_0R_G64;
    int be  = g64 ? TN_Q2_0R_G64 : TN_Q2_0R_G128;
    for (int r = 0; r < m; r++) accf[r] = _mm512_setzero_ps(), corr[r] = 0.0f;
    for (int b = 0; b < a->n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * (g64 ? TN_Q2_0R_G64_BYTES : TN_Q2_0R_G128_BYTES);
        uint16_t d_bits;
        memcpy(&d_bits, blk, 2);
        float d    = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)d_bits)));
        __m512i w0 = tn_unpack64_to_wenc_u8(blk + 2);
        __m512i w1 = g64 ? w0 : tn_unpack64_to_wenc_u8(blk + 2 + 16);
        for (int r = 0; r < m; r++) {
            const int8_t *qx = a->q_x[r] + (size_t)b * be;
            __m512i acc      = _mm512_dpbusds_epi32(_mm512_setzero_si512(), w0,
                                                    _mm512_loadu_si512((const void *)qx));
            if (!g64)
                acc = _mm512_dpbusds_epi32(acc, w1, _mm512_loadu_si512((const void *)(qx + 64)));
            accf[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(d), accf[r]);
            corr[r] += (float)a->sums[r][b] * d;
        }
    }
    for (int r = 0; r < m; r++)
        a->out[(size_t)r * a->d + i] = (_mm512_reduce_add_ps(accf[r]) - corr[r]) * a->scale[r];
}

static void matmul_q2_0_rows_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MatmulQ2_0RowsArgs *a = (const MatmulQ2_0RowsArgs *)arg;
    switch (a->m) { /* literal m per case so the activation loops unroll into registers */
#define Q2_0R_ROWS_CASE(M)                                                                         \
    case M:                                                                                        \
        for (int i = start; i < end; i++) rows_dot_m(a, a->w + (size_t)i * a->row_bytes, i, M);    \
        break
        Q2_0R_ROWS_CASE(1);
        Q2_0R_ROWS_CASE(2);
        Q2_0R_ROWS_CASE(3);
        Q2_0R_ROWS_CASE(4);
        Q2_0R_ROWS_CASE(5);
        Q2_0R_ROWS_CASE(6);
        Q2_0R_ROWS_CASE(7);
        Q2_0R_ROWS_CASE(8);
#undef Q2_0R_ROWS_CASE
        default:
            break;
    }
}

/* Quantises the m activation rows into qx/sm (row r at r*MAX_N / r*MAX_N/64) and records them. */
static void rows_quantize(MatmulQ2_0RowsArgs *a, const float *x, int n, int8_t *qx, int32_t *sm) {
    int be = a->group;
    for (int r = 0; r < a->m; r++) {
        int8_t *q   = qx + (size_t)r * TN_Q2_0R_MAX_N;
        int32_t *sr = sm + (size_t)r * (TN_Q2_0R_MAX_N / TN_Q2_0R_G64);
        a->scale[r] = quantize_row_to_i8_avx512(x + (size_t)r * n, q, n);
        for (int b = 0; b < a->n_blocks; b++) sr[b] = sum_i8(q + (size_t)b * be, be);
        a->q_x[r]  = q;
        a->sums[r] = sr;
    }
}

/* The fast path covers both group sizes, up to MAX_ROWS rows, n a whole number of blocks. */
static int rows_shape_ok(int m, int n, int group) {
    if (group != TN_Q2_0R_G64 && group != TN_Q2_0R_G128) return 0;
    if (m < 1 || m > TN_Q2_0R_MAX_ROWS) return 0;
    return n > 0 && n % group == 0 && n <= TN_Q2_0R_MAX_N;
}

int parallel_matmul_q2_0_rows_vnni(float *out, const float *x, int m, const uint8_t *w, int n,
                                   int d, int group, ThreadPool *tp) {
    int bb = group == TN_Q2_0R_G64 ? TN_Q2_0R_G64_BYTES : TN_Q2_0R_G128_BYTES;
    if (!rows_shape_ok(m, n, group)) return 0;
    int8_t *qx  = (int8_t *)malloc((size_t)m * TN_Q2_0R_MAX_N);
    int32_t *sm = (int32_t *)malloc((size_t)m * (TN_Q2_0R_MAX_N / TN_Q2_0R_G64) * 4);
    if (!qx || !sm) {
        free(qx);
        free(sm);
        return 0;
    }
    MatmulQ2_0RowsArgs a;
    memset(&a, 0, sizeof(a));
    a.out = out, a.w = w, a.m = m, a.d = d, a.n_blocks = n / group, a.group = group;
    a.row_bytes = (size_t)a.n_blocks * bb;
    rows_quantize(&a, x, n, qx, sm);
    if (tp)
        threadpool_dispatch(tp, matmul_q2_0_rows_task, &a, d);
    else
        matmul_q2_0_rows_task(&a, 0, 0, d);
    free(qx);
    free(sm);
    return 1;
}

#endif /* TN_HAS_AVX512VNNI */
