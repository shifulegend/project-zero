/*
 * matmul_q2k.c — Fused Q2_K × float32 matrix-vector product.
 *
 * Dequantizes Q2_K blocks on-the-fly during dot-product accumulation,
 * eliminating the intermediate float32 buffer and reducing DRAM traffic
 * by ~25× compared to the dequant-then-matmul approach.
 *
 * AVX2 fast path: processes 16 elements per inner loop iteration using
 * SIMD integer extract + FP32 FMA.  Falls back to scalar on non-AVX2
 * targets (e.g., ARM or older x86).
 */

#include "math/matmul_q2k.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "core/fp16.h"
#include "core/platform.h"

#if TN_HAS_AVX2
#include <immintrin.h>
#endif

/* ── Q2_K constants ─────────────────────────────────────────────────────────── */
#define Q2K_SUPER 256 /* elements per super-block */
#define Q2K_BYTES 84  /* bytes per super-block */

/* ── fp16 → f32 (self-contained; mirrors gguf_quant.c) ─────────────────────── */

/* ── AVX2 horizontal sum ────────────────────────────────────────────────────── */
#if TN_HAS_AVX2
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s         = _mm_hadd_ps(s, s);
    s         = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

/* ── Per-thread task ─────────────────────────────────────────────────────────── */
typedef struct {
    float *out;
    const float *inp;
    const uint8_t *w;
    int in_dim;
    int out_dim;
} Q2KMatvecArgs;

/*
 * One 16-element run: sum += dl * sum(q2 * inp) - ml * sum(inp), where q2 is the 2-bit value
 * (q[l] >> shift) & 3. Both variants add the same terms in the same order per accumulator.
 */
#if TN_HAS_AVX2
static inline float q2k_acc16(const uint8_t *q, int shift, const float *inp, float dl, float ml,
                              float sum) {
    const __m128i mask3 = _mm_set1_epi16(3);
    __m128i vq          = _mm_loadu_si128((const __m128i *)q);        /* q[0..15] */
    __m128i vqlo        = _mm_unpacklo_epi8(vq, _mm_setzero_si128()); /* q[0..7]  as i16 */
    __m128i vqhi        = _mm_unpackhi_epi8(vq, _mm_setzero_si128()); /* q[8..15] as i16 */
    __m256 vwf0         = _mm256_cvtepi32_ps(
        _mm256_cvtepi16_epi32(_mm_and_si128(_mm_srli_epi16(vqlo, shift), mask3)));
    __m256 vwf1 = _mm256_cvtepi32_ps(
        _mm256_cvtepi16_epi32(_mm_and_si128(_mm_srli_epi16(vqhi, shift), mask3)));
    __m256 vinp_a = _mm256_loadu_ps(inp);
    __m256 vinp_b = _mm256_loadu_ps(inp + 8);
    float wdot    = hsum256_ps(_mm256_fmadd_ps(vwf0, vinp_a, _mm256_mul_ps(vwf1, vinp_b)));
    float isum    = hsum256_ps(_mm256_add_ps(vinp_a, vinp_b));
    sum += dl * wdot - ml * isum;
    return sum;
}
#else
static inline float q2k_acc16(const uint8_t *q, int shift, const float *inp, float dl, float ml,
                              float sum) {
    float wdot = 0.0f, isum = 0.0f;
    for (int l = 0; l < 16; l++) {
        float qi = (float)((q[l] >> shift) & 3);
        wdot += qi * inp[l];
        isum += inp[l];
    }
    sum += dl * wdot - ml * isum;
    return sum;
}
#endif

/* One shift-group of 32 elements: scales sc[is], sc[is + 1] (low nibble d, high nibble dmin). */
static inline float q2k_group(const uint8_t *q, int shift, const float *inp, const uint8_t *sc,
                              int is, float d, float dmin, float sum) {
    const float dl  = d * (float)(sc[is] & 0xF);
    const float ml  = dmin * (float)(sc[is] >> 4);
    const float dl2 = d * (float)(sc[is + 1] & 0xF);
    const float ml2 = dmin * (float)(sc[is + 1] >> 4);
    sum             = q2k_acc16(q, shift, inp, dl, ml, sum);  /* first  16: q[0..15]  */
    return q2k_acc16(q + 16, shift, inp + 16, dl2, ml2, sum); /* second 16: q[16..31] */
}

/* One super-block (256 elements) added to sum; a block with a NaN scale is skipped. */
static inline float q2k_block(const uint8_t *blk, const float *inp_b, float sum) {
    const uint8_t *sc = blk;      /* scales[16] at offset 0  */
    const uint8_t *qs = blk + 16; /* qs[64]     at offset 16 */
    uint16_t d_bits, dmin_bits;
    memcpy(&d_bits, blk + 80, 2);
    memcpy(&dmin_bits, blk + 82, 2);
    const float d    = tn_fp16_to_f32(d_bits);
    const float dmin = tn_fp16_to_f32(dmin_bits);
    if (!(d == d) || !(dmin == dmin)) return sum; /* NaN guard: skip corrupt block */

    int is = 0;
    /* Two 128-element halves, each four shift-groups of 32 elements */
    for (int half = 0; half < 2; half++) {
        for (int j = 0; j < 4; j++, is += 2)
            sum =
                q2k_group(qs + half * 32, 2 * j, inp_b + half * 128 + j * 32, sc, is, d, dmin, sum);
    }
    return sum;
}

/*
 * Compute output rows [row_start, row_end) of the Q2K × float32 matvec.
 *
 * Inner structure mirrors gguf_dequant_q2_k() but accumulates a dot product
 * instead of writing decoded floats to a buffer.
 */
static void matvec_q2k_task(void *arg_v, int tid, int row_start, int row_end) {
    (void)tid;
    const Q2KMatvecArgs *a = (const Q2KMatvecArgs *)arg_v;
    const int bpr          = a->in_dim >> 8; /* blocks per row = in_dim / 256 */

    for (int o = row_start; o < row_end; o++) {
        const uint8_t *row_w = a->w + (size_t)o * (size_t)bpr * Q2K_BYTES;
        float sum            = 0.0f;
        for (int b = 0; b < bpr; b++)
            sum = q2k_block(row_w + b * Q2K_BYTES, a->inp + b * Q2K_SUPER, sum);
        a->out[o] = sum;
    }
}

/* ── Public API ─────────────────────────────────────────────────────────────── */
void parallel_matvec_q2k(float *out, const float *inp, const uint8_t *w, int in_dim, int out_dim,
                         ThreadPool *tp) {
    Q2KMatvecArgs args = {out, inp, w, in_dim, out_dim};
    if (!tp) {
        matvec_q2k_task(&args, 0, 0, out_dim);
        return;
    }
    threadpool_dispatch(tp, matvec_q2k_task, &args, out_dim);
}
