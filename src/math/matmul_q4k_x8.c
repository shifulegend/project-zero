/*
 * matmul_q4k_x8.c — Q4_K x8-interleaved repack + multi-row SIMD-lane GEMV.
 *
 * A byte-exact port of llama.cpp's block_q4_Kx8 repack (ggml-cpu/repack.cpp,
 * make_block_q4_Kx8 with interleave_block=8) and its AVX2 GEMV kernel
 * (ggml-cpu/arch/x86/repack.cpp, ggml_gemv_q4_K_8x8_q8_K), added 2026-07-31
 * as attempt 6 on the Qwen3-8B-vs-llama.cpp Q4_K throughput gap — see
 * docs/ai/mistakes.md for the full attempt history (prefetch: neutral;
 * VNNI: regression; a memory-only "grouped8" repack: regression; a
 * macro-duplicated independent-accumulator kernel with no repack, at 4-row
 * and 2-row granularity: both regressions).
 *
 * Every prior attempt implemented at most HALF of llama.cpp's actual
 * technique. This implements both halves together, matching their design
 * exactly: 8 weight rows are physically repacked at load time so that a
 * single SIMD load pulls bytes from all 8 rows at once, and the GEMV kernel
 * uses _mm256_blend_epi32 tricks to compute partial products for multiple
 * rows within the SAME __m256i register (genuine SIMD-lane parallelism
 * across output rows), not just independent accumulator chains.
 *
 * block_q4_K and block_q8_K (llama.cpp's own structs) are byte-identical to
 * pz's own Q4_K row layout (144B: d/dmin fp16 + scales[12] + qs[128]) and
 * TnQ8KActBlock (float d + qs[256] + bsums[16]) respectively — confirmed by
 * reading ggml-common.h directly — so this port reads pz's existing raw
 * bytes/structs with no conversion needed.
 */

#include "math/matmul_q4k_x8.h"

#include <string.h>

#include "core/fp16.h"
#include "core/platform.h"

#if TN_HAS_AVX2
#include <immintrin.h>
#endif

#define Q4K_BYTES 144

/* ── Repack: 8 rows' raw Q4_K bytes -> interleaved TnQ4KX8Block ─────────────
 * Byte-exact port of make_block_q4_Kx8(..., blck_size_interleave=8). */
void tn_q4k_repack_x8(TnQ4KX8Block *out, const uint8_t *rows[8], int n_blocks) {
    for (int b = 0; b < n_blocks; b++) {
        TnQ4KX8Block *ob = out + b;
        const uint8_t *blk[8];
        for (int r = 0; r < 8; r++) blk[r] = rows[r] + (size_t)b * Q4K_BYTES;

        for (int r = 0; r < 8; r++) {
            uint16_t d, dmin;
            memcpy(&d, blk[r], 2);
            memcpy(&dmin, blk[r] + 2, 2);
            ob->d[r]    = d;
            ob->dmin[r] = dmin;
        }

        /* Interleave qs: 16 column-groups, each = 8 rows x 8 bytes,
         * taken from row r's original 128-byte qs at offset g*8. */
        for (int g = 0; g < 16; g++)
            for (int r = 0; r < 8; r++) memcpy(ob->qs + g * 64 + r * 8, blk[r] + 16 + g * 8, 8);

        /* Scale/min repack: for each of the 8 original Q4_K sub-blocks,
         * pack that sub-block's (scale, min) across all 8 rows into 12
         * bytes, in the standard 6-bit-packed layout — same bit-packing
         * formula as a single row's own scales[12], just transposed to
         * hold 8 rows instead of 8 sub-blocks. First 4 sub-blocks (i=0..3)
         * go to scales[0:48), remaining 4 (i=4..7) to scales[48:96). */
        for (int i = 0; i < 4; i++) {
            uint8_t s[8], m[8];
            for (int j = 0; j < 8; j++) {
                const uint8_t *sc12 = blk[j] + 4;
                s[j]                = sc12[i] & 63;
                m[j]                = sc12[i + 4] & 63;
            }
            uint8_t *o = ob->scales + i * 12;
            o[0]       = (uint8_t)((s[0] & 63) + ((s[4] & 48) << 2));
            o[1]       = (uint8_t)((s[1] & 63) + ((s[5] & 48) << 2));
            o[2]       = (uint8_t)((s[2] & 63) + ((s[6] & 48) << 2));
            o[3]       = (uint8_t)((s[3] & 63) + ((s[7] & 48) << 2));
            o[4]       = (uint8_t)((m[0] & 63) + ((m[4] & 48) << 2));
            o[5]       = (uint8_t)((m[1] & 63) + ((m[5] & 48) << 2));
            o[6]       = (uint8_t)((m[2] & 63) + ((m[6] & 48) << 2));
            o[7]       = (uint8_t)((m[3] & 63) + ((m[7] & 48) << 2));
            o[8]       = (uint8_t)((s[4] & 15) + ((m[4] & 15) << 4));
            o[9]       = (uint8_t)((s[5] & 15) + ((m[5] & 15) << 4));
            o[10]      = (uint8_t)((s[6] & 15) + ((m[6] & 15) << 4));
            o[11]      = (uint8_t)((s[7] & 15) + ((m[7] & 15) << 4));
        }
        for (int i = 0; i < 4; i++) {
            uint8_t s[8], m[8];
            for (int j = 0; j < 8; j++) {
                const uint8_t *sc12 = blk[j] + 4;
                s[j]                = (uint8_t)(((sc12[i] & 192) >> 2) | (sc12[i + 8] & 15));
                m[j] = (uint8_t)(((sc12[i + 4] & 192) >> 2) | ((sc12[i + 8] & 240) >> 4));
            }
            uint8_t *o = ob->scales + 48 + i * 12;
            o[0]       = (uint8_t)((s[0] & 63) + ((s[4] & 48) << 2));
            o[1]       = (uint8_t)((s[1] & 63) + ((s[5] & 48) << 2));
            o[2]       = (uint8_t)((s[2] & 63) + ((s[6] & 48) << 2));
            o[3]       = (uint8_t)((s[3] & 63) + ((s[7] & 48) << 2));
            o[4]       = (uint8_t)((m[0] & 63) + ((m[4] & 48) << 2));
            o[5]       = (uint8_t)((m[1] & 63) + ((m[5] & 48) << 2));
            o[6]       = (uint8_t)((m[2] & 63) + ((m[6] & 48) << 2));
            o[7]       = (uint8_t)((m[3] & 63) + ((m[7] & 48) << 2));
            o[8]       = (uint8_t)((s[4] & 15) + ((m[4] & 15) << 4));
            o[9]       = (uint8_t)((s[5] & 15) + ((m[5] & 15) << 4));
            o[10]      = (uint8_t)((s[6] & 15) + ((m[6] & 15) << 4));
            o[11]      = (uint8_t)((s[7] & 15) + ((m[7] & 15) << 4));
        }
    }
}

#if TN_HAS_AVX2
/* Decode one 12-byte packed scale/min group into 16 bytes: 8 scales then 8 mins. */
static inline __m128i q4k_x8_decode_scales(const uint8_t *packed) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];
    memcpy(utmp, packed, 12);
    utmp[3]             = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1]             = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2]             = uaux;
    utmp[0] &= kmask1;
    return _mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]);
}

/* The 8 sub-block scales of a decoded group, widened to 16 bits and paired per row. */
static inline __m256i q4k_x8_scales16(__m128i mins_and_scales) {
    const __m128i scalemask = _mm_set_epi8(7, 7, 3, 3, 6, 6, 2, 2, 5, 5, 1, 1, 4, 4, 0, 0);
    return _mm256_cvtepu8_epi16(_mm_shuffle_epi8(mins_and_scales, scalemask));
}

/* One activation lane of 16 bytes broadcast to both 128-bit halves. */
static inline __m256i q4k_x8_lhs(const int8_t *p) {
    __m256i v = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)p));
    return _mm256_permute2f128_si256(v, v, 0);
}

/* The nibbles of one 32-byte weight pair half: low or high, masked to 4 bits. */
static inline __m256i q4k_x8_nibbles(__m256i raw, int high) {
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    if (high) raw = _mm256_srli_epi16(raw, 4);
    return _mm256_and_si256(raw, m4b);
}

/* Two maddubs of the rows 0..3 / 4..7 nibble vectors against two activation broadcasts. */
static inline __m256i q4k_x8_mad2(__m256i rhs_0123, __m256i rhs_4567, __m256i lhs_a,
                                  __m256i lhs_b) {
    __m256i acc = _mm256_maddubs_epi16(
        _mm256_blend_epi32(rhs_0123, _mm256_shuffle_epi32(rhs_4567, 177), 170), lhs_a);
    return _mm256_add_epi16(
        acc, _mm256_maddubs_epi16(
                 _mm256_blend_epi32(_mm256_shuffle_epi32(rhs_0123, 177), rhs_4567, 170), lhs_b));
}

/* One 16-wide dot of a sub-block pair: nibble half `high` of the 256 weight bytes at `qs`
 * against activation broadcasts lhs_x/lhs_y, scaled by `scales` (madd to 8 x int32). */
static inline __m256i q4k_x8_half(const uint8_t *qs, int high, __m256i lhs_x, __m256i lhs_y,
                                  __m256i scales) {
    __m256i r[8];
    for (int i = 0; i < 8; i++)
        r[i] = q4k_x8_nibbles(_mm256_loadu_si256((const __m256i *)(qs + 32 * i)), high);
    __m256i acc = q4k_x8_mad2(r[0], r[1], _mm256_shuffle_epi32(lhs_x, 0),
                              _mm256_shuffle_epi32(lhs_x, 85));
    acc         = _mm256_add_epi16(acc, q4k_x8_mad2(r[2], r[3], _mm256_shuffle_epi32(lhs_x, 170),
                                                    _mm256_shuffle_epi32(lhs_x, 255)));
    acc         = _mm256_add_epi16(acc, q4k_x8_mad2(r[4], r[5], _mm256_shuffle_epi32(lhs_y, 0),
                                                    _mm256_shuffle_epi32(lhs_y, 85)));
    acc         = _mm256_add_epi16(acc, q4k_x8_mad2(r[6], r[7], _mm256_shuffle_epi32(lhs_y, 170),
                                                    _mm256_shuffle_epi32(lhs_y, 255)));
    return _mm256_madd_epi16(acc, scales);
}

/* Integer sums of one super-block: dot products (iacc) and min corrections (imin), 8 x int32. */
static inline void q4k_x8_block(const TnQ4KX8Block *b, const TnQ8KActBlock *act, __m256i *iacc,
                                __m256i *imin) {
    const __m256i q8sums = _mm256_loadu_si256((const __m256i *)act->bsums);
    __m256i q8s          = _mm256_castsi128_si256(
        _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1)));
    q8s = _mm256_permute2f128_si256(q8s, q8s, 0);

    __m256i iacc_b     = _mm256_setzero_si256();
    __m256i iacc_min_b = _mm256_setzero_si256();
    for (int sb = 0; sb < 4; sb++) {
        const __m128i ms_0 = q4k_x8_decode_scales(b->scales + 24 * sb);
        const __m128i ms_1 = q4k_x8_decode_scales(b->scales + 12 + sb * 24);
        const __m256i mins_01 =
            _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(_mm_shuffle_epi32(ms_0, 78),
                                                   _mm_shuffle_epi32(ms_1, 78)));
        const int8_t *lq = act->qs + sb * 64;
        const uint8_t *q = b->qs + sb * 256;
        const __m256i i0 =
            q4k_x8_half(q, 0, q4k_x8_lhs(lq), q4k_x8_lhs(lq + 16), q4k_x8_scales16(ms_0));
        const __m256i i1 =
            q4k_x8_half(q, 1, q4k_x8_lhs(lq + 32), q4k_x8_lhs(lq + 48), q4k_x8_scales16(ms_1));
        iacc_b = _mm256_add_epi32(iacc_b, _mm256_add_epi32(i0, i1));
        iacc_min_b =
            _mm256_add_epi32(iacc_min_b, _mm256_madd_epi16(_mm256_shuffle_epi32(q8s, 0), mins_01));
        q8s = _mm256_bsrli_epi128(q8s, 4);
    }
    *iacc = iacc_b;
    *imin = iacc_min_b;
}

/* ── GEMV: one group of 8 interleaved rows x Q8K activations -> 8 floats ───
 * Byte-exact port of ggml_gemv_q4_K_8x8_q8_K's AVX2 body (the single-x-
 * iteration inner content, driven here per-group instead of via the
 * y/x loop nest — this file drives one group per call from a thread task). */
static void gemv8_q4k_x8_q8k(float *out8, const TnQ8KActBlock *acts, const TnQ4KX8Block *b_ptr,
                             int nb) {
    const __m128i deltamask = _mm_set_epi8(15, 14, 7, 6, 13, 12, 5, 4, 11, 10, 3, 2, 9, 8, 1, 0);
    const __m256i finalpermutemask = _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0);

    __m256 acc_row      = _mm256_setzero_ps();
    __m256 acc_min_rows = _mm256_setzero_ps();

    for (int b = 0; b < nb; b++) {
        const __m256 row_scale_f32 = _mm256_set1_ps(acts[b].d);
        const __m256 col_scale_f32 = _mm256_cvtph_ps(
            _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)b_ptr[b].d), deltamask));
        const __m256 col_dmin_f32 =
            _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b_ptr[b].dmin));

        __m256i iacc_b, iacc_min_b;
        q4k_x8_block(&b_ptr[b], &acts[b], &iacc_b, &iacc_min_b);

        acc_row      = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_b),
                                       _mm256_mul_ps(col_scale_f32, row_scale_f32), acc_row);
        acc_min_rows = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_min_b),
                                       _mm256_mul_ps(col_dmin_f32, row_scale_f32), acc_min_rows);
    }

    acc_row = _mm256_permutevar8x32_ps(acc_row, finalpermutemask);
    _mm256_storeu_ps(out8, _mm256_sub_ps(acc_row, acc_min_rows));
}

/* ── Phase 18-C (2026-10-19): decode-once multi-token GEMM ───────────────
 * Same arithmetic as gemv8_q4k_x8_q8k, restructured so the weight-only work (nibble
 * unpack, maddubs mixes, scale/min decode, column scales) is done once per super-block
 * and reused for every token. Per token the integer ops and float accumulation order
 * are those of the GEMV, so results are bit-identical (test_q4k_batch_tokens).
 * Tokens go in chunks of GEMM_T so per-token accumulators stay in a small stack array. */
#define GEMM_T 8

/* 12-byte packed (scale, min) group -> 16 raw bytes: 0-7 scales, 8-15 mins (kmask shuffle). */
static inline __m128i q4kx8_mins_and_scales(const uint8_t *src12) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    memcpy(utmp, src12, 12);
    utmp[3]              = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux  = utmp[1] & kmask1;
    utmp[1]              = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2]              = uaux;
    utmp[0] &= kmask1;
    return _mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]);
}

/* The 8 per-column int16 scales of a mins_and_scales vector. */
static inline __m256i q4kx8_scales16(__m128i mins_and_scales) {
    const __m128i scalemask = _mm_set_epi8(7, 7, 3, 3, 6, 6, 2, 2, 5, 5, 1, 1, 4, 4, 0, 0);
    return _mm256_cvtepu8_epi16(_mm_shuffle_epi8(mins_and_scales, scalemask));
}

/* Weight-only work of one sub-block: nibble unpack of the 8 x 32 repacked bytes plus the
 * blend/shuffle mixes feeding maddubs (mix0 = low nibbles, mix1 = high nibbles). */
static inline void q4kx8_unpack_mix(const uint8_t *qs, __m256i *mix0, __m256i *mix1) {
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    __m256i lo[8], hi[8];
    for (int k = 0; k < 8; k++) {
        __m256i raw = _mm256_loadu_si256((const __m256i *)(qs + 32 * k));
        lo[k]       = _mm256_and_si256(raw, m4b);
        hi[k]       = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4b);
    }
    for (int j = 0; j < 4; j++) {
        mix0[2 * j] = _mm256_blend_epi32(lo[2 * j], _mm256_shuffle_epi32(lo[2 * j + 1], 177), 170);
        mix0[2 * j + 1] =
            _mm256_blend_epi32(_mm256_shuffle_epi32(lo[2 * j], 177), lo[2 * j + 1], 170);
        mix1[2 * j] = _mm256_blend_epi32(hi[2 * j], _mm256_shuffle_epi32(hi[2 * j + 1], 177), 170);
        mix1[2 * j + 1] =
            _mm256_blend_epi32(_mm256_shuffle_epi32(hi[2 * j], 177), hi[2 * j + 1], 170);
    }
}

/* 16 activation bytes at q, broadcast to both 128-bit lanes. */
static inline __m256i q4kx8_act16(const int8_t *q) {
    __m256i v = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)q));
    return _mm256_permute2f128_si256(v, v, 0);
}

/* sum_k<4 maddubs(mix[k], bcast(l0,k)) + maddubs(mix[4+k], bcast(l1,k)), madd by scales. */
static inline __m256i q4kx8_half_dot(const __m256i *mix, __m256i l0, __m256i l1, __m256i scales) {
    __m256i i = _mm256_setzero_si256();
    i = _mm256_add_epi16(i, _mm256_maddubs_epi16(mix[0], _mm256_shuffle_epi32(l0, 0)));
    i = _mm256_add_epi16(i, _mm256_maddubs_epi16(mix[1], _mm256_shuffle_epi32(l0, 85)));
    i = _mm256_add_epi16(i, _mm256_maddubs_epi16(mix[2], _mm256_shuffle_epi32(l0, 170)));
    i = _mm256_add_epi16(i, _mm256_maddubs_epi16(mix[3], _mm256_shuffle_epi32(l0, 255)));
    i = _mm256_add_epi16(i, _mm256_maddubs_epi16(mix[4], _mm256_shuffle_epi32(l1, 0)));
    i = _mm256_add_epi16(i, _mm256_maddubs_epi16(mix[5], _mm256_shuffle_epi32(l1, 85)));
    i = _mm256_add_epi16(i, _mm256_maddubs_epi16(mix[6], _mm256_shuffle_epi32(l1, 170)));
    i = _mm256_add_epi16(i, _mm256_maddubs_epi16(mix[7], _mm256_shuffle_epi32(l1, 255)));
    return _mm256_madd_epi16(i, scales);
}

/* Per-block, per-sub-block decoded weight state shared by all tokens. */
typedef struct {
    __m256i mix0[8], mix1[8];
    __m256i scales_0, scales_1, mins_01;
} Q4KX8SubBlock;

static inline void q4kx8_decode_sub_block(Q4KX8SubBlock *sbk, const TnQ4KX8Block *blk, int sb) {
    q4kx8_unpack_mix(blk->qs + sb * 256, sbk->mix0, sbk->mix1);

    const __m128i ms_0 = q4kx8_mins_and_scales(blk->scales + 24 * sb);
    const __m128i ms_1 = q4kx8_mins_and_scales(blk->scales + 12 + sb * 24);
    sbk->scales_0      = q4kx8_scales16(ms_0);
    sbk->scales_1      = q4kx8_scales16(ms_1);
    sbk->mins_01       = _mm256_cvtepu8_epi16(
        _mm_unpacklo_epi8(_mm_shuffle_epi32(ms_0, 78), _mm_shuffle_epi32(ms_1, 78)));
}

/* One token's integer accumulation for one sub-block; q8s steps to the next bsum pair. */
static inline void q4kx8_token_sub_block(const TnQ8KActBlock *a, int sb, const Q4KX8SubBlock *sbk,
                                         __m256i *q8s, __m256i *iacc_b, __m256i *iacc_min_b) {
    const int8_t *q = a->qs + sb * 64;
    const __m256i i0 = q4kx8_half_dot(sbk->mix0, q4kx8_act16(q), q4kx8_act16(q + 16),
                                      sbk->scales_0);
    const __m256i i1 = q4kx8_half_dot(sbk->mix1, q4kx8_act16(q + 32), q4kx8_act16(q + 48),
                                      sbk->scales_1);

    const __m256i q8s_sb = _mm256_shuffle_epi32(*q8s, 0);
    *iacc_min_b          = _mm256_add_epi32(*iacc_min_b, _mm256_madd_epi16(q8s_sb, sbk->mins_01));
    *q8s                 = _mm256_bsrli_epi128(*q8s, 4);
    *iacc_b              = _mm256_add_epi32(*iacc_b, _mm256_add_epi32(i0, i1));
}

/* Per-token pair sums of the block's bsums, duplicated into both 128-bit lanes. */
static inline __m256i q4kx8_bsum_pairs(const TnQ8KActBlock *a) {
    const __m256i q8sums = _mm256_loadu_si256((const __m256i *)a->bsums);
    __m256i q            = _mm256_castsi128_si256(
        _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1)));
    return _mm256_permute2f128_si256(q, q, 0);
}

/* One weight block against all nt tokens: fold integer sums into the float accumulators. */
static inline void q4kx8_block_tokens(__m256 *acc_row, __m256 *acc_min_rows,
                                      const TnQ8KActBlock *acts, size_t acts_stride,
                                      const TnQ4KX8Block *blk, int b, int t0, int nt) {
    const __m128i deltamask = _mm_set_epi8(15, 14, 7, 6, 13, 12, 5, 4, 11, 10, 3, 2, 9, 8, 1, 0);
    const __m256 col_scale_f32 =
        _mm256_cvtph_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)blk->d), deltamask));
    const __m256 col_dmin_f32 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)blk->dmin));
    __m256i iacc_b[GEMM_T], iacc_min_b[GEMM_T], q8s[GEMM_T];
    for (int t = 0; t < nt; t++) {
        q8s[t]        = q4kx8_bsum_pairs(acts + (size_t)(t0 + t) * acts_stride + b);
        iacc_b[t]     = _mm256_setzero_si256();
        iacc_min_b[t] = _mm256_setzero_si256();
    }

    for (int sb = 0; sb < 4; sb++) {
        Q4KX8SubBlock sbk;
        q4kx8_decode_sub_block(&sbk, blk, sb);
        for (int t = 0; t < nt; t++) {
            q4kx8_token_sub_block(acts + (size_t)(t0 + t) * acts_stride + b, sb, &sbk, &q8s[t],
                                  &iacc_b[t], &iacc_min_b[t]);
        }
    }

    for (int t = 0; t < nt; t++) {
        const __m256 row_scale_f32 = _mm256_set1_ps(acts[(size_t)(t0 + t) * acts_stride + b].d);
        acc_row[t]                 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_b[t]),
                                                     _mm256_mul_ps(col_scale_f32, row_scale_f32), acc_row[t]);
        acc_min_rows[t] =
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_min_b[t]),
                            _mm256_mul_ps(col_dmin_f32, row_scale_f32), acc_min_rows[t]);
    }
}

static void gemm8_q4k_x8_q8k_tokens(float *out, size_t out_stride, const TnQ8KActBlock *acts,
                                    size_t acts_stride, const TnQ4KX8Block *b_ptr, int nb,
                                    int n_tokens) {
    const __m256i finalpermutemask = _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0);

    for (int t0 = 0; t0 < n_tokens; t0 += GEMM_T) {
        int nt = n_tokens - t0 < GEMM_T ? n_tokens - t0 : GEMM_T;
        __m256 acc_row[GEMM_T], acc_min_rows[GEMM_T];
        for (int t = 0; t < nt; t++) {
            acc_row[t]      = _mm256_setzero_ps();
            acc_min_rows[t] = _mm256_setzero_ps();
        }

        for (int b = 0; b < nb; b++) {
            q4kx8_block_tokens(acc_row, acc_min_rows, acts, acts_stride, b_ptr + b, b, t0, nt);
        }
        for (int t = 0; t < nt; t++) {
            __m256 r = _mm256_permutevar8x32_ps(acc_row[t], finalpermutemask);
            _mm256_storeu_ps(out + (size_t)(t0 + t) * out_stride,
                             _mm256_sub_ps(r, acc_min_rows[t]));
        }
    }
}
#else
/* Scalar fallback (ARM / no-AVX2 builds): de-interleave and compute each of
 * the 8 rows independently with the standard Q4_K x Q8K formula. Not
 * performance-critical (this repack format is only selected on AVX2 hosts
 * at load time — see gguf_loader.c), just needs to be correct so the
 * project compiles and runs everywhere.
 *
 * Sub-block index i (0..7) maps to original group g=i/2, half=i%2 (0=low
 * nibble, 1=high nibble) — both halves of a sub-block pair read the SAME
 * 32-byte row range [g*32, g*32+32), split by nibble (matches
 * dot_q4k_row_q8k's own group/half split in matmul_q4k.c). Within that row
 * byte range, byte k (0..31) lives in the repacked layout at column-group
 * (g*32+k)/8, byte-offset (g*32+k)%8 within that group's 8-byte-per-row
 * slice (tn_q4k_repack_x8's own interleave: column-group c, row r ->
 * ob->qs[c*64 + r*8 .. c*64+r*8+8)). */
/* The 16 decoded bytes (8 scales, 8 mins) of the packed scale group of sub-block pair i. */
static void x8s_decode(const TnQ4KX8Block *bb, int i, uint8_t sc8[16]) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];
    memcpy(utmp, bb->scales + (i < 4 ? i * 12 : 48 + (i - 4) * 12), 12);
    utmp[3]             = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1]             = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2]             = uaux;
    utmp[0] &= kmask1;
    memcpy(sc8, utmp, 16);
}

/* Row r's 32 weights of sub-block i dotted with the activations. */
static int32_t x8s_sub_sum(const TnQ4KX8Block *bb, const TnQ8KActBlock *act, int r, int i) {
    int g = i / 2, half = i % 2;
    int32_t sum = 0;
    for (int l = 0; l < 32; l++) {
        int row_byte_off  = g * 32 + l;
        int col_group     = row_byte_off / 8;
        int byte_in_group = row_byte_off % 8;
        uint8_t byte      = bb->qs[col_group * 64 + r * 8 + byte_in_group];
        int nib           = half ? (byte >> 4) : (byte & 0x0F);
        sum += nib * (int32_t)act->qs[i * 32 + l];
    }
    return sum;
}

/* Integer dot and min correction of row r over one super-block. */
static void x8s_block_ints(const TnQ4KX8Block *bb, const TnQ8KActBlock *act, int r,
                           int32_t *int_dot, int32_t *int_min) {
    *int_dot = 0;
    *int_min = 0;
    for (int i = 0; i < 8; i++) {
        uint8_t sc8[16];
        x8s_decode(bb, i, sc8);
        *int_dot += (int32_t)sc8[r] * x8s_sub_sum(bb, act, r, i);
        int32_t bsum_sb = (int32_t)act->bsums[2 * i] + (int32_t)act->bsums[2 * i + 1];
        *int_min += (int32_t)sc8[r + 8] * bsum_sb;
    }
}

static void gemv8_q4k_x8_q8k(float *out8, const TnQ8KActBlock *acts, const TnQ4KX8Block *b_ptr,
                             int nb) {
    for (int r = 0; r < 8; r++) {
        float dot = 0.0f;
        for (int b = 0; b < nb; b++) {
            const TnQ4KX8Block *bb   = b_ptr + b;
            const TnQ8KActBlock *act = acts + b;

            float d_w, dmin_w;
            d_w    = tn_fp16_to_f32(bb->d[r]);
            dmin_w = tn_fp16_to_f32(bb->dmin[r]);

            int32_t int_dot, int_min;
            x8s_block_ints(bb, act, r, &int_dot, &int_min);
            dot += act->d * (d_w * (float)int_dot - dmin_w * (float)int_min);
        }
        out8[r] = dot;
    }
}
#endif /* TN_HAS_AVX2 */

typedef struct {
    float *out;
    const TnQ8KActBlock *acts;
    const TnQ4KX8Block *repacked;
    int n_blocks, groups;
} MatmulQ4KX8Args;

static void matmul_q4k_x8_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MatmulQ4KX8Args *a = (const MatmulQ4KX8Args *)arg;
    for (int g = start; g < end; g++) {
        gemv8_q4k_x8_q8k(a->out + (size_t)g * 8, a->acts, a->repacked + (size_t)g * a->n_blocks,
                         a->n_blocks);
    }
}

void parallel_matmul_q4k_x8_preq(float *out, const TnQ8KActBlock *acts,
                                 const TnQ4KX8Block *repacked, int n_blocks, int d,
                                 ThreadPool *tp) {
    int groups           = d / 8;
    MatmulQ4KX8Args args = {
        .out      = out,
        .acts     = acts,
        .repacked = repacked,
        .n_blocks = n_blocks,
        .groups   = groups,
    };
    if (!tp) {
        matmul_q4k_x8_task(&args, 0, 0, groups);
        return;
    }
    threadpool_dispatch(tp, matmul_q4k_x8_task, &args, groups);
}

/* ── Phase 18-B: batched over n_tokens activation vectors ───────────────────
 * Same group kernel as parallel_matmul_q4k_x8_preq(), but each 8-row group is
 * applied to every token's activations before moving on, so the repacked
 * weights stream from RAM once per call instead of once per token. */
typedef struct {
    float *out;                /* [n_tokens][d] */
    const TnQ8KActBlock *acts; /* [n_tokens][n_blocks] */
    const TnQ4KX8Block *repacked;
    int n_blocks, d, n_tokens;
} MatmulQ4KX8TokensArgs;

static void matmul_q4k_x8_tokens_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MatmulQ4KX8TokensArgs *a = (const MatmulQ4KX8TokensArgs *)arg;
    for (int g = start; g < end; g++) {
        const TnQ4KX8Block *grp = a->repacked + (size_t)g * a->n_blocks;
#if TN_HAS_AVX2
        gemm8_q4k_x8_q8k_tokens(a->out + (size_t)g * 8, (size_t)a->d, a->acts, (size_t)a->n_blocks,
                                grp, a->n_blocks, a->n_tokens);
#else
        for (int t = 0; t < a->n_tokens; t++)
            gemv8_q4k_x8_q8k(a->out + (size_t)t * a->d + (size_t)g * 8,
                             a->acts + (size_t)t * a->n_blocks, grp, a->n_blocks);
#endif
    }
}

void parallel_matmul_q4k_x8_tokens_preq(float *out, const TnQ8KActBlock *acts,
                                        const TnQ4KX8Block *repacked, int n_blocks, int d,
                                        int n_tokens, ThreadPool *tp) {
    MatmulQ4KX8TokensArgs args = {out, acts, repacked, n_blocks, d, n_tokens};
    int groups                 = d / 8;
    if (!tp) {
        matmul_q4k_x8_tokens_task(&args, 0, 0, groups);
        return;
    }
    threadpool_dispatch(tp, matmul_q4k_x8_tokens_task, &args, groups);
}
