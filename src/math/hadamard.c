/*
 * hadamard.c — normalized Sylvester-Walsh-Hadamard transform (see include/math/hadamard.h).
 *
 * Plain radix-2 butterflies in a fixed stage order (h = 1, 2, 4, ...). Only add / sub / multiply
 * by a power-of-two-free scale are used, so every build computes the same bits; the h >= 8 stages
 * are straight-line and auto-vectorise. A hand-tuned SIMD tier is only worth adding if
 * tools/bench shows the transform is not negligible next to the Q2_0 matmuls it feeds.
 */
#include "math/hadamard.h"

#include <math.h>

int tn_hadamard_block_ok(int n) {
    return n >= 2 && (n & (n - 1)) == 0;
}

static void butterfly_stage(float *x, int n, int h) {
    for (int i = 0; i < n; i += 2 * h) {
        for (int j = i; j < i + h; j++) {
            float a = x[j], b = x[j + h];
            x[j]     = a + b;
            x[j + h] = a - b;
        }
    }
}

void tn_hadamard_block(float *x, int n) {
    for (int h = 1; h < n; h <<= 1) butterfly_stage(x, n, h);
    const float scale = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n; i++) x[i] *= scale;
}

static void mul_signs(float *x, const float *signs, int n) {
    if (!signs) return;
    for (int i = 0; i < n; i++) x[i] *= signs[i];
}

void tn_hadamard_apply(float *x, const float *signs, int width, int block) {
    mul_signs(x, signs, width);
    for (int off = 0; off < width; off += block) tn_hadamard_block(x + off, block);
}

void tn_hadamard_inverse_apply(float *x, const float *signs, int width, int block) {
    for (int off = 0; off < width; off += block) tn_hadamard_block(x + off, block);
    mul_signs(x, signs, width);
}
