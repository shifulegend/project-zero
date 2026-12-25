#ifndef TN_MATH_HADAMARD_H
#define TN_MATH_HADAMARD_H
/*
 * Normalized Sylvester-Walsh-Hadamard transform (PrismML "Prism Hadamard-latent" weights).
 *
 * H_n[i][j] = (-1)^popcount(i & j) / sqrt(n); symmetric and H*H = I, so the transform is its own
 * inverse. A folded weight W_f = W * D * H (D = diag(signs)) is applied at run time as
 * W_f * (H * (D * x)): sign-multiply first, then the transform, block by block along the input.
 */
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* True when n is a power of two >= 2 (a valid transform block). */
int tn_hadamard_block_ok(int n);

/* In-place normalized WHT of one block of n floats (n a power of two). */
void tn_hadamard_block(float *x, int n);

/* In-place: x[i] *= signs[i] (if signs != NULL), then tn_hadamard_block on each consecutive block
 * of `block` floats. width must be a multiple of block. */
void tn_hadamard_apply(float *x, const float *signs, int width, int block);

/* Embedding inverse (H first, then signs): x = signs * (H x) per block. */
void tn_hadamard_inverse_apply(float *x, const float *signs, int width, int block);

#ifdef __cplusplus
}
#endif

#endif /* TN_MATH_HADAMARD_H */
