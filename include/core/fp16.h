#ifndef TN_CORE_FP16_H
#define TN_CORE_FP16_H

#include <stdint.h>
#include <string.h>

/*
 * IEEE 754 binary16 -> binary32, exact for every one of the 65536 inputs
 * (zeros, normals, subnormals, infinities, NaNs with their payload bits).
 * The one shared implementation: kernels and loaders used to carry fifteen
 * private copies, and several of them turned fp16 subnormals into ~0 instead
 * of converting them (tests/test_fp16.c checks all 65536 values).
 * Pure integer code, so the result is identical on every compiler and CPU.
 */
static inline float tn_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0x1fu) { /* inf / NaN: keep the payload */
        u = sign | 0x7f800000u | (mant << 13);
    } else if (exp != 0u) { /* normal */
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    } else if (mant == 0u) { /* signed zero */
        u = sign;
    } else { /* subnormal: renormalise */
        exp = 1u;
        while (!(mant & 0x400u)) {
            mant <<= 1;
            exp--;
        }
        u = sign | ((exp + 112u) << 23) | ((mant & 0x3ffu) << 13);
    }
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}


/* Reads the little-endian binary16 value at `p` (no alignment needed) as a float: the scale at the
 * start of a GGUF quantisation block. */
static inline float tn_fp16_load(const void *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return tn_fp16_to_f32(h);
}

/* binary32 -> binary16, round to nearest even; overflow gives infinity, tiny values give
 * subnormals or zero. The inverse of tn_fp16_to_f32 for every finite half (tests/test_fp16.c). */
static inline uint16_t tn_fp32_to_fp16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u, mant = u & 0x7FFFFFu;
    int e = (int)((u >> 23) & 0xFF);
    if (e == 0xFF) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    int ex = e - 127 + 15;
    if (ex >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half, rem, mid;
    if (ex <= 0) { /* subnormal half */
        if (ex < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        int sh = 14 - ex;
        half   = mant >> sh;
        rem    = mant & ((1u << sh) - 1u);
        mid    = 1u << (sh - 1);
    } else {
        half = ((uint32_t)ex << 10) | (mant >> 13);
        rem  = mant & 0x1FFFu;
        mid  = 0x1000u;
    }
    if (rem > mid || (rem == mid && (half & 1u))) half++; /* a carry into the exponent is correct */
    return (uint16_t)(sign | half);
}

#endif /* TN_CORE_FP16_H */
