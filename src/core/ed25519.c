/*
 * core/ed25519.c — see core/ed25519.h. Field elements are 16 limbs of 16 bits in int64_t (GF(2^255
 * - 19)); points are extended coordinates (X, Y, Z, T). Left shifts of possibly negative values
 * are written as multiplications so UBSan stays quiet.
 */
#include "core/ed25519.h"

#include <stdint.h>
#include <string.h>

#include "core/sha512.h"

typedef int64_t gf[16];

static const gf GF0    = {0};
static const gf GF1    = {1};
static const gf D      = {0x78a3, 0x1359, 0x4dca, 0x75eb, 0xd8ab, 0x4141, 0x0a4d, 0x0070,
                          0xe898, 0x7779, 0x4079, 0x8cc7, 0xfe73, 0x2b6f, 0x6cee, 0x5203};
static const gf D2     = {0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0,
                          0xd130, 0xeef3, 0x80f2, 0x198e, 0xfce7, 0x56df, 0xd9dc, 0x2406};
static const gf GX     = {0xd51a, 0x8f25, 0x2d60, 0xc956, 0xa7b2, 0x9525, 0xc760, 0x692c,
                          0xdc5c, 0xfdd6, 0xe231, 0xc0a4, 0x53fe, 0xcd6e, 0x36d3, 0x2169};
static const gf GY     = {0x6658, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
                          0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666};
static const gf SQRTM1 = {0xa0b0, 0x4a0e, 0x1b27, 0xc4ee, 0xe478, 0xad2f, 0x1806, 0x2f43,
                          0xd7a7, 0x3dfb, 0x0099, 0x2b4d, 0xdf0b, 0x4fc1, 0x2480, 0x2b83};

/* The group order L = 2^252 + 27742317777372353535851937790883648493, little endian. */
static const unsigned char L[32] = {
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0x10};

static void set_gf(gf r, const gf a) {
    memcpy(r, a, sizeof(gf));
}

static void car25519(gf o) {
    for (int i = 0; i < 16; i++) {
        o[i] += 65536;
        int64_t c = o[i] >> 16;
        o[(i + 1) * (i < 15)] += c - 1 + 37 * (c - 1) * (i == 15);
        o[i] -= c * 65536;
    }
}

/* Swaps p and q when b is 1, in constant time. */
static void sel25519(gf p, gf q, int b) {
    int64_t c = ~((int64_t)b - 1);
    for (int i = 0; i < 16; i++) {
        int64_t t = c & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
    }
}

static void pack25519(unsigned char *o, const gf n) {
    gf m, t;
    set_gf(t, n);
    car25519(t);
    car25519(t);
    car25519(t);
    for (int j = 0; j < 2; j++) {
        m[0] = t[0] - 0xffed;
        for (int i = 1; i < 15; i++) {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        int b = (int)((m[15] >> 16) & 1);
        m[14] &= 0xffff;
        sel25519(t, m, 1 - b);
    }
    for (int i = 0; i < 16; i++) {
        o[2 * i]     = (unsigned char)(t[i] & 0xff);
        o[2 * i + 1] = (unsigned char)(t[i] >> 8);
    }
}

static int neq25519(const gf a, const gf b) {
    unsigned char c[32], d[32];
    pack25519(c, a);
    pack25519(d, b);
    return memcmp(c, d, 32) != 0;
}

static int par25519(const gf a) {
    unsigned char d[32];
    pack25519(d, a);
    return d[0] & 1;
}

static void unpack25519(gf o, const unsigned char *n) {
    for (int i = 0; i < 16; i++) o[i] = n[2 * i] + (int64_t)n[2 * i + 1] * 256;
    o[15] &= 0x7fff;
}

static void fe_add(gf o, const gf a, const gf b) {
    for (int i = 0; i < 16; i++) o[i] = a[i] + b[i];
}

static void fe_sub(gf o, const gf a, const gf b) {
    for (int i = 0; i < 16; i++) o[i] = a[i] - b[i];
}

static void fe_mul(gf o, const gf a, const gf b) {
    int64_t t[31] = {0};
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++) t[i + j] += a[i] * b[j];
    for (int i = 0; i < 15; i++) t[i] += 38 * t[i + 16];
    memcpy(o, t, sizeof(gf));
    car25519(o);
    car25519(o);
}

static void fe_sq(gf o, const gf a) {
    fe_mul(o, a, a);
}

/* o = i^(p-2) */
static void inv25519(gf o, const gf i) {
    gf c;
    set_gf(c, i);
    for (int a = 253; a >= 0; a--) {
        fe_sq(c, c);
        if (a != 2 && a != 4) fe_mul(c, c, i);
    }
    set_gf(o, c);
}

/* o = i^((p-5)/8) = i^(2^252 - 3) */
static void pow2523(gf o, const gf i) {
    gf c;
    set_gf(c, i);
    for (int a = 250; a >= 0; a--) {
        fe_sq(c, c);
        if (a != 1) fe_mul(c, c, i);
    }
    set_gf(o, c);
}

/* p += q (unified addition on the twisted Edwards curve). */
static void point_add(gf p[4], gf q[4]) {
    gf a, b, c, d, t, e, f, g, h;
    fe_sub(a, p[1], p[0]);
    fe_sub(t, q[1], q[0]);
    fe_mul(a, a, t);
    fe_add(b, p[0], p[1]);
    fe_add(t, q[0], q[1]);
    fe_mul(b, b, t);
    fe_mul(c, p[3], q[3]);
    fe_mul(c, c, D2);
    fe_mul(d, p[2], q[2]);
    fe_add(d, d, d);
    fe_sub(e, b, a);
    fe_sub(f, d, c);
    fe_add(g, d, c);
    fe_add(h, b, a);
    fe_mul(p[0], e, f);
    fe_mul(p[1], h, g);
    fe_mul(p[2], g, f);
    fe_mul(p[3], e, h);
}

static void point_cswap(gf p[4], gf q[4], int b) {
    for (int i = 0; i < 4; i++) sel25519(p[i], q[i], b);
}

static void point_pack(unsigned char *r, gf p[4]) {
    gf tx, ty, zi;
    inv25519(zi, p[2]);
    fe_mul(tx, p[0], zi);
    fe_mul(ty, p[1], zi);
    pack25519(r, ty);
    r[31] ^= (unsigned char)(par25519(tx) << 7);
}

/* p = s * q (double and add, 256 bits); q is clobbered. */
static void scalarmult(gf p[4], gf q[4], const unsigned char *s) {
    set_gf(p[0], GF0);
    set_gf(p[1], GF1);
    set_gf(p[2], GF1);
    set_gf(p[3], GF0);
    for (int i = 255; i >= 0; i--) {
        int b = (s[i / 8] >> (i & 7)) & 1;
        point_cswap(p, q, b);
        point_add(q, p);
        point_add(p, p);
        point_cswap(p, q, b);
    }
}

static void scalarbase(gf p[4], const unsigned char *s) {
    gf q[4];
    set_gf(q[0], GX);
    set_gf(q[1], GY);
    set_gf(q[2], GF1);
    fe_mul(q[3], GX, GY);
    scalarmult(p, q, s);
}

/* r = -A for the encoded point `p`; -1 when p is not on the curve. */
static int unpackneg(gf r[4], const unsigned char p[32]) {
    gf t, chk, num, den, den2, den4, den6;
    set_gf(r[2], GF1);
    unpack25519(r[1], p);
    fe_sq(num, r[1]);
    fe_mul(den, num, D);
    fe_sub(num, num, r[2]);
    fe_add(den, r[2], den);
    fe_sq(den2, den);
    fe_sq(den4, den2);
    fe_mul(den6, den4, den2);
    fe_mul(t, den6, num);
    fe_mul(t, t, den);
    pow2523(t, t);
    fe_mul(t, t, num);
    fe_mul(t, t, den);
    fe_mul(t, t, den);
    fe_mul(r[0], t, den);
    fe_sq(chk, r[0]);
    fe_mul(chk, chk, den);
    if (neq25519(chk, num)) fe_mul(r[0], r[0], SQRTM1);
    fe_sq(chk, r[0]);
    fe_mul(chk, chk, den);
    if (neq25519(chk, num)) return -1;
    if (par25519(r[0]) == (p[31] >> 7)) fe_sub(r[0], GF0, r[0]);
    fe_mul(r[3], r[0], r[1]);
    return 0;
}

/* x[0..64) (little endian, as signed limbs) modulo L into r[0..32). */
static void mod_l(unsigned char r[32], int64_t x[64]) {
    int64_t carry;
    int i, j;
    for (i = 63; i >= 32; i--) {
        carry = 0;
        for (j = i - 32; j < i - 12; j++) {
            x[j] += carry - 16 * x[i] * L[j - (i - 32)];
            carry = (x[j] + 128) >> 8;
            x[j] -= carry * 256;
        }
        x[j] += carry;
        x[i] = 0;
    }
    carry = 0;
    for (j = 0; j < 32; j++) {
        x[j] += carry - (x[31] >> 4) * L[j];
        carry = x[j] >> 8;
        x[j] &= 255;
    }
    for (j = 0; j < 32; j++) x[j] -= carry * L[j];
    for (i = 0; i < 32; i++) {
        x[i + 1] += x[i] >> 8;
        r[i] = (unsigned char)(x[i] & 255);
    }
}

/* h = SHA-512(R || A || M) mod L */
static void challenge(unsigned char h[32], const unsigned char *sig, const unsigned char *pk,
                      const unsigned char *msg, size_t n) {
    unsigned char d[64];
    int64_t x[64];
    Sha512 s;
    sha512_init(&s);
    sha512_update(&s, sig, 32);
    sha512_update(&s, pk, 32);
    sha512_update(&s, msg, n);
    sha512_final(&s, d);
    for (int i = 0; i < 64; i++) x[i] = d[i];
    mod_l(h, x);
}

/* 1 when the 32-byte little-endian scalar is below L (RFC 8032 section 5.1.7). */
static int scalar_canonical(const unsigned char *s) {
    for (int i = 31; i >= 0; i--) {
        if (s[i] != L[i]) return s[i] < L[i];
    }
    return 0;
}

int tn_ed25519_verify(const unsigned char sig[TN_ED25519_SIG_BYTES], const unsigned char *msg,
                      size_t n, const unsigned char pk[TN_ED25519_PUBKEY_BYTES]) {
    gf p[4], q[4];
    unsigned char h[32], t[32];
    if (!scalar_canonical(sig + 32) || unpackneg(q, pk) != 0) return 0;
    challenge(h, sig, pk, msg, n);
    scalarmult(p, q, h);
    scalarbase(q, sig + 32);
    point_add(p, q);
    point_pack(t, p);
    return memcmp(sig, t, 32) == 0;
}
