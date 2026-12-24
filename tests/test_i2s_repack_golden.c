/*
 * tests/test_i2s_repack_golden.c -- tn_i2s_repack over generated I2_S tensors: one to three rows
 * of 128, 256 and 384 weights, codes drawn from {0,1,2} or with a few 0b11 codes planted at the
 * start, middle and end of a block, scales that are finite, zero, negative, nan and infinite,
 * and the argument checks (NULL pointers, zero and negative sizes, an inner size that is not a
 * multiple of 128). A hash of the return value, the scale and every output byte, recorded from
 * the code before it was split into helpers. PZ_GOLDEN_PRINT=1 prints the hash.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/gguf_i2s.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x75bb01101e51aa6cull
#define COUNT(a) (sizeof(a) / sizeof *(a))

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static uint32_t g_seed = 12345;
static uint32_t rnd(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed >> 8;
}

/* Fills the packed codes with {0,1,2} only (no 0b11 pair anywhere). */
static void fill_valid(uint8_t *src, size_t n) {
    for (size_t i = 0; i < n / 4; i++) {
        uint8_t b = 0;
        for (int k = 0; k < 4; k++) b = (uint8_t)((b << 2) | (rnd() % 3));
        src[i] = b;
    }
}

static void run_case(int rows, int inner, int plant, float scale) {
    size_t n = (size_t)rows * (size_t)inner;
    uint8_t src[4096], dst[4096], dst_before[4096];
    memset(src, 0, sizeof src);
    memset(dst, 0xA5, sizeof dst);
    memcpy(dst_before, dst, sizeof dst);
    fill_valid(src, n);
    if (plant >= 0) src[(size_t)plant % (n / 4)] |= (uint8_t)(3u << (2 * (plant % 4)));
    memcpy(src + n / 4, &scale, sizeof scale);
    float out = -7.0f;
    int r     = tn_i2s_repack(dst, &out, src, rows, inner);
    mix(&r, sizeof r);
    mix(&out, sizeof out);
    mix(dst, sizeof dst);
}

static void run_shape(int rows, int inner) {
    float scales[] = {0.5f, 0.0f, -2.25f, NAN, INFINITY, -INFINITY, 1e-30f};
    int plants[]   = {-1, 0, 5, 31, 32, 47, 63, 64, 100, 127};
    for (size_t s = 0; s < COUNT(scales); s++)
        for (size_t p = 0; p < COUNT(plants); p++) run_case(rows, inner, plants[p], scales[s]);
}

static void test_all(void) {
    int rows[]   = {1, 2, 3};
    int inners[] = {128, 256, 384};
    for (size_t a = 0; a < COUNT(rows); a++)
        for (size_t b = 0; b < COUNT(inners); b++) run_shape(rows[a], inners[b]);
    uint8_t src[600], dst[600];
    float sc;
    memset(src, 0, sizeof src);
    int r = tn_i2s_repack(NULL, &sc, src, 1, 128);
    mix(&r, sizeof r);
    r = tn_i2s_repack(dst, NULL, src, 1, 128);
    mix(&r, sizeof r);
    r = tn_i2s_repack(dst, &sc, NULL, 1, 128);
    mix(&r, sizeof r);
    int bad[][2] = {{0, 128}, {-1, 128}, {1, 0}, {1, -128}, {1, 127}, {1, 129}, {2, 192}, {1, 64}};
    for (size_t i = 0; i < COUNT(bad); i++) {
        r = tn_i2s_repack(dst, &sc, src, bad[i][0], bad[i][1]);
        mix(&r, sizeof r);
    }
    if (getenv("PZ_GOLDEN_PRINT"))
        fprintf(stderr, "hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "repack results match the recorded hash");
}

int main(void) {
    printf("=== i2s repack golden ===\n");
    RUN_TEST(test_all);
    TEST_SUMMARY();
}
