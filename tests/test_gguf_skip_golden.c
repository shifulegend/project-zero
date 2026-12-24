/*
 * tests/test_gguf_skip_golden.c -- the metadata value skipper behind gguf_read_header, hashed over
 * generated images whose first entry is an array of every element type 0..13 (counts 0..3), arrays
 * of arrays two and three deep with mixed inner types, arrays of strings, and absurd counts, each
 * followed by a u32 entry whose value proves the cursor landed in the right place. The hash covers
 * the result code, the entry count, that trailing value and the array fields; every truncation of
 * every image is also read from an exactly sized buffer and its result code hashed. Recorded from
 * skip_meta_value before it was split into scalar, string and array steps.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/gguf_reader.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x3bce31049ed6c3e6ull
#define CAP 2048

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_u64(uint64_t v) {
    mix(&v, sizeof v);
}

typedef struct {
    uint8_t b[CAP];
    size_t n;
} Img;

static void put(Img *im, const void *p, size_t n) {
    if (im->n + n <= CAP) memcpy(im->b + im->n, p, n);
    im->n += n;
}
static void put_u32(Img *im, uint32_t v) {
    put(im, &v, 4);
}
static void put_u64(Img *im, uint64_t v) {
    put(im, &v, 8);
}
static void put_str(Img *im, const char *s) {
    put_u64(im, strlen(s));
    put(im, s, strlen(s));
}

static const uint32_t k_scalar_size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

static void put_elems(Img *im, uint32_t et, uint64_t cnt, int depth);

/* One array element of type et (the element itself is an array when et is 9). */
static void put_elem(Img *im, uint32_t et, uint64_t i, int depth) {
    static const uint32_t INNER[] = {4, 8, 9, 10, 0, 12};
    if (et == 8) {
        static const char *const S[] = {"", "a", "bc"};
        put_str(im, S[i % 3]);
    } else if (et == 9) {
        uint32_t it = depth >= 2 ? 4 : INNER[(i + (uint64_t)depth) % 6];
        put_u32(im, it);
        put_u64(im, (i + 1) % 3);
        put_elems(im, it, (i + 1) % 3, depth + 1);
    } else if (et < 13) {
        static const uint8_t Z[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        put(im, Z, k_scalar_size[et]);
    }
}

static void put_elems(Img *im, uint32_t et, uint64_t cnt, int depth) {
    for (uint64_t i = 0; i < cnt; i++) put_elem(im, et, i, depth);
}

static size_t build(Img *im, uint32_t et, uint64_t cnt, uint64_t emit) {
    im->n = 0;
    put_u32(im, 0x46554747u);
    put_u32(im, 3);
    put_u64(im, 0);
    put_u64(im, 2);
    put_str(im, "arr");
    put_u32(im, 9);
    put_u32(im, et);
    put_u64(im, cnt);
    put_elems(im, et, emit, 1);
    put_str(im, "after");
    put_u32(im, 4);
    put_u32(im, 0xA5);
    size_t header_len = im->n;
    while (im->n % 32) put(im, "\0", 1);
    put(im, "dddddddddddddddddddddddddddddddd", 32);
    return header_len;
}

static long g_ok;
static TernaryError read_image(const uint8_t *bytes, size_t n, int hash) {
    uint8_t *copy = (uint8_t *)malloc(n ? n : 1);
    memcpy(copy, bytes, n);
    GGUFHeader *h = (GGUFHeader *)malloc(sizeof(*h));
    memset(h, 0x5A, sizeof(*h));
    TernaryError rc = gguf_read_header(h, copy, n);
    mix_u64((uint64_t)rc);
    if (hash && rc == TN_OK) g_ok++;
    if (hash && rc == TN_OK) {
        mix_u64(h->n_meta);
        mix_u64(gguf_meta_u32(h, "after", 0xdead));
        mix_u64(gguf_meta_array_count(h, "arr"));
        GGUFValType et = GGUF_VAL_UINT8;
        const void *d  = gguf_meta_array_data(h, "arr", &et);
        mix_u64((uint64_t)et);
        mix_u64(d ? (uint64_t)((const uint8_t *)d - copy) : ~0ull);
    }
    if (n >= 24) gguf_header_free(h);
    free(h);
    free(copy);
    return rc;
}

static void one_image(uint32_t et, uint64_t cnt, uint64_t emit) {
    Img im;
    build(&im, et, cnt, emit);
    if (im.n > CAP) return;
    read_image(im.b, im.n, 1);
    for (size_t cut = 24; cut < im.n; cut++) read_image(im.b, cut, 0);
}

static void test_skip_golden(void) {
    for (uint32_t et = 0; et <= 14; et++)
        for (uint64_t c = 0; c <= 3; c++) one_image(et, c, c);
    for (uint32_t et = 0; et <= 14; et++) one_image(et, 1ull << 62, 1);
    one_image(4, 1000, 1000);
    one_image(4, 1000, 10);
    one_image(9, 3, 2);
    one_image(8, 5, 3);
    if (getenv("SKIP_GOLDEN_PRINT"))
        printf("hash 0x%016llxull ok=%ld\n", (unsigned long long)g_hash, g_ok);
    TEST_ASSERT(g_ok >= 40, "enough intact images parse");
    TEST_ASSERT(g_hash == EXPECTED_HASH, "metadata skipping matches the recorded hash");
}

int main(void) {
    printf("=== gguf metadata skip golden ===\n");
    RUN_TEST(test_skip_golden);
    TEST_SUMMARY();
}
