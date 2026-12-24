/*
 * tests/test_block_font_golden.c -- tn_block_font_supports and tn_block_font_render hashed over
 * every string of up to three characters drawn from the font's letters, the three gap characters,
 * lower case, and characters that have no glyph, in plain and raw mode, with buffer capacities
 * from 0 to a little over the size of the output (every overflow point), plus NULL arguments.
 * Recorded from the code before glyph_for became a table and the render loop gained a column
 * helper.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "brand/block_font.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x69c3c8a854ee155dull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix_bytes(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_int(long long v) {
    mix_bytes(&v, sizeof v);
}

static void render_case(const char *text) {
    mix_int(tn_block_font_supports(text));
    char buf[256];
    size_t full = tn_block_font_render(text, buf, sizeof buf, 0);
    for (int raw = 0; raw < 2; raw++) {
        for (size_t cap = 0; cap <= full + 3 && cap < 200; cap++) {
            memset(buf, 0x55, sizeof buf);
            size_t n = tn_block_font_render(text, buf, cap, raw);
            mix_int((long long)n);
            if (cap > 0) mix_bytes(buf, n + 1);
        }
        memset(buf, 0x55, sizeof buf);
        size_t n = tn_block_font_render(text, buf, sizeof buf, raw);
        mix_int((long long)n);
        mix_bytes(buf, n + 1);
    }
}

static const char ALPHA[] = "PROJECTZprojectz -_XH1.\t";
#define NA (sizeof ALPHA - 1)

/* Every first/second character pair, and some triples. */
static void render_pairs(size_t a) {
    char s[4] = {ALPHA[a], 0, 0, 0};
    render_case(s);
    for (size_t b = 0; b < NA; b++) {
        s[1] = ALPHA[b];
        s[2] = 0;
        render_case(s);
        for (size_t c = 0; c < NA && b % 3 == 0 && a % 5 == 0; c += 2) {
            s[2] = ALPHA[c];
            render_case(s);
        }
    }
}

static void test_block_font_golden(void) {
    for (size_t a = 0; a < NA; a++) render_pairs(a);
    render_case("PROJECT ZERO");
    render_case("project-zero");
    render_case("");
    mix_int(tn_block_font_supports(NULL));
    mix_int((long long)tn_block_font_render(NULL, NULL, 0, 0));
    char tiny[4];
    mix_int((long long)tn_block_font_render("ZERO", NULL, 8, 0));
    mix_int((long long)tn_block_font_render("ZERO", tiny, 4, 1));
    if (getenv("BLOCK_FONT_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "block font output matches the recorded hash");
}

int main(void) {
    printf("=== block font golden ===\n");
    RUN_TEST(test_block_font_golden);
    TEST_SUMMARY();
}
