/*
 * tests/test_md_render_golden.c -- md_render_feed / md_render_flush over generated streams: text
 * built from fence, bold and inline-code markers (complete, unclosed, partial like "``" or "*"),
 * words, newlines and multi-byte text, cut into pieces at random points so markers straddle
 * piece boundaries, with colour on and off, plus streams whose open construct passes the 4 KiB
 * safety valve and NULL / empty pieces. The hash covers the exact bytes written after every
 * piece and after the final flush, recorded from md_process before it was split.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cli/md_render.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x18a7993dac8e888full

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static unsigned long long g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static const char *const FRAGS[] = {
    "```",
    "``",
    "`",
    "**",
    "*",
    "hello",
    " ",
    "\n",
    "code()",
    "bold",
    "x",
    "```c\nint a;\n",
    "\xE4\xB8\xAD",
    "`` `",
    "***",
    "****",
    "```` ``",
    "a**b",
};
#define N_FRAGS ((int)(sizeof FRAGS / sizeof FRAGS[0]))

/* Feed `text` in pieces of 1..maxp bytes and mix everything written after each piece. */
static void run_stream(const char *text, int color, unsigned maxp) {
    char *captured = NULL;
    size_t csize   = 0;
    FILE *mem      = open_memstream(&captured, &csize);
    MdRenderState st;
    md_render_init(&st, mem, color);
    size_t len = strlen(text), pos = 0;
    char piece[64];
    while (pos < len) {
        size_t n = 1 + rnd(maxp);
        if (n > len - pos) n = len - pos;
        if (n > sizeof piece - 1) n = sizeof piece - 1;
        memcpy(piece, text + pos, n);
        piece[n] = '\0';
        md_render_feed(&st, piece);
        fflush(mem);
        mix(captured, csize);
        mix("|", 1);
        pos += n;
    }
    md_render_feed(&st, NULL);
    md_render_feed(&st, "");
    md_render_flush(&st);
    fflush(mem);
    mix(captured, csize);
    md_render_free(&st);
    fclose(mem);
    free(captured);
}

static void test_md_golden(void) {
    char text[512];
    for (int it = 0; it < 3000; it++) {
        size_t n = 0;
        int k    = (int)rnd(14);
        for (int i = 0; i < k; i++) {
            const char *f = FRAGS[rnd(N_FRAGS)];
            size_t l      = strlen(f);
            memcpy(text + n, f, l);
            n += l;
        }
        text[n]   = '\0';
        int color = (int)rnd(2);
        run_stream(text, color, 1 + rnd(9));
    }
    /* open constructs past the safety valve, for each marker */
    static char big[9000];
    const char *openers[] = {"```", "**", "`"};
    for (int o = 0; o < 3; o++) {
        for (int len = 4000; len <= 4200; len += 40) {
            size_t ol = strlen(openers[o]);
            memcpy(big, "pre ", 4);
            memcpy(big + 4, openers[o], ol);
            memset(big + 4 + ol, 'q', (size_t)len);
            big[4 + ol + (size_t)len] = '\0';
            run_stream(big, (int)(len & 1), 50);
        }
        /* one byte at a time, so the buffer passes through exactly 4096 pending bytes */
        size_t ol = strlen(openers[o]);
        memcpy(big, openers[o], ol);
        memset(big + ol, 'q', 4100);
        big[ol + 4100] = '\0';
        run_stream(big, 0, 1);
        run_stream(big, 1, 1);
    }
    if (getenv("MD_RENDER_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "rendered bytes match the recorded hash");
}

int main(void) {
    printf("=== md_render golden ===\n");
    RUN_TEST(test_md_golden);
    TEST_SUMMARY();
}
