#include "brand/block_font.h"

#include <ctype.h>
#include <string.h>

/* '.' = blank, '#' = ink. Moved here from cli/banner.c (2026-10-18) so the
 * web UI logo uses the exact same glyphs as the terminal banner. */
typedef struct {
    const char *rows[TN_BLOCK_FONT_ROWS];
    int width;
} Glyph;

static const Glyph GLYPH_P     = {{"####.", "#..#.", "####.", "#....", "#...."}, 5};
static const Glyph GLYPH_R     = {{"####.", "#..#.", "####.", "#.#..", "#..#."}, 5};
static const Glyph GLYPH_O     = {{".###.", "#...#", "#...#", "#...#", ".###."}, 5};
static const Glyph GLYPH_J     = {{"..###", "...#.", "...#.", "#..#.", ".##.."}, 5};
static const Glyph GLYPH_E     = {{"#####", "#....", "###..", "#....", "#####"}, 5};
static const Glyph GLYPH_C     = {{".####", "#....", "#....", "#....", ".####"}, 5};
static const Glyph GLYPH_T     = {{"#####", "..#..", "..#..", "..#..", "..#.."}, 5};
static const Glyph GLYPH_Z     = {{"#####", "...#.", "..#..", ".#...", "#####"}, 5};
static const Glyph GLYPH_SPACE = {{"...", "...", "...", "...", "..."}, 3};

/* Letter (upper case) -> glyph; the three gap characters share the blank glyph. */
static const struct {
    char c;
    const Glyph *glyph;
} k_glyphs[] = {
    {'P', &GLYPH_P},     {'R', &GLYPH_R},     {'O', &GLYPH_O},     {'J', &GLYPH_J},
    {'E', &GLYPH_E},     {'C', &GLYPH_C},     {'T', &GLYPH_T},     {'Z', &GLYPH_Z},
    {' ', &GLYPH_SPACE}, {'-', &GLYPH_SPACE}, {'_', &GLYPH_SPACE},
};

static const Glyph *glyph_for(char c) {
    int up = toupper((unsigned char)c);
    for (size_t i = 0; i < sizeof k_glyphs / sizeof k_glyphs[0]; i++)
        if (k_glyphs[i].c == up) return k_glyphs[i].glyph;
    return NULL;
}

int tn_block_font_supports(const char *text) {
    if (!text || !*text) return 0;
    for (const char *p = text; *p; p++)
        if (!glyph_for(*p)) return 0;
    return 1;
}

/* Append one column to buf; 0 (and an empty string) when it would not fit with the terminator. */
static int put_col(char *buf, size_t cap, size_t *n, char ch) {
    if (*n + 2 >= cap) {
        buf[0] = '\0';
        return 0;
    }
    buf[(*n)++] = ch;
    return 1;
}

/* One row of one glyph. */
static int put_glyph_row(char *buf, size_t cap, size_t *n, const char *row, int raw) {
    for (const char *c = row; *c; c++)
        if (!put_col(buf, cap, n, (raw || *c == '#') ? *c : ' ')) return 0;
    return 1;
}

/* One row of the whole text, a blank column between letters. */
static int put_text_row(char *buf, size_t cap, size_t *n, const char *text, int r, int raw) {
    for (const char *p = text; *p; p++) {
        if (!put_glyph_row(buf, cap, n, glyph_for(*p)->rows[r], raw)) return 0;
        if (p[1] && !put_col(buf, cap, n, raw ? '.' : ' ')) return 0;
    }
    return 1;
}

size_t tn_block_font_render(const char *text, char *buf, size_t cap, int raw) {
    if (!buf || cap == 0 || !tn_block_font_supports(text)) return 0;
    size_t n = 0;
    for (int r = 0; r < TN_BLOCK_FONT_ROWS; r++) {
        if (!put_text_row(buf, cap, &n, text, r, raw)) return 0;
        buf[n++] = '\n';
    }
    buf[n] = '\0';
    return n;
}
