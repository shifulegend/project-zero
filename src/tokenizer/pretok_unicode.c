#include <stdint.h>
#include <string.h>

#include "tokenizer/pretok_internal.h"

/* ── Character classes ─────────────────────────────────────────────────── */

/* Code point ranges [lo, hi] of the non-ASCII classes (tested in this order below). */
typedef struct {
    uint32_t lo, hi;
} CpRange;

/* whitespace */
static const CpRange k_cp_space[] = {
    {0x85, 0x85}, {0xA0, 0xA0}, {0x1680, 0x1680}, {0x2000, 0x200A}, {0x2028, 0x2028},
    {0x2029, 0x2029}, {0x202F, 0x202F}, {0x205F, 0x205F}, {0x3000, 0x3000},
};

/* numbers (Nd / Nl / No in common blocks) */
static const CpRange k_cp_number[] = {
    {0xB2, 0xB2}, {0xB3, 0xB3}, {0xB9, 0xB9}, {0xBC, 0xBE}, {0x660, 0x669}, {0x6F0, 0x6F9},
    {0x966, 0x96F}, {0x2070, 0x2079}, {0x2080, 0x2089}, {0x2150, 0x2189}, {0x2460, 0x249B},
    {0x2776, 0x2793}, {0x3007, 0x3007}, {0x3021, 0x3029}, {0xFF10, 0xFF19},
};

/* punctuation */
static const CpRange k_cp_punct[] = {
    {0xA1, 0xA1}, {0xA7, 0xA7}, {0xAB, 0xAB}, {0xB6, 0xB6}, {0xB7, 0xB7}, {0xBB, 0xBB},
    {0xBF, 0xBF}, {0x37E, 0x37E}, {0x387, 0x387}, {0x55A, 0x55F}, {0x589, 0x58A},
    {0x60C, 0x60D}, {0x61B, 0x61B}, {0x61F, 0x61F}, {0x6D4, 0x6D4}, {0x964, 0x965},
    {0x2010, 0x2027}, {0x2030, 0x2043}, {0x2045, 0x2051}, {0x2053, 0x205E}, {0x3001, 0x3003},
    {0x3008, 0x3011}, {0x3014, 0x301F}, {0x30FB, 0x30FB}, {0xFF01, 0xFF03}, {0xFF05, 0xFF0A},
    {0xFF0C, 0xFF0F}, {0xFF1A, 0xFF1B}, {0xFF1F, 0xFF20}, {0xFF3B, 0xFF3D}, {0xFF3F, 0xFF3F},
    {0xFF5B, 0xFF5B}, {0xFF5D, 0xFF5D},
};

/* symbols and marks */
static const CpRange k_cp_symbol[] = {
    {0xA2, 0xA6}, {0xA8, 0xA8}, {0xA9, 0xA9}, {0xAC, 0xAC}, {0xAE, 0xB1}, {0xB4, 0xB4},
    {0xB8, 0xB8}, {0xD7, 0xD7}, {0xF7, 0xF7}, {0x2C2, 0x2C5}, {0x2D2, 0x2DF}, {0x300, 0x36F},
    {0x20A0, 0x20CF}, {0x2190, 0x23FF}, {0x2500, 0x27BF}, {0x2900, 0x2BFF}, {0x1F000, 0x1FAFF},
    {0xFE00, 0xFE0F}, {0xFFE0, 0xFFEE},
};

static int in_ranges(uint32_t c, const CpRange *r, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (c >= r[i].lo && c <= r[i].hi) return 1;
    return 0;
}

#define IN_TABLE(c, t) in_ranges((c), (t), sizeof(t) / sizeof((t)[0]))

/* Symbol, punctuation or control class of an ASCII code point that is not alphanumeric/space. */
static int ascii_other_class(uint32_t c) {
    if (strchr("$+<=>^`|~", (int)c)) return F_SYMBOL;
    if (c >= 0x21 && c <= 0x7E) return F_PUNCT; /* remaining ASCII punctuation */
    return F_OTHER;                             /* control characters */
}

/* Class of an ASCII code point (c < 0x80). */
static int ascii_class(uint32_t c) {
    if (c >= '0' && c <= '9') return F_NUMBER;
    if ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') return F_LETTER;
    if (c == ' ' || (c >= 0x09 && c <= 0x0D)) return F_SPACE;
    return ascii_other_class(c);
}

/* C1 controls, zero-width characters and the byte-order mark. */
static int is_invisible(uint32_t c) {
    return in(c, 0x80, 0x9F) || in(c, 0x200B, 0x200F) || c == 0xFEFF;
}

int pretok_cp_class(uint32_t c) {
    if (c == OUT_OF_RANGE) return 0;
    if (c < 0x80) return ascii_class(c);
    if (IN_TABLE(c, k_cp_space)) return F_SPACE;
    if (is_invisible(c)) return F_OTHER;
    if (IN_TABLE(c, k_cp_number)) return F_NUMBER;
    if (IN_TABLE(c, k_cp_punct)) return F_PUNCT;
    if (IN_TABLE(c, k_cp_symbol)) return F_SYMBOL; /* [^\s\p{L}\p{N}] in every pattern below */
    return F_LETTER;
}

int pretok_cp_is_mark(uint32_t c) {
    return in(c, 0x300, 0x36F) || in(c, 0xFE00, 0xFE0F);
}
