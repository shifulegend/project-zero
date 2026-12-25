#include "tokenizer/pretokenize.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tokenizer/pretok_internal.h"

/* ── Code points ───────────────────────────────────────────────────────── */

/* True when the n bytes after u[i] all exist and are UTF-8 continuation bytes. */
static int conts(const unsigned char *u, size_t i, size_t len, size_t n) {
    if (i + n >= len) return 0;
    for (size_t k = 1; k <= n; k++)
        if ((u[i + k] & 0xC0) != 0x80) return 0;
    return 1;
}

/* The code point starting at u[i] and its byte length *k; a stray or truncated byte is one unit. */
static uint32_t utf8_unit(const unsigned char *u, size_t i, size_t len, size_t *k) {
    static const unsigned char lead[4] = {0, 0xC0, 0xE0, 0xF0}; /* smallest lead byte by n */
    *k                                 = 1;
    for (size_t n = 3; n >= 1; n--) {
        if (u[i] < lead[n] || !conts(u, i, len, n)) continue;
        uint32_t cp = u[i] & (0x7Fu >> (n + 1));
        for (size_t j = 1; j <= n; j++) cp = (cp << 6) | (u[i + j] & 0x3Fu);
        *k = n + 1;
        return cp;
    }
    return u[i];
}

static int cpts_decode(Cpts *c, const char *s, size_t len) {
    c->cp  = (uint32_t *)malloc((len + 1) * sizeof(uint32_t));
    c->off = (size_t *)malloc((len + 1) * sizeof(size_t));
    c->n   = 0;
    if (!c->cp || !c->off) {
        free(c->cp);
        free(c->off);
        return -1;
    }
    const unsigned char *u = (const unsigned char *)s;
    size_t i               = 0;
    while (i < len) {
        size_t k;
        uint32_t v    = utf8_unit(u, i, len, &k);
        c->off[c->n]  = i;
        c->cp[c->n++] = v;
        i += k;
    }
    c->off[c->n] = len;
    return 0;
}

static void cpts_free(Cpts *c) {
    free(c->cp);
    free(c->off);
}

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

int pretok_cp_class(uint32_t c) {
    if (c == OUT_OF_RANGE) return 0;
    if (c < 0x80) {
        if (c >= '0' && c <= '9') return F_NUMBER;
        if ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') return F_LETTER;
        if (c == ' ' || (c >= 0x09 && c <= 0x0D)) return F_SPACE;
        if (strchr("$+<=>^`|~", (int)c)) return F_SYMBOL;
        if (c >= 0x21 && c <= 0x7E) return F_PUNCT; /* remaining ASCII punctuation */
        return F_OTHER;                             /* control characters */
    }
    if (IN_TABLE(c, k_cp_space)) return F_SPACE;
    if (in(c, 0x80, 0x9F) || in(c, 0x200B, 0x200F) || c == 0xFEFF) return F_OTHER;
    if (IN_TABLE(c, k_cp_number)) return F_NUMBER;
    if (IN_TABLE(c, k_cp_punct)) return F_PUNCT;
    if (IN_TABLE(c, k_cp_symbol)) return F_SYMBOL; /* [^\s\p{L}\p{N}] in every pattern below */
    return F_LETTER;
}

int pretok_cp_is_mark(uint32_t c) {
    return in(c, 0x300, 0x36F) || in(c, 0xFE00, 0xFE0F);
}

/* ── Splitter state ────────────────────────────────────────────────────── */

static int lower(uint32_t c) {
    return (c >= 'A' && c <= 'Z') ? (int)(c | 0x20) : (int)c;
}

static int contraction_pair(int a, int b) {
    if (b == 'e') return a == 'r' || a == 'v';
    return a == 'l' && b == 'l';
}

/* Contractions 's 't 're 've 'm 'll 'd (case-insensitive when ci). Returns the
 * match length or 0. */
static size_t contraction(const Split *s, size_t pos, int ci) {
    if (get_cp(s, pos) != '\'' || pos + 1 >= s->end) return 0;
    int a = ci ? lower(get_cp(s, pos + 1)) : (int)get_cp(s, pos + 1);
    if (a > 0 && a < 128 && strchr("stmd", a)) return 2;
    if (pos + 2 >= s->end) return 0;
    int b = ci ? lower(get_cp(s, pos + 2)) : (int)get_cp(s, pos + 2);
    return contraction_pair(a, b) ? 3 : 0;
}

/* llama.cpp unicode_regex_split_custom_gpt2:
 *   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S) (and \s+) */
/* The run a character of class `fl` starts: letters, numbers, or other symbols (neither space,
 * letter nor number, tagged RUN_OTHER); 0 when it starts none. */
#define RUN_OTHER (1 << 30)
static int run_kind(int fl) {
    if (fl & (F_LETTER | F_NUMBER)) return (fl & F_LETTER) ? F_LETTER : F_NUMBER;
    return (fl && !(fl & F_SPACE)) ? RUN_OTHER : 0;
}

static int in_run(int fl, int kind) {
    return kind == RUN_OTHER ? (fl && !(fl & (F_SPACE | F_LETTER | F_NUMBER))) : (fl & kind) != 0;
}

static void split_gpt2(Split *s) {
    for (size_t pos = s->ini; pos < s->end;) {
        uint32_t cpt = get_cp(s, pos);
        size_t k     = contraction(s, pos, 0);
        if (k) {
            pos += add_tok(s, pos + k);
            continue;
        }
        int kind = run_kind((cpt == ' ') ? get_fl(s, pos + 1) : get_fl(s, pos));
        if (kind) {
            pos += (cpt == ' ');
            while (in_run(get_fl(s, pos), kind)) pos++;
            add_tok(s, pos);
            continue;
        }
        size_t nws = 0;
        while (get_fl(s, pos + nws) & F_SPACE) nws++;
        if (nws > 1 && get_cp(s, pos + nws) != OUT_OF_RANGE) {
            pos += nws - 1;
            add_tok(s, pos);
            continue;
        }
        if (nws > 0) {
            pos += nws;
            add_tok(s, pos);
            continue;
        }
        add_tok(s, ++pos);
    }
}

/* llama.cpp unicode_regex_split_custom_llama3 (max_digits = 3) and _qwen2
 * (max_digits = 1):
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,max}|
 *   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+ */
/* A word: optional non-newline/non-number lead character, then letters. Emits the piece and
 * returns the position after it, or 0 if no word starts here. */
static size_t l3_word(Split *s, size_t pos, uint32_t cpt, int fl) {
    if (cpt == '\r' || cpt == '\n' || (fl & F_NUMBER)) return 0;
    if (!((fl & F_LETTER) || (get_fl(s, pos + 1) & F_LETTER))) return 0;
    pos++;
    while (get_fl(s, pos) & F_LETTER) pos++;
    add_tok(s, pos);
    return pos;
}

/* A run of digits, in pieces of at most max_digits. */
static size_t l3_digits(Split *s, size_t pos, int fl, int max_digits) {
    if (!(fl & F_NUMBER)) return 0;
    size_t ini = pos;
    while (get_fl(s, pos) & F_NUMBER) {
        if (++pos - ini >= (size_t)max_digits) {
            add_tok(s, pos);
            ini = pos;
        }
    }
    add_tok(s, pos);
    return pos;
}

/* Punctuation or symbols (with an optional leading space) and any newlines after them. */
static size_t l3_symbols(Split *s, size_t pos, uint32_t cpt, int fl) {
    int fl2 = (cpt == ' ') ? get_fl(s, pos + 1) : fl;
    if ((fl2 & (F_SPACE | F_LETTER | F_NUMBER)) || !fl) return 0;
    pos += (cpt == ' ');
    while (!(fl2 & (F_SPACE | F_LETTER | F_NUMBER)) && fl2) fl2 = get_fl(s, ++pos);
    uint32_t c2 = get_cp(s, pos);
    while (c2 == '\r' || c2 == '\n') c2 = get_cp(s, ++pos);
    add_tok(s, pos);
    return pos;
}

/* Whitespace (or any single character nothing above took). Always advances. */
static size_t l3_space(Split *s, size_t pos) {
    size_t nws = 0, last_rn = 0;
    while (get_fl(s, pos + nws) & F_SPACE) {
        uint32_t c2 = get_cp(s, pos + nws);
        if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
        nws++;
    }
    if (last_rn > 0) {
        pos = last_rn;
        add_tok(s, pos);
        return pos;
    }
    if (nws > 1 && get_cp(s, pos + nws) != OUT_OF_RANGE) {
        pos += nws - 1;
        add_tok(s, pos);
        return pos;
    }
    if (nws > 0) {
        pos += nws;
        add_tok(s, pos);
        return pos;
    }
    add_tok(s, ++pos);
    return pos;
}

static void split_llama3(Split *s, int max_digits) {
    for (size_t pos = s->ini; pos < s->end;) {
        uint32_t cpt = get_cp(s, pos);
        int fl       = get_fl(s, pos);
        size_t k     = contraction(s, pos, 1);
        if (k) {
            pos += add_tok(s, pos + k);
            continue;
        }
        size_t next = l3_word(s, pos, cpt, fl);
        if (!next) next = l3_digits(s, pos, fl, max_digits);
        if (!next) next = l3_symbols(s, pos, cpt, fl);
        pos = next ? next : l3_space(s, pos);
    }
}

/* ── Pipeline ──────────────────────────────────────────────────────────── */

typedef enum {
    STEP_GPT2,
    STEP_LLAMA3,
    STEP_QWEN2,
    STEP_NUM1,
    STEP_NUMRUN,
    STEP_PUNCT,
    STEP_DIG3,
    STEP_NL,
    STEP_DS_LETTERS,
    STEP_DS_PUNCT,
    STEP_TRAIL_SPACE,
    STEP_CJK,
    STEP_L_RUN,
    STEP_P_RUN
} Step;

/* The character-class pattern each class-driven step splits on. */
static const ClassPat STEP_CLASS[] = {
    [STEP_NUM1] = CLS_NUMBER_ONE,   [STEP_NUMRUN] = CLS_NUMBER_RUN,
    [STEP_PUNCT] = CLS_PUNCT_RUN,   [STEP_DIG3] = CLS_DIGIT3,
    [STEP_NL] = CLS_NEWLINE,        [STEP_DS_LETTERS] = CLS_DS_LETTERS,
    [STEP_DS_PUNCT] = CLS_DS_PUNCT, [STEP_TRAIL_SPACE] = CLS_TRAIL_SPACE,
    [STEP_CJK] = CLS_CJK,           [STEP_L_RUN] = CLS_L_RUN,
    [STEP_P_RUN] = CLS_P_RUN,
};

/* Split one piece with the step: the hand-written GPT-2 / Llama-3 / Qwen2 splitters, or the
 * generic matcher for a character class. */
static void split_step(Split *s, Step st) {
    switch (st) {
        case STEP_GPT2:
            split_gpt2(s);
            break;
        case STEP_LLAMA3:
            split_llama3(s, 3);
            break;
        case STEP_QWEN2:
            split_llama3(s, 1);
            break;
        default:
            pretok_split_class(s, STEP_CLASS[st]);
            break;
    }
}

/* Runs one step over the current piece list (lengths in code points). */
static int run_step(const Cpts *c, Step st, size_t **pieces, int *n_pieces) {
    size_t cap  = c->n + 1;
    size_t *out = (size_t *)malloc(cap * sizeof(size_t));
    if (!out) return -1;
    int n_out    = 0;
    size_t start = 0;
    for (int i = 0; i < *n_pieces; i++) {
        Split s = {c,           start, start + (*pieces)[i],       start,
                   out + n_out, 0,     (int)(cap - (size_t)n_out), 0};
        split_step(&s, st);
        if (s.overflow) {
            free(out);
            return -1;
        }
        n_out += s.n;
        start += (*pieces)[i];
    }
    free(*pieces);
    *pieces   = out;
    *n_pieces = n_out;
    return 0;
}

/* The ordered splitting steps of a pre-tokenizer type (each splits the previous one's pieces). */
static const Step *steps_for_type(PretokType type, int *n_steps) {
    static const Step DEFAULT_STEPS[] = {STEP_PUNCT, STEP_GPT2, STEP_NUMRUN, STEP_DIG3};
    static const Step GPT2_STEPS[]    = {STEP_GPT2};
    static const Step LLAMA3_STEPS[]  = {STEP_LLAMA3};
    static const Step QWEN2_STEPS[]   = {STEP_QWEN2};
    static const Step SMOLLM_STEPS[]  = {STEP_NUM1, STEP_GPT2};
    /* llama.cpp deepseek-llm / deepseek-coder: each regex splits the pieces left by the one
     * before */
    static const Step DEEPSEEK_LLM_STEPS[]   = {STEP_NL,          STEP_DS_LETTERS, STEP_DS_PUNCT,
                                                STEP_TRAIL_SPACE, STEP_CJK,        STEP_NUMRUN};
    static const Step DEEPSEEK_CODER_STEPS[] = {STEP_NL, STEP_L_RUN, STEP_P_RUN, STEP_CJK,
                                                STEP_NUM1};
#define STEPS(arr)                                                                                 \
    do {                                                                                           \
        *n_steps = (int)(sizeof(arr) / sizeof((arr)[0]));                                          \
        return (arr);                                                                              \
    } while (0)
    switch (type) {
        case PRETOK_GPT2:
            STEPS(GPT2_STEPS);
        case PRETOK_LLAMA3:
            STEPS(LLAMA3_STEPS);
        case PRETOK_QWEN2:
        case PRETOK_QWEN35:
            STEPS(QWEN2_STEPS);
        case PRETOK_SMOLLM:
            STEPS(SMOLLM_STEPS);
        case PRETOK_DEEPSEEK_LLM:
            STEPS(DEEPSEEK_LLM_STEPS);
        case PRETOK_DEEPSEEK_CODER:
            STEPS(DEEPSEEK_CODER_STEPS);
        default:
            STEPS(DEFAULT_STEPS);
    }
#undef STEPS
}

/* Run the type's steps over the code points; `pieces` / `n` are replaced by the final split. */
static int run_steps(const Cpts *c, PretokType type, size_t **pieces, int *n) {
    int n_steps       = 0;
    const Step *steps = steps_for_type(type, &n_steps);
    int rc            = 0;
    for (int i = 0; i < n_steps && rc == 0; i++) rc = run_step(c, steps[i], pieces, n);
    return rc;
}

/* Byte offsets and lengths of the `n` pieces; -1 when there are more than `max_frags`. */
static int write_pieces(const Cpts *c, const size_t *pieces, int n, size_t *starts, size_t *lens,
                        int max_frags) {
    if (n > max_frags) return -1;
    size_t cp = 0;
    for (int i = 0; i < n; i++) {
        starts[i] = c->off[cp];
        lens[i]   = c->off[cp + pieces[i]] - c->off[cp];
        cp += pieces[i];
    }
    return n;
}

int pretokenize(PretokType type, const char *text, size_t len, size_t *starts, size_t *lens,
                int max_frags) {
    if (!(text && starts && lens) || max_frags <= 0) return -1;
    if (len == 0) return 0;
    if (type == PRETOK_NONE) {
        starts[0] = 0;
        lens[0]   = len;
        return 1;
    }

    Cpts c;
    if (cpts_decode(&c, text, len) != 0) return -1;
    c.marks_as_letters = type == PRETOK_QWEN35;
    size_t *pieces     = (size_t *)malloc(sizeof(size_t));
    if (!pieces) {
        cpts_free(&c);
        return -1;
    }
    pieces[0] = c.n;
    int n     = 1;
    int rc    = run_steps(&c, type, &pieces, &n);

    int out = rc == 0 ? write_pieces(&c, pieces, n, starts, lens, max_frags) : -1;
    free(pieces);
    cpts_free(&c);
    return out;
}

PretokType pretok_type_from_name(const char *pre) {
    static const struct {
        const char *name;
        PretokType type;
    } k_names[] = {
        {"gpt-2", PRETOK_GPT2},
        {"gpt2", PRETOK_GPT2},
        {"olmo", PRETOK_GPT2},
        {"mpt", PRETOK_GPT2},
        {"jais", PRETOK_GPT2},
        {"trillion", PRETOK_GPT2},
        {"granite-docling", PRETOK_GPT2},
        {"llama3", PRETOK_LLAMA3},
        {"llama-v3", PRETOK_LLAMA3},
        {"llama-bpe", PRETOK_LLAMA3},
        {"smaug-bpe", PRETOK_LLAMA3},
        {"falcon3", PRETOK_LLAMA3},
        {"falcon-h1", PRETOK_LLAMA3},
        {"pixtral", PRETOK_LLAMA3},
        {"midm-2.0", PRETOK_LLAMA3},
        {"lfm2", PRETOK_LLAMA3},
        {"qwen2", PRETOK_QWEN2},
        {"stablelm2", PRETOK_QWEN2},
        {"hunyuan", PRETOK_QWEN2},
        {"deepseek-r1-qwen", PRETOK_QWEN2},
        {"qwen35", PRETOK_QWEN35},
        {"smollm", PRETOK_SMOLLM},
        {"codeshell", PRETOK_SMOLLM},
        {"exaone", PRETOK_SMOLLM},
        {"minerva-7b", PRETOK_SMOLLM},
        {"deepseek-llm", PRETOK_DEEPSEEK_LLM},
        {"deepseek-coder", PRETOK_DEEPSEEK_CODER},
    };
    if (!pre || !*pre) return PRETOK_DEFAULT;
    for (size_t i = 0; i < sizeof(k_names) / sizeof(k_names[0]); i++)
        if (strcmp(pre, k_names[i].name) == 0) return k_names[i].type;
    return PRETOK_DEFAULT; /* includes the literal name "default" */
}

const char *pretok_type_name(PretokType t) {
    switch (t) {
        case PRETOK_NONE:
            return "none";
        case PRETOK_GPT2:
            return "gpt2";
        case PRETOK_LLAMA3:
            return "llama3";
        case PRETOK_QWEN2:
            return "qwen2";
        case PRETOK_QWEN35:
            return "qwen35";
        case PRETOK_SMOLLM:
            return "smollm";
        case PRETOK_DEEPSEEK_LLM:
            return "deepseek-llm";
        case PRETOK_DEEPSEEK_CODER:
            return "deepseek-coder";
        default:
            return "default";
    }
}
