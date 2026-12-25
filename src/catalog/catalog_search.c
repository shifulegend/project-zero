/*
 * catalog/catalog_search.c — see catalog/catalog_search.h.
 */
#include "catalog/catalog_search.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

#include "platform/tn_strings.h"

/* 1 when `word` (n bytes) appears in `text`, ignoring case. */
static int has_word(const char *text, const char *word, size_t n) {
    for (const char *p = text; *p; p++)
        if (strncasecmp(p, word, n) == 0) return 1;
    return 0;
}

static int model_has(const CatFamily *f, const CatModel *m, const char *w, size_t n) {
    const char *fields[] = {m->id,   m->name,    m->repo,  m->tags, f->id,
                            f->name, f->vendor,  f->blurb, f->arch};
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); i++)
        if (has_word(fields[i], w, n)) return 1;
    for (int i = 0; i < m->n_variants; i++)
        if (has_word(m->variants[i].quant, w, n)) return 1;
    return 0;
}

int catalog_model_matches(const CatFamily *f, const CatModel *m, const char *query) {
    if (!query) return 1;
    if (strlen(query) > CAT_QUERY_MAX) return 0;
    for (const char *p = query; *p;) {
        while (*p == ' ' || *p == '\t') p++;
        size_t n = strcspn(p, " \t");
        if (n > 0 && !model_has(f, m, p, n)) return 0;
        p += n;
    }
    return 1;
}

int catalog_count_matches(const Catalog *c, const char *query) {
    int n = 0;
    for (int i = 0; i < c->n_families; i++)
        for (int j = 0; j < c->families[i].n_models; j++)
            n += catalog_model_matches(&c->families[i], &c->families[i].models[j], query);
    return n;
}

/* Edit distance between a and the first bn bytes of b, ignoring case (short words only). */
static int distance(const char *a, const char *b, size_t bn) {
    int prev[CAT_ID_MAX + 2], cur[CAT_ID_MAX + 2];
    size_t an = strlen(a);
    if (an > CAT_ID_MAX || bn > CAT_ID_MAX) return 99;
    for (size_t j = 0; j <= bn; j++) prev[j] = (int)j;
    for (size_t i = 1; i <= an; i++) {
        cur[0] = (int)i;
        for (size_t j = 1; j <= bn; j++) {
            int sub = prev[j - 1] + (tolower((unsigned char)a[i - 1]) !=
                                     tolower((unsigned char)b[j - 1]));
            int del = prev[j] + 1, ins = cur[j - 1] + 1;
            cur[j]  = sub < del ? (sub < ins ? sub : ins) : (del < ins ? del : ins);
        }
        memcpy(prev, cur, sizeof(int) * (bn + 1));
    }
    return prev[bn];
}

/* An id that contains the word, or whose start is one or two typos away from it. */
static int looks_like(const char *id, const char *word) {
    size_t wl = strlen(word), il = strlen(id);
    if (wl < 2) return 0;
    if (has_word(id, word, wl)) return 1;
    return distance(word, id, wl < il ? wl : il) <= (wl >= 6 ? 2 : 1);
}

int catalog_suggest(const Catalog *c, const char *word, char out[][CAT_ID_MAX + 1], int max) {
    int n = 0;
    if (!word) return 0;
    for (int i = 0; i < c->n_families && n < max; i++)
        for (int j = 0; j < c->families[i].n_models && n < max; j++) {
            const char *id = c->families[i].models[j].id;
            if (looks_like(id, word)) snprintf(out[n++], CAT_ID_MAX + 1, "%s", id);
        }
    return n;
}
