/*
 * catalog/catalog_lookup.c — finders and small helpers over a parsed Catalog (catalog/catalog.h).
 */
#include <ctype.h>
#include <string.h>

#include "catalog/catalog.h"
#include "platform/tn_strings.h"

static int digits(const char *s, int n) {
    for (int i = 0; i < n; i++)
        if (!isdigit((unsigned char)s[i])) return 0;
    return 1;
}

static int num(const char *s, int n) {
    int v = 0;
    for (int i = 0; i < n; i++) v = v * 10 + (s[i] - '0');
    return v;
}

/* Days from 1970-01-01 to y-m-d (proleptic Gregorian; Howard Hinnant's civil algorithm). */
static long long days_from_civil(long long y, int m, int d) {
    y -= m <= 2;
    long long era = (y >= 0 ? y : y - 399) / 400;
    long long yoe = y - era * 400;
    long long doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    long long doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

static int shape_ok(const char *s) {
    static const char shape[] = "dddd-dd-ddTdd:dd:ddZ";
    if (!s || strlen(s) != sizeof(shape) - 1) return 0;
    for (int i = 0; shape[i]; i++)
        if (shape[i] == 'd' ? !digits(s + i, 1) : s[i] != shape[i]) return 0;
    return 1;
}

static int in_range(int v, int lo, int hi) {
    return v >= lo && v <= hi;
}

long long catalog_stamp_epoch(const char *s) {
    if (!shape_ok(s)) return -1;
    int mo = num(s + 5, 2), d = num(s + 8, 2), h = num(s + 11, 2), mi = num(s + 14, 2),
        se = num(s + 17, 2);
    if (!in_range(mo, 1, 12) || !in_range(d, 1, 31)) return -1;
    if (!in_range(h, 0, 23) || !in_range(mi, 0, 59) || !in_range(se, 0, 60)) return -1;
    return days_from_civil(num(s, 4), mo, d) * 86400 + h * 3600 + mi * 60 + se;
}

const CatModel *catalog_find_model(const Catalog *c, const char *id, const CatFamily **fam) {
    for (int i = 0; id && i < c->n_families; i++)
        for (int j = 0; j < c->families[i].n_models; j++) {
            if (strcmp(c->families[i].models[j].id, id) != 0) continue;
            if (fam) *fam = &c->families[i];
            return &c->families[i].models[j];
        }
    return NULL;
}

const CatFamily *catalog_find_family(const Catalog *c, const char *id) {
    for (int i = 0; id && i < c->n_families; i++)
        if (strcasecmp(c->families[i].id, id) == 0) return &c->families[i];
    return NULL;
}

const CatVariant *catalog_find_variant(const CatModel *m, const char *quant) {
    for (int i = 0; quant && i < m->n_variants; i++)
        if (strcasecmp(m->variants[i].quant, quant) == 0) return &m->variants[i];
    return NULL;
}

const char *catalog_support_name(CatSupport s) {
    if (s == CAT_SUPPORT_TESTED) return "tested";
    return s == CAT_SUPPORT_EXPECTED ? "expected" : "unknown";
}
