/*
 * catalog/catalog_fit.c — see catalog/catalog_fit.h.
 */
#include "catalog/catalog_fit.h"

#include <string.h>

#include "platform/tn_strings.h"

/* 2026-12-25: file/8 + 256 MiB covers a few thousand tokens of KV cache on the 0.1-8B models
 * measured so far; it is an estimate, shown as one ("about"), not a promise. */
#define OVERHEAD_FIXED (256LL * 1024 * 1024)
#define OVERHEAD_DIV 8
#define PREFER_QUANT "Q4_K_M"
#define PREFER_NUM 5 /* Q4_K_M wins when the largest fitting file is <= 5/4 of it */
#define PREFER_DEN 4
/* 70% / 90% as integer percent, compared without floating point */
#define FITS_PCT 70
#define TIGHT_PCT 90

long long catalog_overhead_bytes(long long file_bytes) {
    return file_bytes / OVERHEAD_DIV + OVERHEAD_FIXED;
}

CatFitResult catalog_fit(const CatVariant *v, long long free_bytes) {
    CatFitResult r;
    r.free_bytes     = free_bytes;
    r.need_bytes     = v->bytes + catalog_overhead_bytes(v->bytes);
    long long stated = (long long)(v->min_ram_gb * 1e9);
    if (stated > r.need_bytes) r.need_bytes = stated;
    if (free_bytes <= 0)
        r.state = CAT_FIT_UNKNOWN;
    else if (r.need_bytes * 100 <= free_bytes * FITS_PCT)
        r.state = CAT_FIT_FITS;
    else if (r.need_bytes * 100 <= free_bytes * TIGHT_PCT)
        r.state = CAT_FIT_TIGHT;
    else
        r.state = CAT_FIT_TOO_LARGE;
    return r;
}

const char *catalog_fit_name(CatFit f) {
    if (f == CAT_FIT_FITS) return "fits";
    if (f == CAT_FIT_TIGHT) return "tight";
    return f == CAT_FIT_TOO_LARGE ? "too large" : "unknown";
}

static int index_of_quant(const CatModel *m, const char *quant) {
    for (int i = 0; i < m->n_variants; i++)
        if (strcasecmp(m->variants[i].quant, quant) == 0) return i;
    return -1;
}

/* Without a RAM figure: the curator's pick, else Q4_K_M, else the first. */
static int recommend_unmeasured(const CatModel *m) {
    for (int i = 0; i < m->n_variants; i++)
        if (m->variants[i].recommended) return i;
    int q = index_of_quant(m, PREFER_QUANT);
    return q >= 0 ? q : 0;
}

/* The largest variant whose fit is `state`; -1 when none. */
static int pick(const CatModel *m, long long free_bytes, CatFit state) {
    int best = -1;
    for (int i = 0; i < m->n_variants; i++) {
        if (catalog_fit(&m->variants[i], free_bytes).state != state) continue;
        if (best < 0 || m->variants[i].bytes > m->variants[best].bytes) best = i;
    }
    return best;
}

static int smallest(const CatModel *m) {
    int best = 0;
    for (int i = 1; i < m->n_variants; i++)
        if (m->variants[i].bytes < m->variants[best].bytes) best = i;
    return best;
}

/* Q4_K_M (index q) fits and the largest fitting file (index big) is at most 25% bigger. */
static int prefer_quant(const CatModel *m, int big, int q, long long free_bytes) {
    if (catalog_fit(&m->variants[q], free_bytes).state != CAT_FIT_FITS) return 0;
    return m->variants[big].bytes * PREFER_DEN <= m->variants[q].bytes * PREFER_NUM;
}

int catalog_recommend(const CatModel *m, long long free_bytes) {
    if (m->n_variants <= 0) return -1;
    if (free_bytes <= 0) return recommend_unmeasured(m);
    int big = pick(m, free_bytes, CAT_FIT_FITS);
    if (big < 0) big = pick(m, free_bytes, CAT_FIT_TIGHT);
    if (big < 0) return smallest(m);
    int q = index_of_quant(m, PREFER_QUANT);
    return q >= 0 && q != big && prefer_quant(m, big, q, free_bytes) ? q : big;
}
