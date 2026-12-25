#ifndef TN_CATALOG_CATALOG_FIT_H
#define TN_CATALOG_CATALOG_FIT_H

/*
 * catalog/catalog_fit — does a model file fit this machine's free RAM, and which variant of a
 * model should be recommended (2026-12-25). Pure functions of the numbers they are given (the
 * caller reads free RAM with tn_get_free_ram), so every boundary is unit-testable.
 */

#include "catalog/catalog.h"

typedef enum { CAT_FIT_UNKNOWN, CAT_FIT_FITS, CAT_FIT_TIGHT, CAT_FIT_TOO_LARGE } CatFit;

typedef struct {
    CatFit state;
    long long need_bytes; /* the file plus the KV cache and runtime overhead estimate */
    long long free_bytes; /* as given; <= 0 = could not be read */
} CatFitResult;

/* RAM needed beyond the weights: the KV cache and run state, estimated from the file size alone
 * (the manifest carries no layer counts): file/8 plus a fixed 256 MiB. */
long long catalog_overhead_bytes(long long file_bytes);

/* Fit of one variant: need = max(file + overhead, min_ram_gb); "fits" up to 70% of free RAM,
 * "tight" up to 90%, else "too large". free_bytes <= 0 gives CAT_FIT_UNKNOWN. */
CatFitResult catalog_fit(const CatVariant *v, long long free_bytes);

/* The variant to recommend: the largest that fits (else the largest that is tight, else the
 * smallest); when Q4_K_M fits and the largest is at most 25% bigger, Q4_K_M. With no free RAM
 * figure, the curator's `recommended` variant (else Q4_K_M, else the first). Index, or -1. */
int catalog_recommend(const CatModel *m, long long free_bytes);

const char *catalog_fit_name(CatFit f); /* "fits" | "tight" | "too large" | "unknown" */

#endif /* TN_CATALOG_CATALOG_FIT_H */
