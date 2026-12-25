#ifndef TN_CATALOG_CATALOG_VIEW_H
#define TN_CATALOG_CATALOG_VIEW_H

/*
 * catalog/catalog_view — the catalogue as a listing (2026-12-25): rows (one per model, with the
 * variant recommended for this machine, its fit and whether a file is already in the models
 * folder) and three renderings: a tree for a terminal, stable tab-separated `--plain` lines and
 * `--json`. Colour only when the caller says so (never for a pipe or NO_COLOR); fit is always
 * words and numbers, colour only repeats it.
 */

#include <stdio.h>

#include "catalog/catalog_cpu.h"
#include "catalog/catalog_fit.h"

typedef enum { CAT_VIEW_TREE, CAT_VIEW_PLAIN, CAT_VIEW_JSON } CatViewFormat;

/* 1 when this file of the model is already downloaded. The caller knows where models live (the
 * CLI checks the models folder); the catalogue layer does not. */
typedef int (*CatInstalledFn)(const CatModel *m, const CatVariant *v, void *ctx);

/* The downloaded file of `m` to run: the quant asked for, else (quant NULL) the recommended one
 * when it is downloaded, else the first downloaded one. NULL when that is not downloaded. */
const CatVariant *catalog_installed_variant(const CatModel *m, const char *quant,
                                            long long free_bytes, CatInstalledFn installed,
                                            void *ctx);

typedef struct {
    CatViewFormat format;
    const char *family;       /* NULL = every family */
    const char *query;        /* NULL = every model; else words to match (catalog_search) */
    int show_all;             /* also the models that are too large for this machine */
    int color;                /* ANSI colour in the tree */
    int numbered;             /* number the models 1.. in the tree (for /pull <n>) */
    long long free_bytes;     /* free RAM; <= 0 = unknown */
    CatInstalledFn installed; /* NULL = nothing is marked installed */
    void *installed_ctx;
    CatCpu cpu; /* this processor; all zero = do not judge (every file runs) */
} CatViewOpts;

typedef struct {
    const CatFamily *fam;
    const CatModel *model;
    int variant;   /* index of the recommended variant */
    int installed; /* index of an installed variant, or -1 */
    CatFitResult fit;
    CatCpuFit cpu; /* of the recommended variant on this processor */
} CatRow;

/* Models a listing left out, by reason (each has its own footer count). */
typedef struct {
    int too_large; /* for this machine's free RAM */
    int cpu;       /* will not run on this processor (needs AVX2) */
} CatHidden;

/* The rows `o` selects, in catalogue order (at most max). *hidden gets how many models were left
 * out because they are too large or will not run on this processor (0 with show_all). */
int catalog_view_rows(const Catalog *c, const CatViewOpts *o, CatRow *rows, int max,
                      CatHidden *hidden);

/* Writes rows[0..n) in o->format. `hidden` is what catalog_view_rows returned (NULL = none). */
void catalog_view_print(const CatViewOpts *o, const CatRow *rows, int n, const CatHidden *hidden,
                        FILE *out);

/* The card of one model (pz catalog <id>, /catalog <n>): its facts one per line, every file with
 * its size, memory fit and processor fit, and the command that downloads it. */
void catalog_view_card(const CatViewOpts *o, const CatRow *r, FILE *out);

/* "1.7B", "135M", "?" */
void catalog_fmt_params(long long params, char *buf, size_t n);
/* "1.1 GB", "145 MB" (decimal, as the hub and `pz pull` show sizes) */
void catalog_fmt_size(long long bytes, char *buf, size_t n);

/* The JSON rendering (catalog_view_json.c). */
void catalog_view_print_json(const CatViewOpts *o, const CatRow *rows, int n, FILE *out);

#endif /* TN_CATALOG_CATALOG_VIEW_H */
