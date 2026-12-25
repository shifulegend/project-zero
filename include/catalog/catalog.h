#ifndef TN_CATALOG_CATALOG_H
#define TN_CATALOG_CATALOG_H

/*
 * catalog/catalog — the model catalogue (2026-12-25): which models pz knows, grouped by family,
 * with the files each one ships in. The data is a manifest (catalog/catalog.json, schema 1,
 * see .claude/progress/model-catalogue.md); this header is the parsed, validated form.
 *
 * catalog_parse treats the text as untrusted: a size cap, every string length-bounded and
 * restricted to the characters its field allows, ids and file names through the same checks a
 * pulled file goes through (cli/model_ref), https-only URLs, schema > 1 refused. It fails closed:
 * on any error nothing is returned.
 */

#include <stddef.h>

#define CAT_MAX_BYTES (4 * 1024 * 1024) /* the manifest text, whole */
/* JSON nodes a manifest may hold: json_dom's default cap (8192) is too small for ~150 models
 * (about 60 nodes each); this bounds memory at roughly 15 MB while the 4 MiB text cap bounds it
 * too. Passed to jd_parse_ex only here. */
#define CAT_MAX_NODES 262144
#define CAT_MAX_FAMILIES 64
#define CAT_MAX_MODELS 64   /* per family */
#define CAT_MAX_VARIANTS 32 /* per model */
#define CAT_MAX_TAGS 8
#define CAT_ID_MAX 64
#define CAT_NAME_MAX 96
#define CAT_BLURB_MAX 240
#define CAT_URL_MAX 255
#define CAT_REPO_MAX 200 /* "owner/repo" */
#define CAT_STAMP_MAX 24 /* "2026-12-25T00:00:00Z" */
#define CAT_SCHEMA 1

typedef enum { CAT_SUPPORT_UNKNOWN, CAT_SUPPORT_EXPECTED, CAT_SUPPORT_TESTED } CatSupport;

/* One downloadable file of a model. */
typedef struct {
    char quant[40 + 1];
    char file[200 + 1];
    char sha256[65]; /* lower case */
    long long bytes;
    double min_ram_gb; /* 0 = not stated */
    int recommended;   /* the curator's default when RAM is unknown */
} CatVariant;

typedef struct {
    char id[CAT_ID_MAX + 1];
    char name[CAT_NAME_MAX + 1];
    char repo[CAT_REPO_MAX + 1]; /* "owner/repo" */
    char revision[65];
    char license_spdx[49];
    char license_url[CAT_URL_MAX + 1]; /* https only, "" = none */
    char tags[CAT_MAX_TAGS * 25];      /* comma separated */
    long long params;                  /* 0 = not stated */
    int context_length;                /* 0 = not stated */
    int gated;
    CatSupport support;
    CatVariant *variants;
    int n_variants;
} CatModel;

typedef struct {
    char id[CAT_ID_MAX + 1];
    char name[CAT_NAME_MAX + 1];
    char vendor[CAT_NAME_MAX + 1];
    char blurb[CAT_BLURB_MAX + 1];
    char arch[CAT_ID_MAX + 1];
    CatModel *models;
    int n_models;
} CatFamily;

typedef struct {
    int schema;
    int version; /* catalog_version: only ever goes up */
    char generated_at[CAT_STAMP_MAX];
    char expires_at[CAT_STAMP_MAX];
    CatFamily *families;
    int n_families;
} Catalog;

/* Parses and validates a NUL-terminated manifest. Returns 0 and fills *out (free it with
 * catalog_free), or -1 with a plain-language reason naming the offending field in err; *out is
 * then empty. */
int catalog_parse(const char *text, Catalog *out, char *err, size_t errn);
void catalog_free(Catalog *c);

/* "2026-12-25T00:00:00Z" as seconds since the epoch, or -1 when it is not that exact shape. */
long long catalog_stamp_epoch(const char *stamp);

/* The model with this id (ids are unique across families), or NULL. *fam gets its family. */
const CatModel *catalog_find_model(const Catalog *c, const char *id, const CatFamily **fam);
const CatFamily *catalog_find_family(const Catalog *c, const char *id);
/* The variant with this quant (case-insensitive), or NULL. */
const CatVariant *catalog_find_variant(const CatModel *m, const char *quant);

const char *catalog_support_name(CatSupport s); /* "tested" | "expected" | "unknown" */

#endif /* TN_CATALOG_CATALOG_H */
