#ifndef TN_CATALOG_CATALOG_STORE_H
#define TN_CATALOG_CATALOG_STORE_H

/*
 * catalog/catalog_store — where the catalogue comes from (2026-12-25). Load order:
 *   1. $PZ_CATALOG, a file that replaces everything else (tests, offline mirrors); an unreadable
 *      or invalid file is an error, never a silent fallback.
 *   2. the user's cache, <cache dir>/catalog.json ($PZ_CACHE_DIR, else
 *      $XDG_CACHE_HOME/project-zero, else ~/.cache/project-zero), used only when it validates,
 *      is not expired and is not older (catalog_version) than the snapshot; otherwise ignored.
 *   3. the snapshot embedded in the binary (generated from catalog/catalog.json by
 *      tools/gen_catalog_snapshot.py): the floor, always accepted.
 * Nothing here touches the network.
 */

#include <stddef.h>

#include "catalog/catalog.h"

typedef enum { CAT_FROM_OVERRIDE, CAT_FROM_CACHE, CAT_FROM_SNAPSHOT } CatSource;

typedef struct {
    const char *override_path; /* NULL or "" = none */
    const char *cache_dir;     /* NULL or "" = no cache */
    long long now;             /* seconds since the epoch; <= 0 skips the expiry check */
    /* Phase 4: a cache file came from the network, so it is trusted only with a valid
     * detached signature (catalog.json.sig) under one of `keys` (NULL = the embedded keys). Zero
     * (the default) skips the check: unit tests and callers that wrote the file themselves. */
    int verify_cache;
    const unsigned char (*keys)[32];
    int nkeys;
} CatStoreEnv;

/* The generated snapshot, in NULL-terminated parts (src/catalog/catalog_snapshot_generated.c);
 * joined, they are catalog/catalog.json minified. */
extern const char *const catalog_snapshot_parts[];

/* Loads per the order above. Returns 0 (with the source and, when a candidate was ignored, a
 * one-line reason in note), or -1 with the reason in note. */
int catalog_load_ex(const CatStoreEnv *env, Catalog *out, CatSource *src, char *note, size_t n);

/* catalog_load_ex with the environment ($PZ_CATALOG, the cache dir, the clock). */
int catalog_load(Catalog *out, CatSource *src, char *note, size_t n);

/* Why a parsed cached catalogue may not replace `floor` (the snapshot): "older than the built-in
 * list" (catalog_version went down) or "expired" (now > 0 and past expires_at); NULL if it may. */
const char *catalog_cache_refusal(const Catalog *cache, const Catalog *floor, long long now);

/* catalog_version of the embedded snapshot (0 when it cannot be parsed). */
int catalog_snapshot_version(void);

const char *catalog_source_name(CatSource s); /* "override" | "cache" | "built-in" */

#endif /* TN_CATALOG_CATALOG_STORE_H */
