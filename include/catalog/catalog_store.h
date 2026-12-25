#ifndef TN_CATALOG_CATALOG_STORE_H
#define TN_CATALOG_CATALOG_STORE_H

/*
 * catalog/catalog_store — where the catalogue comes from (2026-12-25). Load order:
 *   1. $PZ_CATALOG, a file that replaces the built-in list (tests, offline mirrors); an unreadable
 *      or invalid file is an error, never a silent fallback.
 *   2. the list embedded in the binary (generated from catalog/catalog.json by
 *      tools/gen_catalog_snapshot.py). New models arrive with a new release of pz.
 * Nothing here touches the network.
 */

#include <stddef.h>

#include "catalog/catalog.h"

typedef enum { CAT_FROM_OVERRIDE, CAT_FROM_SNAPSHOT } CatSource;

typedef struct {
    const char *override_path; /* NULL or "" = none */
} CatStoreEnv;

/* The generated snapshot, in NULL-terminated parts (src/catalog/catalog_snapshot_generated.c);
 * joined, they are catalog/catalog.json minified. */
extern const char *const catalog_snapshot_parts[];

/* Loads per the order above. Returns 0 (with the source), or -1 with the reason in note. */
int catalog_load_ex(const CatStoreEnv *env, Catalog *out, CatSource *src, char *note, size_t n);

/* catalog_load_ex with the environment ($PZ_CATALOG). */
int catalog_load(Catalog *out, CatSource *src, char *note, size_t n);

/* catalog_version of the embedded snapshot (0 when it cannot be parsed). */
int catalog_snapshot_version(void);

const char *catalog_source_name(CatSource s); /* "override" | "built-in" */

#endif /* TN_CATALOG_CATALOG_STORE_H */
