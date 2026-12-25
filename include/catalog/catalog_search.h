#ifndef TN_CATALOG_CATALOG_SEARCH_H
#define TN_CATALOG_CATALOG_SEARCH_H

/*
 * catalog/catalog_search — what `pz catalog <TERM>`, the REPL's /catalog and the web search box
 * match (issue #150). One rule everywhere: every word of the query (separated by spaces) must
 * appear, ignoring case, in one of the model's fields: its id, name, repository or tags, its
 * family's id, name, vendor, blurb or architecture, or one of its file quants. Pure functions.
 */

#include "catalog/catalog.h"

#define CAT_QUERY_MAX 128 /* longest query that is matched; a longer one matches nothing */

/* 1 when model m of family f matches every word of query (an empty query matches all). */
int catalog_model_matches(const CatFamily *f, const CatModel *m, const char *query);

/* How many models of c match query. */
int catalog_count_matches(const Catalog *c, const char *query);

/* Up to `max` model ids that look like `word` (same first three letters, or containing it), for
 * a "Did you mean" line; returns how many were written into out (each CAT_ID_MAX + 1). */
int catalog_suggest(const Catalog *c, const char *word, char out[][CAT_ID_MAX + 1], int max);

#endif /* TN_CATALOG_CATALOG_SEARCH_H */
