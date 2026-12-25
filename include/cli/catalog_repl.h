#ifndef TN_CLI_CATALOG_REPL_H
#define TN_CLI_CATALOG_REPL_H

/*
 * cli/catalog_repl — the REPL's /models, /catalog and /pull (2026-12-25). The chat model is
 * already loaded, so /pull only downloads; it cannot swap the running model and says so.
 */

#include "catalog/catalog.h"

#define CAT_LISTING_MAX 64

/* The numbered result of the last /catalog, so `/pull 3` means what the screen showed. */
typedef struct {
    char ids[CAT_LISTING_MAX][CAT_ID_MAX + 1];
    int n;
} CatListing;

/* /models: the downloaded models, then the families in the catalogue. */
void catalog_repl_models(void);
/* /catalog [number|id|family|words] [--all]: a family or words list numbered models (and remember
 * the numbering in `l`); a number from that listing or an id shows the model's card. */
void catalog_repl_catalog(CatListing *l, const char *arg);
/* /pull <number|id>: downloads in the foreground, then prints how to run it. */
void catalog_repl_pull(const CatListing *l, const char *arg);

#endif /* TN_CLI_CATALOG_REPL_H */
