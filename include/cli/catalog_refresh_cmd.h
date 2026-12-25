#ifndef TN_CLI_CATALOG_REFRESH_CMD_H
#define TN_CLI_CATALOG_REFRESH_CMD_H

/*
 * cli/catalog_refresh_cmd — the command-line side of the catalogue refresh (2026-12-25, phase 4):
 * where the three settings come from and how a refresh is started. `pz catalog` runs before
 * the engine's flag parser and reads the settings itself (config file, PZ_* environment, its own
 * flags); the REPL and the server already hold them merged in CliUpdate. The refresh itself, its
 * switches and its trust checks are catalog/catalog_fetch.h; nothing here runs at startup.
 */

#include <stddef.h>
#include <stdio.h>

#include "catalog/catalog_fetch.h"
#include "cli/args.h"

typedef struct {
    int refresh_off;    /* --no-catalog-refresh / no-catalog-refresh = true */
    int interval_hours; /* 0 = the default */
    const char *url;    /* NULL = the default address */
} PzCatalogSettings;

/* Settings from the parsed engine flags (they already include the config file and PZ_* env). */
void pz_catalog_settings_from_args(PzCatalogSettings *s, const CliUpdate *u);

/* Settings from the config file and PZ_* environment (as `pz` merges them) for the `pz catalog`
 * subcommand; the url is copied into urlbuf. */
void pz_catalog_settings_from_config(PzCatalogSettings *s, char *urlbuf, size_t urln);

/* Fills o for a refresh: cache folder (copied into dir), clock, version and the settings. Returns
 * 0, or -1 when there is no cache folder. */
int pz_catalog_refresh_opts(CatRefreshOpts *o, const PzCatalogSettings *s, int explicit_request,
                            char *dir, size_t dirn);

/* A lazy refresh on a detached thread, for the long-lived callers (REPL /catalog, the server's
 * catalogue route). Never blocks, never prints. */
void pz_catalog_refresh_background(const PzCatalogSettings *s);

/* `pz catalog --refresh`: refreshes now, prints the outcome, returns the exit code (0 up to date
 * or updated, 1 refused or failed). */
int pz_catalog_refresh_now(const PzCatalogSettings *s, FILE *out);

/* A lazy refresh the short-lived `pz catalog` waits for before it exits (NULL when none ran). */
CatRefreshJob *pz_catalog_refresh_lazy_job(const PzCatalogSettings *s);

#endif /* TN_CLI_CATALOG_REFRESH_CMD_H */
