/*
 * cli/catalog_refresh_cmd.c — see cli/catalog_refresh_cmd.h.
 */
#include "cli/catalog_refresh_cmd.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cli/session.h"
#include "config/pz_config.h"
#include "core/log.h"
#include "core/sys_probe.h"

void pz_catalog_settings_from_args(PzCatalogSettings *s, const CliUpdate *u) {
    memset(s, 0, sizeof(*s));
    s->refresh_off    = u->no_catalog_refresh;
    s->interval_hours = u->catalog_interval_h > 0 ? u->catalog_interval_h : 0;
    s->url            = u->catalog_url;
}

static const char *config_value(const PzConfig *c, const char *key) {
    const PzCfgEntry *e = pz_config_get(c, key);
    return e && e->set && e->n > 0 ? e->v[0] : NULL;
}

/* The settings of a loaded configuration; a value that does not validate is ignored. */
static void settings_from(PzCatalogSettings *s, const PzConfig *c, char *urlbuf, size_t urln) {
    const char *off   = config_value(c, "no-catalog-refresh");
    const char *iv    = config_value(c, "catalog-interval");
    const char *url   = config_value(c, "catalog-url");
    s->refresh_off    = off && strcmp(off, "true") == 0;
    s->interval_hours = iv ? atoi(iv) : 0;
    if (s->interval_hours < 0 || s->interval_hours > CAT_MAX_INTERVAL_H) s->interval_hours = 0;
    if (url && catalog_url_valid(url) && strlen(url) < urln) {
        snprintf(urlbuf, urln, "%s", url);
        s->url = urlbuf;
    }
}

void pz_catalog_settings_from_config(PzCatalogSettings *s, char *urlbuf, size_t urln) {
    PzConfig c;
    char path[1100];
    memset(s, 0, sizeof(*s));
    if (urln > 0) urlbuf[0] = '\0';
    if (pz_config_init(&c) != 0) return;
    if (!tn_sys_env_flag(NULL, "PZ_NO_CONFIG")) {
        if (pz_config_path(path, sizeof(path)) == 0) pz_config_load(&c, path, NULL);
        pz_config_apply_env(&c, NULL);
    }
    settings_from(s, &c, urlbuf, urln);
    pz_config_free(&c);
}

int pz_catalog_refresh_opts(CatRefreshOpts *o, const PzCatalogSettings *s, int explicit_request,
                            char *dir, size_t dirn) {
    memset(o, 0, sizeof(*o));
    if (tn_sys_cache_dir(NULL, dir, dirn) != 0) return -1;
    o->cache_dir        = dir;
    o->url              = s->url;
    o->version          = PZ_VERSION_STR;
    o->interval_hours   = s->interval_hours;
    o->lazy_off         = s->refresh_off;
    o->explicit_request = explicit_request;
    o->now              = (long long)time(NULL);
    return 0;
}

void pz_catalog_refresh_background(const PzCatalogSettings *s) {
    CatRefreshOpts o;
    char dir[900];
    if (s->refresh_off || pz_catalog_refresh_opts(&o, s, 0, dir, sizeof(dir)) != 0) return;
    catalog_refresh_background(&o);
}

CatRefreshJob *pz_catalog_refresh_lazy_job(const PzCatalogSettings *s) {
    CatRefreshOpts o;
    char dir[900];
    if (s->refresh_off || pz_catalog_refresh_opts(&o, s, 0, dir, sizeof(dir)) != 0) return NULL;
    return catalog_refresh_start(&o);
}

int pz_catalog_refresh_now(const PzCatalogSettings *s, FILE *out) {
    CatRefreshOpts o;
    CatRefreshResult r;
    char dir[900];
    if (pz_catalog_refresh_opts(&o, s, 1, dir, sizeof(dir)) != 0) {
        TN_LOG_ERR("catalog", "Cannot refresh the model list: there is no cache folder.\n");
        return 1;
    }
    if (catalog_refresh(&o, &r) == CAT_REFRESH_FAILED) {
        TN_LOG_ERR("catalog", "The model list was not refreshed: %s.\n", r.msg);
        return 1;
    }
    fprintf(out, "Model list: %s.\n", r.msg);
    return 0;
}
