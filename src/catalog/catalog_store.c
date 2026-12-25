/*
 * catalog/catalog_store.c — see catalog/catalog_store.h.
 */
#include "catalog/catalog_store.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "core/sys_probe.h"

#define CACHE_FILE "catalog.json"

/* The snapshot parts joined into one string (free it), or NULL on out of memory. */
static char *snapshot_text(void) {
    size_t total = 1;
    for (int i = 0; catalog_snapshot_parts[i]; i++) total += strlen(catalog_snapshot_parts[i]);
    char *buf = (char *)malloc(total);
    if (!buf) return NULL;
    buf[0] = '\0';
    for (int i = 0; catalog_snapshot_parts[i]; i++) strcat(buf, catalog_snapshot_parts[i]);
    return buf;
}

static int load_snapshot(Catalog *out, char *why, size_t whyn) {
    char *text = snapshot_text();
    if (!text) {
        snprintf(why, whyn, "out of memory");
        return -1;
    }
    int rc = catalog_parse(text, out, why, whyn);
    free(text);
    return rc;
}

/* The whole file as a NUL-terminated string (no NUL inside, at most CAT_MAX_BYTES), or NULL. */
static char *read_text(const char *path, char *why, size_t whyn) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(why, whyn, "cannot open the file");
        return NULL;
    }
    char *buf = (char *)malloc(CAT_MAX_BYTES + 2);
    size_t n  = buf ? fread(buf, 1, CAT_MAX_BYTES + 1, f) : 0;
    fclose(f);
    if (!buf || n == 0 || n > CAT_MAX_BYTES) {
        free(buf);
        snprintf(why, whyn, "the file is empty or larger than 4 MiB");
        return NULL;
    }
    buf[n] = '\0';
    if (strlen(buf) != n) {
        free(buf);
        snprintf(why, whyn, "the file holds a NUL byte");
        return NULL;
    }
    return buf;
}

static int parse_file(const char *path, Catalog *out, char *why, size_t whyn) {
    char *text = read_text(path, why, whyn);
    if (!text) return -1;
    int rc = catalog_parse(text, out, why, whyn);
    free(text);
    return rc;
}

/* Why a parsed cache file may not be used, or NULL when it may. */
const char *catalog_cache_refusal(const Catalog *cache, const Catalog *floor, long long now) {
    if (cache->version < floor->version) return "older than the built-in list";
    long long expires = catalog_stamp_epoch(cache->expires_at);
    if (now > 0 && expires >= 0 && expires <= now) return "expired";
    return NULL;
}

static int try_cache(const CatStoreEnv *env, const Catalog *floor, Catalog *out, char *note,
                     size_t n) {
    char path[1100], why[200];
    if (!env->cache_dir || !env->cache_dir[0]) return -1;
    if (snprintf(path, sizeof(path), "%s/%s", env->cache_dir, CACHE_FILE) >= (int)sizeof(path))
        return -1;
    FILE *probe = fopen(path, "rb");
    if (!probe) return -1; /* no cache is the normal case: say nothing */
    fclose(probe);
    if (parse_file(path, out, why, sizeof(why)) != 0) {
        snprintf(note, n, "ignored the cached list (%s)", why);
        return -1;
    }
    const char *refusal = catalog_cache_refusal(out, floor, env->now);
    if (!refusal) return 0;
    snprintf(note, n, "ignored the cached list (%s)", refusal);
    catalog_free(out);
    return -1;
}

static int load_override(const char *path, Catalog *out, char *note, size_t n) {
    char why[200];
    if (parse_file(path, out, why, sizeof(why)) == 0) return 0;
    snprintf(note, n, "$PZ_CATALOG (%s): %s", path, why);
    return -1;
}

int catalog_load_ex(const CatStoreEnv *env, Catalog *out, CatSource *src, char *note, size_t n) {
    Catalog floor;
    char why[200];
    if (n > 0) note[0] = '\0';
    memset(out, 0, sizeof(*out));
    if (env->override_path && env->override_path[0]) {
        *src = CAT_FROM_OVERRIDE;
        return load_override(env->override_path, out, note, n);
    }
    if (load_snapshot(&floor, why, sizeof(why)) != 0) {
        snprintf(note, n, "the built-in model list is invalid: %s", why);
        return -1;
    }
    if (try_cache(env, &floor, out, note, n) == 0) {
        *src = CAT_FROM_CACHE;
        catalog_free(&floor);
        return 0;
    }
    *src = CAT_FROM_SNAPSHOT;
    *out = floor;
    return 0;
}

int catalog_load(Catalog *out, CatSource *src, char *note, size_t n) {
    char cache[900];
    const char *ov = getenv("PZ_CATALOG");
    CatStoreEnv env;
    memset(&env, 0, sizeof(env));
    env.override_path = ov;
    env.cache_dir     = tn_sys_cache_dir(NULL, cache, sizeof(cache)) == 0 ? cache : NULL;
    env.now           = (long long)time(NULL);
    return catalog_load_ex(&env, out, src, note, n);
}

const char *catalog_source_name(CatSource s) {
    if (s == CAT_FROM_OVERRIDE) return "override";
    return s == CAT_FROM_CACHE ? "cache" : "built-in";
}
