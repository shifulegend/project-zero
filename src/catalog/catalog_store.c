/*
 * catalog/catalog_store.c — see catalog/catalog_store.h.
 */
#include "catalog/catalog_store.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>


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

static int load_override(const char *path, Catalog *out, char *note, size_t n) {
    char why[200];
    if (parse_file(path, out, why, sizeof(why)) == 0) return 0;
    snprintf(note, n, "$PZ_CATALOG (%s): %s", path, why);
    return -1;
}

int catalog_load_ex(const CatStoreEnv *env, Catalog *out, CatSource *src, char *note, size_t n) {
    char why[200];
    if (n > 0) note[0] = '\0';
    memset(out, 0, sizeof(*out));
    if (env->override_path && env->override_path[0]) {
        *src = CAT_FROM_OVERRIDE;
        return load_override(env->override_path, out, note, n);
    }
    *src = CAT_FROM_SNAPSHOT;
    if (load_snapshot(out, why, sizeof(why)) == 0) return 0;
    snprintf(note, n, "the built-in model list is invalid: %s", why);
    return -1;
}

int catalog_snapshot_version(void) {
    Catalog c;
    char why[200];
    if (load_snapshot(&c, why, sizeof(why)) != 0) return 0;
    int v = c.version;
    catalog_free(&c);
    return v;
}

int catalog_load(Catalog *out, CatSource *src, char *note, size_t n) {
    CatStoreEnv env;
    memset(&env, 0, sizeof(env));
    env.override_path = getenv("PZ_CATALOG");
    return catalog_load_ex(&env, out, src, note, n);
}

const char *catalog_source_name(CatSource s) {
    return s == CAT_FROM_OVERRIDE ? "override" : "built-in";
}
