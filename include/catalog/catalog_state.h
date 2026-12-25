#ifndef TN_CATALOG_CATALOG_STATE_H
#define TN_CATALOG_CATALOG_STATE_H

/*
 * catalog/catalog_state — the small files next to the cached catalogue (2026-12-25, phase 4), all
 * in the user cache directory: catalog.json (the manifest), catalog.json.sig (its signature) and
 * catalog.state, a text file of `key=value` lines:
 *   etag=<validator of the cached catalog.json>      sent back as If-None-Match
 *   fetched_at=<epoch>                               when the cached copy was downloaded
 *   next_due=<epoch>                                 the lazy refresh does not run before this
 *   seen_version=<n>                                 the highest catalog_version ever accepted;
 *                                                    it only goes up and survives a cache wipe
 * A missing or damaged state file reads as all zero. Writes go to a temporary file in the same
 * directory and are renamed over the target, so a reader sees the old or the new file, never half.
 */

#include <stddef.h>

typedef struct {
    char etag[128];
    long long fetched_at;
    long long next_due;
    int seen_version;
} CatState;

#define CAT_STATE_FILE "catalog.state"
#define CAT_CACHE_FILE "catalog.json"
#define CAT_SIG_FILE "catalog.json.sig"

/* dir/name into out; -1 when it does not fit. */
int catalog_path_join(char *out, size_t n, const char *dir, const char *name);

/* Reads dir/catalog.state; s is all zero when there is none or it is unusable. */
void catalog_state_load(const char *dir, CatState *s);
int catalog_state_save(const char *dir, const CatState *s);

/* 1 when an ETag value holds only characters a validator has (safe as a curl argument). */
int catalog_etag_ok(const char *etag);

/* Writes data to dir/name atomically (temporary file + rename), creating dir. 0 or -1. */
int catalog_write_atomic(const char *dir, const char *name, const void *data, size_t n);

/* The whole file (at most max bytes) as a malloc'd NUL-terminated buffer, length in *len; NULL
 * when it is missing, empty or larger than max. */
char *catalog_read_file(const char *path, size_t max, size_t *len);

#endif /* TN_CATALOG_CATALOG_STATE_H */
