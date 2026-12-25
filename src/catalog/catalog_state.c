/*
 * catalog/catalog_state.c — see catalog/catalog_state.h.
 */
#include "catalog/catalog_state.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/fs_util.h"
#include "platform/tn_fs.h"

#define STATE_MAX 1024

int catalog_path_join(char *out, size_t n, const char *dir, const char *name) {
    int w = snprintf(out, n, "%s/%s", dir, name);
    return w < 0 || (size_t)w >= n ? -1 : 0;
}

char *catalog_read_file(const char *path, size_t max, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *buf = (char *)malloc(max + 2);
    size_t n  = buf ? fread(buf, 1, max + 1, f) : 0;
    fclose(f);
    if (!buf || n == 0 || n > max) {
        free(buf);
        return NULL;
    }
    buf[n] = '\0';
    if (len) *len = n;
    return buf;
}

int catalog_etag_ok(const char *etag) {
    static const char ok[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                             "\"/_.-:+=~";
    size_t n               = etag ? strlen(etag) : 0;
    return n > 0 && n < sizeof(((CatState *)0)->etag) && strspn(etag, ok) == n;
}

static long long parse_ll(const char *v, long long lo, long long hi, long long dflt) {
    char *end;
    errno       = 0;
    long long x = strtoll(v, &end, 10);
    return (errno || end == v || *end || x < lo || x > hi) ? dflt : x;
}

static void apply_line(CatState *s, const char *key, const char *val) {
    if (strcmp(key, "etag") == 0) {
        if (catalog_etag_ok(val)) snprintf(s->etag, sizeof(s->etag), "%s", val);
        return;
    }
    if (strcmp(key, "fetched_at") == 0) {
        s->fetched_at = parse_ll(val, 0, 1LL << 40, 0);
        return;
    }
    if (strcmp(key, "next_due") == 0) {
        s->next_due = parse_ll(val, 0, 1LL << 40, 0);
        return;
    }
    if (strcmp(key, "seen_version") == 0) s->seen_version = (int)parse_ll(val, 0, 1 << 30, 0);
}

void catalog_state_load(const char *dir, CatState *s) {
    char path[1100];
    memset(s, 0, sizeof(*s));
    if (catalog_path_join(path, sizeof(path), dir, CAT_STATE_FILE) != 0) return;
    char *text = catalog_read_file(path, STATE_MAX, NULL);
    if (!text) return;
    for (char *line = strtok(text, "\n"); line; line = strtok(NULL, "\n")) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        apply_line(s, line, eq + 1);
    }
    free(text);
}

int catalog_state_save(const char *dir, const CatState *s) {
    char buf[STATE_MAX];
    int n = snprintf(buf, sizeof(buf), "etag=%s\nfetched_at=%lld\nnext_due=%lld\nseen_version=%d\n",
                     s->etag, s->fetched_at, s->next_due, s->seen_version);
    if (n < 0 || (size_t)n >= sizeof(buf)) return -1;
    return catalog_write_atomic(dir, CAT_STATE_FILE, buf, (size_t)n);
}

int catalog_write_atomic(const char *dir, const char *name, const void *data, size_t n) {
    char path[1100], tmp[1200];
    if (catalog_path_join(path, sizeof(path), dir, name) != 0) return -1;
    if (snprintf(tmp, sizeof(tmp), "%s.tmp.%lu", path, tn_getpid()) >= (int)sizeof(tmp)) return -1;
    tn_mkdir_parents(path);
    tn_fs_unlink(tmp);
    FILE *f = tn_fs_fopen_new(tmp, "wb");
    if (!f) return -1;
    int ok = fwrite(data, 1, n, f) == n && fflush(f) == 0;
    ok     = ok && tn_fs_sync(f) == 0;
    ok     = (fclose(f) == 0) && ok;
    if (ok && tn_fs_rename(tmp, path) == 0) {
        tn_fs_sync_dir(dir);
        return 0;
    }
    tn_fs_unlink(tmp);
    return -1;
}
