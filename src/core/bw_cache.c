/*
 * core/bw_cache.c — per-host DRAM bandwidth cache (see core/bw_cache.h).
 */
#include "core/bw_cache.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/fs_util.h"
#include "core/platform.h"
#include "core/sys_probe.h"
#include "platform/tn_fs.h"
#if TN_POSIX
#endif

#define BW_CACHE_TAG "pz-membw 1"

/* Tabs and newlines would break the one-line format. */
static int is_line_break(char c) {
    return c == '\t' || c == '\n' || c == '\r';
}

/* Copies the CPU model (NULL reads as empty) with line-format breakers turned into spaces. */
static void clean_model(char *out, size_t cap, const char *cpu_model) {
    size_t i = 0;
    for (const char *p = cpu_model ? cpu_model : ""; *p && i + 1 < cap; p++)
        out[i++] = is_line_break(*p) ? ' ' : *p;
    out[i] = '\0';
}

int tn_bw_cache_key(char *buf, size_t n, const char *cpu_model, int physical_cores,
                    int logical_cores, size_t l3_bytes, size_t total_ram_bytes) {
    if (!buf || n == 0) return -1;
    char model[128];
    clean_model(model, sizeof(model), cpu_model);
    int w = snprintf(buf, n, "%s|%dc|%dt|l3=%zu|ram=%zuMB", model[0] ? model : "unknown",
                     physical_cores, logical_cores, l3_bytes, total_ram_bytes >> 20);
    return (w < 0 || (size_t)w >= n) ? -1 : 0;
}

void tn_bw_cache_cpu_model(char *buf, size_t n) {
    tn_sys_cpu_model(NULL, buf, n);
}

int tn_bw_cache_path(char *buf, size_t n) {
    char dir[512];
    if (tn_sys_cache_dir(NULL, dir, sizeof(dir)) != 0) return -1;
    int w = snprintf(buf, n, "%s/membw", dir);
    return (w < 0 || (size_t)w >= n) ? -1 : 0;
}

/* A plausible bandwidth in GB/s: some text was parsed; the value is finite, above 0, below 1e5. */
static int rate_plausible(const char *text, const char *end, double g) {
    return end != text && isfinite(g) && g > 0.0 && g < 1e5;
}

/* A timestamp that is set, not in the future (a clock that went backwards counts as stale) and
 * no older than `max_age_s`. */
static int stamp_fresh(long long ts, long long now, long max_age_s) {
    return ts > 0 && ts <= now && now - ts <= max_age_s;
}

/* Parse "tag<TAB>key<TAB>gbps<TAB>timestamp" (modifies `line`); 1 and *gbps on a usable hit. */
static int parse_entry(char *line, const char *key, long long now, long max_age_s, double *gbps) {
    char *tag = strtok(line, "\t");
    char *k   = strtok(NULL, "\t");
    char *v   = strtok(NULL, "\t");
    char *t   = strtok(NULL, "\t");
    if (!tag || !k) return 0;
    if (!v || !t) return 0;
    if (strcmp(tag, BW_CACHE_TAG) != 0 || strcmp(k, key) != 0) return 0;
    char *end    = NULL;
    double g     = strtod(v, &end);
    long long ts = strtoll(t, NULL, 10);
    if (!rate_plausible(v, end, g) || !stamp_fresh(ts, now, max_age_s)) return 0;
    *gbps = g;
    return 1;
}

int tn_bw_cache_load(const char *path, const char *key, long long now, long max_age_s,
                     double *gbps) {
    if (!path || !key || !gbps) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[512];
    int hit = 0;
    if (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = '\0';
        hit                         = parse_entry(line, key, now, max_age_s, gbps);
    }
    fclose(f);
    return hit;
}

/* Writes the entry to `tmp` and renames it over `path`; a failure after the file was opened
 * removes `tmp` again. 0 on success. */
static int write_and_rename(const char *tmp, const char *path, const char *key, double gbps,
                            long long now) {
    FILE *f = fopen(tmp, "w");
    if (!f) return -1;
    int ok = fprintf(f, "%s\t%s\t%.3f\t%lld\n", BW_CACHE_TAG, key, gbps, now) > 0;
    ok     = (fclose(f) == 0) && ok;
    if (!ok || tn_fs_rename(tmp, path) != 0) {
        remove(tmp);
        return -1;
    }
    return 0;
}

int tn_bw_cache_save(const char *path, const char *key, double gbps, long long now) {
    if (!path || !key) return -1;
    if (!isfinite(gbps) || gbps <= 0.0) return -1;
    if (strchr(key, '\t') || strchr(key, '\n')) return -1;
#if TN_POSIX
    tn_mkdir_parents(path);
#endif
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    return write_and_rename(tmp, path, key, gbps, now);
}
