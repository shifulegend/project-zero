#include "threading/cache_probe.h"

#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/clamp.h"
#include "core/platform.h"

#if TN_ARCH_X86
#include <cpuid.h>
#endif

/* Multiplier for the unit letter after a size: 1 for none, K/M/G (either case) for 2^10/20/30,
 * 0 for anything else. */
static long long unit_multiplier(char u) {
    switch (u) {
        case '\0':
            return 1;
        case 'K':
        case 'k':
            return 1024LL;
        case 'M':
        case 'm':
            return 1024LL * 1024LL;
        case 'G':
        case 'g':
            return 1024LL * 1024LL * 1024LL;
        default:
            return 0;
    }
}

long long tn_cache_parse_size(const char *s) {
    if (!s) return -1;
    while (isspace((unsigned char)*s)) s++;
    if (!isdigit((unsigned char)*s)) return -1;
    char *end   = NULL;
    long long v = strtoll(s, &end, 10);
    if (v < 0) return -1;
    while (isspace((unsigned char)*end)) end++;
    long long mult = unit_multiplier(*end);
    if (mult == 0) return -1;
    if (v > LLONG_MAX / mult) return -1; /* a size that does not fit */
    return v * mult;
}

static int read_line(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int ok = fgets(buf, (int)cap, f) != NULL;
    fclose(f);
    if (ok) buf[strcspn(buf, "\r\n")] = '\0';
    return ok;
}

/* Record a data or unified cache of `level` (1, 2 or 3) and `bytes` into `ci`. */
static void set_level(CacheInfo *ci, int level, long long bytes) {
    if (level == 1)
        ci->l1d_bytes = (int)bytes;
    else if (level == 2)
        ci->l2_bytes = (int)bytes;
    else if (level == 3)
        ci->l3_bytes = bytes;
}

/* Result of reading one sysfs index directory. */
enum { INDEX_END = -1, INDEX_SKIP = 0, INDEX_USED = 1 };

/* Read <dir>/index<idx>/<name> into buf; 0 when the file is missing or empty. */
static int read_index_file(const char *dir, int idx, const char *name, char *buf, size_t cap) {
    char path[160];
    snprintf(path, sizeof(path), "%s/index%d/%s", dir, idx, name);
    return read_line(path, buf, cap);
}

/* One cache index: INDEX_END when it has no level (no more caches), INDEX_SKIP when it is
 * incomplete, unparsable or an instruction cache, INDEX_USED when it was recorded. */
static int read_index(CacheInfo *ci, const char *dir, int idx) {
    char level[16], type[32], size[32], line[16];
    if (!read_index_file(dir, idx, "level", level, sizeof(level))) return INDEX_END;
    if (!read_index_file(dir, idx, "type", type, sizeof(type))) return INDEX_SKIP;
    if (!read_index_file(dir, idx, "size", size, sizeof(size))) return INDEX_SKIP;
    long long bytes = tn_cache_parse_size(size);
    if (bytes <= 0 || strcmp(type, "Instruction") == 0) return INDEX_SKIP;
    set_level(ci, atoi(level), bytes);
    if (read_index_file(dir, idx, "coherency_line_size", line, sizeof(line)) && atoi(line) > 0)
        ci->line_bytes = atoi(line);
    return INDEX_USED;
}

int tn_cache_probe_sysfs(CacheInfo *ci, const char *dir) {
    int found = 0;
    for (int idx = 0; idx < 8; idx++) {
        int r = read_index(ci, dir, idx);
        if (r == INDEX_END) break;
        if (r == INDEX_USED) found = 1;
    }
    return found && ci->l1d_bytes > 0;
}

int tn_cache_apply_leaf4(CacheInfo *ci, unsigned eax, unsigned ebx, unsigned ecx) {
    unsigned type = eax & 0x1f; /* 0 = no more caches, 2 = instruction */
    if (type == 0) return -1;
    if (type == 2) return 0;
    unsigned level = (eax >> 5) & 0x7;
    long long ways = ((ebx >> 22) & 0x3ff) + 1, parts = ((ebx >> 12) & 0x3ff) + 1;
    long long line = (ebx & 0xfff) + 1, sets = (long long)ecx + 1;
    long long per_set = ways * parts * line; /* at most 2^32 */
    /* ways * parts * line * sets can reach 2^64 on a nonsense leaf: saturate, never overflow */
    set_level(ci, (int)level, sets > LLONG_MAX / per_set ? LLONG_MAX : per_set * sets);
    ci->line_bytes = (int)line;
    return 1;
}

static int probe_cpuid(CacheInfo *ci) {
#if TN_ARCH_X86
    unsigned eax, ebx, ecx, edx;
    int found = 0;
    for (unsigned sub = 0; sub < 8; sub++) {
        if (!__get_cpuid_count(4, sub, &eax, &ebx, &ecx, &edx)) break;
        int r = tn_cache_apply_leaf4(ci, eax, ebx, ecx);
        if (r < 0) break;
        if (r > 0) found = 1;
    }
    return found && ci->l1d_bytes > 0;
#else
    (void)ci;
    return 0;
#endif
}

static CacheInfo g_cache;
static int g_cache_ready;

const CacheInfo *tn_cache_info(void) {
    if (g_cache_ready) return &g_cache;
    CacheInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.line_bytes = CACHE_PROBE_FALLBACK_LINE;
    if (tn_cache_probe_sysfs(&ci, CACHE_PROBE_SYSFS_DIR))
        ci.source = 1;
    else {
        memset(&ci, 0, sizeof(ci));
        ci.line_bytes = CACHE_PROBE_FALLBACK_LINE;
        if (probe_cpuid(&ci)) ci.source = 2;
    }
    if (ci.l1d_bytes <= 0) ci.l1d_bytes = CACHE_PROBE_FALLBACK_L1D;
    if (ci.l2_bytes <= 0) ci.l2_bytes = CACHE_PROBE_FALLBACK_L2;
    g_cache       = ci;
    g_cache_ready = 1;
    return &g_cache;
}

int tn_cache_rows_fitting_l1(int row_bytes, double fraction) {
    if (row_bytes <= 0) return 1;
    if (fraction <= 0.0) fraction = 0.5;
    long long rows = (long long)((double)tn_cache_info()->l1d_bytes * fraction) / row_bytes;
    if (rows < 1) return 1;
    if (rows > (1 << 20)) return 1 << 20;
    return (int)rows;
}

const char *tn_cache_source_name(int source) {
    return source == 1 ? "sysfs" : source == 2 ? "cpuid" : "fallback";
}
