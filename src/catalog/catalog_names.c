/*
 * catalog/catalog_names.c — see catalog/catalog_names.h.
 */
#include "catalog/catalog_names.h"

#include <ctype.h>
#include <string.h>

#include "platform/tn_strings.h"

static int contains_ci(const char *s, const char *needle) {
    size_t n = strlen(needle);
    for (; *s; s++)
        if (strncasecmp(s, needle, n) == 0) return 1;
    return 0;
}

/* 1 when every character of s[0..n) is a letter, a digit, one of `._-` or `extra`. */
static int chars_ok(const char *s, size_t n, const char *extra) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c) && !strchr("._-", c) && !(extra[0] && strchr(extra, c))) return 0;
    }
    return 1;
}

static int seg_ok(const char *s, size_t n) {
    return n > 0 && n <= CAT_SEG_MAX && s[0] != '.' && chars_ok(s, n, "");
}

int catalog_name_repo_ok(const char *s) {
    const char *slash = s ? strchr(s, '/') : NULL;
    if (!slash || strchr(slash + 1, '/')) return 0;
    return seg_ok(s, (size_t)(slash - s)) && seg_ok(slash + 1, strlen(slash + 1));
}

int catalog_name_quant_ok(const char *s) {
    size_t n = s ? strlen(s) : 0;
    return n > 0 && n <= CAT_QUANT_MAX && chars_ok(s, n, "");
}

int catalog_name_file_ok(const char *s) {
    size_t n = s ? strlen(s) : 0;
    if (n == 0 || s[0] == '.' || n > CAT_FILE_MAX) return 0;
    if (n <= 5 || strcasecmp(s + n - 5, ".gguf") != 0 || !chars_ok(s, n, "+")) return 0;
    if (contains_ci(s, "mmproj")) return 0;
    return !contains_ci(s, "-of-0") && !contains_ci(s, "-of-1");
}

static int is_sep(char c) {
    return c == '-' || c == '.';
}

/* 1 when name[i .. i+q) is a whole separated part of the name. */
static int part_at(const char *name, size_t n, size_t i, size_t q) {
    int left  = i == 0 || is_sep(name[i - 1]);
    int right = i + q == n || is_sep(name[i + q]);
    return left && right;
}

int catalog_name_has_quant(const char *name, const char *quant) {
    size_t q = quant ? strlen(quant) : 0, n = name ? strlen(name) : 0;
    if (q == 0 || n < q) return 0;
    for (size_t i = 0; i + q <= n; i++)
        if (part_at(name, n, i, q) && strncasecmp(name + i, quant, q) == 0) return 1;
    return 0;
}
