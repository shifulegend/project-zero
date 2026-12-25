/*
 * cli/model_ref.c — see cli/model_ref.h.
 */
#include "cli/model_ref.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json/json_dom.h"
#include "platform/tn_fs.h"
#include "platform/tn_strings.h"

#define PZ_PICK_MAX 64
#define DEFAULT_QUANT "Q4_K_M"

int pz_cat3(char *buf, size_t n, const char *a, const char *b, const char *c) {
    size_t la = strlen(a), lb = strlen(b), lc = strlen(c);
    if (n == 0) return -1;
    if (la + lb + lc >= n) {
        buf[0] = '\0';
        return -1;
    }
    memcpy(buf, a, la);
    memcpy(buf + la, b, lb);
    memcpy(buf + la + lb, c, lc + 1);
    return 0;
}

static int contains_ci(const char *s, const char *needle) {
    size_t n = strlen(needle);
    for (; *s; s++)
        if (strncasecmp(s, needle, n) == 0) return 1;
    return 0;
}

/* 1 when every character of s[0..n) is a letter, a digit or one of `extra` (or `._-`). */
static int chars_ok(const char *s, size_t n, const char *extra) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c) && !strchr("._-", c) && !(extra[0] && strchr(extra, c))) return 0;
    }
    return 1;
}

static int seg_ok(const char *s, size_t n) {
    return n > 0 && n <= PZ_REF_SEG_MAX && s[0] != '.' && chars_ok(s, n, "");
}

static int quant_ok(const char *s, size_t n) {
    return n > 0 && n <= PZ_QUANT_MAX && chars_ok(s, n, "");
}

/* Splits "owner/repo[:quant]" at its separators; 0 when there is not exactly one '/' before the
 * optional ':'. */
static int split_ref(const char *text, const char **slash, const char **colon, const char **end) {
    *colon = strchr(text, ':');
    *end   = *colon ? *colon : text + strlen(text);
    *slash = memchr(text, '/', (size_t)(*end - text));
    return *slash && !memchr(*slash + 1, '/', (size_t)(*end - *slash - 1));
}

int pz_model_ref_parse(const char *text, PzModelRef *out) {
    const char *slash, *colon, *end;
    if (!text || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (!split_ref(text, &slash, &colon, &end)) return -1;
    if (!seg_ok(text, (size_t)(slash - text)) || !seg_ok(slash + 1, (size_t)(end - slash - 1)))
        return -1;
    if (colon && !quant_ok(colon + 1, strlen(colon + 1))) return -1;
    memcpy(out->owner, text, (size_t)(slash - text));
    memcpy(out->repo, slash + 1, (size_t)(end - slash - 1));
    if (colon) memcpy(out->quant, colon + 1, strlen(colon + 1));
    return 0;
}

static int has_suffix_ci(const char *s, const char *suf) {
    size_t n = strlen(s), m = strlen(suf);
    return n > m && strcasecmp(s + n - m, suf) == 0;
}

int pz_gguf_name_ok(const char *name) {
    if (!name || name[0] == '.' || strlen(name) > PZ_FILE_MAX) return 0;
    if (!has_suffix_ci(name, ".gguf") || !chars_ok(name, strlen(name), "+")) return 0;
    if (contains_ci(name, "mmproj")) return 0;
    return !contains_ci(name, "-of-0") && !contains_ci(name, "-of-1");
}

static int is_sep(char c) {
    return c == '-' || c == '.';
}

/* 1 when name[i .. i+q) is a whole separated part of the name. */
static int part_at(const char *name, size_t n, size_t i, size_t q) {
    int left  = (i == 0) || is_sep(name[i - 1]);
    int right = (i + q == n) || is_sep(name[i + q]);
    return left && right;
}

int pz_name_has_quant(const char *name, const char *quant) {
    size_t q = quant ? strlen(quant) : 0, n = name ? strlen(name) : 0;
    if (q == 0 || n < q) return 0;
    for (size_t i = 0; i + q <= n; i++)
        if (part_at(name, n, i, q) && strncasecmp(name + i, quant, q) == 0) return 1;
    return 0;
}

/* The only name that has `quant`: its index, PZ_SEL_NONE, or PZ_SEL_AMBIGUOUS. */
static int select_by_quant(const char *const *names, int n, const char *quant) {
    int found = PZ_SEL_NONE;
    for (int i = 0; i < n; i++) {
        if (!pz_name_has_quant(names[i], quant)) continue;
        if (found != PZ_SEL_NONE) return PZ_SEL_AMBIGUOUS;
        found = i;
    }
    return found;
}

int pz_select_file(const char *const *names, int n, const char *quant) {
    if (n <= 0) return PZ_SEL_NONE;
    if (quant && *quant) return select_by_quant(names, n, quant);
    if (n == 1) return 0;
    int r = select_by_quant(names, n, DEFAULT_QUANT);
    return r == PZ_SEL_NONE ? PZ_SEL_AMBIGUOUS : r;
}

static int oid_ok(const char *oid) {
    if (!oid || strlen(oid) != 64) return 0;
    for (int i = 0; i < 64; i++)
        if (!isxdigit((unsigned char)oid[i])) return 0;
    return 1;
}

static long long size_of(const JsonNode *size) {
    if (!size || size->type != JD_NUM || !size->text) return 0;
    char *end;
    long long bytes = strtoll(size->text, &end, 10);
    return (*end == '\0' && bytes > 0) ? bytes : 0;
}

static int is_gguf_file(const JsonNode *n, const char *path) {
    const char *type = jd_str(jd_get(n, "type"));
    return type && strcmp(type, "file") == 0 && path && pz_gguf_name_ok(path);
}

/* One entry of the Hub's tree listing as a candidate; 0 when it is not a usable .gguf file. */
static int candidate_from(const JsonNode *n, PzRepoFile *c) {
    const char *path = jd_str(jd_get(n, "path"));
    const char *oid  = jd_str(jd_get(jd_get(n, "lfs"), "oid"));
    long long bytes  = size_of(jd_get(n, "size"));
    if (!is_gguf_file(n, path) || !oid_ok(oid) || bytes <= 0) return 0;
    memset(c, 0, sizeof(*c));
    snprintf(c->file, sizeof(c->file), "%s", path);
    for (int i = 0; i < 64; i++) c->sha256[i] = (char)tolower((unsigned char)oid[i]);
    c->bytes = bytes;
    return 1;
}

static int collect(const JsonNode *root, PzRepoFile *cands, int max, int *skipped) {
    int n = 0;
    for (int i = 0; i < root->n; i++) {
        const char *path = jd_str(jd_get(root->v[i], "path"));
        if (!path || !has_suffix_ci(path, ".gguf")) continue;
        if (n < max && candidate_from(root->v[i], &cands[n]))
            n++;
        else
            (*skipped)++;
    }
    return n;
}

static void list_names(char *err, size_t errn, const char *head, const PzRepoFile *c, int n) {
    size_t used = (size_t)snprintf(err, errn, "%s", head);
    for (int i = 0; i < n && used + 1 < errn; i++)
        used += (size_t)snprintf(err + used, errn - used, "%s%s", i ? ", " : " ", c[i].file);
}

static int pick_fail(int sel, const char *quant, const PzRepoFile *c, int n, int skipped, char *err,
                     size_t errn) {
    if (n == 0) {
        snprintf(err, errn,
                 "no usable .gguf file in this repository (%d skipped: split, mmproj "
                 "or without a checksum)",
                 skipped);
        return -1;
    }
    char head[160];
    if (sel == PZ_SEL_NONE)
        snprintf(head, sizeof(head), "no file matches quant \"%s\"; available:", quant);
    else
        snprintf(head, sizeof(head), "name a quant (owner/repo:<quant>); available:");
    list_names(err, errn, head, c, n);
    return -1;
}

int pz_repo_pick(const char *tree_json, const char *quant, PzRepoFile *out, char *err,
                 size_t errn) {
    JsonNode *root = tree_json ? jd_parse(tree_json) : NULL;
    if (!root || root->type != JD_ARR) {
        jd_free(root);
        snprintf(err, errn, "the repository listing is not valid (does the repository exist?)");
        return -1;
    }
    PzRepoFile cands[PZ_PICK_MAX];
    const char *names[PZ_PICK_MAX];
    int skipped = 0, n = collect(root, cands, PZ_PICK_MAX, &skipped);
    jd_free(root);
    for (int i = 0; i < n; i++) names[i] = cands[i].file;
    int sel = pz_select_file(names, n, quant);
    if (sel < 0) return pick_fail(sel, quant ? quant : "", cands, n, skipped, err, errn);
    *out = cands[sel];
    return 0;
}

int pz_ref_dir(const char *models_dir, const PzModelRef *ref, char *buf, size_t n) {
    char tmp[2 * PZ_REF_SEG_MAX + 4];
    if (pz_cat3(tmp, sizeof(tmp), ref->owner, "/", ref->repo) != 0) return -1;
    return pz_cat3(buf, n, models_dir, "/", tmp);
}

static int read_names(const char *dir, char names[][PZ_FILE_MAX + 1], int max) {
    tn_dir_t *d = tn_dir_open(dir);
    if (!d) return 0;
    int n = 0;
    const char *name;
    while (n < max && (name = tn_dir_next(d)) != NULL)
        if (pz_gguf_name_ok(name) && pz_cat3(names[n], PZ_FILE_MAX + 1, name, "", "") == 0) n++;
    tn_dir_close(d);
    return n;
}

int pz_model_resolve_local(const char *models_dir, const PzModelRef *ref, char *path, size_t n) {
    char dir[1024], names[PZ_PICK_MAX][PZ_FILE_MAX + 1];
    const char *p[PZ_PICK_MAX];
    if (pz_ref_dir(models_dir, ref, dir, sizeof(dir)) != 0) return PZ_SEL_NONE;
    int cnt = read_names(dir, names, PZ_PICK_MAX);
    for (int i = 0; i < cnt; i++) p[i] = names[i];
    int sel = pz_select_file(p, cnt, ref->quant);
    if (sel < 0) return sel;
    return pz_cat3(path, n, dir, "/", names[sel]) == 0 ? 0 : PZ_SEL_NONE;
}
