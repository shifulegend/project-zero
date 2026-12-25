/*
 * catalog/catalog_parse.c — validates a manifest (schema 1) into a Catalog; see catalog/catalog.h.
 * Every field is checked where it is read: its JSON type, its length, and the characters it may
 * hold. The first problem ends the parse, and the reason names the field ("families[0]...").
 */
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "catalog/catalog.h"
#include "catalog/catalog_names.h"
#include "json/json_dom.h"
#include "platform/tn_strings.h"

typedef struct {
    char *err;
    size_t errn;
} PCtx;

typedef int (*CharCheck)(const char *s);

static int fail(PCtx *x, const char *where, const char *key, const char *why) {
    if (x->errn > 0 && x->err[0] == '\0')
        snprintf(x->err, x->errn, "%s%s%s: %s", where, *where ? "." : "", key, why);
    return -1;
}

static int all_chars(const char *s, const char *extra, int lower_only) {
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (lower_only && isupper(c)) return 0;
        if (!isalnum(c) && !(extra[0] && strchr(extra, c))) return 0;
    }
    return 1;
}

static int ok_id(const char *s) {
    return isalnum((unsigned char)s[0]) && all_chars(s, "._-", 1);
}

static int ok_revision(const char *s) {
    return all_chars(s, "._-", 0);
}

static int ok_spdx(const char *s) {
    return all_chars(s, "._+-", 0);
}

static int ok_tag(const char *s) {
    return all_chars(s, "._-", 1);
}

static int ok_sha256(const char *s) {
    if (strlen(s) != 64) return 0;
    for (; *s; s++)
        if (!isxdigit((unsigned char)*s) || isupper((unsigned char)*s)) return 0;
    return 1;
}

static int ok_https_url(const char *s) {
    if (strncmp(s, "https://", 8) != 0 || s[8] == '\0') return 0;
    for (s += 8; *s; s++)
        if ((unsigned char)*s <= ' ' || (unsigned char)*s >= 0x7f || strchr("\"<>\\^`{|}", *s))
            return 0;
    return 1;
}

static int ok_repo(const char *s) {
    return catalog_name_repo_ok(s);
}

static int ok_quant(const char *s) {
    return catalog_name_quant_ok(s);
}

static int ok_stamp(const char *s) {
    return catalog_stamp_epoch(s) >= 0;
}

/* Continuation bytes a UTF-8 lead byte announces, or -1 when it cannot start a character. */
static int utf8_extra(unsigned char c) {
    if (c < 0x80) return 0;
    if (c >= 0xc2 && c <= 0xdf) return 1;
    if ((c & 0xf0) == 0xe0) return 2;
    return (c >= 0xf0 && c <= 0xf4) ? 3 : -1;
}

/* Well-formed UTF-8 without control characters (U+0000-U+001F, U+007F). */
static int ok_text(const char *s) {
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        int extra = utf8_extra(*p);
        if (*p < 0x20 || *p == 0x7f || extra < 0) return 0;
        p++;
        for (; extra > 0; extra--, p++)
            if ((*p & 0xc0) != 0x80) return 0;
    }
    return 1;
}

static int ok_file(const char *s) {
    return catalog_name_file_ok(s);
}

/* A required (or optional) string member: its type, length (cap includes the NUL) and charset. */
static int get_str(PCtx *x, const JsonNode *o, const char *where, const char *key, int required,
                   CharCheck check, char *dst, size_t cap) {
    const JsonNode *n = jd_get(o, key);
    if (!n) return required ? fail(x, where, key, "is missing") : 0;
    const char *s = jd_str(n);
    if (!s) return fail(x, where, key, "must be a string");
    if (s[0] == '\0') return required ? fail(x, where, key, "is empty") : 0;
    if (strlen(s) >= cap) return fail(x, where, key, "is too long");
    if (!check(s)) return fail(x, where, key, "has a character or form that is not allowed");
    memcpy(dst, s, strlen(s) + 1);
    return 0;
}

static int get_int(PCtx *x, const JsonNode *o, const char *where, const char *key, long long lo,
                   long long hi, long long *out) {
    const JsonNode *n = jd_get(o, key);
    if (!n) return 0; /* optional unless the caller checks the value */
    if (n->type != JD_NUM || !n->text) return fail(x, where, key, "must be a number");
    char *end;
    errno       = 0;
    long long v = strtoll(n->text, &end, 10);
    if (errno != 0 || *end != '\0') return fail(x, where, key, "must be a whole number");
    if (v < lo || v > hi) return fail(x, where, key, "is out of range");
    *out = v;
    return 0;
}

static int get_double(PCtx *x, const JsonNode *o, const char *where, const char *key, double hi,
                      double *out) {
    const JsonNode *n = jd_get(o, key);
    if (!n) return 0;
    if (n->type != JD_NUM || !n->text) return fail(x, where, key, "must be a number");
    char *end;
    errno    = 0;
    double v = strtod(n->text, &end);
    if (errno != 0 || *end != '\0' || !isfinite(v)) return fail(x, where, key, "is not a number");
    if (v < 0 || v > hi) return fail(x, where, key, "is out of range");
    *out = v;
    return 0;
}

static int get_bool(PCtx *x, const JsonNode *o, const char *where, const char *key, int *out) {
    const JsonNode *n = jd_get(o, key);
    if (!n) return 0;
    if (n->type != JD_BOOL) return fail(x, where, key, "must be true or false");
    *out = n->b ? 1 : 0;
    return 0;
}

/* The array `key` of o with 1..max elements, or NULL after fail(). */
static const JsonNode *get_array(PCtx *x, const JsonNode *o, const char *where, const char *key,
                                 int max) {
    const JsonNode *a = jd_get(o, key);
    if (!a || a->type != JD_ARR) {
        fail(x, where, key, "must be a list");
        return NULL;
    }
    if (a->n < 1 || a->n > max) {
        fail(x, where, key, a->n < 1 ? "must not be empty" : "has too many entries");
        return NULL;
    }
    return a;
}

static const JsonNode *get_object(PCtx *x, const JsonNode *o, const char *where, const char *key) {
    const JsonNode *n = jd_get(o, key);
    if (!n || n->type != JD_OBJ) {
        fail(x, where, key, "must be an object");
        return NULL;
    }
    return n;
}

static int parse_variant(PCtx *x, const JsonNode *n, const char *where, CatVariant *v) {
    long long bytes = 0;
    if (n->type != JD_OBJ) return fail(x, where, "", "must be an object");
    if (get_str(x, n, where, "quant", 1, ok_quant, v->quant, sizeof(v->quant)) != 0) return -1;
    if (get_str(x, n, where, "file", 1, ok_file, v->file, sizeof(v->file)) != 0) return -1;
    if (get_str(x, n, where, "sha256", 1, ok_sha256, v->sha256, sizeof(v->sha256)) != 0) return -1;
    if (!catalog_name_has_quant(v->file, v->quant))
        return fail(x, where, "file", "does not carry the quant in its name");
    if (!jd_get(n, "bytes")) return fail(x, where, "bytes", "is missing");
    if (get_int(x, n, where, "bytes", 1, 1LL << 41, &bytes) != 0) return -1;
    v->bytes = bytes;
    if (get_double(x, n, where, "min_ram_gb", 4096.0, &v->min_ram_gb) != 0) return -1;
    return get_bool(x, n, where, "recommended", &v->recommended);
}

static int parse_variants(PCtx *x, const JsonNode *m, const char *where, CatModel *out) {
    const JsonNode *a = get_array(x, m, where, "variants", CAT_MAX_VARIANTS);
    if (!a) return -1;
    out->variants = (CatVariant *)calloc((size_t)a->n, sizeof(CatVariant));
    if (!out->variants) return fail(x, where, "variants", "out of memory");
    out->n_variants = a->n;
    int recommended = 0;
    for (int i = 0; i < a->n; i++) {
        char at[160];
        snprintf(at, sizeof(at), "%s.variants[%d]", where, i);
        if (parse_variant(x, a->v[i], at, &out->variants[i]) != 0) return -1;
        recommended += out->variants[i].recommended;
        for (int j = 0; j < i; j++)
            if (strcasecmp(out->variants[j].quant, out->variants[i].quant) == 0)
                return fail(x, at, "quant", "is listed twice");
    }
    return recommended > 1 ? fail(x, where, "variants", "has more than one recommended") : 0;
}

static int parse_license(PCtx *x, const JsonNode *m, const char *where, CatModel *out) {
    const JsonNode *l = get_object(x, m, where, "license");
    if (!l) return -1;
    char at[160];
    snprintf(at, sizeof(at), "%s.license", where);
    if (get_str(x, l, at, "spdx", 1, ok_spdx, out->license_spdx, sizeof(out->license_spdx)) != 0)
        return -1;
    return get_str(x, l, at, "url", 0, ok_https_url, out->license_url, sizeof(out->license_url));
}

static int parse_source(PCtx *x, const JsonNode *m, const char *where, CatModel *out) {
    const JsonNode *s = get_object(x, m, where, "source");
    if (!s) return -1;
    char at[160];
    snprintf(at, sizeof(at), "%s.source", where);
    if (get_str(x, s, at, "repo", 1, ok_repo, out->repo, sizeof(out->repo)) != 0) return -1;
    return get_str(x, s, at, "revision", 0, ok_revision, out->revision, sizeof(out->revision));
}

static int tag_ok(const char *t) {
    return t && t[0] && strlen(t) <= 24 && ok_tag(t);
}

static int parse_tags(PCtx *x, const JsonNode *m, const char *where, CatModel *out) {
    const JsonNode *a = jd_get(m, "tags");
    if (!a) return 0;
    if (a->type != JD_ARR || a->n > CAT_MAX_TAGS)
        return fail(x, where, "tags", "is not a short list");
    size_t used = 0;
    for (int i = 0; i < a->n; i++) {
        const char *t = jd_str(a->v[i]);
        if (!tag_ok(t))
            return fail(x, where, "tags", "has an entry that is not a short lower-case word");
        used +=
            (size_t)snprintf(out->tags + used, sizeof(out->tags) - used, "%s%s", i ? "," : "", t);
    }
    return 0;
}

static int parse_support(PCtx *x, const JsonNode *m, const char *where, CatModel *out) {
    const char *s = jd_str(jd_get(m, "support"));
    if (!s) return fail(x, where, "support", "must be tested, expected or unknown");
    if (strcmp(s, "tested") == 0)
        out->support = CAT_SUPPORT_TESTED;
    else if (strcmp(s, "expected") == 0)
        out->support = CAT_SUPPORT_EXPECTED;
    else if (strcmp(s, "unknown") == 0)
        out->support = CAT_SUPPORT_UNKNOWN;
    else
        return fail(x, where, "support", "must be tested, expected or unknown");
    return 0;
}

static int parse_model_fields(PCtx *x, const JsonNode *n, const char *where, CatModel *m) {
    long long params = 0, ctx = 0;
    if (get_str(x, n, where, "id", 1, ok_id, m->id, sizeof(m->id)) != 0) return -1;
    if (get_str(x, n, where, "name", 1, ok_text, m->name, sizeof(m->name)) != 0) return -1;
    if (get_int(x, n, where, "params", 0, 10000000000000LL, &params) != 0) return -1;
    if (get_int(x, n, where, "context_length", 0, 100000000, &ctx) != 0) return -1;
    m->params         = params;
    m->context_length = (int)ctx;
    if (get_bool(x, n, where, "gated", &m->gated) != 0) return -1;
    if (parse_support(x, n, where, m) != 0 || parse_tags(x, n, where, m) != 0) return -1;
    return 0;
}

static int parse_model(PCtx *x, const JsonNode *n, const char *where, CatModel *m) {
    if (n->type != JD_OBJ) return fail(x, where, "", "must be an object");
    if (parse_model_fields(x, n, where, m) != 0) return -1;
    if (parse_license(x, n, where, m) != 0 || parse_source(x, n, where, m) != 0) return -1;
    return parse_variants(x, n, where, m);
}

static int parse_family_head(PCtx *x, const JsonNode *n, const char *where, CatFamily *f) {
    if (n->type != JD_OBJ) return fail(x, where, "", "must be an object");
    if (get_str(x, n, where, "id", 1, ok_id, f->id, sizeof(f->id)) != 0) return -1;
    if (get_str(x, n, where, "name", 1, ok_text, f->name, sizeof(f->name)) != 0) return -1;
    if (get_str(x, n, where, "vendor", 0, ok_text, f->vendor, sizeof(f->vendor)) != 0) return -1;
    if (get_str(x, n, where, "blurb", 0, ok_text, f->blurb, sizeof(f->blurb)) != 0) return -1;
    return get_str(x, n, where, "arch", 0, ok_id, f->arch, sizeof(f->arch));
}

static int parse_family(PCtx *x, const JsonNode *n, const char *where, CatFamily *f) {
    if (parse_family_head(x, n, where, f) != 0) return -1;
    const JsonNode *a = get_array(x, n, where, "models", CAT_MAX_MODELS);
    if (!a) return -1;
    f->models = (CatModel *)calloc((size_t)a->n, sizeof(CatModel));
    if (!f->models) return fail(x, where, "models", "out of memory");
    f->n_models = a->n;
    for (int i = 0; i < a->n; i++) {
        char at[96];
        snprintf(at, sizeof(at), "%s.models[%d]", where, i);
        if (parse_model(x, a->v[i], at, &f->models[i]) != 0) return -1;
    }
    return 0;
}

/* Ids are what `pz pull <id>` and the web UI name a model by: unique across the catalogue. */
static int ids_unique(PCtx *x, const Catalog *c) {
    for (int a = 0; a < c->n_families; a++) {
        for (int b = 0; b < a; b++)
            if (strcmp(c->families[a].id, c->families[b].id) == 0)
                return fail(x, "families", "id", "is used by two families");
        for (int i = 0; i < c->families[a].n_models; i++) {
            const CatFamily *seen;
            if (catalog_find_model(c, c->families[a].models[i].id, &seen) !=
                &c->families[a].models[i])
                return fail(x, "families", "models.id", "is used by two models");
        }
    }
    return 0;
}

static int parse_header(PCtx *x, const JsonNode *root, Catalog *out) {
    long long schema = 0, version = 0;
    if (!jd_get(root, "schema")) return fail(x, "", "schema", "is missing");
    if (get_int(x, root, "", "schema", -1000000, 1000000, &schema) != 0) return -1;
    if (schema != CAT_SCHEMA) return fail(x, "", "schema", "is not a version this program reads");
    if (!jd_get(root, "catalog_version")) return fail(x, "", "catalog_version", "is missing");
    if (get_int(x, root, "", "catalog_version", 1, 2000000000, &version) != 0) return -1;
    out->schema  = (int)schema;
    out->version = (int)version;
    if (get_str(x, root, "", "generated_at", 1, ok_stamp, out->generated_at,
                sizeof(out->generated_at)) != 0)
        return -1;
    return get_str(x, root, "", "expires_at", 1, ok_stamp, out->expires_at,
                   sizeof(out->expires_at));
}

static int parse_root(PCtx *x, const JsonNode *root, Catalog *out) {
    if (root->type != JD_OBJ) return fail(x, "", "catalog", "must be a JSON object");
    if (parse_header(x, root, out) != 0) return -1;
    const JsonNode *a = get_array(x, root, "", "families", CAT_MAX_FAMILIES);
    if (!a) return -1;
    out->families = (CatFamily *)calloc((size_t)a->n, sizeof(CatFamily));
    if (!out->families) return fail(x, "", "families", "out of memory");
    out->n_families = a->n;
    for (int i = 0; i < a->n; i++) {
        char at[48];
        snprintf(at, sizeof(at), "families[%d]", i);
        if (parse_family(x, a->v[i], at, &out->families[i]) != 0) return -1;
    }
    return ids_unique(x, out);
}

int catalog_parse(const char *text, Catalog *out, char *err, size_t errn) {
    PCtx x = {err, errn};
    if (errn > 0) err[0] = '\0';
    memset(out, 0, sizeof(*out));
    size_t len = text ? strlen(text) : 0;
    if (len == 0 || len > CAT_MAX_BYTES) {
        fail(&x, "", "catalog", len == 0 ? "is empty" : "is larger than 4 MiB");
        return -1;
    }
    JsonNode *root = jd_parse_ex(text, CAT_MAX_NODES);
    if (!root) {
        fail(&x, "", "catalog", "is not valid JSON (or is nested or large beyond the limits)");
        return -1;
    }
    int rc = parse_root(&x, root, out);
    jd_free(root);
    if (rc != 0) catalog_free(out);
    return rc;
}

void catalog_free(Catalog *c) {
    if (!c) return;
    for (int i = 0; i < c->n_families; i++) {
        for (int j = 0; j < c->families[i].n_models; j++) free(c->families[i].models[j].variants);
        free(c->families[i].models);
    }
    free(c->families);
    memset(c, 0, sizeof(*c));
}
