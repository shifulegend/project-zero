/*
 * api/catalog_endpoint_json.c — the GET /v1/catalog document. See api/catalog_endpoint.h.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/catalog_endpoint.h"
#include "catalog/catalog_cpu.h"
#include "catalog/catalog_fit.h"
#include "catalog/catalog_search.h"
#include "catalog/catalog_store.h"
#include "memory/free_ram.h"
#include "platform/tn_fs.h"

/* What this machine has: free RAM and free disk under the models folder (<= 0 = unknown). */
typedef struct {
    long long ram, disk;
} Machine;

static void kv_str(JsonBuf *jb, const char *key, const char *val) {
    jb_key(jb, key);
    jb_str(jb, val);
    jb_raw(jb, ",");
}

/* A number, or null when it is not stated (<= 0). */
static void kv_num(JsonBuf *jb, const char *key, long long v) {
    jb_key(jb, key);
    if (v > 0)
        jb_int(jb, v);
    else
        jb_raw(jb, "null");
    jb_raw(jb, ",");
}

static void write_fit(JsonBuf *jb, const CatVariant *v, const Machine *m) {
    CatFitResult f = catalog_fit(v, m->ram);
    jb_key(jb, "fit");
    jb_raw(jb, "{");
    kv_str(jb, "state", catalog_fit_name(f.state));
    kv_num(jb, "need_bytes", f.need_bytes);
    kv_num(jb, "free_bytes", f.free_bytes);
    jb_key(jb, "disk_ok");
    if (m->disk > 0)
        jb_bool(jb, v->bytes <= m->disk);
    else
        jb_raw(jb, "null");
    jb_raw(jb, "}");
}

static int is_installed(const ApiContext *ctx, const CatModel *m, const CatVariant *v) {
    const ApiCatalogHost *h = &ctx->catalog;
    return h->installed && h->models_dir[0] && h->installed(m, v, (void *)h->models_dir);
}

static void write_variant(JsonBuf *jb, const ApiContext *ctx, const CatModel *m, int i, int rec,
                          const Machine *mach) {
    const CatVariant *v = &m->variants[i];
    char ref[CAT_REPO_MAX + sizeof(v->quant) + 2], pull[CAT_ID_MAX + sizeof(v->quant) + 2];
    snprintf(ref, sizeof(ref), "%s:%s", m->repo, v->quant);
    snprintf(pull, sizeof(pull), "%s:%s", m->id, v->quant);
    CatCpuFit cpu = catalog_cpu_fit(v->quant, &ctx->catalog.cpu);
    jb_raw(jb, "{");
    kv_str(jb, "quant", v->quant);
    kv_str(jb, "file", v->file);
    kv_str(jb, "ref", ref);
    kv_str(jb, "pull", pull);
    kv_str(jb, "cpu", catalog_cpu_name(cpu));
    jb_key(jb, "cpu_note");
    jb_str(jb, cpu == CAT_CPU_RUNS ? NULL : catalog_cpu_sentence(cpu));
    jb_raw(jb, ",");
    kv_num(jb, "bytes", v->bytes);
    jb_key(jb, "min_ram_gb");
    if (v->min_ram_gb > 0)
        jb_num(jb, v->min_ram_gb);
    else
        jb_raw(jb, "null");
    jb_raw(jb, ",");
    write_fit(jb, v, mach);
    jb_raw(jb, ",");
    jb_key(jb, "installed");
    jb_bool(jb, is_installed(ctx, m, v));
    jb_raw(jb, ",");
    jb_key(jb, "recommended");
    jb_bool(jb, i == rec);
    jb_raw(jb, "}");
}

/* "a,b,c" as a JSON array of strings. */
static void write_tags(JsonBuf *jb, const char *tags) {
    jb_key(jb, "tags");
    jb_raw(jb, "[");
    for (const char *p = tags; *p;) {
        size_t n = strcspn(p, ",");
        char one[32];
        if (n >= sizeof(one)) n = sizeof(one) - 1;
        memcpy(one, p, n);
        one[n] = '\0';
        if (n > 0) {
            if (p != tags) jb_raw(jb, ",");
            jb_str(jb, one);
        }
        p += strcspn(p, ",");
        if (*p == ',') p++;
    }
    jb_raw(jb, "],");
}

static void write_model_head(JsonBuf *jb, const CatModel *m, int rec) {
    jb_raw(jb, "{");
    kv_str(jb, "id", m->id);
    kv_str(jb, "name", m->name);
    kv_str(jb, "repo", m->repo);
    kv_num(jb, "params", m->params);
    kv_num(jb, "context_length", m->context_length);
    write_tags(jb, m->tags);
    jb_key(jb, "license");
    jb_raw(jb, "{");
    kv_str(jb, "spdx", m->license_spdx);
    jb_key(jb, "url");
    jb_str(jb, m->license_url[0] ? m->license_url : NULL);
    jb_raw(jb, "},");
    jb_key(jb, "gated");
    jb_bool(jb, m->gated);
    jb_raw(jb, ",");
    kv_str(jb, "support", catalog_support_name(m->support));
    jb_key(jb, "recommended");
    jb_str(jb, rec >= 0 ? m->variants[rec].quant : NULL);
    jb_raw(jb, ",");
}

static void write_model(JsonBuf *jb, const ApiContext *ctx, const CatModel *m,
                        const Machine *mach) {
    int rec = catalog_recommend(m, mach->ram);
    write_model_head(jb, m, rec);
    jb_key(jb, "variants");
    jb_raw(jb, "[");
    for (int i = 0; i < m->n_variants; i++) {
        if (i) jb_raw(jb, ",");
        write_variant(jb, ctx, m, i, rec, mach);
    }
    jb_raw(jb, "]}");
}

static void write_family(JsonBuf *jb, const ApiContext *ctx, const CatFamily *f,
                         const Machine *mach, const char *query) {
    jb_raw(jb, "{");
    kv_str(jb, "id", f->id);
    kv_str(jb, "name", f->name);
    kv_str(jb, "vendor", f->vendor);
    kv_str(jb, "blurb", f->blurb);
    kv_str(jb, "arch", f->arch);
    jb_key(jb, "models");
    jb_raw(jb, "[");
    int first = 1;
    for (int i = 0; i < f->n_models; i++) {
        if (!catalog_model_matches(f, &f->models[i], query)) continue;
        if (!first) jb_raw(jb, ",");
        first = 0;
        write_model(jb, ctx, &f->models[i], mach);
    }
    jb_raw(jb, "]}");
}

static int family_has_match(const CatFamily *f, const char *query) {
    for (int i = 0; i < f->n_models; i++)
        if (catalog_model_matches(f, &f->models[i], query)) return 1;
    return 0;
}

/* "snapshot" (built into the binary), "cache" or "override" ($PZ_CATALOG). */
static const char *source_word(CatSource s) {
    if (s == CAT_FROM_CACHE) return "cache";
    return s == CAT_FROM_OVERRIDE ? "override" : "snapshot";
}

/* Free bytes where a download would land: the models folder, or the nearest parent that exists
 * (the folder is created by the first pull). 0 when it cannot be read. */
static long long free_disk_near(const char *dir) {
    char path[CATALOG_HOST_PATH_MAX];
    unsigned long long avail = 0;
    snprintf(path, sizeof(path), "%s", dir[0] ? dir : ".");
    for (;;) {
        if (tn_fs_free_bytes(path, &avail) == 0) return (long long)avail;
        char *slash = strrchr(path, '/');
        if (!slash || slash == path) return 0;
        *slash = '\0';
    }
}

static void machine_probe(const ApiContext *ctx, Machine *m) {
    m->ram  = (long long)tn_get_free_ram();
    m->disk = free_disk_near(ctx->catalog.models_dir);
}

static void write_head(JsonBuf *jb, const ApiContext *ctx, const Catalog *c, CatSource src,
                       const Machine *mach) {
    jb_raw(jb, "{");
    kv_str(jb, "source", source_word(src));
    kv_num(jb, "catalog_version", c->version);
    kv_str(jb, "generated_at", c->generated_at);
    kv_str(jb, "expires_at", c->expires_at);
    jb_key(jb, "machine");
    jb_raw(jb, "{");
    kv_num(jb, "free_ram_bytes", mach->ram);
    jb_key(jb, "free_disk_bytes");
    if (mach->disk > 0)
        jb_int(jb, mach->disk);
    else
        jb_raw(jb, "null");
    jb_raw(jb, ",");
    jb_key(jb, "avx2"); /* null off x86, where it does not decide what runs */
    if (ctx->catalog.cpu.x86)
        jb_bool(jb, ctx->catalog.cpu.avx2);
    else
        jb_raw(jb, "null");
    jb_raw(jb, "},");
    jb_key(jb, "families");
    jb_raw(jb, "[");
}

static char *finish_capped(JsonBuf *jb, int *status, char *err, size_t errn) {
    if (jb->err || jb->len > CATALOG_JSON_MAX) {
        jb_free(jb);
        *status = 500;
        snprintf(err, errn, "The catalogue is too large to send");
        return NULL;
    }
    return jb_finish(jb);
}

char *api_catalog_json(const ApiContext *ctx, const char *family, int *status, char *err,
                       size_t errn) {
    return api_catalog_json_q(ctx, family, NULL, status, err, errn);
}

char *api_catalog_json_q(const ApiContext *ctx, const char *family, const char *query,
                         int *status, char *err, size_t errn) {
    Catalog c;
    CatSource src;
    char note[300];
    if (catalog_load(&c, &src, note, sizeof(note)) != 0) {
        *status = 500;
        snprintf(err, errn, "The model list could not be loaded: %s", note);
        return NULL;
    }
    if (family && !catalog_find_family(&c, family)) {
        catalog_free(&c);
        *status = 404;
        snprintf(err, errn, "No family named '%s'", family);
        return NULL;
    }
    Machine mach;
    JsonBuf jb;
    machine_probe(ctx, &mach);
    jb_init(&jb);
    write_head(&jb, ctx, &c, src, &mach);
    int first = 1;
    for (int i = 0; i < c.n_families; i++) {
        if (family && strcmp(c.families[i].id, family) != 0) continue;
        if (!family_has_match(&c.families[i], query)) continue;
        if (!first) jb_raw(&jb, ",");
        first = 0;
        write_family(&jb, ctx, &c.families[i], &mach, query);
    }
    jb_raw(&jb, "]}");
    catalog_free(&c);
    return finish_capped(&jb, status, err, errn);
}
