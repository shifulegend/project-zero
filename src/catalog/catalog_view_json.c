/*
 * catalog/catalog_view_json.c — the `--json` rendering of a catalogue listing.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "catalog/catalog_view.h"
#include "json/json_write.h"

static void json_fit(JsonBuf *jb, const CatFitResult *f) {
    jb_key(jb, "fit");
    jb_raw(jb, "{");
    jb_key(jb, "state");
    jb_str(jb, catalog_fit_name(f->state));
    jb_raw(jb, ",");
    jb_key(jb, "need_bytes");
    jb_int(jb, f->need_bytes);
    jb_raw(jb, "}");
}

static void json_variants(JsonBuf *jb, const CatRow *r) {
    const CatModel *m = r->model;
    jb_key(jb, "variants");
    jb_raw(jb, "[");
    for (int i = 0; i < m->n_variants; i++) {
        const CatVariant *v = &m->variants[i];
        jb_raw(jb, i ? "," : "");
        jb_raw(jb, "{");
        jb_key(jb, "quant");
        jb_str(jb, v->quant);
        jb_raw(jb, ",");
        jb_key(jb, "file");
        jb_str(jb, v->file);
        jb_raw(jb, ",");
        jb_key(jb, "bytes");
        jb_int(jb, v->bytes);
        jb_raw(jb, ",");
        jb_key(jb, "sha256");
        jb_str(jb, v->sha256);
        jb_raw(jb, ",");
        jb_key(jb, "recommended");
        jb_bool(jb, i == r->variant);
        jb_raw(jb, ",");
        jb_key(jb, "installed");
        jb_bool(jb, i == r->installed);
        jb_raw(jb, "}");
    }
    jb_raw(jb, "]");
}

static void json_str_field(JsonBuf *jb, const char *key, const char *val) {
    jb_key(jb, key);
    jb_str(jb, val);
    jb_raw(jb, ",");
}

static void json_model(JsonBuf *jb, const CatRow *r) {
    const CatModel *m = r->model;
    jb_raw(jb, "{");
    json_str_field(jb, "id", m->id);
    json_str_field(jb, "family", r->fam->id);
    json_str_field(jb, "name", m->name);
    json_str_field(jb, "repo", m->repo);
    json_str_field(jb, "license", m->license_spdx);
    json_str_field(jb, "support", catalog_support_name(m->support));
    jb_key(jb, "params");
    jb_int(jb, m->params);
    jb_raw(jb, ",");
    jb_key(jb, "context_length");
    jb_int(jb, m->context_length);
    jb_raw(jb, ",");
    jb_key(jb, "gated");
    jb_bool(jb, m->gated);
    jb_raw(jb, ",");
    jb_key(jb, "installed");
    jb_bool(jb, r->installed >= 0);
    jb_raw(jb, ",");
    json_fit(jb, &r->fit);
    jb_raw(jb, ",");
    json_variants(jb, r);
    jb_raw(jb, "}");
}

void catalog_view_print_json(const CatViewOpts *o, const CatRow *rows, int n, FILE *out) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{");
    jb_key(&jb, "free_bytes");
    jb_int(&jb, o->free_bytes > 0 ? o->free_bytes : 0);
    jb_raw(&jb, ",");
    jb_key(&jb, "models");
    jb_raw(&jb, "[");
    for (int i = 0; i < n; i++) {
        jb_raw(&jb, i ? "," : "");
        json_model(&jb, &rows[i]);
    }
    jb_raw(&jb, "]}");
    char *text = jb_finish(&jb);
    if (text)
        fprintf(out, "%s\n", text);
    else
        fprintf(out, "{\"error\":\"out of memory\"}\n");
    free(text);
}
