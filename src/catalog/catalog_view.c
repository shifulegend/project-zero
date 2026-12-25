/*
 * catalog/catalog_view.c — see catalog/catalog_view.h.
 */
#include "catalog/catalog_view.h"

#include <stdio.h>
#include <string.h>

#include "catalog/catalog_fit.h"
#include "catalog/catalog_search.h"
#include "platform/tn_strings.h"

#define ANSI_RESET "\x1b[0m"
#define ANSI_BOLD "\x1b[1m"
#define ANSI_DIM "\x1b[2m"
#define ANSI_RED "\x1b[31m"
#define ANSI_GREEN "\x1b[32m"
#define ANSI_YELLOW "\x1b[33m"
#define ANSI_CYAN "\x1b[36m"

void catalog_fmt_params(long long params, char *buf, size_t n) {
    if (params >= 1000000000LL)
        snprintf(buf, n, "%.1fB", (double)params / 1e9);
    else if (params >= 1000000LL)
        snprintf(buf, n, "%.0fM", (double)params / 1e6);
    else
        snprintf(buf, n, "?");
}

void catalog_fmt_size(long long bytes, char *buf, size_t n) {
    if (bytes >= 1000000000LL)
        snprintf(buf, n, "%.1f GB", (double)bytes / 1e9);
    else
        snprintf(buf, n, "%.0f MB", (double)bytes / 1e6);
}

/* The index of a variant of m the caller reports as downloaded, or -1. */
static int installed_variant(const CatModel *m, const CatViewOpts *o) {
    if (!o->installed) return -1;
    for (int i = 0; i < m->n_variants; i++)
        if (o->installed(m, &m->variants[i], o->installed_ctx)) return i;
    return -1;
}

static void make_row(const CatFamily *f, const CatModel *m, const CatViewOpts *o, CatRow *r) {
    r->fam       = f;
    r->model     = m;
    r->variant   = catalog_recommend(m, o->free_bytes);
    r->installed = installed_variant(m, o);
    r->fit       = catalog_fit(&m->variants[r->variant], o->free_bytes);
    r->cpu       = catalog_cpu_fit(m->variants[r->variant].quant, &o->cpu);
}

/* 1 when the row is left out of a default listing, counted by its reason. */
static int hide_row(const CatViewOpts *o, const CatRow *r, CatHidden *hidden) {
    if (o->show_all || r->installed >= 0) return 0;
    if (r->cpu == CAT_CPU_WONT) {
        hidden->cpu++;
        return 1;
    }
    if (r->fit.state != CAT_FIT_TOO_LARGE) return 0;
    hidden->too_large++;
    return 1;
}

int catalog_view_rows(const Catalog *c, const CatViewOpts *o, CatRow *rows, int max,
                      CatHidden *hidden) {
    int n = 0;
    memset(hidden, 0, sizeof(*hidden));
    for (int i = 0; i < c->n_families; i++) {
        const CatFamily *f = &c->families[i];
        if (o->family && strcasecmp(o->family, f->id) != 0) continue;
        for (int j = 0; j < f->n_models && n < max; j++) {
            if (!catalog_model_matches(f, &f->models[j], o->query)) continue;
            make_row(f, &f->models[j], o, &rows[n]);
            if (!hide_row(o, &rows[n], hidden)) n++;
        }
    }
    return n;
}

static const char *c_on(const CatViewOpts *o, const char *code) {
    return o->color ? code : "";
}

static void fit_text(const CatRow *r, char *buf, size_t n) {
    char need[32], have[32];
    catalog_fmt_size(r->fit.need_bytes, need, sizeof(need));
    catalog_fmt_size(r->fit.free_bytes, have, sizeof(have));
    if (r->fit.state == CAT_FIT_UNKNOWN)
        snprintf(buf, n, "fit unknown (free RAM not readable); needs about %s", need);
    else
        snprintf(buf, n, "%s: needs about %s of %s free", catalog_fit_name(r->fit.state), need,
                 have);
}

static const char *fit_color(CatFit f) {
    if (f == CAT_FIT_FITS) return ANSI_GREEN;
    if (f == CAT_FIT_TIGHT) return ANSI_YELLOW;
    return f == CAT_FIT_TOO_LARGE ? ANSI_RED : "";
}

/* "+- " for a model, "`- " for the last one of its family; `pad` continues the tree below it. */
static void print_model(const CatViewOpts *o, const CatRow *r, int number, int last, FILE *out) {
    const CatModel *m   = r->model;
    const CatVariant *v = &m->variants[r->variant];
    char params[16], size[24], fit[160], num[16] = "";
    catalog_fmt_params(m->params, params, sizeof(params));
    catalog_fmt_size(v->bytes, size, sizeof(size));
    fit_text(r, fit, sizeof(fit));
    if (o->numbered) snprintf(num, sizeof(num), "%d) ", number);
    const char *pad = last ? "   " : "|  ";
    char have[64]   = "";
    if (r->installed >= 0)
        snprintf(have, sizeof(have), "  [installed: %s]", m->variants[r->installed].quant);
    fprintf(out, "  %s%s%s %s%s%s%s\n", last ? "`- " : "+- ", num, m->id, c_on(o, ANSI_BOLD),
            m->name, c_on(o, ANSI_RESET), have);
    fprintf(out, "  %s %s params | %s | %s | %s%s%s\n", pad, params, v->quant, size,
            c_on(o, fit_color(r->fit.state)), fit, c_on(o, ANSI_RESET));
    fprintf(out, "  %s %s%s | %s%s\n", pad, c_on(o, ANSI_DIM), m->license_spdx,
            catalog_support_name(m->support), c_on(o, ANSI_RESET));
    if (r->cpu != CAT_CPU_RUNS)
        fprintf(out, "  %s %s%s%s\n", pad, c_on(o, ANSI_YELLOW), catalog_cpu_sentence(r->cpu),
                c_on(o, ANSI_RESET));
    if (m->n_variants > 1) {
        fprintf(out, "  %s %sother files:", pad, c_on(o, ANSI_DIM));
        for (int i = 0; i < m->n_variants; i++)
            if (i != r->variant) fprintf(out, " %s", m->variants[i].quant);
        fprintf(out, " (pz pull %s:<QUANT>)%s\n", m->id, c_on(o, ANSI_RESET));
    }
}

static void print_family_head(const CatViewOpts *o, const CatFamily *f, FILE *out) {
    fprintf(out, "%s%s%s%s%s\n", c_on(o, ANSI_CYAN), f->name, c_on(o, ANSI_RESET),
            f->vendor[0] ? " - " : "", f->vendor);
    if (f->blurb[0]) fprintf(out, "  %s\n", f->blurb);
}

static void print_tree_footer(const CatViewOpts *o, const CatRow *rows, int n,
                              const CatHidden *hidden, FILE *out) {
    if (n == 0) fprintf(out, "No model to show.\n");
    if (hidden->too_large > 0)
        fprintf(out, "\nHidden: %d too large for this machine (pz catalog --all shows them).\n",
                hidden->too_large);
    if (hidden->cpu > 0)
        fprintf(out,
                "%sHidden: %d need AVX2, which this processor does not have (pz catalog --all "
                "shows them).\n",
                hidden->too_large > 0 ? "" : "\n", hidden->cpu);
    if (n > 0 && !o->numbered)
        fprintf(out, "\nDownload one with: pz pull <id>   (e.g. pz pull %s)\n", rows[0].model->id);
}

static void print_tree(const CatViewOpts *o, const CatRow *rows, int n, const CatHidden *hidden,
                       FILE *out) {
    for (int i = 0; i < n; i++) {
        int first = i == 0 || rows[i].fam != rows[i - 1].fam;
        int last  = i == n - 1 || rows[i + 1].fam != rows[i].fam;
        if (first) fprintf(out, "%s", i ? "\n" : "");
        if (first) print_family_head(o, rows[i].fam, out);
        print_model(o, &rows[i], i + 1, last, out);
    }
    print_tree_footer(o, rows, n, hidden, out);
}

/* One tab-separated line per model; the field order is a stable interface. */
static void print_plain(const CatRow *rows, int n, FILE *out) {
    for (int i = 0; i < n; i++) {
        const CatModel *m   = rows[i].model;
        const CatVariant *v = &m->variants[rows[i].variant];
        fprintf(out, "%s\t%s\t%lld\t%s\t%lld\t%s\t%lld\t%lld\t%s\t%s\t%s\t%s:%s\n", m->id,
                rows[i].fam->id, m->params, v->quant, v->bytes, catalog_fit_name(rows[i].fit.state),
                rows[i].fit.need_bytes, rows[i].fit.free_bytes > 0 ? rows[i].fit.free_bytes : 0,
                rows[i].installed >= 0 ? "yes" : "no", m->license_spdx,
                catalog_support_name(m->support), m->repo, v->quant);
    }
}

void catalog_view_print(const CatViewOpts *o, const CatRow *rows, int n, const CatHidden *hidden,
                        FILE *out) {
    static const CatHidden none = {0, 0};
    if (!hidden) hidden = &none;
    if (o->format == CAT_VIEW_PLAIN)
        print_plain(rows, n, out);
    else if (o->format == CAT_VIEW_JSON)
        catalog_view_print_json(o, rows, n, out);
    else
        print_tree(o, rows, n, hidden, out);
}

const CatVariant *catalog_installed_variant(const CatModel *m, const char *quant,
                                            long long free_bytes, CatInstalledFn installed,
                                            void *ctx) {
    if (!installed) return NULL;
    if (quant) {
        const CatVariant *v = catalog_find_variant(m, quant);
        return v && installed(m, v, ctx) ? v : NULL;
    }
    int rec = catalog_recommend(m, free_bytes);
    if (rec >= 0 && installed(m, &m->variants[rec], ctx)) return &m->variants[rec];
    for (int i = 0; i < m->n_variants; i++)
        if (installed(m, &m->variants[i], ctx)) return &m->variants[i];
    return NULL;
}
