/*
 * catalog/catalog_view_card.c — one model in full (see catalog/catalog_view.h). Labelled lines,
 * no tree glyphs, so it reads the same to a screen reader as on screen.
 */
#include <stdio.h>
#include <string.h>

#include "catalog/catalog_view.h"

static void card_head(const CatRow *r, FILE *out) {
    const CatModel *m  = r->model;
    const CatFamily *f = r->fam;
    char params[16];
    catalog_fmt_params(m->params, params, sizeof(params));
    fprintf(out, "%s (%s)\n", m->name, m->id);
    fprintf(out, "  Family:    %s%s%s\n", f->name, f->vendor[0] ? ", " : "", f->vendor);
    if (f->blurb[0]) fprintf(out, "  About:     %s\n", f->blurb);
    fprintf(out, "  Size:      %s parameters\n", params);
    fprintf(out, "  Licence:   %s\n", m->license_spdx[0] ? m->license_spdx : "not stated");
    fprintf(out, "  Status:    %s\n", catalog_support_name(m->support));
    fprintf(out, "  Source:    %s", m->repo);
    if (m->revision[0]) fprintf(out, " at %.12s", m->revision);
    fprintf(out, "\n");
}

/* One file: quant, size, memory fit in words and numbers, processor fit when not full speed. */
static void card_file(const CatViewOpts *o, const CatRow *r, int i, FILE *out) {
    const CatVariant *v = &r->model->variants[i];
    CatFitResult fit    = catalog_fit(v, o->free_bytes);
    CatCpuFit cpu       = catalog_cpu_fit(v->quant, &o->cpu);
    char size[24], need[24], have[24];
    catalog_fmt_size(v->bytes, size, sizeof(size));
    catalog_fmt_size(fit.need_bytes, need, sizeof(need));
    catalog_fmt_size(fit.free_bytes, have, sizeof(have));
    fprintf(out, "    %-8s %8s  ", v->quant, size);
    if (fit.state == CAT_FIT_UNKNOWN)
        fprintf(out, "memory: needs about %s", need);
    else
        fprintf(out, "memory: %s, needs about %s of %s free", catalog_fit_name(fit.state), need,
                have);
    if (cpu != CAT_CPU_RUNS) fprintf(out, "; %s", catalog_cpu_sentence(cpu));
    if (i == r->variant) fprintf(out, " (recommended)");
    if (i == r->installed) fprintf(out, " [installed]");
    fprintf(out, "\n");
}

void catalog_view_card(const CatViewOpts *o, const CatRow *r, FILE *out) {
    card_head(r, out);
    fprintf(out, "  Files:\n");
    for (int i = 0; i < r->model->n_variants; i++) card_file(o, r, i, out);
    fprintf(out, "  Download:  pz pull %s", r->model->id);
    if (r->model->n_variants > 1)
        fprintf(out, "   (pz pull %s:<QUANT> for another file)", r->model->id);
    fprintf(out, "\n");
}
