/*
 * cli/catalog_repl.c — see cli/catalog_repl.h.
 */
#include "cli/catalog_repl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "catalog/catalog_store.h"
#include "catalog/catalog_view.h"
#include "cli/catalog_cmd.h"
#include "cli/color.h"
#include "cli/model_catalog.h"
#include "cli/model_list.h"
#include "memory/free_ram.h"
#include "platform/tn_sys.h"

#define PATH_LEN 1024

static void skip_blanks(const char **s) {
    while (**s == ' ' || **s == '\t') (*s)++;
}

/* "family --all" in any order: the family word (or NULL) and whether --all was given. */
static int split_args(const char *arg, char *family, size_t n, int *all) {
    char tmp[128];
    *all      = 0;
    family[0] = '\0';
    snprintf(tmp, sizeof(tmp), "%s", arg);
    for (char *w = strtok(tmp, " \t"); w; w = strtok(NULL, " \t")) {
        if (strcmp(w, "--all") == 0)
            *all = 1;
        else if (w[0] == '-' || family[0] || strlen(w) >= n)
            return -1;
        else
            snprintf(family, n, "%s", w);
    }
    return 0;
}

static int load(Catalog *c) {
    CatSource src;
    char note[300];
    if (catalog_load(c, &src, note, sizeof(note)) == 0) return 0;
    printf("[Catalog] %s\n", note);
    return -1;
}

void catalog_repl_models(void) {
    char dir[PATH_LEN];
    Catalog c;
    printf("[Models] Downloaded:\n");
    if (pz_models_dir(dir, sizeof(dir)) != 0)
        printf("  No models folder (no home folder).\n");
    else if (pz_models_list(dir, stdout) < 0)
        printf("  The models folder cannot be read.\n");
    if (load(&c) != 0) return;
    printf("\n[Models] Families you can download (/catalog <family>):\n");
    for (int i = 0; i < c.n_families; i++)
        printf("  %-18s %2d model%s  %s\n", c.families[i].id, c.families[i].n_models,
               c.families[i].n_models == 1 ? " " : "s", c.families[i].name);
    catalog_free(&c);
}

static void remember(CatListing *l, const CatRow *rows, int n) {
    l->n = n < CAT_LISTING_MAX ? n : CAT_LISTING_MAX;
    for (int i = 0; i < l->n; i++) snprintf(l->ids[i], sizeof(l->ids[i]), "%s", rows[i].model->id);
}

static void show(Catalog *c, CatListing *l, const char *family, int all) {
    CatViewOpts o;
    char dir[PATH_LEN];
    CatRow rows[CAT_LISTING_MAX];
    CatHidden hidden;
    pz_catalog_view_opts(&o, dir, sizeof(dir));
    o.family   = family[0] ? family : NULL;
    o.show_all = all;
    o.numbered = 1;
    int n      = catalog_view_rows(c, &o, rows, CAT_LISTING_MAX, &hidden);
    catalog_view_print(&o, rows, n, &hidden, stdout);
    remember(l, rows, n);
    if (n > 0) printf("Download one with /pull <number> (or /pull <id>).\n");
}

void catalog_repl_catalog(CatListing *l, const char *arg) {
    char family[64];
    int all;
    Catalog c;
    l->n = 0;
    if (split_args(arg, family, sizeof(family), &all) != 0) {
        printf("[Catalog] usage: /catalog [family] [--all]\n");
        return;
    }
    if (load(&c) != 0) return;
    if (family[0] && !catalog_find_family(&c, family))
        printf("[Catalog] No family named '%s'. Type /models to see them.\n", family);
    else
        show(&c, l, family, all);
    catalog_free(&c);
}

/* The id (or reference) `arg` names: a number from the last listing, else the text itself. */
static const char *target(const CatListing *l, const char *arg, char *err, size_t errn) {
    char *end;
    long k = strtol(arg, &end, 10);
    if (*end != '\0' || end == arg) return arg;
    if (l->n == 0)
        snprintf(err, errn, "Run /catalog first, then /pull <number>.");
    else if (k < 1 || k > l->n)
        snprintf(err, errn, "Pick a number from 1 to %d.", l->n);
    else
        return l->ids[k - 1];
    return NULL;
}

static void after_pull(const char *path) {
    printf("[Pull] Downloaded. This chat keeps using the model it started with; a running model\n"
           "       cannot be swapped here. To chat with the new one, leave with /quit and run:\n"
           "         pz --model %s\n",
           path);
}

void catalog_repl_pull(const CatListing *l, const char *arg) {
    char err[96] = "", path[PATH_LEN];
    skip_blanks(&arg);
    if (!*arg) {
        printf("[Pull] usage: /pull <number|id>  (see /catalog)\n");
        return;
    }
    const char *what = target(l, arg, err, sizeof(err));
    if (!what) {
        printf("[Pull] %s\n", err);
        return;
    }
    int rc = pz_catalog_pull_arg(what, stdout, path, sizeof(path));
    fflush(stdout);
    if (rc == 0)
        after_pull(path);
    else if (rc > 0)
        printf("[Pull] '%s' is not a catalogue id (see /catalog).\n", what);
    else
        printf("[Pull] The download did not finish. Run /pull again to resume it.\n");
}
