/*
 * cli/catalog_repl.c — see cli/catalog_repl.h.
 */
#include "cli/catalog_repl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "catalog/catalog_search.h"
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

/* "words --all" in any order: the words (or "") and whether --all was given. */
static int split_args(const char *arg, char *words, size_t n, int *all) {
    char tmp[CAT_QUERY_MAX + 8];
    *all     = 0;
    words[0] = '\0';
    if (strlen(arg) >= sizeof(tmp)) return -1;
    snprintf(tmp, sizeof(tmp), "%s", arg);
    for (char *w = strtok(tmp, " \t"); w; w = strtok(NULL, " \t")) {
        size_t used = strlen(words);
        if (strcmp(w, "--all") == 0)
            *all = 1;
        else if (w[0] == '-' || used + strlen(w) + 2 > n)
            return -1;
        else
            snprintf(words + used, n - used, "%s%s", used ? " " : "", w);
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

static void show(Catalog *c, CatListing *l, const char *family, const char *query, int all) {
    CatViewOpts o;
    char dir[PATH_LEN];
    CatRow rows[CAT_LISTING_MAX];
    CatHidden hidden;
    pz_catalog_view_opts(&o, dir, sizeof(dir));
    o.family   = family;
    o.query    = query;
    o.show_all = all || query;
    o.numbered = 1;
    int n      = catalog_view_rows(c, &o, rows, CAT_LISTING_MAX, &hidden);
    if (query) printf("%d of %d models match '%s'.\n\n", n, catalog_count_matches(c, NULL), query);
    catalog_view_print(&o, rows, n, &hidden, stdout);
    remember(l, rows, n);
    if (n > 0) printf("Download one with /pull <number> (or /pull <id>).\n");
}

/* The card of the model with this id (it is in c). */
static void card(const Catalog *c, const char *id) {
    CatViewOpts o;
    char dir[PATH_LEN];
    CatRow rows[CAT_LISTING_MAX];
    CatHidden hidden;
    pz_catalog_view_opts(&o, dir, sizeof(dir));
    o.query    = id;
    o.show_all = 1;
    int n      = catalog_view_rows(c, &o, rows, CAT_LISTING_MAX, &hidden);
    for (int i = 0; i < n; i++)
        if (strcmp(rows[i].model->id, id) == 0) catalog_view_card(&o, &rows[i], stdout);
}

/* A number from the last listing, as that model's id; NULL when words is not a number. */
static const char *listed_id(const CatListing *l, const char *words, int *bad) {
    char *end;
    long k = strtol(words, &end, 10);
    *bad   = 0;
    if (*end != '\0' || end == words) return NULL;
    if (k >= 1 && k <= l->n) return l->ids[k - 1];
    *bad = 1;
    return NULL;
}

/* /catalog [n|id|family|words] [--all]: the same order as `pz catalog TERM`. */
static void resolve_term(Catalog *c, CatListing *l, const char *words, int all) {
    int bad;
    const char *id = listed_id(l, words, &bad);
    if (bad) {
        printf("[Catalog] Pick a number from the last listing (1 to %d).\n", l->n);
        return;
    }
    if (id) {
        card(c, id);
        return;
    }
    if (catalog_find_family(c, words)) {
        show(c, l, words, NULL, all);
        return;
    }
    if (catalog_find_model(c, words, NULL)) {
        card(c, words);
        return;
    }
    if (catalog_count_matches(c, words) > 0) {
        show(c, l, NULL, words, all);
        return;
    }
    printf("[Catalog] No family named '%s', and no model matches it. Type /models to see the "
           "families.\n",
           words);
}

void catalog_repl_catalog(CatListing *l, const char *arg) {
    char words[CAT_QUERY_MAX + 1];
    int all;
    Catalog c;
    if (split_args(arg, words, sizeof(words), &all) != 0) {
        printf("[Catalog] usage: /catalog [number|id|family|words] [--all]\n");
        return;
    }
    if (load(&c) != 0) return;
    if (words[0])
        resolve_term(&c, l, words, all);
    else
        show(&c, l, NULL, NULL, all);
    catalog_free(&c);
}

const char *catalog_repl_target(const CatListing *l, const char *arg, const char *command,
                                char *err, size_t errn) {
    char *end;
    long k = strtol(arg, &end, 10);
    if (*end != '\0' || end == arg) return arg;
    if (l->n == 0)
        snprintf(err, errn, "Run /catalog first, then /%s <number>.", command);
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

/* The download of /pull, then `done` with the file's path. */
static void pull(const CatListing *l, const char *arg, void (*done)(const char *path)) {
    char err[96] = "", path[PATH_LEN];
    skip_blanks(&arg);
    if (!*arg) {
        printf("[Pull] usage: /pull <number|id>  (see /catalog)\n");
        return;
    }
    const char *what = catalog_repl_target(l, arg, "pull", err, sizeof(err));
    if (!what) {
        printf("[Pull] %s\n", err);
        return;
    }
    int rc = pz_catalog_pull_arg(what, stdout, path, sizeof(path));
    fflush(stdout);
    if (rc == 0)
        done(path);
    else if (rc > 0)
        printf("[Pull] '%s' is not a catalogue id (see /catalog).\n", what);
    else
        printf("[Pull] The download did not finish. Run /pull again to resume it.\n");
}

void catalog_repl_pull(const CatListing *l, const char *arg) {
    pull(l, arg, after_pull);
}

static void after_first_pull(const char *path) {
    (void)path;
    printf("[Pull] Downloaded. Type /use <number|id> to chat with it.\n");
}

void catalog_repl_pull_only(const CatListing *l, const char *arg) {
    pull(l, arg, after_first_pull);
}
