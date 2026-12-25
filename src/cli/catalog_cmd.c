/*
 * cli/catalog_cmd.c — see cli/catalog_cmd.h.
 */
#include "cli/catalog_cmd.h"

#include <stdlib.h>
#include <string.h>

#include "catalog/catalog_search.h"
#include "catalog/catalog_store.h"
#include "catalog/catalog_view.h"
#include "cli/catalog_refresh_cmd.h"
#include "cli/color.h"
#include "cli/model_catalog.h"
#include "cli/model_pull.h"
#include "cli/model_ref.h"
#include "core/cpu_features.h"
#include "core/log.h"
#include "memory/free_ram.h"
#include "platform/tn_fs.h"
#include "platform/tn_sys.h"

#define ROWS_MAX 512
#define PATH_LEN 1024

typedef struct {
    const char *term; /* a family, a catalogue id or words; NULL = everything */
    char words[CAT_QUERY_MAX + 1]; /* several words given as separate arguments, joined */
    int all, json, plain, offline, help;
    int refresh; /* --refresh */
} Flags;

static void usage(FILE *out) {
    fprintf(out,
            "usage: pz catalog [TERM] [--all] [--json] [--plain] [--offline] [--refresh]\n"
            "  Lists the models pz knows, grouped by family, with the file recommended for this\n"
            "  machine, its size, whether it fits the free RAM (fits / tight / too large),\n"
            "  whether this processor runs it, and whether it is already downloaded.\n"
            "  TERM       a family (smollm2) lists that family; a model id (smollm2-1.7b) shows\n"
            "             its card; other words (ternary, moe, Q4_K_M) list the models that match\n"
            "             every word\n"
            "  --all      also list the models that are too large for this machine\n"
            "  --plain    one tab-separated line per model, for scripts\n"
            "  --json     the same as JSON\n"
            "  --offline  use only the built-in or cached list (it never touches the network)\n"
            "  --refresh  download the newest signed list now (needs the network; the list is\n"
            "             also refreshed in the background at most once a day: pz config sets\n"
            "             no-catalog-refresh, catalog-url and catalog-interval; PZ_OFFLINE=1\n"
            "             stops every refresh, DO_NOT_TRACK=1 or CI the automatic one)\n"
            "  Then: pz pull <id>   (pz pull <id>:<QUANT> to choose a file)\n");
}

/* The flag word `a` into f: 0 when it is one of ours, -1 otherwise. */
static int set_flag(Flags *f, const char *a) {
    int *const slot[] = {&f->all,  &f->json, &f->plain,  &f->offline,
                         &f->help, &f->help, &f->refresh};
    static const char *const word[] = {"--all", "--json", "--plain",  "--offline",
                                       "-h",    "--help", "--refresh"};
    for (size_t k = 0; k < sizeof(word) / sizeof(word[0]); k++) {
        if (strcmp(a, word[k]) != 0) continue;
        *slot[k] = 1;
        return 0;
    }
    return -1;
}

/* Flags that cannot be combined. */
static int flags_conflict(const Flags *f) {
    return (f->refresh && f->offline) || (f->json && f->plain);
}

static int parse_flags(int argc, char **argv, Flags *f) {
    memset(f, 0, sizeof(*f));
    for (int i = 1; i < argc; i++) {
        if (set_flag(f, argv[i]) == 0) continue;
        if (argv[i][0] == '-') return -1;
        size_t used = strlen(f->words);
        if (used + strlen(argv[i]) + 1 > CAT_QUERY_MAX) return -1;
        snprintf(f->words + used, sizeof(f->words) - used, "%s%s", used ? " " : "", argv[i]);
        f->term = f->words;
    }
    return flags_conflict(f) ? -1 : 0;
}

static long long free_ram_bytes(void) {
    return (long long)tn_get_free_ram();
}

static int models_dir_buf(char *dir, size_t n) {
    return pz_models_dir(dir, n) == 0 ? 0 : -1;
}

static int load_or_report(Catalog *c) {
    CatSource src;
    char note[300];
    if (catalog_load(c, &src, note, sizeof(note)) != 0) {
        TN_LOG_ERR("catalog", "%s\n", note);
        return -1;
    }
    if (note[0]) TN_LOG_WRN("catalog", "%s; using the built-in list.\n", note);
    return 0;
}

/* "a, b, c" of the family ids (cut short when it would not fit). */
static void join_family_ids(const Catalog *c, char *buf, size_t n) {
    size_t used = 0;
    buf[0]      = '\0';
    for (int i = 0; i < c->n_families && used + 1 < n; i++)
        used += (size_t)snprintf(buf + used, n - used, "%s%s", i ? ", " : "", c->families[i].id);
}

/* A variant is downloaded when the models folder resolves its repo and quant to a file. */
static int is_downloaded(const CatModel *m, const CatVariant *v, void *ctx) {
    PzModelRef ref;
    char path[PATH_LEN];
    if (pz_model_ref_parse(m->repo, &ref) != 0) return 0;
    snprintf(ref.quant, sizeof(ref.quant), "%s", v->quant);
    return pz_model_resolve_local((const char *)ctx, &ref, path, sizeof(path)) == 0;
}

void pz_catalog_cpu(CatCpu *cpu) {
    memset(cpu, 0, sizeof(*cpu));
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    cpu->x86  = 1;
    cpu->avx2 = tn_cpu_features_detect()->avx2;
#endif
}

void pz_catalog_view_opts(CatViewOpts *o, char *dir, size_t dirn) {
    memset(o, 0, sizeof(*o));
    pz_catalog_cpu(&o->cpu);
    o->color         = tn_color_resolve(TN_COLOR_AUTO, tn_isatty(1), getenv("NO_COLOR"));
    o->free_bytes    = free_ram_bytes();
    o->installed     = models_dir_buf(dir, dirn) == 0 ? is_downloaded : NULL;
    o->installed_ctx = dir;
}

void pz_catalog_host_fill(ApiCatalogHost *h) {
    char exe[CATALOG_HOST_PATH_MAX];
    if (pz_models_dir(h->models_dir, sizeof(h->models_dir)) != 0) h->models_dir[0] = '\0';
    h->installed = is_downloaded;
    pz_catalog_cpu(&h->cpu);
    /* /proc/self/exe names the running binary even after a cd or a PATH lookup; elsewhere the
     * downloads stay off rather than guess a path. */
    if (tn_fs_realpath("/proc/self/exe", exe, sizeof(exe)) == 0)
        snprintf(h->exe, sizeof(h->exe), "%s", exe);
}

static void view_opts(const Flags *f, CatViewOpts *o, char *dir, size_t dirn) {
    pz_catalog_view_opts(o, dir, dirn);
    o->format   = f->json ? CAT_VIEW_JSON : (f->plain ? CAT_VIEW_PLAIN : CAT_VIEW_TREE);
    o->show_all = f->all;
}

/* No family, id or model matches the term: today's message, the nearest ids and the expert path.
 * Exit code 2, as for an unknown family before. */
static int no_match(const Catalog *c, const char *term) {
    char ids[256], near[3][CAT_ID_MAX + 1];
    join_family_ids(c, ids, sizeof(ids));
    TN_LOG_ERR("catalog", "No family named '%s'. Families: %s\n", term, ids);
    int n = catalog_suggest(c, term, near, 3);
    if (n > 0)
        TN_LOG_ERR("catalog", "  Did you mean: %s%s%s%s%s?\n", near[0], n > 1 ? ", " : "",
                   n > 1 ? near[1] : "", n > 2 ? ", " : "", n > 2 ? near[2] : "");
    TN_LOG_ERR("catalog",
               "  A model that is not in the catalogue: pz pull <owner>/<repo>[:<quant>]\n");
    return 2;
}

static int print_rows(const Catalog *c, const CatViewOpts *o, const char *count_term) {
    static const int max = ROWS_MAX;
    CatRow *rows         = (CatRow *)calloc((size_t)max, sizeof(CatRow));
    CatHidden hidden;
    if (!rows) return 1;
    int n = catalog_view_rows(c, o, rows, max, &hidden);
    if (count_term && o->format == CAT_VIEW_TREE)
        printf("%d of %d models match '%s'.\n\n", n, catalog_count_matches(c, NULL), count_term);
    if (count_term && n == 1 && o->format == CAT_VIEW_TREE)
        catalog_view_card(o, &rows[0], stdout);
    else
        catalog_view_print(o, rows, n, &hidden, stdout);
    free(rows);
    return 0;
}

/* `pz catalog TERM`: a family lists it (today's output), an id shows its card, other words list
 * the models matching every word (count first; one hit is its card). */
static int list_term(const Catalog *c, const Flags *f, CatViewOpts *o) {
    const CatModel *m = catalog_find_model(c, f->term, NULL);
    if (catalog_find_family(c, f->term)) {
        o->family = f->term;
        return print_rows(c, o, NULL);
    }
    o->show_all = 1; /* a search names what it wants: nothing is hidden */
    if (m) {
        o->query = m->id;
        if (o->format != CAT_VIEW_TREE) return print_rows(c, o, NULL);
        CatRow rows[16];
        CatHidden hidden;
        int n = catalog_view_rows(c, o, rows, 16, &hidden);
        for (int i = 0; i < n; i++)
            if (rows[i].model == m) catalog_view_card(o, &rows[i], stdout);
        return 0;
    }
    if (catalog_count_matches(c, f->term) == 0) return no_match(c, f->term);
    o->query = f->term;
    return print_rows(c, o, f->term);
}

static int list_models(const Flags *f) {
    Catalog c;
    CatViewOpts o;
    char dir[PATH_LEN];
    if (load_or_report(&c) != 0) return 1;
    view_opts(f, &o, dir, sizeof(dir));
    int rc = f->term ? list_term(&c, f, &o) : print_rows(&c, &o, NULL);
    catalog_free(&c);
    return rc;
}

/* This run's refresh settings: the config file and PZ_* environment, then the subcommand's own
 * flags (--offline also keeps the background refresh from running). */
static void run_settings(const Flags *f, PzCatalogSettings *s, char *urlbuf, size_t urln) {
    pz_catalog_settings_from_config(s, urlbuf, urln);
    if (f->offline) s->refresh_off = 1;
}

/* The listing first, then (when it is due) the background refresh, which the process waits for so
 * a short-lived `pz catalog` does not exit under it. The next run sees the new list. */
static int list_and_refresh(const Flags *f, const PzCatalogSettings *s) {
    int rc             = list_models(f);
    CatRefreshJob *job = f->refresh ? NULL : pz_catalog_refresh_lazy_job(s);
    catalog_refresh_wait(job);
    return rc;
}

int pz_catalog_command(int argc, char **argv) {
    Flags f;
    if (parse_flags(argc, argv, &f) != 0) {
        TN_LOG_ERR("catalog", "usage: pz catalog [TERM] [--all] [--json] [--plain] "
                              "[--offline] [--refresh] (see pz catalog --help)\n");
        return 2;
    }
    if (f.help) {
        usage(stdout);
        return 0;
    }
    PzCatalogSettings s;
    char url[300];
    run_settings(&f, &s, url, sizeof(url));
    if (f.refresh && pz_catalog_refresh_now(&s, stdout) != 0) return 1;
    return list_and_refresh(&f, &s);
}

typedef struct {
    PzModelRef ref;
    const CatModel *model;
    const CatVariant *variant;
    CatFitResult fit;
} Pick;

static void say_available(const CatModel *m, const char *asked) {
    char list[256];
    size_t used = 0;
    list[0]     = '\0';
    for (int i = 0; i < m->n_variants && used + 1 < sizeof(list); i++)
        used += (size_t)snprintf(list + used, sizeof(list) - used, "%s%s", i ? " " : "",
                                 m->variants[i].quant);
    TN_LOG_ERR("pull", "%s has no file '%s'. Available: %s\n", m->id, asked, list);
}

/* `id` or `id:QUANT` against the catalogue: 0 picked, 1 not a catalogue id, -1 refused. */
static int resolve_id(const Catalog *c, const char *arg, Pick *p) {
    char id[CAT_ID_MAX + 2];
    const char *colon = strchr(arg, ':');
    size_t idn        = colon ? (size_t)(colon - arg) : strlen(arg);
    if (idn == 0 || idn > CAT_ID_MAX) return 1;
    memcpy(id, arg, idn);
    id[idn]  = '\0';
    p->model = catalog_find_model(c, id, NULL);
    if (!p->model) return 1;
    long long free_b = free_ram_bytes();
    if (colon) {
        p->variant = catalog_find_variant(p->model, colon + 1);
        if (!p->variant) {
            say_available(p->model, colon + 1);
            return -1;
        }
    } else {
        p->variant = &p->model->variants[catalog_recommend(p->model, free_b)];
    }
    p->fit = catalog_fit(p->variant, free_b);
    if (pz_model_ref_parse(p->model->repo, &p->ref) != 0) return -1;
    snprintf(p->ref.quant, sizeof(p->ref.quant), "%s", p->variant->quant);
    return 0;
}

static void say_pick(const Pick *p, FILE *out) {
    char size[24], need[24], have[24];
    catalog_fmt_size(p->variant->bytes, size, sizeof(size));
    catalog_fmt_size(p->fit.need_bytes, need, sizeof(need));
    catalog_fmt_size(p->fit.free_bytes, have, sizeof(have));
    fprintf(out, "  %s -> %s/%s:%s (%s)\n", p->model->id, p->ref.owner, p->ref.repo, p->ref.quant,
            size);
    if (p->fit.state == CAT_FIT_TOO_LARGE || p->fit.state == CAT_FIT_TIGHT)
        fprintf(out, "  Note: %s for this machine (needs about %s, %s free).\n",
                catalog_fit_name(p->fit.state), need, have);
    CatCpu cpu;
    pz_catalog_cpu(&cpu);
    CatCpuFit cf = catalog_cpu_fit(p->variant->quant, &cpu);
    if (cf != CAT_CPU_RUNS) fprintf(out, "  Note: this file %s.\n", catalog_cpu_sentence(cf));
}

static void pull_opts(PzPullOpts *o, char *dir, size_t n) {
    const char *e;
    memset(o, 0, sizeof(*o));
    o->models_dir = models_dir_buf(dir, n) == 0 ? dir : NULL;
    e             = getenv("PZ_HF_ENDPOINT");
    if (!e || !*e) e = getenv("HF_ENDPOINT");
    o->endpoint = (e && *e) ? e : NULL;
    e           = getenv("HF_TOKEN");
    o->token    = (e && *e) ? e : NULL;
}

/* owner/repo[:quant] (pin == NULL: the expert path, the hub's listing and main) or a catalogue
 * file (pinned revision and checksum, no listing). */
static int pull_ref(const PzModelRef *ref, const PzPinnedFile *pin, FILE *out, char *path,
                    size_t n) {
    PzPullOpts o;
    char dir[PATH_LEN];
    pull_opts(&o, dir, sizeof(dir));
    if (!o.models_dir) {
        TN_LOG_ERR("pull", "Cannot find a home folder to keep models in.\n");
        return -1;
    }
    int rc =
        pin ? pz_pull_pinned(&o, ref, pin, out, path, n) : pz_pull_model(&o, ref, out, path, n);
    return rc == 0 ? 0 : -1;
}

static void pin_of(const Pick *p, PzPinnedFile *pin) {
    pin->revision = p->model->revision[0] ? p->model->revision : "main";
    pin->file     = p->variant->file;
    pin->sha256   = p->variant->sha256;
    pin->bytes    = p->variant->bytes;
}

int pz_catalog_pull_arg(const char *arg, FILE *out, char *path, size_t n) {
    PzModelRef ref;
    if (strchr(arg, '/')) {
        if (pz_model_ref_parse(arg, &ref) != 0) return 1;
        return pull_ref(&ref, NULL, out, path, n);
    }
    Catalog c;
    Pick p;
    if (load_or_report(&c) != 0) return -1;
    int rc = resolve_id(&c, arg, &p);
    if (rc == 0) {
        PzPinnedFile pin;
        say_pick(&p, out);
        pin_of(&p, &pin);
        rc = pull_ref(&p.ref, &pin, out, path, n);
    }
    catalog_free(&c);
    return rc;
}

int pz_catalog_pull_main(int argc, char **argv, int *rc) {
    tn_fs_stat_t st;
    if (argc != 2 || argv[1][0] == '-' || strchr(argv[1], '/')) return 0;
    if (tn_fs_stat(argv[1], &st) == 0 && st.is_file) return 0;
    char path[PATH_LEN];
    int r = pz_catalog_pull_arg(argv[1], stdout, path, sizeof(path));
    if (r == 1) return 0;
    *rc = r == 0 ? 0 : 1;
    return 1;
}
