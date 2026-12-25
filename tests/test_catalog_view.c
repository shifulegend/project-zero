/*
 * tests/test_catalog_view.c — the catalogue listing over the fixture manifest with fixed RAM and a
 * stand-in for the models folder: which models are shown or hidden, the installed marker (the
 * CLI answers it from the models folder through a callback), and the exact text of the plain,
 * JSON and tree renderings (the golden is the text itself, not a hash of memory).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "catalog/catalog_view.h"
#include "catalog_fixture.h"

#define FREE_BYTES 8000000000LL /* alpha-big (9 GB) is too large for this "machine" */

static Catalog g_cat;
static int g_have_big; /* alpha-big's file is "downloaded" */

/* The CLI answers this from the models folder; here a fixed set stands in for it. */
static int downloaded(const CatModel *m, const CatVariant *v, void *ctx) {
    (void)ctx;
    if (strcmp(m->id, "alpha-small") == 0) return strcmp(v->quant, "Q4_K_M") == 0;
    return g_have_big && strcmp(m->id, "alpha-big") == 0;
}

static CatViewOpts opts(CatViewFormat fmt) {
    CatViewOpts o;
    memset(&o, 0, sizeof(o));
    o.format     = fmt;
    o.free_bytes = FREE_BYTES;
    o.installed  = downloaded;
    return o;
}

/* Renders into a string (static buffer: the tests run one after another). */
static const char *render(const CatViewOpts *o) {
    static char text[8192];
    CatRow rows[16];
    CatHidden hidden;
    int n      = catalog_view_rows(&g_cat, o, rows, 16, &hidden);
    FILE *f    = tmpfile();
    size_t got = 0;
    if (f) {
        catalog_view_print(o, rows, n, &hidden, f);
        rewind(f);
        got = fread(text, 1, sizeof(text) - 1, f);
        fclose(f);
    }
    text[got] = '\0';
    return text;
}

static void test_rows(void) {
    CatRow rows[16];
    CatHidden hidden;
    CatViewOpts o = opts(CAT_VIEW_PLAIN);
    int n         = catalog_view_rows(&g_cat, &o, rows, 16, &hidden);
    TEST_ASSERT_EQ(n, 2, "alpha-big is too large and hidden");
    TEST_ASSERT_EQ(hidden.too_large, 1, "one hidden");
    TEST_ASSERT(strcmp(rows[0].model->id, "alpha-small") == 0, "catalogue order");
    TEST_ASSERT_EQ(rows[0].variant, 1, "Q8_0 is the largest that fits and not close to Q4_K_M");
    TEST_ASSERT(rows[0].fit.state == CAT_FIT_FITS, "fits");
    TEST_ASSERT_EQ(rows[0].installed, 0, "the Q4_K_M file is in the models folder");
    TEST_ASSERT_EQ(rows[1].installed, -1, "beta-one is not");
    o.show_all = 1;
    n          = catalog_view_rows(&g_cat, &o, rows, 16, &hidden);
    TEST_ASSERT(n == 3 && hidden.too_large == 0, "--all shows the large one");
    TEST_ASSERT(rows[1].fit.state == CAT_FIT_TOO_LARGE, "and marks it");
    o.family = "BETA";
    n        = catalog_view_rows(&g_cat, &o, rows, 16, &hidden);
    TEST_ASSERT(n == 1 && strcmp(rows[0].model->id, "beta-one") == 0, "family filter");
    o.family = "nosuch";
    TEST_ASSERT_EQ(catalog_view_rows(&g_cat, &o, rows, 16, &hidden), 0, "unknown family");
    o           = opts(CAT_VIEW_PLAIN);
    o.installed = NULL;
    catalog_view_rows(&g_cat, &o, rows, 16, &hidden);
    TEST_ASSERT_EQ(rows[0].installed, -1, "no installed test: nothing is marked");
    o.free_bytes = 0;
    n            = catalog_view_rows(&g_cat, &o, rows, 16, &hidden);
    TEST_ASSERT(n == 3 && rows[0].fit.state == CAT_FIT_UNKNOWN, "unknown RAM hides nothing");
    TEST_ASSERT_EQ(rows[0].variant, 0, "and recommends the curator's variant");
}

static void test_installed_too_large_is_shown(void) {
    g_have_big = 1;
    CatRow rows[16];
    CatHidden hidden;
    CatViewOpts o = opts(CAT_VIEW_PLAIN);
    int n         = catalog_view_rows(&g_cat, &o, rows, 16, &hidden);
    TEST_ASSERT(n == 3 && hidden.too_large == 0, "a downloaded model is never hidden");
    g_have_big = 0;
}

static void test_plain_golden(void) {
    CatViewOpts o = opts(CAT_VIEW_PLAIN);
    const char *want =
        "alpha-small\talpha\t1700000000\tQ8_0\t1700000000\tfits\t2180935456\t8000000000\tyes\t"
        "mit\ttested\tacme/alpha-GGUF:Q8_0\n"
        "beta-one\tbeta\t500000000\ti2_s\t500000000\tfits\t830935456\t8000000000\tno\tmit\t"
        "unknown\tacme/beta-GGUF:i2_s\n";
    TEST_ASSERT(strcmp(render(&o), want) == 0, render(&o));
}

static void test_json_golden(void) {
    CatViewOpts o = opts(CAT_VIEW_JSON);
    o.family      = "beta";
    const char *want =
        "{\"free_bytes\":8000000000,\"models\":[{\"id\":\"beta-one\",\"family\":\"beta\","
        "\"name\":\"Beta One\",\"repo\":\"acme/beta-GGUF\",\"license\":\"mit\","
        "\"support\":\"unknown\",\"params\":500000000,\"context_length\":0,\"gated\":false,"
        "\"installed\":false,\"fit\":{\"state\":\"fits\",\"need_bytes\":830935456},"
        "\"variants\":[{\"quant\":\"i2_s\",\"file\":\"ggml-model-i2_s.gguf\",\"bytes\":500000000,"
        "\"sha256\":\"" HEX64B "\",\"recommended\":true,\"installed\":false}]}]}\n";
    TEST_ASSERT(strcmp(render(&o), want) == 0, render(&o));
}

static void test_tree_golden(void) {
    CatViewOpts o = opts(CAT_VIEW_TREE);
    o.numbered    = 1;
    const char *want =
        "Alpha - Acme\n"
        "  Small and big.\n"
        "  `- 1) alpha-small Alpha Small  [installed: Q4_K_M]\n"
        "      1.7B params | Q8_0 | 1.7 GB | fits: needs about 2.2 GB of 8.0 GB free\n"
        "      mit | tested\n"
        "      other files: Q4_K_M (pz pull alpha-small:<QUANT>)\n"
        "\n"
        "Beta\n"
        "  `- 2) beta-one Beta One\n"
        "      500M params | i2_s | 500 MB | fits: needs about 831 MB of 8.0 GB free\n"
        "      mit | unknown\n"
        "\n"
        "Hidden: 1 too large for this machine (pz catalog --all shows them).\n";
    TEST_ASSERT(strcmp(render(&o), want) == 0, render(&o));
    o.numbered = 0;
    TEST_ASSERT(strstr(render(&o), "Download one with: pz pull <id>   (e.g. pz pull alpha-small)"),
                "unnumbered output ends with the pull hint");
    TEST_ASSERT(strstr(render(&o), "`- alpha-small Alpha Small"), "and has no numbers");
}

static void test_color(void) {
    CatViewOpts o = opts(CAT_VIEW_TREE);
    TEST_ASSERT(strchr(render(&o), '\x1b') == NULL, "no colour unless asked");
    o.color       = 1;
    const char *t = render(&o);
    TEST_ASSERT(strstr(t, "\x1b[32m") && strstr(t, "fits"), "fit repeats in green");
    o.format = CAT_VIEW_PLAIN;
    TEST_ASSERT(strchr(render(&o), '\x1b') == NULL, "plain never has colour");
    o.format = CAT_VIEW_JSON;
    TEST_ASSERT(strchr(render(&o), '\x1b') == NULL, "JSON never has colour");
}

static void test_formatters(void) {
    char b[32];
    catalog_fmt_params(1700000000LL, b, sizeof(b));
    TEST_ASSERT(strcmp(b, "1.7B") == 0, b);
    catalog_fmt_params(135000000LL, b, sizeof(b));
    TEST_ASSERT(strcmp(b, "135M") == 0, b);
    catalog_fmt_params(0, b, sizeof(b));
    TEST_ASSERT(strcmp(b, "?") == 0, b);
    catalog_fmt_size(1055609824LL, b, sizeof(b));
    TEST_ASSERT(strcmp(b, "1.1 GB") == 0, b);
    catalog_fmt_size(105454432LL, b, sizeof(b));
    TEST_ASSERT(strcmp(b, "105 MB") == 0, b);
}

/* Issue #150: processor fit is its own fact. With no AVX2 on x86 the k-quant rows are hidden with
 * their own count and the ternary row says it is slower; with AVX2 nothing changes. */
static void test_cpu_no_avx2(void) {
    CatViewOpts o = opts(CAT_VIEW_TREE);
    CatRow rows[16];
    CatHidden hidden;
    o.cpu.x86 = 1;
    int n     = catalog_view_rows(&g_cat, &o, rows, 16, &hidden);
    TEST_ASSERT(n == 2 && strcmp(rows[1].model->id, "beta-one") == 0,
                "the downloaded k-quant row and the ternary row");
    TEST_ASSERT_EQ(hidden.cpu, 1, "alpha-big needs AVX2 and is hidden for that reason");
    TEST_ASSERT_EQ(hidden.too_large, 0, "not counted twice");
    TEST_ASSERT_EQ(rows[0].cpu, CAT_CPU_WONT, "a downloaded file that will not run is still shown");
    TEST_ASSERT_EQ(rows[1].cpu, CAT_CPU_SLOW, "i2_s runs without AVX2, slower");
    const char *t = render(&o);
    TEST_ASSERT(strstr(t, "runs here, but much slower without AVX2") != NULL, t);
    TEST_ASSERT(strstr(t, "will not run here: needs a processor with AVX2") != NULL, t);
    TEST_ASSERT(strstr(t, "Hidden: 1 need AVX2") != NULL, t);
    o.show_all = 1;
    n          = catalog_view_rows(&g_cat, &o, rows, 16, &hidden);
    TEST_ASSERT(n == 3 && hidden.cpu == 0, "--all shows them");
    CatViewOpts with = opts(CAT_VIEW_TREE), without = opts(CAT_VIEW_TREE);
    with.cpu.x86     = 1;
    with.cpu.avx2    = 1;
    char a[8192];
    snprintf(a, sizeof a, "%s", render(&with));
    TEST_ASSERT(strcmp(a, render(&without)) == 0, "with AVX2 the tree is the one without a check");
}

int main(void) {
    char err[100];
    if (catalog_parse(FIXTURE_JSON, &g_cat, err, sizeof(err)) != 0) return 1;
    RUN_TEST(test_rows);
    RUN_TEST(test_installed_too_large_is_shown);
    RUN_TEST(test_cpu_no_avx2);
    RUN_TEST(test_plain_golden);
    RUN_TEST(test_json_golden);
    RUN_TEST(test_tree_golden);
    RUN_TEST(test_color);
    RUN_TEST(test_formatters);
    catalog_free(&g_cat);
    TEST_SUMMARY();
}
