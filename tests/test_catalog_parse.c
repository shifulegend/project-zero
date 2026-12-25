/*
 * tests/test_catalog_parse.c — catalog_parse: a valid manifest, and every class of malformed one
 * (JSON, schema, ids, repos, file names, checksums, sizes, URLs, duplicates, limits) must be
 * refused with a reason that names the field. Each row of the table damages the valid fixture in
 * one place, so a row passing means that one check exists.
 */
#include <string.h>

#include "json/json_dom.h"
#include "catalog/catalog.h"
#include "catalog_fixture.h"

static void check_model_fields(const CatModel *m) {
    TEST_ASSERT(m && strcmp(m->repo, "acme/alpha-GGUF") == 0, "repo");
    TEST_ASSERT(m && m->params == 1700000000LL && m->context_length == 4096, "numbers");
    TEST_ASSERT(m && m->support == CAT_SUPPORT_TESTED && !m->gated, "support, gated");
    TEST_ASSERT(m && strcmp(m->license_url, "https://example.org/mit") == 0, "license url");
    TEST_ASSERT(m && m->n_variants == 2 && m->variants[0].recommended, "variants");
    TEST_ASSERT(m && catalog_find_variant(m, "q8_0") == &m->variants[1], "variant by quant");
}

static void test_valid(void) {
    Catalog c;
    char err[200];
    TEST_ASSERT(catalog_parse(FIXTURE_JSON, &c, err, sizeof(err)) == 0, err);
    TEST_ASSERT_EQ(c.schema, 1, "schema");
    TEST_ASSERT_EQ(c.version, 3, "catalog_version");
    TEST_ASSERT_EQ(c.n_families, 2, "families");
    TEST_ASSERT_EQ(c.families[0].n_models, 2, "alpha models");
    const CatFamily *fam = NULL;
    const CatModel *m    = catalog_find_model(&c, "alpha-small", &fam);
    TEST_ASSERT(m && fam == &c.families[0], "find_model gives the model and its family");
    check_model_fields(m);
    TEST_ASSERT(catalog_find_model(&c, "nope", NULL) == NULL, "unknown id");
    TEST_ASSERT(catalog_find_family(&c, "BETA") == &c.families[1], "family is case-insensitive");
    catalog_free(&c);
}

static void test_forward_compatible_extras(void) {
    Catalog c;
    char err[200];
    char *t = fx_replace(FIXTURE_JSON, "\"schema\":1,", "\"schema\":1,\"future\":{\"a\":[1]},");
    TEST_ASSERT(t && catalog_parse(t, &c, err, sizeof(err)) == 0, "an unknown member is ignored");
    catalog_free(&c);
    free(t);
}

typedef struct {
    const char *from, *to, *reason; /* damage; the error must contain `reason` */
} Bad;

static const Bad k_bad[] = {
    /* schema and header */
    {"\"schema\":1", "\"schema\":2", "schema"},
    {"\"schema\":1", "\"schema\":0", "schema"},
    {"\"schema\":1", "\"schema\":\"1\"", "schema"},
    {"\"schema\":1", "\"schema\":1.5", "schema"},
    {"\"schema\":1,", "", "schema"},
    {"\"catalog_version\":3", "\"catalog_version\":0", "catalog_version"},
    {"\"catalog_version\":3,", "", "catalog_version"},
    {"\"generated_at\":\"2026-12-25T00:00:00Z\"", "\"generated_at\":\"yesterday\"", "generated_at"},
    {"\"expires_at\":\"2027-01-25T00:00:00Z\"", "\"expires_at\":\"2027-13-25T00:00:00Z\"",
     "expires_at"},
    /* structure */
    {"\"families\":[", "\"families\":{},\"x\":[", "families"},
    {"\"models\":[{\"id\":\"beta-one\"", "\"models\":[],\"zz\":[{\"id\":\"beta-one\"", "models"},
    {"\"variants\":[{\"quant\":\"i2_s\"", "\"variants\":[],\"zz\":[{\"quant\":\"i2_s\"",
     "variants"},
    {"\"name\":\"Beta One\",", "", "name"},
    {"\"license\":{\"spdx\":\"mit\"},\"support\":\"unknown\"", "\"support\":\"unknown\"",
     "license"},
    {"\"source\":{\"repo\":\"acme/beta-GGUF\"}", "\"source\":\"acme/beta-GGUF\"", "source"},
    /* ids */
    {"\"id\":\"beta-one\"", "\"id\":\"Beta-One\"", "id"},
    {"\"id\":\"beta-one\"", "\"id\":\"../beta\"", "id"},
    {"\"id\":\"beta-one\"", "\"id\":\"a/b\"", "id"},
    {"\"id\":\"beta-one\"", "\"id\":\"\"", "id"},
    {"\"id\":\"beta-one\"", "\"id\":\"-beta\"", "id"},
    {"\"id\":\"beta-one\"", "\"id\":\"beta one\"", "id"},
    {"\"id\":\"beta-one\"", "\"id\":\"alpha-small\"", "two models"},
    {"\"id\":\"beta\",", "\"id\":\"alpha\",", "two families"},
    /* text */
    {"\"name\":\"Beta One\"", "\"name\":\"Beta\\u0001One\"", "name"},
    {"\"name\":\"Beta One\"", "\"name\":\"Beta\\nOne\"", "name"},
    {"\"name\":\"Beta One\"", "\"name\":12", "name"},
    /* repo */
    {"acme/beta-GGUF", "../beta-GGUF", "repo"},
    {"acme/beta-GGUF", "acme/beta/GGUF", "repo"},
    {"acme/beta-GGUF", "acme/beta-GGUF:Q4_K_M", "repo"},
    {"acme/beta-GGUF", "beta-GGUF", "repo"},
    {"acme/beta-GGUF", "https://huggingface.co/acme/beta", "repo"},
    {"acme/beta-GGUF", "acme/.hidden", "repo"},
    /* files and quants */
    {"ggml-model-i2_s.gguf", "../ggml-model-i2_s.gguf", "file"},
    {"ggml-model-i2_s.gguf", "sub/ggml-model-i2_s.gguf", "file"},
    {"ggml-model-i2_s.gguf", ".ggml-model-i2_s.gguf", "file"},
    {"ggml-model-i2_s.gguf", "ggml-model-i2_s.bin", "file"},
    {"ggml-model-i2_s.gguf", "mmproj-i2_s.gguf", "file"},
    {"ggml-model-i2_s.gguf", "m-i2_s-00001-of-00002.gguf", "file"},
    {"ggml-model-i2_s.gguf", "ggml-model-Q8_0.gguf", "carry the quant"},
    {"\"quant\":\"i2_s\"", "\"quant\":\"i2/s\"", "quant"},
    {"\"quant\":\"i2_s\"", "\"quant\":\"\"", "quant"},
    {"\"quant\":\"Q8_0\",\"file\":\"alpha-Q8_0.gguf\"",
     "\"quant\":\"q4_k_m\",\"file\":\"alpha-Q4_K_M.gguf\"", "listed twice"},
    {"\"quant\":\"Q8_0\"", "\"quant\":\"Q4_K_M\"", "carry the quant"},
    /* checksum and sizes */
    {"\"sha256\":\"" HEX64B "\"}]}]}]}", "\"sha256\":\"abc\"}]}]}]}", "sha256"},
    {"\"sha256\":\"" HEX64B "\"}]}]}]}", "\"sha256\":\"" HEX64B "0\"}]}]}]}", "sha256"},
    {"\"sha256\":\"" HEX64B "\"}]}]}]}",
     "\"sha256\":\"FEDCBA9876543210fedcba9876543210fedcba9876543210fedcba9876543210\"}]}]}]}",
     "sha256"},
    {"\"sha256\":\"" HEX64B "\"}]}]}]}",
     "\"sha256\":\"gedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210\"}]}]}]}",
     "sha256"},
    {"\"bytes\":500000000", "\"bytes\":0", "bytes"},
    {"\"bytes\":500000000", "\"bytes\":-5", "bytes"},
    {"\"bytes\":500000000", "\"bytes\":1.5", "bytes"},
    {"\"bytes\":500000000", "\"bytes\":\"500000000\"", "bytes"},
    {"\"bytes\":500000000", "\"bytes\":99999999999999999999", "bytes"},
    {"\"bytes\":500000000", "\"bytes\":4398046511105", "bytes"},
    {"\"bytes\":500000000,", "", "bytes"},
    {"\"bytes\":500000000", "\"bytes\":500000000,\"min_ram_gb\":-1", "min_ram_gb"},
    {"\"params\":500000000", "\"params\":-1", "params"},
    {"\"params\":500000000", "\"params\":\"big\"", "params"},
    /* URLs: https only, no spaces */
    {"\"url\":\"https://example.org/mit\"", "\"url\":\"http://example.org/mit\"", "url"},
    {"\"url\":\"https://example.org/mit\"", "\"url\":\"javascript:alert(1)\"", "url"},
    {"\"url\":\"https://example.org/mit\"", "\"url\":\"file:///etc/passwd\"", "url"},
    {"\"url\":\"https://example.org/mit\"", "\"url\":\"ftp://example.org/x\"", "url"},
    {"\"url\":\"https://example.org/mit\"", "\"url\":\"https://\"", "url"},
    {"\"url\":\"https://example.org/mit\"", "\"url\":\"https://exa mple.org\"", "url"},
    {"\"url\":\"https://example.org/mit\"", "\"url\":\"//example.org/mit\"", "url"},
    {"\"url\":\"https://example.org/mit\"", "\"url\":\"https://e.org/\\u0007\"", "url"},
    /* enums and flags */
    {"\"support\":\"tested\"", "\"support\":\"great\"", "support"},
    {"\"support\":\"tested\"", "\"support\":true", "support"},
    {"\"gated\":false", "\"gated\":\"no\"", "gated"},
    {"\"tags\":[\"chat\"]", "\"tags\":[\"Chat Now\"]", "tags"},
    {"\"tags\":[\"chat\"]", "\"tags\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\",\"i\"]",
     "tags"},
    {"\"revision\":\"main\"", "\"revision\":\"a b\"", "revision"},
};

static void test_malformed_table(void) {
    for (size_t i = 0; i < sizeof(k_bad) / sizeof(k_bad[0]); i++) {
        const Bad *b = &k_bad[i];
        char *t      = fx_replace(FIXTURE_JSON, b->from, b->to);
        char err[200], label[300];
        Catalog c;
        snprintf(label, sizeof(label), "row %zu is applied to the fixture (%s)", i, b->from);
        TEST_ASSERT(t != NULL, label);
        if (!t) continue;
        int rc = catalog_parse(t, &c, err, sizeof(err));
        snprintf(label, sizeof(label), "row %zu (%s -> %s) is refused", i, b->from, b->to);
        TEST_ASSERT(rc != 0, label);
        snprintf(label, sizeof(label), "row %zu error names '%s': %s", i, b->reason, err);
        TEST_ASSERT(rc == 0 || strstr(err, b->reason) != NULL, label);
        TEST_ASSERT(rc == 0 || (c.n_families == 0 && c.families == NULL),
                    "a failed parse is empty");
        if (rc == 0) catalog_free(&c);
        free(t);
    }
}

static void test_not_json_and_limits(void) {
    Catalog c;
    char err[200];
    TEST_ASSERT(catalog_parse("", &c, err, sizeof(err)) != 0, "empty text");
    TEST_ASSERT(catalog_parse(NULL, &c, err, sizeof(err)) != 0, "NULL text");
    TEST_ASSERT(catalog_parse("not json", &c, err, sizeof(err)) != 0, "not JSON");
    TEST_ASSERT(catalog_parse("[]", &c, err, sizeof(err)) != 0, "an array at the top");
    TEST_ASSERT(catalog_parse("{\"schema\":1", &c, err, sizeof(err)) != 0, "truncated");
    char half[256];
    snprintf(half, sizeof(half), "%.60s", FIXTURE_JSON);
    TEST_ASSERT(catalog_parse(half, &c, err, sizeof(err)) != 0, "cut in the middle");

    /* Oversize: a valid manifest followed by whitespace past the 4 MiB cap. */
    size_t big = CAT_MAX_BYTES + 16, head = strlen(FIXTURE_JSON);
    char *huge = (char *)malloc(big + 1);
    if (huge) {
        memset(huge, ' ', big);
        memcpy(huge, FIXTURE_JSON, head);
        huge[big] = '\0';
        TEST_ASSERT(catalog_parse(huge, &c, err, sizeof(err)) != 0, "over 4 MiB is refused");
        TEST_ASSERT(strstr(err, "4 MiB") != NULL, "and says why");
        huge[CAT_MAX_BYTES] = '\0';
        TEST_ASSERT(catalog_parse(huge, &c, err, sizeof(err)) == 0, "exactly 4 MiB is accepted");
        catalog_free(&c);
        free(huge);
    }

    /* Nesting past the JSON depth limit. */
    char deep[200];
    memset(deep, '[', 100);
    deep[100] = '\0';
    TEST_ASSERT(catalog_parse(deep, &c, err, sizeof(err)) != 0, "deep nesting");
    TEST_ASSERT(catalog_parse(FIXTURE_JSON, &c, NULL, 0) == 0, "a NULL error buffer is fine");
    catalog_free(&c);
}

/* A manifest of `nf` families x `nm` one-variant models, built in memory. */
static char *big_manifest(int nf, int nm) {
    size_t cap = (size_t)nf * nm * 512 + 1024;
    char *t = (char *)malloc(cap), *p = t;
    if (!t) return NULL;
    p += sprintf(p, "{\"schema\":1,\"catalog_version\":9,\"generated_at\":\"2026-12-25T00:00:00Z\","
                    "\"expires_at\":\"2027-01-25T00:00:00Z\",\"families\":[");
    for (int f = 0; f < nf; f++) {
        p += sprintf(p, "%s{\"id\":\"f%d\",\"name\":\"F%d\",\"models\":[", f ? "," : "", f, f);
        for (int m = 0; m < nm; m++)
            p += sprintf(p,
                         "%s{\"id\":\"m%d-%d\",\"name\":\"M\",\"params\":1,"
                         "\"license\":{\"spdx\":\"mit\"},\"support\":\"unknown\","
                         "\"source\":{\"repo\":\"a/b\"},\"variants\":[{\"quant\":\"Q4_K_M\","
                         "\"file\":\"x-Q4_K_M.gguf\",\"bytes\":1,\"sha256\":\"" HEX64A "\"}]}",
                         m ? "," : "", f, m);
        p += sprintf(p, "]}");
    }
    sprintf(p, "]}");
    return t;
}

/* The generic JSON tree stops at 8192 nodes; the catalogue parser raises that for itself. */
static void test_more_nodes_than_the_default_cap(void) {
    Catalog c;
    char err[200];
    char *t = big_manifest(16, 64);
    TEST_ASSERT(t != NULL, "built");
    JsonNode *dom = t ? jd_parse(t) : NULL;
    TEST_ASSERT(dom == NULL, "the default-capped parser refuses this manifest");
    jd_free(dom);
    TEST_ASSERT(t && catalog_parse(t, &c, err, sizeof(err)) == 0, err);
    TEST_ASSERT_EQ(c.n_families, 16, "all families");
    TEST_ASSERT(c.n_families == 16 && c.families[15].n_models == 64, "all models");
    catalog_free(&c);
    free(t);
}

static void test_long_strings(void) {
    Catalog c;
    char err[200], name[200], from[64], to[300];
    memset(name, 'x', 97);
    name[97] = '\0';
    snprintf(from, sizeof(from), "\"name\":\"Beta One\"");
    snprintf(to, sizeof(to), "\"name\":\"%s\"", name);
    char *t = fx_replace(FIXTURE_JSON, from, to);
    TEST_ASSERT(t && catalog_parse(t, &c, err, sizeof(err)) != 0, "a 97-character name is refused");
    free(t);
    name[96] = '\0';
    snprintf(to, sizeof(to), "\"name\":\"%s\"", name);
    t = fx_replace(FIXTURE_JSON, from, to);
    TEST_ASSERT(t && catalog_parse(t, &c, err, sizeof(err)) == 0, "a 96-character name is fine");
    if (t) catalog_free(&c);
    free(t);
    char id[80];
    memset(id, 'a', 65);
    id[65] = '\0';
    snprintf(to, sizeof(to), "\"id\":\"%s\"", id);
    t = fx_replace(FIXTURE_JSON, "\"id\":\"beta-one\"", to);
    TEST_ASSERT(t && catalog_parse(t, &c, err, sizeof(err)) != 0, "a 65-character id is refused");
    free(t);
}

static void test_stamp(void) {
    TEST_ASSERT_EQ(catalog_stamp_epoch("1970-01-01T00:00:00Z"), 0, "epoch");
    TEST_ASSERT_EQ(catalog_stamp_epoch("2026-12-25T00:00:00Z"), 1798156800LL, "2026-12-25");
    TEST_ASSERT_EQ(catalog_stamp_epoch("2027-01-25T00:00:00Z"), 1800835200LL, "2027-01-25");
    TEST_ASSERT_EQ(catalog_stamp_epoch("2000-02-29T23:59:59Z"), 951868799LL, "leap day");
    TEST_ASSERT(catalog_stamp_epoch("2026-12-25 00:00:00Z") < 0, "space instead of T");
    TEST_ASSERT(catalog_stamp_epoch("2026-12-25T00:00:00") < 0, "no Z");
    TEST_ASSERT(catalog_stamp_epoch("2026-12-25T00:00:00+00:00") < 0, "offset form");
    TEST_ASSERT(catalog_stamp_epoch("2026-00-25T00:00:00Z") < 0, "month 0");
    TEST_ASSERT(catalog_stamp_epoch("2026-12-25T24:00:00Z") < 0, "hour 24");
    TEST_ASSERT(catalog_stamp_epoch(NULL) < 0, "NULL");
}

int main(void) {
    RUN_TEST(test_valid);
    RUN_TEST(test_forward_compatible_extras);
    RUN_TEST(test_malformed_table);
    RUN_TEST(test_not_json_and_limits);
    RUN_TEST(test_more_nodes_than_the_default_cap);
    RUN_TEST(test_long_strings);
    RUN_TEST(test_stamp);
    TEST_SUMMARY();
}
