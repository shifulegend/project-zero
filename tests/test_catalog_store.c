/*
 * tests/test_catalog_store.c — where the catalogue comes from: the $PZ_CATALOG file, else the
 * list embedded in the binary.
 * Also guards the snapshot itself: it must parse and hold the families the docs promise.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "catalog/catalog_store.h"
#include "catalog_fixture.h"

static char g_dir[256];

static void write_file(const char *name, const char *text) {
    char path[400];
    snprintf(path, sizeof(path), "%s/%s", g_dir, name);
    FILE *f = fopen(path, "wb");
    if (f) {
        fputs(text, f);
        fclose(f);
    }
}

static void path_of(const char *name, char *out, size_t n) {
    snprintf(out, n, "%s/%s", g_dir, name);
}

static void test_snapshot_is_valid(void) {
    Catalog c;
    CatSource src;
    char note[200];
    CatStoreEnv env;
    memset(&env, 0, sizeof(env));
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, note);
    TEST_ASSERT(src == CAT_FROM_SNAPSHOT, "no override: the built-in list");
    TEST_ASSERT(strcmp(catalog_source_name(src), "built-in") == 0, "its name");
    /* The family ids come from the generated catalogue; pin only what must always be there. */
    TEST_ASSERT(c.n_families >= 4, "the snapshot holds at least four families");
    TEST_ASSERT(catalog_find_family(&c, "smollm2") != NULL, "the SmolLM2 family");
    for (int i = 0; i < c.n_families; i++)
        for (int j = 0; j < c.families[i].n_models; j++) {
            const CatModel *m = &c.families[i].models[j];
            TEST_ASSERT(m->n_variants > 0 && m->license_spdx[0], m->id);
        }
    catalog_free(&c);
}

static void test_override_wins_and_fails_closed(void) {
    Catalog c;
    CatSource src;
    char note[300], ov[400], bad[400];
    write_file("override.json", FIXTURE_JSON);
    path_of("override.json", ov, sizeof(ov));
    CatStoreEnv env = {ov};
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, note);
    TEST_ASSERT(src == CAT_FROM_OVERRIDE && c.n_families == 2, "the override file is used");
    TEST_ASSERT(strcmp(catalog_source_name(src), "override") == 0, "its name");
    catalog_free(&c);

    write_file("bad.json", "{\"schema\":2}");
    path_of("bad.json", bad, sizeof(bad));
    env.override_path = bad;
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) != 0, "invalid override");
    TEST_ASSERT(strstr(note, "PZ_CATALOG") && strstr(note, "schema"), "names the variable");
    TEST_ASSERT(c.n_families == 0, "and returns nothing (no silent fallback)");
    env.override_path = "/nonexistent/catalog.json";
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) != 0, "missing override");
    env.override_path = "";
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, "empty = not set");
    catalog_free(&c);
}

int main(void) {
    snprintf(g_dir, sizeof(g_dir), "/tmp/pz_catalog_store_XXXXXX");
    if (!mkdtemp(g_dir)) return 1;
    RUN_TEST(test_snapshot_is_valid);
    RUN_TEST(test_override_wins_and_fails_closed);
    char cmd[400];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", g_dir);
    if (system(cmd) != 0) printf("  (could not remove %s)\n", g_dir);
    TEST_SUMMARY();
}
