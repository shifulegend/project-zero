/*
 * tests/test_catalog_store.c — where the catalogue comes from: the $PZ_CATALOG file, the user's
 * cache (only when valid, current and not older than the snapshot), then the embedded snapshot.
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
    TEST_ASSERT(src == CAT_FROM_SNAPSHOT, "no override, no cache: the snapshot");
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
    char note[300], ov[400], cache[400];
    write_file("override.json", FIXTURE_JSON);
    write_file("catalog.json", FIXTURE_JSON);
    path_of("override.json", ov, sizeof(ov));
    CatStoreEnv env = {ov, g_dir, 0, 0, NULL, 0};
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, note);
    TEST_ASSERT(src == CAT_FROM_OVERRIDE && c.n_families == 2, "the override file is used");
    TEST_ASSERT(strcmp(catalog_source_name(src), "override") == 0, "its name");
    catalog_free(&c);

    write_file("bad.json", "{\"schema\":2}");
    path_of("bad.json", cache, sizeof(cache));
    env.override_path = cache;
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) != 0, "invalid override");
    TEST_ASSERT(strstr(note, "PZ_CATALOG") && strstr(note, "schema"), "names the variable");
    TEST_ASSERT(c.n_families == 0, "and returns nothing (no silent fallback)");
    env.override_path = "/nonexistent/catalog.json";
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) != 0, "missing override");
    env.override_path = "";
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, "empty = not set");
    catalog_free(&c);
}

static void test_cache_precedence(void) {
    Catalog c;
    CatSource src;
    char note[300];
    write_file("catalog.json", FIXTURE_JSON); /* version 3, expires 2027-01-25 */
    CatStoreEnv env = {NULL, g_dir, 1798156800LL, 0, NULL, 0};
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, note);
    TEST_ASSERT(src == CAT_FROM_CACHE && c.version == 3, "a valid, newer cache beats the snapshot");
    TEST_ASSERT(note[0] == '\0', "silently");
    catalog_free(&c);

    env.now = 1800835200LL; /* the moment it expires */
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, "expired: still loads");
    TEST_ASSERT(src == CAT_FROM_SNAPSHOT && strstr(note, "expired"), "but from the snapshot");
    catalog_free(&c);

    env.now = 0; /* no clock: the expiry check is skipped */
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0 && src == CAT_FROM_CACHE,
                "now = 0 skips expiry");
    catalog_free(&c);
}

static void test_cache_ignored_when_invalid(void) {
    Catalog c;
    CatSource src;
    char note[300];
    CatStoreEnv env = {NULL, g_dir, 1798156800LL, 0, NULL, 0};
    write_file("catalog.json", "{\"schema\":1,\"families\":[]}");
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, "invalid cache");
    TEST_ASSERT(src == CAT_FROM_SNAPSHOT && strstr(note, "ignored"), "is ignored, with a note");
    catalog_free(&c);
    write_file("catalog.json", "not json at all");
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, "garbage cache");
    TEST_ASSERT(src == CAT_FROM_SNAPSHOT, "is ignored");
    catalog_free(&c);
    char path[400];
    path_of("catalog.json", path, sizeof(path));
    remove(path);
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, "no cache file");
    TEST_ASSERT(src == CAT_FROM_SNAPSHOT && note[0] == '\0', "is the normal case, and silent");
    catalog_free(&c);
    env.cache_dir = NULL;
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, "no cache dir");
    catalog_free(&c);
}

static void test_cache_refusal_rules(void) {
    Catalog cache, floor;
    char err[100];
    TEST_ASSERT(catalog_parse(FIXTURE_JSON, &cache, err, sizeof(err)) == 0, err);
    TEST_ASSERT(catalog_parse(FIXTURE_JSON, &floor, err, sizeof(err)) == 0, err);
    TEST_ASSERT(catalog_cache_refusal(&cache, &floor, 1798156800LL) == NULL, "same version is ok");
    floor.version   = 4;
    const char *why = catalog_cache_refusal(&cache, &floor, 1798156800LL);
    TEST_ASSERT(why && strstr(why, "older"), "a version below the snapshot's is refused");
    floor.version = 2;
    TEST_ASSERT(catalog_cache_refusal(&cache, &floor, 1800835199LL) == NULL, "not yet expired");
    why = catalog_cache_refusal(&cache, &floor, 1800835200LL);
    TEST_ASSERT(why && strcmp(why, "expired") == 0, "expired at expires_at");
    catalog_free(&cache);
    catalog_free(&floor);
}

int main(void) {
    snprintf(g_dir, sizeof(g_dir), "/tmp/pz_catalog_store_XXXXXX");
    if (!mkdtemp(g_dir)) return 1;
    RUN_TEST(test_snapshot_is_valid);
    RUN_TEST(test_override_wins_and_fails_closed);
    RUN_TEST(test_cache_precedence);
    RUN_TEST(test_cache_ignored_when_invalid);
    RUN_TEST(test_cache_refusal_rules);
    char cmd[400];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", g_dir);
    if (system(cmd) != 0) printf("  (could not remove %s)\n", g_dir);
    TEST_SUMMARY();
}
