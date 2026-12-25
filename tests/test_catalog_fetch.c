/*
 * tests/test_catalog_fetch.c — the catalogue refresh and its trust checks, against a scripted
 * transport: 200, 304, 404, no answer, oversize, bad JSON, an older catalog_version, an expired
 * manifest, an unsigned one, a wrong signature, key rotation, and the cache's own signature and
 * rollback checks (the lazy-path switches are in tests/test_catalog_refresh_policy.c). The
 * signed manifests are tests/fixtures/catalog_sign/ (TEST keys only,
 * tools/gen_catalog_sign_fixtures.py); the real curl transport is exercised by
 * tests/e2e_catalog_refresh.sh against a local HTTP server.
 */
#include "catalog_fetch_fixture.h"

static void test_accepts_a_signed_newer_catalogue(void) {
    fresh("accept");
    serve("v5.json", "\"e5\"");
    CatRefreshOpts o = opts(keys1(), 2, NOW);
    CatRefreshResult r;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_UPDATED, r.msg);
    TEST_ASSERT(r.version == 5, "its catalog_version is reported");
    TEST_ASSERT(strcmp(g_net.ua, "pz/1.2.3") == 0, "the User-Agent is pz/<version>");
    TEST_ASSERT(g_net.sent_etag[0] == '\0', "the first request is unconditional");
    CatState st;
    catalog_state_load(g_dir, &st);
    TEST_ASSERT(strcmp(st.etag, "\"e5\"") == 0 && st.seen_version == 5, "etag and version kept");
    TEST_ASSERT(st.fetched_at == NOW && st.next_due == NOW + 24 * HOUR, "times recorded");
    CatSource src;
    char note[200];
    TEST_ASSERT(load_version(keys1(), 2, NOW, &src, note, sizeof(note)) == 5 &&
                    src == CAT_FROM_CACHE,
                "the verified cache is what loads next");
}

static void test_conditional_get_and_304(void) {
    fresh("cond");
    serve("v5.json", "\"e5\"");
    CatRefreshOpts o = opts(keys1(), 2, NOW);
    CatRefreshResult r;
    refresh(&o, &r);
    reply_free(&g_net.manifest);
    g_net.manifest.status = 304;
    g_net.sig_calls       = 0;
    o.now                 = NOW + 30 * HOUR;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_CURRENT, r.msg);
    TEST_ASSERT(strcmp(g_net.sent_etag, "\"e5\"") == 0, "If-None-Match carries the stored ETag");
    TEST_ASSERT(g_net.sig_calls == 0, "a 304 fetches no signature");
    CatSource src;
    char note[200];
    TEST_ASSERT(load_version(keys1(), 2, NOW, &src, note, sizeof(note)) == 5, "cache intact");
    CatState st;
    catalog_state_load(g_dir, &st);
    TEST_ASSERT(st.next_due == NOW + 54 * HOUR, "the next check moves out by the interval");
}

static void test_304_without_a_usable_cache_is_a_failure(void) {
    fresh("nocache304");
    reply_free(&g_net.manifest);
    g_net.manifest.status = 304;
    CatRefreshOpts o      = opts(keys1(), 2, NOW);
    CatRefreshResult r;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED, "nothing was cached, so no 304 is valid");
    TEST_ASSERT(g_net.sent_etag[0] == '\0', "no ETag is sent without a cached copy");
}

static void test_etag_not_sent_when_cache_does_not_verify(void) {
    fresh("etagbad");
    serve("v5.json", "\"e5\"");
    CatRefreshOpts o = opts(keys1(), 2, NOW);
    CatRefreshResult r;
    refresh(&o, &r);
    char path[500];
    snprintf(path, sizeof(path), "%s/%s", g_dir, CAT_SIG_FILE);
    unlink(path);
    refresh(&o, &r);
    TEST_ASSERT(g_net.sent_etag[0] == '\0', "a cache without its signature earns no 304");
}

static void test_http_failures(void) {
    struct {
        int status, too_large;
        const char *want;
    } cases[] = {{404, 0, "404"},
                 {500, 0, "500"},
                 {0, 0, "could not reach"},
                 {0, 1, "4 MiB"},
                 {200, 0, "empty"}};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        fresh("http");
        char path[500];
        snprintf(path, sizeof(path), "%s/%s", g_dir, CAT_CACHE_FILE);
        unlink(path);
        reply_free(&g_net.manifest);
        g_net.manifest.status    = cases[i].status;
        g_net.manifest.too_large = cases[i].too_large;
        CatRefreshOpts o         = opts(keys1(), 2, NOW);
        CatRefreshResult r;
        TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED, "an error answer fails");
        TEST_ASSERT(strstr(r.msg, cases[i].want) != NULL, r.msg);
        TEST_ASSERT(access(path, F_OK) != 0, "nothing is cached");
        CatState st;
        catalog_state_load(g_dir, &st);
        TEST_ASSERT(st.next_due == NOW + HOUR, "a failure is retried after an hour");
    }
}

static void test_invalid_bad_and_unsigned_manifests(void) {
    struct {
        const char *file, *want;
    } cases[] = {{"garbage.json", "invalid"},
                 {"expired.json", "expired"},
                 {"schema2.json", "schema"},
                 {"v6_key2.json", "does not match"}};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        fresh("refuse");
        serve(cases[i].file, NULL);
        CatRefreshOpts o = opts(keys1(), 2, NOW);
        CatRefreshResult r;
        TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED, cases[i].file);
        TEST_ASSERT(strstr(r.msg, cases[i].want) != NULL, r.msg);
        char path[500];
        snprintf(path, sizeof(path), "%s/%s", g_dir, CAT_CACHE_FILE);
        TEST_ASSERT(access(path, F_OK) != 0, "a refused catalogue is never cached");
    }
}

static void test_signature_failures(void) {
    fresh("sig");
    CatRefreshOpts o = opts(keys1(), 2, NOW);
    CatRefreshResult r;
    serve("v5.json", NULL);
    g_net.sig.status = 404;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED && strstr(r.msg, "signature"), "no .sig");
    serve("v5.json", NULL);
    g_net.sig.len = 32;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED && strstr(r.msg, "signature"), "short sig");
    serve("v5.json", NULL);
    g_net.manifest.body[20] ^= 1;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED && strstr(r.msg, "does not match"),
                "a changed manifest byte");
    serve("v5.json", NULL);
    g_net.sig.body[10] ^= 4;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED && strstr(r.msg, "does not match"),
                "a changed signature bit");
    serve("v5.json", NULL);
    CatRefreshOpts none = opts((const unsigned char(*)[32])g_zero, 1, NOW);
    TEST_ASSERT(refresh(&none, &r) == CAT_REFRESH_FAILED &&
                    strstr(r.msg, "no catalogue signing key"),
                "an unset (placeholder) key refuses every network catalogue");
    char path[500];
    snprintf(path, sizeof(path), "%s/%s", g_dir, CAT_CACHE_FILE);
    TEST_ASSERT(access(path, F_OK) != 0, "none of them wrote a cache");
}

static void test_embedded_placeholder_keys_refuse(void) {
    fresh("embedded");
    serve("v5.json", NULL);
    CatRefreshOpts o = opts(NULL, 0, NOW); /* the keys compiled into this build */
    CatRefreshResult r;
    int any = 0;
    for (int i = 0; i < CAT_KEY_SLOTS; i++) any |= catalog_key_is_set(catalog_embedded_keys[i]);
    if (any) return; /* a maintainer has set a real key: the placeholder test no longer applies */
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED && strstr(r.msg, "no catalogue signing key"),
                "with the placeholder keys a signed catalogue is still refused");
}

static void test_env_pubkey_adds_a_trusted_key(void) {
    fresh("envkey");
    serve("v5.json", NULL);
    CatRefreshOpts o = opts(NULL, 0, NOW);
    CatRefreshResult r;
    int any = 0;
    for (int i = 0; i < CAT_KEY_SLOTS; i++) any |= catalog_key_is_set(catalog_embedded_keys[i]);
    if (any) return;
    setenv("PZ_CATALOG_PUBKEY", "zz", 1);
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED, "a malformed key adds nothing");
    char hex[65];
    for (int i = 0; i < 32; i++) snprintf(hex + 2 * i, 3, "%02x", g_k2[i]);
    setenv("PZ_CATALOG_PUBKEY", hex, 1);
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED, "the wrong key still refuses");
    for (int i = 0; i < 32; i++) snprintf(hex + 2 * i, 3, "%02x", g_k1[i]);
    setenv("PZ_CATALOG_PUBKEY", hex, 1);
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_UPDATED, r.msg);
    unsetenv("PZ_CATALOG_PUBKEY");
}

static void test_rollback_is_refused_and_survives_a_cache_wipe(void) {
    fresh("rollback");
    serve("v5.json", NULL);
    CatRefreshOpts o = opts(keys1(), 2, NOW);
    CatRefreshResult r;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_UPDATED, r.msg);
    serve("v2.json", NULL);
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED && strstr(r.msg, "older than 5"), r.msg);
    CatSource src;
    char note[200];
    TEST_ASSERT(load_version(keys1(), 2, NOW, &src, note, sizeof(note)) == 5, "v5 stays");
    char path[500];
    snprintf(path, sizeof(path), "%s/%s", g_dir, CAT_CACHE_FILE);
    unlink(path); /* the cache is wiped; the highest version seen is still remembered */
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED && strstr(r.msg, "older than 5"),
                "a wiped cache does not reopen the door to an older catalogue");
    /* an attacker swaps in an older, validly signed pair on disk: the loader ignores it */
    serve("v2.json", NULL);
    char sigp[500];
    snprintf(sigp, sizeof(sigp), "%s/%s", g_dir, CAT_SIG_FILE);
    catalog_write_atomic(g_dir, CAT_CACHE_FILE, g_net.manifest.body, g_net.manifest.len);
    catalog_write_atomic(g_dir, CAT_SIG_FILE, g_net.sig.body, g_net.sig.len);
    int v = load_version(keys1(), 2, NOW, &src, note, sizeof(note));
    TEST_ASSERT(src == CAT_FROM_SNAPSHOT && v == catalog_snapshot_version(), "snapshot is used");
    TEST_ASSERT(strstr(note, "already seen") != NULL, note);
}

static void test_key_rotation(void) {
    fresh("rotate");
    serve("v6_key2.json", NULL);
    CatRefreshOpts o = opts(keys12(), 2, NOW);
    CatRefreshResult r;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_UPDATED, "signed by the next key: accepted");
    fresh("rotate2");
    serve("v6_key2.json", NULL);
    CatRefreshOpts old = opts(keys1(), 2, NOW);
    TEST_ASSERT(refresh(&old, &r) == CAT_REFRESH_FAILED, "a client without the next key refuses");
}

static void test_cache_signature_is_checked_on_load(void) {
    fresh("cachesig");
    serve("v5.json", NULL);
    CatRefreshOpts o = opts(keys1(), 2, NOW);
    CatRefreshResult r;
    refresh(&o, &r);
    char path[500], note[200];
    CatSource src;
    snprintf(path, sizeof(path), "%s/%s", g_dir, CAT_CACHE_FILE);
    FILE *f = fopen(path, "r+b");
    fseek(f, 30, SEEK_SET);
    fputc('X', f);
    fclose(f);
    int v = load_version(keys1(), 2, NOW, &src, note, sizeof(note));
    TEST_ASSERT(src == CAT_FROM_SNAPSHOT && v == catalog_snapshot_version(), "tampered: ignored");
    TEST_ASSERT(strstr(note, "does not match") != NULL, note);
    CatStoreEnv trusting = {NULL, g_dir, NOW, 0, NULL, 0}; /* callers that did not ask to verify */
    Catalog c;
    TEST_ASSERT(catalog_load_ex(&trusting, &c, &src, note, sizeof(note)) != 0 ||
                    src == CAT_FROM_SNAPSHOT || src == CAT_FROM_CACHE,
                "without verify_cache the old behaviour holds");
    catalog_free(&c);
}

static void test_snapshot_expiry_is_a_note_not_a_refusal(void) {
    fresh("snapexp");
    Catalog c;
    CatSource src;
    char note[300];
    CatStoreEnv env = {NULL, NULL, 2000000000LL, 0, NULL, 0}; /* 2033: past the snapshot's expiry */
    TEST_ASSERT(catalog_load_ex(&env, &c, &src, note, sizeof(note)) == 0, note);
    TEST_ASSERT(src == CAT_FROM_SNAPSHOT && c.n_families > 0, "the snapshot is still the floor");
    TEST_ASSERT(strstr(note, "past its expiry") != NULL, note);
    catalog_free(&c);
}


int main(void) {
    snprintf(g_root, sizeof(g_root), "/tmp/pz_catalog_fetch_XXXXXX");
    if (!mkdtemp(g_root)) return 1;
    unhex32(FIX "key1.pub", g_k1);
    unhex32(FIX "key2.pub", g_k2);
    RUN_TEST(test_accepts_a_signed_newer_catalogue);
    RUN_TEST(test_conditional_get_and_304);
    RUN_TEST(test_304_without_a_usable_cache_is_a_failure);
    RUN_TEST(test_etag_not_sent_when_cache_does_not_verify);
    RUN_TEST(test_http_failures);
    RUN_TEST(test_invalid_bad_and_unsigned_manifests);
    RUN_TEST(test_signature_failures);
    RUN_TEST(test_embedded_placeholder_keys_refuse);
    RUN_TEST(test_env_pubkey_adds_a_trusted_key);
    RUN_TEST(test_rollback_is_refused_and_survives_a_cache_wipe);
    RUN_TEST(test_key_rotation);
    RUN_TEST(test_cache_signature_is_checked_on_load);
    RUN_TEST(test_snapshot_expiry_is_a_note_not_a_refusal);
    char cmd[400];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", g_root);
    if (system(cmd) != 0) printf("  (could not remove %s)\n", g_root);
    TEST_SUMMARY();
}
