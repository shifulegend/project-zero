/*
 * tests/test_catalog_refresh_policy.c — when the catalogue refreshes: the switches that stop the
 * lazy path (DO_NOT_TRACK, CI, PZ_OFFLINE, --no-catalog-refresh, PZ_CATALOG), the interval and a
 * clock that moved backwards, the URL rules, the state file, the trust check and the background
 * job. Uses the scripted transport of tests/catalog_fetch_fixture.h.
 */
#include "catalog_fetch_fixture.h"

static void test_lazy_switches(void) {
    fresh("lazy");
    CatRefreshOpts o   = opts(keys1(), 2, NOW);
    o.explicit_request = 0;
    TEST_ASSERT(catalog_refresh_blocker(&o) == NULL, "due and allowed: nothing blocks");
    CatRefreshOpts off = o;
    off.lazy_off       = 1;
    TEST_ASSERT(catalog_refresh_blocker(&off) != NULL, "--no-catalog-refresh");
    const char *vars[] = {"DO_NOT_TRACK", "CI", "PZ_OFFLINE", "PZ_CATALOG"};
    for (size_t i = 0; i < 4; i++) {
        setenv(vars[i], "1", 1);
        TEST_ASSERT(catalog_refresh_blocker(&o) != NULL, vars[i]);
        setenv(vars[i], "0", 1);
        if (i < 3) TEST_ASSERT(catalog_refresh_blocker(&o) == NULL, "0 does not switch it off");
        unsetenv(vars[i]);
    }
    setenv("CI", "false", 1);
    TEST_ASSERT(catalog_refresh_blocker(&o) == NULL, "CI=false is not CI");
    unsetenv("CI");
    CatRefreshResult r;
    setenv("DO_NOT_TRACK", "1", 1);
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_SKIPPED && g_net.calls == 0, "no request is made");
    CatRefreshOpts ex   = o;
    ex.explicit_request = 1;
    serve("v5.json", NULL);
    TEST_ASSERT(refresh(&ex, &r) == CAT_REFRESH_UPDATED,
                "an explicit refresh ignores DO_NOT_TRACK");
    unsetenv("DO_NOT_TRACK");
    fresh("lazy2");
    setenv("PZ_OFFLINE", "1", 1);
    TEST_ASSERT(refresh(&ex, &r) == CAT_REFRESH_FAILED && strstr(r.msg, "offline") != NULL,
                "PZ_OFFLINE stops the explicit refresh too");
    TEST_ASSERT(g_net.calls == 0, "and makes no request");
    unsetenv("PZ_OFFLINE");
}

static void test_interval_and_clock(void) {
    fresh("interval");
    serve("v5.json", NULL);
    CatRefreshOpts o   = opts(keys1(), 2, NOW);
    o.explicit_request = 0;
    o.interval_hours   = 6;
    CatRefreshResult r;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_UPDATED, r.msg);
    o.now = NOW + 5 * HOUR;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_SKIPPED && strstr(r.msg, "not due"), "5 h < 6 h");
    o.now = NOW + 7 * HOUR;
    TEST_ASSERT(catalog_refresh_blocker(&o) == NULL, "7 h > 6 h: due");
    o.now = NOW - 100 * HOUR; /* the clock moved back past the interval: do not stay silent */
    TEST_ASSERT(catalog_refresh_blocker(&o) == NULL, "a clock that went backwards re-checks");
    o.interval_hours = 0;
    o.now            = NOW + 23 * HOUR;
    CatState st      = {{0}, 0, NOW + 24 * HOUR, 5};
    catalog_state_save(g_dir, &st);
    TEST_ASSERT(catalog_refresh_blocker(&o) != NULL, "interval 0 means the 24 h default");
}

static void test_url_rules(void) {
    TEST_ASSERT(catalog_url_valid("https://example.org/catalog.json"), "https");
    TEST_ASSERT(catalog_url_valid("http://127.0.0.1:8123/catalog.json"), "loopback http");
    TEST_ASSERT(catalog_url_valid("http://localhost/catalog.json"), "localhost http");
    TEST_ASSERT(catalog_url_valid("http://[::1]:9/c.json"), "ipv6 loopback http");
    TEST_ASSERT(!catalog_url_valid("http://example.org/catalog.json"), "plain http elsewhere");
    TEST_ASSERT(!catalog_url_valid("http://127.0.0.1.evil.org/c.json"), "loopback lookalike");
    TEST_ASSERT(!catalog_url_valid("ftp://example.org/c"), "other scheme");
    TEST_ASSERT(!catalog_url_valid("file:///etc/passwd"), "file scheme");
    TEST_ASSERT(!catalog_url_valid("https://"), "no host");
    TEST_ASSERT(!catalog_url_valid("https://a b/c"), "space");
    TEST_ASSERT(!catalog_url_valid("https://a\"b/c"), "quote");
    TEST_ASSERT(!catalog_url_valid(NULL) && !catalog_url_valid(""), "NULL and empty");
    TEST_ASSERT(strncmp(CAT_DEFAULT_URL, "https://", 8) == 0, "the default is https");
    CatRefreshOpts o = opts(keys1(), 2, NOW);
    o.url            = "http://example.org/c.json";
    CatRefreshResult r;
    fresh("url");
    o.cache_dir = g_dir;
    TEST_ASSERT(refresh(&o, &r) == CAT_REFRESH_FAILED && g_net.calls == 0, "refused, no request");
}

static void test_state_file(void) {
    fresh("state");
    CatState s = {"\"abc\"", 11, 22, 33}, t;
    TEST_ASSERT(catalog_state_save(g_dir, &s) == 0, "save");
    catalog_state_load(g_dir, &t);
    TEST_ASSERT(strcmp(t.etag, "\"abc\"") == 0 && t.fetched_at == 11 && t.next_due == 22 &&
                    t.seen_version == 33,
                "round trip");
    catalog_write_atomic(g_dir, CAT_STATE_FILE, "etag=a b\nseen_version=-4\nnext_due=x\nzzz\n", 41);
    catalog_state_load(g_dir, &t);
    TEST_ASSERT(t.etag[0] == '\0' && t.seen_version == 0 && t.next_due == 0, "garbage reads as 0");
    TEST_ASSERT(!catalog_etag_ok("a\nb") && !catalog_etag_ok("") && catalog_etag_ok("W/\"x-1\""),
                "etag characters");
}

static void test_trust_check_rules(void) {
    Catalog c;
    memset(&c, 0, sizeof(c));
    c.schema  = 1;
    c.version = 5;
    snprintf(c.expires_at, sizeof(c.expires_at), "2027-02-20T00:00:00Z");
    char why[200];
    TEST_ASSERT(catalog_trust_check(&c, 5, 1, NOW, why, sizeof(why)) == 0, "equal to seen is fine");
    TEST_ASSERT(catalog_trust_check(&c, 6, 1, NOW, why, sizeof(why)) != 0, "below seen");
    TEST_ASSERT(catalog_trust_check(&c, 0, 6, NOW, why, sizeof(why)) != 0, "below the snapshot");
    TEST_ASSERT(catalog_trust_check(&c, 0, 1, NOW + 40 * 24 * HOUR, why, sizeof(why)) != 0,
                "expired");
    c.schema = 2;
    TEST_ASSERT(catalog_trust_check(&c, 0, 1, NOW, why, sizeof(why)) != 0, "schema above 1");
}

static void test_background_job(void) {
    fresh("bg");
    serve("v5.json", NULL);
    CatRefreshOpts o   = opts(keys1(), 2, NOW);
    o.explicit_request = 0;
    CatRefreshJob *job = catalog_refresh_start(&o);
    TEST_ASSERT(job != NULL, "a thread starts");
    catalog_refresh_wait(job);
    CatSource src;
    char note[200];
    TEST_ASSERT(load_version(keys1(), 2, NOW, &src, note, sizeof(note)) == 5, "it refreshed");
    fresh("bg2");
    serve("v5.json", NULL);
    o.cache_dir = g_dir;
    o.lazy_off  = 1;
    job         = catalog_refresh_start(&o);
    catalog_refresh_wait(job);
    TEST_ASSERT(g_net.calls == 0, "with the lazy path off the job makes no request");
}


int main(void) {
    snprintf(g_root, sizeof(g_root), "/tmp/pz_catalog_policy_XXXXXX");
    if (!mkdtemp(g_root)) return 1;
    unhex32(FIX "key1.pub", g_k1);
    unhex32(FIX "key2.pub", g_k2);
    RUN_TEST(test_lazy_switches);
    RUN_TEST(test_interval_and_clock);
    RUN_TEST(test_url_rules);
    RUN_TEST(test_state_file);
    RUN_TEST(test_trust_check_rules);
    RUN_TEST(test_background_job);
    char cmd[400];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", g_root);
    if (system(cmd) != 0) printf("  (could not remove %s)\n", g_root);
    TEST_SUMMARY();
}
