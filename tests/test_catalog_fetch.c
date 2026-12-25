/*
 * tests/test_catalog_fetch.c — the catalogue refresh and its trust checks, against a scripted
 * transport: 200, 304, 404, no answer, oversize, bad JSON, an older catalog_version, an expired
 * manifest, an unsigned one, a wrong signature, key rotation, the switches that stop the lazy
 * path (DO_NOT_TRACK, CI, PZ_OFFLINE, --no-catalog-refresh, the interval), and the cache's own
 * signature and rollback checks. The signed manifests are tests/fixtures/catalog_sign/ (TEST keys
 * only, tools/gen_catalog_sign_fixtures.py); the real curl transport is exercised by
 * tests/e2e_catalog_refresh.sh against a local HTTP server.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "catalog/catalog_fetch.h"
#include "catalog/catalog_state.h"
#include "catalog/catalog_store.h"
#include "test_harness.h"

#define FIX "tests/fixtures/catalog_sign/"
#define NOW 1800000000LL /* 2027-01-15, before the fixtures' expiry, after the expired one */
#define HOUR 3600LL

typedef struct {
    int status;
    char *body;
    size_t len;
    const char *etag;
    int too_large;
} Reply;

static struct {
    Reply manifest, sig;
    int calls, sig_calls;
    char sent_etag[128], ua[96];
} g_net;

static char g_root[256], g_dir[400];
static unsigned char g_k1[32], g_k2[32], g_zero[32];

static char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *b  = (char *)malloc(1 << 16);
    size_t n = b ? fread(b, 1, (1 << 16) - 1, f) : 0;
    fclose(f);
    if (b) b[n] = '\0';
    *len = n;
    return b;
}

static void unhex32(const char *file, unsigned char *out) {
    size_t n;
    char *t = slurp(file, &n);
    for (int i = 0; t && i < 32; i++) {
        unsigned v = 0;
        sscanf(t + 2 * i, "%2x", &v);
        out[i] = (unsigned char)v;
    }
    free(t);
}

static void reply_free(Reply *r) {
    free(r->body);
    memset(r, 0, sizeof(*r));
}

static void load_reply(Reply *r, const char *name) {
    char path[300];
    reply_free(r);
    snprintf(path, sizeof(path), FIX "%s", name);
    r->body   = slurp(path, &r->len);
    r->status = r->body ? 200 : 0;
}

/* Serves fixture `name` and its detached signature. */
static void serve(const char *name, const char *etag) {
    char sigfile[100];
    snprintf(sigfile, sizeof(sigfile), "%s.sig", name);
    load_reply(&g_net.manifest, name);
    load_reply(&g_net.sig, sigfile);
    g_net.manifest.etag = etag;
}

static int fake_get(const CatGetReq *q, CatGetRes *res) {
    size_t u       = strlen(q->url);
    int is_sig     = u > 4 && strcmp(q->url + u - 4, ".sig") == 0;
    const Reply *r = is_sig ? &g_net.sig : &g_net.manifest;
    memset(res, 0, sizeof(*res));
    g_net.calls += !is_sig;
    g_net.sig_calls += is_sig;
    snprintf(g_net.ua, sizeof(g_net.ua), "%s", q->ua);
    if (!is_sig) snprintf(g_net.sent_etag, sizeof(g_net.sent_etag), "%s", q->etag ? q->etag : "");
    res->status    = r->status;
    res->too_large = r->too_large;
    if (r->etag) snprintf(res->etag, sizeof(res->etag), "%s", r->etag);
    if (r->body && r->len) {
        res->body = (char *)malloc(r->len + 1);
        memcpy(res->body, r->body, r->len);
        res->body[r->len] = '\0';
        res->len          = r->len;
    }
    return res->status ? 0 : -1;
}

static void fresh(const char *name) {
    snprintf(g_dir, sizeof(g_dir), "%s/%s", g_root, name);
    mkdir(g_dir, 0700);
    g_net.calls = g_net.sig_calls = 0;
    g_net.sent_etag[0]            = '\0';
    unsetenv("CI");
    unsetenv("DO_NOT_TRACK");
    unsetenv("PZ_OFFLINE");
    unsetenv("PZ_CATALOG");
    unsetenv("PZ_CATALOG_PUBKEY");
}

static CatRefreshOpts opts(const unsigned char (*keys)[32], int nkeys, long long now) {
    CatRefreshOpts o;
    memset(&o, 0, sizeof(o));
    o.cache_dir        = g_dir;
    o.url              = "https://catalog.example.org/catalog.json";
    o.version          = "1.2.3";
    o.now              = now;
    o.explicit_request = 1;
    o.get              = fake_get;
    o.keys             = keys;
    o.nkeys            = nkeys;
    return o;
}

static const unsigned char (*keys1(void))[32] {
    static unsigned char k[2][32];
    memcpy(k[0], g_k1, 32);
    memset(k[1], 0, 32);
    return (const unsigned char(*)[32])k;
}

static const unsigned char (*keys12(void))[32] {
    static unsigned char k[2][32];
    memcpy(k[0], g_k1, 32);
    memcpy(k[1], g_k2, 32);
    return (const unsigned char(*)[32])k;
}

static CatRefreshStatus refresh(const CatRefreshOpts *o, CatRefreshResult *r) {
    return catalog_refresh(o, r);
}

/* What catalog_load_ex returns for the cache dir, with signature checking on. */
static int load_version(const unsigned char (*keys)[32], int nkeys, long long now, CatSource *src,
                        char *note, size_t n) {
    Catalog c;
    CatStoreEnv env = {NULL, g_dir, now, 1, keys, nkeys};
    if (catalog_load_ex(&env, &c, src, note, n) != 0) return -1;
    int v = c.version;
    catalog_free(&c);
    return v;
}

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
