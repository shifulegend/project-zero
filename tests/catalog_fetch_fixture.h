#ifndef TN_TESTS_CATALOG_FETCH_FIXTURE_H
#define TN_TESTS_CATALOG_FETCH_FIXTURE_H

/* Shared by test_catalog_fetch.c and test_catalog_refresh_policy.c: a scripted transport
 * (CatGetFn) serving the signed TEST manifests of tests/fixtures/catalog_sign/, and helpers that
 * build refresh options and a fresh cache folder per case. */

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

static TEST_MAYBE_UNUSED struct {
    Reply manifest, sig;
    int calls, sig_calls;
    char sent_etag[128], ua[96];
} g_net;

static char g_root[256], g_dir[400];
static unsigned char g_k1[32], g_k2[32], g_zero[32] TEST_MAYBE_UNUSED;

static TEST_MAYBE_UNUSED char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *b  = (char *)malloc(1 << 16);
    size_t n = b ? fread(b, 1, (1 << 16) - 1, f) : 0;
    fclose(f);
    if (b) b[n] = '\0';
    *len = n;
    return b;
}

static TEST_MAYBE_UNUSED void unhex32(const char *file, unsigned char *out) {
    size_t n;
    char *t = slurp(file, &n);
    for (int i = 0; t && i < 32; i++) {
        unsigned v = 0;
        sscanf(t + 2 * i, "%2x", &v);
        out[i] = (unsigned char)v;
    }
    free(t);
}

static TEST_MAYBE_UNUSED void reply_free(Reply *r) {
    free(r->body);
    memset(r, 0, sizeof(*r));
}

static TEST_MAYBE_UNUSED void load_reply(Reply *r, const char *name) {
    char path[300];
    reply_free(r);
    snprintf(path, sizeof(path), FIX "%s", name);
    r->body   = slurp(path, &r->len);
    r->status = r->body ? 200 : 0;
}

/* Serves fixture `name` and its detached signature. */
static TEST_MAYBE_UNUSED void serve(const char *name, const char *etag) {
    char sigfile[100];
    snprintf(sigfile, sizeof(sigfile), "%s.sig", name);
    load_reply(&g_net.manifest, name);
    load_reply(&g_net.sig, sigfile);
    g_net.manifest.etag = etag;
}

static TEST_MAYBE_UNUSED int fake_get(const CatGetReq *q, CatGetRes *res) {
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

static TEST_MAYBE_UNUSED void fresh(const char *name) {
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

static TEST_MAYBE_UNUSED CatRefreshOpts opts(const unsigned char (*keys)[32], int nkeys,
                                             long long now) {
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

static TEST_MAYBE_UNUSED const unsigned char (*keys1(void))[32] {
    static unsigned char k[2][32];
    memcpy(k[0], g_k1, 32);
    memset(k[1], 0, 32);
    return (const unsigned char(*)[32])k;
}

static TEST_MAYBE_UNUSED const unsigned char (*keys12(void))[32] {
    static unsigned char k[2][32];
    memcpy(k[0], g_k1, 32);
    memcpy(k[1], g_k2, 32);
    return (const unsigned char(*)[32])k;
}

static TEST_MAYBE_UNUSED CatRefreshStatus refresh(const CatRefreshOpts *o, CatRefreshResult *r) {
    return catalog_refresh(o, r);
}

/* What catalog_load_ex returns for the cache dir, with signature checking on. */
static TEST_MAYBE_UNUSED int load_version(const unsigned char (*keys)[32], int nkeys, long long now,
                                          CatSource *src, char *note, size_t n) {
    Catalog c;
    CatStoreEnv env = {NULL, g_dir, now, 1, keys, nkeys};
    if (catalog_load_ex(&env, &c, src, note, n) != 0) return -1;
    int v = c.version;
    catalog_free(&c);
    return v;
}

#endif /* TN_TESTS_CATALOG_FETCH_FIXTURE_H */
