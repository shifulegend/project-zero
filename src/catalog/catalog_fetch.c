/*
 * catalog/catalog_fetch.c — see catalog/catalog_fetch.h.
 */
#include "catalog/catalog_fetch.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "catalog/catalog_state.h"
#include "catalog/catalog_store.h"
#include "platform/tn_thread.h"

#define MAX_KEYS 4

typedef struct {
    const CatRefreshOpts *o;
    CatRefreshResult *out;
    const char *url, *proto;
    char ua[96], sigurl[300];
    CatGetFn get;
    const unsigned char (*keys)[CAT_KEY_BYTES];
    int nkeys;
    unsigned char own_keys[CAT_MAX_TRUSTED][CAT_KEY_BYTES];
    CatState st;
} Run;

static int env_on(const char *name) {
    const char *v = getenv(name);
    return v && *v && strcmp(v, "0") != 0 && strcmp(v, "false") != 0;
}

static int interval_of(const CatRefreshOpts *o) {
    return o->interval_hours > 0 ? o->interval_hours : CAT_DEFAULT_INTERVAL_H;
}

/* 1 when the next lazy refresh is not due: the recorded time is ahead, but not absurdly far
 * (a clock that went backwards must not stop refreshes for years). */
static int not_due(const CatRefreshOpts *o) {
    CatState st;
    catalog_state_load(o->cache_dir, &st);
    long long span = (long long)interval_of(o) * 3600;
    return st.next_due > o->now && st.next_due - o->now <= span;
}

/* Why the background (not explicit) refresh must not run, or NULL. */
static const char *lazy_blocker(const CatRefreshOpts *o) {
    if (o->lazy_off) return "automatic refresh is off (--no-catalog-refresh)";
    if (env_on("DO_NOT_TRACK")) return "DO_NOT_TRACK is set";
    if (env_on("CI")) return "CI is set";
    const char *ov = getenv("PZ_CATALOG");
    if (ov && *ov) return "PZ_CATALOG replaces the catalogue";
    return not_due(o) ? "not due yet" : NULL;
}

const char *catalog_refresh_blocker(const CatRefreshOpts *o) {
    if (env_on("PZ_OFFLINE")) return "offline mode (PZ_OFFLINE) is on";
    if (!o->cache_dir || !*o->cache_dir) return "there is no cache folder to keep it in";
    return o->explicit_request ? NULL : lazy_blocker(o);
}

static CatRefreshStatus finish(Run *r, CatRefreshStatus s, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(r->out->msg, sizeof(r->out->msg), fmt, ap);
    va_end(ap);
    r->out->status = s;
    return s;
}

/* A failed attempt is retried after an hour at most, so an offline laptop does not pay the
 * timeout on every run, and a one-day interval does not hide a fix for a day. */
static CatRefreshStatus fail(Run *r, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(r->out->msg, sizeof(r->out->msg), fmt, ap);
    va_end(ap);
    long long wait = (long long)interval_of(r->o) * 3600;
    if (wait > CAT_RETRY_AFTER_FAILURE_S) wait = CAT_RETRY_AFTER_FAILURE_S;
    r->st.next_due = r->o->now + wait;
    catalog_state_save(r->o->cache_dir, &r->st);
    r->out->status = CAT_REFRESH_FAILED;
    return CAT_REFRESH_FAILED;
}

static void get_req(const Run *r, CatGetReq *q, const char *url, const char *etag, size_t cap) {
    memset(q, 0, sizeof(*q));
    q->url         = url;
    q->proto       = r->proto;
    q->etag        = etag;
    q->ua          = r->ua;
    q->scratch_dir = r->o->cache_dir;
    q->timeout_s   = r->o->timeout_s > 0 ? r->o->timeout_s : CAT_HTTP_TIMEOUT_S;
    q->max_bytes   = cap;
}

/* The ETag to send: only when the cached copy exists and still verifies, so a 304 can never
 * leave the user without a usable catalogue. */
static const char *usable_etag(const Run *r) {
    char path[1100], sigp[1100];
    size_t n = 0, sn = 0;
    if (!r->st.etag[0] || !catalog_etag_ok(r->st.etag)) return NULL;
    if (catalog_path_join(path, sizeof(path), r->o->cache_dir, CAT_CACHE_FILE) != 0 ||
        catalog_path_join(sigp, sizeof(sigp), r->o->cache_dir, CAT_SIG_FILE) != 0)
        return NULL;
    char *text = catalog_read_file(path, CAT_MAX_BYTES, &n);
    char *sig  = catalog_read_file(sigp, CAT_SIG_BYTES, &sn);
    int ok     = text && sig &&
             catalog_verify_signature(text, n, (unsigned char *)sig, sn, r->keys, r->nkeys) ==
                 CAT_SIG_OK;
    free(text);
    free(sig);
    return ok ? r->st.etag : NULL;
}

/* The signature file next to the manifest: HTTP 200 and exactly 64 bytes. */
static int get_signature(Run *r, CatGetRes *sig, char *why, size_t n) {
    CatGetReq q;
    get_req(r, &q, r->sigurl, NULL, CAT_SIG_MAX_BYTES);
    if (r->get(&q, sig) != 0 || sig->status != 200 || sig->len != CAT_SIG_BYTES) {
        snprintf(why, n, "no usable signature (catalog.json.sig) next to the catalogue (%s)",
                 sig->status ? "wrong answer" : "no answer");
        return -1;
    }
    return 0;
}

/* Signature, parse and trust checks of a downloaded manifest; 0 when it may be kept. */
static int check_manifest(Run *r, const CatGetRes *m, const CatGetRes *sig, Catalog *c, char *why,
                          size_t n) {
    CatSigResult sr = catalog_verify_signature(m->body, m->len, (const unsigned char *)sig->body,
                                               sig->len, r->keys, r->nkeys);
    if (sr != CAT_SIG_OK) {
        snprintf(why, n, "%s", catalog_sig_message(sr));
        return -1;
    }
    if (strlen(m->body) != m->len) {
        snprintf(why, n, "the catalogue holds a NUL byte");
        return -1;
    }
    char perr[200];
    if (catalog_parse(m->body, c, perr, sizeof(perr)) != 0) {
        snprintf(why, n, "the catalogue is invalid: %s", perr);
        return -1;
    }
    char tw[200];
    if (catalog_trust_check(c, r->st.seen_version, catalog_snapshot_version(), r->o->now, tw,
                            sizeof(tw)) != 0) {
        snprintf(why, n, "refused: %s", tw);
        catalog_free(c);
        return -1;
    }
    return 0;
}

static CatRefreshStatus commit(Run *r, const CatGetRes *m, const CatGetRes *sig, int version) {
    const char *dir = r->o->cache_dir;
    if (catalog_write_atomic(dir, CAT_SIG_FILE, sig->body, sig->len) != 0 ||
        catalog_write_atomic(dir, CAT_CACHE_FILE, m->body, m->len) != 0)
        return fail(r, "could not write the catalogue into %s", dir);
    snprintf(r->st.etag, sizeof(r->st.etag), "%s", catalog_etag_ok(m->etag) ? m->etag : "");
    r->st.fetched_at = r->o->now;
    r->st.next_due   = r->o->now + (long long)interval_of(r->o) * 3600;
    if (version > r->st.seen_version) r->st.seen_version = version;
    catalog_state_save(dir, &r->st);
    r->out->version = version;
    return finish(r, CAT_REFRESH_UPDATED, "catalogue version %d downloaded and verified", version);
}

static CatRefreshStatus accept_manifest(Run *r, const CatGetRes *m) {
    CatGetRes sig;
    char why[300];
    Catalog c;
    memset(&sig, 0, sizeof(sig));
    if (get_signature(r, &sig, why, sizeof(why)) != 0) {
        catalog_get_res_free(&sig);
        return fail(r, "%s", why);
    }
    int rc             = check_manifest(r, m, &sig, &c, why, sizeof(why));
    CatRefreshStatus s = rc != 0 ? fail(r, "%s", why) : commit(r, m, &sig, c.version);
    if (rc == 0) catalog_free(&c);
    catalog_get_res_free(&sig);
    return s;
}

static CatRefreshStatus answer(Run *r, const CatGetRes *m, const char *sent_etag, int rc) {
    if (rc != 0 || m->status == 0)
        return fail(r, m->too_large ? "the answer is larger than 4 MiB; ignored"
                                    : "could not reach the catalogue server");
    if (m->status == 304 && sent_etag) {
        r->st.next_due = r->o->now + (long long)interval_of(r->o) * 3600;
        catalog_state_save(r->o->cache_dir, &r->st);
        r->out->version = r->st.seen_version;
        return finish(r, CAT_REFRESH_CURRENT, "already up to date (version %d)",
                      r->st.seen_version);
    }
    if (m->status != 200) return fail(r, "the server answered HTTP %d", m->status);
    if (!m->body || m->len == 0) return fail(r, "the server sent an empty catalogue");
    return accept_manifest(r, m);
}

static CatRefreshStatus run(Run *r) {
    const char *etag = usable_etag(r);
    CatGetReq q;
    CatGetRes m;
    get_req(r, &q, r->url, etag, CAT_MAX_BYTES);
    int rc               = r->get(&q, &m);
    CatRefreshStatus res = answer(r, &m, etag, rc);
    catalog_get_res_free(&m);
    return res;
}

static int init_run(Run *r, const CatRefreshOpts *o, CatRefreshResult *out) {
    memset(r, 0, sizeof(*r));
    r->o     = o;
    r->out   = out;
    r->url   = o->url && *o->url ? o->url : CAT_DEFAULT_URL;
    r->proto = catalog_url_proto(r->url);
    r->get   = o->get ? o->get : catalog_curl_get;
    r->keys  = o->keys;
    r->nkeys = o->nkeys;
    if (!o->keys) {
        r->nkeys = catalog_trusted_keys(r->own_keys);
        r->keys  = (const unsigned char(*)[CAT_KEY_BYTES])r->own_keys;
    }
    snprintf(r->ua, sizeof(r->ua), "pz/%s", o->version && *o->version ? o->version : "dev");
    if (snprintf(r->sigurl, sizeof(r->sigurl), "%s.sig", r->url) >= (int)sizeof(r->sigurl))
        r->proto = NULL;
    catalog_state_load(o->cache_dir, &r->st);
    return r->proto ? 0 : -1;
}

CatRefreshStatus catalog_refresh(const CatRefreshOpts *o, CatRefreshResult *out) {
    memset(out, 0, sizeof(*out));
    const char *why = catalog_refresh_blocker(o);
    if (why) {
        out->status = o->explicit_request ? CAT_REFRESH_FAILED : CAT_REFRESH_SKIPPED;
        snprintf(out->msg, sizeof(out->msg), "%s", why);
        return out->status;
    }
    Run r;
    if (init_run(&r, o, out) != 0)
        return finish(&r, CAT_REFRESH_FAILED,
                      "the catalogue address must be https:// (http:// only to this machine)");
    return run(&r);
}

/* ---- background / waitable jobs ------------------------------------------------------- */

struct CatRefreshJob {
    CatRefreshOpts o;
    char dir[1100], url[300], ver[64];
    unsigned char keys[MAX_KEYS][CAT_KEY_BYTES];
    tn_thread_t th;
    int self_free;
};

static void *job_main(void *arg) {
    CatRefreshJob *j = (CatRefreshJob *)arg;
    CatRefreshResult res;
    catalog_refresh(&j->o, &res);
    if (j->self_free) free(j);
    return NULL;
}

static CatRefreshJob *job_new(const CatRefreshOpts *o) {
    CatRefreshJob *j = (CatRefreshJob *)calloc(1, sizeof(*j));
    if (!j) return NULL;
    j->o = *o;
    snprintf(j->dir, sizeof(j->dir), "%s", o->cache_dir ? o->cache_dir : "");
    snprintf(j->url, sizeof(j->url), "%s", o->url ? o->url : "");
    snprintf(j->ver, sizeof(j->ver), "%s", o->version ? o->version : "");
    j->o.cache_dir = j->dir;
    j->o.url       = o->url ? j->url : NULL;
    j->o.version   = j->ver;
    if (o->keys) {
        int n = o->nkeys > MAX_KEYS ? MAX_KEYS : o->nkeys;
        memcpy(j->keys, o->keys, (size_t)n * CAT_KEY_BYTES);
        j->o.keys  = (const unsigned char(*)[CAT_KEY_BYTES])j->keys;
        j->o.nkeys = n;
    }
    return j;
}

CatRefreshJob *catalog_refresh_start(const CatRefreshOpts *o) {
    CatRefreshJob *j = job_new(o);
    if (!j) return NULL;
    if (tn_thread_create(&j->th, job_main, j) != 0) {
        free(j);
        return NULL;
    }
    return j;
}

void catalog_refresh_wait(CatRefreshJob *j) {
    if (!j) return;
    tn_thread_join(j->th);
    free(j);
}

int catalog_refresh_background(const CatRefreshOpts *o) {
    CatRefreshJob *j = job_new(o);
    if (!j) return -1;
    j->self_free = 1;
    if (tn_thread_create(&j->th, job_main, j) != 0) {
        free(j);
        return -1;
    }
    tn_thread_detach(j->th);
    return 0;
}
