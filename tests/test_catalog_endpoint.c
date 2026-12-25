/*
 * tests/test_catalog_endpoint.c — the model catalogue over HTTP (api/catalog_endpoint,
 * api/catalog_jobs):
 *  - query strings: only [A-Za-z0-9._-] values, empty / too long / foreign characters refused;
 *  - what a pull request may name: catalogue ids, id:QUANT, owner/repo[:quant]; path traversal,
 *    options, shell characters, empty parts and over-long names are refused with a status;
 *  - the reason shown for a failed download (disk full, offline, refused, ...);
 *  - the listing: fit, recommended variant, installed flag, family filter, source;
 *  - download jobs run a child process (a script standing in for `pz pull`): ready with the
 *    reported path, failed with a plain sentence, one at a time, progress from the .part file,
 *    cancel keeps the .part file and also ends what the child started (curl).
 */
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "api/catalog_endpoint.h"
#include "catalog/catalog_store.h"
#include "catalog_fixture.h"
#include "json/json_dom.h"
#include "platform/tn_sys.h"
#include "test_harness.h"

/* ── Query strings ───────────────────────────────────────────────────────── */

static void test_query(void) {
    char v[16];
    TEST_ASSERT_EQ(api_catalog_query_value("job=j1-2", "job", v, sizeof v), 1, "found");
    TEST_ASSERT(strcmp(v, "j1-2") == 0, "value");
    TEST_ASSERT_EQ(api_catalog_query_value("a=1&job=x.y_z", "job", v, sizeof v), 1, "second");
    TEST_ASSERT_EQ(api_catalog_query_value("a=1", "job", v, sizeof v), 0, "absent");
    TEST_ASSERT_EQ(api_catalog_query_value("", "job", v, sizeof v), 0, "empty query");
    TEST_ASSERT_EQ(api_catalog_query_value("jobs=1", "job", v, sizeof v), 0, "prefix is not key");
    TEST_ASSERT_EQ(api_catalog_query_value("job=", "job", v, sizeof v), -1, "empty value");
    TEST_ASSERT_EQ(api_catalog_query_value("job=a%2Fb", "job", v, sizeof v), -1, "percent");
    TEST_ASSERT_EQ(api_catalog_query_value("job=a/b", "job", v, sizeof v), -1, "slash");
    TEST_ASSERT_EQ(api_catalog_query_value("job=a b", "job", v, sizeof v), -1, "space");
    char w[32];
    TEST_ASSERT_EQ(api_catalog_query_words("q=ternary+moe", "q", w, sizeof w), 1, "q found");
    TEST_ASSERT(strcmp(w, "ternary moe") == 0, "+ is a space");
    TEST_ASSERT_EQ(api_catalog_query_words("q=a%20b", "q", w, sizeof w), 1, "%20 too");
    TEST_ASSERT(strcmp(w, "a b") == 0, "decoded");
    TEST_ASSERT_EQ(api_catalog_query_words("q=a%2Fb", "q", w, sizeof w), -1, "other escapes");
    TEST_ASSERT_EQ(api_catalog_query_words("q=a<b", "q", w, sizeof w), -1, "markup");
    TEST_ASSERT_EQ(api_catalog_query_words("x=1", "q", w, sizeof w), 0, "absent");
    TEST_ASSERT_EQ(api_catalog_query_value("job=0123456789abcdefg", "job", v, sizeof v), -1,
                   "too long for the buffer");
}

/* ── What a pull request may name ────────────────────────────────────────── */

static Catalog g_cat;

static int resolve(const char *model, CatalogJobSpec *spec, int *status) {
    char err[200];
    *status = 0;
    return api_catalog_resolve(&g_cat, model, 16LL << 30, spec, status, err, sizeof err);
}

static void test_resolve_ids(void) {
    CatalogJobSpec s;
    int st;
    TEST_ASSERT_EQ(resolve("alpha-small", &s, &st), 0, "a catalogue id");
    TEST_ASSERT(strcmp(s.ref, "alpha-small:Q8_0") == 0 ||
                    strcmp(s.ref, "alpha-small:Q4_K_M") == 0,
                "it resolves to a catalogue id and a quant (a pinned pull)");
    TEST_ASSERT(strcmp(s.repo, "acme/alpha-GGUF") == 0, "the folder is the repository's");
    TEST_ASSERT(s.total_bytes > 0 && s.file[0], "the file and its size are known");
    TEST_ASSERT_EQ(resolve("alpha-small:q8_0", &s, &st), 0, "quant is case-insensitive");
    TEST_ASSERT(strcmp(s.ref, "alpha-small:Q8_0") == 0, "canonical quant");
    TEST_ASSERT(strcmp(s.file, "alpha-Q8_0.gguf") == 0 && s.total_bytes == 1700000000, "file");
    TEST_ASSERT(strstr(s.label, "Alpha Small") && strstr(s.label, "Q8_0"), "label names it");
    TEST_ASSERT_EQ(resolve("alpha-small:Q2_K", &s, &st), -1, "no such quant");
    TEST_ASSERT_EQ(st, 404, "404");
    TEST_ASSERT_EQ(resolve("nobody", &s, &st), -1, "no such id");
    TEST_ASSERT_EQ(st, 404, "404 for an id");
}

/* Issue #150: the web downloads catalogue ids only; owner/repo stays a `pz pull` path. */
static void test_resolve_repo_refused(void) {
    CatalogJobSpec s;
    int st;
    TEST_ASSERT_EQ(resolve("acme/alpha-GGUF:Q8_0", &s, &st), -1, "a catalogue repo + quant");
    TEST_ASSERT_EQ(st, 400, "400");
    TEST_ASSERT_EQ(resolve("someone/else-GGUF", &s, &st), -1, "a custom repo");
    TEST_ASSERT_EQ(st, 400, "400 too");
}

static void test_resolve_refused(void) {
    static const char *const bad[] = {
        "",       "../etc/passwd", "a/../b",       "/etc/passwd",  "a/b/c",    "-x/y",
        "--help", "a/b:",          "a/b:c d",      "a/b;rm -rf /", "$(id)/x",  "a/b`id`",
        "a b/c",  "a/b\nc",        "./x/y",        ".hidden/x",    "a/.b",     "a/b:../c",
        "x:y:z",  "a\\b/c",        "alpha-small:", ":Q8_0",        "a/b:Q4/K", "http://x/y",
        "a/b%2e",
    };
    CatalogJobSpec s;
    int st;
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        TEST_ASSERT(resolve(bad[i], &s, &st) == -1, bad[i]);
        TEST_ASSERT(st == 400 || st == 404, "a client error");
    }
    char longname[400];
    memset(longname, 'a', sizeof longname - 1);
    longname[sizeof longname - 1] = '\0';
    TEST_ASSERT_EQ(resolve(longname, &s, &st), -1, "over-long name");
    TEST_ASSERT_EQ(resolve(NULL, &s, &st), -1, "NULL");
}

/* ── Failure reasons ─────────────────────────────────────────────────────── */

static void expect_reason(const char *out, const char *code) {
    const char *c = NULL, *t = NULL;
    catalog_job_explain(out, &c, &t);
    TEST_ASSERT(c && strcmp(c, code) == 0, out ? out : "(null)");
    TEST_ASSERT(t && strlen(t) > 30 && t[strlen(t) - 1] == '.', "a sentence");
    TEST_ASSERT(!strstr(t, "curl exit"), "no raw tool output in the sentence");
}

static void test_explain(void) {
    expect_reason("pull: Not enough free disk space in /m for 4.9 GB.\n", "disk_full");
    expect_reason("pull: Could not read a/b from the model hub (curl exit 6).\n", "offline");
    expect_reason("pull: Could not read a/b from the model hub (curl exit 28).\n", "offline");
    expect_reason("pull: Could not read a/b from the model hub (curl exit 22).\n", "refused");
    expect_reason("pull: curl is required to download models.\n", "no_curl");
    expect_reason("pull: HF_TOKEN is malformed; it was not sent.\n", "bad_token");
    expect_reason("pull: The file does not match its expected SHA-256, so it was deleted.\n",
                  "checksum");
    expect_reason("pull: The hub has no such file at the catalogue's pinned revision 0123.\n",
                  "revision_missing");
    expect_reason("pull: a/b: no .gguf file in this repository.\n", "not_found");
    expect_reason("pull: The download stopped (curl exit 18).\n", "interrupted");
    expect_reason("", "interrupted");
    expect_reason(NULL, "interrupted");
}

/* ── The listing ─────────────────────────────────────────────────────────── */

static char g_tmp[256];

static int installed_q8(const CatModel *m, const CatVariant *v, void *ctx) {
    (void)ctx;
    return strcmp(m->id, "alpha-small") == 0 && strcmp(v->quant, "Q8_0") == 0;
}

static JsonNode *listing(const char *family, int *status) {
    static ApiContext ctx;
    char err[300];
    memset(&ctx, 0, sizeof ctx);
    snprintf(ctx.catalog.models_dir, sizeof ctx.catalog.models_dir, "%s", g_tmp);
    ctx.catalog.installed = installed_q8;
    *status               = 200;
    char *text            = api_catalog_json(&ctx, family, status, err, sizeof err);
    JsonNode *root        = text ? jd_parse(text) : NULL;
    free(text);
    return root;
}

static const JsonNode *nth(const JsonNode *arr, int i) {
    return arr && arr->type == JD_ARR && i < arr->n ? arr->v[i] : NULL;
}

static void test_listing(void) {
    int st;
    JsonNode *root = listing(NULL, &st);
    TEST_ASSERT(root != NULL, "valid JSON");
    TEST_ASSERT(strcmp(jd_str(jd_get(root, "source")), "override") == 0, "source");
    TEST_ASSERT(strcmp(jd_str(jd_get(root, "generated_at")), "2026-12-25T00:00:00Z") == 0, "when");
    const JsonNode *fams = jd_get(root, "families");
    TEST_ASSERT(fams && fams->n == 2, "two families");
    const JsonNode *small = nth(jd_get(nth(fams, 0), "models"), 0);
    TEST_ASSERT(strcmp(jd_str(jd_get(small, "id")), "alpha-small") == 0, "first model");
    TEST_ASSERT(strcmp(jd_str(jd_get(small, "support")), "tested") == 0, "support");
    TEST_ASSERT(
        strcmp(jd_str(jd_get(jd_get(small, "license"), "url")), "https://example.org/mit") == 0,
        "licence url");
    const JsonNode *q4 = nth(jd_get(small, "variants"), 0);
    const JsonNode *q8 = nth(jd_get(small, "variants"), 1);
    TEST_ASSERT(strcmp(jd_str(jd_get(q4, "ref")), "acme/alpha-GGUF:Q4_K_M") == 0, "ref");
    const JsonNode *fit = jd_get(q4, "fit");
    TEST_ASSERT(fit && jd_get(fit, "need_bytes") && jd_str(jd_get(fit, "state")), "fit numbers");
    TEST_ASSERT(jd_get(q4, "installed")->b == 0 && jd_get(q8, "installed")->b == 1,
                "installed comes from the host's check");
    TEST_ASSERT(jd_get(q4, "recommended")->b + jd_get(q8, "recommended")->b == 1, "one pick");
    TEST_ASSERT(jd_str(jd_get(small, "recommended")) != NULL, "the model names its pick");
    TEST_ASSERT(jd_get(jd_get(root, "machine"), "free_ram_bytes") != NULL, "machine numbers");
    TEST_ASSERT(strcmp(jd_str(jd_get(q4, "pull")), "alpha-small:Q4_K_M") == 0, "pull id");
    TEST_ASSERT(strcmp(jd_str(jd_get(q4, "cpu")), "runs") == 0, "no processor facts: runs");
    TEST_ASSERT(jd_get(q4, "cpu_note")->type == JD_NULL, "and no note");
    TEST_ASSERT(jd_get(jd_get(root, "machine"), "avx2")->type == JD_NULL, "avx2 null off x86");
    jd_free(root);
}

/* Issue #150: the web search goes through the same matcher; a processor without AVX2 is judged. */
static void test_listing_search_and_cpu(void) {
    static ApiContext ctx;
    char err[300];
    int st = 200;
    memset(&ctx, 0, sizeof ctx);
    ctx.catalog.cpu.x86 = 1;
    char *text          = api_catalog_json_q(&ctx, NULL, "i2_s", &st, err, sizeof err);
    JsonNode *root      = text ? jd_parse(text) : NULL;
    free(text);
    const JsonNode *fams = jd_get(root, "families");
    TEST_ASSERT(fams && fams->n == 1, "only the family with a match");
    const JsonNode *one = nth(jd_get(nth(fams, 0), "models"), 0);
    const JsonNode *v   = nth(jd_get(one, "variants"), 0);
    TEST_ASSERT(strcmp(jd_str(jd_get(v, "cpu")), "slower") == 0, "ternary: slower without AVX2");
    TEST_ASSERT(strstr(jd_str(jd_get(v, "cpu_note")), "slower") != NULL, "with its sentence");
    TEST_ASSERT(jd_get(jd_get(root, "machine"), "avx2")->b == 0, "machine says no AVX2");
    jd_free(root);
    text = api_catalog_json_q(&ctx, NULL, "alpha Q8_0", &st, err, sizeof err);
    root = text ? jd_parse(text) : NULL;
    free(text);
    const JsonNode *models = jd_get(nth(jd_get(root, "families"), 0), "models");
    TEST_ASSERT(models && models->n == 1, "every word must match: alpha-small only");
    v = nth(jd_get(nth(models, 0), "variants"), 0);
    TEST_ASSERT(strcmp(jd_str(jd_get(v, "cpu")), "no") == 0, "a k-quant will not run");
    jd_free(root);
}

static void test_listing_family(void) {
    int st;
    JsonNode *root = listing("beta", &st);
    TEST_ASSERT(root && jd_get(root, "families")->n == 1, "one family");
    TEST_ASSERT(strcmp(jd_str(jd_get(nth(jd_get(root, "families"), 0), "id")), "beta") == 0,
                "beta");
    jd_free(root);
    root = listing("nope", &st);
    TEST_ASSERT(root == NULL && st == 404, "unknown family is a 404");
}

/* ── Download jobs ───────────────────────────────────────────────────────── */

static char g_dir[256], g_exe[300];

static void write_script(void) {
    snprintf(g_exe, sizeof g_exe, "%s/fake_pz", g_dir);
    FILE *f = fopen(g_exe, "w");
    fprintf(
        f,
        "#!/bin/sh\n"
        "D=\"%s\"\n"
        "case \"$2\" in\n"
        "ok/*) mkdir -p \"$D/ok/x\"; head -c 4000 /dev/zero >\"$D/ok/x/m.gguf.part\"; sleep 0.3\n"
        "  mv \"$D/ok/x/m.gguf.part\" \"$D/ok/x/m.gguf\"; echo \"  Done: $D/ok/x/m.gguf\"; exit "
        "0;;\n"
        "fail/*) echo 'pull: Not enough free disk space in /m for 1.0 GB.' >&2; exit 1;;\n"
        "slow/*) mkdir -p \"$D/slow/x\"; head -c 3000 /dev/zero >\"$D/slow/x/m.gguf.part\"\n"
        "  sleep 60 & echo $! >\"$D/gc.pid\"; wait;;\n"
        "esac\n",
        g_dir);
    fclose(f);
    chmod(g_exe, 0700);
}

static CatalogJobSpec spec_of(const char *ref, const char *file, long long total) {
    CatalogJobSpec s;
    memset(&s, 0, sizeof s);
    snprintf(s.ref, sizeof s.ref, "%s", ref);
    snprintf(s.label, sizeof s.label, "%s", ref);
    snprintf(s.file, sizeof s.file, "%s", file);
    s.total_bytes = total;
    return s;
}

/* Status JSON until the phase is `want` (or 5 s pass). */
static JsonNode *wait_phase(CatalogJobs *j, const char *id, const char *want) {
    for (int i = 0; i < 100; i++) {
        char *t     = catalog_jobs_status_json(j, id);
        JsonNode *n = t ? jd_parse(t) : NULL;
        free(t);
        const char *p = n ? jd_str(jd_get(n, "phase")) : NULL;
        if (p && strcmp(p, want) == 0) return n;
        jd_free(n);
        tn_sleep_ms(50);
    }
    return NULL;
}

static int alive(int pid) {
    char path[64], line[256];
    snprintf(path, sizeof path, "/proc/%d/stat", pid);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    const char *got = fgets(line, sizeof line, f);
    fclose(f);
    const char *p = got ? strrchr(line, ')') : NULL;
    return p && p[2] != 'Z';
}

static void test_job_ready(void) {
    CatalogJobs *j   = catalog_jobs_new();
    CatalogJobSpec s = spec_of("ok/x:Q8_0", "m.gguf", 4000);
    char id[CJ_ID_MAX];
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &s, id, NULL), 0, "started");
    JsonNode *n = wait_phase(j, id, "ready");
    TEST_ASSERT(n != NULL, "reaches ready");
    if (n) {
        TEST_ASSERT(jd_get(n, "bytes_done") && strcmp(jd_get(n, "bytes_done")->text, "4000") == 0,
                    "all bytes");
        const char *path = jd_str(jd_get(n, "path"));
        TEST_ASSERT(path && strstr(path, "ok/x/m.gguf"), "the path the child reported");
        TEST_ASSERT(jd_get(n, "error")->type == JD_NULL, "no error");
    }
    jd_free(n);
    TEST_ASSERT(catalog_jobs_status_json(j, "nope") == NULL, "unknown job");
    TEST_ASSERT_EQ(catalog_jobs_cancel(j, "nope"), -1, "cancel of an unknown job");
    TEST_ASSERT_EQ(catalog_jobs_cancel(j, id), 0, "cancel of a finished job does nothing");
    catalog_jobs_free(j);
}

static void test_job_failed(void) {
    CatalogJobs *j   = catalog_jobs_new();
    CatalogJobSpec s = spec_of("fail/x", "", 0);
    char id[CJ_ID_MAX];
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &s, id, NULL), 0, "started");
    JsonNode *n = wait_phase(j, id, "failed");
    TEST_ASSERT(n != NULL, "reaches failed");
    if (n) {
        TEST_ASSERT(strcmp(jd_str(jd_get(n, "error_code")), "disk_full") == 0, "code");
        TEST_ASSERT(strstr(jd_str(jd_get(n, "error")), "disk is full") != NULL, "sentence");
    }
    jd_free(n);
    catalog_jobs_free(j);
}

/* The pid the fake exe's own child wrote (0 when it has not by now). */
static int grandchild_pid(void) {
    char pidtext[32] = "";
    for (int i = 0; i < 50 && !pidtext[0]; i++) {
        char path[320];
        snprintf(path, sizeof path, "%s/gc.pid", g_dir);
        FILE *f = fopen(path, "r");
        if (f && fgets(pidtext, sizeof pidtext, f)) { /* got it */
        }
        if (f) fclose(f);
        if (!pidtext[0]) tn_sleep_ms(50);
    }
    return atoi(pidtext);
}

static void test_job_busy_progress_cancel(void) {
    CatalogJobs *j   = catalog_jobs_new();
    CatalogJobSpec s = spec_of("slow/x:Q8_0", "m.gguf", 10000);
    char id[CJ_ID_MAX], id2[CJ_ID_MAX];
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &s, id, NULL), 0, "started");
    CatalogJobSpec s2 = spec_of("ok/x", "", 0);
    catalog_jobs_set_queue_size(j, 0);
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &s2, id2, NULL), CJ_START_FULL,
                   "queue size 0: one at a time");
    TEST_ASSERT(strcmp(id, id2) == 0, "the refusal names the running job");
    JsonNode *n = wait_phase(j, id, "downloading");
    TEST_ASSERT(n != NULL, "downloading once the .part file has bytes");
    if (n) TEST_ASSERT(strcmp(jd_get(n, "bytes_done")->text, "3000") == 0, "progress = .part size");
    jd_free(n);
    int gc = grandchild_pid();
    TEST_ASSERT(gc > 1 && alive(gc), "the child started something of its own");
    TEST_ASSERT_EQ(catalog_jobs_cancel(j, id), 1, "cancelled");
    n = wait_phase(j, id, "cancelled");
    TEST_ASSERT(n != NULL, "phase cancelled");
    if (n) TEST_ASSERT(strcmp(jd_get(n, "bytes_done")->text, "3000") == 0, "progress kept");
    jd_free(n);
    for (int i = 0; i < 40 && alive(gc); i++) tn_sleep_ms(50);
    TEST_ASSERT(!alive(gc), "what the child started is gone too");
    char part[320];
    snprintf(part, sizeof part, "%s/slow/x/m.gguf.part", g_dir);
    TEST_ASSERT_EQ(access(part, F_OK), 0, "the .part file stays, so a pull resumes");
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &s2, id2, NULL), CJ_START_OK,
                   "a new job may start");
    catalog_jobs_free(j);
}

/* Issue #150: a second download waits. Same reference joins; others queue up to queue_size;
 * a full queue refuses; cancelling a queued job removes it; the queue starts by itself. */
static void test_job_queue(void) {
    CatalogJobs *j = catalog_jobs_new();
    char run[CJ_ID_MAX], q1[CJ_ID_MAX], other[CJ_ID_MAX];
    int pos              = -1;
    CatalogJobSpec slow  = spec_of("slow/x:Q8_0", "m.gguf", 10000);
    CatalogJobSpec ok    = spec_of("ok/x:Q8_0", "m.gguf", 4000);
    CatalogJobSpec more1 = spec_of("ok/y:Q8_0", "", 0), more2 = spec_of("ok/z:Q8_0", "", 0);
    CatalogJobSpec more3 = spec_of("ok/w:Q8_0", "", 0);
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &slow, run, &pos), CJ_START_OK, "first");
    TEST_ASSERT_EQ(pos, 0, "no place for a running job");
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &ok, q1, &pos), CJ_START_QUEUED, "queued");
    TEST_ASSERT_EQ(pos, 1, "first in the queue");
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &slow, other, &pos), CJ_START_JOINED,
                   "the same reference joins the running job");
    TEST_ASSERT(strcmp(other, run) == 0 && pos == 0, "and names it");
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &ok, other, &pos), CJ_START_JOINED,
                   "the same queued reference joins its place");
    TEST_ASSERT(strcmp(other, q1) == 0 && pos == 1, "at place 1");
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &more1, other, &pos), CJ_START_QUEUED, "2nd");
    TEST_ASSERT_EQ(pos, 2, "place 2");
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &more2, other, &pos), CJ_START_QUEUED, "3rd");
    char third[CJ_ID_MAX];
    snprintf(third, sizeof third, "%s", other);
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &more3, other, &pos), CJ_START_FULL,
                   "the default queue holds 3");
    TEST_ASSERT(strcmp(other, run) == 0, "a full queue names the running job");
    TEST_ASSERT(catalog_jobs_pending_bytes(j) >= 4000, "queued bytes count for the disk check");
    TEST_ASSERT(catalog_jobs_retry_after_s(j) >= 1, "a Retry-After value");
    char *t = catalog_jobs_status_json(j, q1);
    TEST_ASSERT(t && strstr(t, "\"phase\":\"queued\"") && strstr(t, "\"position\":1"),
                "a queued job says so and its place");
    free(t);
    TEST_ASSERT_EQ(catalog_jobs_cancel(j, third), 1, "a queued job can be cancelled");
    t = catalog_jobs_list_json(j);
    TEST_ASSERT(t && strstr(t, "\"queue_size\":3"), "the list carries the queue size");
    TEST_ASSERT(t && strstr(t, run) && strstr(t, run) < strstr(t, q1), "running listed first");
    free(t);
    TEST_ASSERT_EQ(catalog_jobs_cancel(j, run), 1, "stop the running one");
    JsonNode *n = wait_phase(j, q1, "ready");
    TEST_ASSERT(n != NULL, "the first queued job starts by itself and finishes");
    jd_free(n);
    catalog_jobs_free(j);
}

static void test_job_stop_kills(void) {
    CatalogJobs *j   = catalog_jobs_new();
    CatalogJobSpec s = spec_of("slow/x:Q8_0", "m.gguf", 10000);
    char id[CJ_ID_MAX];
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &s, id, NULL), 0, "started");
    JsonNode *run = wait_phase(j, id, "downloading");
    TEST_ASSERT(run != NULL, "running");
    jd_free(run);
    catalog_jobs_stop(j);
    char *t = catalog_jobs_status_json(j, id);
    TEST_ASSERT(t && strstr(t, "\"cancelled\""), "a stopped server leaves no running job");
    free(t);
    catalog_jobs_free(j);
    TEST_ASSERT_EQ(catalog_jobs_start(NULL, g_exe, g_dir, &s, id, NULL), -1, "NULL table");
}

/* ── The routes ──────────────────────────────────────────────────────────── */

/* Runs a handler writing to one end of a socket pair; returns the reply text. */
static char g_reply[8192];
static int g_fd_pair[2];
static void begin_call(void) {
    socketpair(AF_UNIX, SOCK_STREAM, 0, g_fd_pair);
}
static const char *end_call(void) {
    close(g_fd_pair[1]);
    size_t n = 0;
    long r;
    while (n < sizeof g_reply - 1 &&
           (r = read(g_fd_pair[0], g_reply + n, sizeof g_reply - 1 - n)) > 0)
        n += (size_t)r;
    g_reply[n] = '\0';
    close(g_fd_pair[0]);
    return g_reply;
}

static void test_routes(void) {
    static ApiContext ctx;
    memset(&ctx, 0, sizeof ctx);
    const char *body = "{\"model\":\"nobody\"}";
    const char *hdr  = "";
    /* downloads off: no folder, no executable */
    ctx.server_config.chat.allow_config_write = 1;
    begin_call();
    int st = http_handle_catalog_pull(g_fd_pair[1], body, strlen(body), "application/json", "", "h",
                                      &ctx, hdr);
    end_call();
    TEST_ASSERT_EQ(st, 403, "no origin and no key is refused before anything else");
    begin_call();
    st = http_handle_catalog_pull(g_fd_pair[1], body, strlen(body), "application/json", "http://h",
                                  "h", &ctx, hdr);
    TEST_ASSERT_EQ(st, 503, "own origin, but the host gave no folder or executable");
    ctx.catalog.jobs = catalog_jobs_new();
    snprintf(ctx.catalog.exe, sizeof ctx.catalog.exe, "%s", g_exe);
    snprintf(ctx.catalog.models_dir, sizeof ctx.catalog.models_dir, "%s", g_dir);
    TEST_ASSERT(api_catalog_download_enabled(&ctx), "enabled");
    end_call();
    begin_call();
    st = http_handle_catalog_pull(g_fd_pair[1], body, strlen(body), "text/plain", "http://h", "h",
                                  &ctx, hdr);
    end_call();
    TEST_ASSERT_EQ(st, 403, "a body that is not declared JSON is refused");
    begin_call();
    st = http_handle_catalog_pull(g_fd_pair[1], "{}", 2, "application/json", "http://h", "h", &ctx,
                                  hdr);
    end_call();
    TEST_ASSERT_EQ(st, 400, "no model");
    begin_call();
    st = http_handle_catalog_pull(g_fd_pair[1], body, strlen(body), "application/json", "http://h",
                                  "h", &ctx, hdr);
    end_call();
    TEST_ASSERT_EQ(st, 404, "unknown id");
    /* issue #150: a busy server with no queue answers 429 with Retry-After and a stable code */
    char run[CJ_ID_MAX];
    CatalogJobSpec slow = spec_of("slow/x:Q8_0", "m.gguf", 10000);
    catalog_jobs_set_queue_size(ctx.catalog.jobs, 0);
    TEST_ASSERT_EQ(catalog_jobs_start(ctx.catalog.jobs, g_exe, g_dir, &slow, run, NULL),
                   CJ_START_OK, "a running download");
    const char *small = "{\"model\":\"alpha-small\"}";
    begin_call();
    st = http_handle_catalog_pull(g_fd_pair[1], small, strlen(small), "application/json",
                                  "http://h", "h", &ctx, hdr);
    const char *reply = end_call();
    TEST_ASSERT_EQ(st, 429, "a second download with no queue is 429");
    TEST_ASSERT(strstr(reply, "Retry-After: ") && strstr(reply, "\"code\":\"download_in_flight\"") &&
                    strstr(reply, "rate_limit_error"),
                "with Retry-After, rate_limit_error and download_in_flight");
    ctx.server_config.limits.download_queue_size = 3;
    catalog_jobs_set_queue_size(ctx.catalog.jobs, 3);
    begin_call();
    st = http_handle_catalog_pull(g_fd_pair[1], small, strlen(small), "application/json",
                                  "http://h", "h", &ctx, hdr);
    reply = end_call();
    TEST_ASSERT_EQ(st, 202, "with a queue it is accepted");
    TEST_ASSERT(strstr(reply, "\"state\":\"queued\"") && strstr(reply, "\"position\":1"),
                "as queued, first");
    begin_call();
    st = http_handle_catalog_pull(g_fd_pair[1], small, strlen(small), "application/json",
                                  "http://h", "h", &ctx, hdr);
    reply = end_call();
    TEST_ASSERT_EQ(st, 200, "the same model again joins its place");
    begin_call();
    st = http_handle_catalog_pull_status(g_fd_pair[1], "", &ctx, hdr);
    reply = end_call();
    TEST_ASSERT(st == 200 && strstr(reply, "\"jobs\":[") && strstr(reply, run),
                "GET without ?job= lists every job");
    catalog_jobs_stop(ctx.catalog.jobs);
    ctx.server_config.chat.allow_config_write = 0;
    TEST_ASSERT(!api_catalog_download_enabled(&ctx), "--no-config-write turns downloads off");
    begin_call();
    st = http_handle_catalog_pull(g_fd_pair[1], body, strlen(body), "application/json", "http://h",
                                  "h", &ctx, hdr);
    end_call();
    TEST_ASSERT_EQ(st, 403, "refused with --no-config-write");
    begin_call();
    st = http_handle_catalog_pull_cancel(g_fd_pair[1], "job=x", "http://h", "h", &ctx, hdr);
    end_call();
    TEST_ASSERT_EQ(st, 403, "cancel too");
    catalog_jobs_free(ctx.catalog.jobs);
}

int main(void) {
    snprintf(g_tmp, sizeof g_tmp, "/tmp/pz_catep_XXXXXX");
    if (!mkdtemp(g_tmp)) return 1;
    snprintf(g_dir, sizeof g_dir, "%s/jobs", g_tmp);
    mkdir(g_dir, 0700);
    char manifest[300], err[200];
    snprintf(manifest, sizeof manifest, "%s/catalog.json", g_tmp);
    FILE *f = fopen(manifest, "w");
    fputs(FIXTURE_JSON, f);
    fclose(f);
    setenv("PZ_CATALOG", manifest, 1);
    TEST_ASSERT_EQ(catalog_parse(FIXTURE_JSON, &g_cat, err, sizeof err), 0, "fixture parses");
    write_script();

    RUN_TEST(test_query);
    RUN_TEST(test_resolve_ids);
    RUN_TEST(test_resolve_repo_refused);
    RUN_TEST(test_resolve_refused);
    RUN_TEST(test_explain);
    RUN_TEST(test_listing);
    RUN_TEST(test_listing_family);
    RUN_TEST(test_listing_search_and_cpu);
    RUN_TEST(test_job_ready);
    RUN_TEST(test_job_failed);
    RUN_TEST(test_job_busy_progress_cancel);
    RUN_TEST(test_job_stop_kills);
    RUN_TEST(test_job_queue);
    RUN_TEST(test_routes);
    catalog_free(&g_cat);
    char cmd[300];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", g_tmp);
    if (system(cmd) != 0) return 1;
    TEST_SUMMARY();
}
