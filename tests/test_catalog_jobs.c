/*
 * tests/test_catalog_jobs.c — the web UI's download jobs (api/catalog_jobs) with a fake `pz`
 * (tests/catalog_jobs_fixture.h): ready, failed, progress and cancel, stop on shutdown, and
 * several downloads at once (issue #150 owner decision: no queue; the same file joins).
 */
#include <signal.h>
#include <unistd.h>

#include "catalog_jobs_fixture.h"

static void test_job_ready(void) {
    CatalogJobs *j   = catalog_jobs_new();
    CatalogJobSpec s = spec_of("ok/x:Q8_0", "m.gguf", 4000);
    char id[CJ_ID_MAX];
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &s, id), 0, "started");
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
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &s, id), 0, "started");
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
    char id[CJ_ID_MAX];
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &s, id), 0, "started");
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
    catalog_jobs_free(j);
}

/* Every download starts at once; only the same reference joins the one already running; a cancel
 * stops one and leaves the others. */
static void test_jobs_at_once(void) {
    CatalogJobs *j = catalog_jobs_new();
    char a[CJ_ID_MAX], b[CJ_ID_MAX], again[CJ_ID_MAX], c[CJ_ID_MAX];
    CatalogJobSpec slow  = spec_of("slow/x:Q8_0", "m.gguf", 10000);
    CatalogJobSpec other = spec_of("slow/y:Q8_0", "m.gguf", 10000);
    CatalogJobSpec ok    = spec_of("ok/x:Q8_0", "m.gguf", 4000);
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &slow, a), CJ_START_OK, "first");
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &other, b), CJ_START_OK,
                   "a second file starts too");
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &slow, again), CJ_START_JOINED,
                   "the same reference joins");
    TEST_ASSERT(strcmp(again, a) == 0 && strcmp(a, b) != 0, "and names the running job");
    TEST_ASSERT(catalog_jobs_pending_bytes(j) >= 14000, "every running download counts");
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &ok, c), CJ_START_OK, "a third");
    JsonNode *n = wait_phase(j, c, "ready");
    TEST_ASSERT(n != NULL, "it finishes while the others still run");
    jd_free(n);
    TEST_ASSERT_EQ(catalog_jobs_cancel(j, a), 1, "stop the first");
    char *t = catalog_jobs_status_json(j, b);
    TEST_ASSERT(t && !strstr(t, "cancelled") && !strstr(t, "failed"), "the second still runs");
    free(t);
    t = catalog_jobs_list_json(j);
    TEST_ASSERT(t && strstr(t, b) && strstr(t, a) && strstr(t, b) < strstr(t, a),
                "running listed first");
    free(t);
    catalog_jobs_free(j);
}

static void test_job_stop_kills(void) {
    CatalogJobs *j   = catalog_jobs_new();
    CatalogJobSpec s = spec_of("slow/x:Q8_0", "m.gguf", 10000);
    char id[CJ_ID_MAX];
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &s, id), 0, "started");
    JsonNode *run = wait_phase(j, id, "downloading");
    TEST_ASSERT(run != NULL, "running");
    jd_free(run);
    catalog_jobs_stop(j);
    char *t = catalog_jobs_status_json(j, id);
    TEST_ASSERT(t && strstr(t, "\"cancelled\""), "a stopped server leaves no running job");
    free(t);
    catalog_jobs_free(j);
    TEST_ASSERT_EQ(catalog_jobs_start(NULL, g_exe, g_dir, &s, id), -1, "NULL table");
}

int main(void) {
    char tmp[] = "/tmp/pz_catjobs_XXXXXX";
    if (!mkdtemp(tmp)) return 1;
    snprintf(g_dir, sizeof g_dir, "%s", tmp);
    write_script();
    RUN_TEST(test_job_ready);
    RUN_TEST(test_job_failed);
    RUN_TEST(test_job_busy_progress_cancel);
    RUN_TEST(test_job_stop_kills);
    RUN_TEST(test_jobs_at_once);
    char cmd[300];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", tmp);
    if (system(cmd) != 0) return 1;
    TEST_SUMMARY();
}
