/*
 * tests/test_catalog_jobs.c — the web UI's download jobs (api/catalog_jobs) with a fake `pz`
 * (tests/catalog_jobs_fixture.h): ready, failed, progress and cancel, stop on shutdown, and the
 * issue #150 queue (join, places, full, cancel of a queued job, start by itself).
 */
#include <signal.h>
#include <unistd.h>

#include "catalog_jobs_fixture.h"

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
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &more1, other, &pos), CJ_START_QUEUED,
                   "2nd");
    TEST_ASSERT_EQ(pos, 2, "place 2");
    TEST_ASSERT_EQ(catalog_jobs_start(j, g_exe, g_dir, &more2, other, &pos), CJ_START_QUEUED,
                   "3rd");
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

int main(void) {
    char tmp[] = "/tmp/pz_catjobs_XXXXXX";
    if (!mkdtemp(tmp)) return 1;
    snprintf(g_dir, sizeof g_dir, "%s", tmp);
    write_script();
    RUN_TEST(test_job_ready);
    RUN_TEST(test_job_failed);
    RUN_TEST(test_job_busy_progress_cancel);
    RUN_TEST(test_job_stop_kills);
    RUN_TEST(test_job_queue);
    char cmd[300];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", tmp);
    if (system(cmd) != 0) return 1;
    TEST_SUMMARY();
}
