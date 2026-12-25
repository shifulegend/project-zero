#ifndef TN_TESTS_CATALOG_JOBS_FIXTURE_H
#define TN_TESTS_CATALOG_JOBS_FIXTURE_H

/* A fake `pz` for the download-job tests (test_catalog_jobs, test_catalog_endpoint): its second
 * argument picks the behaviour (ok/ finishes, fail/ fails with a disk message, slow/ runs until
 * killed), plus helpers to build a job spec and wait for a phase. Set g_dir, then
 * write_script(). */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "api/catalog_jobs.h"
#include "json/json_dom.h"
#include "platform/tn_sys.h"
#include "test_harness.h"

static char g_dir[256], g_exe[300];

static void write_script(void) TEST_MAYBE_UNUSED;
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

static CatalogJobSpec spec_of(const char *ref, const char *file, long long total) TEST_MAYBE_UNUSED;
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
static JsonNode *wait_phase(CatalogJobs *j, const char *id, const char *want) TEST_MAYBE_UNUSED;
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

static int alive(int pid) TEST_MAYBE_UNUSED;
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

#endif /* TN_TESTS_CATALOG_JOBS_FIXTURE_H */
