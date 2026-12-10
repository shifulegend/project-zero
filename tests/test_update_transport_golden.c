/*
 * tests/test_update_transport_golden.c — the curl transport behind update_check (curl_fetch),
 * driven through the public update_check with a stand-in `curl` program first on PATH. The stand-in
 * prints a one-release JSON array whose release page field carries what it was called with (the
 * timeout, the size limit, the user agent, the URL, the argument count and a checksum of the whole
 * argument list), padded with spaces to a chosen total size, and can exit non-zero, kill itself,
 * print nothing, or be missing from PATH. Cases cover bodies around the 64 KiB first buffer, its
 * doublings and the 2 MiB limit, every exit mode, timeouts of zero, negative and positive, and
 * several repositories. A hash of the result of each check, recorded from curl_fetch before it was
 * split into steps.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "test_harness.h"
#include "update/update_check.h"

#define EXPECTED_HASH 0x2da367222e6246f1ull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static void mix_str(const char *s) {
    mix(s, strlen(s) + 1);
}

static char g_dir[128];

static const char k_script[] =
    "#!/bin/sh\n"
    "url=\"\"; for a in \"$@\"; do url=\"$a\"; done\n"
    "sum=$(printf '%s\\n' \"$@\" | cksum | cut -d' ' -f1)\n"
    "tmo=\"\"; max=\"\"; ua=\"\"; prev=\"\"\n"
    "for a in \"$@\"; do\n"
    "  [ \"$prev\" = --max-time ] && tmo=$a\n"
    "  [ \"$prev\" = --max-filesize ] && max=$a\n"
    "  [ \"$prev\" = -A ] && ua=$a\n"
    "  prev=$a\n"
    "done\n"
    "[ \"$FAKE_MODE\" = empty ] && exit 0\n"
    "j=$(printf '[{\"tag_name\":\"v9.9.9\",\"html_url\":\"https://x/t%s_m%s_u%s_n%s_c%s_%s\","
    "\"published_at\":\"2026-01-01T00:00:00Z\"}]' \"$tmo\" \"$max\" \"$ua\" \"$#\" \"$sum\" "
    "\"$(printf %s \"$url\" | cksum | cut -d' ' -f1)\")\n"
    "printf '%s' \"$j\"\n"
    "pad=$((FAKE_TOTAL - ${#j}))\n"
    "[ $pad -gt 0 ] && head -c $pad /dev/zero | tr '\\0' ' '\n"
    "[ \"$FAKE_MODE\" = fail ] && exit 22\n"
    "[ \"$FAKE_MODE\" = kill ] && kill -9 $$\n"
    "exit 0\n";

static void install_fake_curl(void) {
    char p[200];
    snprintf(p, sizeof p, "%s/curl", g_dir);
    FILE *f = fopen(p, "w");
    fputs(k_script, f);
    fclose(f);
    chmod(p, 0755);
}

typedef struct {
    const char *mode; /* ok, fail, kill, empty, missing */
    long total;       /* bytes the stand-in prints */
    int timeout_s;
    const char *repo;
    const char *base;
} Case;

static void run_case(const Case *c) {
    char path[300], cache[300], envpath[300], total[32];
    snprintf(cache, sizeof cache, "%s/cache", g_dir);
    remove(cache);
    snprintf(path, sizeof path, "%s/curl", g_dir);
    if (strcmp(c->mode, "missing") == 0)
        snprintf(envpath, sizeof envpath, "/nonexistent_pz_dir");
    else
        snprintf(envpath, sizeof envpath, "%s:/usr/bin:/bin", g_dir);
    setenv("PATH", envpath, 1);
    setenv("FAKE_MODE", c->mode, 1);
    snprintf(total, sizeof total, "%ld", c->total);
    setenv("FAKE_TOTAL", total, 1);
    UpdateOptions o;
    update_options_default(&o);
    snprintf(o.repo, sizeof o.repo, "%s", c->repo);
    snprintf(o.api_base, sizeof o.api_base, "%s", c->base);
    snprintf(o.cache_path, sizeof o.cache_path, "%s", cache);
    o.timeout_s = c->timeout_s;
    UpdateInfo info;
    int rc = update_check(&o, "v1.0.0", 1, &info);
    mix(&rc, sizeof rc);
    mix(&info.status, sizeof info.status);
    mix_str(info.latest);
    mix_str(info.url);
    mix_str(info.published);
    mix_str(info.error);
    mix(&info.latest_prerelease, sizeof info.latest_prerelease);
    mix(&info.from_cache, sizeof info.from_cache);
    if (getenv("UPDATE_XPORT_GOLDEN_TRACE"))
        printf("%s %ld t=%d rc=%d st=%d latest=%s url=%.60s err=%s\n", c->mode, c->total,
               c->timeout_s, rc, info.status, info.latest, info.url, info.error);
}

#define R "owner/name"
#define B "https://api.github.com"

static const Case k_cases[] = {
    {"ok", 400, 5, R, B},
    {"ok", 65535, 5, R, B},
    {"ok", 65536, 5, R, B},
    {"ok", 65537, 5, R, B},
    {"ok", 131072, 5, R, B},
    {"ok", 131073, 5, R, B},
    {"ok", 1048576, 5, R, B},
    {"ok", 2097151, 5, R, B},
    {"ok", 2097152, 5, R, B},
    {"ok", 2097153, 5, R, B},
    {"ok", 400, 0, R, B},
    {"ok", 400, -3, R, B},
    {"ok", 400, 17, R, B},
    {"ok", 400, 5, "a.b/c-d_e", "https://ghe.example.com/api/v3"},
    {"ok", 400, 5, "x/y", "https://mirror.internal"},
    {"fail", 400, 5, R, B},
    {"fail", 100000, 5, R, B},
    {"kill", 400, 5, R, B},
    {"empty", 0, 5, R, B},
    {"missing", 400, 5, R, B},
};

static void test_transport_golden(void) {
    snprintf(g_dir, sizeof g_dir, "/tmp/pz_update_xport_%d", (int)getpid());
    mkdir(g_dir, 0700);
    install_fake_curl();
    char *old_path = getenv("PATH") ? strdup(getenv("PATH")) : NULL;
    unsetenv("PZ_NO_UPDATE_CHECK");
    for (size_t i = 0; i < sizeof k_cases / sizeof k_cases[0]; i++) run_case(&k_cases[i]);
    if (old_path) setenv("PATH", old_path, 1);
    free(old_path);
    char cmd[200];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", g_dir);
    (void)!system(cmd);
    if (getenv("UPDATE_XPORT_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "transport results match the recorded hash");
}

int main(void) {
    printf("=== update transport golden ===\n");
    RUN_TEST(test_transport_golden);
    TEST_SUMMARY();
}
