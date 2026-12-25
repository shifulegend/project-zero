/*
 * tests/test_update_tail_golden.c — update_repo_valid, update_api_base_valid, release_web_base and
 * update_cache_load over generated inputs (every character class the validators look at, host and
 * path shapes for the web base, every cache key with good, bad, long and repeated values), hashed
 * as return codes and output bytes. The constants were recorded from the functions before they
 * were split into helpers. PZ_GOLDEN_PRINT=1 prints the current hashes.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "test_harness.h"
#include "update/release_links.h"
#include "update/update_check.h"

static uint64_t g_hash;
static uint64_t g_rng;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_int(long long v) {
    mix(&v, sizeof v);
}
static void start(void) {
    g_hash = 0xcbf29ce484222325ull;
    g_rng  = 0x9876543ULL;
}
static uint32_t rnd(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(g_rng >> 33);
}

static void random_string(char *buf, size_t n, const char *alpha, int maxlen) {
    size_t a = strlen(alpha);
    int len  = (int)(rnd() % (unsigned)(maxlen + 1));
    if ((size_t)len >= n) len = (int)n - 1;
    for (int i = 0; i < len; i++) buf[i] = alpha[rnd() % a];
    buf[len] = '\0';
}

static uint64_t run_repo(void) {
    start();
    static const char alpha[] = "aZ09/./_-- \"'\\\t:@";
    char s[160];
    for (int i = 0; i < 20000; i++) {
        random_string(s, sizeof s, alpha, (i % 50 == 0) ? 150 : 9);
        mix_int(update_repo_valid(s));
    }
    mix_int(update_repo_valid(NULL));
    mix_int(update_repo_valid("a/b"));
    mix_int(update_repo_valid("a//b"));
    mix_int(update_repo_valid("/ab"));
    mix_int(update_repo_valid("ab/"));
    mix_int(update_repo_valid("a..b/c"));
    return g_hash;
}

static uint64_t run_api_base(void) {
    start();
    static const char alpha[] = "ab/.:\"'\\ \t\n\x01\x1f\x7f\xc3-";
    char s[200], t[220];
    for (int i = 0; i < 20000; i++) {
        random_string(s, sizeof s, alpha, (i % 40 == 0) ? 170 : 8);
        snprintf(t, sizeof t, "%s%s", (i % 7 == 0) ? "http://" : "https://", s);
        mix_int(update_api_base_valid(t));
        mix_int(update_api_base_valid(s));
    }
    mix_int(update_api_base_valid(NULL));
    mix_int(update_api_base_valid("https://"));
    return g_hash;
}

static uint64_t run_web_base(void) {
    start();
    static const char *hosts[]  = {"api.github.com", "api.",  "api.x", "github.com",
                                   "ghe.corp",       "a",     "",      "API.x",
                                   "api.api.x",      "h:8080"};
    static const char *paths[]  = {"",         "/",    "/api/v3", "/api/v3/",  "/api/v3x",
                                   "/api/v30", "/api", "/x",      "/api/v3/y", "//"};
    static const size_t sizes[] = {0, 1, 5, 12, 19, 20, 21, 40, 200};
    for (size_t hi = 0; hi < sizeof hosts / sizeof *hosts; hi++)
        for (size_t pi = 0; pi < sizeof paths / sizeof *paths; pi++)
            for (size_t si = 0; si < sizeof sizes / sizeof *sizes; si++) {
                char in[96], out[256];
                snprintf(in, sizeof in, "https://%s%s", hosts[hi], paths[pi]);
                memset(out, 'Q', sizeof out);
                mix_int(release_web_base(in, out, sizes[si]));
                mix(out, sizes[si] < sizeof out ? sizes[si] + 1 : sizeof out);
            }
    char out[64];
    mix_int(release_web_base(NULL, out, sizeof out));
    mix_int(release_web_base("http://api.github.com", out, sizeof out));
    mix_int(release_web_base("https://api.github.com", NULL, sizeof out));
    return g_hash;
}

static const char *const KEYS[] = {"checked_at", "latest",  "url",        "published",
                                   "prerelease", "channel", "repo",       "error",
                                   "junk",       "",        "checked_at "};
static const char *const VALS[] = {"123456789012",
                                   "v1.2.3",
                                   "https://x/y",
                                   "http://x/y",
                                   "",
                                   "2026-01-01T00:00:00Z",
                                   "1",
                                   "0",
                                   "2",
                                   "owner/name",
                                   "boom",
                                   "-5",
                                   "abc"};

static void write_cache(FILE *f, int i) {
    int lines = (int)(rnd() % 14);
    for (int l = 0; l < lines; l++) {
        const char *k = KEYS[rnd() % (sizeof KEYS / sizeof *KEYS)];
        const char *v = VALS[rnd() % (sizeof VALS / sizeof *VALS)];
        if (rnd() % 12 == 0)
            fprintf(f, "no equals sign\n");
        else if (rnd() % 15 == 0)
            fprintf(f, "%s=%0600d\n", k, 7); /* longer than the 512-byte line buffer */
        else
            fprintf(f, "%s=%s%s", k, v, (i % 3) ? "\n" : "\r\n");
    }
}

static void mix_info(const UpdateInfo *u) {
    mix_int(u->status);
    mix(u->latest, sizeof u->latest);
    mix(u->url, sizeof u->url);
    mix(u->published, sizeof u->published);
    mix_int(u->latest_prerelease);
    mix_int(u->checked_at);
    mix_int(u->channel);
    mix(u->repo, sizeof u->repo);
    mix(u->error, sizeof u->error);
}

static uint64_t run_cache_load(void) {
    start();
    char path[] = "/tmp/pz_upd_cache_XXXXXX";
    int fd      = mkstemp(path);
    if (fd < 0) return 0;
    close(fd);
    for (int i = 0; i < 3000; i++) {
        FILE *f = fopen(path, "w");
        write_cache(f, i);
        fclose(f);
        UpdateInfo u;
        memset(&u, 0x5a, sizeof u);
        u.latest[0] = u.url[0] = u.published[0] = u.repo[0] = u.error[0] = '\0';
        mix_int(update_cache_load(path, &u));
        mix_info(&u);
    }
    UpdateInfo u;
    memset(&u, 0, sizeof u);
    mix_int(update_cache_load("/nonexistent/pz", &u));
    mix_int(update_cache_load(NULL, &u));
    unlink(path);
    return g_hash;
}

static void check(const char *name, uint64_t got, uint64_t want) {
    if (getenv("PZ_GOLDEN_PRINT")) {
        printf("%s 0x%016llxULL\n", name, (unsigned long long)got);
        return;
    }
    TEST_ASSERT(got == want, name);
}

int main(void) {
    check("repo", run_repo(), 0x75cdfe6995159c04ULL);
    check("api_base", run_api_base(), 0x2cca69cb89fca765ULL);
    check("web_base", run_web_base(), 0x04f43d03742aa625ULL);
    check("cache_load", run_cache_load(), 0xb8a890459b42494bULL);
    TEST_SUMMARY();
}
