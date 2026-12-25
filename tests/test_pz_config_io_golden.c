/*
 * tests/test_pz_config_io_golden.c -- pz_config_format, pz_config_merge_argv and pz_config_save.
 *  - 3,000 generated configs (every schema key unset or set; strings with quotes, backslashes,
 *    newlines, tabs, carriage returns, control and non-ASCII bytes and the empty string; lists of
 *    one to four items; booleans): the text format returns, and the argument vector the merge
 *    builds for argc of 0 to 3 (the pointer count and every string), with NULL arguments too.
 *  - pz_config_save: a plain path, nested parents, an overwrite, a stale or planted temp file or
 *    symlink, a temp name that is a directory, a path that is a directory, a path under a regular
 *    file, a relative path with no slash, NULL arguments: the return value, the bytes and mode
 *    of the file and whether the temp file is left behind.
 * Recorded from the three functions before they were split. PZ_GOLDEN_PRINT=1 prints the hash.
 * Re-recorded when the `mtp` key joined the schema (with it removed, the old hash matches), and
 * on 2026-12-25 for `download-queue-size` (issue #150; without it 0x6f1a3a162bbbc2d5 holds), and
 * when the catalogue refresh keys left the schema (with them back, 0xdc9d835ea99f86e4 holds), and
 * when `download-queue-size` left it again (downloads all start at once, issue #150).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "config/pz_config.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x1eb0abf61ea1953eull

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}
static void mix_i(long long v) {
    mix(&v, sizeof v);
}
static void mix_str(const char *s) {
    if (!s) {
        mix_i(-1);
        return;
    }
    mix_i((long long)strlen(s));
    mix(s, strlen(s));
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static const char *const NASTY[] = {"plain",
                                    "",
                                    "a\"b",
                                    "back\\slash",
                                    "line\nbrk",
                                    "tab\there",
                                    "cr\rend",
                                    "\x01\x02 ctl",
                                    "\xc3\xbc\xc3\xaf",
                                    "all \"\\\n\t end",
                                    "{steps}",
                                    "\"",
                                    "\\",
                                    "\n"};
#define N_NASTY (sizeof NASTY / sizeof *NASTY)

static void set_entry(PzCfgEntry *e) {
    e->set = 1;
    e->src = (int)rnd(3);
    switch (e->key->type) {
        case PZ_CFG_BOOL:
            e->n    = 1;
            e->v[0] = strdup(rnd(2) ? "true" : "false");
            break;
        case PZ_CFG_INT:
        case PZ_CFG_FLOAT:
            e->n    = 1;
            e->v[0] = strdup(rnd(2) ? "7" : "0.5");
            break;
        case PZ_CFG_LIST:
            e->n = 1 + (int)rnd(4);
            for (int j = 0; j < e->n; j++) e->v[j] = strdup(NASTY[rnd(N_NASTY)]);
            break;
        default:
            e->n    = 1;
            e->v[0] = strdup(NASTY[rnd(N_NASTY)]);
    }
}

static void random_config(PzConfig *c) {
    pz_config_init(c);
    for (int i = 0; i < c->n; i++)
        if (rnd(4) == 0) set_entry(&c->entries[i]);
}

static void mix_merge(const PzConfig *c, int argc, char **argv) {
    char **out = NULL;
    int n      = pz_config_merge_argv(c, argc, argv, &out);
    mix_i(n);
    for (int i = 0; i < n && out; i++) mix_str(out[i]);
    mix_i(out != NULL && n >= 0 && out[n] == NULL);
    free(out);
}

static void test_format_and_merge(void) {
    char *argv[] = {(char *)"pz", (char *)"--model", (char *)"m.gguf"};
    for (int i = 0; i < 3000; i++) {
        PzConfig c;
        random_config(&c);
        char *text = pz_config_format(&c);
        mix_str(text);
        free(text);
        for (int argc = 0; argc <= 3; argc++) mix_merge(&c, argc, argv);
        pz_config_free(&c);
    }
    PzConfig c;
    random_config(&c);
    char **out = NULL;
    mix_i(pz_config_merge_argv(&c, 1, NULL, &out));
    mix_i(pz_config_merge_argv(&c, 1, argv, NULL));
    mix_merge(NULL, 2, argv);
    pz_config_free(&c);
    char *t = pz_config_format(NULL);
    mix_str(t);
    free(t);
}

static void hash_file(const char *path) {
    struct stat st;
    int have = stat(path, &st) == 0;
    mix_i(have);
    if (!have) return;
    mix_i(st.st_mode & 0777);
    FILE *f = fopen(path, "rb");
    char buf[4096];
    size_t n;
    while (f && (n = fread(buf, 1, sizeof buf, f)) > 0) mix(buf, n);
    if (f) fclose(f);
}

static void save_case(const PzConfig *c, const char *path) {
    mix_i(pz_config_save(c, path));
    if (!path) return;
    hash_file(path);
    char tmp[1200];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    struct stat st;
    mix_i(lstat(tmp, &st) == 0);
}

static void sh(const char *fmt, const char *a) {
    char cmd[1400];
    snprintf(cmd, sizeof cmd, fmt, a);
    if (system(cmd) != 0) printf("command failed: %s\n", cmd);
}

static void save_paths(const PzConfig *c, const char *dir) {
    char p[1100];
    snprintf(p, sizeof p, "%s/plain.toml", dir);
    save_case(c, p);
    save_case(c, p); /* overwrite */
    snprintf(p, sizeof p, "%s/a/b/c/nested.toml", dir);
    save_case(c, p);
    snprintf(p, sizeof p, "%s/stale.toml", dir);
    sh("echo old > '%s/stale.toml.tmp'", dir);
    save_case(c, p);
    sh("ln -sf /nonexistent/target '%s/link.toml.tmp'", dir);
    snprintf(p, sizeof p, "%s/link.toml", dir);
    save_case(c, p);
    sh("cd '%s' && mkdir -p dirtmp.toml.tmp/inner && touch dirtmp.toml.tmp/inner/x", dir);
    snprintf(p, sizeof p, "%s/dirtmp.toml", dir);
    save_case(c, p);
    sh("mkdir -p '%s/emptytmp.toml.tmp'", dir); /* an empty directory in the way: not removed */
    snprintf(p, sizeof p, "%s/emptytmp.toml", dir);
    save_case(c, p);
    sh("mkdir -p '%s/asdir.toml'", dir);
    snprintf(p, sizeof p, "%s/asdir.toml", dir);
    save_case(c, p);
    sh("echo x > '%s/afile'", dir);
    snprintf(p, sizeof p, "%s/afile/under.toml", dir);
    save_case(c, p);
}

static void test_save(void) {
    char dir[96];
    snprintf(dir, sizeof dir, "/tmp/pz_cfg_io_golden_%d", (int)getpid());
    sh("rm -rf '%s'", dir);
    sh("mkdir -p '%s'", dir);
    PzConfig c;
    random_config(&c);
    save_paths(&c, dir);
    save_case(NULL, "/tmp/never.toml");
    save_case(&c, NULL);
    char cwd[512];
    if (getcwd(cwd, sizeof cwd) && chdir(dir) == 0) {
        save_case(&c, "rel.toml"); /* no slash: the parent is "." */
        if (chdir(cwd) != 0) printf("chdir failed\n");
    }
    hash_file("rel.toml");
    pz_config_free(&c);
    sh("rm -rf '%s'", dir);
}

static void test_all(void) {
    test_format_and_merge();
    test_save();
    if (getenv("PZ_GOLDEN_PRINT"))
        fprintf(stderr, "hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "config format, merge and save match the recorded hash");
}

int main(void) {
    printf("=== pz config io golden ===\n");
    RUN_TEST(test_all);
    TEST_SUMMARY();
}
