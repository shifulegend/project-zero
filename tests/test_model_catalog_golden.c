/*
 * tests/test_model_catalog_golden.c -- pz_model_catalog and pz_model_download before and after
 * they were split into helpers. The catalog is read from generated files in $PZ_MODEL_CATALOG
 * (comments, missing and extra fields, odd ids, short or non-hex fingerprints, non-https URLs,
 * sizes <= 0, upper-case hex, a missing file, the built-in list at several limits); every field
 * of every returned model is hashed. The download runs against a fake curl / wget placed alone
 * on PATH (success, wrong content, failure, neither tool, wget only, an existing verified file,
 * a folder that cannot be made, a final path that cannot be replaced); the text it prints, with
 * the temp directory scrubbed, and the result are hashed. Recorded from the original on gcc and
 * clang.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cli/model_catalog.h"
#include "core/sha256.h"
#include "test_harness.h"

#define EXPECTED_HASH 0x95387a52634b9e89ull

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
static void mix_ll(long long v) {
    mix(&v, sizeof v);
}

static int g_parsed; /* models returned from the generated catalogs */
static unsigned long long g_rng = 0x9e3779b97f4a7c15ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static void mix_models(const PzStarterModel *m, int n, const char *source, const char *tmp) {
    mix_ll(n);
    mix_str(strcmp(source, tmp) == 0 ? "<catalog>" : source);
    for (int i = 0; i < n; i++) {
        mix_str(m[i].id);
        mix_str(m[i].name);
        mix_ll(m[i].bytes);
        mix(&m[i].min_ram_gb, sizeof m[i].min_ram_gb);
        mix_str(m[i].sha256);
        mix_str(m[i].url);
        mix_str(m[i].about);
        mix_str(m[i].file);
    }
}

static const char *const IDS[]   = {"tiny", "a-b_c", "x y", "",
                                    "ok1",  "bad!",  "Z",   "long-id-0123456789"};
static const char *const NAMES[] = {"Tiny 135M", "", " padded ", "n", "Name With Space"};
static const char *const SIZES[] = {"123", "0", "-5", "abc", "99999999999", " 7 ", "", "1e3"};
static const char *const RAMS[]  = {"0.5", "2", "x", "", "-1", "3.25"};
static const char *const SHAS[]  = {
    "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83",
    "5A1395716F7913741CC51D98581B9B1228D80987A9F7D3664106742EB06BBA83",
    "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba8",
    "zz1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83",
    "",
    "abc"};
static const char *const URLS[]   = {"https://h.example/a/b/m.gguf",
                                     "http://h.example/m.gguf",
                                     "https://h.example/",
                                     "https://m.gguf",
                                     "ftp://x/y",
                                     ""};
static const char *const ABOUTS[] = {"A model.", "", "has # comment", "pipe-free text"};

/* Index below n, or the first (valid) entry half of the time so that whole lines are valid. */
static unsigned pick(unsigned n) {
    return rnd(2) ? 0 : rnd(n);
}

static void write_line(FILE *f) {
    unsigned shape = rnd(12);
    if (shape == 0) {
        fputs("# a comment line\n", f);
        return;
    }
    if (shape == 1) {
        fputs("\n", f);
        return;
    }
    /* picked one at a time: the order of evaluating call arguments differs between compilers */
    const char *id = IDS[pick(8)], *name = NAMES[pick(5)], *size = SIZES[pick(8)];
    const char *ram = RAMS[pick(6)], *sha = SHAS[pick(6)], *url = URLS[pick(6)];
    const char *about  = ABOUTS[pick(4)];
    const char *all[7] = {id, name, size, ram, sha, url, about};
    int count          = shape == 4 ? 1 + (int)rnd(6) : 7; /* shape 4: fewer fields than needed */
    for (int i = 0; i < count; i++) fprintf(f, i ? " | %s" : "%s", all[i]);
    if (shape == 2) fputs(" | extra", f);
    if (shape == 3) fputs(" # trailing comment", f);
    fputs("\n", f);
}

static void test_catalog_files(void) {
    char path[] = "/tmp/pz_catalog_golden_XXXXXX";
    int fd      = mkstemp(path);
    TEST_ASSERT(fd >= 0, "temp file");
    close(fd);
    PzStarterModel out[PZ_CATALOG_MAX];
    for (int it = 0; it < 300; it++) {
        FILE *f = fopen(path, "w");
        int k   = (int)rnd(14);
        for (int i = 0; i < k; i++) write_line(f);
        if (rnd(10) == 0) { /* a line longer than the read buffer */
            for (int i = 0; i < 1700; i++) fputc('a', f);
            fputs(" | b | 1 | 1 | c | https://x | d\n", f);
        }
        fclose(f);
        setenv("PZ_MODEL_CATALOG", path, 1);
        int max            = (int)rnd(PZ_CATALOG_MAX) + 1;
        const char *source = NULL;
        int n              = pz_model_catalog(out, max, &source);
        mix_models(out, n, source, path);
        g_parsed += n;
    }
    unlink(path);
    TEST_ASSERT(g_parsed > 100, "enough generated lines are valid models to mean something");
}

static void test_builtin_and_missing(void) {
    PzStarterModel out[PZ_CATALOG_MAX];
    const char *source = NULL;
    unsetenv("PZ_MODEL_CATALOG");
    for (int max = 0; max <= 5; max++) {
        int n = pz_model_catalog(out, max, &source);
        mix_models(out, n, source, "");
    }
    TEST_ASSERT_EQ(pz_model_catalog(out, PZ_CATALOG_MAX, NULL), 3, "three built-in models");
    setenv("PZ_MODEL_CATALOG", "/nonexistent/pz/catalog.txt", 1);
    int n = pz_model_catalog(out, PZ_CATALOG_MAX, &source);
    mix_models(out, n, source, "");
    setenv("PZ_MODEL_CATALOG", "", 1);
    n = pz_model_catalog(out, PZ_CATALOG_MAX, &source);
    mix_models(out, n, source, "");
    unsetenv("PZ_MODEL_CATALOG");
    TEST_ASSERT(strcmp(source, "built-in") == 0, "an empty variable means the built-in list");
}

static const char CONTENT[] = "pretend model bytes\n";

static void write_script(const char *bin, const char *name, const char *body) {
    char path[600];
    snprintf(path, sizeof(path), "%s/%s", bin, name);
    FILE *f = fopen(path, "w");
    fputs("#!/bin/sh\n", f);
    fputs(body, f);
    fclose(f);
    chmod(path, 0755);
}

/* Replace every occurrence of `from` in `s` by `to` (in place; to is not longer than from). */
static void scrub(char *s, const char *from, const char *to) {
    size_t lf = strlen(from), lt = strlen(to);
    char *p;
    while ((p = strstr(s, from)) != NULL) {
        memmove(p + lt, p + lf, strlen(p + lf) + 1);
        memcpy(p, to, lt);
    }
}

/* Run one download; mix the result and the printed text with `dir` scrubbed. */
static int run_download(const PzStarterModel *m, const char *dir, const char *scrub_dir) {
    char path[1200] = "", text[4096];
    FILE *out       = tmpfile();
    int rc          = pz_model_download(m, dir, path, sizeof(path), out);
    size_t n        = (size_t)ftell(out);
    rewind(out);
    n       = fread(text, 1, n < sizeof(text) - 1 ? n : sizeof(text) - 1, out);
    text[n] = '\0';
    fclose(out);
    scrub(text, scrub_dir, "DIR");
    scrub(path, scrub_dir, "DIR");
    mix_ll(rc);
    mix_str(text);
    mix_str(path);
    return rc;
}

static void test_downloads(void) {
    char root[] = "/tmp/pz_download_golden_XXXXXX";
    TEST_ASSERT(mkdtemp(root) != NULL, "temp dir");
    char bin[600], dir[600], file[700], cmd[1400];
    snprintf(bin, sizeof(bin), "%s/bin", root);
    snprintf(dir, sizeof(dir), "%s/models", root);
    mkdir(bin, 0700);
    snprintf(file, sizeof(file), "%s/content.bin", root);
    FILE *f = fopen(file, "w");
    fputs(CONTENT, f);
    fclose(f);
    PzStarterModel m;
    memset(&m, 0, sizeof m);
    snprintf(m.id, sizeof m.id, "tiny");
    snprintf(m.name, sizeof m.name, "Tiny model");
    m.bytes = 2000000000LL;
    snprintf(m.url, sizeof m.url, "https://h.example/dir/model.gguf");
    snprintf(m.file, sizeof m.file, "tiny-model.gguf");
    TEST_ASSERT_EQ(sha256_file_hex(file, m.sha256), 0, "fingerprint of the content");

    char *old_path = getenv("PATH") ? strdup(getenv("PATH")) : NULL;
    setenv("PATH", bin, 1);
    run_download(NULL, dir, root);
    run_download(&m, NULL, root);
    run_download(&m, "/proc/pz_no/such/dir", root);
    /* neither tool on PATH */
    TEST_ASSERT_EQ(run_download(&m, dir, root), -1, "no curl or wget");
    /* wget only */
    snprintf(cmd, sizeof cmd,
             "while [ $# -gt 0 ]; do [ \"$1\" = -O ] && o=$2; shift; done\n"
             "printf 'pretend model bytes\\n' > \"$o\"\n");
    write_script(bin, "wget", cmd);
    TEST_ASSERT_EQ(run_download(&m, dir, root), 0, "wget fallback downloads");
    /* the file is there now: reused without running anything */
    TEST_ASSERT_EQ(run_download(&m, dir, root), 0, "already downloaded and verified");
    snprintf(cmd, sizeof cmd, "%s/tiny-model.gguf", dir);
    unlink(cmd);
    /* curl that fails; wget still works */
    write_script(bin, "curl", "exit 22\n");
    TEST_ASSERT_EQ(run_download(&m, dir, root), -1, "curl failing does not fall back to wget");
    /* curl writing the wrong bytes */
    write_script(bin, "curl",
                 "while [ $# -gt 0 ]; do [ \"$1\" = -o ] && o=$2; shift; done\n"
                 "printf 'other' > \"$o\"\n");
    TEST_ASSERT_EQ(run_download(&m, dir, root), -1, "wrong content is deleted");
    /* curl writing the right bytes */
    write_script(bin, "curl",
                 "while [ $# -gt 0 ]; do [ \"$1\" = -o ] && o=$2; shift; done\n"
                 "printf 'pretend model bytes\\n' > \"$o\"\n");
    TEST_ASSERT_EQ(run_download(&m, dir, root), 0, "curl downloads");
    snprintf(cmd, sizeof cmd, "%s/tiny-model.gguf.part", dir);
    TEST_ASSERT(access(cmd, F_OK) != 0, "no .part file is left");
    /* a final path that is a directory: the rename fails */
    snprintf(cmd, sizeof cmd, "%s/tiny-model.gguf", dir);
    unlink(cmd);
    mkdir(cmd, 0700);
    TEST_ASSERT_EQ(run_download(&m, dir, root), -1, "a directory in the way");
    snprintf(cmd, sizeof cmd, "%s/tiny-model.gguf.part", dir);
    TEST_ASSERT(access(cmd, F_OK) != 0, "the .part file is removed when the rename fails");
    snprintf(cmd, sizeof cmd, "%s/tiny-model.gguf", dir);
    rmdir(cmd);
    if (old_path) setenv("PATH", old_path, 1);
    free(old_path);
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
    if (system(cmd) != 0) TEST_ASSERT(0, "cleanup");
}

static void test_hash(void) {
    if (getenv("MODEL_CATALOG_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "results match the recorded hash");
}

int main(void) {
    printf("=== model catalog golden ===\n");
    RUN_TEST(test_catalog_files);
    RUN_TEST(test_builtin_and_missing);
    RUN_TEST(test_downloads);
    RUN_TEST(test_hash);
    TEST_SUMMARY();
}
