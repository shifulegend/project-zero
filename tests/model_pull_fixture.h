#ifndef TN_TESTS_MODEL_PULL_FIXTURE_H
#define TN_TESTS_MODEL_PULL_FIXTURE_H

/* A hub on disk served through file:// for the pull tests (test_model_pull and
 * test_model_pull_pinned):
 * listing under api/models/<repo>/tree/main, files under <repo>/resolve/<revision>/, a tiny valid
 * GGUF image, and a fake `curl` on PATH that records what it was asked. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cli/http_fetch.h"
#include "cli/model_list.h"
#include "cli/model_pull.h"
#include "cli/model_ref.h"
#include "core/fs_util.h"
#include "core/sha256.h"
#include "test_harness.h"

#define IMG_SIZE 60000
#define REPO "acme/tiny-GGUF"

static char g_root[256]; /* scratch folder: hub/ and models/ live below it */
static char g_hub[300], g_models[300], g_endpoint[320];

static void put_file(const char *path, const void *data, size_t n) TEST_MAYBE_UNUSED;
static void put_file(const char *path, const void *data, size_t n) {
    tn_mkdir_parents(path);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(data, 1, n, f);
        fclose(f);
    }
}

static size_t get_file(const char *path, char *buf, size_t cap) TEST_MAYBE_UNUSED;
static size_t get_file(const char *path, char *buf, size_t cap) {
    FILE *f  = fopen(path, "rb");
    size_t n = f ? fread(buf, 1, cap, f) : 0;
    if (f) fclose(f);
    return n;
}

static void put_u32(unsigned char *p, uint32_t v) TEST_MAYBE_UNUSED;
static void put_u32(unsigned char *p, uint32_t v) {
    memcpy(p, &v, 4);
}
static void put_u64(unsigned char *p, uint64_t v) TEST_MAYBE_UNUSED;
static void put_u64(unsigned char *p, uint64_t v) {
    memcpy(p, &v, 8);
}

/* A valid GGUF v3 image of `size` bytes: one string metadata entry, general.architecture. */
static void make_gguf(unsigned char *img, size_t size, const char *arch,
                      unsigned seed) TEST_MAYBE_UNUSED;
static void make_gguf(unsigned char *img, size_t size, const char *arch, unsigned seed) {
    const char *key = "general.architecture";
    size_t at = 0, kl = strlen(key), al = strlen(arch);
    for (size_t i = 0; i < size; i++) img[i] = (unsigned char)((i * 31u + seed) & 0xff);
    memcpy(img, "GGUF", 4);
    put_u32(img + 4, 3);
    put_u64(img + 8, 0);
    put_u64(img + 16, 1);
    at = 24;
    put_u64(img + at, kl);
    memcpy(img + at + 8, key, kl);
    at += 8 + kl;
    put_u32(img + at, 8);
    put_u64(img + at + 4, al);
    memcpy(img + at + 12, arch, al);
    at += 12 + al;
    memset(img + at, 0, (32 - at % 32) % 32);
}

/* Registers one file in the hub under REPO: its bytes, and a listing entry with `claimed` as the
 * checksum (NULL = the real one). */
static void hub_add(const char *name, const unsigned char *img, size_t size, const char *claimed,
                    int with_lfs) TEST_MAYBE_UNUSED;
static void hub_add(const char *name, const unsigned char *img, size_t size, const char *claimed,
                    int with_lfs) {
    char path[600], hex[65], line[700], listing[4096] = "[", old[4096];
    snprintf(path, sizeof(path), "%s/%s/resolve/main/%s", g_hub, REPO, name);
    put_file(path, img, size);
    sha256_file_hex(path, hex);
    snprintf(path, sizeof(path), "%s/api/models/%s/tree/main", g_hub, REPO);
    size_t n = get_file(path, old, sizeof(old) - 1);
    old[n]   = '\0';
    if (n > 1) snprintf(listing, sizeof(listing), "%.*s,", (int)(n - 1), old);
    if (with_lfs)
        snprintf(line, sizeof(line),
                 "{\"type\":\"file\",\"oid\":\"abc\",\"size\":%zu,"
                 "\"lfs\":{\"oid\":\"%s\",\"size\":%zu,\"pointerSize\":134},\"path\":\"%s\"}]",
                 size, claimed ? claimed : hex, size, name);
    else
        snprintf(line, sizeof(line),
                 "{\"type\":\"file\",\"oid\":\"abc\",\"size\":%zu,"
                 "\"path\":\"%s\"}]",
                 size, name);
    strncat(listing, line, sizeof(listing) - strlen(listing) - 1);
    put_file(path, listing, strlen(listing));
}

static void new_world(void) TEST_MAYBE_UNUSED;
static void new_world(void) {
    char cmd[700];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'/hub '%s'/models", g_root, g_root);
    if (system(cmd) != 0) fprintf(stderr, "cleanup failed\n");
    snprintf(g_hub, sizeof(g_hub), "%s/hub", g_root);
    snprintf(g_models, sizeof(g_models), "%s/models", g_root);
    snprintf(g_endpoint, sizeof(g_endpoint), "file://%s", g_hub);
    mkdir(g_hub, 0700);
    mkdir(g_models, 0700);
}

static int pull(const char *ref_text, const char *token, char *out_text, size_t cap,
                char *path) TEST_MAYBE_UNUSED;
static int pull(const char *ref_text, const char *token, char *out_text, size_t cap, char *path) {
    PzModelRef ref;
    PzPullOpts o = {g_models, g_endpoint, token};
    FILE *out    = tmpfile();
    int ok       = pz_model_ref_parse(ref_text, &ref) == 0;
    int rc       = ok ? pz_pull_model(&o, &ref, out, path, 1024) : -99;
    rewind(out);
    size_t n    = fread(out_text, 1, cap - 1, out);
    out_text[n] = '\0';
    fclose(out);
    return rc;
}

static int exists(const char *path) TEST_MAYBE_UNUSED;
static int exists(const char *path) {
    return access(path, F_OK) == 0;
}

static void install_fake_curl(const char *bin) TEST_MAYBE_UNUSED;
static void install_fake_curl(const char *bin) {
    char script[2048], path[400];
    snprintf(path, sizeof(path), "%s/curl", bin);
    snprintf(script, sizeof(script),
             "#!/bin/sh\necho \"$@\" > '%s/argv.txt'\n"
             "while [ $# -gt 0 ]; do case \"$1\" in -K) cat \"$2\" > '%s/cfg.txt'; "
             "stat -c %%a \"$2\" > '%s/mode.txt';; -o) out=\"$2\";; esac; shift; done\n"
             ": > \"$out\"\n",
             bin, bin, bin);
    put_file(path, script, strlen(script));
    chmod(path, 0700);
}


#endif /* TN_TESTS_MODEL_PULL_FIXTURE_H */
