/*
 * tests/test_vector_db_upgrade_golden.c — the first store into a version-1 vector database, which
 * backs the file up, rewrites it as version 2 and appends the entry. 400 generated cases (zero to
 * six old entries; zero to three backups already on disk, which must never be overwritten; a stale
 * ".new" file left by a crashed upgrade; a directory squatting on the ".new" name, which makes
 * the upgrade fail). A hash of the result codes, the database state, the bytes of the database,
 * of every backup and of the reopened entries, and which leftovers remain, recorded from
 * upgrade_v1_to_v2 before it was split into steps.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "rag/vector_db.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xacff44fa5ca72851ull
#define DIM 4
#define N_CASES 400
#define CAP 8192

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static uint64_t g_rng = 0x51ed270b1f3a9c47ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static const char *const k_text[] = {
    "a", "hello world", "the quick brown fox", "x y z",
    "a somewhat longer entry with several words in it, and a comma"};

static char g_dir[128];
static char g_path[200];

static size_t read_all(const char *path, uint8_t *buf) {
    FILE *f  = fopen(path, "rb");
    size_t n = f ? fread(buf, 1, CAP, f) : 0;
    if (f) fclose(f);
    return n;
}

static void write_all(const char *path, const uint8_t *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    fwrite(buf, 1, n, f);
    fclose(f);
}

/* A version-1 file: 16-byte header, then [embedding][text_len][text with NUL] per entry. */
static size_t make_v1(uint8_t *out) {
    unsigned n      = rnd(7);
    uint32_t hdr[4] = {VRDB_MAGIC, VRDB_VERSION_V1, n, DIM};
    memcpy(out, hdr, sizeof hdr);
    size_t at = sizeof hdr;
    for (unsigned i = 0; i < n; i++) {
        float e[DIM];
        for (int k = 0; k < DIM; k++) {
            unsigned v = rnd(1000);
            e[k]       = (float)v / 10.0f - 50.0f;
        }
        memcpy(out + at, e, sizeof e);
        at += sizeof e;
        const char *t = k_text[rnd(5)];
        uint32_t tl   = (uint32_t)strlen(t) + 1;
        memcpy(out + at, &tl, 4);
        at += 4;
        memcpy(out + at, t, tl);
        at += tl;
    }
    return at;
}

/* Hash a file's existence, kind and bytes. */
static void hash_path(const char *path) {
    struct stat st;
    int kind = stat(path, &st) != 0 ? 0 : (S_ISDIR(st.st_mode) ? 2 : 1);
    mix(&kind, sizeof kind);
    if (kind != 1) return;
    uint8_t buf[CAP];
    size_t n = read_all(path, buf);
    mix(&n, sizeof n);
    mix(buf, n);
}

static void hash_leftovers(void) {
    char p[300];
    hash_path(g_path);
    for (int i = 0; i < 6; i++) {
        if (i == 0)
            snprintf(p, sizeof p, "%s.v1.bak", g_path);
        else
            snprintf(p, sizeof p, "%s.v1.bak.%d", g_path, i);
        hash_path(p);
    }
    snprintf(p, sizeof p, "%s.new", g_path);
    hash_path(p);
}

static void hash_reopened(void) {
    VectorDB db;
    int rc = (int)vector_db_open(&db, g_path, DIM);
    mix(&rc, sizeof rc);
    if (rc != TN_OK) return;
    mix(&db.format, sizeof db.format);
    mix(&db.num_entries, sizeof db.num_entries);
    mix(&db.valid_end, sizeof db.valid_end);
    for (int i = 0; i < db.num_entries; i++) {
        mix(vector_db_embeddings(&db) + (size_t)i * DIM, DIM * sizeof(float));
        const char *t = vector_db_text(&db, i);
        mix(t, strlen(t) + 1);
    }
    vector_db_close(&db);
}

static void prepare_squatters(void) {
    char p[300];
    unsigned backups = rnd(4);
    for (unsigned i = 0; i < backups; i++) {
        if (i == 0)
            snprintf(p, sizeof p, "%s.v1.bak", g_path);
        else
            snprintf(p, sizeof p, "%s.v1.bak.%u", g_path, i);
        uint8_t junk[16];
        for (int k = 0; k < 16; k++) junk[k] = (uint8_t)(i * 16 + k + 1);
        write_all(p, junk, sizeof junk);
    }
    snprintf(p, sizeof p, "%s.new", g_path);
    unsigned mode = rnd(4);
    if (mode == 1) write_all(p, (const uint8_t *)"stale", 5);
    if (mode == 2) mkdir(p, 0700);
}

static void one_case(void) {
    char cmd[400];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'/* ", g_dir);
    (void)!system(cmd);
    uint8_t v1[CAP];
    size_t n = make_v1(v1);
    write_all(g_path, v1, n);
    prepare_squatters();
    VectorDB db;
    int rc = (int)vector_db_open(&db, g_path, DIM);
    mix(&rc, sizeof rc);
    if (rc != TN_OK) return;
    float e[DIM];
    for (int k = 0; k < DIM; k++) {
        unsigned v = rnd(1000);
        e[k]       = (float)v / 10.0f - 50.0f;
    }
    int src = (int)vector_db_store(&db, e, k_text[rnd(5)]);
    mix(&src, sizeof src);
    mix(&db.format, sizeof db.format);
    mix(&db.num_entries, sizeof db.num_entries);
    mix(&db.valid_end, sizeof db.valid_end);
    vector_db_close(&db);
    hash_leftovers();
    hash_reopened();
}

static void test_upgrade_golden(void) {
    snprintf(g_dir, sizeof g_dir, "/tmp/pz_vdb_upgrade_%d", (int)getpid());
    mkdir(g_dir, 0700);
    snprintf(g_path, sizeof g_path, "%s/db.vdb", g_dir);
    for (int t = 0; t < N_CASES; t++) one_case();
    char cmd[200];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", g_dir);
    (void)!system(cmd);
    if (getenv("VDB_UPGRADE_GOLDEN_PRINT"))
        printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "upgrades match the recorded hash");
}

int main(void) {
    printf("=== vector_db v1 -> v2 upgrade golden ===\n");
    RUN_TEST(test_upgrade_golden);
    TEST_SUMMARY();
}
