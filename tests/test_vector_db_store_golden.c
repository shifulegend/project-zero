/*
 * tests/test_vector_db_store_golden.c -- vector_db_store on a version-2 database: 60 generated
 * cases of two to eight stores each, with texts from one byte to well past the 4,096-byte limit
 * (clipped), an empty text, invalid arguments, a closed database and a full one, and orphan bytes
 * left after the counted data by a "crash" that the next store must overwrite. A hash of every
 * result code, the in-memory state (counts, offsets, the stored text and embedding), the bytes of
 * the file and the entries read back after reopening, recorded from vector_db_store before it was
 * split into steps. Print the hash with VDB_STORE_GOLDEN_PRINT=1.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "rag/vector_db.h"
#include "test_harness.h"

#define EXPECTED_HASH 0xc84e75729a5a5609ull
#define DIM 3
#define N_CASES 60
#define CAP 200000

static uint64_t g_hash = 0xcbf29ce484222325ull;
static void mix(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        g_hash ^= b[i];
        g_hash *= 0x100000001b3ull;
    }
}

static uint64_t g_rng = 0x7a3c19e5d2b84f61ull;
static unsigned rnd(unsigned n) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng % n);
}

static char g_dir[128];
static char g_path[200];
static const unsigned LENS[] = {0, 1, 2, 17, 200, 4094, 4095, 4096, 4097, 6000};

static void hash_file(void) {
    static uint8_t buf[CAP];
    FILE *f  = fopen(g_path, "rb");
    size_t n = f ? fread(buf, 1, CAP, f) : 0;
    if (f) fclose(f);
    mix(&n, sizeof n);
    mix(buf, n);
}

static void hash_state(const VectorDB *db) {
    mix(&db->num_entries, sizeof db->num_entries);
    mix(&db->text_pool_used, sizeof db->text_pool_used);
    mix(&db->valid_end, sizeof db->valid_end);
    mix(&db->format, sizeof db->format);
    if (db->num_entries <= 0) return;
    int last      = db->num_entries - 1;
    const char *t = vector_db_text(db, last);
    mix(t, strlen(t) + 1);
    mix(vector_db_embeddings(db) + (size_t)last * DIM, DIM * sizeof(float));
}

static void hash_reopened(void) {
    VectorDB db;
    int rc = (int)vector_db_open(&db, g_path, DIM);
    mix(&rc, sizeof rc);
    if (rc != TN_OK) return;
    mix(&db.num_entries, sizeof db.num_entries);
    mix(&db.valid_end, sizeof db.valid_end);
    for (int i = 0; i < db.num_entries; i++) {
        mix(vector_db_embeddings(&db) + (size_t)i * DIM, DIM * sizeof(float));
        const char *t = vector_db_text(&db, i);
        mix(t, strlen(t) + 1);
    }
    vector_db_close(&db);
}

static void make_text(char *buf, unsigned len) {
    for (unsigned i = 0; i < len; i++) buf[i] = (char)('a' + (i * 7 + len) % 26);
    buf[len] = '\0';
}

/* One store of a generated text; hashes the result and the state. */
static void store_once(VectorDB *db, int bad_arg) {
    static char text[8000];
    float e[DIM];
    for (int k = 0; k < DIM; k++) e[k] = (float)rnd(1000) / 10.0f - 50.0f;
    make_text(text, LENS[rnd(10)]);
    int rc = 0;
    if (bad_arg == 1)
        rc = (int)vector_db_store(NULL, e, text);
    else if (bad_arg == 2)
        rc = (int)vector_db_store(db, NULL, text);
    else if (bad_arg == 3)
        rc = (int)vector_db_store(db, e, NULL);
    else
        rc = (int)vector_db_store(db, e, text);
    mix(&rc, sizeof rc);
    hash_state(db);
}

/* Leaves orphan bytes after the counted data, as a crash between record and header would. */
static void add_orphans(void) {
    FILE *f = fopen(g_path, "ab");
    if (!f) return;
    unsigned n = 1 + rnd(40);
    for (unsigned i = 0; i < n; i++) fputc((int)(0xA0 + i), f);
    fclose(f);
}

static void one_case(void) {
    char cmd[400];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'/*", g_dir);
    (void)!system(cmd);
    VectorDB db;
    int rc = (int)vector_db_open(&db, g_path, DIM);
    mix(&rc, sizeof rc);
    unsigned phases = 1 + rnd(3);
    for (unsigned p = 0; p < phases; p++) {
        unsigned stores = 1 + rnd(4);
        for (unsigned s = 0; s < stores; s++) store_once(&db, rnd(12) == 0 ? 1 + (int)rnd(3) : 0);
        vector_db_close(&db);
        if (rnd(2)) add_orphans();
        rc = (int)vector_db_open(&db, g_path, DIM);
        mix(&rc, sizeof rc);
    }
    VectorDB closed = db;
    closed.fp       = NULL; /* a database whose file is gone */
    float e[DIM]    = {1.0f, 2.0f, 3.0f};
    rc              = (int)vector_db_store(&closed, e, "x");
    mix(&rc, sizeof rc);
    VectorDB full    = db;
    full.num_entries = VRDB_MAX_ENTRIES;
    rc               = (int)vector_db_store(&full, e, "x");
    mix(&rc, sizeof rc);
    FILE *real = db.fp;
    db.fp      = fopen(g_path, "rb"); /* a read-only stream: every write fails */
    if (db.fp) {
        rc = (int)vector_db_store(&db, e, "never stored");
        mix(&rc, sizeof rc);
        hash_state(&db);
        fclose(db.fp);
    }
    db.fp = real;
    vector_db_close(&db);
    hash_file();
    hash_reopened();
}

static void test_store_golden(void) {
    snprintf(g_dir, sizeof g_dir, "/tmp/pz_vdb_store_%d", (int)getpid());
    mkdir(g_dir, 0700);
    snprintf(g_path, sizeof g_path, "%s/db.vdb", g_dir);
    for (int t = 0; t < N_CASES; t++) one_case();
    char cmd[200];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", g_dir);
    (void)!system(cmd);
    if (getenv("VDB_STORE_GOLDEN_PRINT")) printf("hash 0x%016llxull\n", (unsigned long long)g_hash);
    TEST_ASSERT(g_hash == EXPECTED_HASH, "stores match the recorded hash");
}

int main(void) {
    printf("=== vector_db_store golden ===\n");
    RUN_TEST(test_store_golden);
    TEST_SUMMARY();
}
