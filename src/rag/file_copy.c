/*
 * src/rag/file_copy.c
 *
 * Durable file copy used for the vector DB's v1 -> v2 backup. Split out of vector_db.c to keep that
 * file under the size limit; the behaviour is unchanged.
 */

#include "rag/file_copy.h"

#if TN_POSIX
#include <stdio.h>

#include "platform/tn_fs.h"

/* A new "wb" stream on `dst` (must not exist); NULL, with nothing left open, on failure. */
static FILE *create_exclusive(const char *dst) {
    return tn_fs_fopen_new(dst, "wb");
}

/* Copies `in` to `out`; 1 when every write and the read succeeded. */
static int copy_stream(FILE *in, FILE *out) {
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, in)) > 0)
        if (fwrite(buf, 1, n, out) != n) return 0;
    return !ferror(in);
}

int rag_copy_file_synced(const char *src, const char *dst) {
    FILE *in = fopen(src, "rb");
    if (!in) return -1;
    FILE *out = create_exclusive(dst);
    if (!out) {
        fclose(in);
        return -1;
    }
    int ok = copy_stream(in, out);
    ok     = (fflush(out) == 0) && (tn_fs_sync(out) == 0) && ok;
    ok     = (fclose(out) == 0) && ok;
    fclose(in);
    if (!ok) tn_fs_unlink(dst);
    return ok ? 0 : -1;
}
#endif
