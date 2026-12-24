#ifndef TN_RAG_FILE_COPY_H
#define TN_RAG_FILE_COPY_H

/* file_copy.h -- copy a file and fsync the copy (POSIX only). */

#include "core/platform.h"

#if TN_POSIX
/* Copies `src` to the new file `dst` (must not exist) and syncs it; 0 on success, -1 on failure
 * (nothing is left at `dst`). */
int rag_copy_file_synced(const char *src, const char *dst);
#endif

#endif
