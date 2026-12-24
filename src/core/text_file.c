/*
 * core/text_file.c — bounded whole-file reader (see core/text_file.h).
 */
#include "core/text_file.h"

#include <stdio.h>
#include <stdlib.h>

/* Make room for another read: double the buffer, but never past max_bytes + 2 (one byte over the
 * limit so a file of exactly max_bytes is accepted and a longer one detected, plus the NUL).
 * Frees buf and returns NULL when the cap is reached or realloc fails. */
static char *grow_buffer(char *buf, size_t *cap, size_t max_bytes) {
    size_t ncap = *cap * 2 > max_bytes + 2 ? max_bytes + 2 : *cap * 2;
    char *nb    = ncap > *cap ? (char *)realloc(buf, ncap) : NULL;
    if (!nb) {
        free(buf);
        return NULL;
    }
    *cap = ncap;
    return nb;
}

/* Read f to the end into a growing buffer; NULL when it is longer than max_bytes or memory runs
 * out. *len_out is the byte count read. Chunked reads rather than ftell: works for pipes too and
 * never allocates more than max_bytes + 2. */
static char *read_all(FILE *f, size_t max_bytes, size_t *len_out) {
    size_t cap = 4096, len = 0;
    char *buf = (char *)malloc(cap);
    while (buf) {
        if (len + 1 >= cap && !(buf = grow_buffer(buf, &cap, max_bytes))) break;
        size_t rd = fread(buf + len, 1, cap - 1 - len, f);
        len += rd;
        if (len > max_bytes) {
            free(buf);
            buf = NULL;
            break;
        }
        if (rd == 0) break;
    }
    *len_out = len;
    return buf;
}

char *tn_read_text_file(const char *path, size_t max_bytes, size_t *len_out) {
    if (len_out) *len_out = 0;
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) return NULL;
    size_t len = 0;
    char *buf  = read_all(f, max_bytes, &len);
    int err    = ferror(f);
    fclose(f);
    if (!buf || err || len == 0) {
        free(buf);
        return NULL;
    }
    buf[len] = '\0';
    if (len_out) *len_out = len;
    return buf;
}
