/*
 * Phase 22.2 — src/api/data_url.c
 * See include/api/data_url.h for responsibility.
 */

#include "api/data_url.h"

#include <stdlib.h>
#include <string.h>

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1; /* padding '=' or invalid — caller stops at these */
}

/* Find the base64 payload after ";base64," and trim trailing whitespace some clients add. */
static TernaryError locate_payload(const char *data_url, const char **payload, size_t *len) {
    if (strncmp(data_url, "data:", 5) != 0) return TN_ERR_INVALID_ARGS;
    const char *marker = strstr(data_url, ";base64,");
    if (!marker) return TN_ERR_INVALID_ARGS;
    const char *p = marker + 8; /* skip ";base64," */
    size_t n      = strlen(p);
    while (n > 0 && (p[n - 1] == '\n' || p[n - 1] == '\r' || p[n - 1] == ' ')) n--;
    if (n == 0) return TN_ERR_INVALID_ARGS;
    *payload = p;
    *len     = n;
    return TN_OK;
}

/* Decode base64 digits until '=' or the end, skipping stray bytes. Returns bytes written;
 * buf needs payload_len bytes. */
static size_t b64_decode(const char *payload, size_t payload_len, unsigned char *buf) {
    size_t out_i = 0;
    int group[4];
    int group_n = 0;

    for (size_t i = 0; i < payload_len; i++) {
        unsigned char c = (unsigned char)payload[i];
        if (c == '=') break; /* padding — end of data */
        int v = b64_val(c);
        if (v < 0) continue; /* skip any stray whitespace/invalid char defensively */

        group[group_n++] = v;
        if (group_n == 4) {
            buf[out_i++] = (unsigned char)((group[0] << 2) | (group[1] >> 4));
            buf[out_i++] = (unsigned char)((group[1] << 4) | (group[2] >> 2));
            buf[out_i++] = (unsigned char)((group[2] << 6) | group[3]);
            group_n      = 0;
        }
    }
    if (group_n >= 2) buf[out_i++] = (unsigned char)((group[0] << 2) | (group[1] >> 4));
    if (group_n == 3) buf[out_i++] = (unsigned char)((group[1] << 4) | (group[2] >> 2));
    return out_i;
}

TernaryError data_url_decode(const char *data_url, unsigned char **out_data, size_t *out_len) {
    if (!data_url || !out_data || !out_len) return TN_ERR_INVALID_ARGS;
    *out_data = NULL;
    *out_len  = 0;

    const char *payload;
    size_t payload_len;
    TernaryError err = locate_payload(data_url, &payload, &payload_len);
    if (err != TN_OK) return err;

    unsigned char *buf =
        (unsigned char *)malloc(payload_len); /* decoded is always <= encoded length */
    if (!buf) return TN_ERR_OOM;

    *out_len  = b64_decode(payload, payload_len, buf);
    *out_data = buf;
    return TN_OK;
}
